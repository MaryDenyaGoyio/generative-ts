import math
from typing import Iterable, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..base import BanditPosteriorModel


class GPPVAEEncoderDecoder(nn.Module):
    def __init__(
        self,
        x_dim: int,
        theta_dim: int,
        encoder_hidden_dims: Iterable[int],
        decoder_hidden_dims: Iterable[int],
        *,
        min_std: float = 1e-3,
        recon_std: float = 1.0,
        decoder_identity: bool = False,
        encoder_identity_init: bool = False,
        hidden_activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.x_dim = x_dim
        self.theta_dim = theta_dim
        self.min_std = float(min_std)
        self.decoder_identity = bool(decoder_identity)
        self.encoder_identity_init = bool(encoder_identity_init)
        self.hidden_activation = str(hidden_activation).lower()

        sigma = torch.tensor(float(recon_std), dtype=torch.float32)
        self.register_buffer("sigma_y", sigma)

        self.encoder_net = self._make_mlp(x_dim, encoder_hidden_dims, 2 * theta_dim)
        if self.decoder_identity:
            if x_dim != theta_dim:
                raise ValueError("decoder_identity requires x_dim == theta_dim")
            self.decoder_net = nn.Identity()
        else:
            self.decoder_net = self._make_mlp(theta_dim, decoder_hidden_dims, x_dim)

        if self.encoder_identity_init:
            if x_dim != theta_dim:
                raise ValueError("encoder_identity_init requires x_dim == theta_dim")
            target_std = max(float(recon_std) - self.min_std, 1e-6)
            raw = torch.log(torch.expm1(torch.tensor(target_std)))
            self.encoder_raw_std_bias = nn.Parameter(raw.repeat(theta_dim))
            self._zero_last_layer(self.encoder_net)

    def _hidden_activation(self) -> nn.Module:
        if self.hidden_activation in {"tanh", "tanhshrink"}:
            return nn.Tanh()
        if self.hidden_activation in {"relu"}:
            return nn.ReLU()
        if self.hidden_activation in {"gelu"}:
            return nn.GELU()
        if self.hidden_activation in {"elu"}:
            return nn.ELU()
        if self.hidden_activation in {"silu", "swish"}:
            return nn.SiLU()
        if self.hidden_activation in {"identity", "linear", "none"}:
            return nn.Identity()
        raise ValueError(f"Unsupported hidden_activation: {self.hidden_activation}")

    def _make_mlp(self, input_dim: int, hidden_dims: Iterable[int], output_dim: int) -> nn.Sequential:
        layers: list[nn.Module] = []
        prev = input_dim
        for hidden in hidden_dims:
            layers.append(nn.Linear(prev, hidden))
            layers.append(self._hidden_activation())
            prev = hidden
        layers.append(nn.Linear(prev, output_dim))
        return nn.Sequential(*layers)

    @staticmethod
    def _zero_last_layer(net: nn.Sequential) -> None:
        if len(net) == 0:
            return
        last = net[-1]
        if isinstance(last, nn.Linear):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def _reshape_input(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, ...]]:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        if x.dim() < 2:
            raise ValueError(f"Unsupported input dim: {x.dim()}")
        leading = x.shape[:-1]
        x_flat = x.reshape(-1, x.shape[-1])
        return x_flat, leading

    def encode(self, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        y_flat, leading_shape = self._reshape_input(y)
        stats = self.encoder_net(y_flat)
        mu, raw_std = stats.split(self.theta_dim, dim=-1)
        if self.encoder_identity_init:
            mu = y_flat + mu
            raw_std = raw_std + self.encoder_raw_std_bias
        std = F.softplus(raw_std) + self.min_std
        mu = mu.view(*leading_shape, self.theta_dim)
        std = std.view(*leading_shape, self.theta_dim)
        return mu, std

    def decode(self, theta: torch.Tensor) -> torch.Tensor:
        original_shape = theta.shape
        theta_flat = theta.view(-1, original_shape[-1])
        recon = self.decoder_net(theta_flat)
        return recon.view(*original_shape[:-1], self.x_dim)


class RBFConstantKernel(nn.Module):
    def __init__(
        self,
        length_scale: float,
        sigma_f: float,
        T: int,
        v: float | None = None,
    ) -> None:
        super().__init__()
        self.T = int(T)
        self.has_constant = v is not None
        self.raw_length_scale = nn.Parameter(torch.log(torch.tensor(float(length_scale))))
        self.raw_sigma_f = nn.Parameter(torch.log(torch.tensor(float(sigma_f))))
        self.raw_sigma_f.requires_grad_(False)
        if self.has_constant:
            self.raw_v = nn.Parameter(torch.log(torch.tensor(float(v))))
        tp = torch.arange(self.T, dtype=torch.float32)
        self.register_buffer("time_points", tp)
        diff = tp[:, None] - tp[None, :]
        self.register_buffer("dist2", diff ** 2)
        if self.has_constant:
            self.register_buffer("ones", torch.ones((self.T, self.T), dtype=tp.dtype))

    def forward(self) -> torch.Tensor:
        return self.kernel()

    def kernel(self) -> torch.Tensor:
        ls = torch.exp(self.raw_length_scale) + 1e-6
        base = torch.exp(-0.5 * self.dist2 / (ls ** 2))
        sigma_f = torch.exp(self.raw_sigma_f)
        kernel = (sigma_f ** 2) * base
        if self.has_constant:
            v = torch.exp(self.raw_v)
            kernel = kernel + (v ** 2) * self.ones
        return kernel


class LowRankSpectralMultiOutputKernel(nn.Module):
    """Smoothed spectral-density LMC prior for vector-valued latent trajectories.

    The flattened latent order is time-major: [z_0, ..., z_{T-1}], where each
    z_t is a theta_dim vector. The returned covariance has shape
    (T * theta_dim, T * theta_dim).
    """

    def __init__(
        self,
        T: int,
        theta_dim: int,
        rank: int = 2,
        num_frequencies: int = 32,
        sigma_f: float = 1.0,
        residual_std: float = 0.05,
        loading_scale: float = 0.2,
        bandwidth_scale: float = 1.0,
        min_bandwidth: float = 1e-4,
        learn_bandwidth_scale: bool = False,
        frequency_grid: str = "log",
    ) -> None:
        super().__init__()
        self.T = int(T)
        self.theta_dim = int(theta_dim)
        self.rank = int(rank)
        self.frequency_grid = str(frequency_grid).lower()
        self.num_frequencies = int(num_frequencies)
        self.is_full_latent_kernel = True
        if self.T <= 0:
            raise ValueError("T must be positive")
        if self.theta_dim <= 0:
            raise ValueError("theta_dim must be positive")
        if self.rank <= 0:
            raise ValueError("rank must be positive")
        if self.num_frequencies < 1:
            raise ValueError("num_frequencies must be at least 1")

        tp = torch.arange(self.T, dtype=torch.float32)
        self.register_buffer("time_points", tp)
        tau = tp[:, None] - tp[None, :]
        self.register_buffer("tau", tau)
        self.register_buffer("eye_time", torch.eye(self.T, dtype=torch.float32))
        self.register_buffer("eye_full", torch.eye(self.T * self.theta_dim, dtype=torch.float32))

        freqs, bandwidths = self._make_frequency_grid(
            self.T,
            self.num_frequencies,
            float(bandwidth_scale),
            float(min_bandwidth),
            self.frequency_grid,
        )
        self.register_buffer("omega", freqs)
        self.register_buffer("base_bandwidth", bandwidths)
        self.num_frequencies = int(freqs.numel() - 1)

        self.raw_logits = nn.Parameter(torch.zeros(self.rank, self.num_frequencies + 1))
        self.raw_sigma_f = nn.Parameter(torch.log(torch.full((self.rank,), float(sigma_f), dtype=torch.float32)))
        loading = torch.randn(self.theta_dim, self.rank, dtype=torch.float32)
        loading = loading * (float(loading_scale) / math.sqrt(max(self.rank, 1)))
        self.loading = nn.Parameter(loading)
        self.raw_residual_std = nn.Parameter(
            torch.log(torch.full((self.theta_dim,), float(residual_std), dtype=torch.float32))
        )
        raw_bw_scale = torch.log(torch.tensor(float(bandwidth_scale), dtype=torch.float32))
        self.raw_bandwidth_scale = nn.Parameter(raw_bw_scale)
        self.raw_bandwidth_scale.requires_grad_(bool(learn_bandwidth_scale))

    @staticmethod
    def _make_frequency_grid(
        T: int,
        num_frequencies: int,
        bandwidth_scale: float,
        min_bandwidth: float,
        frequency_grid: str = "log",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        omega_max = math.pi
        omega_min = 2.0 * math.pi / max(float(T), 2.0)
        frequency_grid = str(frequency_grid).lower()
        if frequency_grid in {"fourier", "fft", "uniform"}:
            max_n = min(int(num_frequencies), int(T) // 2)
            if max_n < 1:
                positive = torch.tensor([omega_min], dtype=torch.float32)
            else:
                positive = 2.0 * math.pi * torch.arange(1, max_n + 1, dtype=torch.float32) / float(T)
        elif frequency_grid in {"log", "logspace", "log-spaced"}:
            if num_frequencies == 1:
                positive = torch.tensor([omega_min], dtype=torch.float32)
            else:
                positive = torch.exp(
                    torch.linspace(
                        math.log(omega_min),
                        math.log(omega_max),
                        int(num_frequencies),
                        dtype=torch.float32,
                    )
                )
        else:
            raise ValueError(f"Unsupported frequency_grid: {frequency_grid}")
        omega = torch.cat([torch.zeros(1, dtype=torch.float32), positive], dim=0)
        widths = torch.empty_like(omega)
        widths[0] = max(float(positive[0]), float(min_bandwidth))
        if omega.numel() == 2:
            widths[1] = max(float(positive[0]), float(min_bandwidth))
        else:
            widths[1:-1] = 0.5 * (omega[2:] - omega[:-2])
            widths[-1] = omega[-1] - omega[-2]
        widths = torch.clamp(widths * float(bandwidth_scale), min=float(min_bandwidth))
        return omega, widths

    def forward(self) -> torch.Tensor:
        return self.kernel()

    def _bandwidth(self) -> torch.Tensor:
        scale = torch.exp(self.raw_bandwidth_scale) if self.raw_bandwidth_scale.requires_grad else self.raw_bandwidth_scale.detach().exp()
        return torch.clamp(self.base_bandwidth * scale, min=1e-6)

    def factor_kernels(self) -> torch.Tensor:
        tau = self.tau
        omega = self.omega.to(device=tau.device, dtype=tau.dtype)
        bandwidth = self._bandwidth().to(device=tau.device, dtype=tau.dtype)
        basis = torch.exp(-0.5 * (bandwidth.view(-1, 1, 1) ** 2) * (tau.unsqueeze(0) ** 2))
        basis = basis * torch.cos(omega.view(-1, 1, 1) * tau.unsqueeze(0))
        weights = torch.softmax(self.raw_logits, dim=-1).to(dtype=tau.dtype)
        sigma2 = torch.exp(2.0 * self.raw_sigma_f).to(dtype=tau.dtype)
        kernels = torch.einsum("rm,mij->rij", weights, basis)
        kernels = sigma2.view(-1, 1, 1) * kernels
        return 0.5 * (kernels + kernels.transpose(-1, -2))

    def kernel(self) -> torch.Tensor:
        kernels = self.factor_kernels()
        loading = self.loading.to(dtype=kernels.dtype)
        coreg = torch.einsum("dr,er->rde", loading, loading)
        cov = torch.einsum("rij,rde->idje", kernels, coreg)
        cov = cov.reshape(self.T * self.theta_dim, self.T * self.theta_dim)
        residual = torch.exp(2.0 * self.raw_residual_std).to(device=cov.device, dtype=cov.dtype)
        residual_diag = residual.repeat(self.T)
        cov = cov + torch.diag(residual_diag)
        return 0.5 * (cov + cov.transpose(-1, -2))

    def spectral_smoothness_penalty(self) -> torch.Tensor:
        if self.raw_logits.size(1) < 3:
            return torch.zeros((), device=self.raw_logits.device, dtype=self.raw_logits.dtype)
        second = self.raw_logits[:, 2:] - 2.0 * self.raw_logits[:, 1:-1] + self.raw_logits[:, :-2]
        return second.pow(2).sum()

    def loading_penalty(self) -> torch.Tensor:
        return self.loading.pow(2).sum()

    def residual_penalty(self) -> torch.Tensor:
        return torch.exp(2.0 * self.raw_residual_std).sum()

    def regularization(self, lambda_spec: float = 0.0, lambda_loading: float = 0.0, lambda_residual: float = 0.0) -> torch.Tensor:
        penalty = torch.zeros((), device=self.raw_logits.device, dtype=self.raw_logits.dtype)
        if float(lambda_spec) != 0.0:
            penalty = penalty + float(lambda_spec) * self.spectral_smoothness_penalty()
        if float(lambda_loading) != 0.0:
            penalty = penalty + float(lambda_loading) * self.loading_penalty()
        if float(lambda_residual) != 0.0:
            penalty = penalty + float(lambda_residual) * self.residual_penalty()
        return penalty

    def sanitize_parameters(self) -> None:
        with torch.no_grad():
            for p in (self.raw_logits, self.raw_sigma_f, self.loading, self.raw_residual_std, self.raw_bandwidth_scale):
                if not torch.isfinite(p).all():
                    p.copy_(torch.nan_to_num(p, nan=0.0, posinf=6.0, neginf=-6.0))
            self.raw_logits.clamp_(-20.0, 20.0)
            self.raw_sigma_f.clamp_(-12.0, 12.0)
            self.raw_residual_std.clamp_(-12.0, 6.0)
            self.raw_bandwidth_scale.clamp_(-6.0, 6.0)
            self.loading.clamp_(-20.0, 20.0)

    def debug_info(self) -> dict[str, float]:
        with torch.no_grad():
            weights = torch.softmax(self.raw_logits, dim=-1)
            omega = self.omega.to(weights.device)
            expected_omega = (weights * omega.view(1, -1)).sum(dim=-1)
            max_weight = weights.max(dim=-1).values
            return {
                "kernel_type": "spectral_lmc",
                "rank": float(self.rank),
                "num_frequencies": float(self.num_frequencies),
                "mean_expected_omega": float(expected_omega.mean().detach().cpu()),
                "mean_max_spectral_weight": float(max_weight.mean().detach().cpu()),
                "loading_norm": float(self.loading.norm().detach().cpu()),
                "mean_residual_std": float(torch.exp(self.raw_residual_std).mean().detach().cpu()),
            }


class GPP_VAE_ts(BanditPosteriorModel, nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        self.typ = "learned"
        self.supports_forward = False

        cfg = config.copy()
        vae_cfg = cfg.get("vae", {}).copy()
        kernel_cfg = cfg.get("kernel", {}).copy()
        kernel_type = str(kernel_cfg.pop("type", "rbf")).lower()
        train_tau = cfg.get("tau_train", True)
        learn_v = cfg.get("v_train", cfg.get("v_lr", kernel_cfg.get("v_lr", True)))
        if isinstance(learn_v, (int, float)) and not isinstance(learn_v, bool):
            learn_v = learn_v != 0
        kernel_cfg.pop("v_lr", None)
        optim_cfg = cfg.get("optim", {}).copy()

        self.vae = GPPVAEEncoderDecoder(**vae_cfg)
        self.x_dim = vae_cfg["x_dim"]
        self.theta_dim = vae_cfg["theta_dim"]
        if kernel_type in {"rbf", "rbf_constant", "rbfconstant"}:
            self.kernel = RBFConstantKernel(**kernel_cfg)
        elif kernel_type in {"spectral_lmc", "low_rank_spectral", "low-rank-spectral"}:
            kernel_cfg.setdefault("theta_dim", self.theta_dim)
            self.kernel = LowRankSpectralMultiOutputKernel(**kernel_cfg)
        else:
            raise ValueError(f"Unsupported GPP_VAE kernel type: {kernel_type}")
        self.kernel_type = kernel_type
        self.has_full_latent_kernel = bool(getattr(self.kernel, "is_full_latent_kernel", False))
        if isinstance(train_tau, (int, float)) and not isinstance(train_tau, bool):
            train_tau = train_tau != 0
        if hasattr(self.kernel, "raw_length_scale"):
            self.kernel.raw_length_scale.requires_grad_(bool(train_tau))
        if getattr(self.kernel, "has_constant", False):
            self.kernel.raw_v.requires_grad_(bool(learn_v))
        self.posterior_jitter = float(cfg.get("posterior_jitter", 1e-6))
        self.train_samples = int(cfg.get("train_samples", 1))
        self.ent_lambda = float(cfg.get("ent_lambda", 0.0))
        self.ent_mode = str(cfg.get("ent_mode", "lemma")).lower()
        self.ent_eig_floor = float(cfg.get("ent_eig_floor", 1e-12))
        solve_mode = str(cfg.get("solve_mode", cfg.get("chol_mode", "cholesky"))).lower()
        self.use_cholesky = solve_mode not in {"direct", "solve", "inv", "none"}
        self.debug_stats = bool(cfg.get("debug_stats", False))
        self.debug_every = int(cfg.get("debug_every", 1))
        self.debug_kld_threshold = float(cfg.get("debug_kld_threshold", -1e6))
        self.debug_kernel_trace = bool(cfg.get("debug_kernel_trace", False))
        self.lambda_spec = float(cfg.get("lambda_spec", cfg.get("spec_lambda", 0.0)))
        self.lambda_loading = float(cfg.get("lambda_loading", cfg.get("loading_lambda", 0.0)))
        self.lambda_residual = float(cfg.get("lambda_residual", cfg.get("residual_lambda", 0.0)))
        recon_std = float(vae_cfg.get("recon_std", 1.0))
        sigma_init = max(recon_std, 1e-6)
        raw_init = torch.log(torch.expm1(torch.tensor(sigma_init)))
        self.raw_sigma_y = nn.Parameter(raw_init)
        self.sigma_y_min = 1e-6

        vae_lr = float(optim_cfg.get("vae_lr", optim_cfg.get("lr", 1e-3)))
        kernel_lr = float(optim_cfg.get("kernel_lr", optim_cfg.get("lr", 1e-3)))
        sigma_y_lr = float(optim_cfg.get("sigma_y_lr", cfg.get("sigma_y_lr", vae_lr)))
        if sigma_y_lr <= 0:
            self.raw_sigma_y.requires_grad_(False)
        self.optimizer = torch.optim.Adam(
            [
                {"params": self.vae.parameters(), "lr": vae_lr},
                {"params": self.kernel.parameters(), "lr": kernel_lr},
                {"params": [self.raw_sigma_y], "lr": sigma_y_lr},
            ]
        )

        self.kernel_debug_info = {}

    @staticmethod
    def _gp_dtype() -> torch.dtype:
        return torch.float64

    def _sanitize_kernel_params(self) -> None:
        if hasattr(self.kernel, "sanitize_parameters"):
            self.kernel.sanitize_parameters()
            return
        with torch.no_grad():
            params = [self.kernel.raw_length_scale]
            if getattr(self.kernel, "has_constant", False):
                params.append(self.kernel.raw_v)
            for p in params:
                if not torch.isfinite(p).all():
                    clean = torch.nan_to_num(p, nan=0.0, posinf=6.0, neginf=-6.0)
                    p.copy_(clean)
                p.clamp_(-20.0, 20.0)

    def _kernel_expected_size(self, T: int) -> int:
        return int(T) * self.theta_dim if self.has_full_latent_kernel else int(T)

    def _kernel_time_size(self, kernel: torch.Tensor) -> int:
        if self.has_full_latent_kernel:
            if kernel.size(0) % self.theta_dim != 0:
                raise ValueError(f"Full latent kernel size {kernel.size(0)} is not divisible by theta_dim={self.theta_dim}")
            return int(kernel.size(0) // self.theta_dim)
        return int(kernel.size(0))

    def _kernel_regularization(self) -> torch.Tensor:
        if hasattr(self.kernel, "regularization"):
            return self.kernel.regularization(
                lambda_spec=self.lambda_spec,
                lambda_loading=self.lambda_loading,
                lambda_residual=self.lambda_residual,
            )
        device = next(self.parameters()).device
        return torch.tensor(0.0, device=device)

    @staticmethod
    def _stable_cholesky(matrix: torch.Tensor, jitter: float = 1e-6) -> torch.Tensor:
        size = matrix.size(-1)
        eye = torch.eye(size, device=matrix.device, dtype=matrix.dtype)
        sym = 0.5 * (matrix + matrix.transpose(-1, -2))
        diag_mean = sym.diagonal().abs().mean()
        scale = torch.clamp(diag_mean, min=1.0)
        adj_jitter = float(jitter) * scale
        for _ in range(6):
            chol, info = torch.linalg.cholesky_ex(sym + adj_jitter * eye)
            if torch.all(info == 0):
                return chol
            adj_jitter *= 10.0
        # fallback: stabilize in float64
        sym64 = sym.double()
        eye64 = eye.double()
        try:
            eigvals, eigvecs = torch.linalg.eigh(sym64)
            min_eig = torch.clamp(eigvals.min(), min=0.0)
            floor = torch.clamp(min_eig + adj_jitter, min=1e-6)
            eigvals_clamped = torch.clamp(eigvals, min=floor)
            repaired = (eigvecs * eigvals_clamped) @ eigvecs.transpose(-1, -2)
            chol64 = torch.linalg.cholesky(repaired + adj_jitter * eye64)
            return chol64.to(sym.dtype)
        except RuntimeError:
            for _ in range(3):
                adj_jitter *= 10.0
                chol64, info = torch.linalg.cholesky_ex(sym64 + adj_jitter * eye64)
                if torch.all(info == 0):
                    return chol64.to(sym.dtype)
            raise

    def _solve_psd(self, cov: torch.Tensor, rhs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor | None]:
        if self.use_cholesky:
            chol = self._stable_cholesky(cov, jitter=self.posterior_jitter)
            return torch.cholesky_solve(rhs, chol), chol
        size = cov.size(-1)
        eye = torch.eye(size, device=cov.device, dtype=cov.dtype)
        sym = 0.5 * (cov + cov.transpose(-1, -2)) + self.posterior_jitter * eye
        return torch.linalg.solve(sym, rhs), None

    def _solve_psd_batched(self, cov: torch.Tensor, rhs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor | None]:
        if cov.dim() == 2:
            return self._solve_psd(cov, rhs)
        if self.use_cholesky:
            chol = self._stable_cholesky(cov, jitter=self.posterior_jitter)
            return torch.cholesky_solve(rhs, chol), chol
        size = cov.size(-1)
        eye = torch.eye(size, device=cov.device, dtype=cov.dtype)
        sym = 0.5 * (cov + cov.transpose(-1, -2)) + self.posterior_jitter * eye
        return torch.linalg.solve(sym, rhs), None

    def _logdet_psd(self, cov: torch.Tensor) -> torch.Tensor:
        if self.use_cholesky:
            chol = self._stable_cholesky(cov, jitter=self.posterior_jitter)
            return 2 * torch.log(torch.diagonal(chol, 0)).sum()
        size = cov.size(-1)
        eye = torch.eye(size, device=cov.device, dtype=cov.dtype)
        sym = 0.5 * (cov + cov.transpose(-1, -2))
        for i in range(3):
            adj = self.posterior_jitter * (10 ** i)
            sign, logdet = torch.linalg.slogdet(sym + adj * eye)
            if torch.all(sign > 0) and torch.isfinite(logdet):
                return logdet
        adj = self.posterior_jitter
        sym64 = (sym + adj * eye).double()
        try:
            eigvals = torch.linalg.eigvalsh(sym64)
        except RuntimeError:
            eigvals = torch.linalg.eigvalsh(sym64.cpu()).to(sym64.device)
        if not torch.isfinite(eigvals).all():
            sv = torch.linalg.svdvals(sym64.cpu())
            eigvals = sv.to(sym64.device)
        eigvals = torch.clamp(eigvals, min=adj)
        return torch.log(eigvals).sum().to(sym.dtype)

    def _logdet_psd_batched(self, cov: torch.Tensor) -> torch.Tensor:
        if cov.dim() == 2:
            return self._logdet_psd(cov).unsqueeze(0)
        if self.use_cholesky:
            chol = self._stable_cholesky(cov, jitter=self.posterior_jitter)
            return 2 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(dim=-1)

        size = cov.size(-1)
        eye = torch.eye(size, device=cov.device, dtype=cov.dtype)
        sym = 0.5 * (cov + cov.transpose(-1, -2))
        for i in range(3):
            adj = self.posterior_jitter * (10 ** i)
            sign, logdet = torch.linalg.slogdet(sym + adj * eye)
            if torch.all(sign > 0) and torch.isfinite(logdet).all():
                return logdet

        adj = self.posterior_jitter
        sym64 = (sym + adj * eye).double()
        try:
            eigvals = torch.linalg.eigvalsh(sym64)
        except RuntimeError:
            eigvals = torch.linalg.eigvalsh(sym64.cpu()).to(sym64.device)
        if not torch.isfinite(eigvals).all():
            sv = torch.linalg.svdvals(sym64.cpu())
            eigvals = sv.to(sym64.device)
        eigvals = torch.clamp(eigvals, min=adj)
        return torch.log(eigvals).sum(dim=-1).to(sym.dtype)

    def _cov_sqrt(self, cov: torch.Tensor) -> torch.Tensor:
        if self.use_cholesky:
            return self._stable_cholesky(cov, jitter=self.posterior_jitter)
        eigvals, eigvecs = torch.linalg.eigh(0.5 * (cov + cov.transpose(-1, -2)))
        eigvals = torch.clamp(eigvals, min=self.posterior_jitter)
        return (eigvecs * torch.sqrt(eigvals)) @ eigvecs.transpose(-1, -2)

    @property
    def sigma_y(self) -> torch.Tensor:
        return F.softplus(self.raw_sigma_y) + self.sigma_y_min

    def _parse_observations(self, y_given, T: int, mask=None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = next(self.parameters()).device
        y_tensor = torch.as_tensor(y_given, dtype=torch.float32, device=device)
        while y_tensor.dim() > 2 and 1 in y_tensor.shape:
            y_tensor = y_tensor.squeeze()
        if y_tensor.dim() == 0:
            y_tensor = y_tensor.view(1, 1)
        elif y_tensor.dim() == 1:
            y_tensor = y_tensor.unsqueeze(-1)
        elif y_tensor.dim() > 2:
            raise ValueError(f"Expected (T_obs, D), got {y_tensor.shape}")

        if mask is None:
            obs_idx = torch.arange(min(y_tensor.size(0), T), device=device, dtype=torch.long)
            y_obs = y_tensor[: obs_idx.numel()]
        else:
            mask_tensor = torch.as_tensor(mask, device=device)
            obs_idx = torch.where(mask_tensor)[0] if mask_tensor.dtype == torch.bool else mask_tensor.long()
            if y_tensor.size(0) == obs_idx.numel():
                y_obs = y_tensor
            elif mask_tensor.numel() == y_tensor.size(0):
                y_obs = y_tensor.index_select(0, obs_idx)
            else:
                raise ValueError("Observed values and mask size mismatch")
        return y_tensor, y_obs, obs_idx

    def _posterior_from_encoder(
        self,
        mu_obs: torch.Tensor,
        std_obs: torch.Tensor,
        obs_idx: torch.Tensor,
        kernel: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        theta_mean, theta_cov = self._posterior_from_encoder_batch(
            mu_obs.unsqueeze(0), std_obs.unsqueeze(0), obs_idx, kernel
        )
        return theta_mean[0], theta_cov[0]

    def _posterior_from_encoder_batch(
        self,
        mu_obs: torch.Tensor,
        std_obs: torch.Tensor,
        obs_idx: torch.Tensor,
        kernel: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.has_full_latent_kernel:
            return self._posterior_from_encoder_batch_full(mu_obs, std_obs, obs_idx, kernel)

        gp_dtype = self._gp_dtype()
        mu_obs = mu_obs.to(dtype=gp_dtype)
        std_obs = std_obs.to(dtype=gp_dtype)
        kernel = kernel.to(dtype=gp_dtype)
        T = kernel.size(0)
        device = kernel.device
        dtype = kernel.dtype
        batch = mu_obs.size(0)

        if obs_idx.numel() == 0:
            theta_mean = torch.zeros(batch, T, self.theta_dim, device=device, dtype=dtype)
            theta_cov = kernel.view(1, 1, T, T).expand(batch, self.theta_dim, T, T).clone()
            return theta_mean, theta_cov

        M = obs_idx.numel()
        full_obs = bool(M == T and torch.equal(obs_idx, torch.arange(T, device=device, dtype=obs_idx.dtype)))
        if full_obs:
            K_MM = kernel
            K_TM = kernel
        else:
            K_MM = kernel.index_select(0, obs_idx).index_select(1, obs_idx)
            K_TM = kernel.index_select(1, obs_idx)
        bd = batch * self.theta_dim
        noise_diag = std_obs.permute(0, 2, 1).pow(2)
        cov = K_MM.view(1, 1, M, M) + torch.diag_embed(noise_diag)
        cov_flat = cov.reshape(bd, M, M)

        mu_flat = mu_obs.permute(0, 2, 1).reshape(bd, M, 1)
        alpha, chol = self._solve_psd_batched(cov_flat, mu_flat)

        K_TM_flat = K_TM.unsqueeze(0).expand(bd, -1, -1)
        mean_flat = torch.bmm(K_TM_flat, alpha).squeeze(-1)

        K_MT_flat = K_TM.transpose(0, 1).unsqueeze(0).expand(bd, -1, -1)
        if self.use_cholesky:
            solve = torch.cholesky_solve(K_MT_flat, chol)
        else:
            eye_obs = torch.eye(M, device=device, dtype=dtype)
            solve = torch.linalg.solve(cov_flat + self.posterior_jitter * eye_obs, K_MT_flat)
        kernel_flat = kernel.unsqueeze(0).expand(bd, -1, -1)
        cov_flat_post = kernel_flat - torch.bmm(K_TM_flat, solve)
        eye_t = torch.eye(T, device=device, dtype=dtype)
        cov_flat_post = 0.5 * (cov_flat_post + cov_flat_post.transpose(-1, -2))
        cov_flat_post = cov_flat_post + self.posterior_jitter * eye_t

        theta_mean = mean_flat.reshape(batch, self.theta_dim, T).transpose(1, 2).contiguous()
        theta_cov = cov_flat_post.reshape(batch, self.theta_dim, T, T)
        return theta_mean, theta_cov

    def _posterior_from_encoder_batch_full(
        self,
        mu_obs: torch.Tensor,
        std_obs: torch.Tensor,
        obs_idx: torch.Tensor,
        kernel: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        gp_dtype = self._gp_dtype()
        mu_obs = mu_obs.to(dtype=gp_dtype)
        std_obs = std_obs.to(dtype=gp_dtype)
        kernel = kernel.to(dtype=gp_dtype)
        T = self._kernel_time_size(kernel)
        device = kernel.device
        dtype = kernel.dtype
        batch = mu_obs.size(0)
        D = self.theta_dim
        N = T * D

        if obs_idx.numel() == 0:
            theta_mean = torch.zeros(batch, T, D, device=device, dtype=dtype)
            theta_cov = kernel.unsqueeze(0).expand(batch, N, N).clone()
            return theta_mean, theta_cov

        obs_idx = obs_idx.to(device=device, dtype=torch.long)
        dim_idx = torch.arange(D, device=device, dtype=torch.long)
        obs_flat_idx = (obs_idx[:, None] * D + dim_idx[None, :]).reshape(-1)
        M = obs_flat_idx.numel()
        K_MM = kernel.index_select(0, obs_flat_idx).index_select(1, obs_flat_idx)
        K_NM = kernel.index_select(1, obs_flat_idx)
        noise_diag = std_obs.reshape(batch, M).pow(2)
        cov = K_MM.unsqueeze(0) + torch.diag_embed(noise_diag)
        mu_flat = mu_obs.reshape(batch, M, 1)
        alpha, chol = self._solve_psd_batched(cov, mu_flat)
        mean_flat = torch.bmm(K_NM.unsqueeze(0).expand(batch, -1, -1), alpha).squeeze(-1)

        K_MN = K_NM.transpose(0, 1).unsqueeze(0).expand(batch, -1, -1)
        if self.use_cholesky:
            solve = torch.cholesky_solve(K_MN, chol)
        else:
            eye_obs = torch.eye(M, device=device, dtype=dtype)
            solve = torch.linalg.solve(cov + self.posterior_jitter * eye_obs, K_MN)
        cov_post = kernel.unsqueeze(0).expand(batch, -1, -1) - torch.bmm(
            K_NM.unsqueeze(0).expand(batch, -1, -1),
            solve,
        )
        eye_full = torch.eye(N, device=device, dtype=dtype)
        cov_post = 0.5 * (cov_post + cov_post.transpose(-1, -2))
        cov_post = cov_post + self.posterior_jitter * eye_full
        theta_mean = mean_flat.reshape(batch, T, D).contiguous()
        return theta_mean, cov_post

    def _sample_theta(
        self,
        theta_mean: torch.Tensor,
        theta_cov: torch.Tensor,
        n_samples: int,
    ) -> torch.Tensor:
        return self._sample_theta_batch(theta_mean.unsqueeze(0), theta_cov.unsqueeze(0), n_samples)[:, 0]

    def _sample_theta_batch(
        self,
        theta_mean: torch.Tensor,
        theta_cov: torch.Tensor,
        n_samples: int,
    ) -> torch.Tensor:
        device = theta_mean.device
        dtype = theta_mean.dtype
        batch, T, _ = theta_mean.shape
        if theta_cov.dim() == 3:
            N = T * self.theta_dim
            chol = self._cov_sqrt(theta_cov)
            eps = torch.randn(batch, int(n_samples), N, device=device, dtype=dtype)
            mean_flat = theta_mean.reshape(batch, 1, N)
            theta_flat = torch.bmm(eps, chol.transpose(-1, -2)) + mean_flat
            return theta_flat.reshape(batch, int(n_samples), T, self.theta_dim).permute(1, 0, 2, 3).contiguous()
        bd = batch * self.theta_dim
        chol = self._cov_sqrt(theta_cov.reshape(bd, T, T))
        eps = torch.randn(bd, n_samples, T, device=device, dtype=dtype)
        mean_flat = theta_mean.transpose(1, 2).reshape(bd, 1, T)
        theta_flat = torch.bmm(eps, chol.transpose(-1, -2)) + mean_flat
        return theta_flat.reshape(batch, self.theta_dim, n_samples, T).permute(2, 0, 3, 1).contiguous()

    def _log_likelihood(self, y: torch.Tensor, mu_samples: torch.Tensor) -> torch.Tensor:
        return self._log_likelihood_batch(y.unsqueeze(0), mu_samples.unsqueeze(1))[0]

    def _log_likelihood_batch(self, y: torch.Tensor, mu_samples: torch.Tensor) -> torch.Tensor:
        sigma = self.sigma_y.to(y.device)
        var = sigma ** 2
        diff = y.unsqueeze(0) - mu_samples
        log_term = math.log(2 * math.pi) + torch.log(var)
        nll = 0.5 * (diff ** 2 / var + log_term)
        return -nll.sum(dim=(-1, -2)).mean(dim=0)

    def _expected_log_qstar(
        self,
        theta_mean: torch.Tensor,
        theta_cov: torch.Tensor,
        mu_obs: torch.Tensor,
        std_obs: torch.Tensor,
    ) -> torch.Tensor:
        return self._expected_log_qstar_batch(
            theta_mean.unsqueeze(0), theta_cov.unsqueeze(0), mu_obs.unsqueeze(0), std_obs.unsqueeze(0)
        )[0]

    def _expected_log_qstar_batch(
        self,
        theta_mean: torch.Tensor,
        theta_cov: torch.Tensor,
        mu_obs: torch.Tensor,
        std_obs: torch.Tensor,
    ) -> torch.Tensor:
        gp_dtype = theta_mean.dtype
        mu_obs = mu_obs.to(dtype=gp_dtype)
        std_obs = std_obs.to(dtype=gp_dtype)
        log2pi = math.log(2 * math.pi)
        if theta_cov.dim() == 3:
            diag = torch.diagonal(theta_cov, dim1=-2, dim2=-1).reshape(theta_mean.size(0), theta_mean.size(1), self.theta_dim)
        else:
            diag = torch.diagonal(theta_cov, dim1=-2, dim2=-1).transpose(1, 2)
        var_q = torch.clamp(diag, min=1e-9)
        diff = theta_mean - mu_obs
        term = (var_q + diff ** 2) / (std_obs ** 2)
        log_sigma2 = 2 * torch.log(std_obs)
        log_q = -0.5 * (log2pi + log_sigma2 + term)
        return log_q.sum(dim=(1, 2))

    def _log_z(self, mu_obs: torch.Tensor, std_obs: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
        return self._log_z_batch(mu_obs.unsqueeze(0), std_obs.unsqueeze(0), kernel)[0]

    def _log_z_batch(self, mu_obs: torch.Tensor, std_obs: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
        gp_dtype = self._gp_dtype()
        mu_obs = mu_obs.to(dtype=gp_dtype)
        std_obs = std_obs.to(dtype=gp_dtype)
        kernel = kernel.to(dtype=gp_dtype)
        if self.has_full_latent_kernel:
            log2pi = math.log(2 * math.pi)
            batch, T, D = mu_obs.shape
            if D != self.theta_dim:
                raise ValueError(f"mu_obs theta_dim {D} != model theta_dim {self.theta_dim}")
            N = T * D
            if kernel.size(0) != N:
                raise ValueError(f"Full latent kernel size {kernel.size(0)} != T*theta_dim={N}")
            noise_diag = std_obs.reshape(batch, N).pow(2)
            cov = kernel.unsqueeze(0) + torch.diag_embed(noise_diag)
            mu_flat = mu_obs.reshape(batch, N, 1)
            alpha, _ = self._solve_psd_batched(cov, mu_flat)
            quad = (mu_flat * alpha).sum(dim=(1, 2))
            logdet = self._logdet_psd_batched(cov)
            return -0.5 * (quad + logdet + N * log2pi)
        log2pi = math.log(2 * math.pi)
        batch, T, _ = mu_obs.shape
        bd = batch * self.theta_dim
        noise_diag = std_obs.permute(0, 2, 1).pow(2)
        cov = kernel.view(1, 1, T, T) + torch.diag_embed(noise_diag)
        cov_flat = cov.reshape(bd, T, T)
        mu_flat = mu_obs.permute(0, 2, 1).reshape(bd, T, 1)
        alpha, _ = self._solve_psd_batched(cov_flat, mu_flat)
        quad = (mu_flat * alpha).sum(dim=(1, 2))
        logdet = self._logdet_psd_batched(cov_flat)
        log_z_flat = -0.5 * (quad + logdet + T * log2pi)
        return log_z_flat.reshape(batch, self.theta_dim).sum(dim=1)

    def _prior_entropy(self, kernel: torch.Tensor) -> torch.Tensor:
        if self.ent_mode == "lemma" and not self.has_full_latent_kernel:
            return self._prior_entropy_lemma()
        T = kernel.size(0)
        logdet = self._logdet_psd(kernel)
        const = T * math.log(2 * math.pi * math.e)
        factor = 1 if self.has_full_latent_kernel else self.theta_dim
        return 0.5 * factor * (const + logdet)

    def _direct_kl_to_prior_batch(
        self,
        theta_mean: torch.Tensor,
        theta_cov: torch.Tensor,
        kernel: torch.Tensor,
    ) -> torch.Tensor:
        gp_dtype = self._gp_dtype()
        theta_mean = theta_mean.to(dtype=gp_dtype)
        theta_cov = theta_cov.to(dtype=gp_dtype)
        kernel = kernel.to(dtype=gp_dtype)

        if theta_cov.dim() == 3:
            batch, T, D = theta_mean.shape
            N = T * D
            eye = torch.eye(N, device=kernel.device, dtype=kernel.dtype)
            kernel_ref = 0.5 * (kernel + kernel.transpose(-1, -2)) + self.posterior_jitter * eye
            k_inv, _ = self._solve_psd(kernel_ref, eye)
            logdet_k = self._logdet_psd(kernel_ref)
            mean_flat = theta_mean.reshape(batch, N)
            tr_term = torch.einsum("ij,bij->b", k_inv, theta_cov)
            quad_term = torch.einsum("bi,ij,bj->b", mean_flat, k_inv, mean_flat)
            logdet_s = self._logdet_psd_batched(theta_cov)
            return 0.5 * (tr_term + quad_term - N + logdet_k - logdet_s)

        batch, T, _ = theta_mean.shape
        eye = torch.eye(T, device=kernel.device, dtype=kernel.dtype)
        kernel_ref = 0.5 * (kernel + kernel.transpose(-1, -2)) + self.posterior_jitter * eye
        k_inv, _ = self._solve_psd(kernel_ref, eye)
        logdet_k = self._logdet_psd(kernel_ref)

        cov_flat = theta_cov.reshape(batch * self.theta_dim, T, T)
        mean_flat = theta_mean.transpose(1, 2).reshape(batch * self.theta_dim, T)
        tr_term = torch.einsum("ij,bij->b", k_inv, cov_flat)
        quad_term = torch.einsum("bi,ij,bj->b", mean_flat, k_inv, mean_flat)
        logdet_s = self._logdet_psd_batched(cov_flat)
        kl_flat = 0.5 * (tr_term + quad_term - T + logdet_k - logdet_s)
        return kl_flat.reshape(batch, self.theta_dim).sum(dim=1)

    def _prior_entropy_lemma(self) -> torch.Tensor:
        tp = self.kernel.time_points
        diff = tp[:, None] - tp[None, :]
        ls = torch.exp(self.kernel.raw_length_scale) + 1e-6
        base = torch.exp(-0.5 * (diff ** 2) / (ls ** 2))
        sigma_f = torch.exp(self.kernel.raw_sigma_f)
        k0 = (sigma_f ** 2) * base
        k0 = 0.5 * (k0 + k0.transpose(-1, -2))
        k0 = k0.double()
        eye = torch.eye(k0.size(0), device=k0.device, dtype=k0.dtype)

        if not torch.isfinite(k0).all():
            msg = (
                "logdet failed in prior entropy (non-finite K0). "
                f"ls={float(ls.detach().cpu()):.6g} "
                f"sigma_f={float(sigma_f.detach().cpu()):.6g} "
                f"k0_min={float(k0.min().detach().cpu()):.6g} "
                f"k0_max={float(k0.max().detach().cpu()):.6g}"
            )
            raise RuntimeError(msg)

        adj = float(self.posterior_jitter)
        mat_j = k0 + adj * eye
        sign, logdet_k0 = torch.linalg.slogdet(mat_j)
        if not (torch.all(sign > 0) and torch.isfinite(logdet_k0)):
            try:
                eigvals = torch.linalg.eigvalsh(mat_j)
            except RuntimeError:
                eigvals = torch.linalg.eigvalsh(mat_j.cpu()).to(mat_j.device)
            if not torch.isfinite(eigvals).all():
                eigvals = torch.linalg.svdvals(mat_j.cpu()).to(mat_j.device)
            eigvals = torch.clamp(eigvals, min=adj)
            logdet_k0 = torch.log(eigvals).sum()
        logdet = logdet_k0
        if getattr(self.kernel, "has_constant", False):
            ones = torch.ones((k0.size(0), 1), device=k0.device, dtype=k0.dtype)
            v = torch.exp(self.kernel.raw_v)
            if torch.all(sign > 0) and torch.isfinite(logdet_k0):
                try:
                    sol = torch.linalg.solve(mat_j, ones)
                except RuntimeError:
                    sol = torch.linalg.pinv(mat_j) @ ones
            else:
                sol = torch.linalg.pinv(mat_j) @ ones
            quad = (ones * sol).sum()
            logdet = logdet + torch.log1p((v ** 2) * quad)
        const = k0.size(0) * math.log(2 * math.pi * math.e)
        return 0.5 * self.theta_dim * (const + logdet).to(self.kernel.raw_length_scale.dtype)

    def fit_epoch(self, loader, beta: float = 1.0, debug_epoch: int | None = None):
        device = next(self.parameters()).device
        total_loss = total_recon = total_kld = total_kld_direct = total_logz = total_qstar = total_ent = total_reg = 0.0
        num_batches = 0
        debug_this = self.debug_stats and debug_epoch is not None and debug_epoch % self.debug_every == 0
        for batch in loader:
            data = batch[0] if isinstance(batch, (tuple, list)) else batch
            y = data.to(device, non_blocking=True)
            if y.dim() == 2:
                y = y.unsqueeze(-1)

            kernel = self.kernel()
            with torch.no_grad():
                if hasattr(self.kernel, "debug_info"):
                    info = self.kernel.debug_info()
                else:
                    info = {
                        "length_scale": float(torch.exp(torch.nan_to_num(self.kernel.raw_length_scale)).cpu().item()),
                    }
                    if getattr(self.kernel, "has_constant", False):
                        info["v"] = float(torch.exp(torch.nan_to_num(self.kernel.raw_v)).cpu().item())
                self.kernel_debug_info = info

            ent_term = (
                self.ent_lambda * self._prior_entropy(kernel)
                if self.ent_lambda != 0.0
                else torch.tensor(0.0, device=device)
            )
            reg_term = self._kernel_regularization()
            mu_star, std_star = self.vae.encode(y)
            obs_idx = torch.arange(y.size(1), device=device, dtype=torch.long)
            theta_mean, theta_cov = self._posterior_from_encoder_batch(mu_star, std_star, obs_idx, kernel)
            theta_samples = self._sample_theta_batch(theta_mean, theta_cov, self.train_samples)
            mu_samples = self.vae.decode(theta_samples.to(dtype=y.dtype))
            recon_log = self._log_likelihood_batch(y, mu_samples)
            qstar_log = self._expected_log_qstar_batch(theta_mean, theta_cov, mu_star, std_star)
            log_z = self._log_z_batch(mu_star, std_star, kernel)
            # The factorized-site identity KL(q||p)=E_q[sum_t log q*]-log Z
            # is mathematically valid, but it becomes numerically brittle once
            # encoder site scales collapse. For optimization we therefore use the
            # direct Gaussian KL between q(theta|y)=N(theta_mean, theta_cov) and
            # the GP prior, while still logging the site-based quantity for
            # diagnosis.
            kld_site_vals = qstar_log - log_z
            kld_vals = self._direct_kl_to_prior_batch(theta_mean, theta_cov, kernel)

            if debug_this or torch.any(kld_site_vals < self.debug_kld_threshold):
                inspect_idx = 0
                if torch.any(kld_site_vals < self.debug_kld_threshold):
                    inspect_idx = int(torch.argmin(kld_site_vals).detach().cpu().item())
                diag = torch.diagonal(theta_cov[inspect_idx], dim1=-2, dim2=-1)
                sigma_val = float(self.sigma_y.detach().cpu().item())
                print(
                    "[GPP_VAE debug]"
                    f" epoch={debug_epoch}"
                    f" batch={num_batches}"
                    f" sample={inspect_idx}"
                    f" sigma_y={sigma_val:.4f}"
                    f" kernel={self.kernel_debug_info}"
                    f" mu_obs(mean={mu_star[inspect_idx].mean().item():.4f}, std={mu_star[inspect_idx].std().item():.4f})"
                    f" std_obs(mean={std_star[inspect_idx].mean().item():.4f}, max={std_star[inspect_idx].max().item():.4f})"
                    f" theta_mean(mean={theta_mean[inspect_idx].mean().item():.4f}, std={theta_mean[inspect_idx].std().item():.4f})"
                    f" theta_var(min={diag.min().item():.4e}, max={diag.max().item():.4e})"
                    f" qstar={qstar_log[inspect_idx].item():.4f}"
                    f" logZ={log_z[inspect_idx].item():.4f}"
                    f" kld_site={kld_site_vals[inspect_idx].item():.4f}"
                    f" kld_direct={kld_vals[inspect_idx].item():.4f}"
                )

            loss_vals = -recon_log + float(beta) * kld_vals
            batch_loss = loss_vals.mean() + ent_term + reg_term
            batch_recon = (-recon_log).mean()
            batch_qstar = (-qstar_log).mean()
            batch_logz = log_z.mean()
            batch_kld = kld_vals.mean()
            with torch.no_grad():
                batch_kld_direct = batch_kld.detach()

            self.optimizer.zero_grad()
            batch_loss.backward()
            if self.debug_kernel_trace:
                def _fmt(x):
                    return "None" if x is None else f"{float(x.detach().cpu().item()):.6g}"
                raw_ls = getattr(self.kernel, "raw_length_scale", None)
                grad_ls = None if raw_ls is None else raw_ls.grad
                print(
                    "[GPP_VAE trace]"
                    f" epoch={-1 if debug_epoch is None else debug_epoch}"
                    f" batch={num_batches}"
                    f" loss={float(batch_loss.detach().cpu().item()):.6g}"
                    f" raw_ls={_fmt(raw_ls)}"
                    f" raw_sigma_y={_fmt(self.raw_sigma_y)}"
                    f" grad_ls={_fmt(grad_ls)}"
                    f" grad_sigma_y={_fmt(self.raw_sigma_y.grad)}"
                , flush=True)
            self.optimizer.step()
            self._sanitize_kernel_params()

            total_loss += float(batch_loss.detach().cpu())
            total_recon += float(batch_recon.detach().cpu())
            total_kld += float(batch_kld.detach().cpu())
            total_kld_direct += float(batch_kld_direct.detach().cpu())
            total_logz += float(batch_logz.detach().cpu())
            total_qstar += float(batch_qstar.detach().cpu())
            total_ent += float(ent_term.detach().cpu())
            total_reg += float(reg_term.detach().cpu())
            num_batches += 1

        if num_batches == 0:
            return {}

        scale = 1.0 / num_batches
        return {
            "total_loss": torch.tensor(total_loss * scale, dtype=torch.float32, device=device),
            "nll_loss": torch.tensor(total_recon * scale, dtype=torch.float32, device=device),
            "kld_loss": torch.tensor(total_kld * scale, dtype=torch.float32, device=device),
            "kl_direct_loss": torch.tensor(total_kld_direct * scale, dtype=torch.float32, device=device),
            "ent_loss": torch.tensor(total_ent * scale, dtype=torch.float32, device=device),
            "kernel_reg_loss": torch.tensor(total_reg * scale, dtype=torch.float32, device=device),
            "qstar_term": torch.tensor(total_qstar * scale, dtype=torch.float32, device=device),
            "logz_term": torch.tensor(total_logz * scale, dtype=torch.float32, device=device),
        }

    @torch.no_grad()
    def posterior(self, y_given, T: int, N: int, mask=None, verbose: int = 0):
        del verbose
        device = next(self.parameters()).device
        _, y_obs, obs_idx = self._parse_observations(y_given, T, mask)
        kernel = self.kernel()
        expected_size = self._kernel_expected_size(T)
        if kernel.size(0) != expected_size:
            raise ValueError(f"Kernel length {kernel.size(0)} != requested size {expected_size} for T={T}")

        mu_obs, std_obs = self.vae.encode(y_obs)
        mu_obs = mu_obs.to(device)
        std_obs = std_obs.to(device)

        theta_mean, theta_cov = self._posterior_from_encoder(mu_obs, std_obs, obs_idx, kernel)
        theta_samples = self._sample_theta(theta_mean, theta_cov, int(N))

        mu_samples = self.vae.decode(theta_samples.to(dtype=mu_obs.dtype))
        mu_mean = mu_samples.mean(dim=0)
        mu_std = mu_samples.std(dim=0, unbiased=False)

        sigma = self.sigma_y.to(device)
        y_samples = mu_samples + sigma * torch.randn_like(mu_samples)
        total_std = torch.sqrt(mu_std ** 2 + sigma ** 2)

        if self.has_full_latent_kernel and theta_cov.dim() == 2:
            diag = torch.diagonal(theta_cov, dim1=-2, dim2=-1).reshape(T, self.theta_dim)
        else:
            diag = torch.stack(
                [torch.diagonal(cov, dim1=-2, dim2=-1) for cov in theta_cov], dim=0
            ).transpose(0, 1)
        theta_std = torch.sqrt(torch.clamp(diag, min=1e-9))

        return {
            "z_samples": theta_samples.cpu().numpy(),
            "z_mean": theta_mean.cpu().numpy(),
            "z_std": theta_std.cpu().numpy(),
            "mu_samples": mu_samples.cpu().numpy(),
            "mu_std": mu_std.cpu().numpy(),
            "x_sigma": sigma.expand(T, self.x_dim).cpu().numpy(),
            "x_samples": y_samples.cpu().numpy(),
            "mean_samples": mu_mean.cpu().numpy(),
            "var_samples": total_std.cpu().numpy(),
        }

    def sample_z_t(self, y_obs, target_t: int, mask=None, n_samples: int = 1):
        full_T = int(getattr(self.kernel, "T", target_t + 1))
        if mask is None:
            obs_prefix = y_obs[: target_t + 1]
        else:
            obs_prefix = y_obs

        device = next(self.parameters()).device
        _, y_obs_t, obs_idx = self._parse_observations(obs_prefix, full_T, mask)
        kernel = self.kernel()
        expected_size = self._kernel_expected_size(full_T)
        if kernel.size(0) != expected_size:
            raise ValueError(f"Kernel length {kernel.size(0)} != requested size {expected_size} for T={full_T}")

        mu_obs, std_obs = self.vae.encode(y_obs_t.to(device))
        theta_mean, theta_cov = self._posterior_from_encoder(mu_obs, std_obs, obs_idx, kernel)
        mu_t = theta_mean[target_t]
        if theta_cov.dim() == 2:
            D = self.theta_dim
            idx = target_t * D + torch.arange(D, device=device, dtype=torch.long)
            cov_t = theta_cov.index_select(0, idx).index_select(1, idx)
            chol = self._cov_sqrt(cov_t)
            eps = torch.randn(int(n_samples), D, device=device, dtype=mu_t.dtype)
            z_t = mu_t.unsqueeze(0) + eps @ chol.transpose(-1, -2)
            std_t = torch.sqrt(torch.clamp(torch.diagonal(cov_t, dim1=-2, dim2=-1), min=1e-9))
        else:
            std_t = torch.sqrt(torch.clamp(torch.diagonal(theta_cov, dim1=-2, dim2=-1)[..., target_t], min=1e-9))
            z_t = mu_t.unsqueeze(0) + std_t.unsqueeze(0) * torch.randn(int(n_samples), self.theta_dim, device=device, dtype=mu_t.dtype)
        z_np = z_t.detach().cpu().numpy().astype(np.float32)
        mu_np = mu_t.detach().cpu().numpy().astype(np.float32).reshape(1, -1)
        sigma_np = std_t.detach().cpu().numpy().astype(np.float32).reshape(1, -1)
        return {
            "z": z_np,
            "mu": np.repeat(mu_np, z_np.shape[0], axis=0),
            "sigma": np.repeat(sigma_np, z_np.shape[0], axis=0),
        }
