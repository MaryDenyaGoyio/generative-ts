import math
from typing import Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import Model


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
    ) -> None:
        super().__init__()
        self.x_dim = x_dim
        self.theta_dim = theta_dim
        self.min_std = float(min_std)
        self.decoder_identity = bool(decoder_identity)
        self.encoder_identity_init = bool(encoder_identity_init)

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

    @staticmethod
    def _make_mlp(input_dim: int, hidden_dims: Iterable[int], output_dim: int) -> nn.Sequential:
        layers: list[nn.Module] = []
        prev = input_dim
        for hidden in hidden_dims:
            layers.append(nn.Linear(prev, hidden))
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
        v: float,
        T: int,
    ) -> None:
        super().__init__()
        self.T = int(T)
        self.raw_length_scale = nn.Parameter(torch.log(torch.tensor(float(length_scale))))
        self.raw_sigma_f = nn.Parameter(torch.log(torch.tensor(float(sigma_f))))
        self.raw_sigma_f.requires_grad_(False)
        self.raw_v = nn.Parameter(torch.log(torch.tensor(float(v))))
        tp = torch.arange(self.T, dtype=torch.float32)
        self.register_buffer("time_points", tp)
        diff = tp[:, None] - tp[None, :]
        self.register_buffer("dist2", diff ** 2)
        self.register_buffer("ones", torch.ones((self.T, self.T), dtype=tp.dtype))

    def forward(self) -> torch.Tensor:
        return self.kernel()

    def kernel(self) -> torch.Tensor:
        ls = torch.exp(self.raw_length_scale) + 1e-6
        base = torch.exp(-0.5 * self.dist2 / (ls ** 2))
        sigma_f = torch.exp(self.raw_sigma_f)
        v = torch.exp(self.raw_v)
        return (sigma_f ** 2) * base + (v ** 2) * self.ones


class GPP_VAE_ts(Model, nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        self.typ = "learned"
        self.supports_forward = False

        cfg = config.copy()
        vae_cfg = cfg.get("vae", {}).copy()
        kernel_cfg = cfg.get("kernel", {}).copy()
        train_tau = cfg.get("tau_train", True)
        learn_v = cfg.get("v_train", cfg.get("v_lr", kernel_cfg.get("v_lr", True)))
        if isinstance(learn_v, (int, float)) and not isinstance(learn_v, bool):
            learn_v = learn_v != 0
        kernel_cfg.pop("v_lr", None)
        optim_cfg = cfg.get("optim", {}).copy()

        self.vae = GPPVAEEncoderDecoder(**vae_cfg)
        self.kernel = RBFConstantKernel(**kernel_cfg)
        if isinstance(train_tau, (int, float)) and not isinstance(train_tau, bool):
            train_tau = train_tau != 0
        self.kernel.raw_length_scale.requires_grad_(bool(train_tau))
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

        self.x_dim = vae_cfg["x_dim"]
        self.theta_dim = vae_cfg["theta_dim"]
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

    def _sanitize_kernel_params(self) -> None:
        with torch.no_grad():
            for p in (self.kernel.raw_length_scale, self.kernel.raw_v):
                if not torch.isfinite(p).all():
                    clean = torch.nan_to_num(p, nan=0.0, posinf=6.0, neginf=-6.0)
                    p.copy_(clean)
                p.clamp_(-20.0, 20.0)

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
        T = kernel.size(0)
        device = kernel.device
        dtype = kernel.dtype

        if obs_idx.numel() == 0:
            theta_mean = torch.zeros(T, self.theta_dim, device=device, dtype=dtype)
            theta_cov = kernel.unsqueeze(0).expand(self.theta_dim, T, T).clone()
            return theta_mean, theta_cov

        eye_obs = torch.eye(obs_idx.numel(), device=device, dtype=dtype)
        K_MM = kernel.index_select(0, obs_idx).index_select(1, obs_idx)
        K_TM = kernel.index_select(1, obs_idx)
        theta_mean_list = []
        theta_cov_list = []
        for d in range(self.theta_dim):
            noise = torch.diag(std_obs[:, d].pow(2))
            cov = K_MM + noise
            alpha, chol = self._solve_psd(cov, mu_obs[:, d].unsqueeze(-1))
            mean_d = K_TM @ alpha
            if self.use_cholesky:
                solve = torch.cholesky_solve(K_TM.transpose(0, 1), chol)
            else:
                solve = torch.linalg.solve(cov + self.posterior_jitter * torch.eye(cov.size(-1), device=device, dtype=dtype), K_TM.transpose(0, 1))
            cov_d = kernel - K_TM @ solve
            cov_d = 0.5 * (cov_d + cov_d.transpose(0, 1))
            cov_d = cov_d + self.posterior_jitter * torch.eye(T, device=device, dtype=dtype)
            theta_mean_list.append(mean_d.squeeze(-1))
            theta_cov_list.append(cov_d)
        theta_mean = torch.stack(theta_mean_list, dim=1)
        theta_cov = torch.stack(theta_cov_list, dim=0)
        return theta_mean, theta_cov

    def _sample_theta(
        self,
        theta_mean: torch.Tensor,
        theta_cov: torch.Tensor,
        n_samples: int,
    ) -> torch.Tensor:
        device = theta_mean.device
        dtype = theta_mean.dtype
        T = theta_mean.size(0)
        theta_samples = torch.zeros(n_samples, T, self.theta_dim, device=device, dtype=dtype)
        for d in range(self.theta_dim):
            chol = self._cov_sqrt(theta_cov[d])
            eps = torch.randn(n_samples, T, device=device, dtype=dtype)
            theta_samples[:, :, d] = theta_mean[:, d] + eps @ chol.transpose(0, 1)
        return theta_samples

    def _log_likelihood(self, y: torch.Tensor, mu_samples: torch.Tensor) -> torch.Tensor:
        sigma = self.sigma_y.to(y.device)
        var = sigma ** 2
        diff = y.unsqueeze(0) - mu_samples
        log_term = math.log(2 * math.pi) + torch.log(var)
        nll = 0.5 * (diff ** 2 / var + log_term)
        return -nll.sum(dim=(1, 2)).mean()

    def _expected_log_qstar(
        self,
        theta_mean: torch.Tensor,
        theta_cov: torch.Tensor,
        mu_obs: torch.Tensor,
        std_obs: torch.Tensor,
    ) -> torch.Tensor:
        log2pi = math.log(2 * math.pi)
        diag = torch.stack(
            [torch.diagonal(cov, dim1=-2, dim2=-1) for cov in theta_cov], dim=0
        ).transpose(0, 1)
        var_q = torch.clamp(diag, min=1e-9)
        diff = theta_mean - mu_obs
        term = (var_q + diff ** 2) / (std_obs ** 2)
        log_sigma2 = 2 * torch.log(std_obs)
        log_q = -0.5 * (log2pi + log_sigma2 + term)
        return log_q.sum()

    def _log_z(self, mu_obs: torch.Tensor, std_obs: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
        log2pi = math.log(2 * math.pi)
        T = kernel.size(0)
        device = kernel.device
        dtype = kernel.dtype
        log_z = torch.tensor(0.0, device=device, dtype=dtype)
        for d in range(self.theta_dim):
            noise = torch.diag(std_obs[:, d].pow(2))
            cov = kernel + noise
            mu_vec = mu_obs[:, d].unsqueeze(-1)
            alpha, chol = self._solve_psd(cov, mu_vec)
            quad = (mu_vec * alpha).sum()
            logdet = self._logdet_psd(cov)
            log_z = log_z + (-0.5 * (quad + logdet + T * log2pi))
        return log_z

    def _prior_entropy(self, kernel: torch.Tensor) -> torch.Tensor:
        if self.ent_mode == "lemma":
            return self._prior_entropy_lemma()
        T = kernel.size(0)
        logdet = self._logdet_psd(kernel)
        const = T * math.log(2 * math.pi * math.e)
        return 0.5 * self.theta_dim * (const + logdet)

    def _prior_entropy_lemma(self) -> torch.Tensor:
        tp = self.kernel.time_points
        diff = tp[:, None] - tp[None, :]
        ls = torch.exp(self.kernel.raw_length_scale) + 1e-6
        base = torch.exp(-0.5 * (diff ** 2) / (ls ** 2))
        sigma_f = torch.exp(self.kernel.raw_sigma_f)
        v = torch.exp(self.kernel.raw_v)
        k0 = (sigma_f ** 2) * base
        k0 = 0.5 * (k0 + k0.transpose(-1, -2))
        k0 = k0.double()
        ones = torch.ones((k0.size(0), 1), device=k0.device, dtype=k0.dtype)
        eye = torch.eye(k0.size(0), device=k0.device, dtype=k0.dtype)

        if not torch.isfinite(k0).all():
            msg = (
                "logdet failed in prior entropy (non-finite K0). "
                f"ls={float(ls.detach().cpu()):.6g} "
                f"sigma_f={float(sigma_f.detach().cpu()):.6g} "
                f"v={float(v.detach().cpu()):.6g} "
                f"k0_min={float(k0.min().detach().cpu()):.6g} "
                f"k0_max={float(k0.max().detach().cpu()):.6g}"
            )
            raise RuntimeError(msg)

        adj = float(self.posterior_jitter)
        mat_j = k0 + adj * eye
        sign, logdet_k0 = torch.linalg.slogdet(mat_j)
        if torch.all(sign > 0) and torch.isfinite(logdet_k0):
            try:
                sol = torch.linalg.solve(mat_j, ones)
            except RuntimeError:
                sol = torch.linalg.pinv(mat_j) @ ones
        else:
            try:
                eigvals = torch.linalg.eigvalsh(mat_j)
            except RuntimeError:
                eigvals = torch.linalg.eigvalsh(mat_j.cpu()).to(mat_j.device)
            if not torch.isfinite(eigvals).all():
                eigvals = torch.linalg.svdvals(mat_j.cpu()).to(mat_j.device)
            eigvals = torch.clamp(eigvals, min=adj)
            logdet_k0 = torch.log(eigvals).sum()
            sol = torch.linalg.pinv(mat_j) @ ones

        quad = (ones * sol).sum()
        logdet = logdet_k0 + torch.log1p((v ** 2) * quad)
        const = k0.size(0) * math.log(2 * math.pi * math.e)
        return 0.5 * self.theta_dim * (const + logdet).to(self.kernel.raw_length_scale.dtype)

    def fit_epoch(self, loader, beta: float = 1.0, debug_epoch: int | None = None):
        del beta
        device = next(self.parameters()).device
        total_loss = total_recon = total_kld = total_logz = total_qstar = total_ent = 0.0
        num_batches = 0
        debug_this = self.debug_stats and debug_epoch is not None and debug_epoch % self.debug_every == 0
        for batch in loader:
            data = batch[0] if isinstance(batch, (tuple, list)) else batch
            y = data.to(device)
            if y.dim() == 2:
                y = y.unsqueeze(-1)

            kernel = self.kernel()
            with torch.no_grad():
                self.kernel_debug_info = {
                    "length_scale": float(torch.exp(torch.nan_to_num(self.kernel.raw_length_scale)).cpu().item()),
                    "v": float(torch.exp(torch.nan_to_num(self.kernel.raw_v)).cpu().item()),
                }

            ent_term = (
                self.ent_lambda * self._prior_entropy(kernel)
                if self.ent_lambda != 0.0
                else torch.tensor(0.0, device=device)
            )
            mu_star, std_star = self.vae.encode(y)
            batch_loss = torch.tensor(0.0, device=device)
            batch_recon = torch.tensor(0.0, device=device)
            batch_qstar = torch.tensor(0.0, device=device)
            batch_logz = torch.tensor(0.0, device=device)
            obs_idx = torch.arange(y.size(1), device=device, dtype=torch.long)
            for b in range(y.size(0)):
                mu_obs = mu_star[b]
                std_obs = std_star[b]
                theta_mean, theta_cov = self._posterior_from_encoder(mu_obs, std_obs, obs_idx, kernel)
                theta_samples = self._sample_theta(theta_mean, theta_cov, self.train_samples)
                mu_samples = self.vae.decode(theta_samples)
                recon_log = self._log_likelihood(y[b], mu_samples)
                qstar_log = self._expected_log_qstar(theta_mean, theta_cov, mu_obs, std_obs)
                log_z = self._log_z(mu_obs, std_obs, kernel)
                kld_val = -qstar_log - log_z
                if (debug_this and num_batches == 0 and b == 0) or kld_val.item() < self.debug_kld_threshold:
                    diag = torch.stack([torch.diagonal(cov, 0) for cov in theta_cov], dim=0)
                    sigma_val = float(self.sigma_y.detach().cpu().item())
                    print(
                        "[GPP_VAE debug]"
                        f" epoch={debug_epoch}"
                        f" sigma_y={sigma_val:.4f}"
                        f" ls={float(torch.exp(self.kernel.raw_length_scale)):.4f}"
                        f" v={float(torch.exp(self.kernel.raw_v)):.4f}"
                        f" mu_obs(mean={mu_obs.mean().item():.4f}, std={mu_obs.std().item():.4f})"
                        f" std_obs(mean={std_obs.mean().item():.4f}, max={std_obs.max().item():.4f})"
                        f" theta_mean(mean={theta_mean.mean().item():.4f}, std={theta_mean.std().item():.4f})"
                        f" theta_var(min={diag.min().item():.4e}, max={diag.max().item():.4e})"
                        f" qstar={qstar_log.item():.4f}"
                        f" logZ={log_z.item():.4f}"
                        f" kld={kld_val.item():.4f}"
                    )
                loss = -(recon_log - qstar_log + log_z)
                batch_loss = batch_loss + loss
                batch_recon = batch_recon + (-recon_log)
                batch_qstar = batch_qstar + (-qstar_log)
                batch_logz = batch_logz + log_z

            batch_loss = batch_loss / y.size(0) + ent_term
            batch_recon = batch_recon / y.size(0)
            batch_qstar = batch_qstar / y.size(0)
            batch_logz = batch_logz / y.size(0)
            batch_kld = -batch_qstar - batch_logz

            self.optimizer.zero_grad()
            batch_loss.backward()
            if self.debug_kernel_trace:
                def _fmt(x):
                    return "None" if x is None else f"{float(x.detach().cpu().item()):.6g}"
                print(
                    "[GPP_VAE trace]"
                    f" epoch={-1 if debug_epoch is None else debug_epoch}"
                    f" batch={num_batches}"
                    f" loss={float(batch_loss.detach().cpu().item()):.6g}"
                    f" raw_ls={_fmt(self.kernel.raw_length_scale)}"
                    f" raw_v={_fmt(self.kernel.raw_v)}"
                    f" raw_sigma_y={_fmt(self.raw_sigma_y)}"
                    f" grad_ls={_fmt(self.kernel.raw_length_scale.grad)}"
                    f" grad_v={_fmt(self.kernel.raw_v.grad)}"
                    f" grad_sigma_y={_fmt(self.raw_sigma_y.grad)}"
                , flush=True)
            self.optimizer.step()
            self._sanitize_kernel_params()

            total_loss += float(batch_loss.detach().cpu())
            total_recon += float(batch_recon.detach().cpu())
            total_kld += float(batch_kld.detach().cpu())
            total_logz += float(batch_logz.detach().cpu())
            total_qstar += float(batch_qstar.detach().cpu())
            total_ent += float(ent_term.detach().cpu())
            num_batches += 1

        if num_batches == 0:
            return {}

        scale = 1.0 / num_batches
        return {
            "total_loss": torch.tensor(total_loss * scale, dtype=torch.float32, device=device),
            "nll_loss": torch.tensor(total_recon * scale, dtype=torch.float32, device=device),
            "kld_loss": torch.tensor(total_kld * scale, dtype=torch.float32, device=device),
            "ent_loss": torch.tensor(total_ent * scale, dtype=torch.float32, device=device),
            "qstar_term": torch.tensor(total_qstar * scale, dtype=torch.float32, device=device),
            "logz_term": torch.tensor(total_logz * scale, dtype=torch.float32, device=device),
        }

    @torch.no_grad()
    def posterior(self, y_given, T: int, N: int, mask=None, verbose: int = 0):
        del verbose
        device = next(self.parameters()).device
        _, y_obs, obs_idx = self._parse_observations(y_given, T, mask)
        kernel = self.kernel()
        if kernel.size(0) != T:
            raise ValueError(f"Kernel length {kernel.size(0)} != requested T {T}")

        mu_obs, std_obs = self.vae.encode(y_obs)
        mu_obs = mu_obs.to(device)
        std_obs = std_obs.to(device)

        theta_mean, theta_cov = self._posterior_from_encoder(mu_obs, std_obs, obs_idx, kernel)
        theta_samples = self._sample_theta(theta_mean, theta_cov, int(N))

        mu_samples = self.vae.decode(theta_samples)
        mu_mean = mu_samples.mean(dim=0)
        mu_std = mu_samples.std(dim=0, unbiased=False)

        sigma = self.sigma_y.to(device)
        y_samples = mu_samples + sigma * torch.randn_like(mu_samples)
        total_std = torch.sqrt(mu_std ** 2 + sigma ** 2)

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

    def sample_z_t(self, y_obs, target_t: int, mask=None, n_samples: int = 1) -> torch.Tensor:
        if mask is None:
            obs_prefix = y_obs[: target_t + 1]
        else:
            obs_prefix = y_obs
        full_T = int(getattr(self.kernel, "T", target_t + 1))
        post = self.posterior(obs_prefix, T=full_T, N=n_samples, mask=mask)
        return torch.from_numpy(post["z_samples"][:, target_t]).to(torch.float32)
