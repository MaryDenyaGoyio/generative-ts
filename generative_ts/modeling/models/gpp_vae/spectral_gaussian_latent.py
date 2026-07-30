from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from generative_ts.modeling.models.gpp_vae import LowRankSpectralMultiOutputKernel


class SpectralGaussianLatentModel(nn.Module):
    """Learned spectral GP prior with direct Gaussian observations.

    This diagnostic model removes the VAE decoder/inference-network ambiguity:
    y_t = theta_t + eps_t, eps_t ~ N(0, sigma^2). The kernel is trained by the
    exact GP marginal likelihood, so kernel recovery can be checked directly.
    """

    def __init__(
        self,
        *,
        horizon: int,
        rank: int = 3,
        num_frequencies: int = 64,
        obs_std_init: float = 0.5,
        learn_obs_std: bool = True,
        kernel_residual_std: float = 1e-3,
        kernel_loading_scale: float = 1.0,
        kernel_bandwidth_scale: float = 1.0,
        learn_kernel_bandwidth_scale: bool = True,
        frequency_grid: str = "log",
        posterior_jitter: float = 1e-6,
        lambda_spec: float = 1e-5,
        lambda_loading: float = 1e-6,
        lambda_residual: float = 1e-6,
    ) -> None:
        super().__init__()
        self.horizon = int(horizon)
        self.posterior_jitter = float(posterior_jitter)
        self.lambda_spec = float(lambda_spec)
        self.lambda_loading = float(lambda_loading)
        self.lambda_residual = float(lambda_residual)
        self.kernel = LowRankSpectralMultiOutputKernel(
            T=self.horizon,
            theta_dim=1,
            rank=int(rank),
            num_frequencies=int(num_frequencies),
            residual_std=float(kernel_residual_std),
            loading_scale=float(kernel_loading_scale),
            bandwidth_scale=float(kernel_bandwidth_scale),
            learn_bandwidth_scale=bool(learn_kernel_bandwidth_scale),
            frequency_grid=str(frequency_grid),
        )
        raw = torch.log(torch.expm1(torch.tensor(float(obs_std_init), dtype=torch.float32)))
        self.raw_obs_std = nn.Parameter(raw)
        self.raw_obs_std.requires_grad_(bool(learn_obs_std))
        self._cached_eval_kernel: torch.Tensor | None = None
        self._cached_eval_kernel_key: tuple[str, torch.dtype] | None = None

    @property
    def obs_std(self) -> torch.Tensor:
        return F.softplus(self.raw_obs_std) + 1e-6

    def clear_inference_cache(self) -> None:
        self._cached_eval_kernel = None
        self._cached_eval_kernel_key = None

    def train(self, mode: bool = True) -> SpectralGaussianLatentModel:
        if mode:
            self.clear_inference_cache()
        return super().train(mode)

    @staticmethod
    def _stable_cholesky(matrix: torch.Tensor, jitter: float = 1e-6) -> torch.Tensor:
        size = matrix.size(-1)
        eye = torch.eye(size, device=matrix.device, dtype=matrix.dtype)
        sym = 0.5 * (matrix + matrix.transpose(-1, -2))
        adj = float(jitter)
        for _ in range(7):
            chol, info = torch.linalg.cholesky_ex(sym + adj * eye)
            if torch.all(info == 0):
                return chol
            adj *= 10.0
        eigvals, eigvecs = torch.linalg.eigh(sym.double())
        eigvals = torch.clamp(eigvals, min=adj)
        repaired = (eigvecs * eigvals.unsqueeze(-2)) @ eigvecs.transpose(-1, -2)
        return torch.linalg.cholesky(repaired + adj * eye.double()).to(matrix.dtype)

    def prior_covariance(self, *, dtype: torch.dtype = torch.float64) -> torch.Tensor:
        return self.kernel().reshape(self.horizon, self.horizon).to(dtype=dtype)

    def _inference_kernel(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (str(device), dtype)
        if self._cached_eval_kernel is None or self._cached_eval_kernel_key != key:
            self._cached_eval_kernel = self.prior_covariance(dtype=dtype).detach().to(device=device)
            self._cached_eval_kernel_key = key
        return self._cached_eval_kernel

    def negative_log_likelihood(self, y: torch.Tensor) -> dict[str, torch.Tensor]:
        device = next(self.parameters()).device
        y = y.to(device=device, dtype=torch.float64)
        if y.dim() == 1:
            y = y.unsqueeze(0)
        if y.size(1) != self.horizon:
            raise ValueError(f"y horizon {y.size(1)} != model horizon {self.horizon}")
        k = self.prior_covariance(dtype=torch.float64).to(device=device)
        eye = torch.eye(self.horizon, device=device, dtype=torch.float64)
        cov = k + (self.obs_std.to(dtype=torch.float64) ** 2 + self.posterior_jitter) * eye
        chol = self._stable_cholesky(cov, jitter=self.posterior_jitter)
        rhs = y.unsqueeze(-1)
        alpha = torch.cholesky_solve(rhs, chol).squeeze(-1)
        quad = (y * alpha).sum(dim=-1)
        logdet = 2.0 * torch.log(torch.diagonal(chol)).sum()
        nll = 0.5 * (quad + logdet + self.horizon * math.log(2.0 * math.pi)).mean()
        reg = self.kernel.regularization(self.lambda_spec, self.lambda_loading, self.lambda_residual).to(dtype=torch.float64)
        total = nll + reg
        return {"total_loss": total, "nll_loss": nll.detach(), "kernel_reg_loss": reg.detach()}

    def sanitize_parameters(self) -> None:
        self.kernel.sanitize_parameters()
        with torch.no_grad():
            if not torch.isfinite(self.raw_obs_std).all():
                self.raw_obs_std.copy_(torch.nan_to_num(self.raw_obs_std, nan=0.0, posinf=6.0, neginf=-6.0))
            self.raw_obs_std.clamp_(-12.0, 6.0)

    @torch.no_grad()
    def debug_info(self) -> dict[str, float]:
        info = self.kernel.debug_info()
        out = {f"kernel_{k}": float(v) for k, v in info.items() if k != "kernel_type"}
        out["obs_std"] = float(self.obs_std.detach().cpu())
        out["bandwidth_scale"] = float(torch.exp(self.kernel.raw_bandwidth_scale).detach().cpu())
        return out


class SpectralGaussianLatentTSAgent:
    """Thompson sampler for r_t(a) = intercept_a + slope_a * theta_t + noise."""

    def __init__(
        self,
        model: SpectralGaussianLatentModel,
        *,
        slopes: np.ndarray,
        intercepts: np.ndarray | None = None,
        seed: int = 0,
    ) -> None:
        self.model = model
        self.rng = np.random.default_rng(int(seed))
        self.device = next(model.parameters()).device
        self.dtype = torch.float64
        self.slopes = np.asarray(slopes, dtype=float)
        self.intercepts = np.zeros_like(self.slopes) if intercepts is None else np.asarray(intercepts, dtype=float)
        self.posterior_mean = torch.zeros(model.horizon, device=self.device, dtype=self.dtype)
        self.posterior_cov = model._inference_kernel(self.device, self.dtype).clone()

    @torch.no_grad()
    def select(self, t: int) -> int:
        idx = int(t)
        var = torch.clamp(self.posterior_cov[idx, idx], min=self.model.posterior_jitter)
        theta = float(self.posterior_mean[idx].detach().cpu()) + math.sqrt(float(var.detach().cpu())) * float(self.rng.normal())
        values = self.intercepts + self.slopes * theta
        return int(np.argmax(values))

    @torch.no_grad()
    def update(self, t: int, action: int, reward: float) -> None:
        slope = float(self.slopes[int(action)])
        if abs(slope) < 1e-12:
            return
        obs = (float(reward) - float(self.intercepts[int(action)])) / slope
        obs_var = float(self.model.obs_std.detach().cpu()) ** 2 / (slope**2)
        idx = int(t)
        p_xo = self.posterior_cov[:, idx]
        s = self.posterior_cov[idx, idx] + obs_var
        gain = p_xo / torch.clamp(s, min=self.model.posterior_jitter)
        innovation = torch.tensor(obs, device=self.device, dtype=self.dtype) - self.posterior_mean[idx]
        self.posterior_mean = self.posterior_mean + gain * innovation
        self.posterior_cov = self.posterior_cov - torch.outer(gain, p_xo)
        self.posterior_cov = 0.5 * (self.posterior_cov + self.posterior_cov.transpose(0, 1))
