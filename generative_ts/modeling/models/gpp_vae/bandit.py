from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from generative_ts.modeling.models.gpp_vae import LowRankSpectralMultiOutputKernel


def _make_mlp(input_dim: int, hidden_dims: Iterable[int], output_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = int(input_dim)
    for hidden in hidden_dims:
        layers.append(nn.Linear(prev, int(hidden)))
        layers.append(nn.Tanh())
        prev = int(hidden)
    layers.append(nn.Linear(prev, int(output_dim)))
    return nn.Sequential(*layers)


class SpectralGPPVAEBandit(nn.Module):
    """Action-conditioned GPPVAE with a learned low-rank spectral GP prior.

    Offline observations are tuples (selected arm feature, selected reward).
    The site network maps each tuple to a Gaussian site for z_t. The decoder
    maps (z_t, arm feature) to a reward mean.
    """

    def __init__(
        self,
        *,
        horizon: int,
        feature_dim: int,
        latent_dim: int = 3,
        rank: int = 2,
        num_frequencies: int = 24,
        site_hidden_dims: Iterable[int] = (32, 32),
        decoder_hidden_dims: Iterable[int] = (32, 32),
        min_site_std: float = 0.05,
        reward_std_init: float = 0.5,
        posterior_jitter: float = 1e-5,
        kernel_residual_std: float = 0.05,
        kernel_loading_scale: float = 0.4,
        kernel_bandwidth_scale: float = 1.0,
        learn_kernel_bandwidth_scale: bool = True,
        frequency_grid: str = "log",
        lambda_spec: float = 1e-3,
        lambda_loading: float = 1e-4,
        lambda_residual: float = 1e-4,
    ) -> None:
        super().__init__()
        self.horizon = int(horizon)
        self.feature_dim = int(feature_dim)
        self.latent_dim = int(latent_dim)
        self.min_site_std = float(min_site_std)
        self.posterior_jitter = float(posterior_jitter)
        self.lambda_spec = float(lambda_spec)
        self.lambda_loading = float(lambda_loading)
        self.lambda_residual = float(lambda_residual)
        self.kernel = LowRankSpectralMultiOutputKernel(
            T=self.horizon,
            theta_dim=self.latent_dim,
            rank=int(rank),
            num_frequencies=int(num_frequencies),
            residual_std=float(kernel_residual_std),
            loading_scale=float(kernel_loading_scale),
            bandwidth_scale=float(kernel_bandwidth_scale),
            learn_bandwidth_scale=bool(learn_kernel_bandwidth_scale),
            frequency_grid=str(frequency_grid),
        )
        self.site_net = _make_mlp(self.feature_dim + 1, site_hidden_dims, 2 * self.latent_dim)
        self.decoder = _make_mlp(self.feature_dim + self.latent_dim, decoder_hidden_dims, 1)
        raw_sigma = torch.log(torch.expm1(torch.tensor(float(reward_std_init), dtype=torch.float32)))
        self.raw_reward_std = nn.Parameter(raw_sigma)
        self._cached_eval_kernel: torch.Tensor | None = None
        self._cached_eval_kernel_key: tuple[str, torch.dtype] | None = None

    @property
    def reward_std(self) -> torch.Tensor:
        return F.softplus(self.raw_reward_std) + 1e-6

    def clear_inference_cache(self) -> None:
        self._cached_eval_kernel = None
        self._cached_eval_kernel_key = None

    def train(self, mode: bool = True) -> SpectralGPPVAEBandit:
        if mode:
            self.clear_inference_cache()
        return super().train(mode)

    def _inference_kernel(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (str(device), dtype)
        if self._cached_eval_kernel is None or self._cached_eval_kernel_key != key:
            self._cached_eval_kernel = self.kernel().detach().to(device=device, dtype=dtype)
            self._cached_eval_kernel_key = key
        return self._cached_eval_kernel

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

    def _solve_psd(self, cov: torch.Tensor, rhs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        chol = self._stable_cholesky(cov, jitter=self.posterior_jitter)
        return torch.cholesky_solve(rhs, chol), chol

    def _logdet_psd(self, cov: torch.Tensor) -> torch.Tensor:
        chol = self._stable_cholesky(cov, jitter=self.posterior_jitter)
        return 2.0 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(dim=-1)

    def encode_sites(self, features: torch.Tensor, rewards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if rewards.dim() == features.dim() - 1:
            rewards = rewards.unsqueeze(-1)
        inp = torch.cat([features, rewards], dim=-1)
        stats = self.site_net(inp)
        mu, raw_std = stats.split(self.latent_dim, dim=-1)
        std = F.softplus(raw_std) + self.min_site_std
        return mu, std

    def posterior_from_sites(
        self,
        site_mu: torch.Tensor,
        site_std: torch.Tensor,
        obs_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = site_mu.device
        dtype = torch.float64
        K = self.kernel().to(device=device, dtype=dtype)
        batch = site_mu.size(0)
        T = self.horizon
        D = self.latent_dim
        N = T * D
        obs_idx = obs_idx.to(device=device, dtype=torch.long)
        if obs_idx.numel() == 0:
            mean = torch.zeros(batch, T, D, device=device, dtype=dtype)
            cov = K.unsqueeze(0).expand(batch, N, N).clone()
            return mean, cov

        dim_idx = torch.arange(D, device=device, dtype=torch.long)
        obs_flat_idx = (obs_idx[:, None] * D + dim_idx[None, :]).reshape(-1)
        M = obs_flat_idx.numel()
        K_MM = K.index_select(0, obs_flat_idx).index_select(1, obs_flat_idx)
        K_NM = K.index_select(1, obs_flat_idx)
        mu_flat = site_mu.to(dtype=dtype).reshape(batch, M, 1)
        noise_diag = site_std.to(dtype=dtype).reshape(batch, M).pow(2)
        cov_obs = K_MM.unsqueeze(0) + torch.diag_embed(noise_diag)
        alpha, chol = self._solve_psd(cov_obs, mu_flat)
        mean_flat = torch.bmm(K_NM.unsqueeze(0).expand(batch, -1, -1), alpha).squeeze(-1)
        K_MN = K_NM.transpose(0, 1).unsqueeze(0).expand(batch, -1, -1)
        solve = torch.cholesky_solve(K_MN, chol)
        cov = K.unsqueeze(0).expand(batch, -1, -1) - torch.bmm(K_NM.unsqueeze(0).expand(batch, -1, -1), solve)
        eye = torch.eye(N, device=device, dtype=dtype)
        cov = 0.5 * (cov + cov.transpose(-1, -2)) + self.posterior_jitter * eye
        return mean_flat.reshape(batch, T, D), cov

    @torch.no_grad()
    def posterior_target_from_sites(
        self,
        site_mu: torch.Tensor,
        site_std: torch.Tensor,
        obs_idx: torch.Tensor,
        target_t: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = site_mu.device
        dtype = torch.float64
        K = self._inference_kernel(device, dtype)
        batch = site_mu.size(0)
        D = self.latent_dim
        obs_idx = obs_idx.to(device=device, dtype=torch.long)
        target_t = int(target_t)
        target_flat_idx = target_t * D + torch.arange(D, device=device, dtype=torch.long)
        K_TT = K.index_select(0, target_flat_idx).index_select(1, target_flat_idx)
        if obs_idx.numel() == 0:
            mean = torch.zeros(batch, D, device=device, dtype=dtype)
            cov = K_TT.unsqueeze(0).expand(batch, D, D).clone()
            return mean, cov

        dim_idx = torch.arange(D, device=device, dtype=torch.long)
        obs_flat_idx = (obs_idx[:, None] * D + dim_idx[None, :]).reshape(-1)
        M = obs_flat_idx.numel()
        K_MM = K.index_select(0, obs_flat_idx).index_select(1, obs_flat_idx)
        K_TM = K.index_select(0, target_flat_idx).index_select(1, obs_flat_idx)
        mu_flat = site_mu.to(dtype=dtype).reshape(batch, M, 1)
        noise_diag = site_std.to(dtype=dtype).reshape(batch, M).pow(2)
        cov_obs = K_MM.unsqueeze(0) + torch.diag_embed(noise_diag)
        alpha, chol = self._solve_psd(cov_obs, mu_flat)
        mean = torch.bmm(K_TM.unsqueeze(0).expand(batch, -1, -1), alpha).squeeze(-1)
        K_MT = K_TM.transpose(0, 1).unsqueeze(0).expand(batch, -1, -1)
        solve = torch.cholesky_solve(K_MT, chol)
        cov = K_TT.unsqueeze(0).expand(batch, -1, -1) - torch.bmm(K_TM.unsqueeze(0).expand(batch, -1, -1), solve)
        eye = torch.eye(D, device=device, dtype=dtype)
        cov = 0.5 * (cov + cov.transpose(-1, -2)) + self.posterior_jitter * eye
        return mean, cov

    def _sample_z(self, mean: torch.Tensor, cov: torch.Tensor, n_samples: int) -> torch.Tensor:
        batch, T, D = mean.shape
        N = T * D
        chol = self._stable_cholesky(cov, jitter=self.posterior_jitter)
        eps = torch.randn(batch, int(n_samples), N, device=mean.device, dtype=mean.dtype)
        samples = torch.bmm(eps, chol.transpose(-1, -2)) + mean.reshape(batch, 1, N)
        return samples.reshape(batch, int(n_samples), T, D)

    def decode_reward(self, z: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        while features.dim() < z.dim():
            features = features.unsqueeze(1)
        features = features.expand(*z.shape[:-1], self.feature_dim)
        inp = torch.cat([z.to(dtype=features.dtype), features], dim=-1)
        return self.decoder(inp).squeeze(-1)

    def loss(self, features: torch.Tensor, actions: torch.Tensor, rewards: torch.Tensor, n_samples: int = 1) -> dict[str, torch.Tensor]:
        del actions
        device = next(self.parameters()).device
        features = features.to(device)
        rewards = rewards.to(device)
        batch, T, _ = features.shape
        if T != self.horizon:
            raise ValueError(f"features horizon {T} != model horizon {self.horizon}")
        obs_idx = torch.arange(T, device=device, dtype=torch.long)
        site_mu, site_std = self.encode_sites(features, rewards)
        q_mean, q_cov = self.posterior_from_sites(site_mu, site_std, obs_idx)
        z = self._sample_z(q_mean, q_cov, int(n_samples)).to(dtype=features.dtype)
        pred = self.decode_reward(z, features)
        sigma = self.reward_std.to(device)
        nll = 0.5 * (((rewards.unsqueeze(1) - pred) / sigma) ** 2 + 2.0 * torch.log(sigma) + math.log(2.0 * math.pi))
        recon = nll.sum(dim=-1).mean()
        kl = self._kl_to_prior(q_mean, q_cov)
        reg = self.kernel.regularization(self.lambda_spec, self.lambda_loading, self.lambda_residual)
        total = recon + kl + reg
        return {"total_loss": total, "nll_loss": recon.detach(), "kld_loss": kl.detach(), "kernel_reg_loss": reg.detach()}

    def _kl_to_prior(self, mean: torch.Tensor, cov: torch.Tensor) -> torch.Tensor:
        batch, T, D = mean.shape
        N = T * D
        K = self.kernel().to(device=mean.device, dtype=torch.float64)
        eye = torch.eye(N, device=mean.device, dtype=torch.float64)
        K = 0.5 * (K + K.T) + self.posterior_jitter * eye
        K_inv, _ = self._solve_psd(K, eye)
        logdet_k = self._logdet_psd(K)
        mean_flat = mean.reshape(batch, N)
        tr = torch.einsum("ij,bij->b", K_inv, cov)
        quad = torch.einsum("bi,ij,bj->b", mean_flat, K_inv, mean_flat)
        logdet_q = self._logdet_psd(cov)
        kl = 0.5 * (tr + quad - N + logdet_k - logdet_q)
        return torch.clamp(kl, min=0.0).mean().to(dtype=mean.dtype)

    @torch.no_grad()
    def sample_action_values_from_sites(
        self,
        *,
        all_features_t: np.ndarray,
        site_mu: torch.Tensor,
        site_std: torch.Tensor,
        obs_idx: np.ndarray,
        target_t: int,
        n_samples: int = 1,
    ) -> np.ndarray:
        device = next(self.parameters()).device
        idx_t = torch.as_tensor(obs_idx, dtype=torch.long, device=device)
        if site_mu.dim() == 2:
            site_mu = site_mu.unsqueeze(0)
        if site_std.dim() == 2:
            site_std = site_std.unsqueeze(0)
        site_mu = site_mu.to(device=device)
        site_std = site_std.to(device=device)
        q_mean_t, q_cov_t = self.posterior_target_from_sites(site_mu, site_std, idx_t, int(target_t))
        D = self.latent_dim
        chol = self._stable_cholesky(q_cov_t[0], jitter=self.posterior_jitter)
        eps = torch.randn(int(n_samples), D, device=device, dtype=q_mean_t.dtype)
        z_t = q_mean_t[0].unsqueeze(0) + eps @ chol.transpose(-1, -2)
        arm_features = torch.as_tensor(all_features_t, dtype=torch.float32, device=device)
        z_rep = z_t.to(dtype=torch.float32).unsqueeze(1).expand(-1, arm_features.size(0), -1)
        arm_rep = arm_features.unsqueeze(0).expand(z_rep.size(0), -1, -1)
        pred = self.decode_reward(z_rep, arm_rep)
        return pred.detach().cpu().numpy().astype(np.float32, copy=False)

    @torch.no_grad()
    def sample_action_values(
        self,
        *,
        all_features_t: np.ndarray,
        obs_features: np.ndarray,
        obs_rewards: np.ndarray,
        obs_idx: np.ndarray,
        target_t: int,
        n_samples: int = 1,
    ) -> np.ndarray:
        device = next(self.parameters()).device
        if len(obs_idx) == 0:
            site_mu = torch.empty(1, 0, self.latent_dim, device=device)
            site_std = torch.empty(1, 0, self.latent_dim, device=device)
        else:
            feat = torch.as_tensor(obs_features, dtype=torch.float32, device=device).unsqueeze(0)
            rew = torch.as_tensor(obs_rewards, dtype=torch.float32, device=device).reshape(1, -1)
            site_mu, site_std = self.encode_sites(feat, rew)
        return self.sample_action_values_from_sites(
            all_features_t=all_features_t,
            site_mu=site_mu,
            site_std=site_std,
            obs_idx=obs_idx,
            target_t=target_t,
            n_samples=n_samples,
        )


class SpectralGPPVAETSAgent:
    def __init__(self, model: SpectralGPPVAEBandit, seed: int = 0, n_samples: int = 1) -> None:
        self.model = model
        self.rng = np.random.default_rng(int(seed))
        self.n_samples = int(n_samples)
        self.device = next(model.parameters()).device
        self.dtype = torch.float64
        self.latent_dim = int(model.latent_dim)
        self.posterior_mean = torch.zeros(model.horizon * model.latent_dim, device=self.device, dtype=self.dtype)
        self.posterior_cov = model._inference_kernel(self.device, self.dtype).clone()

    @torch.no_grad()
    def select(self, t: int, all_features_t: np.ndarray) -> int:
        idx = int(t) * self.latent_dim + torch.arange(self.latent_dim, device=self.device, dtype=torch.long)
        mean_t = self.posterior_mean.index_select(0, idx)
        cov_t = self.posterior_cov.index_select(0, idx).index_select(1, idx)
        chol = self.model._stable_cholesky(cov_t, jitter=self.model.posterior_jitter)
        eps = torch.randn(int(self.n_samples), self.latent_dim, device=self.device, dtype=self.dtype)
        z_t = mean_t.unsqueeze(0) + eps @ chol.transpose(-1, -2)
        arm_features = torch.as_tensor(np.asarray(all_features_t, dtype=np.float32), dtype=torch.float32, device=self.device)
        z_rep = z_t.to(dtype=torch.float32).unsqueeze(1).expand(-1, arm_features.size(0), -1)
        arm_rep = arm_features.unsqueeze(0).expand(z_rep.size(0), -1, -1)
        values = self.model.decode_reward(z_rep, arm_rep).detach().cpu().numpy()
        draw = values[int(self.rng.integers(values.shape[0]))]
        return int(np.argmax(draw))

    @torch.no_grad()
    def update(self, t: int, action_features: np.ndarray, reward: float) -> None:
        feat = torch.as_tensor(action_features, dtype=torch.float32, device=self.device).reshape(1, 1, -1)
        rew = torch.tensor([[float(reward)]], dtype=torch.float32, device=self.device)
        site_mu, site_std = self.model.encode_sites(feat, rew)
        y = site_mu.reshape(self.latent_dim).to(dtype=self.dtype)
        noise_var = site_std.reshape(self.latent_dim).to(dtype=self.dtype).pow(2)
        idx = int(t) * self.latent_dim + torch.arange(self.latent_dim, device=self.device, dtype=torch.long)
        p_xo = self.posterior_cov.index_select(1, idx)
        p_oo = self.posterior_cov.index_select(0, idx).index_select(1, idx)
        s = p_oo + torch.diag(noise_var)
        chol = self.model._stable_cholesky(s, jitter=self.model.posterior_jitter)
        innovation = y - self.posterior_mean.index_select(0, idx)
        gain_t = torch.cholesky_solve(p_xo.transpose(0, 1), chol).transpose(0, 1)
        self.posterior_mean = self.posterior_mean + gain_t @ innovation
        self.posterior_cov = self.posterior_cov - gain_t @ p_xo.transpose(0, 1)
        self.posterior_cov = 0.5 * (self.posterior_cov + self.posterior_cov.transpose(0, 1))
