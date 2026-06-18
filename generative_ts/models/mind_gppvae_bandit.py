from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _mlp(in_dim: int, hidden_dims: list[int], out_dim: int, dropout: float = 0.0) -> nn.Sequential:
    dims = [in_dim] + list(hidden_dims)
    layers: list[nn.Module] = []
    for src, dst in zip(dims[:-1], dims[1:]):
        layers.append(nn.Linear(src, dst))
        layers.append(nn.LayerNorm(dst))
        layers.append(nn.GELU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(dims[-1], out_dim))
    return nn.Sequential(*layers)


def _stable_cholesky(matrix: torch.Tensor, jitter: float = 1e-6) -> torch.Tensor:
    size = matrix.size(-1)
    eye = torch.eye(size, device=matrix.device, dtype=matrix.dtype)
    sym = 0.5 * (matrix + matrix.transpose(-1, -2))
    jitters = [0.0]
    cur_jitter = float(jitter)
    for _ in range(6):
        jitters.append(cur_jitter)
        cur_jitter *= 10.0
    for cur_jitter in jitters:
        chol, info = torch.linalg.cholesky_ex(sym + cur_jitter * eye)
        if torch.all(info == 0):
            return chol
    raise RuntimeError("stable_cholesky failed")


def _batched_logdet_psd(matrix: torch.Tensor, jitter: float = 1e-6) -> torch.Tensor:
    if matrix.dim() == 2:
        chol = _stable_cholesky(matrix, jitter=jitter)
        return 2.0 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(dim=-1)
    values = []
    for idx in range(matrix.shape[0]):
        chol = _stable_cholesky(matrix[idx], jitter=jitter)
        values.append(2.0 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(dim=-1))
    return torch.stack(values, dim=0)


@dataclass
class GPTSState:
    site_mean: torch.Tensor
    site_var: torch.Tensor
    timestamps: torch.Tensor
    horizon: int


class MINDGPPVAEBandit(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        latent_dim: int = 8,
        topic_latent_dim: int = 0,
        context_dim: int = 64,
        site_hidden_dim: int = 64,
        reward_hidden_dim: int = 64,
        y_embed_dim: int = 4,
        dropout: float = 0.1,
        init_length_scale: float = 4.0,
        init_sigma_f: float = 1.0,
        num_kernels: int = 3,
        init_length_scales: list[float] | str | None = None,
        kernel_type: str = "matern32",
        use_actual_time: bool = True,
        use_category_gate: bool = False,
        category_feature_start: int = 300,
        num_categories: int = 18,
        site_min_std: float = 5e-2,
        posterior_jitter: float = 1e-5,
        prior_jitter: float = 1e-4,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.global_latent_dim = int(latent_dim)
        self.topic_latent_dim = int(topic_latent_dim)
        self.latent_dim = self.global_latent_dim + self.topic_latent_dim
        self.context_dim = int(context_dim)
        self.site_hidden_dim = int(site_hidden_dim)
        self.reward_hidden_dim = int(reward_hidden_dim)
        self.y_embed_dim = int(y_embed_dim)
        self.num_kernels = max(int(num_kernels), 1)
        self.kernel_type = str(kernel_type)
        self.use_actual_time = bool(use_actual_time)
        self.use_category_gate = bool(use_category_gate)
        self.category_feature_start = int(category_feature_start)
        self.num_categories = int(num_categories)
        self.site_min_std = float(site_min_std)
        self.posterior_jitter = float(posterior_jitter)
        self.prior_jitter = float(prior_jitter)

        self.user_encoder = _mlp(self.feature_dim, [self.context_dim], self.context_dim, dropout=dropout)
        self.article_encoder = _mlp(self.feature_dim, [self.context_dim], self.context_dim, dropout=dropout)

        site_in_dim = (3 * self.context_dim) + self.y_embed_dim
        self.site_encoder = _mlp(site_in_dim, [self.site_hidden_dim, self.site_hidden_dim], 2 * self.latent_dim, dropout=dropout)
        self.latent_context = nn.Linear(self.global_latent_dim, self.context_dim)
        if self.topic_latent_dim > 0:
            self.topic_context = nn.Linear(self.topic_latent_dim, self.context_dim)
            gate_in_dim = self.num_categories if self.use_category_gate else self.context_dim
            self.topic_gate = _mlp(gate_in_dim, [self.context_dim], self.context_dim, dropout=dropout)
        else:
            self.topic_context = None
            self.topic_gate = None
        reward_in_dim = (5 * self.context_dim) + self.global_latent_dim
        if self.topic_latent_dim > 0:
            reward_in_dim += self.topic_latent_dim + (2 * self.context_dim)
        self.reward_head = _mlp(reward_in_dim, [self.reward_hidden_dim, self.reward_hidden_dim], 1, dropout=dropout)
        self.reward_embed = nn.Embedding(2, self.y_embed_dim)

        length_scales = self._init_length_scales(init_length_scale, init_length_scales)
        self.raw_length_scale = nn.Parameter(torch.log(length_scales))
        sigma_init = float(init_sigma_f) / math.sqrt(float(self.num_kernels))
        sigma_init_tensor = torch.full((self.latent_dim, self.num_kernels), sigma_init, dtype=torch.float32)
        self.raw_sigma_f = nn.Parameter(torch.log(sigma_init_tensor))
        init_freq = (2.0 * math.pi / length_scales.clamp_min(1e-4)).clamp_min(1e-4)
        self.raw_spectral_frequency = nn.Parameter(torch.log(torch.expm1(init_freq).clamp_min(1e-8)))

    def _init_length_scales(
        self,
        init_length_scale: float,
        init_length_scales: list[float] | str | None,
    ) -> torch.Tensor:
        if init_length_scales is None:
            if self.num_kernels == 1:
                values = torch.tensor([float(init_length_scale)], dtype=torch.float32)
            else:
                offsets = torch.arange(self.num_kernels, dtype=torch.float32) - float(self.num_kernels - 1) / 2.0
                values = float(init_length_scale) * torch.pow(torch.tensor(2.0, dtype=torch.float32), offsets)
        else:
            if isinstance(init_length_scales, str):
                parsed = [float(part) for part in init_length_scales.split(",") if part.strip()]
            else:
                parsed = [float(value) for value in init_length_scales]
            if len(parsed) == self.num_kernels:
                values = torch.tensor(parsed, dtype=torch.float32)
            elif len(parsed) == self.latent_dim * self.num_kernels:
                values = torch.tensor(parsed, dtype=torch.float32).reshape(self.latent_dim, self.num_kernels)
            else:
                raise ValueError(
                    "expected init_length_scales to contain either "
                    f"{self.num_kernels} shared initial values or "
                    f"{self.latent_dim * self.num_kernels} per-latent values, got {len(parsed)}"
                )
        if values.dim() == 1:
            values = values.unsqueeze(0).expand(self.latent_dim, self.num_kernels).clone()
        return values.clamp_min(1e-4)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @staticmethod
    def _gp_dtype() -> torch.dtype:
        return torch.float64

    def kernel_length_scales(self) -> torch.Tensor:
        return torch.exp(self.raw_length_scale) + 1e-4

    def kernel_sigma_f(self) -> torch.Tensor:
        return torch.exp(self.raw_sigma_f) + 1e-4

    def kernel_spectral_frequency(self) -> torch.Tensor:
        return F.softplus(self.raw_spectral_frequency) + 1e-4

    def _kernel_time_points(
        self,
        horizon: int,
        device: torch.device,
        time_values: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dtype = self._gp_dtype()
        if self.use_actual_time and time_values is not None:
            time_points = time_values.to(device=device, dtype=dtype) / 3600.0
            if time_points.dim() == 1:
                return time_points - time_points[0]
            return time_points - time_points[:, :1]
        return torch.arange(int(horizon), device=device, dtype=dtype)

    def kernel_matrix(
        self,
        horizon: int,
        device: torch.device,
        time_values: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dtype = self._gp_dtype()
        time_points = self._kernel_time_points(horizon, device=device, time_values=time_values)
        if time_points.dim() == 1:
            diff = time_points[:, None] - time_points[None, :]
        else:
            diff = time_points[:, :, None] - time_points[:, None, :]
        length_scale = self.kernel_length_scales().to(dtype=dtype)
        sigma_f = self.kernel_sigma_f().to(dtype=dtype)
        if diff.dim() == 3:
            if self.kernel_type == "matern32":
                scaled = math.sqrt(3.0) * diff.abs().unsqueeze(1).unsqueeze(2) / length_scale[None, :, :, None, None]
                base_kernel = (1.0 + scaled) * torch.exp(-scaled)
            elif self.kernel_type == "rbf":
                base_kernel = torch.exp(
                    -0.5 * diff.pow(2).unsqueeze(1).unsqueeze(2) / length_scale[None, :, :, None, None].pow(2)
                )
            elif self.kernel_type == "spectral":
                bandwidth = (1.0 / length_scale).to(dtype=dtype)
                frequency = self.kernel_spectral_frequency().to(dtype=dtype)
                diff_expanded = diff.unsqueeze(1).unsqueeze(2)
                base_kernel = torch.exp(
                    -0.5 * bandwidth[None, :, :, None, None].pow(2) * diff_expanded.pow(2)
                ) * torch.cos(frequency[None, :, :, None, None] * diff_expanded)
            else:
                raise ValueError(f"unknown kernel_type={self.kernel_type!r}")
            kernel = (sigma_f.pow(2)[None, :, :, None, None] * base_kernel).sum(dim=2)
        else:
            if self.kernel_type == "matern32":
                scaled = math.sqrt(3.0) * diff.abs().unsqueeze(0).unsqueeze(1) / length_scale[:, :, None, None]
                base_kernel = (1.0 + scaled) * torch.exp(-scaled)
            elif self.kernel_type == "rbf":
                base_kernel = torch.exp(
                    -0.5 * diff.pow(2).unsqueeze(0).unsqueeze(1) / length_scale[:, :, None, None].pow(2)
                )
            elif self.kernel_type == "spectral":
                bandwidth = (1.0 / length_scale).to(dtype=dtype)
                frequency = self.kernel_spectral_frequency().to(dtype=dtype)
                diff_expanded = diff.unsqueeze(0).unsqueeze(1)
                base_kernel = torch.exp(
                    -0.5 * bandwidth[:, :, None, None].pow(2) * diff_expanded.pow(2)
                ) * torch.cos(frequency[:, :, None, None] * diff_expanded)
            else:
                raise ValueError(f"unknown kernel_type={self.kernel_type!r}")
            kernel = (sigma_f.pow(2)[:, :, None, None] * base_kernel).sum(dim=1)
        eye = torch.eye(int(horizon), device=device, dtype=kernel.dtype)
        if kernel.dim() == 4:
            eye = eye.unsqueeze(0).unsqueeze(0)
        else:
            eye = eye.unsqueeze(0)
        return kernel + (self.prior_jitter * eye)

    def encode_user(self, user_context: torch.Tensor) -> torch.Tensor:
        return self.user_encoder(user_context)

    def encode_articles(self, candidate_features: torch.Tensor) -> torch.Tensor:
        batch_shape = candidate_features.shape[:-1]
        encoded = self.article_encoder(candidate_features.reshape(-1, candidate_features.shape[-1]))
        return encoded.reshape(*batch_shape, self.context_dim)

    def encode_site(
        self,
        user_enc: torch.Tensor,
        played_article_enc: torch.Tensor,
        reward: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        reward_ids = reward.long().clamp(min=0, max=1)
        reward_emb = self.reward_embed(reward_ids)
        match = user_enc * played_article_enc
        stats = self.site_encoder(torch.cat([user_enc, played_article_enc, match, reward_emb], dim=-1))
        site_mean, raw_site_std = stats.split(self.latent_dim, dim=-1)
        site_std = F.softplus(raw_site_std) + self.site_min_std
        return site_mean, site_std

    def score(
        self,
        user_enc: torch.Tensor,
        article_enc: torch.Tensor,
        latent: torch.Tensor,
        candidate_features: torch.Tensor | None = None,
        candidate_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, num_candidates, _ = article_enc.shape
        user_expand = user_enc.unsqueeze(1).expand(batch_size, num_candidates, self.context_dim)
        global_latent = latent[..., : self.global_latent_dim]
        latent_expand = global_latent.unsqueeze(1).expand(batch_size, num_candidates, self.global_latent_dim)
        user_article_match = user_expand * article_enc
        latent_context = self.latent_context(global_latent).unsqueeze(1).expand(batch_size, num_candidates, self.context_dim)
        article_latent_match = article_enc * latent_context
        user_latent_match = user_expand * latent_context
        reward_inputs = [
            user_expand,
            article_enc,
            user_article_match,
            latent_expand,
            article_latent_match,
            user_latent_match,
        ]
        if self.topic_latent_dim > 0:
            topic_latent = latent[..., self.global_latent_dim :]
            topic_expand = topic_latent.unsqueeze(1).expand(batch_size, num_candidates, self.topic_latent_dim)
            topic_context = self.topic_context(topic_latent).unsqueeze(1).expand(batch_size, num_candidates, self.context_dim)
            if self.use_category_gate and candidate_features is not None:
                start = int(self.category_feature_start)
                stop = start + int(self.num_categories)
                gate_input = candidate_features[..., start:stop]
            else:
                gate_input = article_enc
            topic_gate = torch.sigmoid(self.topic_gate(gate_input))
            article_topic_match = article_enc * topic_context * topic_gate
            user_topic_match = user_expand * topic_context * topic_gate
            reward_inputs.extend([topic_expand, article_topic_match, user_topic_match])
        logits = self.reward_head(
            torch.cat(reward_inputs, dim=-1)
        ).squeeze(-1)
        if candidate_mask is not None:
            logits = logits.masked_fill(~candidate_mask, -1e9)
        return logits

    def exact_posterior(
        self,
        site_mean: torch.Tensor,
        site_std: torch.Tensor,
        time_values: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, horizon, latent_dim = site_mean.shape
        device = site_mean.device
        dtype = self._gp_dtype()
        kernel = self.kernel_matrix(horizon, device=device, time_values=time_values)
        if kernel.dim() == 3:
            kernel_bd = kernel.unsqueeze(0).expand(batch_size, latent_dim, horizon, horizon)
        elif kernel.dim() == 4:
            kernel_bd = kernel
        else:
            raise ValueError(f"expected kernel shape [D,T,T] or [B,D,T,T], got {tuple(kernel.shape)}")

        post_mean = torch.empty(batch_size, horizon, latent_dim, device=device, dtype=dtype)
        post_cov = torch.empty(batch_size, latent_dim, horizon, horizon, device=device, dtype=dtype)
        for b_idx in range(batch_size):
            for d_idx in range(latent_dim):
                kernel_bd_i = kernel_bd[b_idx, d_idx]
                kernel_chol = _stable_cholesky(kernel_bd_i, jitter=self.posterior_jitter)
                kernel_inv = torch.cholesky_inverse(kernel_chol)
                mean_t = site_mean[b_idx, :, d_idx].to(dtype)
                var_t = site_std[b_idx, :, d_idx].pow(2).to(dtype).clamp_min(1e-8)
                precision = kernel_inv + torch.diag(1.0 / var_t)
                nat_mean = (mean_t / var_t).unsqueeze(-1)
                chol = _stable_cholesky(precision, jitter=self.posterior_jitter)
                post_mean[b_idx, :, d_idx] = torch.cholesky_solve(nat_mean, chol).squeeze(-1)
                cov = torch.cholesky_inverse(chol)
                post_cov[b_idx, d_idx] = 0.5 * (cov + cov.transpose(-1, -2))
        return post_mean, post_cov, kernel

    def sample_posterior(
        self,
        post_mean: torch.Tensor,
        post_cov: torch.Tensor,
        sample: bool,
    ) -> torch.Tensor:
        if not sample:
            return post_mean
        batch_size, horizon, latent_dim = post_mean.shape
        cov_bd = post_cov.reshape(batch_size * latent_dim, horizon, horizon).to(self._gp_dtype())
        sample_bd = post_mean.permute(0, 2, 1).reshape(batch_size * latent_dim, horizon).to(self._gp_dtype())
        samples = []
        for idx in range(cov_bd.shape[0]):
            chol_i = _stable_cholesky(cov_bd[idx], jitter=self.posterior_jitter)
            eps_i = torch.randn(horizon, 1, device=post_mean.device, dtype=chol_i.dtype)
            mu_i = sample_bd[idx : idx + 1].transpose(0, 1)
            samples.append((mu_i + torch.matmul(chol_i, eps_i)).squeeze(-1))
        sample_bd = torch.stack(samples, dim=0)
        return sample_bd.squeeze(-1).reshape(batch_size, latent_dim, horizon).permute(0, 2, 1)

    def kl_to_prior(
        self,
        post_mean: torch.Tensor,
        post_cov: torch.Tensor,
        kernel: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, horizon, latent_dim = post_mean.shape
        if kernel.dim() == 3:
            kernel_bd = kernel.unsqueeze(0).expand(batch_size, latent_dim, horizon, horizon)
        elif kernel.dim() == 4:
            kernel_bd = kernel
        else:
            raise ValueError(f"expected kernel shape [D,T,T] or [B,D,T,T], got {tuple(kernel.shape)}")

        kl_rows = []
        for b_idx in range(batch_size):
            kl_dims = []
            for d_idx in range(latent_dim):
                kernel_i = kernel_bd[b_idx, d_idx]
                kernel_chol = _stable_cholesky(kernel_i, jitter=self.posterior_jitter)
                kernel_inv = torch.cholesky_inverse(kernel_chol)
                logdet_kernel = 2.0 * torch.log(torch.diagonal(kernel_chol, dim1=-2, dim2=-1)).sum()
                cov_i = post_cov[b_idx, d_idx]
                mean_i = post_mean[b_idx, :, d_idx].to(kernel_i.dtype)
                logdet_post = _batched_logdet_psd(cov_i, jitter=self.posterior_jitter)
                trace_term = torch.einsum("ij,ij->", kernel_inv, cov_i)
                quad_term = torch.einsum("i,ij,j->", mean_i, kernel_inv, mean_i)
                kl_dims.append(0.5 * (trace_term + quad_term - horizon + logdet_kernel - logdet_post))
            kl_rows.append(torch.stack(kl_dims).sum())
        return torch.stack(kl_rows, dim=0)

    def prior_entropy_per_latent_step(self, kernel: torch.Tensor) -> torch.Tensor:
        horizon = int(kernel.size(-1))
        const = float(horizon) * math.log(2.0 * math.pi * math.e)
        logdet = _batched_logdet_psd(kernel.reshape(-1, horizon, horizon), jitter=self.posterior_jitter)
        if kernel.dim() == 4:
            entropy = 0.5 * (const + logdet).reshape(kernel.shape[0], self.latent_dim).sum(dim=-1).mean()
        elif kernel.dim() == 3:
            entropy = 0.5 * (const + logdet).sum()
        else:
            raise ValueError(f"expected kernel shape [D,T,T] or [B,D,T,T], got {tuple(kernel.shape)}")
        return (entropy / float(horizon * self.latent_dim)).to(dtype=self.raw_length_scale.dtype)

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        chosen_action_nll_weight: float = 1.0,
        kl_weight: float = 1.0,
        all_candidate_nll_weight: float = 0.0,
        candidate_set_nll_weight: float = 0.0,
        prior_entropy_weight: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        user_context = batch["user_context"]
        candidate_features = batch["candidate_features"]
        candidate_mask = batch["candidate_mask"]
        labels = batch["labels"]
        logged_action = batch["logged_action"]
        logged_reward = batch["logged_reward"]
        timestamps = batch.get("timestamp")

        batch_size, horizon, num_candidates, _ = candidate_features.shape
        user_enc = self.encode_user(user_context.reshape(-1, self.feature_dim)).reshape(batch_size, horizon, self.context_dim)
        cand_enc = self.encode_articles(candidate_features.reshape(-1, num_candidates, self.feature_dim)).reshape(
            batch_size,
            horizon,
            num_candidates,
            self.context_dim,
        )

        played_article_enc = cand_enc[
            torch.arange(batch_size, device=user_context.device)[:, None],
            torch.arange(horizon, device=user_context.device)[None, :],
            logged_action.long(),
        ]

        site_mean, site_std = self.encode_site(
            user_enc.reshape(-1, self.context_dim),
            played_article_enc.reshape(-1, self.context_dim),
            logged_reward.reshape(-1),
        )
        site_mean = site_mean.reshape(batch_size, horizon, self.latent_dim)
        site_std = site_std.reshape(batch_size, horizon, self.latent_dim)

        kernel_times = timestamps if self.use_actual_time else None
        post_mean, post_cov, kernel = self.exact_posterior(site_mean, site_std, time_values=kernel_times)
        latent = self.sample_posterior(post_mean, post_cov, sample=self.training).to(user_context.dtype)

        logits = self.score(
            user_enc.reshape(batch_size * horizon, self.context_dim),
            cand_enc.reshape(batch_size * horizon, num_candidates, self.context_dim),
            latent.reshape(batch_size * horizon, self.latent_dim),
            candidate_features=candidate_features.reshape(batch_size * horizon, num_candidates, self.feature_dim),
            candidate_mask=candidate_mask.reshape(batch_size * horizon, num_candidates),
        ).reshape(batch_size, horizon, num_candidates)

        chosen_logits = logits.gather(-1, logged_action.long().unsqueeze(-1)).squeeze(-1)
        chosen_action_nll = F.binary_cross_entropy_with_logits(chosen_logits, logged_reward, reduction="sum") / float(batch_size * horizon)

        all_candidate_loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        all_candidate_mask = candidate_mask.to(all_candidate_loss.dtype)
        all_candidate_nll = (all_candidate_loss * all_candidate_mask).sum() / all_candidate_mask.sum().clamp_min(1.0)

        # MIND impressions are candidate-set events: the clicked article(s) should
        # receive high relative probability within the shown candidate set.
        masked_logits = logits.masked_fill(~candidate_mask, -1e9)
        log_probs = F.log_softmax(masked_logits, dim=-1)
        positive = labels.to(log_probs.dtype) * candidate_mask.to(log_probs.dtype)
        positive_count = positive.sum(dim=-1)
        valid_set = positive_count > 0
        target = positive / positive_count.clamp_min(1.0).unsqueeze(-1)
        candidate_set_nll_per_round = -(target * log_probs).sum(dim=-1)
        candidate_set_nll = (
            candidate_set_nll_per_round * valid_set.to(candidate_set_nll_per_round.dtype)
        ).sum() / valid_set.to(candidate_set_nll_per_round.dtype).sum().clamp_min(1.0)

        kl = self.kl_to_prior(post_mean, post_cov, kernel).sum().to(chosen_action_nll.dtype) / float(batch_size * horizon)
        prior_entropy = self.prior_entropy_per_latent_step(kernel).to(chosen_action_nll.dtype)
        entropy_regularization = float(prior_entropy_weight) * prior_entropy
        avg_post_var = post_cov.diagonal(dim1=-2, dim2=-1).mean().to(chosen_action_nll.dtype)
        loss = (
            (float(chosen_action_nll_weight) * chosen_action_nll)
            + (float(kl_weight) * kl)
            + (float(all_candidate_nll_weight) * all_candidate_nll)
            + (float(candidate_set_nll_weight) * candidate_set_nll)
            + entropy_regularization
        )
        return {
            "loss": loss,
            "chosen_action_nll": chosen_action_nll,
            "uniform_sampled_action_nll": chosen_action_nll,
            "all_candidate_nll": all_candidate_nll,
            "candidate_set_nll": candidate_set_nll,
            "kl": kl,
            "prior_entropy": prior_entropy,
            "entropy_regularization": entropy_regularization,
            "avg_post_var": avg_post_var,
            "kernel_length_scale": self.kernel_length_scales().mean(),
            "kernel_sigma_f": self.kernel_sigma_f().mean(),
        }

    def init_ts_state(self, horizon: int, device: torch.device | None = None) -> GPTSState:
        target_device = self.device if device is None else device
        return GPTSState(
            site_mean=torch.zeros(0, self.latent_dim, device=target_device),
            site_var=torch.zeros(0, self.latent_dim, device=target_device),
            timestamps=torch.zeros(0, device=target_device),
            horizon=int(horizon),
        )

    @torch.no_grad()
    def thompson_step(
        self,
        state: GPTSState,
        user_context: torch.Tensor,
        candidate_features: torch.Tensor,
        candidate_mask: torch.Tensor,
        timestamp: torch.Tensor | None = None,
        sample: bool = True,
    ) -> dict[str, torch.Tensor]:
        if user_context.dim() == 1:
            user_context = user_context.unsqueeze(0)
        if candidate_features.dim() == 2:
            candidate_features = candidate_features.unsqueeze(0)
        if candidate_mask.dim() == 1:
            candidate_mask = candidate_mask.unsqueeze(0)

        t_idx = int(state.site_mean.shape[0])
        if timestamp is None:
            timestamp = torch.tensor(float(t_idx), device=user_context.device)
        if timestamp.dim() == 0:
            timestamp = timestamp.unsqueeze(0)
        all_timestamps = torch.cat([state.timestamps.to(user_context.device), timestamp.to(user_context.device).reshape(-1)[:1]], dim=0)
        kernel_times = all_timestamps if self.use_actual_time else None
        kernel = self.kernel_matrix(t_idx + 1, device=user_context.device, time_values=kernel_times)
        if kernel.dim() == 4:
            kernel = kernel[0]
        if t_idx == 0:
            latent_mean = torch.zeros(self.latent_dim, device=user_context.device, dtype=user_context.dtype)
            latent_var = kernel[:, t_idx, t_idx].to(dtype=user_context.dtype)
        else:
            k_oo = kernel[:, :t_idx, :t_idx]
            k_ot = kernel[:, :t_idx, t_idx]
            k_to = kernel[:, t_idx : t_idx + 1, :t_idx]
            site_var = state.site_var.transpose(0, 1).to(self._gp_dtype())
            obs_mean = state.site_mean.transpose(0, 1).to(self._gp_dtype())
            cov = k_oo + torch.diag_embed(site_var)
            solve_mean = torch.linalg.solve(cov, obs_mean.unsqueeze(-1)).squeeze(-1)
            solve_cross = torch.linalg.solve(cov, k_ot.unsqueeze(-1)).squeeze(-1)
            latent_mean = torch.matmul(k_to, solve_mean.unsqueeze(-1)).squeeze(-1).squeeze(-1)
            latent_var = kernel[:, t_idx, t_idx] - torch.sum(k_to.squeeze(1) * solve_cross, dim=-1)
            latent_mean = latent_mean.to(user_context.dtype)
            latent_var = latent_var.to(user_context.dtype).clamp_min(self.posterior_jitter)

        if sample:
            latent = latent_mean + torch.sqrt(latent_var) * torch.randn_like(latent_var)
        else:
            latent = latent_mean

        user_enc = self.encode_user(user_context)
        article_enc = self.encode_articles(candidate_features)
        logits = self.score(
            user_enc,
            article_enc,
            latent.unsqueeze(0),
            candidate_features=candidate_features,
            candidate_mask=candidate_mask,
        )
        action = torch.argmax(logits, dim=-1)
        return {
            "action": action,
            "logits": logits,
            "latent_sample": latent.unsqueeze(0),
            "latent_mean": latent_mean.unsqueeze(0),
            "latent_var": latent_var.unsqueeze(0),
        }

    @torch.no_grad()
    def update_with_observation(
        self,
        state: GPTSState,
        user_context: torch.Tensor,
        candidate_features: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        timestamp: torch.Tensor | None = None,
    ) -> GPTSState:
        if user_context.dim() == 1:
            user_context = user_context.unsqueeze(0)
        if candidate_features.dim() == 2:
            candidate_features = candidate_features.unsqueeze(0)
        if action.dim() == 0:
            action = action.unsqueeze(0)
        if reward.dim() == 0:
            reward = reward.unsqueeze(0)
        if timestamp is None:
            timestamp = torch.tensor(float(state.site_mean.shape[0]), device=user_context.device)
        if timestamp.dim() == 0:
            timestamp = timestamp.unsqueeze(0)

        user_enc = self.encode_user(user_context)
        article_enc = self.encode_articles(candidate_features)
        played_article = article_enc[torch.arange(article_enc.shape[0], device=article_enc.device), action.long()]
        site_mean, site_std = self.encode_site(user_enc, played_article, reward.float())
        return GPTSState(
            site_mean=torch.cat([state.site_mean, site_mean], dim=0),
            site_var=torch.cat([state.site_var, site_std.pow(2)], dim=0),
            timestamps=torch.cat([state.timestamps, timestamp.to(state.timestamps.device).reshape(-1)[:1]], dim=0),
            horizon=state.horizon,
        )

    @torch.no_grad()
    def run_thompson_rollout(
        self,
        rounds: list[dict[str, torch.Tensor]],
        max_rounds: int | None = None,
    ) -> dict[str, Any]:
        limit = len(rounds) if max_rounds is None else min(int(max_rounds), len(rounds))
        state = self.init_ts_state(horizon=limit, device=self.device)

        chosen_actions: list[int] = []
        chosen_rewards: list[float] = []
        optimal_rewards: list[float] = []
        regrets: list[float] = []

        for idx in range(limit):
            round_t = rounds[idx]
            user_context = round_t["user_context"].to(self.device)
            candidate_features = round_t["candidate_features"].to(self.device)
            candidate_mask = round_t["candidate_mask"].to(self.device)
            labels = round_t["labels"].to(self.device)

            step = self.thompson_step(
                state,
                user_context,
                candidate_features,
                candidate_mask,
                timestamp=round_t.get("timestamp", torch.tensor(float(idx), device=self.device)).to(self.device),
                sample=True,
            )
            action = step["action"]
            reward = labels[action]
            optimal = labels[candidate_mask].max() if candidate_mask.any() else torch.zeros((), device=self.device)
            regret = optimal - reward

            chosen_actions.append(int(action.item()))
            chosen_rewards.append(float(reward.item()))
            optimal_rewards.append(float(optimal.item()))
            regrets.append(float(regret.item()))

            state = self.update_with_observation(
                state=state,
                user_context=user_context,
                candidate_features=candidate_features,
                action=action,
                reward=reward,
                timestamp=round_t.get("timestamp", torch.tensor(float(idx), device=self.device)).to(self.device),
            )

        rewards_tensor = torch.tensor(chosen_rewards, dtype=torch.float32)
        regrets_tensor = torch.tensor(regrets, dtype=torch.float32)
        return {
            "actions": chosen_actions,
            "rewards": chosen_rewards,
            "optimal_rewards": optimal_rewards,
            "regrets": regrets,
            "cumulative_reward": float(rewards_tensor.sum().item()),
            "cumulative_regret": float(regrets_tensor.sum().item()),
            "avg_reward": float(rewards_tensor.mean().item()) if len(chosen_rewards) > 0 else 0.0,
        }
