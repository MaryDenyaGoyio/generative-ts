from __future__ import annotations

import inspect
import math
import warnings
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import torch

from generative_ts.modeling.models.gp import GP_ts
from generative_ts.modeling.models.gp import GP_add_ts
from generative_ts.modeling.models.gp import GP_rq_ts
from generative_ts.modeling.models.gpp_vae import GPP_VAE_ts
from generative_ts.modeling.models.vrnn import VRNN_ts

from .tasks import BanditBatch


InformationMetricsFn = Callable[..., Mapping[str, Any]]


def _compute_information_metrics(
    info_metrics_fn: InformationMetricsFn | None,
    **posterior,
) -> dict[str, np.ndarray]:
    if info_metrics_fn is None:
        return {}
    metrics = info_metrics_fn(**posterior)
    if not isinstance(metrics, Mapping):
        raise TypeError("info_metrics_fn must return a mapping")
    return {
        str(key): np.asarray(value, dtype=np.float32)
        for key, value in metrics.items()
    }


def _to_np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _extract_z_mu_sigma(sample_out, n_samples: int):
    def _norm_param(arr):
        if arr is None:
            return np.full((int(n_samples), 1), np.nan, dtype=float)
        arr = _to_np(arr)
        if arr.ndim == 0:
            return np.full((int(n_samples), 1), float(arr), dtype=float)
        if arr.ndim == 1:
            if arr.size == int(n_samples):
                return arr.reshape(int(n_samples), 1).astype(float, copy=False)
            if arr.size == 1:
                return np.full((int(n_samples), 1), float(arr[0]), dtype=float)
            return np.repeat(arr.reshape(1, -1), int(n_samples), axis=0).astype(float, copy=False)
        if arr.shape[0] == int(n_samples):
            return arr.astype(float, copy=False)
        if arr.shape[0] == 1:
            return np.repeat(arr, int(n_samples), axis=0).astype(float, copy=False)
        return np.repeat(arr[:1], int(n_samples), axis=0).astype(float, copy=False)

    if isinstance(sample_out, dict):
        z = _to_np(sample_out.get("z"))
        mu = sample_out.get("mu")
        sigma = sample_out.get("sigma")
    else:
        z = _to_np(sample_out)
        mu, sigma = None, None

    if z.ndim == 0:
        z = np.full((int(n_samples), 1), float(z), dtype=float)
    elif z.ndim == 1:
        if z.size == int(n_samples):
            z = z.reshape(int(n_samples), 1)
        elif z.size == 1:
            z = np.full((int(n_samples), 1), float(z[0]), dtype=float)
        elif (z.size % int(n_samples)) == 0:
            z = z.reshape(int(n_samples), -1)
        else:
            z = np.repeat(z.reshape(1, -1), int(n_samples), axis=0)
    z_scalar = z[:, 0].astype(float, copy=False)
    return z_scalar, _norm_param(mu)[:, 0], _norm_param(sigma)[:, 0]


def _cuda_available() -> bool:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return bool(torch.cuda.is_available()) and int(torch.cuda.device_count()) > 0
        except Exception:
            return False


def _gpp_vae_reward_mean_std(mu_vec: torch.Tensor, var_vec: torch.Tensor, target_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    diff = mu_vec - target_vec
    mean = -torch.sum(diff.pow(2) + var_vec, dim=-1)
    var_reward = torch.sum(2.0 * var_vec.pow(2) + 4.0 * diff.pow(2) * var_vec, dim=-1)
    std = torch.sqrt(torch.clamp(var_reward, min=1e-12))
    return mean, std


def _gpp_vae_affine_transform(x_vec: torch.Tensor, matrix: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return torch.einsum("...d,md->...m", x_vec, matrix) + bias


def _gpp_vae_reward_mean_std_affine(
    mu_vec: torch.Tensor,
    var_vec: torch.Tensor,
    target_vec: torch.Tensor,
    matrix: torch.Tensor,
    bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    mu_aff = _gpp_vae_affine_transform(mu_vec, matrix, bias)
    cov_aff = torch.einsum("...d,md,nd->...mn", var_vec, matrix, matrix)
    diff = mu_aff - target_vec
    mean = -(torch.diagonal(cov_aff, dim1=-2, dim2=-1).sum(dim=-1) + torch.sum(diff.pow(2), dim=-1))
    trace_cov_sq = torch.sum(cov_aff.pow(2), dim=(-2, -1))
    quad = torch.einsum("...i,...ij,...j->...", diff, cov_aff, diff)
    var_reward = 2.0 * trace_cov_sq + 4.0 * quad
    std = torch.sqrt(torch.clamp(var_reward, min=1e-12))
    return mean, std


def _thompson_sampling_gp_gpu(
    model,
    rewards_np: np.ndarray,
    latent_np: np.ndarray,
    n_samples: int = 1,
    fixed_arm_value: float | None = None,
    gpu_device: str = "cuda:0",
    info_metrics_fn: InformationMetricsFn | None = None,
):
    rewards_arr = np.asarray(rewards_np, dtype=np.float32)
    latent_arr = np.asarray(latent_np, dtype=np.float32)
    batched = (rewards_arr.ndim == 4)  # (B,K,T,1)
    if not batched:
        rewards_arr = rewards_arr[None, ...]
        latent_arr = latent_arr[None, ...]
    if rewards_arr.ndim != 4 or rewards_arr.shape[-1] != 1:
        raise ValueError(f"invalid rewards shape for GP GPU TS: {rewards_arr.shape}")

    B, K, T, _ = rewards_arr.shape
    ns = int(n_samples)
    device = torch.device(gpu_device)
    rewards = torch.as_tensor(rewards_arr[..., 0], dtype=torch.float32, device=device)  # (B,K,T)
    latent = torch.as_tensor(latent_arr[..., 0], dtype=torch.float32, device=device)  # (B,K,T)

    if K == 1:
        if fixed_arm_value is None:
            c_np = np.zeros((B,), dtype=np.float32)
        else:
            c_in = np.asarray(fixed_arm_value, dtype=np.float32)
            c_np = np.full((B,), float(c_in), dtype=np.float32) if c_in.ndim == 0 else c_in.reshape(-1)
            if c_np.shape[0] != B:
                raise ValueError(f"fixed_arm_value length {c_np.shape[0]} != batch {B}")
        c = torch.as_tensor(c_np, dtype=torch.float32, device=device)
    else:
        c = None

    with torch.inference_mode():
        K_TT = torch.as_tensor(model._get_static_kernel(T)["K"], dtype=torch.float32, device=device)
        sigma2_y = float(model.sigma2_Y)
        Sigma = K_TT.view(1, 1, T, T).expand(B, K, T, T).clone()
        mu = torch.zeros((B, K, T), dtype=torch.float32, device=device)

        theta_samples = torch.empty((B, T, K, ns), dtype=torch.float32, device=device)
        mu_sample = torch.empty_like(theta_samples)
        std_sample = torch.empty_like(theta_samples)
        a_pi = torch.empty((B, T), dtype=torch.long, device=device)
        a_star = torch.empty((B, T), dtype=torch.long, device=device)
        reg_star_pi = torch.empty((B, T), dtype=torch.float32, device=device)
        batch_idx = torch.arange(B, device=device)

        for t in range(T):
            mu_t = mu[:, :, t]  # (B,K)
            var_t = torch.clamp(Sigma[:, :, t, t], min=1e-12)  # (B,K)
            std_t = torch.sqrt(var_t)
            z_t = mu_t[..., None] + std_t[..., None] * torch.randn((B, K, ns), dtype=torch.float32, device=device)
            theta_samples[:, t] = z_t
            mu_sample[:, t] = mu_t[..., None]
            std_sample[:, t] = std_t[..., None]
            draw0 = z_t[:, :, 0]  # (B,K)

            if K == 1:
                choose_stoch = draw0[:, 0] >= c
                chosen = torch.where(choose_stoch, torch.zeros_like(batch_idx), torch.ones_like(batch_idx))
                star_t = torch.where(latent[:, 0, t] >= c, torch.zeros_like(batch_idx), torch.ones_like(batch_idx))
                best = torch.maximum(latent[:, 0, t], c)
                chosen_val = torch.where(chosen == 0, latent[:, 0, t], c)
            else:
                chosen = torch.argmax(draw0, dim=1)
                star_t = torch.argmax(latent[:, :, t], dim=1)
                best = torch.max(latent[:, :, t], dim=1).values
                chosen_val = latent[batch_idx, chosen, t]

            a_pi[:, t] = chosen
            a_star[:, t] = star_t
            reg_star_pi[:, t] = (best - chosen_val)

            for a in range(K):
                if K == 1:
                    obs_mask = (chosen == 0)
                    if a > 0:
                        continue
                else:
                    obs_mask = (chosen == a)
                if not bool(obs_mask.any()):
                    continue
                j = torch.nonzero(obs_mask, as_tuple=False).squeeze(1)
                s = torch.clamp(Sigma[j, a, t, t] + sigma2_y, min=1e-12)  # (J,)
                resid = rewards[j, a, t] - mu[j, a, t]  # (J,)
                # Only future posterior entries are needed after observing round t.
                # Updating the full T x T block is exact but wastes work on past times.
                if t + 1 < T:
                    k_vec = Sigma[j, a, t + 1 :, t]  # (J,T-t-1)
                    gain = k_vec / s[:, None]
                    mu[j, a, t + 1 :] = mu[j, a, t + 1 :] + gain * resid[:, None]
                    Sigma[j, a, t + 1 :, t + 1 :] = (
                        Sigma[j, a, t + 1 :, t + 1 :]
                        - (k_vec[:, :, None] * k_vec[:, None, :]) / s[:, None, None]
                    )

    out = {
        "a_pi": a_pi.cpu().numpy().astype(int),
        "a_star": a_star.cpu().numpy().astype(int),
        "reg_star_pi": reg_star_pi.cpu().numpy().astype(np.float32),
        "theta_samples": theta_samples.cpu().numpy().astype(np.float32),
        "mu_sample": mu_sample.cpu().numpy().astype(np.float32),
        "std_sample": std_sample.cpu().numpy().astype(np.float32),
    }
    if K == 1:
        out.update(
            _compute_information_metrics(
                info_metrics_fn,
                mu=out["mu_sample"][:, :, 0, 0],
                std=out["std_sample"][:, :, 0, 0],
                sigma2_y=float(model.sigma2_Y),
                c=c_np[:, None],
            )
        )
    if batched:
        return out
    single = {
        "a_pi": out["a_pi"][0],
        "a_star": out["a_star"][0],
        "reg_star_pi": out["reg_star_pi"][0],
        "theta_samples": out["theta_samples"][0],
        "mu_sample": out["mu_sample"][0],
        "std_sample": out["std_sample"][0],
    }
    for key, value in out.items():
        if key not in single:
            single[key] = np.asarray(value)[0]
    return single


def _thompson_sampling_vrnn_fast(
    model,
    rewards_np: np.ndarray,
    latent_np: np.ndarray,
    n_samples: int = 1,
    fixed_arm_value: float | None = None,
    sample_kwargs: dict | None = None,
):
    sample_kwargs = {} if sample_kwargs is None else dict(sample_kwargs)
    rewards_arr = np.asarray(rewards_np, dtype=np.float32)
    latent_arr = np.asarray(latent_np, dtype=np.float32)
    batched = rewards_arr.ndim == 4  # (B,K,T,1)
    if not batched:
        rewards_arr = rewards_arr[None, ...]
        latent_arr = latent_arr[None, ...]

    B, K, T, D = rewards_arr.shape
    if D != 1:
        raise ValueError("VRNN TS fast path supports x_dim=1 only")

    ns = int(n_samples)
    alpha = float(sample_kwargs.get("alpha", 1.0))
    device = next(model.parameters()).device
    rewards = torch.as_tensor(rewards_arr[..., 0], dtype=torch.float32, device=device)  # (B,K,T)
    latent = torch.as_tensor(latent_arr[..., 0], dtype=torch.float32, device=device)  # (B,K,T)

    if K == 1 and fixed_arm_value is None:
        fixed_arm_value = 0.0
    if K == 1:
        c_in = np.asarray(fixed_arm_value, dtype=np.float32)
        c_np = np.full((B,), float(c_in), dtype=np.float32) if c_in.ndim == 0 else c_in.reshape(-1)
        if c_np.shape[0] != B:
            raise ValueError(f"fixed_arm_value length {c_np.shape[0]} != batch {B}")
        c = torch.as_tensor(c_np, dtype=torch.float32, device=device)
    else:
        c = None

    theta_samples = torch.empty((B, T, K, ns), dtype=torch.float32, device=device)
    mu_sample = torch.empty((B, T, K, ns), dtype=torch.float32, device=device)
    std_sample = torch.empty((B, T, K, ns), dtype=torch.float32, device=device)
    reg_star_pi = torch.empty((B, T), dtype=torch.float32, device=device)
    a_pi = torch.empty((B, T), dtype=torch.long, device=device)
    a_star = torch.empty((B, T), dtype=torch.long, device=device)

    def _seg(k: int) -> slice:
        return slice(k * ns, (k + 1) * ns)

    with torch.inference_mode():
        h = torch.zeros(model.n_layers, B * K * ns, model.h_dim, device=device)
        obs_noise_std = torch.exp(model.log_std_y) if isinstance(model.log_std_y, torch.Tensor) else torch.exp(torch.tensor(model.log_std_y, device=device))

        for t in range(T):
            h_prev = h
            prior_t = model.prior(h_prev[-1])
            prior_mean_t = model.prior_mean(prior_t)
            prior_std_t = model.prior_std(prior_t)
            z_prior_t = model._reparameterized_sample(prior_mean_t, prior_std_t)
            x_mean_t = z_prior_t
            x_std_t = torch.ones_like(x_mean_t) * obs_noise_std
            x_missing_t = model._reparameterized_sample(x_mean_t, x_std_t)

            phi_x_missing_t = model.phi_x(x_missing_t)
            phi_z_missing_t = model.phi_z(z_prior_t)
            _, h_missing = model.rnn(torch.cat([phi_x_missing_t, phi_z_missing_t], 1).unsqueeze(0), h_prev)

            z_view = z_prior_t.view(B, K, ns, -1)
            mu_view = prior_mean_t.view(B, K, ns, -1)
            std_view = prior_std_t.view(B, K, ns, -1)
            theta_samples[:, t] = z_view[..., 0]
            mu_sample[:, t] = mu_view[..., 0]
            std_sample[:, t] = std_view[..., 0]
            draw0 = z_view[:, :, 0, 0]  # (B,K)

            if K == 1:
                chosen = torch.where(draw0[:, 0] >= c, torch.zeros(B, dtype=torch.long, device=device), torch.ones(B, dtype=torch.long, device=device))
                best_value = torch.maximum(latent[:, 0, t], c)
                chosen_value = torch.where(chosen == 0, latent[:, 0, t], c)
                a_star_t = torch.where(latent[:, 0, t] >= c, torch.zeros(B, dtype=torch.long, device=device), torch.ones(B, dtype=torch.long, device=device))
            else:
                chosen = torch.argmax(draw0, dim=1)
                best_value = torch.max(latent[:, :, t], dim=1).values
                chosen_value = latent[torch.arange(B, device=device), chosen, t]
                a_star_t = torch.argmax(latent[:, :, t], dim=1)

            a_pi[:, t] = chosen
            a_star[:, t] = a_star_t
            reg_star_pi[:, t] = best_value - chosen_value

            h_prev_v = h_prev.view(model.n_layers, B, K, ns, model.h_dim)
            h_next_v = h_missing.view(model.n_layers, B, K, ns, model.h_dim).clone()

            for a in range(K):
                batch_mask = (chosen == a)
                if not bool(batch_mask.any()):
                    continue
                j = int(batch_mask.sum().item())
                h_arm_prev = h_prev_v[:, batch_mask, a, :, :].reshape(model.n_layers, j * ns, model.h_dim)
                x_obs = rewards[batch_mask, a, t].reshape(j, 1).repeat_interleave(ns, dim=0)
                phi_x_obs_t = model.phi_x(x_obs)
                enc_t = model.enc(torch.cat([phi_x_obs_t, h_arm_prev[-1]], 1))
                enc_mean_t = model.enc_mean(enc_t)
                enc_std_t = model.enc_std(enc_t) * alpha
                z_obs_t = model._reparameterized_sample(enc_mean_t, enc_std_t)
                phi_z_obs_t = model.phi_z(z_obs_t)
                _, h_obs = model.rnn(torch.cat([phi_x_obs_t, phi_z_obs_t], 1).unsqueeze(0), h_arm_prev)
                h_next_v[:, batch_mask, a, :, :] = h_obs.view(model.n_layers, j, ns, model.h_dim)

            h = h_next_v.view(model.n_layers, B * K * ns, model.h_dim)

    out = {
        "a_pi": a_pi.detach().cpu().numpy().astype(int),
        "a_star": a_star.detach().cpu().numpy().astype(int),
        "reg_star_pi": reg_star_pi.detach().cpu().numpy().astype(np.float32),
        "theta_samples": theta_samples.detach().cpu().numpy().astype(np.float32),
        "mu_sample": mu_sample.detach().cpu().numpy().astype(np.float32),
        "std_sample": std_sample.detach().cpu().numpy().astype(np.float32),
    }
    if batched:
        return out
    return {
        "a_pi": out["a_pi"][0],
        "a_star": out["a_star"][0],
        "reg_star_pi": out["reg_star_pi"][0],
        "theta_samples": out["theta_samples"][0],
        "mu_sample": out["mu_sample"][0],
        "std_sample": out["std_sample"][0],
    }


def _thompson_sampling_gpp_vae_fast(
    model,
    rewards_np: np.ndarray,
    latent_np: np.ndarray,
    n_samples: int = 1,
    fixed_arm_value: float | None = None,
    sample_kwargs: dict | None = None,
):
    sample_kwargs = {} if sample_kwargs is None else dict(sample_kwargs)
    alpha = float(sample_kwargs.get("alpha", 1.0))
    rewards_arr = np.asarray(rewards_np, dtype=np.float32)
    latent_arr = np.asarray(latent_np, dtype=np.float32)
    batched = rewards_arr.ndim == 4  # (B,K,T,D)
    if not batched:
        rewards_arr = rewards_arr[None, ...]
        latent_arr = latent_arr[None, ...]

    B, K, T, D = rewards_arr.shape
    ns = int(n_samples)
    theta_dim = int(model.theta_dim)
    device = next(model.parameters()).device
    rewards = torch.as_tensor(rewards_arr, dtype=torch.float32, device=device)
    latent_dim = min(theta_dim, int(latent_arr.shape[-1]))
    latent = torch.as_tensor(latent_arr[..., :latent_dim], dtype=torch.float32, device=device)
    reward_target = sample_kwargs.get("reward_target")
    if reward_target is None:
        target_np = np.zeros((latent_dim,), dtype=np.float32)
    else:
        target_np = np.asarray(reward_target, dtype=np.float32).reshape(-1)
        if target_np.shape[0] != latent_dim:
            raise ValueError(f"reward_target length {target_np.shape[0]} != latent_dim {latent_dim}")
    target = torch.as_tensor(target_np, dtype=torch.float32, device=device)
    reward_affine_matrix = sample_kwargs.get("reward_affine_matrix")
    reward_affine_bias = sample_kwargs.get("reward_affine_bias")
    reward_utility_scale = sample_kwargs.get("reward_utility_scale")
    reward_utility_bias = sample_kwargs.get("reward_utility_bias")
    reward_var_scale = sample_kwargs.get("reward_var_scale")
    if reward_affine_matrix is not None:
        aff_mat_np = np.asarray(reward_affine_matrix, dtype=np.float32)
        aff_bias_np = np.zeros((latent_dim,), dtype=np.float32) if reward_affine_bias is None else np.asarray(reward_affine_bias, dtype=np.float32).reshape(-1)
        if aff_mat_np.shape != (latent_dim, latent_dim):
            raise ValueError(f"reward_affine_matrix shape {aff_mat_np.shape} != ({latent_dim}, {latent_dim})")
        if aff_bias_np.shape != (latent_dim,):
            raise ValueError(f"reward_affine_bias shape {aff_bias_np.shape} != ({latent_dim},)")
        reward_affine_matrix_t = torch.as_tensor(aff_mat_np, dtype=torch.float32, device=device)
        reward_affine_bias_t = torch.as_tensor(aff_bias_np, dtype=torch.float32, device=device)
    else:
        reward_affine_matrix_t = None
        reward_affine_bias_t = None
    utility_scale = None if reward_utility_scale is None else float(reward_utility_scale)
    utility_bias = 0.0 if reward_utility_bias is None else float(reward_utility_bias)
    var_scale = 1.0 if reward_var_scale is None else max(float(reward_var_scale), 1e-8)

    if K == 1:
        if fixed_arm_value is None:
            c_np = np.zeros((B,), dtype=np.float32)
        else:
            c_in = np.asarray(fixed_arm_value, dtype=np.float32)
            c_np = np.full((B,), float(c_in), dtype=np.float32) if c_in.ndim == 0 else c_in.reshape(-1)
            if c_np.shape[0] != B:
                raise ValueError(f"fixed_arm_value length {c_np.shape[0]} != batch {B}")
        c = torch.as_tensor(c_np, dtype=torch.float32, device=device)
    else:
        c = None

    with torch.inference_mode():
        kernel = torch.as_tensor(model.kernel(), dtype=torch.float32, device=device)
        site_mu, site_std = model.vae.encode(rewards.reshape(B * K * T, D))
        site_mu = site_mu.reshape(B, K, T, theta_dim)
        site_std = site_std.reshape(B, K, T, theta_dim)

        post_mu = torch.zeros((B, K, theta_dim, T), dtype=torch.float32, device=device)
        Sigma = kernel.view(1, 1, 1, T, T).expand(B, K, theta_dim, T, T).clone()

        theta_samples = torch.empty((B, T, K, ns), dtype=torch.float32, device=device)
        mu_sample = torch.empty_like(theta_samples)
        std_sample = torch.empty_like(theta_samples)
        a_pi = torch.empty((B, T), dtype=torch.long, device=device)
        a_star = torch.empty((B, T), dtype=torch.long, device=device)
        reg_star_pi = torch.empty((B, T), dtype=torch.float32, device=device)
        batch_idx = torch.arange(B, device=device)

        for t in range(T):
            mu_t = post_mu[:, :, :, t]
            var_t = torch.clamp(Sigma[:, :, :, t, t], min=1e-12)
            std_t = torch.sqrt(var_t)
            z_t = mu_t.unsqueeze(2) + (alpha * math.sqrt(var_scale) * std_t).unsqueeze(2) * torch.randn((B, K, ns, theta_dim), dtype=torch.float32, device=device)
            z_reward = z_t[..., :latent_dim]
            mu_reward = mu_t[..., :latent_dim]
            var_reward = (alpha * alpha) * var_scale * var_t[..., :latent_dim]
            if reward_affine_matrix_t is not None:
                z_reward = _gpp_vae_affine_transform(z_reward, reward_affine_matrix_t, reward_affine_bias_t)
                utility_mean, utility_std = _gpp_vae_reward_mean_std_affine(
                    mu_reward,
                    var_reward,
                    target.view(1, 1, latent_dim),
                    reward_affine_matrix_t,
                    reward_affine_bias_t,
                )
            else:
                utility_mean, utility_std = _gpp_vae_reward_mean_std(
                    mu_reward,
                    var_reward,
                    target.view(1, 1, latent_dim),
                )
            utility_t = -torch.sum((z_reward - target.view(1, 1, 1, latent_dim)).pow(2), dim=-1)
            if utility_scale is not None:
                utility_t = utility_scale * utility_t + utility_bias
                utility_mean = utility_scale * utility_mean + utility_bias
                utility_std = abs(utility_scale) * utility_std
            theta_samples[:, t] = utility_t
            mu_sample[:, t] = utility_mean[..., None]
            std_sample[:, t] = utility_std[..., None]
            draw0 = utility_t[:, :, 0]
            true_utility = -torch.sum((latent[:, :, t, :] - target.view(1, 1, latent_dim)).pow(2), dim=-1)

            if K == 1:
                choose_stoch = draw0[:, 0] >= c
                chosen = torch.where(choose_stoch, torch.zeros_like(batch_idx), torch.ones_like(batch_idx))
                star_t = torch.where(true_utility[:, 0] >= c, torch.zeros_like(batch_idx), torch.ones_like(batch_idx))
                best = torch.maximum(true_utility[:, 0], c)
                chosen_val = torch.where(chosen == 0, true_utility[:, 0], c)
            else:
                chosen = torch.argmax(draw0, dim=1)
                star_t = torch.argmax(true_utility, dim=1)
                best = torch.max(true_utility, dim=1).values
                chosen_val = true_utility[batch_idx, chosen]

            a_pi[:, t] = chosen
            a_star[:, t] = star_t
            reg_star_pi[:, t] = best - chosen_val

            for a in range(K):
                if K == 1:
                    obs_mask = (chosen == 0)
                    if a > 0:
                        continue
                else:
                    obs_mask = (chosen == a)
                if not bool(obs_mask.any()):
                    continue
                j = torch.nonzero(obs_mask, as_tuple=False).squeeze(1)
                k_vec = Sigma[j, a, :, :, t]
                s = torch.clamp(Sigma[j, a, :, t, t] + site_std[j, a, t, :].pow(2), min=1e-12)
                gain = k_vec / s[..., None]
                resid = site_mu[j, a, t, :] - post_mu[j, a, :, t]
                post_mu[j, a, :, :] = post_mu[j, a, :, :] + gain * resid[..., None]
                Sigma[j, a, :, :, :] = Sigma[j, a, :, :, :] - (
                    k_vec.unsqueeze(-1) * k_vec.unsqueeze(-2)
                ) / s[..., None, None]

    out = {
        "a_pi": a_pi.detach().cpu().numpy().astype(int),
        "a_star": a_star.detach().cpu().numpy().astype(int),
        "reg_star_pi": reg_star_pi.detach().cpu().numpy().astype(np.float32),
        "theta_samples": theta_samples.detach().cpu().numpy().astype(np.float32),
        "mu_sample": mu_sample.detach().cpu().numpy().astype(np.float32),
        "std_sample": std_sample.detach().cpu().numpy().astype(np.float32),
    }
    if batched:
        return out
    return {
        "a_pi": out["a_pi"][0],
        "a_star": out["a_star"][0],
        "reg_star_pi": out["reg_star_pi"][0],
        "theta_samples": out["theta_samples"][0],
        "mu_sample": out["mu_sample"][0],
        "std_sample": out["std_sample"][0],
    }


def thompson_sampling(
    model,
    rewards_np: np.ndarray,
    latent_np: np.ndarray,
    n_samples: int = 1,
    fixed_arm_value: float | None = None,
    baseline=None,
    use_gpu: bool = False,
    gpu_device: str = "cuda:0",
    strict_gpu: bool = False,
    sample_kwargs: dict | None = None,
    info_metrics_fn: InformationMetricsFn | None = None,
):
    batch = BanditBatch(
        rewards=np.asarray(rewards_np),
        latent=np.asarray(latent_np),
        fixed_arm_value=fixed_arm_value,
    )
    batch.validate()
    sample_kwargs = {} if sample_kwargs is None else dict(sample_kwargs)
    use_gp_cache = isinstance(model, (GP_ts, GP_add_ts, GP_rq_ts))
    use_vrnn_fast = isinstance(model, VRNN_ts)
    use_gpp_vae_fast = isinstance(model, GPP_VAE_ts) and not bool(getattr(model, "has_full_latent_kernel", False))
    if use_gp_cache and use_gpu:
        if not _cuda_available():
            if strict_gpu:
                raise RuntimeError("GPU requested but CUDA is unavailable")
        else:
            try:
                return _thompson_sampling_gp_gpu(
                    model=model,
                    rewards_np=rewards_np,
                    latent_np=latent_np,
                    n_samples=n_samples,
                    fixed_arm_value=fixed_arm_value,
                    gpu_device=gpu_device,
                    info_metrics_fn=info_metrics_fn,
                )
            except Exception as err:
                if strict_gpu:
                    raise RuntimeError(f"GPU TS path failed on {gpu_device}: {err}") from err
    if use_vrnn_fast and use_gpu:
        try:
            return _thompson_sampling_vrnn_fast(
                model=model,
                rewards_np=rewards_np,
                latent_np=latent_np,
                n_samples=n_samples,
                fixed_arm_value=fixed_arm_value,
                sample_kwargs=sample_kwargs,
            )
        except Exception as err:
            if strict_gpu:
                raise RuntimeError(f"VRNN fast TS path failed: {err}") from err
    if use_gpp_vae_fast and use_gpu:
        try:
            return _thompson_sampling_gpp_vae_fast(
                model=model,
                rewards_np=rewards_np,
                latent_np=latent_np,
                n_samples=n_samples,
                fixed_arm_value=fixed_arm_value,
                sample_kwargs=sample_kwargs,
            )
        except Exception as err:
            if strict_gpu:
                raise RuntimeError(f"GPP_VAE fast TS path failed: {err}") from err
    if rewards_np.ndim == 4:
        if strict_gpu:
            raise RuntimeError("batched TS input requires GPU path")
        batch = int(rewards_np.shape[0])
        out: dict[str, list] = {}
        c_arr = None if fixed_arm_value is None else np.asarray(fixed_arm_value)
        for b in range(batch):
            c_b = None if c_arr is None else (float(c_arr) if c_arr.ndim == 0 else float(c_arr[b]))
            o = thompson_sampling(
                model=model,
                rewards_np=rewards_np[b],
                latent_np=latent_np[b],
                n_samples=n_samples,
                fixed_arm_value=c_b,
                baseline=baseline,
                use_gpu=False,
                gpu_device=gpu_device,
                strict_gpu=False,
                sample_kwargs=sample_kwargs,
                info_metrics_fn=info_metrics_fn,
            )
            for key, value in o.items():
                out.setdefault(key, []).append(value)
        return {k: np.asarray(v) for k, v in out.items()}
    device = next(model.parameters()).device if model.typ == "learned" else torch.device("cpu")
    rewards = torch.from_numpy(rewards_np).float().to(device) if not use_gp_cache else None
    latent = latent_np[..., 0]

    K, T, D = rewards_np.shape
    if D != 1:
        raise ValueError("Only supports x_dim=1")

    if K == 1 and fixed_arm_value is None:
        fixed_arm_value = 0.0

    observed = [[] for _ in range(K)]
    reg_star_pi, a_pi, a_star = [], [], []
    theta_samples = np.zeros((T, K, n_samples), dtype=np.float32)
    mu_sample = np.zeros((T, K, n_samples), dtype=np.float32)
    std_sample = np.zeros((T, K, n_samples), dtype=np.float32)
    if use_gp_cache and hasattr(model, "reset_kernel"):
        model.reset_kernel()
    sampler = getattr(model, "sample_z_t", None)
    if not callable(sampler):
        raise TypeError(
            f"{type(model).__name__} does not implement arbitrary-mask online "
            "latent inference. Add a bandit adapter with sample_z_t() before "
            "using this model for Thompson sampling."
        )
    sample_arg = None
    try:
        params = inspect.signature(sampler).parameters
        if "t_now" in params:
            sample_arg = "t_now"
        elif "target_t" in params:
            sample_arg = "target_t"
        elif "t" in params:
            sample_arg = "t"
    except (TypeError, ValueError):
        sample_arg = None

    for t in range(T):
        theta_draws = np.zeros(2 if K == 1 else K, dtype=float)

        for k in range(K):
            idx = np.asarray(observed[k], dtype=int)

            if use_gp_cache:
                obs = rewards_np[k, idx] if idx.size else np.empty((0, D), dtype=np.float32)
                out = model.sample_z_t(obs, t_now=t, mask=idx if idx.size else None, n_samples=n_samples, mode="local", cache_key=k)
            else:
                obs = rewards[k, torch.as_tensor(idx, device=device)] if idx.size else torch.empty(0, D, device=device)
                if sample_arg == "target_t":
                    out = model.sample_z_t(obs, target_t=t, mask=idx if idx.size else None, n_samples=n_samples, **sample_kwargs)
                elif sample_arg == "t":
                    out = model.sample_z_t(obs, t=t, mask=idx if idx.size else None, n_samples=n_samples, **sample_kwargs)
                else:
                    out = model.sample_z_t(obs, t_now=t, mask=idx if idx.size else None, n_samples=n_samples, **sample_kwargs)

            z_np, mu_np, sigma_np = _extract_z_mu_sigma(out, n_samples)
            theta_samples[t, k], mu_sample[t, k], std_sample[t, k] = z_np, mu_np, sigma_np

            theta_draws[k] = float(z_np[0])

        if K == 1:
            theta_draws[1] = fixed_arm_value

        chosen = int(theta_draws.argmax())
        if K == 1 and chosen == 0:
            observed[0].append(t)
        elif K != 1:
            observed[chosen].append(t)

        if K == 1:
            best_value = max(latent[0, t], fixed_arm_value)
            chosen_value = latent[0, t] if chosen == 0 else fixed_arm_value
            a_star_t = 0 if latent[0, t] >= fixed_arm_value else 1
        else:
            best_value = float(latent[:, t].max())
            chosen_value = float(latent[chosen, t])
            a_star_t = int(np.argmax(latent[:, t]))

        reg_star_pi.append(float(best_value - chosen_value))
        a_pi.append(chosen)
        a_star.append(a_star_t)

    ret = {
        "a_pi": np.asarray(a_pi, dtype=int),
        "a_star": np.asarray(a_star, dtype=int),
        "reg_star_pi": np.asarray(reg_star_pi, dtype=np.float32),
        "theta_samples": theta_samples,
        "mu_sample": mu_sample,
        "std_sample": std_sample,
    }
    if use_gp_cache and K == 1:
        ret.update(
            _compute_information_metrics(
                info_metrics_fn,
                mu=mu_sample[:, 0, 0],
                std=std_sample[:, 0, 0],
                sigma2_y=float(model.sigma2_Y),
                c=float(fixed_arm_value),
            )
        )
    return ret

__all__ = ["InformationMetricsFn", "thompson_sampling"]
