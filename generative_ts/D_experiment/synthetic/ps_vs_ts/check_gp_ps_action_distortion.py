from __future__ import annotations
from generative_ts.paths import PLOTS_ROOT as ARTIFACT_PLOTS_ROOT

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from generative_ts.paths import PROJECT_ROOT

from generative_ts.D_experiment.synthetic.ps_vs_ts.search_ps_underperforming_two_arm import _additive_rbf_kernel, _ps_draw_var_flat


def _normal_cdf(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def _sample_safe_risky_data(
    *,
    n_paths: int,
    horizon: int,
    sigma2_y: float,
    tau_long: float,
    amp_long: float,
    tau_fast: float,
    amp_fast: float,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    kernel = _additive_rbf_kernel(
        horizon=horizon,
        tau_long=tau_long,
        amp_long=amp_long,
        tau_fast=tau_fast,
        amp_fast=amp_fast,
        device=device,
    )
    eye = torch.eye(horizon, dtype=torch.float32, device=device)
    chol = torch.linalg.cholesky(kernel + 1e-6 * eye)
    eps = torch.randn((n_paths, horizon), dtype=torch.float32, device=device, generator=generator)
    theta = eps @ chol.T
    reward = theta + math.sqrt(float(sigma2_y)) * torch.randn(
        theta.shape,
        dtype=torch.float32,
        device=device,
        generator=generator,
    )
    return theta, reward, kernel


def _collect_under_ts_histories(
    *,
    theta: torch.Tensor,
    reward: torch.Tensor,
    kernel: torch.Tensor,
    sigma2_y: float,
    path_batch_size: int,
    seed: int,
) -> dict[str, np.ndarray]:
    device = theta.device
    n_paths, horizon = theta.shape
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))

    z_ts_out = torch.empty((n_paths, horizon), dtype=torch.float32, device=device)
    q_ts_out = torch.empty((n_paths, horizon), dtype=torch.float32, device=device)
    q_ps_out = torch.empty((n_paths, horizon), dtype=torch.float32, device=device)
    mu_out = torch.empty((n_paths, horizon), dtype=torch.float32, device=device)
    var_ts_out = torch.empty((n_paths, horizon), dtype=torch.float32, device=device)
    var_ps_out = torch.empty((n_paths, horizon), dtype=torch.float32, device=device)
    imm_diff_out = torch.empty((n_paths, horizon), dtype=torch.float32, device=device)

    with torch.inference_mode():
        for start in range(0, n_paths, path_batch_size):
            end = min(n_paths, start + path_batch_size)
            batch = end - start
            mu = torch.zeros((batch, horizon), dtype=torch.float32, device=device)
            sigma = kernel.expand(batch, horizon, horizon).clone()
            theta_b = theta[start:end]
            reward_b = reward[start:end]

            for t in range(horizon):
                mu_t = mu[:, t]
                var_ts = torch.clamp(sigma[:, t, t], min=1e-12)
                var_ps = torch.clamp(_ps_draw_var_flat(sigma, t=t, sigma2_y=sigma2_y), min=0.0)
                q_ts = _normal_cdf(mu_t / torch.sqrt(var_ts))
                q_ps = torch.where(
                    var_ps > 1e-12,
                    _normal_cdf(mu_t / torch.sqrt(torch.clamp(var_ps, min=1e-12))),
                    torch.where(mu_t > 0.0, torch.ones_like(mu_t), torch.where(mu_t < 0.0, torch.zeros_like(mu_t), torch.full_like(mu_t, 0.5))),
                )

                z_ts_out[start:end, t] = mu_t / torch.sqrt(var_ts)
                q_ts_out[start:end, t] = q_ts
                q_ps_out[start:end, t] = q_ps
                mu_out[start:end, t] = mu_t
                var_ts_out[start:end, t] = var_ts
                var_ps_out[start:end, t] = var_ps
                imm_diff_out[start:end, t] = -(q_ps - q_ts) * mu_t

                if t + 1 >= horizon:
                    continue
                ts_draw = mu_t + torch.sqrt(var_ts) * torch.randn((batch,), dtype=torch.float32, device=device, generator=generator)
                choose_risky = ts_draw > 0.0
                if not bool(choose_risky.any()):
                    continue
                idx = torch.nonzero(choose_risky, as_tuple=False).squeeze(1)
                obs_var = torch.clamp(sigma[idx, t, t] + float(sigma2_y), min=1e-12)
                resid = reward_b[idx, t] - mu[idx, t]
                k_vec = sigma[idx, t + 1 :, t]
                gain = k_vec / obs_var[:, None]
                mu[idx, t + 1 :] = mu[idx, t + 1 :] + gain * resid[:, None]
                sigma[idx, t + 1 :, t + 1 :] = (
                    sigma[idx, t + 1 :, t + 1 :]
                    - (k_vec[:, :, None] * k_vec[:, None, :]) / obs_var[:, None, None]
                )
                sigma[idx, t + 1 :, t + 1 :] = 0.5 * (
                    sigma[idx, t + 1 :, t + 1 :] + sigma[idx, t + 1 :, t + 1 :].transpose(-1, -2)
                )

    return {
        "z_ts": z_ts_out.cpu().numpy(),
        "q_ts": q_ts_out.cpu().numpy(),
        "q_ps": q_ps_out.cpu().numpy(),
        "mu": mu_out.cpu().numpy(),
        "var_ts": var_ts_out.cpu().numpy(),
        "var_ps": var_ps_out.cpu().numpy(),
        "immediate_bayes_regret_diff_ps_minus_ts": imm_diff_out.cpu().numpy(),
    }


def _plot(metrics: dict[str, np.ndarray], out_path: Path) -> None:
    z = metrics["z_ts"].reshape(-1)
    dq = (metrics["q_ps"] - metrics["q_ts"]).reshape(-1)
    diff = metrics["immediate_bayes_regret_diff_ps_minus_ts"].reshape(-1)
    rng = np.random.default_rng(20260516)
    take = rng.choice(z.size, size=min(60000, z.size), replace=False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2))
    axes[0].scatter(z[take], dq[take], s=3, alpha=0.08, color="#1f77b4", linewidths=0)
    axes[0].axhline(0.0, color="black", linewidth=1.0, alpha=0.7)
    axes[0].axvline(0.0, color="black", linewidth=1.0, alpha=0.7)
    axes[0].set_xlabel(r"$m_t / \sqrt{\Sigma_{tt}}$")
    axes[0].set_ylabel(r"$q_{\mathrm{PS}} - q_{\mathrm{TS}}$")
    axes[0].set_title("action probability distortion")
    axes[0].grid(alpha=0.25)

    axes[1].hist(diff, bins=100, color="#d62728", alpha=0.8)
    axes[1].axvline(0.0, color="black", linewidth=1.0, alpha=0.7)
    axes[1].set_xlabel(r"$\Delta^{\mathrm{imm}}_{\mathrm{PS}}-\Delta^{\mathrm{imm}}_{\mathrm{TS}}$")
    axes[1].set_ylabel("count")
    axes[1].set_title("immediate Bayes regret difference")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check whether GP PS distorts action probability like the HMM case.")
    parser.add_argument("--horizon", type=int, default=300)
    parser.add_argument("--n-paths", type=int, default=20000)
    parser.add_argument("--tau-long", type=float, default=20.0)
    parser.add_argument("--amp-long", type=float, default=1.0)
    parser.add_argument("--tau-fast", type=float, default=3.0)
    parser.add_argument("--amp-fast", type=float, default=0.3)
    parser.add_argument("--sigma2-y", type=float, default=0.1)
    parser.add_argument("--path-batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20260516)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out-dir", default=str(ARTIFACT_PLOTS_ROOT / 'ts/gp_ps_action_distortion'))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA is unavailable in this Python context; stopping instead of CPU fallback.")
    device = torch.device(args.device)
    _ = torch.randn(1, device=device)

    theta, reward, kernel = _sample_safe_risky_data(
        n_paths=args.n_paths,
        horizon=args.horizon,
        sigma2_y=args.sigma2_y,
        tau_long=args.tau_long,
        amp_long=args.amp_long,
        tau_fast=args.tau_fast,
        amp_fast=args.amp_fast,
        device=device,
        seed=args.seed,
    )
    metrics = _collect_under_ts_histories(
        theta=theta,
        reward=reward,
        kernel=kernel,
        sigma2_y=args.sigma2_y,
        path_batch_size=args.path_batch_size,
        seed=args.seed + 1,
    )

    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "gp_ps_action_distortion_raw.npz"
    np.savez_compressed(npz_path, **metrics)
    plot_path = out_dir / "gp_ps_action_distortion.png"
    _plot(metrics, plot_path)

    mu = metrics["mu"].reshape(-1)
    dq = (metrics["q_ps"] - metrics["q_ts"]).reshape(-1)
    var_ratio = (metrics["var_ps"] / np.maximum(metrics["var_ts"], 1e-12)).reshape(-1)
    imm_diff = metrics["immediate_bayes_regret_diff_ps_minus_ts"].reshape(-1)
    nonzero_mu = np.abs(mu) > 1e-7
    summary = {
        "setting": {
            "safe_arm": "R_{t,0}=0",
            "risky_arm": "theta_{1:T,1} ~ N(0, K_L+K_F), R=theta+epsilon",
            "tau_long": args.tau_long,
            "amp_long": args.amp_long,
            "tau_fast": args.tau_fast,
            "amp_fast": args.amp_fast,
            "sigma2_y": args.sigma2_y,
            "histories": "posterior states collected under TS actions",
            "n_paths": args.n_paths,
            "horizon": args.horizon,
        },
        "checks": {
            "mean_var_ps_over_var_ts": float(np.mean(var_ratio)),
            "median_var_ps_over_var_ts": float(np.median(var_ratio)),
            "fraction_qps_minus_qts_same_sign_as_mu": float(np.mean((dq[nonzero_mu] * mu[nonzero_mu]) >= -1e-8)),
            "mean_qps_minus_qts_when_mu_positive": float(np.mean(dq[mu > 1e-7])),
            "mean_qps_minus_qts_when_mu_negative": float(np.mean(dq[mu < -1e-7])),
            "mean_immediate_bayes_regret_diff_ps_minus_ts": float(np.mean(imm_diff)),
            "fraction_immediate_bayes_regret_diff_positive": float(np.mean(imm_diff > 1e-8)),
        },
        "outputs": {"npz": str(npz_path), "plot": str(plot_path)},
    }
    summary_path = out_dir / "gp_ps_action_distortion_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
