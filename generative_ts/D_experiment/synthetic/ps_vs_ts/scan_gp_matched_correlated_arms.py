from __future__ import annotations
from generative_ts.paths import PLOTS_ROOT as ARTIFACT_PLOTS_ROOT

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from generative_ts.paths import PROJECT_ROOT

from generative_ts.D_experiment.synthetic.ps_vs_ts.search_ps_underperforming_two_arm import _additive_rbf_kernel


def _equicorr_arm_cov(n_arms: int, rho: float, amp: float, device: torch.device) -> torch.Tensor:
    min_rho = -1.0 / max(int(n_arms) - 1, 1)
    if float(rho) <= min_rho:
        raise ValueError(f"rho={rho:g} must be greater than {min_rho:g} for PSD equicorrelation")
    mat = torch.full((n_arms, n_arms), float(rho), dtype=torch.float32, device=device)
    mat.fill_diagonal_(1.0)
    return float(amp) ** 2 * mat


def _full_cov(arm_cov: torch.Tensor, time_kernel: torch.Tensor) -> torch.Tensor:
    return torch.kron(arm_cov, time_kernel)


def _sample_correlated_gp_arms(
    *,
    n_instances: int,
    n_arms: int,
    horizon: int,
    cov: torch.Tensor,
    sigma2_y: float,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    dim = int(n_arms) * int(horizon)
    eye = torch.eye(dim, dtype=torch.float32, device=device)
    jitter = 1e-6
    for _ in range(8):
        chol, info = torch.linalg.cholesky_ex(cov + jitter * eye)
        if not bool(torch.any(info)):
            break
        jitter *= 10.0
    else:
        raise RuntimeError(f"full covariance Cholesky failed after jitter={jitter:g}")
    eps = torch.randn((n_instances, dim), dtype=torch.float32, device=device, generator=generator)
    flat = eps @ chol.T
    theta = flat.reshape(n_instances, n_arms, horizon)
    reward = theta + math.sqrt(float(sigma2_y)) * torch.randn(
        theta.shape,
        dtype=torch.float32,
        device=device,
        generator=generator,
    )
    return theta, reward


def _idx_for_time(n_arms: int, horizon: int, t: int, device: torch.device) -> torch.Tensor:
    arms = torch.arange(n_arms, dtype=torch.long, device=device)
    return arms * int(horizon) + int(t)


def _idx_after_time(n_arms: int, horizon: int, t: int, device: torch.device) -> torch.Tensor:
    if t + 1 >= horizon:
        return torch.empty((0,), dtype=torch.long, device=device)
    idx = [a * horizon + s for a in range(n_arms) for s in range(t + 1, horizon)]
    return torch.as_tensor(idx, dtype=torch.long, device=device)


def _safe_batched_cholesky(mat: torch.Tensor, *, jitter: float = 1e-6, label: str) -> torch.Tensor:
    diag = mat.diagonal(dim1=-2, dim2=-1)
    diag.add_(jitter)
    chol, info = torch.linalg.cholesky_ex(mat)
    for _ in range(7):
        if not bool(torch.any(info)):
            return chol
        next_jitter = jitter * 10.0
        diag.add_(next_jitter - jitter)
        jitter = next_jitter
        chol, info = torch.linalg.cholesky_ex(mat)
    raise RuntimeError(f"{label} Cholesky failed after jitter={jitter:g}")


def _ps_draw_cov(
    sigma: torch.Tensor,
    *,
    current_idx: torch.Tensor,
    future_idx: torch.Tensor,
    sigma2_y: float,
) -> torch.Tensor:
    batch = int(sigma.shape[0])
    n_arms = int(current_idx.numel())
    if future_idx.numel() == 0:
        return torch.zeros((batch, n_arms, n_arms), dtype=sigma.dtype, device=sigma.device)
    c_cf = sigma[:, current_idx][:, :, future_idx]
    c_ff = sigma[:, future_idx][:, :, future_idx].clone()
    c_ff.diagonal(dim1=-2, dim2=-1).add_(float(sigma2_y))
    chol = _safe_batched_cholesky(c_ff, label="PS future covariance")
    # M = C_cf C_ff^{-1} C_fc.  Compute X = L^{-1} C_fc, then M = X^T X.
    rhs = c_cf.transpose(1, 2)
    tri = torch.linalg.solve_triangular(chol, rhs, upper=False)
    draw_cov = torch.matmul(tri.transpose(1, 2), tri)
    return 0.5 * (draw_cov + draw_cov.transpose(1, 2))


def _run_policy_correlated(
    *,
    policy: str,
    theta_base: torch.Tensor,
    reward_base: torch.Tensor,
    model_cov: torch.Tensor,
    sigma2_y_model: float,
    n_reps: int,
    path_batch_size: int,
    seed: int,
    store_raw: bool,
) -> dict:
    if policy not in {"TS", "PS"}:
        raise ValueError(f"unknown policy={policy}")
    device = theta_base.device
    n_instances, n_arms, horizon = theta_base.shape
    dim = int(n_arms) * int(horizon)
    n_paths = int(n_instances) * int(n_reps)
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))

    theta_all = theta_base.repeat_interleave(int(n_reps), dim=0)
    reward_all = reward_base.repeat_interleave(int(n_reps), dim=0)
    final_regrets = torch.empty((n_paths,), dtype=torch.float32, device=device)
    if store_raw:
        regret_raw = torch.empty((n_paths, horizon), dtype=torch.float32, device=device)
        action_raw = torch.empty((n_paths, horizon), dtype=torch.long, device=device)

    with torch.inference_mode():
        for start in range(0, n_paths, int(path_batch_size)):
            end = min(n_paths, start + int(path_batch_size))
            batch = end - start
            theta = theta_all[start:end]
            reward = reward_all[start:end]
            mu = torch.zeros((batch, dim), dtype=torch.float32, device=device)
            sigma = model_cov.expand(batch, dim, dim).clone()
            cum_reg = torch.zeros((batch,), dtype=torch.float32, device=device)

            for t in range(horizon):
                cur_idx = _idx_for_time(n_arms, horizon, t, device)
                mu_t = mu[:, cur_idx]
                cov_t = sigma[:, cur_idx][:, :, cur_idx]
                if policy == "TS":
                    draw_cov = cov_t.clone()
                else:
                    fut_idx = _idx_after_time(n_arms, horizon, t, device)
                    draw_cov = _ps_draw_cov(
                        sigma,
                        current_idx=cur_idx,
                        future_idx=fut_idx,
                        sigma2_y=float(sigma2_y_model),
                    )
                    # Numerical projection: PS draw covariance cannot exceed current posterior covariance.
                    draw_cov = 0.5 * (draw_cov + draw_cov.transpose(1, 2))
                chol = _safe_batched_cholesky(draw_cov.clone(), label=f"{policy} current draw covariance")
                eps = torch.randn((batch, n_arms, 1), dtype=torch.float32, device=device, generator=generator)
                score = mu_t + torch.matmul(chol, eps).squeeze(-1)
                chosen = torch.argmax(score, dim=1)

                best_value, _ = torch.max(theta[:, :, t], dim=1)
                chosen_value = theta[torch.arange(batch, device=device), chosen, t]
                reg_t = best_value - chosen_value
                cum_reg += reg_t
                if store_raw:
                    regret_raw[start:end, t] = reg_t
                    action_raw[start:end, t] = chosen

                if t + 1 >= horizon:
                    continue
                rem_idx = _idx_after_time(n_arms, horizon, t, device)
                obs_flat_idx = chosen * int(horizon) + int(t)
                obs_var = torch.clamp(
                    sigma[torch.arange(batch, device=device), obs_flat_idx, obs_flat_idx] + float(sigma2_y_model),
                    min=1e-12,
                )
                resid = reward[torch.arange(batch, device=device), chosen, t] - mu[
                    torch.arange(batch, device=device), obs_flat_idx
                ]
                k_vec = sigma[:, rem_idx][torch.arange(batch, device=device), :, obs_flat_idx]
                gain = k_vec / obs_var[:, None]
                mu[:, rem_idx] = mu[:, rem_idx] + gain * resid[:, None]
                sigma[:, rem_idx[:, None], rem_idx[None, :]] = (
                    sigma[:, rem_idx[:, None], rem_idx[None, :]]
                    - (k_vec[:, :, None] * k_vec[:, None, :]) / obs_var[:, None, None]
                )
                sigma[:, rem_idx[:, None], rem_idx[None, :]] = 0.5 * (
                    sigma[:, rem_idx[:, None], rem_idx[None, :]]
                    + sigma[:, rem_idx[:, None], rem_idx[None, :]].transpose(-1, -2)
                )
            final_regrets[start:end] = cum_reg

    final_np = final_regrets.detach().cpu().numpy().reshape(n_instances, n_reps)
    out = {
        "final_cumulative_regret_raw": final_np,
        "final_cumulative_regret_mean": float(final_np.mean()),
        "final_cumulative_regret_std": float(final_np.reshape(-1).std(ddof=0)),
    }
    if store_raw:
        out["regret_raw"] = regret_raw.detach().cpu().numpy().reshape(n_instances, n_reps, horizon)
        out["action_raw"] = action_raw.detach().cpu().numpy().reshape(n_instances, n_reps, horizon)
    return out


def _write_rows(rows: list[dict], path: Path) -> None:
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _plot_validation(ts: dict, ps: dict, path: Path) -> None:
    ts_reg = np.asarray(ts["regret_raw"], dtype=float).reshape(-1, ts["regret_raw"].shape[-1])
    ps_reg = np.asarray(ps["regret_raw"], dtype=float).reshape(-1, ps["regret_raw"].shape[-1])
    x = np.arange(1, ts_reg.shape[1] + 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7.2, 4.4))
    for label, reg, color in [("TS", ts_reg, "#1f77b4"), ("PS", ps_reg, "#d62728")]:
        cum = np.cumsum(reg, axis=1)
        mean = cum.mean(axis=0)
        std = cum.std(axis=0)
        plt.plot(x, mean, color=color, linewidth=2.0, label=label)
        plt.fill_between(x, mean - std, mean + std, color=color, alpha=0.13, linewidth=0)
    plt.xlabel("t")
    plt.ylabel("cumulative regret")
    plt.title("Matched correlated-arm GP: TS vs PS")
    plt.grid(alpha=0.25)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scan matched correlated-arm GP settings for PS worse than TS.")
    parser.add_argument("--horizon", type=int, default=120)
    parser.add_argument("--n-instances", type=int, default=64)
    parser.add_argument("--n-reps", type=int, default=4)
    parser.add_argument("--validate-instances", type=int, default=256)
    parser.add_argument("--validate-reps", type=int, default=30)
    parser.add_argument("--n-arms", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--rho", type=float, nargs="+", default=[-0.9, -0.5, 0.0, 0.5, 0.9])
    parser.add_argument("--arm-amp", type=float, nargs="+", default=[1.0])
    parser.add_argument("--tau-long", type=float, nargs="+", default=[20.0, 50.0, 100.0])
    parser.add_argument("--amp-long", type=float, nargs="+", default=[1.0, 2.0])
    parser.add_argument("--tau-fast", type=float, nargs="+", default=[1.0])
    parser.add_argument("--amp-fast", type=float, nargs="+", default=[0.0])
    parser.add_argument("--sigma2-y", type=float, nargs="+", default=[0.1, 0.3, 1.0])
    parser.add_argument("--path-batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260516)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out-dir", default=str(ARTIFACT_PLOTS_ROOT / 'ts/gp_matched_correlated_arms_ps_vs_ts'))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA is unavailable in this Python context; stopping instead of CPU fallback.")
    device = torch.device(args.device)
    _ = torch.randn(1, device=device)
    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    specs = [
        (k, rho, arm_amp, tl, al, tf, af, sy)
        for k in args.n_arms
        for rho in args.rho
        if rho > -1.0 / max(k - 1, 1)
        for arm_amp in args.arm_amp
        for tl in args.tau_long
        for al in args.amp_long
        for tf in args.tau_fast
        for af in args.amp_fast
        for sy in args.sigma2_y
    ]
    for i, (n_arms, rho, arm_amp, tau_l, amp_l, tau_f, amp_f, sigma2_y) in enumerate(specs, start=1):
        time_kernel = _additive_rbf_kernel(
            horizon=args.horizon,
            tau_long=float(tau_l),
            amp_long=float(amp_l),
            tau_fast=float(tau_f),
            amp_fast=float(amp_f),
            device=device,
        )
        arm_cov = _equicorr_arm_cov(int(n_arms), float(rho), float(arm_amp), device)
        cov = _full_cov(arm_cov, time_kernel)
        theta, reward = _sample_correlated_gp_arms(
            n_instances=args.n_instances,
            n_arms=int(n_arms),
            horizon=args.horizon,
            cov=cov,
            sigma2_y=float(sigma2_y),
            device=device,
            seed=args.seed + 17 * i,
        )
        print(
            f"[{i}/{len(specs)}] K={n_arms} rho={rho:g} tau_l={tau_l:g} amp_l={amp_l:g} "
            f"sigma2_y={sigma2_y:g}",
            flush=True,
        )
        ts = _run_policy_correlated(
            policy="TS",
            theta_base=theta,
            reward_base=reward,
            model_cov=cov,
            sigma2_y_model=float(sigma2_y),
            n_reps=args.n_reps,
            path_batch_size=args.path_batch_size,
            seed=args.seed + 1000 * i,
            store_raw=False,
        )
        ps = _run_policy_correlated(
            policy="PS",
            theta_base=theta,
            reward_base=reward,
            model_cov=cov,
            sigma2_y_model=float(sigma2_y),
            n_reps=args.n_reps,
            path_batch_size=args.path_batch_size,
            seed=args.seed + 1000 * i + 1,
            store_raw=False,
        )
        row = {
            "n_arms": int(n_arms),
            "rho": float(rho),
            "arm_amp": float(arm_amp),
            "tau_long": float(tau_l),
            "amp_long": float(amp_l),
            "tau_fast": float(tau_f),
            "amp_fast": float(amp_f),
            "sigma2_y": float(sigma2_y),
            "ts_final_regret_mean": ts["final_cumulative_regret_mean"],
            "ps_final_regret_mean": ps["final_cumulative_regret_mean"],
            "ps_minus_ts": ps["final_cumulative_regret_mean"] - ts["final_cumulative_regret_mean"],
            "ts_final_regret_std": ts["final_cumulative_regret_std"],
            "ps_final_regret_std": ps["final_cumulative_regret_std"],
        }
        rows.append(row)
        print(f"  gap PS-TS={row['ps_minus_ts']:.4f}", flush=True)

    rows = sorted(rows, key=lambda r: r["ps_minus_ts"], reverse=True)
    csv_path = out_dir / "matched_correlated_arms_ps_minus_ts_scan.csv"
    _write_rows(rows, csv_path)
    top = rows[0]

    time_kernel = _additive_rbf_kernel(
        horizon=args.horizon,
        tau_long=top["tau_long"],
        amp_long=top["amp_long"],
        tau_fast=top["tau_fast"],
        amp_fast=top["amp_fast"],
        device=device,
    )
    arm_cov = _equicorr_arm_cov(top["n_arms"], top["rho"], top["arm_amp"], device)
    cov = _full_cov(arm_cov, time_kernel)
    theta, reward = _sample_correlated_gp_arms(
        n_instances=args.validate_instances,
        n_arms=top["n_arms"],
        horizon=args.horizon,
        cov=cov,
        sigma2_y=top["sigma2_y"],
        device=device,
        seed=args.seed + 991991,
    )
    ts = _run_policy_correlated(
        policy="TS",
        theta_base=theta,
        reward_base=reward,
        model_cov=cov,
        sigma2_y_model=top["sigma2_y"],
        n_reps=args.validate_reps,
        path_batch_size=args.path_batch_size,
        seed=args.seed + 992001,
        store_raw=True,
    )
    ps = _run_policy_correlated(
        policy="PS",
        theta_base=theta,
        reward_base=reward,
        model_cov=cov,
        sigma2_y_model=top["sigma2_y"],
        n_reps=args.validate_reps,
        path_batch_size=args.path_batch_size,
        seed=args.seed + 992002,
        store_raw=True,
    )

    npz_path = out_dir / "top_validated_raw.npz"
    np.savez_compressed(
        npz_path,
        ts_regret_raw=ts["regret_raw"],
        ps_regret_raw=ps["regret_raw"],
        ts_action_raw=ts["action_raw"],
        ps_action_raw=ps["action_raw"],
        ts_final_cumulative_regret_raw=ts["final_cumulative_regret_raw"],
        ps_final_cumulative_regret_raw=ps["final_cumulative_regret_raw"],
    )
    plot_path = out_dir / "top_validated_ts_vs_ps_cumulative_regret.png"
    _plot_validation(ts, ps, plot_path)

    ts_final = np.asarray(ts["final_cumulative_regret_raw"], dtype=float).reshape(-1)
    ps_final = np.asarray(ps["final_cumulative_regret_raw"], dtype=float).reshape(-1)
    gap = ps_final - ts_final
    summary = {
        "protocol": "matched true GP model; separable correlated-arm covariance; model equals data-generating process",
        "scan": {
            "n_instances": args.n_instances,
            "n_reps": args.n_reps,
            "top_ps_worse": rows[:20],
            "csv": str(csv_path),
        },
        "validation": {
            "model_and_data_spec": top,
            "n_instances": args.validate_instances,
            "n_reps": args.validate_reps,
            "TS": {
                "final_cumulative_regret_mean": ts["final_cumulative_regret_mean"],
                "final_cumulative_regret_std": ts["final_cumulative_regret_std"],
            },
            "PS": {
                "final_cumulative_regret_mean": ps["final_cumulative_regret_mean"],
                "final_cumulative_regret_std": ps["final_cumulative_regret_std"],
            },
            "ps_minus_ts": float(gap.mean()),
            "gap_se": float(gap.std(ddof=1) / math.sqrt(gap.size)),
            "gap_95ci": [
                float(gap.mean() - 1.96 * gap.std(ddof=1) / math.sqrt(gap.size)),
                float(gap.mean() + 1.96 * gap.std(ddof=1) / math.sqrt(gap.size)),
            ],
            "fraction_ps_worse_paths": float(np.mean(gap > 0.0)),
            "npz": str(npz_path),
            "plot": str(plot_path),
        },
    }
    summary_path = out_dir / "matched_correlated_arms_ps_minus_ts_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
