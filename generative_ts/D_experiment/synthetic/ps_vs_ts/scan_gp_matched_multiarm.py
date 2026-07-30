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

from generative_ts.D_experiment.synthetic.ps_vs_ts.search_ps_underperforming_two_arm import (
    _additive_rbf_kernel,
    _ps_draw_var_flat,
)


def _sample_independent_gp_arms(
    *,
    n_instances: int,
    n_arms: int,
    horizon: int,
    kernel: torch.Tensor,
    sigma2_y: float,
    arm_means: torch.Tensor,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    eye = torch.eye(horizon, dtype=torch.float32, device=device)
    jitter = 1e-6
    for _ in range(8):
        chol, info = torch.linalg.cholesky_ex(kernel + jitter * eye)
        if not bool(torch.any(info)):
            break
        jitter *= 10.0
    else:
        raise RuntimeError(f"kernel Cholesky failed after jitter={jitter:g}")

    eps = torch.randn(
        (n_instances, n_arms, horizon),
        dtype=torch.float32,
        device=device,
        generator=generator,
    )
    theta = torch.einsum("bat,st->bas", eps, chol)
    theta = theta + arm_means.view(1, int(n_arms), 1)
    reward = theta + math.sqrt(float(sigma2_y)) * torch.randn(
        theta.shape,
        dtype=torch.float32,
        device=device,
        generator=generator,
    )
    return theta, reward


def _run_policy_multiarm(
    *,
    policy: str,
    theta_base: torch.Tensor,
    reward_base: torch.Tensor,
    model_kernel: torch.Tensor,
    sigma2_y_model: float,
    arm_means: torch.Tensor,
    n_reps: int,
    path_batch_size: int,
    seed: int,
    store_raw: bool,
) -> dict:
    if policy not in {"TS", "PS"}:
        raise ValueError(f"unknown policy={policy}")

    device = theta_base.device
    n_instances, n_arms, horizon = theta_base.shape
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

            mu = torch.zeros((batch, n_arms, horizon), dtype=torch.float32, device=device)
            mu = mu + arm_means.view(1, int(n_arms), 1)
            sigma = model_kernel.expand(batch, n_arms, horizon, horizon).clone()
            cum_reg = torch.zeros((batch,), dtype=torch.float32, device=device)

            for t in range(horizon):
                mu_t = mu[:, :, t]
                var_t = torch.clamp(sigma[:, :, t, t], min=1e-12)
                if policy == "TS":
                    draw_var = var_t
                else:
                    flat_sigma = sigma.reshape(batch * n_arms, horizon, horizon)
                    draw_var = _ps_draw_var_flat(
                        flat_sigma,
                        t=t,
                        sigma2_y=float(sigma2_y_model),
                    ).reshape(batch, n_arms)
                    draw_var = torch.minimum(torch.clamp(draw_var, min=0.0), var_t)

                score = mu_t + torch.sqrt(torch.clamp(draw_var, min=0.0)) * torch.randn(
                    (batch, n_arms),
                    dtype=torch.float32,
                    device=device,
                    generator=generator,
                )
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
                for arm in range(n_arms):
                    mask = chosen == arm
                    if not bool(mask.any()):
                        continue
                    idx = torch.nonzero(mask, as_tuple=False).squeeze(1)
                    obs_var = torch.clamp(
                        sigma[idx, arm, t, t] + float(sigma2_y_model),
                        min=1e-12,
                    )
                    resid = reward[idx, arm, t] - mu[idx, arm, t]
                    k_vec = sigma[idx, arm, t + 1 :, t]
                    gain = k_vec / obs_var[:, None]
                    mu[idx, arm, t + 1 :] = mu[idx, arm, t + 1 :] + gain * resid[:, None]
                    sigma[idx, arm, t + 1 :, t + 1 :] = (
                        sigma[idx, arm, t + 1 :, t + 1 :]
                        - (k_vec[:, :, None] * k_vec[:, None, :]) / obs_var[:, None, None]
                    )
                    sigma[idx, arm, t + 1 :, t + 1 :] = 0.5 * (
                        sigma[idx, arm, t + 1 :, t + 1 :]
                        + sigma[idx, arm, t + 1 :, t + 1 :].transpose(-1, -2)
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
    plt.title("Matched independent-arm GP: TS vs PS")
    plt.grid(alpha=0.25)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scan matched independent multi-arm GP settings for PS worse than TS.")
    parser.add_argument("--horizon", type=int, default=200)
    parser.add_argument("--n-instances", type=int, default=128)
    parser.add_argument("--n-reps", type=int, default=4)
    parser.add_argument("--validate-instances", type=int, default=512)
    parser.add_argument("--validate-reps", type=int, default=40)
    parser.add_argument("--n-arms", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--tau-long", type=float, nargs="+", default=[20.0, 50.0, 100.0, 300.0])
    parser.add_argument("--amp-long", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    parser.add_argument("--tau-fast", type=float, nargs="+", default=[1.0])
    parser.add_argument("--amp-fast", type=float, nargs="+", default=[0.0])
    parser.add_argument("--sigma2-y", type=float, nargs="+", default=[0.1, 0.3, 1.0, 3.0])
    parser.add_argument("--incumbent-mean", type=float, nargs="+", default=[0.0])
    parser.add_argument("--challenger-mean", type=float, nargs="+", default=[0.0])
    parser.add_argument("--path-batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20260516)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out-dir", default=str(ARTIFACT_PLOTS_ROOT / 'ts/gp_matched_multiarm_ps_vs_ts'))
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
        (k, tl, al, tf, af, sy, im, cm)
        for k in args.n_arms
        for tl in args.tau_long
        for al in args.amp_long
        for tf in args.tau_fast
        for af in args.amp_fast
        for sy in args.sigma2_y
        for im in args.incumbent_mean
        for cm in args.challenger_mean
    ]

    for i, (n_arms, tau_l, amp_l, tau_f, amp_f, sigma2_y, incumbent_mean, challenger_mean) in enumerate(specs, start=1):
        kernel = _additive_rbf_kernel(
            horizon=args.horizon,
            tau_long=float(tau_l),
            amp_long=float(amp_l),
            tau_fast=float(tau_f),
            amp_fast=float(amp_f),
            device=device,
        )
        arm_means = torch.full((int(n_arms),), float(challenger_mean), dtype=torch.float32, device=device)
        arm_means[0] = float(incumbent_mean)
        theta, reward = _sample_independent_gp_arms(
            n_instances=args.n_instances,
            n_arms=int(n_arms),
            horizon=args.horizon,
            kernel=kernel,
            sigma2_y=float(sigma2_y),
            arm_means=arm_means,
            device=device,
            seed=args.seed + 17 * i,
        )
        print(
            f"[{i}/{len(specs)}] K={n_arms} tau_l={tau_l:g} amp_l={amp_l:g} "
            f"tau_f={tau_f:g} amp_f={amp_f:g} sigma2_y={sigma2_y:g} "
            f"mean0={incumbent_mean:g} mean_rest={challenger_mean:g}",
            flush=True,
        )
        ts = _run_policy_multiarm(
            policy="TS",
            theta_base=theta,
            reward_base=reward,
            model_kernel=kernel,
            sigma2_y_model=float(sigma2_y),
            arm_means=arm_means,
            n_reps=args.n_reps,
            path_batch_size=args.path_batch_size,
            seed=args.seed + 1000 * i,
            store_raw=False,
        )
        ps = _run_policy_multiarm(
            policy="PS",
            theta_base=theta,
            reward_base=reward,
            model_kernel=kernel,
            sigma2_y_model=float(sigma2_y),
            arm_means=arm_means,
            n_reps=args.n_reps,
            path_batch_size=args.path_batch_size,
            seed=args.seed + 1000 * i + 1,
            store_raw=False,
        )
        row = {
            "n_arms": int(n_arms),
            "tau_long": float(tau_l),
            "amp_long": float(amp_l),
            "tau_fast": float(tau_f),
            "amp_fast": float(amp_f),
            "sigma2_y": float(sigma2_y),
            "incumbent_mean": float(incumbent_mean),
            "challenger_mean": float(challenger_mean),
            "ts_final_regret_mean": ts["final_cumulative_regret_mean"],
            "ps_final_regret_mean": ps["final_cumulative_regret_mean"],
            "ps_minus_ts": ps["final_cumulative_regret_mean"] - ts["final_cumulative_regret_mean"],
            "ts_final_regret_std": ts["final_cumulative_regret_std"],
            "ps_final_regret_std": ps["final_cumulative_regret_std"],
        }
        rows.append(row)
        print(f"  gap PS-TS={row['ps_minus_ts']:.4f}", flush=True)

    rows = sorted(rows, key=lambda r: r["ps_minus_ts"], reverse=True)
    csv_path = out_dir / "matched_multiarm_ps_minus_ts_scan.csv"
    _write_rows(rows, csv_path)
    top = rows[0]

    kernel = _additive_rbf_kernel(
        horizon=args.horizon,
        tau_long=top["tau_long"],
        amp_long=top["amp_long"],
        tau_fast=top["tau_fast"],
        amp_fast=top["amp_fast"],
        device=device,
    )
    arm_means = torch.full((int(top["n_arms"]),), float(top["challenger_mean"]), dtype=torch.float32, device=device)
    arm_means[0] = float(top["incumbent_mean"])
    theta, reward = _sample_independent_gp_arms(
        n_instances=args.validate_instances,
        n_arms=top["n_arms"],
        horizon=args.horizon,
        kernel=kernel,
        sigma2_y=top["sigma2_y"],
        arm_means=arm_means,
        device=device,
        seed=args.seed + 991991,
    )
    ts = _run_policy_multiarm(
        policy="TS",
        theta_base=theta,
        reward_base=reward,
        model_kernel=kernel,
        sigma2_y_model=top["sigma2_y"],
        arm_means=arm_means,
        n_reps=args.validate_reps,
        path_batch_size=args.path_batch_size,
        seed=args.seed + 992001,
        store_raw=True,
    )
    ps = _run_policy_multiarm(
        policy="PS",
        theta_base=theta,
        reward_base=reward,
        model_kernel=kernel,
        sigma2_y_model=top["sigma2_y"],
        arm_means=arm_means,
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
        "protocol": "matched true GP model; independent arms; model kernel and arm means equal the data-generating process",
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
    summary_path = out_dir / "matched_multiarm_ps_minus_ts_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
