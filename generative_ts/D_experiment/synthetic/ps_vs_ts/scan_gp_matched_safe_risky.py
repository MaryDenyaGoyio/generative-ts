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
    _run_policy_two_arm,
)


def _sample_safe_risky(
    *,
    n_instances: int,
    horizon: int,
    kernel: torch.Tensor,
    sigma2_y: float,
    device: torch.device,
    seed: int,
    arm_mode: str,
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
    if arm_mode == "safe_risky":
        eps = torch.randn((n_instances, horizon), dtype=torch.float32, device=device, generator=generator)
        risky = eps @ chol.T
        theta = torch.zeros((n_instances, 2, horizon), dtype=torch.float32, device=device)
        theta[:, 1, :] = risky
        reward = theta.clone()
        reward[:, 1, :] = reward[:, 1, :] + math.sqrt(float(sigma2_y)) * torch.randn(
            (n_instances, horizon), dtype=torch.float32, device=device, generator=generator
        )
    elif arm_mode == "independent_two_arm":
        eps = torch.randn((n_instances, 2, horizon), dtype=torch.float32, device=device, generator=generator)
        theta = torch.einsum("bkt,st->bks", eps, chol)
        reward = theta + math.sqrt(float(sigma2_y)) * torch.randn(
            theta.shape, dtype=torch.float32, device=device, generator=generator
        )
    else:
        raise ValueError(f"unknown arm_mode={arm_mode}")
    return theta, reward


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
    plt.title("Matched safe/risky GP: TS vs PS")
    plt.grid(alpha=0.25)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scan matched safe/risky additive-RBF GP settings for PS worse than TS.")
    parser.add_argument("--horizon", type=int, default=300)
    parser.add_argument("--n-instances", type=int, default=128)
    parser.add_argument("--n-reps", type=int, default=4)
    parser.add_argument("--validate-instances", type=int, default=512)
    parser.add_argument("--validate-reps", type=int, default=80)
    parser.add_argument("--tau-long", type=float, nargs="+", default=[10.0, 20.0, 50.0, 100.0])
    parser.add_argument("--amp-long", type=float, nargs="+", default=[0.3, 0.7, 1.0, 1.5, 2.0])
    parser.add_argument("--tau-fast", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0, 3.0, 5.0])
    parser.add_argument("--amp-fast", type=float, nargs="+", default=[0.0, 0.3, 0.7, 1.0, 1.5, 2.0])
    parser.add_argument("--sigma2-y", type=float, nargs="+", default=[0.03, 0.1, 0.3])
    parser.add_argument("--path-batch-size", type=int, default=512)
    parser.add_argument("--arm-mode", choices=["safe_risky", "independent_two_arm"], default="safe_risky")
    parser.add_argument("--seed", type=int, default=20260516)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out-dir", default=str(ARTIFACT_PLOTS_ROOT / 'ts/gp_matched_safe_risky_ps_vs_ts'))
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
        (tl, al, tf, af, sy)
        for tl in args.tau_long
        for al in args.amp_long
        for tf in args.tau_fast
        for af in args.amp_fast
        for sy in args.sigma2_y
    ]
    for i, (tau_l, amp_l, tau_f, amp_f, sigma2_y) in enumerate(specs, start=1):
        kernel = _additive_rbf_kernel(
            horizon=args.horizon,
            tau_long=float(tau_l),
            amp_long=float(amp_l),
            tau_fast=float(tau_f),
            amp_fast=float(amp_f),
            device=device,
        )
        theta, reward = _sample_safe_risky(
            n_instances=args.n_instances,
            horizon=args.horizon,
            kernel=kernel,
            sigma2_y=float(sigma2_y),
            device=device,
            seed=args.seed + 17 * i,
            arm_mode=args.arm_mode,
        )
        print(
            f"[{i}/{len(specs)}] tau_l={tau_l:g} amp_l={amp_l:g} tau_f={tau_f:g} amp_f={amp_f:g} sigma2_y={sigma2_y:g}",
            flush=True,
        )
        ts = _run_policy_two_arm(
            policy="TS",
            theta_base=theta,
            reward_base=reward,
            model_kernel=kernel,
            sigma2_y_model=float(sigma2_y),
            n_reps=args.n_reps,
            path_batch_size=args.path_batch_size,
            seed=args.seed + 1000 * i,
            store_raw=False,
            safe_arm_zero=args.arm_mode == "safe_risky",
            model_arm_offsets=(0.0, 0.0),
        )
        ps = _run_policy_two_arm(
            policy="PS",
            theta_base=theta,
            reward_base=reward,
            model_kernel=kernel,
            sigma2_y_model=float(sigma2_y),
            n_reps=args.n_reps,
            path_batch_size=args.path_batch_size,
            seed=args.seed + 1000 * i + 1,
            store_raw=False,
            safe_arm_zero=args.arm_mode == "safe_risky",
            model_arm_offsets=(0.0, 0.0),
        )
        row = {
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
    csv_path = out_dir / "matched_safe_risky_ps_minus_ts_scan.csv"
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
    theta, reward = _sample_safe_risky(
        n_instances=args.validate_instances,
        horizon=args.horizon,
        kernel=kernel,
        sigma2_y=top["sigma2_y"],
        device=device,
        seed=args.seed + 991991,
        arm_mode=args.arm_mode,
    )
    ts = _run_policy_two_arm(
        policy="TS",
        theta_base=theta,
        reward_base=reward,
        model_kernel=kernel,
        sigma2_y_model=top["sigma2_y"],
        n_reps=args.validate_reps,
        path_batch_size=args.path_batch_size,
        seed=args.seed + 992001,
        store_raw=True,
        safe_arm_zero=args.arm_mode == "safe_risky",
        model_arm_offsets=(0.0, 0.0),
    )
    ps = _run_policy_two_arm(
        policy="PS",
        theta_base=theta,
        reward_base=reward,
        model_kernel=kernel,
        sigma2_y_model=top["sigma2_y"],
        n_reps=args.validate_reps,
        path_batch_size=args.path_batch_size,
        seed=args.seed + 992002,
        store_raw=True,
        safe_arm_zero=args.arm_mode == "safe_risky",
        model_arm_offsets=(0.0, 0.0),
    )
    npz_path = out_dir / "top_validated_raw.npz"
    np.savez(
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
        "protocol": "matched true GP model; model kernel equals data-generating kernel; prior mean is zero",
        "arm_mode": args.arm_mode,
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
    summary_path = out_dir / "matched_safe_risky_ps_minus_ts_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
