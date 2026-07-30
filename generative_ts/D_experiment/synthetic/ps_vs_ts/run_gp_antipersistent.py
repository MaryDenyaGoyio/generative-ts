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

from generative_ts.D_experiment.synthetic.ps_vs_ts.search_ps_underperforming_two_arm import _run_policy_two_arm


def _ar1_kernel(*, horizon: int, rho: float, amp: float, device: torch.device) -> torch.Tensor:
    idx = torch.arange(horizon, dtype=torch.long, device=device)
    lag = torch.abs(idx[:, None] - idx[None, :])
    sign = torch.where(lag % 2 == 0, 1.0, -1.0) if rho < 0 else 1.0
    return float(amp) ** 2 * sign * (abs(float(rho)) ** lag.to(torch.float32))


def _sample_safe_risky_gp(
    *,
    n_instances: int,
    horizon: int,
    rho: float,
    amp: float,
    sigma2_y: float,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    kernel = _ar1_kernel(horizon=horizon, rho=rho, amp=amp, device=device)
    eye = torch.eye(horizon, dtype=torch.float32, device=device)
    chol = torch.linalg.cholesky(kernel + 1e-6 * eye)
    eps = torch.randn((n_instances, horizon), dtype=torch.float32, device=device, generator=generator)
    risky = eps @ chol.T
    theta = torch.zeros((n_instances, 2, horizon), dtype=torch.float32, device=device)
    theta[:, 1, :] = risky
    reward = theta.clone()
    reward[:, 1, :] = reward[:, 1, :] + math.sqrt(float(sigma2_y)) * torch.randn(
        (n_instances, horizon),
        dtype=torch.float32,
        device=device,
        generator=generator,
    )
    return theta, reward, kernel


def _plot(ts: dict, ps: dict, out_path: Path) -> None:
    ts_reg = np.asarray(ts["regret_raw"], dtype=float).reshape(-1, ts["regret_raw"].shape[-1])
    ps_reg = np.asarray(ps["regret_raw"], dtype=float).reshape(-1, ps["regret_raw"].shape[-1])
    x = np.arange(1, ts_reg.shape[1] + 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7.2, 4.4))
    for label, arr, color in [("TS", ts_reg, "#1f77b4"), ("PS", ps_reg, "#d62728")]:
        cum = np.cumsum(arr, axis=1)
        mean = cum.mean(axis=0)
        std = cum.std(axis=0)
        plt.plot(x, mean, color=color, linewidth=2.0, label=label)
        plt.fill_between(x, mean - std, mean + std, color=color, alpha=0.13, linewidth=0)
    plt.xlabel("t")
    plt.ylabel("cumulative regret")
    plt.title("Anti-persistent GP risky arm: TS vs PS")
    plt.grid(alpha=0.25)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TS vs PS for safe arm 0 and anti-persistent GP risky arm.")
    parser.add_argument("--horizon", type=int, default=300)
    parser.add_argument("--n-instances", type=int, default=512)
    parser.add_argument("--n-reps", type=int, default=80)
    parser.add_argument("--rho", type=float, default=-0.8)
    parser.add_argument("--amp", type=float, default=1.0)
    parser.add_argument("--sigma2-y", type=float, default=0.1)
    parser.add_argument("--path-batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20260516)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out-dir", default=str(ARTIFACT_PLOTS_ROOT / 'ts/gp_antipersistent_ps_vs_ts'))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA is unavailable in this Python context; stopping instead of CPU fallback.")
    device = torch.device(args.device)
    _ = torch.randn(1, device=device)

    theta, reward, kernel = _sample_safe_risky_gp(
        n_instances=args.n_instances,
        horizon=args.horizon,
        rho=args.rho,
        amp=args.amp,
        sigma2_y=args.sigma2_y,
        device=device,
        seed=args.seed,
    )
    ts = _run_policy_two_arm(
        policy="TS",
        theta_base=theta,
        reward_base=reward,
        model_kernel=kernel,
        sigma2_y_model=args.sigma2_y,
        n_reps=args.n_reps,
        path_batch_size=args.path_batch_size,
        seed=args.seed + 1,
        store_raw=True,
        safe_arm_zero=True,
        model_arm_offsets=(0.0, 0.0),
    )
    ps = _run_policy_two_arm(
        policy="PS",
        theta_base=theta,
        reward_base=reward,
        model_kernel=kernel,
        sigma2_y_model=args.sigma2_y,
        n_reps=args.n_reps,
        path_batch_size=args.path_batch_size,
        seed=args.seed + 2,
        store_raw=True,
        safe_arm_zero=True,
        model_arm_offsets=(0.0, 0.0),
    )

    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "gp_antipersistent_ts_ps_raw.npz"
    np.savez(
        npz_path,
        ts_regret_raw=ts["regret_raw"],
        ps_regret_raw=ps["regret_raw"],
        ts_final_cumulative_regret_raw=ts["final_cumulative_regret_raw"],
        ps_final_cumulative_regret_raw=ps["final_cumulative_regret_raw"],
    )
    plot_path = out_dir / "gp_antipersistent_ts_vs_ps_cumulative_regret.png"
    _plot(ts, ps, plot_path)

    ts_final = np.asarray(ts["final_cumulative_regret_raw"], dtype=float).reshape(-1)
    ps_final = np.asarray(ps["final_cumulative_regret_raw"], dtype=float).reshape(-1)
    gap = ps_final - ts_final
    summary = {
        "setting": {
            "safe_arm": "R_{t,0}=0",
            "risky_arm": "theta_{1:T,1} ~ N(0, K), R_{t,1}=theta_{t,1}+epsilon_t",
            "kernel": "K_{ts}=amp^2 rho^{|t-s|}",
            "rho": args.rho,
            "amp": args.amp,
            "sigma2_y": args.sigma2_y,
            "horizon": args.horizon,
            "n_instances": args.n_instances,
            "n_reps": args.n_reps,
        },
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
        "outputs": {"npz": str(npz_path), "plot": str(plot_path)},
    }
    summary_path = out_dir / "gp_antipersistent_ts_ps_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
