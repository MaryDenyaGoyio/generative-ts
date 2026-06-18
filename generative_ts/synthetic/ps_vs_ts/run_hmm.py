from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _predict(pi: torch.Tensor, r: float) -> torch.Tensor:
    return (1.0 - r) + (2.0 * r - 1.0) * pi


def _generate_states(*, n_paths: int, horizon: int, r: float, p0: float, device: torch.device, seed: int) -> torch.Tensor:
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    states = torch.empty((n_paths, horizon), dtype=torch.int8, device=device)
    states[:, 0] = torch.where(
        torch.rand((n_paths,), device=device, generator=generator) < float(p0),
        torch.ones((n_paths,), dtype=torch.int8, device=device),
        -torch.ones((n_paths,), dtype=torch.int8, device=device),
    )
    if horizon > 1:
        stay = torch.rand((n_paths, horizon - 1), device=device, generator=generator) < float(r)
        for t in range(horizon - 1):
            states[:, t + 1] = torch.where(stay[:, t], states[:, t], -states[:, t])
    return states


def _run_policy(
    *,
    policy: str,
    states: torch.Tensor,
    r: float,
    p0: float,
    device: torch.device,
    seed: int,
    tie_break: str,
    tie_tol: float,
) -> dict:
    if policy not in {"TS", "PS", "greedy"}:
        raise ValueError(f"unknown policy: {policy}")
    if tie_break not in {"safe", "risky", "random"}:
        raise ValueError(f"unknown tie_break: {tie_break}")
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    n_paths, horizon = states.shape
    pi = torch.full((n_paths,), float(p0), dtype=torch.float32, device=device)

    regret = torch.empty((n_paths, horizon), dtype=torch.float32, device=device)
    action = torch.empty((n_paths, horizon), dtype=torch.int8, device=device)
    pi_hist = torch.empty((n_paths, horizon), dtype=torch.float32, device=device)

    for t in range(horizon):
        pi_hist[:, t] = pi
        if policy == "TS":
            choose_risky = torch.rand((n_paths,), device=device, generator=generator) < pi
        elif policy == "greedy":
            choose_risky = pi > 0.5 + tie_tol
            tied = torch.abs(pi - 0.5) <= tie_tol
            if tie_break == "risky":
                choose_risky = choose_risky | tied
            elif tie_break == "random":
                choose_risky = choose_risky | (tied & (torch.rand((n_paths,), device=device, generator=generator) < 0.5))
        else:
            # Predictive sampling samples X_{t+1} from P(. | H_t), then evaluates
            # E[X_t | H_t, sampled X_{t+1}]. Later future states add no information
            # about X_t after conditioning on X_{t+1}.
            p_next = _predict(pi, r)
            sampled_next_plus = torch.rand((n_paths,), device=device, generator=generator) < p_next
            denom_plus = pi * r + (1.0 - pi) * (1.0 - r)
            denom_minus = pi * (1.0 - r) + (1.0 - pi) * r
            post_if_plus = torch.where(denom_plus > 0.0, pi * r / denom_plus, torch.full_like(pi, 0.5))
            post_if_minus = torch.where(denom_minus > 0.0, pi * (1.0 - r) / denom_minus, torch.full_like(pi, 0.5))
            sampled_current_pi = torch.where(sampled_next_plus, post_if_plus, post_if_minus)
            choose_risky = sampled_current_pi > 0.5 + tie_tol
            tied = torch.abs(sampled_current_pi - 0.5) <= tie_tol
            if tie_break == "risky":
                choose_risky = choose_risky | tied
            elif tie_break == "random":
                choose_risky = choose_risky | (tied & (torch.rand((n_paths,), device=device, generator=generator) < 0.5))

        x_t = states[:, t].to(torch.float32)
        optimal_risky = x_t > 0
        regret[:, t] = (choose_risky != optimal_risky).to(torch.float32)
        action[:, t] = choose_risky.to(torch.int8)

        observed_plus = states[:, t] > 0
        pi_if_risky = torch.where(observed_plus, torch.full_like(pi, r), torch.full_like(pi, 1.0 - r))
        pi_if_safe = _predict(pi, r)
        pi = torch.where(choose_risky, pi_if_risky, pi_if_safe)

    reg_np = regret.detach().cpu().numpy()
    action_np = action.detach().cpu().numpy()
    pi_np = pi_hist.detach().cpu().numpy()
    final = reg_np.sum(axis=1)
    return {
        "regret_raw": reg_np,
        "action_raw": action_np,
        "pi_raw": pi_np,
        "final_cumulative_regret_mean": float(final.mean()),
        "final_cumulative_regret_std": float(final.std(ddof=0)),
        "risky_rate_mean": float(action_np.mean()),
    }


def _plot(results: dict[str, dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7.2, 4.4))
    colors = {"TS": "#1f77b4", "PS": "#d62728", "greedy": "#2ca02c"}
    for name, result in results.items():
        reg = np.asarray(result["regret_raw"], dtype=float)
        cum = np.cumsum(reg, axis=1)
        mean = cum.mean(axis=0)
        std = cum.std(axis=0)
        x = np.arange(1, reg.shape[1] + 1)
        plt.plot(x, mean, label=name, color=colors.get(name), linewidth=2.0)
        plt.fill_between(x, mean - std, mean + std, color=colors.get(name), alpha=0.12, linewidth=0)
    plt.xlabel("t")
    plt.ylabel("cumulative regret")
    plt.title("Hidden Markov risky arm: TS vs PS")
    plt.grid(alpha=0.25)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TS and predictive sampling in the two-action HMM bandit.")
    parser.add_argument("--horizon", type=int, default=300)
    parser.add_argument("--n-paths", type=int, default=100000)
    parser.add_argument("--r", type=float, default=0.9)
    parser.add_argument("--p0", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20260516)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out-dir", default="plots/ts/hmm_predictive_sampling")
    parser.add_argument("--save-raw", action="store_true", help="Save per-path raw trajectories to npz.")
    parser.add_argument("--tie-break", choices=["safe", "risky", "random"], default="random")
    parser.add_argument("--tie-tol", type=float, default=1e-7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA is unavailable in this Python context; stopping instead of CPU fallback.")
    device = torch.device(args.device)
    _ = torch.randn(1, device=device)

    states = _generate_states(
        n_paths=args.n_paths,
        horizon=args.horizon,
        r=args.r,
        p0=args.p0,
        device=device,
        seed=args.seed,
    )
    results = {
        "TS": _run_policy(
            policy="TS",
            states=states,
            r=args.r,
            p0=args.p0,
            device=device,
            seed=args.seed + 1,
            tie_break=args.tie_break,
            tie_tol=args.tie_tol,
        ),
        "PS": _run_policy(
            policy="PS",
            states=states,
            r=args.r,
            p0=args.p0,
            device=device,
            seed=args.seed + 2,
            tie_break=args.tie_break,
            tie_tol=args.tie_tol,
        ),
        "greedy": _run_policy(
            policy="greedy",
            states=states,
            r=args.r,
            p0=args.p0,
            device=device,
            seed=args.seed + 3,
            tie_break=args.tie_break,
            tie_tol=args.tie_tol,
        ),
    }
    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = None
    if args.save_raw:
        npz_path = out_dir / "hmm_ts_ps_raw.npz"
        np.savez(
            npz_path,
            states=states.detach().cpu().numpy(),
            ts_regret_raw=results["TS"]["regret_raw"],
            ps_regret_raw=results["PS"]["regret_raw"],
            greedy_regret_raw=results["greedy"]["regret_raw"],
            ts_action_raw=results["TS"]["action_raw"],
            ps_action_raw=results["PS"]["action_raw"],
            greedy_action_raw=results["greedy"]["action_raw"],
            ts_pi_raw=results["TS"]["pi_raw"],
            ps_pi_raw=results["PS"]["pi_raw"],
            greedy_pi_raw=results["greedy"]["pi_raw"],
        )
    plot_path = out_dir / "hmm_ts_vs_ps_cumulative_regret.png"
    _plot(results, plot_path)
    summary = {
        "setting": {
            "actions": ["safe 0", "risky 1"],
            "safe_reward": 0.0,
            "risky_reward": "X_t",
            "state_space": [-1, 1],
            "r": args.r,
            "p0": args.p0,
            "horizon": args.horizon,
            "n_paths": args.n_paths,
            "tie_break": args.tie_break,
            "tie_tol": args.tie_tol,
        },
        "PS_decision_rule": (
            "sample X_{t+1} from P(.|H_t), compute P(X_t=+1|H_t, sampled X_{t+1}), "
            "choose risky iff this probability is > 1/2"
        ),
        "results": {
            name: {
                "final_cumulative_regret_mean": result["final_cumulative_regret_mean"],
                "final_cumulative_regret_std": result["final_cumulative_regret_std"],
                "risky_rate_mean": result["risky_rate_mean"],
            }
            for name, result in results.items()
        },
        "ps_minus_ts": results["PS"]["final_cumulative_regret_mean"] - results["TS"]["final_cumulative_regret_mean"],
        "outputs": {"npz": str(npz_path) if npz_path is not None else None, "plot": str(plot_path)},
    }
    summary_path = out_dir / "hmm_ts_ps_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
