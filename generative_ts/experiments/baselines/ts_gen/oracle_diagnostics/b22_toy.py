"""oracle-model-matched B.2.2 toy diagnostic using true transition parameters."""

from __future__ import annotations
from generative_ts.paths import SAVES_ROOT as ARTIFACT_SAVES_ROOT

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


from generative_ts.paths import PROJECT_ROOT as ROOT


def _simulate_states(n_paths: int, horizon: int, n_risky: int, p: float, q: float, seed: int, device: torch.device):
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    states = (torch.rand((n_paths, n_risky), device=device, generator=gen) < p).to(torch.bool)
    out = torch.empty((n_paths, horizon, n_risky), dtype=torch.bool, device=device)
    for t in range(horizon):
        out[:, t] = states
        reset = torch.rand((n_paths, n_risky), device=device, generator=gen) < q
        fresh = torch.rand((n_paths, n_risky), device=device, generator=gen) < p
        states = torch.where(reset, fresh, states)
    return out


def _posterior_current_given_future_one(rho: torch.Tensor, p: float, q: float) -> torch.Tensor:
    # P(theta_t=1 | H_t, theta_{t+1}=1)
    num = rho * (1.0 - q + q * p)
    den = num + (1.0 - rho) * q * p
    return num / torch.clamp(den, min=1e-12)


def _run(policy: str, states: torch.Tensor, p: float, q: float, c: float, horizon_l: int, seed: int, device: torch.device):
    if policy not in {"TS", "TS-Gen", "PS"}:
        raise ValueError(policy)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    n_paths, horizon, n_risky = states.shape
    rho = torch.full((n_paths, n_risky), float(p), dtype=torch.float32, device=device)
    regret = torch.empty((n_paths, horizon), dtype=torch.float32, device=device)
    action = torch.empty((n_paths, horizon), dtype=torch.long, device=device)

    for t in range(horizon):
        current_mean = rho * (1.0 - q + q * p) + (1.0 - rho) * q * p
        if policy == "TS":
            sampled_theta = torch.rand((n_paths, n_risky), device=device, generator=gen) < rho
            risky_score = sampled_theta.to(torch.float32) * (1.0 - q + q * p) + (~sampled_theta).to(torch.float32) * q * p
        elif policy == "PS":
            next_prob = current_mean
            sampled_next = torch.rand((n_paths, n_risky), device=device, generator=gen) < next_prob
            post_if_one = _posterior_current_given_future_one(rho, p, q)
            post_if_zero = (rho * q * (1.0 - p)) / torch.clamp(
                rho * q * (1.0 - p) + (1.0 - rho) * (1.0 - q + q * (1.0 - p)), min=1e-12
            )
            sampled_current_prob = torch.where(sampled_next, post_if_one, post_if_zero)
            risky_score = sampled_current_prob * (1.0 - q + q * p) + (1.0 - sampled_current_prob) * q * p
        else:
            sampled = torch.rand((n_paths, n_risky), device=device, generator=gen) < rho
            totals = torch.zeros((n_paths, n_risky), dtype=torch.float32, device=device)
            sim_state = sampled
            for _ in range(horizon_l):
                totals += sim_state.to(torch.float32)
                reset = torch.rand((n_paths, n_risky), device=device, generator=gen) < q
                fresh = torch.rand((n_paths, n_risky), device=device, generator=gen) < p
                sim_state = torch.where(reset, fresh, sim_state)
            risky_score = totals / float(horizon_l)

        best_risky_score, best_risky_idx = torch.max(risky_score, dim=1)
        choose_risky = best_risky_score > c
        chosen = torch.where(choose_risky, best_risky_idx + 1, torch.zeros_like(best_risky_idx))
        action[:, t] = chosen

        true_current = states[:, t].to(torch.float32)
        realized_risky_mean = true_current * (1.0 - q + q * p) + (1.0 - true_current) * q * p
        best_true_risky, _ = torch.max(realized_risky_mean, dim=1)
        optimal_value = torch.maximum(torch.full_like(best_true_risky, c), best_true_risky)
        chosen_value = torch.where(choose_risky, realized_risky_mean.gather(1, best_risky_idx[:, None]).squeeze(1), c)
        regret[:, t] = optimal_value - chosen_value

        if t + 1 < horizon:
            observed = states[:, t]
            picked = chosen > 0
            idx = torch.clamp(chosen - 1, min=0)
            obs_val = observed.gather(1, idx[:, None]).squeeze(1)
            next_if_one = 1.0 - q + q * p
            next_if_zero = q * p
            prior_next = current_mean
            updated = prior_next.clone()
            updated[torch.arange(n_paths, device=device), idx] = torch.where(
                obs_val, torch.full((n_paths,), next_if_one, device=device), torch.full((n_paths,), next_if_zero, device=device)
            )
            rho = torch.where(picked[:, None], updated, prior_next)

    reg = regret.detach().cpu().numpy()
    act = action.detach().cpu().numpy()
    return {
        "regret": reg,
        "final_regret_mean": float(reg.sum(axis=1).mean()),
        "final_regret_se": float(reg.sum(axis=1).std(ddof=1) / math.sqrt(n_paths)),
        "fixed_action_rate": float((act == 0).mean()),
    }


def _plot(results: dict[str, dict], out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7.4, 4.6))
    colors = {"TS": "#1f77b4", "TS-Gen": "#d62728", "PS": "#2ca02c"}
    for name, result in results.items():
        cum = np.cumsum(result["regret"], axis=1)
        mean = cum.mean(axis=0)
        se = cum.std(axis=0, ddof=1) / math.sqrt(cum.shape[0])
        x = np.arange(1, cum.shape[1] + 1)
        plt.plot(x, mean, label=name, color=colors[name], linewidth=2.2)
        plt.fill_between(x, mean - 1.96 * se, mean + 1.96 * se, color=colors[name], alpha=0.14, linewidth=0)
    plt.xlabel("round")
    plt.ylabel("cumulative regret")
    plt.title("B.2.2 toy: TS vs TS-Gen vs Predictive Sampling")
    plt.grid(alpha=0.25)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-paths", type=int, default=5000)
    parser.add_argument("--horizon", type=int, default=300)
    parser.add_argument("--n-arms", type=int, default=10, help="total arms including fixed arm")
    parser.add_argument("--p", type=float, default=0.1)
    parser.add_argument("--q", type=float, default=0.05)
    parser.add_argument("--c", type=float, default=0.96)
    parser.add_argument("--gen-horizon", type=int, default=40)
    parser.add_argument("--seed", type=int, default=260605)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out-dir", default=str(ARTIFACT_SAVES_ROOT / '260605_b22_toy'))
    args = parser.parse_args()

    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA is unavailable in this Python context; stopping instead of CPU fallback.")
    device = torch.device(args.device)
    _ = torch.randn(1, device=device)
    n_risky = int(args.n_arms) - 1
    states = _simulate_states(args.n_paths, args.horizon, n_risky, args.p, args.q, args.seed, device)
    results = {
        "TS": _run("TS", states, args.p, args.q, args.c, args.gen_horizon, args.seed + 1, device),
        "TS-Gen": _run("TS-Gen", states, args.p, args.q, args.c, args.gen_horizon, args.seed + 2, device),
        "PS": _run("PS", states, args.p, args.q, args.c, args.gen_horizon, args.seed + 3, device),
    }
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = out_dir / "b22_ts_tsgen_ps_regret.png"
    _plot(results, plot_path)
    summary = {
        "tested": {
            "target": "260605 B.2.2 illustrative binary reset-arm diagnostic",
            "fixed_variables": vars(args),
            "changed_variables": "policy in {TS, TS-Gen, PS}",
            "success_criterion": "produce cumulative regret comparison plot and summary",
            "condition_note": "This is a direct toy diagnostic, not a paper-scale reproduction.",
        },
        "results": {k: {kk: vv for kk, vv in v.items() if kk != "regret"} for k, v in results.items()},
        "plot": str(plot_path.relative_to(ROOT)),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
