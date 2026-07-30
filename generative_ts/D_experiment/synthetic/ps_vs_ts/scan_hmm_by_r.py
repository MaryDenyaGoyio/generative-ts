from __future__ import annotations
from generative_ts.paths import PLOTS_ROOT as ARTIFACT_PLOTS_ROOT

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from generative_ts.paths import PROJECT_ROOT

from generative_ts.D_experiment.synthetic.ps_vs_ts.run_hmm import _generate_states, _predict


def _run_policy_summary(
    *,
    policy: str,
    states: torch.Tensor,
    r: float,
    p0: float,
    device: torch.device,
    seed: int,
    tie_break: str,
    tie_tol: float,
) -> dict[str, float]:
    if policy not in {"TS", "PS", "greedy"}:
        raise ValueError(f"unknown policy: {policy}")
    if tie_break not in {"safe", "risky", "random"}:
        raise ValueError(f"unknown tie_break: {tie_break}")
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    n_paths, horizon = states.shape
    pi = torch.full((n_paths,), float(p0), dtype=torch.float32, device=device)
    cumulative_regret = torch.zeros((n_paths,), dtype=torch.float32, device=device)
    risky_count = torch.zeros((n_paths,), dtype=torch.float32, device=device)

    for t in range(horizon):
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
        cumulative_regret += (choose_risky != optimal_risky).to(torch.float32)
        risky_count += choose_risky.to(torch.float32)

        observed_plus = states[:, t] > 0
        pi_if_risky = torch.where(observed_plus, torch.full_like(pi, r), torch.full_like(pi, 1.0 - r))
        pi_if_safe = _predict(pi, r)
        pi = torch.where(choose_risky, pi_if_risky, pi_if_safe)

    final = cumulative_regret.detach().cpu().numpy()
    risky_rate = (risky_count / float(horizon)).detach().cpu().numpy()
    return {
        "final_cumulative_regret_mean": float(final.mean()),
        "final_cumulative_regret_std": float(final.std(ddof=0)),
        "final_cumulative_regret_se": float(final.std(ddof=0) / np.sqrt(final.shape[0])),
        "risky_rate_mean": float(risky_rate.mean()),
    }


def _run_sw_ts_summary(
    *,
    states: torch.Tensor,
    r: float,
    reset_p: float,
    window: int,
    device: torch.device,
    seed: int,
) -> dict[str, float]:
    if window < 1:
        raise ValueError("window must be positive")
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    n_paths, horizon = states.shape
    actions = torch.zeros((n_paths, horizon), dtype=torch.bool, device=device)
    observed_plus = torch.zeros((n_paths, horizon), dtype=torch.bool, device=device)
    cumulative_regret = torch.zeros((n_paths,), dtype=torch.float32, device=device)
    risky_count = torch.zeros((n_paths,), dtype=torch.float32, device=device)

    for t in range(horizon):
        pi = torch.full((n_paths,), float(reset_p), dtype=torch.float32, device=device)
        start = max(0, t - window)
        for s in range(start, t):
            pi_if_risky = torch.where(observed_plus[:, s], torch.full_like(pi, r), torch.full_like(pi, 1.0 - r))
            pi_if_safe = _predict(pi, r)
            pi = torch.where(actions[:, s], pi_if_risky, pi_if_safe)

        choose_risky = torch.rand((n_paths,), device=device, generator=generator) < pi
        x_t = states[:, t].to(torch.float32)
        optimal_risky = x_t > 0
        cumulative_regret += (choose_risky != optimal_risky).to(torch.float32)
        risky_count += choose_risky.to(torch.float32)
        actions[:, t] = choose_risky
        observed_plus[:, t] = states[:, t] > 0

    final = cumulative_regret.detach().cpu().numpy()
    risky_rate = (risky_count / float(horizon)).detach().cpu().numpy()
    return {
        "final_cumulative_regret_mean": float(final.mean()),
        "final_cumulative_regret_std": float(final.std(ddof=0)),
        "final_cumulative_regret_se": float(final.std(ddof=0) / np.sqrt(final.shape[0])),
        "risky_rate_mean": float(risky_rate.mean()),
    }


def _tie_prob(value: float, *, tie_break: str, tie_tol: float) -> float | None:
    if value > 0.5 + tie_tol:
        return 1.0
    if value < 0.5 - tie_tol:
        return 0.0
    if tie_break == "safe":
        return 0.0
    if tie_break == "risky":
        return 1.0
    return 0.5


def _action_prob(policy: str, pi: float, r: float, *, tie_break: str, tie_tol: float) -> float:
    if policy == "TS":
        return pi
    if policy == "greedy":
        return float(_tie_prob(pi, tie_break=tie_break, tie_tol=tie_tol))
    if policy != "PS":
        raise ValueError(f"unknown policy: {policy}")

    p_next = float((1.0 - r) + (2.0 * r - 1.0) * pi)
    denom_plus = pi * r + (1.0 - pi) * (1.0 - r)
    denom_minus = pi * (1.0 - r) + (1.0 - pi) * r
    post_if_plus = 0.5 if denom_plus == 0.0 else pi * r / denom_plus
    post_if_minus = 0.5 if denom_minus == 0.0 else pi * (1.0 - r) / denom_minus
    d_plus = float(_tie_prob(post_if_plus, tie_break=tie_break, tie_tol=tie_tol))
    d_minus = float(_tie_prob(post_if_minus, tie_break=tie_break, tie_tol=tie_tol))
    return p_next * d_plus + (1.0 - p_next) * d_minus


def _run_policy_exact(
    *,
    policy: str,
    horizon: int,
    r: float,
    p0: float,
    tie_break: str,
    tie_tol: float,
) -> dict[str, float]:
    belief_mass = {round(float(p0), 15): 1.0}
    cumulative_regret = 0.0
    risky_count = 0.0
    for _ in range(horizon):
        next_belief_mass: dict[float, float] = {}
        for pi_key, mass in belief_mass.items():
            pi = float(pi_key)
            a = _action_prob(policy, pi, r, tie_break=tie_break, tie_tol=tie_tol)
            cumulative_regret += mass * (pi * (1.0 - a) + (1.0 - pi) * a)
            risky_count += mass * a

            safe_mass = mass * (1.0 - a)
            if safe_mass > 0.0:
                pi_safe = round(float((1.0 - r) + (2.0 * r - 1.0) * pi), 15)
                next_belief_mass[pi_safe] = next_belief_mass.get(pi_safe, 0.0) + safe_mass

            plus_mass = mass * a * pi
            if plus_mass > 0.0:
                pi_plus = round(float(r), 15)
                next_belief_mass[pi_plus] = next_belief_mass.get(pi_plus, 0.0) + plus_mass

            minus_mass = mass * a * (1.0 - pi)
            if minus_mass > 0.0:
                pi_minus = round(float(1.0 - r), 15)
                next_belief_mass[pi_minus] = next_belief_mass.get(pi_minus, 0.0) + minus_mass
        belief_mass = next_belief_mass
    return {
        "final_cumulative_regret_mean": float(cumulative_regret),
        "final_cumulative_regret_std": 0.0,
        "final_cumulative_regret_se": 0.0,
        "risky_rate_mean": float(risky_count / horizon),
    }


def _plot(rows: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sw_policies = sorted(
        (key.removesuffix("_regret_mean") for key in rows[0] if key.startswith("SW_TS_W") and key.endswith("_regret_mean")),
        key=lambda name: int(name.removeprefix("SW_TS_W")),
    )
    colors = {
        "TS": "#1f77b4",
        "PS": "#d62728",
        "greedy": "#2ca02c",
        "SW_TS_W1": "#e377c2",
        "SW_TS_W2": "#ff7f0e",
        "SW_TS_W3": "#9467bd",
        "SW_TS_W5": "#8c564b",
        "SW_TS_W10": "#bcbd22",
        "SW_TS_W20": "#7f7f7f",
        "SW_TS_W50": "#17becf",
        "SW_TS_W100": "#2ca02c",
    }
    r_values = np.array([row["r"] for row in rows], dtype=float)

    ts_mean = np.array([row["TS_regret_mean"] for row in rows], dtype=float)
    ts_se = np.array([row["TS_regret_se"] for row in rows], dtype=float)
    ps_mean = np.array([row["PS_regret_mean"] for row in rows], dtype=float)
    ps_se = np.array([row["PS_regret_se"] for row in rows], dtype=float)

    if sw_policies:
        fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.0))
        ax_ts_ps_raw = axes[0, 0]
        ax_ts_ps_gap = axes[0, 1]
        ax_sw_raw = axes[1, 0]
        ax_sw_gap = axes[1, 1]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4))
        ax_ts_ps_raw = axes[0]
        ax_ts_ps_gap = axes[1]
        ax_sw_raw = None
        ax_sw_gap = None

    for policy in ["TS", "PS"]:
        mean = np.array([row[f"{policy}_regret_mean"] for row in rows], dtype=float)
        se = np.array([row[f"{policy}_regret_se"] for row in rows], dtype=float)
        color = colors.get(policy)
        label = policy.replace("SW_TS_W", "SW-TS W=")
        ax_ts_ps_raw.plot(r_values, mean, marker="o", markersize=2.8, linewidth=1.6, label=label, color=color)
        ax_ts_ps_raw.fill_between(r_values, mean - 2.0 * se, mean + 2.0 * se, color=color, alpha=0.10, linewidth=0)
    ax_ts_ps_raw.set_xlabel("r")
    ax_ts_ps_raw.set_ylabel("final cumulative regret")
    ax_ts_ps_raw.set_title("TS vs PS")
    ax_ts_ps_raw.grid(alpha=0.25)
    ax_ts_ps_raw.legend(frameon=False)

    ax_ts_ps_gap.axhline(0.0, color="black", linewidth=1.0, alpha=0.7)
    ax_ts_ps_gap.plot(r_values, ps_mean - ts_mean, marker="o", markersize=3.0, linewidth=1.7, label="PS - TS", color=colors["PS"])
    ax_ts_ps_gap.fill_between(
        r_values,
        ps_mean - ts_mean - 2.0 * np.sqrt(ps_se**2 + ts_se**2),
        ps_mean - ts_mean + 2.0 * np.sqrt(ps_se**2 + ts_se**2),
        color=colors["PS"],
        alpha=0.12,
        linewidth=0,
    )
    ax_ts_ps_gap.set_xlabel("r")
    ax_ts_ps_gap.set_ylabel("regret difference from TS")
    ax_ts_ps_gap.set_title("PS - TS")
    ax_ts_ps_gap.grid(alpha=0.25)
    ax_ts_ps_gap.legend(frameon=False)

    if sw_policies:
        assert ax_sw_raw is not None and ax_sw_gap is not None
        for policy in ["TS", *sw_policies]:
            mean = np.array([row[f"{policy}_regret_mean"] for row in rows], dtype=float)
            se = np.array([row[f"{policy}_regret_se"] for row in rows], dtype=float)
            color = colors.get(policy)
            label = policy.replace("SW_TS_W", "SW-TS W=")
            ax_sw_raw.plot(r_values, mean, marker="o", markersize=2.8, linewidth=1.6, label=label, color=color)
            ax_sw_raw.fill_between(r_values, mean - 2.0 * se, mean + 2.0 * se, color=color, alpha=0.10, linewidth=0)
        ax_sw_raw.set_xlabel("r")
        ax_sw_raw.set_ylabel("final cumulative regret")
        ax_sw_raw.set_title("TS vs SW-TS")
        ax_sw_raw.grid(alpha=0.25)
        ax_sw_raw.legend(frameon=False)

        ax_sw_gap.axhline(0.0, color="black", linewidth=1.0, alpha=0.7)
        for policy in sw_policies:
            mean = np.array([row[f"{policy}_regret_mean"] for row in rows], dtype=float)
            se = np.array([row[f"{policy}_regret_se"] for row in rows], dtype=float)
            color = colors.get(policy)
            label = policy.replace("SW_TS_W", "SW-TS W=")
            diff_se = np.sqrt(se**2 + ts_se**2)
            ax_sw_gap.plot(r_values, mean - ts_mean, marker="o", markersize=3.0, linewidth=1.7, label=label, color=color)
            ax_sw_gap.fill_between(r_values, mean - ts_mean - 2.0 * diff_se, mean - ts_mean + 2.0 * diff_se, color=color, alpha=0.12, linewidth=0)
        ax_sw_gap.set_xlabel("r")
        ax_sw_gap.set_ylabel("regret difference from TS")
        ax_sw_gap.set_title("SW-TS - TS")
        ax_sw_gap.grid(alpha=0.25)
        ax_sw_gap.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scan HMM TS/PS regret over r.")
    parser.add_argument("--horizon", type=int, default=300)
    parser.add_argument("--n-paths", type=int, default=100000)
    parser.add_argument("--p0", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20260516)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--r-min", type=float, default=0.05)
    parser.add_argument("--r-max", type=float, default=0.95)
    parser.add_argument("--r-step", type=float, default=0.05)
    parser.add_argument("--extra-r", type=float, nargs="*", default=[0.99])
    parser.add_argument("--out-dir", default=str(ARTIFACT_PLOTS_ROOT / 'ts/hmm_predictive_sampling'))
    parser.add_argument("--tie-break", choices=["safe", "risky", "random"], default="random")
    parser.add_argument("--tie-tol", type=float, default=1e-7)
    parser.add_argument("--mode", choices=["simulation", "exact"], default="simulation")
    parser.add_argument("--include-greedy", action="store_true")
    parser.add_argument("--sw-windows", type=int, nargs="*", default=[])
    parser.add_argument("--sw-reset-p", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA is unavailable in this Python context; stopping instead of CPU fallback.")
    device = torch.device(args.device)
    _ = torch.randn(1, device=device)

    grid = np.arange(args.r_min, args.r_max + 0.5 * args.r_step, args.r_step)
    r_values = sorted({round(float(r), 10) for r in grid.tolist() + list(args.extra_r)})
    rows: list[dict] = []
    for idx, r in enumerate(r_values):
        if args.mode == "simulation":
            states = _generate_states(
                n_paths=args.n_paths,
                horizon=args.horizon,
                r=r,
                p0=args.p0,
                device=device,
                seed=args.seed + 1000 * idx,
            )
            summaries = {
                "TS": _run_policy_summary(
                    policy="TS",
                    states=states,
                    r=r,
                    p0=args.p0,
                    device=device,
                    seed=args.seed + 1000 * idx + 1,
                    tie_break=args.tie_break,
                    tie_tol=args.tie_tol,
                ),
                "PS": _run_policy_summary(
                    policy="PS",
                    states=states,
                    r=r,
                    p0=args.p0,
                    device=device,
                    seed=args.seed + 1000 * idx + 2,
                    tie_break=args.tie_break,
                    tie_tol=args.tie_tol,
                ),
            }
            if args.include_greedy:
                summaries["greedy"] = _run_policy_summary(
                    policy="greedy",
                    states=states,
                    r=r,
                    p0=args.p0,
                    device=device,
                    seed=args.seed + 1000 * idx + 3,
                    tie_break=args.tie_break,
                    tie_tol=args.tie_tol,
                )
        else:
            summaries = {
                policy: _run_policy_exact(
                    policy=policy,
                    horizon=args.horizon,
                    r=r,
                    p0=args.p0,
                    tie_break=args.tie_break,
                    tie_tol=args.tie_tol,
                )
                for policy in (["TS", "PS", "greedy"] if args.include_greedy else ["TS", "PS"])
            }
            states = None
        if args.sw_windows:
            if args.mode == "exact":
                states = _generate_states(
                    n_paths=args.n_paths,
                    horizon=args.horizon,
                    r=r,
                    p0=args.p0,
                    device=device,
                    seed=args.seed + 1000 * idx,
                )
            assert states is not None
            for sw_idx, window in enumerate(args.sw_windows):
                summaries[f"SW_TS_W{window}"] = _run_sw_ts_summary(
                    states=states,
                    r=r,
                    reset_p=args.sw_reset_p,
                    window=window,
                    device=device,
                    seed=args.seed + 1000 * idx + 100 + sw_idx,
                )
        row = {"r": r}
        for policy, summary in summaries.items():
            row[f"{policy}_regret_mean"] = summary["final_cumulative_regret_mean"]
            row[f"{policy}_regret_std"] = summary["final_cumulative_regret_std"]
            row[f"{policy}_regret_se"] = summary["final_cumulative_regret_se"]
            row[f"{policy}_risky_rate_mean"] = summary["risky_rate_mean"]
        row["PS_minus_TS"] = row["PS_regret_mean"] - row["TS_regret_mean"]
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"{args.mode}_tie_{args.tie_break}"
    if args.include_greedy:
        suffix = f"{suffix}_with_greedy"
    if args.sw_windows:
        suffix = f"{suffix}_sw{'-'.join(str(window) for window in args.sw_windows)}"
    json_path = out_dir / f"hmm_regret_by_r_{suffix}.json"
    csv_path = out_dir / f"hmm_regret_by_r_{suffix}.csv"
    plot_path = out_dir / f"hmm_regret_by_r_{suffix}.png"
    json_path.write_text(json.dumps({"setting": vars(args), "rows": rows}, indent=2), encoding="utf-8")
    header = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8") as f:
        f.write(",".join(header) + "\n")
        for row in rows:
            f.write(",".join(str(row[key]) for key in header) + "\n")
    _plot(rows, plot_path)
    print(json.dumps({"json": str(json_path), "csv": str(csv_path), "plot": str(plot_path)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
