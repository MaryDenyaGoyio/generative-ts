"""Oracle-model-matched B.2.2 diagnostic using the true transition law."""

from __future__ import annotations
from generative_ts.paths import PLOTS_ROOT as ARTIFACT_PLOTS_ROOT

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

from generative_ts.paths import PROJECT_ROOT


def _cuda_info(device: torch.device) -> dict:
    return {
        "sys_executable": sys.executable,
        "torch_version": torch.__version__,
        "torch_version_cuda": torch.version.cuda,
        "torch_cuda_is_available": bool(torch.cuda.is_available()),
        "torch_cuda_device_count": int(torch.cuda.device_count()),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }


def _transition_mean(prev_prob: torch.Tensor, *, p: float, q: float) -> torch.Tensor:
    return float(q) * float(p) + (1.0 - float(q)) * prev_prob


def _generate_states(
    *,
    n_paths: int,
    horizon: int,
    num_stochastic_arms: int,
    p: float,
    q: float,
    device: torch.device,
    seed: int,
) -> torch.Tensor:
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    prev = torch.rand((n_paths, num_stochastic_arms), device=device, generator=generator) < float(p)
    states = torch.empty((n_paths, horizon, num_stochastic_arms), dtype=torch.bool, device=device)
    for t in range(horizon):
        reset = torch.rand((n_paths, num_stochastic_arms), device=device, generator=generator) < float(q)
        fresh = torch.rand((n_paths, num_stochastic_arms), device=device, generator=generator) < float(p)
        current = torch.where(reset, fresh, prev)
        states[:, t, :] = current
        prev = current
    return states


def _completion_average(
    *,
    prev_prob: torch.Tensor,
    p: float,
    q: float,
    completion_horizon: int,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    prev = torch.rand(prev_prob.shape, device=device, generator=generator) < prev_prob
    total = torch.zeros_like(prev_prob)
    for _ in range(int(completion_horizon)):
        reset = torch.rand(prev_prob.shape, device=device, generator=generator) < float(q)
        fresh = torch.rand(prev_prob.shape, device=device, generator=generator) < float(p)
        current = torch.where(reset, fresh, prev)
        total += current.to(torch.float32)
        prev = current
    return total / float(completion_horizon)


def _ps_current_score(
    *,
    current_prob: torch.Tensor,
    p: float,
    q: float,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    a = 1.0 - float(q) + float(q) * float(p)
    b = float(q) * float(p)
    next_prob = _transition_mean(current_prob, p=p, q=q)
    sampled_next_one = torch.rand(current_prob.shape, device=device, generator=generator) < next_prob

    denom_plus = current_prob * a + (1.0 - current_prob) * b
    denom_minus = current_prob * float(q) * (1.0 - float(p)) + (1.0 - current_prob) * (1.0 - b)
    post_plus = torch.where(denom_plus > 0.0, current_prob * a / denom_plus, torch.full_like(current_prob, 0.5))
    post_minus = torch.where(
        denom_minus > 0.0,
        current_prob * float(q) * (1.0 - float(p)) / denom_minus,
        torch.full_like(current_prob, 0.5),
    )
    return torch.where(sampled_next_one, post_plus, post_minus)


def _select_from_scores(scores: torch.Tensor, *, c: float) -> tuple[torch.Tensor, torch.Tensor]:
    best_score, best_idx = scores.max(dim=1)
    choose_stochastic = best_score > float(c)
    action = torch.where(choose_stochastic, best_idx + 1, torch.zeros_like(best_idx))
    return action, best_idx


def _run_policy(
    *,
    policy: str,
    states: torch.Tensor,
    p: float,
    q: float,
    c: float,
    completion_horizon: int,
    device: torch.device,
    seed: int,
) -> dict:
    if policy not in {"TS", "TS-Gen", "PS"}:
        raise ValueError(f"unknown policy: {policy}")

    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    n_paths, horizon, num_stochastic_arms = states.shape
    path_idx = torch.arange(n_paths, dtype=torch.long, device=device)
    prev_prob = torch.full((n_paths, num_stochastic_arms), float(p), dtype=torch.float32, device=device)

    bayes_regret = torch.empty((n_paths, horizon), dtype=torch.float32, device=device)
    realized_regret = torch.empty((n_paths, horizon), dtype=torch.float32, device=device)
    actions = torch.empty((n_paths, horizon), dtype=torch.int16, device=device)

    with torch.inference_mode():
        for t in range(horizon):
            current_prob = _transition_mean(prev_prob, p=p, q=q)

            if policy == "TS":
                sampled_prev = torch.rand(prev_prob.shape, device=device, generator=generator) < prev_prob
                scores = _transition_mean(sampled_prev.to(torch.float32), p=p, q=q)
            elif policy == "TS-Gen":
                scores = _completion_average(
                    prev_prob=prev_prob,
                    p=p,
                    q=q,
                    completion_horizon=completion_horizon,
                    generator=generator,
                    device=device,
                )
            else:
                scores = _ps_current_score(current_prob=current_prob, p=p, q=q, generator=generator, device=device)

            action, best_stochastic_idx = _select_from_scores(scores, c=c)
            choose_stochastic = action > 0
            actions[:, t] = action.to(torch.int16)

            true_current = states[:, t, :]
            chosen_prob = torch.full((n_paths,), float(c), dtype=torch.float32, device=device)
            chosen_prob = torch.where(choose_stochastic, current_prob[path_idx, best_stochastic_idx], chosen_prob)
            best_expected = torch.maximum(
                torch.full((n_paths,), float(c), dtype=torch.float32, device=device),
                current_prob.max(dim=1).values,
            )
            bayes_regret[:, t] = best_expected - chosen_prob

            reward = torch.full((n_paths,), float(c), dtype=torch.float32, device=device)
            reward = torch.where(choose_stochastic, true_current[path_idx, best_stochastic_idx].to(torch.float32), reward)
            best_realized = torch.maximum(
                torch.full((n_paths,), float(c), dtype=torch.float32, device=device),
                true_current.to(torch.float32).max(dim=1).values,
            )
            realized_regret[:, t] = best_realized - reward

            next_prev_prob = current_prob.clone()
            if bool(choose_stochastic.any()):
                chosen_paths = path_idx[choose_stochastic]
                chosen_arms = best_stochastic_idx[choose_stochastic]
                next_prev_prob[chosen_paths, chosen_arms] = true_current[chosen_paths, chosen_arms].to(torch.float32)
            prev_prob = next_prev_prob

    bayes_np = bayes_regret.detach().cpu().numpy()
    realized_np = realized_regret.detach().cpu().numpy()
    action_np = actions.detach().cpu().numpy()
    chosen_stochastic = action_np > 0
    return {
        "bayes_regret_raw": bayes_np,
        "realized_regret_raw": realized_np,
        "action_raw": action_np,
        "final_bayes_regret_mean": float(bayes_np.sum(axis=1).mean()),
        "final_bayes_regret_std": float(bayes_np.sum(axis=1).std(ddof=0)),
        "final_bayes_regret_se": float(bayes_np.sum(axis=1).std(ddof=0) / math.sqrt(n_paths)),
        "final_realized_regret_mean": float(realized_np.sum(axis=1).mean()),
        "final_realized_regret_std": float(realized_np.sum(axis=1).std(ddof=0)),
        "final_realized_regret_se": float(realized_np.sum(axis=1).std(ddof=0) / math.sqrt(n_paths)),
        "stochastic_action_rate": float(chosen_stochastic.mean()),
        "fixed_action_rate": float((~chosen_stochastic).mean()),
    }


def _plot_regret(results: dict[str, dict], *, key: str, ylabel: str, title: str, out_path: Path) -> None:
    colors = {"TS": "#1f77b4", "TS-Gen": "#ff7f0e", "PS": "#2ca02c"}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7.4, 4.5))
    for name in ["TS", "TS-Gen", "PS"]:
        reg = np.asarray(results[name][key], dtype=float)
        cum = np.cumsum(reg, axis=1)
        mean = cum.mean(axis=0)
        se = cum.std(axis=0, ddof=0) / math.sqrt(cum.shape[0])
        x = np.arange(1, reg.shape[1] + 1)
        plt.plot(x, mean, label=name, color=colors[name], linewidth=2.0)
        plt.fill_between(x, mean - 2.0 * se, mean + 2.0 * se, color=colors[name], alpha=0.14, linewidth=0)
    plt.xlabel("t")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(alpha=0.25)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _plot_combined(results: dict[str, dict], out_path: Path) -> None:
    colors = {"TS": "#1f77b4", "TS-Gen": "#ff7f0e", "PS": "#2ca02c"}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    panels = [
        ("bayes_regret_raw", "posterior-mean cumulative regret", "B.2.2 regret used in the note"),
        ("realized_regret_raw", "realized cumulative regret", "Realized oracle regret"),
    ]
    for ax, (key, ylabel, title) in zip(axes, panels, strict=True):
        for name in ["TS", "TS-Gen", "PS"]:
            reg = np.asarray(results[name][key], dtype=float)
            cum = np.cumsum(reg, axis=1)
            mean = cum.mean(axis=0)
            se = cum.std(axis=0, ddof=0) / math.sqrt(cum.shape[0])
            x = np.arange(1, reg.shape[1] + 1)
            ax.plot(x, mean, label=name, color=colors[name], linewidth=2.0)
            ax.fill_between(x, mean - 2.0 * se, mean + 2.0 * se, color=colors[name], alpha=0.14, linewidth=0)
        ax.set_xlabel("t")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the paper/260605 B.2.2 fixed-vs-binary-arms diagnostic.")
    parser.add_argument("--num-stochastic-arms", type=int, default=10)
    parser.add_argument("--horizon", type=int, default=200)
    parser.add_argument("--n-paths", type=int, default=20000)
    parser.add_argument("--p", type=float, default=0.1)
    parser.add_argument("--q", type=float, default=0.8)
    parser.add_argument("--c", type=float, default=0.6)
    parser.add_argument("--completion-horizon", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260605)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out-dir", default=str(ARTIFACT_PLOTS_ROOT / 'ts/b22_fixed_binary_tsgen_ps'))
    parser.add_argument("--save-raw", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA is unavailable in this Python context; stopping instead of CPU fallback.")
    device = torch.device(args.device)
    _ = torch.randn(1, device=device)

    max_favorable_mean = 1.0 - float(args.q) + float(args.q) * float(args.p)
    if not max_favorable_mean < float(args.c):
        raise ValueError(
            "B.2.2 requires 1-q+q*p < c for this diagnostic; "
            f"got 1-q+q*p={max_favorable_mean:.6g}, c={float(args.c):.6g}"
        )

    states = _generate_states(
        n_paths=args.n_paths,
        horizon=args.horizon,
        num_stochastic_arms=args.num_stochastic_arms,
        p=args.p,
        q=args.q,
        device=device,
        seed=args.seed,
    )

    results = {
        "TS": _run_policy(
            policy="TS",
            states=states,
            p=args.p,
            q=args.q,
            c=args.c,
            completion_horizon=args.completion_horizon,
            device=device,
            seed=args.seed + 1,
        ),
        "TS-Gen": _run_policy(
            policy="TS-Gen",
            states=states,
            p=args.p,
            q=args.q,
            c=args.c,
            completion_horizon=args.completion_horizon,
            device=device,
            seed=args.seed + 2,
        ),
        "PS": _run_policy(
            policy="PS",
            states=states,
            p=args.p,
            q=args.q,
            c=args.c,
            completion_horizon=args.completion_horizon,
            device=device,
            seed=args.seed + 3,
        ),
    }

    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_bayes_path = out_dir / "b22_bayes_cumulative_regret.png"
    plot_realized_path = out_dir / "b22_realized_cumulative_regret.png"
    plot_combined_path = out_dir / "b22_regret_plot.png"
    _plot_regret(
        results,
        key="bayes_regret_raw",
        ylabel="posterior-mean cumulative regret",
        title="B.2.2 fixed arm vs binary latent arms",
        out_path=plot_bayes_path,
    )
    _plot_regret(
        results,
        key="realized_regret_raw",
        ylabel="realized cumulative regret",
        title="B.2.2 realized regret check",
        out_path=plot_realized_path,
    )
    _plot_combined(results, plot_combined_path)

    raw_path = None
    if args.save_raw:
        raw_path = out_dir / "b22_fixed_binary_tsgen_ps_raw.npz"
        np.savez(
            raw_path,
            states=states.detach().cpu().numpy(),
            ts_bayes_regret_raw=results["TS"]["bayes_regret_raw"],
            tsgen_bayes_regret_raw=results["TS-Gen"]["bayes_regret_raw"],
            ps_bayes_regret_raw=results["PS"]["bayes_regret_raw"],
            ts_realized_regret_raw=results["TS"]["realized_regret_raw"],
            tsgen_realized_regret_raw=results["TS-Gen"]["realized_regret_raw"],
            ps_realized_regret_raw=results["PS"]["realized_regret_raw"],
            ts_action_raw=results["TS"]["action_raw"],
            tsgen_action_raw=results["TS-Gen"]["action_raw"],
            ps_action_raw=results["PS"]["action_raw"],
        )

    summary = {
        "experiment_kind": "oracle-model-matched diagnostic, not a fair learned-model baseline comparison",
        "source": {
            "pdf": str(PROJECT_ROOT / "paper" / "260605_ko.pdf"),
            "tex": str(PROJECT_ROOT / "paper" / "260605" / "260605_ko.tex"),
            "section": "B.2.2",
        },
        "tested_conditions": {
            "arm_set": "A={0,1,...,K}; arm 0 fixed; arms 1..K stochastic",
            "num_stochastic_arms_K": int(args.num_stochastic_arms),
            "total_arms": int(args.num_stochastic_arms) + 1,
            "horizon_T": int(args.horizon),
            "n_paths": int(args.n_paths),
            "p": float(args.p),
            "q": float(args.q),
            "c": float(args.c),
            "completion_horizon_L": int(args.completion_horizon),
            "seed": int(args.seed),
            "fixed_condition_1_minus_q_plus_qp": float(max_favorable_mean),
            "success_criterion": "Generate finite regret curves for TS, TS-Gen, and PS under the B.2.2 toy law.",
        },
        "decision_rules": {
            "TS": "sample previous latent state theta_{t-1,a}; score stochastic arm by E[theta_t,a | sampled theta_{t-1,a}]",
            "TS-Gen": "sample completed outcomes theta_{t:t+L-1,a}; score stochastic arm by their raw generated average",
            "PS": "sample theta_{t+1,a}; score stochastic arm by E[theta_t,a | H_t, sampled theta_{t+1,a}]",
        },
        "regret_definitions": {
            "bayes_regret": "max_a E[Y_t,a|H_t] - E[Y_t,chosen|H_t], matching the one-step regret calculation in B.2.2",
            "realized_regret": "max_a Y_t,a - Y_t,chosen for the sampled environment path",
        },
        "cuda": _cuda_info(device),
        "results": {
            name: {
                "final_bayes_regret_mean": result["final_bayes_regret_mean"],
                "final_bayes_regret_std": result["final_bayes_regret_std"],
                "final_bayes_regret_se": result["final_bayes_regret_se"],
                "final_realized_regret_mean": result["final_realized_regret_mean"],
                "final_realized_regret_std": result["final_realized_regret_std"],
                "final_realized_regret_se": result["final_realized_regret_se"],
                "stochastic_action_rate": result["stochastic_action_rate"],
                "fixed_action_rate": result["fixed_action_rate"],
            }
            for name, result in results.items()
        },
        "outputs": {
            "combined_plot": str(plot_combined_path),
            "bayes_regret_plot": str(plot_bayes_path),
            "realized_regret_plot": str(plot_realized_path),
            "raw_npz": str(raw_path) if raw_path is not None else None,
        },
    }
    summary_path = out_dir / "b22_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
