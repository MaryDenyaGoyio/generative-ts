from __future__ import annotations
from generative_ts.paths import SAVES_ROOT as ARTIFACT_SAVES_ROOT

import argparse
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from generative_ts.B_pipeline.bandit.baselines import LARLAgent, NeuralPESAgent, RNLPSAgent
from generative_ts.D_experiment.synthetic.ps_vs_ts.framework_strength.experiments import (
    AR1LinearEnv,
    DiscountedGaussianTS,
    EpisodeResult,
    ExactAR1LatentTS,
    SlidingWindowGaussianTS,
    StructuredGPNonlinearEnv,
    StructuredGPParticleTS,
)
from generative_ts.D_experiment.synthetic.ours.oracle_diagnostics.oracle_guard import (
    add_oracle_diagnostic_arg,
    require_no_oracle_algorithms,
    require_not_oracle_algorithm,
)


@dataclass(frozen=True)
class AgentConfig:
    algorithm: str
    label: str
    params: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {"algorithm": self.algorithm, "label": self.label, "params": self.params}


def _seed_a(split: str, rho: float, seed_idx: int) -> int:
    base = 110000 if split == "val" else 210000
    return base + 1009 * int(round(1000 * float(rho))) + 37 * int(seed_idx)


def _seed_b(split: str, seed_idx: int) -> int:
    base = 310000 if split == "val" else 410000
    return base + 41 * int(seed_idx)


def _mean_se(values: list[float]) -> tuple[float, float]:
    x = np.asarray(values, dtype=float)
    se = float(x.std(ddof=1) / math.sqrt(x.size)) if x.size > 1 else 0.0
    return float(x.mean()), se


def _ci95(values: list[float]) -> tuple[float, float, float]:
    mean, se = _mean_se(values)
    return mean, mean - 1.96 * se, mean + 1.96 * se


def _a_grid() -> dict[str, list[AgentConfig]]:
    return {
        "LARL": [
            AgentConfig("LARL", f"s={s},alpha={alpha:g}", {"s": s, "alpha": alpha})
            for s, alpha in itertools.product([2, 4, 8, 12], [0.5, 1.0, 2.0])
        ],
        "RNLPS": [
            AgentConfig("RNLPS", f"steps={steps},lr={lr:g}", {"train_steps": steps, "lr": lr})
            for steps, lr in itertools.product([1, 2], [3e-3, 1e-2])
        ],
        "NeuralPES": [
            AgentConfig("NeuralPES", f"steps={steps},lr={lr:g}", {"train_steps": steps, "lr": lr})
            for steps, lr in itertools.product([1], [3e-3, 1e-2])
        ],
        "DiscountedTS": [
            AgentConfig("DiscountedTS", f"discount={discount:g}", {"discount": discount})
            for discount in [0.90, 0.95, 0.97, 0.99, 0.995]
        ],
        "SlidingWindowTS": [
            AgentConfig("SlidingWindowTS", f"window={window}", {"window": window})
            for window in [10, 20, 40, 80, 120]
        ],
    }


def _b_grid() -> dict[str, list[AgentConfig]]:
    grid = _a_grid()
    return grid


def _make_agent_a(
    config: AgentConfig,
    env: AR1LinearEnv,
    seed: int,
    *,
    allow_oracle_diagnostic: bool = False,
) -> Any:
    require_not_oracle_algorithm(
        config.algorithm,
        allow_oracle_diagnostic=allow_oracle_diagnostic,
        context="Setting A",
    )
    if config.algorithm == "Ours-Kalman-GP-TS":
        return ExactAR1LatentTS(
            env.gamma,
            env.sigma_theta,
            env.sigma_eps,
            env.mu,
            env.beta,
            seed=seed + 1000,
            allow_oracle_diagnostic=allow_oracle_diagnostic,
        )
    if config.algorithm == "LARL":
        return LARLAgent(num_actions=2, s=config.params["s"], alpha=config.params["alpha"], lambda_reg=1.0, seed=seed + 1000)
    if config.algorithm == "RNLPS":
        return RNLPSAgent(
            num_actions=2,
            candidate_dim=4,
            feature_dim=16,
            hidden_dim=16,
            train_steps=config.params["train_steps"],
            lr=config.params["lr"],
            max_train_examples=32,
            seed=seed + 1000,
        )
    if config.algorithm == "NeuralPES":
        return NeuralPESAgent(
            num_actions=2,
            candidate_dim=4,
            ensemble_size=3,
            hidden_dim=16,
            lookback=4,
            train_steps=config.params["train_steps"],
            lr=config.params["lr"],
            max_train_examples=32,
            seed=seed + 1000,
        )
    if config.algorithm == "DiscountedTS":
        noise_var = env.sigma_eps**2 + env.sigma_theta**2
        return DiscountedGaussianTS(num_actions=2, discount=config.params["discount"], noise_var=noise_var, seed=seed + 1000)
    if config.algorithm == "SlidingWindowTS":
        noise_var = env.sigma_eps**2 + env.sigma_theta**2
        return SlidingWindowGaussianTS(num_actions=2, window=config.params["window"], noise_var=noise_var, seed=seed + 1000)
    raise ValueError(config.algorithm)


def _make_agent_b(
    config: AgentConfig,
    env: StructuredGPNonlinearEnv,
    seed: int,
    particles: int,
    *,
    allow_oracle_diagnostic: bool = False,
) -> Any:
    candidate_dim = env.candidate_features(0).shape[1]
    require_not_oracle_algorithm(
        config.algorithm,
        allow_oracle_diagnostic=allow_oracle_diagnostic,
        context="Setting B",
    )
    if config.algorithm == "Ours-Structured-GP-TS":
        return StructuredGPParticleTS(
            env,
            num_particles=particles,
            seed=seed + 1000,
            allow_oracle_diagnostic=allow_oracle_diagnostic,
        )
    if config.algorithm == "LARL":
        return LARLAgent(num_actions=3, s=config.params["s"], alpha=config.params["alpha"], lambda_reg=1.0, seed=seed + 1000)
    if config.algorithm == "RNLPS":
        return RNLPSAgent(
            num_actions=3,
            candidate_dim=candidate_dim,
            feature_dim=16,
            hidden_dim=16,
            train_steps=config.params["train_steps"],
            lr=config.params["lr"],
            max_train_examples=32,
            seed=seed + 1000,
        )
    if config.algorithm == "NeuralPES":
        return NeuralPESAgent(
            num_actions=3,
            candidate_dim=candidate_dim,
            ensemble_size=3,
            hidden_dim=16,
            lookback=4,
            train_steps=config.params["train_steps"],
            lr=config.params["lr"],
            max_train_examples=32,
            seed=seed + 1000,
        )
    if config.algorithm == "DiscountedTS":
        return DiscountedGaussianTS(num_actions=3, discount=config.params["discount"], noise_var=0.25**2 + 0.5, seed=seed + 1000)
    if config.algorithm == "SlidingWindowTS":
        return SlidingWindowGaussianTS(num_actions=3, window=config.params["window"], noise_var=0.25**2 + 0.5, seed=seed + 1000)
    raise ValueError(config.algorithm)


def run_a_episode(
    config: AgentConfig,
    rho: float,
    seed: int,
    horizon: int,
    allow_oracle_diagnostic: bool = False,
) -> EpisodeResult:
    sigma_theta = 0.18
    sigma_eps = math.sqrt(float(rho)) * sigma_theta
    env = AR1LinearEnv(horizon=horizon, gamma=0.96, sigma_theta=sigma_theta, sigma_eps=sigma_eps, seed=seed)
    agent = _make_agent_a(config, env, seed, allow_oracle_diagnostic=allow_oracle_diagnostic)
    reward_sum = 0.0
    regret_sum = 0.0
    for t in range(horizon):
        feats = env.candidate_features(t)
        if config.algorithm in {"RNLPS", "NeuralPES"}:
            action = int(agent.select(feats))
        else:
            action = int(agent.select())
        regret_sum += env.optimal_mean(t) - env.mean(t, action)
        reward = env.reward(t, action)
        reward_sum += reward
        agent.update(action, reward)
    return EpisodeResult("A_noise_to_drift", config.algorithm, seed, horizon, float(rho), float(reward_sum), float(regret_sum))


def run_b_episode(
    config: AgentConfig,
    seed: int,
    horizon: int,
    particles: int,
    allow_oracle_diagnostic: bool = False,
) -> EpisodeResult:
    env = StructuredGPNonlinearEnv(horizon=horizon, sigma_eps=0.25, seed=seed, num_actions=3)
    agent = _make_agent_b(config, env, seed, particles, allow_oracle_diagnostic=allow_oracle_diagnostic)
    reward_sum = 0.0
    regret_sum = 0.0
    for t in range(horizon):
        feats = env.candidate_features(t)
        if config.algorithm in {"RNLPS", "NeuralPES"}:
            action = int(agent.select(feats))
        elif config.algorithm == "Ours-Structured-GP-TS":
            action = int(agent.select(t))
        else:
            action = int(agent.select())
        regret_sum += env.optimal_mean(t) - env.mean(t, action)
        reward = env.reward(t, action)
        reward_sum += reward
        if config.algorithm == "Ours-Structured-GP-TS":
            agent.update(t, action, reward)
        else:
            agent.update(action, reward)
    return EpisodeResult("B_structured_gp_nonlinear", config.algorithm, seed, horizon, None, float(reward_sum), float(regret_sum))


def _record(
    rows: list[dict[str, Any]],
    result: EpisodeResult,
    split: str,
    seed_idx: int,
    config: AgentConfig,
) -> None:
    d = result.as_dict()
    d.update({"split": split, "seed_idx": seed_idx, "config_label": config.label, "config_params": config.params})
    rows.append(d)


def _summarize_test(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    test_rows = [r for r in rows if r["split"] == "test"]
    keys = sorted({(r["setting"], r["algorithm"], r["rho"]) for r in test_rows}, key=lambda x: (x[0], str(x[2]), x[1]))
    summary = []
    for setting, algorithm, rho in keys:
        subset = [r for r in test_rows if (r["setting"], r["algorithm"], r["rho"]) == (setting, algorithm, rho)]
        regrets = [float(r["cumulative_regret"]) for r in subset]
        rewards = [float(r["cumulative_reward"]) for r in subset]
        mean, lo, hi = _ci95(regrets)
        reward_mean, reward_se = _mean_se(rewards)
        summary.append(
            {
                "setting": setting,
                "algorithm": algorithm,
                "rho": rho,
                "n": len(subset),
                "mean_regret": mean,
                "se_regret": _mean_se(regrets)[1],
                "ci95_regret_low": lo,
                "ci95_regret_high": hi,
                "mean_reward": reward_mean,
                "se_reward": reward_se,
                "config_label": subset[0]["config_label"],
                "config_params": subset[0]["config_params"],
            }
        )
    return summary


def _paired_gaps(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    test_rows = [r for r in rows if r["split"] == "test"]
    out = []
    for setting in sorted({r["setting"] for r in test_rows}):
        rhos = sorted({r["rho"] for r in test_rows if r["setting"] == setting}, key=lambda x: -1 if x is None else float(x))
        for rho in rhos:
            subset = [r for r in test_rows if r["setting"] == setting and r["rho"] == rho]
            ours_name = "Ours-Kalman-GP-TS" if setting == "A_noise_to_drift" else "Ours-Structured-GP-TS"
            ours = {r["seed_idx"]: float(r["cumulative_regret"]) for r in subset if r["algorithm"] == ours_name}
            for alg in sorted({r["algorithm"] for r in subset if r["algorithm"] != ours_name}):
                comp = {r["seed_idx"]: float(r["cumulative_regret"]) for r in subset if r["algorithm"] == alg}
                common = sorted(set(ours).intersection(comp))
                gaps = [comp[i] - ours[i] for i in common]
                mean, lo, hi = _ci95(gaps)
                out.append(
                    {
                        "setting": setting,
                        "rho": rho,
                        "baseline": alg,
                        "ours": ours_name,
                        "n": len(gaps),
                        "mean_regret_gap_baseline_minus_ours": mean,
                        "ci95_gap_low": lo,
                        "ci95_gap_high": hi,
                    }
                )
    return out


def _select_configs(rows: list[dict[str, Any]], setting: str, rho: float | None, grid: dict[str, list[AgentConfig]]) -> dict[str, AgentConfig]:
    chosen = {}
    for alg, configs in grid.items():
        best_config = None
        best_regret = float("inf")
        for cfg in configs:
            vals = [
                float(r["cumulative_regret"])
                for r in rows
                if r["split"] == "val"
                and r["setting"] == setting
                and r["rho"] == rho
                and r["algorithm"] == alg
                and r["config_label"] == cfg.label
            ]
            if not vals:
                continue
            mean_val = float(np.mean(vals))
            if mean_val < best_regret:
                best_regret = mean_val
                best_config = cfg
        if best_config is None:
            raise RuntimeError(f"no validation rows for {setting=} {rho=} {alg=}")
        chosen[alg] = best_config
    return chosen


def _plot(summary: list[dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    setting_a = [r for r in summary if r["setting"] == "A_noise_to_drift"]
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for alg in sorted({r["algorithm"] for r in setting_a}):
        rows = sorted([r for r in setting_a if r["algorithm"] == alg], key=lambda r: float(r["rho"]))
        x = np.asarray([float(r["rho"]) for r in rows])
        y = np.asarray([float(r["mean_regret"]) for r in rows])
        e = np.asarray([1.96 * float(r["se_regret"]) for r in rows])
        ax.errorbar(x, y, yerr=e, marker="o", capsize=3, linewidth=1.6, label=alg)
    ax.set_xscale("log")
    ax.set_xlabel("noise-to-drift ratio rho")
    ax.set_ylabel("test cumulative regret")
    ax.set_title("Setting A: tuned baselines, independent test seeds")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "setting_a_test_regret.png", dpi=180)
    plt.close(fig)

    setting_b = [r for r in summary if r["setting"] == "B_structured_gp_nonlinear"]
    rows = sorted(setting_b, key=lambda r: float(r["mean_regret"]))
    fig, ax = plt.subplots(figsize=(6.8, 4.1))
    y = np.asarray([float(r["mean_regret"]) for r in rows])
    e = np.asarray([1.96 * float(r["se_regret"]) for r in rows])
    ax.bar(np.arange(len(rows)), y, yerr=e, capsize=3)
    ax.set_xticks(np.arange(len(rows)))
    ax.set_xticklabels([r["algorithm"] for r in rows], rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("test cumulative regret")
    ax.set_title("Setting B: tuned baselines, independent test seeds")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "setting_b_test_regret.png", dpi=180)
    plt.close(fig)


def _write_outputs(out_dir: Path, rows: list[dict[str, Any]], selected: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = _summarize_test(rows)
    gaps = _paired_gaps(rows)
    (out_dir / "episode_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (out_dir / "test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "paired_gaps.json").write_text(json.dumps(gaps, indent=2), encoding="utf-8")
    (out_dir / "selected_configs.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    if summary:
        _plot(summary, out_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description="Validation/test benchmark for framework-strength experiments.")
    ap.add_argument("--horizon", type=int, default=200)
    ap.add_argument("--val-seeds", type=int, default=6)
    ap.add_argument("--test-seeds", type=int, default=30)
    ap.add_argument("--rho", type=float, nargs="*", default=[0.05, 0.2, 1.0, 5.0, 20.0])
    ap.add_argument("--particles", type=int, default=320)
    ap.add_argument("--out-dir", type=Path, default=ARTIFACT_SAVES_ROOT / 'framework_strength_benchmark')
    add_oracle_diagnostic_arg(ap)
    args = ap.parse_args()
    require_no_oracle_algorithms(
        ["Ours-Kalman-GP-TS", "Ours-Structured-GP-TS"],
        allow_oracle_diagnostic=args.allow_oracle_diagnostic,
        context="framework-strength benchmark test configs",
    )

    rows: list[dict[str, Any]] = []
    selected: dict[str, Any] = {"A_noise_to_drift": {}, "B_structured_gp_nonlinear": {}}
    a_grid = _a_grid()
    b_grid = _b_grid()

    print("validation: Setting A")
    for rho in args.rho:
        for alg, configs in a_grid.items():
            for cfg in configs:
                regrets = []
                for seed_idx in range(args.val_seeds):
                    result = run_a_episode(
                        cfg,
                        rho,
                        _seed_a("val", rho, seed_idx),
                        args.horizon,
                        allow_oracle_diagnostic=args.allow_oracle_diagnostic,
                    )
                    regrets.append(result.cumulative_regret)
                    _record(rows, result, "val", seed_idx, cfg)
                print(f"VAL A rho={rho:6.2f} {alg:16s} {cfg.label:18s} regret={np.mean(regrets):8.3f}")
                _write_outputs(args.out_dir, rows, selected)
        chosen = _select_configs(rows, "A_noise_to_drift", float(rho), a_grid)
        selected["A_noise_to_drift"][str(rho)] = {alg: cfg.as_dict() for alg, cfg in chosen.items()}
        _write_outputs(args.out_dir, rows, selected)

    print("validation: Setting B")
    for alg, configs in b_grid.items():
        for cfg in configs:
            regrets = []
            for seed_idx in range(args.val_seeds):
                result = run_b_episode(
                    cfg,
                    _seed_b("val", seed_idx),
                    args.horizon,
                    args.particles,
                    allow_oracle_diagnostic=args.allow_oracle_diagnostic,
                )
                regrets.append(result.cumulative_regret)
                _record(rows, result, "val", seed_idx, cfg)
            print(f"VAL B {alg:16s} {cfg.label:18s} regret={np.mean(regrets):8.3f}")
            _write_outputs(args.out_dir, rows, selected)
    chosen_b = _select_configs(rows, "B_structured_gp_nonlinear", None, b_grid)
    selected["B_structured_gp_nonlinear"] = {alg: cfg.as_dict() for alg, cfg in chosen_b.items()}
    _write_outputs(args.out_dir, rows, selected)

    print("test: Setting A")
    for rho in args.rho:
        test_configs = [
            AgentConfig("Ours-Kalman-GP-TS", "oracle-model-matched", {}),
            *[
                AgentConfig(v["algorithm"], v["label"], v["params"])
                for v in selected["A_noise_to_drift"][str(rho)].values()
            ],
        ]
        for cfg in test_configs:
            regrets = []
            for seed_idx in range(args.test_seeds):
                result = run_a_episode(
                    cfg,
                    rho,
                    _seed_a("test", rho, seed_idx),
                    args.horizon,
                    allow_oracle_diagnostic=args.allow_oracle_diagnostic,
                )
                regrets.append(result.cumulative_regret)
                _record(rows, result, "test", seed_idx, cfg)
            print(f"TEST A rho={rho:6.2f} {cfg.algorithm:22s} {cfg.label:18s} regret={np.mean(regrets):8.3f}")
            _write_outputs(args.out_dir, rows, selected)
        _write_outputs(args.out_dir, rows, selected)

    print("test: Setting B")
    test_configs_b = [
        AgentConfig("Ours-Structured-GP-TS", f"oracle-structured-gp-particles={args.particles}", {}),
        *[
            AgentConfig(v["algorithm"], v["label"], v["params"])
            for v in selected["B_structured_gp_nonlinear"].values()
        ],
    ]
    for cfg in test_configs_b:
        regrets = []
        for seed_idx in range(args.test_seeds):
            result = run_b_episode(
                cfg,
                _seed_b("test", seed_idx),
                args.horizon,
                args.particles,
                allow_oracle_diagnostic=args.allow_oracle_diagnostic,
            )
            regrets.append(result.cumulative_regret)
            _record(rows, result, "test", seed_idx, cfg)
        print(f"TEST B {cfg.algorithm:22s} {cfg.label:18s} regret={np.mean(regrets):8.3f}")
        _write_outputs(args.out_dir, rows, selected)

    _write_outputs(args.out_dir, rows, selected)
    print(f"wrote {args.out_dir / 'test_summary.json'}")
    print(f"wrote {args.out_dir / 'paired_gaps.json'}")


if __name__ == "__main__":
    main()
