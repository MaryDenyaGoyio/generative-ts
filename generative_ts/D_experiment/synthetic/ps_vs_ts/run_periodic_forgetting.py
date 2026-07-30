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

from generative_ts.D_experiment.synthetic.ours.oracle_diagnostics.oracle_guard import (
    add_oracle_diagnostic_arg,
    require_no_oracle_algorithms,
    require_not_oracle_algorithm,
)
from generative_ts.B_pipeline.bandit.baselines import LARLAgent
from generative_ts.D_experiment.synthetic.ps_vs_ts.framework_strength.benchmark import AgentConfig, _ci95, _mean_se
from generative_ts.D_experiment.synthetic.ps_vs_ts.framework_strength.experiments import DiscountedGaussianTS, SlidingWindowGaussianTS


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(int(seed))


def _rbf_kernel(t: np.ndarray, lengthscale: float, variance: float) -> np.ndarray:
    d = t[:, None] - t[None, :]
    return variance * np.exp(-0.5 * (d / lengthscale) ** 2)


def _periodic_kernel(t: np.ndarray, period: float, lengthscale: float, variance: float) -> np.ndarray:
    d = np.pi * np.abs(t[:, None] - t[None, :]) / period
    return variance * np.exp(-2.0 * (np.sin(d) ** 2) / (lengthscale**2))


@dataclass(frozen=True)
class PeriodicCondition:
    periodic_amp: float
    period: int
    drift_amp: float
    noise_sigma: float

    @property
    def label(self) -> str:
        return f"periodic_amp={self.periodic_amp:g}"

    def as_dict(self) -> dict[str, float | int | str]:
        return {
            "label": self.label,
            "periodic_amp": self.periodic_amp,
            "period": self.period,
            "drift_amp": self.drift_amp,
            "noise_sigma": self.noise_sigma,
        }


@dataclass
class PeriodicEpisodeResult:
    setting: str
    algorithm: str
    seed: int
    seed_idx: int
    split: str
    horizon: int
    condition: dict[str, float | int | str]
    config_label: str
    config_params: dict[str, Any]
    cumulative_reward: float
    cumulative_regret: float
    normalized_regret: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "setting": self.setting,
            "algorithm": self.algorithm,
            "seed": self.seed,
            "seed_idx": self.seed_idx,
            "split": self.split,
            "horizon": self.horizon,
            "condition": self.condition,
            "config_label": self.config_label,
            "config_params": self.config_params,
            "cumulative_reward": self.cumulative_reward,
            "cumulative_regret": self.cumulative_regret,
            "normalized_regret": self.normalized_regret,
        }


class PeriodicLatentBanditEnv:
    def __init__(self, horizon: int, condition: PeriodicCondition, seed: int, num_actions: int = 2) -> None:
        self.horizon = int(horizon)
        self.condition = condition
        self.num_actions = int(num_actions)
        self.rng = _rng(seed)
        self.t_grid = np.arange(self.horizon, dtype=float)
        self.kernel = self._kernel()
        chol = np.linalg.cholesky(self.kernel + 1e-6 * np.eye(self.horizon))
        self.theta = self.rng.normal(size=self.horizon) @ chol.T
        self.reward_noise = self.rng.normal(0.0, condition.noise_sigma, size=(self.horizon, self.num_actions))
        self.signs = np.asarray([1.0, -1.0], dtype=float)

    def _kernel(self) -> np.ndarray:
        c = self.condition
        t = self.t_grid
        k = np.zeros((self.horizon, self.horizon), dtype=float)
        if c.periodic_amp > 0:
            k += _periodic_kernel(t, period=c.period, lengthscale=0.65, variance=c.periodic_amp**2)
        if c.drift_amp > 0:
            k += _rbf_kernel(t, lengthscale=4.0 * c.period, variance=c.drift_amp**2)
        return k + 1e-7 * np.eye(self.horizon)

    def mean(self, t: int, action: int) -> float:
        return float(self.signs[int(action)] * self.theta[int(t)])

    def optimal_mean(self, t: int) -> float:
        return float(abs(self.theta[int(t)]))

    def worst_mean(self, t: int) -> float:
        return float(-abs(self.theta[int(t)]))

    def reward(self, t: int, action: int) -> float:
        return float(self.mean(t, action) + self.reward_noise[int(t), int(action)])

    def max_regret_scale(self) -> float:
        return float(sum(self.optimal_mean(t) - self.worst_mean(t) for t in range(self.horizon)))


class ExactPeriodicGPTS:
    def __init__(
        self,
        env: PeriodicLatentBanditEnv,
        seed: int,
        allow_oracle_diagnostic: bool = False,
    ) -> None:
        require_not_oracle_algorithm(
            "Ours-Periodic-GP-TS",
            allow_oracle_diagnostic=allow_oracle_diagnostic,
            context="ExactPeriodicGPTS",
        )
        self.env = env
        self.rng = _rng(seed)
        self.mean = np.zeros(env.horizon, dtype=float)
        self.cov = env.kernel.copy()

    def select(self, t: int) -> int:
        var = max(float(self.cov[int(t), int(t)]), 1e-12)
        theta_sample = self.rng.normal(float(self.mean[int(t)]), math.sqrt(var))
        return int(0 if theta_sample >= 0.0 else 1)

    def update(self, t: int, action: int, reward: float) -> None:
        idx = int(t)
        sign = float(self.env.signs[int(action)])
        obs_var = float(self.cov[idx, idx] + self.env.condition.noise_sigma**2)
        gain = sign * self.cov[:, idx] / max(obs_var, 1e-12)
        innovation = float(reward) - sign * float(self.mean[idx])
        self.mean = self.mean + gain * innovation
        self.cov = self.cov - np.outer(self.cov[:, idx], self.cov[idx, :]) / max(obs_var, 1e-12)
        self.cov = 0.5 * (self.cov + self.cov.T)
        diag = np.maximum(np.diag(self.cov), 1e-12)
        np.fill_diagonal(self.cov, diag)


def _grid() -> dict[str, list[AgentConfig]]:
    return {
        "LARL": [
            AgentConfig("LARL", f"s={s},alpha={alpha:g}", {"s": s, "alpha": alpha})
            for s, alpha in itertools.product([4, 12, 24, 48], [0.5, 1.0])
        ],
        "DiscountedTS": [
            AgentConfig("DiscountedTS", f"discount={discount:g}", {"discount": discount})
            for discount in [0.80, 0.90, 0.95, 0.98, 0.995]
        ],
        "SlidingWindowTS": [
            AgentConfig("SlidingWindowTS", f"window={window}", {"window": window})
            for window in [6, 12, 24, 48, 96]
        ],
    }


def _seed(split: str, amp: float, seed_idx: int) -> int:
    base = 520000 if split == "val" else 620000
    return base + 1009 * int(round(1000.0 * float(amp))) + 43 * int(seed_idx)


def _make_agent(
    config: AgentConfig,
    env: PeriodicLatentBanditEnv,
    seed: int,
    *,
    allow_oracle_diagnostic: bool = False,
) -> Any:
    signal_var = env.condition.periodic_amp**2 + env.condition.drift_amp**2
    noise_var = env.condition.noise_sigma**2 + signal_var
    require_not_oracle_algorithm(
        config.algorithm,
        allow_oracle_diagnostic=allow_oracle_diagnostic,
        context="periodic recurrence",
    )
    if config.algorithm == "Ours-Periodic-GP-TS":
        return ExactPeriodicGPTS(
            env,
            seed=seed + 1000,
            allow_oracle_diagnostic=allow_oracle_diagnostic,
        )
    if config.algorithm == "LARL":
        return LARLAgent(num_actions=2, s=config.params["s"], alpha=config.params["alpha"], lambda_reg=1.0, seed=seed + 1000)
    if config.algorithm == "DiscountedTS":
        return DiscountedGaussianTS(num_actions=2, discount=config.params["discount"], noise_var=noise_var, seed=seed + 1000)
    if config.algorithm == "SlidingWindowTS":
        return SlidingWindowGaussianTS(num_actions=2, window=config.params["window"], noise_var=noise_var, seed=seed + 1000)
    raise ValueError(config.algorithm)


def run_episode(
    config: AgentConfig,
    condition: PeriodicCondition,
    seed: int,
    seed_idx: int,
    split: str,
    horizon: int,
    allow_oracle_diagnostic: bool = False,
) -> PeriodicEpisodeResult:
    env = PeriodicLatentBanditEnv(horizon=horizon, condition=condition, seed=seed)
    agent = _make_agent(config, env, seed, allow_oracle_diagnostic=allow_oracle_diagnostic)
    reward_sum = 0.0
    regret_sum = 0.0
    for t in range(horizon):
        if config.algorithm == "Ours-Periodic-GP-TS":
            action = int(agent.select(t))
        else:
            action = int(agent.select())
        regret_sum += env.optimal_mean(t) - env.mean(t, action)
        reward = env.reward(t, action)
        reward_sum += reward
        if config.algorithm == "Ours-Periodic-GP-TS":
            agent.update(t, action, reward)
        else:
            agent.update(action, reward)
    denom = max(env.max_regret_scale(), 1e-12)
    return PeriodicEpisodeResult(
        setting="periodic_recurrence",
        algorithm=config.algorithm,
        seed=seed,
        seed_idx=seed_idx,
        split=split,
        horizon=horizon,
        condition=condition.as_dict(),
        config_label=config.label,
        config_params=config.params,
        cumulative_reward=float(reward_sum),
        cumulative_regret=float(regret_sum),
        normalized_regret=float(regret_sum / denom),
    )


def _condition_key(row: dict[str, Any]) -> str:
    return str(row["condition"]["label"])


def _summarize(rows: list[dict[str, Any]], metric: str = "normalized_regret") -> list[dict[str, Any]]:
    test_rows = [row for row in rows if row["split"] == "test"]
    keys = sorted({(_condition_key(row), row["algorithm"]) for row in test_rows})
    out = []
    for cond_label, algorithm in keys:
        subset = [row for row in test_rows if _condition_key(row) == cond_label and row["algorithm"] == algorithm]
        vals = [float(row[metric]) for row in subset]
        raw_vals = [float(row["cumulative_regret"]) for row in subset]
        mean, lo, hi = _ci95(vals)
        raw_mean, raw_se = _mean_se(raw_vals)
        out.append(
            {
                "condition": subset[0]["condition"],
                "algorithm": algorithm,
                "n": len(subset),
                "mean_normalized_regret": mean,
                "se_normalized_regret": _mean_se(vals)[1],
                "ci95_normalized_regret_low": lo,
                "ci95_normalized_regret_high": hi,
                "mean_cumulative_regret": raw_mean,
                "se_cumulative_regret": raw_se,
                "config_label": subset[0]["config_label"],
                "config_params": subset[0]["config_params"],
            }
        )
    return out


def _paired_gaps(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    test_rows = [row for row in rows if row["split"] == "test"]
    out = []
    for cond_label in sorted({_condition_key(row) for row in test_rows}):
        subset = [row for row in test_rows if _condition_key(row) == cond_label]
        ours = {row["seed_idx"]: float(row["normalized_regret"]) for row in subset if row["algorithm"] == "Ours-Periodic-GP-TS"}
        for alg in sorted({row["algorithm"] for row in subset if row["algorithm"] != "Ours-Periodic-GP-TS"}):
            comp = {row["seed_idx"]: float(row["normalized_regret"]) for row in subset if row["algorithm"] == alg}
            common = sorted(set(ours).intersection(comp))
            gaps = [comp[i] - ours[i] for i in common]
            mean, lo, hi = _ci95(gaps)
            out.append(
                {
                    "condition": subset[0]["condition"],
                    "baseline": alg,
                    "ours": "Ours-Periodic-GP-TS",
                    "n": len(gaps),
                    "mean_normalized_regret_gap_baseline_minus_ours": mean,
                    "ci95_gap_low": lo,
                    "ci95_gap_high": hi,
                }
            )
    return out


def _select_configs(rows: list[dict[str, Any]], grid: dict[str, list[AgentConfig]], condition: PeriodicCondition) -> dict[str, AgentConfig]:
    chosen = {}
    cond_label = condition.label
    for alg, configs in grid.items():
        best = None
        best_value = float("inf")
        for cfg in configs:
            vals = [
                float(row["normalized_regret"])
                for row in rows
                if row["split"] == "val"
                and _condition_key(row) == cond_label
                and row["algorithm"] == alg
                and row["config_label"] == cfg.label
            ]
            if not vals:
                continue
            value = float(np.mean(vals))
            if value < best_value:
                best = cfg
                best_value = value
        if best is None:
            raise RuntimeError(f"no validation rows for {cond_label=} {alg=}")
        chosen[alg] = best
    return chosen


def _plot(summary: list[dict[str, Any]], out_dir: Path) -> None:
    if not summary:
        return
    amps = sorted({float(row["condition"]["periodic_amp"]) for row in summary})
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for alg in sorted({row["algorithm"] for row in summary}):
        rows = sorted([row for row in summary if row["algorithm"] == alg], key=lambda r: float(r["condition"]["periodic_amp"]))
        x = np.asarray([float(row["condition"]["periodic_amp"]) for row in rows])
        y = np.asarray([float(row["mean_normalized_regret"]) for row in rows])
        e = np.asarray([1.96 * float(row["se_normalized_regret"]) for row in rows])
        ax.errorbar(x, y, yerr=e, marker="o", capsize=3, linewidth=1.7, label=alg)
    ax.set_xticks(amps)
    ax.set_xlabel("periodic component amplitude")
    ax.set_ylabel("normalized regret")
    ax.set_title("Periodic recurrence stress test")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "periodic_normalized_regret.png", dpi=180)
    plt.close(fig)


def _write_outputs(out_dir: Path, rows: list[dict[str, Any]], selected: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = _summarize(rows)
    gaps = _paired_gaps(rows)
    (out_dir / "episode_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (out_dir / "test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "paired_gaps.json").write_text(json.dumps(gaps, indent=2), encoding="utf-8")
    (out_dir / "selected_configs.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    _plot(summary, out_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description="Periodic recurrence experiment against forgetting baselines.")
    ap.add_argument("--horizon", type=int, default=240)
    ap.add_argument("--period", type=int, default=24)
    ap.add_argument("--periodic-amp", type=float, nargs="*", default=[0.0, 0.4, 0.8, 1.2])
    ap.add_argument("--drift-amp", type=float, default=0.25)
    ap.add_argument("--noise-sigma", type=float, default=0.35)
    ap.add_argument("--val-seeds", type=int, default=8)
    ap.add_argument("--test-seeds", type=int, default=30)
    ap.add_argument("--out-dir", type=Path, default=ARTIFACT_SAVES_ROOT / 'periodic_forgetting')
    add_oracle_diagnostic_arg(ap)
    args = ap.parse_args()
    require_no_oracle_algorithms(
        ["Ours-Periodic-GP-TS"],
        allow_oracle_diagnostic=args.allow_oracle_diagnostic,
        context="periodic-forgetting test configs",
    )

    grid = _grid()
    conditions = [
        PeriodicCondition(periodic_amp=float(amp), period=args.period, drift_amp=args.drift_amp, noise_sigma=args.noise_sigma)
        for amp in args.periodic_amp
    ]
    rows: list[dict[str, Any]] = []
    selected: dict[str, Any] = {}

    print("validation")
    for condition in conditions:
        for alg, configs in grid.items():
            for cfg in configs:
                vals = []
                for seed_idx in range(args.val_seeds):
                    result = run_episode(
                        cfg,
                        condition,
                        _seed("val", condition.periodic_amp, seed_idx),
                        seed_idx,
                        "val",
                        args.horizon,
                        allow_oracle_diagnostic=args.allow_oracle_diagnostic,
                    )
                    vals.append(result.normalized_regret)
                    rows.append(result.as_dict())
                print(f"VAL {condition.label:18s} {alg:16s} {cfg.label:16s} norm_regret={np.mean(vals):7.4f}")
                _write_outputs(args.out_dir, rows, selected)
        chosen = _select_configs(rows, grid, condition)
        selected[condition.label] = {alg: cfg.as_dict() for alg, cfg in chosen.items()}
        _write_outputs(args.out_dir, rows, selected)

    print("test")
    for condition in conditions:
        configs = [
            AgentConfig("Ours-Periodic-GP-TS", "oracle-model-matched-periodic-kernel", {}),
            *[AgentConfig(v["algorithm"], v["label"], v["params"]) for v in selected[condition.label].values()],
        ]
        for cfg in configs:
            vals = []
            for seed_idx in range(args.test_seeds):
                result = run_episode(
                    cfg,
                    condition,
                    _seed("test", condition.periodic_amp, seed_idx),
                    seed_idx,
                    "test",
                    args.horizon,
                    allow_oracle_diagnostic=args.allow_oracle_diagnostic,
                )
                vals.append(result.normalized_regret)
                rows.append(result.as_dict())
            print(f"TEST {condition.label:18s} {cfg.algorithm:22s} {cfg.label:28s} norm_regret={np.mean(vals):7.4f}")
            _write_outputs(args.out_dir, rows, selected)

    _write_outputs(args.out_dir, rows, selected)
    print(f"wrote {args.out_dir / 'test_summary.json'}")
    print(f"wrote {args.out_dir / 'paired_gaps.json'}")


if __name__ == "__main__":
    main()
