from __future__ import annotations
from generative_ts.paths import SAVES_ROOT as ARTIFACT_SAVES_ROOT

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from generative_ts.B_pipeline.bandit.baselines import LARLAgent, NeuralPESAgent, RNLPSAgent
from generative_ts.D_experiment.synthetic.ours.oracle_diagnostics.oracle_guard import (
    add_oracle_diagnostic_arg,
    require_no_oracle_algorithms,
    require_not_oracle_algorithm,
)


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(int(seed))


def _normal_logpdf(y: float, mean: np.ndarray, sigma: float) -> np.ndarray:
    var = float(sigma) ** 2
    return -0.5 * ((float(y) - mean) ** 2 / var + math.log(2.0 * math.pi * var))


def _softmax_log_weights(log_w: np.ndarray) -> np.ndarray:
    z = log_w - np.max(log_w)
    w = np.exp(z)
    return w / w.sum()


@dataclass
class EpisodeResult:
    setting: str
    algorithm: str
    seed: int
    horizon: int
    rho: float | None
    cumulative_reward: float
    cumulative_regret: float

    def as_dict(self) -> dict[str, float | int | str | None]:
        return {
            "setting": self.setting,
            "algorithm": self.algorithm,
            "seed": self.seed,
            "horizon": self.horizon,
            "rho": self.rho,
            "cumulative_reward": self.cumulative_reward,
            "cumulative_regret": self.cumulative_regret,
        }


class AR1LinearEnv:
    def __init__(
        self,
        horizon: int,
        gamma: float,
        sigma_theta: float,
        sigma_eps: float,
        seed: int,
    ) -> None:
        self.horizon = int(horizon)
        self.gamma = float(gamma)
        self.sigma_theta = float(sigma_theta)
        self.sigma_eps = float(sigma_eps)
        self.rng = _rng(seed)
        self.mu = np.asarray([0.0, 0.0], dtype=float)
        self.beta = np.asarray([1.0, -1.0], dtype=float)
        self.theta = np.zeros(self.horizon, dtype=float)
        stat_std = self.sigma_theta / math.sqrt(max(1.0 - self.gamma**2, 1e-9))
        self.theta[0] = self.rng.normal(0.0, stat_std)
        for t in range(1, self.horizon):
            self.theta[t] = self.gamma * self.theta[t - 1] + self.rng.normal(0.0, self.sigma_theta)

    def candidate_features(self, t: int) -> np.ndarray:
        # Action features available to neural baselines; latent is intentionally hidden.
        rows = []
        for a in range(2):
            one_hot = np.zeros(2, dtype=np.float32)
            one_hot[a] = 1.0
            rows.append(np.concatenate([one_hot, [float(t) / max(self.horizon - 1, 1), 1.0]]))
        return np.asarray(rows, dtype=np.float32)

    def mean(self, t: int, action: int) -> float:
        return float(self.mu[int(action)] + self.beta[int(action)] * self.theta[int(t)])

    def optimal_mean(self, t: int) -> float:
        return float(max(self.mean(t, 0), self.mean(t, 1)))

    def reward(self, t: int, action: int) -> float:
        return float(self.mean(t, action) + self.rng.normal(0.0, self.sigma_eps))


class ExactAR1LatentTS:
    def __init__(
        self,
        gamma: float,
        sigma_theta: float,
        sigma_eps: float,
        mu: np.ndarray,
        beta: np.ndarray,
        seed: int,
        allow_oracle_diagnostic: bool = False,
    ) -> None:
        require_not_oracle_algorithm(
            "Ours-Kalman-GP-TS",
            allow_oracle_diagnostic=allow_oracle_diagnostic,
            context="ExactAR1LatentTS",
        )
        self.gamma = float(gamma)
        self.sigma_theta = float(sigma_theta)
        self.sigma_eps = float(sigma_eps)
        self.mu = np.asarray(mu, dtype=float)
        self.beta = np.asarray(beta, dtype=float)
        self.rng = _rng(seed)
        self.t = 0
        self.m = 0.0
        self.v = self.sigma_theta**2 / max(1.0 - self.gamma**2, 1e-9)

    def _predict_to_current(self) -> None:
        if self.t > 0:
            self.m = self.gamma * self.m
            self.v = self.gamma**2 * self.v + self.sigma_theta**2

    def select(self, _features: np.ndarray | None = None) -> int:
        self._predict_to_current()
        theta_sample = self.rng.normal(self.m, math.sqrt(max(self.v, 1e-12)))
        return int(np.argmax(self.mu + self.beta * theta_sample))

    def update(self, action: int, reward: float) -> None:
        a = int(action)
        y = float(reward) - self.mu[a]
        h = self.beta[a]
        s = h * h * self.v + self.sigma_eps**2
        k = self.v * h / max(s, 1e-12)
        self.m = self.m + k * (y - h * self.m)
        self.v = max((1.0 - k * h) * self.v, 1e-12)
        self.t += 1


class DiscountedGaussianTS:
    def __init__(self, num_actions: int, discount: float = 0.97, prior_var: float = 10.0, noise_var: float = 1.0, seed: int = 0) -> None:
        self.num_actions = int(num_actions)
        self.discount = float(discount)
        self.prior_precision = 1.0 / float(prior_var)
        self.noise_precision = 1.0 / float(noise_var)
        self.rng = _rng(seed)
        self.precision = np.full(self.num_actions, self.prior_precision, dtype=float)
        self.b = np.zeros(self.num_actions, dtype=float)

    def select(self, _features: np.ndarray | None = None) -> int:
        mean = self.b / np.maximum(self.precision, 1e-12)
        std = np.sqrt(1.0 / np.maximum(self.precision, 1e-12))
        return int(np.argmax(self.rng.normal(mean, std)))

    def update(self, action: int, reward: float) -> None:
        self.precision = self.prior_precision + self.discount * (self.precision - self.prior_precision)
        self.b = self.discount * self.b
        a = int(action)
        self.precision[a] += self.noise_precision
        self.b[a] += self.noise_precision * float(reward)


class SlidingWindowGaussianTS:
    def __init__(self, num_actions: int, window: int = 20, prior_var: float = 10.0, noise_var: float = 1.0, seed: int = 0) -> None:
        self.num_actions = int(num_actions)
        self.window = int(window)
        self.prior_precision = 1.0 / float(prior_var)
        self.noise_precision = 1.0 / float(noise_var)
        self.rng = _rng(seed)
        self.obs: list[tuple[int, float]] = []

    def select(self, _features: np.ndarray | None = None) -> int:
        recent = self.obs[-self.window :]
        precision = np.full(self.num_actions, self.prior_precision, dtype=float)
        b = np.zeros(self.num_actions, dtype=float)
        for a, r in recent:
            precision[a] += self.noise_precision
            b[a] += self.noise_precision * r
        mean = b / np.maximum(precision, 1e-12)
        std = np.sqrt(1.0 / np.maximum(precision, 1e-12))
        return int(np.argmax(self.rng.normal(mean, std)))

    def update(self, action: int, reward: float) -> None:
        self.obs.append((int(action), float(reward)))


def _run_setting_a_episode(
    algorithm: str,
    rho: float,
    seed: int,
    horizon: int,
    allow_oracle_diagnostic: bool = False,
) -> EpisodeResult:
    sigma_theta = 0.18
    sigma_eps = math.sqrt(float(rho)) * sigma_theta
    env = AR1LinearEnv(horizon=horizon, gamma=0.96, sigma_theta=sigma_theta, sigma_eps=sigma_eps, seed=seed)
    require_not_oracle_algorithm(
        algorithm,
        allow_oracle_diagnostic=allow_oracle_diagnostic,
        context="Setting A",
    )
    if algorithm == "Ours-Kalman-GP-TS":
        agent = ExactAR1LatentTS(
            env.gamma,
            env.sigma_theta,
            env.sigma_eps,
            env.mu,
            env.beta,
            seed=seed + 1000,
            allow_oracle_diagnostic=allow_oracle_diagnostic,
        )
    elif algorithm == "LARL":
        agent = LARLAgent(num_actions=2, s=4, alpha=1.0, lambda_reg=1.0, seed=seed + 1000)
    elif algorithm == "RNLPS":
        agent = RNLPSAgent(
            num_actions=2,
            candidate_dim=4,
            feature_dim=12,
            hidden_dim=12,
            train_steps=1,
            lr=5e-3,
            max_train_examples=32,
            seed=seed + 1000,
        )
    elif algorithm == "NeuralPES":
        agent = NeuralPESAgent(
            num_actions=2,
            candidate_dim=4,
            ensemble_size=3,
            hidden_dim=12,
            lookback=4,
            train_steps=1,
            lr=5e-3,
            max_train_examples=32,
            seed=seed + 1000,
        )
    elif algorithm == "DiscountedTS":
        agent = DiscountedGaussianTS(num_actions=2, discount=0.97, noise_var=sigma_eps**2 + sigma_theta**2, seed=seed + 1000)
    elif algorithm == "SlidingWindowTS":
        agent = SlidingWindowGaussianTS(num_actions=2, window=20, noise_var=sigma_eps**2 + sigma_theta**2, seed=seed + 1000)
    else:
        raise ValueError(algorithm)

    reward_sum = 0.0
    regret_sum = 0.0
    for t in range(horizon):
        feats = env.candidate_features(t)
        if algorithm in {"RNLPS", "NeuralPES"}:
            action = int(agent.select(feats))
        elif algorithm == "Ours-Kalman-GP-TS":
            action = int(agent.select())
        else:
            action = int(agent.select())
        regret_sum += env.optimal_mean(t) - env.mean(t, action)
        reward = env.reward(t, action)
        reward_sum += reward
        agent.update(action, reward)

    return EpisodeResult("A_noise_to_drift", algorithm, seed, horizon, float(rho), float(reward_sum), float(regret_sum))


def _rbf_kernel(t: np.ndarray, lengthscale: float, variance: float) -> np.ndarray:
    d = t[:, None] - t[None, :]
    return variance * np.exp(-0.5 * (d / lengthscale) ** 2)


def _periodic_kernel(t: np.ndarray, period: float, lengthscale: float, variance: float) -> np.ndarray:
    d = np.pi * np.abs(t[:, None] - t[None, :]) / period
    return variance * np.exp(-2.0 * (np.sin(d) ** 2) / (lengthscale**2))


class StructuredGPNonlinearEnv:
    def __init__(self, horizon: int, sigma_eps: float, seed: int, num_actions: int = 3) -> None:
        self.horizon = int(horizon)
        self.sigma_eps = float(sigma_eps)
        self.num_actions = int(num_actions)
        self.rng = _rng(seed)
        self.t_grid = np.arange(self.horizon, dtype=float)
        self.theta = self._sample_latents(1, self.rng)[0]
        self.action_bias = np.asarray([-0.10, 0.05, 0.00], dtype=float)[: self.num_actions]

    def _sample_latents(self, n: int, rng: np.random.Generator) -> np.ndarray:
        t = self.t_grid
        kernels = [
            _rbf_kernel(t, lengthscale=30.0, variance=0.8),
            _rbf_kernel(t, lengthscale=4.0, variance=0.5),
            _periodic_kernel(t, period=18.0, lengthscale=1.1, variance=0.45),
        ]
        out = np.empty((int(n), self.horizon, 3), dtype=float)
        for j, k in enumerate(kernels):
            chol = np.linalg.cholesky(k + 1e-5 * np.eye(self.horizon))
            out[:, :, j] = rng.normal(size=(int(n), self.horizon)) @ chol.T
        return out

    def sample_prior_particles(self, n: int, seed: int) -> np.ndarray:
        return self._sample_latents(n, _rng(seed))

    def context(self, t: int) -> np.ndarray:
        x1 = math.sin(2.0 * math.pi * t / 13.0)
        x2 = math.cos(2.0 * math.pi * t / 29.0)
        return np.asarray([x1, x2], dtype=np.float32)

    def candidate_features(self, t: int) -> np.ndarray:
        x = self.context(t)
        rows = []
        for a in range(self.num_actions):
            one_hot = np.zeros(self.num_actions, dtype=np.float32)
            one_hot[a] = 1.0
            rows.append(np.concatenate([x, one_hot, [float(t) / max(self.horizon - 1, 1)]]))
        return np.asarray(rows, dtype=np.float32)

    def mean_from_theta(self, theta_t: np.ndarray, t: int, action: int) -> float:
        x = self.context(t)
        a = int(action)
        z1, z2, z3 = theta_t
        if a == 0:
            val = 0.75 * np.tanh(z1 + 0.4 * x[0]) + 0.25 * z3 + self.action_bias[a]
        elif a == 1:
            val = 0.55 * np.sin(z2 + x[1]) + 0.45 * z1 * z3 + self.action_bias[a]
        else:
            val = 0.45 * np.cos(z3 - x[0]) + 0.35 * z2 - 0.20 * z1 * z2 + self.action_bias[a]
        return float(val)

    def mean(self, t: int, action: int) -> float:
        return self.mean_from_theta(self.theta[int(t)], int(t), int(action))

    def optimal_mean(self, t: int) -> float:
        return float(max(self.mean(t, a) for a in range(self.num_actions)))

    def reward(self, t: int, action: int) -> float:
        return float(self.mean(t, action) + self.rng.normal(0.0, self.sigma_eps))


class StructuredGPParticleTS:
    def __init__(
        self,
        env: StructuredGPNonlinearEnv,
        num_particles: int,
        seed: int,
        allow_oracle_diagnostic: bool = False,
    ) -> None:
        require_not_oracle_algorithm(
            "Ours-Structured-GP-TS",
            allow_oracle_diagnostic=allow_oracle_diagnostic,
            context="StructuredGPParticleTS",
        )
        self.env = env
        self.rng = _rng(seed)
        self.particles = env.sample_prior_particles(num_particles, seed + 17)
        self.log_w = np.zeros(int(num_particles), dtype=float)

    def select(self, t: int, _features: np.ndarray | None = None) -> int:
        weights = _softmax_log_weights(self.log_w)
        idx = int(self.rng.choice(self.particles.shape[0], p=weights))
        means = [self.env.mean_from_theta(self.particles[idx, int(t)], int(t), a) for a in range(self.env.num_actions)]
        return int(np.argmax(means))

    def update(self, t: int, action: int, reward: float) -> None:
        means = np.asarray(
            [self.env.mean_from_theta(self.particles[i, int(t)], int(t), int(action)) for i in range(self.particles.shape[0])],
            dtype=float,
        )
        self.log_w += _normal_logpdf(float(reward), means, self.env.sigma_eps)
        self.log_w -= np.max(self.log_w)


def _run_setting_b_episode(
    algorithm: str,
    seed: int,
    horizon: int,
    num_particles: int,
    allow_oracle_diagnostic: bool = False,
) -> EpisodeResult:
    env = StructuredGPNonlinearEnv(horizon=horizon, sigma_eps=0.25, seed=seed, num_actions=3)
    candidate_dim = env.candidate_features(0).shape[1]
    require_not_oracle_algorithm(
        algorithm,
        allow_oracle_diagnostic=allow_oracle_diagnostic,
        context="Setting B",
    )
    if algorithm == "Ours-Structured-GP-TS":
        agent = StructuredGPParticleTS(
            env,
            num_particles=num_particles,
            seed=seed + 1000,
            allow_oracle_diagnostic=allow_oracle_diagnostic,
        )
    elif algorithm == "LARL":
        agent = LARLAgent(num_actions=3, s=4, alpha=1.0, lambda_reg=1.0, seed=seed + 1000)
    elif algorithm == "RNLPS":
        agent = RNLPSAgent(
            num_actions=3,
            candidate_dim=candidate_dim,
            feature_dim=16,
            hidden_dim=16,
            train_steps=1,
            lr=5e-3,
            max_train_examples=32,
            seed=seed + 1000,
        )
    elif algorithm == "NeuralPES":
        agent = NeuralPESAgent(
            num_actions=3,
            candidate_dim=candidate_dim,
            ensemble_size=3,
            hidden_dim=16,
            lookback=4,
            train_steps=1,
            lr=5e-3,
            max_train_examples=32,
            seed=seed + 1000,
        )
    elif algorithm == "DiscountedTS":
        agent = DiscountedGaussianTS(num_actions=3, discount=0.97, noise_var=0.25**2 + 0.5, seed=seed + 1000)
    elif algorithm == "SlidingWindowTS":
        agent = SlidingWindowGaussianTS(num_actions=3, window=20, noise_var=0.25**2 + 0.5, seed=seed + 1000)
    else:
        raise ValueError(algorithm)

    reward_sum = 0.0
    regret_sum = 0.0
    for t in range(horizon):
        feats = env.candidate_features(t)
        if algorithm in {"RNLPS", "NeuralPES"}:
            action = int(agent.select(feats))
        elif algorithm == "Ours-Structured-GP-TS":
            action = int(agent.select(t))
        else:
            action = int(agent.select())
        regret_sum += env.optimal_mean(t) - env.mean(t, action)
        reward = env.reward(t, action)
        reward_sum += reward
        if algorithm == "Ours-Structured-GP-TS":
            agent.update(t, action, reward)
        else:
            agent.update(action, reward)

    return EpisodeResult("B_structured_gp_nonlinear", algorithm, seed, horizon, None, float(reward_sum), float(regret_sum))


def summarize(rows: list[EpisodeResult]) -> list[dict[str, float | str | None]]:
    keys = sorted({(r.setting, r.algorithm, r.rho) for r in rows})
    out = []
    for setting, algorithm, rho in keys:
        vals = np.asarray([r.cumulative_regret for r in rows if (r.setting, r.algorithm, r.rho) == (setting, algorithm, rho)], dtype=float)
        rewards = np.asarray([r.cumulative_reward for r in rows if (r.setting, r.algorithm, r.rho) == (setting, algorithm, rho)], dtype=float)
        out.append(
            {
                "setting": setting,
                "algorithm": algorithm,
                "rho": rho,
                "n": int(vals.size),
                "mean_regret": float(vals.mean()),
                "se_regret": float(vals.std(ddof=1) / math.sqrt(vals.size)) if vals.size > 1 else 0.0,
                "mean_reward": float(rewards.mean()),
            }
        )
    return out


def plot_summary(summary: list[dict[str, float | str | None]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    setting_a = [row for row in summary if row["setting"] == "A_noise_to_drift"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for alg in sorted({str(row["algorithm"]) for row in setting_a}):
        rows = sorted([row for row in setting_a if row["algorithm"] == alg], key=lambda r: float(r["rho"]))
        x = np.asarray([float(row["rho"]) for row in rows])
        y = np.asarray([float(row["mean_regret"]) for row in rows])
        e = np.asarray([float(row["se_regret"]) for row in rows])
        ax.errorbar(x, y, yerr=e, marker="o", linewidth=1.6, capsize=2.5, label=alg)
    ax.set_xscale("log")
    ax.set_xlabel("noise-to-drift ratio rho")
    ax.set_ylabel("cumulative regret")
    ax.set_title("Setting A: AR(1) noise-to-drift stress test")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "setting_a_regret.png", dpi=180)
    plt.close(fig)

    setting_b = [row for row in summary if row["setting"] == "B_structured_gp_nonlinear"]
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    algs = sorted({str(row["algorithm"]) for row in setting_b})
    y = np.asarray([float(next(row["mean_regret"] for row in setting_b if row["algorithm"] == alg)) for alg in algs])
    e = np.asarray([float(next(row["se_regret"] for row in setting_b if row["algorithm"] == alg)) for alg in algs])
    ax.bar(np.arange(len(algs)), y, yerr=e, capsize=3.0)
    ax.set_xticks(np.arange(len(algs)))
    ax.set_xticklabels(algs, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("cumulative regret")
    ax.set_title("Setting B: nonlinear structured GP latent dynamics")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "setting_b_regret.png", dpi=180)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run framework strength experiments from 260513_M.pdf.")
    ap.add_argument("--horizon", type=int, default=80)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--rho", type=float, nargs="*", default=[0.05, 0.2, 1.0, 5.0, 20.0])
    ap.add_argument("--particles", type=int, default=160)
    ap.add_argument("--out-dir", type=Path, default=ARTIFACT_SAVES_ROOT / 'framework_strength')
    add_oracle_diagnostic_arg(ap)
    args = ap.parse_args()

    setting_a_algs = ["Ours-Kalman-GP-TS", "LARL", "RNLPS", "NeuralPES", "DiscountedTS", "SlidingWindowTS"]
    setting_b_algs = ["Ours-Structured-GP-TS", "LARL", "RNLPS", "NeuralPES", "DiscountedTS", "SlidingWindowTS"]
    require_no_oracle_algorithms(
        [*setting_a_algs, *setting_b_algs],
        allow_oracle_diagnostic=args.allow_oracle_diagnostic,
        context="run_framework_strength_experiments.py",
    )

    rows: list[EpisodeResult] = []
    for rho in args.rho:
        for seed_idx in range(args.seeds):
            base_seed = 1000 + 97 * seed_idx + int(round(100 * rho))
            for alg in setting_a_algs:
                result = _run_setting_a_episode(
                    alg,
                    rho,
                    base_seed,
                    args.horizon,
                    allow_oracle_diagnostic=args.allow_oracle_diagnostic,
                )
                rows.append(result)
                print(
                    f"A rho={rho:6.2f} seed={seed_idx:02d} {alg:22s} "
                    f"regret={result.cumulative_regret:8.3f} reward={result.cumulative_reward:8.3f}"
                )

    for seed_idx in range(args.seeds):
        base_seed = 5000 + 101 * seed_idx
        for alg in setting_b_algs:
            result = _run_setting_b_episode(
                alg,
                base_seed,
                args.horizon,
                args.particles,
                allow_oracle_diagnostic=args.allow_oracle_diagnostic,
            )
            rows.append(result)
            print(
                f"B seed={seed_idx:02d} {alg:22s} "
                f"regret={result.cumulative_regret:8.3f} reward={result.cumulative_reward:8.3f}"
            )

    summary = summarize(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "episode_results.json").write_text(
        json.dumps([row.as_dict() for row in rows], indent=2),
        encoding="utf-8",
    )
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_summary(summary, args.out_dir)

    print(f"wrote {args.out_dir / 'episode_results.json'}")
    print(f"wrote {args.out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
