from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SmokeResult:
    algorithm: str
    task: str
    horizon: int
    cumulative_reward: float
    cumulative_regret: float
    seed: int
    notes: str = ""

    def as_dict(self) -> dict[str, float | int | str]:
        return {
            "algorithm": self.algorithm,
            "task": self.task,
            "horizon": self.horizon,
            "cumulative_reward": self.cumulative_reward,
            "cumulative_regret": self.cumulative_regret,
            "seed": self.seed,
            "notes": self.notes,
        }


class HMMGaussianBandit:
    def __init__(self, seed: int = 0, horizon: int = 80) -> None:
        self.rng = np.random.default_rng(seed)
        self.horizon = int(horizon)
        self.transition = np.asarray([[0.92, 0.08], [0.10, 0.90]], dtype=float)
        self.emission = np.asarray([[0.78, 0.17, 0.05], [0.06, 0.24, 0.70]], dtype=float)
        self.reward_means = np.asarray([[0.15, 1.05], [0.95, 0.05]], dtype=float)
        self.reward_std = 0.20
        self.z = int(self.rng.integers(2))
        self.t = 0

    def step_context(self) -> int:
        if self.t > 0:
            self.z = int(self.rng.choice(2, p=self.transition[self.z]))
        return int(self.rng.choice(3, p=self.emission[self.z]))

    def mean_reward(self, action: int) -> float:
        return float(self.reward_means[int(action), self.z])

    def optimal_mean(self) -> float:
        return float(np.max(self.reward_means[:, self.z]))

    def reward(self, action: int) -> float:
        r = self.mean_reward(action) + self.reward_std * self.rng.normal()
        self.t += 1
        return float(r)


class ARLatentBandit:
    def __init__(self, seed: int = 0, horizon: int = 80, num_actions: int = 2) -> None:
        self.rng = np.random.default_rng(seed)
        self.horizon = int(horizon)
        self.num_actions = int(num_actions)
        self.phi = 0.94
        self.sigma_z = 0.35
        self.sigma_r = 0.15
        self.z = float(self.rng.normal(scale=0.3))
        self.t = 0
        self.base = np.asarray([0.15, 0.35], dtype=float)
        self.loading = np.asarray([0.75, -0.65], dtype=float)

    def advance(self) -> None:
        if self.t > 0:
            self.z = float(self.phi * self.z + self.sigma_z * self.rng.normal())

    def context(self) -> np.ndarray:
        return np.asarray(
            [
                np.sin(2.0 * np.pi * self.t / 17.0),
                np.cos(2.0 * np.pi * self.t / 23.0),
            ],
            dtype=np.float32,
        )

    def candidates(self) -> np.ndarray:
        c = self.context()
        rows = []
        for a in range(self.num_actions):
            one_hot = np.zeros(self.num_actions, dtype=np.float32)
            one_hot[a] = 1.0
            rows.append(np.concatenate([c, one_hot, c * (2 * a - 1)]))
        return np.asarray(rows, dtype=np.float32)

    def mean_reward(self, action: int) -> float:
        c = self.context()
        seasonal = 0.08 * c[0] * (1 if int(action) == 1 else -1)
        return float(self.base[int(action)] + self.loading[int(action)] * self.z + seasonal)

    def optimal_mean(self) -> float:
        return float(max(self.mean_reward(a) for a in range(self.num_actions)))

    def reward(self, action: int) -> float:
        r = self.mean_reward(action) + self.sigma_r * self.rng.normal()
        self.t += 1
        return float(r)


class MetaBernoulliBandit:
    def __init__(self, probs: np.ndarray, seed: int = 0) -> None:
        self.probs = np.asarray(probs, dtype=float)
        self.num_arms = int(self.probs.size)
        self.rng = np.random.default_rng(seed)

    def optimal_mean(self) -> float:
        return float(np.max(self.probs))

    def reward(self, action: int) -> float:
        return float(self.rng.binomial(1, self.probs[int(action)]))


def make_offline_meta_rewards(seed: int = 0, tasks: int = 60, arms: int = 5, horizon: int = 40) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    arm_quality = rng.beta(2.0, 2.0, size=arms)
    probs = np.clip(0.15 + 0.7 * arm_quality, 0.02, 0.98)
    offline = rng.binomial(1, probs[None, :, None], size=(tasks, arms, horizon)).astype(float)
    new_probs = np.clip(rng.beta(10 * probs, 10 * (1 - probs)), 0.02, 0.98)
    return offline, new_probs
