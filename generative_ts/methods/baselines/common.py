from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch




def _as_rng(seed: int | None) -> np.random.Generator:
    return np.random.default_rng(seed)


def _normalize(x: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    y = np.asarray(x, dtype=float)
    y = np.maximum(y, floor)
    return y / y.sum()


def _default_device(device: str | torch.device | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


@dataclass
class BetaPrior:
    alpha: np.ndarray
    beta: np.ndarray


def beta_prior_from_offline(offline_rewards: np.ndarray, prior_strength: float = 1.0) -> BetaPrior:
    rewards = np.asarray(offline_rewards, dtype=float)
    if rewards.ndim != 3:
        raise ValueError("offline_rewards must have shape (tasks, arms, horizon)")
    successes = rewards.sum(axis=(0, 2))
    trials = rewards.shape[0] * rewards.shape[2]
    alpha = prior_strength + successes
    beta = prior_strength + trials - successes
    return BetaPrior(alpha=alpha.astype(float), beta=beta.astype(float))


__all__ = ["BetaPrior", "beta_prior_from_offline"]
