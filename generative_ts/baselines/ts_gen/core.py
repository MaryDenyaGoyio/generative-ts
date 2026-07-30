from __future__ import annotations

import numpy as np

from ..common import BetaPrior, _as_rng


class TSGenAgent:
    """Generative TS adapter using a sampled complete Bernoulli task."""

    def __init__(self, prior: BetaPrior, seed: int | None = None) -> None:
        self.prior = prior
        self.num_arms = int(len(prior.alpha))
        self.rng = _as_rng(seed)
        self.reset()

    def reset(self) -> None:
        self.successes = np.zeros(self.num_arms, dtype=float)
        self.failures = np.zeros(self.num_arms, dtype=float)

    def select(self) -> int:
        sampled_task = self.rng.beta(self.prior.alpha + self.successes, self.prior.beta + self.failures)
        return int(np.argmax(sampled_task))

    def update(self, action: int, reward: float) -> None:
        if reward > 0.5:
            self.successes[int(action)] += 1.0
        else:
            self.failures[int(action)] += 1.0


__all__ = ["TSGenAgent"]
