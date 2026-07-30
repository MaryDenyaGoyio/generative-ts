from __future__ import annotations

import numpy as np

from ..common import BetaPrior, _as_rng


class PSARAgent:
    """Posterior Sampling via Autoregressive Generation for Bernoulli toy tasks."""

    def __init__(
        self,
        prior: BetaPrior,
        num_imagined: int = 64,
        seed: int | None = None,
    ) -> None:
        self.prior = prior
        self.num_arms = int(len(prior.alpha))
        self.num_imagined = int(num_imagined)
        self.rng = _as_rng(seed)
        self.reset()

    def reset(self) -> None:
        self.successes = np.zeros(self.num_arms, dtype=float)
        self.failures = np.zeros(self.num_arms, dtype=float)

    def select(self) -> int:
        scores = []
        for a in range(self.num_arms):
            alpha = self.prior.alpha[a] + self.successes[a]
            beta = self.prior.beta[a] + self.failures[a]
            p = self.rng.beta(alpha, beta)
            generated = self.rng.binomial(1, p, size=self.num_imagined)
            obs_n = self.successes[a] + self.failures[a]
            score = (self.successes[a] + generated.sum()) / max(obs_n + self.num_imagined, 1.0)
            scores.append(score)
        return int(np.argmax(scores))

    def update(self, action: int, reward: float) -> None:
        if reward > 0.5:
            self.successes[int(action)] += 1.0
        else:
            self.failures[int(action)] += 1.0


__all__ = ["PSARAgent"]
