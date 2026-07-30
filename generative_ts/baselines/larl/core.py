from __future__ import annotations

import numpy as np

from ..common import _as_rng


class LARLAgent:
    """Latent AR LinUCB from Trella et al. (2025), fixed-s variant.

    The state construction follows the public implementation: concatenate
    reward-weighted recent action one-hots, recent action one-hots, and a
    constant. BIC selection of s can be layered on top; the smoke test fixes s
    to keep the run deterministic and small.
    """

    def __init__(
        self,
        num_actions: int,
        s: int = 2,
        alpha: float = 1.0,
        lambda_reg: float = 1.0,
        seed: int | None = None,
    ) -> None:
        self.num_actions = int(num_actions)
        self.s = int(s)
        self.alpha = float(alpha)
        self.lambda_reg = float(lambda_reg)
        self.state_dim = 2 * self.s * self.num_actions + 1
        self.rng = _as_rng(seed)
        self.reset()

    def reset(self) -> None:
        self.actions: list[int] = []
        self.rewards: list[float] = []
        self.v = [self.lambda_reg * np.eye(self.state_dim) for _ in range(self.num_actions)]
        self.b = [np.zeros(self.state_dim, dtype=float) for _ in range(self.num_actions)]
        self.theta = [np.zeros(self.state_dim, dtype=float) for _ in range(self.num_actions)]
        self._last_state: np.ndarray | None = None

    def _state(self) -> np.ndarray | None:
        if len(self.actions) < self.s:
            return None
        recent_actions = self.actions[-self.s :]
        recent_rewards = self.rewards[-self.s :]
        eye = np.eye(self.num_actions)
        weighted = [float(r) * eye[int(a)] for r, a in zip(recent_rewards, recent_actions)]
        action_bits = [eye[int(a)] for a in recent_actions]
        return np.concatenate([*weighted, *action_bits, np.ones(1)])

    def select(self) -> int:
        state = self._state()
        self._last_state = state
        if state is None:
            return int(len(self.actions) % self.num_actions)
        scores = []
        for a in range(self.num_actions):
            inv_v = np.linalg.inv(self.v[a])
            mean = float(self.theta[a] @ state)
            bonus = self.alpha * float(np.sqrt(np.maximum(state @ inv_v @ state, 0.0)))
            scores.append(mean + bonus)
        return int(np.argmax(scores))

    def update(self, action: int, reward: float) -> None:
        if self._last_state is not None:
            a = int(action)
            x = self._last_state
            self.v[a] += np.outer(x, x)
            self.b[a] += x * float(reward)
            self.theta[a] = np.linalg.solve(self.v[a], self.b[a])
        self.actions.append(int(action))
        self.rewards.append(float(reward))


__all__ = ["LARLAgent"]
