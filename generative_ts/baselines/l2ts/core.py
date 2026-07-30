from __future__ import annotations

import numpy as np

from ..common import _as_rng, _normalize


class L2TSAgent:
    """Latent Linear Thompson Sampling for an HMM-style latent bandit.

    This implements the algorithmic core from Nelson et al. (2022): use the
    HMM filtering posterior p(z_t | x_1:t, history) as the linear context and
    maintain one Gaussian linear reward posterior per action. For the smoke
    tests we use known HMM transition/emission parameters; the vendored
    original repository contains the online-EM version used in the paper.
    """

    def __init__(
        self,
        transition: np.ndarray,
        emission: np.ndarray,
        num_actions: int,
        prior: np.ndarray | None = None,
        lambda_mu: float = 1.0,
        reward_var: float = 1.0,
        seed: int | None = None,
    ) -> None:
        self.transition = np.asarray(transition, dtype=float)
        self.emission = np.asarray(emission, dtype=float)
        self.num_states = int(self.transition.shape[0])
        self.num_actions = int(num_actions)
        self.lambda_mu = float(lambda_mu)
        self.reward_var = float(reward_var)
        self.rng = _as_rng(seed)
        self.prior = _normalize(np.ones(self.num_states) if prior is None else prior)
        self.reset()

    def reset(self) -> None:
        self.p = self.prior.copy()
        self.b_mat = np.repeat(
            self.lambda_mu * np.eye(self.num_states)[None, :, :],
            self.num_actions,
            axis=0,
        )
        self.f_vec = np.zeros((self.num_actions, self.num_states), dtype=float)
        self.mu_hat = np.zeros((self.num_actions, self.num_states), dtype=float)
        self._last_action: int | None = None

    def observe_context(self, x_t: int) -> np.ndarray:
        pred = self.p @ self.transition
        self.p = _normalize(pred * self.emission[:, int(x_t)])
        return self.p

    def select(self, x_t: int) -> int:
        self.observe_context(x_t)
        sampled_mu = np.empty_like(self.mu_hat)
        for a in range(self.num_actions):
            cov = self.reward_var * np.linalg.inv(self.b_mat[a])
            sampled_mu[a] = self.rng.multivariate_normal(self.mu_hat[a], cov)
        action = int(np.argmax(sampled_mu @ self.p))
        self._last_action = action
        return action

    def update(self, action: int, reward: float) -> None:
        a = int(action)
        r = float(reward)
        self.b_mat[a] += np.outer(self.p, self.p)
        self.f_vec[a] += self.p * r
        self.mu_hat[a] = np.linalg.solve(self.b_mat[a], self.f_vec[a])

        likelihood = np.exp(-0.5 * (r - self.mu_hat[a]) ** 2 / max(self.reward_var, 1e-12))
        self.p = _normalize(self.p * likelihood)


__all__ = ["L2TSAgent"]
