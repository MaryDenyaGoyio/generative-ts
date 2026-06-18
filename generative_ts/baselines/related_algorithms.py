from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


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


class _RNLPSFeatureNet(nn.Module):
    def __init__(self, history_dim: int, candidate_dim: int, feature_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.gru = nn.GRU(history_dim, hidden_dim, batch_first=True)
        self.body = nn.Sequential(
            nn.Linear(hidden_dim + candidate_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim),
            nn.ReLU(),
        )
        self.head = nn.Linear(feature_dim, 1)

    def features(self, history: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
        if history.numel() == 0:
            h = torch.zeros((1, self.gru.hidden_size), device=candidate.device)
        else:
            _, h_n = self.gru(history.unsqueeze(0))
            h = h_n[-1]
        return self.body(torch.cat([h, candidate.view(1, -1)], dim=-1)).view(-1)

    def forward(self, history: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(history, candidate)).view(())


class RNLPSAgent:
    """PyTorch recurrent neural-linear posterior sampling adapter.

    The original public code is TensorFlow 1.x. This implementation preserves
    the decision structure: a recurrent feature map over history plus a Gaussian
    linear posterior sampled at action time.
    """

    def __init__(
        self,
        num_actions: int,
        candidate_dim: int,
        feature_dim: int = 16,
        hidden_dim: int = 16,
        lambda_reg: float = 1.0,
        noise_var: float = 1.0,
        train_steps: int = 2,
        lr: float = 1e-2,
        max_train_examples: int | None = None,
        seed: int | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        self.num_actions = int(num_actions)
        self.candidate_dim = int(candidate_dim)
        self.feature_dim = int(feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.lambda_reg = float(lambda_reg)
        self.noise_var = float(noise_var)
        self.train_steps = int(train_steps)
        self.lr = float(lr)
        self.max_train_examples = None if max_train_examples is None else int(max_train_examples)
        self.rng = _as_rng(seed)
        torch.manual_seed(0 if seed is None else int(seed))
        self.device = _default_device(device)
        self.history_dim = self.num_actions + 1
        self.net = _RNLPSFeatureNet(self.history_dim, self.candidate_dim, self.feature_dim, self.hidden_dim).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        self.reset()

    def reset(self) -> None:
        self.history: list[np.ndarray] = []
        self.examples: list[tuple[np.ndarray, np.ndarray, float]] = []
        self._last_history: np.ndarray | None = None
        self._last_candidate: np.ndarray | None = None

    def _history_tensor(self, history: np.ndarray | None = None) -> torch.Tensor:
        hist = np.asarray(self.history if history is None else history, dtype=np.float32)
        if hist.size == 0:
            return torch.empty((0, self.history_dim), dtype=torch.float32, device=self.device)
        return torch.as_tensor(hist, dtype=torch.float32, device=self.device)

    def _candidate_tensor(self, candidate: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(candidate, dtype=torch.float32, device=self.device)

    def _train_feature_map(self) -> None:
        if not self.examples:
            return
        examples = self.examples[-self.max_train_examples :] if self.max_train_examples else self.examples
        self.net.train()
        for _ in range(self.train_steps):
            total = torch.zeros((), device=self.device)
            for hist, cand, reward in examples:
                pred = self.net(self._history_tensor(hist), self._candidate_tensor(cand))
                target = torch.tensor(float(reward), dtype=torch.float32, device=self.device)
                total = total + F.mse_loss(pred, target)
            total = total / len(examples)
            self.opt.zero_grad()
            total.backward()
            self.opt.step()

    def _posterior(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.examples:
            return np.zeros(self.feature_dim), np.eye(self.feature_dim) / self.lambda_reg
        examples = self.examples[-self.max_train_examples :] if self.max_train_examples else self.examples
        self.net.eval()
        phis, ys = [], []
        with torch.no_grad():
            for hist, cand, reward in examples:
                phi = self.net.features(self._history_tensor(hist), self._candidate_tensor(cand))
                phis.append(phi.detach().cpu().numpy())
                ys.append(float(reward))
        x = np.asarray(phis, dtype=float)
        y = np.asarray(ys, dtype=float)
        precision = self.lambda_reg * np.eye(self.feature_dim) + (x.T @ x) / self.noise_var
        cov = np.linalg.inv(precision)
        mean = cov @ (x.T @ y) / self.noise_var
        return mean, cov

    def select(self, candidates: np.ndarray) -> int:
        candidates = np.asarray(candidates, dtype=np.float32)
        self._train_feature_map()
        mean, cov = self._posterior()
        w = self.rng.multivariate_normal(mean, cov)
        hist_snapshot = np.asarray(self.history, dtype=np.float32)
        self.net.eval()
        scores = []
        with torch.no_grad():
            for cand in candidates:
                phi = self.net.features(self._history_tensor(hist_snapshot), self._candidate_tensor(cand))
                scores.append(float(phi.detach().cpu().numpy() @ w))
        action = int(np.argmax(scores))
        self._last_history = hist_snapshot.copy()
        self._last_candidate = candidates[action].copy()
        return action

    def update(self, action: int, reward: float) -> None:
        if self._last_history is not None and self._last_candidate is not None:
            self.examples.append((self._last_history.copy(), self._last_candidate.copy(), float(reward)))
        h = np.zeros(self.history_dim, dtype=np.float32)
        h[int(action)] = 1.0
        h[-1] = float(reward)
        self.history.append(h)


class _RewardParticle(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.base = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())
        self.head = nn.Linear(hidden_dim, 1)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x.view(1, -1)).view(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x)).view(())


class _WeightSequenceModel(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gru = nn.GRU(dim, dim, batch_first=True)
        self.out = nn.Linear(dim, dim)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        _, h = self.gru(seq.unsqueeze(0))
        return self.out(h[-1]).view(-1)


class NeuralPESAgent:
    """Lightweight Neural Predictive Ensemble Sampling implementation.

    No public code was found. This follows Zhu et al. (2023): an ensemble of
    reward models, per-particle GRU sequence models over last-layer weights,
    and predictive models that score w_{t+2} elementwise multiplied by the
    current context-action representation.
    """

    def __init__(
        self,
        num_actions: int,
        candidate_dim: int,
        ensemble_size: int = 3,
        hidden_dim: int = 16,
        lookback: int = 4,
        train_steps: int = 1,
        train_interval: int = 1,
        lr: float = 1e-2,
        max_train_examples: int | None = None,
        seed: int | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        self.num_actions = int(num_actions)
        self.candidate_dim = int(candidate_dim)
        self.ensemble_size = int(ensemble_size)
        self.hidden_dim = int(hidden_dim)
        self.lookback = int(lookback)
        self.train_steps = int(train_steps)
        self.train_interval = max(int(train_interval), 1)
        self.lr = float(lr)
        self.max_train_examples = None if max_train_examples is None else int(max_train_examples)
        self.rng = _as_rng(seed)
        torch.manual_seed(0 if seed is None else int(seed))
        self.device = _default_device(device)
        self.reward_models = nn.ModuleList([_RewardParticle(candidate_dim, hidden_dim) for _ in range(ensemble_size)]).to(self.device)
        self.seq_models = nn.ModuleList([_WeightSequenceModel(hidden_dim) for _ in range(ensemble_size)]).to(self.device)
        self.pred_models = nn.ModuleList(
            [nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1)) for _ in range(ensemble_size)]
        ).to(self.device)
        self.opts = [
            torch.optim.Adam(
                list(self.reward_models[m].parameters())
                + list(self.seq_models[m].parameters())
                + list(self.pred_models[m].parameters()),
                lr=self.lr,
            )
            for m in range(ensemble_size)
        ]
        self.reset()

    def reset(self) -> None:
        self.replay: list[tuple[np.ndarray, float]] = []
        self.weight_history: list[list[np.ndarray]] = [[] for _ in range(self.ensemble_size)]
        self._last_candidate: np.ndarray | None = None
        self._select_count = 0

    def _tensor(self, x: np.ndarray | Iterable[float]) -> torch.Tensor:
        return torch.as_tensor(np.asarray(x, dtype=np.float32), dtype=torch.float32, device=self.device)

    def _head_weight(self, m: int) -> np.ndarray:
        return self.reward_models[m].head.weight.detach().view(-1).cpu().numpy().copy()

    def _predict_future_weight(self, m: int) -> torch.Tensor:
        hist = self.weight_history[m]
        if len(hist) < self.lookback:
            return self.reward_models[m].head.weight.detach().view(-1)
        seq = self._tensor(np.asarray(hist[-self.lookback :], dtype=np.float32))
        return self.seq_models[m](seq)

    def _train(self) -> None:
        if not self.replay:
            return
        replay = self.replay[-self.max_train_examples :] if self.max_train_examples else self.replay
        for m in range(self.ensemble_size):
            model = self.reward_models[m]
            seq_model = self.seq_models[m]
            pred_model = self.pred_models[m]
            model.train()
            seq_model.train()
            pred_model.train()
            for _ in range(self.train_steps):
                total = torch.zeros((), device=self.device)
                for cand, reward in replay:
                    pred = model(self._tensor(cand))
                    target = torch.tensor(float(reward), dtype=torch.float32, device=self.device)
                    total = total + F.mse_loss(pred, target)

                hist = self.weight_history[m]
                if len(hist) > self.lookback:
                    for j in range(self.lookback, len(hist)):
                        seq = self._tensor(np.asarray(hist[j - self.lookback : j], dtype=np.float32))
                        target_w = self._tensor(hist[j])
                        total = total + 0.1 * F.mse_loss(seq_model(seq), target_w)

                if len(hist) > 2:
                    upper = min(len(self.replay), len(hist) - 2)
                    lower = max(0, upper - len(replay))
                    for j in range(lower, upper):
                        cand, reward = self.replay[j]
                        with torch.no_grad():
                            feat = model.features(self._tensor(cand))
                            future_w = self._tensor(hist[j + 2])
                        pred = pred_model(future_w * feat).view(())
                        target = torch.tensor(float(reward), dtype=torch.float32, device=self.device)
                        total = total + F.mse_loss(pred, target)

                total = total / max(1, len(replay))
                self.opts[m].zero_grad()
                total.backward()
                self.opts[m].step()
            self.weight_history[m].append(self._head_weight(m))

    def select(self, candidates: np.ndarray) -> int:
        candidates = np.asarray(candidates, dtype=np.float32)
        if self._select_count % self.train_interval == 0:
            self._train()
        self._select_count += 1
        m = int(self.rng.integers(self.ensemble_size))
        reward_model = self.reward_models[m]
        future_w = self._predict_future_weight(m).detach()
        reward_model.eval()
        scores = []
        with torch.no_grad():
            for cand in candidates:
                feat = reward_model.features(self._tensor(cand))
                z = future_w * feat
                preds = [self.pred_models[i](z).view(()) for i in range(self.ensemble_size)]
                scores.append(float(torch.stack(preds).mean().detach().cpu()))
        action = int(np.argmax(scores))
        self._last_candidate = candidates[action].copy()
        return action

    def update(self, action: int, reward: float) -> None:
        del action
        if self._last_candidate is not None:
            self.replay.append((self._last_candidate.copy(), float(reward)))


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
