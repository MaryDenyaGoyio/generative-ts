from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..common import _as_rng, _default_device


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


__all__ = ["RNLPSAgent"]
