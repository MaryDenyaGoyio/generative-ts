from __future__ import annotations

from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..common import _as_rng, _default_device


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


__all__ = ["NeuralPESAgent"]
