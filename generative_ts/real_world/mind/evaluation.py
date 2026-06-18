from __future__ import annotations

import argparse
import copy
import json
import random
import shutil
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]

import sys

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from generative_ts.dataset.mind_bandit import (  # noqa: E402
    MINDRoundBundle,
    MINDRoundDataset,
    MINDWindowDataset,
    build_mind_bandit_bundle,
    bundle_summary,
)
from generative_ts.models.mind_gppvae_bandit import MINDGPPVAEBandit  # noqa: E402


def _require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this Python context; refusing CPU fallback.")
    device = torch.device("cuda:0")
    _ = torch.randn(1, device=device)
    return device


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def _save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _parse_int_grid(text: str) -> list[int]:
    values = [int(part.strip()) for part in str(text).split(",") if part.strip()]
    if not values:
        raise ValueError("integer grid must contain at least one value")
    return values


def _parse_float_grid(text: str) -> list[float]:
    values = [float(part.strip()) for part in str(text).split(",") if part.strip()]
    if not values:
        raise ValueError("float grid must contain at least one value")
    return values


def _rounds_from_bundle(bundle: MINDRoundBundle, limit: int) -> list[dict[str, torch.Tensor]]:
    ds = MINDRoundDataset(bundle, stop=limit)
    return [ds[idx] for idx in range(len(ds))]


def _slice_bundle(bundle: MINDRoundBundle, start: int, stop: int, split_name: str) -> MINDRoundBundle:
    start = max(0, int(start))
    stop = min(int(stop), bundle.num_rounds)
    if stop < start:
        stop = start
    sl = slice(start, stop)
    return MINDRoundBundle(
        article_features=bundle.article_features,
        candidate_ids=bundle.candidate_ids[sl],
        candidate_mask=bundle.candidate_mask[sl],
        labels=bundle.labels[sl],
        logged_actions=bundle.logged_actions[sl],
        logged_rewards=bundle.logged_rewards[sl],
        history_ids=bundle.history_ids[sl],
        history_mask=bundle.history_mask[sl],
        timestamps=bundle.timestamps[sl],
        impression_ids=bundle.impression_ids[sl],
        news_id_to_index=bundle.news_id_to_index,
        feature_dim=bundle.feature_dim,
        max_candidates=bundle.max_candidates,
        max_history=bundle.max_history,
        split_name=split_name,
        source_zip=bundle.source_zip,
        user_indices=bundle.user_indices[sl] if bundle.user_indices is not None else None,
        user_id_to_index=bundle.user_id_to_index,
        candidate_mode=bundle.candidate_mode,
    )


def _plot_loss(log_rows: list[dict[str, float]], out_path: Path) -> None:
    def series(*keys: str) -> list[float]:
        values: list[float] = []
        for row in log_rows:
            for key in keys:
                if key in row:
                    values.append(row[key])
                    break
            else:
                raise KeyError(keys)
        return values

    epochs = [row["epoch"] for row in log_rows]
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.4))
    axes = axes.reshape(-1)
    axes[0].plot(epochs, [row["train_loss"] for row in log_rows], marker="o", label="train")
    axes[0].plot(epochs, [row["dev_loss"] for row in log_rows], marker="s", label="validation")
    axes[0].set_title("negative ELBO")
    axes[0].set_xlabel("epoch")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(frameon=False)

    axes[1].plot(
        epochs,
        series("train_uniform_sampled_action_nll"),
        marker="o",
        label="train",
    )
    axes[1].plot(
        epochs,
        series("dev_uniform_sampled_action_nll"),
        marker="s",
        label="validation",
    )
    axes[1].set_title("uniform-sampled action reward NLL")
    axes[1].set_xlabel("epoch")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(frameon=False)

    axes[2].plot(
        epochs,
        series("train_all_candidate_nll"),
        marker="o",
        label="train",
    )
    axes[2].plot(
        epochs,
        series("dev_all_candidate_nll"),
        marker="^",
        label="validation",
    )
    axes[2].set_title("all-candidate reward NLL")
    axes[2].set_xlabel("epoch")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(frameon=False)

    axes[3].plot(
        epochs,
        series("train_candidate_set_nll"),
        marker="o",
        label="train",
    )
    axes[3].plot(
        epochs,
        series("dev_candidate_set_nll"),
        marker="D",
        label="validation",
    )
    axes[3].set_title("candidate-set click NLL")
    axes[3].set_xlabel("epoch")
    axes[3].grid(True, alpha=0.3)
    axes[3].legend(frameon=False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_policy_curves(policy_metrics: dict[str, dict[str, Any]], out_path: Path) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(6.8, 3.8))
    for name, metrics in policy_metrics.items():
        rewards = np.asarray(metrics["mean_rewards"], dtype=np.float32)
        rounds = np.arange(1, rewards.size + 1)
        ax.plot(rounds, rewards.cumsum(), linewidth=2.0, label=name)

    ax.set_title("cumulative reward")
    ax.set_xlabel("round")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_policy_rollout_curves(
    policy_rollouts: dict[str, list[dict[str, Any]]],
    policy_metrics: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(6.8, 3.8))
    for name, rollouts in policy_rollouts.items():
        for rollout in rollouts:
            rewards = np.asarray(rollout["rewards"], dtype=np.float32)
            rounds = np.arange(1, rewards.size + 1)
            ax.plot(rounds, rewards.cumsum(), linewidth=0.9, alpha=0.22)
        mean_rewards = np.asarray(policy_metrics[name]["mean_rewards"], dtype=np.float32)
        rounds = np.arange(1, mean_rewards.size + 1)
        ax.plot(rounds, mean_rewards.cumsum(), linewidth=2.2, label=f"{name} mean")

    ax.set_title("cumulative reward by evaluation repetition")
    ax.set_xlabel("round")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


@dataclass
class LinearTSConfig:
    prior_precision: float = 1.0
    reward_noise: float = 0.5
    sample_scale: float = 0.75
    discount: float = 0.97
    window: int = 64


class DiagLinearTS:
    def __init__(
        self,
        dim: int,
        device: torch.device,
        cfg: LinearTSConfig,
        mode: str,
        prior_mean: torch.Tensor | None = None,
    ):
        self.dim = int(dim)
        self.device = device
        self.cfg = cfg
        self.mode = mode
        self.prior = float(cfg.prior_precision)
        self.noise_inv = 1.0 / float(cfg.reward_noise)
        self.prior_precision = torch.full((self.dim,), self.prior, device=device)
        if prior_mean is None:
            self.prior_mean = torch.zeros(self.dim, device=device)
        else:
            self.prior_mean = prior_mean.detach().to(device=device, dtype=torch.float32).flatten()
            if int(self.prior_mean.numel()) != self.dim:
                raise ValueError(f"linear TS prior mean has dim {self.prior_mean.numel()}, expected {self.dim}")
        self.prior_b = self.prior_precision * self.prior_mean
        self.precision = self.prior_precision.clone()
        self.b = self.prior_b.clone()
        self.window: deque[tuple[torch.Tensor, float]] = deque(maxlen=int(cfg.window))

    @property
    def mean(self) -> torch.Tensor:
        return self.b / torch.clamp(self.precision, min=1e-8)

    def sample_weight(self) -> torch.Tensor:
        std = float(self.cfg.sample_scale) / torch.sqrt(torch.clamp(self.precision, min=1e-8))
        return self.mean + std * torch.randn_like(std)

    def choose(self, phi: torch.Tensor, mask: torch.Tensor) -> int:
        w = self.sample_weight()
        scores = phi @ w
        scores = scores.masked_fill(~mask, -1e9)
        return int(torch.argmax(scores).item())

    def observe(self, x: torch.Tensor, reward: float) -> None:
        x = x.detach()
        y = float(reward)
        if self.mode == "sw":
            self.window.append((x, y))
            self.precision = self.prior_precision.clone()
            self.b = self.prior_b.clone()
            for x_i, y_i in self.window:
                self.precision = self.precision + self.noise_inv * x_i.pow(2)
                self.b = self.b + self.noise_inv * x_i * y_i
            return

        if self.mode == "ds":
            gamma = float(self.cfg.discount)
            self.precision = self.prior_precision + gamma * (self.precision - self.prior_precision)
            self.b = self.prior_b + gamma * (self.b - self.prior_b)

        self.precision = self.precision + self.noise_inv * x.pow(2)
        self.b = self.b + self.noise_inv * x * y


def _policy_feature(user_context: torch.Tensor, candidate_features: torch.Tensor) -> torch.Tensor:
    squeeze_batch = False
    if user_context.dim() == 1:
        user_context = user_context.unsqueeze(0)
        squeeze_batch = True
    if candidate_features.dim() == 2:
        candidate_features = candidate_features.unsqueeze(0)
    user = torch.nn.functional.normalize(user_context, dim=-1)
    article = torch.nn.functional.normalize(candidate_features, dim=-1)
    user_expand = user.unsqueeze(1).expand(article.shape[0], article.shape[1], user.shape[-1])
    feat = torch.cat([user_expand, article, user_expand * article], dim=-1)
    bias = torch.ones((*feat.shape[:-1], 1), device=feat.device, dtype=feat.dtype)
    out = torch.cat([feat, bias], dim=-1)
    return out.squeeze(0) if squeeze_batch else out


def _warm_start_linear_ts(policy: DiagLinearTS, bundle: MINDRoundBundle, max_rounds: int, device: torch.device) -> None:
    warm_count = min(int(max_rounds), bundle.num_rounds)
    start = bundle.num_rounds - warm_count
    for idx in range(start, bundle.num_rounds):
        item = bundle.round_dict(idx)
        user_context = item["user_context"].to(device)
        candidate_features = item["candidate_features"].to(device)
        logged_action = int(item["logged_action"].item())
        reward = float(item["logged_reward"].item())
        phi = _policy_feature(user_context, candidate_features)
        policy.observe(phi[logged_action], reward)


def _rollout_random(
    rounds: list[dict[str, torch.Tensor]],
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    rewards: list[float] = []
    regrets: list[float] = []
    actions: list[int] = []
    for item in rounds:
        mask = item["candidate_mask"].to(device)
        labels = item["labels"].to(device)
        valid = torch.nonzero(mask, as_tuple=False).flatten()
        action = int(valid[torch.randint(valid.numel(), (1,), generator=gen, device=device)].item())
        reward = float(labels[action].item())
        optimal = float(labels[mask].max().item()) if bool(mask.any().item()) else 0.0
        actions.append(action)
        rewards.append(reward)
        regrets.append(optimal - reward)
    return {"actions": actions, "rewards": rewards, "regrets": regrets}


def _rollout_linear_ts(
    rounds: list[dict[str, torch.Tensor]],
    train_bundle: MINDRoundBundle,
    warm_start_rounds: int,
    device: torch.device,
    mode: str,
    cfg: LinearTSConfig,
    seed: int,
    prior_mean: torch.Tensor | None = None,
) -> dict[str, Any]:
    torch.manual_seed(int(seed))
    dim = int(rounds[0]["user_context"].numel() * 3 + 1)
    policy = DiagLinearTS(dim=dim, device=device, cfg=cfg, mode=mode, prior_mean=prior_mean)
    _warm_start_linear_ts(policy, train_bundle, max_rounds=warm_start_rounds, device=device)

    rewards: list[float] = []
    regrets: list[float] = []
    actions: list[int] = []
    for item in rounds:
        user_context = item["user_context"].to(device)
        candidate_features = item["candidate_features"].to(device)
        mask = item["candidate_mask"].to(device)
        labels = item["labels"].to(device)
        phi = _policy_feature(user_context, candidate_features)
        action = policy.choose(phi, mask)
        reward = float(labels[action].item())
        optimal = float(labels[mask].max().item()) if bool(mask.any().item()) else 0.0
        policy.observe(phi[action], reward)
        actions.append(action)
        rewards.append(reward)
        regrets.append(optimal - reward)
    return {"actions": actions, "rewards": rewards, "regrets": regrets}


@torch.no_grad()
def _evaluate_linear_context_loss(policy: DiagLinearTS, bundle: MINDRoundBundle, device: torch.device) -> dict[str, float]:
    w = policy.mean.detach()
    logged_losses: list[torch.Tensor] = []
    all_losses: list[torch.Tensor] = []
    set_losses: list[torch.Tensor] = []
    logged_mse: list[torch.Tensor] = []
    all_mse: list[torch.Tensor] = []
    for idx in range(bundle.num_rounds):
        item = bundle.round_dict(idx)
        user_context = item["user_context"].to(device)
        candidate_features = item["candidate_features"].to(device)
        mask = item["candidate_mask"].to(device)
        labels = item["labels"].to(device)
        logged_action = item["logged_action"].to(device).long()
        logged_reward = item["logged_reward"].to(device).float()
        phi = _policy_feature(user_context, candidate_features)
        logits = phi @ w
        logged_logit = logits[logged_action]
        logged_losses.append(torch.nn.functional.binary_cross_entropy_with_logits(logged_logit, logged_reward, reduction="none"))
        logged_mse.append((logged_logit - logged_reward).pow(2))

        all_loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        all_losses.append((all_loss * mask.to(all_loss.dtype)).sum() / mask.to(all_loss.dtype).sum().clamp_min(1.0))
        all_sq = (logits - labels).pow(2)
        all_mse.append((all_sq * mask.to(all_sq.dtype)).sum() / mask.to(all_sq.dtype).sum().clamp_min(1.0))

        positive = labels * mask.to(labels.dtype)
        positive_count = positive.sum()
        if float(positive_count.item()) > 0:
            target = positive / positive_count.clamp_min(1.0)
            log_probs = torch.nn.functional.log_softmax(logits.masked_fill(~mask, -1e9), dim=-1)
            set_losses.append(-(target * log_probs).sum())

    return {
        "chosen_action_nll": float(torch.stack(logged_losses).mean().item()) if logged_losses else 0.0,
        "all_candidate_nll": float(torch.stack(all_losses).mean().item()) if all_losses else 0.0,
        "candidate_set_nll": float(torch.stack(set_losses).mean().item()) if set_losses else 0.0,
        "chosen_action_mse": float(torch.stack(logged_mse).mean().item()) if logged_mse else 0.0,
        "all_candidate_mse": float(torch.stack(all_mse).mean().item()) if all_mse else 0.0,
    }


class LinearLogisticReward(torch.nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(int(dim), 1, bias=False)

    def forward(self, phi: torch.Tensor) -> torch.Tensor:
        return self.linear(phi).squeeze(-1)


def _iter_round_batches(bundle: MINDRoundBundle, batch_size: int, shuffle: bool, device: torch.device, seed: int) -> list[dict[str, torch.Tensor]]:
    indices = torch.arange(bundle.num_rounds)
    if shuffle:
        gen = torch.Generator()
        gen.manual_seed(int(seed))
        indices = indices[torch.randperm(indices.numel(), generator=gen)]
    batches: list[dict[str, torch.Tensor]] = []
    for start in range(0, int(indices.numel()), int(batch_size)):
        idx = indices[start : start + int(batch_size)].tolist()
        items = [bundle.round_dict(int(i)) for i in idx]
        batches.append({key: torch.stack([item[key] for item in items], dim=0).to(device) for key in items[0]})
    return batches


def _linear_logistic_metrics(model: LinearLogisticReward, bundle: MINDRoundBundle, device: torch.device, batch_size: int) -> dict[str, float]:
    model.eval()
    chosen_losses: list[torch.Tensor] = []
    all_losses: list[torch.Tensor] = []
    set_losses: list[torch.Tensor] = []
    with torch.no_grad():
        for batch in _iter_round_batches(bundle, batch_size=batch_size, shuffle=False, device=device, seed=0):
            phi = _policy_feature(batch["user_context"], batch["candidate_features"])
            logits = model(phi)
            labels = batch["labels"]
            mask = batch["candidate_mask"]
            logged_action = batch["logged_action"].long()
            logged_reward = batch["logged_reward"].float()

            chosen_logits = logits.gather(-1, logged_action.unsqueeze(-1)).squeeze(-1)
            chosen_losses.append(torch.nn.functional.binary_cross_entropy_with_logits(chosen_logits, logged_reward, reduction="mean"))

            all_loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction="none")
            all_losses.append((all_loss * mask.to(all_loss.dtype)).sum() / mask.to(all_loss.dtype).sum().clamp_min(1.0))

            positive = labels * mask.to(labels.dtype)
            positive_count = positive.sum(dim=-1)
            valid = positive_count > 0
            if bool(valid.any().item()):
                target = positive / positive_count.clamp_min(1.0).unsqueeze(-1)
                log_probs = torch.nn.functional.log_softmax(logits.masked_fill(~mask, -1e9), dim=-1)
                set_loss = -(target * log_probs).sum(dim=-1)
                set_losses.append((set_loss * valid.to(set_loss.dtype)).sum() / valid.to(set_loss.dtype).sum().clamp_min(1.0))

    return {
        "chosen_action_nll": float(torch.stack(chosen_losses).mean().item()) if chosen_losses else 0.0,
        "all_candidate_nll": float(torch.stack(all_losses).mean().item()) if all_losses else 0.0,
        "candidate_set_nll": float(torch.stack(set_losses).mean().item()) if set_losses else 0.0,
    }


def _train_linear_logistic_baseline(
    train_bundle: MINDRoundBundle,
    validation_bundle: MINDRoundBundle,
    eval_bundle: MINDRoundBundle,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
) -> dict[str, Any]:
    dim = int(train_bundle.round_dict(0)["user_context"].numel() * 3 + 1)
    model = LinearLogisticReward(dim=dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    log: list[dict[str, float]] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_val = float("inf")
    best_epoch = -1
    for epoch in range(int(epochs)):
        model.train()
        losses: list[torch.Tensor] = []
        for batch in _iter_round_batches(train_bundle, batch_size=batch_size, shuffle=True, device=device, seed=int(seed) + epoch):
            phi = _policy_feature(batch["user_context"], batch["candidate_features"])
            logits = model(phi)
            labels = batch["labels"]
            mask = batch["candidate_mask"]
            loss_raw = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction="none")
            loss = (loss_raw * mask.to(loss_raw.dtype)).sum() / mask.to(loss_raw.dtype).sum().clamp_min(1.0)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())

        train_metrics = _linear_logistic_metrics(model, train_bundle, device=device, batch_size=batch_size)
        validation_metrics = _linear_logistic_metrics(model, validation_bundle, device=device, batch_size=batch_size)
        row = {
            "epoch": int(epoch),
            "train_loss": float(torch.stack(losses).mean().item()) if losses else 0.0,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"validation_{key}": value for key, value in validation_metrics.items()},
        }
        log.append(row)
        val = float(validation_metrics["all_candidate_nll"])
        if val < best_val:
            best_val = val
            best_epoch = int(epoch)
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    prior_mean = model.linear.weight.detach().flatten().cpu()
    return {
        "best_epoch": best_epoch,
        "best_validation_all_candidate_nll": best_val,
        "train": _linear_logistic_metrics(model, train_bundle, device=device, batch_size=batch_size),
        "validation": _linear_logistic_metrics(model, validation_bundle, device=device, batch_size=batch_size),
        "eval": _linear_logistic_metrics(model, eval_bundle, device=device, batch_size=batch_size),
        "log": log,
        "linear_ts_prior_mean": prior_mean.tolist(),
        "linear_ts_prior_mean_dim": int(prior_mean.numel()),
        "linear_ts_prior_mean_l2": float(torch.linalg.vector_norm(prior_mean).item()),
    }


def _rollout_gen_ts(
    model: MINDGPPVAEBandit,
    rounds: list[dict[str, torch.Tensor]],
    train_bundle: MINDRoundBundle,
    warm_start_rounds: int,
    seed: int,
) -> dict[str, Any]:
    torch.manual_seed(int(seed))
    model.eval()
    warm_count = min(int(warm_start_rounds), train_bundle.num_rounds)
    state = model.init_ts_state(horizon=warm_count + len(rounds), device=model.device)

    if warm_count > 0:
        start = train_bundle.num_rounds - warm_count
        for idx in range(start, train_bundle.num_rounds):
            item = train_bundle.round_dict(idx)
            state = model.update_with_observation(
                state=state,
                user_context=item["user_context"].to(model.device),
                candidate_features=item["candidate_features"].to(model.device),
                action=item["logged_action"].to(model.device),
                reward=item["logged_reward"].to(model.device),
                timestamp=item["timestamp"].to(model.device),
            )

    actions: list[int] = []
    rewards: list[float] = []
    optimal_rewards: list[float] = []
    regrets: list[float] = []
    for item in rounds:
        user_context = item["user_context"].to(model.device)
        candidate_features = item["candidate_features"].to(model.device)
        candidate_mask = item["candidate_mask"].to(model.device)
        labels = item["labels"].to(model.device)
        step = model.thompson_step(
            state,
            user_context,
            candidate_features,
            candidate_mask,
            timestamp=item["timestamp"].to(model.device),
            sample=True,
        )
        action = step["action"]
        reward = labels[action]
        optimal = labels[candidate_mask].max() if candidate_mask.any() else torch.zeros((), device=model.device)
        state = model.update_with_observation(
            state,
            user_context,
            candidate_features,
            action,
            reward,
            timestamp=item["timestamp"].to(model.device),
        )
        actions.append(int(action.item()))
        rewards.append(float(reward.item()))
        optimal_rewards.append(float(optimal.item()))
        regrets.append(float((optimal - reward).item()))

    return {
        "actions": actions,
        "rewards": rewards,
        "optimal_rewards": optimal_rewards,
        "regrets": regrets,
        "cumulative_reward": float(np.asarray(rewards, dtype=np.float32).sum()),
        "cumulative_regret": float(np.asarray(regrets, dtype=np.float32).sum()),
        "avg_reward": float(np.asarray(rewards, dtype=np.float32).mean()) if rewards else 0.0,
    }


def _aggregate_rollouts(rollouts: list[dict[str, Any]]) -> dict[str, Any]:
    rewards = np.asarray([r["rewards"] for r in rollouts], dtype=np.float32)
    regrets = np.asarray([r["regrets"] for r in rollouts], dtype=np.float32)
    return {
        "n_reps": int(len(rollouts)),
        "mean_rewards": rewards.mean(axis=0).tolist(),
        "mean_regrets": regrets.mean(axis=0).tolist(),
        "cumulative_reward_mean": float(rewards.sum(axis=1).mean()),
        "cumulative_reward_std": float(rewards.sum(axis=1).std()),
        "cumulative_regret_mean": float(regrets.sum(axis=1).mean()),
        "cumulative_regret_std": float(regrets.sum(axis=1).std()),
        "avg_reward_mean": float(rewards.mean()),
    }


def _linear_ts_config_dict(cfg: LinearTSConfig) -> dict[str, float | int]:
    return {
        "prior_precision": float(cfg.prior_precision),
        "reward_noise": float(cfg.reward_noise),
        "sample_scale": float(cfg.sample_scale),
        "discount": float(cfg.discount),
        "window": int(cfg.window),
    }


def _linear_ts_config_from_dict(payload: dict[str, Any]) -> LinearTSConfig:
    return LinearTSConfig(
        prior_precision=float(payload["prior_precision"]),
        reward_noise=float(payload["reward_noise"]),
        sample_scale=float(payload["sample_scale"]),
        discount=float(payload["discount"]),
        window=int(payload["window"]),
    )


def _candidate_linear_ts_configs(
    mode: str,
    prior_grid: list[float],
    noise_grid: list[float],
    sample_scale_grid: list[float],
    window_grid: list[int],
    discount_grid: list[float],
    base_window: int,
    base_discount: float,
) -> list[LinearTSConfig]:
    windows = window_grid if mode == "sw" else [int(base_window)]
    discounts = discount_grid if mode == "ds" else [float(base_discount)]
    configs: list[LinearTSConfig] = []
    for prior in prior_grid:
        for noise in noise_grid:
            for sample_scale in sample_scale_grid:
                for window in windows:
                    for discount in discounts:
                        configs.append(
                            LinearTSConfig(
                                prior_precision=float(prior),
                                reward_noise=float(noise),
                                sample_scale=float(sample_scale),
                                window=int(window),
                                discount=float(discount),
                            )
                        )
    return configs


def _baseline_tie_score(mode: str, cfg: LinearTSConfig) -> tuple[float, float, float]:
    # If validation rewards tie, prefer the less-forgetting baseline. This avoids
    # selecting an aggressive SW/DS setting unless validation data supports it.
    if mode == "sw":
        nonstationary_score = float(cfg.window)
    elif mode == "ds":
        nonstationary_score = float(cfg.discount)
    else:
        nonstationary_score = 0.0
    return (nonstationary_score, -abs(float(cfg.sample_scale) - 0.75), -float(cfg.prior_precision))


def _tune_linear_ts_baseline(
    mode: str,
    validation_rounds: list[dict[str, torch.Tensor]],
    train_bundle: MINDRoundBundle,
    warm_start_rounds: int,
    device: torch.device,
    prior_mean: torch.Tensor | None,
    prior_grid: list[float],
    noise_grid: list[float],
    sample_scale_grid: list[float],
    window_grid: list[int],
    discount_grid: list[float],
    base_window: int,
    base_discount: float,
    reps: int,
    seed: int,
) -> dict[str, Any]:
    configs = _candidate_linear_ts_configs(
        mode=mode,
        prior_grid=prior_grid,
        noise_grid=noise_grid,
        sample_scale_grid=sample_scale_grid,
        window_grid=window_grid,
        discount_grid=discount_grid,
        base_window=base_window,
        base_discount=base_discount,
    )
    rows: list[dict[str, Any]] = []
    best_row: dict[str, Any] | None = None
    for cfg_idx, cfg in enumerate(configs):
        rollouts = [
            _rollout_linear_ts(
                validation_rounds,
                train_bundle=train_bundle,
                warm_start_rounds=warm_start_rounds,
                device=device,
                mode=mode,
                cfg=cfg,
                seed=int(seed) + rep,
                prior_mean=prior_mean,
            )
            for rep in range(int(reps))
        ]
        metrics = _aggregate_rollouts(rollouts)
        row = {
            "mode": mode,
            "config": _linear_ts_config_dict(cfg),
            "validation_cumulative_reward_mean": float(metrics["cumulative_reward_mean"]),
            "validation_cumulative_reward_std": float(metrics["cumulative_reward_std"]),
            "validation_ctr_mean": float(metrics["avg_reward_mean"]),
            "tie_score": list(_baseline_tie_score(mode, cfg)),
            "n_reps": int(reps),
        }
        rows.append(row)
        if best_row is None:
            best_row = row
            continue
        if (
            row["validation_cumulative_reward_mean"],
            row["validation_ctr_mean"],
            tuple(row["tie_score"]),
        ) > (
            best_row["validation_cumulative_reward_mean"],
            best_row["validation_ctr_mean"],
            tuple(best_row["tie_score"]),
        ):
            best_row = row
    assert best_row is not None
    return {"best": best_row, "grid": rows}


def _evaluate_loss(
    model: MINDGPPVAEBandit,
    loader: DataLoader,
    device: torch.device,
    kl_weight: float,
    chosen_action_nll_weight: float,
    all_candidate_nll_weight: float,
    candidate_set_nll_weight: float,
    prior_entropy_weight: float,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] | None = None
    count = 0
    with torch.no_grad():
        for batch in loader:
            batch = _to_device(batch, device)
            out = model(
                batch,
                chosen_action_nll_weight=chosen_action_nll_weight,
                kl_weight=kl_weight,
                all_candidate_nll_weight=all_candidate_nll_weight,
                candidate_set_nll_weight=candidate_set_nll_weight,
                prior_entropy_weight=prior_entropy_weight,
            )
            batch_size = int(batch["user_context"].shape[0])
            count += batch_size
            if totals is None:
                totals = {key: 0.0 for key in out}
            for key, value in out.items():
                totals[key] += float(value.item()) * batch_size
    return {key: value / max(count, 1) for key, value in (totals or {}).items()}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Fast CUDA-only MIND GPPVAE gen-TS sanity experiment.")
    ap.add_argument("--mind-version", choices=["demo", "small", "large"], default="demo")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--max-train-rounds", type=int, default=512)
    ap.add_argument("--validation-rounds", type=int, default=0)
    ap.add_argument("--max-dev-rounds", type=int, default=160, help="MINDdemo dev rounds used only for TS evaluation.")
    ap.add_argument("--ts-rounds", type=int, default=128)
    ap.add_argument("--max-candidates", type=int, default=10, help="Maximum candidates per impression. Use 0 for the raw MIND candidate set.")
    ap.add_argument("--sample-users", type=int, default=0, help="Uniformly sample this many users before timestamp sorting. Use 0 for all users.")
    ap.add_argument("--stream-public-week", action="store_true", help="Merge MIND train and dev behaviors, sort by timestamp, then split by time prefix/suffix.")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=16)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--kl-weight", type=float, default=1.0)
    ap.add_argument("--prior-entropy-weight", type=float, default=0.0)
    ap.add_argument("--chosen-action-nll-weight", type=float, default=0.0)
    ap.add_argument("--all-candidate-nll-weight", type=float, default=1.0)
    ap.add_argument("--candidate-set-nll-weight", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--latent-dim", type=int, default=8)
    ap.add_argument("--topic-latent-dim", type=int, default=0)
    ap.add_argument("--context-dim", type=int, default=64)
    ap.add_argument("--site-hidden-dim", type=int, default=64)
    ap.add_argument("--reward-hidden-dim", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--kernel-type", choices=["rbf", "matern32", "spectral"], default="matern32")
    ap.add_argument("--num-kernels", type=int, default=3)
    ap.add_argument("--init-length-scales", type=str, default="1.0,24.0,168.0")
    ap.add_argument("--use-actual-time", dest="use_actual_time", action="store_true", default=True)
    ap.add_argument("--no-actual-time", dest="use_actual_time", action="store_false")
    ap.add_argument("--use-category-gate", action="store_true")
    ap.add_argument("--category-feature-start", type=int, default=300)
    ap.add_argument("--num-categories", type=int, default=18)
    ap.add_argument("--init-length-scale", type=float, default=4.0)
    ap.add_argument("--init-sigma-f", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--eval-reps", type=int, default=3)
    ap.add_argument("--warm-start-rounds", type=int, default=512)
    ap.add_argument("--sw-window", type=int, default=64)
    ap.add_argument("--ds-discount", type=float, default=0.97)
    ap.add_argument("--tune-linear-ts-baselines", action="store_true")
    ap.add_argument("--baseline-tune-rounds", type=int, default=0, help="Validation rounds used for linear TS hyperparameter tuning. Use 0 for ts-rounds.")
    ap.add_argument("--baseline-tune-reps", type=int, default=1)
    ap.add_argument("--linear-prior-grid", type=str, default="1.0")
    ap.add_argument("--linear-reward-noise-grid", type=str, default="0.5")
    ap.add_argument("--linear-sample-scale-grid", type=str, default="0.5,0.75,1.0")
    ap.add_argument("--sw-window-grid", type=str, default="16,32,64,128,256")
    ap.add_argument("--ds-discount-grid", type=str, default="0.9,0.95,0.97,0.99")
    ap.add_argument("--early-stop-patience", type=int, default=5)
    ap.add_argument("--early-stop-min-delta", type=float, default=1e-4)
    ap.add_argument("--linear-logistic-epochs", type=int, default=20)
    ap.add_argument("--linear-logistic-lr", type=float, default=1e-2)
    ap.add_argument("--linear-logistic-weight-decay", type=float, default=1e-4)
    ap.add_argument("--load-model-path", type=str, default="")
    ap.add_argument("--skip-training", action="store_true")
    ap.add_argument("--skip-linear-logistic-baseline", action="store_true")
    ap.add_argument("--no-update-latest", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    device = _require_cuda()
    _set_seed(args.seed)
    torch.set_float32_matmul_precision("high")

    run_name = datetime.now().strftime("%y%m%d_%H%M%S_%f") + "_MIND_GPPVAE_QUICK_COMPARE"
    save_dir = PROJECT_ROOT / "generative_ts" / "artifacts" / "saves" / "MIND_GPPVAE_BANDIT" / run_name
    live_dir = PROJECT_ROOT / "generative_ts" / "artifacts" / "saves" / "MIND_GPPVAE_BANDIT" / "_quick_compare_latest"
    save_dir.mkdir(parents=True, exist_ok=True)

    validation_rounds = int(args.validation_rounds)
    if bool(args.stream_public_week) and validation_rounds <= 0:
        validation_rounds = int(args.max_dev_rounds)
    train_source_rounds = int(args.max_train_rounds) + max(validation_rounds, 0)
    mind_tag = {
        "demo": "MINDdemo",
        "small": "MINDsmall",
        "large": "MINDlarge",
    }[str(args.mind_version)]
    cache_dir = PROJECT_ROOT / "repos/datasets/MIND" / ("cache_demo" if args.mind_version == "demo" else f"cache_{args.mind_version}")
    split_prefix = f"mind_{args.mind_version}"

    candidate_cap = None if int(args.max_candidates) <= 0 else int(args.max_candidates)
    sample_users = None if int(args.sample_users) <= 0 else int(args.sample_users)
    if bool(args.stream_public_week):
        stream_rounds = int(args.max_train_rounds) + validation_rounds + int(args.max_dev_rounds)
        stream_bundle = build_mind_bandit_bundle(
            mind_zip_path=[
                PROJECT_ROOT / "repos/datasets/MIND" / f"{mind_tag}_train.zip",
                PROJECT_ROOT / "repos/datasets/MIND" / f"{mind_tag}_dev.zip",
            ],
            utils_zip_path=PROJECT_ROOT / "repos/datasets/MIND" / f"{mind_tag}_utils.zip",
            cache_dir=cache_dir,
            split_name=f"{split_prefix}_public_week_stream_quick_compare",
            max_candidates=candidate_cap,
            max_history=20,
            max_rounds=stream_rounds,
            seed=int(args.seed),
            sample_user_count=sample_users,
            sample_user_seed=int(args.seed),
        )
        train_bundle = _slice_bundle(stream_bundle, 0, int(args.max_train_rounds), f"{split_prefix}_public_week_stream_train")
        validation_bundle = _slice_bundle(
            stream_bundle,
            int(args.max_train_rounds),
            int(args.max_train_rounds) + validation_rounds,
            f"{split_prefix}_public_week_stream_validation",
        )
        eval_bundle = _slice_bundle(
            stream_bundle,
            int(args.max_train_rounds) + validation_rounds,
            int(args.max_train_rounds) + validation_rounds + int(args.max_dev_rounds),
            f"{split_prefix}_public_week_stream_eval",
        )
    else:
        train_source_bundle = build_mind_bandit_bundle(
            mind_zip_path=PROJECT_ROOT / "repos/datasets/MIND" / f"{mind_tag}_train.zip",
            utils_zip_path=PROJECT_ROOT / "repos/datasets/MIND" / f"{mind_tag}_utils.zip",
            cache_dir=cache_dir,
            split_name=f"{split_prefix}_train_quick_compare",
            max_candidates=candidate_cap,
            max_history=20,
            max_rounds=train_source_rounds,
            seed=int(args.seed),
            sample_user_count=sample_users,
            sample_user_seed=int(args.seed),
        )
        if validation_rounds > 0:
            train_bundle = _slice_bundle(train_source_bundle, 0, int(args.max_train_rounds), f"{split_prefix}_train_quick_compare_train")
            validation_bundle = _slice_bundle(
                train_source_bundle,
                int(args.max_train_rounds),
                int(args.max_train_rounds) + validation_rounds,
                f"{split_prefix}_train_quick_compare_validation",
            )
        else:
            train_bundle = train_source_bundle
            validation_bundle = build_mind_bandit_bundle(
                mind_zip_path=PROJECT_ROOT / "repos/datasets/MIND" / f"{mind_tag}_dev.zip",
                utils_zip_path=PROJECT_ROOT / "repos/datasets/MIND" / f"{mind_tag}_utils.zip",
                cache_dir=cache_dir,
                split_name=f"{split_prefix}_dev_quick_compare_validation",
                max_candidates=candidate_cap,
                max_history=20,
                max_rounds=int(args.max_dev_rounds),
                seed=int(args.seed) + 1,
                sample_user_count=sample_users,
                sample_user_seed=int(args.seed),
            )
        eval_bundle = build_mind_bandit_bundle(
            mind_zip_path=PROJECT_ROOT / "repos/datasets/MIND" / f"{mind_tag}_dev.zip",
            utils_zip_path=PROJECT_ROOT / "repos/datasets/MIND" / f"{mind_tag}_utils.zip",
            cache_dir=cache_dir,
            split_name=f"{split_prefix}_dev_quick_compare_eval",
            max_candidates=candidate_cap,
            max_history=20,
            max_rounds=int(args.max_dev_rounds),
            seed=int(args.seed) + 1,
            sample_user_count=sample_users,
            sample_user_seed=int(args.seed),
        )

    train_ds = MINDWindowDataset(train_bundle, seq_len=int(args.seq_len), stride=int(args.stride))
    dev_ds = MINDWindowDataset(validation_bundle, seq_len=int(args.seq_len), stride=int(args.seq_len))
    train_loader = DataLoader(train_ds, batch_size=int(args.batch_size), shuffle=True, num_workers=0, pin_memory=False)
    dev_loader = DataLoader(dev_ds, batch_size=int(args.batch_size), shuffle=False, num_workers=0, pin_memory=False)
    init_length_scales = str(args.init_length_scales)

    model = MINDGPPVAEBandit(
        feature_dim=int(train_bundle.feature_dim),
        latent_dim=int(args.latent_dim),
        topic_latent_dim=int(args.topic_latent_dim),
        context_dim=int(args.context_dim),
        site_hidden_dim=int(args.site_hidden_dim),
        reward_hidden_dim=int(args.reward_hidden_dim),
        y_embed_dim=4,
        dropout=float(args.dropout),
        init_length_scale=float(args.init_length_scale),
        init_sigma_f=float(args.init_sigma_f),
        num_kernels=int(args.num_kernels),
        init_length_scales=init_length_scales,
        kernel_type=str(args.kernel_type),
        use_actual_time=bool(args.use_actual_time),
        use_category_gate=bool(args.use_category_gate),
        category_feature_start=int(args.category_feature_start),
        num_categories=int(args.num_categories),
        site_min_std=0.05,
        posterior_jitter=1e-5,
        prior_jitter=1e-4,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))

    run_meta = {
        "run_name": run_name,
        "device": str(device),
        "cuda": {
            "torch_version": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "device_name": torch.cuda.get_device_name(0),
        },
        "args": vars(args),
        "train_summary": bundle_summary(train_bundle),
        "validation_summary": bundle_summary(validation_bundle),
        "eval_summary": bundle_summary(eval_bundle),
    }
    _save_json(save_dir / "run_meta.json", run_meta)

    print(f"[RUN] {run_name}", flush=True)
    print(f"[CUDA] {torch.cuda.get_device_name(0)} | torch={torch.__version__} cuda={torch.version.cuda}", flush=True)
    print(f"[TRAIN] rounds={train_bundle.num_rounds} windows={len(train_ds)}", flush=True)
    print(f"[VALIDATION] rounds={validation_bundle.num_rounds} windows={len(dev_ds)}", flush=True)
    print(f"[EVAL] rounds={eval_bundle.num_rounds} ts_rounds={args.ts_rounds}", flush=True)
    print(f"[GP INIT LENGTH SCALES HOURS] {init_length_scales}", flush=True)

    train_log: list[dict[str, float]] = []
    best_dev_loss = float("inf")
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    bad_epochs = 0
    if str(args.load_model_path):
        checkpoint_path = Path(str(args.load_model_path)).expanduser()
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(state_dict)
        best_state = copy.deepcopy(model.state_dict())
        best_epoch = int(checkpoint.get("best_epoch", -1)) if isinstance(checkpoint, dict) else -1
        best_dev_loss = float(checkpoint.get("best_dev_loss", float("nan"))) if isinstance(checkpoint, dict) else float("nan")
        train_log = list(checkpoint.get("train_log", [])) if isinstance(checkpoint, dict) else []
        run_meta["loaded_model_path"] = str(checkpoint_path)
        run_meta["best_epoch"] = best_epoch
        run_meta["best_dev_loss"] = best_dev_loss
        _save_json(save_dir / "run_meta.json", run_meta)
        if train_log:
            _save_json(save_dir / "train_log.json", {"epochs": train_log})
            _plot_loss(train_log, save_dir / "loss_curve.png")
        print(f"[LOAD MODEL] {checkpoint_path}", flush=True)

    if not bool(args.skip_training):
        for epoch in range(int(args.epochs)):
            model.train()
            totals: dict[str, float] | None = None
            count = 0
            for batch in train_loader:
                batch = _to_device(batch, device)
                out = model(
                    batch,
                    chosen_action_nll_weight=float(args.chosen_action_nll_weight),
                    kl_weight=float(args.kl_weight),
                    all_candidate_nll_weight=float(args.all_candidate_nll_weight),
                    candidate_set_nll_weight=float(args.candidate_set_nll_weight),
                    prior_entropy_weight=float(args.prior_entropy_weight),
                )
                optimizer.zero_grad(set_to_none=True)
                out["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                batch_size = int(batch["user_context"].shape[0])
                count += batch_size
                if totals is None:
                    totals = {key: 0.0 for key in out}
                for key, value in out.items():
                    totals[key] += float(value.item()) * batch_size

            train_metrics = {key: value / max(count, 1) for key, value in (totals or {}).items()}
            dev_metrics = _evaluate_loss(
                model,
                dev_loader,
                device=device,
                kl_weight=float(args.kl_weight),
                chosen_action_nll_weight=float(args.chosen_action_nll_weight),
                all_candidate_nll_weight=float(args.all_candidate_nll_weight),
                candidate_set_nll_weight=float(args.candidate_set_nll_weight),
                prior_entropy_weight=float(args.prior_entropy_weight),
            )
            row = {
                "epoch": epoch,
                **{f"train_{key}": float(value) for key, value in train_metrics.items()},
                **{f"dev_{key}": float(value) for key, value in dev_metrics.items()},
            }
            train_log.append(row)
            _save_json(save_dir / "train_log.json", {"epochs": train_log})
            _plot_loss(train_log, save_dir / "loss_curve.png")
            print(
                f"[EPOCH {epoch}] "
                f"train_loss={row['train_loss']:.4f} validation_loss={row['dev_loss']:.4f} "
                f"train_uniform_sampled_action_nll={row['train_uniform_sampled_action_nll']:.4f} "
                f"validation_uniform_sampled_action_nll={row['dev_uniform_sampled_action_nll']:.4f} "
                f"train_all_candidate_nll={row['train_all_candidate_nll']:.4f} "
                f"validation_all_candidate_nll={row['dev_all_candidate_nll']:.4f} "
                f"train_candidate_set_nll={row['train_candidate_set_nll']:.4f} "
                f"validation_candidate_set_nll={row['dev_candidate_set_nll']:.4f} "
                f"train_prior_entropy={row['train_prior_entropy']:.4f} "
                f"validation_prior_entropy={row['dev_prior_entropy']:.4f}",
                flush=True,
            )

            dev_loss = float(row["dev_loss"])
            if dev_loss < best_dev_loss - float(args.early_stop_min_delta):
                best_dev_loss = dev_loss
                best_epoch = int(epoch)
                best_state = copy.deepcopy(model.state_dict())
                torch.save(
                    {
                        "model_state_dict": best_state,
                        "best_epoch": best_epoch,
                        "best_dev_loss": best_dev_loss,
                        "run_meta": run_meta,
                        "train_log": train_log,
                    },
                    save_dir / "best_model.pt",
                )
                bad_epochs = 0
            else:
                bad_epochs += 1
                if int(args.early_stop_patience) > 0 and bad_epochs >= int(args.early_stop_patience):
                    print(
                        f"[EARLY STOP] best_epoch={best_epoch} best_dev_loss={best_dev_loss:.4f}",
                        flush=True,
                    )
                    break
    else:
        print("[SKIP TRAINING]", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
        run_meta["best_epoch"] = best_epoch
        run_meta["best_dev_loss"] = best_dev_loss
        _save_json(save_dir / "run_meta.json", run_meta)

    rounds = _rounds_from_bundle(eval_bundle, limit=int(args.ts_rounds))
    default_baseline_cfg = LinearTSConfig(window=int(args.sw_window), discount=float(args.ds_discount))
    if bool(args.skip_linear_logistic_baseline):
        linear_logistic_metrics = {"skipped": True}
        print("[SKIP LINEAR LOGISTIC LOSS BASELINE]", flush=True)
    else:
        linear_logistic_metrics = _train_linear_logistic_baseline(
            train_bundle=train_bundle,
            validation_bundle=validation_bundle,
            eval_bundle=eval_bundle,
            device=device,
            epochs=int(args.linear_logistic_epochs),
            batch_size=max(int(args.batch_size), 32),
            lr=float(args.linear_logistic_lr),
            weight_decay=float(args.linear_logistic_weight_decay),
            seed=int(args.seed),
        )
    _save_json(save_dir / "linear_logistic_metrics.json", linear_logistic_metrics)
    linear_ts_prior_mean: torch.Tensor | None = None
    if not linear_logistic_metrics.get("skipped"):
        linear_ts_prior_mean = torch.tensor(linear_logistic_metrics["linear_ts_prior_mean"], device=device, dtype=torch.float32)

    selected_linear_ts_cfgs = {
        "vanilla-TS": default_baseline_cfg,
        "SW-TS": default_baseline_cfg,
        "DS-TS": default_baseline_cfg,
    }
    baseline_tuning: dict[str, Any] = {
        "enabled": bool(args.tune_linear_ts_baselines),
        "selection_metric": "validation_cumulative_reward_mean",
        "linear_ts_prior_mean": "offline_linear_logistic" if linear_ts_prior_mean is not None else "zero",
    }
    if bool(args.tune_linear_ts_baselines):
        tune_round_limit = int(args.baseline_tune_rounds) if int(args.baseline_tune_rounds) > 0 else int(args.ts_rounds)
        validation_policy_rounds = _rounds_from_bundle(validation_bundle, limit=tune_round_limit)
        if not validation_policy_rounds:
            raise RuntimeError("linear TS baseline tuning requires a non-empty validation block")
        prior_grid = _parse_float_grid(args.linear_prior_grid)
        noise_grid = _parse_float_grid(args.linear_reward_noise_grid)
        sample_scale_grid = _parse_float_grid(args.linear_sample_scale_grid)
        window_grid = _parse_int_grid(args.sw_window_grid)
        discount_grid = _parse_float_grid(args.ds_discount_grid)
        vanilla_equivalent_window = int(args.warm_start_rounds) + max(len(validation_policy_rounds), len(rounds))
        window_grid = sorted(set(window_grid + [vanilla_equivalent_window]))
        discount_grid = sorted(set(discount_grid + [1.0]))
        baseline_tuning.update(
            {
                "validation_rounds": len(validation_policy_rounds),
                "tune_reps": int(args.baseline_tune_reps),
                "vanilla_equivalent_candidates": {
                    "sw_window": int(vanilla_equivalent_window),
                    "ds_discount": 1.0,
                },
                "grids": {
                    "prior_precision": prior_grid,
                    "reward_noise": noise_grid,
                    "sample_scale": sample_scale_grid,
                    "sw_window": window_grid,
                    "ds_discount": discount_grid,
                },
            }
        )
        for policy_name, mode in [("vanilla-TS", "vanilla"), ("SW-TS", "sw"), ("DS-TS", "ds")]:
            result = _tune_linear_ts_baseline(
                mode=mode,
                validation_rounds=validation_policy_rounds,
                train_bundle=train_bundle,
                warm_start_rounds=int(args.warm_start_rounds),
                device=device,
                prior_mean=linear_ts_prior_mean,
                prior_grid=prior_grid,
                noise_grid=noise_grid,
                sample_scale_grid=sample_scale_grid,
                window_grid=window_grid,
                discount_grid=discount_grid,
                base_window=int(args.sw_window),
                base_discount=float(args.ds_discount),
                reps=int(args.baseline_tune_reps),
                seed=int(args.seed) + 2000,
            )
            baseline_tuning[policy_name] = result
            selected_linear_ts_cfgs[policy_name] = _linear_ts_config_from_dict(result["best"]["config"])
            best = result["best"]
            print(
                f"[BASELINE TUNE] {policy_name} "
                f"validation_reward={best['validation_cumulative_reward_mean']:.3f} "
                f"validation_ctr={best['validation_ctr_mean']:.4f} "
                f"config={best['config']}",
                flush=True,
            )
    else:
        baseline_tuning["default_config"] = _linear_ts_config_dict(default_baseline_cfg)
    _save_json(save_dir / "baseline_tuning.json", baseline_tuning)
    run_meta["baseline_tuning"] = {
        "enabled": baseline_tuning["enabled"],
        "selected_configs": {name: _linear_ts_config_dict(cfg) for name, cfg in selected_linear_ts_cfgs.items()},
    }
    _save_json(save_dir / "run_meta.json", run_meta)

    policy_rollouts: dict[str, list[dict[str, Any]]] = {
        "gen-TS": [],
        "random": [],
        "vanilla-TS": [],
        "SW-TS": [],
        "DS-TS": [],
    }
    for rep in range(int(args.eval_reps)):
        seed = int(args.seed) + 1000 + rep
        policy_rollouts["gen-TS"].append(
            _rollout_gen_ts(
                model,
                rounds,
                train_bundle=train_bundle,
                warm_start_rounds=int(args.warm_start_rounds),
                seed=seed,
            )
        )
        policy_rollouts["random"].append(_rollout_random(rounds, device=device, seed=seed))
        policy_rollouts["vanilla-TS"].append(
            _rollout_linear_ts(
                rounds,
                train_bundle=train_bundle,
                warm_start_rounds=int(args.warm_start_rounds),
                device=device,
                mode="vanilla",
                cfg=selected_linear_ts_cfgs["vanilla-TS"],
                seed=seed,
                prior_mean=linear_ts_prior_mean,
            )
        )
        policy_rollouts["SW-TS"].append(
            _rollout_linear_ts(
                rounds,
                train_bundle=train_bundle,
                warm_start_rounds=int(args.warm_start_rounds),
                device=device,
                mode="sw",
                cfg=selected_linear_ts_cfgs["SW-TS"],
                seed=seed,
                prior_mean=linear_ts_prior_mean,
            )
        )
        policy_rollouts["DS-TS"].append(
            _rollout_linear_ts(
                rounds,
                train_bundle=train_bundle,
                warm_start_rounds=int(args.warm_start_rounds),
                device=device,
                mode="ds",
                cfg=selected_linear_ts_cfgs["DS-TS"],
                seed=seed,
                prior_mean=linear_ts_prior_mean,
            )
        )
        print(f"[EVAL REP {rep}] done", flush=True)

    policy_metrics = {name: _aggregate_rollouts(rollouts) for name, rollouts in policy_rollouts.items()}
    _save_json(save_dir / "policy_rollouts.json", policy_rollouts)
    _save_json(save_dir / "policy_metrics.json", policy_metrics)
    _plot_policy_curves(policy_metrics, save_dir / "policy_curves.png")
    _plot_policy_rollout_curves(policy_rollouts, policy_metrics, save_dir / "policy_rollout_curves.png")
    _save_json(save_dir / "linear_logistic_metrics.json", linear_logistic_metrics)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": {
                "feature_dim": int(train_bundle.feature_dim),
                "latent_dim": int(args.latent_dim),
                "context_dim": int(args.context_dim),
            },
            "run_meta": run_meta,
            "best_epoch": best_epoch,
            "best_dev_loss": best_dev_loss,
            "train_log": train_log,
            "policy_metrics": policy_metrics,
            "baseline_tuning": baseline_tuning,
        },
        save_dir / "model.pt",
    )

    if not bool(args.no_update_latest):
        if live_dir.exists():
            shutil.rmtree(live_dir)
        shutil.copytree(save_dir, live_dir)

    print("[SUMMARY]", flush=True)
    if linear_logistic_metrics.get("skipped"):
        print("[LINEAR LOGISTIC LOSS] skipped", flush=True)
    else:
        print(
            "[LINEAR LOGISTIC LOSS] "
            f"best_epoch={linear_logistic_metrics['best_epoch']} "
            f"validation_chosen={linear_logistic_metrics['validation']['chosen_action_nll']:.4f} "
            f"validation_all={linear_logistic_metrics['validation']['all_candidate_nll']:.4f} "
            f"validation_set={linear_logistic_metrics['validation']['candidate_set_nll']:.4f}",
            flush=True,
        )
    if bool(args.tune_linear_ts_baselines):
        for name, cfg in selected_linear_ts_cfgs.items():
            print(f"[SELECTED BASELINE] {name}: {_linear_ts_config_dict(cfg)}", flush=True)
    for name, metrics in sorted(policy_metrics.items(), key=lambda kv: kv[1]["cumulative_reward_mean"], reverse=True):
        print(
            f"{name}: cum_reward={metrics['cumulative_reward_mean']:.3f}±{metrics['cumulative_reward_std']:.3f} "
            f"CTR={metrics['avg_reward_mean']:.4f}",
            flush=True,
        )
    print(f"[SAVE] {save_dir}", flush=True)


if __name__ == "__main__":
    main()
