from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _mlp(in_dim: int, hidden_dims: list[int], out_dim: int, dropout: float = 0.0) -> nn.Sequential:
    dims = [in_dim] + list(hidden_dims)
    layers: list[nn.Module] = []
    for src, dst in zip(dims[:-1], dims[1:]):
        layers.append(nn.Linear(src, dst))
        layers.append(nn.LayerNorm(dst))
        layers.append(nn.GELU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(dims[-1], out_dim))
    return nn.Sequential(*layers)


def _gaussian_kl(mu_q: torch.Tensor, logvar_q: torch.Tensor, mu_p: torch.Tensor, logvar_p: torch.Tensor) -> torch.Tensor:
    var_q = torch.exp(logvar_q)
    var_p = torch.exp(logvar_p)
    kl = logvar_p - logvar_q + (var_q + (mu_q - mu_p).pow(2)) / torch.clamp(var_p, min=1e-8) - 1.0
    return 0.5 * kl.sum(dim=-1)


def _gaussian_entropy(logvar: torch.Tensor) -> torch.Tensor:
    return 0.5 * (logvar + math.log(2.0 * math.pi * math.e)).sum(dim=-1)


@dataclass
class TSState:
    hidden: torch.Tensor


class MINDVRNNBandit(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        latent_dim: int = 16,
        hidden_dim: int = 128,
        context_dim: int = 128,
        reward_hidden_dim: int = 128,
        y_embed_dim: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.context_dim = int(context_dim)
        self.reward_hidden_dim = int(reward_hidden_dim)
        self.y_embed_dim = int(y_embed_dim)

        self.user_encoder = _mlp(self.feature_dim, [self.context_dim], self.context_dim, dropout=dropout)
        self.article_encoder = _mlp(self.feature_dim, [self.context_dim], self.context_dim, dropout=dropout)

        self.prior_backbone = _mlp(self.hidden_dim, [self.hidden_dim], self.hidden_dim, dropout=dropout)
        self.prior_mean = nn.Linear(self.hidden_dim, self.latent_dim)
        self.prior_logvar = nn.Linear(self.hidden_dim, self.latent_dim)

        posterior_in = self.hidden_dim + (2 * self.context_dim) + self.y_embed_dim
        self.posterior_backbone = _mlp(posterior_in, [self.hidden_dim], self.hidden_dim, dropout=dropout)
        self.posterior_mean = nn.Linear(self.hidden_dim, self.latent_dim)
        self.posterior_logvar = nn.Linear(self.hidden_dim, self.latent_dim)

        reward_in = (2 * self.context_dim) + self.latent_dim
        self.reward_head = _mlp(reward_in, [self.reward_hidden_dim, self.reward_hidden_dim], 1, dropout=dropout)

        self.reward_embed = nn.Embedding(2, self.y_embed_dim)
        self.state_cell = nn.GRUCell((2 * self.context_dim) + self.y_embed_dim + self.latent_dim, self.hidden_dim)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def init_state(self, batch_size: int, device: torch.device | None = None) -> TSState:
        device = self.device if device is None else device
        return TSState(hidden=torch.zeros(batch_size, self.hidden_dim, device=device))

    def encode_user(self, user_context: torch.Tensor) -> torch.Tensor:
        return self.user_encoder(user_context)

    def encode_articles(self, candidate_features: torch.Tensor) -> torch.Tensor:
        batch_shape = candidate_features.shape[:-1]
        encoded = self.article_encoder(candidate_features.reshape(-1, candidate_features.shape[-1]))
        return encoded.reshape(*batch_shape, self.context_dim)

    def prior(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.prior_backbone(hidden)
        mu = self.prior_mean(h)
        logvar = torch.clamp(self.prior_logvar(h), min=-8.0, max=8.0)
        return mu, logvar

    def posterior(
        self,
        hidden: torch.Tensor,
        user_enc: torch.Tensor,
        played_article_enc: torch.Tensor,
        reward: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        reward_ids = reward.long().clamp(min=0, max=1)
        reward_emb = self.reward_embed(reward_ids)
        h = self.posterior_backbone(torch.cat([hidden, user_enc, played_article_enc, reward_emb], dim=-1))
        mu = self.posterior_mean(h)
        logvar = torch.clamp(self.posterior_logvar(h), min=-8.0, max=8.0)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor, sample: bool = True) -> torch.Tensor:
        if not sample:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def score(
        self,
        user_enc: torch.Tensor,
        article_enc: torch.Tensor,
        latent: torch.Tensor,
        candidate_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if user_enc.dim() != 2:
            raise ValueError(f"user_enc must be [B,U], got {tuple(user_enc.shape)}")
        if article_enc.dim() != 3:
            raise ValueError(f"article_enc must be [B,K,A], got {tuple(article_enc.shape)}")
        if latent.dim() != 2:
            raise ValueError(f"latent must be [B,Z], got {tuple(latent.shape)}")

        bsz, num_candidates, _ = article_enc.shape
        user_expand = user_enc.unsqueeze(1).expand(bsz, num_candidates, self.context_dim)
        z_expand = latent.unsqueeze(1).expand(bsz, num_candidates, self.latent_dim)
        logits = self.reward_head(torch.cat([user_expand, article_enc, z_expand], dim=-1)).squeeze(-1)
        if candidate_mask is not None:
            logits = logits.masked_fill(~candidate_mask, -1e9)
        return logits

    def transition(
        self,
        hidden: torch.Tensor,
        user_enc: torch.Tensor,
        played_article_enc: torch.Tensor,
        reward: torch.Tensor,
        latent_post: torch.Tensor,
    ) -> torch.Tensor:
        reward_ids = reward.long().clamp(min=0, max=1)
        reward_emb = self.reward_embed(reward_ids)
        state_input = torch.cat([user_enc, played_article_enc, reward_emb, latent_post], dim=-1)
        return self.state_cell(state_input, hidden)

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        kl_weight: float = 1.0,
        prior_entropy_weight: float = 0.0,
        slate_bce_weight: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        user_context = batch["user_context"]
        candidate_features = batch["candidate_features"]
        candidate_mask = batch["candidate_mask"]
        labels = batch["labels"]
        logged_action = batch["logged_action"]
        logged_reward = batch["logged_reward"]

        if user_context.dim() != 3:
            raise ValueError("expected user_context shape [B,T,F]")
        if candidate_features.dim() != 4:
            raise ValueError("expected candidate_features shape [B,T,K,F]")

        batch_size, horizon, num_candidates, _ = candidate_features.shape
        hidden = torch.zeros(batch_size, self.hidden_dim, device=user_context.device)

        user_enc = self.encode_user(user_context.reshape(-1, self.feature_dim)).reshape(batch_size, horizon, self.context_dim)
        cand_enc = self.encode_articles(candidate_features.reshape(-1, num_candidates, self.feature_dim)).reshape(
            batch_size,
            horizon,
            num_candidates,
            self.context_dim,
        )

        total_kl = torch.zeros((), device=user_context.device)
        total_prior_entropy = torch.zeros((), device=user_context.device)
        total_logged_bce = torch.zeros((), device=user_context.device)
        total_slate_bce = torch.zeros((), device=user_context.device)

        for t in range(horizon):
            prior_mu, prior_logvar = self.prior(hidden)
            action_t = logged_action[:, t]
            reward_t = logged_reward[:, t]
            user_t = user_enc[:, t]
            article_t = cand_enc[:, t]
            played_article_t = article_t[torch.arange(batch_size, device=article_t.device), action_t]

            post_mu, post_logvar = self.posterior(hidden, user_t, played_article_t, reward_t)
            z_t = self.reparameterize(post_mu, post_logvar, sample=self.training)
            logits_t = self.score(user_t, article_t, z_t, candidate_mask=candidate_mask[:, t])

            chosen_logits = logits_t.gather(1, action_t.unsqueeze(1)).squeeze(1)
            total_logged_bce = total_logged_bce + F.binary_cross_entropy_with_logits(
                chosen_logits,
                reward_t,
                reduction="sum",
            )

            if slate_bce_weight > 0:
                slate_loss = F.binary_cross_entropy_with_logits(logits_t, labels[:, t], reduction="none")
                total_slate_bce = total_slate_bce + (slate_loss * candidate_mask[:, t].to(slate_loss.dtype)).sum()

            total_kl = total_kl + _gaussian_kl(post_mu, post_logvar, prior_mu, prior_logvar).sum()
            total_prior_entropy = total_prior_entropy + _gaussian_entropy(prior_logvar).sum()
            hidden = self.transition(hidden, user_t, played_article_t, reward_t, z_t)

        denom = float(batch_size * horizon)
        logged_bce = total_logged_bce / denom
        slate_bce = total_slate_bce / denom
        kl = total_kl / denom
        prior_entropy = total_prior_entropy / denom
        ent_loss = float(prior_entropy_weight) * prior_entropy
        loss = logged_bce + (float(kl_weight) * kl) + (float(slate_bce_weight) * slate_bce) + ent_loss
        return {
            "loss": loss,
            "logged_bce": logged_bce,
            "slate_bce": slate_bce,
            "kl": kl,
            "prior_entropy": prior_entropy,
            "ent_loss": ent_loss,
        }

    @torch.no_grad()
    def thompson_step(
        self,
        state: TSState,
        user_context: torch.Tensor,
        candidate_features: torch.Tensor,
        candidate_mask: torch.Tensor,
        sample: bool = True,
    ) -> dict[str, torch.Tensor]:
        if user_context.dim() == 1:
            user_context = user_context.unsqueeze(0)
        if candidate_features.dim() == 2:
            candidate_features = candidate_features.unsqueeze(0)
        if candidate_mask.dim() == 1:
            candidate_mask = candidate_mask.unsqueeze(0)

        user_enc = self.encode_user(user_context)
        article_enc = self.encode_articles(candidate_features)
        prior_mu, prior_logvar = self.prior(state.hidden)
        z_t = self.reparameterize(prior_mu, prior_logvar, sample=sample)
        logits = self.score(user_enc, article_enc, z_t, candidate_mask=candidate_mask)
        action = torch.argmax(logits, dim=-1)
        return {
            "action": action,
            "logits": logits,
            "latent_sample": z_t,
            "prior_mu": prior_mu,
            "prior_logvar": prior_logvar,
            "user_enc": user_enc,
            "article_enc": article_enc,
        }

    @torch.no_grad()
    def update_with_observation(
        self,
        state: TSState,
        user_context: torch.Tensor,
        candidate_features: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        sample: bool = False,
    ) -> TSState:
        if user_context.dim() == 1:
            user_context = user_context.unsqueeze(0)
        if candidate_features.dim() == 2:
            candidate_features = candidate_features.unsqueeze(0)
        if action.dim() == 0:
            action = action.unsqueeze(0)
        if reward.dim() == 0:
            reward = reward.unsqueeze(0)

        user_enc = self.encode_user(user_context)
        article_enc = self.encode_articles(candidate_features)
        played_article = article_enc[torch.arange(article_enc.shape[0], device=article_enc.device), action.long()]
        post_mu, post_logvar = self.posterior(state.hidden, user_enc, played_article, reward.float())
        z_post = self.reparameterize(post_mu, post_logvar, sample=sample)
        hidden = self.transition(state.hidden, user_enc, played_article, reward.float(), z_post)
        return TSState(hidden=hidden)

    @torch.no_grad()
    def run_thompson_rollout(
        self,
        rounds: list[dict[str, torch.Tensor]],
        max_rounds: int | None = None,
    ) -> dict[str, Any]:
        limit = len(rounds) if max_rounds is None else min(int(max_rounds), len(rounds))
        state = self.init_state(batch_size=1, device=self.device)

        chosen_actions = []
        chosen_rewards = []
        optimal_rewards = []
        regrets = []

        for idx in range(limit):
            round_t = rounds[idx]
            user_context = round_t["user_context"].to(self.device)
            candidate_features = round_t["candidate_features"].to(self.device)
            candidate_mask = round_t["candidate_mask"].to(self.device)
            labels = round_t["labels"].to(self.device)

            step = self.thompson_step(state, user_context, candidate_features, candidate_mask, sample=True)
            action = step["action"]
            reward = labels[action]
            optimal = labels[candidate_mask].max() if candidate_mask.any() else torch.zeros((), device=self.device)
            regret = optimal - reward

            chosen_actions.append(int(action.item()))
            chosen_rewards.append(float(reward.item()))
            optimal_rewards.append(float(optimal.item()))
            regrets.append(float(regret.item()))

            state = self.update_with_observation(
                state=state,
                user_context=user_context,
                candidate_features=candidate_features,
                action=action,
                reward=reward,
                sample=False,
            )

        rewards_tensor = torch.tensor(chosen_rewards, dtype=torch.float32)
        regrets_tensor = torch.tensor(regrets, dtype=torch.float32)
        return {
            "actions": chosen_actions,
            "rewards": chosen_rewards,
            "optimal_rewards": optimal_rewards,
            "regrets": regrets,
            "cumulative_reward": float(rewards_tensor.sum().item()),
            "cumulative_regret": float(regrets_tensor.sum().item()),
            "avg_reward": float(rewards_tensor.mean().item()) if len(chosen_rewards) > 0 else 0.0,
        }
