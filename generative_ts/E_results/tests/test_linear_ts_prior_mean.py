from __future__ import annotations

import torch

from generative_ts.D_experiment.real_world.mind.evaluation import DiagLinearTS, LinearTSConfig


def test_linear_ts_starts_from_offline_prior_mean() -> None:
    prior_mean = torch.tensor([0.25, -0.5, 1.0])
    cfg = LinearTSConfig(prior_precision=2.0, reward_noise=0.5)
    policy = DiagLinearTS(dim=3, device=torch.device("cpu"), cfg=cfg, mode="vanilla", prior_mean=prior_mean)

    assert torch.allclose(policy.mean, prior_mean)
    assert torch.allclose(policy.b, 2.0 * prior_mean)


def test_ds_discount_moves_toward_offline_prior_not_zero() -> None:
    prior_mean = torch.tensor([1.0, -1.0])
    cfg = LinearTSConfig(prior_precision=1.0, reward_noise=1.0, discount=0.5)
    policy = DiagLinearTS(dim=2, device=torch.device("cpu"), cfg=cfg, mode="ds", prior_mean=prior_mean)

    policy.observe(torch.tensor([2.0, 0.0]), 1.0)
    after_first = policy.mean.clone()
    policy.observe(torch.tensor([0.0, 0.0]), 0.0)

    assert not torch.allclose(after_first, prior_mean)
    assert torch.linalg.vector_norm(policy.mean - prior_mean) < torch.linalg.vector_norm(after_first - prior_mean)
