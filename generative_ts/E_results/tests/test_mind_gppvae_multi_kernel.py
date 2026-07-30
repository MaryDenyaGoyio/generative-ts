from __future__ import annotations

import torch

from generative_ts.D_experiment.real_world.mind.modeling import MINDGPPVAEBandit


def test_mind_gppvae_prior_has_per_latent_multi_kernel_parameters() -> None:
    model = MINDGPPVAEBandit(
        feature_dim=588,
        latent_dim=4,
        context_dim=8,
        site_hidden_dim=8,
        reward_hidden_dim=8,
        num_kernels=3,
        init_length_scales="1.0,24.0,168.0",
        kernel_type="matern32",
        use_actual_time=True,
    )

    assert tuple(model.raw_length_scale.shape) == (4, 3)
    assert tuple(model.raw_sigma_f.shape) == (4, 3)
    assert tuple(model.kernel_length_scales().shape) == (4, 3)
    assert tuple(model.kernel_sigma_f().shape) == (4, 3)

    with torch.no_grad():
        model.raw_length_scale[1, 0].add_(0.25)

    time_values = torch.tensor([0.0, 3600.0, 7200.0, 10800.0])
    kernel = model.kernel_matrix(4, device=torch.device("cpu"), time_values=time_values)

    assert tuple(kernel.shape) == (4, 4, 4)
    assert not torch.allclose(kernel[0], kernel[1])


def test_mind_gppvae_prior_accepts_batched_actual_time() -> None:
    model = MINDGPPVAEBandit(
        feature_dim=588,
        latent_dim=4,
        context_dim=8,
        site_hidden_dim=8,
        reward_hidden_dim=8,
        num_kernels=3,
        init_length_scales="1.0,24.0,168.0",
        kernel_type="matern32",
        use_actual_time=True,
    )

    time_values = torch.tensor(
        [
            [0.0, 3600.0, 7200.0, 10800.0],
            [0.0, 1800.0, 5400.0, 14400.0],
        ]
    )
    kernel = model.kernel_matrix(4, device=torch.device("cpu"), time_values=time_values)

    assert tuple(kernel.shape) == (2, 4, 4, 4)


def test_mind_gppvae_forward_and_ts_use_multi_kernel_prior() -> None:
    torch.manual_seed(0)
    model = MINDGPPVAEBandit(
        feature_dim=588,
        latent_dim=4,
        context_dim=8,
        site_hidden_dim=8,
        reward_hidden_dim=8,
        num_kernels=3,
        init_length_scales="1.0,24.0,168.0",
        kernel_type="matern32",
        use_actual_time=True,
    )
    batch = {
        "user_context": torch.randn(2, 4, 588),
        "candidate_features": torch.randn(2, 4, 5, 588),
        "candidate_mask": torch.ones(2, 4, 5, dtype=torch.bool),
        "labels": torch.randint(0, 2, (2, 4, 5)).float(),
        "logged_action": torch.randint(0, 5, (2, 4)),
        "logged_reward": torch.randint(0, 2, (2, 4)).float(),
        "timestamp": torch.tensor(
            [
                [0.0, 3600.0, 7200.0, 10800.0],
                [0.0, 1800.0, 5400.0, 14400.0],
            ]
        ),
    }

    out = model(
        batch,
        chosen_action_nll_weight=0.0,
        kl_weight=1.0,
        all_candidate_nll_weight=1.0,
        candidate_set_nll_weight=0.0,
    )
    assert out["loss"].shape == ()

    state = model.init_ts_state(horizon=4, device=torch.device("cpu"))
    step = model.thompson_step(
        state,
        user_context=batch["user_context"][0, 0],
        candidate_features=batch["candidate_features"][0, 0],
        candidate_mask=batch["candidate_mask"][0, 0],
        timestamp=batch["timestamp"][0, 0],
    )
    assert tuple(step["latent_var"].shape) == (1, 4)
    assert tuple(step["logits"].shape) == (1, 5)
