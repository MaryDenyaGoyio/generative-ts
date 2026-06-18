from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from generative_ts.models.gpp_vae import GPP_VAE_ts, LowRankSpectralMultiOutputKernel
from generative_ts.models.spectral_gppvae_bandit import SpectralGPPVAEBandit, SpectralGPPVAETSAgent
from generative_ts.models.spectral_gaussian_latent import SpectralGaussianLatentModel, SpectralGaussianLatentTSAgent


def test_low_rank_spectral_kernel_is_psd_and_full_size():
    kernel = LowRankSpectralMultiOutputKernel(T=12, theta_dim=3, rank=2, num_frequencies=8)
    cov = kernel()
    assert cov.shape == (36, 36)
    assert torch.allclose(cov, cov.T, atol=1e-6)
    eig = torch.linalg.eigvalsh(cov.double())
    assert float(eig.min().detach()) > -1e-7


def test_gpp_vae_spectral_lmc_posterior_and_sample_z_t_smoke():
    model = GPP_VAE_ts(
        {
            "vae": {
                "x_dim": 2,
                "theta_dim": 2,
                "encoder_hidden_dims": [4],
                "decoder_hidden_dims": [4],
                "recon_std": 0.5,
                "min_std": 0.05,
            },
            "kernel": {
                "type": "spectral_lmc",
                "T": 6,
                "theta_dim": 2,
                "rank": 2,
                "num_frequencies": 5,
                "residual_std": 0.1,
            },
            "posterior_jitter": 1e-5,
            "solve_mode": "cholesky",
            "train_samples": 1,
        }
    )
    y = torch.randn(6, 2)
    post = model.posterior(y, T=6, N=2)
    assert post["z_samples"].shape == (2, 6, 2)
    assert post["z_mean"].shape == (6, 2)
    assert post["z_std"].shape == (6, 2)
    out = model.sample_z_t(y[:3], target_t=4, mask=torch.tensor([0, 1, 2]), n_samples=3)
    assert out["z"].shape == (3, 2)
    assert out["mu"].shape == (3, 2)
    assert out["sigma"].shape == (3, 2)


def test_action_conditioned_spectral_gppvae_bandit_smoke():
    model = SpectralGPPVAEBandit(
        horizon=5,
        feature_dim=3,
        latent_dim=2,
        rank=2,
        num_frequencies=4,
        site_hidden_dims=[4],
        decoder_hidden_dims=[4],
    )
    features = torch.randn(2, 5, 3)
    actions = torch.zeros(2, 5, dtype=torch.long)
    rewards = torch.randn(2, 5)
    loss = model.loss(features, actions, rewards, n_samples=1)
    assert torch.isfinite(loss["total_loss"])
    agent = SpectralGPPVAETSAgent(model, seed=0, n_samples=2)
    all_features = torch.randn(3, 3).numpy()
    action = agent.select(0, all_features)
    assert 0 <= action < 3
    agent.update(0, all_features[action], 0.5)
    action = agent.select(1, all_features)
    assert 0 <= action < 3


def test_spectral_gppvae_ts_agent_sequential_update_matches_batch_target_posterior():
    torch.manual_seed(7)
    model = SpectralGPPVAEBandit(
        horizon=6,
        feature_dim=3,
        latent_dim=2,
        rank=2,
        num_frequencies=4,
        site_hidden_dims=[4],
        decoder_hidden_dims=[4],
    ).eval()
    agent = SpectralGPPVAETSAgent(model, seed=0, n_samples=1)
    obs_idx = torch.tensor([0, 2, 4], dtype=torch.long)
    obs_features = torch.randn(3, 3)
    obs_rewards = torch.randn(3)
    for t, feature, reward in zip(obs_idx.tolist(), obs_features, obs_rewards):
        agent.update(t, feature.numpy(), float(reward))

    with torch.no_grad():
        site_mu, site_std = model.encode_sites(obs_features.unsqueeze(0), obs_rewards.unsqueeze(0))
        target_mean, target_cov = model.posterior_target_from_sites(site_mu, site_std, obs_idx, target_t=5)

    dim = model.latent_dim
    target_flat = 5 * dim + torch.arange(dim)
    agent_mean = agent.posterior_mean.index_select(0, target_flat).cpu()
    agent_cov = agent.posterior_cov.index_select(0, target_flat).index_select(1, target_flat).cpu()
    assert torch.allclose(agent_mean, target_mean[0].cpu(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(agent_cov, target_cov[0].cpu(), atol=1e-5, rtol=1e-5)


def test_spectral_gaussian_latent_model_and_ts_agent_smoke():
    model = SpectralGaussianLatentModel(
        horizon=8,
        rank=2,
        num_frequencies=6,
        obs_std_init=0.2,
    )
    y = torch.randn(3, 8)
    loss = model.negative_log_likelihood(y)
    assert torch.isfinite(loss["total_loss"])
    agent = SpectralGaussianLatentTSAgent(model, slopes=torch.tensor([1.0, -1.0]).numpy(), seed=0)
    action = agent.select(0)
    assert action in {0, 1}
    agent.update(0, action, 0.2)
    action = agent.select(1)
    assert action in {0, 1}
