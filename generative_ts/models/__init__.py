from __future__ import annotations

from generative_ts.compat import install_legacy_module_aliases


_ALIASES = {
    "generative_ts.models.checkpoint": "generative_ts.training.checkpoint",
    "generative_ts.models.gppvae": "generative_ts.models.gpp_vae.legacy",
    "generative_ts.models.mind_gppvae_bandit": "generative_ts.real_world.mind.gppvae_bandit",
    "generative_ts.models.mind_vrnn_bandit": "generative_ts.real_world.mind.vrnn_bandit",
    "generative_ts.models.spectral_gaussian_latent": "generative_ts.models.gpp_vae.spectral_gaussian_latent",
    "generative_ts.models.spectral_gppvae_bandit": "generative_ts.models.gpp_vae.bandit",
}

install_legacy_module_aliases(_ALIASES)

__all__ = ["_ALIASES"]
