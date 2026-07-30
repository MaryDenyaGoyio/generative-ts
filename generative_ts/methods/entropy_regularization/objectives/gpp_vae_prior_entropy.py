from __future__ import annotations

import torch

from generative_ts.modeling.models.gpp_vae import GPP_VAE_ts


def prior_entropy(model: GPP_VAE_ts, kernel: torch.Tensor) -> torch.Tensor:
    return model._prior_entropy(kernel)


__all__ = ["prior_entropy"]
