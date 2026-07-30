from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from generative_ts.infrastructure.external import require_external_repository
from ..base import Model

require_external_repository("ls4")
from ls4.models.ls4 import Decoder as Decoder_ls4  # type: ignore  # noqa: E402
from ls4.models.ls4 import VAE as VAE_ls4  # type: ignore  # noqa: E402


class AttrDict(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(f"No attribute '{key}'") from exc

    def __setattr__(self, key, value):
        self[key] = value


def dict2attr(value):
    if isinstance(value, dict):
        return AttrDict({key: dict2attr(item) for key, item in value.items()})
    if isinstance(value, list):
        return [dict2attr(item) for item in value]
    return value


class Decoder_ts(Decoder_ls4):
    """Identity/projection Gaussian observation model for LS4 latents."""

    def __init__(self, config, sigma, z_dim, in_channels, bidirectional):
        super().__init__(config, sigma, z_dim, in_channels, bidirectional)
        self.act = nn.Identity()
        self.register_buffer(
            "log_sigma",
            torch.tensor(float(sigma), dtype=torch.float32).log(),
        )
        self.projection = (
            nn.Linear(z_dim, in_channels) if z_dim != in_channels else None
        )

    @property
    def observation_std(self) -> torch.Tensor:
        return self.log_sigma.exp()

    def decode(self, z, x=None, t_vec=None):
        del x, t_vec
        mean = self.projection(z) if self.projection is not None else z
        return mean, self.observation_std * torch.ones_like(mean)

    def reconstruct(self, x, t_vec, z_post, z_post_back=None):
        del x
        if self.bidirectional and z_post_back is not None:
            z_post = torch.cat([z_post, z_post_back.flip(1)], dim=-1)
        return self.decode(z_post, t_vec=t_vec)


class LS4_ts(VAE_ls4, Model):
    """LS4 VAE with a prefix-conditioned trajectory posterior.

    LS4's upstream encoder is a sequence encoder, not an arbitrary-mask
    Bayesian filter.  Sparse online feedback therefore requires a dedicated
    bandit inference adapter and is deliberately rejected here.
    """

    def __init__(self, config):
        if not hasattr(config, "n_labels"):
            config.n_labels = 1
        if not hasattr(config, "classifier"):
            config.classifier = False
        super().__init__(config)
        self.typ = "learned"
        self.decoder = Decoder_ts(
            self.config.decoder,
            self.config.sigma,
            self.config.z_dim,
            self.config.in_channels,
            self.config.bidirectional,
        )

    def forward(self, x, timepoints, masks, labels=None, plot=False, sum=False):
        if masks.dim() == 2:
            masks = masks.unsqueeze(-1)
        return super().forward(x, timepoints, masks, labels, plot, sum)

    def _prefix_observations(self, x_given, mask, horizon: int) -> torch.Tensor:
        device = next(self.parameters()).device
        channels = int(self.config.in_channels)
        values = torch.as_tensor(x_given, dtype=torch.float32, device=device)
        if values.numel() == 0:
            values = values.reshape(0, channels)
        elif values.ndim == 1:
            if channels == 1:
                values = values.reshape(-1, 1)
            elif values.numel() == channels:
                values = values.reshape(1, channels)
            else:
                raise ValueError(
                    f"Cannot interpret observations with shape {tuple(values.shape)} "
                    f"for in_channels={channels}"
                )
        elif values.ndim == 3 and values.shape[1] == 1:
            values = values.squeeze(1)
        if values.ndim != 2 or values.shape[-1] != channels:
            raise ValueError(
                f"Expected observations with shape (M, {channels}), "
                f"got {tuple(values.shape)}"
            )
        if values.shape[0] > horizon:
            raise ValueError("Number of prefix observations exceeds the horizon")

        if mask is not None:
            mask_tensor = torch.as_tensor(mask, device=device)
            if mask_tensor.dtype == torch.bool:
                indices = torch.nonzero(mask_tensor, as_tuple=False).flatten()
            else:
                indices = mask_tensor.to(dtype=torch.long).flatten()
            prefix = torch.arange(values.shape[0], device=device)
            if indices.numel() != prefix.numel() or not torch.equal(indices, prefix):
                raise NotImplementedError(
                    "LS4 only supports prefix-conditioned posterior inference. "
                    "Sparse bandit feedback requires a separate LS4 filtering adapter."
                )
        return values

    def _latent_trajectories(
        self,
        x_given: torch.Tensor,
        horizon: int,
        n_samples: int,
    ) -> torch.Tensor:
        device = next(self.parameters()).device
        observed_count = x_given.shape[0]
        self.setup_rnn(mode="dense")

        if observed_count:
            observed_batch = x_given.unsqueeze(0).expand(n_samples, -1, -1)
            observed_times = torch.arange(
                observed_count, dtype=torch.float32, device=device
            )
            observed_z, _, _ = self.encoder.encode(
                observed_batch,
                observed_times,
                use_forward=True,
            )
        else:
            observed_z = torch.empty(
                (n_samples, 0, int(self.config.z_dim)),
                dtype=torch.float32,
                device=device,
            )

        state = self.decoder.latent.default_state(n_samples, device=device)
        initial = self.decoder.z_prior.unsqueeze(0).expand(n_samples, -1)

        if observed_count:
            warm_inputs = torch.cat([initial.unsqueeze(1), observed_z[:, :-1]], dim=1)
            for time_index in range(observed_count):
                _, _, _, state = self.decoder.latent.step(
                    warm_inputs[:, time_index],
                    state=state,
                    t=torch.tensor(float(time_index), device=device),
                    sample=False,
                )
            previous = observed_z[:, -1]
        else:
            previous = initial

        predicted = []
        for time_index in range(observed_count, horizon):
            draw, _, _, state = self.decoder.latent.step(
                previous,
                state=state,
                t=torch.tensor(float(time_index), device=device),
                sample=False,
            )
            predicted.append(draw)
            previous = draw

        if predicted:
            predicted_z = torch.stack(predicted, dim=1)
            return torch.cat([observed_z, predicted_z], dim=1)
        return observed_z[:, :horizon]

    def posterior(self, x_given, T, N, mask=None, verbose=0):
        del verbose
        if T <= 0 or N <= 0:
            raise ValueError(f"T and N must be positive, got T={T}, N={N}")
        prefix = self._prefix_observations(x_given, mask, T)
        with torch.no_grad():
            latent = self._latent_trajectories(prefix, T, N)
            decoder_means, decoder_stds = self.decoder.decode(latent)
            observations = (
                decoder_means + decoder_stds * torch.randn_like(decoder_means)
            )
            predictive_std = torch.sqrt(
                decoder_means.var(dim=0, unbiased=False)
                + decoder_stds.square().mean(dim=0)
            )

        return {
            "mean_samples": decoder_means.mean(dim=0).cpu().numpy(),
            "var_samples": predictive_std.cpu().numpy(),
            "x_samples": observations.cpu().numpy(),
            "mu_samples": decoder_means.cpu().numpy(),
            "mu_std": decoder_means.std(dim=0, unbiased=False).cpu().numpy(),
            "x_sigma": decoder_stds.mean(dim=0).cpu().numpy(),
            "z_samples": latent.cpu().numpy(),
            "z_mean": latent.mean(dim=0).cpu().numpy(),
            "z_std": latent.std(dim=0, unbiased=False).cpu().numpy(),
        }

    def posterior_sample(self, x_given, T, mask=None):
        posterior = self.posterior(x_given, T, N=1, mask=mask)
        return (
            posterior["mu_samples"][0],
            posterior["x_sigma"],
            posterior["x_samples"][0],
        )

    def posterior_batch(self, x_given, T, N, mask=None, verbose=0):
        return self.posterior(x_given, T, N, mask=mask, verbose=verbose)

    def posterior_sequential(self, x_given, T, N, mask=None, verbose=0):
        return self.posterior(x_given, T, N, mask=mask, verbose=verbose)

    def posterior_y(self, x_given, T, N, mask=None, verbose=0):
        return self.posterior(x_given, T, N, mask=mask, verbose=verbose)

    def posterior_latent(self, x_given, T, N, mask=None, verbose=0):
        del verbose
        prefix = self._prefix_observations(x_given, mask, T)
        with torch.no_grad():
            latent = self._latent_trajectories(prefix, T, N)
        return {
            "z_samples": latent.cpu().numpy(),
            "z_mean": latent.mean(dim=0).cpu().numpy(),
            "z_std": latent.std(dim=0, unbiased=False).cpu().numpy(),
        }

    @staticmethod
    def _segment_bounds(length: int, segments: int):
        segments = max(1, min(int(segments), length))
        base, remainder = divmod(length, segments)
        bounds = []
        start = 0
        for index in range(segments):
            end = start + base + (1 if index < remainder else 0)
            bounds.append((start, end))
            start = end
        return bounds

    def rollout_nll(self, x, timepoints, segments=4):
        loss_terms = []
        for start, end in self._segment_bounds(x.shape[1], segments):
            if start == 0 or end <= start:
                continue
            prediction = super().reconstruct(
                x[:, :start],
                timepoints[:start],
                t_vec_pred=timepoints[start:end],
            )
            prediction = prediction[:, -(end - start) :]
            target = x[:, start:end]
            std = self.decoder.observation_std * torch.ones_like(target)
            masks = torch.ones_like(target)
            loss_terms.append(
                self._nll_gauss(prediction, std, target, masks, sum=True)
            )
        if not loss_terms:
            return x.new_zeros(())
        return torch.stack(loss_terms).sum(dim=0).mean()


__all__ = ["AttrDict", "Decoder_ts", "LS4_ts", "dict2attr"]
