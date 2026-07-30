from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal, kl_divergence

from generative_ts.infrastructure.external import require_external_repository
from ..base import BanditPosteriorModel

require_external_repository("latent_ode", import_subdirs=(".",))
from lib.create_latent_ode_model import create_LatentODE_model  # type: ignore  # noqa: E402
from lib.latent_ode import LatentODE  # type: ignore  # noqa: E402


@dataclass(frozen=True)
class _ConditioningData:
    values: torch.Tensor
    indices: torch.Tensor


def _config_value(config, *names: str, default):
    for name in names:
        if hasattr(config, name):
            return getattr(config, name)
    return default


class _LatentODEArgs:
    def __init__(self, config, latent_dim: int) -> None:
        self.latents = latent_dim
        self.rec_dims = int(_config_value(config, "rec_dims", default=20))
        self.rec_layers = int(_config_value(config, "rec_layers", default=1))
        self.gen_layers = int(_config_value(config, "gen_layers", default=1))
        self.units = int(_config_value(config, "units", default=100))
        self.gru_units = int(_config_value(config, "gru_units", default=100))
        self.z0_encoder = str(_config_value(config, "z0_encoder", default="odernn"))
        self.poisson = bool(_config_value(config, "poisson", default=False))
        self.classif = bool(_config_value(config, "classif", default=False))
        self.linear_classif = bool(_config_value(config, "linear_classif", default=False))
        self.dataset = None


class LatentODE_ts(LatentODE, BanditPosteriorModel):
    """Latent ODE with an identity Gaussian observation model.

    The variational encoder infers ``q(z_0 | y_M, t_M)`` from any observed
    index set ``M``.  A deterministic ODE flow maps each sampled ``z_0`` to a
    latent trajectory, and observations follow
    ``p(y_t | z_t) = Normal(z_t[:x_dim], observation_std**2 I)``.
    """

    def __init__(self, config) -> None:
        self.x_dim = int(_config_value(config, "x_dim", default=1))
        self.z_dim = int(_config_value(config, "latent_dim", "z_dim", default=2))
        if self.z_dim < self.x_dim:
            raise ValueError(
                f"Identity observation model requires latent_dim >= x_dim; "
                f"got latent_dim={self.z_dim}, x_dim={self.x_dim}"
            )

        initial_std = float(_config_value(config, "obsrv_std", "std_Y", default=0.1))
        if initial_std <= 0:
            raise ValueError(f"obsrv_std must be positive, got {initial_std}")

        initial_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        args = _LatentODEArgs(config, self.z_dim)
        z0_prior = Normal(
            torch.zeros(self.z_dim, device=initial_device),
            torch.ones(self.z_dim, device=initial_device),
        )
        upstream = create_LatentODE_model(
            args=args,
            input_dim=self.x_dim,
            z0_prior=z0_prior,
            obsrv_std=initial_std,
            device=initial_device,
            classif_per_tp=False,
            n_labels=1,
        )

        super().__init__(
            input_dim=upstream.input_dim,
            latent_dim=upstream.latent_dim,
            encoder_z0=upstream.encoder_z0,
            decoder=nn.Identity().to(initial_device),
            diffeq_solver=upstream.diffeq_solver,
            z0_prior=upstream.z0_prior,
            device=upstream.device,
            obsrv_std=upstream.obsrv_std.item(),
            use_binary_classif=upstream.use_binary_classif,
            use_poisson_proc=upstream.use_poisson_proc,
            linear_classifier=upstream.linear_classifier,
            classif_per_tp=upstream.classif_per_tp,
            n_labels=upstream.n_labels,
            train_classif_w_reconstr=upstream.train_classif_w_reconstr,
        )
        self.log_obsrv_std = nn.Parameter(
            torch.tensor(initial_std, device=initial_device).log()
        )
        self.typ = "learned"

    @property
    def observation_std(self) -> torch.Tensor:
        return self.log_obsrv_std.exp()

    def _device(self) -> torch.device:
        return next(self.parameters()).device

    def _conditioning_data(self, y_given, mask, horizon: int) -> _ConditioningData:
        device = self._device()
        if y_given is None:
            values = torch.empty((0, self.x_dim), dtype=torch.float32, device=device)
        else:
            values = torch.as_tensor(y_given, dtype=torch.float32, device=device)
            if values.numel() == 0:
                values = values.reshape(0, self.x_dim)
            elif values.ndim == 1:
                if self.x_dim == 1:
                    values = values.reshape(-1, 1)
                elif values.numel() == self.x_dim:
                    values = values.reshape(1, self.x_dim)
                else:
                    raise ValueError(
                        f"Cannot interpret observations with shape {tuple(values.shape)} "
                        f"for x_dim={self.x_dim}"
                    )
            elif values.ndim != 2 or values.shape[-1] != self.x_dim:
                raise ValueError(
                    f"Expected observations with shape (M, {self.x_dim}), "
                    f"got {tuple(values.shape)}"
                )

        if mask is None:
            indices = torch.arange(values.shape[0], device=device, dtype=torch.long)
        else:
            mask_tensor = torch.as_tensor(mask, device=device)
            if mask_tensor.dtype == torch.bool:
                indices = torch.nonzero(mask_tensor, as_tuple=False).flatten()
            else:
                indices = mask_tensor.to(dtype=torch.long).flatten()

        if indices.numel() != values.shape[0]:
            raise ValueError(
                f"mask identifies {indices.numel()} observations, "
                f"but y_given contains {values.shape[0]}"
            )
        if indices.numel() and (
            int(indices.min()) < 0 or int(indices.max()) >= int(horizon)
        ):
            raise ValueError(f"Observation indices must lie in [0, {horizon})")
        if indices.unique().numel() != indices.numel():
            raise ValueError("Observation indices must be unique")

        if indices.numel():
            order = torch.argsort(indices)
            indices = indices[order]
            values = values[order]
        return _ConditioningData(values=values, indices=indices)

    @staticmethod
    def _scaled_times(indices: torch.Tensor, horizon: int) -> torch.Tensor:
        denominator = max(int(horizon) - 1, 1)
        return indices.to(dtype=torch.float32) / float(denominator)

    def _initial_posterior(
        self,
        conditioning: _ConditioningData,
        horizon: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if conditioning.indices.numel() == 0:
            shape = (1, 1, self.z_dim)
            return (
                torch.zeros(shape, device=self._device()),
                torch.ones(shape, device=self._device()),
            )

        observed = conditioning.values.unsqueeze(0)
        observed_with_mask = torch.cat([observed, torch.ones_like(observed)], dim=-1)
        observed_times = self._scaled_times(conditioning.indices, horizon)
        mean, std = self.encoder_z0(
            observed_with_mask,
            observed_times,
            run_backwards=True,
        )
        return mean, std.clamp_min(torch.finfo(std.dtype).eps)

    def _sample_latent_trajectories(
        self,
        y_given,
        horizon: int,
        n_samples: int,
        mask=None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if horizon <= 0:
            raise ValueError(f"horizon must be positive, got {horizon}")
        if n_samples <= 0:
            raise ValueError(f"n_samples must be positive, got {n_samples}")

        conditioning = self._conditioning_data(y_given, mask, horizon)
        z0_mean, z0_std = self._initial_posterior(conditioning, horizon)
        sample_shape = (n_samples, *z0_mean.shape[1:])
        z0_mean_samples = z0_mean.expand(sample_shape)
        z0_std_samples = z0_std.expand(sample_shape)
        z0 = z0_mean_samples + z0_std_samples * torch.randn_like(z0_std_samples)
        if horizon == 1:
            return z0[:, 0].unsqueeze(1), z0_mean, z0_std
        times = torch.linspace(0.0, 1.0, horizon, device=self._device())
        trajectories = self.diffeq_solver(z0, times)[:, 0]
        return trajectories, z0_mean, z0_std

    def get_gaussian_likelihood(
        self,
        truth: torch.Tensor,
        pred_y: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        repeated_truth = truth.unsqueeze(0).expand(pred_y.shape[0], *truth.shape)
        log_prob = Normal(pred_y, self.observation_std).log_prob(repeated_truth)
        if mask is not None:
            log_prob = log_prob * mask.unsqueeze(0)
        return log_prob.sum(dim=(-1, -2))

    def compute_all_losses(
        self,
        batch_dict,
        n_traj_samples: int = 1,
        kl_coef: float = 1.0,
    ):
        encoded = batch_dict["observed_data"]
        data_dim = encoded.shape[-1] // 2
        observed_data = encoded[..., :data_dim]
        observed_mask = batch_dict.get("observed_mask")
        observed_times = batch_dict.get("observed_tp", batch_dict["tp_to_predict"])
        prediction_times = batch_dict["tp_to_predict"].to(self._device())

        z0_mean, z0_std = self.encoder_z0(
            encoded,
            observed_times.to(self._device()),
            run_backwards=True,
        )
        expanded_mean = z0_mean.expand(n_traj_samples, *z0_mean.shape[1:])
        expanded_std = z0_std.expand(n_traj_samples, *z0_std.shape[1:])
        z0 = expanded_mean + expanded_std * torch.randn_like(expanded_std)
        latent = self.diffeq_solver(z0, prediction_times)
        prediction = latent[..., :data_dim]

        likelihood = self.get_gaussian_likelihood(
            observed_data,
            prediction,
            mask=observed_mask,
        )
        standard_prior = Normal(torch.zeros_like(z0_mean), torch.ones_like(z0_std))
        kl_z0 = kl_divergence(Normal(z0_mean, z0_std), standard_prior)
        kl_z0 = kl_z0.mean(dim=(-1, -2))
        nll = -likelihood.mean()
        kl = kl_z0.mean()
        loss = nll + float(kl_coef) * kl

        target = observed_data.unsqueeze(0)
        squared_error = (prediction - target).square()
        if observed_mask is not None:
            expanded_mask = observed_mask.unsqueeze(0).expand_as(squared_error)
            mse = (squared_error * expanded_mask).sum() / expanded_mask.sum().clamp_min(1)
        else:
            mse = squared_error.mean()

        return {
            "loss": loss,
            "likelihood": likelihood.mean().detach(),
            "kl_first_p": kl.detach(),
            "kl_loss": kl.detach(),
            "nll_loss": nll.detach(),
            "std_first_p": z0_std.mean().detach(),
            "mse": mse.detach(),
            "ce_loss": loss.new_zeros(()),
        }

    def posterior(self, y_given, T, N, mask=None, verbose=0):
        del verbose
        with torch.no_grad():
            latent, _, _ = self._sample_latent_trajectories(y_given, T, N, mask)
            decoder_means = latent[..., : self.x_dim]
            observation_std = self.observation_std.to(decoder_means)
            observations = decoder_means + observation_std * torch.randn_like(decoder_means)

            latent_mean = latent.mean(dim=0)
            latent_std = latent.std(dim=0, unbiased=False)
            decoder_mean = decoder_means.mean(dim=0)
            epistemic_var = decoder_means.var(dim=0, unbiased=False)
            predictive_std = torch.sqrt(epistemic_var + observation_std.square())

        return {
            "mean_samples": decoder_mean.cpu().numpy(),
            "var_samples": predictive_std.cpu().numpy(),
            "x_samples": observations.cpu().numpy(),
            "mu_samples": decoder_means.cpu().numpy(),
            "mu_std": decoder_means.std(dim=0, unbiased=False).cpu().numpy(),
            "x_sigma": torch.full_like(decoder_mean, observation_std).cpu().numpy(),
            "z_samples": latent.cpu().numpy(),
            "z_mean": latent_mean.cpu().numpy(),
            "z_std": latent_std.cpu().numpy(),
        }

    def posterior_sample(self, y_given, T, mask=None):
        posterior = self.posterior(y_given, T, N=1, mask=mask)
        return (
            posterior["mu_samples"][0],
            posterior["x_sigma"],
            posterior["x_samples"][0],
        )

    def posterior_batch(self, y_given, T, N, mask=None, verbose=0):
        return self.posterior(y_given, T, N, mask=mask, verbose=verbose)

    def posterior_sequential(self, y_given, T, N, mask=None, verbose=0):
        return self.posterior(y_given, T, N, mask=mask, verbose=verbose)

    def posterior_y(self, y_given, T, N, mask=None, verbose=0):
        return self.posterior(y_given, T, N, mask=mask, verbose=verbose)

    def posterior_latent(self, y_given, T, N, mask=None, verbose=0):
        del verbose
        with torch.no_grad():
            latent, _, _ = self._sample_latent_trajectories(y_given, T, N, mask)
        return {
            "z_samples": latent.cpu().numpy(),
            "z_mean": latent.mean(dim=0).cpu().numpy(),
            "z_std": latent.std(dim=0, unbiased=False).cpu().numpy(),
        }

    def sample_z_t(self, y_obs, target_t, mask=None, n_samples=1):
        moment_samples = max(int(n_samples), 32)
        with torch.no_grad():
            latent, _, _ = self._sample_latent_trajectories(
                y_obs,
                horizon=int(target_t) + 1,
                n_samples=moment_samples,
                mask=mask,
            )
            target_draws = latent[:, int(target_t)]
            mean = target_draws.mean(dim=0, keepdim=True)
            std = target_draws.std(dim=0, unbiased=False, keepdim=True)
        return {
            "z": target_draws[: int(n_samples)].cpu(),
            "mu": mean.expand(int(n_samples), -1).cpu(),
            "sigma": std.expand(int(n_samples), -1).cpu(),
        }


__all__ = ["LatentODE_ts"]
