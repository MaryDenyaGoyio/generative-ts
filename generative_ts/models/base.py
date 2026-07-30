"""Interfaces shared by generative time-series models."""
from abc import ABC, abstractmethod


class Model(ABC):
    """A model that can sample a trajectory posterior.

    ``mask=None`` means that observations form the prefix
    ``{0, ..., len(y_given)-1}``.  A concrete model may support arbitrary
    observed indices; models that only support prefixes must reject a
    non-prefix mask explicitly.
    """

    @abstractmethod
    def posterior(self, y_given, T, N, mask=None, verbose=0):
        """
        Compute p(Y_1:T | Y_M) where M is observed indices

        Args:
            y_given: observations at masked times (|M|,) or (|M|, D)
            T: total horizon length
            N: number of posterior samples
            mask: None (prefix mode: M={0,...,T_0-1}) or array of indices/boolean
            verbose: verbosity level

        Returns:
            dict with keys:
                'x_samples': (N, T, D) posterior samples
                'mean_samples': (T, D) posterior mean E[Y_t | Y_M]
                'var_samples': (T, D) posterior std sqrt(Var[Y_t | Y_M])
                'x_sigma': (T, D) observation noise std (optional)
                'mu_samples': (N, T, D) decoder mean samples (optional)
                'mu_std': (T, D) decoder mean std (optional)
                'z_samples': (N, T, D_z) latent samples (optional)
                'z_mean': (T, D_z) latent mean (optional)
                'z_std': (T, D_z) latent std (optional)
        """
        raise NotImplementedError


class BanditPosteriorModel(Model):
    """A trajectory model with online latent sampling for bandit policies."""

    @abstractmethod
    def sample_z_t(self, y_obs, target_t, mask=None, n_samples=1):
        """
        Sample latent z_t at target time step (efficient, for Thompson sampling)

        Args:
            y_obs: observations (|M|, D) or (|M|,)
            target_t: target time step t
            mask: None (prefix: M={0,...,|y_obs|-1}) or array of observed indices
            n_samples: number of samples

        Returns a tensor or a mapping containing ``z`` with shape
        ``(n_samples, D_z)``.  A mapping may additionally expose ``mu`` and
        ``sigma`` for diagnostics.
        """
        raise NotImplementedError


__all__ = ["BanditPosteriorModel", "Model"]
