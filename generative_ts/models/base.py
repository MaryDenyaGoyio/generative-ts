"""
Base class for all generative time series models.
Enforces posterior interface: p(Y_1:T | Y_M) where M is arbitrary mask.
"""
from abc import ABC, abstractmethod
import torch
import numpy as np


class Model(ABC):
    """
    모든 생성 모델의 베이스 클래스

    필수 속성:
    - self.typ: 'data' (true model: AR1, GP) or 'learned' (trained model: VRNN, LS4, LatentODE)

    필수 메서드:
    - posterior(y_given, T, N, mask=None, verbose=0)
      → masked observation Y_M을 받아 전체 horizon Y_1:T에 대한 posterior 반환
    - sample_z_t(y_obs, target_t, mask=None, n_samples=1)
      → 관측값 y_obs를 받아 target_t 시점의 latent z_t만 효율적으로 샘플링 (Thompson sampling용)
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
        pass

    @abstractmethod
    def sample_z_t(self, y_obs, target_t, mask=None, n_samples=1):
        """
        Sample latent z_t at target time step (efficient, for Thompson sampling)

        Args:
            y_obs: observations (|M|, D) or (|M|,)
            target_t: target time step t
            mask: None (prefix: M={0,...,|y_obs|-1}) or array of observed indices
            n_samples: number of samples

        Returns:
            z_t samples: (n_samples, D_z)
        """
        pass
