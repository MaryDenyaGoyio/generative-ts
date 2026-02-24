import json
import numpy as np
import torch
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from models.base import Model

class AR1_ts(Model):
    """
    latent :    θ_t = φ θ_{t-1} + ε_t,  ε_t ~ N(0, σ^2)
    data :      Y_t = θ_t + η_t,        η_t ~ N(0, (σ_Y)^2)
    """
    def __init__(self, config_path=None, config_dict=None):

        # Load config
        if config_path: 
            with open(config_path, 'r') as f: config = json.load(f)
        elif config_dict:   config = config_dict
        else:   raise ValueError("No config")

        cfg = config['data']
        self.T, self.phi, self.sigma = cfg['T'], cfg['phi'], cfg['sigma']
        sigma2_Y = cfg.get('sigma2_Y')
        if sigma2_Y is None:
            std_y = cfg.get('std_Y', 1.0)
            sigma2_Y = float(std_y) ** 2
        self.sigma2_Y = float(sigma2_Y)
        self.std_Y = float(np.sqrt(self.sigma2_Y))
        self.Sigma_0 = self.sigma**2 / (1 - self.phi**2)
        self.typ = 'data'

        if abs(self.phi) >= 1.0: raise ValueError("|phi| < 1 required") # Check


    def _kf_filter(self, y_obs, mask, T):

        # set Mask
        if mask is None:
            M_set = set(range(len(y_obs)))
        else:
            mask_arr = np.asarray(mask)
            M_set = set(np.where(mask_arr)[0].tolist()) if mask_arr.dtype == bool else set(mask_arr.tolist())

        y_M = np.asarray(y_obs).ravel()

        if len(y_M) != len(M_set):  raise ValueError(f"y_obs length {len(y_M)} != mask size {len(M_set)}") # Check

        M_list = sorted(M_set)
        y_dict = {t: y_M[i] for i, t in enumerate(M_list)}

        # ---------------- Kalman filter ----------------  
        m_filt, P_filt = np.zeros(T), np.zeros(T)
        m_pred, P_pred = 0.0, self.Sigma_0

        for t in range(T):
            if t in M_set:
                # with observation: update
                S = P_pred + self.sigma2_Y
                K = P_pred / S
                v = y_dict[t] - m_pred

                m_filt[t] = m_pred + K * v
                P_filt[t] = (1.0 - K) * P_pred
            else:
                # wo observation: skip update
                m_filt[t] = m_pred
                P_filt[t] = P_pred

            # predict next
            m_pred = self.phi * m_filt[t]
            P_pred = self.phi**2 * P_filt[t] + self.sigma**2

        return m_filt, P_filt



    def _rts_smooth(self, m_filt, P_filt):

        # ---------------- RTS smoother ----------------
        T = len(m_filt)
        m_s, P_s, J = np.zeros(T), np.zeros(T), np.zeros(T-1)

        m_s[-1], P_s[-1] = m_filt[-1], P_filt[-1]

        for t in range(T-2, -1, -1):
            # back-smooth
            P_pred_next = self.phi**2 * P_filt[t] + self.sigma**2

            J[t] = P_filt[t] * self.phi / P_pred_next

            m_s[t] = m_filt[t] + J[t] * (m_s[t+1] - self.phi * m_filt[t])
            P_s[t] = P_filt[t] + J[t]**2 * (P_s[t+1] - P_pred_next)

        return m_s, P_s, J


    def _build_cov_matrix(self, P_s, J):

        # Σ_t,t = P_s[t]
        T = len(P_s)
        Cov = np.diag(P_s) 

        # Upper diagonal, Σ_t,t+1 = J[t] P_s[t+1]
        for t in range(T - 1):
            Cov[t, t + 1] = J[t] * P_s[t + 1]

        # Recursive fill, Σ_i,j = J[i] Σ_{i+1,j}  (i < j, recursive)
        for i in range(T - 2):
            for j in range(i + 2, T):
                Cov[i, j] = J[i] * Cov[i + 1, j]

        # Symmetrize
        Cov = Cov + Cov.T - np.diag(np.diag(Cov))

        return Cov



    def posterior(self, y_given, T, N=20, mask=None, verbose=0):
        """
        Sample p(θ_1:T | y_M)
        """
        Y_arr = y_given.detach().cpu().numpy().ravel() if isinstance(y_given, torch.Tensor) else np.asarray(y_given).ravel()

        # set Mmask
        if mask is None:
            M_idx = np.arange(len(Y_arr))
        else:
            mask_arr = np.asarray(mask)
            M_idx = np.where(mask_arr)[0] if mask_arr.dtype == bool else mask_arr

        # prior θ ~ N(0, Σ_0 ϕ^|s-u|)
        if len(M_idx) == 0:
            mu_theta = np.zeros(T)
            idx = np.arange(T)
            Cov_theta = self.Sigma_0 * (self.phi ** np.abs(idx[:, None] - idx[None, :]))

        # ---------------- KF + RTS ----------------  
        else:
            m_filt, P_filt = self._kf_filter(Y_arr, mask, T)
            m_s, P_s, J = self._rts_smooth(m_filt, P_filt)

            mu_theta = m_s
            Cov_theta = self._build_cov_matrix(P_s, J)

        # Sample θ ~ N(·, ·)
        ridge = 1e-8 * np.eye(T)
        Cov_theta_stable = Cov_theta + ridge
        theta_samples = np.random.multivariate_normal(mu_theta, Cov_theta_stable, N)
        mu_samples = theta_samples
        mu_std = mu_samples.std(axis=0, ddof=0)

        # Sample y ~ N(θ, (σ_Y)^2)
        y_samples = np.random.normal(theta_samples, self.std_Y, theta_samples.shape)

        return {
            'z_samples': theta_samples,
            'z_mean': mu_theta,
            'z_std': np.sqrt(np.diag(Cov_theta)),
            'mu_samples': mu_samples,
            'mu_std': mu_std,
            'x_sigma': np.full((T, 1), self.std_Y),
            'x_samples': y_samples[:, :, None],
            'mean_samples': mu_theta.reshape(-1, 1),
            'var_samples': np.diag(Cov_theta).reshape(-1, 1),
        }
    
    
    def sample_z_t(self, y_obs, t_now, mask=None, n_samples=1):

        # set Mask
        if mask is None:
            M_list = list(range(len(y_obs)))
        else:
            mask_arr = np.asarray(mask)
            M_list = np.where(mask_arr)[0].tolist() if mask_arr.dtype == bool else mask_arr.tolist()

        y_arr = np.asarray(y_obs).ravel()
        if len(y_arr) != len(M_list):   raise ValueError(f"y_obs length {len(y_arr)} != mask size {len(M_list)}")

        y_dict = {t: y_arr[i] for i, t in enumerate(M_list)}

        # ---------------- only KF to t ----------------  
        m_pred, P_pred = 0.0, self.Sigma_0

        for t in range(t_now + 1):
            if t in y_dict:
                S = P_pred + self.sigma2_Y
                K = P_pred / S

                m_filt = m_pred + K * (y_dict[t] - m_pred)
                P_filt = (1.0 - K) * P_pred
            else:
                m_filt, P_filt = m_pred, P_pred

            if t == t_now:
                break

            m_pred = self.phi * m_filt
            P_pred = self.phi**2 * P_filt + self.sigma**2


        mean, var = m_filt, P_filt
        samples = np.random.normal(mean, np.sqrt(var), n_samples)
        return samples.reshape(-1, 1)
