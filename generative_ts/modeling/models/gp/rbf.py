import json
import numpy as np
import torch
from generative_ts.modeling.models.base import BanditPosteriorModel


class GP_ts(BanditPosteriorModel):

    def __init__(self, config_path=None, config_dict=None):
        if config_path is not None:
            with open(config_path, "r") as f:   config = json.load(f)
        elif config_dict is not None:   config = config_dict
        else:   raise ValueError("No config provided")

        data_cfg = config["data"]
        self.T = data_cfg["T"]
        self.tau = data_cfg["tau"]
        self.v = data_cfg["v"]
        sigma2_Y = data_cfg.get("sigma2_Y")
        if sigma2_Y is None:
            std_y = data_cfg.get("std_Y", 1.0)
            sigma2_Y = float(std_y) ** 2
        self.sigma2_Y = float(sigma2_Y)
        self.sigma_Y = float(np.sqrt(self.sigma2_Y))
        self.sigma_f = data_cfg["sigma_f"]
        self.typ = 'data'
        self._obs_cache = {}
        self._static_cache = {}

    def _kernel(self, t1, t2=None):
        t1 = np.atleast_1d(t1).astype(float)
        t2 = t1 if t2 is None else np.atleast_1d(t2).astype(float)
        diff = t1[:, None] - t2[None, :]
        return (self.sigma_f ** 2) * np.exp(-0.5 * diff ** 2 / (self.tau ** 2))

    @staticmethod
    def _chol_psd(mat, jitter=1e-8, max_tries=8):
        eye = np.eye(mat.shape[0], dtype=float)
        for i in range(max_tries):
            try:
                return np.linalg.cholesky(mat + (jitter * (10 ** i)) * eye)
            except np.linalg.LinAlgError:
                pass
        raise np.linalg.LinAlgError("Cholesky failed")

    def reset_kernel(self, cache_key=None):
        if cache_key is None:
            self._obs_cache = {}
        else:
            self._obs_cache.pop(cache_key, None)

    def _get_static_kernel(self, T):
        T = int(T)
        hit = self._static_cache.get(T)
        if hit is not None:
            return hit
        idx = np.arange(T, dtype=int)
        K = self._kernel(idx) + (self.v ** 2) * np.ones((T, T))
        C = K + self.sigma2_Y * np.eye(T)
        slot = {
            "idx": idx,
            "y": None,
            "K": K,
            "C": C,
            "L": self._chol_psd(C),
        }
        self._static_cache[T] = slot
        return slot

    def _update_local_kernel(self, cache_key, idx, y):
        key = "__default__" if cache_key is None else cache_key
        slot = self._obs_cache.get(
            key,
            {
                "idx": np.array([], dtype=int),
                "y": np.array([], dtype=float),
                "K": None,
                "C": None,
                "L": None,
            },
        )
        i_old, y_old, L_old = slot["idx"], slot["y"], slot["L"]

        if idx.size == 0:
            slot = {
                "idx": idx,
                "y": y,
                "K": np.zeros((0, 0)),
                "C": np.zeros((0, 0)),
                "L": None,
            }
            self._obs_cache[key] = slot
            return slot

        keep_prefix = (
            i_old.size <= idx.size
            and np.array_equal(i_old, idx[: i_old.size])
            and np.array_equal(y_old, y[: i_old.size])
            and L_old is not None
        )
        if not keep_prefix:
            K = self._kernel(idx) + (self.v ** 2) * np.ones((idx.size, idx.size))
            C = K + self.sigma2_Y * np.eye(idx.size)
            slot = {
                "idx": idx.copy(),
                "y": y.copy(),
                "K": K,
                "C": C,
                "L": self._chol_psd(C),
            }
            self._obs_cache[key] = slot
            return slot

        if idx.size > i_old.size:
            i_new, y_new = i_old.copy(), y_old.copy()
            L_new = L_old.copy()
            for t_new, y_t in zip(idx[i_old.size :], y[i_old.size :]):
                if i_new.size == 0:
                    k_nn = float(
                        self._kernel([t_new], [t_new])[0, 0]
                        + self.v ** 2
                        + self.sigma2_Y
                    )
                    i_new = np.array([t_new], dtype=int)
                    y_new = np.array([y_t], dtype=float)
                    L_new = np.array([[np.sqrt(max(k_nn, 1e-12))]], dtype=float)
                    continue
                k_col = self._kernel(i_new, [t_new]).reshape(-1) + self.v ** 2
                k_nn = float(
                    self._kernel([t_new], [t_new])[0, 0]
                    + self.v ** 2
                    + self.sigma2_Y
                )
                v = np.linalg.solve(L_new, k_col)
                diag = k_nn - float(v @ v)
                if diag <= 1e-12:
                    i_new = np.append(i_new, t_new)
                    y_new = np.append(y_new, y_t)
                    K = self._kernel(i_new) + (self.v ** 2) * np.ones(
                        (i_new.size, i_new.size)
                    )
                    C = K + self.sigma2_Y * np.eye(i_new.size)
                    L_new = self._chol_psd(C)
                    continue
                L_ext = np.zeros(
                    (i_new.size + 1, i_new.size + 1),
                    dtype=float,
                )
                L_ext[:-1, :-1] = L_new
                L_ext[-1, :-1] = v
                L_ext[-1, -1] = np.sqrt(diag)
                i_new = np.append(i_new, t_new)
                y_new = np.append(y_new, y_t)
                L_new = L_ext
            i_old, y_old, L_old = i_new, y_new, L_new

        K = self._kernel(i_old) + (self.v ** 2) * np.ones(
            (i_old.size, i_old.size)
        )
        C = K + self.sigma2_Y * np.eye(i_old.size)
        slot = {
            "idx": i_old,
            "y": y_old,
            "K": K,
            "C": C,
            "L": L_old,
        }
        self._obs_cache[key] = slot
        return slot

    def posterior(
        self,
        Y_given,
        T,
        N=20,
        mask=None,
        verbose=0,
        mode="static",
        cache_key=None,
        target_t=None,
    ):
        """Compute the exact GP posterior under arbitrary observed indices.

        The prior covariance is ``K_rbf + v^2 11^T`` and the observation
        covariance on an observed set M is ``C_MM = K_MM + sigma_y^2 I``.
        """
        _ = verbose
        y = (
            Y_given.detach().cpu().numpy().reshape(-1)
            if isinstance(Y_given, torch.Tensor)
            else np.asarray(Y_given).reshape(-1)
        )
        if mask is None:
            idx = np.arange(y.size, dtype=int)
        else:
            mask_arr = np.asarray(mask)
            idx = (
                np.where(mask_arr)[0]
                if mask_arr.dtype == bool
                else np.asarray(mask_arr, dtype=int)
            )
        if y.size != idx.size:
            raise ValueError(f"y_obs length {y.size} != mask size {idx.size}")

        T = int(T)
        if mode == "local":
            obs = self._update_local_kernel(cache_key, idx, y)
        else:
            static = self._get_static_kernel(T)
            if idx.size == T and np.array_equal(idx, static["idx"]):
                obs = {
                    "idx": idx,
                    "y": y,
                    "K": static["K"],
                    "C": static["C"],
                    "L": static["L"],
                }
            elif idx.size == 0:
                obs = {
                    "idx": idx,
                    "y": y,
                    "K": np.zeros((0, 0)),
                    "C": np.zeros((0, 0)),
                    "L": None,
                }
            else:
                K = static["K"][np.ix_(idx, idx)]
                C = K + self.sigma2_Y * np.eye(idx.size)
                obs = {
                    "idx": idx,
                    "y": y,
                    "K": K,
                    "C": C,
                    "L": self._chol_psd(C),
                }

        if target_t is not None:
            t = int(target_t)
            k_tt = float(self._kernel([t], [t])[0, 0] + self.v ** 2)
            if obs["idx"].size == 0:
                return {"z_mean_t": 0.0, "z_var_t": k_tt}
            k_tM = self._kernel([t], obs["idx"]).reshape(-1) + self.v ** 2
            alpha = np.linalg.solve(
                obs["L"].T,
                np.linalg.solve(obs["L"], obs["y"]),
            )
            solved = np.linalg.solve(obs["L"], k_tM)
            return {
                "z_mean_t": float(k_tM @ alpha),
                "z_var_t": max(float(k_tt - solved @ solved), 1e-12),
            }

        K_TT = self._get_static_kernel(T)["K"]
        if obs["idx"].size == 0:
            theta_mean = np.zeros(T, dtype=float)
            theta_cov = K_TT.copy()
        else:
            K_TM = K_TT[:, obs["idx"]]
            alpha = np.linalg.solve(
                obs["L"].T,
                np.linalg.solve(obs["L"], obs["y"]),
            )
            theta_mean = (K_TM @ alpha.reshape(-1, 1)).ravel()
            solved = np.linalg.solve(obs["L"], K_TM.T)
            theta_cov = K_TT - solved.T @ solved

        theta_cov = 0.5 * (theta_cov + theta_cov.T)
        z_std = np.sqrt(np.clip(np.diag(theta_cov), 1e-12, None))
        if N is None or int(N) <= 0:
            theta_samples = np.zeros((0, T), dtype=float)
            y_samples = np.zeros((0, T), dtype=float)
            mu_std = np.zeros(T, dtype=float)
        else:
            theta_samples = np.random.multivariate_normal(
                theta_mean,
                theta_cov,
                int(N),
            )
            y_samples = np.random.normal(
                theta_samples,
                self.sigma_Y,
                theta_samples.shape,
            )
            mu_std = theta_samples.std(axis=0, ddof=0)

        return {
            "z_mean": theta_mean,
            "z_std": z_std,
            "z_cov": theta_cov,
            "z_samples": theta_samples,
            "mu_samples": theta_samples,
            "mu_std": mu_std,
            "x_sigma": np.full((T, 1), self.sigma_Y),
            "x_samples": y_samples[:, :, None],
            "mean_samples": theta_mean.reshape(-1, 1),
            "var_samples": np.diag(theta_cov).reshape(-1, 1),
        }

    def sample_z_t(
        self,
        Y_given,
        t_now,
        mask=None,
        n_samples=1,
        mode="static",
        cache_key=None,
    ):
        post_t = self.posterior(
            Y_given,
            T=t_now + 1,
            N=0,
            mask=mask,
            mode=mode,
            cache_key=cache_key,
            target_t=t_now,
        )
        mean_t = float(post_t["z_mean_t"])
        var_t = float(post_t["z_var_t"])
        ns = int(n_samples)
        sigma_t = float(np.sqrt(var_t))
        return {
            "z": np.random.normal(mean_t, sigma_t, ns).reshape(-1, 1),
            "mu": np.full((ns, 1), mean_t, dtype=float),
            "sigma": np.full((ns, 1), sigma_t, dtype=float),
        }

    def log_likelihood(self, Y, mean=None, mask=None, jitter=1e-8):
        y = np.asarray(Y).reshape(-1)

        if mask is None:
            idx = np.arange(len(y))
        else:
            mask_arr = np.asarray(mask)
            idx = np.where(mask_arr)[0] if mask_arr.dtype == bool else mask_arr
            if len(y) != len(idx):
                raise ValueError(f"y_obs length {len(y)} != mask size {len(idx)}")

        if mean is None:
            m = np.zeros_like(y, dtype=float)
        else:
            m_arr = np.asarray(mean).reshape(-1)
            if len(m_arr) == len(y):
                m = m_arr
            elif len(m_arr) > int(np.max(idx)):
                m = m_arr[idx]
            else:
                raise ValueError("mean length must match y_obs or full horizon")

        t = idx.astype(float)
        n = len(y)

        K = self._kernel(t)
        C = K + (self.v ** 2) * np.ones((n, n)) + self.sigma2_Y * np.eye(n)

        eye = np.eye(n)
        for i in range(6):
            try:
                L = np.linalg.cholesky(C + (jitter * (10 ** i)) * eye)
                break
            except np.linalg.LinAlgError:
                L = None
        if L is None:
            raise np.linalg.LinAlgError("Cholesky failed in log_likelihood")

        z = np.linalg.solve(L, y - m)
        alpha = np.linalg.solve(L.T, z)
        logdet = 2.0 * np.sum(np.log(np.diag(L)))
        return float(-0.5 * ((y - m) @ alpha + logdet + n * np.log(2 * np.pi)))
