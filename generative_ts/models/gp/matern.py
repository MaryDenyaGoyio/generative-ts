import json
import numpy as np

from .rbf import GP_ts


class GP_matern_ts(GP_ts):

    def __init__(self, config_path=None, config_dict=None):
        if config_path is not None:
            with open(config_path, "r") as f:
                config = json.load(f)
        elif config_dict is not None:
            config = config_dict
        else:
            raise ValueError("No config provided")

        data_cfg = config["data"]
        self.T = data_cfg["T"]
        self.tau = data_cfg["tau"]
        self.beta = data_cfg["beta"]
        self.v = data_cfg["v"]
        sigma2_Y = data_cfg.get("sigma2_Y")
        if sigma2_Y is None:
            std_y = data_cfg.get("std_Y", 1.0)
            sigma2_Y = float(std_y) ** 2
        self.sigma2_Y = float(sigma2_Y)
        self.sigma_Y = float(np.sqrt(self.sigma2_Y))
        self.sigma_f = data_cfg["sigma_f"]
        self.typ = "data"
        self._obs_cache = {}
        self._static_cache = {}

    def _kernel(self, t1, t2=None):
        t1 = np.atleast_1d(t1).astype(float)
        t2 = t1 if t2 is None else np.atleast_1d(t2).astype(float)
        r = np.abs(t1[:, None] - t2[None, :]).astype(float)
        tau = float(self.tau)
        beta = float(self.beta)
        if np.isclose(beta, 0.5):
            base = np.exp(-r / tau)
        elif np.isclose(beta, 1.5):
            s = np.sqrt(3.0) * r / tau
            base = (1.0 + s) * np.exp(-s)
        elif np.isclose(beta, 2.5):
            s = np.sqrt(5.0) * r / tau
            base = (1.0 + s + (s ** 2) / 3.0) * np.exp(-s)
        else:
            raise ValueError(f"Unsupported Matern beta={self.beta}; expected one of 0.5, 1.5, 2.5")
        return (self.sigma_f ** 2) * base
