import json
import numpy as np

from .rbf import GP_ts


class GP_add_ts(GP_ts):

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
        self.tau1 = data_cfg["tau1"]
        self.tau2 = data_cfg["tau2"]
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
        diff = t1[:, None] - t2[None, :]
        k1 = (self.sigma_f ** 2) * np.exp(-0.5 * diff ** 2 / (self.tau1 ** 2))
        k2 = (self.sigma_f ** 2) * np.exp(-0.5 * diff ** 2 / (self.tau2 ** 2))
        return k1 + k2
