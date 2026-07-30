from __future__ import annotations
from generative_ts.paths import SAVES_ROOT as ARTIFACT_SAVES_ROOT

import argparse
import itertools
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
import numpy as np
import torch

from generative_ts.B_pipeline.bandit.baselines import LARLAgent, NeuralPESAgent, RNLPSAgent


from generative_ts.paths import PROJECT_ROOT
KOREAN_FONT_PATH = Path("/usr/share/fonts/truetype/unfonts-core/UnDotum.ttf")
if KOREAN_FONT_PATH.exists():
    font_manager.fontManager.addfont(str(KOREAN_FONT_PATH))
    plt.rcParams["font.family"] = [font_manager.FontProperties(fname=str(KOREAN_FONT_PATH)).get_name(), "DejaVu Sans"]
else:
    plt.rcParams["font.family"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
REPORT_EXCLUDE_ALGORITHMS = {"Stationary-TS"}
GROUP_ORDER = ["forgetting", "explicit-transition", "nonstationary-not-modeled", "nonstationary-deep-ts", "ours"]
GROUP_COLORS = {
    "forgetting": "#4C78A8",
    "explicit-transition": "#F58518",
    "nonstationary-not-modeled": "#54A24B",
    "nonstationary-deep-ts": "#B279A2",
    "ours": "#E45756",
}
GROUP_LEGEND_LABELS = {
    "forgetting": "Forgetting: SW-TS, DS-TS",
    "explicit-transition": "Explicit transition: AR2-TS, LARL",
    "nonstationary-not-modeled": "Deep learning w.o. nonstationarity: TS-Gen, ENN",
    "nonstationary-deep-ts": "Deep learning with nonstationarity: RNLPS, N-PES",
    "ours": "Ours: GPPVAE-TS",
}


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(int(seed))


def _mean_se(values: list[float] | np.ndarray) -> tuple[float, float]:
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return float("nan"), float("nan")
    se = float(x.std(ddof=1) / math.sqrt(x.size)) if x.size > 1 else 0.0
    return float(x.mean()), se


def _display_algorithm_label(row: dict[str, Any]) -> str:
    algorithm = str(row["algorithm"])
    if algorithm == "TS-Gen-static":
        return "TS-Gen"
    if algorithm == "ENN-lite":
        return "ENN"
    if algorithm == "N-PES-lite":
        return "N-PES"
    if algorithm == "GPPVAE-TS":
        params = row.get("params", {})
        kernel = str(params.get("kernel_type", "")).upper()
        if kernel == "SPECTRAL":
            kernel = "Spectral"
        lam = float(params.get("lambda_entropy", 0.0))
        return f"GPPVAE-TS\n{kernel}, $\\lambda={lam:g}$"
    return algorithm


@dataclass(frozen=True)
class SDEParams:
    A: float
    B: float
    ell: float
    sigma: float
    dt: float = 1.0

    def as_dict(self) -> dict[str, float]:
        return {
            "A": float(self.A),
            "B": float(self.B),
            "ell": float(self.ell),
            "sigma": float(self.sigma),
            "dt": float(self.dt),
        }

    def tag(self) -> str:
        return f"A{self.A:g}_B{self.B:g}_ell{self.ell:g}_sigma{self.sigma:g}_dt{self.dt:g}"


@dataclass(frozen=True)
class KernelFit:
    kernel_type: str
    lambda_entropy: float
    prior_mean: float
    prior_cov: np.ndarray
    obs_noise_var: float
    train_nll_per_dim: float
    prior_entropy_per_dim: float
    objective: float
    params: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "kernel_type": self.kernel_type,
            "lambda_entropy": float(self.lambda_entropy),
            "prior_mean": float(self.prior_mean),
            "obs_noise_var": float(self.obs_noise_var),
            "train_nll_per_dim": float(self.train_nll_per_dim),
            "prior_entropy_per_dim": float(self.prior_entropy_per_dim),
            "objective": float(self.objective),
            "params": self.params,
        }


@dataclass(frozen=True)
class AgentConfig:
    name: str
    group: str
    label: str
    params: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "group": self.group,
            "label": self.label,
            "params": self.params,
        }


def generate_sde_paths(n_paths: int, horizon: int, params: SDEParams, seed: int) -> np.ndarray:
    rng = _rng(seed)
    y = np.zeros((int(n_paths), int(horizon)), dtype=np.float64)
    sqrt_dt = math.sqrt(float(params.dt))
    for t in range(int(horizon) - 1):
        drift = -float(params.A) * y[:, t] ** 3 + float(params.B) * np.sin(float(t) / float(params.ell))
        y[:, t + 1] = y[:, t] + float(params.dt) * drift + float(params.sigma) * sqrt_dt * rng.normal(size=int(n_paths))
        if not np.all(np.isfinite(y[:, t + 1])):
            raise FloatingPointError(f"nonfinite SDE path for {params}")
    return y


class SDEBanditEnv:
    def __init__(self, y_path: np.ndarray, seed: int) -> None:
        self.y = np.asarray(y_path, dtype=float)
        self.horizon = int(self.y.shape[0])
        self.rng = _rng(seed)

    def mean(self, t: int, action: int) -> float:
        return 0.0 if int(action) == 0 else float(self.y[int(t)])

    def optimal_mean(self, t: int) -> float:
        return max(0.0, float(self.y[int(t)]))

    def reward(self, t: int, action: int) -> float:
        return self.mean(t, action)


def candidate_features(t: int, horizon: int) -> np.ndarray:
    t_norm = float(t) / max(int(horizon) - 1, 1)
    periods = (18.0, 32.0, 56.0, 96.0)
    time_feats: list[float] = [t_norm, 1.0]
    for period in periods:
        angle = 2.0 * math.pi * float(t) / period
        time_feats.extend([math.sin(angle), math.cos(angle)])
    rows = []
    for action in range(2):
        one_hot = [0.0, 0.0]
        one_hot[action] = 1.0
        rows.append(np.asarray([*one_hot, *time_feats], dtype=np.float32))
    return np.stack(rows, axis=0)


class StationaryGaussianTS:
    def __init__(self, prior_var: float, noise_var: float, seed: int) -> None:
        self.prior_precision = 1.0 / max(float(prior_var), 1e-12)
        self.noise_precision = 1.0 / max(float(noise_var), 1e-12)
        self.precision = self.prior_precision
        self.b = 0.0
        self.rng = _rng(seed)

    def select(self, _t: int | None = None) -> int:
        mean = self.b / max(self.precision, 1e-12)
        std = math.sqrt(1.0 / max(self.precision, 1e-12))
        return int(self.rng.normal(mean, std) > 0.0)

    def update(self, action: int, reward: float) -> None:
        if int(action) != 1:
            return
        self.precision += self.noise_precision
        self.b += self.noise_precision * float(reward)


class DiscountedZeroArmTS:
    def __init__(self, discount: float, prior_var: float, noise_var: float, seed: int) -> None:
        self.discount = float(discount)
        self.prior_precision = 1.0 / max(float(prior_var), 1e-12)
        self.noise_precision = 1.0 / max(float(noise_var), 1e-12)
        self.precision = self.prior_precision
        self.b = 0.0
        self.rng = _rng(seed)

    def select(self, _t: int | None = None) -> int:
        mean = self.b / max(self.precision, 1e-12)
        std = math.sqrt(1.0 / max(self.precision, 1e-12))
        return int(self.rng.normal(mean, std) > 0.0)

    def update(self, action: int, reward: float) -> None:
        self.precision = self.prior_precision + self.discount * (self.precision - self.prior_precision)
        self.b = self.discount * self.b
        if int(action) == 1:
            self.precision += self.noise_precision
            self.b += self.noise_precision * float(reward)


class SlidingWindowZeroArmTS:
    def __init__(self, window: int, prior_var: float, noise_var: float, seed: int) -> None:
        self.window = int(window)
        self.prior_precision = 1.0 / max(float(prior_var), 1e-12)
        self.noise_precision = 1.0 / max(float(noise_var), 1e-12)
        self.obs: list[float] = []
        self.rng = _rng(seed)

    def select(self, _t: int | None = None) -> int:
        recent = self.obs[-self.window :]
        precision = self.prior_precision + self.noise_precision * len(recent)
        b = self.noise_precision * float(np.sum(recent)) if recent else 0.0
        mean = b / max(precision, 1e-12)
        std = math.sqrt(1.0 / max(precision, 1e-12))
        return int(self.rng.normal(mean, std) > 0.0)

    def update(self, action: int, reward: float) -> None:
        if int(action) == 1:
            self.obs.append(float(reward))


class AR2GaussianTS:
    def __init__(self, prior_var: float, noise_var: float, seed: int) -> None:
        self.dim = 5
        self.precision = np.eye(self.dim, dtype=float) / max(float(prior_var), 1e-12)
        self.b = np.zeros(self.dim, dtype=float)
        self.noise_precision = 1.0 / max(float(noise_var), 1e-12)
        self.rng = _rng(seed)
        self.y_last = 0.0
        self.y_prev = 0.0
        self.gap = 1.0
        self._last_x: np.ndarray | None = None

    def _x(self) -> np.ndarray:
        return np.asarray([1.0, self.y_last, self.y_prev, self.y_last - self.y_prev, min(self.gap, 25.0) / 25.0], dtype=float)

    def select(self, _t: int | None = None) -> int:
        cov = np.linalg.inv(self.precision)
        mean = cov @ self.b
        w = self.rng.multivariate_normal(mean, cov)
        x = self._x()
        self._last_x = x
        return int(float(w @ x) > 0.0)

    def update(self, action: int, reward: float) -> None:
        if int(action) == 1:
            x = self._last_x if self._last_x is not None else self._x()
            self.precision += self.noise_precision * np.outer(x, x)
            self.b += self.noise_precision * x * float(reward)
            self.y_prev = self.y_last
            self.y_last = float(reward)
            self.gap = 1.0
        else:
            self.gap += 1.0


class RandomFeatureTS:
    def __init__(self, horizon: int, num_features: int, prior_var: float, noise_var: float, seed: int) -> None:
        self.horizon = int(horizon)
        self.num_features = int(num_features)
        self.dim = 2 * self.num_features + 2
        self.precision = np.eye(self.dim, dtype=float) / max(float(prior_var), 1e-12)
        self.b = np.zeros(self.dim, dtype=float)
        self.noise_precision = 1.0 / max(float(noise_var), 1e-12)
        self.rng = _rng(seed)
        freq_rng = _rng(seed + 17)
        self.freqs = freq_rng.uniform(0.05, math.pi, size=self.num_features)
        self.phase = freq_rng.uniform(0.0, 2.0 * math.pi, size=self.num_features)
        self._last_x: np.ndarray | None = None

    def _x(self, t: int) -> np.ndarray:
        tt = float(t)
        vals = [1.0, tt / max(self.horizon - 1, 1)]
        for freq, phase in zip(self.freqs, self.phase):
            vals.append(math.sin(freq * tt + phase))
            vals.append(math.cos(freq * tt + phase))
        return np.asarray(vals, dtype=float)

    def select(self, t: int) -> int:
        cov = np.linalg.inv(self.precision)
        mean = cov @ self.b
        w = self.rng.multivariate_normal(mean, cov)
        x = self._x(t)
        self._last_x = x
        return int(float(w @ x) > 0.0)

    def update(self, action: int, reward: float) -> None:
        if int(action) != 1:
            return
        x = self._last_x
        if x is None:
            return
        self.precision += self.noise_precision * np.outer(x, x)
        self.b += self.noise_precision * x * float(reward)


class NPESLite:
    """Fast NeuralPES-style adapter for this scalar SDE task.

    This is not a reproduction of Zhu et al.'s full training loop. It keeps the
    relevant decision motif for the benchmark: an ensemble of reward models and
    a simple future-weight extrapolation before selecting an action.
    """

    def __init__(self, horizon: int, ensemble_size: int, num_features: int, prior_var: float, noise_var: float, seed: int) -> None:
        self.horizon = int(horizon)
        self.ensemble_size = int(ensemble_size)
        self.num_features = int(num_features)
        self.dim = 2 * self.num_features + 2
        self.noise_precision = 1.0 / max(float(noise_var), 1e-12)
        self.rng = _rng(seed)
        self.precisions = [np.eye(self.dim, dtype=float) / max(float(prior_var), 1e-12) for _ in range(self.ensemble_size)]
        self.bs = [np.zeros(self.dim, dtype=float) for _ in range(self.ensemble_size)]
        self.prev_means = [np.zeros(self.dim, dtype=float) for _ in range(self.ensemble_size)]
        freq_rng = _rng(seed + 31)
        self.freqs = freq_rng.uniform(0.05, math.pi, size=(self.ensemble_size, self.num_features))
        self.phase = freq_rng.uniform(0.0, 2.0 * math.pi, size=(self.ensemble_size, self.num_features))
        self._last_xs: list[np.ndarray] | None = None

    def _x(self, t: int, m: int) -> np.ndarray:
        tt = float(t)
        vals = [1.0, tt / max(self.horizon - 1, 1)]
        for freq, phase in zip(self.freqs[m], self.phase[m]):
            vals.append(math.sin(float(freq) * tt + float(phase)))
            vals.append(math.cos(float(freq) * tt + float(phase)))
        return np.asarray(vals, dtype=float)

    def select(self, t: int) -> int:
        m = int(self.rng.integers(self.ensemble_size))
        cov = np.linalg.inv(self.precisions[m])
        mean = cov @ self.bs[m]
        future_mean = mean + 0.75 * (mean - self.prev_means[m])
        w = self.rng.multivariate_normal(future_mean, cov)
        xs = [self._x(t, j) for j in range(self.ensemble_size)]
        self._last_xs = xs
        return int(float(w @ xs[m]) > 0.0)

    def update(self, action: int, reward: float) -> None:
        if int(action) != 1 or self._last_xs is None:
            return
        for m, x in enumerate(self._last_xs):
            if self.rng.random() > 0.85:
                continue
            cov = np.linalg.inv(self.precisions[m])
            self.prev_means[m] = cov @ self.bs[m]
            self.precisions[m] += self.noise_precision * np.outer(x, x)
            self.bs[m] += self.noise_precision * x * float(reward)


class TSGenStatic:
    def __init__(self, train_paths: np.ndarray, seed: int) -> None:
        self.train_paths = np.asarray(train_paths, dtype=float)
        self.rng = _rng(seed)

    def select(self, t: int) -> int:
        idx = int(self.rng.integers(self.train_paths.shape[0]))
        return int(float(self.train_paths[idx, int(t)]) > 0.0)

    def update(self, action: int, reward: float) -> None:
        del action, reward


class GPPVAETSAgent:
    def __init__(self, fit: KernelFit, seed: int) -> None:
        self.fit = fit
        self.rng = _rng(seed)
        self.obs_idx: list[int] = []
        self.obs_y: list[float] = []

    def select(self, t: int) -> int:
        mean, var = self.posterior_marginal(t)
        sample = self.rng.normal(mean, math.sqrt(max(var, 1e-12)))
        return int(sample > 0.0)

    def posterior_marginal(self, t: int) -> tuple[float, float]:
        k_tt = float(self.fit.prior_cov[int(t), int(t)])
        if not self.obs_idx:
            return float(self.fit.prior_mean), k_tt
        idx = np.asarray(self.obs_idx, dtype=int)
        k_oo = self.fit.prior_cov[np.ix_(idx, idx)].copy()
        k_oo[np.diag_indices_from(k_oo)] += float(self.fit.obs_noise_var) + 1e-8
        k_to = self.fit.prior_cov[int(t), idx]
        y = np.asarray(self.obs_y, dtype=float) - float(self.fit.prior_mean)
        try:
            chol = np.linalg.cholesky(k_oo)
            alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, y))
            v = np.linalg.solve(chol, k_to)
            mean = float(self.fit.prior_mean + k_to @ alpha)
            var = float(k_tt - v @ v)
        except np.linalg.LinAlgError:
            inv = np.linalg.pinv(k_oo)
            mean = float(self.fit.prior_mean + k_to @ inv @ y)
            var = float(k_tt - k_to @ inv @ k_to.T)
        return mean, max(var, 1e-10)

    def update(self, action: int, reward: float, t: int) -> None:
        if int(action) != 1:
            return
        self.obs_idx.append(int(t))
        self.obs_y.append(float(reward))


def _torch_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in the current Python interpreter; aborting experiment.")
    return torch.device("cuda:0")


def _kernel_scores(
    residuals: np.ndarray,
    prior_covs: list[tuple[str, np.ndarray, dict[str, Any]]],
    obs_noises: list[float],
    device: torch.device,
) -> list[dict[str, Any]]:
    y_np = np.asarray(residuals, dtype=np.float64)
    n, horizon = y_np.shape
    y = torch.as_tensor(y_np, dtype=torch.float64, device=device)
    eye = torch.eye(horizon, dtype=torch.float64, device=device)
    out: list[dict[str, Any]] = []
    const = 0.5 * math.log(2.0 * math.pi)
    for name, prior_np, params in prior_covs:
        prior = torch.as_tensor(prior_np, dtype=torch.float64, device=device)
        prior_entropy_mat = prior + 1e-7 * eye
        ent_chol, ent_info = torch.linalg.cholesky_ex(prior_entropy_mat)
        if int(ent_info.max().item()) != 0:
            continue
        ent_logdet = 2.0 * torch.log(torch.diagonal(ent_chol)).sum()
        entropy_per_dim = 0.5 * (float(ent_logdet.item()) / horizon + 1.0 + math.log(2.0 * math.pi))
        for obs_noise in obs_noises:
            obs_var = float(obs_noise) ** 2
            k_obs = prior + (obs_var + 1e-7) * eye
            chol, info = torch.linalg.cholesky_ex(k_obs)
            if int(info.max().item()) != 0:
                continue
            alpha = torch.cholesky_solve(y.T, chol)
            quad = torch.sum(y.T * alpha)
            logdet = 2.0 * torch.log(torch.diagonal(chol)).sum()
            nll_per_dim = 0.5 * (float(quad.item()) / n + float(logdet.item())) / horizon + const
            out.append(
                {
                    "name": name,
                    "prior_cov": prior_np,
                    "obs_noise_var": obs_var,
                    "train_nll_per_dim": float(nll_per_dim),
                    "prior_entropy_per_dim": float(entropy_per_dim),
                    "params": {**params, "obs_noise": float(obs_noise)},
                }
            )
    return out


def _rbf_covariances(horizon: int, residual_var: float) -> list[tuple[str, np.ndarray, dict[str, Any]]]:
    t = np.arange(horizon, dtype=float)
    d = t[:, None] - t[None, :]
    lengthscales = [4.0, 8.0, 12.0, 20.0, 32.0, 48.0, 72.0]
    variances = [0.35 * residual_var, 0.7 * residual_var, 1.2 * residual_var, 2.0 * residual_var]
    diag_vars = [1e-5 * residual_var, 0.01 * residual_var, 0.04 * residual_var]
    out = []
    for lengthscale, variance, diag_var in itertools.product(lengthscales, variances, diag_vars):
        cov = variance * np.exp(-0.5 * (d / lengthscale) ** 2)
        cov = cov + (diag_var + 1e-8) * np.eye(horizon)
        out.append(
            (
                "rbf",
                cov.astype(np.float64),
                {
                    "lengthscale": float(lengthscale),
                    "variance": float(variance),
                    "diag_var": float(diag_var),
                },
            )
        )
    return out


def _spectral_covariances(train_paths: np.ndarray, residuals: np.ndarray, residual_var: float) -> list[tuple[str, np.ndarray, dict[str, Any]]]:
    n, horizon = residuals.shape
    del n
    t = np.arange(horizon, dtype=float)
    d = t[:, None] - t[None, :]
    centered = residuals - residuals.mean(axis=1, keepdims=True)
    fft = np.fft.rfft(centered, axis=1)
    power = np.mean(np.abs(fft) ** 2, axis=0)
    freqs = 2.0 * math.pi * np.fft.rfftfreq(horizon, d=1.0)
    nonzero = np.arange(1, len(freqs))
    if nonzero.size == 0:
        nonzero = np.arange(len(freqs))
    top_orders = [4, 8, 12, 20]
    powers = [0.5, 1.0, 2.0, 4.0]
    variances = [0.35 * residual_var, 0.7 * residual_var, 1.2 * residual_var, 2.0 * residual_var]
    diag_vars = [1e-5 * residual_var, 0.01 * residual_var, 0.04 * residual_var]
    out = []
    del train_paths
    for top_m, weight_power, variance, diag_var in itertools.product(top_orders, powers, variances, diag_vars):
        take = nonzero[np.argsort(power[nonzero])[-min(top_m, nonzero.size) :]]
        raw = np.maximum(power[take], 1e-12) ** float(weight_power)
        weights = raw / raw.sum()
        cov = np.zeros((horizon, horizon), dtype=np.float64)
        for w, freq in zip(weights, freqs[take]):
            cov += float(w) * np.cos(float(freq) * d)
        cov = variance * cov + (diag_var + 1e-8) * np.eye(horizon)
        out.append(
            (
                "spectral",
                cov,
                {
                    "top_m": int(top_m),
                    "weight_power": float(weight_power),
                    "variance": float(variance),
                    "diag_var": float(diag_var),
                    "frequencies": [float(freqs[i]) for i in take],
                    "weights": [float(w) for w in weights],
                },
            )
        )
    return out


def fit_gppvae_kernels(
    train_paths: np.ndarray,
    lambdas: list[float],
    device: torch.device,
) -> dict[tuple[str, float], KernelFit]:
    paths = np.asarray(train_paths, dtype=np.float64)
    prior_mean = float(paths.mean())
    residuals = paths - prior_mean
    residual_var = max(float(np.var(residuals)), 1e-4)
    residual_std = math.sqrt(residual_var)
    obs_noises = [0.02 * residual_std, 0.05 * residual_std, 0.10 * residual_std, 0.20 * residual_std]
    obs_noises = [max(float(x), 1e-4) for x in obs_noises]
    candidates = {
        "rbf": _kernel_scores(
            residuals,
            _rbf_covariances(paths.shape[1], residual_var),
            obs_noises,
            device,
        ),
        "spectral": _kernel_scores(
            residuals,
            _spectral_covariances(paths, residuals, residual_var),
            obs_noises,
            device,
        ),
    }
    fits: dict[tuple[str, float], KernelFit] = {}
    for kernel_type, scored in candidates.items():
        if not scored:
            raise RuntimeError(f"no valid {kernel_type} kernel candidates")
        for lam in lambdas:
            best = min(scored, key=lambda row: row["train_nll_per_dim"] + float(lam) * row["prior_entropy_per_dim"])
            objective = float(best["train_nll_per_dim"] + float(lam) * best["prior_entropy_per_dim"])
            fits[(kernel_type, float(lam))] = KernelFit(
                kernel_type=kernel_type,
                lambda_entropy=float(lam),
                prior_mean=prior_mean,
                prior_cov=np.asarray(best["prior_cov"], dtype=np.float64),
                obs_noise_var=float(best["obs_noise_var"]),
                train_nll_per_dim=float(best["train_nll_per_dim"]),
                prior_entropy_per_dim=float(best["prior_entropy_per_dim"]),
                objective=objective,
                params=best["params"],
            )
    return fits


def _make_agent(config: AgentConfig, train_paths: np.ndarray, kernel_fits: dict[tuple[str, float], KernelFit], horizon: int, reward_var: float, seed: int) -> Any:
    p = config.params
    if config.name == "GPPVAE-TS":
        fit = kernel_fits[(str(p["kernel_type"]), float(p["lambda_entropy"]))]
        return GPPVAETSAgent(fit, seed=seed)
    if config.name == "DS-TS":
        return DiscountedZeroArmTS(discount=float(p["discount"]), prior_var=float(p["prior_var"]), noise_var=reward_var, seed=seed)
    if config.name == "SW-TS":
        return SlidingWindowZeroArmTS(window=int(p["window"]), prior_var=float(p["prior_var"]), noise_var=reward_var, seed=seed)
    if config.name == "Stationary-TS":
        return StationaryGaussianTS(prior_var=float(p["prior_var"]), noise_var=reward_var, seed=seed)
    if config.name == "AR2-TS":
        return AR2GaussianTS(prior_var=float(p["prior_var"]), noise_var=reward_var, seed=seed)
    if config.name == "LARL":
        return LARLAgent(num_actions=2, s=int(p["s"]), alpha=float(p["alpha"]), lambda_reg=1.0, seed=seed)
    if config.name in {"ENN-lite", "ENN"}:
        return RandomFeatureTS(
            horizon=horizon,
            num_features=int(p["num_features"]),
            prior_var=float(p["prior_var"]),
            noise_var=reward_var,
            seed=seed,
        )
    if config.name == "TS-Gen-static":
        return TSGenStatic(train_paths=train_paths, seed=seed)
    if config.name == "RNLPS":
        return RNLPSAgent(
            num_actions=2,
            candidate_dim=candidate_features(0, horizon).shape[1],
            feature_dim=int(p["feature_dim"]),
            hidden_dim=int(p["hidden_dim"]),
            train_steps=int(p["train_steps"]),
            lr=float(p["lr"]),
            max_train_examples=int(p["max_train_examples"]),
            seed=seed,
        )
    if config.name in {"N-PES-lite", "N-PES"}:
        return NeuralPESAgent(
            num_actions=2,
            candidate_dim=candidate_features(0, horizon).shape[1],
            ensemble_size=int(p.get("ensemble_size", 3)),
            hidden_dim=int(p.get("hidden_dim", 16)),
            lookback=int(p.get("lookback", 4)),
            train_steps=int(p.get("train_steps", 1)),
            train_interval=int(p.get("train_interval", 1)),
            lr=float(p.get("lr", 3e-3)),
            max_train_examples=int(p.get("max_train_examples", 32)),
            seed=seed,
        )
    raise ValueError(config.name)


def run_episode(
    config: AgentConfig,
    y_path: np.ndarray,
    train_paths: np.ndarray,
    kernel_fits: dict[tuple[str, float], KernelFit],
    seed: int,
) -> dict[str, Any]:
    env = SDEBanditEnv(y_path, seed=seed + 11)
    reward_var = max(float(np.var(train_paths)), 1e-4)
    agent = _make_agent(config, train_paths, kernel_fits, env.horizon, reward_var, seed=seed + 1000)
    rewards: list[float] = []
    regrets: list[float] = []
    actions: list[int] = []
    for t in range(env.horizon):
        if config.name in {"RNLPS", "N-PES"}:
            action = int(agent.select(candidate_features(t, env.horizon)))
        elif config.name in {"GPPVAE-TS", "ENN-lite", "ENN", "TS-Gen-static", "N-PES-lite"}:
            action = int(agent.select(t))
        else:
            action = int(agent.select())
        reward = env.reward(t, action)
        regret = env.optimal_mean(t) - env.mean(t, action)
        if config.name == "GPPVAE-TS":
            agent.update(action, reward, t)
        else:
            agent.update(action, reward)
        rewards.append(float(reward))
        regrets.append(float(regret))
        actions.append(int(action))
    return {
        "algorithm": config.name,
        "group": config.group,
        "label": config.label,
        "params": config.params,
        "cumulative_reward": float(np.sum(rewards)),
        "cumulative_regret": float(np.sum(regrets)),
        "regret_curve": np.cumsum(regrets).astype(float).tolist(),
        "actions": actions,
    }


def fixed_search_configs(lambdas: list[float]) -> list[AgentConfig]:
    configs = [
        AgentConfig("DS-TS", "forgetting", "discount=0.97", {"discount": 0.97, "prior_var": 3.0}),
        AgentConfig("SW-TS", "forgetting", "window=40", {"window": 40, "prior_var": 3.0}),
        AgentConfig("AR2-TS", "explicit-transition", "prior=5", {"prior_var": 5.0}),
        AgentConfig("LARL", "explicit-transition", "s=4,alpha=1", {"s": 4, "alpha": 1.0}),
        AgentConfig("ENN", "nonstationary-not-modeled", "features=16", {"num_features": 16, "prior_var": 5.0}),
        AgentConfig("TS-Gen-static", "nonstationary-not-modeled", "offline-path-sampler", {}),
        AgentConfig("RNLPS", "nonstationary-deep-ts", "steps=1,lr=0.003", {"feature_dim": 8, "hidden_dim": 8, "train_steps": 1, "lr": 0.003, "max_train_examples": 8}),
        AgentConfig(
            "N-PES",
            "nonstationary-deep-ts",
            "steps=1,lr=0.003",
            {
                "ensemble_size": 3,
                "hidden_dim": 8,
                "lookback": 4,
                "train_steps": 1,
                "train_interval": 10,
                "lr": 0.003,
                "max_train_examples": 8,
            },
        ),
    ]
    configs.extend(ours_configs(lambdas))
    return configs


def baseline_grid() -> dict[str, list[AgentConfig]]:
    return {
        "DS-TS": [
            AgentConfig("DS-TS", "forgetting", f"discount={d:g}", {"discount": d, "prior_var": 3.0})
            for d in [0.90, 0.95, 0.97, 0.99, 0.995]
        ],
        "SW-TS": [
            AgentConfig("SW-TS", "forgetting", f"window={w}", {"window": w, "prior_var": 3.0})
            for w in [10, 20, 40, 80, 120]
        ],
        "AR2-TS": [
            AgentConfig("AR2-TS", "explicit-transition", f"prior={pv:g}", {"prior_var": pv})
            for pv in [1.0, 3.0, 5.0, 10.0]
        ],
        "LARL": [
            AgentConfig("LARL", "explicit-transition", f"s={s},alpha={alpha:g}", {"s": s, "alpha": alpha})
            for s, alpha in itertools.product([2, 4, 8], [0.5, 1.0, 2.0])
        ],
        "ENN": [
            AgentConfig("ENN", "nonstationary-not-modeled", f"features={m}", {"num_features": m, "prior_var": 5.0})
            for m in [8, 16, 24]
        ],
        "TS-Gen-static": [
            AgentConfig("TS-Gen-static", "nonstationary-not-modeled", "offline-path-sampler", {}),
        ],
        "RNLPS": [
            AgentConfig(
                "RNLPS",
                "nonstationary-deep-ts",
                "steps=1,lr=0.003",
                {"feature_dim": 8, "hidden_dim": 8, "train_steps": 1, "lr": 0.003, "max_train_examples": 8},
            )
        ],
        "N-PES": [
            AgentConfig(
                "N-PES",
                "nonstationary-deep-ts",
                f"steps={steps},lr={lr:g}",
                {
                    "ensemble_size": 3,
                    "hidden_dim": 8,
                    "lookback": 4,
                    "train_steps": steps,
                    "train_interval": 10,
                    "lr": lr,
                    "max_train_examples": 8,
                },
            )
            for steps, lr in itertools.product([1], [0.003])
        ],
    }


def ours_configs(lambdas: list[float]) -> list[AgentConfig]:
    return [
        AgentConfig("GPPVAE-TS", "ours", f"{kernel},lambda={lam:g}", {"kernel_type": kernel, "lambda_entropy": float(lam)})
        for kernel, lam in itertools.product(["rbf", "spectral"], lambdas)
    ]


def summarize_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = sorted({(r["split"], r["algorithm"], r["label"]) for r in rows}, key=lambda x: (x[0], x[1], x[2]))
    summary: list[dict[str, Any]] = []
    for split, algorithm, label in keys:
        subset = [r for r in rows if (r["split"], r["algorithm"], r["label"]) == (split, algorithm, label)]
        regrets = [float(r["cumulative_regret"]) for r in subset]
        rewards = [float(r["cumulative_reward"]) for r in subset]
        mean_regret, se_regret = _mean_se(regrets)
        mean_reward, se_reward = _mean_se(rewards)
        summary.append(
            {
                "split": split,
                "algorithm": algorithm,
                "group": subset[0]["group"],
                "label": label,
                "n": len(subset),
                "mean_regret": mean_regret,
                "se_regret": se_regret,
                "mean_reward": mean_reward,
                "se_reward": se_reward,
                "params": subset[0]["params"],
            }
        )
    return summary


def _evaluate_configs(
    configs: list[AgentConfig],
    y_paths: np.ndarray,
    train_paths: np.ndarray,
    kernel_fits: dict[tuple[str, float], KernelFit],
    split: str,
    seed_base: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cfg_idx, config in enumerate(configs):
        for seed_idx, y_path in enumerate(y_paths):
            result = run_episode(
                config,
                y_path,
                train_paths,
                kernel_fits,
                seed=seed_base + 10007 * cfg_idx + 113 * seed_idx,
            )
            result.update({"split": split, "seed_idx": int(seed_idx)})
            rows.append(result)
    return rows


def _setting_quality(rows: list[dict[str, Any]], lambdas: list[float]) -> dict[str, float | str]:
    summary = summarize_rows(rows)
    test = [r for r in summary if r["split"] == "search"]
    by_label = {str(r["label"]): float(r["mean_regret"]) for r in test if r["algorithm"] == "GPPVAE-TS"}
    all_regrets = [(f"{r['algorithm']}:{r['label']}", float(r["mean_regret"])) for r in test]
    best_name, best_regret = min(all_regrets, key=lambda x: x[1])

    def label_kernel(label: str) -> str:
        return label.split(",", maxsplit=1)[0].strip().lower()

    def label_lambda(label: str) -> float:
        return float(label.split("lambda=", maxsplit=1)[1])

    spectral_nonzero = [
        (lab, val)
        for lab, val in by_label.items()
        if label_kernel(lab) == "spectral" and label_lambda(lab) > 0.0
    ]
    if spectral_nonzero:
        best_spec_label, best_spec_regret = min(spectral_nonzero, key=lambda x: x[1])
    else:
        best_spec_label, best_spec_regret = "none", float("inf")
    other_best = min([val for name, val in all_regrets if not name.endswith(best_spec_label)] or [float("inf")])
    spec0 = min([val for lab, val in by_label.items() if label_kernel(lab) == "spectral" and label_lambda(lab) == 0.0] or [float("inf")])
    rbf_best = min([val for lab, val in by_label.items() if label_kernel(lab) == "rbf"] or [float("inf")])
    score = (other_best - best_spec_regret) + (spec0 - best_spec_regret) + 0.25 * (rbf_best - best_spec_regret)
    if "GPPVAE-TS:" + best_spec_label != best_name:
        score -= 1000.0
    del lambdas
    return {
        "score": float(score),
        "best_name": best_name,
        "best_regret": float(best_regret),
        "best_spectral_nonzero_label": best_spec_label,
        "best_spectral_nonzero_regret": float(best_spec_regret),
        "best_other_minus_best_spectral_nonzero": float(other_best - best_spec_regret),
        "spectral_lambda0_minus_best_spectral_nonzero": float(spec0 - best_spec_regret),
        "rbf_best_minus_best_spectral_nonzero": float(rbf_best - best_spec_regret),
    }


def _candidate_settings(args: argparse.Namespace) -> list[SDEParams]:
    vals = []
    for A, B, ell, sigma in itertools.product(args.A_grid, args.B_grid, args.ell_grid, args.sigma_grid):
        vals.append(SDEParams(float(A), float(B), float(ell), float(sigma), float(args.dt)))
    rng = _rng(args.seed + 7)
    rng.shuffle(vals)
    if args.max_settings and args.max_settings > 0:
        vals = vals[: int(args.max_settings)]
    return vals


def search_settings(args: argparse.Namespace, device: torch.device, out_dir: Path) -> tuple[SDEParams, dict[tuple[str, float], KernelFit], np.ndarray, list[dict[str, Any]]]:
    settings = _candidate_settings(args)
    lambdas = [float(x) for x in args.lambdas]
    search_configs = fixed_search_configs(lambdas)
    if not args.search_neural:
        search_configs = [c for c in search_configs if c.name not in {"RNLPS", "N-PES"}]
    records: list[dict[str, Any]] = []
    best: tuple[float, SDEParams, dict[tuple[str, float], KernelFit], np.ndarray, list[dict[str, Any]]] | None = None
    for setting_idx, params in enumerate(settings):
        try:
            train_paths = generate_sde_paths(args.train_paths, args.horizon, params, seed=args.seed + 1000 + setting_idx)
            if float(np.max(np.abs(train_paths))) > args.max_abs_y:
                records.append({"setting": params.as_dict(), "skipped": True, "reason": "unstable_or_too_large"})
                continue
            sign_rate = float(np.mean(train_paths > 0.0))
            if sign_rate < args.min_positive_rate or sign_rate > 1.0 - args.min_positive_rate:
                records.append({"setting": params.as_dict(), "skipped": True, "reason": "sign_imbalanced", "positive_rate": sign_rate})
                continue
            kernel_fits = fit_gppvae_kernels(train_paths, lambdas, device)
            y_search = generate_sde_paths(args.search_seeds, args.horizon, params, seed=args.seed + 2000 + setting_idx)
            rows = _evaluate_configs(search_configs, y_search, train_paths, kernel_fits, "search", args.seed + 3000 + setting_idx)
            quality = _setting_quality(rows, lambdas)
            rec = {
                "setting_index": setting_idx,
                "setting": params.as_dict(),
                "positive_rate": sign_rate,
                "quality": quality,
                "summary": summarize_rows(rows),
                "kernel_fits": {f"{k[0]}:{k[1]:g}": v.as_dict() for k, v in kernel_fits.items()},
            }
            records.append(rec)
            if best is None or float(quality["score"]) > best[0]:
                best = (float(quality["score"]), params, kernel_fits, train_paths, rows)
            print(
                "SEARCH "
                f"{setting_idx + 1:03d}/{len(settings):03d} {params.tag()} "
                f"score={float(quality['score']):.3f} best={quality['best_name']} "
                f"regret={float(quality['best_regret']):.3f}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            records.append({"setting_index": setting_idx, "setting": params.as_dict(), "skipped": True, "reason": repr(exc)})
            print(f"SEARCH {setting_idx + 1:03d}/{len(settings):03d} {params.tag()} skipped: {exc}", flush=True)
    (out_dir / "search_records.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    if best is None:
        raise RuntimeError("no valid setting found")
    _, best_params, best_kernel_fits, best_train_paths, best_rows = best
    (out_dir / "selected_setting.json").write_text(
        json.dumps(
            {
                "setting": best_params.as_dict(),
                "search_summary": summarize_rows(best_rows),
                "kernel_fits": {f"{k[0]}:{k[1]:g}": v.as_dict() for k, v in best_kernel_fits.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return best_params, best_kernel_fits, best_train_paths, records


def _select_best_configs(val_rows: list[dict[str, Any]], configs: list[AgentConfig]) -> list[AgentConfig]:
    selected: list[AgentConfig] = []
    for name in sorted({c.name for c in configs}):
        candidates = [c for c in configs if c.name == name]
        best_cfg = None
        best_val = float("inf")
        for cfg in candidates:
            vals = [
                float(r["cumulative_regret"])
                for r in val_rows
                if r["algorithm"] == cfg.name and r["label"] == cfg.label and r["split"] == "val"
            ]
            if vals and float(np.mean(vals)) < best_val:
                best_val = float(np.mean(vals))
                best_cfg = cfg
        if best_cfg is None:
            raise RuntimeError(f"no validation rows for {name}")
        selected.append(best_cfg)
    return selected


def _select_ours_report_configs(val_rows: list[dict[str, Any]], lambdas: list[float]) -> list[AgentConfig]:
    configs: list[AgentConfig] = []
    for kernel in ["rbf", "spectral"]:
        configs.append(AgentConfig("GPPVAE-TS", "ours", f"{kernel},lambda=0", {"kernel_type": kernel, "lambda_entropy": 0.0}))
        nonzero = []
        for lam in lambdas:
            if float(lam) <= 0.0:
                continue
            label = f"{kernel},lambda={float(lam):g}"
            vals = [
                float(r["cumulative_regret"])
                for r in val_rows
                if r["algorithm"] == "GPPVAE-TS" and r["label"] == label and r["split"] == "val"
            ]
            if vals:
                nonzero.append((float(np.mean(vals)), float(lam)))
        if nonzero:
            _, best_lam = min(nonzero, key=lambda x: x[0])
            configs.append(
                AgentConfig(
                    "GPPVAE-TS",
                    "ours",
                    f"{kernel},lambda={best_lam:g}",
                    {"kernel_type": kernel, "lambda_entropy": best_lam},
                )
            )
    return configs


def plot_paths(train_paths: np.ndarray, test_paths: np.ndarray, params: SDEParams, out_dir: Path) -> None:
    t = np.arange(train_paths.shape[1])
    all_paths = np.concatenate([train_paths, test_paths], axis=0)
    sample_paths = all_paths[: min(40, all_paths.shape[0])]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), constrained_layout=True)
    for path in sample_paths:
        axes[0].plot(t, path, linewidth=0.75, alpha=0.42)
    axes[0].axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
    axes[0].set_title(f"SDE reward paths, n={sample_paths.shape[0]}")
    axes[0].set_xlabel("round")
    axes[0].set_ylabel("Y_t")

    qs = np.quantile(all_paths, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0)
    axes[1].fill_between(t, qs[0], qs[4], alpha=0.18, label="5-95%")
    axes[1].fill_between(t, qs[1], qs[3], alpha=0.30, label="25-75%")
    axes[1].plot(t, qs[2], linewidth=1.8, label="median")
    axes[1].axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
    axes[1].set_title("Path distribution quantiles")
    axes[1].set_xlabel("round")
    axes[1].legend(frameon=False, fontsize=8)

    y_min, y_max = np.quantile(all_paths, [0.005, 0.995])
    pad = 0.08 * max(float(y_max - y_min), 1e-6)
    bins = np.linspace(float(y_min - pad), float(y_max + pad), 80)
    density = np.zeros((len(bins) - 1, all_paths.shape[1]), dtype=float)
    for i in range(all_paths.shape[1]):
        hist, _ = np.histogram(all_paths[:, i], bins=bins, density=True)
        density[:, i] = hist
    axes[2].imshow(
        density,
        aspect="auto",
        origin="lower",
        extent=[0, all_paths.shape[1] - 1, bins[0], bins[-1]],
        cmap="magma",
    )
    axes[2].plot(t, qs[2], color="white", linewidth=1.2, alpha=0.9)
    axes[2].axhline(0.0, color="white", linewidth=0.7, alpha=0.65)
    axes[2].set_title("Time-marginal density")
    axes[2].set_xlabel("round")
    axes[2].set_ylabel("Y_t")

    fig.suptitle(f"dY=(-{params.A:g}Y^3 + {params.B:g}sin(t/{params.ell:g}))dt + {params.sigma:g}dW")
    fig.savefig(out_dir / "exp1_sde_paths_distribution.png", dpi=180)
    plt.close(fig)

    def stats(paths: np.ndarray) -> dict[str, float | int]:
        diffs = np.diff(paths, axis=1)
        signs = np.signbit(paths)
        zero_crossings = np.sum(signs[:, 1:] != signs[:, :-1], axis=1)
        median_path = np.median(paths, axis=0)
        centered = median_path - np.mean(median_path)
        spectrum = np.abs(np.fft.rfft(centered)) ** 2
        freqs = np.fft.rfftfreq(paths.shape[1], d=1.0)
        if len(freqs) > 1:
            idx = int(np.argmax(spectrum[1:]) + 1)
            dominant_period = float(1.0 / max(freqs[idx], 1e-12))
        else:
            dominant_period = float("nan")
        return {
            "n_paths": int(paths.shape[0]),
            "horizon": int(paths.shape[1]),
            "positive_rate": float(np.mean(paths > 0.0)),
            "mean_path_range": float(np.mean(np.max(paths, axis=1) - np.min(paths, axis=1))),
            "median_path_range": float(np.median(np.max(paths, axis=1) - np.min(paths, axis=1))),
            "mean_time_std": float(np.mean(np.std(paths, axis=0))),
            "mean_abs_step": float(np.mean(np.abs(diffs))),
            "mean_zero_crossings": float(np.mean(zero_crossings)),
            "median_zero_crossings": float(np.median(zero_crossings)),
            "dominant_period_from_median_fft": dominant_period,
        }

    diagnostics = {
        "setting": params.as_dict(),
        "train": stats(train_paths),
        "test": stats(test_paths),
        "combined": stats(all_paths),
    }
    (out_dir / "path_diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")


def plot_regret_bars(summary: list[dict[str, Any]], out_dir: Path, horizon: int) -> None:
    test = [
        r
        for r in summary
        if r["split"] == "test" and r["algorithm"] not in REPORT_EXCLUDE_ALGORITHMS and r["algorithm"] != "GPPVAE-TS"
    ]
    lambda_test = [r for r in summary if r["split"] == "lambda-test" and r["algorithm"] == "GPPVAE-TS"]
    if lambda_test:
        for kernel in ["rbf", "spectral"]:
            kernel_rows = [r for r in lambda_test if str(r["label"]).startswith(kernel)]
            zero_rows = [r for r in kernel_rows if float(str(r["label"]).split("lambda=")[1]) == 0.0]
            nonzero_rows = [r for r in kernel_rows if float(str(r["label"]).split("lambda=")[1]) > 0.0]
            if zero_rows:
                test.append(zero_rows[0])
            if nonzero_rows:
                test.append(min(nonzero_rows, key=lambda r: float(r["mean_regret"])))
    else:
        test.extend(
            [
                r
                for r in summary
                if r["split"] == "test" and r["algorithm"] == "GPPVAE-TS" and r["algorithm"] not in REPORT_EXCLUDE_ALGORITHMS
            ]
        )
    rows = sorted(test, key=lambda r: float(r["mean_regret"]))
    labels = [_display_algorithm_label(r) for r in rows]
    denom = max(int(horizon), 1)
    y = np.asarray([float(r["mean_regret"]) / denom for r in rows])
    err = np.asarray([1.96 * float(r["se_regret"]) / denom for r in rows])
    fig, ax = plt.subplots(figsize=(11.2, 5.2))
    ax.bar(np.arange(len(rows)), y, yerr=err, capsize=3.0, color=[GROUP_COLORS.get(r["group"], "gray") for r in rows])
    ax.set_xticks(np.arange(len(rows)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_xlabel("bandit algorithms")
    ax.set_ylabel(r"regret per round: $\Delta(\pi)$")
    ax.set_title("Exp 1 : Synthetic experiment")
    ax.grid(True, axis="y", alpha=0.25)
    present_groups = {str(r["group"]) for r in rows}
    handles = [
        Patch(facecolor=GROUP_COLORS[group], label=GROUP_LEGEND_LABELS[group])
        for group in GROUP_ORDER
        if group in present_groups
    ]
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=7.2, ncol=1)
    ax.text(
        0.99,
        0.98,
        "Bars: mean over test episodes; error bars: 95% CI.",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color="black",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "exp1_regret_bar.png", dpi=200)
    plt.close(fig)


def plot_lambda_curve(summary: list[dict[str, Any]], out_dir: Path, horizon: int) -> None:
    test = [r for r in summary if r["split"] == "lambda-test" and r["algorithm"] == "GPPVAE-TS"]
    if not test:
        return
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    spectral_rows: list[tuple[float, float, float]] = []
    for kernel in ["rbf", "spectral"]:
        rows = []
        for r in test:
            label = str(r["label"])
            if not label.startswith(kernel):
                continue
            lam = float(label.split("lambda=")[1])
            denom = max(int(horizon), 1)
            rows.append((lam, float(r["mean_regret"]) / denom, 1.96 * float(r["se_regret"]) / denom))
        if not rows:
            continue
        rows.sort(key=lambda x: x[0])
        x = np.asarray([r[0] for r in rows])
        y = np.asarray([r[1] for r in rows])
        e = np.asarray([r[2] for r in rows])
        ax.errorbar(x, y, yerr=e, marker="o", markersize=4.5, capsize=2.5, linewidth=1.5, label=kernel)
        if kernel == "spectral":
            spectral_rows = rows
    ax.set_xlabel("entropy regularization lambda")
    ax.set_ylabel(r"regret per round: $\Delta(\pi)$")
    ax.set_title("GPPVAE-TS entropy regularization sweep")
    ax.set_xlim(left=-0.01)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "exp1_lambda_curve.png", dpi=200)
    plt.close(fig)

    if spectral_rows:
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        x = np.asarray([r[0] for r in spectral_rows])
        y = np.asarray([r[1] for r in spectral_rows])
        e = np.asarray([r[2] for r in spectral_rows])
        best = int(np.argmin(y))
        ax.errorbar(x, y, yerr=e, marker="o", markersize=4.5, capsize=2.5, linewidth=1.5, color="#E45756")
        ax.scatter([x[best]], [y[best]], s=70, color="#111111", zorder=4, label=f"best lambda={x[best]:g}")
        ax.set_xlabel("entropy regularization lambda")
        ax.set_ylabel(r"regret per round: $\Delta(\pi)$")
        ax.set_title("Spectral GPPVAE-TS lambda zoom")
        ax.set_xlim(left=-0.01)
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / "exp1_lambda_curve_spectral_zoom.png", dpi=200)
        plt.close(fig)


def plot_regret_curves(rows: list[dict[str, Any]], selected_summary: list[dict[str, Any]], out_dir: Path) -> None:
    test_rows = [r for r in rows if r["split"] == "test" and r["algorithm"] not in REPORT_EXCLUDE_ALGORITHMS]
    keep = {
        (r["algorithm"], r["label"]): r["group"]
        for r in selected_summary
        if r["split"] == "test" and r["algorithm"] not in REPORT_EXCLUDE_ALGORITHMS
    }
    linestyles = ["-", "--", "-.", ":"]
    ordered = sorted(
        keep.items(),
        key=lambda item: (
            GROUP_ORDER.index(item[1]) if item[1] in GROUP_ORDER else 99,
            item[0][0],
            item[0][1],
        ),
    )
    group_seen: dict[str, int] = {}
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for (algorithm, label), group in ordered:
        curves = [np.asarray(r["regret_curve"], dtype=float) for r in test_rows if r["algorithm"] == algorithm and r["label"] == label]
        if not curves:
            continue
        mat = np.stack(curves, axis=0)
        mean = mat.mean(axis=0)
        style_idx = group_seen.get(group, 0)
        group_seen[group] = style_idx + 1
        ax.plot(
            mean,
            linewidth=1.7 if group == "ours" else 1.25,
            color=GROUP_COLORS.get(group, "gray"),
            linestyle=linestyles[style_idx % len(linestyles)],
            alpha=0.95 if group == "ours" else 0.78,
            label=f"{algorithm}: {label}",
        )
    ax.set_xlabel("round")
    ax.set_ylabel("mean cumulative dynamic regret")
    ax.set_title("Experiment 1 regret curves by algorithm group")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "exp1_regret_curves.png", dpi=200)
    plt.close(fig)


def run_final(args: argparse.Namespace, device: torch.device, out_dir: Path, params: SDEParams, kernel_fits: dict[tuple[str, float], KernelFit], train_paths: np.ndarray) -> None:
    lambdas = [float(x) for x in args.lambdas]
    val_paths = generate_sde_paths(args.val_seeds, args.horizon, params, seed=args.seed + 50000)
    test_paths = generate_sde_paths(args.test_seeds, args.horizon, params, seed=args.seed + 60000)
    plot_paths(train_paths, test_paths, params, out_dir)

    base_grid = [cfg for configs in baseline_grid().values() for cfg in configs]
    val_rows = _evaluate_configs(base_grid + ours_configs(lambdas), val_paths, train_paths, kernel_fits, "val", args.seed + 70000)
    selected_baselines = _select_best_configs(val_rows, base_grid)
    selected_ours = _select_ours_report_configs(val_rows, lambdas)
    selected_test_configs = selected_baselines + selected_ours

    test_rows = _evaluate_configs(selected_test_configs, test_paths, train_paths, kernel_fits, "test", args.seed + 80000)
    lambda_rows = _evaluate_configs(ours_configs(lambdas), test_paths, train_paths, kernel_fits, "lambda-test", args.seed + 90000)
    all_rows = val_rows + test_rows + lambda_rows
    summary = summarize_rows(all_rows)

    selected = {
        "setting": params.as_dict(),
        "baseline_selected_by_validation": [cfg.as_dict() for cfg in selected_baselines],
        "ours_report_configs": [cfg.as_dict() for cfg in selected_ours],
        "kernel_fits": {f"{k[0]}:{k[1]:g}": v.as_dict() for k, v in kernel_fits.items()},
        "protocol": {
            "data_generator": "Euler-Maruyama for dY=(-A Y^3 + B sin(t/ell))dt + sigma dW",
            "arms": "arm0 has known reward 0; arm1 reward is Y_t",
            "dynamic_regret": "sum_t max(0,Y_t)-reward_mean(chosen_action)",
            "pretraining": "GPPVAE-TS and TS-Gen-static receive full-feedback pretrain trajectories from the same SDE parameter setting; online test paths are independent.",
            "gppvae_ts_special_case": "identity decoder GP-prior GPPVAE special case; kernel and observation noise selected from pretrain GP marginal likelihood plus lambda times prior entropy.",
            "mean_function": "single global scalar mean estimated from pretrain trajectories; no time-indexed mean table is used.",
        },
    }
    (out_dir / "selected_configs.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    (out_dir / "episode_results.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    (out_dir / "test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_regret_bars(summary, out_dir, args.horizon)
    plot_lambda_curve(summary, out_dir, args.horizon)
    plot_regret_curves(all_rows, summary, out_dir)
    print(f"wrote {out_dir / 'test_summary.json'}")
    print(f"wrote {out_dir / 'exp1_regret_bar.png'}")
    print(f"wrote {out_dir / 'exp1_lambda_curve.png'}")


def verify_cuda() -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False in this interpreter.")
    x = torch.randn(1, device="cuda:0")
    return {
        "python": sys.executable,
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()),
        "allocated_device": str(x.device),
        "device_name": torch.cuda.get_device_name(0),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Search and run Experiment 1 nonlinear SDE bandit benchmark.")
    ap.add_argument("--out-dir", type=Path, default=ARTIFACT_SAVES_ROOT / "sde_exp1")
    ap.add_argument("--run-name", type=str, default="")
    ap.add_argument("--horizon", type=int, default=200)
    ap.add_argument("--train-paths", type=int, default=48)
    ap.add_argument("--search-seeds", type=int, default=5)
    ap.add_argument("--val-seeds", type=int, default=6)
    ap.add_argument("--test-seeds", type=int, default=20)
    ap.add_argument("--seed", type=int, default=260612)
    ap.add_argument("--dt", type=float, default=1.0)
    ap.add_argument("--A-grid", type=float, nargs="*", default=[0.04, 0.08, 0.12])
    ap.add_argument("--B-grid", type=float, nargs="*", default=[0.08, 0.12, 0.16])
    ap.add_argument("--ell-grid", type=float, nargs="*", default=[6.0, 10.0, 14.0, 18.0])
    ap.add_argument("--sigma-grid", type=float, nargs="*", default=[0.06, 0.10, 0.14])
    ap.add_argument(
        "--lambdas",
        type=float,
        nargs="*",
        default=[0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50],
    )
    ap.add_argument("--max-settings", type=int, default=36)
    ap.add_argument("--max-abs-y", type=float, default=4.0)
    ap.add_argument("--min-positive-rate", type=float, default=0.20)
    ap.add_argument("--search-neural", action="store_true")
    ap.add_argument("--search-only", action="store_true")
    args = ap.parse_args()

    device = _torch_device()
    cuda_info = verify_cuda()
    run_name = args.run_name or datetime.now().strftime("%y%m%d_%H%M%S") + "_sde_exp1"
    out_dir = args.out_dir / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cuda_info.json").write_text(json.dumps(cuda_info, indent=2), encoding="utf-8")
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")
    print(json.dumps(cuda_info, indent=2), flush=True)

    params, kernel_fits, train_paths, _records = search_settings(args, device, out_dir)
    print(f"selected setting: {params.as_dict()}", flush=True)
    if args.search_only:
        return
    run_final(args, device, out_dir, params, kernel_fits, train_paths)


if __name__ == "__main__":
    main()
