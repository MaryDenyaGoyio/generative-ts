from __future__ import annotations

import math

import numpy as np


def _normal_pdf(x):
    x = np.asarray(x, dtype=float)
    return np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _normal_cdf(x):
    x = np.asarray(x, dtype=float)
    erf = np.vectorize(math.erf, otypes=[float])
    return 0.5 * (1.0 + erf(x / math.sqrt(2.0)))


def _binary_entropy(p):
    p = np.asarray(p, dtype=float)
    out = np.zeros_like(p, dtype=float)
    mask = (p > 0.0) & (p < 1.0)
    p_m = np.clip(p[mask], 1e-15, 1.0 - 1e-15)
    out[mask] = -(p_m * np.log(p_m) + (1.0 - p_m) * np.log(1.0 - p_m))
    return out


def one_arm_gaussian_info_metrics(
    mu,
    std,
    sigma2_y: float,
    c=0.0,
    gh_deg: int = 64,
):
    """Compute one-arm Gaussian TS regret, action information, and information ratio.

    The model is theta | F ~ N(mu, std^2), observed reward Y = theta + eps,
    eps ~ N(0, sigma2_y), and the safe arm has deterministic reward c.
    The expectation over Y is evaluated by deterministic Gauss-Hermite quadrature.
    """
    mu = np.asarray(mu, dtype=float)
    var = np.maximum(np.asarray(std, dtype=float) ** 2, 1e-15)
    sigma2 = max(float(sigma2_y), 1e-15)
    c_arr = np.asarray(c, dtype=float)

    z = (mu - c_arr) / np.sqrt(var)
    p_choose = _normal_cdf(z)
    delta = np.sqrt(var) * _normal_pdf(z)
    prior_entropy = _binary_entropy(p_choose)

    nodes, weights = np.polynomial.hermite.hermgauss(int(gh_deg))
    expand = (slice(None),) + (None,) * mu.ndim
    y = mu[None, ...] + np.sqrt(2.0 * (var + sigma2))[None, ...] * nodes[expand]

    post_var = var * sigma2 / (var + sigma2)
    post_mean = mu[None, ...] + (var / (var + sigma2))[None, ...] * (y - mu[None, ...])
    q = _normal_cdf((post_mean - c_arr) / np.sqrt(np.maximum(post_var, 1e-15))[None, ...])
    expected_post_entropy = np.sum(weights[expand] * _binary_entropy(q), axis=0) / math.sqrt(math.pi)

    info = p_choose * (prior_entropy - expected_post_entropy)
    info = np.maximum(info, 0.0)
    gamma = np.divide(delta * delta, info, out=np.full_like(delta, np.nan, dtype=float), where=info > 1e-15)
    return {
        "ts_delta": delta,
        "ts_info": info,
        "ts_gamma": gamma,
        "ts_p_choose": p_choose,
        "ts_expected_post_entropy": expected_post_entropy,
    }


__all__ = ["one_arm_gaussian_info_metrics"]
