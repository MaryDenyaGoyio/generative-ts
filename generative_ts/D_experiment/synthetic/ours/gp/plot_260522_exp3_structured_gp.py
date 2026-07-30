"""Visualize Experiment 3 from LaTeX/material/260522.pdf.

This only plots the data-generating process. It does not rerun the bandit
benchmark or train/evaluate any algorithm.
"""

from __future__ import annotations
from generative_ts.paths import PLOTS_ROOT as ARTIFACT_PLOTS_ROOT

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def rbf_kernel(t: np.ndarray, lengthscale: float, variance: float) -> np.ndarray:
    d = t[:, None] - t[None, :]
    return variance * np.exp(-0.5 * (d / lengthscale) ** 2)


def periodic_kernel(t: np.ndarray, period: float, lengthscale: float, variance: float) -> np.ndarray:
    d = np.pi * np.abs(t[:, None] - t[None, :]) / period
    return variance * np.exp(-2.0 * (np.sin(d) ** 2) / (lengthscale**2))


def sample_latents(horizon: int, n_paths: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(horizon, dtype=float)
    kernels = [
        rbf_kernel(t, lengthscale=30.0, variance=0.8),
        rbf_kernel(t, lengthscale=4.0, variance=0.5),
        periodic_kernel(t, period=18.0, lengthscale=1.1, variance=0.45),
    ]
    theta = np.empty((n_paths, horizon, 3), dtype=float)
    eye = np.eye(horizon)
    for j, kernel in enumerate(kernels):
        chol = np.linalg.cholesky(kernel + 1e-5 * eye)
        theta[:, :, j] = rng.normal(size=(n_paths, horizon)) @ chol.T
    return theta


def contexts(horizon: int) -> np.ndarray:
    t = np.arange(horizon, dtype=float)
    return np.column_stack(
        [
            np.sin(2.0 * np.pi * t / 13.0),
            np.cos(2.0 * np.pi * t / 29.0),
        ]
    )


def action_means(theta: np.ndarray) -> np.ndarray:
    """Return mu[path, time, action] for the Experiment 3 reward functions."""
    n_paths, horizon, _ = theta.shape
    x = contexts(horizon)
    z1 = theta[:, :, 0]
    z2 = theta[:, :, 1]
    z3 = theta[:, :, 2]
    x1 = x[None, :, 0]
    x2 = x[None, :, 1]

    mu = np.empty((n_paths, horizon, 3), dtype=float)
    mu[:, :, 0] = 0.75 * np.tanh(z1 + 0.4 * x1) + 0.25 * z3 - 0.10
    mu[:, :, 1] = 0.55 * np.sin(z2 + x2) + 0.45 * z1 * z3 + 0.05
    mu[:, :, 2] = 0.45 * np.cos(z3 - x1) + 0.35 * z2 - 0.20 * z1 * z2
    return mu


def band(ax: plt.Axes, t: np.ndarray, values: np.ndarray, color: str, label: str) -> None:
    q05 = np.quantile(values, 0.05, axis=0)
    q50 = np.quantile(values, 0.50, axis=0)
    q95 = np.quantile(values, 0.95, axis=0)
    ax.fill_between(t, q05, q95, color=color, alpha=0.13)
    ax.plot(t, q50, color=color, linewidth=1.8, label=label)


def make_plot(theta: np.ndarray, mu: np.ndarray, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    horizon = theta.shape[1]
    t = np.arange(horizon)
    colors_theta = ["#1f77b4", "#d62728", "#2ca02c"]
    colors_arm = ["#4c78a8", "#f58518", "#54a24b"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)
    ax_one_theta, ax_band_theta, ax_one_mu, ax_band_mu = axes.ravel()

    # One sampled environment path.
    labels_theta = ["theta1 slow RBF", "theta2 fast RBF", "theta3 periodic"]
    for j, label in enumerate(labels_theta):
        ax_one_theta.plot(t, theta[0, :, j], color=colors_theta[j], linewidth=1.4, label=label)
    ax_one_theta.set_title("One sampled latent trajectory")
    ax_one_theta.set_xlabel("time")
    ax_one_theta.set_ylabel("latent value")
    ax_one_theta.grid(alpha=0.25)
    ax_one_theta.legend(frameon=False, loc="upper right")

    for j, label in enumerate(labels_theta):
        band(ax_band_theta, t, theta[:, :, j], colors_theta[j], label)
    ax_band_theta.set_title("Prior path distribution of latent components")
    ax_band_theta.set_xlabel("time")
    ax_band_theta.set_ylabel("latent value")
    ax_band_theta.grid(alpha=0.25)
    ax_band_theta.legend(frameon=False, loc="upper right")

    # Action means for the same one sampled environment.
    best = np.argmax(mu[0], axis=1)
    for a in range(3):
        ax_one_mu.plot(t, mu[0, :, a], color=colors_arm[a], linewidth=1.35, label=f"mu_{a}(t)")
    ax_one_mu.plot(t, np.max(mu[0], axis=1), color="black", linewidth=1.5, linestyle="--", label="optimal mean")
    ax_one_mu.scatter(t, np.min(mu[0], axis=1) - 0.12, c=best, cmap="Dark2", s=7, alpha=0.7, label="argmax arm")
    ax_one_mu.set_title("Action mean rewards for one sampled environment")
    ax_one_mu.set_xlabel("time")
    ax_one_mu.set_ylabel("expected reward")
    ax_one_mu.grid(alpha=0.25)
    ax_one_mu.legend(frameon=False, loc="upper right")

    for a in range(3):
        band(ax_band_mu, t, mu[:, :, a], colors_arm[a], f"mu_{a}(t)")
    ax_band_mu.set_title("Prior path distribution of action mean rewards")
    ax_band_mu.set_xlabel("time")
    ax_band_mu.set_ylabel("expected reward")
    ax_band_mu.grid(alpha=0.25)
    ax_band_mu.legend(frameon=False, loc="upper right")

    fig.suptitle(
        "260522 Experiment 3 generator: three GP components, deterministic context, nonlinear rewards\n"
        "Kslow: RBF ell=30 var=0.8; Kfast: RBF ell=4 var=0.5; "
        "Kperiodic: period=18 ell=1.1 var=0.45; T=200",
        fontsize=12,
    )
    fig.savefig(output, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, default=200)
    parser.add_argument("--n-paths", type=int, default=120)
    parser.add_argument("--seed", type=int, default=260522)
    parser.add_argument(
        "--output",
        type=Path,
        default=ARTIFACT_PLOTS_ROOT / 'toy/260522_exp3_structured_gp_generator.png',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    theta = sample_latents(args.horizon, args.n_paths, args.seed)
    mu = action_means(theta)
    make_plot(theta, mu, args.output)
    print(f"saved: {args.output}")
    print(f"theta shape: {theta.shape}")
    print(f"mu shape: {mu.shape}")
    for j in range(3):
        print(f"theta{j + 1}: min={theta[:, :, j].min():.3f}, max={theta[:, :, j].max():.3f}")
    for a in range(3):
        print(f"mu{a}: min={mu[:, :, a].min():.3f}, max={mu[:, :, a].max():.3f}")


if __name__ == "__main__":
    main()
