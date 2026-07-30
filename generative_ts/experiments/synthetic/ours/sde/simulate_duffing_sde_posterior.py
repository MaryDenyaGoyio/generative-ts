"""Prior predictive and filtering posterior plots for a noisy Duffing SDE.

Without observations an SDE defines a path distribution, not a posterior.
This script therefore makes two diagnostics:

1. Prior predictive paths from the SDE.
2. A bootstrap particle-filter approximation to
   p(y_t, v_t, theta_t | noisy observations of y_{<=t}).
"""

from __future__ import annotations
from generative_ts.paths import PLOTS_ROOT as ARTIFACT_PLOTS_ROOT

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class Params:
    total_time: float
    dt: float
    gamma: float
    k: float
    lam: float
    amp: float
    omega: float
    sigma_y: float
    sigma_theta: float
    y0: float
    v0: float
    theta0: float


def step_particles(
    states: np.ndarray,
    params: Params,
    rng: np.random.Generator,
) -> np.ndarray:
    y = states[:, 0]
    v = states[:, 1]
    theta = states[:, 2]
    sqrt_dt = np.sqrt(params.dt)

    drift_v = (
        -params.gamma * v
        - params.k * y
        - params.lam * y**3
        + params.amp * np.sin(theta)
    )

    next_states = np.empty_like(states)
    next_states[:, 0] = y + v * params.dt
    next_states[:, 1] = v + drift_v * params.dt + params.sigma_y * sqrt_dt * rng.standard_normal(len(states))
    next_states[:, 2] = theta + params.omega * params.dt + params.sigma_theta * sqrt_dt * rng.standard_normal(len(states))
    return next_states


def simulate_paths(
    params: Params,
    *,
    n_paths: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_steps = int(round(params.total_time / params.dt)) + 1
    times = np.linspace(0.0, params.total_time, n_steps)
    paths = np.empty((n_steps, n_paths, 3), dtype=float)
    paths[0, :, 0] = params.y0
    paths[0, :, 1] = params.v0
    paths[0, :, 2] = params.theta0

    for i in range(n_steps - 1):
        paths[i + 1] = step_particles(paths[i], params, rng)
    return times, paths


def make_observations(
    true_path: np.ndarray,
    *,
    obs_every: int,
    obs_sigma: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    obs_idx = np.arange(0, len(true_path), obs_every, dtype=int)
    obs = true_path[obs_idx, 0] + obs_sigma * rng.standard_normal(len(obs_idx))
    return obs_idx, obs


def normalize_log_weights(logw: np.ndarray) -> tuple[np.ndarray, float]:
    max_logw = np.max(logw)
    w = np.exp(logw - max_logw)
    w /= np.sum(w)
    ess = 1.0 / np.sum(w**2)
    return w, ess


def systematic_resample(
    states: np.ndarray,
    weights: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    n = len(weights)
    positions = (rng.random() + np.arange(n)) / n
    cumulative = np.cumsum(weights)
    indexes = np.searchsorted(cumulative, positions, side="left")
    return states[indexes].copy()


def particle_filter(
    params: Params,
    *,
    obs_idx: np.ndarray,
    obs: np.ndarray,
    obs_sigma: float,
    n_particles: int,
    save_stride: int,
    seed: int,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_steps = int(round(params.total_time / params.dt)) + 1
    save_idx = np.arange(0, n_steps, save_stride, dtype=int)

    states = np.empty((n_particles, 3), dtype=float)
    states[:, 0] = params.y0
    states[:, 1] = params.v0
    states[:, 2] = params.theta0
    states += np.column_stack(
        [
            0.03 * rng.standard_normal(n_particles),
            0.03 * rng.standard_normal(n_particles),
            0.03 * rng.standard_normal(n_particles),
        ]
    )
    weights = np.full(n_particles, 1.0 / n_particles)

    obs_map = {int(i): float(o) for i, o in zip(obs_idx, obs)}
    means = np.empty((len(save_idx), 3), dtype=float)
    q05 = np.empty_like(means)
    q95 = np.empty_like(means)
    ess_values = []
    obs_used_idx = []
    save_pos = 0

    for step in range(n_steps):
        if step > 0:
            states = step_particles(states, params, rng)

        if step in obs_map:
            residual = obs_map[step] - states[:, 0]
            log_likelihood = -0.5 * (residual / obs_sigma) ** 2
            weights, ess = normalize_log_weights(np.log(weights + 1e-300) + log_likelihood)
            ess_values.append(ess)
            obs_used_idx.append(step)
            if ess < 0.5 * n_particles:
                states = systematic_resample(states, weights, rng)
                weights.fill(1.0 / n_particles)

        if save_pos < len(save_idx) and step == save_idx[save_pos]:
            means[save_pos] = np.average(states, axis=0, weights=weights)
            # Quantiles are unweighted after most resampling events; for this diagnostic
            # this is stable and keeps the plot code simple.
            q05[save_pos] = np.quantile(states, 0.05, axis=0)
            q95[save_pos] = np.quantile(states, 0.95, axis=0)
            save_pos += 1

    return {
        "save_idx": save_idx,
        "means": means,
        "q05": q05,
        "q95": q95,
        "ess_idx": np.asarray(obs_used_idx, dtype=int),
        "ess": np.asarray(ess_values, dtype=float),
    }


def plot_prior(
    times: np.ndarray,
    paths: np.ndarray,
    output: Path,
    params: Params,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    ax_y, ax_v, ax_theta, ax_phase = axes.ravel()

    for j in range(min(paths.shape[1], 80)):
        ax_y.plot(times, paths[:, j, 0], color="#1f77b4", alpha=0.08, linewidth=0.7)
        ax_v.plot(times, paths[:, j, 1], color="#d62728", alpha=0.08, linewidth=0.7)

    for ax, state_idx, color, title, ylabel in [
        (ax_y, 0, "#1f77b4", "Prior predictive y(t)", "y"),
        (ax_v, 1, "#d62728", "Prior predictive v(t)", "v"),
    ]:
        median = np.median(paths[:, :, state_idx], axis=1)
        q05 = np.quantile(paths[:, :, state_idx], 0.05, axis=1)
        q95 = np.quantile(paths[:, :, state_idx], 0.95, axis=1)
        ax.fill_between(times, q05, q95, color=color, alpha=0.18, label="90% path band")
        ax.plot(times, median, color=color, linewidth=1.5, label="median")
        ax.set_title(title)
        ax.set_xlabel("time")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False)
        ax.grid(alpha=0.25)

    theta_mod = np.mod(paths[:, :, 2], 2.0 * np.pi)
    ax_theta.fill_between(
        times,
        np.quantile(theta_mod, 0.05, axis=1),
        np.quantile(theta_mod, 0.95, axis=1),
        color="#2ca02c",
        alpha=0.18,
        label="90% band, theta mod 2pi",
    )
    ax_theta.plot(times, np.median(theta_mod, axis=1), color="#2ca02c", linewidth=1.4)
    ax_theta.set_title("Prior predictive phase")
    ax_theta.set_xlabel("time")
    ax_theta.set_ylabel("theta mod 2pi")
    ax_theta.legend(frameon=False)
    ax_theta.grid(alpha=0.25)

    final = paths[-1]
    ax_phase.scatter(final[:, 0], final[:, 1], s=5, alpha=0.35, color="#4c78a8", linewidths=0)
    ax_phase.set_title("Final-time path distribution")
    ax_phase.set_xlabel("y(T)")
    ax_phase.set_ylabel("v(T)")
    ax_phase.grid(alpha=0.25)

    fig.suptitle(
        "SDE prior predictive distribution"
        f"  |  A={params.amp}, Omega={params.omega}, sigma_y={params.sigma_y}, "
        f"sigma_theta={params.sigma_theta}",
        fontsize=12,
    )
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_filtering(
    times: np.ndarray,
    true_path: np.ndarray,
    obs_idx: np.ndarray,
    obs: np.ndarray,
    pf: dict[str, np.ndarray],
    output: Path,
    params: Params,
    obs_sigma: float,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    save_times = times[pf["save_idx"]]
    obs_times = times[obs_idx]

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    ax_y, ax_v, ax_theta, ax_ess = axes.ravel()

    labels = [
        (ax_y, 0, "Filtering posterior for y(t)", "y", "#1f77b4"),
        (ax_v, 1, "Filtering posterior for v(t)", "v", "#d62728"),
        (ax_theta, 2, "Filtering posterior for theta(t)", "theta", "#2ca02c"),
    ]
    for ax, idx, title, ylabel, color in labels:
        ax.fill_between(
            save_times,
            pf["q05"][:, idx],
            pf["q95"][:, idx],
            color=color,
            alpha=0.20,
            label="90% particle band",
        )
        ax.plot(save_times, pf["means"][:, idx], color=color, linewidth=1.5, label="posterior mean")
        ax.plot(times, true_path[:, idx], color="black", linewidth=0.9, alpha=0.75, label="true path")
        ax.set_title(title)
        ax.set_xlabel("time")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False)
        ax.grid(alpha=0.25)

    ax_y.scatter(obs_times, obs, s=8, color="black", alpha=0.35, label="noisy y obs")
    ax_y.legend(frameon=False)

    ax_ess.plot(times[pf["ess_idx"]], pf["ess"], color="#9467bd", linewidth=1.0)
    ax_ess.axhline(0.5 * len(obs), color="gray", linewidth=0.8, alpha=0.3)
    ax_ess.set_title("Particle-filter ESS at observation times")
    ax_ess.set_xlabel("time")
    ax_ess.set_ylabel("effective sample size")
    ax_ess.grid(alpha=0.25)

    fig.suptitle(
        "Approximate filtering posterior from noisy y observations"
        f"  |  obs_sigma={obs_sigma}, dt={params.dt}",
        fontsize=12,
    )
    fig.savefig(output, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-time", type=float, default=40.0)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--gamma", type=float, default=0.35)
    parser.add_argument("--k", type=float, default=-1.0)
    parser.add_argument("--lam", type=float, default=1.0)
    parser.add_argument("--amp", type=float, default=0.55)
    parser.add_argument("--omega", type=float, default=1.0)
    parser.add_argument("--sigma-y", type=float, default=0.18)
    parser.add_argument("--sigma-theta", type=float, default=0.08)
    parser.add_argument("--y0", type=float, default=0.2)
    parser.add_argument("--v0", type=float, default=0.0)
    parser.add_argument("--theta0", type=float, default=0.0)
    parser.add_argument("--obs-sigma", type=float, default=0.18)
    parser.add_argument("--obs-every", type=int, default=20)
    parser.add_argument("--n-prior-paths", type=int, default=300)
    parser.add_argument("--n-particles", type=int, default=3000)
    parser.add_argument("--save-stride", type=int, default=5)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--out-dir", type=Path, default=ARTIFACT_PLOTS_ROOT / 'toy')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    params = Params(
        total_time=args.total_time,
        dt=args.dt,
        gamma=args.gamma,
        k=args.k,
        lam=args.lam,
        amp=args.amp,
        omega=args.omega,
        sigma_y=args.sigma_y,
        sigma_theta=args.sigma_theta,
        y0=args.y0,
        v0=args.v0,
        theta0=args.theta0,
    )

    times, prior_paths = simulate_paths(params, n_paths=args.n_prior_paths, seed=args.seed)
    prior_output = args.out_dir / "stochastic_duffing_prior_predictive.png"
    plot_prior(times, prior_paths, prior_output, params)

    _, true_paths = simulate_paths(params, n_paths=1, seed=args.seed + 1)
    true_path = true_paths[:, 0, :]
    obs_idx, obs = make_observations(
        true_path,
        obs_every=args.obs_every,
        obs_sigma=args.obs_sigma,
        seed=args.seed + 2,
    )
    pf = particle_filter(
        params,
        obs_idx=obs_idx,
        obs=obs,
        obs_sigma=args.obs_sigma,
        n_particles=args.n_particles,
        save_stride=args.save_stride,
        seed=args.seed + 3,
    )
    posterior_output = args.out_dir / "stochastic_duffing_particle_filter_posterior.png"
    plot_filtering(times, true_path, obs_idx, obs, pf, posterior_output, params, args.obs_sigma)

    print(f"saved: {prior_output}")
    print(f"saved: {posterior_output}")
    print(f"prior paths: {args.n_prior_paths}")
    print(f"particles: {args.n_particles}")
    print(f"observations: {len(obs)} every {args.obs_every} steps")
    print(f"obs_sigma: {args.obs_sigma}")


if __name__ == "__main__":
    main()
