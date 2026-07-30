"""Plot y(t) filtering posterior next to sampled SDE paths.

This is a compact visualization for the Duffing-type SDE toy model:
left panel  : particle-filter posterior over y(t)
right panel : several actual y(t) paths sampled from the SDE prior
"""

from __future__ import annotations
from generative_ts.paths import PLOTS_ROOT as ARTIFACT_PLOTS_ROOT

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from generative_ts.paths import PROJECT_ROOT as ROOT

from generative_ts.D_experiment.synthetic.ours.sde.simulate_duffing_sde_posterior import (
    Params,
    make_observations,
    particle_filter,
    simulate_paths,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-time", type=float, default=100.0)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--gamma", type=float, default=0.35)
    parser.add_argument("--k", type=float, default=-1.0)
    parser.add_argument("--lam", type=float, default=1.0)
    parser.add_argument("--amp", type=float, default=0.25)
    parser.add_argument("--omega", type=float, default=1.0)
    parser.add_argument("--sigma-y", type=float, default=0.18)
    parser.add_argument("--sigma-theta", type=float, default=0.08)
    parser.add_argument("--y0", type=float, default=0.2)
    parser.add_argument("--v0", type=float, default=0.0)
    parser.add_argument("--theta0", type=float, default=0.0)
    parser.add_argument("--obs-sigma", type=float, default=0.18)
    parser.add_argument("--obs-every", type=int, default=20)
    parser.add_argument("--n-particles", type=int, default=3000)
    parser.add_argument("--n-paths", type=int, default=12)
    parser.add_argument("--save-stride", type=int, default=5)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--output",
        type=Path,
        default=ARTIFACT_PLOTS_ROOT / 'toy/T100_A025/duffing_y_posterior_vs_paths.png',
    )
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

    times, true_paths = simulate_paths(params, n_paths=1, seed=args.seed + 1)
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

    _, sampled_paths = simulate_paths(params, n_paths=args.n_paths, seed=args.seed + 10)
    save_times = times[pf["save_idx"]]
    obs_times = times[obs_idx]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    ax_post, ax_paths = axes

    ax_post.fill_between(
        save_times,
        pf["q05"][:, 0],
        pf["q95"][:, 0],
        color="#1f77b4",
        alpha=0.22,
        label="90% particle band",
    )
    ax_post.plot(save_times, pf["means"][:, 0], color="#1f77b4", linewidth=1.8, label="posterior mean")
    ax_post.plot(times, true_path[:, 0], color="black", linewidth=1.0, alpha=0.8, label="true path")
    ax_post.scatter(obs_times, obs, s=8, color="black", alpha=0.25, label="noisy observations")
    ax_post.set_title("Filtering posterior for y(t)")
    ax_post.set_xlabel("time")
    ax_post.set_ylabel("y")
    ax_post.grid(alpha=0.25)
    ax_post.legend(frameon=False, loc="lower left")

    colors = plt.cm.viridis(np.linspace(0.05, 0.95, args.n_paths))
    for j, color in enumerate(colors):
        ax_paths.plot(times, sampled_paths[:, j, 0], color=color, linewidth=1.0, alpha=0.85)
    ax_paths.set_title(f"Sampled SDE paths for y(t), n={args.n_paths}")
    ax_paths.set_xlabel("time")
    ax_paths.set_ylabel("y")
    ax_paths.grid(alpha=0.25)

    fig.suptitle(
        "Duffing SDE: posterior over one observed path vs actual path samples"
        f"  |  A={args.amp}, Omega={args.omega}, sigma_y={args.sigma_y}",
        fontsize=12,
    )
    fig.savefig(args.output, dpi=180)
    plt.close(fig)

    print(f"saved: {args.output}")
    print(f"T={args.total_time}, dt={args.dt}, A={args.amp}")
    print(f"particles={args.n_particles}, sampled_paths={args.n_paths}")


if __name__ == "__main__":
    main()
