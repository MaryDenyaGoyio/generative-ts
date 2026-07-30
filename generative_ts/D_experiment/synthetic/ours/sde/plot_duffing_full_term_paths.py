"""Plot the full noisy Duffing SDE with all force terms enabled."""

from __future__ import annotations
from generative_ts.paths import PLOTS_ROOT as ARTIFACT_PLOTS_ROOT

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def simulate_full(
    *,
    total_time: float,
    dt: float,
    gamma: float,
    k: float,
    lam: float,
    amp: float,
    omega: float,
    sigma_y: float,
    sigma_theta: float,
    y0: float,
    v0: float,
    theta0: float,
    n_paths: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_steps = int(round(total_time / dt)) + 1
    t = np.linspace(0.0, total_time, n_steps)
    paths = np.empty((n_steps, n_paths, 3), dtype=float)
    paths[0, :, 0] = y0
    paths[0, :, 1] = v0
    paths[0, :, 2] = theta0

    sqrt_dt = np.sqrt(dt)
    for i in range(n_steps - 1):
        y = paths[i, :, 0]
        v = paths[i, :, 1]
        theta = paths[i, :, 2]
        force = -gamma * v - k * y - lam * y**3 + amp * np.sin(theta)

        paths[i + 1, :, 0] = y + v * dt
        paths[i + 1, :, 1] = v + force * dt + sigma_y * sqrt_dt * rng.standard_normal(n_paths)
        paths[i + 1, :, 2] = theta + omega * dt + sigma_theta * sqrt_dt * rng.standard_normal(n_paths)

    return t, paths


def plot_full(
    times: np.ndarray,
    paths: np.ndarray,
    output: Path,
    params_text: str,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    ax_y, ax_phase = axes

    y = paths[:, :, 0]
    v = paths[:, :, 1]
    colors = plt.cm.viridis(np.linspace(0.05, 0.95, paths.shape[1]))
    for j, color in enumerate(colors):
        ax_y.plot(times, y[:, j], color=color, linewidth=1.0, alpha=0.75)

    median = np.median(y, axis=1)
    q05 = np.quantile(y, 0.05, axis=1)
    q95 = np.quantile(y, 0.95, axis=1)
    ax_y.fill_between(times, q05, q95, color="#1f77b4", alpha=0.16, label="90% path band")
    ax_y.plot(times, median, color="#1f77b4", linewidth=2.0, label="median")
    ax_y.set_title("Full SDE paths for y(t)")
    ax_y.set_xlabel("time")
    ax_y.set_ylabel("y")
    ax_y.grid(alpha=0.25)
    ax_y.legend(frameon=False, loc="lower left")

    stride = max(1, len(times) // 2500)
    for j, color in enumerate(colors[: min(paths.shape[1], 10)]):
        ax_phase.plot(y[::stride, j], v[::stride, j], color=color, linewidth=0.9, alpha=0.75)
    ax_phase.set_title("Phase paths, first 10 samples")
    ax_phase.set_xlabel("y")
    ax_phase.set_ylabel("v")
    ax_phase.grid(alpha=0.25)

    fig.suptitle(
        "Full Duffing SDE: linear + cubic + theta forcing + damping\n"
        + params_text,
        fontsize=12,
    )
    fig.savefig(output, dpi=180)
    plt.close(fig)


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
    parser.add_argument("--n-paths", type=int, default=30)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument(
        "--output",
        type=Path,
        default=ARTIFACT_PLOTS_ROOT / 'toy/T100_A025/duffing_full_term_y_paths.png',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    times, paths = simulate_full(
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
        n_paths=args.n_paths,
        seed=args.seed,
    )
    params_text = (
        f"gamma={args.gamma}, k={args.k}, lambda={args.lam}, A={args.amp}, "
        f"Omega={args.omega}, sigma_y={args.sigma_y}, "
        f"sigma_theta={args.sigma_theta}, T={args.total_time}, dt={args.dt}"
    )
    plot_full(times, paths, args.output, params_text)

    y = paths[:, :, 0]
    print(f"saved: {args.output}")
    print(f"paths={args.n_paths}, y_min={y.min():.3f}, y_max={y.max():.3f}")


if __name__ == "__main__":
    main()
