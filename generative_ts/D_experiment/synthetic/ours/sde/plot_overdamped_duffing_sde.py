"""Plot an overdamped stochastic Duffing SDE.

    dy_t = (a y_t - b y_t^3 + A sin(Omega t)) dt + sigma dW_t

For a,b > 0, the linear term pushes away from zero near the origin while
the cubic term stabilizes large amplitudes.
"""

from __future__ import annotations
from generative_ts.paths import PLOTS_ROOT as ARTIFACT_PLOTS_ROOT

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def simulate(
    *,
    total_time: float,
    dt: float,
    a: float,
    b: float,
    amp: float,
    omega: float,
    sigma: float,
    y0: float,
    n_paths: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_steps = int(round(total_time / dt)) + 1
    times = np.linspace(0.0, total_time, n_steps)
    y = np.empty((n_steps, n_paths), dtype=float)
    y[0] = y0

    sqrt_dt = np.sqrt(dt)
    for i in range(n_steps - 1):
        drift = a * y[i] - b * y[i] ** 3 + amp * np.sin(omega * times[i])
        y[i + 1] = y[i] + drift * dt + sigma * sqrt_dt * rng.standard_normal(n_paths)

    return times, y


def plot(
    *,
    times: np.ndarray,
    y: np.ndarray,
    output: Path,
    params_text: str,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    ax_paths, ax_dist = axes

    colors = plt.cm.viridis(np.linspace(0.05, 0.95, y.shape[1]))
    for j, color in enumerate(colors):
        ax_paths.plot(times, y[:, j], color=color, linewidth=0.85, alpha=0.45)

    median = np.median(y, axis=1)
    q05 = np.quantile(y, 0.05, axis=1)
    q95 = np.quantile(y, 0.95, axis=1)
    ax_paths.fill_between(times, q05, q95, color="#1f77b4", alpha=0.18, label="90% path band")
    ax_paths.plot(times, median, color="#1f77b4", linewidth=2.0, label="median")
    ax_paths.set_title("Overdamped Duffing SDE paths")
    ax_paths.set_xlabel("time")
    ax_paths.set_ylabel("y")
    ax_paths.grid(alpha=0.25)
    ax_paths.legend(frameon=False, loc="lower left")

    ax_dist.hist(y[-1], bins=36, density=True, alpha=0.75, color="#4c78a8")
    ax_dist.axvline(np.median(y[-1]), color="black", linewidth=1.5, label="final median")
    ax_dist.set_title("Final-time distribution")
    ax_dist.set_xlabel("y(T)")
    ax_dist.set_ylabel("density")
    ax_dist.grid(alpha=0.25)
    ax_dist.legend(frameon=False)

    fig.suptitle("dy = (a y - b y^3 + A sin(Omega t)) dt + sigma dW\n" + params_text)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-time", type=float, default=100.0)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--a", type=float, default=0.6)
    parser.add_argument("--b", type=float, default=1.0)
    parser.add_argument("--amp", type=float, default=0.25)
    parser.add_argument("--omega", type=float, default=1.0)
    parser.add_argument("--sigma", type=float, default=0.18)
    parser.add_argument("--y0", type=float, default=0.2)
    parser.add_argument("--n-paths", type=int, default=80)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument(
        "--output",
        type=Path,
        default=ARTIFACT_PLOTS_ROOT / 'toy/overdamped_duffing_sde.png',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    times, y = simulate(
        total_time=args.total_time,
        dt=args.dt,
        a=args.a,
        b=args.b,
        amp=args.amp,
        omega=args.omega,
        sigma=args.sigma,
        y0=args.y0,
        n_paths=args.n_paths,
        seed=args.seed,
    )
    params_text = (
        f"a={args.a}, b={args.b}, A={args.amp}, Omega={args.omega}, "
        f"sigma={args.sigma}, T={args.total_time}, dt={args.dt}, paths={args.n_paths}"
    )
    plot(times=times, y=y, output=args.output, params_text=params_text)
    print(f"saved: {args.output}")
    print(f"y_min={y.min():.3f}, y_max={y.max():.3f}")
    print(f"final_mean={y[-1].mean():.3f}, final_std={y[-1].std():.3f}")


if __name__ == "__main__":
    main()
