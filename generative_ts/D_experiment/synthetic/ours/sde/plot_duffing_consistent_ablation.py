"""Consistent ablation plots for the noisy Duffing SDE.

All variants share:
    dy_t = v_t dt
    damping term -gamma v_t
    process noise sigma_y dW_t^y
    phase process dtheta_t = Omega dt + sigma_theta dW_t^theta
    identical Brownian increments and initial conditions

The ablation toggles only the three requested force terms:
    linear: -k y_t
    cubic : -lambda y_t^3
    theta : A sin(theta_t)
"""

from __future__ import annotations
from generative_ts.paths import PLOTS_ROOT as ARTIFACT_PLOTS_ROOT

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


VARIANTS: list[tuple[str, tuple[str, ...]]] = [
    ("cubic only", ("cubic",)),
    ("linear only", ("linear",)),
    ("theta only", ("theta",)),
    ("linear + cubic", ("linear", "cubic")),
    ("cubic + theta", ("cubic", "theta")),
    ("linear + theta", ("linear", "theta")),
    ("linear + cubic + theta", ("linear", "cubic", "theta")),
]


def simulate_variant(
    *,
    active_terms: tuple[str, ...],
    dwy: np.ndarray,
    dwtheta: np.ndarray,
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
    clip_abs: float,
) -> np.ndarray:
    n_steps = dwy.shape[0] + 1
    n_paths = dwy.shape[1]
    paths = np.empty((n_steps, n_paths, 3), dtype=float)
    paths[0, :, 0] = y0
    paths[0, :, 1] = v0
    paths[0, :, 2] = theta0

    alive = np.ones(n_paths, dtype=bool)
    for i in range(n_steps - 1):
        y = paths[i, :, 0]
        v = paths[i, :, 1]
        theta = paths[i, :, 2]

        force = -gamma * v
        if "linear" in active_terms:
            force += -k * y
        if "cubic" in active_terms:
            force += -lam * y**3
        if "theta" in active_terms:
            force += amp * np.sin(theta)

        next_y = y + v * dt
        next_v = v + force * dt + sigma_y * dwy[i]
        next_theta = theta + omega * dt + sigma_theta * dwtheta[i]

        alive &= (
            np.isfinite(next_y)
            & np.isfinite(next_v)
            & (np.abs(next_y) <= clip_abs)
            & (np.abs(next_v) <= clip_abs)
        )
        paths[i + 1, :, 0] = np.where(alive, next_y, np.nan)
        paths[i + 1, :, 1] = np.where(alive, next_v, np.nan)
        paths[i + 1, :, 2] = np.where(alive, next_theta, np.nan)

    _ = total_time  # kept in signature for explicit experiment bookkeeping
    return paths


def make_brownian(
    *,
    total_time: float,
    dt: float,
    n_paths: int,
    seed: int,
    deterministic: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_steps = int(round(total_time / dt)) + 1
    times = np.linspace(0.0, total_time, n_steps)
    sqrt_dt = np.sqrt(dt)
    if deterministic:
        dwy = np.zeros((n_steps - 1, n_paths), dtype=float)
        dwtheta = np.zeros((n_steps - 1, n_paths), dtype=float)
    else:
        dwy = sqrt_dt * rng.standard_normal((n_steps - 1, n_paths))
        dwtheta = sqrt_dt * rng.standard_normal((n_steps - 1, n_paths))
    return times, dwy, dwtheta


def plot_ablation(
    *,
    times: np.ndarray,
    results: dict[str, np.ndarray],
    output: Path,
    params_text: str,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(4, 2, figsize=(14, 13), sharex=True, constrained_layout=True)
    flat_axes = axes.ravel()

    colors = {
        "cubic only": "#1f77b4",
        "linear only": "#d62728",
        "theta only": "#2ca02c",
        "linear + cubic": "#9467bd",
        "cubic + theta": "#17becf",
        "linear + theta": "#ff7f0e",
        "linear + cubic + theta": "#111111",
    }

    for ax, (label, _) in zip(flat_axes, VARIANTS):
        y = results[label][:, :, 0]
        color = colors[label]

        for j in range(y.shape[1]):
            ax.plot(times, y[:, j], color=color, alpha=0.16, linewidth=0.75)

        median = np.nanmedian(y, axis=1)
        q05 = np.nanquantile(y, 0.05, axis=1)
        q95 = np.nanquantile(y, 0.95, axis=1)
        ax.fill_between(times, q05, q95, color=color, alpha=0.14, label="90% path band")
        ax.plot(times, median, color=color, linewidth=1.9, label="median")

        finite_ratio = np.isfinite(y).mean()
        max_abs = np.nanmax(np.abs(y))
        if max_abs > 20:
            ax.set_yscale("symlog", linthresh=2.0)
            ax.text(
                0.01,
                0.87,
                f"symlog; finite={finite_ratio:.2f}",
                transform=ax.transAxes,
                fontsize=9,
                color="black",
            )
        else:
            ax.text(
                0.01,
                0.87,
                f"finite={finite_ratio:.2f}",
                transform=ax.transAxes,
                fontsize=9,
                color="black",
            )
        ax.set_title(label)
        ax.set_ylabel("y")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, loc="upper right", fontsize=8)

    flat_axes[-1].axis("off")
    for ax in flat_axes[-3:-1]:
        ax.set_xlabel("time")

    fig.suptitle(
        "Consistent Duffing SDE ablation: damping and Brownian increments shared\n"
        + params_text,
        fontsize=13,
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
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--clip-abs", type=float, default=1e6)
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Set Brownian increments to zero while keeping the same ODE drift.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ARTIFACT_PLOTS_ROOT / 'toy/T100_A025/duffing_consistent_ablation_y_paths.png',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    times, dwy, dwtheta = make_brownian(
        total_time=args.total_time,
        dt=args.dt,
        n_paths=args.n_paths,
        seed=args.seed,
        deterministic=args.deterministic,
    )

    results = {}
    for label, terms in VARIANTS:
        results[label] = simulate_variant(
            active_terms=terms,
            dwy=dwy,
            dwtheta=dwtheta,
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
            clip_abs=args.clip_abs,
        )

    params_text = (
        f"gamma={args.gamma}, k={args.k}, lambda={args.lam}, A={args.amp}, "
        f"Omega={args.omega}, sigma_y={args.sigma_y}, "
        f"sigma_theta={args.sigma_theta}, T={args.total_time}, dt={args.dt}, "
        f"paths={args.n_paths}, seed={args.seed}, deterministic={args.deterministic}"
    )
    plot_ablation(times=times, results=results, output=args.output, params_text=params_text)

    print(f"saved: {args.output}")
    for label, _ in VARIANTS:
        y = results[label][:, :, 0]
        print(
            f"{label}: finite={np.isfinite(y).mean():.3f}, "
            f"y_min={np.nanmin(y):.3g}, y_max={np.nanmax(y):.3g}"
        )


if __name__ == "__main__":
    main()
