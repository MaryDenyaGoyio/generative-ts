"""Compare term-only variants of the noisy Duffing SDE.

Each variant keeps
    dy_t = v_t dt
    dtheta_t = Omega dt + sigma_theta dW_t^theta
    sigma_y dW_t^y in dv_t

but uses only one deterministic force term in dv_t:
    cubic-only        : -lambda y_t^3
    linear-only       : -k y_t
    theta-forcing-only: A sin(theta_t)

The damping term is intentionally disabled in this diagnostic so that each
requested force term is isolated.
"""

from __future__ import annotations
from generative_ts.paths import PLOTS_ROOT as ARTIFACT_PLOTS_ROOT

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def simulate_variant(
    *,
    variant: str,
    total_time: float,
    dt: float,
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
    clip_abs: float,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_steps = int(round(total_time / dt)) + 1
    t = np.linspace(0.0, total_time, n_steps)
    paths = np.empty((n_steps, n_paths, 3), dtype=float)
    paths[0, :, 0] = y0
    paths[0, :, 1] = v0
    paths[0, :, 2] = theta0

    sqrt_dt = np.sqrt(dt)
    alive = np.ones(n_paths, dtype=bool)
    for i in range(n_steps - 1):
        y = paths[i, :, 0]
        v = paths[i, :, 1]
        theta = paths[i, :, 2]

        if variant == "cubic":
            force = -lam * y**3
        elif variant == "linear":
            force = -k * y
        elif variant == "theta":
            force = amp * np.sin(theta)
        else:
            raise ValueError(f"unknown variant: {variant}")

        next_y = y + v * dt
        next_v = v + force * dt + sigma_y * sqrt_dt * rng.standard_normal(n_paths)
        next_theta = theta + omega * dt + sigma_theta * sqrt_dt * rng.standard_normal(n_paths)

        alive &= (
            np.isfinite(next_y)
            & np.isfinite(next_v)
            & (np.abs(next_y) <= clip_abs)
            & (np.abs(next_v) <= clip_abs)
        )
        next_y = np.where(alive, next_y, np.nan)
        next_v = np.where(alive, next_v, np.nan)
        next_theta = np.where(alive, next_theta, np.nan)

        paths[i + 1, :, 0] = next_y
        paths[i + 1, :, 1] = next_v
        paths[i + 1, :, 2] = next_theta

    return t, paths


def plot_terms(
    *,
    times: np.ndarray,
    variants: dict[str, np.ndarray],
    output: Path,
    params_text: str,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, constrained_layout=True)

    titles = {
        "cubic": "cubic-only: dv = -lambda y^3 dt + sigma_y dW",
        "linear": "linear-only: dv = -k y dt + sigma_y dW",
        "theta": "theta-forcing-only: dv = A sin(theta) dt + sigma_y dW",
    }
    colors = {
        "cubic": "#1f77b4",
        "linear": "#d62728",
        "theta": "#2ca02c",
    }

    for ax, name in zip(axes, ["cubic", "linear", "theta"]):
        paths = variants[name][:, :, 0]
        color = colors[name]
        for j in range(paths.shape[1]):
            ax.plot(times, paths[:, j], color=color, alpha=0.22, linewidth=0.8)

        median = np.nanmedian(paths, axis=1)
        q05 = np.nanquantile(paths, 0.05, axis=1)
        q95 = np.nanquantile(paths, 0.95, axis=1)
        ax.fill_between(times, q05, q95, color=color, alpha=0.15, label="90% path band")
        ax.plot(times, median, color=color, linewidth=1.8, label="median")

        max_abs = np.nanmax(np.abs(paths))
        if max_abs > 20:
            ax.set_yscale("symlog", linthresh=2.0)
            ax.text(
                0.01,
                0.88,
                "symlog scale: some paths diverged",
                transform=ax.transAxes,
                fontsize=10,
                color="black",
            )
        ax.set_title(titles[name])
        ax.set_ylabel("y")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, loc="upper right")

    axes[-1].set_xlabel("time")
    fig.suptitle("Term-only noisy Duffing diagnostics\n" + params_text, fontsize=12)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-time", type=float, default=100.0)
    parser.add_argument("--dt", type=float, default=0.005)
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
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--clip-abs", type=float, default=1e6)
    parser.add_argument(
        "--output",
        type=Path,
        default=ARTIFACT_PLOTS_ROOT / 'toy/T100_A025/duffing_term_only_y_paths.png',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    variants = {}
    times = None
    for offset, name in enumerate(["cubic", "linear", "theta"]):
        times, paths = simulate_variant(
            variant=name,
            total_time=args.total_time,
            dt=args.dt,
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
            seed=args.seed + offset,
            clip_abs=args.clip_abs,
        )
        variants[name] = paths

    assert times is not None
    params_text = (
        f"k={args.k}, lambda={args.lam}, A={args.amp}, Omega={args.omega}, "
        f"sigma_y={args.sigma_y}, sigma_theta={args.sigma_theta}, "
        f"T={args.total_time}, dt={args.dt}; damping disabled"
    )
    plot_terms(times=times, variants=variants, output=args.output, params_text=params_text)

    print(f"saved: {args.output}")
    for name, paths in variants.items():
        y = paths[:, :, 0]
        finite = np.isfinite(y)
        print(
            f"{name}: finite={finite.mean():.3f}, "
            f"y_min={np.nanmin(y):.3g}, y_max={np.nanmax(y):.3g}"
        )


if __name__ == "__main__":
    main()
