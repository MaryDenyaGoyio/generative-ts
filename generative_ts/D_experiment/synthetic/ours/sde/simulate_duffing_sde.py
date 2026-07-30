"""Simulate a noisy driven Duffing-type latent system.

SDE:
    dy_t     = v_t dt
    dv_t     = (-gamma v_t - k y_t - lam y_t^3 + A sin(theta_t)) dt
               + sigma_y dW_t^y
    dtheta_t = Omega dt + sigma_theta dW_t^theta

The script uses Euler-Maruyama and writes one diagnostic plot.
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
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_steps = int(round(total_time / dt)) + 1
    t = np.linspace(0.0, total_time, n_steps)
    y = np.empty(n_steps, dtype=float)
    v = np.empty(n_steps, dtype=float)
    theta = np.empty(n_steps, dtype=float)

    y[0] = y0
    v[0] = v0
    theta[0] = theta0

    sqrt_dt = np.sqrt(dt)
    for i in range(n_steps - 1):
        dwy = sqrt_dt * rng.standard_normal()
        dwtheta = sqrt_dt * rng.standard_normal()

        drift_v = (
            -gamma * v[i]
            - k * y[i]
            - lam * y[i] ** 3
            + amp * np.sin(theta[i])
        )
        y[i + 1] = y[i] + v[i] * dt
        v[i + 1] = v[i] + drift_v * dt + sigma_y * dwy
        theta[i + 1] = theta[i] + omega * dt + sigma_theta * dwtheta

    return t, y, v, theta


def make_plot(
    t: np.ndarray,
    y: np.ndarray,
    v: np.ndarray,
    theta: np.ndarray,
    output: Path,
    params_text: str,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    theta_mod = np.mod(theta, 2.0 * np.pi)
    drive = np.sin(theta)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    ax_y, ax_v, ax_theta, ax_phase = axes.ravel()

    ax_y.plot(t, y, color="#1f77b4", linewidth=1.0)
    ax_y.set_title("Position y(t)")
    ax_y.set_xlabel("time")
    ax_y.set_ylabel("y")
    ax_y.grid(alpha=0.25)

    ax_v.plot(t, v, color="#d62728", linewidth=1.0)
    ax_v.set_title("Velocity v(t)")
    ax_v.set_xlabel("time")
    ax_v.set_ylabel("v")
    ax_v.grid(alpha=0.25)

    ax_theta.plot(t, theta_mod, color="#2ca02c", linewidth=0.9, label="theta mod 2pi")
    ax_theta.plot(t, drive, color="#9467bd", linewidth=0.9, alpha=0.75, label="sin(theta)")
    ax_theta.set_title("Noisy phase and drive")
    ax_theta.set_xlabel("time")
    ax_theta.set_ylabel("value")
    ax_theta.legend(loc="upper right", frameon=False)
    ax_theta.grid(alpha=0.25)

    stride = max(1, len(t) // 5000)
    sc = ax_phase.scatter(
        y[::stride],
        v[::stride],
        c=t[::stride],
        s=3.0,
        cmap="viridis",
        alpha=0.8,
        linewidths=0,
    )
    ax_phase.set_title("Phase portrait")
    ax_phase.set_xlabel("y")
    ax_phase.set_ylabel("v")
    ax_phase.grid(alpha=0.25)
    fig.colorbar(sc, ax=ax_phase, label="time")

    fig.suptitle("Stochastic driven Duffing-type system\n" + params_text, fontsize=12)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-time", type=float, default=80.0)
    parser.add_argument("--dt", type=float, default=0.002)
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
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--output",
        type=Path,
        default=ARTIFACT_PLOTS_ROOT / 'toy/stochastic_duffing_sde.png',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t, y, v, theta = simulate(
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
        seed=args.seed,
    )
    params_text = (
        f"gamma={args.gamma}, k={args.k}, lambda={args.lam}, A={args.amp}, "
        f"Omega={args.omega}, sigma_y={args.sigma_y}, "
        f"sigma_theta={args.sigma_theta}, dt={args.dt}, seed={args.seed}"
    )
    make_plot(t, y, v, theta, args.output, params_text)
    print(f"saved: {args.output}")
    print(f"steps: {len(t)}")
    print(f"y range: [{y.min():.3f}, {y.max():.3f}]")
    print(f"v range: [{v.min():.3f}, {v.max():.3f}]")
    print(f"theta final: {theta[-1]:.3f}")


if __name__ == "__main__":
    main()
