from __future__ import annotations
from generative_ts.paths import PLOTS_ROOT as ARTIFACT_PLOTS_ROOT

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from scipy.special import ndtr


from generative_ts.paths import PROJECT_ROOT as ROOT
OUT_DIR = ARTIFACT_PLOTS_ROOT / "ts" / "action1_probability_by_t"


def _fmt(v: float) -> str:
    x = float(v)
    return str(int(x)) if x.is_integer() else f"{x:g}"


def _rbf_spectral_density(tau: float, grid_size: int, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Discrete-time spectral density of k(h)=exp(-h^2/(2 tau^2))."""

    omega = np.linspace(-math.pi, math.pi, int(grid_size), endpoint=False)
    density = np.ones_like(omega)
    for h in range(1, int(max_lag) + 1):
        coef = math.exp(-0.5 * float(h * h) / (float(tau) ** 2))
        if coef < 1e-14:
            break
        density += 2.0 * coef * np.cos(float(h) * omega)
    return omega, np.maximum(density, 1e-300)


def _spectral_s_of_rho(spectral_density: np.ndarray, sigma2_y: float, rho: float) -> float:
    """Spectral approximation of S(rho), no finite kernel inverse.

    With selection rate rho, replace feedback by a noisy observation at every
    past time with effective noise lambda = sigma2_y / rho.  For the observed
    process Y_t = G_t + eps_t, Kolmogorov-Szego gives the one-step innovation
    variance exp int log(f_G + lambda).  The latent uncertainty subtracts the
    current observation noise lambda.
    """

    rho = float(rho)
    if rho <= 0.0:
        return 1.0
    lam = float(sigma2_y) / rho
    innovation_var = math.exp(float(np.mean(np.log(spectral_density + lam))))
    return float(math.sqrt(max(innovation_var - lam, 0.0)))


def _solve_fixed_point(
    s_of_rho: PchipInterpolator,
    s_min: float,
    s_max: float,
    b: float,
) -> tuple[float, float]:
    """Solve s = S(Phi(b/s)); return (s, rho)."""

    def clipped_s(rho: float) -> float:
        return float(s_of_rho(float(np.clip(rho, 0.001, 0.999))))

    def objective(s: float) -> float:
        return float(s - clipped_s(ndtr(float(b) / max(float(s), 1e-12))))

    lo = max(1e-12, 0.8 * float(s_min))
    hi = 1.2 * float(s_max)
    flo = objective(lo)
    fhi = objective(hi)
    if flo * fhi <= 0.0:
        s = float(brentq(objective, lo, hi, maxiter=100))
    else:
        s = clipped_s(0.5)
        for _ in range(200):
            nxt = clipped_s(ndtr(float(b) / max(s, 1e-12)))
            if abs(nxt - s) < 1e-10:
                s = float(nxt)
                break
            s = float(0.5 * s + 0.5 * nxt)
    return s, float(ndtr(float(b) / max(s, 1e-12)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tau", type=float, default=5.005605049918018)
    parser.add_argument("--nu2", type=float, default=9.883235315437132)
    parser.add_argument("--sigma2-y", type=float, default=0.10010931188078039)
    parser.add_argument("--grid-size", type=int, default=20000)
    parser.add_argument("--max-lag", type=int, default=500)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _, spectral_density = _rbf_spectral_density(
        tau=float(args.tau),
        grid_size=int(args.grid_size),
        max_lag=int(args.max_lag),
    )
    rho_grid = np.concatenate(
        [
            np.linspace(0.001, 0.05, 12),
            np.linspace(0.06, 0.94, 45),
            np.linspace(0.95, 0.999, 12),
        ]
    )
    s_grid = np.asarray(
        [
            _spectral_s_of_rho(
                spectral_density=spectral_density,
                sigma2_y=float(args.sigma2_y),
                rho=float(rho),
            )
            for rho in rho_grid
        ],
        dtype=np.float64,
    )
    s_of_rho = PchipInterpolator(rho_grid, s_grid, extrapolate=True)

    s_full = _spectral_s_of_rho(
        spectral_density=spectral_density,
        sigma2_y=float(args.sigma2_y),
        rho=1.0,
    )
    s_prior = 1.0

    b_grid = np.linspace(-3.0 * math.sqrt(float(args.nu2)), 3.0 * math.sqrt(float(args.nu2)), 241)
    fixed = np.asarray(
        [_solve_fixed_point(s_of_rho, s_min=s_full, s_max=s_prior, b=float(b)) for b in b_grid],
        dtype=np.float64,
    )
    s_fp = fixed[:, 0]
    rho_fp = fixed[:, 1]

    stem = (
        f"GP_tau{_fmt(5.0)}_nu2_{_fmt(10.0)}_sigma2y{_fmt(0.1)}"
        if abs(float(args.tau) - 5.005605049918018) < 1e-6
        else f"GP_tau{_fmt(args.tau)}_nu2_{_fmt(args.nu2)}_sigma2y{_fmt(args.sigma2_y)}"
    )

    csv_path = args.out_dir / f"{stem}_Sinfty_fixed_point_by_b.csv"
    with csv_path.open("w", encoding="utf-8") as f:
        f.write("b,S_infty_b,rho_b\n")
        for b, s, rho in zip(b_grid, s_fp, rho_fp):
            f.write(f"{b:.12g},{s:.12g},{rho:.12g}\n")

    rho_csv_path = args.out_dir / f"{stem}_S_of_rho.csv"
    with rho_csv_path.open("w", encoding="utf-8") as f:
        f.write("rho,S_spectral_rho\n")
        for rho, s in zip(rho_grid, s_grid):
            f.write(f"{rho:.12g},{s:.12g}\n")

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.plot(b_grid, s_fp, linewidth=2.0)
    ax.axhline(s_full, color="black", linestyle="--", linewidth=1.0, alpha=0.55, label=r"$S^{\mathrm{full}}$")
    ax.set_xlabel(r"$b$")
    ax.set_ylabel(r"$S_\infty(b)$")
    ax.set_title(r"Fixed point $S_\infty(b)=S(\Phi(b/S_\infty(b)))$")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    s_path = args.out_dir / f"{stem}_Sinfty_fixed_point_by_b.png"
    fig.savefig(s_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.plot(b_grid, rho_fp, linewidth=2.0)
    ax.set_xlabel(r"$b$")
    ax.set_ylabel(r"$\rho(b)=\Phi(b/S_\infty(b))$")
    ax.set_title(r"Fixed point implied selection rate")
    ax.grid(True, alpha=0.25)
    rho_path = args.out_dir / f"{stem}_selection_rate_fixed_point_by_b.png"
    fig.savefig(rho_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(s_path)
    print(rho_path)
    print(csv_path)
    print(rho_csv_path)


if __name__ == "__main__":
    main()
