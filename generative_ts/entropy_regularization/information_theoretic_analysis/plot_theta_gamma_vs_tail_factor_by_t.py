from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_TS = (
    ROOT
    / "saves"
    / "GP_fix"
    / "260330_151449_GP_fix_lmbd0_data_gp_T300_τ5_ν²5_σ²ʏ0.1_modelτ5"
    / "ts"
    / "TS_K1.npz"
)
OUT_DIR = ROOT / "generative_ts" / "artifacts" / "plots" / "ts" / "theta_info_by_t"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ts", type=Path, default=DEFAULT_TS)
    parser.add_argument("--sigma2-y", type=float, default=0.1)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    with np.load(args.ts, allow_pickle=True) as data:
        mu = np.asarray(data["mu_sample"][:, :, 0, 0], dtype=float)
        std = np.asarray(data["std_sample"][:, :, 0, 0], dtype=float)

    z = mu / std
    phi = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    Phi = np.maximum(ndtr(z), 1e-300)
    var = std * std

    delta = std * phi
    info = Phi * 0.5 * np.log1p(var / float(args.sigma2_y))

    delta_t = delta.mean(axis=0)
    info_t = info.mean(axis=0)
    gamma_t = np.divide(
        delta_t**2,
        info_t,
        out=np.full_like(delta_t, np.nan, dtype=float),
        where=info_t > 1e-15,
    )

    tail_factor = (phi * phi) / Phi
    tail_factor_t = tail_factor.mean(axis=0)
    t = np.arange(1, gamma_t.size + 1, dtype=int)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = "GP_tau5_nu2_5_sigma2y0.1_theta_Gamma_vs_phi2_over_Phi_by_t"
    png_path = args.out_dir / f"{stem}.png"
    csv_path = args.out_dir / f"{stem}.csv"
    json_path = args.out_dir / f"{stem}.json"

    rows = [
        {
            "t": int(tt),
            "GammaTheta_t_uncond": float(g),
            "tail_factor_E_phi2_over_Phi": float(b),
            "ITheta_t": float(i),
            "Delta_t": float(d),
        }
        for tt, g, b, i, d in zip(t, gamma_t, tail_factor_t, info_t, delta_t)
    ]
    json_path.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "t",
                "GammaTheta_t_uncond",
                "tail_factor_E_phi2_over_Phi",
                "ITheta_t",
                "Delta_t",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(9, 7))
    sc = ax.scatter(
        gamma_t,
        tail_factor_t,
        c=t,
        cmap="viridis",
        s=28,
        alpha=0.9,
        edgecolors="k",
        linewidths=0.2,
    )
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label(r"time $t$")

    for tt in [1, 2, 5, 10, 25, 50, 100, 150, 200, 250, 300]:
        if 1 <= tt <= gamma_t.size:
            idx = tt - 1
            ax.annotate(
                str(tt),
                (gamma_t[idx], tail_factor_t[idx]),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=8,
                alpha=0.82,
            )

    ax.set_xlim(0.0, float(np.nanmax(gamma_t)) * 1.08)
    ax.set_ylim(0.0, float(np.nanmax(tail_factor_t)) * 1.08)
    ax.set_xlabel(r"$\Gamma^\theta_{t,\mathrm{uncond}}(\pi^{\mathrm{TS}})$")
    ax.set_ylabel(r"$\widehat{\mathbb{E}}\,[\phi(z_t)^2/\Phi(z_t)]$")
    ax.set_title(r"Theta ratio vs tail factor by time: $(\tau,\nu^2,\sigma_Y^2)=(5,5,0.1)$")
    ax.grid(True, alpha=0.24)
    fig.savefig(png_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"n_points={len(rows)}")
    print(f"GammaTheta range=({np.nanmin(gamma_t):.6g}, {np.nanmax(gamma_t):.6g})")
    print(f"E[phi^2/Phi] range=({np.nanmin(tail_factor_t):.6g}, {np.nanmax(tail_factor_t):.6g})")
    print(png_path)
    print(csv_path)
    print(json_path)


if __name__ == "__main__":
    main()
