from __future__ import annotations
from generative_ts.paths import PLOTS_ROOT as ARTIFACT_PLOTS_ROOT

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


from generative_ts.paths import PROJECT_ROOT as ROOT
DEFAULT_IN = ARTIFACT_PLOTS_ROOT / "ts" / "theorem1_lambda0_gp_bound" / "GP_lambda0_avg_regret_vs_theorem1_bound.json"
OUT_DIR = ARTIFACT_PLOTS_ROOT / "ts" / "theta_info_bound"


def _fmt(v: float) -> str:
    x = float(v)
    return str(int(x)) if x.is_integer() else f"{x:g}"


def _rbf_kernel(T: int, tau: float) -> np.ndarray:
    t = np.arange(T, dtype=np.float64)
    d = t[:, None] - t[None, :]
    return np.exp(-0.5 * (d / float(tau)) ** 2)


def _theta_y_mutual_information(T: int, tau: float, nu2: float, sigma2_y: float) -> float:
    K = _rbf_kernel(T=T, tau=tau)
    cov = K + float(nu2) * np.ones((T, T), dtype=np.float64)
    mat = np.eye(T, dtype=np.float64) + cov / float(sigma2_y)
    sign, logdet = np.linalg.slogdet(mat)
    if sign <= 0 or not np.isfinite(logdet):
        raise RuntimeError(f"non-positive logdet for tau={tau}, nu2={nu2}, sigma2_y={sigma2_y}")
    return 0.5 * float(logdet)


def _gamma_theta_bound(nu2: float, sigma2_y: float, C: float) -> float:
    return 2.0 * float(C) * (1.0 + float(nu2)) / np.log(1.0 + (1.0 + float(nu2)) / float(sigma2_y))


def _load_rows(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload["rows"] if isinstance(payload, dict) else payload
    return [dict(r) for r in rows]


def _make_plot(rows: list[dict], out_path: Path, C: float, tight_xlim: bool) -> None:
    x = np.asarray([float(r["mean_average_regret"]) for r in rows], dtype=float)
    y = np.asarray([float(r["theta_info_rhs_bound"]) for r in rows], dtype=float)
    nu2 = np.asarray([float(r["nu2"]) for r in rows], dtype=float)

    fig, ax = plt.subplots(figsize=(12, 9))
    sc = ax.scatter(x, y, c=nu2, cmap="viridis", s=32, alpha=0.92, edgecolors="k", linewidths=0.25)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label(r"$\nu^2$")

    for r in rows:
        ax.annotate(
            f"({_fmt(r['tau'])},{_fmt(r['nu2'])},{_fmt(r['sigma2_y'])})",
            (float(r["mean_average_regret"]), float(r["theta_info_rhs_bound"])),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=4.7,
            alpha=0.85,
        )

    lo = 0.0
    hi = max(float(np.nanmax(x)), float(np.nanmax(y))) * 1.05
    ax.plot([lo, hi], [lo, hi], color="black", linestyle="--", linewidth=1.0, alpha=0.45, label=r"$y=x$")
    ax.set_ylim(0.0, float(np.nanmax(y)) * 1.05)
    if tight_xlim:
        x_pad = 0.05 * (float(np.nanmax(x)) - float(np.nanmin(x)))
        ax.set_xlim(0.0, float(np.nanmax(x)) + x_pad)
    else:
        ax.set_xlim(0.0, hi)

    ax.set_xlabel(r"Empirical left side: average regret $\overline{\Delta}_T(\pi^{\mathrm{TS}})$")
    ax.set_ylabel(
        r"One-arm TS RHS: "
        r"$\sqrt{\Gamma^\theta(\pi^{\mathrm{TS}}) I(\theta_{1:T};Y_{1:T})/T}$"
    )
    ax.set_title(
        rf"Matched RBF GP, $\lambda=0$: empirical regret vs theta-information bound ($C={_fmt(C)}$)"
    )
    ax.grid(True, alpha=0.22)
    ax.legend(loc="lower right")
    ax.text(
        0.01,
        0.02,
        r"point label = $(\tau,\nu^2,\sigma_Y^2)$",
        transform=ax.transAxes,
        fontsize=9,
        alpha=0.75,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_IN)
    parser.add_argument("--T", type=int, default=300)
    parser.add_argument("--C", type=float, default=1.0)
    args = parser.parse_args()

    rows = _load_rows(args.input)
    out_rows = []
    for r in rows:
        tau = float(r["tau"])
        nu2 = float(r["nu2"])
        sigma2_y = float(r["sigma2_y"])
        mi = _theta_y_mutual_information(T=int(args.T), tau=tau, nu2=nu2, sigma2_y=sigma2_y)
        gamma = _gamma_theta_bound(nu2=nu2, sigma2_y=sigma2_y, C=float(args.C))
        rhs = float(np.sqrt(gamma * mi / float(args.T)))
        rr = dict(r)
        rr.update(
            {
                "T": int(args.T),
                "C": float(args.C),
                "theta_y_mi": mi,
                "gamma_theta_bound": gamma,
                "theta_info_rhs_bound": rhs,
                "satisfies_theta_info_bound": bool(float(r["mean_average_regret"]) <= rhs),
            }
        )
        out_rows.append(rr)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"GP_lambda0_avg_regret_vs_theta_info_bound_C{_fmt(args.C)}"
    json_path = OUT_DIR / f"{stem}.json"
    csv_path = OUT_DIR / f"{stem}.csv"
    png_path = OUT_DIR / f"{stem}.png"
    tight_path = OUT_DIR / f"{stem}_tight_xlim.png"

    json_path.write_text(json.dumps({"rows": out_rows}, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "tau",
            "nu2",
            "sigma2_y",
            "n_runs",
            "mean_cumulative_regret",
            "mean_average_regret",
            "std_average_regret",
            "T",
            "C",
            "theta_y_mi",
            "gamma_theta_bound",
            "theta_info_rhs_bound",
            "satisfies_theta_info_bound",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in out_rows:
            writer.writerow({k: r.get(k) for k in fieldnames})

    _make_plot(out_rows, png_path, C=float(args.C), tight_xlim=False)
    _make_plot(out_rows, tight_path, C=float(args.C), tight_xlim=True)

    n_ok = sum(bool(r["satisfies_theta_info_bound"]) for r in out_rows)
    print(f"rows={len(out_rows)} satisfies={n_ok}/{len(out_rows)}")
    print(json_path)
    print(csv_path)
    print(png_path)
    print(tight_path)


if __name__ == "__main__":
    main()
