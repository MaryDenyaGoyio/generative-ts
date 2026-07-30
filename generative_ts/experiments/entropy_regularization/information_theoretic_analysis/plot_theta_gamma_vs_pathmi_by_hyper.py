from __future__ import annotations
from generative_ts.paths import PLOTS_ROOT as ARTIFACT_PLOTS_ROOT

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr


from generative_ts.paths import PLOTS_ROOT
DEFAULT_INPUT = (
    PLOTS_ROOT
    / "ts"
    / "theta_feedback_bound_suffix_learned_gp"
    / "GP_learned_lmbd0_close0.05_K1_start_t10_regret_vs_maxGamma_pathMI_bound.json"
)
OUT_DIR = ARTIFACT_PLOTS_ROOT / "ts" / "theta_gamma_vs_pathmi_by_hyper"


def _load_rows(path: Path) -> list[dict]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    rows = obj["rows"] if isinstance(obj, dict) and "rows" in obj else obj
    if not isinstance(rows, list):
        raise ValueError(f"expected a JSON list or an object with rows: {path}")
    return rows


def _gamma_theta_t_from_ts(row: dict) -> np.ndarray:
    with np.load(row["ts_path"], allow_pickle=True) as data:
        a_pi = np.asarray(data["a_pi"])
        mu = np.asarray(data["mu_sample"][:, :, 0, 0], dtype=float)
        std = np.asarray(data["std_sample"][:, :, 0, 0], dtype=float)
        n_reps = np.asarray(data["n_reps"], dtype=int) if "n_reps" in data else np.ones(mu.shape[0], dtype=int)

    if not np.all(n_reps == 1):
        raise ValueError(f"raw TS paths are not stored for n_reps>1: {row['ts_path']}")
    if not np.all((a_pi == 0) | (a_pi == 1)):
        raise ValueError(f"a_pi must be binary: {row['ts_path']}")

    sigma2_y = float(row["sigma2_y_model"])
    z = mu / np.maximum(std, 1e-12)
    phi = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
    delta_t = np.nanmean(std * phi, axis=0)
    info_t = np.nanmean(ndtr(z) * 0.5 * np.log1p((std * std) / sigma2_y), axis=0)
    return np.divide(delta_t * delta_t, info_t, out=np.full_like(delta_t, np.nan), where=info_t > 1e-15)


def _gamma_theta(row: dict, mode: str) -> float:
    if mode == "max":
        return float(row["max_suffix_GammaTheta_t"])

    gamma_t = _gamma_theta_t_from_ts(row)
    start_idx = int(row["start_t"]) - 1
    suffix = gamma_t[start_idx:]
    if mode == "mean":
        return float(np.nanmean(suffix))
    if mode == "last":
        return float(gamma_t[-1])
    raise ValueError(f"unknown gamma mode: {mode}")


def _gamma_label(mode: str, start_t: int) -> str:
    if mode == "max":
        return rf"$\Gamma^\theta=\max_{{t\geq {start_t}}}\Gamma^\theta_t$"
    if mode == "mean":
        return rf"$\Gamma^\theta=T'^{-1}\sum_{{t\geq {start_t}}}\Gamma^\theta_t$"
    if mode == "last":
        return r"$\Gamma^\theta=\Gamma^\theta_T$"
    raise ValueError(f"unknown gamma mode: {mode}")


def _plot(rows: list[dict], out_path: Path) -> None:
    gamma_mode = rows[0].get("gamma_mode", "max") if rows else "max"
    gamma = np.asarray([float(r["Gamma_theta"]) for r in rows], dtype=float)
    info = np.asarray([float(r["theta_path_mi"]) / float(r["T"]) for r in rows], dtype=float)
    nu2 = np.asarray([float(r["nu2_true"]) for r in rows], dtype=float)
    start_t = int(rows[0]["start_t"]) if rows else 10

    fig, ax = plt.subplots(figsize=(8.8, 6.8))
    sc = ax.scatter(
        gamma,
        info,
        c=nu2,
        cmap="viridis",
        s=42,
        alpha=0.88,
        edgecolors="k",
        linewidths=0.25,
    )
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label(r"true $\nu^2$")

    ax.set_xlabel(_gamma_label(gamma_mode, start_t))
    ax.set_ylabel(r"$I^\theta/T=I(\theta_{1:T};\mathcal{F}_T)/T$")
    ax.set_title(
        r"Original one-arm TS: $\Gamma^\theta$ vs $I^\theta$"
        "\n"
        rf"one point per learned RBF hyperparameter set, Gamma summary = {gamma_mode}"
    )
    ax.grid(True, alpha=0.22)
    ax.set_xlim(0.0, float(np.nanmax(gamma)) * 1.08)
    ax.set_ylim(0.0, float(np.nanmax(info)) * 1.08)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_three_color(rows: list[dict], out_path: Path) -> None:
    gamma_mode = rows[0].get("gamma_mode", "max") if rows else "max"
    gamma = np.asarray([float(r["Gamma_theta"]) for r in rows], dtype=float)
    info = np.asarray([float(r["theta_path_mi"]) / float(r["T"]) for r in rows], dtype=float)
    start_t = int(rows[0]["start_t"]) if rows else 10
    color_specs = [
        ("tau_true", r"color = true $\tau$", r"$\tau$"),
        ("sigma2_y_true", r"color = true $\sigma_Y^2$", r"$\sigma_Y^2$"),
        ("nu2_true", r"color = true $\nu^2$", r"$\nu^2$"),
    ]

    x_hi = float(np.nanmax(gamma)) * 1.08
    y_hi = float(np.nanmax(info)) * 1.08
    fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.2), sharex=True, sharey=True)
    for ax, (key, title, label) in zip(axes, color_specs):
        color = np.asarray([float(r[key]) for r in rows], dtype=float)
        sc = ax.scatter(
            gamma,
            info,
            c=color,
            cmap="viridis",
            s=34,
            alpha=0.88,
            edgecolors="k",
            linewidths=0.22,
        )
        ax.set_title(title)
        ax.set_xlim(0.0, x_hi)
        ax.set_ylim(0.0, y_hi)
        ax.grid(True, alpha=0.22)
        cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label(label)

    axes[0].set_ylabel(r"$I^\theta/T=I(\theta_{1:T};\mathcal{F}_T)/T$")
    for ax in axes:
        ax.set_xlabel(_gamma_label(gamma_mode, start_t))

    fig.suptitle(
        r"Original one-arm TS: $\Gamma^\theta$ vs $I^\theta$"
        "\n"
        rf"one point per learned RBF hyperparameter set, Gamma summary = {gamma_mode}",
        y=1.04,
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _write_summary(rows: list[dict], out_path: Path) -> None:
    summary = [
        {
            "tau_true": float(r["tau_true"]),
            "nu2_true": float(r["nu2_true"]),
            "sigma2_y_true": float(r["sigma2_y_true"]),
            "gamma_mode": r["gamma_mode"],
            "Gamma_theta": float(r["Gamma_theta"]),
            "I_theta": float(r["theta_path_mi"]),
            "I_theta_over_T": float(r["theta_path_mi"]) / float(r["T"]),
            "start_t": int(r["start_t"]),
            "run_dir": r["run_dir"],
        }
        for r in rows
    ]
    out_path.write_text(json.dumps({"rows": summary}, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--gamma-mode", choices=["max", "mean", "last"], default="max")
    args = parser.parse_args()

    rows = _load_rows(args.input)
    rows = [{**r, "gamma_mode": args.gamma_mode, "Gamma_theta": _gamma_theta(r, args.gamma_mode)} for r in rows]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    stem = f"GP_learned_lmbd0_close0.05_K1_start_t10_GammaTheta_{args.gamma_mode}_vs_ITheta_over_T_by_hyper"
    png_path = args.out_dir / f"{stem}.png"
    three_path = args.out_dir / f"{stem}_three_color_subplots.png"
    json_path = args.out_dir / f"{stem}.json"
    _plot(rows, png_path)
    _plot_three_color(rows, three_path)
    _write_summary(rows, json_path)

    gamma = np.asarray([float(r["Gamma_theta"]) for r in rows], dtype=float)
    info = np.asarray([float(r["theta_path_mi"]) / float(r["T"]) for r in rows], dtype=float)
    print(f"rows={len(rows)}")
    print(f"GammaTheta range=({np.nanmin(gamma):.6g}, {np.nanmax(gamma):.6g})")
    print(f"ITheta range=({np.nanmin(info):.6g}, {np.nanmax(info):.6g})")
    print(png_path)
    print(three_path)
    print(json_path)


if __name__ == "__main__":
    main()
