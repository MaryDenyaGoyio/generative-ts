from __future__ import annotations
from generative_ts.paths import PLOTS_ROOT as ARTIFACT_PLOTS_ROOT, SAVES_ROOT as ARTIFACT_SAVES_ROOT

import csv
import json
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, SymLogNorm
import numpy as np
from scipy.special import ndtr


from generative_ts.paths import PROJECT_ROOT as ROOT
SAVE_ROOT = ARTIFACT_SAVES_ROOT / "GP"
OUT_DIR = ARTIFACT_PLOTS_ROOT / "ts" / "satisficing_ts_bound"

RUN_RE = re.compile(
    r"(?P<stamp>[^/]+)_GP_lmbd(?P<lmbd>[0-9.]+)_data_gp_T(?P<T>[0-9]+)"
    r"_τ(?P<tau>[0-9.]+)_ν²(?P<nu2>[0-9.]+)_σ²ʏ(?P<sigma2_y>[0-9.]+)$"
)


def _fmt(v: float) -> str:
    x = float(v)
    return str(int(x)) if x.is_integer() else f"{x:g}"


def _parse_run(run_dir: Path) -> dict | None:
    match = RUN_RE.match(run_dir.name)
    if match is None:
        return None
    return {
        "T": int(match.group("T")),
        "tau_true": float(match.group("tau")),
        "nu2_true": float(match.group("nu2")),
        "sigma2_y_true": float(match.group("sigma2_y")),
        "lmbd": float(match.group("lmbd")),
    }


def _load_hyper(run_dir: Path) -> dict | None:
    path = run_dir / "gp_hyper_final.json"
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {
        "tau_model": float(raw["tau"]),
        "nu2_model": float(raw["nu2"]),
        "sigma2_y_model": float(raw["sigma2_Y"]),
        "ent_lambda": float(raw.get("ent_lambda", 0.0)),
    }


def _theta_info_from_ts(ts_path: Path, sigma2_y: float):
    with np.load(ts_path, allow_pickle=True) as ts:
        a_pi = np.asarray(ts["a_pi"])
        mu = np.asarray(ts["mu_sample"][:, :, 0, 0], dtype=float)
        std = np.asarray(ts["std_sample"][:, :, 0, 0], dtype=float)
        c = np.asarray(ts["fixed_arm_values"], dtype=float)[:, None] if "fixed_arm_values" in ts else 0.0
        n_reps = np.asarray(ts["n_reps"], dtype=int) if "n_reps" in ts else np.ones(a_pi.shape[0], dtype=int)

    if not np.all(n_reps == 1):
        raise ValueError("raw TS paths are not stored for n_reps>1")
    if not np.all((a_pi == 0) | (a_pi == 1)):
        raise ValueError("a_pi must be binary")

    z = (mu - c) / np.maximum(std, 1e-12)
    conditional_info = ndtr(z) * 0.5 * np.log1p((std * std) / float(sigma2_y))
    info_t = np.nanmean(conditional_info, axis=0)

    # Path-wise I(theta_{1:T}; F_T), computed by the same Gaussian sequential
    # increments as Plot 3. Reward is observed exactly when the stochastic arm is
    # selected.
    path_mi = np.nanmean((a_pi == 0).astype(float) * 0.5 * np.log1p((std * std) / float(sigma2_y)))
    path_mi *= float(a_pi.shape[1])
    return info_t, float(path_mi)


def _stats_for_run(run_dir: Path, start_t: int, gamma_mode: str = "max") -> dict | None:
    meta = _parse_run(run_dir)
    if meta is None:
        return None
    hyper = _load_hyper(run_dir)
    if hyper is None:
        return None

    ts_path = run_dir / "ts" / "TS_K1.npz"
    dec_path = run_dir / "ts" / "DEC_K1.npz"
    if not ts_path.exists() or not dec_path.exists():
        return None

    try:
        theta_info_t, theta_path_mi = _theta_info_from_ts(ts_path, sigma2_y=float(hyper["sigma2_y_model"]))
    except ValueError:
        return None

    with np.load(dec_path, allow_pickle=True) as dec:
        if ("reg_star_dag" not in dec) or ("reg_dag_pi" not in dec):
            return None
        reg_star_dag = np.asarray(dec["reg_star_dag"], dtype=float)
        reg_dag_pi = np.asarray(dec["reg_dag_pi"], dtype=float)

    start_idx = int(start_t) - 1
    if start_idx < 0 or start_idx >= reg_dag_pi.shape[1]:
        return None

    delta_dag_pi_t = np.nanmean(reg_dag_pi, axis=0)
    gamma_dag_theta_t = np.divide(
        delta_dag_pi_t * delta_dag_pi_t,
        theta_info_t,
        out=np.full_like(delta_dag_pi_t, np.nan, dtype=float),
        where=theta_info_t > 1e-15,
    )

    tprime = int(reg_dag_pi.shape[1] - start_idx)
    star_dag_avg = float(np.nanmean(np.nansum(reg_star_dag[:, start_idx:], axis=1)) / tprime)
    dag_pi_avg = float(np.nanmean(np.nansum(reg_dag_pi[:, start_idx:], axis=1)) / tprime)
    total_avg = star_dag_avg + dag_pi_avg
    gamma_suffix = gamma_dag_theta_t[start_idx:]
    max_gamma = float(np.nanmax(gamma_suffix))
    mean_gamma = float(np.nanmean(gamma_suffix))
    last_gamma = float(gamma_dag_theta_t[-1])
    if gamma_mode == "max":
        gamma_for_bound = max_gamma
    elif gamma_mode == "mean":
        gamma_for_bound = mean_gamma
    elif gamma_mode == "last":
        gamma_for_bound = last_gamma
    else:
        raise ValueError(f"unknown gamma_mode={gamma_mode!r}")
    sat_bound = float(math.sqrt(tprime * gamma_for_bound * theta_path_mi) / tprime)
    total_bound = star_dag_avg + sat_bound

    return {
        **meta,
        **hyper,
        "run_dir": str(run_dir),
        "start_t": int(start_t),
        "Tprime": tprime,
        "star_dag_avg": star_dag_avg,
        "dag_pi_avg": dag_pi_avg,
        "total_avg_regret": total_avg,
        "theta_path_mi": theta_path_mi,
        "gamma_mode": gamma_mode,
        "Gamma_for_bound": gamma_for_bound,
        "max_dag_theta_Gamma": max_gamma,
        "mean_dag_theta_Gamma": mean_gamma,
        "last_dag_theta_Gamma": last_gamma,
        "satisficing_theta_bound_avg": sat_bound,
        "total_theta_bound_avg": total_bound,
        "satisficing_only_satisfies_bound": bool(dag_pi_avg <= sat_bound),
        "satisfies_bound": bool(total_avg <= total_bound),
    }


def _write_rows(rows: list[dict], stem: str) -> tuple[Path, Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / f"{stem}.json"
    csv_path = OUT_DIR / f"{stem}.csv"
    json_path.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
    fields = [
        "tau_true",
        "nu2_true",
        "sigma2_y_true",
        "lmbd",
        "tau_model",
        "nu2_model",
        "sigma2_y_model",
        "start_t",
        "Tprime",
        "star_dag_avg",
        "dag_pi_avg",
        "total_avg_regret",
        "theta_path_mi",
        "gamma_mode",
        "Gamma_for_bound",
        "max_dag_theta_Gamma",
        "mean_dag_theta_Gamma",
        "last_dag_theta_Gamma",
        "satisficing_theta_bound_avg",
        "total_theta_bound_avg",
        "satisficing_only_satisfies_bound",
        "satisfies_bound",
        "run_dir",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{k: r.get(k) for k in fields} for r in rows])
    return csv_path, json_path


def _plot_bound(rows: list[dict], stem: str) -> Path:
    x = np.asarray([r["dag_pi_avg"] for r in rows], dtype=float)
    y = np.asarray([r["satisficing_theta_bound_avg"] for r in rows], dtype=float)
    c = np.asarray([r["lmbd"] for r in rows], dtype=float)
    path = OUT_DIR / f"{stem}.png"
    fig, ax = plt.subplots(figsize=(11.5, 8.2))
    positive = c[c > 0.0]
    norm = None
    if positive.size:
        norm = SymLogNorm(linthresh=float(np.nanmin(positive)), vmin=0.0, vmax=float(np.nanmax(c)), base=10)
    sc = ax.scatter(x, y, c=c, cmap="viridis", norm=norm, s=18, alpha=0.72, edgecolors="none")
    cbar = fig.colorbar(sc, ax=ax, label=r"$\lambda$ (symlog)")
    if positive.size:
        ticks = [0.0, 0.01, 0.1, 1.0]
        cbar.set_ticks([t for t in ticks if t <= float(np.nanmax(c))])
    hi = max(float(np.nanmax(x)), float(np.nanmax(y))) * 1.05
    ax.plot([0, hi], [0, hi], color="black", linestyle="--", linewidth=1.0, alpha=0.45)
    ax.set_xlim(0, float(np.nanmax(x)) * 1.08)
    ax.set_ylim(0, float(np.nanmax(y)) * 1.08)
    ax.set_xlabel(r"Empirical average regret: $\Delta(\pi;A^\dagger)$")
    ax.set_ylabel(
        r"$\sqrt{T'\Gamma^{\dagger,\theta}"
        r"I(\theta_{1:T};\mathcal{F}_T)}/T'$"
    )
    gamma_mode = rows[0].get("gamma_mode", "max") if rows else "max"
    ax.set_title(
        "RBF data - RBF model: satisficing TS term with theta-information"
        f"\nGamma summary = {gamma_mode}"
    )
    ax.grid(True, alpha=0.22)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_bound_four_color(rows: list[dict], stem: str) -> Path:
    x = np.asarray([r["dag_pi_avg"] for r in rows], dtype=float)
    y = np.asarray([r["satisficing_theta_bound_avg"] for r in rows], dtype=float)
    gamma_mode = rows[0].get("gamma_mode", "max") if rows else "max"
    path = OUT_DIR / f"{stem}_four_color_subplots.png"

    color_specs = [
        ("tau_true", r"color = true $\tau$", r"$\tau$", None),
        ("sigma2_y_true", r"color = true $\sigma_Y^2$", r"$\sigma_Y^2$", None),
        ("nu2_true", r"color = true $\nu^2$", r"$\nu^2$", None),
        ("lmbd", r"color = $\lambda$", r"$\lambda$ (symlog)", "symlog"),
    ]
    hi = max(float(np.nanmax(x)), float(np.nanmax(y))) * 1.05
    x_hi = float(np.nanmax(x)) * 1.08
    y_hi = float(np.nanmax(y)) * 1.08

    fig, axes = plt.subplots(1, 4, figsize=(25.0, 6.2), sharex=True, sharey=True)
    for ax, (key, title, label, scale) in zip(axes, color_specs):
        color = np.asarray([float(r[key]) for r in rows], dtype=float)
        norm = Normalize(vmin=float(np.nanmin(color)), vmax=float(np.nanmax(color)))
        if scale == "symlog":
            positive = color[color > 0.0]
            if positive.size:
                norm = SymLogNorm(
                    linthresh=float(np.nanmin(positive)),
                    vmin=0.0,
                    vmax=float(np.nanmax(color)),
                    base=10,
                )
        sc = ax.scatter(
            x,
            y,
            c=color,
            cmap="viridis",
            norm=norm,
            s=14,
            alpha=0.72,
            edgecolors="none",
        )
        ax.plot([0, hi], [0, hi], color="black", linestyle="--", linewidth=1.0, alpha=0.45)
        ax.set_xlim(0, x_hi)
        ax.set_ylim(0, y_hi)
        ax.set_title(title)
        ax.grid(True, alpha=0.22)
        cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label(label)
        if scale == "symlog":
            ticks = [0.0, 0.01, 0.1, 1.0]
            cbar.set_ticks([t for t in ticks if t <= float(np.nanmax(color))])

    axes[0].set_ylabel(
        r"$\sqrt{T'\Gamma^{\dagger,\theta}"
        r"I(\theta_{1:T};\mathcal{F}_T)}/T'$"
    )
    for ax in axes:
        ax.set_xlabel(r"Empirical average regret: $\Delta(\pi;A^\dagger)$")

    fig.suptitle(
        "RBF data - RBF model: satisficing TS term with theta-information"
        "\n"
        f"Gamma summary = {gamma_mode}",
        y=1.04,
    )
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _gamma_summary_label(gamma_mode: str, start_t: int) -> str:
    if gamma_mode == "max":
        return rf"$\Gamma^{{\dagger,\theta}}=\max_{{t\geq {start_t}}}\Gamma_t^{{\dagger,\theta}}$"
    if gamma_mode == "last":
        return r"$\Gamma^{\dagger,\theta}=\Gamma_T^{\dagger,\theta}$"
    if gamma_mode == "mean":
        return rf"$\Gamma^{{\dagger,\theta}}=T'^{-1}\sum_{{t\geq {start_t}}}\Gamma_t^{{\dagger,\theta}}$"
    raise ValueError(f"unknown gamma_mode={gamma_mode!r}")


def _plot_gamma_vs_info_four_color(rows: list[dict], stem: str, view: str = "full") -> Path:
    x = np.asarray([r["Gamma_for_bound"] for r in rows], dtype=float)
    y = np.asarray([r["theta_path_mi"] / float(r["T"]) for r in rows], dtype=float)
    gamma_mode = rows[0].get("gamma_mode", "max") if rows else "max"
    start_t = int(rows[0]["start_t"]) if rows else 10
    suffix = "Gamma_vs_ITheta_over_T_four_color_subplots"
    if view != "full":
        suffix += f"_{view}"
    path = OUT_DIR / f"{stem}_{suffix}.png"

    color_specs = [
        ("tau_true", r"color = true $\tau$", r"$\tau$", None),
        ("sigma2_y_true", r"color = true $\sigma_Y^2$", r"$\sigma_Y^2$", None),
        ("nu2_true", r"color = true $\nu^2$", r"$\nu^2$", None),
        ("lmbd", r"color = $\lambda$", r"$\lambda$ (symlog)", "symlog"),
    ]
    if view == "zoom99":
        x_hi = float(np.nanquantile(x, 0.99))
    else:
        x_hi = float(np.nanmax(x)) * 1.08
    y_hi = float(np.nanmax(y)) * 1.08

    fig, axes = plt.subplots(1, 4, figsize=(25.0, 6.2), sharex=True, sharey=True)
    for ax, (key, title, label, scale) in zip(axes, color_specs):
        color = np.asarray([float(r[key]) for r in rows], dtype=float)
        norm = None
        if scale == "symlog":
            positive = color[color > 0.0]
            if positive.size:
                norm = SymLogNorm(
                    linthresh=float(np.nanmin(positive)),
                    vmin=0.0,
                    vmax=float(np.nanmax(color)),
                    base=10,
                )
        if view == "zoom99":
            clipped = x > x_hi
            x_plot = np.minimum(x, x_hi)
        else:
            clipped = np.zeros_like(x, dtype=bool)
            x_plot = x

        sc = ax.scatter(
            x_plot[~clipped],
            y[~clipped],
            c=color[~clipped],
            cmap="viridis",
            norm=norm,
            s=14,
            alpha=0.72,
            edgecolors="none",
        )
        if np.any(clipped):
            ax.scatter(
                x_plot[clipped],
                y[clipped],
                c=color[clipped],
                cmap="viridis",
                norm=norm,
                s=24,
                alpha=0.78,
                edgecolors="k",
                linewidths=0.2,
                marker=">",
            )
        elif view != "zoom99":
            # Keep the colorbar mappable identical across branches.
            pass
        if view == "loglog_equal":
            positive = np.concatenate([x[x > 0.0], y[y > 0.0]])
            lo = float(np.nanmin(positive)) * 0.9
            hi = float(np.nanmax(positive)) * 1.12
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
        elif view in {"logx", "loglog"}:
            positive_x = x[x > 0.0]
            if positive_x.size == x.size:
                ax.set_xscale("log")
                ax.set_xlim(float(np.nanmin(positive_x)) * 0.9, float(np.nanmax(positive_x)) * 1.12)
            else:
                ax.set_xscale("symlog", linthresh=1e-3)
                ax.set_xlim(0.0, float(np.nanmax(x)) * 1.12)
        else:
            ax.set_xlim(0.0, x_hi)
        if view == "loglog":
            positive_y = y[y > 0.0]
            ax.set_yscale("log")
            ax.set_ylim(float(np.nanmin(positive_y)) * 0.9, float(np.nanmax(positive_y)) * 1.12)
        elif view != "loglog_equal":
            ax.set_ylim(0.0, y_hi)
        ax.set_title(title)
        ax.grid(True, alpha=0.22)
        cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label(label)
        if scale == "symlog":
            ticks = [0.0, 0.01, 0.1, 1.0]
            cbar.set_ticks([t for t in ticks if t <= float(np.nanmax(color))])

    axes[0].set_ylabel(r"$I^\theta/T=I(\theta_{1:T};\mathcal{F}_T)/T$")
    for ax in axes:
        ax.set_xlabel(_gamma_summary_label(str(gamma_mode), start_t))

    fig.suptitle(
        r"Satisficing decomposition: $\Gamma^{\dagger,\theta}$ vs $I^\theta/T$"
        "\n"
        f"Gamma summary = {gamma_mode}, view = {view}",
        y=1.04,
    )
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_timewise(run_dir: Path, start_t: int) -> tuple[Path, Path]:
    hyper = _load_hyper(run_dir)
    if hyper is None:
        raise RuntimeError(f"missing hyperparameters for {run_dir}")
    meta = _parse_run(run_dir)
    if meta is None:
        raise RuntimeError(f"not an RBF GP run: {run_dir}")

    theta_info_t, _ = _theta_info_from_ts(run_dir / "ts" / "TS_K1.npz", sigma2_y=float(hyper["sigma2_y_model"]))
    with np.load(run_dir / "ts" / "DEC_K1.npz", allow_pickle=True) as dec:
        reg_dag_pi = np.asarray(dec["reg_dag_pi"], dtype=float)
    delta_t = np.nanmean(reg_dag_pi, axis=0)
    gamma_t = np.divide(
        delta_t * delta_t,
        theta_info_t,
        out=np.full_like(delta_t, np.nan, dtype=float),
        where=theta_info_t > 1e-15,
    )
    t = np.arange(1, gamma_t.size + 1)

    stem = (
        f"RBF_satisficing_theta_timewise_tau_{_fmt(meta['tau_true'])}"
        f"_nu2_{_fmt(meta['nu2_true'])}_sigma2y_{_fmt(meta['sigma2_y_true'])}"
        f"_lmbd_{_fmt(meta['lmbd'])}"
    )
    json_path = OUT_DIR / f"{stem}.json"
    png_path = OUT_DIR / f"{stem}.png"
    json_path.write_text(
        json.dumps(
            {
                "run_dir": str(run_dir),
                "rows": [
                    {"t": int(tt), "Gamma_dag_theta_t": float(g), "I_theta_t": float(i), "Delta_dag_pi_t": float(d)}
                    for tt, g, i, d in zip(t, gamma_t, theta_info_t, delta_t)
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    fig, ax = plt.subplots(figsize=(9, 7))
    sc = ax.scatter(gamma_t, theta_info_t, c=t, cmap="viridis", s=28, alpha=0.9, edgecolors="k", linewidths=0.2)
    fig.colorbar(sc, ax=ax, label=r"time $t$")
    for tt in [1, 2, 5, 10, 25, 50, 100, 150, 200, 250, 300]:
        if tt <= gamma_t.size:
            ax.annotate(str(tt), (gamma_t[tt - 1], theta_info_t[tt - 1]), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.set_xlim(0.0, float(np.nanmax(gamma_t)) * 1.08)
    ax.set_ylim(0.0, float(np.nanmax(theta_info_t)) * 1.08)
    ax.set_xlabel(r"$\Gamma_t^{\dagger,\theta}$")
    ax.set_ylabel(r"$I^\theta_t$")
    ax.set_title(
        rf"Satisficing decomposition, theta-information: $(\tau,\nu^2,\sigma_Y^2,\lambda)="
        rf"({_fmt(meta['tau_true'])},{_fmt(meta['nu2_true'])},{_fmt(meta['sigma2_y_true'])},{_fmt(meta['lmbd'])})$"
    )
    ax.grid(True, alpha=0.24)
    fig.savefig(png_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return png_path, json_path


def main() -> None:
    start_t = 10
    produced: list[Path] = []
    for gamma_mode in ["max", "last", "mean"]:
        rows = []
        for dec_path in sorted(SAVE_ROOT.glob("*/ts/DEC_K1.npz")):
            run_dir = dec_path.parents[1]
            if _parse_run(run_dir) is None:
                continue
            row = _stats_for_run(run_dir, start_t=start_t, gamma_mode=gamma_mode)
            if row is not None:
                rows.append(row)
        rows.sort(key=lambda r: (r["tau_true"], r["nu2_true"], r["sigma2_y_true"], r["lmbd"], r["run_dir"]))
        stem = f"RBF_satisficing_theta_dagpi_vs_bound_start_t{start_t}_gamma_{gamma_mode}"
        csv_path, json_path = _write_rows(rows, stem)
        png_path = _plot_bound(rows, stem)
        four_path = _plot_bound_four_color(rows, stem)
        gamma_info_path = _plot_gamma_vs_info_four_color(rows, stem)
        gamma_info_zoom_path = _plot_gamma_vs_info_four_color(rows, stem, view="zoom99")
        gamma_info_log_path = _plot_gamma_vs_info_four_color(rows, stem, view="logx")
        gamma_info_loglog_path = _plot_gamma_vs_info_four_color(rows, stem, view="loglog")
        gamma_info_loglog_equal_path = _plot_gamma_vs_info_four_color(rows, stem, view="loglog_equal")
        produced.extend([png_path, four_path, gamma_info_path, gamma_info_zoom_path, gamma_info_log_path, gamma_info_loglog_path, gamma_info_loglog_equal_path, csv_path, json_path])
        n_ok = sum(bool(r["satisficing_only_satisfies_bound"]) for r in rows)
        print(f"mode={gamma_mode} rows={len(rows)} satisfies={n_ok}/{len(rows)}")
        print(png_path)
        print(four_path)
        print(gamma_info_path)
        print(gamma_info_zoom_path)
        print(gamma_info_log_path)
        print(gamma_info_loglog_path)
        print(gamma_info_loglog_equal_path)
        print(csv_path)
        print(json_path)

    target = SAVE_ROOT / "260306_075312_GP_lmbd0_data_gp_T300_τ5_ν²5_σ²ʏ0.1"
    time_png, time_json = _plot_timewise(target, start_t=start_t)
    print(time_png)
    print(time_json)


if __name__ == "__main__":
    main()
