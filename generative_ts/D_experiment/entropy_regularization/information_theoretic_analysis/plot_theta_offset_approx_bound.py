from __future__ import annotations
from generative_ts.paths import PLOTS_ROOT as ARTIFACT_PLOTS_ROOT

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr

from plot_theta_feedback_bound_suffix import (
    OUT_DIR as FEEDBACK_OUT_DIR,
    SAVE_ROOT,
    _add_bound_stats,
    _fmt,
    _select_candidates,
)


from generative_ts.paths import PROJECT_ROOT as ROOT
OUT_DIR = ARTIFACT_PLOTS_ROOT / "ts" / "theta_offset_approx_bound"


def _dataset_path(run_dir: Path) -> Path:
    cfg_path = run_dir / "config.json"
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    ds = Path(cfg["dataset_path"])
    if not ds.is_absolute():
        ds = ROOT / ds
    return ds


def _rbf_cov(T: int, tau: float, nu2: float) -> np.ndarray:
    t = np.arange(int(T), dtype=np.float64)
    diff = t[:, None] - t[None, :]
    return np.exp(-0.5 * (diff * diff) / (float(tau) ** 2)) + float(nu2) * np.ones((T, T), dtype=np.float64)


def _estimate_global_offset(theta: np.ndarray, tau: float, nu2: float) -> np.ndarray:
    """Return E[B | theta_1:T] under theta_t = G_t + B.

    This estimates the latent global offset from the saved true latent path.
    It is for post-hoc analysis, not an online statistic available to TS.
    """

    theta = np.asarray(theta, dtype=np.float64)
    if float(nu2) <= 0.0:
        return np.zeros(theta.shape[0], dtype=np.float64)
    T = theta.shape[1]
    omega = _rbf_cov(T=T, tau=float(tau), nu2=float(nu2))
    eye = np.eye(T, dtype=np.float64)
    for jitter in (1e-10, 1e-9, 1e-8, 1e-7, 1e-6):
        try:
            chol = np.linalg.cholesky(omega + jitter * eye)
            break
        except np.linalg.LinAlgError:
            chol = None
    if chol is None:
        raise np.linalg.LinAlgError("failed to factor global-offset covariance")
    ones = np.ones(T, dtype=np.float64)
    # omega^{-1} theta^T via two triangular solves.
    y = np.linalg.solve(chol, theta.T)
    sol = np.linalg.solve(chol.T, y)
    return float(nu2) * (ones @ sol)


def _full_data_s_infty(T: int, tau: float, nu2: float, sigma2_y: float) -> float:
    omega = _rbf_cov(T=int(T), tau=float(tau), nu2=float(nu2))
    if int(T) <= 1:
        return float(math.sqrt(max(float(omega[0, 0]), 0.0)))
    obs = np.arange(int(T) - 1, dtype=int)
    target = int(T) - 1
    C = omega[np.ix_(obs, obs)] + float(sigma2_y) * np.eye(len(obs), dtype=np.float64)
    k = omega[target, obs]
    eye = np.eye(C.shape[0], dtype=np.float64)
    for jitter in (1e-10, 1e-9, 1e-8, 1e-7, 1e-6):
        try:
            chol = np.linalg.cholesky(C + jitter * eye)
            break
        except np.linalg.LinAlgError:
            chol = None
    if chol is None:
        raise np.linalg.LinAlgError("failed to factor full-data filtering covariance")
    y = np.linalg.solve(chol, k)
    sol = np.linalg.solve(chol.T, y)
    var = float(omega[target, target] - k @ sol)
    return float(math.sqrt(max(var, 0.0)))


def _add_offset_approx_stats(row: dict, start_t: int, use_model_hyper_for_b: bool, s_source: str) -> dict:
    row = _add_bound_stats(row, start_t=start_t)
    run_dir = Path(row["run_dir"])
    ds = _dataset_path(run_dir)
    theta_all = np.load(ds / "latent_theta.npy").astype(np.float64)[..., 0]

    with np.load(row["ts_path"], allow_pickle=True) as data:
        mu = np.asarray(data["mu_sample"][:, :, 0, 0], dtype=np.float64)
        std = np.asarray(data["std_sample"][:, :, 0, 0], dtype=np.float64)
        instance_idx = np.asarray(data["instance_idx"], dtype=int)

    theta = theta_all[instance_idx]
    start_idx = int(start_t) - 1
    sigma2_y = float(row["sigma2_y_model"])

    tau_for_b = float(row["tau_model"] if use_model_hyper_for_b else row["tau_true"])
    nu2_for_b = float(row["nu2_model"] if use_model_hyper_for_b else row["nu2_true"])
    b_hat = _estimate_global_offset(theta, tau=tau_for_b, nu2=nu2_for_b)
    if s_source == "ts_suffix":
        s_inf = np.mean(std[:, start_idx:], axis=1)
        s_source_label = "ts_suffix_mean"
    elif s_source == "full":
        s_full = _full_data_s_infty(
            T=std.shape[1],
            tau=float(row["tau_model"]),
            nu2=float(row["nu2_model"]),
            sigma2_y=float(row["sigma2_y_model"]),
        )
        s_inf = np.full_like(b_hat, fill_value=s_full, dtype=np.float64)
        s_source_label = "full_data_filtering_limit"
    else:
        raise ValueError(f"unknown s_source={s_source!r}")
    s_inf = np.maximum(s_inf, 1e-12)
    z_b = b_hat / s_inf
    l_inf = 0.5 * np.log1p((s_inf * s_inf) / sigma2_y)
    phi = np.exp(-0.5 * z_b * z_b) / math.sqrt(2.0 * math.pi)
    Phi = ndtr(z_b)

    delta_i = s_inf * phi
    info_i = Phi * l_inf
    delta_bar = float(np.mean(delta_i))
    info_bar = float(np.mean(info_i))
    gamma_bar = float(delta_bar * delta_bar / info_bar) if info_bar > 1e-15 else float("nan")
    approx_bound_avg = float(math.sqrt(gamma_bar * info_bar)) if info_bar > 1e-15 else float("nan")

    # Diagnostic alternative: use the empirical late-time Z variance around the offset center.
    z_emp = mu[:, start_idx:] / std[:, start_idx:]
    v_b_emp = np.var(z_emp - z_b[:, None], axis=1)
    denom = np.sqrt(1.0 + v_b_emp)
    phi_g = np.exp(-0.5 * (z_b / denom) ** 2) / math.sqrt(2.0 * math.pi)
    Phi_g = ndtr(z_b / denom)
    delta_g_i = s_inf * phi_g / denom
    info_g_i = l_inf * Phi_g
    delta_g_bar = float(np.mean(delta_g_i))
    info_g_bar = float(np.mean(info_g_i))
    gamma_g_bar = float(delta_g_bar * delta_g_bar / info_g_bar) if info_g_bar > 1e-15 else float("nan")
    approx_gaussian_bound_avg = float(math.sqrt(gamma_g_bar * info_g_bar)) if info_g_bar > 1e-15 else float("nan")

    regret_avg = float(row["mean_suffix_average_regret"])
    old_bound_avg = float(row["theta_feedback_bound_avg"])
    return {
        **row,
        "b_hyper_source": "model" if use_model_hyper_for_b else "true",
        "s_source": s_source_label,
        "b_hat_mean": float(np.mean(b_hat)),
        "b_hat_std": float(np.std(b_hat)),
        "s_inf_mean": float(np.mean(s_inf)),
        "s_inf_std": float(np.std(s_inf)),
        "z_b_mean": float(np.mean(z_b)),
        "z_b_abs_mean": float(np.mean(np.abs(z_b))),
        "approx_delta_avg": delta_bar,
        "approx_info_avg": info_bar,
        "approx_gamma": gamma_bar,
        "offset_approx_bound_avg": approx_bound_avg,
        "offset_approx_bound_sum": approx_bound_avg * float(row["Tprime"]),
        "offset_approx_ratio_to_regret": approx_bound_avg / regret_avg if regret_avg > 0 else float("nan"),
        "old_bound_ratio_to_regret": old_bound_avg / regret_avg if regret_avg > 0 else float("nan"),
        "approx_gaussian_v_mean": float(np.mean(v_b_emp)),
        "approx_gaussian_delta_avg": delta_g_bar,
        "approx_gaussian_info_avg": info_g_bar,
        "approx_gaussian_gamma": gamma_g_bar,
        "offset_approx_gaussian_bound_avg": approx_gaussian_bound_avg,
        "offset_approx_gaussian_ratio_to_regret": approx_gaussian_bound_avg / regret_avg if regret_avg > 0 else float("nan"),
    }


def _write_rows(rows: list[dict], csv_path: Path, json_path: Path) -> None:
    json_path.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
    preferred = [
        "tau_true",
        "nu2_true",
        "sigma2_y_true",
        "tau_model",
        "nu2_model",
        "sigma2_y_model",
        "max_log_error",
        "start_t",
        "Tprime",
        "mean_suffix_average_regret",
        "theta_feedback_bound_avg",
        "offset_approx_bound_avg",
        "offset_approx_gaussian_bound_avg",
        "offset_approx_ratio_to_regret",
        "offset_approx_gaussian_ratio_to_regret",
        "old_bound_ratio_to_regret",
        "b_hyper_source",
        "b_hat_mean",
        "b_hat_std",
        "s_inf_mean",
        "s_inf_std",
        "z_b_mean",
        "z_b_abs_mean",
        "approx_delta_avg",
        "approx_info_avg",
        "approx_gamma",
        "approx_gaussian_v_mean",
        "run_dir",
    ]
    extras = sorted({k for r in rows for k in r.keys()} - set(preferred))
    fieldnames = preferred + extras
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows([{k: r.get(k) for k in fieldnames} for r in rows])


def _make_plot(rows: list[dict], out_path: Path, y_key: str, ylabel: str, tight_xlim: bool) -> None:
    x = np.asarray([r["mean_suffix_average_regret"] for r in rows], dtype=float)
    y = np.asarray([r[y_key] for r in rows], dtype=float)
    c = np.asarray([r["nu2_true"] for r in rows], dtype=float)

    fig, ax = plt.subplots(figsize=(11.5, 8.0))
    sc = ax.scatter(x, y, c=c, cmap="viridis", s=34, alpha=0.9, edgecolors="k", linewidths=0.25)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label(r"true $\nu^2$")

    for r in rows:
        ax.annotate(
            rf"({_fmt(r['tau_true'])},{_fmt(r['nu2_true'])},{_fmt(r['sigma2_y_true'])})",
            (float(r["mean_suffix_average_regret"]), float(r[y_key])),
            xytext=(2, 2),
            textcoords="offset points",
            fontsize=4.8,
            alpha=0.68,
        )

    hi = max(float(np.nanmax(x)), float(np.nanmax(y))) * 1.06
    ax.plot([0.0, hi], [0.0, hi], color="black", linestyle="--", linewidth=1.0, alpha=0.45, label=r"$y=x$")
    ax.set_ylim(0.0, float(np.nanmax(y)) * 1.08)
    ax.set_xlim(0.0, float(np.nanmax(x)) * 1.08 if tight_xlim else hi)
    ax.set_xlabel(r"Empirical suffix average regret")
    ax.set_ylabel(ylabel)
    ax.set_title(
        r"Late-time global-offset approximation: regret vs approximate bound"
        "\n"
        r"labels = $(\tau,\nu^2,\sigma_Y^2)$, learned RBF GP with $\lambda=0$"
    )
    ax.grid(True, alpha=0.22)
    ax.legend(loc="best")
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _make_comparison_plot(rows: list[dict], out_path: Path) -> None:
    x = np.asarray([r["mean_suffix_average_regret"] for r in rows], dtype=float)
    y_old = np.asarray([r["theta_feedback_bound_avg"] for r in rows], dtype=float)
    y_app = np.asarray([r["offset_approx_bound_avg"] for r in rows], dtype=float)

    fig, ax = plt.subplots(figsize=(11.5, 8.0))
    ax.scatter(x, y_old, color="tab:blue", s=28, alpha=0.55, label="current max-Gamma feedback bound")
    ax.scatter(x, y_app, color="tab:orange", s=32, alpha=0.9, edgecolors="k", linewidths=0.2, label="offset plug-in approximation")
    for xx, yo, ya in zip(x, y_old, y_app):
        ax.plot([xx, xx], [yo, ya], color="0.55", linewidth=0.5, alpha=0.35)
    hi = max(float(np.nanmax(x)), float(np.nanmax(y_old)), float(np.nanmax(y_app))) * 1.06
    ax.plot([0.0, hi], [0.0, hi], color="black", linestyle="--", linewidth=1.0, alpha=0.45, label=r"$y=x$")
    ax.set_xlim(0.0, float(np.nanmax(x)) * 1.08)
    ax.set_ylim(0.0, hi)
    ax.set_xlabel(r"Empirical suffix average regret")
    ax.set_ylabel(r"Average regret bound / approximation")
    ax.set_title(r"Current bound vs late-time global-offset approximation")
    ax.grid(True, alpha=0.22)
    ax.legend(loc="best")
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-root", type=Path, default=SAVE_ROOT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--start-t", type=int, default=5)
    parser.add_argument("--max-log-error", type=float, default=0.05)
    parser.add_argument("--no-dedupe", action="store_true")
    parser.add_argument("--use-model-hyper-for-b", action="store_true")
    parser.add_argument("--s-source", choices=["full", "ts_suffix"], default="full")
    args = parser.parse_args()

    candidates = _select_candidates(
        save_root=args.save_root,
        max_log_error=float(args.max_log_error),
        dedupe=not bool(args.no_dedupe),
    )
    rows = [
        _add_offset_approx_stats(
            r,
            start_t=int(args.start_t),
            use_model_hyper_for_b=bool(args.use_model_hyper_for_b),
            s_source=str(args.s_source),
        )
        for r in candidates
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    source = "modelB" if args.use_model_hyper_for_b else "trueB"
    stem = (
        f"GP_learned_lmbd0_close{float(args.max_log_error):g}"
        f"_K1_start_t{int(args.start_t)}_offset_approx_{source}_S{args.s_source}"
    )
    csv_path = args.out_dir / f"{stem}.csv"
    json_path = args.out_dir / f"{stem}.json"
    png_path = args.out_dir / f"{stem}_regret_vs_plugin_bound.png"
    tight_path = args.out_dir / f"{stem}_regret_vs_plugin_bound_tight_xlim.png"
    gaussian_path = args.out_dir / f"{stem}_regret_vs_gaussianZ_bound.png"
    comparison_path = args.out_dir / f"{stem}_comparison_with_current_bound.png"

    _write_rows(rows, csv_path=csv_path, json_path=json_path)
    _make_plot(
        rows,
        png_path,
        y_key="offset_approx_bound_avg",
        ylabel=r"Late-time offset plug-in approximation",
        tight_xlim=False,
    )
    _make_plot(
        rows,
        tight_path,
        y_key="offset_approx_bound_avg",
        ylabel=r"Late-time offset plug-in approximation",
        tight_xlim=True,
    )
    _make_plot(
        rows,
        gaussian_path,
        y_key="offset_approx_gaussian_bound_avg",
        ylabel=r"Late-time offset Gaussian-$Z$ approximation",
        tight_xlim=True,
    )
    _make_comparison_plot(rows, comparison_path)

    ratios = np.asarray([r["offset_approx_ratio_to_regret"] for r in rows], dtype=float)
    old_ratios = np.asarray([r["old_bound_ratio_to_regret"] for r in rows], dtype=float)
    print(
        json.dumps(
            {
                "rows": len(rows),
                "start_t": int(args.start_t),
                "max_log_error": float(args.max_log_error),
                "approx_ratio_mean": float(np.nanmean(ratios)),
                "approx_ratio_median": float(np.nanmedian(ratios)),
                "old_ratio_mean": float(np.nanmean(old_ratios)),
                "old_ratio_median": float(np.nanmedian(old_ratios)),
            },
            indent=2,
        )
    )
    print(png_path)
    print(tight_path)
    print(gaussian_path)
    print(comparison_path)
    print(csv_path)
    print(json_path)


if __name__ == "__main__":
    main()
