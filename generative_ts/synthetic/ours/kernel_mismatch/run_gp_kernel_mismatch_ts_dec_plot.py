from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from generative_ts.bandit.dec import run_reg_dec
from generative_ts.bandit.run_ts import ts_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOG_ROOT = PROJECT_ROOT / "logs"

RQ_SUMMARY = LOG_ROOT / "gp_on_rq_lmbd_train_summary.json"
MATERN_SUMMARY = LOG_ROOT / "gp_on_matern_lmbd_train_summary.json"


def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def _lmbd_level(lmbd: float) -> float:
    if lmbd <= 0:
        return 0.0
    return float(np.clip(1.0 + np.log10(float(lmbd) / 0.01), 1.0, 3.0))


def _tau_cmap():
    return plt.cm.coolwarm_r


def _point_gray(lmbd: float):
    g = 1.0 - _lmbd_level(float(lmbd)) / 3.0
    return (g, g, g)


def _rows(summary_path: Path, sigma2: float, nu2: float):
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    out = []
    for row in data:
        if abs(float(row["sigma2_Y_true"]) - sigma2) > 1e-12:
            continue
        if abs(float(row["nu2_true"]) - nu2) > 1e-12:
            continue
        out.append(row)
    return out


def _filter_exact(rows, key: str, value: float | None):
    if value is None:
        return rows
    return [r for r in rows if abs(float(r[key]) - float(value)) <= 1e-12]


def _load_reg_metrics(run_name: str):
    run_dir = PROJECT_ROOT / "generative_ts" / "artifacts" / "saves" / "GP" / run_name
    ts_path = run_dir / "ts" / "TS_K1.npz"
    dec_path = run_dir / "ts" / "DEC_K1.npz"
    with np.load(ts_path) as dts:
        reg_star_pi = np.asarray(dts["reg_star_pi"], dtype=float)
    with np.load(dec_path) as ddc:
        reg_star_dag = np.asarray(ddc["reg_star_dag"], dtype=float)
        reg_dag_pi = np.asarray(ddc["reg_dag_pi"], dtype=float)
    return {
        "reg_star_pi": float(np.nanmean(np.cumsum(reg_star_pi, axis=-1)[..., -1])),
        "reg_star_dag": float(np.nanmean(np.cumsum(reg_star_dag, axis=-1)[..., -1])),
        "reg_dag_pi": float(np.nanmean(np.cumsum(reg_dag_pi, axis=-1)[..., -1])),
    }


def _ts_complete(run_dir: Path) -> bool:
    ts_path = run_dir / "ts" / "TS_K1.npz"
    if not ts_path.exists():
        return False
    try:
        with np.load(ts_path) as dts:
            return all(k in dts for k in ("a_pi", "reg_star_pi", "theta_samples"))
    except Exception:
        return False


def _dec_complete(run_dir: Path, n_rows: int = 1000) -> bool:
    dec_path = run_dir / "ts" / "DEC_K1.npz"
    if not dec_path.exists():
        return False
    try:
        with np.load(dec_path) as ddc:
            if ("reg_star_dag" not in ddc) or ("reg_dag_pi" not in ddc):
                return False
            reg_star_dag = np.asarray(ddc["reg_star_dag"], dtype=float)
            if reg_star_dag.ndim != 2 or reg_star_dag.shape[0] != int(n_rows):
                return False
            return int(np.any(np.isfinite(reg_star_dag), axis=1).sum()) == int(n_rows)
    except Exception:
        return False


def _plot_lmbd_reg_rq(rows, sigma2: float, nu2: float):
    out_dir = PROJECT_ROOT / "generative_ts" / "artifacts" / "plots" / "ts" / "lmbd_reg_by_τ_α"
    out_dir.mkdir(parents=True, exist_ok=True)
    alpha_vals = sorted({float(r["alpha_true"]) for r in rows})
    tau_vals = sorted({float(r["tau_true"]) for r in rows})
    tau_norm = plt.Normalize(vmin=min(tau_vals), vmax=max(tau_vals))
    cmap = _tau_cmap()

    for metric, fname_metric, ylabel in (
        ("reg_star_pi", "reg", "cumulative regret"),
        ("reg_star_dag", "reg_star_dag", "reg*†"),
        ("reg_dag_pi", "reg_dag_pi", "reg†ᴨ"),
    ):
        fig, axes = plt.subplots(1, len(alpha_vals), figsize=(4.8 * len(alpha_vals), 4.8), squeeze=False)
        axes = axes[0]
        y_top = 0.0
        for alpha in alpha_vals:
            alpha_rows = [r for r in rows if abs(float(r["alpha_true"]) - alpha) <= 1e-12]
            for tau in tau_vals:
                pair = sorted(
                    [r for r in alpha_rows if abs(float(r["tau_true"]) - tau) <= 1e-12],
                    key=lambda r: float(r["lmbd"]),
                )
                if not pair:
                    continue
                zero = min(pair, key=lambda r: abs(float(r["lmbd"])))
                y_top = max(y_top, 2.0 * max(0.0, float(zero[metric])))
        if y_top <= 0:
            y_top = 1.0

        for ax, alpha in zip(axes, alpha_vals):
            alpha_rows = [r for r in rows if abs(float(r["alpha_true"]) - alpha) <= 1e-12]
            for tau in tau_vals:
                pair = sorted(
                    [r for r in alpha_rows if abs(float(r["tau_true"]) - tau) <= 1e-12],
                    key=lambda r: float(r["lmbd"]),
                )
                if not pair:
                    continue
                x = np.asarray([float(r["lmbd"]) for r in pair], dtype=float)
                y = np.asarray([float(r[metric]) for r in pair], dtype=float)
                color = cmap(tau_norm(tau))
                ax.plot(x, y, color=color, linewidth=1.8, alpha=0.95, label=f"τ={_fmt(tau)}")
                for xx, yy, lmbd in zip(x, y, x):
                    ax.scatter([xx], [yy], s=30, color=[_point_gray(float(lmbd))], edgecolors="k", linewidths=0.3, zorder=3)
            ax.set_title(f"α={_fmt(alpha)}")
            ax.set_xlabel("lmbd")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)
            if metric == "reg_dag_pi":
                vals = [float(r[metric]) for r in alpha_rows]
                ymin = min(0.0, float(np.nanmin(vals)) if vals else 0.0)
                ymin = 1.1 * ymin if ymin < 0 else ymin
                ax.set_ylim(ymin, y_top)
            else:
                ax.set_ylim(0.0, y_top)
            ax.legend(fontsize=8, loc="upper right")

        fig.suptitle(f"GP on RQ data: {ylabel} vs lmbd for σ²ʏ={_fmt(sigma2)}, ν²={_fmt(nu2)}")
        cax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=tau_norm, cmap=cmap), cax=cax)
        cb.ax.tick_params(labelsize=8)
        cax.text(0.5, -0.04, "τ", transform=cax.transAxes, ha="center", va="top")
        out = out_dir / f"GP_on_RQ_lmbd_{fname_metric}_by_τ_α_for_σ²ʏ={_fmt(sigma2)}_ν²={_fmt(nu2)}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)


def _plot_lmbd_reg_matern(rows, sigma2: float, nu2: float):
    out_dir = PROJECT_ROOT / "generative_ts" / "artifacts" / "plots" / "ts" / "lmbd_reg_by_τ_β"
    out_dir.mkdir(parents=True, exist_ok=True)
    beta_vals = sorted({float(r["beta_true"]) for r in rows})
    tau_vals = sorted({float(r["tau_true"]) for r in rows})
    tau_norm = plt.Normalize(vmin=min(tau_vals), vmax=max(tau_vals))
    cmap = _tau_cmap()

    for metric, fname_metric, ylabel in (
        ("reg_star_pi", "reg", "cumulative regret"),
        ("reg_star_dag", "reg_star_dag", "reg*†"),
        ("reg_dag_pi", "reg_dag_pi", "reg†ᴨ"),
    ):
        fig, axes = plt.subplots(1, len(beta_vals), figsize=(4.8 * len(beta_vals), 4.8), squeeze=False)
        axes = axes[0]
        y_top = 0.0
        for beta in beta_vals:
            beta_rows = [r for r in rows if abs(float(r["beta_true"]) - beta) <= 1e-12]
            for tau in tau_vals:
                pair = sorted(
                    [r for r in beta_rows if abs(float(r["tau_true"]) - tau) <= 1e-12],
                    key=lambda r: float(r["lmbd"]),
                )
                if not pair:
                    continue
                zero = min(pair, key=lambda r: abs(float(r["lmbd"])))
                y_top = max(y_top, 2.0 * max(0.0, float(zero[metric])))
        if y_top <= 0:
            y_top = 1.0

        for ax, beta in zip(axes, beta_vals):
            beta_rows = [r for r in rows if abs(float(r["beta_true"]) - beta) <= 1e-12]
            for tau in tau_vals:
                pair = sorted(
                    [r for r in beta_rows if abs(float(r["tau_true"]) - tau) <= 1e-12],
                    key=lambda r: float(r["lmbd"]),
                )
                if not pair:
                    continue
                x = np.asarray([float(r["lmbd"]) for r in pair], dtype=float)
                y = np.asarray([float(r[metric]) for r in pair], dtype=float)
                color = cmap(tau_norm(tau))
                ax.plot(x, y, color=color, linewidth=1.8, alpha=0.95, label=f"τ={_fmt(tau)}")
                for xx, yy, lmbd in zip(x, y, x):
                    ax.scatter([xx], [yy], s=30, color=[_point_gray(float(lmbd))], edgecolors="k", linewidths=0.3, zorder=3)
            ax.set_title(f"β={_fmt(beta)}")
            ax.set_xlabel("lmbd")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)
            if metric == "reg_dag_pi":
                vals = [float(r[metric]) for r in beta_rows]
                ymin = min(0.0, float(np.nanmin(vals)) if vals else 0.0)
                ymin = 1.1 * ymin if ymin < 0 else ymin
                ax.set_ylim(ymin, y_top)
            else:
                ax.set_ylim(0.0, y_top)
            ax.legend(fontsize=8, loc="upper right")

        fig.suptitle(f"GP on Matern data: {ylabel} vs lmbd for σ²ʏ={_fmt(sigma2)}, ν²={_fmt(nu2)}")
        cax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=tau_norm, cmap=cmap), cax=cax)
        cb.ax.tick_params(labelsize=8)
        cax.text(0.5, -0.04, "τ", transform=cax.transAxes, ha="center", va="top")
        out = out_dir / f"GP_on_Matern_lmbd_{fname_metric}_by_τ_β_for_σ²ʏ={_fmt(sigma2)}_ν²={_fmt(nu2)}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)


def _plot_scatter_rq(rows, sigma2: float, nu2: float):
    out_dir = PROJECT_ROOT / "generative_ts" / "artifacts" / "plots" / "ts" / "reg*†_reg†ᴨ_by_τ_α_each_lmbd"
    out_dir.mkdir(parents=True, exist_ok=True)
    alpha_vals = sorted({float(r["alpha_true"]) for r in rows})
    tau_vals = sorted({float(r["tau_true"]) for r in rows})
    tau_norm = plt.Normalize(vmin=min(tau_vals), vmax=max(tau_vals))
    cmap = _tau_cmap()

    fig, axes = plt.subplots(1, len(alpha_vals), figsize=(5.2 * len(alpha_vals), 5.2), squeeze=False)
    axes = axes[0]
    all_vals = []
    for r in rows:
        all_vals.extend([float(r["reg_star_dag"]), float(r["reg_dag_pi"])])
    lo, hi = (0.0, 1.0) if not all_vals else (float(np.nanmin(all_vals)), float(np.nanmax(all_vals)))
    if abs(hi - lo) <= 1e-12:
        lo, hi = lo - 1.0, hi + 1.0
    pad = 0.05 * (hi - lo)
    lo, hi = lo - pad, hi + pad

    for ax, alpha in zip(axes, alpha_vals):
        alpha_rows = [r for r in rows if abs(float(r["alpha_true"]) - alpha) <= 1e-12]
        baseline_lines = []
        for tau in tau_vals:
            pair = sorted(
                [r for r in alpha_rows if abs(float(r["tau_true"]) - tau) <= 1e-12],
                key=lambda r: float(r["lmbd"]),
            )
            if not pair:
                continue
            color = cmap(tau_norm(tau))
            xs = np.asarray([float(r["reg_star_dag"]) for r in pair], dtype=float)
            ys = np.asarray([float(r["reg_dag_pi"]) for r in pair], dtype=float)
            ls = np.asarray([float(r["lmbd"]) for r in pair], dtype=float)
            zero_idx = np.where(np.isclose(ls, 0.0, atol=1e-12))[0]
            if zero_idx.size:
                baseline_lines.append((color, float(xs[zero_idx[0]] + ys[zero_idx[0]])))
            for i in range(len(pair) - 1):
                ax.annotate("", xy=(xs[i + 1], ys[i + 1]), xytext=(xs[i], ys[i]),
                            arrowprops={"arrowstyle": "->", "color": color, "lw": 1.8, "alpha": 0.95,
                                        "shrinkA": 0, "shrinkB": 0}, zorder=2)
            ax.plot([], [], color=color, linewidth=2.0, label=f"τ={_fmt(tau)}")
            for x, y, lmbd in zip(xs, ys, ls):
                ax.scatter([x], [y], s=42, color=[_point_gray(float(lmbd))], edgecolors="k", linewidths=0.35, zorder=3)
        for color, z0 in baseline_lines:
            ax.plot([lo, hi], [z0 - lo, z0 - hi], linestyle="--", linewidth=1.2, alpha=0.35, color=color, zorder=1)
        ax.axhline(0.0, color="black", linewidth=1.0, alpha=0.35)
        ax.axvline(0.0, color="black", linewidth=1.0, alpha=0.35)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_box_aspect(1)
        ax.set_title(f"α={_fmt(alpha)}")
        ax.set_xlabel("reg*†")
        ax.set_ylabel("reg†ᴨ")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8, loc="upper right")

    fig.suptitle(f"GP on RQ data: reg*† vs reg†ᴨ by τ, α and lmbd for σ²ʏ={_fmt(sigma2)}, ν²={_fmt(nu2)}")
    cax_tau = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    cb_tau = fig.colorbar(plt.cm.ScalarMappable(norm=tau_norm, cmap=cmap), cax=cax_tau)
    cb_tau.ax.tick_params(labelsize=8)
    cax_tau.text(0.5, -0.04, "τ", transform=cax_tau.transAxes, ha="center", va="top")
    out = out_dir / f"GP_on_RQ_reg*†_reg†ᴨ_by_τ_α_each_lmbd_for_σ²ʏ={_fmt(sigma2)}_ν²={_fmt(nu2)}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_scatter_matern(rows, sigma2: float, nu2: float):
    out_dir = PROJECT_ROOT / "generative_ts" / "artifacts" / "plots" / "ts" / "reg*†_reg†ᴨ_by_τ_β_each_lmbd"
    out_dir.mkdir(parents=True, exist_ok=True)
    beta_vals = sorted({float(r["beta_true"]) for r in rows})
    tau_vals = sorted({float(r["tau_true"]) for r in rows})
    tau_norm = plt.Normalize(vmin=min(tau_vals), vmax=max(tau_vals))
    cmap = _tau_cmap()

    fig, axes = plt.subplots(1, len(beta_vals), figsize=(5.2 * len(beta_vals), 5.2), squeeze=False)
    axes = axes[0]
    all_vals = []
    for r in rows:
        all_vals.extend([float(r["reg_star_dag"]), float(r["reg_dag_pi"])])
    lo, hi = (0.0, 1.0) if not all_vals else (float(np.nanmin(all_vals)), float(np.nanmax(all_vals)))
    if abs(hi - lo) <= 1e-12:
        lo, hi = lo - 1.0, hi + 1.0
    pad = 0.05 * (hi - lo)
    lo, hi = lo - pad, hi + pad

    for ax, beta in zip(axes, beta_vals):
        beta_rows = [r for r in rows if abs(float(r["beta_true"]) - beta) <= 1e-12]
        baseline_lines = []
        for tau in tau_vals:
            pair = sorted(
                [r for r in beta_rows if abs(float(r["tau_true"]) - tau) <= 1e-12],
                key=lambda r: float(r["lmbd"]),
            )
            if not pair:
                continue
            color = cmap(tau_norm(tau))
            xs = np.asarray([float(r["reg_star_dag"]) for r in pair], dtype=float)
            ys = np.asarray([float(r["reg_dag_pi"]) for r in pair], dtype=float)
            ls = np.asarray([float(r["lmbd"]) for r in pair], dtype=float)
            zero_idx = np.where(np.isclose(ls, 0.0, atol=1e-12))[0]
            if zero_idx.size:
                baseline_lines.append((color, float(xs[zero_idx[0]] + ys[zero_idx[0]])))
            for i in range(len(pair) - 1):
                ax.annotate("", xy=(xs[i + 1], ys[i + 1]), xytext=(xs[i], ys[i]),
                            arrowprops={"arrowstyle": "->", "color": color, "lw": 1.8, "alpha": 0.95,
                                        "shrinkA": 0, "shrinkB": 0}, zorder=2)
            ax.plot([], [], color=color, linewidth=2.0, label=f"τ={_fmt(tau)}")
            for x, y, lmbd in zip(xs, ys, ls):
                ax.scatter([x], [y], s=42, color=[_point_gray(float(lmbd))], edgecolors="k", linewidths=0.35, zorder=3)
        for color, z0 in baseline_lines:
            ax.plot([lo, hi], [z0 - lo, z0 - hi], linestyle="--", linewidth=1.2, alpha=0.35, color=color, zorder=1)
        ax.axhline(0.0, color="black", linewidth=1.0, alpha=0.35)
        ax.axvline(0.0, color="black", linewidth=1.0, alpha=0.35)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_box_aspect(1)
        ax.set_title(f"β={_fmt(beta)}")
        ax.set_xlabel("reg*†")
        ax.set_ylabel("reg†ᴨ")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8, loc="upper right")

    fig.suptitle(f"GP on Matern data: reg*† vs reg†ᴨ by τ, β and lmbd for σ²ʏ={_fmt(sigma2)}, ν²={_fmt(nu2)}")
    cax_tau = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    cb_tau = fig.colorbar(plt.cm.ScalarMappable(norm=tau_norm, cmap=cmap), cax=cax_tau)
    cb_tau.ax.tick_params(labelsize=8)
    cax_tau.text(0.5, -0.04, "τ", transform=cax_tau.transAxes, ha="center", va="top")
    out = out_dir / f"GP_on_Matern_reg*†_reg†ᴨ_by_τ_β_each_lmbd_for_σ²ʏ={_fmt(sigma2)}_ν²={_fmt(nu2)}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _run_family(rows, label: str):
    run_dirs = [PROJECT_ROOT / "generative_ts" / "artifacts" / "saves" / "GP" / r["run"] for r in rows]
    ts_pending = [rd for rd in run_dirs if not _ts_complete(rd)]
    print(f"[{label}] TS target runs={len(ts_pending)}", flush=True)
    ts_bar = tqdm(ts_pending, desc=f"{label} TS", unit="run")
    for run_dir in ts_bar:
        ts_model(
            run_dir=run_dir,
            num_arms=1,
            n_samples=1,
            n_reps=1,
            use_gpu=True,
            gpu_device="cuda:0",
            strict_gpu=True,
            force_recompute=False,
        )

    dec_pending = [rd for rd in run_dirs if not _dec_complete(rd, n_rows=1000)]
    print(f"[{label}] DEC target runs={len(dec_pending)}", flush=True)
    dec_bar = tqdm(dec_pending, desc=f"{label} DEC", unit="run")
    for run_dir in dec_bar:
        # This pipeline only needs regret decomposition terms, not full posterior tracks.
        updated, total = run_reg_dec(run_dir, idx=None, force=False, gpu_device="cuda:0", reg_only=True)
        dec_bar.set_postfix(updated=f"{updated}/{total}")

    enriched = []
    for row in rows:
        run_dir = PROJECT_ROOT / "generative_ts" / "artifacts" / "saves" / "GP" / row["run"]
        ts_path = run_dir / "ts" / "TS_K1.npz"
        dec_path = run_dir / "ts" / "DEC_K1.npz"
        if not ts_path.exists() or not dec_path.exists():
            continue
        metrics = _load_reg_metrics(row["run"])
        enriched.append({**row, **metrics})
    return enriched


def main() -> None:
    sigma2 = 0.1
    nu2 = 10.0
    rq_alpha = os.environ.get("RQ_ALPHA")
    matern_beta = os.environ.get("MATERN_BETA")
    rq_alpha = None if rq_alpha in (None, "") else float(rq_alpha)
    matern_beta = None if matern_beta in (None, "") else float(matern_beta)

    rq_rows = _rows(RQ_SUMMARY, sigma2=sigma2, nu2=nu2)
    matern_rows = _rows(MATERN_SUMMARY, sigma2=sigma2, nu2=nu2)
    rq_rows = _filter_exact(rq_rows, "alpha_true", rq_alpha)
    matern_rows = _filter_exact(matern_rows, "beta_true", matern_beta)

    rq_enriched = _run_family(rq_rows, "GP_on_RQ")
    matern_enriched = _run_family(matern_rows, "GP_on_Matern")

    _plot_lmbd_reg_rq(rq_enriched, sigma2=sigma2, nu2=nu2)
    _plot_scatter_rq(rq_enriched, sigma2=sigma2, nu2=nu2)
    _plot_lmbd_reg_matern(matern_enriched, sigma2=sigma2, nu2=nu2)
    _plot_scatter_matern(matern_enriched, sigma2=sigma2, nu2=nu2)

    summary = {
        "sigma2": sigma2,
        "nu2": nu2,
        "rq_alpha": rq_alpha,
        "matern_beta": matern_beta,
        "rq_runs": len(rq_enriched),
        "matern_runs": len(matern_enriched),
    }
    out = PROJECT_ROOT / "logs" / "gp_kernel_mismatch_ts_dec_summary.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] summary saved to {out}", flush=True)


if __name__ == "__main__":
    main()
