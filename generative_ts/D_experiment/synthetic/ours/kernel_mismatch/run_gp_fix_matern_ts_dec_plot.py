from __future__ import annotations
from generative_ts.paths import LOGS_ROOT as ARTIFACT_LOGS_ROOT, PLOTS_ROOT as ARTIFACT_PLOTS_ROOT, SAVES_ROOT as ARTIFACT_SAVES_ROOT

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from generative_ts.C_analysis.regret_decomposition.decomposition import run_reg_dec
from generative_ts.D_experiment.synthetic.execution import ts_model


from generative_ts.paths import PROJECT_ROOT
SUMMARY_PATH = ARTIFACT_LOGS_ROOT / "gp_fix_on_matern_tau5_beta2p5_summary.json"
SAVE_ROOT = ARTIFACT_SAVES_ROOT / "GP_fix"
OUT_ROOT = ARTIFACT_PLOTS_ROOT / "ts" / "gp_fix_on_matern"
OUT_ROOT.mkdir(parents=True, exist_ok=True)


def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def _rows() -> list[dict]:
    rows = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    rows = sorted(rows, key=lambda r: float(r["model_tau_fixed"]))
    return rows


def _ts_complete(run_dir: Path) -> bool:
    ts_path = run_dir / "ts" / "TS_K1.npz"
    if not ts_path.exists():
        return False
    try:
        with np.load(ts_path) as d:
            return all(k in d for k in ("a_pi", "reg_star_pi", "theta_samples", "instance_idx"))
    except Exception:
        return False


def _dec_complete(run_dir: Path) -> bool:
    ts_path = run_dir / "ts" / "TS_K1.npz"
    dec_path = run_dir / "ts" / "DEC_K1.npz"
    if (not ts_path.exists()) or (not dec_path.exists()):
        return False
    try:
        with np.load(ts_path) as dts:
            n_rows = int(np.asarray(dts["instance_idx"]).shape[0])
        with np.load(dec_path) as ddc:
            if ("reg_star_dag" not in ddc) or ("reg_dag_pi" not in ddc):
                return False
            rsd = np.asarray(ddc["reg_star_dag"], dtype=float)
            if rsd.ndim != 2 or rsd.shape[0] != n_rows:
                return False
            return int(np.any(np.isfinite(rsd), axis=1).sum()) == n_rows
    except Exception:
        return False


def _load_reg_metrics(run_dir: Path) -> dict:
    with np.load(run_dir / "ts" / "TS_K1.npz") as dts:
        reg_star_pi = np.asarray(dts["reg_star_pi"], dtype=float)
    with np.load(run_dir / "ts" / "DEC_K1.npz") as ddc:
        reg_star_dag = np.asarray(ddc["reg_star_dag"], dtype=float)
        reg_dag_pi = np.asarray(ddc["reg_dag_pi"], dtype=float)
    return {
        "reg_star_pi": float(np.nanmean(np.cumsum(reg_star_pi, axis=-1)[..., -1])),
        "reg_star_dag": float(np.nanmean(np.cumsum(reg_star_dag, axis=-1)[..., -1])),
        "reg_dag_pi": float(np.nanmean(np.cumsum(reg_dag_pi, axis=-1)[..., -1])),
    }


def _plot_line(rows: list[dict]) -> Path:
    xs = np.asarray([float(r["model_tau_fixed"]) for r in rows], dtype=float)
    y_reg = np.asarray([float(r["reg_star_pi"]) for r in rows], dtype=float)
    y_sd = np.asarray([float(r["reg_star_dag"]) for r in rows], dtype=float)
    y_dp = np.asarray([float(r["reg_dag_pi"]) for r in rows], dtype=float)

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.plot(xs, y_reg, marker="o", color="royalblue", linewidth=1.8, label="reg")
    ax.plot(xs, y_sd, marker="o", color="crimson", linewidth=1.8, label="reg*†")
    ax.plot(xs, y_dp, marker="o", color="seagreen", linewidth=1.8, label="reg†ᴨ")
    ax.axhline(0.0, color="k", linewidth=1.0, alpha=0.5)
    ax.set_xlabel("fixed model τ")
    ax.set_ylabel("cumulative regret")
    ax.set_title("GP_fix on Matern data: regret decomposition by fixed model τ")
    ax.grid(True, alpha=0.3)
    ax.legend()
    out = OUT_ROOT / "GP_fix_on_Matern_tau5_beta2.5_dataσ²ʏ0.1_reg_by_modelτ.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_scatter(rows: list[dict]) -> Path:
    xs = np.asarray([float(r["reg_star_dag"]) for r in rows], dtype=float)
    ys = np.asarray([float(r["reg_dag_pi"]) for r in rows], dtype=float)
    taus = np.asarray([float(r["model_tau_fixed"]) for r in rows], dtype=float)

    norm = plt.Normalize(vmin=float(np.min(taus)), vmax=float(np.max(taus)))
    cmap = plt.cm.coolwarm_r

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.plot(xs, ys, color="0.7", linewidth=1.2, zorder=1)
    for x, y, tau in zip(xs, ys, taus):
        ax.scatter([x], [y], s=90, color=[cmap(norm(tau))], edgecolors="k", linewidths=0.8, zorder=3)
        ax.annotate(f"τ={_fmt(tau)}", (x, y), xytext=(6, 6), textcoords="offset points", fontsize=9)
    all_vals = np.concatenate([xs, ys])
    lo = min(0.0, float(np.nanmin(all_vals)))
    hi = float(np.nanmax(all_vals))
    if abs(hi - lo) <= 1e-12:
        hi = lo + 1.0
    pad = 0.05 * (hi - lo)
    lo -= pad
    hi += pad
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("reg*†")
    ax.set_ylabel("reg†ᴨ")
    ax.set_title("GP_fix on Matern data: reg*† vs reg†ᴨ by fixed model τ")
    ax.grid(True, alpha=0.3)
    out = OUT_ROOT / "GP_fix_on_Matern_tau5_beta2.5_dataσ²ʏ0.1_reg*†_reg†ᴨ_by_modelτ.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    rows = _rows()

    for row in tqdm(rows, desc="TS", unit="run"):
        run_dir = SAVE_ROOT / str(row["run"])
        if not _ts_complete(run_dir):
            ts_model(
                run_dir=run_dir,
                num_arms=1,
                n_samples=1,
                n_reps=1,
                force_recompute=False,
                use_gpu=True,
                gpu_device="cuda:0",
                strict_gpu=True,
            )

    for row in tqdm(rows, desc="DEC", unit="run"):
        run_dir = SAVE_ROOT / str(row["run"])
        if not _dec_complete(run_dir):
            run_reg_dec(
                run_dir,
                idx=None,
                num_arms=1,
                force=False,
                gpu_device="cuda:0",
                reg_only=True,
                show_progress=False,
                use_batched=False,
            )

    out_rows = []
    for row in rows:
        run_dir = SAVE_ROOT / str(row["run"])
        metrics = _load_reg_metrics(run_dir)
        merged = dict(row)
        merged.update(metrics)
        out_rows.append(merged)

    summary_out = OUT_ROOT / "GP_fix_on_Matern_tau5_beta2.5_dataσ²ʏ0.1_ts_dec_summary.json"
    summary_out.write_text(json.dumps(out_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    p1 = _plot_line(out_rows)
    p2 = _plot_scatter(out_rows)
    print(json.dumps({"summary": str(summary_out), "reg_plot": str(p1), "scatter_plot": str(p2)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
