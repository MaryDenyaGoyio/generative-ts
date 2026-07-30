from __future__ import annotations
from generative_ts.paths import LOGS_ROOT as ARTIFACT_LOGS_ROOT, PLOTS_ROOT as ARTIFACT_PLOTS_ROOT, SAVES_ROOT as ARTIFACT_SAVES_ROOT

import json
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np


from generative_ts.paths import PROJECT_ROOT as REPO
SUMMARY = ARTIFACT_LOGS_ROOT / "gp_fix_on_matern_tau5_beta2p5_summary.json"
OUT_DIR = ARTIFACT_PLOTS_ROOT / "hyp" / "gp_kernel_mismatch_nll_vs_kl"
DATA_ENTROPY = 211.45760902528792


def fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def main() -> None:
    rows = json.loads(SUMMARY.read_text(encoding="utf-8"))
    for r in rows:
        r["rec_nll"] = -(float(r["elbo"]) + float(r["kl"]))
        ts_path = ARTIFACT_SAVES_ROOT / "GP_fix" / str(r["run"]) / "ts" / "TS_K1.npz"
        if ts_path.exists():
            with np.load(ts_path) as d:
                reg = np.asarray(d["reg_star_pi"], dtype=float)
            r["ts_reg"] = float(np.nanmean(np.cumsum(reg, axis=-1)[..., -1]))
        else:
            r["ts_reg"] = float("nan")

    tau_vals = sorted({float(r["model_tau_fixed"]) for r in rows})
    cmap = plt.cm.coolwarm_r
    norm = mcolors.Normalize(vmin=min(tau_vals), vmax=max(tau_vals))

    fig, ax = plt.subplots(1, 1, figsize=(5.8, 5.8), constrained_layout=True)
    xs = [float(r["kl"]) for r in rows]
    ys = [float(r["rec_nll"]) for r in rows]

    for r in sorted(rows, key=lambda x: float(x["model_tau_fixed"])):
        tau = float(r["model_tau_fixed"])
        x = float(r["kl"])
        y = float(r["rec_nll"])
        color = cmap(norm(tau))
        ax.scatter(x, y, s=64, facecolor=color, edgecolor="black", linewidth=0.9, zorder=2)
        lbl = f"{float(r['ts_reg']):.2f}" if np.isfinite(float(r["ts_reg"])) else "NA"
        ax.annotate(lbl, (x, y), xytext=(5, 4), textcoords="offset points", fontsize=8)

    ax.plot([0.0, DATA_ENTROPY], [DATA_ENTROPY, 0.0], color="black", linewidth=1.2, zorder=1)
    ax.annotate(
        f"H={DATA_ENTROPY:.2f}",
        (0.0, DATA_ENTROPY),
        xytext=(8, -8),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=10,
        color="black",
    )

    lim_max = max(max(xs, default=1.0), max(ys, default=1.0))
    lim_pad = 0.03 * lim_max if lim_max > 0 else 1.0
    ax.set_xlim(0.0, lim_max + lim_pad)
    ax.set_ylim(0.0, lim_max + lim_pad)
    ax.set_box_aspect(1)
    ax.set_xlabel("KL")
    ax.set_ylabel("REC")
    ax.set_title("GP_fix on Matern Data (data τ=5, β=2.5, data σ²ʏ=0.1): REC vs KL")
    ax.grid(True, alpha=0.3)

    from matplotlib.lines import Line2D

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=cmap(norm(t)), markeredgecolor="black", markersize=7, label=f"τ={fmt(t)}")
        for t in tau_vals
    ]
    ax.legend(handles=handles, loc="best", fontsize=9)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "GP_fix_on_Matern_tau5_beta2.5_dataσ²ʏ0.1_nll_vs_kl.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
