from __future__ import annotations
from generative_ts.paths import LOGS_ROOT as ARTIFACT_LOGS_ROOT, PLOTS_ROOT as ARTIFACT_PLOTS_ROOT

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np


from generative_ts.paths import PROJECT_ROOT as REPO
SUMMARY = ARTIFACT_LOGS_ROOT / "gp_on_matern_lmbd_train_summary.json"
OUT_DIR = ARTIFACT_PLOTS_ROOT / "hyp" / "gp_on_matern_learned_hyp_by_lmbd"


def fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def load_rows() -> list[dict]:
    return json.loads(SUMMARY.read_text(encoding="utf-8"))


def plot() -> list[Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_rows()

    sigma_vals = sorted({float(r["sigma2_Y_true"]) for r in rows})
    tau_vals = sorted({float(r["tau_true"]) for r in rows})
    beta_vals = sorted({float(r["beta_true"]) for r in rows})

    cmap = plt.cm.coolwarm_r
    norm = mcolors.Normalize(vmin=min(tau_vals), vmax=max(tau_vals))
    beta_to_ls = {0.5: "-", 1.5: "--", 2.5: ":"}

    outs: list[Path] = []
    for sigma2 in sigma_vals:
        group = [r for r in rows if float(r["sigma2_Y_true"]) == sigma2 and float(r["nu2_true"]) == 10.0]
        if not group:
            continue

        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
        metrics = [
            ("tau", "learned tau"),
            ("nu2", "learned nu2"),
            ("sigma2_Y", "learned sigma2_Y"),
        ]

        for ax, (key, ylabel) in zip(axes, metrics):
            for beta in beta_vals:
                for tau in tau_vals:
                    fam = [r for r in group if float(r["beta_true"]) == beta and float(r["tau_true"]) == tau]
                    fam.sort(key=lambda r: float(r["lmbd"]))
                    if not fam:
                        continue
                    xs = [float(r["lmbd"]) for r in fam]
                    ys = [float(r[key]) for r in fam]
                    color = cmap(norm(tau))
                    ax.plot(xs, ys, color=color, linestyle=beta_to_ls.get(beta, "-"), marker="o", markersize=3.5, linewidth=2)
            ax.set_xlabel("lmbd")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)

        axes[0].set_title(f"GP on Matern Data: learned hyp by lmbd for σ²ʏ={fmt(sigma2)}, ν²=10")
        axes[1].set_title(" ")
        axes[2].set_title(" ")

        from matplotlib.lines import Line2D

        tau_handles = [
            Line2D([0], [0], color=cmap(norm(tau)), lw=2, marker="o", markersize=5, label=f"τ={fmt(tau)}")
            for tau in tau_vals
        ]
        beta_handles = [
            Line2D([0], [0], color="black", lw=2, linestyle=beta_to_ls[b], label=f"β={fmt(b)}")
            for b in beta_vals
        ]
        axes[0].legend(handles=tau_handles + beta_handles, loc="best", fontsize=9)

        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array(np.array(tau_vals))
        cbar = fig.colorbar(sm, ax=axes, fraction=0.025, pad=0.02)
        cbar.set_label("τ")

        out = OUT_DIR / f"GP_on_Matern_learned_hyp_by_lmbd_for_σ²ʏ={fmt(sigma2)}_ν²=10.png"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        outs.append(out)

    return outs


if __name__ == "__main__":
    paths = plot()
    for p in paths:
        print(p)
