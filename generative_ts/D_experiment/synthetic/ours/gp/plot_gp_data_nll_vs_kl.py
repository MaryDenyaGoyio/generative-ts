from __future__ import annotations
from generative_ts.paths import PLOTS_ROOT as ARTIFACT_PLOTS_ROOT, SAVES_ROOT as ARTIFACT_SAVES_ROOT

import json
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np


from generative_ts.paths import PROJECT_ROOT as REPO
SAVES = ARTIFACT_SAVES_ROOT / "GP"
OUT_DIR = ARTIFACT_PLOTS_ROOT / "hyp" / "gp_kernel_mismatch_nll_vs_kl"


def fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def lmbd_gray(lmbd: float, max_lmbd: float = 1.0) -> tuple[float, float, float, float]:
    if lmbd <= 0:
        g = 1.0
    else:
        lo = np.log10(1e-2)
        hi = np.log10(max_lmbd)
        x = np.clip(np.log10(float(lmbd)), lo, hi)
        frac = (x - lo) / max(hi - lo, 1e-12)
        g = 1.0 - frac
    return (g, g, g, 1.0)


def collect_rows(sigma2: float) -> list[dict]:
    rows: list[dict] = []
    for final_path in SAVES.glob(f"*_GP_lmbd*_data_gp_T300_τ*_ν²10_σ²ʏ{fmt(sigma2)}/gp_hyper_final.json"):
        run_dir = final_path.parent
        name = run_dir.name
        try:
            lmbd_str = name.split("_GP_lmbd", 1)[1].split("_data_gp_", 1)[0]
            tau_str = name.split("_T300_τ", 1)[1].split("_ν²10_", 1)[0]
            lmbd = float(lmbd_str)
            tau_true = float(tau_str)
        except Exception:
            continue
        d = json.loads(final_path.read_text(encoding="utf-8"))
        elbo = float(d["elbo"])
        kl = float(d["kl"])
        rec = -(elbo + kl)
        rows.append(
            {
                "run": name,
                "lmbd": lmbd,
                "tau_true": tau_true,
                "sigma2_Y_true": float(sigma2),
                "nu2_true": 10.0,
                "elbo": elbo,
                "kl": kl,
                "rec_nll": rec,
            }
        )
    rows.sort(key=lambda r: (r["tau_true"], r["lmbd"]))
    return rows


def plot_sigma(sigma2: float) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = collect_rows(sigma2)
    if not rows:
        raise RuntimeError(f"no GP rows found for sigma2={sigma2}")

    tau_vals = sorted({float(r["tau_true"]) for r in rows})
    cmap = plt.cm.coolwarm_r
    norm = mcolors.Normalize(vmin=min(tau_vals), vmax=max(tau_vals))

    fig, ax = plt.subplots(1, 1, figsize=(5.8, 5.8), constrained_layout=True)
    xs_all: list[float] = []
    ys_all: list[float] = []

    for tau in tau_vals:
        fam = [r for r in rows if float(r["tau_true"]) == tau]
        fam.sort(key=lambda r: float(r["lmbd"]))
        xs = [float(r["kl"]) for r in fam]
        ys = [float(r["rec_nll"]) for r in fam]
        xs_all.extend(xs)
        ys_all.extend(ys)
        color = cmap(norm(tau))
        ax.plot(xs, ys, color=color, linewidth=2, alpha=0.95, zorder=1)
        for r in fam:
            ax.scatter(
                float(r["kl"]),
                float(r["rec_nll"]),
                s=28,
                facecolor=lmbd_gray(float(r["lmbd"])),
                edgecolor=color,
                linewidth=1.0,
                zorder=2,
            )

    x_max = max(xs_all) if xs_all else 1.0
    y_max = max(ys_all) if ys_all else 1.0
    lim_max = max(x_max, y_max)
    lim_pad = 0.03 * lim_max if lim_max > 0 else 1.0
    ax.set_xlim(0.0, lim_max + lim_pad)
    ax.set_ylim(0.0, lim_max + lim_pad)
    ax.set_box_aspect(1)
    ax.set_xlabel("KL")
    ax.set_ylabel("REC")
    ax.set_title(f"GP on GP Data: REC vs KL for σ²ʏ={fmt(sigma2)}, ν²=10")
    ax.grid(True, alpha=0.3)

    from matplotlib.lines import Line2D

    handles = [
        Line2D([0], [0], color=cmap(norm(t)), lw=2, marker="o", markersize=5, label=f"τ={fmt(t)}")
        for t in tau_vals
    ]
    ax.legend(handles=handles, loc="best", fontsize=9)

    out = OUT_DIR / f"GP_on_GP_nll_vs_kl_for_σ²ʏ={fmt(sigma2)}_ν²=10.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    outs = [plot_sigma(0.1), plot_sigma(1.0)]
    for out in outs:
        print(out)


if __name__ == "__main__":
    main()
