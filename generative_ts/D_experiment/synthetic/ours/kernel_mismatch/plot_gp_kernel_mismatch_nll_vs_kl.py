from __future__ import annotations
from generative_ts.paths import LOGS_ROOT as ARTIFACT_LOGS_ROOT, PLOTS_ROOT as ARTIFACT_PLOTS_ROOT, SAVES_ROOT as ARTIFACT_SAVES_ROOT

import json
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np


from generative_ts.paths import PROJECT_ROOT as REPO
RQ_SUMMARY = ARTIFACT_LOGS_ROOT / "gp_on_rq_lmbd_train_summary.json"
MATERN_SUMMARY = ARTIFACT_LOGS_ROOT / "gp_on_matern_lmbd_train_summary.json"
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


def load_json(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def enrich_rows(rows: list[dict]) -> list[dict]:
    out: list[dict] = []
    for r in rows:
        final_path = ARTIFACT_SAVES_ROOT / "GP" / str(r["run"]) / "gp_hyper_final.json"
        final = json.loads(final_path.read_text(encoding="utf-8"))
        elbo = float(final["elbo"])
        kl = float(final["kl"])
        rec = -(elbo + kl)
        rr = dict(r)
        rr["elbo"] = elbo
        rr["kl"] = kl
        rr["rec_nll"] = rec
        out.append(rr)
    return out


def plot_family(
    rows: list[dict],
    *,
    kind: str,
    sigma2: float,
    param_key: str,
    param_label: str,
    out_name: str,
) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    group = [r for r in rows if float(r["sigma2_Y_true"]) == sigma2 and float(r["nu2_true"]) == 10.0]
    if not group:
        raise RuntimeError(f"no rows for {kind} sigma2={sigma2}")

    tau_vals = sorted({float(r["tau_true"]) for r in group})
    panel_vals = sorted({float(r[param_key]) for r in group})

    cmap = plt.cm.coolwarm_r
    norm = mcolors.Normalize(vmin=min(tau_vals), vmax=max(tau_vals))
    fig, axes = plt.subplots(1, len(panel_vals), figsize=(5.0 * len(panel_vals), 5.4), constrained_layout=True)
    axes = np.atleast_1d(axes)

    xs_all: list[float] = []
    ys_all: list[float] = []

    for ax, panel in zip(axes, panel_vals):
        subset = [r for r in group if float(r[param_key]) == panel]
        for tau in tau_vals:
            fam = [r for r in subset if float(r["tau_true"]) == tau]
            fam.sort(key=lambda r: float(r["lmbd"]))
            if not fam:
                continue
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
        ax.set_title(f"{param_label}={fmt(panel)}")
        ax.set_xlabel("KL")
        ax.set_ylabel("REC")
        ax.grid(True, alpha=0.3)
        ax.set_box_aspect(1)

    x_max = max(xs_all) if xs_all else 1.0
    y_max = max(ys_all) if ys_all else 1.0
    lim_max = max(x_max, y_max)
    lim_pad = 0.03 * lim_max if lim_max > 0 else 1.0
    for ax in axes:
        ax.set_xlim(0.0, lim_max + lim_pad)
        ax.set_ylim(0.0, lim_max + lim_pad)

    from matplotlib.lines import Line2D

    tau_handles = [
        Line2D([0], [0], color=cmap(norm(t)), lw=2, marker="o", markersize=5, label=f"τ={fmt(t)}")
        for t in tau_vals
    ]
    axes[0].legend(handles=tau_handles, loc="best", fontsize=9)
    fig.suptitle(f"{kind}: REC vs KL for σ²ʏ={fmt(sigma2)}, ν²=10", y=1.02)

    out = OUT_DIR / out_name
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    rq_rows = enrich_rows(load_json(RQ_SUMMARY))
    matern_rows = enrich_rows(load_json(MATERN_SUMMARY))

    outs = [
        plot_family(
            rq_rows,
            kind="GP on RQ Data",
            sigma2=0.1,
            param_key="alpha_true",
            param_label="α",
            out_name="GP_on_RQ_nll_vs_kl_for_σ²ʏ=0.1_ν²=10.png",
        ),
        plot_family(
            rq_rows,
            kind="GP on RQ Data",
            sigma2=1.0,
            param_key="alpha_true",
            param_label="α",
            out_name="GP_on_RQ_nll_vs_kl_for_σ²ʏ=1_ν²=10.png",
        ),
        plot_family(
            matern_rows,
            kind="GP on Matern Data",
            sigma2=0.1,
            param_key="beta_true",
            param_label="β",
            out_name="GP_on_Matern_nll_vs_kl_for_σ²ʏ=0.1_ν²=10.png",
        ),
        plot_family(
            matern_rows,
            kind="GP on Matern Data",
            sigma2=1.0,
            param_key="beta_true",
            param_label="β",
            out_name="GP_on_Matern_nll_vs_kl_for_σ²ʏ=1_ν²=10.png",
        ),
    ]
    for out in outs:
        print(out)


if __name__ == "__main__":
    main()
