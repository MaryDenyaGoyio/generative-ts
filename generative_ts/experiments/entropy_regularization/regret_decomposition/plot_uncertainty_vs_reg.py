from __future__ import annotations
from generative_ts.paths import LOGS_ROOT as ARTIFACT_LOGS_ROOT, PLOTS_ROOT as ARTIFACT_PLOTS_ROOT

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from generative_ts.paths import PROJECT_ROOT as REPO

LOG_JSON = ARTIFACT_LOGS_ROOT / "lmbd_uncertainty_check.json"
OUT_DIR = ARTIFACT_PLOTS_ROOT / "ts" / "uncertainty_vs_reg"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def _plot_gp(rows: list[dict]) -> list[Path]:
    out_paths: list[Path] = []
    for sigma2 in (0.1, 1.0):
        group = [r for r in rows if abs(float(r["sigma2y"]) - sigma2) < 1e-12]
        fig, ax = plt.subplots(figsize=(6.6, 5.2))
        for tau in sorted({float(r["tau"]) for r in group}):
            sub = sorted(
                [r for r in group if abs(float(r["tau"]) - tau) < 1e-12],
                key=lambda r: float(r["lmbd"]),
            )
            unc = np.array([float(r["mean_std_F"]) for r in sub], dtype=float)
            reg = np.array([float(r["mean_regret"]) for r in sub], dtype=float)
            ax.plot(unc, reg, marker="o", linewidth=2, label=f"τ={fmt(tau)}")
        ax.set_xlabel(r"mean $\sqrt{\mathrm{Var}(\theta_t \mid \mathcal{F}_t)}$")
        ax.set_ylabel("mean final cumulative regret")
        ax.set_title(f"GP: uncertainty vs regret for σ²ʏ={fmt(sigma2)}, ν²=10")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, frameon=True)
        fig.tight_layout()
        out = OUT_DIR / f"GP_uncertainty_vs_reg_for_σ²ʏ={fmt(sigma2)}_ν²=10.png"
        fig.savefig(out, dpi=160, bbox_inches="tight")
        plt.close(fig)
        out_paths.append(out)
    return out_paths


def _plot_gp_add(rows: list[dict]) -> list[Path]:
    out_paths: list[Path] = []
    for sigma2 in (0.1, 1.0):
        group = [r for r in rows if abs(float(r["sigma2y"]) - sigma2) < 1e-12]
        fig, ax = plt.subplots(figsize=(6.8, 5.2))
        tau_pairs = sorted({(float(r["tau1"]), float(r["tau2"])) for r in group})
        for tau1, tau2 in tau_pairs:
            sub = sorted(
                [
                    r for r in group
                    if abs(float(r["tau1"]) - tau1) < 1e-12 and abs(float(r["tau2"]) - tau2) < 1e-12
                ],
                key=lambda r: float(r["lmbd"]),
            )
            unc = np.array([float(r["mean_std_F"]) for r in sub], dtype=float)
            reg = np.array([float(r["mean_regret"]) for r in sub], dtype=float)
            ax.plot(unc, reg, marker="o", linewidth=2, label=f"(τ₁, τ₂)=({fmt(tau1)}, {fmt(tau2)})")
        ax.set_xlabel(r"mean $\sqrt{\mathrm{Var}(\theta_t \mid \mathcal{F}_t)}$")
        ax.set_ylabel("mean final cumulative regret")
        ax.set_title(f"GP_ADD: uncertainty vs regret for σ²ʏ={fmt(sigma2)}, ν²=10")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, frameon=True)
        fig.tight_layout()
        out = OUT_DIR / f"GP_ADD_uncertainty_vs_reg_for_σ²ʏ={fmt(sigma2)}_ν²=10.png"
        fig.savefig(out, dpi=160, bbox_inches="tight")
        plt.close(fig)
        out_paths.append(out)
    return out_paths


def main() -> None:
    data = json.loads(LOG_JSON.read_text())
    out_paths = []
    out_paths.extend(_plot_gp(data["rows"]["GP"]))
    out_paths.extend(_plot_gp_add(data["rows"]["GP_ADD"]))
    print("plots:")
    for p in out_paths:
        print(p)


if __name__ == "__main__":
    main()
