#!/usr/bin/env python3
from __future__ import annotations
from generative_ts.paths import PLOTS_ROOT as ARTIFACT_PLOTS_ROOT, SAVES_ROOT as ARTIFACT_SAVES_ROOT

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from generative_ts.D_experiment.entropy_regularization.regret_decomposition.counterfactual_sigma_scale import _counterfactual_ts_sigma_scaled, _load_case


from generative_ts.paths import PROJECT_ROOT as ROOT
OUT_DIR = ARTIFACT_PLOTS_ROOT / "ts" / "alpha_reg_by_τ₁_τ₂"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ALPHAS = [round(0.1 * k, 1) for k in range(11)]
TARGETS = {
    (0.1, 10.0),
    (1.0, 10.0),
}


def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def _first(name: str, pats):
    for pat in pats:
        m = re.search(pat, name)
        if m is not None:
            try:
                return float(m.group(1))
            except Exception:
                pass
    return None


def _tau_color(tau1: float, tau2: float, tau_max: float):
    r = float(tau1) / float(tau_max)
    b = float(tau2) / float(tau_max)
    return (1.0 - b, 1.0 - max(r, b), 1.0 - r)


def _iter_latest_l0_runs():
    best = {}
    for cfg_path in sorted((ARTIFACT_SAVES_ROOT / "GP_ADD").rglob("config.json")):
        run_dir = cfg_path.parent
        if "lmbd0_" not in run_dir.name:
            continue
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if cfg.get("model_type") != "GP_ADD":
            continue
        ds_name = Path(str(cfg.get("dataset_path", ""))).name
        tau1 = _first(ds_name, [r"τ₁([0-9.]+)", r"τ1([0-9.]+)", r"tau1([0-9.]+)"])
        tau2 = _first(ds_name, [r"τ₂([0-9.]+)", r"τ2([0-9.]+)", r"tau2([0-9.]+)"])
        nu2 = _first(ds_name, [r"ν²([0-9.]+)", r"nu²([0-9.]+)", r"ν\^2([0-9.]+)", r"nu\^2([0-9.]+)", r"nu2([0-9.]+)"])
        sigma2 = _first(ds_name, [r"σ²ʏ([0-9.]+)", r"σ\^2Y([0-9.]+)", r"sigma²ʏ([0-9.]+)", r"sigma\^2Y([0-9.]+)", r"sigma2Y([0-9.]+)"])
        if None in {tau1, tau2, nu2, sigma2} or (float(sigma2), float(nu2)) not in TARGETS:
            continue
        key = (float(sigma2), float(nu2), float(tau1), float(tau2))
        if key not in best or run_dir.name > best[key].name:
            best[key] = run_dir
    return best


def main():
    latest = _iter_latest_l0_runs()
    rows = []
    for i, ((sigma2, nu2, tau1, tau2), run_dir) in enumerate(sorted(latest.items())):
        model, y, theta = _load_case(run_dir)
        y = y[:100]
        theta = theta[:100]
        for j, alpha in enumerate(ALPHAS):
            out = _counterfactual_ts_sigma_scaled(
                model=model,
                y_np=y,
                theta_np=theta,
                alpha=float(alpha),
                c=0.0,
                seed=20260313 + 1000 * i + j,
            )
            rows.append(
                {
                    "run": run_dir.name,
                    "tau1": float(tau1),
                    "tau2": float(tau2),
                    "nu2": float(nu2),
                    "sigma2y": float(sigma2),
                    "alpha": float(alpha),
                    "mean_final_regret": float(out["mean_final_regret"]),
                    "mean_useless_crossings": float(out["mean_useless_crossings"]),
                    "choose_stochastic_rate": float(out["choose_stochastic_rate"]),
                    "mean_choose_prob": float(out["mean_choose_prob"]),
                    "mean_sigma_used": float(out["mean_sigma_used"]),
                    "n_instances": 100,
                }
            )

    (OUT_DIR / "summary.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    combos = sorted({(r["sigma2y"], r["nu2"]) for r in rows})
    out_paths = []
    for sigma2, nu2 in combos:
        group = [r for r in rows if abs(r["sigma2y"] - sigma2) <= 1e-12 and abs(r["nu2"] - nu2) <= 1e-12]
        tau_pairs = sorted({(r["tau1"], r["tau2"]) for r in group})
        if not tau_pairs:
            continue
        tau_max = max(max(t1 for t1, _ in tau_pairs), max(t2 for _, t2 in tau_pairs), 1.0)

        fig, ax = plt.subplots(figsize=(8.0, 6.0))
        fig.subplots_adjust(right=0.80)
        base_vals = []
        for tau1, tau2 in tau_pairs:
            tau_rows = sorted(
                [r for r in group if abs(r["tau1"] - tau1) <= 1e-12 and abs(r["tau2"] - tau2) <= 1e-12],
                key=lambda r: r["alpha"],
            )
            xs = np.asarray([r["alpha"] for r in tau_rows], dtype=float)
            ys = np.asarray([r["mean_final_regret"] for r in tau_rows], dtype=float)
            base_idx = int(np.argmin(np.abs(xs - 1.0)))
            base_vals.append(float(ys[base_idx]))
            color = _tau_color(tau1, tau2, tau_max)
            ax.plot(xs, ys, color=color, linewidth=1.8, marker="o", label=f"(τ₁, τ₂) = ({_fmt(tau1)}, {_fmt(tau2)})")

        ax.set_xlabel("alpha")
        ax.set_ylabel("cumulative regret")
        ax.set_title(f"GP_ADD: reg vs alpha by τ₁, τ₂ for σ²ʏ={_fmt(sigma2)}, ν²={_fmt(nu2)}")
        ax.grid(True, alpha=0.25)
        ax.set_xlim(1.0, 0.0)
        y_top = 0.0
        if base_vals:
            y_top = 2.0 * max(0.0, float(np.nanmax(base_vals)))
        if y_top <= 0:
            all_vals = np.asarray([float(r["mean_final_regret"]) for r in group], dtype=float)
            y_top = max(1.0, 2.0 * max(0.0, float(np.nanmax(all_vals))) if all_vals.size else 1.0)
        ax.set_ylim(0.0, y_top)
        ax.legend(fontsize=8, loc="upper right")

        pos = ax.get_position()
        plane_size = 0.10
        plane_ax = fig.add_axes([pos.x1 + 0.03, pos.y0 + 0.5 * pos.height - 0.5 * plane_size, plane_size, plane_size])
        grid_n = 40
        gx = np.linspace(0.0, tau_max, grid_n)
        gy = np.linspace(0.0, tau_max, grid_n)
        img = np.zeros((grid_n, grid_n, 3), dtype=float)
        for i, t1 in enumerate(gy):
            for j, t2 in enumerate(gx):
                img[i, j] = _tau_color(t1, t2, tau_max)
        plane_ax.imshow(img, origin="lower", extent=[0.0, gx[-1], 0.0, gy[-1]], aspect="equal")
        plane_ax.set_xticks([0.0, gx[-1]])
        plane_ax.set_yticks([0.0, gy[-1]])
        plane_ax.tick_params(labelsize=7, pad=1)
        plane_ax.set_xlabel("τ₂", fontsize=8, labelpad=1)
        plane_ax.set_ylabel("τ₁", fontsize=8, labelpad=1)

        out_path = OUT_DIR / f"GP_ADD_alpha_reg_by_τ₁_τ₂_for_σ²ʏ={_fmt(sigma2)}_ν²={_fmt(nu2)}.png"
        fig.savefig(out_path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        out_paths.append(out_path)

    for p in out_paths:
        print(p)


if __name__ == "__main__":
    main()
