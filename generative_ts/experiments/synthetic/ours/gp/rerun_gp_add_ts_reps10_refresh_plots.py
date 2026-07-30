from __future__ import annotations
from generative_ts.paths import LOGS_ROOT as ARTIFACT_LOGS_ROOT, PLOTS_ROOT as ARTIFACT_PLOTS_ROOT, SAVES_ROOT as ARTIFACT_SAVES_ROOT

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from generative_ts.methods.entropy_regularization.plotting import plot_regret_hyp_add
from generative_ts.pipeline.bandit.execution import ts_model
from generative_ts.paths import PROJECT_ROOT as REPO


SAVES = ARTIFACT_SAVES_ROOT / "GP_ADD"
LOG_JSON = ARTIFACT_LOGS_ROOT / "full_data_loglik_by_lmbd_models.json"
OUT_DIR = ARTIFACT_PLOTS_ROOT / "hyp" / "full_data_loglik_vs_reg"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PAT_GP_ADD = re.compile(
    r"(?P<ts>\d{6}_\d{6})_GP_ADD_lmbd(?P<lmbd>[0-9.]+)_data_gp_add_T300_τ₁(?P<tau1>[0-9.]+)_τ₂(?P<tau2>[0-9.]+)_ν²(?P<nu2>[0-9.]+)_σ²ʏ(?P<sigma2>[0-9.]+)$"
)


def fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def gather_target_runs() -> list[Path]:
    latest = {}
    for d in SAVES.iterdir():
        if not d.is_dir():
            continue
        m = PAT_GP_ADD.match(d.name)
        if not m:
            continue
        gd = {k: float(v) if k != "ts" else v for k, v in m.groupdict().items()}
        if abs(gd["nu2"] - 10.0) > 1e-12:
            continue
        if gd["sigma2"] not in (0.1, 1.0):
            continue
        if gd["tau1"] != 1.0 or gd["tau2"] not in (2.0, 3.0, 4.0, 5.0):
            continue
        if not (d / "ts" / "TS_K1.npz").exists():
            continue
        key = (gd["tau1"], gd["tau2"], gd["nu2"], gd["sigma2"], gd["lmbd"])
        if key not in latest or gd["ts"] > latest[key][0]:
            latest[key] = (gd["ts"], d)
    return sorted((p for _, p in latest.values()), key=lambda p: p.name)


def rerun_ts_reps10(run_dir: Path) -> None:
    ts_path = run_dir / "ts" / "TS_K1.npz"
    with np.load(ts_path, allow_pickle=True) as z:
        instance_idx = z["instance_idx"].tolist()
        n_samples = int(np.asarray(z["n_samples"]).reshape(-1)[0]) if "n_samples" in z else 1
        fixed_arm_value = float(np.asarray(z["fixed_arm_values"]).reshape(-1)[0]) if "fixed_arm_values" in z else 0.0
    ts_model(
        run_dir=run_dir,
        num_arms=1,
        instance_indices=instance_idx,
        n_samples=n_samples,
        n_reps=10,
        force_recompute=True,
        use_gpu=True,
        gpu_device="cuda:0",
        strict_gpu=True,
        fixed_arm_value=fixed_arm_value,
    )


def refresh_ll_vs_reg_plots(target_names: set[str]) -> list[Path]:
    rows = json.loads(LOG_JSON.read_text())

    def mean_final_reg(run_name: str) -> float:
        p = ARTIFACT_SAVES_ROOT / "GP_ADD" / run_name / "ts" / "TS_K1.npz"
        with np.load(p, allow_pickle=True) as z:
            reg = np.asarray(z["reg_star_pi"], dtype=float)
            return float(np.mean(np.cumsum(reg, axis=-1)[..., -1]))

    rows = [r for r in rows if r["model_type"] == "GP_ADD" and r["run_name"] in target_names]
    for r in rows:
        r["mean_regret"] = mean_final_reg(r["run_name"])

    out_paths = []
    for sigma2 in (0.1, 1.0):
        group = [r for r in rows if abs(float(r["sigma2_y"]) - sigma2) < 1e-12]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2))
        tau_pairs = sorted({(float(r["tau1"]), float(r["tau2"])) for r in group})
        for tau1, tau2 in tau_pairs:
            sub = sorted(
                [r for r in group if abs(float(r["tau1"]) - tau1) < 1e-12 and abs(float(r["tau2"]) - tau2) < 1e-12],
                key=lambda r: float(r["lmbd"]),
            )
            ll = np.array([float(r["mean_loglik"]) for r in sub], dtype=float)
            reg = np.array([float(r["mean_regret"]) for r in sub], dtype=float)
            lmbd = np.array([float(r["lmbd"]) for r in sub], dtype=float)
            label = f"(τ₁, τ₂)=({fmt(tau1)}, {fmt(tau2)})"
            ax1.plot(ll, reg, marker="o", linewidth=2, label=label)
            ax2.plot(lmbd, reg, marker="o", linewidth=2, label=label)
        ax1.set_xlabel("mean full-data log-likelihood")
        ax1.set_ylabel("mean final cumulative regret")
        ax1.set_title("LL vs regret")
        ax1.grid(True, alpha=0.3)
        ax2.set_xlabel("lmbd")
        ax2.set_ylabel("mean final cumulative regret")
        ax2.set_title("lmbd vs regret")
        ax2.grid(True, alpha=0.3)
        handles, labels = ax1.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=min(4, len(labels)), fontsize=8, frameon=True)
        fig.suptitle(f"GP_ADD: σ²ʏ={fmt(sigma2)}, ν²=10")
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        out = OUT_DIR / f"GP_ADD_reg_vs_full_data_loglik_for_σ²ʏ={fmt(sigma2)}_ν²=10.png"
        fig.savefig(out, dpi=160, bbox_inches="tight")
        plt.close(fig)
        out_paths.append(out)
    return out_paths


def main() -> None:
    runs = gather_target_runs()
    print(f"target_runs={len(runs)}")
    for i, run_dir in enumerate(runs, start=1):
        rerun_ts_reps10(run_dir)
        print(f"[{i}/{len(runs)}] updated {run_dir.name}")
    names = {p.name for p in runs}
    out_reg = plot_regret_hyp_add(run_names=names)
    out_ll = refresh_ll_vs_reg_plots(names)
    print("reg_plots:")
    for p in out_reg:
        print(p)
    print("ll_reg_plots:")
    for p in out_ll:
        print(p)


if __name__ == "__main__":
    main()
