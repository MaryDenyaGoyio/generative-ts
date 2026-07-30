from __future__ import annotations
from generative_ts.paths import LOGS_ROOT as ARTIFACT_LOGS_ROOT, PLOTS_ROOT as ARTIFACT_PLOTS_ROOT, SAVES_ROOT as ARTIFACT_SAVES_ROOT

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from generative_ts.D_experiment.synthetic.execution import ts_model
from generative_ts.D_experiment.synthetic.data_generation.processes import AR1


from generative_ts.paths import PROJECT_ROOT
SAVES_DIR = ARTIFACT_SAVES_ROOT / "VRNN"
PLOTS_DIR = ARTIFACT_PLOTS_ROOT / "ts" / "alpha_reg_by_vrnn"
LOGS_DIR = ARTIFACT_LOGS_ROOT


def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def _parse_ar1_name(name: str) -> tuple[float | None, float | None, float | None]:
    import re

    def first(pats):
        for pat in pats:
            m = re.search(pat, name)
            if m:
                try:
                    return float(m.group(1))
                except Exception:
                    pass
        return None

    phi = first([r"φ([0-9.]+)", r"phi([0-9.]+)"])
    sigma = first([r"_σ([0-9.]+)_σY", r"_sigma([0-9.]+)_sigmaY", r"_sigma([0-9.]+)_stdY"])
    std_y = first([r"σY([0-9.]+)", r"stdY([0-9.]+)"])
    return phi, sigma, std_y


def _pick_run(std_y: float) -> Path:
    cand = sorted(
        p for p in SAVES_DIR.iterdir()
        if p.is_dir()
        and (p / "config.json").exists()
        and (p / "model_VRNN.pth").exists()
        and f"stdY{_fmt(std_y)}" in p.name
        and "lmbd" not in p.name
    )
    if not cand:
        raise FileNotFoundError(f"VRNN baseline run not found for stdY={std_y}")
    return cand[-1]


def _ensure_dataset(run_dir: Path) -> Path:
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    ds_rel = Path(cfg["dataset_path"])
    ds_dir = PROJECT_ROOT / ds_rel
    if ds_dir.exists():
        return ds_dir

    ds_dir.mkdir(parents=True, exist_ok=True)
    ds_name = ds_rel.name
    phi, sigma, std_y = _parse_ar1_name(ds_name)
    if phi is None or sigma is None or std_y is None:
        raise ValueError(f"failed to parse AR1 dataset params from {ds_name}")

    gen = AR1(T=300, phi=float(phi), sigma=float(sigma), std_Y=float(std_y))
    Y, theta, _ = gen.data(n_samples=int(cfg["train"]["num_sequences"]))
    np.save(ds_dir / "outcome_Y.npy", Y.astype(np.float32))
    np.save(ds_dir / "latent_theta.npy", theta.astype(np.float32))
    ds_cfg = {
        "process": "ar1",
        "data": {
            "T": 300,
            "phi": float(phi),
            "sigma": float(sigma),
            "std_Y": float(std_y),
            "sigma2_Y": float(std_y) ** 2,
        },
    }
    (ds_dir / "config.json").write_text(json.dumps(ds_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return ds_dir


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    alpha_grid = [0.0, 0.5, 1.0]
    std_y_values = [0.1, 1.0]
    instances = list(range(2))
    n_reps = 3
    summary: dict[str, list[dict]] = {}

    for std_y in std_y_values:
        run_dir = _pick_run(std_y)
        cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        _ensure_dataset(run_dir)
        ds_name = Path(cfg["dataset_path"]).name
        phi, sigma, _ = _parse_ar1_name(ds_name)

        rows = []
        for alpha in alpha_grid:
            out_dir = run_dir / "ts_alpha" / f"alpha{_fmt(alpha)}"
            ts_model(
                run_dir=run_dir,
                num_arms=1,
                instance_indices=instances,
                n_samples=1,
                n_reps=n_reps,
                save_dir=out_dir,
                force_recompute=True,
                make_plots=False,
                run_label=f"{run_dir.name}|alpha={_fmt(alpha)}",
                use_gpu=True,
                gpu_device="cuda:0",
                strict_gpu=True,
                fixed_arm_value=0.0,
                sample_kwargs={"alpha": float(alpha)},
            )
            ts_npz = np.load(out_dir / "TS_K1.npz")
            reg_star_pi = ts_npz["reg_star_pi"]
            mean_reg = float(np.mean(np.sum(reg_star_pi, axis=1)))
            mean_last_step_reg = float(np.mean(reg_star_pi[:, -1]))
            rows.append({
                "alpha": float(alpha),
                "mean_reg": mean_reg,
                "mean_last_step_reg": mean_last_step_reg,
                "run_dir": str(run_dir),
                "save_dir": str(out_dir),
                "phi": None if phi is None else float(phi),
                "sigma": None if sigma is None else float(sigma),
                "std_Y": float(std_y),
                "n_instances": len(instances),
                "n_reps": int(n_reps),
            })

        summary[f"stdY={_fmt(std_y)}"] = rows

        fig, ax = plt.subplots(figsize=(7.0, 5.2))
        xs = [r["alpha"] for r in rows]
        ys = [r["mean_reg"] for r in rows]
        ax.plot(xs, ys, color="tab:blue", marker="o", linewidth=2.2)
        ax.set_xlim(1.0, 0.0)
        base_vals = np.asarray([r["mean_reg"] for r in rows if abs(float(r["alpha"]) - 1.0) < 1e-12], dtype=float)
        y_top = 0.0
        if base_vals.size:
            y_top = 2.0 * max(0.0, float(np.nanmax(base_vals)))
        if y_top <= 0:
            all_vals = np.asarray(ys, dtype=float)
            y_top = max(1.0, 2.0 * max(0.0, float(np.nanmax(all_vals))) if all_vals.size else 1.0)
        ax.set_ylim(0.0, y_top)
        ax.set_xlabel("alpha")
        ax.set_ylabel("cumulative regret")
        phi_label = "?" if phi is None else _fmt(phi)
        sigma_label = "?" if sigma is None else _fmt(sigma)
        ax.set_title(f"VRNN: reg vs alpha for phi={phi_label}, sigma={sigma_label}, stdY={_fmt(std_y)}")
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / f"VRNN_alpha_reg_for_φ{phi_label}_σ{sigma_label}_stdY{_fmt(std_y)}.png", dpi=200)
        plt.close(fig)

    (LOGS_DIR / "vrnn_alpha_ts_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
