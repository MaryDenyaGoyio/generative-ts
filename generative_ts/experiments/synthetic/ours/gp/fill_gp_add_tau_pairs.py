from __future__ import annotations
from generative_ts.paths import DATASETS_ROOT
from generative_ts.paths import LOGS_ROOT as ARTIFACT_LOGS_ROOT, SAVES_ROOT as ARTIFACT_SAVES_ROOT, CONFIG_ROOT

import json
from copy import deepcopy
from pathlib import Path

from tqdm import tqdm

from generative_ts.analysis.regret_decomposition.decomposition import run_reg_dec
from generative_ts.analysis.plot.bandit import (
    plot_reg_star_dag_vs_reg_dag_pi_by_tau1_tau2_each_lmbd,
    plot_regret_hyp_add,
    plot_tau1_tau2_by_lmbd,
)
from generative_ts.experiments.synthetic.execution import ts_model
from generative_ts.experiments.synthetic.data_generation import generate_dataset
from generative_ts.pipeline.training.pretrain.run import train_model


from generative_ts.paths import PROJECT_ROOT
DATASET_ROOT = DATASETS_ROOT / "gp_add"
SAVE_ROOT = ARTIFACT_SAVES_ROOT / "GP_ADD"
LOG_ROOT = ARTIFACT_LOGS_ROOT

TAU_PAIRS = [(1.0, 2.0), (1.0, 3.0), (1.0, 4.0)]
SIGMA2_VALUES = [0.1, 1.0]
NU2 = 10.0


def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def _lmbd_grid() -> list[float]:
    vals = [round(i * 0.01, 2) for i in range(0, 11)]
    vals.extend(float(i) / 10.0 for i in range(2, 11))
    return vals


def _dataset_dir(tau1: float, tau2: float, nu2: float, sigma2_y: float, T: int = 300) -> Path:
    name = f"gp_add_T{_fmt(T)}_τ₁{_fmt(tau1)}_τ₂{_fmt(tau2)}_ν²{_fmt(nu2)}_σ²ʏ{_fmt(sigma2_y)}"
    return DATASET_ROOT / name


def _ensure_dataset(tau1: float, tau2: float, nu2: float, sigma2_y: float, T: int = 300, N: int = 1000) -> Path:
    ds = _dataset_dir(tau1, tau2, nu2, sigma2_y, T=T)
    if (ds / "config.json").exists() and (ds / "outcome_Y.npy").exists() and (ds / "latent_theta.npy").exists():
        return ds
    ds.mkdir(parents=True, exist_ok=True)
    cfg = {
        "process": "gp_add",
        "data": {
            "T": int(T),
            "tau1": float(tau1),
            "tau2": float(tau2),
            "v": float(nu2) ** 0.5,
            "sigma_f": 1.0,
            "sigma2_Y": float(sigma2_y),
            "std_Y": float(sigma2_y) ** 0.5,
            "mean": 0.0,
            "N": int(N),
        },
    }
    tmp_cfg = ds / "_tmp_make_config.json"
    tmp_cfg.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    try:
        generate_dataset(str(tmp_cfg), n_samples=int(N), save_dir=str(ds))
    finally:
        if tmp_cfg.exists():
            tmp_cfg.unlink()
    return ds


def _find_existing_run(dataset_name: str, lmbd: float) -> Path | None:
    hits = sorted(SAVE_ROOT.glob(f"*GP_ADD_lmbd{_fmt(lmbd)}_data_{dataset_name}"))
    return hits[-1] if hits else None


def main() -> None:
    DATASET_ROOT.mkdir(parents=True, exist_ok=True)
    SAVE_ROOT.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)

    base_cfg = json.loads((CONFIG_ROOT / "gp_add.json").read_text(encoding="utf-8"))
    lmbd_vals = _lmbd_grid()
    target_runs: list[Path] = []

    total = len(TAU_PAIRS) * len(SIGMA2_VALUES) * len(lmbd_vals)
    train_bar = tqdm(total=total, desc="GP_ADD train fill", unit="run")
    for tau1, tau2 in TAU_PAIRS:
        for sigma2_y in SIGMA2_VALUES:
            ds = _ensure_dataset(tau1=tau1, tau2=tau2, nu2=NU2, sigma2_y=sigma2_y)
            for lmbd in lmbd_vals:
                run_dir = _find_existing_run(ds.name, lmbd)
                if run_dir is None:
                    cfg = deepcopy(base_cfg)
                    cfg["dataset_path"] = str(ds)
                    train_cfg = cfg.setdefault("train", {})
                    train_cfg["gp_ent_lambda"] = float(lmbd)
                    train_cfg["gp_post_samples"] = 0
                    train_cfg["gp_init_tau1"] = float(tau1)
                    train_cfg["gp_init_tau2"] = float(tau2)
                    train_cfg["gp_init_v"] = float(NU2) ** 0.5
                    train_cfg["gp_init_sigma2_y"] = float(sigma2_y)
                    train_cfg["gp_train_params"] = ["tau1", "tau2", "v", "sigma2_y"]
                    train_model(cfg)
                    run_dir = _find_existing_run(ds.name, lmbd)
                if run_dir is None:
                    raise RuntimeError(f"missing GP_ADD run: dataset={ds.name}, lmbd={lmbd}")
                target_runs.append(run_dir)
                train_bar.update(1)
    train_bar.close()

    target_runs = sorted({p.resolve() for p in target_runs})
    print(f"[GP_ADD fill] target runs={len(target_runs)}", flush=True)

    ts_bar = tqdm(target_runs, desc="GP_ADD TS fill", unit="run")
    for run_dir in ts_bar:
        ts_model(
            run_dir=Path(run_dir),
            num_arms=1,
            instance_indices=list(range(1000)),
            n_samples=1,
            n_reps=1,
            force_recompute=False,
            make_plots=False,
            run_label=Path(run_dir).name,
            use_gpu=True,
            gpu_device="cuda:0",
            strict_gpu=True,
            fixed_arm_value=0.0,
        )

    dec_bar = tqdm(target_runs, desc="GP_ADD DEC fill", unit="run")
    for run_dir in dec_bar:
        updated, total = run_reg_dec(Path(run_dir), idx=None, force=False)
        dec_bar.set_postfix(updated=f"{updated}/{total}")

    p1 = plot_regret_hyp_add()
    p2 = plot_reg_star_dag_vs_reg_dag_pi_by_tau1_tau2_each_lmbd()
    p3 = plot_tau1_tau2_by_lmbd()
    print(f"[GP_ADD fill] plots refreshed: lmbd_reg={len(p1)}, reg_scatter={len(p2)}, hyp={len(p3)}", flush=True)


if __name__ == "__main__":
    main()
