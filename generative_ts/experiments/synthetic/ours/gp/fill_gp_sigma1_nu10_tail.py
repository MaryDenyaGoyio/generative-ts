from __future__ import annotations
from generative_ts.paths import DATASETS_ROOT
from generative_ts.paths import SAVES_ROOT as ARTIFACT_SAVES_ROOT, CONFIG_ROOT

import json
import re
from copy import deepcopy
from pathlib import Path

from tqdm import tqdm

from run import _ensure_gp_dataset
from generative_ts.pipeline.training.pretrain.run import train_model
from generative_ts.pipeline.bandit.execution import ts_model
from generative_ts.methods.entropy_regularization.plotting import plot_regret_hyp


from generative_ts.paths import PROJECT_ROOT
SAVES_ROOT = ARTIFACT_SAVES_ROOT / "GP"
DATASET_ROOT = DATASETS_ROOT / "gp"
BASE_CFG = CONFIG_ROOT / "gp.json"

TARGET_TAU = [1.0, 2.0, 3.0, 4.0, 5.0]
TARGET_NU2 = 10.0
TARGET_SIGMA2 = 1.0
TARGET_LMBD = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
TARGET_T = 300
TARGET_N = 1000

PAT_TAU = re.compile(r"τ([0-9.]+)")
PAT_NU2 = re.compile(r"ν²([0-9.]+)")
PAT_SIGMA2 = re.compile(r"σ²ʏ([0-9.]+)")
PAT_LMBD = re.compile(r"lmbd([0-9.]+)")


def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def _scan_target_runs() -> dict[tuple[float, float], Path]:
    seen: dict[tuple[float, float], Path] = {}
    if not SAVES_ROOT.exists():
        return seen
    for cfg_path in sorted(SAVES_ROOT.rglob("config.json")):
        run_dir = cfg_path.parent
        name = run_dir.name
        mt, mn, ms, ml = PAT_TAU.search(name), PAT_NU2.search(name), PAT_SIGMA2.search(name), PAT_LMBD.search(name)
        if not (mt and mn and ms and ml):
            continue
        tau = float(mt.group(1))
        nu2 = float(mn.group(1))
        sigma2 = float(ms.group(1))
        lmbd = float(ml.group(1))
        if tau not in TARGET_TAU or nu2 != TARGET_NU2 or sigma2 != TARGET_SIGMA2 or lmbd not in TARGET_LMBD:
            continue
        seen[(tau, lmbd)] = run_dir
    return seen


def _target_runs() -> list[Path]:
    seen = _scan_target_runs()
    base_cfg = json.loads(BASE_CFG.read_text(encoding="utf-8"))
    runs: list[Path] = []
    train_bar = tqdm(total=len(TARGET_TAU) * len(TARGET_LMBD), desc="GP train fill", unit="run")
    for tau in TARGET_TAU:
        ds_path, _ = _ensure_gp_dataset(
            DATASET_ROOT,
            T=TARGET_T,
            tau=tau,
            nu2=TARGET_NU2,
            sigma2=TARGET_SIGMA2,
            sigma_f=1.0,
            n_samples=TARGET_N,
        )
        for lmbd in TARGET_LMBD:
            run_dir = seen.get((tau, lmbd))
            if run_dir is None:
                cfg = deepcopy(base_cfg)
                cfg["resume"] = False
                cfg["dataset_path"] = str(ds_path)
                train_cfg = cfg.setdefault("train", {})
                train_cfg["gp_objective"] = "elbo"
                train_cfg["gp_ent_lambda"] = float(lmbd)
                train_cfg["gp_post_samples"] = 0
                train_cfg["gp_train_params"] = ["tau", "v", "sigma2_y"]
                train_model(cfg)
                seen = _scan_target_runs()
                run_dir = seen.get((tau, lmbd))
            if run_dir is None:
                raise RuntimeError(f"missing GP run for tau={tau}, lmbd={lmbd}")
            runs.append(run_dir)
            train_bar.update(1)
    train_bar.close()
    return sorted({p.resolve() for p in runs})


def main() -> None:
    runs = _target_runs()
    print(f"[GP fill sigma1 nu10 tail] target runs={len(runs)}", flush=True)
    ts_bar = tqdm(runs, desc="GP TS fill", unit="run")
    for run_dir in ts_bar:
        ts_model(
            run_dir=Path(run_dir),
            num_arms=1,
            instance_indices=list(range(TARGET_N)),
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
    plots = plot_regret_hyp(model_type="GP", by="tau")
    print(f"[GP fill sigma1 nu10 tail] plots refreshed: {len(plots)}", flush=True)


if __name__ == "__main__":
    main()
