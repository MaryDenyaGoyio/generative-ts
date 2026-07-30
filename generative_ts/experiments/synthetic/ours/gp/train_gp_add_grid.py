from __future__ import annotations
from generative_ts.paths import DATASETS_ROOT
from generative_ts.paths import LOGS_ROOT as ARTIFACT_LOGS_ROOT, SAVES_ROOT as ARTIFACT_SAVES_ROOT, CONFIG_ROOT

import json
from copy import deepcopy
from pathlib import Path

from generative_ts.experiments.synthetic.data_generation import generate_dataset
from generative_ts.pipeline.training.pretrain.run import train_model


from generative_ts.paths import PROJECT_ROOT
DATASET_ROOT = DATASETS_ROOT / "gp_add"
SAVE_ROOT = ARTIFACT_SAVES_ROOT / "GP_ADD"
LOG_ROOT = ARTIFACT_LOGS_ROOT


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
    pat = f"*GP_ADD_lmbd{_fmt(lmbd)}_data_{dataset_name}"
    hits = sorted(SAVE_ROOT.glob(pat))
    return hits[-1] if hits else None


def main() -> None:
    DATASET_ROOT.mkdir(parents=True, exist_ok=True)
    SAVE_ROOT.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)

    base_cfg = json.loads((CONFIG_ROOT / "gp_add.json").read_text(encoding="utf-8"))

    tau1, tau2, nu2 = 1.0, 5.0, 10.0
    sigma2_values = [0.1, 1.0]
    rows: list[dict] = []

    for sigma2_y in sigma2_values:
        ds = _ensure_dataset(tau1=tau1, tau2=tau2, nu2=nu2, sigma2_y=sigma2_y)
        for lmbd in _lmbd_grid():
            existing = _find_existing_run(ds.name, lmbd)
            if existing is None:
                cfg = deepcopy(base_cfg)
                cfg["dataset_path"] = str(ds)
                train_cfg = cfg.setdefault("train", {})
                train_cfg["gp_ent_lambda"] = float(lmbd)
                train_cfg["gp_post_samples"] = 0
                train_cfg["gp_init_tau1"] = float(tau1)
                train_cfg["gp_init_tau2"] = float(tau2)
                train_cfg["gp_init_v"] = float(nu2) ** 0.5
                train_cfg["gp_init_sigma2_y"] = float(sigma2_y)
                train_cfg["gp_train_params"] = ["tau1", "tau2", "v", "sigma2_y"]
                train_model(cfg)
                existing = _find_existing_run(ds.name, lmbd)
            if existing is None:
                raise RuntimeError(f"failed to locate trained GP_ADD run for dataset={ds.name}, lmbd={lmbd}")

            final_path = existing / "gp_hyper_final.json"
            final_cfg = json.loads(final_path.read_text(encoding="utf-8"))
            rows.append(
                {
                    "run": existing.name,
                    "dataset": ds.name,
                    "tau1_true": tau1,
                    "tau2_true": tau2,
                    "nu2_true": nu2,
                    "sigma2_Y_true": sigma2_y,
                    "lmbd": float(lmbd),
                    "tau1": float(final_cfg["tau1"]),
                    "tau2": float(final_cfg["tau2"]),
                    "nu2": float(final_cfg["nu2"]),
                    "sigma2_Y": float(final_cfg["sigma2_Y"]),
                }
            )
            summary_path = LOG_ROOT / "gp_add_train_summary.json"
            summary_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
            print(
                f"[GP_ADD] sigma2_Y={_fmt(sigma2_y)} lmbd={_fmt(lmbd)} "
                f"-> tau1={final_cfg['tau1']:.6f} tau2={final_cfg['tau2']:.6f} "
                f"nu2={final_cfg['nu2']:.6f} sigma2_Y={final_cfg['sigma2_Y']:.6f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
