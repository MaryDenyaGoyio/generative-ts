from __future__ import annotations
from generative_ts.paths import DATASETS_ROOT
from generative_ts.paths import LOGS_ROOT as ARTIFACT_LOGS_ROOT, SAVES_ROOT as ARTIFACT_SAVES_ROOT, CONFIG_ROOT

import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path

from generative_ts.pipeline.training.pretrain.loops import train_gp


from generative_ts.paths import PROJECT_ROOT
DATASET_PATH = DATASETS_ROOT / "gp" / "gp_T300_τ5_ν²10_σ²ʏ0.1"
SAVE_ROOT = ARTIFACT_SAVES_ROOT / "GP_fix"
LOG_ROOT = ARTIFACT_LOGS_ROOT
MODEL_TAUS = [1.0, 1.2, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 15.0]


def fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def find_existing_run(model_tau: float) -> Path | None:
    pat = f"*_GP_fix_lmbd0_data_gp_T300_τ5_ν²10_σ²ʏ0.1_modelτ{fmt(model_tau)}"
    hits = sorted(SAVE_ROOT.glob(pat))
    valid = [p for p in hits if (p / "config.json").exists() and (p / "gp_hyper_final.json").exists()]
    return valid[-1] if valid else None


def build_save_path(model_tau: float) -> Path:
    timestamp = datetime.now().strftime("%y%m%d_%H%M%S")
    name = f"{timestamp}_GP_fix_lmbd0_data_gp_T300_τ5_ν²10_σ²ʏ0.1_modelτ{fmt(model_tau)}"
    save_path = SAVE_ROOT / name
    suffix = 1
    while save_path.exists():
        save_path = SAVE_ROOT / f"{name}_{suffix}"
        suffix += 1
    return save_path


def train_one(base_cfg: dict, model_tau: float) -> Path:
    existing = find_existing_run(model_tau)
    if existing is not None:
        return existing

    cfg = deepcopy(base_cfg)
    cfg["model_type"] = "GP"
    cfg["dataset_path"] = str(DATASET_PATH)
    train_cfg = cfg.setdefault("train", {})
    train_cfg["gp_ent_lambda"] = 0.0
    train_cfg["gp_init_tau"] = float(model_tau)
    train_cfg["gp_init_v"] = 10.0 ** 0.5
    train_cfg["gp_init_sigma2_y"] = 0.1
    train_cfg["gp_train_params"] = ["v", "sigma2_y"]

    save_path = build_save_path(model_tau)
    save_path.mkdir(parents=True, exist_ok=True)
    (save_path / "anl").mkdir(exist_ok=True)
    (save_path / "post").mkdir(exist_ok=True)

    config_to_save = dict(cfg)
    config_to_save["model_type"] = "GP_fix"
    config_to_save["fixed_tau"] = float(model_tau)
    with open(save_path / "config.json", "w", encoding="utf-8") as f:
        json.dump(config_to_save, f, indent=2, ensure_ascii=False)

    train_gp(train_cfg, str(save_path), str(DATASET_PATH))
    return save_path


def build_summary() -> Path:
    rows: list[dict] = []
    for model_tau in MODEL_TAUS:
        run_dir = find_existing_run(model_tau)
        if run_dir is None:
            continue
        final_cfg = json.loads((run_dir / "gp_hyper_final.json").read_text(encoding="utf-8"))
        rows.append(
            {
                "run": run_dir.name,
                "dataset": DATASET_PATH.name,
                "data_tau": 5.0,
                "data_sigma2_Y": 0.1,
                "nu2_true": 10.0,
                "model_tau_fixed": float(model_tau),
                "tau_learned": float(final_cfg["tau"]),
                "nu2": float(final_cfg["nu2"]),
                "sigma2_Y": float(final_cfg["sigma2_Y"]),
                "log_likelihood": float(final_cfg.get("log_likelihood", float("nan"))),
                "elbo": float(final_cfg.get("elbo", float("nan"))),
                "kl": float(final_cfg.get("kl", float("nan"))),
            }
        )
    out = LOG_ROOT / "gp_fix_on_gp_tau5_summary.json"
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def main() -> None:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"dataset not found: {DATASET_PATH}")

    SAVE_ROOT.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)

    base_cfg = json.loads((CONFIG_ROOT / "gp.json").read_text(encoding="utf-8"))

    for i, model_tau in enumerate(MODEL_TAUS, start=1):
        run_dir = train_one(base_cfg, float(model_tau))
        print(f"[{i}/{len(MODEL_TAUS)}] trained fixed model tau={fmt(model_tau)} -> {run_dir.name}", flush=True)

    out = build_summary()
    print(out)


if __name__ == "__main__":
    main()
