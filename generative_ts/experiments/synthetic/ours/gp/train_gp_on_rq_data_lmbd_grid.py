from __future__ import annotations
from generative_ts.paths import DATASETS_ROOT
from generative_ts.paths import LOGS_ROOT as ARTIFACT_LOGS_ROOT, SAVES_ROOT as ARTIFACT_SAVES_ROOT, CONFIG_ROOT

import json
from copy import deepcopy
from pathlib import Path

from generative_ts.experiments.synthetic.data_generation import generate_dataset
from generative_ts.pipeline.training.pretrain.run import train_model


from generative_ts.paths import PROJECT_ROOT
DATASET_ROOT = DATASETS_ROOT / "gp_rq"
SAVE_ROOT = ARTIFACT_SAVES_ROOT / "GP"
LOG_ROOT = ARTIFACT_LOGS_ROOT


def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def _lmbd_grid() -> list[float]:
    vals = [0.0]
    vals += [round(0.01 * i, 2) for i in range(1, 11)]
    vals += [round(0.1 * i, 1) for i in range(2, 11)]
    return vals


def _dataset_dir(tau: float, alpha: float, nu2: float, sigma2_y: float, T: int = 300) -> Path:
    name = (
        f"gp_rq_T{_fmt(T)}_τ{_fmt(tau)}_α{_fmt(alpha)}"
        f"_ν²{_fmt(nu2)}_σ²ʏ{_fmt(sigma2_y)}"
    )
    return DATASET_ROOT / name


def _ensure_dataset(
    tau: float,
    alpha: float,
    nu2: float,
    sigma2_y: float,
    T: int = 300,
    N: int = 1000,
) -> Path:
    ds = _dataset_dir(tau, alpha, nu2, sigma2_y, T=T)
    if (ds / "config.json").exists() and (ds / "outcome_Y.npy").exists() and (ds / "latent_theta.npy").exists():
        return ds

    ds.mkdir(parents=True, exist_ok=True)
    cfg = {
        "process": "gp_rq",
        "data": {
            "T": int(T),
            "tau": float(tau),
            "alpha": float(alpha),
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
    pat = f"*GP_lmbd{_fmt(lmbd)}_data_{dataset_name}"
    hits = sorted(SAVE_ROOT.glob(pat))
    valid = [p for p in hits if (p / "config.json").exists() and (p / "gp_hyper_final.json").exists()]
    return valid[-1] if valid else None


def _ensure_train(base_cfg: dict, ds: Path, tau: float, nu2: float, sigma2_y: float, lmbd: float) -> Path:
    existing = _find_existing_run(ds.name, lmbd)
    if existing is not None:
        return existing

    cfg = deepcopy(base_cfg)
    cfg["dataset_path"] = str(ds)
    train_cfg = cfg.setdefault("train", {})
    train_cfg["gp_ent_lambda"] = float(lmbd)
    train_cfg["gp_init_tau"] = float(tau)
    train_cfg["gp_init_v"] = float(nu2) ** 0.5
    train_cfg["gp_init_sigma2_y"] = float(sigma2_y)
    train_cfg["gp_train_params"] = ["tau", "v", "sigma2_y"]
    train_model(cfg)
    existing = _find_existing_run(ds.name, lmbd)
    if existing is None:
        raise RuntimeError(f"failed to locate trained GP run for dataset={ds.name}, lmbd={lmbd}")
    return existing


def main() -> None:
    DATASET_ROOT.mkdir(parents=True, exist_ok=True)
    SAVE_ROOT.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)

    base_cfg = json.loads((CONFIG_ROOT / "gp.json").read_text(encoding="utf-8"))

    tau_values = [1.0, 2.0, 3.0, 4.0, 5.0]
    alpha_values = [1.0, 2.0, 3.0, 4.0, 5.0]
    sigma2_values = [0.1, 1.0]
    nu2 = 10.0
    lmbd_values = _lmbd_grid()

    rows: list[dict] = []
    total = len(tau_values) * len(alpha_values) * len(sigma2_values) * len(lmbd_values)
    done = 0
    for tau in tau_values:
        for alpha in alpha_values:
            for sigma2_y in sigma2_values:
                ds = _ensure_dataset(tau=tau, alpha=alpha, nu2=nu2, sigma2_y=sigma2_y, N=1000)
                for lmbd in lmbd_values:
                    run_dir = _ensure_train(base_cfg=base_cfg, ds=ds, tau=tau, nu2=nu2, sigma2_y=sigma2_y, lmbd=lmbd)
                    final_cfg = json.loads((run_dir / "gp_hyper_final.json").read_text(encoding="utf-8"))
                    row = {
                        "run": run_dir.name,
                        "dataset": ds.name,
                        "tau_true": tau,
                        "alpha_true": alpha,
                        "nu2_true": nu2,
                        "sigma2_Y_true": sigma2_y,
                        "lmbd": float(lmbd),
                        "tau": float(final_cfg["tau"]),
                        "nu2": float(final_cfg["nu2"]),
                        "sigma2_Y": float(final_cfg["sigma2_Y"]),
                        "log_likelihood": float(final_cfg.get("log_likelihood", float("nan"))),
                        "elbo": float(final_cfg.get("elbo", float("nan"))),
                    }
                    rows.append(row)
                    done += 1
                    (LOG_ROOT / "gp_on_rq_lmbd_train_summary.json").write_text(
                        json.dumps(rows, indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )
                    print(
                        f"[{done}/{total}] [GP_on_RQ_lmbd] tau={_fmt(tau)} alpha={_fmt(alpha)} sigma2_Y={_fmt(sigma2_y)} lmbd={_fmt(lmbd)} -> trained",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
