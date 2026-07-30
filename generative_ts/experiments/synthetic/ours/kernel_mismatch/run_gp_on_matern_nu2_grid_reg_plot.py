from __future__ import annotations
from generative_ts.paths import DATASETS_ROOT
from generative_ts.paths import LOGS_ROOT as ARTIFACT_LOGS_ROOT, PLOTS_ROOT as ARTIFACT_PLOTS_ROOT, SAVES_ROOT as ARTIFACT_SAVES_ROOT, CONFIG_ROOT

import json
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from generative_ts.experiments.synthetic.execution import ts_model
from generative_ts.experiments.synthetic.data_generation import generate_dataset
from generative_ts.pipeline.training.pretrain.run import train_model


from generative_ts.paths import PROJECT_ROOT
DATASET_ROOT = DATASETS_ROOT / "gp_matern"
SAVE_ROOT = ARTIFACT_SAVES_ROOT / "GP"
LOG_ROOT = ARTIFACT_LOGS_ROOT
CONFIG_PATH = CONFIG_ROOT / "gp.json"

T = 300
TAU_VALUES = [1.0, 2.0, 3.0, 4.0, 5.0]
BETA = 2.5
NU2_VALUES = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
SIGMA2_Y = 0.1


def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def _lmbd_grid() -> list[float]:
    vals = [0.0]
    vals += [round(0.01 * i, 2) for i in range(1, 11)]
    vals += [round(0.1 * i, 1) for i in range(2, 11)]
    return vals


def _dataset_dir(tau: float, nu2: float) -> Path:
    return DATASET_ROOT / f"gp_matern_T{_fmt(T)}_τ{_fmt(tau)}_β{_fmt(BETA)}_ν²{_fmt(nu2)}_σ²ʏ{_fmt(SIGMA2_Y)}"


def _ensure_dataset(tau: float, nu2: float, N: int = 1000) -> Path:
    ds = _dataset_dir(tau, nu2)
    if (ds / "config.json").exists() and (ds / "outcome_Y.npy").exists() and (ds / "latent_theta.npy").exists():
        return ds

    ds.mkdir(parents=True, exist_ok=True)
    cfg = {
        "process": "gp_matern",
        "data": {
            "T": int(T),
            "tau": float(tau),
            "beta": float(BETA),
            "v": float(nu2) ** 0.5,
            "sigma_f": 1.0,
            "sigma2_Y": float(SIGMA2_Y),
            "std_Y": float(SIGMA2_Y) ** 0.5,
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


def _ensure_train(base_cfg: dict, ds: Path, tau: float, nu2: float, lmbd: float) -> Path:
    existing = _find_existing_run(ds.name, lmbd)
    if existing is not None:
        return existing

    cfg = deepcopy(base_cfg)
    cfg["dataset_path"] = str(ds)
    train_cfg = cfg.setdefault("train", {})
    train_cfg["gp_ent_lambda"] = float(lmbd)
    train_cfg["gp_init_tau"] = float(tau)
    train_cfg["gp_init_v"] = float(nu2) ** 0.5
    train_cfg["gp_init_sigma2_y"] = float(SIGMA2_Y)
    train_cfg["gp_train_params"] = ["tau", "v", "sigma2_y"]
    train_model(cfg)
    existing = _find_existing_run(ds.name, lmbd)
    if existing is None:
        raise RuntimeError(f"failed to locate trained GP run for dataset={ds.name}, lmbd={lmbd}")
    return existing


def _ensure_ts(run_dir: Path) -> float:
    ts_path = run_dir / "ts" / "TS_K1.npz"
    if not ts_path.exists():
        ts_model(
            run_dir=run_dir,
            num_arms=1,
            n_samples=1,
            n_reps=1,
            use_gpu=True,
            gpu_device="cuda:0",
            strict_gpu=True,
            force_recompute=False,
        )
    with np.load(ts_path) as d:
        reg = np.asarray(d["reg_star_pi"], dtype=float)
    return float(np.nanmean(np.cumsum(reg, axis=-1)[..., -1]))


def _tau_cmap():
    return plt.cm.coolwarm_r


def _point_gray(lmbd: float):
    if lmbd <= 0:
        g = 1.0
    else:
        level = float(np.clip(1.0 + np.log10(float(lmbd) / 0.01), 1.0, 3.0))
        g = 1.0 - level / 3.0
    return (g, g, g)


def _plot_reg(rows: list[dict], nu2: float) -> Path:
    import matplotlib.pyplot as plt

    out_dir = ARTIFACT_PLOTS_ROOT / "ts" / "lmbd_reg_by_τ_β"
    out_dir.mkdir(parents=True, exist_ok=True)
    tau_vals = sorted({float(r["tau_true"]) for r in rows})
    tau_norm = plt.Normalize(vmin=min(tau_vals), vmax=max(tau_vals))
    cmap = _tau_cmap()

    fig, ax = plt.subplots(1, 1, figsize=(7.2, 6.0))
    y_top = 0.0
    for tau in tau_vals:
        pair = sorted([r for r in rows if abs(float(r["tau_true"]) - tau) <= 1e-12], key=lambda r: float(r["lmbd"]))
        if not pair:
            continue
        zero = min(pair, key=lambda r: abs(float(r["lmbd"])))
        y_top = max(y_top, 2.0 * max(0.0, float(zero["reg_star_pi"])))

    if y_top <= 0:
        y_top = 1.0

    for tau in tau_vals:
        pair = sorted([r for r in rows if abs(float(r["tau_true"]) - tau) <= 1e-12], key=lambda r: float(r["lmbd"]))
        if not pair:
            continue
        x = np.asarray([float(r["lmbd"]) for r in pair], dtype=float)
        y = np.asarray([float(r["reg_star_pi"]) for r in pair], dtype=float)
        color = cmap(tau_norm(tau))
        ax.plot(x, y, color=color, linewidth=1.8, alpha=0.95, label=f"τ={_fmt(tau)}")
        for xx, yy, lmbd in zip(x, y, x):
            ax.scatter([xx], [yy], s=34, color=[_point_gray(float(lmbd))], edgecolors="k", linewidths=0.3, zorder=3)

    ax.set_title(f"β={_fmt(BETA)}")
    ax.set_xlabel("lmbd")
    ax.set_ylabel("cumulative regret")
    ax.set_ylim(0.0, y_top)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, loc="upper right")

    fig.suptitle(f"GP on Matern data: cumulative regret vs lmbd for σ²ʏ={_fmt(SIGMA2_Y)}, ν²={_fmt(nu2)}")
    cax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=tau_norm, cmap=cmap), cax=cax)
    cb.ax.tick_params(labelsize=8)
    cax.text(0.5, -0.04, "τ", transform=cax.transAxes, ha="center", va="top")
    out = out_dir / f"GP_on_Matern_lmbd_reg_by_τ_β_for_σ²ʏ={_fmt(SIGMA2_Y)}_ν²={_fmt(nu2)}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    DATASET_ROOT.mkdir(parents=True, exist_ok=True)
    SAVE_ROOT.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)

    base_cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    rows: list[dict] = []
    total = len(TAU_VALUES) * len(NU2_VALUES) * len(_lmbd_grid())
    done = 0

    for nu2 in NU2_VALUES:
        for tau in TAU_VALUES:
            ds = _ensure_dataset(tau=tau, nu2=nu2, N=1000)
            for lmbd in _lmbd_grid():
                run_dir = _ensure_train(base_cfg=base_cfg, ds=ds, tau=tau, nu2=nu2, lmbd=lmbd)
                final_cfg = json.loads((run_dir / "gp_hyper_final.json").read_text(encoding="utf-8"))
                reg_star_pi = _ensure_ts(run_dir)
                row = {
                    "run": run_dir.name,
                    "dataset": ds.name,
                    "tau_true": tau,
                    "beta_true": BETA,
                    "nu2_true": nu2,
                    "sigma2_Y_true": SIGMA2_Y,
                    "lmbd": float(lmbd),
                    "tau": float(final_cfg["tau"]),
                    "nu2": float(final_cfg["nu2"]),
                    "sigma2_Y": float(final_cfg["sigma2_Y"]),
                    "log_likelihood": float(final_cfg.get("log_likelihood", float("nan"))),
                    "elbo": float(final_cfg.get("elbo", float("nan"))),
                    "reg_star_pi": float(reg_star_pi),
                }
                rows.append(row)
                done += 1
                (LOG_ROOT / "gp_on_matern_nu2_grid_reg_summary.json").write_text(
                    json.dumps(rows, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                print(
                    f"[{done}/{total}] [GP_on_Matern_nu2_reg] tau={_fmt(tau)} beta={_fmt(BETA)} nu2={_fmt(nu2)} lmbd={_fmt(lmbd)} -> ts",
                    flush=True,
                )

    for nu2 in NU2_VALUES:
        subset = [r for r in rows if abs(float(r["nu2_true"]) - nu2) <= 1e-12]
        _plot_reg(subset, nu2=nu2)


if __name__ == "__main__":
    main()
