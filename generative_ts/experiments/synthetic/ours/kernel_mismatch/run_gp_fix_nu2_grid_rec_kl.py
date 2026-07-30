from __future__ import annotations
from generative_ts.paths import DATASETS_ROOT
from generative_ts.paths import LOGS_ROOT as ARTIFACT_LOGS_ROOT, PLOTS_ROOT as ARTIFACT_PLOTS_ROOT, SAVES_ROOT as ARTIFACT_SAVES_ROOT, CONFIG_ROOT

import json
import math
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from generative_ts.experiments.synthetic.execution import ts_model
from generative_ts.experiments.synthetic.data_generation import generate_dataset
from generative_ts.pipeline.training.pretrain.loops import train_gp


from generative_ts.paths import PROJECT_ROOT
CONFIG_PATH = CONFIG_ROOT / "gp.json"
SAVE_ROOT = ARTIFACT_SAVES_ROOT / "GP_fix"
LOG_ROOT = ARTIFACT_LOGS_ROOT
PLOT_ROOT = ARTIFACT_PLOTS_ROOT / "hyp" / "gp_kernel_mismatch_nll_vs_kl"
GP_DATA_ROOT = DATASETS_ROOT / "gp"
MATERN_DATA_ROOT = DATASETS_ROOT / "gp_matern"

T = 300
DATA_TAU = 5.0
DATA_BETA = 2.5
DATA_SIGMA2_Y = 0.1
SIGMA_F = 1.0
NU2_VALUES = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
MODEL_TAUS = [1.0, 1.2, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 15.0]
COLOR_HALF_SPAN = 5.0


def fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def gp_dataset_dir(nu2: float) -> Path:
    return GP_DATA_ROOT / f"gp_T{T}_τ{fmt(DATA_TAU)}_ν²{fmt(nu2)}_σ²ʏ{fmt(DATA_SIGMA2_Y)}"


def matern_dataset_dir(nu2: float) -> Path:
    return MATERN_DATA_ROOT / f"gp_matern_T{T}_τ{fmt(DATA_TAU)}_β{fmt(DATA_BETA)}_ν²{fmt(nu2)}_σ²ʏ{fmt(DATA_SIGMA2_Y)}"


def ensure_matern_dataset(nu2: float, n_samples: int = 1000) -> Path:
    ds = matern_dataset_dir(nu2)
    if (ds / "outcome_Y.npy").exists() and (ds / "latent_theta.npy").exists() and (ds / "config.json").exists():
        return ds
    cfg = {
        "process": "gp_matern",
        "data": {
            "T": T,
            "v": float(math.sqrt(nu2)),
            "tau": float(DATA_TAU),
            "beta": float(DATA_BETA),
            "sigma_f": float(SIGMA_F),
            "sigma2_Y": float(DATA_SIGMA2_Y),
        },
    }
    tmp_cfg = LOG_ROOT / f"_tmp_gp_matern_tau{fmt(DATA_TAU)}_beta{fmt(DATA_BETA)}_nu2{fmt(nu2)}.json"
    tmp_cfg.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    try:
        generate_dataset(tmp_cfg, n_samples=n_samples, save_dir=ds, process="gp_matern")
    finally:
        if tmp_cfg.exists():
            tmp_cfg.unlink()
    return ds


def fixed_run_name(prefix: str, dataset_tag: str, nu2: float, model_tau: float) -> str:
    return f"{prefix}_GP_fix_lmbd0_data_{dataset_tag}_T{T}_τ{fmt(DATA_TAU)}_ν²{fmt(nu2)}_σ²ʏ{fmt(DATA_SIGMA2_Y)}_modelτ{fmt(model_tau)}"


def fixed_run_name_matern(prefix: str, nu2: float, model_tau: float) -> str:
    return (
        f"{prefix}_GP_fix_lmbd0_data_gp_matern_T{T}_τ{fmt(DATA_TAU)}_β{fmt(DATA_BETA)}"
        f"_ν²{fmt(nu2)}_σ²ʏ{fmt(DATA_SIGMA2_Y)}_modelτ{fmt(model_tau)}"
    )


def find_existing_gp(nu2: float, model_tau: float) -> Path | None:
    pat = f"*_GP_fix_lmbd0_data_gp_T{T}_τ{fmt(DATA_TAU)}_ν²{fmt(nu2)}_σ²ʏ{fmt(DATA_SIGMA2_Y)}_modelτ{fmt(model_tau)}*"
    hits = sorted(SAVE_ROOT.glob(pat))
    valid = [p for p in hits if (p / "config.json").exists() and (p / "gp_hyper_final.json").exists()]
    return valid[-1] if valid else None


def find_existing_matern(nu2: float, model_tau: float) -> Path | None:
    pat = (
        f"*_GP_fix_lmbd0_data_gp_matern_T{T}_τ{fmt(DATA_TAU)}_β{fmt(DATA_BETA)}"
        f"_ν²{fmt(nu2)}_σ²ʏ{fmt(DATA_SIGMA2_Y)}_modelτ{fmt(model_tau)}*"
    )
    hits = sorted(SAVE_ROOT.glob(pat))
    valid = [p for p in hits if (p / "config.json").exists() and (p / "gp_hyper_final.json").exists()]
    return valid[-1] if valid else None


def build_save_path(name: str) -> Path:
    p = SAVE_ROOT / name
    suffix = 1
    while p.exists():
        p = SAVE_ROOT / f"{name}_{suffix}"
        suffix += 1
    return p


def train_fixed_gp(dataset_path: Path, nu2: float, model_tau: float, family: str) -> Path:
    if family == "gp":
        existing = find_existing_gp(nu2, model_tau)
    else:
        existing = find_existing_matern(nu2, model_tau)
    if existing is not None:
        return existing

    base_cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    cfg = deepcopy(base_cfg)
    cfg["model_type"] = "GP"
    cfg["dataset_path"] = str(dataset_path)
    train_cfg = cfg.setdefault("train", {})
    train_cfg["gp_ent_lambda"] = 0.0
    train_cfg["gp_init_tau"] = float(model_tau)
    train_cfg["gp_init_v"] = float(math.sqrt(max(nu2, 0.0)))
    train_cfg["gp_init_sigma2_y"] = float(DATA_SIGMA2_Y)
    train_cfg["gp_train_params"] = ["v", "sigma2_y"]

    stamp = datetime.now().strftime("%y%m%d_%H%M%S")
    if family == "gp":
        name = fixed_run_name(stamp, "gp", nu2, model_tau)
    else:
        name = fixed_run_name_matern(stamp, nu2, model_tau)
    save_path = build_save_path(name)
    save_path.mkdir(parents=True, exist_ok=True)
    (save_path / "anl").mkdir(exist_ok=True)
    (save_path / "post").mkdir(exist_ok=True)

    config_to_save = dict(cfg)
    config_to_save["model_type"] = "GP_fix"
    config_to_save["fixed_tau"] = float(model_tau)
    with open(save_path / "config.json", "w", encoding="utf-8") as f:
        json.dump(config_to_save, f, indent=2, ensure_ascii=False)

    train_gp(train_cfg, str(save_path), str(dataset_path))
    return save_path


def ensure_ts(run_dir: Path) -> float:
    ts_path = run_dir / "ts" / "TS_K1.npz"
    if not ts_path.exists():
        ts_model(
            run_dir=run_dir,
            num_arms=1,
            n_samples=1,
            n_reps=1,
            force_recompute=False,
            use_gpu=True,
            gpu_device="cuda:0",
            strict_gpu=True,
        )
    with np.load(ts_path) as d:
        reg = np.asarray(d["reg_star_pi"], dtype=float)
    return float(np.nanmean(np.cumsum(reg, axis=-1)[..., -1]))


def entropy_gp_y(nu2: float) -> float:
    t = np.arange(T, dtype=float)
    diff = t[:, None] - t[None, :]
    K = (SIGMA_F ** 2) * np.exp(-0.5 * (diff ** 2) / (DATA_TAU ** 2))
    Sigma = K + float(nu2) * np.ones((T, T), dtype=float) + DATA_SIGMA2_Y * np.eye(T, dtype=float)
    return gaussian_entropy(Sigma)


def entropy_matern_y(nu2: float) -> float:
    t = np.arange(T, dtype=float)
    r = np.abs(t[:, None] - t[None, :]).astype(float)
    s = np.sqrt(5.0) * r / DATA_TAU
    K = (SIGMA_F ** 2) * (1.0 + s + (s ** 2) / 3.0) * np.exp(-s)
    Sigma = K + float(nu2) * np.ones((T, T), dtype=float) + DATA_SIGMA2_Y * np.eye(T, dtype=float)
    return gaussian_entropy(Sigma)


def gaussian_entropy(Sigma: np.ndarray) -> float:
    eye = np.eye(Sigma.shape[0], dtype=float)
    for i in range(8):
        jitter = 0.0 if i == 0 else 10.0 ** (i - 12)
        sign, logdet = np.linalg.slogdet(Sigma + jitter * eye)
        if sign > 0:
            return 0.5 * (Sigma.shape[0] * math.log(2.0 * math.pi * math.e) + float(logdet))
    raise RuntimeError("failed to compute positive logdet for entropy")


class AffineCenterNorm(mcolors.Normalize):
    def __init__(self, vmin: float, vcenter: float, vmax: float, clip: bool = False):
        super().__init__(vmin=vmin, vmax=vmax, clip=clip)
        self.vcenter = float(vcenter)
        self.affine_scale = 0.5 / COLOR_HALF_SPAN

    def __call__(self, value, clip=None):
        if clip is None:
            clip = self.clip
        arr = np.ma.asarray(value)
        out = 0.5 + self.affine_scale * (arr - self.vcenter)
        if clip:
            out = np.ma.clip(out, 0.0, 1.0)
        return out

    def inverse(self, value):
        arr = np.asarray(value)
        return self.vcenter + (arr - 0.5) / self.affine_scale


def build_rows_gp() -> list[dict]:
    rows: list[dict] = []
    for nu2 in NU2_VALUES:
        ds = gp_dataset_dir(nu2)
        if not ds.exists():
            raise FileNotFoundError(f"dataset not found: {ds}")
        for model_tau in MODEL_TAUS:
            run_dir = train_fixed_gp(ds, nu2, model_tau, family="gp")
            final_cfg = json.loads((run_dir / "gp_hyper_final.json").read_text(encoding="utf-8"))
            ts_reg = ensure_ts(run_dir)
            rows.append(
                {
                    "run": run_dir.name,
                    "family": "gp",
                    "dataset": ds.name,
                    "data_tau": DATA_TAU,
                    "data_sigma2_Y": DATA_SIGMA2_Y,
                    "nu2_true": float(nu2),
                    "model_tau_fixed": float(model_tau),
                    "tau_learned": float(final_cfg["tau"]),
                    "nu2": float(final_cfg["nu2"]),
                    "sigma2_Y": float(final_cfg["sigma2_Y"]),
                    "log_likelihood": float(final_cfg.get("log_likelihood", float("nan"))),
                    "elbo": float(final_cfg.get("elbo", float("nan"))),
                    "kl": float(final_cfg.get("kl", float("nan"))),
                    "ts_reg": float(ts_reg),
                    "data_entropy": float(entropy_gp_y(nu2)),
                }
            )
    return rows


def build_rows_matern() -> list[dict]:
    rows: list[dict] = []
    for nu2 in NU2_VALUES:
        ds = ensure_matern_dataset(nu2)
        for model_tau in MODEL_TAUS:
            run_dir = train_fixed_gp(ds, nu2, model_tau, family="matern")
            final_cfg = json.loads((run_dir / "gp_hyper_final.json").read_text(encoding="utf-8"))
            ts_reg = ensure_ts(run_dir)
            rows.append(
                {
                    "run": run_dir.name,
                    "family": "matern",
                    "dataset": ds.name,
                    "data_tau": DATA_TAU,
                    "data_beta": DATA_BETA,
                    "data_sigma2_Y": DATA_SIGMA2_Y,
                    "nu2_true": float(nu2),
                    "model_tau_fixed": float(model_tau),
                    "tau_learned": float(final_cfg["tau"]),
                    "nu2": float(final_cfg["nu2"]),
                    "sigma2_Y": float(final_cfg["sigma2_Y"]),
                    "log_likelihood": float(final_cfg.get("log_likelihood", float("nan"))),
                    "elbo": float(final_cfg.get("elbo", float("nan"))),
                    "kl": float(final_cfg.get("kl", float("nan"))),
                    "ts_reg": float(ts_reg),
                    "data_entropy": float(entropy_matern_y(nu2)),
                }
            )
    return rows


def plot_family(rows: list[dict], family: str) -> list[Path]:
    out_paths: list[Path] = []
    PLOT_ROOT.mkdir(parents=True, exist_ok=True)
    reg_cmap = plt.cm.coolwarm_r

    for nu2 in NU2_VALUES:
        subset = [r for r in rows if float(r["nu2_true"]) == float(nu2)]
        subset.sort(key=lambda r: float(r["model_tau_fixed"]))
        for r in subset:
            r["rec_nll"] = -(float(r["elbo"]) + float(r["kl"]))

        xs = [float(r["kl"]) for r in subset]
        ys = [float(r["rec_nll"]) for r in subset]
        regs = [float(r["ts_reg"]) for r in subset]
        H = float(subset[0]["data_entropy"])
        reg_min = min(regs)
        reg_max = max(regs)
        center_row = max(subset, key=lambda r: float(r["elbo"]))
        reg_center = float(center_row["ts_reg"])
        reg_norm = AffineCenterNorm(
            vmin=reg_center - COLOR_HALF_SPAN,
            vcenter=reg_center,
            vmax=reg_center + COLOR_HALF_SPAN,
            clip=True,
        )

        fig, ax = plt.subplots(1, 1, figsize=(5.8, 5.8), constrained_layout=True)
        for r in subset:
            tau = float(r["model_tau_fixed"])
            x = float(r["kl"])
            y = float(r["rec_nll"])
            color = reg_cmap(reg_norm(float(r["ts_reg"])))
            ax.scatter(x, y, s=64, facecolor=color, edgecolor="black", linewidth=0.9, zorder=2)
            ax.annotate(f"{fmt(tau)}", (x, y), xytext=(5, 4), textcoords="offset points", fontsize=8)

        ax.plot([0.0, H], [H, 0.0], color="black", linewidth=1.2, zorder=1)
        ax.annotate(
            f"H={H:.2f}",
            (0.0, H),
            xytext=(8, -8),
            textcoords="offset points",
            ha="left",
            va="top",
            fontsize=10,
            color="black",
        )

        lim_max = max(max(xs, default=1.0), max(ys, default=1.0))
        lim_pad = 0.03 * lim_max if lim_max > 0 else 1.0
        ax.set_xlim(0.0, lim_max + lim_pad)
        ax.set_ylim(0.0, lim_max + lim_pad)
        ax.set_box_aspect(1)
        ax.set_xlabel("KL")
        ax.set_ylabel("REC")
        if family == "gp":
            ax.set_title(f"GP_fix on GP Data (data τ=5, data σ²ʏ=0.1, ν²={fmt(nu2)}): REC vs KL")
            out = PLOT_ROOT / f"GP_fix_on_GP_tau5_dataσ²ʏ0.1_ν²{fmt(nu2)}_nll_vs_kl.png"
        else:
            ax.set_title(f"GP_fix on Matern Data (data τ=5, β=2.5, data σ²ʏ=0.1, ν²={fmt(nu2)}): REC vs KL")
            out = PLOT_ROOT / f"GP_fix_on_Matern_tau5_beta2.5_dataσ²ʏ0.1_ν²{fmt(nu2)}_nll_vs_kl.png"
        ax.grid(True, alpha=0.3)
        sm = plt.cm.ScalarMappable(norm=reg_norm, cmap=reg_cmap)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, extend="both")
        cbar.set_label("TS regret")
        cbar.set_ticks([reg_center - COLOR_HALF_SPAN, reg_center, reg_center + COLOR_HALF_SPAN])
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        out_paths.append(out)
    return out_paths


def main() -> None:
    SAVE_ROOT.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    gp_rows = build_rows_gp()
    matern_rows = build_rows_matern()

    gp_summary = LOG_ROOT / "gp_fix_on_gp_tau5_nu2_grid_summary.json"
    matern_summary = LOG_ROOT / "gp_fix_on_matern_tau5_beta2p5_nu2_grid_summary.json"
    gp_summary.write_text(json.dumps(gp_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    matern_summary.write_text(json.dumps(matern_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    outs = plot_family(gp_rows, family="gp") + plot_family(matern_rows, family="matern")
    print(json.dumps({
        "gp_summary": str(gp_summary),
        "matern_summary": str(matern_summary),
        "plots": [str(p) for p in outs],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
