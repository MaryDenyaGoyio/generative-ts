#!/usr/bin/env python3
from __future__ import annotations
from generative_ts.paths import DATASETS_ROOT
from generative_ts.paths import PLOTS_ROOT as ARTIFACT_PLOTS_ROOT

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from generative_ts.pipeline.bandit.thompson_sampling import thompson_sampling
from generative_ts.modeling.models.gp import GP_ts
from generative_ts.infrastructure.datasets import load_outcome


from generative_ts.paths import PROJECT_ROOT as ROOT
OUT_DIR = ARTIFACT_PLOTS_ROOT / "ts" / "reg_by_τ_model_τ_offset"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_TAUS = [1, 2, 3, 4, 5]
SIGMA2S = [0.1, 1.0]
NU2 = 10.0
N = 100
OFFSETS = [0, 1, 2, 3, 4, 5]
C = 0.0


def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def _dataset_path(data_tau: float, sigma2: float, nu2: float) -> Path:
    return DATASETS_ROOT / "gp" / f"gp_T300_τ{_fmt(data_tau)}_ν²{_fmt(nu2)}_σ²ʏ{_fmt(sigma2)}"


def _run_one(data_tau: float, model_tau: float, sigma2: float, nu2: float) -> float:
    ds_path = _dataset_path(data_tau, sigma2, nu2)
    cfg = json.loads((ds_path / "config.json").read_text(encoding="utf-8"))
    data_cfg = dict(cfg["data"])
    rewards = load_outcome(str(ds_path)).astype(np.float32)[:N, :, :]
    latent = np.load(ds_path / "latent_theta.npy").astype(np.float32)[:N, :, :]

    model_cfg = dict(data_cfg)
    model_cfg["tau"] = float(model_tau)
    model_cfg["v"] = float(np.sqrt(float(nu2)))
    model_cfg["sigma2_Y"] = float(sigma2)
    model = GP_ts(config_dict={"data": model_cfg})

    rewards_b = rewards[:, None, :, :]
    latent_b = latent[:, None, :, :]

    seed = int(20260313 + 1000 * data_tau + 100 * model_tau + 10 * sigma2)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    out = thompson_sampling(
        model=model,
        rewards_np=rewards_b,
        latent_np=latent_b,
        n_samples=1,
        fixed_arm_value=float(C),
        use_gpu=bool(torch.cuda.is_available()),
        gpu_device="cuda:0",
        strict_gpu=False,
    )
    reg = np.asarray(out["reg_star_pi"], dtype=np.float32)
    return float(reg.sum(axis=1).mean())


def _plot_sigma(sigma2: float) -> Path:
    rows = []
    reg_tau1000 = {}
    for data_tau in DATA_TAUS:
        for d in OFFSETS:
            model_tau = float(data_tau + d)
            reg = _run_one(data_tau=float(data_tau), model_tau=model_tau, sigma2=float(sigma2), nu2=NU2)
            rows.append({"data_tau": float(data_tau), "model_tau": model_tau, "regret": reg})
        reg_tau1000[float(data_tau)] = _run_one(data_tau=float(data_tau), model_tau=1000.0, sigma2=float(sigma2), nu2=NU2)

    x = np.asarray([r["data_tau"] for r in rows], dtype=float)
    y = np.asarray([r["model_tau"] for r in rows], dtype=float)
    reg = np.asarray([r["regret"] for r in rows], dtype=float)
    reg_extra = np.asarray([reg_tau1000[float(t)] for t in DATA_TAUS], dtype=float)
    norm = plt.Normalize(vmin=float(np.min(np.concatenate([reg, reg_extra]))), vmax=float(np.max(np.concatenate([reg, reg_extra]))))
    cmap = plt.cm.viridis

    fig, ax = plt.subplots(figsize=(8.2, 7.2))
    y_lo, y_hi = 0.8, 10.2
    for xi in DATA_TAUS:
        ri = float(reg_tau1000[float(xi)])
        ax.vlines(float(xi), y_lo, y_hi, colors=[cmap(norm(ri))], linewidth=4.0, alpha=0.28, zorder=1)
        ax.text(float(xi) + 0.03, y_hi - 0.28, f"{ri:.1f}", fontsize=9.0, alpha=0.95, color=cmap(norm(ri)), clip_on=True)
    sc = ax.scatter(x, y, c=reg, cmap=cmap, norm=norm, s=110, edgecolors="k", linewidths=0.6, zorder=3)
    for xi, yi, ri in zip(x, y, reg):
        ax.text(float(xi) + 0.03, float(yi) + 0.05, f"{ri:.1f}", fontsize=8.5, alpha=0.9, clip_on=True)

    ax.set_xlabel("data τ")
    ax.set_ylabel("model τ")
    ax.set_title(f"GP: regret on (τ, τ+0..5) for σ²ʏ={_fmt(sigma2)}, ν²={_fmt(NU2)}")
    ax.set_xlim(0.8, 5.2)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xticks(DATA_TAUS)
    ax.set_yticks(list(range(1, 11)))
    ax.grid(True, alpha=0.25)
    fig.colorbar(sc, ax=ax, label="cumulative regret")

    out_path = OUT_DIR / f"GP_reg_by_data_τ_model_τplus0to5_for_σ²ʏ={_fmt(sigma2)}_ν²={_fmt(NU2)}.png"
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    out_paths = [_plot_sigma(sigma2) for sigma2 in SIGMA2S]
    for p in out_paths:
        print(p)


if __name__ == "__main__":
    main()
