from __future__ import annotations
from generative_ts.paths import DATASETS_ROOT
from generative_ts.paths import LOGS_ROOT as ARTIFACT_LOGS_ROOT, PLOTS_ROOT as ARTIFACT_PLOTS_ROOT

import json
import math
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import torch


from generative_ts.paths import PROJECT_ROOT as REPO
DATA_ROOT = DATASETS_ROOT / "gp_matern"
OUT_DIR = ARTIFACT_PLOTS_ROOT / "hyp" / "gp_kernel_mismatch_nll_vs_kl"
SUMMARY_PATH = ARTIFACT_LOGS_ROOT / "fixed_gp_on_matern_tau5_beta2.5_rec_kl.json"

T = 300
DATA_TAU = 5.0
DATA_BETA = 2.5
DATA_SIGMA2_Y = 0.1
NU2 = 10.0
MODEL_SIGMA2_VALUES = [0.1, 1.0]
MODEL_TAU_VALUES = list(range(1, 11))
SIGMA_F = 1.0


def fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def dataset_dir(sigma2_y: float) -> Path:
    return DATA_ROOT / f"gp_matern_T{T}_τ{fmt(DATA_TAU)}_β{fmt(DATA_BETA)}_ν²{fmt(NU2)}_σ²ʏ{fmt(sigma2_y)}"


def rbf_covariance(tau: float, v: float, sigma2_y: float, T: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t = torch.arange(T, device=device, dtype=torch.float64)
    diff = t[:, None] - t[None, :]
    K = (SIGMA_F ** 2) * torch.exp(-0.5 * (diff ** 2) / (float(tau) ** 2))
    ones = torch.ones(T, T, device=device, dtype=torch.float64)
    eye = torch.eye(T, device=device, dtype=torch.float64)
    Sigma0 = K + (float(v) ** 2) * ones
    C = Sigma0 + float(sigma2_y) * eye
    return K, Sigma0, C


def solve_batch(C: torch.Tensor, Y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    eye = torch.eye(C.shape[0], device=C.device, dtype=C.dtype)
    mat = None
    L = None
    for i in range(6):
        jitter = 1e-6 * (10 ** i)
        mat = C + jitter * eye
        try:
            L = torch.linalg.cholesky(mat)
            break
        except RuntimeError:
            continue
    if L is None or mat is None:
        raise RuntimeError("failed to factorize covariance matrix")
    logdet = 2.0 * torch.sum(torch.log(torch.diag(L)))
    alpha = torch.cholesky_solve(Y.T, L)
    C_inv = torch.cholesky_inverse(L)
    return alpha, logdet, C_inv


def rec_kl_for_fixed_model(ds: Path, tau_model: float, sigma2_y_model: float, device: torch.device) -> dict:
    Y = np.load(ds / "outcome_Y.npy")
    Y = torch.as_tensor(Y[..., 0], dtype=torch.float64, device=device)
    _, Sigma0, C = rbf_covariance(tau=tau_model, v=math.sqrt(NU2), sigma2_y=sigma2_y_model, T=Y.shape[1], device=device)
    alpha, logdet, C_inv = solve_batch(C, Y)
    tr_Cinv = torch.trace(C_inv)
    mu = Sigma0 @ alpha
    diff_mu = Y.T - mu
    sq = torch.sum(diff_mu ** 2, dim=0)
    tr_Sigma = float(sigma2_y_model) * (Y.shape[1] - float(sigma2_y_model) * tr_Cinv)
    const_ll = Y.shape[1] * (math.log(2 * math.pi) + math.log(float(sigma2_y_model)))
    eq_loglik = -0.5 * (const_ll + (sq + tr_Sigma) / float(sigma2_y_model))
    quad_post = torch.sum(mu * alpha, dim=0)
    kl = 0.5 * (float(sigma2_y_model) * tr_Cinv + quad_post - Y.shape[1] - Y.shape[1] * math.log(float(sigma2_y_model)) + logdet)
    rec = -eq_loglik
    return {
        "tau_model": float(tau_model),
        "sigma2_y_model": float(sigma2_y_model),
        "rec_mean": float(rec.mean().detach().cpu().item()),
        "kl_mean": float(kl.mean().detach().cpu().item()),
    }


def compute_rows(device: torch.device) -> list[dict]:
    rows: list[dict] = []
    ds = dataset_dir(DATA_SIGMA2_Y)
    if not ds.exists():
        raise FileNotFoundError(f"dataset not found: {ds}")
    for sigma2_model in MODEL_SIGMA2_VALUES:
        for tau_model in MODEL_TAU_VALUES:
            row = rec_kl_for_fixed_model(ds=ds, tau_model=float(tau_model), sigma2_y_model=float(sigma2_model), device=device)
            row.update(
                {
                    "data_tau": DATA_TAU,
                    "data_beta": DATA_BETA,
                    "data_sigma2_y": float(DATA_SIGMA2_Y),
                    "nu2": NU2,
                }
            )
            rows.append(row)
    return rows


def plot_rows(rows: list[dict]) -> list[Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sigma_vals = sorted({float(r["sigma2_y_model"]) for r in rows})
    cmap = plt.cm.coolwarm_r
    norm = mcolors.Normalize(vmin=min(MODEL_TAU_VALUES), vmax=max(MODEL_TAU_VALUES))

    fig, axes = plt.subplots(1, len(sigma_vals), figsize=(5.6 * len(sigma_vals), 5.8), constrained_layout=True)
    axes = np.atleast_1d(axes)

    x_all: list[float] = []
    y_all: list[float] = []
    for ax, sigma2 in zip(axes, sigma_vals):
        subset = [r for r in rows if float(r["sigma2_y_model"]) == sigma2]
        subset.sort(key=lambda r: float(r["tau_model"]))
        for r in subset:
            x = float(r["kl_mean"])
            y = float(r["rec_mean"])
            x_all.append(x)
            y_all.append(y)
            color = cmap(norm(float(r["tau_model"])))
            ax.scatter(x, y, s=60, facecolor=color, edgecolor="black", linewidth=0.8, zorder=2)
            ax.annotate(f"τ={fmt(float(r['tau_model']))}", (x, y), xytext=(5, 4), textcoords="offset points", fontsize=8)
        ax.set_title(f"model σ²ʏ={fmt(sigma2)}")
        ax.set_xlabel("KL")
        ax.set_ylabel("REC")
        ax.grid(True, alpha=0.3)
        ax.set_box_aspect(1)

    lim_max = max(max(x_all, default=1.0), max(y_all, default=1.0))
    lim_pad = 0.03 * lim_max if lim_max > 0 else 1.0
    for ax in axes:
        ax.set_xlim(0.0, lim_max + lim_pad)
        ax.set_ylim(0.0, lim_max + lim_pad)

    from matplotlib.lines import Line2D

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=cmap(norm(t)), markeredgecolor="black", markersize=7, label=f"τ={fmt(t)}")
        for t in MODEL_TAU_VALUES
    ]
    axes[0].legend(handles=handles, loc="best", fontsize=9)
    fig.suptitle("Fixed RBF Models on Matern Data (data τ=5, β=2.5, data σ²ʏ=0.1): REC vs KL", y=1.02)

    out = OUT_DIR / "GP_fixed_on_Matern_tau5_beta2.5_dataσ²ʏ0.1_nll_vs_kl.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return [out]


def main() -> None:
    device = torch.device("cuda:0")
    rows = compute_rows(device=device)
    SUMMARY_PATH.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    outs = plot_rows(rows)
    for out in outs:
        print(out)


if __name__ == "__main__":
    main()
