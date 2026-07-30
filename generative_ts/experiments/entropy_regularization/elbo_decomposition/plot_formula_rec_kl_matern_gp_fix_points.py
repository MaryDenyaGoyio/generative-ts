from __future__ import annotations
from generative_ts.paths import LOGS_ROOT as ARTIFACT_LOGS_ROOT, PLOTS_ROOT as ARTIFACT_PLOTS_ROOT

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


from generative_ts.paths import PROJECT_ROOT
PLOT_ROOT = ARTIFACT_PLOTS_ROOT / "hyp" / "gp_kernel_mismatch_nll_vs_kl"
TS_SUMMARY_PATH = ARTIFACT_PLOTS_ROOT / "ts" / "gp_fix_on_matern" / "GP_fix_on_Matern_tau5_beta2.5_dataσ²ʏ0.1_ts_dec_summary.json"
LOG_ROOT = ARTIFACT_LOGS_ROOT

T = 300
SIGMA_F = 1.0

DATA_TAU = 5.0
DATA_BETA = 2.5
DATA_NU2 = 10.0
DATA_SIGMA2_Y = 0.1

DEVICE = torch.device("cuda:0")
DTYPE = torch.float64


def fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def time_grid() -> torch.Tensor:
    return torch.arange(T, device=DEVICE, dtype=DTYPE)


def rbf_kernel(t: torch.Tensor, tau: float) -> torch.Tensor:
    diff = t[:, None] - t[None, :]
    return (SIGMA_F ** 2) * torch.exp(-0.5 * diff.square() / (float(tau) ** 2))


def matern_kernel_beta25(t: torch.Tensor, tau: float) -> torch.Tensor:
    r = (t[:, None] - t[None, :]).abs()
    s = math.sqrt(5.0) * r / float(tau)
    return (SIGMA_F ** 2) * (1.0 + s + (s.square()) / 3.0) * torch.exp(-s)


def make_psd(mat: torch.Tensor) -> torch.Tensor:
    return 0.5 * (mat + mat.T)


def chol_with_jitter(mat: torch.Tensor, base_jitter: float = 1e-10, max_tries: int = 8):
    mat = make_psd(mat)
    eye = torch.eye(mat.shape[0], device=mat.device, dtype=mat.dtype)
    last_err = None
    for i in range(max_tries):
        jitter = base_jitter * (10.0 ** i)
        try:
            return torch.linalg.cholesky(mat + jitter * eye), jitter
        except RuntimeError as e:
            last_err = e
    raise RuntimeError(f"Cholesky failed after jitter retries: {last_err}")


def logdet_from_chol(L: torch.Tensor) -> torch.Tensor:
    return 2.0 * torch.log(torch.diagonal(L)).sum()


def gaussian_entropy(logdet_sigma: torch.Tensor) -> torch.Tensor:
    return 0.5 * (T * math.log(2.0 * math.pi * math.e) + logdet_sigma)


def exact_expected_terms(K_model: torch.Tensor, sigma2_y_model: float, Sigma_star: torch.Tensor):
    eye = torch.eye(T, device=DEVICE, dtype=DTYPE)
    sigma2 = torch.tensor(float(sigma2_y_model), device=DEVICE, dtype=DTYPE)
    Sigma_model = make_psd(K_model + sigma2 * eye)

    L_sigma, jitter_sigma = chol_with_jitter(Sigma_model)
    logdet_sigma = logdet_from_chol(L_sigma)

    sigma_inv_sigma_star = torch.cholesky_solve(Sigma_star, L_sigma)
    expected_nll = 0.5 * (torch.trace(sigma_inv_sigma_star) + logdet_sigma + T * math.log(2.0 * math.pi))

    # Match the exact ELBO decomposition used in generative_ts/train/gp.py:
    # kl(x) = 0.5 * [ sigma2 * tr(C^{-1}) + x^T C^{-1} K C^{-1} x - T - T log sigma2 + logdet C ]
    C_inv = torch.cholesky_inverse(L_sigma)
    tr_Cinv = torch.trace(C_inv)
    quad_expect = torch.trace(C_inv @ K_model @ C_inv @ Sigma_star)
    expected_kl = 0.5 * (sigma2 * tr_Cinv + quad_expect - T - T * torch.log(sigma2) + logdet_sigma)
    expected_rec = expected_nll - expected_kl

    return {
        "KL": float(expected_kl.detach().cpu()),
        "REC": float(expected_rec.detach().cpu()),
        "NLL": float(expected_nll.detach().cpu()),
        "jitters": {
            "sigma": float(jitter_sigma),
        },
    }


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    rows = json.loads(TS_SUMMARY_PATH.read_text(encoding="utf-8"))
    rows = sorted(rows, key=lambda r: float(r["model_tau_fixed"]))

    t = time_grid()
    one = torch.ones((T, T), device=DEVICE, dtype=DTYPE)
    eye = torch.eye(T, device=DEVICE, dtype=DTYPE)

    K_star_latent = matern_kernel_beta25(t, DATA_TAU) + DATA_NU2 * one
    Sigma_star = make_psd(K_star_latent + DATA_SIGMA2_Y * eye)
    L_star, _ = chol_with_jitter(Sigma_star)
    H_star = float(gaussian_entropy(logdet_from_chol(L_star)).detach().cpu())

    out_rows = []
    for r in rows:
        tau = float(r["model_tau_fixed"])
        nu2 = float(r["nu2"])
        sigma2_y = float(r["sigma2_Y"])
        K_model = make_psd(rbf_kernel(t, tau) + nu2 * one)
        terms = exact_expected_terms(K_model, sigma2_y, Sigma_star)
        out_rows.append(
            {
                "model_tau_fixed": tau,
                "nu2_learned": nu2,
                "sigma2_Y_learned": sigma2_y,
                "KL_formula": terms["KL"],
                "REC_formula": terms["REC"],
                "NLL_formula": terms["NLL"],
                "regret": float(r["reg_star_pi"]),
                "H_star": H_star,
                "jitters": terms["jitters"],
            }
        )

    PLOT_ROOT.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    out_json = LOG_ROOT / "formula_rec_kl_matern_gp_fix_points.json"
    out_png = PLOT_ROOT / "Formula_on_Matern_tau5_beta2.5_dataσ²ʏ0.1_REC_vs_KL_GP_fix_points.png"
    out_json.write_text(json.dumps(out_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    xs = np.array([r["KL_formula"] for r in out_rows], dtype=float)
    ys = np.array([r["REC_formula"] for r in out_rows], dtype=float)
    taus = [float(r["model_tau_fixed"]) for r in out_rows]
    regrets = [float(r["regret"]) for r in out_rows]

    tau_min, tau_max = min(taus), max(taus)
    colors = [plt.cm.coolwarm_r((tau - tau_min) / (tau_max - tau_min)) for tau in taus]

    fig, ax = plt.subplots(figsize=(7.8, 7.8))
    ax.scatter(xs, ys, c=colors, s=88, edgecolors="black", linewidths=0.7, zorder=3)

    lim_max = 2.0 * H_star
    xline = np.linspace(0.0, min(lim_max, H_star), 200)
    yline = H_star - xline
    ax.plot(xline, yline, color="black", lw=1.6, zorder=2)
    ax.text(2.0, H_star - 4.0, f"H={H_star:.2f}", fontsize=11, color="black")

    for x, y, reg in zip(xs, ys, regrets):
        ax.text(x + 4.5, y + 3.0, f"{reg:.2f}", fontsize=9, color="black")

    handles = []
    unique_taus = sorted(set(taus))
    for tau in unique_taus:
        c = plt.cm.coolwarm_r((tau - tau_min) / (tau_max - tau_min))
        h = plt.Line2D([0], [0], marker="o", linestyle="", markersize=8,
                       markerfacecolor=c, markeredgecolor="black", label=f"τ={fmt(tau)}")
        handles.append(h)
    ax.legend(handles=handles, loc="upper right", framealpha=0.95)

    ax.set_xlim(0, lim_max)
    ax.set_ylim(0, lim_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("KL")
    ax.set_ylabel("REC")
    ax.set_title("Formula on Matern Data (using learned GP_fix hyperparameters): REC vs KL")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)

    print(json.dumps({
        "plot": str(out_png),
        "json": str(out_json),
        "num_points": len(out_rows),
        "H_star": H_star,
        "device": str(DEVICE),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
