from __future__ import annotations
from generative_ts.paths import LOGS_ROOT as ARTIFACT_LOGS_ROOT, PLOTS_ROOT as ARTIFACT_PLOTS_ROOT

import json
import math
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import torch


from generative_ts.paths import PROJECT_ROOT
PLOT_ROOT = ARTIFACT_PLOTS_ROOT / "hyp" / "gp_kernel_mismatch_nll_vs_kl"
LOG_ROOT = ARTIFACT_LOGS_ROOT
T = 300
SIGMA_F = 1.0

DATA_TAU = 5.0
DATA_BETA = 2.5
DATA_NU2 = 10.0
DATA_SIGMA2_Y = 0.1

MODEL_TAUS = [1.0, 1.2, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 15.0]
MODEL_NU2S = [10.0]
MODEL_SIGMA2_YS = [0.01] + [round(0.1 * i, 1) for i in range(1, 11)]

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

    # Expected NLL under p*(x)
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
        "expected_nll": float(expected_nll.detach().cpu()),
        "expected_kl": float(expected_kl.detach().cpu()),
        "expected_rec": float(expected_rec.detach().cpu()),
        "logdet_sigma": float(logdet_sigma.detach().cpu()),
        "jitters": {
            "sigma": float(jitter_sigma),
        },
    }


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    t = time_grid()
    one = torch.ones((T, T), device=DEVICE, dtype=DTYPE)
    eye = torch.eye(T, device=DEVICE, dtype=DTYPE)

    K_star_latent = matern_kernel_beta25(t, DATA_TAU) + DATA_NU2 * one
    Sigma_star = make_psd(K_star_latent + DATA_SIGMA2_Y * eye)
    L_star, _ = chol_with_jitter(Sigma_star)
    H_star = float(gaussian_entropy(logdet_from_chol(L_star)).detach().cpu())

    tau_min, tau_max = min(MODEL_TAUS), max(MODEL_TAUS)
    nu2_min, nu2_max = min(MODEL_NU2S), max(MODEL_NU2S)
    s2_min, s2_max = min(MODEL_SIGMA2_YS), max(MODEL_SIGMA2_YS)

    rows = []
    for tau in MODEL_TAUS:
        K_rbf_base = rbf_kernel(t, tau)
        for nu2 in MODEL_NU2S:
            K_model = make_psd(K_rbf_base + float(nu2) * one)
            for sigma2_y in MODEL_SIGMA2_YS:
                terms = exact_expected_terms(K_model, sigma2_y, Sigma_star)
                rows.append(
                    {
                        "model_tau": float(tau),
                        "model_nu2": float(nu2),
                        "model_sigma2_Y": float(sigma2_y),
                        "KL": terms["expected_kl"],
                        "REC": terms["expected_rec"],
                        "NLL": terms["expected_nll"],
                        "H_star": H_star,
                        "rgb": [
                            (float(tau) - tau_min) / (tau_max - tau_min),
                            0.0 if nu2_max == nu2_min else (float(nu2) - nu2_min) / (nu2_max - nu2_min),
                            (float(sigma2_y) - s2_min) / (s2_max - s2_min),
                        ],
                        "jitters": terms["jitters"],
                    }
                )

    PLOT_ROOT.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)

    out_json = LOG_ROOT / "formula_rec_kl_matern_tau5_beta2.5_dataσ²ʏ0.1_rgb.json"
    out_png = PLOT_ROOT / "Formula_on_Matern_tau5_beta2.5_dataσ²ʏ0.1_REC_vs_KL_rgb.png"
    out_json.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    xs = np.array([r["KL"] for r in rows], dtype=float)
    ys = np.array([r["REC"] for r in rows], dtype=float)

    fig = plt.figure(figsize=(11.2, 8.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[4.5, 1.5], wspace=0.18)
    ax = fig.add_subplot(gs[0, 0])

    def tau_face_color(tau: float):
        frac = (float(tau) - tau_min) / (tau_max - tau_min)
        return plt.cm.Reds(0.25 + 0.70 * frac)[:3]

    def sigma_edge_color(sigma2_y: float):
        frac = (float(sigma2_y) - s2_min) / (s2_max - s2_min)
        return plt.cm.Blues(0.25 + 0.70 * frac)

    subset = [r for r in rows if float(r["model_nu2"]) == 10.0]
    face = [tau_face_color(r["model_tau"]) for r in subset]
    edge = [sigma_edge_color(r["model_sigma2_Y"]) for r in subset]
    ax.scatter(
        [r["KL"] for r in subset],
        [r["REC"] for r in subset],
        c=face,
        s=52,
        marker="o",
        edgecolors=edge,
        linewidths=2.2,
        alpha=0.45,
        zorder=2,
    )

    lim_max = 2.0 * H_star
    xline = np.linspace(0.0, min(lim_max, H_star), 200)
    yline = H_star - xline
    ax.plot(xline, yline, color="black", lw=1.6)
    ax.text(2.0, H_star - 4.0, f"H={H_star:.2f}", fontsize=11, color="black")

    ax.set_xlim(0, lim_max)
    ax.set_ylim(0, lim_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("KL")
    ax.set_ylabel("REC")
    ax.set_title("Formula on Matern Data (data τ=5, β=2.5, data σ²ʏ=0.1): REC vs KL")
    ax.grid(True, alpha=0.3)

    # Two legend panels: face color for tau, edge color for sigma2_Y
    sg = gs[0, 1].subgridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.35)

    ax_tau = fig.add_subplot(sg[0, 0])
    tau_vals = np.linspace(tau_min, tau_max, 200)
    tau_plane = np.zeros((30, len(tau_vals), 3), dtype=float)
    for ix, tau in enumerate(tau_vals):
        tau_plane[:, ix, :] = tau_face_color(float(tau))
    ax_tau.imshow(tau_plane, origin="lower", aspect="auto")
    ax_tau.set_title("Face color", fontsize=11, pad=6)
    ax_tau.set_xticks([0, len(tau_vals) - 1])
    ax_tau.set_xticklabels([fmt(tau_min), fmt(tau_max)], fontsize=9)
    ax_tau.set_yticks([])
    ax_tau.set_xlabel("τ", fontsize=10)
    for spine in ax_tau.spines.values():
        spine.set_linewidth(0.8)
        spine.set_edgecolor("0.25")

    ax_sig = fig.add_subplot(sg[1, 0])
    sigma_vals = np.linspace(s2_min, s2_max, 200)
    sig_plane = np.zeros((30, len(sigma_vals), 4), dtype=float)
    for ix, sigma2_y in enumerate(sigma_vals):
        sig_plane[:, ix, :] = sigma_edge_color(float(sigma2_y))
    ax_sig.imshow(sig_plane, origin="lower", aspect="auto")
    ax_sig.set_title("Edge color", fontsize=11, pad=6)
    ax_sig.set_xticks([0, len(sigma_vals) - 1])
    ax_sig.set_xticklabels([fmt(s2_min), fmt(s2_max)], fontsize=9)
    ax_sig.set_yticks([])
    ax_sig.set_xlabel("σ²ʏ", fontsize=10)
    for spine in ax_sig.spines.values():
        spine.set_linewidth(0.8)
        spine.set_edgecolor("0.25")

    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)

    print(json.dumps({
        "plot": str(out_png),
        "json": str(out_json),
        "num_points": len(rows),
        "H_star": H_star,
        "device": str(DEVICE),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
