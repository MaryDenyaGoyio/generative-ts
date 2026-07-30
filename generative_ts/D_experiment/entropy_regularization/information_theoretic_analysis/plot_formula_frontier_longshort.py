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
LOG_ROOT = ARTIFACT_LOGS_ROOT

T = 300
DEVICE = torch.device("cuda:0")
DTYPE = torch.float64

# True data covariance: long-range Matern + nugget.
ELL_STAR = 50.0
A_STAR = 1.0
C_STAR = 0.6

# Model family: a * K_long(ell_L) + b * K_short(ell_S), sigma^2 = C_STAR - b.
ELL_SHORT = 0.45
ELL_LONG_GRID = [35.0, 40.0, 45.0, 50.0, 55.0, 60.0, 70.0]
B_GRID = [round(0.05 * i, 2) for i in range(10)]  # 0.00 ... 0.45
DELTA_NLL = 1.0


def fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def time_grid() -> torch.Tensor:
    return torch.arange(T, device=DEVICE, dtype=DTYPE)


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
        except RuntimeError as err:
            last_err = err
    raise RuntimeError(f"Cholesky failed after jitter retries: {last_err}")


def logdet_from_chol(L: torch.Tensor) -> torch.Tensor:
    return 2.0 * torch.log(torch.diagonal(L)).sum()


def gaussian_entropy(logdet_sigma: torch.Tensor) -> torch.Tensor:
    return 0.5 * (T * math.log(2.0 * math.pi * math.e) + logdet_sigma)


def matern32_kernel(t: torch.Tensor, ell: float) -> torch.Tensor:
    r = (t[:, None] - t[None, :]).abs()
    s = math.sqrt(3.0) * r / float(ell)
    return (1.0 + s) * torch.exp(-s)


def rbf_kernel(t: torch.Tensor, ell: float) -> torch.Tensor:
    d = t[:, None] - t[None, :]
    return torch.exp(-0.5 * d.square() / (float(ell) ** 2))


def expected_terms(K: torch.Tensor, sigma2: float, Sigma_star: torch.Tensor):
    eye = torch.eye(T, device=DEVICE, dtype=DTYPE)
    sigma2_t = torch.tensor(float(sigma2), device=DEVICE, dtype=DTYPE)
    C = make_psd(K + sigma2_t * eye)

    Lc, jitter_c = chol_with_jitter(C)
    logdet_c = logdet_from_chol(Lc)
    C_inv = torch.cholesky_inverse(Lc)

    expected_nll = 0.5 * (
        torch.trace(C_inv @ Sigma_star) + logdet_c + T * math.log(2.0 * math.pi)
    )

    Lk, jitter_k = chol_with_jitter(K)
    logdet_k = logdet_from_chol(Lk)
    K_inv = torch.cholesky_inverse(Lk)

    S_post = make_psd(K - K @ C_inv @ K)
    Ls, jitter_s = chol_with_jitter(S_post)
    logdet_s = logdet_from_chol(Ls)

    mu_quad = torch.trace(C_inv @ Sigma_star @ C_inv @ K)
    expected_kl = 0.5 * (
        torch.trace(K_inv @ S_post) + mu_quad - T + logdet_k - logdet_s
    )
    expected_rec = expected_nll - expected_kl
    return {
        "NLL": float(expected_nll.detach().cpu()),
        "KL": float(expected_kl.detach().cpu()),
        "REC": float(expected_rec.detach().cpu()),
        "jitters": {
            "C": float(jitter_c),
            "K": float(jitter_k),
            "S": float(jitter_s),
        },
    }


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    t = time_grid()
    eye = torch.eye(T, device=DEVICE, dtype=DTYPE)

    K_long_star = matern32_kernel(t, ELL_STAR)
    Sigma_star = make_psd(A_STAR * K_long_star + C_STAR * eye)
    L_star, _ = chol_with_jitter(Sigma_star)
    H_star = float(gaussian_entropy(logdet_from_chol(L_star)).detach().cpu())

    K_short = rbf_kernel(t, ELL_SHORT)
    lam1_star = float(torch.linalg.eigvalsh(make_psd(K_long_star))[-1].detach().cpu())

    rows = []
    for ell_long in ELL_LONG_GRID:
        K_long = matern32_kernel(t, ell_long)
        lam1_long = float(torch.linalg.eigvalsh(make_psd(K_long))[-1].detach().cpu())
        # Keep dominant low-frequency power roughly fixed across ell_long.
        a = A_STAR * lam1_star / lam1_long
        for b in B_GRID:
            sigma2 = C_STAR - b
            if sigma2 <= 0:
                continue
            K_model = make_psd(a * K_long + b * K_short)
            terms = expected_terms(K_model, sigma2, Sigma_star)
            rows.append(
                {
                    "ell_long": float(ell_long),
                    "a": float(a),
                    "b": float(b),
                    "sigma2": float(sigma2),
                    "NLL": terms["NLL"],
                    "KL": terms["KL"],
                    "REC": terms["REC"],
                    "H_star": H_star,
                    "jitters": terms["jitters"],
                }
            )

    best_nll = min(r["NLL"] for r in rows)
    frontier = [r for r in rows if r["NLL"] <= best_nll + DELTA_NLL]

    PLOT_ROOT.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    out_json = LOG_ROOT / "formula_frontier_longshort.json"
    out_png = PLOT_ROOT / "Formula_frontier_longshort_REC_vs_KL.png"
    out_json.write_text(
        json.dumps(
            {
                "setting": {
                    "T": T,
                    "true": {"kernel": "Matern32", "ell_star": ELL_STAR, "A_star": A_STAR, "C_star": C_STAR},
                    "model": {"kernel": "a*Matern32(ell_long)+b*RBF(ell_short)", "ell_short": ELL_SHORT},
                    "delta_nll": DELTA_NLL,
                },
                "best_nll": best_nll,
                "num_total": len(rows),
                "num_frontier": len(frontier),
                "rows": rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    ell_min, ell_max = min(ELL_LONG_GRID), max(ELL_LONG_GRID)
    b_min, b_max = min(B_GRID), max(B_GRID)

    def face_color(ell: float):
        frac = (ell - ell_min) / (ell_max - ell_min)
        return plt.cm.Reds(0.25 + 0.70 * frac)[:3]

    def edge_color(b: float):
        frac = 0.0 if b_max == b_min else (b - b_min) / (b_max - b_min)
        return plt.cm.Blues(0.25 + 0.70 * frac)

    fig = plt.figure(figsize=(11.2, 8.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[4.5, 1.5], wspace=0.18)
    ax = fig.add_subplot(gs[0, 0])

    # Show all points faintly, then the near-optimal frontier on top.
    ax.scatter(
        [r["KL"] for r in rows],
        [r["REC"] for r in rows],
        s=32,
        c=[face_color(r["ell_long"]) for r in rows],
        edgecolors=[edge_color(r["b"]) for r in rows],
        linewidths=1.6,
        alpha=0.18,
        zorder=1,
    )
    ax.scatter(
        [r["KL"] for r in frontier],
        [r["REC"] for r in frontier],
        s=64,
        c=[face_color(r["ell_long"]) for r in frontier],
        edgecolors=[edge_color(r["b"]) for r in frontier],
        linewidths=2.2,
        alpha=0.95,
        zorder=3,
    )

    H = H_star
    lim_max = 2.0 * H
    xline = np.linspace(0.0, min(lim_max, H), 200)
    ax.plot(xline, H - xline, color="black", lw=1.6, zorder=2)
    ax.text(2.0, H - 4.0, f"H={H:.2f}", fontsize=11, color="black")

    # Frontier band: NLL within DELTA_NLL of optimum.
    xline2 = np.linspace(0.0, min(lim_max, best_nll + DELTA_NLL), 200)
    ax.plot(xline2, best_nll + DELTA_NLL - xline2, color="black", lw=1.1, ls="--", alpha=0.7, zorder=2)
    ax.text(2.0, best_nll + DELTA_NLL - 4.0, f"H+{DELTA_NLL:g}", fontsize=10, color="black")

    for r in frontier:
        ax.text(r["KL"] + 2.6, r["REC"] + 1.8, f"({fmt(r['ell_long'])},{r['b']:.2f})", fontsize=7.5)

    ax.set_xlim(0, lim_max)
    ax.set_ylim(0, lim_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("KL")
    ax.set_ylabel("REC")
    ax.set_title("Formula Frontier: REC vs KL")
    ax.grid(True, alpha=0.3)

    sg = gs[0, 1].subgridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.35)

    ax_ell = fig.add_subplot(sg[0, 0])
    ell_vals = np.linspace(ell_min, ell_max, 200)
    ell_plane = np.zeros((30, len(ell_vals), 3), dtype=float)
    for ix, ell in enumerate(ell_vals):
        ell_plane[:, ix, :] = face_color(float(ell))
    ax_ell.imshow(ell_plane, origin="lower", aspect="auto")
    ax_ell.set_title("Face color", fontsize=11, pad=6)
    ax_ell.set_xticks([0, len(ell_vals) - 1])
    ax_ell.set_xticklabels([fmt(ell_min), fmt(ell_max)], fontsize=9)
    ax_ell.set_yticks([])
    ax_ell.set_xlabel(r"$\ell_L$", fontsize=10)

    ax_b = fig.add_subplot(sg[1, 0])
    b_vals = np.linspace(b_min, b_max, 200)
    b_plane = np.zeros((30, len(b_vals), 4), dtype=float)
    for ix, b in enumerate(b_vals):
        b_plane[:, ix, :] = edge_color(float(b))
    ax_b.imshow(b_plane, origin="lower", aspect="auto")
    ax_b.set_title("Edge color", fontsize=11, pad=6)
    ax_b.set_xticks([0, len(b_vals) - 1])
    ax_b.set_xticklabels([fmt(b_min), fmt(b_max)], fontsize=9)
    ax_b.set_yticks([])
    ax_b.set_xlabel(r"$b$", fontsize=10)

    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)

    print(
        json.dumps(
            {
                "plot": str(out_png),
                "json": str(out_json),
                "device": str(DEVICE),
                "best_nll": best_nll,
                "H_star": H_star,
                "num_total": len(rows),
                "num_frontier": len(frontier),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
