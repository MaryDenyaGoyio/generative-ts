from __future__ import annotations
from generative_ts.paths import LOGS_ROOT as ARTIFACT_LOGS_ROOT, PLOTS_ROOT as ARTIFACT_PLOTS_ROOT

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


from generative_ts.paths import PROJECT_ROOT
PLOT_ROOT = ARTIFACT_PLOTS_ROOT / "post"
LOG_ROOT = ARTIFACT_LOGS_ROOT

T = 300
DEVICE = torch.device("cuda:0")
DTYPE = torch.float64

ELL_STAR = 50.0
A_STAR = 1.0
C_STAR = 0.6
ELL_SHORT = 0.45

# Representative near-optimal frontier points with very different REC/KL splits.
POINTS = [
    {"ell_long": 50.0, "b": 0.00},
    {"ell_long": 50.0, "b": 0.15},
    {"ell_long": 50.0, "b": 0.30},
    {"ell_long": 50.0, "b": 0.45},
]

SEED = 20260403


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


def matern32_kernel(t: torch.Tensor, ell: float) -> torch.Tensor:
    r = (t[:, None] - t[None, :]).abs()
    s = math.sqrt(3.0) * r / float(ell)
    return (1.0 + s) * torch.exp(-s)


def rbf_kernel(t: torch.Tensor, ell: float) -> torch.Tensor:
    d = t[:, None] - t[None, :]
    return torch.exp(-0.5 * d.square() / (float(ell) ** 2))


def sample_true_process(t: torch.Tensor):
    torch.manual_seed(SEED)
    K_long_star = matern32_kernel(t, ELL_STAR)
    Kz = make_psd(A_STAR * K_long_star)
    eye = torch.eye(T, device=DEVICE, dtype=DTYPE)
    Lz, jz = chol_with_jitter(Kz)
    z_true = Lz @ torch.randn(T, device=DEVICE, dtype=DTYPE)
    x = z_true + math.sqrt(C_STAR) * torch.randn(T, device=DEVICE, dtype=DTYPE)
    return {
        "z_true": z_true,
        "x": x,
        "jitters": {"z_true": float(jz)},
    }


def model_terms(t: torch.Tensor, ell_long: float, b: float):
    K_long_star = matern32_kernel(t, ELL_STAR)
    lam1_star = float(torch.linalg.eigvalsh(make_psd(K_long_star))[-1].detach().cpu())
    K_long = matern32_kernel(t, ell_long)
    lam1_long = float(torch.linalg.eigvalsh(make_psd(K_long))[-1].detach().cpu())
    a = A_STAR * lam1_star / lam1_long
    sigma2 = C_STAR - b
    K = make_psd(a * K_long + b * rbf_kernel(t, ELL_SHORT))
    return a, sigma2, K


def posterior_and_terms(K: torch.Tensor, sigma2: float, x: torch.Tensor, Sigma_star: torch.Tensor):
    eye = torch.eye(T, device=DEVICE, dtype=DTYPE)
    C = make_psd(K + sigma2 * eye)
    Lc, jc = chol_with_jitter(C)
    C_inv = torch.cholesky_inverse(Lc)
    alpha = C_inv @ x
    mu = K @ alpha
    S = make_psd(K - K @ C_inv @ K)
    Ls, js = chol_with_jitter(S)
    rec = 0.5 * (
        T * math.log(2.0 * math.pi * sigma2)
        + (torch.sum((x - mu) ** 2) + torch.trace(S)) / sigma2
    )
    Lk, jk = chol_with_jitter(K)
    K_inv = torch.cholesky_inverse(Lk)
    kl = 0.5 * (
        torch.trace(K_inv @ S)
        + mu @ (K_inv @ mu)
        - T
        + logdet_from_chol(Lk)
        - logdet_from_chol(Ls)
    )
    nll = 0.5 * (
        torch.trace(C_inv @ Sigma_star)
        + logdet_from_chol(Lc)
        + T * math.log(2.0 * math.pi)
    )
    return {
        "mu": mu,
        "std": torch.sqrt(torch.clamp(torch.diagonal(S), min=0.0)),
        "REC": float(rec.detach().cpu()),
        "KL": float(kl.detach().cpu()),
        "NLL": float(nll.detach().cpu()),
        "jitters": {"C": float(jc), "S": float(js), "K": float(jk)},
    }


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    t = time_grid()
    eye = torch.eye(T, device=DEVICE, dtype=DTYPE)
    K_long_star = matern32_kernel(t, ELL_STAR)
    Sigma_star = make_psd(A_STAR * K_long_star + C_STAR * eye)

    true = sample_true_process(t)
    z_true = true["z_true"]
    x = true["x"]

    results = []
    for p in POINTS:
        ell_long = float(p["ell_long"])
        b = float(p["b"])
        a, sigma2, K = model_terms(t, ell_long, b)
        out = posterior_and_terms(K, sigma2, x, Sigma_star)
        results.append(
            {
                "ell_long": ell_long,
                "a": a,
                "b": b,
                "sigma2": sigma2,
                "REC": out["REC"],
                "KL": out["KL"],
                "NLL": out["NLL"],
                "jitters": out["jitters"],
                "mu": out["mu"].detach().cpu().numpy(),
                "std": out["std"].detach().cpu().numpy(),
            }
        )

    PLOT_ROOT.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    out_png = PLOT_ROOT / "Formula_frontier_longshort_posterior_examples.png"
    out_json = LOG_ROOT / "formula_frontier_longshort_posterior_examples.json"
    out_json.write_text(
        json.dumps(
            {
                "setting": {
                    "ell_star": ELL_STAR,
                    "A_star": A_STAR,
                    "C_star": C_STAR,
                    "ell_short": ELL_SHORT,
                    "seed": SEED,
                },
                "points": [
                    {
                        "ell_long": r["ell_long"],
                        "a": r["a"],
                        "b": r["b"],
                        "sigma2": r["sigma2"],
                        "REC": r["REC"],
                        "KL": r["KL"],
                        "NLL": r["NLL"],
                        "jitters": r["jitters"],
                    }
                    for r in results
                ],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    tt = np.arange(T)
    z_true_np = z_true.detach().cpu().numpy()
    x_np = x.detach().cpu().numpy()

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), sharex=True, sharey=True)
    axes = axes.ravel()

    y_min = min(z_true_np.min(), x_np.min(), min(np.min(r["mu"] - 2.0 * r["std"]) for r in results))
    y_max = max(z_true_np.max(), x_np.max(), max(np.max(r["mu"] + 2.0 * r["std"]) for r in results))
    pad = 0.08 * (y_max - y_min)

    for ax, r in zip(axes, results):
        mu = r["mu"]
        std = r["std"]
        ax.fill_between(tt, mu - 2.0 * std, mu + 2.0 * std, color="#8db7c8", alpha=0.35)
        ax.plot(tt, z_true_np, color="black", lw=1.0, alpha=0.9, label="true latent")
        ax.plot(tt, x_np, color="#d8a64b", lw=0.8, alpha=0.55, label="observed x")
        ax.plot(tt, mu, color="#0b7285", lw=1.4, label="posterior mean")
        ax.set_title(
            rf"$\ell_L={r['ell_long']:.0f},\ b={r['b']:.2f},\ \sigma^2={r['sigma2']:.2f}$"
            + "\n"
            + rf"REC={r['REC']:.2f}, KL={r['KL']:.2f}, NLL={r['NLL']:.2f}",
            fontsize=10,
        )
        ax.grid(True, alpha=0.25)
        ax.set_ylim(y_min - pad, y_max + pad)

    axes[0].legend(loc="upper right", framealpha=0.95, fontsize=9)
    fig.suptitle("Posterior Examples on the Same Observation", fontsize=15)
    fig.supxlabel("t")
    fig.supylabel("value")
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)

    print(
        json.dumps(
            {
                "plot": str(out_png),
                "json": str(out_json),
                "device": str(DEVICE),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
