from __future__ import annotations
from generative_ts.paths import LOGS_ROOT as ARTIFACT_LOGS_ROOT, PLOTS_ROOT as ARTIFACT_PLOTS_ROOT

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from generative_ts.B_pipeline.bandit.thompson_sampling import _thompson_sampling_gp_gpu


from generative_ts.paths import PROJECT_ROOT
LOG_ROOT = ARTIFACT_LOGS_ROOT
PLOT_ROOT = ARTIFACT_PLOTS_ROOT / "ts"
FRONTIER_JSON = LOG_ROOT / "formula_frontier_longshort.json"

T = 300
DEVICE = torch.device("cuda:0")
DTYPE = torch.float64
SIGMA_F = 1.0

ELL_STAR = 50.0
A_STAR = 1.0
C_STAR = 0.6
ELL_SHORT = 0.45

N_SEQ = 1000
N_REPS = 10
FIXED_ARM = 0.0
TRAJ_BUDGET = 512
SEED = 20260403


class StaticCovModel:
    def __init__(self, K: np.ndarray, sigma2_y: float):
        self._K = np.asarray(K, dtype=np.float32)
        self.sigma2_Y = float(sigma2_y)

    def _get_static_kernel(self, T: int):
        return {"K": self._K}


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


def matern32_kernel(t: torch.Tensor, ell: float) -> torch.Tensor:
    r = (t[:, None] - t[None, :]).abs()
    s = math.sqrt(3.0) * r / float(ell)
    return (SIGMA_F ** 2) * (1.0 + s) * torch.exp(-s)


def rbf_kernel(t: torch.Tensor, ell: float) -> torch.Tensor:
    d = t[:, None] - t[None, :]
    return (SIGMA_F ** 2) * torch.exp(-0.5 * d.square() / (float(ell) ** 2))


def sample_true_batch():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    t = time_grid()
    K_long_star = matern32_kernel(t, ELL_STAR)
    K_latent = make_psd(A_STAR * K_long_star)
    L_latent, j_latent = chol_with_jitter(K_latent)

    eps_latent = torch.randn(T, N_SEQ, device=DEVICE, dtype=DTYPE)
    z = (L_latent @ eps_latent).T.contiguous()  # (N,T)
    x = z + math.sqrt(C_STAR) * torch.randn(N_SEQ, T, device=DEVICE, dtype=DTYPE)

    rewards = x.unsqueeze(1).unsqueeze(-1).detach().cpu().numpy().astype(np.float32)
    latent = z.unsqueeze(1).unsqueeze(-1).detach().cpu().numpy().astype(np.float32)
    return {
        "rewards": rewards,
        "latent": latent,
        "jitter_latent": float(j_latent),
    }


def mean_ts_regret(model: StaticCovModel, rewards_np: np.ndarray, latent_np: np.ndarray) -> dict:
    inst_batch = max(1, TRAJ_BUDGET // N_REPS)
    totals = []
    for start in range(0, rewards_np.shape[0], inst_batch):
        end = min(start + inst_batch, rewards_np.shape[0])
        rewards_b = rewards_np[start:end]
        latent_b = latent_np[start:end]
        rewards_rep = np.repeat(rewards_b, N_REPS, axis=0)
        latent_rep = np.repeat(latent_b, N_REPS, axis=0)
        out = _thompson_sampling_gp_gpu(
            model,
            rewards_rep,
            latent_rep,
            n_samples=1,
            fixed_arm_value=FIXED_ARM,
            gpu_device=str(DEVICE),
        )
        totals.append(out["reg_star_pi"].sum(axis=1))
    totals = np.concatenate(totals, axis=0)
    return {
        "mean_regret": float(np.mean(totals)),
        "std_regret": float(np.std(totals)),
        "num_paths": int(totals.shape[0]),
    }


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    frontier = json.loads(FRONTIER_JSON.read_text(encoding="utf-8"))
    rows = frontier["rows"]
    data = sample_true_batch()
    rewards_np = data["rewards"]
    latent_np = data["latent"]

    t = time_grid()
    K_short = rbf_kernel(t, ELL_SHORT)

    out_rows = []
    for i, row in enumerate(rows, start=1):
        ell_long = float(row["ell_long"])
        a = float(row["a"])
        b = float(row["b"])
        sigma2 = float(row["sigma2"])
        K_model = make_psd(a * matern32_kernel(t, ell_long) + b * K_short)
        model = StaticCovModel(K_model.detach().cpu().numpy(), sigma2)
        reg = mean_ts_regret(model, rewards_np, latent_np)
        out_rows.append(
            {
                **row,
                **reg,
            }
        )
        print(f"[{i}/{len(rows)}] ell={ell_long:g} b={b:.2f} sigma2={sigma2:.2f} regret={reg['mean_regret']:.4f}", flush=True)

    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    PLOT_ROOT.mkdir(parents=True, exist_ok=True)
    out_json = LOG_ROOT / "formula_frontier_longshort_ts.json"
    out_png = PLOT_ROOT / "Formula_frontier_longshort_REC_vs_KL_regret.png"
    out_json.write_text(json.dumps(out_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    best_nll = min(r["NLL"] for r in out_rows)
    near = [r for r in out_rows if r["NLL"] <= best_nll + 1.0]

    regrets = np.array([r["mean_regret"] for r in out_rows], dtype=float)
    center = min(near, key=lambda r: r["NLL"])["mean_regret"]
    cmap = plt.cm.coolwarm_r
    norm = plt.Normalize(vmin=center - 5.0, vmax=center + 5.0)

    fig, ax = plt.subplots(figsize=(8.2, 8.0))
    sc = ax.scatter(
        [r["KL"] for r in out_rows],
        [r["REC"] for r in out_rows],
        c=regrets,
        cmap=cmap,
        norm=norm,
        s=58,
        edgecolors="black",
        linewidths=0.7,
    )
    for r in near:
        ax.text(r["KL"] + 2.0, r["REC"] + 1.6, f"({r['ell_long']:.0f},{r['b']:.2f})", fontsize=7)
    H = frontier["rows"][0]["H_star"]
    lim = 2.0 * H
    xline = np.linspace(0.0, min(lim, H), 200)
    ax.plot(xline, H - xline, color="black", lw=1.6)
    ax.text(2.0, H - 4.0, f"H={H:.2f}", fontsize=11, color="black")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("KL")
    ax.set_ylabel("REC")
    ax.set_title("Formula Frontier with TS Regret")
    ax.grid(True, alpha=0.3)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("TS regret")
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)

    print(
        json.dumps(
            {
                "json": str(out_json),
                "plot": str(out_png),
                "num_models": len(out_rows),
                "N_seq": N_SEQ,
                "N_reps": N_REPS,
                "num_paths_per_model": N_SEQ * N_REPS,
                "device": str(DEVICE),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
