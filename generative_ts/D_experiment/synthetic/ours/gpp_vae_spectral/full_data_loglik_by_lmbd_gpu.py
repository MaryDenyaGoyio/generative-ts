from __future__ import annotations
from generative_ts.paths import LOGS_ROOT as ARTIFACT_LOGS_ROOT, PLOTS_ROOT as ARTIFACT_PLOTS_ROOT, SAVES_ROOT as ARTIFACT_SAVES_ROOT

import csv
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from generative_ts.paths import PROJECT_ROOT as REPO

SAVES = ARTIFACT_SAVES_ROOT
OUT_DIR = ARTIFACT_PLOTS_ROOT / "hyp" / "full_data_loglik_by_lmbd"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = ARTIFACT_LOGS_ROOT / "full_data_loglik_by_lmbd_models.json"
OUT_CSV = ARTIFACT_LOGS_ROOT / "full_data_loglik_by_lmbd_models.csv"

PAT_GP = re.compile(
    r"(?P<ts>\d{6}_\d{6})_GP_lmbd(?P<lmbd>[0-9.]+)_data_gp_T300_τ(?P<tau>[0-9.]+)_ν²(?P<nu2>[0-9.]+)_σ²ʏ(?P<sigma2>[0-9.]+)$"
)
PAT_ADD = re.compile(
    r"(?P<ts>\d{6}_\d{6})_GP_ADD_lmbd(?P<lmbd>[0-9.]+)_data_gp_add_T300_τ₁(?P<tau1>[0-9.]+)_τ₂(?P<tau2>[0-9.]+)_ν²(?P<nu2>[0-9.]+)_σ²ʏ(?P<sigma2>[0-9.]+)$"
)


def fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def tau_pair_color(tau1: float, tau2: float, tau_max: float):
    r = float(tau1) / float(tau_max)
    b = float(tau2) / float(tau_max)
    return (1.0 - b, 1.0 - max(r, b), 1.0 - r)


def resolve_ds(cfg_path_str: str) -> Path:
    p = Path(cfg_path_str)
    return p if p.is_absolute() else (REPO / p)


def rbf_kernel_torch(idx: torch.Tensor, tau: float, sigma_f: float = 1.0) -> torch.Tensor:
    diff = idx[:, None] - idx[None, :]
    return (sigma_f ** 2) * torch.exp(-0.5 * diff.square() / (tau ** 2))


def gp_add_kernel_torch(idx: torch.Tensor, tau1: float, tau2: float, sigma_f: float = 1.0) -> torch.Tensor:
    diff = idx[:, None] - idx[None, :]
    k1 = (sigma_f ** 2) * torch.exp(-0.5 * diff.square() / (tau1 ** 2))
    k2 = (sigma_f ** 2) * torch.exp(-0.5 * diff.square() / (tau2 ** 2))
    return k1 + k2


def batch_loglik_torch(Y: np.ndarray, K: torch.Tensor, v: float, sigma2_y: float) -> torch.Tensor:
    device = K.device
    dtype = K.dtype
    y = torch.as_tensor(Y, dtype=dtype, device=device)
    n = K.shape[0]
    C = K + (v ** 2) * torch.ones((n, n), dtype=dtype, device=device) + sigma2_y * torch.eye(n, dtype=dtype, device=device)
    eye = torch.eye(n, dtype=dtype, device=device)
    L = None
    base = 1e-8
    for i in range(8):
        try:
            L = torch.linalg.cholesky(C + (base * (10 ** i)) * eye)
            break
        except RuntimeError:
            pass
    if L is None:
        raise RuntimeError("Cholesky failed in batch_loglik_torch")
    z = torch.linalg.solve_triangular(L, y.T, upper=False)
    quad = (z * z).sum(dim=0)
    logdet = 2.0 * torch.log(torch.diag(L)).sum()
    const = n * torch.log(torch.tensor(2.0 * np.pi, dtype=dtype, device=device))
    return -0.5 * (quad + logdet + const)


def gather_latest_runs() -> tuple[dict, dict]:
    latest_gp = {}
    for d in (SAVES / "GP").iterdir():
        if not d.is_dir():
            continue
        m = PAT_GP.match(d.name)
        if not m:
            continue
        gd = {k: float(v) if k != "ts" else v for k, v in m.groupdict().items()}
        if abs(gd["nu2"] - 10.0) > 1e-12 or gd["sigma2"] not in (0.1, 1.0) or gd["tau"] not in (1.0, 2.0, 3.0, 4.0, 5.0):
            continue
        key = (gd["tau"], gd["nu2"], gd["sigma2"], gd["lmbd"])
        if key not in latest_gp or gd["ts"] > latest_gp[key][0]:
            latest_gp[key] = (gd["ts"], d)

    latest_add = {}
    for d in (SAVES / "GP_ADD").iterdir():
        if not d.is_dir():
            continue
        m = PAT_ADD.match(d.name)
        if not m:
            continue
        gd = {k: float(v) if k != "ts" else v for k, v in m.groupdict().items()}
        if abs(gd["nu2"] - 10.0) > 1e-12 or gd["sigma2"] not in (0.1, 1.0) or gd["tau1"] != 1.0 or gd["tau2"] not in (2.0, 3.0, 4.0, 5.0):
            continue
        key = (gd["tau1"], gd["tau2"], gd["nu2"], gd["sigma2"], gd["lmbd"])
        if key not in latest_add or gd["ts"] > latest_add[key][0]:
            latest_add[key] = (gd["ts"], d)
    return latest_gp, latest_add


def main() -> None:
    device = torch.device("cuda:0")
    dtype = torch.float64
    latest_gp, latest_add = gather_latest_runs()
    rows: list[dict] = []

    for (tau, nu2, sigma2, lmbd), (_, run_dir) in sorted(latest_gp.items()):
        cfg = json.loads((run_dir / "config.json").read_text())
        ds = resolve_ds(cfg["dataset_path"])
        data_cfg = json.loads((ds / "config.json").read_text())["data"]
        final = json.loads((run_dir / "gp_hyper_final.json").read_text())
        tau_hat = float(final["tau"])
        nu2_hat = float(final["nu2"])
        sigma2_hat = float(final["sigma2_Y"])
        Y = np.load(ds / "outcome_Y.npy")
        idx = torch.arange(Y.shape[1], dtype=dtype, device=device)
        K = rbf_kernel_torch(idx, tau=tau_hat, sigma_f=float(data_cfg.get("sigma_f", 1.0)))
        ll = batch_loglik_torch(Y, K, v=float(np.sqrt(max(nu2_hat, 0.0))), sigma2_y=sigma2_hat).detach().cpu().numpy()
        rows.append(
            {
                "model_type": "GP",
                "run_name": run_dir.name,
                "tau": tau,
                "nu2": nu2,
                "sigma2_y": sigma2,
                "lmbd": lmbd,
                "learned_tau": tau_hat,
                "learned_nu2": nu2_hat,
                "learned_sigma2_y": sigma2_hat,
                "mean_loglik": float(ll.mean()),
                "median_loglik": float(np.median(ll)),
                "std_loglik": float(ll.std()),
                "n": int(ll.size),
            }
        )

    for (tau1, tau2, nu2, sigma2, lmbd), (_, run_dir) in sorted(latest_add.items()):
        cfg = json.loads((run_dir / "config.json").read_text())
        ds = resolve_ds(cfg["dataset_path"])
        data_cfg = json.loads((ds / "config.json").read_text())["data"]
        final = json.loads((run_dir / "gp_hyper_final.json").read_text())
        tau1_hat = float(final["tau1"])
        tau2_hat = float(final["tau2"])
        nu2_hat = float(final["nu2"])
        sigma2_hat = float(final["sigma2_Y"])
        Y = np.load(ds / "outcome_Y.npy")
        idx = torch.arange(Y.shape[1], dtype=dtype, device=device)
        K = gp_add_kernel_torch(idx, tau1=tau1_hat, tau2=tau2_hat, sigma_f=float(data_cfg.get("sigma_f", 1.0)))
        ll = batch_loglik_torch(Y, K, v=float(np.sqrt(max(nu2_hat, 0.0))), sigma2_y=sigma2_hat).detach().cpu().numpy()
        rows.append(
            {
                "model_type": "GP_ADD",
                "run_name": run_dir.name,
                "tau1": tau1,
                "tau2": tau2,
                "nu2": nu2,
                "sigma2_y": sigma2,
                "lmbd": lmbd,
                "learned_tau1": tau1_hat,
                "learned_tau2": tau2_hat,
                "learned_nu2": nu2_hat,
                "learned_sigma2_y": sigma2_hat,
                "mean_loglik": float(ll.mean()),
                "median_loglik": float(np.median(ll)),
                "std_loglik": float(ll.std()),
                "n": int(ll.size),
            }
        )

    OUT_JSON.write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    keys = sorted({k for r in rows for k in r.keys()})
    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    for sigma2 in (0.1, 1.0):
        group = [r for r in rows if r["model_type"] == "GP" and abs(float(r["sigma2_y"]) - sigma2) < 1e-12]
        fig, ax = plt.subplots(figsize=(7.5, 5.2))
        tau_vals = sorted({float(r["tau"]) for r in group})
        tau_norm = plt.Normalize(vmin=min(tau_vals), vmax=max(tau_vals) if max(tau_vals) > min(tau_vals) else min(tau_vals) + 1.0)
        tau_cmap = plt.cm.coolwarm_r
        for tau in tau_vals:
            sub = sorted([r for r in group if abs(float(r["tau"]) - tau) < 1e-12], key=lambda r: float(r["lmbd"]))
            x = np.array([float(r["lmbd"]) for r in sub], dtype=float)
            y = np.array([float(r["mean_loglik"]) for r in sub], dtype=float)
            color = tau_cmap(tau_norm(tau))
            ax.plot(x, y, marker="o", linewidth=2, color=color)
        ax.set_xlabel("lmbd")
        ax.set_ylabel("mean full-data log-likelihood")
        ax.set_title(f"GP: full-data log-likelihood vs lmbd for σ²ʏ={fmt(sigma2)}, ν²=10")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="upper left", frameon=True)
        fig.subplots_adjust(right=0.84)
        pos = ax.get_position()
        cax_tau = fig.add_axes([pos.x1 + 0.03, pos.y0, 0.018, pos.height])
        cb_tau = fig.colorbar(plt.cm.ScalarMappable(norm=tau_norm, cmap=tau_cmap), cax=cax_tau)
        cb_tau.ax.tick_params(labelsize=8)
        cax_tau.text(0.5, -0.045, "τ", transform=cax_tau.transAxes, ha="center", va="top")
        out = OUT_DIR / f"GP_full_data_loglik_by_lmbd_for_σ²ʏ={fmt(sigma2)}_ν²=10.png"
        fig.savefig(out, dpi=160, bbox_inches="tight")
        plt.close(fig)
        print(out)

    for sigma2 in (0.1, 1.0):
        group = [r for r in rows if r["model_type"] == "GP_ADD" and abs(float(r["sigma2_y"]) - sigma2) < 1e-12]
        fig, ax = plt.subplots(figsize=(7.5, 5.2))
        tau_pairs = sorted({(float(r["tau1"]), float(r["tau2"])) for r in group})
        tau_max = max(max(t1 for t1, _ in tau_pairs), max(t2 for _, t2 in tau_pairs), 1.0)
        for tau1, tau2 in tau_pairs:
            sub = sorted(
                [r for r in group if abs(float(r["tau1"]) - tau1) < 1e-12 and abs(float(r["tau2"]) - tau2) < 1e-12],
                key=lambda r: float(r["lmbd"]),
            )
            x = np.array([float(r["lmbd"]) for r in sub], dtype=float)
            y = np.array([float(r["mean_loglik"]) for r in sub], dtype=float)
            ax.plot(x, y, marker="o", linewidth=2, color=tau_pair_color(tau1, tau2, tau_max))
        ax.set_xlabel("lmbd")
        ax.set_ylabel("mean full-data log-likelihood")
        ax.set_title(f"GP_ADD: full-data log-likelihood vs lmbd for σ²ʏ={fmt(sigma2)}, ν²=10")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="upper left", frameon=True)
        fig.subplots_adjust(right=0.84)
        pos = ax.get_position()
        plane_size = 0.12
        plane_ax = fig.add_axes([pos.x1 + 0.03, pos.y0 + 0.5 * pos.height - 0.5 * plane_size, plane_size, plane_size])
        grid_n = 40
        gx = np.linspace(0.0, tau_max, grid_n)
        gy = np.linspace(0.0, tau_max, grid_n)
        img = np.zeros((grid_n, grid_n, 3), dtype=float)
        for i, t1 in enumerate(gy):
            for j, t2 in enumerate(gx):
                img[i, j] = tau_pair_color(t1, t2, tau_max)
        plane_ax.imshow(img, origin="lower", extent=[0.0, gx[-1], 0.0, gy[-1]], aspect="equal")
        plane_ax.set_xticks([0.0, gx[-1]])
        plane_ax.set_yticks([0.0, gy[-1]])
        plane_ax.tick_params(labelsize=7, pad=1)
        plane_ax.set_xlabel("τ₂", fontsize=8, labelpad=1)
        plane_ax.set_ylabel("τ₁", fontsize=8, labelpad=1)
        out = OUT_DIR / f"GP_ADD_full_data_loglik_by_lmbd_for_σ²ʏ={fmt(sigma2)}_ν²=10.png"
        fig.savefig(out, dpi=160, bbox_inches="tight")
        plt.close(fig)
        print(out)

    print(OUT_JSON)
    print(OUT_CSV)
    print(f"rows={len(rows)}")


if __name__ == "__main__":
    main()
