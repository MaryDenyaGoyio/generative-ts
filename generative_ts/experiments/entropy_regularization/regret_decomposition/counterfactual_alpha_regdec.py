#!/usr/bin/env python3
from __future__ import annotations
from generative_ts.paths import PLOTS_ROOT as ARTIFACT_PLOTS_ROOT, SAVES_ROOT as ARTIFACT_SAVES_ROOT

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from generative_ts.analysis.regret_decomposition.decomposition import _posterior_moments
from generative_ts.modeling.models.gp import GP_ts
from generative_ts.modeling.models.gp import GP_add_ts
from generative_ts.pipeline.training.checkpoint import load_model_from_checkpoint
from generative_ts.infrastructure.datasets import load_outcome


from generative_ts.paths import PROJECT_ROOT as ROOT
OUT_ROOT = ARTIFACT_PLOTS_ROOT / "ts" / "counterfactual_alpha_regdec"
OUT_ROOT.mkdir(parents=True, exist_ok=True)
OUT_GP = ARTIFACT_PLOTS_ROOT / "ts" / "reg*†_reg†ᴨ_by_τ_each_alpha"
OUT_GP.mkdir(parents=True, exist_ok=True)
OUT_GP_ADD = ARTIFACT_PLOTS_ROOT / "ts" / "reg*†_reg†ᴨ_by_τ₁_τ₂_each_alpha"
OUT_GP_ADD.mkdir(parents=True, exist_ok=True)

ALPHAS = [round(0.1 * k, 1) for k in range(11)]
N_REPS = 10


def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def _first(name: str, pats):
    for pat in pats:
        m = re.search(pat, name)
        if m is not None:
            try:
                return float(m.group(1))
            except Exception:
                pass
    return None


def _gpu_device() -> torch.device:
    if (not torch.cuda.is_available()) or int(torch.cuda.device_count()) < 1:
        raise RuntimeError("CUDA GPU is required for counterfactual alpha reg-dec.")
    device = torch.device("cuda:0")
    torch.empty(1, device=device)
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    except Exception:
        pass
    return device


def _load_case(run_dir: Path):
    resume = load_model_from_checkpoint(run_dir)
    model = resume["model"]
    cfg = resume["config"]
    ds_path = Path(cfg["dataset_path"])
    y_all = load_outcome(ds_path).astype(np.float32)[..., 0]
    theta_all = np.load(ds_path / "latent_theta.npy").astype(np.float32)[..., 0]
    ds_cfg = json.loads((ds_path / "config.json").read_text(encoding="utf-8"))
    data_cfg = dict(ds_cfg["data"]) if isinstance(ds_cfg, dict) and "data" in ds_cfg else dict(ds_cfg)
    true_model = GP_add_ts(config_dict={"data": data_cfg}) if ("tau1" in data_cfg and "tau2" in data_cfg) else GP_ts(config_dict={"data": data_cfg})
    return model, true_model, y_all, theta_all


def _iter_latest_l0_gp():
    best = {}
    for cfg_path in sorted((ARTIFACT_SAVES_ROOT / "GP").rglob("config.json")):
        run_dir = cfg_path.parent
        if "lmbd0_" not in run_dir.name:
            continue
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if cfg.get("model_type") != "GP":
            continue
        ds_name = Path(str(cfg.get("dataset_path", ""))).name
        if "gp_rq" in ds_name or "gp_add" in ds_name:
            continue
        tau = _first(ds_name, [r"τ([0-9.]+)", r"tau([0-9.]+)"])
        nu2 = _first(ds_name, [r"ν²([0-9.]+)", r"nu²([0-9.]+)", r"ν\^2([0-9.]+)", r"nu\^2([0-9.]+)", r"nu2([0-9.]+)"])
        sigma2 = _first(ds_name, [r"σ²ʏ([0-9.]+)", r"σ\^2Y([0-9.]+)", r"sigma²ʏ([0-9.]+)", r"sigma\^2Y([0-9.]+)", r"sigma2Y([0-9.]+)"])
        if None in {tau, nu2, sigma2}:
            continue
        if (float(sigma2), float(nu2)) not in {(0.1, 10.0), (1.0, 10.0)}:
            continue
        if float(tau) not in (1.0, 2.0, 3.0, 4.0, 5.0):
            continue
        key = (float(sigma2), float(nu2), float(tau))
        if key not in best or run_dir.name > best[key].name:
            best[key] = run_dir
    return best


def _iter_latest_l0_gp_add():
    best = {}
    for cfg_path in sorted((ARTIFACT_SAVES_ROOT / "GP_ADD").rglob("config.json")):
        run_dir = cfg_path.parent
        if "lmbd0_" not in run_dir.name:
            continue
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if cfg.get("model_type") != "GP_ADD":
            continue
        ds_name = Path(str(cfg.get("dataset_path", ""))).name
        tau1 = _first(ds_name, [r"τ₁([0-9.]+)", r"τ1([0-9.]+)", r"tau1([0-9.]+)"])
        tau2 = _first(ds_name, [r"τ₂([0-9.]+)", r"τ2([0-9.]+)", r"tau2([0-9.]+)"])
        nu2 = _first(ds_name, [r"ν²([0-9.]+)", r"nu²([0-9.]+)", r"ν\^2([0-9.]+)", r"nu\^2([0-9.]+)", r"nu2([0-9.]+)"])
        sigma2 = _first(ds_name, [r"σ²ʏ([0-9.]+)", r"σ\^2Y([0-9.]+)", r"sigma²ʏ([0-9.]+)", r"sigma\^2Y([0-9.]+)", r"sigma2Y([0-9.]+)"])
        if None in {tau1, tau2, nu2, sigma2}:
            continue
        if (float(sigma2), float(nu2)) not in {(0.1, 10.0), (1.0, 10.0)}:
            continue
        key = (float(sigma2), float(nu2), float(tau1), float(tau2))
        if key not in best or run_dir.name > best[key].name:
            best[key] = run_dir
    return best


def _counterfactual_ts_paths(
    model,
    y_np: np.ndarray,
    theta_np: np.ndarray,
    alpha: float,
    n_reps: int = 1,
    c: float = 0.0,
    seed: int = 0,
    gpu_device: str = "cuda:0",
):
    rewards_arr = np.asarray(y_np, dtype=np.float32)
    latent_arr = np.asarray(theta_np, dtype=np.float32)
    if rewards_arr.ndim != 2 or latent_arr.ndim != 2:
        raise ValueError(f"expected (N,T) arrays, got {rewards_arr.shape}, {latent_arr.shape}")
    if int(n_reps) < 1:
        raise ValueError("n_reps must be >= 1")

    if int(n_reps) > 1:
        rewards_arr = np.repeat(rewards_arr, int(n_reps), axis=0)
        latent_arr = np.repeat(latent_arr, int(n_reps), axis=0)

    bsz, horizon = rewards_arr.shape
    device = torch.device(gpu_device)
    rewards = torch.as_tensor(rewards_arr, dtype=torch.float32, device=device)
    latent = torch.as_tensor(latent_arr, dtype=torch.float32, device=device)
    c_t = torch.full((bsz,), float(c), dtype=torch.float32, device=device)

    with torch.inference_mode():
        base_k = torch.as_tensor(model._get_static_kernel(horizon)["K"], dtype=torch.float32, device=device)
        sigma2_y = float(model.sigma2_Y)
        sigma = base_k.view(1, horizon, horizon).expand(bsz, horizon, horizon).clone()
        mu = torch.zeros((bsz, horizon), dtype=torch.float32, device=device)
        reg = torch.zeros((bsz, horizon), dtype=torch.float32, device=device)
        choose = torch.zeros((bsz, horizon), dtype=torch.bool, device=device)

        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))

        for t in range(horizon):
            mu_t = mu[:, t]
            var_t = torch.clamp(sigma[:, t, t], min=1e-12)
            sd_t = torch.sqrt(var_t)
            scaled_sd = float(alpha) * sd_t
            if float(alpha) == 0.0:
                draw = mu_t
            else:
                draw = mu_t + scaled_sd * torch.randn((bsz,), generator=gen, device=device, dtype=torch.float32)
            choose_stoch = draw >= c_t
            choose[:, t] = choose_stoch
            best = torch.maximum(latent[:, t], c_t)
            chosen_val = torch.where(choose_stoch, latent[:, t], c_t)
            reg[:, t] = best - chosen_val

            if bool(choose_stoch.any()):
                idx = torch.nonzero(choose_stoch, as_tuple=False).squeeze(1)
                k_vec = sigma[idx, :, t]
                s = torch.clamp(sigma[idx, t, t] + sigma2_y, min=1e-12)
                gain = k_vec / s[:, None]
                resid = rewards[idx, t] - mu[idx, t]
                mu[idx, :] = mu[idx, :] + gain * resid[:, None]
                sigma[idx, :, :] = sigma[idx, :, :] - (k_vec[:, :, None] * k_vec[:, None, :]) / s[:, None, None]

    return {
        "a_pi": np.where(choose.cpu().numpy(), 0, 1).astype(np.int64),
        "reg_star_pi": reg.cpu().numpy(),
    }


def _theta_dag_diag_scaled(
    K_star: torch.Tensor,
    sigma2_star: float,
    K_base: torch.Tensor,
    sigma2_base: float,
    y_obs: np.ndarray,
    mask_idx: np.ndarray,
    theta_star: np.ndarray,
    alpha: float,
):
    with torch.inference_mode():
        mu_star_t, Sigma_star_t = _posterior_moments(K_star, sigma2_star, y_obs, mask_idx)
        mu_base_t, Sigma_base_t = _posterior_moments(K_base, sigma2_base, y_obs, mask_idx)
        std_star_t = torch.sqrt(torch.clamp(torch.diag(Sigma_star_t), min=1e-12))
        std_base_t = torch.sqrt(torch.clamp(torch.diag(Sigma_base_t), min=1e-12))

        theta_star_t = torch.as_tensor(theta_star, dtype=mu_star_t.dtype, device=mu_star_t.device)
        eps = (theta_star_t - mu_star_t) / torch.clamp(std_star_t, min=1e-12)
        theta_dag_t = mu_base_t + float(alpha) * std_base_t * eps
        if not torch.isfinite(theta_dag_t).all():
            raise RuntimeError("diag-scaled mapping produced non-finite theta_dag")

        return (
            theta_dag_t.detach().cpu().numpy(),
            mu_star_t.detach().cpu().numpy(),
            std_star_t.detach().cpu().numpy(),
            mu_base_t.detach().cpu().numpy(),
            (float(alpha) * std_base_t).detach().cpu().numpy(),
        )


def _summarize_run_alpha(run_dir: Path, alpha: float, seed: int) -> dict:
    model, true_model, y_all, theta_all = _load_case(run_dir)
    y = np.asarray(y_all[:100], dtype=np.float32)
    theta = np.asarray(theta_all[:100], dtype=np.float32)
    y_rep = np.repeat(y, N_REPS, axis=0)
    theta_rep = np.repeat(theta, N_REPS, axis=0)
    T = int(y.shape[1])
    device = _gpu_device()

    K_star = torch.as_tensor(np.asarray(true_model._get_static_kernel(T)["K"], dtype=np.float64), dtype=torch.float64, device=device)
    K_base = torch.as_tensor(np.asarray(model._get_static_kernel(T)["K"], dtype=np.float64), dtype=torch.float64, device=device)
    sigma2_star = float(true_model.sigma2_Y)
    sigma2_base = float(model.sigma2_Y)

    ts_out = _counterfactual_ts_paths(
        model,
        y,
        theta,
        alpha=float(alpha),
        n_reps=N_REPS,
        c=0.0,
        seed=int(seed),
        gpu_device=str(device),
    )
    a_pi = np.asarray(ts_out["a_pi"], dtype=np.int64)

    reg_star_dag_all = np.zeros_like(theta_rep, dtype=np.float64)
    reg_dag_pi_all = np.zeros_like(theta_rep, dtype=np.float64)
    for i in range(y_rep.shape[0]):
        M = np.where(a_pi[i] == 0)[0].astype(int)
        y_obs = y_rep[i, M] if M.size else np.zeros((0,), dtype=np.float32)
        theta_dag, *_rest = _theta_dag_diag_scaled(
            K_star=K_star,
            sigma2_star=sigma2_star,
            K_base=K_base,
            sigma2_base=sigma2_base,
            y_obs=y_obs,
            mask_idx=M,
            theta_star=theta_rep[i],
            alpha=float(alpha),
        )
        theta_star_i = theta_rep[i]
        a_star = np.where(theta_star_i >= 0.0, 0, 1).astype(np.int64)
        a_dag = np.where(theta_dag >= 0.0, 0, 1).astype(np.int64)
        r_star = np.where(a_star == 0, theta_star_i, 0.0)
        r_dag = np.where(a_dag == 0, theta_star_i, 0.0)
        r_pi = np.where(a_pi[i] == 0, theta_star_i, 0.0)
        reg_star_dag_all[i] = r_star - r_dag
        reg_dag_pi_all[i] = r_dag - r_pi

    return {
        "run": run_dir.name,
        "alpha": float(alpha),
        "mean_reg_star_dag": float(np.nanmean(np.cumsum(reg_star_dag_all, axis=-1)[:, -1])),
        "mean_reg_dag_pi": float(np.nanmean(np.cumsum(reg_dag_pi_all, axis=-1)[:, -1])),
        "n_instances": int(y.shape[0]),
        "n_reps": int(N_REPS),
        "n_paths": int(y_rep.shape[0]),
    }


def _alpha_level(alpha: float) -> float:
    return float(np.clip(alpha, 0.0, 1.0))


def _tau_color(tau1: float, tau2: float, tau_max: float):
    r = float(tau1) / float(tau_max)
    b = float(tau2) / float(tau_max)
    return (1.0 - b, 1.0 - max(r, b), 1.0 - r)


def _plot_gp(rows: list[dict]) -> list[Path]:
    out_paths: list[Path] = []
    tau_cmap = plt.cm.coolwarm_r
    combos = sorted({(r["sigma2y"], r["nu2"]) for r in rows})
    for sigma2, nu2 in combos:
        group = [r for r in rows if abs(float(r["sigma2y"]) - sigma2) <= 1e-12 and abs(float(r["nu2"]) - nu2) <= 1e-12]
        tau_vals = sorted({r["tau"] for r in group})
        tau_min, tau_max = min(tau_vals), max(tau_vals)
        tau_norm = plt.Normalize(vmin=tau_min, vmax=(tau_max if tau_max > tau_min else tau_min + 1.0))
        fig, ax = plt.subplots(figsize=(8, 8))
        all_vals = []
        baseline_lines = []
        for tau in tau_vals:
            tau_rows = sorted([r for r in group if abs(float(r["tau"]) - tau) <= 1e-12], key=lambda r: float(r["alpha"]))
            base = tau_cmap(tau_norm(tau))
            xs = np.asarray([float(r["mean_reg_star_dag"]) for r in tau_rows], dtype=float)
            ys = np.asarray([float(r["mean_reg_dag_pi"]) for r in tau_rows], dtype=float)
            al = np.asarray([float(r["alpha"]) for r in tau_rows], dtype=float)
            all_vals.extend(xs.tolist()); all_vals.extend(ys.tolist())
            one_idx = np.where(np.isclose(al, 1.0, atol=1e-12))[0]
            if one_idx.size:
                baseline_lines.append((base, float(xs[int(one_idx[0])] + ys[int(one_idx[0])])))
            for i in range(len(tau_rows) - 1):
                ax.annotate("", xy=(xs[i + 1], ys[i + 1]), xytext=(xs[i], ys[i]),
                            arrowprops={"arrowstyle": "->", "color": base, "lw": 1.8, "alpha": 0.95, "shrinkA": 0, "shrinkB": 0},
                            zorder=2)
            for x, y, alpha in zip(xs, ys, al):
                g = 1.0 - _alpha_level(float(alpha))
                ax.scatter([x], [y], s=42, color=[(g, g, g)], edgecolors="k", linewidths=0.35, alpha=0.98)
        ax.axhline(0.0, color="black", linewidth=1.0, alpha=0.35)
        ax.axvline(0.0, color="black", linewidth=1.0, alpha=0.35)
        ax.set_xlabel("reg*†")
        ax.set_ylabel("reg†ᴨ")
        ax.set_title(f"GP: reg*† vs reg†ᴨ by τ and alpha for σ²ʏ={_fmt(sigma2)}, ν²={_fmt(nu2)}")
        ax.grid(True, alpha=0.25)
        if all_vals:
            lo, hi = float(np.nanmin(all_vals)), float(np.nanmax(all_vals))
            if abs(hi - lo) <= 1e-12:
                lo, hi = lo - 1.0, hi + 1.0
            pad = 0.05 * (hi - lo)
            lo, hi = lo - pad, hi + pad
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            x0, x1 = lo, hi
            for color, z0 in baseline_lines:
                y0, y1 = z0 - x0, z0 - x1
                ax.plot([x0, x1], [y0, y1], linestyle="--", linewidth=1.2, alpha=0.35, color=color, zorder=1)
        ax.set_box_aspect(1)
        fig.subplots_adjust(right=0.72)
        pos = ax.get_position()
        cbar_w = 0.010
        gap1 = 0.020
        gap2 = 0.045
        cax_tau = fig.add_axes([pos.x1 + gap1, pos.y0, cbar_w, pos.height])
        cax_alpha = fig.add_axes([pos.x1 + gap1 + cbar_w + gap2, pos.y0, cbar_w, pos.height])
        cb_tau = fig.colorbar(plt.cm.ScalarMappable(norm=tau_norm, cmap=tau_cmap), cax=cax_tau)
        cb_tau.ax.tick_params(labelsize=8)
        cax_tau.text(0.5, -0.045, "τ", transform=cax_tau.transAxes, ha="center", va="top")
        cb_alpha = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(vmin=0.0, vmax=1.0), cmap=plt.cm.Greys), cax=cax_alpha)
        cb_alpha.ax.tick_params(labelsize=8)
        cax_alpha.text(0.5, -0.045, "alpha", transform=cax_alpha.transAxes, ha="center", va="top")
        cb_alpha.set_ticks([0.0, 0.5, 1.0]); cb_alpha.set_ticklabels(["0", "0.5", "1"])
        out_path = OUT_GP / f"GP_reg*†_reg†ᴨ_by_τ_each_alpha_for_σ²ʏ={_fmt(sigma2)}_ν²={_fmt(nu2)}.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        out_paths.append(out_path)
    return out_paths


def _plot_gp_add(rows: list[dict]) -> list[Path]:
    out_paths: list[Path] = []
    combos = sorted({(r["sigma2y"], r["nu2"]) for r in rows})
    for sigma2, nu2 in combos:
        group = [r for r in rows if abs(float(r["sigma2y"]) - sigma2) <= 1e-12 and abs(float(r["nu2"]) - nu2) <= 1e-12]
        tau_pairs = sorted({(r["tau1"], r["tau2"]) for r in group})
        tau_max = max(max(t1 for t1, _ in tau_pairs), max(t2 for _, t2 in tau_pairs), 1.0)
        fig, ax = plt.subplots(figsize=(8, 8))
        fig.subplots_adjust(right=0.78)
        all_vals = []
        baseline_lines = []
        for tau1, tau2 in tau_pairs:
            pair_rows = sorted(
                [r for r in group if abs(float(r["tau1"]) - tau1) <= 1e-12 and abs(float(r["tau2"]) - tau2) <= 1e-12],
                key=lambda r: float(r["alpha"]),
            )
            color = _tau_color(tau1, tau2, tau_max)
            xs = np.asarray([float(r["mean_reg_star_dag"]) for r in pair_rows], dtype=float)
            ys = np.asarray([float(r["mean_reg_dag_pi"]) for r in pair_rows], dtype=float)
            al = np.asarray([float(r["alpha"]) for r in pair_rows], dtype=float)
            all_vals.extend(xs.tolist()); all_vals.extend(ys.tolist())
            one_idx = np.where(np.isclose(al, 1.0, atol=1e-12))[0]
            if one_idx.size:
                baseline_lines.append((color, float(xs[int(one_idx[0])] + ys[int(one_idx[0])])))
            for i in range(len(pair_rows) - 1):
                ax.annotate("", xy=(xs[i + 1], ys[i + 1]), xytext=(xs[i], ys[i]),
                            arrowprops={"arrowstyle": "->", "color": color, "lw": 1.8, "alpha": 0.95, "shrinkA": 0, "shrinkB": 0},
                            zorder=2)
            ax.plot([], [], color=color, linewidth=2.0, label=f"(τ₁, τ₂) = ({_fmt(tau1)}, {_fmt(tau2)})")
            for x, y, alpha in zip(xs, ys, al):
                g = 1.0 - _alpha_level(float(alpha))
                ax.scatter([x], [y], s=42, color=[(g, g, g)], edgecolors="k", linewidths=0.35, alpha=0.98, zorder=3)
        ax.axhline(0.0, color="black", linewidth=1.0, alpha=0.35)
        ax.axvline(0.0, color="black", linewidth=1.0, alpha=0.35)
        ax.set_xlabel("reg*†")
        ax.set_ylabel("reg†ᴨ")
        ax.set_title(f"GP_ADD: reg*† vs reg†ᴨ by τ₁, τ₂ and alpha for σ²ʏ={_fmt(sigma2)}, ν²={_fmt(nu2)}")
        ax.grid(True, alpha=0.25)
        if all_vals:
            lo, hi = float(np.nanmin(all_vals)), float(np.nanmax(all_vals))
            if abs(hi - lo) <= 1e-12:
                lo, hi = lo - 1.0, hi + 1.0
            pad = 0.05 * (hi - lo)
            lo, hi = lo - pad, hi + pad
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            for color, z0 in baseline_lines:
                ax.plot([lo, hi], [z0 - lo, z0 - hi], linestyle="--", linewidth=1.2, alpha=0.35, color=color, zorder=1)
        ax.set_box_aspect(1)
        ax.legend(fontsize=8, loc="upper right")
        pos = ax.get_position()
        plane_size = 0.10
        plane_ax = fig.add_axes([pos.x1 + 0.03, pos.y0 + 0.5 * pos.height - 0.5 * plane_size, plane_size, plane_size])
        grid_n = 40
        gx = np.linspace(0.0, tau_max, grid_n); gy = np.linspace(0.0, tau_max, grid_n)
        img = np.zeros((grid_n, grid_n, 3), dtype=float)
        for i, t1 in enumerate(gy):
            for j, t2 in enumerate(gx):
                img[i, j] = _tau_color(t1, t2, tau_max)
        plane_ax.imshow(img, origin="lower", extent=[0.0, gx[-1], 0.0, gy[-1]], aspect="equal")
        plane_ax.set_xticks([0.0, gx[-1]]); plane_ax.set_yticks([0.0, gy[-1]])
        plane_ax.tick_params(labelsize=7, pad=1)
        plane_ax.set_xlabel("τ₂", fontsize=8, labelpad=1); plane_ax.set_ylabel("τ₁", fontsize=8, labelpad=1)
        cbar_w = 0.012
        cax_alpha = fig.add_axes([pos.x1 + 0.03 + plane_size + 0.03, pos.y0, cbar_w, pos.height])
        cb_alpha = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(vmin=0.0, vmax=1.0), cmap=plt.cm.Greys), cax=cax_alpha)
        cb_alpha.ax.tick_params(labelsize=8)
        cax_alpha.text(0.5, -0.045, "alpha", transform=cax_alpha.transAxes, ha="center", va="top")
        cb_alpha.set_ticks([0.0, 0.5, 1.0]); cb_alpha.set_ticklabels(["0", "0.5", "1"])
        out_path = OUT_GP_ADD / f"GP_ADD_reg*†_reg†ᴨ_by_τ₁_τ₂_each_alpha_for_σ²ʏ={_fmt(sigma2)}_ν²={_fmt(nu2)}.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        out_paths.append(out_path)
    return out_paths


def main() -> None:
    gp_runs = _iter_latest_l0_gp()
    gp_add_runs = _iter_latest_l0_gp_add()
    rows_gp = []
    rows_gp_add = []

    for i, ((sigma2, nu2, tau), run_dir) in enumerate(sorted(gp_runs.items())):
        for j, alpha in enumerate(ALPHAS):
            out = _summarize_run_alpha(run_dir, alpha=float(alpha), seed=20260320 + 1000 * i + j)
            out.update({"model_type": "GP", "tau": float(tau), "nu2": float(nu2), "sigma2y": float(sigma2)})
            rows_gp.append(out)
            print(f"[GP {len(rows_gp)}/{len(gp_runs)*len(ALPHAS)}] {run_dir.name} alpha={alpha:g}")

    offset = len(gp_runs)
    for i, ((sigma2, nu2, tau1, tau2), run_dir) in enumerate(sorted(gp_add_runs.items())):
        for j, alpha in enumerate(ALPHAS):
            out = _summarize_run_alpha(run_dir, alpha=float(alpha), seed=20260320 + 1000 * (offset + i) + j)
            out.update({"model_type": "GP_ADD", "tau1": float(tau1), "tau2": float(tau2), "nu2": float(nu2), "sigma2y": float(sigma2)})
            rows_gp_add.append(out)
            print(f"[GP_ADD {len(rows_gp_add)}/{len(gp_add_runs)*len(ALPHAS)}] {run_dir.name} alpha={alpha:g}")

    summary = {"GP": rows_gp, "GP_ADD": rows_gp_add}
    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    out_paths = []
    out_paths.extend(_plot_gp(rows_gp))
    out_paths.extend(_plot_gp_add(rows_gp_add))
    print("plots:")
    for p in out_paths:
        print(p)


if __name__ == "__main__":
    main()
