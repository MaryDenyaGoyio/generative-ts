#!/usr/bin/env python3
from __future__ import annotations
from generative_ts.paths import PLOTS_ROOT as ARTIFACT_PLOTS_ROOT

import json
from pathlib import Path

import numpy as np
import torch

from generative_ts.methods.entropy_regularization.regret import _eig_decomp, _posterior_moments
from generative_ts.methods.entropy_regularization.plotting import plot_ts
from generative_ts.modeling.models.gp import GP_ts
from generative_ts.modeling.models.gp import GP_add_ts
from generative_ts.pipeline.training.checkpoint import load_model_from_checkpoint
from generative_ts.pipeline.training.utils import load_outcome


from generative_ts.paths import PROJECT_ROOT as ROOT
OUT_DIR = ARTIFACT_PLOTS_ROOT / "ts" / "counterfactual_sigma_scale" / "reg_dec_like"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _gpu_device() -> torch.device:
    if (not torch.cuda.is_available()) or int(torch.cuda.device_count()) < 1:
        raise RuntimeError("CUDA GPU is required for counterfactual reg-dec plot.")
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


def _counterfactual_payload(
    run_dir: Path,
    alpha: float,
    idx: int = 0,
    c: float = 0.0,
    seed: int = 20260313,
):
    model, true_model, y_all, theta_all = _load_case(run_dir)
    y = np.asarray(y_all[idx], dtype=np.float32).reshape(-1)
    theta_star = np.asarray(theta_all[idx], dtype=np.float32).reshape(-1)
    T = int(y.shape[0])
    device = _gpu_device()

    K_star = torch.as_tensor(np.asarray(true_model._get_static_kernel(T)["K"], dtype=np.float64), dtype=torch.float64, device=device)
    K_base = torch.as_tensor(np.asarray(model._get_static_kernel(T)["K"], dtype=np.float64), dtype=torch.float64, device=device)
    sigma2_star = float(true_model.sigma2_Y)
    sigma2_base = float(model.sigma2_Y)

    mu_sample = np.zeros(T, dtype=np.float64)
    std_sample = np.zeros(T, dtype=np.float64)
    theta_sample = np.zeros(T, dtype=np.float64)
    a_pi = np.zeros(T, dtype=np.int64)
    reg_star_pi = np.zeros(T, dtype=np.float64)
    obs = []
    rng = np.random.default_rng(int(seed))

    model.reset_kernel("cf_alpha")
    for t in range(T):
        M = np.asarray(obs, dtype=int)
        y_obs = y[M] if M.size else np.zeros((0,), dtype=np.float32)
        post_t = model.posterior(
            y_obs,
            T=T,
            N=0,
            mask=(M if M.size else []),
            mode="local",
            cache_key="cf_alpha",
            target_t=t,
        )
        mu_t = float(post_t["z_mean_t"])
        sd_t = float(np.sqrt(max(float(post_t["z_var_t"]), 1e-12)))
        sd_a = float(alpha) * sd_t
        draw_t = mu_t if float(alpha) == 0.0 else float(rng.normal(mu_t, sd_a))
        choose_stoch = bool(draw_t >= c)

        mu_sample[t] = mu_t
        std_sample[t] = sd_a
        theta_sample[t] = draw_t
        a_pi[t] = 0 if choose_stoch else 1
        reg_star_pi[t] = float(max(theta_star[t], c) - (theta_star[t] if choose_stoch else c))
        if choose_stoch:
            obs.append(t)

    model.reset_kernel("cf_alpha")
    M = np.where(a_pi == 0)[0].astype(int)
    y_obs = y[M] if M.size else np.zeros((0,), dtype=np.float32)

    mu_star_t, Sigma_star_t = _posterior_moments(K_star, sigma2_star, y_obs, M)
    mu_base_t, Sigma_base_t = _posterior_moments(K_base, sigma2_base, y_obs, M)
    mu_star = mu_star_t.detach().cpu().numpy()
    std_star = np.sqrt(np.clip(torch.diag(Sigma_star_t).detach().cpu().numpy(), 1e-12, None))
    mu_dag = mu_base_t.detach().cpu().numpy()
    Sigma_dag_t = (float(alpha) ** 2) * Sigma_base_t
    std_dag = np.sqrt(np.clip(torch.diag(Sigma_dag_t).detach().cpu().numpy(), 1e-12, None))

    mu_star64 = mu_star_t.to(torch.float64)
    mu_dag64 = mu_base_t.to(torch.float64)
    Sigma_star64 = Sigma_star_t.to(torch.float64)
    Sigma_dag64 = Sigma_dag_t.to(torch.float64)
    eig_star, U_star = _eig_decomp(Sigma_star64)
    Sigma_star_sqrt = (U_star * torch.sqrt(eig_star)) @ U_star.T
    Sigma_star_inv_sqrt = (U_star * (1.0 / torch.sqrt(eig_star))) @ U_star.T
    Sigma_mid = Sigma_star_sqrt @ Sigma_dag64 @ Sigma_star_sqrt
    eig_mid, U_mid = _eig_decomp(Sigma_mid)
    Sigma_mid_sqrt = (U_mid * torch.sqrt(eig_mid)) @ U_mid.T
    A_ot = Sigma_star_inv_sqrt @ Sigma_mid_sqrt @ Sigma_star_inv_sqrt
    theta_star_t = torch.as_tensor(theta_star, dtype=torch.float64, device=device)
    theta_dag = (mu_dag64 + A_ot @ (theta_star_t - mu_star64)).detach().cpu().numpy()
    if not np.isfinite(theta_dag).all():
        raise RuntimeError("counterfactual OT produced non-finite theta_dag")

    a_star = np.where(theta_star >= c, 0, 1).astype(np.int64)
    a_dag = np.where(theta_dag >= c, 0, 1).astype(np.int64)
    r_star = np.where(a_star == 0, theta_star, c)
    r_dag = np.where(a_dag == 0, theta_star, c)
    r_pi = np.where(a_pi == 0, theta_star, c)
    reg_star_dag = r_star - r_dag
    reg_dag_pi = r_dag - r_pi

    run_name = Path(run_dir).name
    if "_lmbd" in run_name:
        prefix, rest = run_name.split("_lmbd", 1)
        ckpt_name = f"{prefix}_alpha{alpha:g}_lmbd{rest}"
    else:
        ckpt_name = f"{run_name}_alpha{alpha:g}"

    return {
        "ckpt": ckpt_name,
        "c": float(c),
        "y_all": y.reshape(1, -1),
        "theta_star_seq": theta_star.reshape(1, -1),
        "theta_dag_seq": theta_dag.reshape(1, -1),
        "theta_sample_seq": theta_sample.reshape(1, -1),
        "mu_star": mu_star.reshape(1, -1),
        "std_star": std_star.reshape(1, -1),
        "mu_dag": mu_dag.reshape(1, -1),
        "std_dag": std_dag.reshape(1, -1),
        "mu_sample": mu_sample.reshape(1, -1),
        "std_sample": std_sample.reshape(1, -1),
        "a_star": a_star,
        "a_dag": a_dag,
        "a_pi": a_pi,
        "reg_star_pi": reg_star_pi,
        "reg_star_dag": reg_star_dag,
        "reg_dag_pi": reg_dag_pi,
    }


def main():
    summary_path = ARTIFACT_PLOTS_ROOT / "ts" / "counterfactual_sigma_scale" / "sigma_scale_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    labels_to_run = {
        "GP (τ=1, ν²=10, σ²ʏ=0.1)",
        "GP (τ=1, ν²=10, σ²ʏ=1)",
        "GP_ADD (τ₁=1, τ₂=5, ν²=10, σ²ʏ=0.1)",
        "GP_ADD (τ₁=1, τ₂=5, ν²=10, σ²ʏ=1)",
    }
    out_paths = []
    for res in summary:
        if res["label"] not in labels_to_run:
            continue
        best = min(res["counterfactual"], key=lambda r: r["mean_final_regret"])
        alpha = float(best["alpha"])
        payload = _counterfactual_payload(Path(res["run_l0"]), alpha=alpha, idx=0, c=0.0)
        out_paths.append(plot_ts(payload, idx=0, out_dir=OUT_DIR))
    for p in out_paths:
        print(p)


if __name__ == "__main__":
    main()
