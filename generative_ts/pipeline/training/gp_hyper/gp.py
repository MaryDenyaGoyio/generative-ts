import json
import math
import os

import numpy as np
import torch
from tqdm import tqdm

from generative_ts.infrastructure.datasets import (
    load_dataset_config,
    load_outcome,
    resolve_dataset_dir,
)
from ..logging import gp_log_pd, gp_update_history
from ..diagnostics import NO_TRAINING_DIAGNOSTICS, TrainingDiagnostics
from ..utils import DEVICE


def _gp_config(train_config):
    def _cfg(key, default, cast=None):
        val = train_config.get(key, default)
        return cast(val) if cast else val
    cfg = {
        "lr": _cfg("gp_lr", 1e-2, float),
        "n_epochs": _cfg("gp_epochs", train_config.get("n_epochs", 100), int),
        "batch_size": _cfg("gp_batch_size", 0, int),
        "gp_objective": str(_cfg("gp_objective", "elbo")).lower(),
        "gp_ent_lambda": _cfg("gp_ent_lambda", 0.0, float),
        "gp_use_cholesky": _cfg("gp_use_cholesky", False, bool),
        "gp_debug_pd": _cfg("gp_debug_pd", False, bool),
        "gp_debug_every": _cfg("gp_debug_every", 50, int),
        "gp_log_every": max(1, _cfg("gp_log_every", 10, int)),
        "gp_gpu_fast": _cfg("gp_gpu_fast", True, bool),
        "gp_compile": _cfg("gp_compile", False, bool),
        "gp_fused_adam": _cfg("gp_fused_adam", True, bool),
        "gp_tf32": _cfg("gp_tf32", False, bool),
    }
    if cfg["gp_objective"] not in {"loglik", "elbo"}:
        raise ValueError(f"Unknown gp_objective: {cfg['gp_objective']}")
    return cfg


def _gp_kernel_terms(t, sigma_f, init, ones, eye, cfg, epoch, pd_log_path):
    tau = torch.exp(init.log_tau) if init.train_tau else torch.tensor(init.init_tau, device=DEVICE)
    v = torch.exp(init.log_v) if init.train_v else torch.tensor(init.init_v, device=DEVICE)
    sigma2_y = torch.exp(init.log_sigma2_y) if init.train_sigma2_y else torch.tensor(init.init_sigma2_y, device=DEVICE)
    diff = t[:, None] - t[None, :]
    K = (sigma_f ** 2) * torch.exp(-0.5 * (diff ** 2) / (tau ** 2))
    Sigma0 = K + (v ** 2) * ones
    C = Sigma0 + sigma2_y * eye
    if cfg.gp_debug_pd and (epoch % max(1, cfg.gp_debug_every) == 0):
        extra = {
            "tau": float(tau.detach().cpu().item()),
            "v": float(v.detach().cpu().item()),
            "sigma2_y": float(sigma2_y.detach().cpu().item()),
        }
        gp_log_pd(pd_log_path, epoch, "K", K, extra, cfg.gp_debug_pd)
        gp_log_pd(pd_log_path, epoch, "Sigma0", Sigma0, extra, cfg.gp_debug_pd)
        gp_log_pd(pd_log_path, epoch, "C", C, extra, cfg.gp_debug_pd)
    return tau, v, sigma2_y, K, Sigma0, C


def _gp_load_data(dataset_path, train_config):
    data_dir = resolve_dataset_dir(
        dataset_path,
        family_hints=("gp", "gp_add", "gp_rq", "gp_matern"),
    )
    dataset_config = load_dataset_config(data_dir)
    if dataset_config is None or "data" not in dataset_config:
        raise KeyError(f"dataset config at {data_dir} must contain a 'data' section")
    data_cfg = dataset_config["data"]

    Y = load_outcome(data_dir)
    Y = torch.from_numpy(Y).float().to(DEVICE)
    Y = Y[..., 0]
    N, T = Y.shape

    sigma_f = float(data_cfg.get("sigma_f", 1.0))
    mean_cfg = train_config.get("gp_mean", 0.0)
    mean = torch.zeros(T, device=DEVICE) + float(mean_cfg)
    return data_dir, data_cfg, Y, N, T, sigma_f, mean


def _gp_init_params(train_config, data_cfg):
    v_floor = float(train_config.get("gp_v_floor", 1e-6))
    init_tau = float(train_config.get("gp_init_tau", data_cfg.get("tau", 1.0)))
    init_v = float(train_config.get("gp_init_v", data_cfg.get("v", 1.0)))
    sigma2_y = data_cfg.get("sigma2_Y")
    if sigma2_y is None:
        sigma2_y = float(data_cfg.get("std_Y", 1.0)) ** 2
    init_sigma2_y = float(train_config.get("gp_init_sigma2_y", train_config.get("gp_init_sigma_y", sigma2_y)))

    train_params = train_config.get("gp_train_params") or []
    if train_params:
        train_tau = "tau" in train_params
        train_v = "v" in train_params
        train_sigma2_y = ("sigma2_y" in train_params) or ("sigma_y" in train_params)
    else:
        train_tau = bool(train_config.get("gp_train_tau", True))
        train_v = bool(train_config.get("gp_train_v", True))
        train_sigma2_y = bool(train_config.get("gp_train_sigma2_y", train_config.get("gp_train_sigma_y", True)))

    log_tau = torch.tensor(np.log(max(init_tau, v_floor)), device=DEVICE, requires_grad=train_tau)
    log_v = torch.tensor(np.log(max(init_v, v_floor)), device=DEVICE, requires_grad=train_v)
    log_sigma2_y = torch.tensor(np.log(max(init_sigma2_y, v_floor)), device=DEVICE, requires_grad=train_sigma2_y)

    params = [p for p in [log_tau, log_v, log_sigma2_y] if p.requires_grad]
    if not params:
        raise ValueError("No GP hyperparameters selected for training.")

    return {
        "v_floor": v_floor,
        "init_tau": init_tau,
        "init_v": init_v,
        "init_sigma2_y": init_sigma2_y,
        "train_tau": train_tau,
        "train_v": train_v,
        "train_sigma2_y": train_sigma2_y,
        "log_tau": log_tau,
        "log_v": log_v,
        "log_sigma2_y": log_sigma2_y,
        "params": params,
    }


def _gp_solve_system(C, diff_y, eye, use_cholesky, pd_log_path, epoch, debug_enabled):
    if use_cholesky:
        L = torch.linalg.cholesky(C + 1e-8 * eye)
        logdet = 2.0 * torch.sum(torch.log(torch.diag(L)))
        z = torch.linalg.solve_triangular(L, diff_y.T, upper=False)
        alpha = torch.linalg.solve_triangular(L.T, z, upper=True)
        C_inv = torch.cholesky_inverse(L)
    else:
        mat_j = None
        logdet = None
        alpha = None
        for i in range(6):
            adj = 1e-6 * (10 ** i)
            mat_j = C + adj * eye
            sign, logdet = torch.linalg.slogdet(mat_j)
            if torch.all(sign > 0):
                alpha = torch.linalg.solve(mat_j, diff_y.T)
                break
        if alpha is None:
            gp_log_pd(pd_log_path, epoch, "solve_failed", C, {"note": "slogdet sign <= 0 after jitter"}, debug_enabled)
            raise RuntimeError("solve/logdet failed (non-PD)")
        C_inv = torch.linalg.solve(mat_j, eye)
    return alpha, logdet, C_inv


def _gp_elbo_terms(C_inv, Sigma0, sigma2_y, mean, Yb, alpha, logdet, T):
    tr_Cinv = torch.trace(C_inv)
    mu = mean[:, None] + Sigma0 @ alpha
    diff_mu = (Yb.T - mu)
    sq = torch.sum(diff_mu ** 2, dim=0)
    tr_Sigma = sigma2_y * (T - sigma2_y * tr_Cinv)
    const_ll = T * (torch.log(torch.tensor(2 * np.pi, device=DEVICE)) + torch.log(sigma2_y))
    eq_loglik = -0.5 * (const_ll + (sq + tr_Sigma) / sigma2_y)
    quad_post = torch.sum((mu - mean[:, None]) * alpha, dim=0)
    kl = 0.5 * (sigma2_y * tr_Cinv + quad_post - T - T * torch.log(sigma2_y) + logdet)
    elbo = eq_loglik - kl
    return elbo, eq_loglik, kl


def _gp_entropy(K, v, ones, eye, ent_lambda, pd_log_path, epoch, debug_enabled):
    if ent_lambda == 0.0:
        return torch.tensor(0.0, device=DEVICE)
    mat_j = None
    logdet_k = None
    x = None
    for i in range(6):
        adj = 1e-6 * (10 ** i)
        mat_j = K + adj * eye
        sign, logdet_k = torch.linalg.slogdet(mat_j)
        if torch.all(sign > 0):
            x = torch.linalg.solve(mat_j, ones[:, :1])
            break
    if x is None:
        gp_log_pd(pd_log_path, epoch, "solve_failed", K, {"note": "slogdet sign <= 0 after jitter"}, debug_enabled)
        raise RuntimeError("logdet failed in GP entropy (non-PD K)")
    quad_k = torch.sum(ones[:1, :] @ x)
    ent_logdet = logdet_k + torch.log1p((v ** 2) * quad_k)
    return 0.5 * (K.shape[0] * math.log(2 * math.pi * math.e) + ent_logdet)


def _gp_epoch_log(hist, log_path, epoch, n_epochs, cfg):
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(hist, f, indent=2)
    tqdm.write(
        f"[{epoch}/{n_epochs}] obj={cfg.gp_objective} loglik={hist['log_likelihood'][-1]:.4f} "
        f"elbo={hist['elbo'][-1]:.4f} nll={hist['nll'][-1]:.4f} "
        f"kl={hist['kl'][-1]:.4f} lmbd*ent={hist['ent_scaled'][-1]:.4f} "
        f"tau={hist['tau'][-1]:.4f} v={hist['v'][-1]:.4f} sigma2_y={hist['sigma2_y'][-1]:.4f}"
    )


def _gp_write_final(
    save_path,
    init,
    hist,
    cfg,
    data_dir,
    data_cfg,
    train_config,
    diagnostics: TrainingDiagnostics = NO_TRAINING_DIAGNOSTICS,
):
    tau = float(torch.exp(init.log_tau).detach().cpu().item())
    v = float(torch.exp(init.log_v).detach().cpu().item())
    sigma2_y = float(torch.exp(init.log_sigma2_y).detach().cpu().item())
    payload = {
        "tau": tau,
        "nu2": v ** 2,
        "sigma2_Y": sigma2_y,
        "log_likelihood": hist["log_likelihood"][-1] if hist["log_likelihood"] else None,
        "elbo": hist["elbo"][-1] if hist["elbo"] else None,
        "nll": hist["nll"][-1] if hist["nll"] else None,
        "kl": hist["kl"][-1] if hist["kl"] else None,
        "ent_scaled": hist["ent_scaled"][-1] if hist.get("ent_scaled") else None,
        "objective": cfg.gp_objective,
        "ent_lambda": cfg.gp_ent_lambda,
        "train_tau": init.train_tau,
        "train_nu2": init.train_v,
        "train_sigma2_y": init.train_sigma2_y,
    }
    with open(os.path.join(save_path, "gp_hyper_final.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    loglik_loss = [-v for v in hist["log_likelihood"]]
    nll = hist["nll"]
    history = {
        "total_loss": nll,
        "nll_loss": nll,
        "kld_loss": hist["kl"],
        "elbo_loss": hist["elbo"],
        "loglik_loss": loglik_loss,
        "ent_scaled_loss": hist.get("ent_scaled", []),
        "kernel_length": hist["tau"],
        "kernel_nu2": [float(vv) ** 2 for vv in hist["v"]],
        "decoder_sigma2_y": hist["sigma2_y"],
    }
    diagnostics.plot_loss(history, save_path, "GP")
    diagnostics.plot_params(history, save_path, "GP")
    n_post = int(train_config.get("gp_post_samples", 100))
    if n_post > 0:
        try:
            from generative_ts.modeling.models.gp import GP_ts
            cfg_override = {"data": dict(data_cfg)}
            cfg_override["data"]["tau"] = tau
            cfg_override["data"]["v"] = v
            cfg_override["data"]["sigma2_Y"] = sigma2_y
            cfg_override["data"]["std_Y"] = float(np.sqrt(sigma2_y))
            model = GP_ts(config_dict=cfg_override)
            post_dir = os.path.join(save_path, "post")
            os.makedirs(post_dir, exist_ok=True)
            diagnostics.plot_posterior(
                model,
                post_dir,
                cfg.n_epochs - 1,
                model_name="GP",
                dataset_path=data_dir,
                N_samples=n_post,
            )
        except Exception as exc:
            print(f"GP posterior plot skipped: {exc}")
    return history, tau, v, sigma2_y


def train_gp_hyperparams(
    train_config,
    save_path,
    dataset_path,
    diagnostics: TrainingDiagnostics = NO_TRAINING_DIAGNOSTICS,
):
    from ..pretrain.loops import train_gp
    return train_gp(
        train_config,
        save_path,
        dataset_path,
        diagnostics=diagnostics,
    )
