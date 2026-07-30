import json
import os

import numpy as np
import torch
from tqdm import tqdm

from . import gp as gp_base
from ..logging import gp_update_history
from ..diagnostics import NO_TRAINING_DIAGNOSTICS, TrainingDiagnostics
from ..utils import DEVICE


def _gp_add_config(train_config):
    return gp_base._gp_config(train_config)


def _gp_add_kernel_terms(t, sigma_f, init, ones, eye, cfg, epoch, pd_log_path):
    tau1 = torch.exp(init.log_tau1) if init.train_tau1 else torch.tensor(init.init_tau1, device=DEVICE)
    tau2 = torch.exp(init.log_tau2) if init.train_tau2 else torch.tensor(init.init_tau2, device=DEVICE)
    v = torch.exp(init.log_v) if init.train_v else torch.tensor(init.init_v, device=DEVICE)
    sigma2_y = torch.exp(init.log_sigma2_y) if init.train_sigma2_y else torch.tensor(init.init_sigma2_y, device=DEVICE)
    diff = t[:, None] - t[None, :]
    K1 = (sigma_f ** 2) * torch.exp(-0.5 * (diff ** 2) / (tau1 ** 2))
    K2 = (sigma_f ** 2) * torch.exp(-0.5 * (diff ** 2) / (tau2 ** 2))
    K = K1 + K2
    Sigma0 = K + (v ** 2) * ones
    C = Sigma0 + sigma2_y * eye
    if cfg.gp_debug_pd and (epoch % max(1, cfg.gp_debug_every) == 0):
        extra = {
            "tau1": float(tau1.detach().cpu().item()),
            "tau2": float(tau2.detach().cpu().item()),
            "v": float(v.detach().cpu().item()),
            "sigma2_y": float(sigma2_y.detach().cpu().item()),
        }
        gp_base.gp_log_pd(pd_log_path, epoch, "K", K, extra, cfg.gp_debug_pd)
        gp_base.gp_log_pd(pd_log_path, epoch, "Sigma0", Sigma0, extra, cfg.gp_debug_pd)
        gp_base.gp_log_pd(pd_log_path, epoch, "C", C, extra, cfg.gp_debug_pd)
    return {"tau1": tau1, "tau2": tau2}, v, sigma2_y, K, Sigma0, C


def _gp_add_init_params(train_config, data_cfg):
    v_floor = float(train_config.get("gp_v_floor", 1e-6))
    init_tau1 = float(train_config.get("gp_init_tau1", data_cfg.get("tau1", 1.0)))
    init_tau2 = float(train_config.get("gp_init_tau2", data_cfg.get("tau2", 1.0)))
    init_v = float(train_config.get("gp_init_v", data_cfg.get("v", 1.0)))
    sigma2_y = data_cfg.get("sigma2_Y")
    if sigma2_y is None:
        sigma2_y = float(data_cfg.get("std_Y", 1.0)) ** 2
    init_sigma2_y = float(train_config.get("gp_init_sigma2_y", train_config.get("gp_init_sigma_y", sigma2_y)))

    train_params = train_config.get("gp_train_params") or []
    if train_params:
        train_tau1 = "tau1" in train_params
        train_tau2 = "tau2" in train_params
        train_v = "v" in train_params
        train_sigma2_y = ("sigma2_y" in train_params) or ("sigma_y" in train_params)
    else:
        train_tau1 = bool(train_config.get("gp_train_tau1", True))
        train_tau2 = bool(train_config.get("gp_train_tau2", True))
        train_v = bool(train_config.get("gp_train_v", True))
        train_sigma2_y = bool(train_config.get("gp_train_sigma2_y", train_config.get("gp_train_sigma_y", True)))

    log_tau1 = torch.tensor(np.log(max(init_tau1, v_floor)), device=DEVICE, requires_grad=train_tau1)
    log_tau2 = torch.tensor(np.log(max(init_tau2, v_floor)), device=DEVICE, requires_grad=train_tau2)
    log_v = torch.tensor(np.log(max(init_v, v_floor)), device=DEVICE, requires_grad=train_v)
    log_sigma2_y = torch.tensor(np.log(max(init_sigma2_y, v_floor)), device=DEVICE, requires_grad=train_sigma2_y)

    params = [p for p in [log_tau1, log_tau2, log_v, log_sigma2_y] if p.requires_grad]
    if not params:
        raise ValueError("No GP_ADD hyperparameters selected for training.")

    return {
        "v_floor": v_floor,
        "init_tau1": init_tau1,
        "init_tau2": init_tau2,
        "init_v": init_v,
        "init_sigma2_y": init_sigma2_y,
        "train_tau1": train_tau1,
        "train_tau2": train_tau2,
        "train_v": train_v,
        "train_sigma2_y": train_sigma2_y,
        "log_tau1": log_tau1,
        "log_tau2": log_tau2,
        "log_v": log_v,
        "log_sigma2_y": log_sigma2_y,
        "params": params,
    }


def _gp_add_epoch_log(hist, log_path, epoch, n_epochs, cfg):
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(hist, f, indent=2)
    tqdm.write(
        f"[{epoch}/{n_epochs}] obj={cfg.gp_objective} loglik={hist['log_likelihood'][-1]:.4f} "
        f"elbo={hist['elbo'][-1]:.4f} nll={hist['nll'][-1]:.4f} "
        f"kl={hist['kl'][-1]:.4f} lmbd*ent={hist['ent_scaled'][-1]:.4f} "
        f"tau1={hist['tau1'][-1]:.4f} tau2={hist['tau2'][-1]:.4f} "
        f"v={hist['v'][-1]:.4f} sigma2_y={hist['sigma2_y'][-1]:.4f}"
    )


def _gp_add_write_final(
    save_path,
    init,
    hist,
    cfg,
    data_dir,
    data_cfg,
    train_config,
    diagnostics: TrainingDiagnostics = NO_TRAINING_DIAGNOSTICS,
):
    tau1 = float(torch.exp(init.log_tau1).detach().cpu().item())
    tau2 = float(torch.exp(init.log_tau2).detach().cpu().item())
    v = float(torch.exp(init.log_v).detach().cpu().item())
    sigma2_y = float(torch.exp(init.log_sigma2_y).detach().cpu().item())
    payload = {
        "tau1": tau1,
        "tau2": tau2,
        "nu2": v ** 2,
        "sigma2_Y": sigma2_y,
        "log_likelihood": hist["log_likelihood"][-1] if hist["log_likelihood"] else None,
        "elbo": hist["elbo"][-1] if hist["elbo"] else None,
        "nll": hist["nll"][-1] if hist["nll"] else None,
        "kl": hist["kl"][-1] if hist["kl"] else None,
        "ent_scaled": hist["ent_scaled"][-1] if hist.get("ent_scaled") else None,
        "objective": cfg.gp_objective,
        "ent_lambda": cfg.gp_ent_lambda,
        "train_tau1": init.train_tau1,
        "train_tau2": init.train_tau2,
        "train_nu2": init.train_v,
        "train_sigma2_y": init.train_sigma2_y,
    }
    with open(os.path.join(save_path, "gp_hyper_final.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    history = {
        "total_loss": hist["nll"],
        "nll_loss": hist["nll"],
        "kld_loss": hist["kl"],
        "elbo_loss": hist["elbo"],
        "loglik_loss": [-v for v in hist["log_likelihood"]],
        "ent_scaled_loss": hist.get("ent_scaled", []),
        "kernel_tau1": hist["tau1"],
        "kernel_tau2": hist["tau2"],
        "kernel_nu2": [float(vv) ** 2 for vv in hist["v"]],
        "decoder_sigma2_y": hist["sigma2_y"],
    }
    diagnostics.plot_loss(history, save_path, "GP_ADD")
    diagnostics.plot_params(history, save_path, "GP_ADD")

    n_post = int(train_config.get("gp_post_samples", 100))
    if n_post > 0:
        try:
            from generative_ts.modeling.models.gp import GP_add_ts

            cfg_override = {"data": dict(data_cfg)}
            cfg_override["data"]["tau1"] = tau1
            cfg_override["data"]["tau2"] = tau2
            cfg_override["data"]["v"] = v
            cfg_override["data"]["sigma2_Y"] = sigma2_y
            cfg_override["data"]["std_Y"] = float(np.sqrt(sigma2_y))
            model = GP_add_ts(config_dict=cfg_override)
            post_dir = os.path.join(save_path, "post")
            os.makedirs(post_dir, exist_ok=True)
            diagnostics.plot_posterior(
                model,
                post_dir,
                cfg.n_epochs - 1,
                model_name="GP_ADD",
                dataset_path=data_dir,
                N_samples=n_post,
            )
        except Exception as exc:
            print(f"GP_ADD posterior plot skipped: {exc}")

    return history, tau1, tau2, v, sigma2_y


def train_gp_add_hyperparams(
    train_config,
    save_path,
    dataset_path,
    diagnostics: TrainingDiagnostics = NO_TRAINING_DIAGNOSTICS,
):
    from ..pretrain.loops import train_gp_add

    return train_gp_add(
        train_config,
        save_path,
        dataset_path,
        diagnostics=diagnostics,
    )


__all__ = [
    "_gp_add_config",
    "_gp_add_kernel_terms",
    "_gp_add_init_params",
    "_gp_add_epoch_log",
    "_gp_add_write_final",
    "train_gp_add_hyperparams",
]
