import json
import os
from datetime import datetime
from numbers import Number
from typing import Dict, Any, Optional

import numpy as np
import torch


def json_safe(obj):
    if isinstance(obj, torch.Tensor):
        if obj.dim() == 0:
            return obj.detach().cpu().item()
        return obj.detach().cpu().tolist()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.generic,)):
        return obj.item()
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


class GPPVAELogger:

    def __init__(self, save_dir: str, dataset_cfg: Optional[Dict[str, Any]]):
        self.log_path = os.path.join(save_dir, "gp_metrics.jsonl")
        self.dataset_cfg = dataset_cfg or {}
        if not os.path.exists(self.log_path):
            meta = {
                "type": "meta",
                "timestamp": datetime.now().isoformat(),
                "dataset_config": json_safe(self.dataset_cfg)
            }
            self._append(meta)

    def log_epoch(self, epoch: int, payload: Optional[Dict[str, Any]]) -> None:
        if not payload:
            return
        entry = {
            "type": "epoch",
            "epoch": int(epoch),
            "timestamp": datetime.now().isoformat(),
        }
        entry.update(payload)
        self._append(entry)

    def _append(self, data: Dict[str, Any]) -> None:
        with open(self.log_path, "a", encoding="utf-8") as f:
            json.dump(json_safe(data), f)
            f.write("\n")

def gp_log_pd(pd_log_path, epoch, tag, mat, extra=None, enabled=False):
    if not enabled:
        return
    try:
        eigvals = torch.linalg.eigvalsh(mat).detach().cpu().numpy()
        min_eig = float(eigvals.min())
        max_eig = float(eigvals.max())
        num_neg = int((eigvals < 0).sum())
    except Exception:
        min_eig = None
        max_eig = None
        num_neg = None
    payload = {
        "epoch": int(epoch),
        "tag": tag,
        "min_eig": min_eig,
        "max_eig": max_eig,
        "num_neg": num_neg,
    }
    if extra:
        payload.update(extra)
    with open(pd_log_path, "a", encoding="utf-8") as f:
        json.dump(payload, f)
        f.write("\n")


def gp_update_history(hist, ll, elbo, kl, ent, gp_ent_lambda, tau, v, sigma2_y):
    hist["log_likelihood"].append(float(ll.mean().detach().cpu().item()))
    hist["elbo"].append(float(elbo.mean().detach().cpu().item()))
    hist["nll"].append(float((-ll.mean()).detach().cpu().item()))
    hist["kl"].append(float(kl.mean().detach().cpu().item()))
    if gp_ent_lambda != 0.0:
        ent_val = float(ent.detach().cpu().item())
        hist.setdefault("ent_scaled", []).append(float(gp_ent_lambda * ent_val))
    else:
        hist.setdefault("ent_scaled", []).append(0.0)
    if isinstance(tau, dict):
        if "tau" in tau:
            hist.setdefault("tau", []).append(float(tau["tau"].detach().cpu().item()))
            if "alpha" in tau:
                hist.setdefault("alpha", []).append(float(tau["alpha"].detach().cpu().item()))
        else:
            hist.setdefault("tau1", []).append(float(tau["tau1"].detach().cpu().item()))
            hist.setdefault("tau2", []).append(float(tau["tau2"].detach().cpu().item()))
    else:
        hist.setdefault("tau", []).append(float(tau.detach().cpu().item()))
    hist["v"].append(float(v.detach().cpu().item()))
    hist["sigma2_y"].append(float(sigma2_y.detach().cpu().item()))


def accumulate_losses(history, loss_dict, epoch_idx):
    if not loss_dict:
        return
    for name, each_loss in loss_dict.items():
        if 'loss' not in name:
            continue
        if isinstance(each_loss, torch.Tensor):
            value = (
                each_loss.detach().cpu().item()
                if each_loss.dim() == 0
                else each_loss.mean().detach().cpu().item()
            )
        else:
            value = float(each_loss)

        if name not in history:
            history[name] = []
        while len(history[name]) <= epoch_idx:
            history[name].append(0.0)
        history[name][epoch_idx] += value


def average_losses(history, epoch_idx, num_batches):
    for loss_name in history:
        if len(history[loss_name]) > epoch_idx:
            history[loss_name][epoch_idx] /= num_batches


def update_param_history(history, model, epoch_idx):
    if hasattr(model, "kernel_debug_info"):
        info = model.kernel_debug_info or {}
        if "length_scale" in info:
            history.setdefault("kernel_length", [])
            history.setdefault("kernel_nu2", [])
            while len(history["kernel_length"]) <= epoch_idx:
                history["kernel_length"].append(float("nan"))
                history["kernel_nu2"].append(float("nan"))
            history["kernel_length"][epoch_idx] = float(info["length_scale"])
            history["kernel_nu2"][epoch_idx] = float(info.get("v", 0.0)) ** 2

    if hasattr(model, "sigma_y"):
        history.setdefault("decoder_sigma_y", [])
        while len(history["decoder_sigma_y"]) <= epoch_idx:
            history["decoder_sigma_y"].append(float("nan"))
        history["decoder_sigma_y"][epoch_idx] = float(
            torch.as_tensor(model.sigma_y).detach().cpu().item()
        )


def write_param_history(history, save_path):
    param_history = {
        "kernel_length": history.get("kernel_length", []),
        "kernel_nu2": history.get("kernel_nu2", history.get("kernel_v", [])),
        "decoder_sigma_y": history.get("decoder_sigma_y", []),
    }
    with open(os.path.join(save_path, "param_history.json"), "w") as f:
        json.dump(param_history, f, indent=2)


def format_display(history, epoch_idx, model=None):
    display_losses = []
    for loss_name, history_vals in history.items():
        if 'loss' not in loss_name:
            continue
        if len(history_vals) <= epoch_idx:
            continue
        display_losses.append(f"{loss_name}:{history_vals[epoch_idx]:.2f}")
    hyper_msg = ""
    if model is not None and hasattr(model, "kernel_debug_info"):
        info = model.kernel_debug_info or {}
        if info:
            parts = []
            key_map = {"length_scale": "τ", "v": "ν²"}
            for key, value in info.items():
                if value is None:
                    continue
                label = key_map.get(key, key)
                if isinstance(value, torch.Tensor):
                    if value.numel() == 1:
                        value = value.detach().cpu().item()
                    else:
                        value = value.detach().cpu().tolist()
                if isinstance(value, Number):
                    if key == "v":
                        value = float(value) ** 2
                    parts.append(f"{label}={float(value):.4f}")
                else:
                    parts.append(f"{label}={value}")
            if parts:
                hyper_msg = f" | {', '.join(parts)}"
    return display_losses, hyper_msg
