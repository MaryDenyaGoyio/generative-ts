from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from ..utils import DEVICE


def apply_beta_to_kl_loss(loss_dict, beta):
    if beta == 1.0:
        return loss_dict
    modified_dict = loss_dict.copy()
    for key, value in loss_dict.items():
        if "kl" in key.lower() or "kld" in key.lower():
            modified_dict[key] = value * beta
    return modified_dict


def _kl_objective(loss_dict):
    for key in ("kld_loss", "kl_loss", "kl"):
        value = loss_dict.get(key)
        if isinstance(value, torch.Tensor):
            return value
    terms = [
        value
        for key, value in loss_dict.items()
        if ("kl" in key.lower() or "kld" in key.lower())
        and isinstance(value, torch.Tensor)
        and "direct" not in key.lower()
    ]
    return sum(terms) if terms else None


def build_optimizer(model, base_model_name, train_config):
    if base_model_name in {"GPPVAE", "GPVAE", "GPP_VAE"}:
        return None
    return torch.optim.Adam(model.parameters(), lr=train_config["learning_rate"])


def build_gpp_context(model, Y_N, train_config):
    from generative_ts.modeling.models.gpp_vae.legacy import FaceDataset_ts

    gpp_dataset = FaceDataset_ts(Y_N)
    gpp_batch_size = train_config.get("batch_size", 64)
    ordered_loader = DataLoader(
        gpp_dataset,
        batch_size=gpp_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    shuffled_loader = DataLoader(
        gpp_dataset,
        batch_size=gpp_batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )
    device = next(model.parameters()).device
    n_sequences, time_length = Y_N.shape[:2]
    time_indices = torch.arange(time_length, device=device).repeat(n_sequences).long()
    group_indices = torch.zeros_like(time_indices)

    vae_lr = train_config.get("vae_learning_rate")
    if vae_lr is None and hasattr(model, "vae_lr"):
        vae_lr = model.vae_lr
    if vae_lr is None:
        vae_lr = train_config["learning_rate"]

    gp_lr = train_config.get("gp_learning_rate")
    if gp_lr is None and hasattr(model, "gp_lr"):
        gp_lr = model.gp_lr
    if gp_lr is None:
        gp_lr = train_config["learning_rate"]

    vae_optimizer = torch.optim.Adam(model.vae.parameters(), lr=vae_lr)
    gp_params = list(model.gp.parameters())
    gp_params.extend(parameter for parameter in model.vm.parameters() if parameter.requires_grad)
    gp_optimizer = torch.optim.Adam(gp_params, lr=gp_lr)
    return {
        "ordered_loader": ordered_loader,
        "shuffled_loader": shuffled_loader,
        "Dt": time_indices,
        "Wt": group_indices,
        "vae_optimizer": vae_optimizer,
        "gp_optimizer": gp_optimizer,
    }


def run_epoch(
    model,
    base_model_name,
    loader,
    optimizer,
    train_config,
    timepoints,
    beta,
    gpp_context,
    epoch,
):
    if base_model_name == "GPPVAE":
        loss_dict, gp_payload = model.fit_epoch(
            gpp_context["ordered_loader"],
            gpp_context["shuffled_loader"],
            gpp_context["Dt"],
            gpp_context["Wt"],
            gpp_context["vae_optimizer"],
            gpp_context["gp_optimizer"],
            beta=beta,
        )
        return [loss_dict], 1, gp_payload

    if base_model_name == "GPP_VAE":
        loss_dict = model.fit_epoch(loader, beta=beta, debug_epoch=epoch)
        return [loss_dict], 1, None

    if base_model_name == "GPVAE":
        loss_dict = model.fit_epoch(loader, beta=beta)
        return [loss_dict], 1, None

    loss_dicts = []
    num_batches = len(loader)

    for (data,) in loader:
        optimizer.zero_grad()

        if base_model_name == "VRNN":
            data = data.to(DEVICE).transpose(0, 1)
            loss_dict = apply_beta_to_kl_loss(model(data), beta)
            train_loss = loss_dict.get("total_loss")
            if train_loss is None:
                train_loss = sum(value for value in loss_dict.values() if isinstance(value, torch.Tensor))

        elif base_model_name == "LS4":
            data = data.to(DEVICE)
            masks = torch.ones_like(data, device=DEVICE)
            train_loss, loss_dict = model(data, timepoints, masks, plot=False, sum=True)
            kl_objective = _kl_objective(loss_dict)
            if kl_objective is not None and beta != 1.0:
                train_loss = train_loss + (beta - 1.0) * kl_objective
            loss_dict = apply_beta_to_kl_loss(loss_dict, beta)

            rollout_cfg = train_config.get("rollout") or {}
            if rollout_cfg:
                segments = rollout_cfg.get("segments", 4)
                alpha = rollout_cfg.get("alpha", 1.0)
                rollout_loss = model.rollout_nll(data, timepoints, segments=segments)
                rollout_term = alpha * rollout_loss
                loss_dict["rollout_loss"] = rollout_loss.detach()
                loss_dict["rollout_loss_weighted"] = rollout_term.detach()
                train_loss = train_loss + rollout_term

        elif base_model_name == "LatentODE":
            data = data.to(DEVICE)
            _, sequence_length, _ = data.shape
            batch_timepoints = torch.linspace(0, 1, sequence_length, device=DEVICE)
            masks = torch.ones_like(data, device=DEVICE)
            data_with_mask = torch.cat([data, masks], dim=-1)
            batch_dict = {
                "observed_data": data_with_mask,
                "observed_tp": batch_timepoints,
                "data_to_predict": data_with_mask,
                "tp_to_predict": batch_timepoints,
                "observed_mask": masks,
                "mask_predicted_data": None,
                "labels": None,
                "mode": "interpolation",
            }
            loss_dict = model.compute_all_losses(batch_dict, kl_coef=beta)
            if "loss" in loss_dict:
                train_loss = loss_dict["loss"]
            elif "likelihood" in loss_dict and "kl_loss" in loss_dict:
                train_loss = -loss_dict["likelihood"] + loss_dict["kl_loss"]
            else:
                train_loss = sum(value for value in loss_dict.values() if isinstance(value, torch.Tensor))
            loss_dict = apply_beta_to_kl_loss(loss_dict, beta)

        else:
            raise ValueError(f"Unknown base_model_name: {base_model_name}")

        train_loss.backward()
        grad_clip = float(train_config.get("grad_clip", 1.0))
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.data = torch.nan_to_num(
                    parameter.grad.data,
                    nan=0.0,
                    posinf=1e6,
                    neginf=-1e6,
                )
        optimizer.step()
        loss_dicts.append(loss_dict)

    return loss_dicts, num_batches, None


__all__ = [
    "apply_beta_to_kl_loss",
    "build_gpp_context",
    "build_optimizer",
    "run_epoch",
]
