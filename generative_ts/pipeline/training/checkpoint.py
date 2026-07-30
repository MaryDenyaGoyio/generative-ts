from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from generative_ts.infrastructure.datasets.paths import resolve_dataset_dir
from generative_ts.paths import CONFIG_ROOT, PROJECT_ROOT


def _resolve_ls4_config(config: dict, checkpoint_path: Path) -> Path:
    checkpoint_copy = checkpoint_path / "ls4_config.yaml"
    if checkpoint_copy.is_file():
        return checkpoint_copy

    configured = Path(
        config.get("model", {}).get("config_path", CONFIG_ROOT / "ls4_config.yaml")
    )
    candidates = [configured]
    if not configured.is_absolute():
        candidates.append(PROJECT_ROOT / configured)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"LS4 config was not found; searched: {searched}")


def _dataset_config(config: dict) -> dict:
    dataset_dir = resolve_dataset_dir(
        config.get("dataset_path", ""),
        family_hints=("gp", "gp_add", "gp_rq", "gp_matern", "ar1"),
    )
    payload = json.loads((dataset_dir / "config.json").read_text(encoding="utf-8"))
    return dict(payload["data"] if "data" in payload else payload)


def _learned_gp_config(config: dict, checkpoint_path: Path) -> dict:
    final_path = checkpoint_path / "gp_hyper_final.json"
    if not final_path.is_file():
        raise FileNotFoundError(
            f"Learned GP hyperparameters are required at {final_path}. "
            "Dataset-generating hyperparameters are not a valid checkpoint fallback."
        )

    data_config = _dataset_config(config)
    learned = json.loads(final_path.read_text(encoding="utf-8"))
    model_type = str(config["model_type"]).upper()

    if model_type == "GP_ADD":
        data_config["tau1"] = float(learned["tau1"])
        data_config["tau2"] = float(learned["tau2"])
    else:
        data_config["tau"] = float(learned["tau"])
    if model_type == "GP_RQ":
        data_config["alpha"] = float(learned["alpha"])

    if "nu2" in learned:
        data_config["v"] = float(np.sqrt(max(float(learned["nu2"]), 0.0)))
    elif "v" in learned:
        data_config["v"] = float(learned["v"])
    else:
        raise KeyError(f"{final_path} must contain 'nu2' or 'v'")

    if "sigma2_Y" in learned:
        sigma2_y = float(learned["sigma2_Y"])
    elif "sigma_y" in learned:
        sigma_value = float(learned["sigma_y"])
        # Historical files used sigma_y for variance, not standard deviation.
        sigma2_y = sigma_value
    else:
        raise KeyError(f"{final_path} must contain 'sigma2_Y' or 'sigma_y'")
    data_config["sigma2_Y"] = sigma2_y
    data_config["std_Y"] = float(np.sqrt(max(sigma2_y, 0.0)))
    return data_config


def _build_model(config: dict, checkpoint_path: Path):
    model_type = str(config.get("model_type", "")).replace("-", "_").upper()
    model_config = dict(config.get("model", {}))

    if model_type == "LS4":
        from generative_ts.modeling.models.ls4 import LS4_ts, dict2attr

        yaml_path = _resolve_ls4_config(config, checkpoint_path)
        yaml_config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        return LS4_ts(dict2attr(yaml_config["model"])), checkpoint_path / "model_LS4.pth"

    if model_type == "VRNN":
        from generative_ts.modeling.models.vrnn import VRNN_ts

        return (
            VRNN_ts(
                x_dim=int(model_config.get("x_dim", 1)),
                z_dim=int(model_config.get("z_dim", 1)),
                h_dim=int(model_config.get("h_dim", 10)),
                n_layers=int(model_config.get("n_layers", 1)),
                lmbd=float(model_config.get("lmbd", 0.0)),
                lr_std=bool(model_config.get("lr_std", False)),
                std_Y=float(
                    np.sqrt(float(model_config["sigma2_Y"]))
                    if "sigma2_Y" in model_config
                    else model_config.get("std_Y", 0.01)
                ),
            ),
            checkpoint_path / "model_VRNN.pth",
        )

    if model_type == "LATENTODE":
        from generative_ts.modeling.models.latent_ode import LatentODE_ts

        return (
            LatentODE_ts(SimpleNamespace(**model_config)),
            checkpoint_path / "model_LatentODE.pth",
        )

    if model_type == "GPPVAE":
        from generative_ts.modeling.models.gpp_vae.legacy import GPPVAE_ts

        return GPPVAE_ts(model_config), checkpoint_path / "model_GPPVAE.pth"

    if model_type == "GPP_VAE":
        from generative_ts.modeling.models.gpp_vae import GPP_VAE_ts

        return GPP_VAE_ts(model_config), checkpoint_path / "model_GPP_VAE.pth"

    if model_type == "GPVAE":
        from generative_ts.modeling.models.gpvae import GPVAE_ts

        return GPVAE_ts(model_config), checkpoint_path / "model_GPVAE.pth"

    if model_type in {"GP", "GP_FIX"}:
        from generative_ts.modeling.models.gp import GP_ts

        data_config = _learned_gp_config(config, checkpoint_path)
        return GP_ts(config_dict={"data": data_config}), None

    if model_type == "GP_ADD":
        from generative_ts.modeling.models.gp import GP_add_ts

        data_config = _learned_gp_config(config, checkpoint_path)
        return GP_add_ts(config_dict={"data": data_config}), None

    if model_type == "GP_RQ":
        from generative_ts.modeling.models.gp import GP_rq_ts

        data_config = _learned_gp_config(config, checkpoint_path)
        return GP_rq_ts(config_dict={"data": data_config}), None

    raise ValueError(f"Unsupported checkpoint model_type: {config.get('model_type')!r}")


def load_model_from_checkpoint(checkpoint_path):
    """Reconstruct a model and restore its saved state."""

    checkpoint_path = Path(checkpoint_path)
    config_path = checkpoint_path / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Checkpoint config not found: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, model_path = _build_model(config, checkpoint_path)
    if hasattr(model, "to"):
        model = model.to(device)

    if model_path is None:
        return {
            "model": model,
            "config": config,
            "epoch": 0,
            "history": {},
            "all_losses": {},
            "optimizer_state_dict": None,
        }
    if not model_path.is_file():
        raise FileNotFoundError(f"Checkpoint weights not found: {model_path}")

    checkpoint_data = torch.load(model_path, map_location=device, weights_only=False)
    if isinstance(checkpoint_data, dict) and "model_state_dict" in checkpoint_data:
        state_dict = checkpoint_data["model_state_dict"]
        epoch = int(checkpoint_data.get("epoch", 0))
        history = checkpoint_data.get(
            "history",
            checkpoint_data.get("all_losses", {}),
        )
        optimizer_state = checkpoint_data.get("optimizer_state_dict")
    else:
        state_dict = checkpoint_data
        epoch = 0
        history = {}
        optimizer_state = None

    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    if missing_keys:
        print(f"Missing keys in checkpoint: {missing_keys}")
    if unexpected_keys:
        print(f"Unexpected keys in checkpoint: {unexpected_keys}")

    return {
        "model": model,
        "config": config,
        "epoch": epoch,
        "history": history,
        "all_losses": history,
        "optimizer_state_dict": optimizer_state,
    }


__all__ = ["load_model_from_checkpoint"]
