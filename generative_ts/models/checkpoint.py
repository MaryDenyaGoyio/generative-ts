#!/usr/bin/env python3
import json
import torch
import yaml
import numpy as np
from pathlib import Path

def load_model_from_checkpoint(checkpoint_path):
    """Load saved model from checkpoint directory"""
    checkpoint_path = Path(checkpoint_path)

    # Load config
    with open(checkpoint_path / "config.json", 'r') as f:
        config = json.load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_type = config.get('model_type', 'Unknown')

    if model_type == "LS4":
        from generative_ts.models.ls4 import LS4_ts, dict2attr
        yaml_path = config['model']['config_path']
        with open(yaml_path, 'r') as f:
            yaml_config = yaml.safe_load(f)
        model_config = dict2attr(yaml_config['model'])
        model = LS4_ts(model_config)
        model_path = checkpoint_path / "model_LS4.pth"

    elif model_type == "VRNN":
        from generative_ts.models.vrnn import VRNN_ts
        model_config = config['model']
        model = VRNN_ts(
            x_dim=1,
            z_dim=model_config.get('z_dim', 1),
            h_dim=model_config.get('h_dim', 10),
            n_layers=model_config.get('n_layers', 1),
            lmbd=model_config.get('lmbd', 0),
            std_Y=float(np.sqrt(float(model_config['sigma2_Y']))) if 'sigma2_Y' in model_config else model_config.get('std_Y', 0.01)
        )
        model_path = checkpoint_path / "model_VRNN.pth"

    elif model_type == "LatentODE":
        from generative_ts.models.latent_ode import LatentODE_ts
        model_config = config['model']
        model = LatentODE_ts(
            x_dim=1,
            z_dim=model_config.get('z_dim', 4),
            h_dim=model_config.get('h_dim', 25),
            std_Y=float(np.sqrt(float(config['data']['sigma2_Y']))) if 'data' in config and 'sigma2_Y' in config['data'] else config['data'].get('std_Y', 0.01)
        )
        model_path = checkpoint_path / "model_LatentODE.pth"
    
    elif model_type == "GPPVAE":
        from generative_ts.models.gppvae import GPPVAE_ts
        model = GPPVAE_ts(config['model'])
        model_path = checkpoint_path / "model_GPPVAE.pth"
    elif model_type in {"GPP_VAE", "GPP-VAE"}:
        from generative_ts.models.gpp_vae import GPP_VAE_ts
        model = GPP_VAE_ts(config['model'])
        model_path = checkpoint_path / "model_GPP_VAE.pth"
    elif model_type in {"GP", "GP_fix", "GP_FIX"}:
        from generative_ts.dataset.gp import GP_ts
        dataset_path = config.get("dataset_path")
        cfg_path = Path(dataset_path) / "config.json" if dataset_path else None
        if cfg_path is None or not cfg_path.exists():
            raise FileNotFoundError(f"GP dataset config not found: {dataset_path}")
        ds_cfg = json.loads(cfg_path.read_text())
        data_cfg = dict(ds_cfg["data"]) if isinstance(ds_cfg, dict) and "data" in ds_cfg else dict(ds_cfg)
        # override with trained hyperparams if available
        final_path = checkpoint_path / "gp_hyper_final.json"
        if final_path.exists():
            final_cfg = json.loads(final_path.read_text())
            data_cfg["tau"] = float(final_cfg.get("tau", data_cfg.get("tau", 1.0)))
            nu2 = float(final_cfg.get("nu2", float(final_cfg.get("v", data_cfg.get("v", 1.0))) ** 2))
            data_cfg["v"] = float(np.sqrt(max(nu2, 0.0)))
            data_cfg["sigma2_Y"] = float(final_cfg.get("sigma2_Y", final_cfg.get("sigma_y", data_cfg.get("sigma2_Y", 1.0))))
        model = GP_ts(config_dict={"data": data_cfg})
        model_path = None
    elif model_type == "GP_ADD":
        from generative_ts.dataset.gp_add import GP_add_ts
        dataset_path = config.get("dataset_path")
        cfg_path = Path(dataset_path) / "config.json" if dataset_path else None
        if cfg_path is None or not cfg_path.exists():
            raise FileNotFoundError(f"GP_ADD dataset config not found: {dataset_path}")
        ds_cfg = json.loads(cfg_path.read_text())
        data_cfg = dict(ds_cfg["data"]) if isinstance(ds_cfg, dict) and "data" in ds_cfg else dict(ds_cfg)
        final_path = checkpoint_path / "gp_hyper_final.json"
        if final_path.exists():
            final_cfg = json.loads(final_path.read_text())
            data_cfg["tau1"] = float(final_cfg.get("tau1", data_cfg.get("tau1", 1.0)))
            data_cfg["tau2"] = float(final_cfg.get("tau2", data_cfg.get("tau2", 1.0)))
            nu2 = float(final_cfg.get("nu2", float(data_cfg.get("v", 1.0)) ** 2))
            data_cfg["v"] = float(np.sqrt(max(nu2, 0.0)))
            data_cfg["sigma2_Y"] = float(final_cfg.get("sigma2_Y", data_cfg.get("sigma2_Y", 1.0)))
        model = GP_add_ts(config_dict={"data": data_cfg})
        model_path = None
    elif model_type == "GP_RQ":
        from generative_ts.dataset.gp_rq import GP_rq_ts
        dataset_path = config.get("dataset_path")
        cfg_path = Path(dataset_path) / "config.json" if dataset_path else None
        if cfg_path is None or not cfg_path.exists():
            raise FileNotFoundError(f"GP_RQ dataset config not found: {dataset_path}")
        ds_cfg = json.loads(cfg_path.read_text())
        data_cfg = dict(ds_cfg["data"]) if isinstance(ds_cfg, dict) and "data" in ds_cfg else dict(ds_cfg)
        final_path = checkpoint_path / "gp_hyper_final.json"
        if final_path.exists():
            final_cfg = json.loads(final_path.read_text())
            data_cfg["tau"] = float(final_cfg.get("tau", data_cfg.get("tau", 1.0)))
            data_cfg["alpha"] = float(final_cfg.get("alpha", data_cfg.get("alpha", 1.0)))
            nu2 = float(final_cfg.get("nu2", float(data_cfg.get("v", 1.0)) ** 2))
            data_cfg["v"] = float(np.sqrt(max(nu2, 0.0)))
            data_cfg["sigma2_Y"] = float(final_cfg.get("sigma2_Y", data_cfg.get("sigma2_Y", 1.0)))
        model = GP_rq_ts(config_dict={"data": data_cfg})
        model_path = None

    if hasattr(model, "to"):
        model = model.to(device)
    if model_path is None or not model_path.exists():
        return {
            "model": model,
            "config": config,
            "epoch": 0,
            "history": {},
            "all_losses": {},
            "optimizer_state_dict": None
        }
    checkpoint_data = torch.load(model_path, map_location=device, weights_only=False)

    if isinstance(checkpoint_data, dict) and 'model_state_dict' in checkpoint_data:
        state_dict = checkpoint_data['model_state_dict']
        missing_keys, unexpected_keys = model.load_state_dict(checkpoint_data['model_state_dict'], strict=False)
        if missing_keys:
            print(f"Missing keys in checkpoint: {missing_keys}")
        if unexpected_keys:
            print(f"Unexpected keys in checkpoint: {unexpected_keys}")

        epoch = checkpoint_data.get('epoch', 0)
        history = checkpoint_data.get('history', checkpoint_data.get('all_losses', {}))
        optimizer_state_dict = checkpoint_data.get('optimizer_state_dict', None)
    else:
        model.load_state_dict(checkpoint_data, strict=False)
        epoch = 0
        history = {}
        optimizer_state_dict = None

    # Return a dictionary for clarity and future extension
    resume_data = {
        "model": model,
        "config": config,
        "epoch": epoch,
        "history": history,
        "all_losses": history,
        "optimizer_state_dict": optimizer_state_dict
    }
    return resume_data
