import json
import os
import yaml
from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_dataset(dataset_path=None, Y_test=None, theta_test=None, t_test=None, config=None):
    if Y_test is None and dataset_path is None:
        raise ValueError("Either dataset_path or Y_test is required")

    dataset = {}
    path = Path(dataset_path) if dataset_path else None

    if Y_test is not None:
        dataset['Y_test'] = Y_test
    elif path and path.is_dir():
        dataset['Y_test'] = np.load(path / "outcome_Y.npy")
    else:
        return torch.load(dataset_path, weights_only=False)

    if theta_test is not None:
        dataset['theta_test'] = theta_test
    elif path and (path / "latent_theta.npy").exists():
        dataset['theta_test'] = np.load(path / "latent_theta.npy")

    if t_test is not None:
        dataset['t_test'] = t_test

    if config is not None:
        dataset['config'] = config
    elif path and (path / "config.json").exists():
        with open(path / "config.json", 'r') as f:
            dataset['config'] = json.load(f)

    return dataset


def build_run_name(timestamp: str, model_type: str, model_config: Dict[str, Any], train_config: Dict[str, Any] | None = None, dataset_path: str | None = None) -> str:
    model_key = model_type.upper().replace("-", "_")
    parts = [timestamp, model_key]
    if model_key in {"GP_HYPER", "GP"}:
        parts = [timestamp, "GP"]
        train_cfg = train_config or {}
        lmbd = float(train_cfg.get("gp_ent_lambda", 0.0))
        parts.append(f"lmbd{format(lmbd, 'g')}")
        train_params = train_cfg.get("gp_train_params")
        if train_params is None:
            train_params = ["tau", "v", "sigma2_y"]
        fixed = {
            "tau": train_cfg.get("gp_init_tau"),
            "nu2": None if train_cfg.get("gp_init_v") is None else float(train_cfg.get("gp_init_v")) ** 2,
            "sigma2Y": None,
        }
        sigma2_init = train_cfg.get("gp_init_sigma2_y", train_cfg.get("gp_init_sigma_y"))
        if sigma2_init is not None:
            fixed["sigma2Y"] = float(sigma2_init)
        if "tau" not in train_params and fixed["tau"] is not None:
            parts.append(f"tau{format(float(fixed['tau']), 'g')}")
        if "v" not in train_params and fixed["nu2"] is not None:
            parts.append(f"ν²{format(float(fixed['nu2']), 'g')}")
        if ("sigma2_y" not in train_params) and ("sigma_y" not in train_params) and fixed["sigma2Y"] is not None:
            parts.append(f"sigma²ʏ{format(float(fixed['sigma2Y']), 'g')}")
        if dataset_path:
            data_name = Path(dataset_path).name
            parts.append(f"data_{data_name}")
    if model_key == "GP_ADD":
        parts = [timestamp, "GP_ADD"]
        train_cfg = train_config or {}
        lmbd = float(train_cfg.get("gp_ent_lambda", 0.0))
        parts.append(f"lmbd{format(lmbd, 'g')}")
        train_params = train_cfg.get("gp_train_params")
        if train_params is None:
            train_params = ["tau1", "tau2", "v", "sigma2_y"]
        fixed = {
            "tau1": train_cfg.get("gp_init_tau1"),
            "tau2": train_cfg.get("gp_init_tau2"),
            "nu2": None if train_cfg.get("gp_init_v") is None else float(train_cfg.get("gp_init_v")) ** 2,
            "sigma2Y": None,
        }
        sigma2_init = train_cfg.get("gp_init_sigma2_y", train_cfg.get("gp_init_sigma_y"))
        if sigma2_init is not None:
            fixed["sigma2Y"] = float(sigma2_init)
        if "tau1" not in train_params and fixed["tau1"] is not None:
            parts.append(f"τ₁{format(float(fixed['tau1']), 'g')}")
        if "tau2" not in train_params and fixed["tau2"] is not None:
            parts.append(f"τ₂{format(float(fixed['tau2']), 'g')}")
        if "v" not in train_params and fixed["nu2"] is not None:
            parts.append(f"ν²{format(float(fixed['nu2']), 'g')}")
        if ("sigma2_y" not in train_params) and ("sigma_y" not in train_params) and fixed["sigma2Y"] is not None:
            parts.append(f"sigma²ʏ{format(float(fixed['sigma2Y']), 'g')}")
        if dataset_path:
            parts.append(f"data_{Path(dataset_path).name}")
    if model_key == "GP_RQ":
        parts = [timestamp, "GP_RQ"]
        train_cfg = train_config or {}
        lmbd = float(train_cfg.get("gp_ent_lambda", 0.0))
        parts.append(f"lmbd{format(lmbd, 'g')}")
        train_params = train_cfg.get("gp_train_params")
        if train_params is None:
            train_params = ["tau", "alpha", "v", "sigma2_y"]
        fixed = {
            "tau": train_cfg.get("gp_init_tau"),
            "alpha": train_cfg.get("gp_init_alpha"),
            "nu2": None if train_cfg.get("gp_init_v") is None else float(train_cfg.get("gp_init_v")) ** 2,
            "sigma2Y": None,
        }
        sigma2_init = train_cfg.get("gp_init_sigma2_y", train_cfg.get("gp_init_sigma_y"))
        if sigma2_init is not None:
            fixed["sigma2Y"] = float(sigma2_init)
        if "tau" not in train_params and fixed["tau"] is not None:
            parts.append(f"τ{format(float(fixed['tau']), 'g')}")
        if "alpha" not in train_params and fixed["alpha"] is not None:
            parts.append(f"α{format(float(fixed['alpha']), 'g')}")
        if "v" not in train_params and fixed["nu2"] is not None:
            parts.append(f"ν²{format(float(fixed['nu2']), 'g')}")
        if ("sigma2_y" not in train_params) and ("sigma_y" not in train_params) and fixed["sigma2Y"] is not None:
            parts.append(f"sigma²ʏ{format(float(fixed['sigma2Y']), 'g')}")
        if dataset_path:
            parts.append(f"data_{Path(dataset_path).name}")
    if model_key in {"GPP_VAE", "GPPVAE"}:
        lmbd = float(model_config.get("ent_lambda", 0.0))
        parts.append(f"lmbd{format(lmbd, 'g')}")
        kernel_cfg = model_config.get("kernel", {}) or {}
        optim_cfg = model_config.get("optim", {}) or {}
        kernel_lr = float(optim_cfg.get("kernel_lr", optim_cfg.get("lr", 1e-3)))
        vae_lr = float(optim_cfg.get("vae_lr", optim_cfg.get("lr", 1e-3)))
        v_lr = kernel_cfg.get("v_lr", True)
        if isinstance(v_lr, (int, float)) and not isinstance(v_lr, bool):
            v_lr = v_lr != 0
        tau_fixed = (model_config.get("tau_train", True) is False) or (kernel_lr <= 0)
        v_fixed = not bool(v_lr)
        sigma_y_lr = float(optim_cfg.get("sigma_y_lr", model_config.get("sigma_y_lr", vae_lr)))
        sigma_fixed = sigma_y_lr <= 0
        if tau_fixed and kernel_cfg.get("length_scale") is not None:
            parts.append(f"tau{format(float(kernel_cfg.get('length_scale')), 'g')}")
        if v_fixed and kernel_cfg.get("v") is not None:
            parts.append(f"nu{format(float(kernel_cfg.get('v')), 'g')}")
        if sigma_fixed:
            recon_std = model_config.get("vae", {}).get("recon_std")
            if recon_std is not None:
                sigma2_y = float(recon_std) ** 2
                parts.append(f"sigma²ʏ{format(sigma2_y, 'g')}")
        if dataset_path:
            parts.append(f"data_{Path(dataset_path).name}")
    if model_key == 'VRNN':
        sigma2_Y = model_config.get('sigma2_Y')
        if sigma2_Y is None:
            std_Y = model_config.get('std_Y')
            if std_Y is None:
                raise KeyError("std_Y or sigma2_Y is needed")
            sigma2_Y = float(std_Y) ** 2
        parts.append(f"sigma²ʏ{format(float(sigma2_Y), 'g')}")
        lmbd = model_config.get('lmbd', 0)
        if float(lmbd) != 0.0:
            parts.append(f"lmbd{format(float(lmbd), 'g')}")
    return "_".join(parts)


def load_pretrained_model(model_path, config_path, model_type='LS4'):
    model_key = model_type.upper()
    if model_key not in {'LS4', 'VRNN'}:
        raise ValueError(f"Unknown model_type: {model_type}")

    with open(config_path, 'r') as f:
        if config_path.endswith(('.yaml', '.yml')):
            config = yaml.safe_load(f)
        else:
            config = json.load(f)

    if 'model' not in config:
        raise KeyError(f"'model' section missing in config: {config_path}")

    if model_key == 'LS4':
        from generative_ts.modeling.models.ls4 import LS4_ts, dict2attr
        model = LS4_ts(dict2attr(config['model'])).to(DEVICE)
    else:
        from generative_ts.modeling.models.vrnn import VRNN_ts
        model = VRNN_ts(**config['model']).to(DEVICE)

    checkpoint = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(checkpoint, strict=False)

    if model_key == 'LS4':
        model.setup_rnn(mode='dense')

    return model, config


def load_dataset_config(dataset_path: str) -> Dict[str, Any] | None:
    config_path = os.path.join(dataset_path, "config.json")
    if not os.path.exists(config_path):
        return None
    with open(config_path, 'r') as f:
        return json.load(f)


def load_outcome(dataset_path: str) -> np.ndarray:
    return np.load(os.path.join(dataset_path, "outcome_Y.npy"))


def sample_sequences(Y_N_full: np.ndarray, num_sequences: int) -> np.ndarray:
    if num_sequences > Y_N_full.shape[0]:
        num_sequences = Y_N_full.shape[0]
    indices = np.random.choice(Y_N_full.shape[0], size=num_sequences, replace=False)
    return Y_N_full[indices]


def build_loader(Y_N: torch.Tensor, batch_size: int, num_workers: int = 0) -> DataLoader:
    kwargs = {
        "dataset": TensorDataset(Y_N),
        "batch_size": batch_size,
        "shuffle": True,
        "num_workers": int(num_workers),
        "pin_memory": DEVICE.type == 'cuda',
    }
    if int(num_workers) > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(**kwargs)


def prepare_train_data(dataset_path: str, train_config: Dict[str, Any]):
    Y_N_full = load_outcome(dataset_path)
    dataset_config = load_dataset_config(dataset_path)
    if dataset_config is not None:
        print(f"[Data config]: N = {Y_N_full.shape[0]}, T = {Y_N_full.shape[1]}, D = {Y_N_full.shape[2]}")

    num_sequences = train_config['num_sequences']
    if num_sequences > Y_N_full.shape[0]:
        print(f"Warning: N_train = {num_sequences} > N_data = {Y_N_full.shape[0]}. Using only N_data.")
        num_sequences = Y_N_full.shape[0]

    Y_N = sample_sequences(Y_N_full, num_sequences)
    Y_N = torch.from_numpy(Y_N).float()

    if Y_N.dim() == 2:
        Y_N = Y_N.unsqueeze(-1)

    N, T, D = Y_N.shape
    loader = build_loader(
        Y_N,
        train_config['batch_size'],
        num_workers=int(train_config.get('num_workers', 0)),
    )

    return {
        "Y_N": Y_N,
        "Y_N_full": Y_N_full,
        "dataset_config": dataset_config,
        "loader": loader,
        "N": N,
        "T": T,
        "D": D,
    }


def prepare_eval_data(dataset_path: str, Y_N_full: np.ndarray, dataset_config: Dict[str, Any] | None):
    try:
        theta_test_eval = np.load(os.path.join(dataset_path, "latent_theta.npy"))
    except FileNotFoundError:
        theta_test_eval = None
    return Y_N_full, theta_test_eval, dataset_config
