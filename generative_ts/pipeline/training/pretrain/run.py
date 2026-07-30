import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

import torch
import torch.nn as nn
import yaml

from generative_ts.paths import CONFIG_ROOT, PROJECT_ROOT, SAVES_ROOT

from .loops import train, train_gp
from ..diagnostics import NO_TRAINING_DIAGNOSTICS, TrainingDiagnostics
from ..utils import DEVICE, build_run_name


def train_model(
    config: Dict[str, Any],
    diagnostics: TrainingDiagnostics = NO_TRAINING_DIAGNOSTICS,
) -> nn.Module:

    is_resume = config.get('resume', False)

    if is_resume:
        save_path = config['resume_path']
        start_epoch = config['resume_epoch']
        os.makedirs(os.path.join(save_path, "anl"), exist_ok=True)
        os.makedirs(os.path.join(save_path, "post"), exist_ok=True)
    else:
        timestamp = datetime.now().strftime("%y%m%d_%H%M%S")
        model_group = config['model_type'].replace("-", "_").upper()
        if model_group in {"GP_HYPER", "GP"}:
            model_group = "GP"
        dataset_path = config.get('dataset_path')
        run_name = build_run_name(timestamp, config['model_type'], config['model'], config.get('train'), dataset_path)
        base_path = SAVES_ROOT / model_group / run_name
        save_path = base_path
        suffix = 1
        while os.path.exists(save_path):
            save_path = Path(f"{base_path}_{suffix}")
            suffix += 1
        os.makedirs(save_path, exist_ok=True)
        os.makedirs(os.path.join(save_path, "anl"), exist_ok=True)
        os.makedirs(os.path.join(save_path, "post"), exist_ok=True)
        start_epoch = 0

    config_to_save = {k: v for k, v in config.items() if not k.startswith('resume_') and k != 'loaded_model'}
    with open(os.path.join(save_path, "config.json"), 'w') as f:
        json.dump(config_to_save, f, indent=2)

    if 'model' in config and 'config_path' in config['model']:
        yaml_config_path = Path(config['model']['config_path'])
        if not yaml_config_path.is_absolute():
            yaml_config_path = PROJECT_ROOT / yaml_config_path
        if os.path.exists(yaml_config_path):
            import shutil
            shutil.copy2(yaml_config_path, os.path.join(save_path, "ls4_config.yaml"))

    model_type = config['model_type']
    model_config = config['model']
    train_config = config['train']

    dataset_path = config.get('dataset_path')
    if dataset_path is None:
        raise ValueError("dataset_path must be specified in config")

    if model_type == 'GP':
        train_gp(train_config, save_path, dataset_path, diagnostics=diagnostics)
        print(f"Training completed! Results saved to: {save_path}")
        return None
    if model_type == 'GP_RQ':
        from .loops import train_gp_rq

        train_gp_rq(
            train_config,
            save_path,
            dataset_path,
            diagnostics=diagnostics,
        )
        print(f"Training completed! Results saved to: {save_path}")
        return None
    if model_type == 'GP_ADD':
        from .loops import train_gp_add

        train_gp_add(
            train_config,
            save_path,
            dataset_path,
            diagnostics=diagnostics,
        )
        print(f"Training completed! Results saved to: {save_path}")
        return None

    if is_resume:
        model = config['loaded_model']
    else:
        if model_type == 'VRNN':
            from generative_ts.modeling.models.vrnn import VRNN_ts
            model = VRNN_ts(**model_config).to(DEVICE)

        elif model_type == 'LS4':
            from generative_ts.modeling.models.ls4 import LS4_ts, dict2attr
            cfg_path = Path(model_config.get('config_path', CONFIG_ROOT / 'ls4_config.yaml'))
            if not cfg_path.is_absolute():
                cfg_path = PROJECT_ROOT / cfg_path
            cfg_all = yaml.safe_load(open(cfg_path, "r", encoding="utf-8"))
            cfg_all = dict2attr(cfg_all)
            ls4_config = cfg_all.model

            ls4_config.n_labels = 1
            ls4_config.classifier = False

            model = LS4_ts(ls4_config).to(DEVICE)
            model.setup_rnn(mode='dense')

        elif model_type == 'LatentODE':
            from generative_ts.modeling.models.latent_ode import LatentODE_ts

            class Config:
                def __init__(self, **kwargs):
                    for k, v in kwargs.items():
                        setattr(self, k, v)

            model = LatentODE_ts(Config(**model_config)).to(DEVICE)

        elif model_type == 'GPPVAE':
            from generative_ts.modeling.models.gpp_vae.legacy import GPPVAE_ts
            model = GPPVAE_ts(model_config).to(DEVICE)
        elif model_type in {'GPP_VAE', 'GPP-VAE'}:
            from generative_ts.modeling.models.gpp_vae import GPP_VAE_ts
            model = GPP_VAE_ts(model_config).to(DEVICE)
        elif model_type == 'GPVAE':
            from generative_ts.modeling.models.gpvae import GPVAE_ts
            model = GPVAE_ts(model_config).to(DEVICE)

        else:
            raise ValueError(f"Unknown model_type: {model_type}")

    if is_resume:
        history = config.get('resume_history', config.get('resume_losses', []))
        model = train(model, train_config, save_path, model_type, dataset_path,
                    start_epoch=start_epoch, history=history, diagnostics=diagnostics)
    else:
        model = train(
            model,
            train_config,
            save_path,
            model_type,
            dataset_path,
            diagnostics=diagnostics,
        )

    print(f"Training completed! Results saved to: {save_path}")
    return model
