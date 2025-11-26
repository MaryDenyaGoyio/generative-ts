import os
import json
import copy
import time
import yaml
from tqdm import trange, tqdm
from datetime import datetime
from typing import Dict, Any, Optional

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from .eval import plot_posterior, plot_sample

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _json_safe(obj):
    if isinstance(obj, torch.Tensor):
        if obj.dim() == 0:
            return obj.detach().cpu().item()
        return obj.detach().cpu().tolist()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.generic,)):
        return obj.item()
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


class GPPVAELogger:

    def __init__(self, save_dir: str, dataset_cfg: Optional[Dict[str, Any]]):
        self.log_path = os.path.join(save_dir, "gp_metrics.jsonl")
        self.dataset_cfg = dataset_cfg or {}
        if not os.path.exists(self.log_path):
            meta = {
                "type": "meta",
                "timestamp": datetime.now().isoformat(),
                "dataset_config": _json_safe(self.dataset_cfg)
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
            json.dump(_json_safe(data), f)
            f.write("\n")


def _build_run_name(timestamp: str, model_type: str, model_config: Dict[str, Any]) -> str:

    parts = [timestamp, model_type.upper()]
    if model_type.upper() == 'VRNN':
        # 1. std_Y
        std_Y = model_config.get('std_Y')
        if std_Y is None:   raise KeyError("std_Y is needed")
        parts.append(f"stdY{format(float(std_Y), 'g')}")

        # 2. lmbd
        lmbd = model_config.get('lmbd', 0)
        if float(lmbd) != 0.0:  parts.append(f"lmbd{format(float(lmbd), 'g')}")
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
        from .models.ls4 import LS4_ts, dict2attr
        model = LS4_ts(dict2attr(config['model'])).to(DEVICE)
    else:
        from .models.vrnn import VRNN_ts
        model = VRNN_ts(**config['model']).to(DEVICE)

    checkpoint = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(checkpoint, strict=False)

    if model_key == 'LS4':
        model.setup_rnn(mode='dense')

    return model, config


def train(model, train_config, save_path, model_name, dataset_path, n_eval=10, T_0_ratio = 1/4, start_epoch=0, all_losses=None):

    print("=" * 50)
    # ---------------- 0) beta VAE ----------------   
    beta = train_config.get('beta', 1.0)
    if beta != 1.0: print(f"[β-VAE] β = {beta} weight for KL")
    
    def apply_beta_to_kl_loss(loss_dict, beta):
        if beta == 1.0: return loss_dict
        modified_dict = loss_dict.copy()
        for key, value in loss_dict.items():
            if 'kl' in key.lower() or 'kld' in key.lower():
                if isinstance(value, torch.Tensor): modified_dict[key] = value * beta
                else:   modified_dict[key] = value * beta
        return modified_dict
    

    # ---------------- 1) load data ---------------- 

    samples_path = os.path.join(dataset_path, "outcome_Y.npy")
    if not os.path.exists(samples_path):    raise FileNotFoundError(f"Not found: {samples_path}")

    Y_N_full = np.load(samples_path)

    dataset_config = None
    config_path = os.path.join(dataset_path, "config.json")
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            dataset_config = json.load(f)
        print(f"[Data config]: N = {Y_N_full.shape[0]}, T = {Y_N_full.shape[1]}, D = {Y_N_full.shape[2]}")
    
    
    # ---------------- 2) train cfg ---------------- 
    num_sequences = train_config['num_sequences']
    if num_sequences > Y_N_full.shape[0]:
        print(f"Warning: N_train = {num_sequences} > N_data = {Y_N_full.shape[0]}. Using only N_data.")
        num_sequences = Y_N_full.shape[0]
    
    indices = np.random.choice(Y_N_full.shape[0], size=num_sequences, replace=False)
    Y_N = Y_N_full[indices]
    
    Y_N = torch.from_numpy(Y_N).float()  # (N, T, D)
    if Y_N.dim() == 2:  Y_N, D = Y_N.unsqueeze(-1), 1 # (N, T) -> (N, T, 1)
    else:   D = Y_N.shape[-1] # (N, T, D)
    
    N, T, D = Y_N.shape
    
    base_model_name = model_name.split('_')[0]

    loader = DataLoader(
        TensorDataset(Y_N),
        batch_size=train_config['batch_size'],
        shuffle=True,
        num_workers=32,
        pin_memory=True
    )
    
    optimizer = None
    if base_model_name != 'GPPVAE':
        optimizer = torch.optim.Adam(model.parameters(),
                                     lr=train_config['learning_rate'])

    # Load optimizer and scheduler state if resuming
    scheduler = None
    # Optimizer and scheduler setup (no resume state for simplicity)

    gpp_context = None
    if base_model_name == 'GPPVAE':
        from .models.gppvae import FaceDataset_ts

        gpp_dataset = FaceDataset_ts(Y_N)
        gpp_batch_size = train_config.get('batch_size', 64)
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
        N_seq, T_len = Y_N.shape[0], Y_N.shape[1]
        Dt = torch.arange(T_len, device=device).repeat(N_seq).long()
        Wt = torch.zeros_like(Dt)
        vae_lr = train_config.get('vae_learning_rate')
        if vae_lr is None and hasattr(model, "vae_lr"):
            vae_lr = model.vae_lr
        if vae_lr is None:
            vae_lr = train_config['learning_rate']

        gp_lr = train_config.get('gp_learning_rate')
        if gp_lr is None and hasattr(model, "gp_lr"):
            gp_lr = model.gp_lr
        if gp_lr is None:
            gp_lr = train_config['learning_rate']
        vae_optimizer = torch.optim.Adam(model.vae.parameters(), lr=vae_lr)
        gp_params = list(model.gp.parameters())
        gp_params.extend(p for p in model.vm.parameters() if p.requires_grad)
        gp_optimizer = torch.optim.Adam(gp_params, lr=gp_lr)
        gpp_context = {
            "ordered_loader": ordered_loader,
            "shuffled_loader": shuffled_loader,
            "Dt": Dt,
            "Wt": Wt,
            "vae_optimizer": vae_optimizer,
            "gp_optimizer": gp_optimizer,
        }

    gp_logger = GPPVAELogger(save_path, dataset_config) if base_model_name == 'GPPVAE' else None

    test_data = Y_N[0:1].numpy()  # (1, T, D)
    x_test = torch.from_numpy(test_data.squeeze(0)).float().to(DEVICE)  # (T, D)

    T, T_0 = x_test.shape[0], int(T * T_0_ratio)

    # For eval: prepare data arrays
    Y_test_eval = Y_N_full  # Full dataset for evaluation
    theta_test_eval = None
    if os.path.exists(os.path.join(dataset_path, "latent_theta.npy")):
        theta_test_eval = np.load(os.path.join(dataset_path, "latent_theta.npy"))
    config_eval = dataset_config
    
    
    # ---------------- 3) load model ----------------  
    if base_model_name == 'LS4':
        timepoints = torch.linspace(0.0, 1.0, T, device=DEVICE)
    
    print(f"[Model config]: {model_name}, num_params = {sum(p.numel() for p in model.parameters())}")
    print("=" * 50)


    # ================= 4) Training =================  
    
    # Load existing loss history if resuming, otherwise start empty
    if all_losses is None:
        all_losses = {}

    # Training loop: continue from start_epoch if resuming, 0 if new training
    actual_start = start_epoch if start_epoch > 0 else start_epoch

    # Resume: train from start_epoch+1 to n_epochs (not adding to existing)
    # New: train from 0 to n_epochs-1
    if start_epoch > 0:
        # Resume mode: train from start_epoch+1 to n_epochs
        total_epochs = train_config['n_epochs']
        actual_start = start_epoch + 1
        remaining_epochs = total_epochs - actual_start
        print(f"[RESUME] epoch {actual_start} to {total_epochs-1} ({remaining_epochs} remaining)")
    else:
        # New training: train from 0 to n_epochs-1
        total_epochs = train_config['n_epochs']
        actual_start = 0
        print(f"[NEW] epoch 0 to {total_epochs-1} (total {total_epochs})")
    
    def accumulate_losses(loss_dict, epoch_idx):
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

            if name not in all_losses:
                all_losses[name] = []
            while len(all_losses[name]) <= epoch_idx:
                all_losses[name].append(0.0)
            all_losses[name][epoch_idx] += value

    for epoch in trange(actual_start, total_epochs, desc=f"[{model_name}]", unit="epoch", initial=actual_start, total=total_epochs):
        start = time.time()
        
        model.train() # <-> eval

        loss_dict = {}
        if base_model_name == 'GPPVAE':
            num_batches = 1
            loss_dict, gp_payload = model.fit_epoch(
                gpp_context["ordered_loader"],
                gpp_context["shuffled_loader"],
                gpp_context["Dt"],
                gpp_context["Wt"],
                gpp_context["vae_optimizer"],
                gpp_context["gp_optimizer"],
                beta=beta,
            )
            accumulate_losses(loss_dict, epoch)
            if gp_logger:
                gp_logger.log_epoch(epoch, gp_payload)
        else:
            num_batches = len(loader)
            for batch_idx, (data,) in enumerate(loader):
                optimizer.zero_grad()

                # ---------------- 4-1) VRNN ----------------  
                # VRNN expects (T, B, D) - data is (B, T, D) format

                if base_model_name == 'VRNN':
                    data = data.to(DEVICE)  # (B, T, D)
                    data = data.transpose(0, 1)  # (B, T, D) -> (T, B, D)
                    loss_dict = model(data)
                    
                    loss_dict = apply_beta_to_kl_loss(loss_dict, beta)
                    
                    if 'total_loss' in loss_dict:
                        train_loss = loss_dict['total_loss']
                    else:
                        train_loss = sum(v for v in loss_dict.values() if isinstance(v, torch.Tensor))
                
                # ---------------- 4-2) LS4 ----------------
                # LS4 expects (B, T, D) - data is already in this format

                elif base_model_name == 'LS4':
                    data = data.to(DEVICE)  # (B, T, D)
                    masks = torch.ones_like(data, device=DEVICE)  # (B, T, D)

                    train_loss, loss_dict = model(data, timepoints, masks, plot=False, sum=True)

                    loss_dict = apply_beta_to_kl_loss(loss_dict, beta)

                    rollout_cfg = train_config.get('rollout') or {}
                    if rollout_cfg:
                        segs = rollout_cfg.get('segments', 4)
                        alpha = rollout_cfg.get('alpha', 1.0)
                        rollout_loss = model.rollout_nll(data, timepoints, segments=segs)
                        rollout_term = alpha * rollout_loss
                        loss_dict['rollout_loss'] = rollout_loss.detach()
                        loss_dict['rollout_loss_weighted'] = rollout_term.detach()
                        train_loss = train_loss + rollout_term

                # ---------------- 4-3) LatentODE ----------------
                # LatentODE expects batch_dict format - use existing compute_all_losses

                elif base_model_name == 'LatentODE':
                    data = data.to(DEVICE)  # (B, T, D)
                    batch_size, seq_len, x_dim = data.shape

                    timepoints = torch.linspace(0, 1, seq_len, device=DEVICE)

                    # Create explicit mask for latent_ode
                    masks = torch.ones_like(data, device=DEVICE)  # (B, T, D)

                    # LatentODE expects data with concatenated mask: [data, mask]
                    data_with_mask = torch.cat([data, masks], dim=-1)  # (B, T, 2*D)

                    # Follow exact latent_ode format with proper mask
                    batch_dict = {
                        "observed_data": data_with_mask,  # Data with concatenated mask
                        "observed_tp": timepoints,
                        "data_to_predict": data_with_mask,
                        "tp_to_predict": timepoints,
                        "observed_mask": masks,  # Original mask for likelihood computation
                        "mask_predicted_data": None,
                        "labels": None,
                        "mode": "interpolation"
                    }

                    loss_dict = model.compute_all_losses(batch_dict)

                    if 'loss' in loss_dict:
                        train_loss = loss_dict['loss']
                    elif 'likelihood' in loss_dict and 'kl_loss' in loss_dict:
                        train_loss = -loss_dict['likelihood'] + loss_dict['kl_loss']
                    else:
                        train_loss = sum(v for v in loss_dict.values() if isinstance(v, torch.Tensor))

                    loss_dict = apply_beta_to_kl_loss(loss_dict, beta)

                else:
                    raise ValueError(f"Unknown base_model_name: {base_model_name} (from model_name: {model_name})")
                
                train_loss.backward()
                
                # Grad clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                # NaN/Inf handling
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.data = torch.nan_to_num(
                            p.grad.data, nan=0.0, posinf=1e6, neginf=-1e6
                        )
                
                optimizer.step()
                

                # ---------------- 5-1) Loss logging ----------------
                accumulate_losses(loss_dict, epoch)
        
        elapsed = time.time() - start
        
        # Average the accumulated losses over number of batches
        for loss_name in all_losses:
            if len(all_losses[loss_name]) > epoch:
                all_losses[loss_name][epoch] /= num_batches



        # Log every recorded loss for transparency
        display_losses = []
        for loss_name, history in all_losses.items():
            if 'loss' not in loss_name:
                continue
            if len(history) <= epoch:
                continue
            display_losses.append(f"{loss_name}:{history[epoch]:.2f}")

        log_msg = f"[{epoch}/{total_epochs}] " + "\t".join(display_losses) + f"  epoch: {elapsed:.2f}s"
        tqdm.write(log_msg)
        
        
        # ---------------- 5-2) Model save ----------------  

        if epoch % n_eval == 0 or epoch == total_epochs - 1:
            tqdm.write(f"[{epoch // n_eval}/{total_epochs // n_eval}]", end=" | ")
            start = time.time()

            # Save comprehensive checkpoint including optimizer state
            if base_model_name == 'GPPVAE':
                optimizer_state = None
            else:
                optimizer_state = optimizer.state_dict() if optimizer is not None else None

            checkpoint_data = {
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer_state,
                'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                'epoch': epoch,
                'loss': all_losses.get('total_loss', [0])[-1] if all_losses else 0,
                'all_losses': all_losses,
                'timestamp': datetime.now().isoformat()
            }

            torch.save(checkpoint_data, os.path.join(save_path, f"model_{model_name}.pth"))

            # Also save loss history separately for easier access
            loss_history_path = os.path.join(save_path, "loss_history.json")
            with open(loss_history_path, 'w') as f:
                json.dump(all_losses, f, indent=2)
            
            # 5-2-1) Loss curve
            plot_loss(all_losses, save_path, model_name)
            
            # 5-2-2) Posterior plot
            posterior_save_path = os.path.join(save_path, "post")
            N_samples_plot = 1000 if epoch % 100 == 0 and epoch > 0 else 100
            plot_posterior(model, posterior_save_path, epoch, model_name=model_name,
                         dataset_path=dataset_path, Y_test=Y_test_eval, theta_test=theta_test_eval, config=config_eval, N_samples=N_samples_plot)

            # 5-2-3) Loss analysis
            analysis_save_path = os.path.join(save_path, "anl")
            plot_sample(model, analysis_save_path, epoch, model_name=model_name,
                       dataset_path=dataset_path, Y_test=Y_test_eval, config=config_eval)
            
            elapsed = time.time() - start
            tqdm.write(f"eval: {elapsed:.2f}s")

    # Final checkpoint already saved in evaluation blocks

    return model


def plot_loss(all_losses, save_path, model_name):
    """
    Plot loss curves in a clean 2x4 layout: Total, KL, NLL, Ent, then same for recent 100 epochs

    Args:
        all_losses: dictionary containing loss history
        save_path: directory to save the plot
        model_name: name of the model for filename
    """
    # Find available losses
    loss_keys = [k for k, v in all_losses.items() if v and len(v) > 0 and 'loss' in k]
    if not loss_keys:
        return


    # Define loss order and colors
    loss_order = ['kl_loss', 'kld_loss', 'nll_loss', 'ent_loss', 'rollout_loss_weighted', 'rollout_loss']
    colors = {'kl_loss': 'red', 'kld_loss': 'red', 'nll_loss': 'green',
              'ent_loss': 'blue', 'rollout_loss_weighted': 'purple', 'rollout_loss': 'purple'}
    titles = {'kl_loss': 'KL', 'kld_loss': 'KL', 'nll_loss': 'NLL',
              'ent_loss': 'Ent', 'rollout_loss_weighted': 'Rollout', 'rollout_loss': 'Rollout'}

    # Get available losses in order
    available_losses = []
    for loss_name in ['kld_loss', 'kl_loss']:
        if loss_name in loss_keys:
            available_losses.append(loss_name)
            break  # Only take first KL if both kl_loss and kld_loss exist

    for loss_name in ['nll_loss', 'ent_loss']:
        if loss_name in loss_keys:
            available_losses.append(loss_name)

    if 'rollout_loss_weighted' in loss_keys:
        available_losses.append('rollout_loss_weighted')
    elif 'rollout_loss' in loss_keys:
        available_losses.append('rollout_loss')

    ref_key = available_losses[0] if available_losses else loss_keys[0]
    recent_start = max(0, len(all_losses[ref_key]) - 100)

    # Create 2x5 subplot layout (Total + up to 4 individual losses)
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))

    # Row 0: All epochs
    # Col 0: Total (all losses combined)
    ax = axes[0, 0]
    for loss_name in available_losses:
        color = colors.get(loss_name, 'black')
        title = titles.get(loss_name, loss_name)
        ax.plot(all_losses[loss_name], color=color, label=title, linewidth=2)
    ax.set_xlabel('epoch')
    ax.set_ylabel('loss')
    ax.set_title('Total Loss - All Epochs')
    ax.legend()
    ax.grid(True)

    # Cols 1-4: Individual losses (up to 4 losses)
    for i, loss_name in enumerate(available_losses[:4]):
        ax = axes[0, i + 1]
        color = colors.get(loss_name, 'black')
        title = titles.get(loss_name, loss_name)
        ax.plot(all_losses[loss_name], color=color, linewidth=2)
        ax.set_xlabel('epoch')
        ax.set_ylabel('loss')
        ax.set_title(f'{title} Loss - All Epochs')
        ax.grid(True)

    # Turn off unused subplots in row 0
    for i in range(min(len(available_losses), 4) + 1, 5):
        axes[0, i].axis('off')

    # Row 1: Recent 100 epochs
    # Col 0: Total (recent)
    ax = axes[1, 0]
    for loss_name in available_losses:
        color = colors.get(loss_name, 'black')
        title = titles.get(loss_name, loss_name)
        recent_vals = all_losses[loss_name][recent_start:]
        ax.plot(range(recent_start, len(all_losses[loss_name])), recent_vals,
               color=color, label=title, linewidth=2)
    ax.set_xlabel('epoch')
    ax.set_ylabel('loss')
    ax.set_title('Total Loss - Recent 100 Epochs')
    ax.legend()
    ax.grid(True)

    # Cols 1-4: Individual losses (recent)
    for i, loss_name in enumerate(available_losses[:4]):
        ax = axes[1, i + 1]
        color = colors.get(loss_name, 'black')
        title = titles.get(loss_name, loss_name)
        recent_vals = all_losses[loss_name][recent_start:]
        ax.plot(range(recent_start, len(all_losses[loss_name])), recent_vals,
               color=color, linewidth=2)
        ax.set_xlabel('epoch')
        ax.set_ylabel('loss')
        ax.set_title(f'{title} Loss - Recent 100 Epochs')
        ax.grid(True)

    # Turn off unused subplots in row 1
    for i in range(min(len(available_losses), 4) + 1, 5):
        axes[1, i].axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(save_path, f"loss_{model_name}.png"))
    plt.close()


def train_model(config: Dict[str, Any]) -> nn.Module:


    # ---------------- 1) get config ----------------
    # Check if this is resume mode
    is_resume = config.get('resume', False)

    if is_resume:
        # Resume mode: use existing save_path and info
        save_path = config['resume_path']
        start_epoch = config['resume_epoch']

        # Ensure subdirectories exist
        os.makedirs(os.path.join(save_path, "anl"), exist_ok=True)
        os.makedirs(os.path.join(save_path, "post"), exist_ok=True)
    else:
        # New training mode: create descriptive timestamped directory
        timestamp = datetime.now().strftime("%y%m%d_%H%M%S")
        run_name = _build_run_name(timestamp, config['model_type'], config['model'])
        base_path = os.path.join("generative_ts/saves", run_name)
        save_path = base_path
        suffix = 1
        while os.path.exists(save_path):
            save_path = f"{base_path}_{suffix}"
            suffix += 1
        os.makedirs(save_path, exist_ok=True)
        os.makedirs(os.path.join(save_path, "anl"), exist_ok=True)
        os.makedirs(os.path.join(save_path, "post"), exist_ok=True)
        start_epoch = 0
        best_loss = float('inf')
    
    # 1-2) save config (exclude non-serializable resume data)
    config_to_save = {k: v for k, v in config.items() if not k.startswith('resume_') and k != 'loaded_model'}
    with open(os.path.join(save_path, "config.json"), 'w') as f:
        json.dump(config_to_save, f, indent=2)
    
    if 'model' in config and 'config_path' in config['model']:
        yaml_config_path = config['model']['config_path']
        if os.path.exists(yaml_config_path):
            import shutil
            shutil.copy2(yaml_config_path, os.path.join(save_path, "ls4_config.yaml"))
    
    # ---------------- 2) make model ----------------
    model_type = config['model_type']
    model_config = config['model']
    train_config = config['train']

    if is_resume:
        # Resume mode: Use already loaded model from config
        # print(f"from checkpoint")
        model = config['loaded_model']
    else:
        # New training mode: Create new model
        if model_type == 'VRNN':
            from .models.vrnn import VRNN_ts
            model = VRNN_ts(**model_config).to(DEVICE)

        elif model_type == 'LS4':
            from .models.ls4 import LS4_ts, dict2attr
            # Load LS4 config
            cfg_path = model_config.get('config_path', 'generative_ts/config/ls4_config.yaml')
            cfg_all = yaml.safe_load(open(cfg_path, "r", encoding="utf-8"))
            cfg_all = dict2attr(cfg_all)
            ls4_config = cfg_all.model

            # Modify config for our task
            ls4_config.n_labels = 1
            ls4_config.classifier = False

            model = LS4_ts(ls4_config).to(DEVICE)
            # Setup RNN for inference/generation
            model.setup_rnn(mode='dense')

        elif model_type == 'LatentODE':
            from .models.latent_ode import LatentODE_ts

            class Config:
                def __init__(self, **kwargs):
                    for k, v in kwargs.items():
                        setattr(self, k, v)

            model = LatentODE_ts(Config(**model_config)).to(DEVICE)

        elif model_type == 'GPPVAE':
            from .models.gppvae import GPPVAE_ts
            model = GPPVAE_ts(model_config).to(DEVICE)

        else:
            raise ValueError(f"Unknown model_type: {model_type}")

    # dataset_path is required (move outside of else block)
    dataset_path = config.get('dataset_path')
    if dataset_path is None:
        raise ValueError("dataset_path must be specified in config")
    
    if is_resume:
        all_losses = config.get('resume_losses', [])
        model = train(model, train_config, save_path, model_type, dataset_path,
                    start_epoch=start_epoch, all_losses=all_losses)
    else:
        model = train(model, train_config, save_path, model_type, dataset_path)

    print(f"Training completed! Results saved to: {save_path}")
    return model
