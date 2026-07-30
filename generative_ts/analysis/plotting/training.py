import os
import copy
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from generative_ts.infrastructure.datasets.generated import load_dataset


def _ensure_dir(path):
    if path:
        os.makedirs(path, exist_ok=True)


def _tight_layout():
    try:
        plt.tight_layout()
    except Exception:
        pass


def _save_fig(path):
    _ensure_dir(os.path.dirname(path))
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()


def _get_model_name(model, model_name):
    if model_name is not None:
        return model_name
    return model.__class__.__name__ if model is not None else "model"


def _get_device(model):
    if model is None:
        return 'cpu'
    try:
        return next(model.parameters()).device
    except StopIteration:
        return 'cpu'


def _std_from_data_cfg(data_cfg, default=1.0):
    if not isinstance(data_cfg, dict):
        return float(default)
    if 'sigma2_Y' in data_cfg:
        return float(np.sqrt(float(data_cfg['sigma2_Y'])))
    for key in ('std_Y', 'sigma_Y', 'sigma_y', 'std_y'):
        if key in data_cfg:
            return float(data_cfg[key])
    return float(default)


def _sigma_y_from_model_cfg(model, cfg, default=1.0):
    sigma_y = None
    if model is not None:
        if hasattr(model, 'sigma_y'):
            sigma_y = float(torch.as_tensor(model.sigma_y).detach().cpu().item())
        elif hasattr(model, 'vae') and hasattr(model.vae, 'sigma_y'):
            sigma_y = float(torch.as_tensor(model.vae.sigma_y).detach().cpu().item())
    if sigma_y is None:
        data_cfg = cfg.get('data', {}) if isinstance(cfg, dict) else {}
        sigma_y = _std_from_data_cfg(data_cfg, default=default)
    return float(sigma_y)


def _finite_range(values, fallback=(-3.0, 3.0)):
    arr = np.asarray(values).reshape(-1)
    finite = np.isfinite(arr)
    if np.any(finite):
        vmin = float(np.min(arr[finite]))
        vmax = float(np.max(arr[finite]))
    else:
        vmin, vmax = fallback
    if vmin == vmax:
        vmin -= 1.0
        vmax += 1.0
    return vmin, vmax


def _grid_from_values(values, fallback=(-3.0, 3.0), n=200):
    vmin, vmax = _finite_range(values, fallback=fallback)
    return np.linspace(vmin, vmax, n)


def _load_plot_data(dataset_path, Y_test, theta_test, t_test, config):
    data = load_dataset(dataset_path, Y_test, theta_test, t_test, config)
    return data, data.get('Y_test'), data.get('theta_test'), data.get('t_test'), data.get('config', {})


def _posterior_context(model, model_name, dataset_path, Y_test, theta_test, t_test, config, idx):
    model_name = _get_model_name(model, model_name)
    if hasattr(model, 'eval'):
        model.eval()

    data, Y_test, theta_test, t_test, _ = _load_plot_data(dataset_path, Y_test, theta_test, t_test, config)
    y_sample = Y_test[idx]
    theta_sample = theta_test[idx] if theta_test is not None else None
    t_sample = t_test[idx] if t_test is not None else np.arange(len(y_sample))
    T = len(y_sample)

    return model_name, data, Y_test, theta_test, t_test, y_sample, theta_sample, t_sample, T


def _plot_mean_band(ax, x, mean, band, label, band_label=None, color='k', band_color=None, alpha=0.3, linewidth=2):
    ax.plot(x, mean, color=color, linewidth=linewidth, label=label)
    fill_color = band_color if band_color is not None else color
    ax.fill_between(x, mean - band, mean + band, color=fill_color, alpha=alpha,
                    label=band_label if band_label is not None else None)


def _posterior_color(name):
    if name in ['vrnn', 'lode', 'ls4']:
        return 'r'
    if name in ['gp_data', 'ar1_data', 'gp_add_data', 'gp_rq_data']:
        return 'g'
    if name in ['gp', 'ar1', 'gp_model', 'ar1_model', 'gp_add', 'gp_add_model', 'gp_rq', 'gp_rq_model']:
        return 'b'
    if str(name).startswith('gp_tau') or str(name).startswith('gp_v'):
        return 'm'
    return 'b'


def _posterior_kind(name_or_path):
    s = str(name_or_path or "").lower().replace("_ts", "")
    if "gpvae_soft_blob" in s:
        return "gpvae_soft_blob"
    if "gp_rq" in s:
        return "gp_rq"
    if "gp_add" in s:
        return "gp_add"
    if "ar1" in s:
        return "ar1"
    if "gp" in s:
        return "gp"
    return s


def _posterior_label(kind):
    if kind == "gp_add":
        return "GP_ADD"
    if kind == "gp_rq":
        return "GP_RQ"
    return kind.upper()


def plot_loss(history, save_path, model_name):
    loss_keys = [k for k, v in history.items() if v and len(v) > 0 and 'loss' in k]
    if not loss_keys:
        return

    derived = dict(history)
    if 'loglik_loss' not in derived and 'nll_loss' in derived:
        derived['loglik_loss'] = derived['nll_loss']
    if 'elbo_loss' in derived:
        derived['neg_elbo_loss'] = [-v for v in derived['elbo_loss']]
    if 'loglik_loss' in derived and 'elbo_loss' in derived:
        n = min(len(derived['loglik_loss']), len(derived['elbo_loss']))
        derived['diff_loss'] = [
            derived['loglik_loss'][i] + derived['elbo_loss'][i] for i in range(n)
        ]

    loss_order = [
        'kl_loss', 'kld_loss', 'nll_loss', 'loglik_loss', 'neg_elbo_loss', 'diff_loss',
        'ent_loss', 'rollout_loss_weighted', 'rollout_loss'
    ]
    colors = {
        'kl_loss': 'red',
        'kld_loss': 'red',
        'nll_loss': 'green',
        'loglik_loss': 'gray',
        'neg_elbo_loss': 'orange',
        'diff_loss': 'brown',
        'ent_loss': 'blue',
        'ent_scaled_loss': 'teal',
        'rollout_loss_weighted': 'purple',
        'rollout_loss': 'purple'
    }
    titles = {
        'kl_loss': 'KL',
        'kld_loss': 'KL',
        'nll_loss': 'NLL',
        'loglik_loss': '-LL',
        'neg_elbo_loss': '-ELBO',
        'diff_loss': '(-LL) - (-ELBO)',
        'ent_loss': 'Ent',
        'ent_scaled_loss': 'lmbd*Ent',
        'rollout_loss_weighted': 'Rollout',
        'rollout_loss': 'Rollout'
    }

    available_losses = []
    for loss_name in ['kld_loss', 'kl_loss']:
        if loss_name in derived:
            available_losses.append(loss_name)
            break

    for loss_name in ['nll_loss', 'loglik_loss', 'neg_elbo_loss', 'diff_loss', 'ent_scaled_loss', 'ent_loss']:
        if loss_name in derived:
            if loss_name == 'ent_loss':
                continue
            available_losses.append(loss_name)

    if 'rollout_loss_weighted' in derived:
        available_losses.append('rollout_loss_weighted')
    elif 'rollout_loss' in derived:
        available_losses.append('rollout_loss')

    ref_key = available_losses[0] if available_losses else loss_keys[0]
    recent_start = max(0, len(derived[ref_key]) - 100)

    n_cols = max(2, 1 + len(available_losses))
    fig, axes = plt.subplots(2, n_cols, figsize=(4 * n_cols, 8))

    ax = axes[0, 0]
    for loss_name in available_losses:
        color = colors.get(loss_name, 'black')
        title = titles.get(loss_name, loss_name)
        ax.plot(derived[loss_name], color=color, label=title, linewidth=2)
    ax.set_xlabel('epoch')
    ax.set_ylabel('loss')
    ax.set_title('Total Loss - All Epochs')
    ax.legend()
    ax.grid(True)

    for i, loss_name in enumerate(available_losses):
        ax = axes[0, i + 1]
        color = colors.get(loss_name, 'black')
        title = titles.get(loss_name, loss_name)
        ax.plot(derived[loss_name], color=color, linewidth=2)
        ax.set_xlabel('epoch')
        ax.set_ylabel('loss')
        ax.set_title(f'{title} Loss - All Epochs')
        ax.grid(True)

    for i in range(1 + len(available_losses), n_cols):
        axes[0, i].axis('off')

    ax = axes[1, 0]
    for loss_name in available_losses:
        color = colors.get(loss_name, 'black')
        title = titles.get(loss_name, loss_name)
        recent_vals = derived[loss_name][recent_start:]
        ax.plot(range(recent_start, len(derived[loss_name])), recent_vals,
                color=color, label=title, linewidth=2)
    ax.set_xlabel('epoch')
    ax.set_ylabel('loss')
    ax.set_title('Total Loss - Recent 100 Epochs')
    ax.legend()
    ax.grid(True)

    for i, loss_name in enumerate(available_losses):
        ax = axes[1, i + 1]
        color = colors.get(loss_name, 'black')
        title = titles.get(loss_name, loss_name)
        recent_vals = derived[loss_name][recent_start:]
        ax.plot(range(recent_start, len(derived[loss_name])), recent_vals,
                color=color, linewidth=2)
        ax.set_xlabel('epoch')
        ax.set_ylabel('loss')
        ax.set_title(f'{title} Loss - Recent 100 Epochs')
        ax.grid(True)

    for i in range(1 + len(available_losses), n_cols):
        axes[1, i].axis('off')

    _tight_layout()
    _save_fig(os.path.join(save_path, f"loss_{model_name}.png"))


def plot_params(history, save_path, model_name):
    sigma_key = "decoder_sigma2_y" if "decoder_sigma2_y" in history else "decoder_sigma_y"
    sigma_label = r"$\sigma_Y^2$" if sigma_key == "decoder_sigma2_y" else r"$\sigma_y$"
    nu2_key = "kernel_nu2" if "kernel_nu2" in history else "kernel_v"
    nu2_label = r"$\nu^2$" if nu2_key == "kernel_nu2" else "v"
    if ("kernel_tau1" in history) or ("kernel_tau2" in history):
        keys = [
            ("kernel_tau1", r"$\tau_1$"),
            ("kernel_tau2", r"$\tau_2$"),
            (nu2_key, nu2_label),
            (sigma_key, sigma_label),
        ]
    elif "kernel_alpha" in history:
        keys = [
            ("kernel_length", r"$\tau$"),
            ("kernel_alpha", r"$\alpha$"),
            (nu2_key, nu2_label),
            (sigma_key, sigma_label),
        ]
    else:
        keys = [
            ("kernel_length", r"$\tau$"),
            (nu2_key, nu2_label),
            (sigma_key, sigma_label),
        ]
    if not any(k in history for k, _ in keys):
        return

    fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 4))
    if len(keys) == 1:
        axes = [axes]
    epochs = None
    for ax, (key, label) in zip(axes, keys):
        series = history.get(key)
        if not series:
            ax.axis('off')
            continue
        values = np.asarray(series, dtype=float)
        if epochs is None:
            epochs = np.arange(len(values))
        valid = np.isfinite(values)
        if not np.any(valid):
            ax.axis('off')
            continue
        ax.plot(epochs[valid], values[valid], linewidth=2)
        ax.set_xlabel('epoch')
        ax.set_ylabel('value')
        ax.set_title(label)
        ax.grid(True, alpha=0.3)

    fig.suptitle(f'Params - {model_name}')
    _tight_layout()
    _save_fig(os.path.join(save_path, f"params_{model_name}.png"))


def _plot_dec_Y_gv_theta(save_path, epoch, model=None, model_name=None, dataset_path=None,
                         Y_test=None, theta_test=None, config=None):
    """
    Plot mu(theta) against theta using the model decoder when available.
    """
    data, Y_test, theta_test, _, cfg = _load_plot_data(dataset_path, Y_test, theta_test, None, config)
    if theta_test is not None:
        theta_plot = _grid_from_values(np.asarray(theta_test).reshape(-1), n=200)
    else:
        theta_plot = _grid_from_values(np.asarray(Y_test).reshape(-1), n=200)

    mu_plot = None
    if model is not None and hasattr(model, 'vae') and hasattr(model.vae, 'decode'):
        theta_tensor = torch.tensor(theta_plot[:, None], dtype=torch.float32, device=_get_device(model))
        with torch.no_grad():
            mu_tensor = model.vae.decode(theta_tensor)
        mu_arr = mu_tensor.detach().cpu().numpy()
        if mu_arr.ndim == 1:
            mu_arr = mu_arr[:, None]
        mu_plot = mu_arr.reshape(-1, mu_arr.shape[-1])[:, 0]

    if mu_plot is None:
        mu_plot = theta_plot.copy()

    sigma_y = _sigma_y_from_model_cfg(model, cfg, default=1.0)

    plt.figure(figsize=(8, 6))
    plt.plot(theta_plot, mu_plot, 'k-', linewidth=2, label=r'$\mu(\theta)$')
    band = 2 * (sigma_y ** 2)
    plt.fill_between(theta_plot,
                     mu_plot - band,
                     mu_plot + band,
                     color='gray', alpha=0.3, label=r'$\pm 2\sigma_Y^2$')

    plt.xlabel(r'$\theta$')
    plt.ylabel(r'$Y$')
    title_name = _get_model_name(model, model_name)
    plt.title(f'Y|θ diagnostic - {title_name} (epoch {epoch})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    _tight_layout()
    outfile = os.path.join(save_path, f'dec_Y_gv_theta_{title_name}_{epoch}.png')
    _save_fig(outfile)


def _plot_enc_theta_gv_Y(save_path, epoch, model=None, model_name=None, dataset_path=None,
                         Y_test=None, theta_test=None, config=None, max_points=200000):
    """
    Plot theta (true) vs encoder mean mu_q(Y).
    """
    data, Y_test, _, _, cfg = _load_plot_data(dataset_path, Y_test, theta_test, None, config)
    Y_plot = _grid_from_values(np.asarray(Y_test).reshape(-1), n=200)

    mu_plot = None
    sigma_plot = None
    if model is not None and hasattr(model, "vae") and hasattr(model.vae, "encode"):
        y_tensor = torch.tensor(Y_plot[:, None, None], dtype=torch.float32, device=_get_device(model))
        with torch.no_grad():
            mu_q, std_q = model.vae.encode(y_tensor)
        mu_arr = mu_q.detach().cpu().numpy()
        std_arr = std_q.detach().cpu().numpy()
        mu_plot = mu_arr.reshape(-1, mu_arr.shape[-1])[:, 0]
        sigma_plot = std_arr.reshape(-1, std_arr.shape[-1])[:, 0]

    if mu_plot is None:
        mu_plot = Y_plot.copy()
        sigma_plot = np.full_like(mu_plot, _std_from_data_cfg(cfg.get('data', {}), default=1.0))

    plt.figure(figsize=(8, 6))
    plt.plot(Y_plot, mu_plot, 'k-', linewidth=2, label=r'$\mu_q(Y)$')
    band = 2 * (sigma_plot ** 2)
    plt.fill_between(Y_plot, mu_plot - band, mu_plot + band,
                     color='gray', alpha=0.3, label=r'$\pm 2\sigma_q(Y)^2$')

    plt.xlabel(r'$Y$')
    plt.ylabel(r'$\theta$')
    title_name = _get_model_name(model, model_name)
    plt.title(f'θ vs μ_q(Y) - {title_name} (epoch {epoch})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    _tight_layout()
    outfile = os.path.join(save_path, f'enc_theta_gv_Y_{title_name}_{epoch}.png')
    _save_fig(outfile)



def plot_vae(save_path, epoch, model=None, model_name=None, dataset_path=None,
             Y_test=None, theta_test=None, config=None):
    data, Y_test, theta_test, _, cfg = _load_plot_data(dataset_path, Y_test, theta_test, None, config)
    if theta_test is not None:
        theta_grid = _grid_from_values(np.asarray(theta_test).reshape(-1), n=200)
    else:
        theta_grid = _grid_from_values(np.asarray(Y_test).reshape(-1), n=200)
    y_grid = _grid_from_values(np.asarray(Y_test).reshape(-1), n=200)

    # decoder mu/sigma
    dec_mu = None
    sigma_y = None
    if model is not None and hasattr(model, 'vae') and hasattr(model.vae, 'decode'):
        theta_tensor = torch.tensor(theta_grid[:, None], dtype=torch.float32, device=_get_device(model))
        with torch.no_grad():
            mu_tensor = model.vae.decode(theta_tensor)
        mu_arr = mu_tensor.detach().cpu().numpy()
        if mu_arr.ndim == 1:
            mu_arr = mu_arr[:, None]
        dec_mu = mu_arr.reshape(-1, mu_arr.shape[-1])[:, 0]
    if dec_mu is None:
        dec_mu = theta_grid.copy()
    sigma_y = _sigma_y_from_model_cfg(model, cfg, default=1.0)

    # encoder mu/sigma
    enc_mu = None
    enc_sigma = None
    if model is not None and hasattr(model, "vae") and hasattr(model.vae, "encode"):
        y_tensor = torch.tensor(y_grid[:, None, None], dtype=torch.float32, device=_get_device(model))
        with torch.no_grad():
            mu_q, std_q = model.vae.encode(y_tensor)
        mu_arr = mu_q.detach().cpu().numpy()
        std_arr = std_q.detach().cpu().numpy()
        enc_mu = mu_arr.reshape(-1, mu_arr.shape[-1])[:, 0]
        enc_sigma = std_arr.reshape(-1, std_arr.shape[-1])[:, 0]
    if enc_mu is None:
        enc_mu = y_grid.copy()
    if enc_sigma is None:
        enc_sigma = np.full_like(enc_mu, _std_from_data_cfg(cfg.get('data', {}), default=1.0))

    title_name = _get_model_name(model, model_name)
    fig = plt.figure(figsize=(12, 6))
    gs = gridspec.GridSpec(2, 2, height_ratios=[3, 1], wspace=0.25, hspace=0.3)

    ax_dec = fig.add_subplot(gs[0, 0])
    ax_dec_s = fig.add_subplot(gs[1, 0], sharex=ax_dec)
    ax_enc = fig.add_subplot(gs[0, 1])
    ax_enc_s = fig.add_subplot(gs[1, 1], sharex=ax_enc)

    _plot_mean_band(ax_dec, theta_grid, dec_mu, 2 * (sigma_y ** 2),
                    label=r'$\mu(\theta)$', band_label=r'$\pm 2\sigma_Y^2$', color='k', band_color='gray', alpha=0.3)
    ax_dec.legend()
    ax_dec.set_title('dec')
    ax_dec.set_ylabel(r'$Y$')
    ax_dec.grid(True, alpha=0.3)
    ax_dec.legend()

    ax_dec_s.plot(theta_grid, np.full_like(theta_grid, sigma_y), color='black', linewidth=2)
    ax_dec_s.set_xlabel(r'$\theta$')
    ax_dec_s.set_ylabel(r'$\sigma_Y$')
    ax_dec_s.grid(True, alpha=0.3)

    _plot_mean_band(ax_enc, y_grid, enc_mu, 2 * (enc_sigma ** 2),
                    label=r'$\mu_q(Y)$', band_label=r'$\pm 2\sigma_q(Y)^2$', color='k', band_color='gray', alpha=0.3)
    ax_enc.legend()
    ax_enc.set_title('enc')
    ax_enc.set_ylabel(r'$\theta$')
    ax_enc.grid(True, alpha=0.3)
    ax_enc.legend()

    ax_enc_s.plot(y_grid, enc_sigma, color='black', linewidth=2)
    ax_enc_s.set_xlabel(r'$Y$')
    ax_enc_s.set_ylabel(r'$\sigma_q$')
    ax_enc_s.grid(True, alpha=0.3)

    fig.suptitle(f'VAE diagnostic - {title_name} (epoch {epoch})')
    _tight_layout()
    outfile = os.path.join(save_path, f'vae_{title_name}_{epoch}.png')
    _save_fig(outfile)


def plot_posterior(model, save_path, epoch, model_name=None, dataset_path=None, Y_test=None, theta_test=None, t_test=None, config=None, idx=0, ratio=0.5, mask=None, N_samples=100):
    posts = {}

    # -------------------
    # 0) Data
    if dataset_path is None and Y_test is None: raise ValueError("dataset_path 또는 Y_test가 필요합니다")
    model_name, data, Y_test, theta_test, t_test, y_sample, theta_sample, t_sample, T = _posterior_context(model, model_name, dataset_path, Y_test, theta_test, t_test, config, idx)
    if mask is not None:
        mask_arr = np.asarray(mask)
        t_0 = None
        M_idx = np.where(mask_arr)[0] if mask_arr.dtype == bool else mask_arr.astype(int)
    else:
        t_0 = int(ratio * T)
        M_idx = None
    # [LOG]
    print(f"Sample {idx}: T_data={T}, t_0={t_0 if t_0 is not None else f'masked |M|={len(M_idx)}'}, T={T}, N={N_samples}")

    model_type = _posterior_kind(model_name)
    model_key = f"{model_type}_model"
    model_label = _posterior_label(model_type)
    data_type = _posterior_kind(dataset_path) if dataset_path is not None else None
    data_key = f"{data_type}_data" if data_type else None
    data_label = _posterior_label(data_type) if data_type else "DATA"
    post_order = []

    with torch.no_grad():
        device = _get_device(model) if model.typ == 'learned' else 'cpu'
        mask_arg = M_idx if M_idx is not None else None
        y_input = y_sample[M_idx] if M_idx is not None else torch.tensor(y_sample[:t_0], dtype=torch.float32, device=device)
        if dataset_path is not None:
            config_path = Path(dataset_path) / 'config.json'
            data_model, data_model_name = (None, None)
            if data_type == 'ar1':
                from generative_ts.modeling.models.gp import AR1_ts
                data_model, data_model_name = AR1_ts(config_path=config_path), 'AR1'
            elif data_type == 'gp_add':
                from generative_ts.modeling.models.gp import GP_add_ts
                data_model, data_model_name = GP_add_ts(config_path=config_path), 'GP_ADD'
            elif data_type == 'gp_rq':
                from generative_ts.modeling.models.gp import GP_rq_ts
                data_model, data_model_name = GP_rq_ts(config_path=config_path), 'GP_RQ'
            elif data_type == 'gp':
                from generative_ts.modeling.models.gp import GP_ts
                data_model, data_model_name = GP_ts(config_path=config_path), 'GP'
            if data_model is not None:
                data_label = data_model_name.upper()
                y_dm = y_input if M_idx is not None else (y_input.squeeze() if y_input.dim() > 1 else y_input)
                posts[data_key] = data_model.posterior(y_dm, T, N=N_samples, mask=mask_arg)
                post_order.append(data_key)

        # 0-2) Model
        y_model_input = (y_input if M_idx is not None else (y_input.squeeze() if y_input.dim() > 1 else y_input)) if model.typ == 'data' else (y_input.unsqueeze(-1).unsqueeze(1) if y_input.dim() == 1 else y_input.unsqueeze(1) if y_input.dim() == 2 else y_input)
        y_model_input = torch.tensor(y_model_input, dtype=torch.float32, device=device) if isinstance(y_model_input, np.ndarray) else y_model_input
        posts[model_key] = model.posterior(y_model_input, T, N=N_samples, mask=mask_arg)
        post_order.append(model_key)


    # ============================
    # 1) Plot
    def _plot_latent(samples_key, mean_key, std_key, label_target, ylabel, fname_tag, ax=None, save=True):
        if ax is None: plt.figure(figsize=(12, 6))
        ax = ax or plt.gca()
        time_T = np.arange(T)

        # Masked ranges & true θ, observed Y
        true_arr = theta_sample.squeeze() if theta_sample is not None else None
        if M_idx is not None:
            (mask_bool := np.zeros(T, dtype=bool))[M_idx] = True
            diff = np.diff(np.concatenate([[0], mask_bool.astype(int), [0]]))
            starts, ends = np.where(diff == 1)[0], np.where(diff == -1)[0]
            for start, end in zip(starts, ends):
                ax.axvspan(start-0.5, end-0.5, alpha=0.25, color='lightgray', zorder=0)
                if true_arr is not None: ax.plot(np.arange(start, end), true_arr[start:end], c='cyan', linewidth=1.5, label=f'$\\theta_{{1:T}}$ (true)' if start == starts[0] else None, alpha=0.7, zorder=1)
            ax.scatter(M_idx, y_sample[M_idx].squeeze(), c='blue', s=16, label=f'$Y_M$ (observed)', alpha=0.7, zorder=1)
        # Truncated range & true θ, observed Y
        else:
            ax.axvline(x=t_0, color='black', linestyle='--', alpha=0.7, linewidth=1.5, label=f'(t={t_0})')
            if true_arr is not None and t_0 is not None and t_0 > 0: ax.plot(np.arange(t_0), true_arr[:t_0].squeeze(), c='cyan', linewidth=1.5, label=f'$\\theta_{{\\leq T_0}}$ (true)', alpha=0.7, zorder=1)
            ax.scatter(np.arange(t_0), y_sample[:t_0].squeeze(), c='blue', s=16, label=f'$Y_{{\\leq T_0}}$ (observed)', alpha=0.7, zorder=1)

        # -------------------
        # 1-1) Posterior
        ordered_names = [n for n in post_order if n in posts] + [n for n in posts if n not in post_order]
        for name in ordered_names:
            post = posts[name]
            
            # θ, μ_p(θ), Y
            samples = np.asarray(post.get(samples_key)) if post.get(samples_key) is not None else None
            if samples is None: continue

            # base model
            c, is_data = _posterior_color(name), name == data_key
            line_z, fill_z = ((2, 1) if is_data else (4, 3))

            # *******************
            # plot samples
            # *******************
            for i in range(min(10, N_samples)): ax.plot(time_T, samples[i].squeeze(), color=c, alpha=0.2, linewidth=0.8, zorder=line_z)
            if N_samples > 0: ax.plot([], [], color=c, alpha=0.2, linewidth=0.8, label=f'{name.upper()}: ${label_target} | {"Y_M" if M_idx is not None else "Y_{\\leq T_0}"}$ ($N={min(10, N_samples)}$)')

            mean_arr = np.asarray(post.get(mean_key)) if post.get(mean_key) is not None else samples.mean(axis=0)
            std_arr = np.asarray(post.get(std_key)) if post.get(std_key) is not None else samples.std(axis=0, ddof=0)
            mean_traj, std_traj = mean_arr.reshape(mean_arr.shape[0], -1).mean(axis=1), std_arr.reshape(std_arr.shape[0], -1).mean(axis=1)
            # *******************
            # plot mean and std
            # *******************
            ax.plot(time_T, mean_traj, color=c, linestyle='-', linewidth=2, label=f'{name.upper()}: $\\mathrm{{E}}[{label_target} | {"Y_M" if M_idx is not None else "Y_{\\leq T_0}"}]$', zorder=line_z+0.5)
            if samples_key == 'x_samples' and post.get('x_sigma') is not None:
                sig = np.asarray(post.get('x_sigma')).squeeze()
                sig = np.full_like(mean_traj, float(sig)) if sig.ndim == 0 else (sig.reshape(sig.shape[0], -1).mean(axis=1) if sig.ndim > 1 else sig)
                inner = np.sqrt(np.maximum(std_traj ** 2 - sig ** 2, 0.0))
                ax.fill_between(time_T, mean_traj - 2 * std_traj, mean_traj + 2 * std_traj, alpha=0.15, color=c, label=f'{name.upper()}: $P({label_target} | {"Y_M" if M_idx is not None else "Y_{\\leq T_0}"})$', zorder=fill_z)
                ax.fill_between(time_T, mean_traj - 2 * inner, mean_traj + 2 * inner, alpha=0.35, color=c, zorder=fill_z+0.1)
            else:
                ax.fill_between(time_T, mean_traj - 2 * std_traj, mean_traj + 2 * std_traj, alpha=0.3, color=c, label=f'{name.upper()}: $P({label_target} | {"Y_M" if M_idx is not None else "Y_{\\leq T_0}"})$', zorder=fill_z)

        ax.set_xlabel('Time')
        ax.set_ylabel(ylabel)
        ax.set_title(f'{fname_tag} plot_{model_name}_{epoch}_{N_samples}samples')
        ax.legend()
        ax.grid(True, alpha=0.3)
        if save:
            _tight_layout()
            _save_fig(os.path.join(save_path, f'{fname_tag}_{model_name}_{epoch}_{N_samples}samples.png'))

    def _to_traj(arr):
        if arr is None: return None
        arr = np.asarray(arr)
        if arr.ndim == 0: return np.full(T, float(arr))
        if arr.ndim == 1: return arr
        return arr.reshape(arr.shape[0], -1).mean(axis=1)

    def _plot_sigma(ax, ax_fill=None):
        time_T = np.arange(T)
        if M_idx is not None:
            (mask_bool := np.zeros(T, dtype=bool))[M_idx] = True
            diff = np.diff(np.concatenate([[0], mask_bool.astype(int), [0]]))
            starts, ends = np.where(diff == 1)[0], np.where(diff == -1)[0]
            for start, end in zip(starts, ends): ax.axvspan(start-0.5, end-0.5, alpha=0.25, color='lightgray', zorder=0)
        else:
            ax.axvline(x=t_0, color='black', linestyle='--', alpha=0.7, linewidth=1.5)

        data_post = posts.get(data_key) if data_key is not None else None
        model_post = posts.get(model_key)

        data_sigma2 = _to_traj(np.asarray(data_post.get('x_sigma')) ** 2) if data_post is not None and data_post.get('x_sigma') is not None else None
        model_sigma2 = _to_traj(np.asarray(model_post.get('x_sigma')) ** 2) if model_post is not None and model_post.get('x_sigma') is not None else None

        data_latent_var = None
        if data_post is not None:
            data_latent_var = _to_traj(np.asarray(data_post.get('z_std')) ** 2) if data_post.get('z_std') is not None else (_to_traj(np.asarray(data_post.get('mu_std')) ** 2) if data_post.get('mu_std') is not None else None)
        model_latent_var = None
        if model_post is not None:
            model_latent_var = _to_traj(np.asarray(model_post.get('z_std')) ** 2) if model_post.get('z_std') is not None else (_to_traj(np.asarray(model_post.get('mu_std')) ** 2) if model_post.get('mu_std') is not None else None)

        cond_tex = r"Y_M" if M_idx is not None else r"Y_{\leq T_0}"
        if data_sigma2 is not None: ax.plot(time_T, data_sigma2, color='g', alpha=0.35, linewidth=1.5, label=rf'{data_label}: $\sigma_Y^2$')
        if model_sigma2 is not None: ax.plot(time_T, model_sigma2, color='b', alpha=0.35, linewidth=1.5, label=rf'{model_label}: $\sigma_Y^2$')
        if data_latent_var is not None: ax.plot(time_T, data_latent_var, color='g', alpha=0.9, linewidth=2, label=rf'{data_label}: $\mathrm{{Var}}(\theta_{{\leq T}}\mid {cond_tex})$')
        if model_latent_var is not None: ax.plot(time_T, model_latent_var, color='b', alpha=0.9, linewidth=2, label=rf'{model_label}: $\mathrm{{Var}}(\theta_{{\leq T}}\mid {cond_tex})$')

        ax.set_ylabel(r'$\sigma^2$')
        ax.grid(True, alpha=0.3)
        ax.legend()

        if ax_fill is None: return
        # combined uncertainty fill
        ax_fill.grid(True, alpha=0.3)
        ax_fill.set_ylabel('var')
        if M_idx is not None:
            (mask_bool := np.zeros(T, dtype=bool))[M_idx] = True
            diff = np.diff(np.concatenate([[0], mask_bool.astype(int), [0]]))
            starts, ends = np.where(diff == 1)[0], np.where(diff == -1)[0]
            for start, end in zip(starts, ends): ax_fill.axvspan(start-0.5, end-0.5, alpha=0.25, color='lightgray', zorder=0)
        else:
            ax_fill.axvline(x=t_0, color='black', linestyle='--', alpha=0.7, linewidth=1.5)

        if data_latent_var is not None:
            base = np.maximum(data_latent_var, 0.0)
            add = np.maximum(data_sigma2, 0.0) if data_sigma2 is not None else 0.0
            ax_fill.fill_between(time_T, 0, base, color='g', alpha=0.35, label=rf'{data_label}: $\mathrm{{Var}}(Y_{{\leq T}}\mid {cond_tex})$')
            ax_fill.fill_between(time_T, base, base + add, color='g', alpha=0.15)
        if model_latent_var is not None:
            base = np.maximum(model_latent_var, 0.0)
            add = np.maximum(model_sigma2, 0.0) if model_sigma2 is not None else 0.0
            ax_fill.fill_between(time_T, 0, base, color='b', alpha=0.35, label=rf'{model_label}: $\mathrm{{Var}}(Y_{{\leq T}}\mid {cond_tex})$')
            ax_fill.fill_between(time_T, base, base + add, color='b', alpha=0.15)
        ax_fill.legend()

    fig, axes = plt.subplots(5, 1, figsize=(12, 14), sharex=True, gridspec_kw={'height_ratios': [3, 3, 3, 1, 1]})
    _plot_latent('z_samples', 'z_mean', 'z_std', r"\theta_{1:T}", 'Latent State', 'latent_posterior', ax=axes[0], save=False)
    _plot_latent('mu_samples', 'mean_samples', 'mu_std', r"\mu_p(\theta)_{1:T}", 'Decoder Mean', 'mu_posterior', ax=axes[1], save=False)
    _plot_latent('x_samples', None, None, r"Y_{\leq T}", 'Observation', 'posteriorY', ax=axes[2], save=False)
    _plot_sigma(axes[3], ax_fill=axes[4])
    _tight_layout()
    _save_fig(os.path.join(save_path, f'posterior_grid_{model_name}_{epoch}_{N_samples}samples.png'))


def plot_pr_inf(model, save_path, epoch, model_name=None, dataset_path=None, Y_test=None, theta_test=None, t_test=None, config=None, sample_idx=None):
    """
    Plot sample diagnostic: θ_t | Y_{≤t} (inference) vs θ_t | θ_{<t} (prior)
    Shows KL divergence and NLL trajectories.
    """
    if hasattr(model, 'eval'):
        model.eval()

    # Get model name
    model_name = _get_model_name(model, model_name)

    # Skip GPPVAE variants (not RNN-based, requires different analysis)
    name_norm = model_name.replace("_", "").replace("-", "").upper()
    if "GPPVAE" in name_norm:
        return

    # Load test data - create test data if not provided
    data, Y_test, _, _, _ = _load_plot_data(dataset_path, Y_test, theta_test, t_test, config)

    # Get sigma_Y from dataset config
    if 'config' in data and 'data' in data['config']:
        sigma_Y = _std_from_data_cfg(data['config']['data'], default=0.01)
    elif hasattr(model, 'sigma_Y'):
        sigma_Y = model.sigma_Y
    elif hasattr(model, 'log_std_y'):
        sigma_Y = torch.exp(model.log_std_y).item()
    else:
        sigma_Y = 0.01  # fallback

    # Select sample
    if sample_idx is not None:
        idx = min(sample_idx, len(Y_test) - 1)
    else:
        idx = 0

    Y_sample = Y_test[idx]
    T = len(Y_sample)


    # Silently process model analysis

    # Skip detailed sample plot for lightweight wrappers without forward()
    if model.typ == 'learned' and not getattr(model, 'supports_forward', True):
        print(f"{model_name} has no forward() implementation; skipping sample plot.")
        return

    # Convert to tensor
    device = _get_device(model) if model.typ == 'learned' else 'cpu'
    Y_test_np = np.array(Y_sample)
    Y_tensor = torch.tensor(Y_test_np, dtype=torch.float32, device=device)

    # Extract inference and prior trajectories
    with torch.no_grad():
        if hasattr(model, 'compute_elbo_terms'):
            # GP_ts model - use actual ELBO computation

            nll_trajectory, kl_trajectory, theta_values = model.compute_elbo_terms(Y_tensor, return_trajectory=True)

            # Inference trajectory: θ_t | Y_{≤t}
            inference_means = theta_values.squeeze()
            inference_stds = np.full_like(inference_means, sigma_Y)

            # Prior trajectory: θ_t | θ_{<t}
            prior_means = np.zeros(T)
            prior_stds = np.zeros(T)

            for t in range(T):
                if t == 0:
                    prior_means[t] = model.theta_fixed
                    prior_stds[t] = np.sqrt(model.v)
                else:
                    theta_past = theta_values[:t]
                    prior_mean, prior_var = model.prior(theta_past, t)
                    prior_means[t] = prior_mean
                    prior_stds[t] = np.sqrt(prior_var)

            # Decoder sigma (observation noise)
            decoder_stds = np.full(T, sigma_Y)

            kl_losses = kl_trajectory
            nll_losses = nll_trajectory

        elif 'LS4' in model_name:
            # LS4 model - use actual forward pass to get all values

            # Prepare input
            x_input = Y_tensor.unsqueeze(0).unsqueeze(-1)  # (1, T, 1)
            t_vec = torch.arange(T, dtype=torch.float32, device=device)
            masks = torch.ones(1, T, 1, device=device)

            try:
                # Get encoder and decoder results separately
                z_post, z_post_mean, z_post_std = model.encoder.encode(x_input, t_vec, use_forward=True)
                dec_mean, dec_std, z_prior_mean, z_prior_std = model.decoder(x_input, t_vec, z_post)

                # Trajectories:
                inference_means = z_post_mean.squeeze().cpu().numpy()
                inference_stds = z_post_std.squeeze().cpu().numpy()
                prior_means = z_prior_mean.squeeze().cpu().numpy()
                prior_stds = z_prior_std.squeeze().cpu().numpy()

                # Decoder sigma (for sigma comparison plot)
                if hasattr(model, 'decoder') and hasattr(model.decoder, 'log_sigma'):
                    decoder_sigma = torch.exp(model.decoder.log_sigma).item()
                    decoder_stds = np.full(T, decoder_sigma)
                else:
                    decoder_stds = dec_std.squeeze().cpu().numpy()

                # Compute step-by-step losses manually
                kl_losses = []
                nll_losses = []

                for t in range(T):
                    # KL loss at time t
                    kl_t = model._kld_gauss(
                        z_post_mean[:, t:t+1], z_post_std[:, t:t+1],
                        z_prior_mean[:, t:t+1], z_prior_std[:, t:t+1],
                        masks[:, t:t+1], sum=False
                    ).squeeze().cpu().numpy()
                    kl_losses.append(kl_t)

                    # NLL loss at time t
                    nll_t = model._nll_gauss(
                        dec_mean[:, t:t+1], dec_std,
                        x_input[:, t:t+1],
                        masks[:, t:t+1], sum=False
                    ).squeeze().cpu().numpy()
                    nll_losses.append(nll_t)

                kl_losses = np.array(kl_losses)
                nll_losses = np.array(nll_losses)

            except Exception as e:
                print(f"LS4 forward pass failed: {e}")
                import traceback
                traceback.print_exc()
                # Fallback
                inference_means = Y_test_np
                inference_stds = np.full(T, sigma_Y)
                prior_means = np.zeros(T)
                prior_stds = np.ones(T)
                decoder_stds = np.full(T, sigma_Y)
                kl_losses = np.zeros(T)
                nll_losses = np.full(T, 10)

        elif 'LatentODE' in model_name:
            # LatentODE-specific step-by-step processing
            pass  # Using LatentODE step-by-step analysis

            try:
                # Prepare data with mask (LatentODE expects data+mask concatenated)
                x_data = Y_tensor.unsqueeze(0).unsqueeze(-1)  # (1, T, 1)
                mask_data = torch.ones_like(x_data)  # (1, T, 1)
                x_with_mask = torch.cat([x_data, mask_data], dim=-1)  # (1, T, 2)
                time_points = torch.linspace(0, 1, T, device=device)

                # Compute global KL once: KL(q(z_0|x_{1:T}) || p(z_0))
                z0_mu_full, z0_std_full = model.encoder_z0(x_with_mask, time_points, run_backwards=True)
                prior_z0_mu = torch.zeros_like(z0_mu_full)
                prior_z0_std = torch.ones_like(z0_std_full)

                from torch.distributions import Normal, kl_divergence
                q_z0_full = Normal(z0_mu_full, z0_std_full)
                p_z0_full = Normal(prior_z0_mu, prior_z0_std)
                total_kl = kl_divergence(q_z0_full, p_z0_full).mean().item()

                # Sample z_0 from full posterior for trajectory generation
                z0_sample = z0_mu_full + z0_std_full * torch.randn_like(z0_std_full)

                # Generate full trajectory z_1, ..., z_T from z_0
                sol_z = model.diffeq_solver(z0_sample, time_points)  # (1, 1, T, latent_dim)

                # Initialize arrays
                inference_means = np.zeros(T)
                inference_stds = np.zeros(T)
                prior_means = np.zeros(T)
                prior_stds = np.zeros(T)
                nll_losses = np.zeros(T)

                # KL is constant across time (global nature of LatentODE)
                kl_losses = np.full(T, total_kl / T)  # Distribute total KL evenly

                # Compute NLL for each timestep
                for t in range(T):
                    # Extract z_t
                    z_t = sol_z[0, 0, t, :]  # (latent_dim,)

                    # Visualization: inference shows z_t projected to x space
                    inference_means[t] = z_t[:model.x_dim].mean().item()
                    inference_stds[t] = z0_std_full.mean().item()

                    # Prior: z_0 prior projected through ODE to time t
                    prior_z0_sample = torch.randn_like(z0_sample)  # Sample from N(0,1)
                    prior_sol = model.diffeq_solver(prior_z0_sample, time_points[:t+1])
                    prior_z_t = prior_sol[0, 0, -1, :]  # Last timestep
                    prior_means[t] = prior_z_t[:model.x_dim].mean().item()
                    prior_stds[t] = 1.0  # Prior std

                    # NLL: -log p(x_t | z_t) using custom decoder p(x_t | z_t) = N(z_t[:x_dim], std_Y^2)
                    x_t_pred = z_t[:model.x_dim]  # First x_dim dimensions as mean
                    x_t_true = Y_tensor[t]  # Current observation

                    # Gaussian NLL: -log N(x_true | x_pred, std_Y^2)
                    obsrv_std = torch.exp(model.log_obsrv_std).item()
                    nll_t = 0.5 * ((x_t_true - x_t_pred) / obsrv_std) ** 2
                    nll_t += 0.5 * np.log(2 * np.pi * obsrv_std ** 2)
                    nll_losses[t] = nll_t.item()

                # Decoder sigma (learnable for LatentODE)
                decoder_stds = np.full(T, torch.exp(model.log_obsrv_std).item())

                pass  # LatentODE step-by-step analysis completed silently

            except Exception as e:
                print(f"LatentODE step-by-step analysis failed: {e}")
                import traceback
                traceback.print_exc()
                # Fallback
                inference_means = Y_test_np
                inference_stds = np.full(T, sigma_Y)
                prior_means = np.zeros(T)
                prior_stds = np.ones(T)
                decoder_stds = np.full(T, sigma_Y)
                kl_losses = np.zeros(T)
                nll_losses = np.full(T, 10)

        else:
            # Default fallback: use observed Y as inference
            inference_means = Y_test_np
            inference_stds = np.full(T, sigma_Y)
            prior_means = np.zeros(T)
            prior_stds = np.ones(T)
            decoder_stds = np.full(T, sigma_Y)
            kl_losses = np.zeros(T)
            nll_losses = np.full(T, 10)

    # Plot inference vs prior + losses
    fig = plt.figure(figsize=(14, 8))
    gs = gridspec.GridSpec(2, 2, height_ratios=[3, 1])

    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(inference_means, label='Inference mean', color='blue')
    ax1.fill_between(np.arange(T), inference_means - 2 * inference_stds, inference_means + 2 * inference_stds,
                     alpha=0.2, color='blue', label='Inference ±2σ')
    ax1.plot(prior_means, label='Prior mean', color='red')
    ax1.fill_between(np.arange(T), prior_means - 2 * prior_stds, prior_means + 2 * prior_stds,
                     alpha=0.2, color='red', label='Prior ±2σ')
    ax1.set_title(f'Inference vs Prior - {model_name}')
    ax1.set_xlabel('Time')
    ax1.set_ylabel('Latent state')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(nll_losses, color='green')
    ax2.set_title('NLL Loss')
    ax2.set_xlabel('Time')
    ax2.set_ylabel('NLL')
    ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(kl_losses, color='purple')
    ax3.set_title('KL Loss')
    ax3.set_xlabel('Time')
    ax3.set_ylabel('KL')
    ax3.grid(True, alpha=0.3)

    _tight_layout()
    save_file = os.path.join(save_path, f'pr_inf_{model_name}_{epoch}.png')
    _save_fig(save_file)
