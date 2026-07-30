import json
import os
import time
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import torch
from tqdm import trange, tqdm

from ..utils import prepare_train_data, prepare_eval_data
from .optim import run_epoch, build_optimizer, build_gpp_context
from ..logging import (
    GPPVAELogger,
    accumulate_losses,
    average_losses,
    gp_update_history,
    update_param_history,
    write_param_history,
    format_display,
)
from ..diagnostics import NO_TRAINING_DIAGNOSTICS, TrainingDiagnostics
from ..utils import DEVICE
from ..gp_hyper import gp as gp_mod
from ..gp_hyper import gp_add as gp_add_mod
from ..gp_hyper import gp_rq as gp_rq_mod


def _skip_standard_series_plots(Y_test_eval) -> bool:
    if Y_test_eval is None:
        return False
    arr = np.asarray(Y_test_eval)
    return bool(arr.ndim >= 3 and arr.shape[-1] != 1)


def train(
    model,
    train_config,
    save_path,
    model_name,
    dataset_path,
    n_eval=1,
    T_0_ratio=1/4,
    start_epoch=0,
    history=None,
    diagnostics: TrainingDiagnostics = NO_TRAINING_DIAGNOSTICS,
):

    # 0-1) beta VAE [LOG]
    print("=" * 50)
    if (beta := train_config.get('beta', 1.0)) != 1.0: print(f"[β-VAE] β = {beta} weight for KL")

    # ============================
    # 1-1) Data
    data_pack = prepare_train_data(dataset_path, train_config)
    Y_N, Y_N_full, T, dataset_config = data_pack['Y_N'], data_pack['Y_N_full'], data_pack['T'], data_pack['dataset_config']
    Y_test_eval, theta_test_eval, config_eval = prepare_eval_data(dataset_path, Y_N_full, dataset_config)
    loader = data_pack['loader']

    # -------------------
    # 1-2) Opt, Model
    optimizer = build_optimizer(model, model_name, train_config)

    # [LOG]
    print(f"[MODEL]: {model_name}, # params = {sum(p.numel() for p in model.parameters())}")
    print("=" * 50)

    # GPPVAE specific
    gpp_context = None
    if model_name == 'GPPVAE':
        gpp_context = build_gpp_context(model, Y_N, train_config)

    gp_logger = GPPVAELogger(save_path, dataset_config) if model_name == 'GPPVAE' else None

    # LS4 specific
    if model_name == 'LS4':
        timepoints = torch.linspace(0.0, 1.0, T, device=DEVICE)
    else:
        timepoints = None



    # ============================
    # 2-0) Before
    if history is None: history = {}

    if start_epoch > 0:
        total_epochs = train_config['n_epochs']
        actual_start = start_epoch + 1
        remaining_epochs = total_epochs - actual_start
        # [LOG]
        print(f"[RESUME] epoch {actual_start} to {total_epochs-1} ({remaining_epochs} remaining)")
    else:
        total_epochs = train_config['n_epochs']
        actual_start = 0
        # [LOG]
        print(f"[NEW] epoch 0 to {total_epochs-1} (total {total_epochs})")

    if actual_start == 0:
        run_pre_epoch_plots(
            model,
            model_name,
            dataset_path,
            save_path,
            Y_test_eval,
            theta_test_eval,
            config_eval,
            model_name,
            diagnostics,
        )

    # -------------------
    # 2-1) Train
    for epoch in trange(actual_start, total_epochs, desc=f"[{model_name}]", unit="epoch", initial=actual_start, total=total_epochs):
        start = time.time()
        model.train()

        # 2-1-1) Loss
        loss_dicts, num_batches, gp_payload = run_epoch(
            model,
            model_name,
            loader,
            optimizer,
            train_config,
            timepoints,
            beta,
            gpp_context,
            epoch,
        )

        for loss_dict in loss_dicts:
            accumulate_losses(history, loss_dict, epoch)

        average_losses(history, epoch, num_batches)
        update_param_history(history, model, epoch)
        write_param_history(history, save_path)
        display_losses, hyper_msg = format_display(history, epoch, model)
        
        elapsed = time.time() - start

        
        # 2-1-2) Log
        # [LOG]
        if gp_payload and gp_logger:
            gp_logger.log_epoch(epoch, gp_payload)

        log_msg = f"[{epoch}/{total_epochs}] " + "\t".join(display_losses) + hyper_msg + f"  epoch: {elapsed:.2f}s"
        tqdm.write(log_msg)

        # [PLOT]
        diagnostics.plot_loss(history, save_path, model_name)
        diagnostics.plot_params(history, save_path, model_name)

        # 2-1-2) Deep Log
        if epoch % n_eval == 0 or epoch == total_epochs - 1:
            # [LOG]
            tqdm.write(f"[{epoch // n_eval}/{total_epochs // n_eval}]", end=" | ")
            start = time.time()

            checkpoint_data = {
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': None if model_name == 'GPPVAE' else (optimizer.state_dict() if optimizer is not None else None),
                'epoch': epoch,
                'loss': history.get('total_loss', [0])[-1] if history else 0,
                'history': history,
                'all_losses': history,
                'timestamp': datetime.now().isoformat()
            }
            torch.save(checkpoint_data, os.path.join(save_path, f"model_{model_name}.pth"))

            history_path = os.path.join(save_path, "history.json")
            with open(history_path, 'w') as f:  json.dump(history, f, indent=2)

            # [PLOT]
            N_samples_plot = 1000 if epoch % 100 == 0 and epoch > 0 else 100
            run_eval_plots(
                model,
                model_name,
                dataset_path,
                save_path,
                epoch,
                Y_test_eval,
                theta_test_eval,
                config_eval,
                model_name,
                N_samples_plot,
                diagnostics,
            )

            elapsed = time.time() - start
            tqdm.write(f"eval: {elapsed:.2f}s")

    return model


def train_gp(
    train_config,
    save_path,
    dataset_path,
    diagnostics: TrainingDiagnostics = NO_TRAINING_DIAGNOSTICS,
):
    if DEVICE.type != "cuda":
        print("[GP] CUDA not available (or forced off): running on CPU.")

    # -------------------
    # 1-1) Data, Opt, Model
    data_dir, data_cfg, Y, N, T, sigma_f, mean = gp_mod._gp_load_data(dataset_path, train_config)
    init = SimpleNamespace(**gp_mod._gp_init_params(train_config, data_cfg))
    cfg = SimpleNamespace(**gp_mod._gp_config(train_config))

    if DEVICE.type == "cuda" and cfg.gp_gpu_fast:
        try:
            torch.backends.cuda.matmul.allow_tf32 = bool(cfg.gp_tf32)
            torch.backends.cudnn.allow_tf32 = bool(cfg.gp_tf32)
            torch.set_float32_matmul_precision("high" if cfg.gp_tf32 else "highest")
        except Exception:
            pass

    adam_kwargs = {}
    if DEVICE.type == "cuda" and cfg.gp_fused_adam:
        adam_kwargs["fused"] = True
    try:
        optimizer = torch.optim.Adam(init.params, lr=cfg.lr, **adam_kwargs)
    except Exception:
        optimizer = torch.optim.Adam(init.params, lr=cfg.lr)
    hist = {"log_likelihood": [], "elbo": [], "nll": [], "kl": [], "tau": [], "v": [], "sigma2_y": []}
    t = torch.arange(T, device=DEVICE).float()
    ones = torch.ones((T, T), device=DEVICE)
    eye = torch.eye(T, device=DEVICE)

    log_path = os.path.join(save_path, "gp_hyper_history.json")
    pd_log_path = os.path.join(save_path, "gp_pd_debug.jsonl")

    def _gp_step(Yb, epoch):
        tau, v, sigma2_y, K, Sigma0, C = gp_mod._gp_kernel_terms(
            t, sigma_f, init, ones, eye, cfg, epoch, pd_log_path
        )
        diff_y = Yb - mean
        alpha, logdet, C_inv = gp_mod._gp_solve_system(C, diff_y, eye, cfg.gp_use_cholesky, pd_log_path, epoch, cfg.gp_debug_pd)
        ll = -0.5 * (torch.sum(diff_y * alpha.T, dim=1) + logdet + T * np.log(2 * np.pi))
        elbo_obj, _, kl_obj = gp_mod._gp_elbo_terms(C_inv, Sigma0, sigma2_y, mean, Yb, alpha, logdet, T)
        ent = gp_mod._gp_entropy(K, v, ones, eye, cfg.gp_ent_lambda, pd_log_path, epoch, cfg.gp_debug_pd)
        target = ll if cfg.gp_objective == "loglik" else elbo_obj
        loss = -(target.mean() - cfg.gp_ent_lambda * ent)
        return loss, ll, elbo_obj, kl_obj, ent, tau, v, sigma2_y

    step_fn = _gp_step
    if DEVICE.type == "cuda" and cfg.gp_compile and cfg.gp_use_cholesky:
        try:
            step_fn = torch.compile(_gp_step, mode="max-autotune", fullgraph=False)
        except Exception as exc:
            tqdm.write(f"[GP] compile skipped: {exc}")
            step_fn = _gp_step

    for epoch in trange(0, cfg.n_epochs, desc="[GP]", unit="epoch"):
        Yb = Y[torch.randperm(N, device=DEVICE)[:cfg.batch_size]] if cfg.batch_size and cfg.batch_size < N else Y
        loss, ll, elbo_obj, kl_obj, ent, tau, v, sigma2_y = step_fn(Yb, epoch)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            elbo = elbo_obj
            kl = kl_obj

        gp_mod.gp_update_history(hist, ll, elbo, kl, ent, cfg.gp_ent_lambda, tau, v, sigma2_y)
        if (epoch % cfg.gp_log_every == 0) or (epoch == cfg.n_epochs - 1):
            gp_mod._gp_epoch_log(hist, log_path, epoch, cfg.n_epochs, cfg)

    history, _, _, _ = gp_mod._gp_write_final(
        save_path,
        init,
        hist,
        cfg,
        data_dir,
        data_cfg,
        train_config,
        diagnostics,
    )

    return history


def train_gp_add(
    train_config,
    save_path,
    dataset_path,
    diagnostics: TrainingDiagnostics = NO_TRAINING_DIAGNOSTICS,
):
    if DEVICE.type != "cuda":
        print("[GP_ADD] CUDA not available (or forced off): running on CPU.")

    data_dir, data_cfg, Y, N, T, sigma_f, mean = gp_mod._gp_load_data(dataset_path, train_config)
    init = SimpleNamespace(**gp_add_mod._gp_add_init_params(train_config, data_cfg))
    cfg = SimpleNamespace(**gp_add_mod._gp_add_config(train_config))

    if DEVICE.type == "cuda" and cfg.gp_gpu_fast:
        try:
            torch.backends.cuda.matmul.allow_tf32 = bool(cfg.gp_tf32)
            torch.backends.cudnn.allow_tf32 = bool(cfg.gp_tf32)
            torch.set_float32_matmul_precision("high" if cfg.gp_tf32 else "highest")
        except Exception:
            pass

    adam_kwargs = {}
    if DEVICE.type == "cuda" and cfg.gp_fused_adam:
        adam_kwargs["fused"] = True
    try:
        optimizer = torch.optim.Adam(init.params, lr=cfg.lr, **adam_kwargs)
    except Exception:
        optimizer = torch.optim.Adam(init.params, lr=cfg.lr)

    hist = {"log_likelihood": [], "elbo": [], "nll": [], "kl": [], "tau1": [], "tau2": [], "v": [], "sigma2_y": []}
    t = torch.arange(T, device=DEVICE).float()
    ones = torch.ones((T, T), device=DEVICE)
    eye = torch.eye(T, device=DEVICE)

    log_path = os.path.join(save_path, "gp_hyper_history.json")
    pd_log_path = os.path.join(save_path, "gp_pd_debug.jsonl")

    def _gp_add_step(Yb, epoch):
        tau_state, v, sigma2_y, K, Sigma0, C = gp_add_mod._gp_add_kernel_terms(
            t, sigma_f, init, ones, eye, cfg, epoch, pd_log_path
        )
        diff_y = Yb - mean
        alpha, logdet, C_inv = gp_mod._gp_solve_system(C, diff_y, eye, cfg.gp_use_cholesky, pd_log_path, epoch, cfg.gp_debug_pd)
        ll = -0.5 * (torch.sum(diff_y * alpha.T, dim=1) + logdet + T * np.log(2 * np.pi))
        elbo_obj, _, kl_obj = gp_mod._gp_elbo_terms(C_inv, Sigma0, sigma2_y, mean, Yb, alpha, logdet, T)
        ent = gp_mod._gp_entropy(K, v, ones, eye, cfg.gp_ent_lambda, pd_log_path, epoch, cfg.gp_debug_pd)
        target = ll if cfg.gp_objective == "loglik" else elbo_obj
        loss = -(target.mean() - cfg.gp_ent_lambda * ent)
        return loss, ll, elbo_obj, kl_obj, ent, tau_state, v, sigma2_y

    step_fn = _gp_add_step
    if DEVICE.type == "cuda" and cfg.gp_compile and cfg.gp_use_cholesky:
        try:
            step_fn = torch.compile(_gp_add_step, mode="max-autotune", fullgraph=False)
        except Exception as exc:
            tqdm.write(f"[GP_ADD] compile skipped: {exc}")
            step_fn = _gp_add_step

    for epoch in trange(0, cfg.n_epochs, desc="[GP_ADD]", unit="epoch"):
        Yb = Y[torch.randperm(N, device=DEVICE)[:cfg.batch_size]] if cfg.batch_size and cfg.batch_size < N else Y
        loss, ll, elbo_obj, kl_obj, ent, tau_state, v, sigma2_y = step_fn(Yb, epoch)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            elbo = elbo_obj
            kl = kl_obj

        gp_update_history(hist, ll, elbo, kl, ent, cfg.gp_ent_lambda, tau_state, v, sigma2_y)
        if (epoch % cfg.gp_log_every == 0) or (epoch == cfg.n_epochs - 1):
            gp_add_mod._gp_add_epoch_log(hist, log_path, epoch, cfg.n_epochs, cfg)

    history, _, _, _, _ = gp_add_mod._gp_add_write_final(
        save_path,
        init,
        hist,
        cfg,
        data_dir,
        data_cfg,
        train_config,
        diagnostics,
    )
    return history


def train_gp_rq(
    train_config,
    save_path,
    dataset_path,
    diagnostics: TrainingDiagnostics = NO_TRAINING_DIAGNOSTICS,
):
    if DEVICE.type != "cuda":
        print("[GP_RQ] CUDA not available (or forced off): running on CPU.")

    data_dir, data_cfg, Y, N, T, sigma_f, mean = gp_mod._gp_load_data(dataset_path, train_config)
    init = SimpleNamespace(**gp_rq_mod._gp_rq_init_params(train_config, data_cfg))
    cfg = SimpleNamespace(**gp_rq_mod._gp_rq_config(train_config))

    if DEVICE.type == "cuda" and cfg.gp_gpu_fast:
        try:
            torch.backends.cuda.matmul.allow_tf32 = bool(cfg.gp_tf32)
            torch.backends.cudnn.allow_tf32 = bool(cfg.gp_tf32)
            torch.set_float32_matmul_precision("high" if cfg.gp_tf32 else "highest")
        except Exception:
            pass

    adam_kwargs = {}
    if DEVICE.type == "cuda" and cfg.gp_fused_adam:
        adam_kwargs["fused"] = True
    try:
        optimizer = torch.optim.Adam(init.params, lr=cfg.lr, **adam_kwargs)
    except Exception:
        optimizer = torch.optim.Adam(init.params, lr=cfg.lr)

    hist = {"log_likelihood": [], "elbo": [], "nll": [], "kl": [], "tau": [], "alpha": [], "v": [], "sigma2_y": []}
    t = torch.arange(T, device=DEVICE).float()
    ones = torch.ones((T, T), device=DEVICE)
    eye = torch.eye(T, device=DEVICE)

    log_path = os.path.join(save_path, "gp_hyper_history.json")
    pd_log_path = os.path.join(save_path, "gp_pd_debug.jsonl")

    def _gp_rq_step(Yb, epoch):
        tau_state, v, sigma2_y, K, Sigma0, C = gp_rq_mod._gp_rq_kernel_terms(
            t, sigma_f, init, ones, eye, cfg, epoch, pd_log_path
        )
        diff_y = Yb - mean
        alpha, logdet, C_inv = gp_mod._gp_solve_system(C, diff_y, eye, cfg.gp_use_cholesky, pd_log_path, epoch, cfg.gp_debug_pd)
        ll = -0.5 * (torch.sum(diff_y * alpha.T, dim=1) + logdet + T * np.log(2 * np.pi))
        elbo_obj, _, kl_obj = gp_mod._gp_elbo_terms(C_inv, Sigma0, sigma2_y, mean, Yb, alpha, logdet, T)
        ent = gp_mod._gp_entropy(K, v, ones, eye, cfg.gp_ent_lambda, pd_log_path, epoch, cfg.gp_debug_pd)
        target = ll if cfg.gp_objective == "loglik" else elbo_obj
        loss = -(target.mean() - cfg.gp_ent_lambda * ent)
        return loss, ll, elbo_obj, kl_obj, ent, tau_state, v, sigma2_y

    step_fn = _gp_rq_step
    if DEVICE.type == "cuda" and cfg.gp_compile and cfg.gp_use_cholesky:
        try:
            step_fn = torch.compile(_gp_rq_step, mode="max-autotune", fullgraph=False)
        except Exception as exc:
            tqdm.write(f"[GP_RQ] compile skipped: {exc}")
            step_fn = _gp_rq_step

    for epoch in trange(0, cfg.n_epochs, desc="[GP_RQ]", unit="epoch"):
        Yb = Y[torch.randperm(N, device=DEVICE)[:cfg.batch_size]] if cfg.batch_size and cfg.batch_size < N else Y
        loss, ll, elbo_obj, kl_obj, ent, tau_state, v, sigma2_y = step_fn(Yb, epoch)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            elbo = elbo_obj
            kl = kl_obj

        gp_update_history(hist, ll, elbo, kl, ent, cfg.gp_ent_lambda, tau_state, v, sigma2_y)
        if (epoch % cfg.gp_log_every == 0) or (epoch == cfg.n_epochs - 1):
            gp_rq_mod._gp_rq_epoch_log(hist, log_path, epoch, cfg.n_epochs, cfg)

    history, _, _, _, _ = gp_rq_mod._gp_rq_write_final(
        save_path,
        init,
        hist,
        cfg,
        data_dir,
        data_cfg,
        train_config,
        diagnostics,
    )
    return history




def run_pre_epoch_plots(
    model,
    model_name,
    dataset_path,
    save_path,
    Y_test_eval,
    theta_test_eval,
    config_eval,
    base_model_name,
    diagnostics: TrainingDiagnostics = NO_TRAINING_DIAGNOSTICS,
):
    if _skip_standard_series_plots(Y_test_eval):
        tqdm.write("[PLOT] skip pre-epoch 1D posterior/vae plots for high-dimensional observations")
        return
    skip_theta_plots = (
        hasattr(model, "vae")
        and getattr(model.vae, "decoder_identity", False)
        and getattr(model.vae, "encoder_identity_init", False)
    )
    pre_epoch = -1
    posterior_save_path = os.path.join(save_path, "post")
    analysis_save_path = os.path.join(save_path, "anl")
    y_theta_path = os.path.join(save_path, "y_theta")

    diagnostics.plot_posterior(
        model,
        posterior_save_path,
        pre_epoch,
        model_name=model_name,
        dataset_path=dataset_path,
        Y_test=Y_test_eval,
        theta_test=theta_test_eval,
        config=config_eval,
        N_samples=100,
    )
    diagnostics.plot_pr_inf(
        model,
        analysis_save_path,
        pre_epoch,
        model_name=model_name,
        dataset_path=dataset_path,
        Y_test=Y_test_eval,
        config=config_eval,
    )
    if not skip_theta_plots:
        diagnostics.plot_vae(
            y_theta_path,
            pre_epoch,
            model=model,
            model_name=model_name,
            dataset_path=dataset_path,
            Y_test=Y_test_eval,
            theta_test=theta_test_eval,
            config=config_eval,
        )


def run_eval_plots(
    model,
    model_name,
    dataset_path,
    save_path,
    epoch,
    Y_test_eval,
    theta_test_eval,
    config_eval,
    base_model_name,
    N_samples_plot,
    diagnostics: TrainingDiagnostics = NO_TRAINING_DIAGNOSTICS,
):
    if _skip_standard_series_plots(Y_test_eval):
        tqdm.write("[PLOT] skip eval 1D posterior/vae plots for high-dimensional observations")
        return
    posterior_save_path = os.path.join(save_path, "post")
    diagnostics.plot_posterior(
        model,
        posterior_save_path,
        epoch,
        model_name=model_name,
        dataset_path=dataset_path,
        Y_test=Y_test_eval,
        theta_test=theta_test_eval,
        config=config_eval,
        N_samples=N_samples_plot,
    )

    analysis_save_path = os.path.join(save_path, "anl")
    diagnostics.plot_pr_inf(
        model,
        analysis_save_path,
        epoch,
        model_name=model_name,
        dataset_path=dataset_path,
        Y_test=Y_test_eval,
        config=config_eval,
    )

    y_theta_path = os.path.join(save_path, "y_theta")
    skip_theta_plots = (
        hasattr(model, "vae")
        and getattr(model.vae, "decoder_identity", False)
        and getattr(model.vae, "encoder_identity_init", False)
    )
    if not skip_theta_plots:
        diagnostics.plot_vae(
            y_theta_path,
            epoch,
            model=model,
            model_name=model_name,
            dataset_path=dataset_path,
            Y_test=Y_test_eval,
            theta_test=theta_test_eval,
            config=config_eval,
        )
