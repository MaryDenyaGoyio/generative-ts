from __future__ import annotations

from generative_ts.C_analysis.plot.training import (
    plot_loss,
    plot_params,
    plot_posterior,
    plot_pr_inf,
    plot_vae,
)
from generative_ts.B_pipeline.training.diagnostics import TrainingDiagnostics
from generative_ts.B_pipeline.training.pretrain.loops import (
    train_gp as _train_gp,
    train_gp_add as _train_gp_add,
    train_gp_rq as _train_gp_rq,
)
from generative_ts.B_pipeline.training.pretrain.run import train_model as _train_model


PLOT_DIAGNOSTICS = TrainingDiagnostics(
    plot_loss=plot_loss,
    plot_params=plot_params,
    plot_posterior=plot_posterior,
    plot_pr_inf=plot_pr_inf,
    plot_vae=plot_vae,
)


def train_model(config):
    return _train_model(config, diagnostics=PLOT_DIAGNOSTICS)


def train_gp(train_config, save_path, dataset_path):
    return _train_gp(
        train_config,
        save_path,
        dataset_path,
        diagnostics=PLOT_DIAGNOSTICS,
    )


def train_gp_add(train_config, save_path, dataset_path):
    return _train_gp_add(
        train_config,
        save_path,
        dataset_path,
        diagnostics=PLOT_DIAGNOSTICS,
    )


def train_gp_rq(train_config, save_path, dataset_path):
    return _train_gp_rq(
        train_config,
        save_path,
        dataset_path,
        diagnostics=PLOT_DIAGNOSTICS,
    )


__all__ = [
    "PLOT_DIAGNOSTICS",
    "train_gp",
    "train_gp_add",
    "train_gp_rq",
    "train_model",
]
