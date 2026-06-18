from __future__ import annotations


def _missing_optim_module(*args, **kwargs):
    raise RuntimeError(
        "generative_ts.training.pretrain.optim was not present in the pre-refactor code checkpoint. "
        "The pretrain loop import is preserved, but optimizer/run_epoch behavior needs to be restored "
        "from the original experiment environment before running generic neural pretraining."
    )


build_gpp_context = _missing_optim_module
build_optimizer = _missing_optim_module
run_epoch = _missing_optim_module

__all__ = ["build_gpp_context", "build_optimizer", "run_epoch"]
