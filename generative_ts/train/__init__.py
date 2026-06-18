from __future__ import annotations

from generative_ts.compat import install_legacy_module_aliases


_ALIASES = {
    "generative_ts.train.gp": "generative_ts.training.gp_hyper.gp",
    "generative_ts.train.gp_add": "generative_ts.training.gp_hyper.gp_add",
    "generative_ts.train.gp_rq": "generative_ts.training.gp_hyper.gp_rq",
    "generative_ts.train.log": "generative_ts.training.logging",
    "generative_ts.train.plot": "generative_ts.training.plotting",
    "generative_ts.train.run_tr": "generative_ts.training.pretrain.run",
    "generative_ts.train.train": "generative_ts.training.pretrain.loops",
    "generative_ts.train.utils": "generative_ts.training.utils",
}

install_legacy_module_aliases(_ALIASES)

__all__ = ["_ALIASES"]
