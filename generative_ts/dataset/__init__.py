from __future__ import annotations

from generative_ts.compat import install_legacy_module_aliases


_ALIASES = {
    "generative_ts.dataset.ar1": "generative_ts.synthetic.data_generation.ar1",
    "generative_ts.dataset.data": "generative_ts.synthetic.data_generation.data",
    "generative_ts.dataset.gp": "generative_ts.synthetic.data_generation.gp",
    "generative_ts.dataset.gp_add": "generative_ts.synthetic.data_generation.gp_add",
    "generative_ts.dataset.gp_matern": "generative_ts.synthetic.data_generation.gp_matern",
    "generative_ts.dataset.gp_rq": "generative_ts.synthetic.data_generation.gp_rq",
    "generative_ts.dataset.mind_bandit": "generative_ts.real_world.mind.data",
}

install_legacy_module_aliases(_ALIASES)

__all__ = ["_ALIASES"]
