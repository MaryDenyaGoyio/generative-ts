from __future__ import annotations

from generative_ts.compat import install_legacy_module_aliases


_ALIASES = {
    "generative_ts.bandit.dec": "generative_ts.entropy_regularization.regret_decomposition.dec",
    "generative_ts.bandit.info": "generative_ts.entropy_regularization.information_theoretic_analysis.gaussian_info",
    "generative_ts.bandit.plot": "generative_ts.entropy_regularization.plots.bandit",
    "generative_ts.bandit.run_ts": "generative_ts.bandit.execution",
    "generative_ts.bandit.ts": "generative_ts.bandit.thompson_sampling",
}

install_legacy_module_aliases(_ALIASES)

__all__ = ["_ALIASES"]
