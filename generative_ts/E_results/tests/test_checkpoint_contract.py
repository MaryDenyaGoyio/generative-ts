from __future__ import annotations

import json

import numpy as np
import pytest

from generative_ts.B_pipeline.bandit.thompson_sampling import thompson_sampling
from generative_ts.B_pipeline.training.checkpoint import _learned_gp_config


class _PrefixOnlyModel:
    typ = "data"

    def posterior(self, y_given, T, N, mask=None, verbose=0):
        raise NotImplementedError


def test_gp_checkpoint_never_falls_back_to_generator_hyperparameters(tmp_path):
    config = {
        "model_type": "GP",
        "dataset_path": "unused-because-final-file-is-required-first",
    }

    with pytest.raises(
        FileNotFoundError,
        match="Dataset-generating hyperparameters are not a valid checkpoint fallback",
    ):
        _learned_gp_config(config, tmp_path)


def test_gp_checkpoint_uses_learned_hyperparameters(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "config.json").write_text(
        json.dumps(
            {
                "data": {
                    "T": 4,
                    "tau": 99.0,
                    "v": 99.0,
                    "sigma2_Y": 99.0,
                    "sigma_f": 1.0,
                }
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "gp_hyper_final.json").write_text(
        json.dumps({"tau": 2.0, "nu2": 9.0, "sigma2_Y": 0.25}),
        encoding="utf-8",
    )

    learned = _learned_gp_config(
        {"model_type": "GP", "dataset_path": str(dataset)},
        tmp_path,
    )

    assert learned["tau"] == 2.0
    assert learned["v"] == 3.0
    assert learned["sigma2_Y"] == 0.25
    assert learned["std_Y"] == 0.5


def test_thompson_sampling_requires_online_inference_adapter():
    rewards = np.zeros((1, 3, 1), dtype=np.float32)
    latent = np.zeros_like(rewards)

    with pytest.raises(TypeError, match="bandit adapter"):
        thompson_sampling(_PrefixOnlyModel(), rewards, latent)
