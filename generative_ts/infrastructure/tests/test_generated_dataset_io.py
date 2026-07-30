from __future__ import annotations

import json

import numpy as np

from generative_ts.experiments.synthetic.data_generation import generate_dataset
from generative_ts.infrastructure.datasets import (
    load_dataset,
    load_dataset_config,
    load_latent,
    load_outcome,
    save_generated_dataset,
)


def test_generated_dataset_round_trip(tmp_path) -> None:
    outcome = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    latent = outcome + 0.5
    config = {"process": "test", "data": {"T": 3}}

    save_generated_dataset(
        tmp_path,
        outcome=outcome,
        latent=latent,
        config=config,
    )

    np.testing.assert_array_equal(load_outcome(tmp_path), outcome)
    np.testing.assert_array_equal(load_latent(tmp_path), latent)
    assert load_dataset_config(tmp_path) == config

    bundle = load_dataset(tmp_path)
    np.testing.assert_array_equal(bundle["Y_test"], outcome)
    np.testing.assert_array_equal(bundle["theta_test"], latent)
    assert bundle["config"] == config


def test_synthetic_generation_persists_an_instantiated_process(tmp_path) -> None:
    config = {
        "process": "ar1",
        "data": {
            "T": 5,
            "phi": 0.8,
            "sigma": 0.2,
            "sigma2_Y": 0.1,
        },
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    destination = tmp_path / "dataset"

    saved_path, outcome, latent = generate_dataset(
        config_path,
        n_samples=3,
        save_dir=destination,
    )

    assert saved_path == destination
    assert outcome.shape == (3, 5, 1)
    assert latent.shape == (3, 5, 1)
    np.testing.assert_array_equal(load_outcome(destination), outcome)
    np.testing.assert_array_equal(load_latent(destination), latent)
