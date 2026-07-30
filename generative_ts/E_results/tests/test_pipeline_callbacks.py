from __future__ import annotations

import numpy as np
import pytest

from generative_ts.B_pipeline.bandit.thompson_sampling import (
    _compute_information_metrics,
)
from generative_ts.B_pipeline.training.diagnostics import TrainingDiagnostics


def test_information_metrics_are_optional() -> None:
    assert _compute_information_metrics(None, mu=np.array([0.0])) == {}


def test_information_metrics_callback_receives_posterior() -> None:
    received = {}

    def metric(**posterior):
        received.update(posterior)
        return {"ts_info": [0.25]}

    result = _compute_information_metrics(
        metric,
        mu=np.array([0.0]),
        std=np.array([1.0]),
        sigma2_y=0.1,
        c=0.0,
    )

    assert set(received) == {"mu", "std", "sigma2_y", "c"}
    np.testing.assert_array_equal(result["ts_info"], np.array([0.25], dtype=np.float32))


def test_information_metrics_callback_must_return_mapping() -> None:
    with pytest.raises(TypeError, match="must return a mapping"):
        _compute_information_metrics(lambda **_: np.array([1.0]), mu=np.array([0.0]))


def test_training_diagnostics_default_callbacks_are_noops() -> None:
    diagnostics = TrainingDiagnostics()

    assert diagnostics.plot_loss({}, "/tmp/unused", "model") is None
    assert diagnostics.plot_posterior(object(), "/tmp/unused", 0) is None
