from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


DiagnosticCallback = Callable[..., Any]


def _noop(*args, **kwargs) -> None:
    return None


@dataclass(frozen=True)
class TrainingDiagnostics:
    """Optional observers for artifacts produced by the training pipeline."""

    plot_loss: DiagnosticCallback = _noop
    plot_params: DiagnosticCallback = _noop
    plot_posterior: DiagnosticCallback = _noop
    plot_pr_inf: DiagnosticCallback = _noop
    plot_vae: DiagnosticCallback = _noop


NO_TRAINING_DIAGNOSTICS = TrainingDiagnostics()


__all__ = ["NO_TRAINING_DIAGNOSTICS", "TrainingDiagnostics"]
