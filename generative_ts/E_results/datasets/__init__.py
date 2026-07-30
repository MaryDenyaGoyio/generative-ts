"""Filesystem access for persisted research datasets.

This package knows how datasets are stored, but it does not define how a
dataset is interpreted as a statistical experiment.
"""

from .generated import (
    load_dataset,
    load_dataset_config,
    load_latent,
    load_outcome,
    save_generated_dataset,
)
from .paths import resolve_dataset_dir

__all__ = [
    "load_dataset",
    "load_dataset_config",
    "load_latent",
    "load_outcome",
    "resolve_dataset_dir",
    "save_generated_dataset",
]
