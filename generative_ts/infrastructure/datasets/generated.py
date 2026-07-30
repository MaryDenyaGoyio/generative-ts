from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


def load_dataset(
    dataset_path: str | Path | None = None,
    Y_test: np.ndarray | None = None,
    theta_test: np.ndarray | None = None,
    t_test: np.ndarray | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load the persisted arrays used by generated time-series studies."""

    if Y_test is None and dataset_path is None:
        raise ValueError("Either dataset_path or Y_test is required")

    dataset: dict[str, Any] = {}
    path = Path(dataset_path) if dataset_path is not None else None

    if Y_test is not None:
        dataset["Y_test"] = Y_test
    elif path is not None and path.is_dir():
        dataset["Y_test"] = np.load(path / "outcome_Y.npy")
    else:
        return torch.load(dataset_path, weights_only=False)

    if theta_test is not None:
        dataset["theta_test"] = theta_test
    elif path is not None and (path / "latent_theta.npy").exists():
        dataset["theta_test"] = np.load(path / "latent_theta.npy")

    if t_test is not None:
        dataset["t_test"] = t_test

    if config is not None:
        dataset["config"] = config
    elif path is not None and (path / "config.json").exists():
        dataset["config"] = json.loads(
            (path / "config.json").read_text(encoding="utf-8")
        )

    return dataset


def load_dataset_config(dataset_path: str | Path) -> dict[str, Any] | None:
    config_path = Path(dataset_path) / "config.json"
    if not config_path.exists():
        return None
    return json.loads(config_path.read_text(encoding="utf-8"))


def load_outcome(
    dataset_path: str | Path,
    *,
    mmap_mode: str | None = None,
) -> np.ndarray:
    return np.load(Path(dataset_path) / "outcome_Y.npy", mmap_mode=mmap_mode)


def load_latent(
    dataset_path: str | Path,
    *,
    mmap_mode: str | None = None,
) -> np.ndarray | None:
    latent_path = Path(dataset_path) / "latent_theta.npy"
    if not latent_path.exists():
        return None
    return np.load(latent_path, mmap_mode=mmap_mode)


def save_generated_dataset(
    dataset_path: str | Path,
    *,
    outcome: np.ndarray,
    latent: np.ndarray,
    config: dict[str, Any],
) -> Path:
    path = Path(dataset_path)
    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "outcome_Y.npy", np.asarray(outcome))
    np.save(path / "latent_theta.npy", np.asarray(latent))
    (path / "config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )
    return path


__all__ = [
    "load_dataset",
    "load_dataset_config",
    "load_latent",
    "load_outcome",
    "save_generated_dataset",
]
