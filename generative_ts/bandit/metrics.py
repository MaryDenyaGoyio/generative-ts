from __future__ import annotations

import numpy as np


def cumulative_regret(regret: np.ndarray) -> np.ndarray:
    return np.cumsum(np.asarray(regret, dtype=float), axis=-1)


def mean_final_regret(regret: np.ndarray) -> float:
    cum = cumulative_regret(regret)
    return float(np.mean(cum[..., -1]))


def standard_error(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=float).reshape(-1)
    if arr.size <= 1:
        return 0.0
    return float(np.std(arr, ddof=1) / np.sqrt(arr.size))


__all__ = ["cumulative_regret", "mean_final_regret", "standard_error"]
