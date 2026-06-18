from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class BanditBatch:
    rewards: np.ndarray
    latent: np.ndarray
    fixed_arm_value: float | None = None


class BanditTask(Protocol):
    @property
    def num_arms(self) -> int: ...

    @property
    def horizon(self) -> int: ...

    def load_batch(self) -> BanditBatch: ...


__all__ = ["BanditBatch", "BanditTask"]
