from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class BanditBatch:
    rewards: np.ndarray
    latent: np.ndarray
    fixed_arm_value: float | np.ndarray | None = None

    def validate(self) -> None:
        rewards = np.asarray(self.rewards)
        latent = np.asarray(self.latent)
        if rewards.ndim not in (3, 4):
            raise ValueError(
                "rewards must have shape (K,T,D) or (B,K,T,D); "
                f"got {rewards.shape}"
            )
        if latent.ndim != rewards.ndim:
            raise ValueError(
                f"latent rank {latent.ndim} must match rewards rank {rewards.ndim}"
            )
        if latent.shape[:-1] != rewards.shape[:-1]:
            raise ValueError(
                "latent and rewards must share batch, arm, and time dimensions; "
                f"got {latent.shape} and {rewards.shape}"
            )
        if self.fixed_arm_value is not None and rewards.ndim == 4:
            fixed = np.asarray(self.fixed_arm_value)
            batch_size = rewards.shape[0]
            if fixed.ndim > 0 and fixed.size not in (1, batch_size):
                raise ValueError(
                    f"fixed_arm_value has {fixed.size} values for batch size {batch_size}"
                )

    @property
    def is_batched(self) -> bool:
        return np.asarray(self.rewards).ndim == 4

    @property
    def num_arms(self) -> int:
        axis = 1 if self.is_batched else 0
        return int(np.asarray(self.rewards).shape[axis])

    @property
    def horizon(self) -> int:
        axis = 2 if self.is_batched else 1
        return int(np.asarray(self.rewards).shape[axis])


class BanditTask(Protocol):
    @property
    def num_arms(self) -> int: ...

    @property
    def horizon(self) -> int: ...

    def load_batch(self) -> BanditBatch: ...


__all__ = ["BanditBatch", "BanditTask"]
