import numpy as np
import pytest

from generative_ts.B_pipeline.bandit.tasks import BanditBatch


def test_bandit_batch_exposes_unbatched_shape_contract():
    batch = BanditBatch(
        rewards=np.zeros((3, 20, 1)),
        latent=np.zeros((3, 20, 2)),
    )

    batch.validate()

    assert not batch.is_batched
    assert batch.num_arms == 3
    assert batch.horizon == 20


def test_bandit_batch_rejects_mismatched_arm_or_time_dimensions():
    batch = BanditBatch(
        rewards=np.zeros((2, 20, 1)),
        latent=np.zeros((3, 20, 1)),
    )

    with pytest.raises(ValueError, match="share batch, arm, and time"):
        batch.validate()


def test_bandit_batch_checks_fixed_arm_values_for_batched_runs():
    batch = BanditBatch(
        rewards=np.zeros((4, 1, 20, 1)),
        latent=np.zeros((4, 1, 20, 1)),
        fixed_arm_value=np.zeros(3),
    )

    with pytest.raises(ValueError, match="batch size 4"):
        batch.validate()
