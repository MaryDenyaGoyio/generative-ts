from __future__ import annotations

import pytest

from generative_ts.infrastructure.external import (
    ExternalRepositoryError,
    require_external_repository,
)


def test_missing_external_repository_has_actionable_error():
    with pytest.raises(ExternalRepositoryError, match="external/repos"):
        require_external_repository("__repository_that_does_not_exist__")
