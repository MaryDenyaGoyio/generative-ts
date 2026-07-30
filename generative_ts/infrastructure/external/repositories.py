from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable

from generative_ts.paths import EXTERNAL_REPOS_ROOT


class ExternalRepositoryError(ImportError):
    """Raised when a model's third-party implementation is unavailable."""


def require_external_repository(
    name: str,
    *,
    import_subdirs: Iterable[str] = (),
) -> Path:
    """Validate and activate one vendored research repository.

    The repository root is inserted before its optional subdirectories so
    namespace packages such as ``ls4`` and ``VariationalRecurrentNeuralNetwork``
    resolve from ``external/repos``.  Callers remain explicit about any unusual
    import roots required by the upstream project.
    """

    repository = EXTERNAL_REPOS_ROOT / name
    if not repository.is_dir():
        raise ExternalRepositoryError(
            f"External repository '{name}' was not found at {repository}. "
            "Restore it under generative_ts/infrastructure/external/repos before using this model."
        )

    roots = [EXTERNAL_REPOS_ROOT, *(repository / subdir for subdir in import_subdirs)]
    missing = [path for path in roots[1:] if not path.is_dir()]
    if missing:
        formatted = ", ".join(str(path) for path in missing)
        raise ExternalRepositoryError(
            f"External repository '{name}' is missing required import directories: {formatted}"
        )

    for root in reversed(roots):
        root_string = str(root)
        if root_string in sys.path:
            sys.path.remove(root_string)
        sys.path.insert(0, root_string)
    return repository


__all__ = ["ExternalRepositoryError", "require_external_repository"]
