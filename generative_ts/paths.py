"""Canonical filesystem locations used by the package.

Path ownership follows the package structure:

- source configuration lives under ``config/``;
- generated outputs live under ``artifacts/``;
- third-party checkouts live under ``external/repos/``.

Importing this module never creates directories.  Callers that write an
artifact remain responsible for creating the specific destination they use.
"""
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent

CONFIG_ROOT = PACKAGE_ROOT / "config"
ARTIFACTS_ROOT = PACKAGE_ROOT / "artifacts"
LOGS_ROOT = ARTIFACTS_ROOT / "logs"
PLOTS_ROOT = ARTIFACTS_ROOT / "plots"
SAVES_ROOT = ARTIFACTS_ROOT / "saves"
DATASETS_ROOT = SAVES_ROOT / "datasets"
REAL_WORLD_DATASETS_ROOT = DATASETS_ROOT / "real_world"
MIND_DATA_ROOT = REAL_WORLD_DATASETS_ROOT / "mind"

EXTERNAL_ROOT = PACKAGE_ROOT / "external"
EXTERNAL_REPOS_ROOT = EXTERNAL_ROOT / "repos"


__all__ = [
    "ARTIFACTS_ROOT",
    "CONFIG_ROOT",
    "DATASETS_ROOT",
    "EXTERNAL_REPOS_ROOT",
    "EXTERNAL_ROOT",
    "LOGS_ROOT",
    "MIND_DATA_ROOT",
    "PACKAGE_ROOT",
    "PLOTS_ROOT",
    "PROJECT_ROOT",
    "REAL_WORLD_DATASETS_ROOT",
    "SAVES_ROOT",
]
