"""Canonical filesystem locations used by the package.

Path ownership follows the five package areas:

- reusable probability code lives under ``modeling/``;
- generic training and bandit execution contracts live under ``pipeline/``;
- information, regret, and visualization diagnostics live under ``analysis/``;
- dataset-specific interpretation and runnable studies live under
  ``experiments/``;
- configuration, generated outputs, tests, and upstream checkouts live under
  ``infrastructure/``.

Importing this module never creates directories.  Callers that write an
artifact remain responsible for creating the specific destination they use.
"""
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent

MODELING_ROOT = PACKAGE_ROOT / "modeling"
PIPELINE_ROOT = PACKAGE_ROOT / "pipeline"
ANALYSIS_ROOT = PACKAGE_ROOT / "analysis"
EXPERIMENTS_ROOT = PACKAGE_ROOT / "experiments"
INFRASTRUCTURE_ROOT = PACKAGE_ROOT / "infrastructure"

CONFIG_ROOT = INFRASTRUCTURE_ROOT / "config"
ARTIFACTS_ROOT = INFRASTRUCTURE_ROOT / "artifacts"
LOGS_ROOT = ARTIFACTS_ROOT / "logs"
PLOTS_ROOT = ARTIFACTS_ROOT / "plots"
SAVES_ROOT = ARTIFACTS_ROOT / "saves"
DATASETS_ROOT = SAVES_ROOT / "datasets"
REAL_WORLD_DATASETS_ROOT = DATASETS_ROOT / "real_world"
MIND_DATA_ROOT = REAL_WORLD_DATASETS_ROOT / "mind"

EXTERNAL_ROOT = INFRASTRUCTURE_ROOT / "external"
EXTERNAL_REPOS_ROOT = EXTERNAL_ROOT / "repos"


__all__ = [
    "ANALYSIS_ROOT",
    "ARTIFACTS_ROOT",
    "CONFIG_ROOT",
    "DATASETS_ROOT",
    "EXTERNAL_REPOS_ROOT",
    "EXTERNAL_ROOT",
    "EXPERIMENTS_ROOT",
    "INFRASTRUCTURE_ROOT",
    "LOGS_ROOT",
    "MIND_DATA_ROOT",
    "MODELING_ROOT",
    "PACKAGE_ROOT",
    "PIPELINE_ROOT",
    "PLOTS_ROOT",
    "PROJECT_ROOT",
    "REAL_WORLD_DATASETS_ROOT",
    "SAVES_ROOT",
]
