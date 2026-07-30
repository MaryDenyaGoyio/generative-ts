"""Canonical filesystem locations used by the package.

Path ownership follows the five package areas:

- reusable probability code lives under ``A_model/``;
- generic training and bandit execution contracts live under ``B_pipeline/``;
- information, regret, and visualization diagnostics live under ``C_analysis/``;
- dataset-specific interpretation and runnable studies live under
  ``D_experiment/``;
- configuration, generated outputs, tests, and upstream checkouts live under
  ``E_results/``.

Importing this module never creates directories.  Callers that write an
artifact remain responsible for creating the specific destination they use.
"""
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent

MODELING_ROOT = PACKAGE_ROOT / "A_model"
PIPELINE_ROOT = PACKAGE_ROOT / "B_pipeline"
ANALYSIS_ROOT = PACKAGE_ROOT / "C_analysis"
EXPERIMENTS_ROOT = PACKAGE_ROOT / "D_experiment"
INFRASTRUCTURE_ROOT = PACKAGE_ROOT / "E_results"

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
