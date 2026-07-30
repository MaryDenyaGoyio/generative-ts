from __future__ import annotations

from pathlib import Path
import re

import pytest

from generative_ts.experiments.synthetic.ours.oracle_diagnostics.oracle_guard import (
    KNOWN_OURS_ALGORITHMS,
    ORACLE_DIAGNOSTIC_ALGORITHMS,
    require_not_oracle_algorithm,
)
from generative_ts.experiments.synthetic.ps_vs_ts.framework_strength.benchmark import (
    AgentConfig,
    run_a_episode,
    run_b_episode,
)
from generative_ts.experiments.synthetic.ps_vs_ts.run_periodic_forgetting import (
    PeriodicCondition,
    run_episode,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_oracle_guard_blocks_known_model_matched_ours_by_default() -> None:
    with pytest.raises(RuntimeError, match="oracle/model-matched diagnostic"):
        require_not_oracle_algorithm(
            "Ours-Kalman-GP-TS",
            allow_oracle_diagnostic=False,
            context="unit test",
        )


def test_oracle_guard_allows_non_oracle_algorithms() -> None:
    require_not_oracle_algorithm(
        "LARL",
        allow_oracle_diagnostic=False,
        context="unit test",
    )


def test_oracle_guard_requires_explicit_allow_flag_for_framework_strength_a() -> None:
    cfg = AgentConfig("Ours-Kalman-GP-TS", "model-matched", {})
    with pytest.raises(RuntimeError, match="Ours-Kalman-GP-TS"):
        run_a_episode(cfg, rho=0.2, seed=123, horizon=4)


def test_oracle_guard_requires_explicit_allow_flag_for_framework_strength_b() -> None:
    cfg = AgentConfig("Ours-Structured-GP-TS", "model-matched", {})
    with pytest.raises(RuntimeError, match="Ours-Structured-GP-TS"):
        run_b_episode(cfg, seed=123, horizon=4, particles=4)


def test_oracle_guard_requires_explicit_allow_flag_for_periodic_gp() -> None:
    cfg = AgentConfig("Ours-Periodic-GP-TS", "model-matched-periodic-kernel", {})
    condition = PeriodicCondition(periodic_amp=0.4, period=4, drift_amp=0.1, noise_sigma=0.2)
    with pytest.raises(RuntimeError, match="Ours-Periodic-GP-TS"):
        run_episode(cfg, condition, seed=123, seed_idx=0, split="test", horizon=4)


def test_new_ours_algorithm_names_must_be_classified() -> None:
    pattern = re.compile(r'"(Ours-[A-Za-z0-9][A-Za-z0-9-]*)"')
    found: set[str] = set()
    for path in (REPO_ROOT / "generative_ts" / "experiments").rglob("*.py"):
        found.update(pattern.findall(path.read_text(encoding="utf-8")))

    unclassified = sorted(found - KNOWN_OURS_ALGORITHMS)
    assert not unclassified, (
        "New Ours algorithms must be explicitly classified as fair or oracle/model-matched "
        f"before they can be used in experiments: {unclassified}"
    )


def test_oracle_experiment_scripts_require_explicit_diagnostic_flag() -> None:
    for path in (REPO_ROOT / "generative_ts" / "experiments").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if not any(name in text for name in ORACLE_DIAGNOSTIC_ALGORITHMS):
            continue
        if path.name == "oracle_guard.py":
            continue
        assert "allow_oracle_diagnostic" in text, f"{path} mentions oracle Ours without the guard flag"


def test_oracle_configs_are_labeled_as_oracle_when_present() -> None:
    for path in (REPO_ROOT / "generative_ts" / "experiments").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "model-matched" not in text and "structured-gp-particles" not in text:
            continue
        assert "oracle-" in text, f"{path} contains model-matched labels that are not explicitly oracle-labeled"
