from __future__ import annotations

from generative_ts.paths import (
    ANALYSIS_ROOT,
    EXPERIMENTS_ROOT,
    INFRASTRUCTURE_ROOT,
    MODELING_ROOT,
    PACKAGE_ROOT,
    PIPELINE_ROOT,
)


def test_top_level_areas_have_stable_ordering_prefixes() -> None:
    expected = {
        "A_model",
        "B_pipeline",
        "C_analysis",
        "D_experiment",
        "E_results",
    }
    actual = {
        path.name
        for path in PACKAGE_ROOT.iterdir()
        if path.is_dir() and not path.name.startswith("__")
    }
    assert actual == expected

    assert MODELING_ROOT.name == "A_model"
    assert PIPELINE_ROOT.name == "B_pipeline"
    assert ANALYSIS_ROOT.name == "C_analysis"
    assert EXPERIMENTS_ROOT.name == "D_experiment"
    assert INFRASTRUCTURE_ROOT.name == "E_results"


def test_pipeline_contains_no_dataset_specific_packages() -> None:
    assert not (PIPELINE_ROOT / "data").exists()
    assert not (PIPELINE_ROOT / "bandit" / "mind").exists()


def test_pipeline_does_not_encode_concrete_dataset_or_experiment_boundaries() -> None:
    forbidden_fragments = (
        "MIND",
        "outcome_Y.npy",
        "latent_theta.npy",
        "generative_ts.C_analysis",
        "generative_ts.D_experiment",
        "import argparse",
        "import matplotlib",
    )

    violations: list[str] = []
    for path in PIPELINE_ROOT.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for fragment in forbidden_fragments:
            if fragment in text:
                violations.append(f"{path.relative_to(PIPELINE_ROOT)}: {fragment}")

    assert not violations, (
        "Pipeline must remain independent of concrete datasets and runnable "
        f"experiments: {violations}"
    )


def test_modeling_does_not_own_synthetic_data_processes() -> None:
    assert not (MODELING_ROOT / "processes").exists()


def test_synthetic_processes_do_not_persist_or_execute_datasets() -> None:
    process_source = (
        EXPERIMENTS_ROOT
        / "synthetic"
        / "data_generation"
        / "processes"
        / "generators.py"
    ).read_text(encoding="utf-8")
    forbidden_fragments = (
        "np.save",
        "DATASETS_ROOT",
        "import argparse",
        'if __name__ == "__main__"',
    )
    assert not [
        fragment for fragment in forbidden_fragments if fragment in process_source
    ]


def test_modeling_does_not_own_visualization() -> None:
    violations = []
    for path in MODELING_ROOT.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "import matplotlib" in text:
            violations.append(str(path.relative_to(MODELING_ROOT)))
    assert not violations, f"Visualization imports found in modeling: {violations}"
