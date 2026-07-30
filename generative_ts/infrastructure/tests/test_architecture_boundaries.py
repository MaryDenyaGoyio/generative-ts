from __future__ import annotations

from generative_ts.paths import EXPERIMENTS_ROOT, MODELING_ROOT, PIPELINE_ROOT


def test_pipeline_contains_no_dataset_specific_packages() -> None:
    assert not (PIPELINE_ROOT / "data").exists()
    assert not (PIPELINE_ROOT / "bandit" / "mind").exists()


def test_pipeline_does_not_encode_concrete_dataset_or_experiment_boundaries() -> None:
    forbidden_fragments = (
        "MIND",
        "outcome_Y.npy",
        "latent_theta.npy",
        "generative_ts.analysis",
        "generative_ts.experiments",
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
