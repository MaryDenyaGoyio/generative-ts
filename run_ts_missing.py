#!/usr/bin/env python3
from pathlib import Path
import json
import torch

from generative_ts.D_experiment.synthetic.execution import ts_model as run_thompson_sampling
from generative_ts.paths import PLOTS_ROOT


def _latest_runs_json(plots_root: Path) -> Path:
    candidates = []
    for p in plots_root.glob("*_GPP_VAE_*by*"):
        runs = p / "runs.json"
        if runs.exists():
            candidates.append((runs.stat().st_mtime, runs))
    if not candidates:
        raise FileNotFoundError("runs.json not found under plots/")
    return sorted(candidates, key=lambda x: x[0])[-1][1]


def main() -> None:
    plots_root = PLOTS_ROOT
    runs_path = _latest_runs_json(plots_root)
    instance_indices = list(range(100))

    print(f"runs.json: {runs_path}")
    print(f"cuda available: {torch.cuda.is_available()}")

    with open(runs_path, "r", encoding="utf-8") as f:
        runs = json.load(f)["runs"]

    for entry in runs:
        save_dir = Path(entry.get("save_dir") or "")
        if not save_dir.exists():
            print(f"skip (missing save_dir): {save_dir}")
            continue
        ts_path = save_dir / "ts" / "TS_K1.npz"
        if ts_path.exists():
            print(f"skip (exists): {ts_path}")
            continue
        print(f"TS (missing): {save_dir}")
        run_thompson_sampling(
            run_dir=save_dir,
            num_arms=1,
            instance_indices=instance_indices,
            n_samples=1,
            n_reps=1,
            make_plots=False,
        )

    print("done")


if __name__ == "__main__":
    main()
