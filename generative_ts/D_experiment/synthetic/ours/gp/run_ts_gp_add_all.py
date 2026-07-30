from __future__ import annotations
from generative_ts.paths import SAVES_ROOT as ARTIFACT_SAVES_ROOT

from pathlib import Path

from tqdm import tqdm

from generative_ts.D_experiment.synthetic.execution import ts_model


from generative_ts.paths import PROJECT_ROOT


def main() -> None:
    runs = sorted([p for p in (ARTIFACT_SAVES_ROOT / "GP_ADD").iterdir() if p.is_dir()])
    print(f"[TS][GP_ADD] runs={len(runs)}", flush=True)
    for run_dir in tqdm(runs, desc="GP_ADD TS runs", unit="run"):
        ts_model(
            run_dir=run_dir,
            num_arms=1,
            instance_indices=list(range(1000)),
            n_samples=1,
            n_reps=1,
            force_recompute=True,
            make_plots=False,
            run_label=run_dir.name,
            use_gpu=True,
            gpu_device="cuda:0",
            strict_gpu=True,
            fixed_arm_value=0.0,
        )


if __name__ == "__main__":
    main()
