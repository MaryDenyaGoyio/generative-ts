#!/usr/bin/env python3
from pathlib import Path
import numpy as np

from generative_ts.D_experiment.synthetic.execution import ts_model as run_thompson_sampling
from generative_ts.paths import SAVES_ROOT


def main() -> None:
    save_dir = SAVES_ROOT / "260116_081124_GPP_VAE_7"
    ts_path = save_dir / "ts" / "TS_K1.npz"
    if not ts_path.exists():
        raise FileNotFoundError(ts_path)

    data = np.load(ts_path)
    existing = set(int(i) for i in data["instance_idx"])
    missing = [i for i in range(100) if i not in existing]
    print(f"existing: {len(existing)}, missing: {len(missing)}")

    if not missing:
        print("no missing")
        return

    run_thompson_sampling(
        run_dir=save_dir,
        num_arms=1,
        instance_indices=missing,
        n_samples=1,
        n_reps=1,
        make_plots=False,
        force_recompute=False,
    )
    print("filled missing")


if __name__ == "__main__":
    main()
