from __future__ import annotations
from generative_ts.paths import SAVES_ROOT as ARTIFACT_SAVES_ROOT

import json
from pathlib import Path

from tqdm import tqdm

from generative_ts.C_analysis.regret_decomposition.decomposition import run_reg_dec


def main() -> None:
    root = ARTIFACT_SAVES_ROOT / 'GP_ADD'
    run_dirs = []
    for cfg_path in sorted(root.rglob("config.json")):
        run_dir = cfg_path.parent
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if str(cfg.get("model_type", "")).upper() != "GP_ADD":
            continue
        if not (run_dir / "ts" / "TS_K1.npz").exists():
            continue
        run_dirs.append(run_dir)

    print(f"[DEC GP_ADD] runs={len(run_dirs)}", flush=True)
    n_ok = 0
    for run_dir in tqdm(run_dirs, desc="DEC GP_ADD runs", unit="run"):
        try:
            updated, total = run_reg_dec(run_dir, idx=None, force=True)
            print(f"[DEC GP_ADD] {run_dir.name}: {updated}/{total}", flush=True)
            n_ok += 1
        except Exception as e:
            print(f"[DEC GP_ADD][FAIL] {run_dir.name}: {e}", flush=True)
    print(f"[DEC GP_ADD] done ok={n_ok}/{len(run_dirs)}", flush=True)


if __name__ == "__main__":
    main()
