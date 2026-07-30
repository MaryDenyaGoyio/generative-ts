from __future__ import annotations
from generative_ts.paths import SAVES_ROOT as ARTIFACT_SAVES_ROOT

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from generative_ts.D_experiment.synthetic.ours.oracle_diagnostics.oracle_guard import add_oracle_diagnostic_arg, require_no_oracle_algorithms
from generative_ts.D_experiment.synthetic.ps_vs_ts.framework_strength.benchmark import (
    AgentConfig,
    _record,
    _seed_a,
    _seed_b,
    _write_outputs,
    run_a_episode,
    run_b_episode,
)


def _config_from_dict(d: dict[str, Any]) -> AgentConfig:
    return AgentConfig(str(d["algorithm"]), str(d["label"]), dict(d["params"]))


def main() -> None:
    ap = argparse.ArgumentParser(description="Run independent test split from selected benchmark configs.")
    ap.add_argument("--selected-configs", type=Path, required=True)
    ap.add_argument("--horizon", type=int, default=200)
    ap.add_argument("--test-seeds", type=int, default=15)
    ap.add_argument("--rho", type=float, nargs="*", default=[0.05, 0.2, 1.0, 5.0, 20.0])
    ap.add_argument("--particles", type=int, default=320)
    ap.add_argument("--out-dir", type=Path, default=ARTIFACT_SAVES_ROOT / 'framework_strength_benchmark_test')
    add_oracle_diagnostic_arg(ap)
    args = ap.parse_args()
    require_no_oracle_algorithms(
        ["Ours-Kalman-GP-TS", "Ours-Structured-GP-TS"],
        allow_oracle_diagnostic=args.allow_oracle_diagnostic,
        context="selected framework-strength test configs",
    )

    selected = json.loads(args.selected_configs.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []

    print("test-only: Setting A")
    for rho in args.rho:
        selected_a = selected["A_noise_to_drift"][str(float(rho))]
        configs = [
            AgentConfig("Ours-Kalman-GP-TS", "oracle-model-matched", {}),
            *[_config_from_dict(v) for v in selected_a.values()],
        ]
        for cfg in configs:
            regrets = []
            for seed_idx in range(args.test_seeds):
                result = run_a_episode(
                    cfg,
                    rho,
                    _seed_a("test", rho, seed_idx),
                    args.horizon,
                    allow_oracle_diagnostic=args.allow_oracle_diagnostic,
                )
                regrets.append(result.cumulative_regret)
                _record(rows, result, "test", seed_idx, cfg)
            print(f"TEST A rho={rho:6.2f} {cfg.algorithm:22s} {cfg.label:18s} regret={np.mean(regrets):8.3f}")
            _write_outputs(args.out_dir, rows, selected)

    print("test-only: Setting B")
    selected_b = selected["B_structured_gp_nonlinear"]
    configs_b = [
        AgentConfig("Ours-Structured-GP-TS", f"oracle-structured-gp-particles={args.particles}", {}),
        *[_config_from_dict(v) for v in selected_b.values()],
    ]
    for cfg in configs_b:
        regrets = []
        for seed_idx in range(args.test_seeds):
            result = run_b_episode(
                cfg,
                _seed_b("test", seed_idx),
                args.horizon,
                args.particles,
                allow_oracle_diagnostic=args.allow_oracle_diagnostic,
            )
            regrets.append(result.cumulative_regret)
            _record(rows, result, "test", seed_idx, cfg)
        print(f"TEST B {cfg.algorithm:22s} {cfg.label:18s} regret={np.mean(regrets):8.3f}")
        _write_outputs(args.out_dir, rows, selected)

    _write_outputs(args.out_dir, rows, selected)
    print(f"wrote {args.out_dir / 'test_summary.json'}")
    print(f"wrote {args.out_dir / 'paired_gaps.json'}")


if __name__ == "__main__":
    main()
