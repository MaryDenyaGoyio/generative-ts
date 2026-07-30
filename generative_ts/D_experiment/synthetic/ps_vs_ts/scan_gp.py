from __future__ import annotations
from generative_ts.paths import PLOTS_ROOT as ARTIFACT_PLOTS_ROOT, SAVES_ROOT as ARTIFACT_SAVES_ROOT

import argparse
import csv
import gc
import json
from pathlib import Path

import numpy as np
import torch

from generative_ts.paths import PROJECT_ROOT

from generative_ts.D_experiment.synthetic.ps_vs_ts.run_gp_predictive_sampling_compare import (
    _load_gp_model_and_data,
    _policy_k1_gpu,
    _summary,
)


def _run_paths(pattern: str, max_runs: int | None) -> list[Path]:
    paths = sorted(PROJECT_ROOT.glob(pattern))
    paths = [p for p in paths if (p / "config.json").exists() and (p / "gp_hyper_final.json").exists()]
    if max_runs is not None:
        paths = paths[: int(max_runs)]
    return paths


def _safe_float(value, default=np.nan) -> float:
    try:
        return float(value)
    except Exception:
        return float(default)


def _scan_one(
    *,
    run_dir: Path,
    num_instances: int,
    n_reps: int,
    fixed_arm_value: float,
    device: torch.device,
    path_batch_size: int,
    seed: int,
) -> dict:
    model, rewards_all, latent_all, data_dir, data_cfg, gp_vals = _load_gp_model_and_data(run_dir)
    n_instances = min(int(num_instances), int(rewards_all.shape[0]))
    instance_indices = np.arange(n_instances, dtype=np.int64)
    rewards_base = rewards_all[instance_indices]
    latent_base = latent_all[instance_indices]

    ts_result = _policy_k1_gpu(
        policy="TS",
        model=model,
        rewards_base=rewards_base,
        latent_base=latent_base,
        n_reps=n_reps,
        fixed_arm_value=fixed_arm_value,
        device=device,
        path_batch_size=path_batch_size,
        seed=seed,
        store_raw=False,
    )
    ps_result = _policy_k1_gpu(
        policy="PS",
        model=model,
        rewards_base=rewards_base,
        latent_base=latent_base,
        n_reps=n_reps,
        fixed_arm_value=fixed_arm_value,
        device=device,
        path_batch_size=path_batch_size,
        seed=seed + 1,
        store_raw=False,
    )
    ts = _summary(ts_result)
    ps = _summary(ps_result)
    gap = ps["final_cumulative_regret_mean"] - ts["final_cumulative_regret_mean"]

    row = {
        "run_dir": str(run_dir.relative_to(PROJECT_ROOT)),
        "data_dir": str(data_dir.relative_to(PROJECT_ROOT)) if data_dir.is_relative_to(PROJECT_ROOT) else str(data_dir),
        "n_instances": n_instances,
        "n_reps": int(n_reps),
        "data_tau": _safe_float(data_cfg.get("tau")),
        "data_tau1": _safe_float(data_cfg.get("tau1")),
        "data_tau2": _safe_float(data_cfg.get("tau2")),
        "data_alpha": _safe_float(data_cfg.get("alpha")),
        "data_beta": _safe_float(data_cfg.get("beta")),
        "data_nu2": _safe_float(float(data_cfg.get("v", np.nan)) ** 2),
        "data_sigma2_y": _safe_float(data_cfg.get("sigma2_Y")),
        "learned_tau": _safe_float(gp_vals.get("tau")),
        "learned_tau1": _safe_float(gp_vals.get("tau1")),
        "learned_tau2": _safe_float(gp_vals.get("tau2")),
        "learned_alpha": _safe_float(gp_vals.get("alpha")),
        "learned_beta": _safe_float(gp_vals.get("beta")),
        "learned_nu2": _safe_float(gp_vals.get("nu2", float(gp_vals.get("v", np.nan)) ** 2)),
        "learned_sigma2_y": _safe_float(gp_vals.get("sigma2_Y", gp_vals.get("sigma_y"))),
        "ts_final_regret_mean": ts["final_cumulative_regret_mean"],
        "ps_final_regret_mean": ps["final_cumulative_regret_mean"],
        "ps_minus_ts": gap,
        "ts_final_regret_std": ts["final_cumulative_regret_std"],
        "ps_final_regret_std": ps["final_cumulative_regret_std"],
    }
    del model, rewards_all, latent_all, ts_result, ps_result
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Coarse scan for GP hyperparameter sets where PS underperforms TS.")
    parser.add_argument("--glob", default=str(ARTIFACT_SAVES_ROOT / 'GP/*GP_lmbd0_data_gp_T300*'), help="PROJECT_ROOT-relative glob.")
    parser.add_argument("--max-runs", type=int, default=None)
    parser.add_argument("--num-instances", type=int, default=32)
    parser.add_argument("--n-reps", type=int, default=3)
    parser.add_argument("--fixed-arm-value", type=float, default=0.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--path-batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260515)
    parser.add_argument("--out-dir", default=str(ARTIFACT_PLOTS_ROOT / 'ts/predictive_sampling_scan'))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA is unavailable in this Python context; stopping instead of CPU fallback.")
    device = torch.device(args.device)
    _ = torch.randn(1, device=device)

    runs = _run_paths(args.glob, args.max_runs)
    if not runs:
        raise RuntimeError(f"no run directories matched {args.glob}")

    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    failures = []
    for i, run_dir in enumerate(runs, start=1):
        print(f"[{i}/{len(runs)}] {run_dir.relative_to(PROJECT_ROOT)}", flush=True)
        try:
            rows.append(
                _scan_one(
                    run_dir=run_dir,
                    num_instances=args.num_instances,
                    n_reps=args.n_reps,
                    fixed_arm_value=args.fixed_arm_value,
                    device=device,
                    path_batch_size=args.path_batch_size,
                    seed=args.seed + 1000 * i,
                )
            )
            print(f"  gap PS-TS={rows[-1]['ps_minus_ts']:.4f}", flush=True)
        except Exception as err:
            failures.append({"run_dir": str(run_dir.relative_to(PROJECT_ROOT)), "error": repr(err)})
            print(f"  failed: {err}", flush=True)

    rows_sorted = sorted(rows, key=lambda r: r["ps_minus_ts"], reverse=True)
    csv_path = out_dir / "gp_ps_minus_ts_scan.csv"
    if rows_sorted:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows_sorted[0].keys()))
            writer.writeheader()
            writer.writerows(rows_sorted)

    summary = {
        "glob": args.glob,
        "max_runs": args.max_runs,
        "num_instances": args.num_instances,
        "n_reps": args.n_reps,
        "fixed_arm_value": args.fixed_arm_value,
        "n_success": len(rows),
        "n_failures": len(failures),
        "top_ps_worse": rows_sorted[:20],
        "failures": failures,
        "csv": str(csv_path),
    }
    json_path = out_dir / "gp_ps_minus_ts_scan.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
