from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
project_root_str = str(PROJECT_ROOT)
if project_root_str not in sys.path:
    sys.path.append(project_root_str)

from generative_ts.bandit.run_ts import ts_model
from generative_ts.train.run_tr import train_model


LOG_ROOT = PROJECT_ROOT / "logs"
SAVES_ROOT = PROJECT_ROOT / "generative_ts" / "artifacts" / "saves" / "GPP_VAE"


def _now() -> str:
    return datetime.now().isoformat()


def _safe_cmd(cmd: list[str]) -> dict[str, Any]:
    try:
        cp = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        return {
            "cmd": cmd,
            "returncode": int(cp.returncode),
            "stdout": cp.stdout.strip(),
            "stderr": cp.stderr.strip(),
        }
    except Exception as exc:
        return {"cmd": cmd, "error": str(exc)}


def _gpu_report() -> dict[str, Any]:
    report = {
        "timestamp": _now(),
        "sys_executable": sys.executable,
        "torch_version": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
    }
    try:
        x = torch.randn(1, device="cuda:0")
        report["cuda_tensor_device"] = str(x.device)
    except Exception as exc:
        report["cuda_tensor_device_error"] = str(exc)
    return report


def _run_name_set() -> set[str]:
    if not SAVES_ROOT.exists():
        return set()
    return {p.name for p in SAVES_ROOT.iterdir() if p.is_dir()}


def _latest_new_run(before: set[str]) -> Path:
    candidates = []
    if SAVES_ROOT.exists():
        for p in SAVES_ROOT.iterdir():
            if p.is_dir() and p.name not in before and (p / "config.json").exists():
                candidates.append(p)
    if not candidates:
        raise RuntimeError("Could not detect new GPP_VAE run directory after training")
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _load_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train GPP_VAE on soft-blob data, then run TS.")
    ap.add_argument(
        "--config",
        type=str,
        default="generative_ts/config/gpp_vae_gpvae_soft_blob.json",
        help="Training config path",
    )
    ap.add_argument("--num-arms", type=int, default=10, help="TS arm count")
    ap.add_argument(
        "--num-sequences",
        type=int,
        default=1000,
        help="Number of sequences consumed by TS. With K>1, groups are formed contiguously.",
    )
    ap.add_argument("--n-reps", type=int, default=10, help="Stochastic TS repetitions per grouped instance")
    ap.add_argument("--fixed-arm-value", type=float, default=0.0, help="Baseline arm value for K=1; ignored for K>1")
    ap.add_argument("--force-ts", action="store_true", help="Recompute TS even if cached")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    if not cfg_path.exists():
        raise FileNotFoundError(f"config not found: {cfg_path}")

    run_tag = datetime.now().strftime("%y%m%d_%H%M%S")
    log_json = LOG_ROOT / f"gpp_vae_soft_blob_train_ts_{run_tag}.json"
    meta: dict[str, Any] = {
        "started_at": _now(),
        "cwd": str(PROJECT_ROOT),
        "pid": os.getpid(),
        "config_path": str(cfg_path),
        "ts_args": {
            "num_arms": int(args.num_arms),
            "num_sequences": int(args.num_sequences),
            "n_reps": int(args.n_reps),
            "fixed_arm_value": float(args.fixed_arm_value),
            "force_ts": bool(args.force_ts),
        },
        "reward_definition": {
            "type": "latent_quadratic",
            "formula": "u(theta_t) = -||theta_t - c_star||^2",
            "c_star": [0.0, 0.0],
        },
        "git_rev_parse": _safe_cmd(["git", "rev-parse", "HEAD"]),
        "git_status_short": _safe_cmd(["git", "status", "--short"]),
        "gpu_report": _gpu_report(),
        "status": "initializing",
    }

    cfg = _load_config(cfg_path)
    meta["config_snapshot"] = cfg
    _write_json(log_json, meta)

    before = _run_name_set()
    print(f"[START] {meta['started_at']}")
    print(f"[CONFIG] {cfg_path}")
    print(f"[TS ARGS] K={args.num_arms}, N={args.num_sequences}, n_reps={args.n_reps}")
    print("[REWARD] u(theta_t) = -||theta_t - (0,0)||^2")
    print(f"[GPU] sys.executable={meta['gpu_report']['sys_executable']}")
    print(
        "[GPU] torch="
        f"{meta['gpu_report']['torch_version']} cuda_build={meta['gpu_report']['torch_cuda_build']} "
        f"available={meta['gpu_report']['cuda_available']} count={meta['gpu_report']['cuda_device_count']}"
    )
    if "cuda_tensor_device" in meta["gpu_report"]:
        print(f"[GPU] tensor_device={meta['gpu_report']['cuda_tensor_device']}")
    else:
        print(f"[GPU] tensor_device_error={meta['gpu_report'].get('cuda_tensor_device_error')}")

    meta["status"] = "training"
    _write_json(log_json, meta)
    train_model(cfg)

    run_dir = _latest_new_run(before)
    meta["run_dir"] = str(run_dir)
    meta["status"] = "ts"
    _write_json(log_json, meta)
    print(f"[TRAIN DONE] {run_dir}")

    indices = list(range(0, int(args.num_sequences), int(args.num_arms)))
    ts_model(
        run_dir=run_dir,
        num_arms=int(args.num_arms),
        instance_indices=indices,
        n_samples=1,
        n_reps=int(args.n_reps),
        force_recompute=bool(args.force_ts),
        make_plots=False,
        run_label=run_dir.name,
        use_gpu=True,
        gpu_device="cuda:0",
        strict_gpu=True,
        fixed_arm_value=float(args.fixed_arm_value),
    )

    ts_path = run_dir / "ts" / f"TS_K{int(args.num_arms)}.npz"
    run_meta_path = run_dir / "train_ts_meta.json"
    meta["ts_path"] = str(ts_path)
    meta["finished_at"] = _now()
    meta["status"] = "done"
    _write_json(log_json, meta)
    _write_json(run_meta_path, meta)
    print(f"[TS DONE] {ts_path}")
    print(f"[META] {log_json}")


if __name__ == "__main__":
    main()
