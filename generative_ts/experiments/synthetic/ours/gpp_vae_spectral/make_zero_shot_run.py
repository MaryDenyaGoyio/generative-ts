from __future__ import annotations
from generative_ts.paths import SAVES_ROOT as ARTIFACT_SAVES_ROOT

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch

from generative_ts.modeling.models.gpp_vae import GPP_VAE_ts


from generative_ts.paths import PROJECT_ROOT
SAVES_ROOT = ARTIFACT_SAVES_ROOT / "GPP_VAE"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Create a zero-shot GPP_VAE run by transferring compatible weights.")
    ap.add_argument("--source-run", type=str, required=True)
    ap.add_argument("--target-config", type=str, required=True)
    ap.add_argument("--tag", type=str, default="zeroshot")
    return ap.parse_args()


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    source_run = Path(args.source_run)
    if not source_run.is_absolute():
        source_run = PROJECT_ROOT / source_run
    if not source_run.exists():
        raise FileNotFoundError(f"source run not found: {source_run}")

    target_config = Path(args.target_config)
    if not target_config.is_absolute():
        target_config = PROJECT_ROOT / target_config
    if not target_config.exists():
        raise FileNotFoundError(f"target config not found: {target_config}")

    src_cfg = _load_json(source_run / "config.json")
    tgt_cfg = _load_json(target_config)

    checkpoint_path = source_run / "model_GPP_VAE.pth"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint

    model = GPP_VAE_ts(tgt_cfg["model"])
    target_state = model.state_dict()
    filtered = {k: v for k, v in state.items() if k in target_state and tuple(v.shape) == tuple(target_state[k].shape)}
    missing_keys, unexpected_keys = model.load_state_dict(filtered, strict=False)

    ts = datetime.now().strftime("%y%m%d_%H%M%S")
    ds_name = Path(str(tgt_cfg["dataset_path"])).name
    run_dir = SAVES_ROOT / f"{ts}_GPP_VAE_lmbd0_data_{ds_name}_{args.tag}"
    run_dir.mkdir(parents=True, exist_ok=False)

    (run_dir / "config.json").write_text(json.dumps(tgt_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    torch.save({"model_state_dict": model.state_dict(), "epoch": 0, "history": {}}, run_dir / "model_GPP_VAE.pth")
    meta = {
        "kind": "zero_shot_transfer",
        "source_run": str(source_run),
        "target_config": str(target_config),
        "source_dataset_path": src_cfg.get("dataset_path"),
        "target_dataset_path": tgt_cfg.get("dataset_path"),
        "loaded_key_count": len(filtered),
        "missing_keys": list(missing_keys),
        "unexpected_keys": list(unexpected_keys),
    }
    (run_dir / "zero_shot_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(str(run_dir))


if __name__ == "__main__":
    main()
