from __future__ import annotations

import argparse
import json
import random
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LIVE_DIR = PROJECT_ROOT / "generative_ts" / "artifacts" / "saves" / "MIND_GPPVAE_BANDIT" / "_latest"

import sys

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from generative_ts.dataset.mind_bandit import (
    MINDRoundDataset,
    MINDWindowDataset,
    build_mind_bandit_bundle,
    bundle_summary,
)
from generative_ts.models.mind_gppvae_bandit import MINDGPPVAEBandit


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def _evaluate_loss(
    model: MINDGPPVAEBandit,
    loader: DataLoader,
    device: torch.device,
    kl_weight: float,
    chosen_action_nll_weight: float,
    all_candidate_nll_weight: float,
    candidate_set_nll_weight: float,
    prior_entropy_weight: float,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] | None = None
    count = 0
    with torch.no_grad():
        for batch in loader:
            batch = _to_device(batch, device)
            out = model(
                batch,
                chosen_action_nll_weight=chosen_action_nll_weight,
                kl_weight=kl_weight,
                all_candidate_nll_weight=all_candidate_nll_weight,
                candidate_set_nll_weight=candidate_set_nll_weight,
                prior_entropy_weight=prior_entropy_weight,
            )
            batch_size = int(batch["user_context"].shape[0])
            count += batch_size
            if totals is None:
                totals = {key: 0.0 for key in out}
            for key in totals:
                totals[key] += float(out[key].item()) * batch_size
    if count == 0:
        return {} if totals is None else totals
    return {key: value / count for key, value in (totals or {}).items()}


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _fill_missing_metrics(metrics: dict[str, float], reference: dict[str, float]) -> dict[str, float]:
    if metrics:
        return metrics
    return {key: float("nan") for key in reference}


def _plot_loss_curve(log_rows: list[dict[str, float]], out_path: Path) -> None:
    if not log_rows:
        return
    epochs = [row["epoch"] for row in log_rows]
    fig, ax = plt.subplots(figsize=(5.6, 3.5))
    ax.plot(epochs, [row["train_loss"] for row in log_rows], marker="o", linewidth=2.0, label="train")
    ax.plot(epochs, [row["dev_loss"] for row in log_rows], marker="s", linewidth=2.0, label="validation")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title("MIND-GPPVAE loss by epoch")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_component_curve(log_rows: list[dict[str, float]], out_path: Path) -> None:
    if not log_rows:
        return
    epochs = [row["epoch"] for row in log_rows]
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.3))

    axes[0].plot(epochs, [row["train_all_candidate_nll"] for row in log_rows], marker="o", linewidth=1.8, label="train")
    axes[0].plot(epochs, [row["dev_all_candidate_nll"] for row in log_rows], marker="s", linewidth=1.8, label="validation")
    axes[0].set_title("candidate-label BCE")
    axes[0].set_xlabel("epoch")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(frameon=False)

    axes[1].plot(epochs, [row["train_kl"] for row in log_rows], marker="o", linewidth=1.8, label="train")
    axes[1].plot(epochs, [row["dev_kl"] for row in log_rows], marker="s", linewidth=1.8, label="validation")
    axes[1].set_title("KL")
    axes[1].set_xlabel("epoch")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(epochs, [row["train_avg_post_var"] for row in log_rows], marker="o", linewidth=1.8, label="train")
    axes[2].plot(epochs, [row["dev_avg_post_var"] for row in log_rows], marker="s", linewidth=1.8, label="validation")
    axes[2].set_title("avg posterior var")
    axes[2].set_xlabel("epoch")
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_ts_curve(ts_metrics: dict[str, Any], out_path: Path) -> None:
    rewards = np.asarray(ts_metrics.get("rewards", []), dtype=np.float32)
    regrets = np.asarray(ts_metrics.get("regrets", []), dtype=np.float32)
    if rewards.size == 0:
        return
    rounds = np.arange(1, rewards.size + 1)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3))

    axes[0].plot(rounds, rewards.cumsum(), linewidth=2.0)
    axes[0].set_title("cumulative reward")
    axes[0].set_xlabel("round")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(rounds, regrets.cumsum(), linewidth=2.0)
    axes[1].set_title("cumulative regret")
    axes[1].set_xlabel("round")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _sync_live_artifacts(save_dir: Path, run_meta: dict[str, Any], log_rows: list[dict[str, float]]) -> None:
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    _save_json(LIVE_DIR / "current_run.json", {"run_dir": str(save_dir), "num_epochs_logged": len(log_rows)})
    _save_json(LIVE_DIR / "run_meta.json", run_meta)
    _save_json(LIVE_DIR / "train_log.json", {"epochs": log_rows})
    for name in ["epoch_metrics.jsonl", "loss_curve.png", "components_curve.png", "ts_curve.png", "ts_metrics.json"]:
        src = save_dir / name
        if src.exists():
            shutil.copy2(src, LIVE_DIR / name)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train and smoke-test a MIND shared-latent GPPVAE bandit model.")
    ap.add_argument(
        "--config",
        type=str,
        default="generative_ts/config/mind_gppvae_bandit.json",
        help="JSON config path",
    )
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-train-rounds", type=int, default=None)
    ap.add_argument("--max-dev-rounds", type=int, default=None)
    ap.add_argument("--ts-rounds", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    config = json.loads(config_path.read_text(encoding="utf-8"))

    dataset_cfg = dict(config["dataset"])
    model_cfg = dict(config["model"])
    train_cfg = dict(config["train"])
    eval_cfg = dict(config["evaluation"])

    if args.epochs is not None:
        train_cfg["epochs"] = int(args.epochs)
    if args.max_train_rounds is not None:
        dataset_cfg["max_train_rounds"] = int(args.max_train_rounds)
    if args.max_dev_rounds is not None:
        dataset_cfg["max_dev_rounds"] = int(args.max_dev_rounds)
    if args.ts_rounds is not None:
        eval_cfg["ts_rounds"] = int(args.ts_rounds)
    if args.batch_size is not None:
        train_cfg["batch_size"] = int(args.batch_size)

    seed = int(dataset_cfg.get("seed", 7))
    _set_seed(seed)

    train_zip = PROJECT_ROOT / dataset_cfg["train_zip"]
    dev_zip = PROJECT_ROOT / dataset_cfg["dev_zip"]
    utils_zip = PROJECT_ROOT / dataset_cfg["utils_zip"]
    cache_dir = PROJECT_ROOT / dataset_cfg.get("cache_dir", "repos/datasets/MIND/cache_demo")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = datetime.now().strftime("%y%m%d_%H%M%S_%f") + "_MIND_GPPVAE_BANDIT"
    save_dir = PROJECT_ROOT / "generative_ts" / "artifacts" / "saves" / "MIND_GPPVAE_BANDIT" / run_name
    save_dir.mkdir(parents=True, exist_ok=True)

    train_bundle = build_mind_bandit_bundle(
        mind_zip_path=train_zip,
        utils_zip_path=utils_zip,
        cache_dir=cache_dir,
        split_name="mind_demo_train",
        max_candidates=int(dataset_cfg["max_candidates"]),
        max_history=int(dataset_cfg["max_history"]),
        max_rounds=dataset_cfg.get("max_train_rounds"),
        seed=seed,
    )
    dev_bundle = build_mind_bandit_bundle(
        mind_zip_path=dev_zip,
        utils_zip_path=utils_zip,
        cache_dir=cache_dir,
        split_name="mind_demo_dev",
        max_candidates=int(dataset_cfg["max_candidates"]),
        max_history=int(dataset_cfg["max_history"]),
        max_rounds=dataset_cfg.get("max_dev_rounds"),
        seed=seed + 1,
    )

    train_ds = MINDWindowDataset(
        train_bundle,
        seq_len=int(dataset_cfg["train_seq_len"]),
        stride=int(dataset_cfg.get("train_stride", dataset_cfg["train_seq_len"])),
    )
    dev_ds = MINDWindowDataset(
        dev_bundle,
        seq_len=int(dataset_cfg.get("eval_seq_len", dataset_cfg["train_seq_len"])),
        stride=int(dataset_cfg.get("eval_stride", dataset_cfg.get("eval_seq_len", dataset_cfg["train_seq_len"]))),
    )
    ts_ds = MINDRoundDataset(dev_bundle, stop=int(eval_cfg["ts_rounds"]))

    train_loader = DataLoader(
        train_ds,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=True,
        num_workers=int(train_cfg.get("num_workers", 0)),
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=False,
        num_workers=int(train_cfg.get("num_workers", 0)),
    )
    model = MINDGPPVAEBandit(feature_dim=int(train_bundle.feature_dim), **model_cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )

    run_meta = {
        "config": {
            "dataset": dataset_cfg,
            "model": model_cfg,
            "train": train_cfg,
            "evaluation": eval_cfg,
        },
        "device": str(device),
        "train_summary": bundle_summary(train_bundle),
        "dev_summary": bundle_summary(dev_bundle),
    }
    _save_json(save_dir / "run_meta.json", run_meta)
    _save_json(save_dir / "current_run.json", {"run_dir": str(save_dir)})
    _save_json(LIVE_DIR / "current_run.json", {"run_dir": str(save_dir), "num_epochs_logged": 0})

    kl_weight = float(train_cfg.get("kl_weight", 1.0))
    chosen_action_nll_weight = float(train_cfg.get("chosen_action_nll_weight", 0.0))
    all_candidate_nll_weight = float(train_cfg.get("all_candidate_nll_weight", 1.0))
    candidate_set_nll_weight = float(train_cfg.get("candidate_set_nll_weight", 0.0))
    prior_entropy_weight = float(train_cfg.get("prior_entropy_weight", 0.0))
    grad_clip = float(train_cfg.get("grad_clip", 0.0))
    epochs = int(train_cfg["epochs"])
    train_log: list[dict[str, float]] = []

    print(f"[RUN] {run_name}")
    print(f"[DEVICE] {device}")
    print(f"[TRAIN ROUNDS] {train_bundle.num_rounds}, windows={len(train_ds)}")
    print(f"[DEV ROUNDS] {dev_bundle.num_rounds}, windows={len(dev_ds)}")
    print(f"[FEATURE DIM] {train_bundle.feature_dim}")
    print(f"[GP INIT LENGTH SCALES HOURS] {model_cfg.get('init_length_scales', '1.0,24.0,168.0')}")
    print(
        "[LOSS WEIGHTS] "
        f"kl={kl_weight:.4f} "
        f"chosen={chosen_action_nll_weight:.4f} "
        f"all_candidate={all_candidate_nll_weight:.4f} "
        f"candidate_set={candidate_set_nll_weight:.4f} "
        f"prior_entropy={prior_entropy_weight:.4f}"
    )

    for epoch in range(epochs):
        model.train()
        running: dict[str, float] | None = None
        seen = 0

        for batch in train_loader:
            batch = _to_device(batch, device)
            out = model(
                batch,
                chosen_action_nll_weight=chosen_action_nll_weight,
                kl_weight=kl_weight,
                all_candidate_nll_weight=all_candidate_nll_weight,
                candidate_set_nll_weight=candidate_set_nll_weight,
                prior_entropy_weight=prior_entropy_weight,
            )
            optimizer.zero_grad(set_to_none=True)
            out["loss"].backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            batch_size = int(batch["user_context"].shape[0])
            seen += batch_size
            if running is None:
                running = {key: 0.0 for key in out}
            for key in running:
                running[key] += float(out[key].item()) * batch_size

        train_metrics = {key: value / max(seen, 1) for key, value in (running or {}).items()}
        dev_metrics = _evaluate_loss(
            model,
            dev_loader,
            device=device,
            kl_weight=kl_weight,
            chosen_action_nll_weight=chosen_action_nll_weight,
            all_candidate_nll_weight=all_candidate_nll_weight,
            candidate_set_nll_weight=candidate_set_nll_weight,
            prior_entropy_weight=prior_entropy_weight,
        )
        dev_metrics = _fill_missing_metrics(dev_metrics, train_metrics)
        train_log.append(
            {
                "epoch": epoch,
                **{f"train_{key}": float(val) for key, val in train_metrics.items()},
                **{f"dev_{key}": float(val) for key, val in dev_metrics.items()},
            }
        )
        _append_jsonl(save_dir / "epoch_metrics.jsonl", train_log[-1])
        _save_json(save_dir / "train_log.json", {"epochs": train_log})
        _plot_loss_curve(train_log, save_dir / "loss_curve.png")
        _plot_component_curve(train_log, save_dir / "components_curve.png")
        _sync_live_artifacts(save_dir, run_meta, train_log)
        print(
            f"[EPOCH {epoch}] "
            f"train_loss={train_metrics['loss']:.4f} "
            f"train_candidate_bce={train_metrics['all_candidate_nll']:.4f} "
            f"train_kl={train_metrics['kl']:.4f} "
            f"train_postvar={train_metrics['avg_post_var']:.4f} "
            f"train_ls={train_metrics['kernel_length_scale']:.4f} "
            f"dev_loss={dev_metrics['loss']:.4f}"
        )

    rounds = [ts_ds[idx] for idx in range(len(ts_ds))]
    ts_metrics = model.run_thompson_rollout(rounds, max_rounds=int(eval_cfg["ts_rounds"]))
    _save_json(save_dir / "ts_metrics.json", ts_metrics)
    _plot_ts_curve(ts_metrics, save_dir / "ts_curve.png")

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "feature_dim": int(train_bundle.feature_dim),
            "model_config": model_cfg,
            "run_meta": run_meta,
            "train_log": train_log,
            "ts_metrics": ts_metrics,
        },
        save_dir / "model.pt",
    )
    _save_json(save_dir / "train_log.json", {"epochs": train_log})
    _sync_live_artifacts(save_dir, run_meta, train_log)

    print(
        f"[TS] rounds={eval_cfg['ts_rounds']} "
        f"cum_reward={ts_metrics['cumulative_reward']:.2f} "
        f"cum_regret={ts_metrics['cumulative_regret']:.2f} "
        f"avg_reward={ts_metrics['avg_reward']:.4f}"
    )
    print(f"[SAVE] {save_dir}")


if __name__ == "__main__":
    main()
