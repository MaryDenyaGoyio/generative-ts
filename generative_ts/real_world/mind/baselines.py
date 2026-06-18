from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]

import sys

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from generative_ts.baselines.related_algorithms import (  # noqa: E402
    LARLAgent,
    NeuralPESAgent,
    PSARAgent,
    RNLPSAgent,
    TSGenAgent,
    BetaPrior,
)
from generative_ts.dataset.mind_bandit import (  # noqa: E402
    MINDRoundBundle,
    build_mind_bandit_bundle,
    bundle_summary,
)
from generative_ts.exp.run_mind_gppvae_quick_compare import (  # noqa: E402
    LinearTSConfig,
    _aggregate_rollouts,
    _linear_ts_config_from_dict,
    _parse_float_grid,
    _parse_int_grid,
    _policy_feature,
    _require_cuda,
    _rollout_linear_ts,
    _rollout_random,
    _rounds_from_bundle,
    _save_json,
    _slice_bundle,
    _tune_linear_ts_baseline,
    _train_linear_logistic_baseline,
)


@dataclass(frozen=True)
class RelatedBaselineConfig:
    algorithm: str
    label: str
    params: dict[str, Any]


def _set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))


def _build_splits(args: argparse.Namespace) -> tuple[MINDRoundBundle, MINDRoundBundle, MINDRoundBundle]:
    validation_rounds = int(args.validation_rounds)
    if bool(args.stream_public_week) and validation_rounds <= 0:
        validation_rounds = int(args.max_dev_rounds)

    mind_tag = {
        "demo": "MINDdemo",
        "small": "MINDsmall",
        "large": "MINDlarge",
    }[str(args.mind_version)]
    cache_dir = PROJECT_ROOT / "repos/datasets/MIND" / (
        "cache_demo" if args.mind_version == "demo" else f"cache_{args.mind_version}"
    )
    split_prefix = f"mind_{args.mind_version}"
    candidate_cap = None if int(args.max_candidates) <= 0 else int(args.max_candidates)
    sample_users = None if int(args.sample_users) <= 0 else int(args.sample_users)

    if bool(args.stream_public_week):
        stream_rounds = int(args.max_train_rounds) + validation_rounds + int(args.max_dev_rounds)
        stream_bundle = build_mind_bandit_bundle(
            mind_zip_path=[
                PROJECT_ROOT / "repos/datasets/MIND" / f"{mind_tag}_train.zip",
                PROJECT_ROOT / "repos/datasets/MIND" / f"{mind_tag}_dev.zip",
            ],
            utils_zip_path=PROJECT_ROOT / "repos/datasets/MIND" / f"{mind_tag}_utils.zip",
            cache_dir=cache_dir,
            split_name=f"{split_prefix}_public_week_stream_realworld_baselines",
            max_candidates=candidate_cap,
            max_history=20,
            max_rounds=stream_rounds,
            seed=int(args.seed),
            sample_user_count=sample_users,
            sample_user_seed=int(args.seed),
        )
        train_bundle = _slice_bundle(
            stream_bundle,
            0,
            int(args.max_train_rounds),
            f"{split_prefix}_public_week_stream_train",
        )
        validation_bundle = _slice_bundle(
            stream_bundle,
            int(args.max_train_rounds),
            int(args.max_train_rounds) + validation_rounds,
            f"{split_prefix}_public_week_stream_validation",
        )
        eval_bundle = _slice_bundle(
            stream_bundle,
            int(args.max_train_rounds) + validation_rounds,
            int(args.max_train_rounds) + validation_rounds + int(args.max_dev_rounds),
            f"{split_prefix}_public_week_stream_eval",
        )
        return train_bundle, validation_bundle, eval_bundle

    train_source_rounds = int(args.max_train_rounds) + max(validation_rounds, 0)
    train_source_bundle = build_mind_bandit_bundle(
        mind_zip_path=PROJECT_ROOT / "repos/datasets/MIND" / f"{mind_tag}_train.zip",
        utils_zip_path=PROJECT_ROOT / "repos/datasets/MIND" / f"{mind_tag}_utils.zip",
        cache_dir=cache_dir,
        split_name=f"{split_prefix}_train_realworld_baselines",
        max_candidates=candidate_cap,
        max_history=20,
        max_rounds=train_source_rounds,
        seed=int(args.seed),
        sample_user_count=sample_users,
        sample_user_seed=int(args.seed),
    )
    if validation_rounds > 0:
        train_bundle = _slice_bundle(train_source_bundle, 0, int(args.max_train_rounds), f"{split_prefix}_train")
        validation_bundle = _slice_bundle(
            train_source_bundle,
            int(args.max_train_rounds),
            int(args.max_train_rounds) + validation_rounds,
            f"{split_prefix}_validation",
        )
    else:
        train_bundle = train_source_bundle
        validation_bundle = build_mind_bandit_bundle(
            mind_zip_path=PROJECT_ROOT / "repos/datasets/MIND" / f"{mind_tag}_dev.zip",
            utils_zip_path=PROJECT_ROOT / "repos/datasets/MIND" / f"{mind_tag}_utils.zip",
            cache_dir=cache_dir,
            split_name=f"{split_prefix}_dev_validation",
            max_candidates=candidate_cap,
            max_history=20,
            max_rounds=int(args.max_dev_rounds),
            seed=int(args.seed) + 1,
            sample_user_count=sample_users,
            sample_user_seed=int(args.seed),
        )
    eval_bundle = build_mind_bandit_bundle(
        mind_zip_path=PROJECT_ROOT / "repos/datasets/MIND" / f"{mind_tag}_dev.zip",
        utils_zip_path=PROJECT_ROOT / "repos/datasets/MIND" / f"{mind_tag}_utils.zip",
        cache_dir=cache_dir,
        split_name=f"{split_prefix}_dev_eval",
        max_candidates=candidate_cap,
        max_history=20,
        max_rounds=int(args.max_dev_rounds),
        seed=int(args.seed) + 1,
        sample_user_count=sample_users,
        sample_user_seed=int(args.seed),
    )
    return train_bundle, validation_bundle, eval_bundle


def _valid_policy_features(item: dict[str, torch.Tensor], device: torch.device) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
    user_context = item["user_context"].to(device)
    candidate_features = item["candidate_features"].to(device)
    mask = item["candidate_mask"].to(device)
    valid = torch.nonzero(mask, as_tuple=False).flatten()
    phi = _policy_feature(user_context, candidate_features).index_select(0, valid)
    return phi.detach().cpu().numpy().astype(np.float32), valid.detach().cpu().numpy(), mask


def _position_beta_prior(train_bundle: MINDRoundBundle, max_rounds: int, prior_strength: float) -> BetaPrior:
    num_positions = int(train_bundle.max_candidates)
    successes = np.zeros(num_positions, dtype=float)
    trials = np.zeros(num_positions, dtype=float)
    warm_count = min(int(max_rounds), train_bundle.num_rounds)
    start = train_bundle.num_rounds - warm_count
    for idx in range(start, train_bundle.num_rounds):
        item = train_bundle.round_dict(idx)
        mask = item["candidate_mask"].cpu().numpy().astype(bool)
        labels = item["labels"].cpu().numpy().astype(float)
        trials[: mask.size] += mask.astype(float)
        successes[: labels.size] += labels * mask.astype(float)
    alpha = float(prior_strength) + successes
    beta = float(prior_strength) + np.maximum(trials - successes, 0.0)
    return BetaPrior(alpha=alpha, beta=beta)


def _make_related_agent(
    cfg: RelatedBaselineConfig,
    train_bundle: MINDRoundBundle,
    warm_start_rounds: int,
    candidate_dim: int,
    seed: int,
    device: torch.device,
) -> Any:
    num_positions = int(train_bundle.max_candidates)
    if cfg.algorithm == "LARL":
        return LARLAgent(
            num_actions=num_positions,
            s=int(cfg.params["s"]),
            alpha=float(cfg.params["alpha"]),
            lambda_reg=float(cfg.params.get("lambda_reg", 1.0)),
            seed=seed,
        )
    if cfg.algorithm == "RNLPS":
        return RNLPSAgent(
            num_actions=num_positions,
            candidate_dim=candidate_dim,
            feature_dim=int(cfg.params["feature_dim"]),
            hidden_dim=int(cfg.params["hidden_dim"]),
            train_steps=int(cfg.params["train_steps"]),
            lr=float(cfg.params["lr"]),
            max_train_examples=int(cfg.params["max_train_examples"]),
            seed=seed,
            device=device,
        )
    if cfg.algorithm == "NeuralPES":
        return NeuralPESAgent(
            num_actions=num_positions,
            candidate_dim=candidate_dim,
            ensemble_size=int(cfg.params["ensemble_size"]),
            hidden_dim=int(cfg.params["hidden_dim"]),
            lookback=int(cfg.params["lookback"]),
            train_steps=int(cfg.params["train_steps"]),
            lr=float(cfg.params["lr"]),
            max_train_examples=int(cfg.params["max_train_examples"]),
            seed=seed,
            device=device,
        )
    if cfg.algorithm == "TS-Gen-position":
        prior = _position_beta_prior(train_bundle, warm_start_rounds, float(cfg.params["prior_strength"]))
        return TSGenAgent(prior=prior, seed=seed)
    if cfg.algorithm == "PS-AR-position":
        prior = _position_beta_prior(train_bundle, warm_start_rounds, float(cfg.params["prior_strength"]))
        return PSARAgent(prior=prior, num_imagined=int(cfg.params["num_imagined"]), seed=seed)
    raise ValueError(cfg.algorithm)


def _warm_start_related_agent(
    agent: Any,
    cfg: RelatedBaselineConfig,
    train_bundle: MINDRoundBundle,
    warm_start_rounds: int,
    device: torch.device,
) -> None:
    warm_count = min(int(warm_start_rounds), train_bundle.num_rounds)
    start = train_bundle.num_rounds - warm_count
    for idx in range(start, train_bundle.num_rounds):
        item = train_bundle.round_dict(idx)
        logged_action = int(item["logged_action"].item())
        reward = float(item["logged_reward"].item())
        if cfg.algorithm in {"RNLPS", "NeuralPES"}:
            candidates, valid_positions, _ = _valid_policy_features(item, device)
            matches = np.where(valid_positions == logged_action)[0]
            if matches.size == 0:
                continue
            local_action = int(matches[0])
            if cfg.algorithm == "RNLPS":
                agent._last_history = np.asarray(agent.history, dtype=np.float32).copy()
                agent._last_candidate = candidates[local_action].copy()
                agent.update(logged_action, reward)
            else:
                agent._last_candidate = candidates[local_action].copy()
                agent.update(logged_action, reward)
            continue
        if cfg.algorithm == "LARL":
            agent._last_state = agent._state()
        agent.update(logged_action, reward)


def _rollout_related(
    cfg: RelatedBaselineConfig,
    rounds: list[dict[str, torch.Tensor]],
    train_bundle: MINDRoundBundle,
    warm_start_rounds: int,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    example_phi = _policy_feature(rounds[0]["user_context"].to(device), rounds[0]["candidate_features"].to(device))
    agent = _make_related_agent(
        cfg,
        train_bundle=train_bundle,
        warm_start_rounds=warm_start_rounds,
        candidate_dim=int(example_phi.shape[-1]),
        seed=int(seed),
        device=device,
    )
    _warm_start_related_agent(agent, cfg, train_bundle, warm_start_rounds, device)
    rng = np.random.default_rng(int(seed))

    rewards: list[float] = []
    regrets: list[float] = []
    actions: list[int] = []
    fallbacks = 0
    for item in rounds:
        labels = item["labels"].to(device)
        mask = item["candidate_mask"].to(device)
        valid = torch.nonzero(mask, as_tuple=False).flatten()
        if cfg.algorithm in {"RNLPS", "NeuralPES"}:
            candidates, valid_positions, _ = _valid_policy_features(item, device)
            local_action = int(agent.select(candidates))
            action = int(valid_positions[local_action])
        elif cfg.algorithm == "LARL":
            proposed = int(agent.select())
            if proposed < int(mask.numel()) and bool(mask[proposed].item()):
                action = proposed
            else:
                fallbacks += 1
                action = int(valid[int(rng.integers(valid.numel()))].item())
        else:
            proposed = int(agent.select())
            if proposed < int(mask.numel()) and bool(mask[proposed].item()):
                action = proposed
            else:
                fallbacks += 1
                action = int(valid[int(rng.integers(valid.numel()))].item())

        reward = float(labels[action].item())
        optimal = float(labels[mask].max().item()) if bool(mask.any().item()) else 0.0
        if cfg.algorithm in {"RNLPS", "NeuralPES"}:
            agent.update(action, reward)
        else:
            agent.update(action, reward)
        actions.append(action)
        rewards.append(reward)
        regrets.append(optimal - reward)

    return {"actions": actions, "rewards": rewards, "regrets": regrets, "fallback_invalid_actions": int(fallbacks)}


def _related_grid(*, include_larl: bool) -> dict[str, list[RelatedBaselineConfig]]:
    grid: dict[str, list[RelatedBaselineConfig]] = {}
    if include_larl:
        grid["LARL"] = [
            RelatedBaselineConfig("LARL", f"s={s},alpha={alpha:g}", {"s": s, "alpha": alpha, "lambda_reg": 1.0})
            for s in [2, 4, 8]
            for alpha in [0.5, 1.0]
        ]
    grid.update(
        {
            "RNLPS": [
            RelatedBaselineConfig(
                "RNLPS",
                f"steps={steps},lr={lr:g}",
                {
                    "feature_dim": 16,
                    "hidden_dim": 16,
                    "train_steps": steps,
                    "lr": lr,
                    "max_train_examples": 64,
                },
            )
            for steps in [1, 2]
            for lr in [3e-3, 1e-2]
            ],
            "NeuralPES": [
            RelatedBaselineConfig(
                "NeuralPES",
                f"steps={steps},lr={lr:g}",
                {
                    "ensemble_size": 3,
                    "hidden_dim": 16,
                    "lookback": 4,
                    "train_steps": steps,
                    "lr": lr,
                    "max_train_examples": 64,
                },
            )
            for steps in [1]
            for lr in [3e-3, 1e-2]
            ],
            "TS-Gen-position": [
            RelatedBaselineConfig("TS-Gen-position", f"prior={prior:g}", {"prior_strength": prior})
            for prior in [0.5, 1.0, 2.0]
            ],
            "PS-AR-position": [
            RelatedBaselineConfig("PS-AR-position", f"prior={prior:g},M=64", {"prior_strength": prior, "num_imagined": 64})
            for prior in [0.5, 1.0, 2.0]
            ],
        }
    )
    return grid


def _select_related_configs(
    grid: dict[str, list[RelatedBaselineConfig]],
    validation_rounds: list[dict[str, torch.Tensor]],
    train_bundle: MINDRoundBundle,
    warm_start_rounds: int,
    device: torch.device,
    reps: int,
    seed: int,
    out_dir: Path,
) -> tuple[dict[str, RelatedBaselineConfig], dict[str, Any]]:
    selected: dict[str, RelatedBaselineConfig] = {}
    tuning: dict[str, Any] = {}
    for alg, configs in grid.items():
        rows = []
        best_row = None
        for cfg_idx, cfg in enumerate(configs):
            rollouts = [
                _rollout_related(
                    cfg,
                    validation_rounds,
                    train_bundle=train_bundle,
                    warm_start_rounds=warm_start_rounds,
                    device=device,
                    seed=int(seed) + 10000 * (cfg_idx + 1) + rep,
                )
                for rep in range(int(reps))
            ]
            metrics = _aggregate_rollouts(rollouts)
            row = {
                "algorithm": alg,
                "label": cfg.label,
                "params": cfg.params,
                "validation_cumulative_reward_mean": float(metrics["cumulative_reward_mean"]),
                "validation_cumulative_reward_std": float(metrics["cumulative_reward_std"]),
                "validation_ctr_mean": float(metrics["avg_reward_mean"]),
                "fallback_invalid_actions_mean": float(np.mean([r.get("fallback_invalid_actions", 0) for r in rollouts])),
                "n_reps": int(reps),
            }
            rows.append(row)
            if best_row is None or (
                row["validation_cumulative_reward_mean"],
                row["validation_ctr_mean"],
                -row["fallback_invalid_actions_mean"],
            ) > (
                best_row["validation_cumulative_reward_mean"],
                best_row["validation_ctr_mean"],
                -best_row["fallback_invalid_actions_mean"],
            ):
                best_row = row
            _save_json(out_dir / "related_baseline_tuning_partial.json", tuning | {alg: {"grid": rows, "best": best_row}})
        assert best_row is not None
        selected[alg] = RelatedBaselineConfig(alg, str(best_row["label"]), dict(best_row["params"]))
        tuning[alg] = {"grid": rows, "best": best_row}
        print(
            f"[RELATED TUNE] {alg} best={best_row['label']} "
            f"reward={best_row['validation_cumulative_reward_mean']:.3f} "
            f"ctr={best_row['validation_ctr_mean']:.4f}",
            flush=True,
        )
    return selected, tuning


def _plot_rollouts(policy_rollouts: dict[str, list[dict[str, Any]]], policy_metrics: dict[str, dict[str, Any]], out_path: Path) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(8.4, 4.6))
    for name, rollouts in policy_rollouts.items():
        mean_rewards = np.asarray(policy_metrics[name]["mean_rewards"], dtype=np.float32)
        rounds = np.arange(1, mean_rewards.size + 1)
        ax.plot(rounds, mean_rewards.cumsum(), linewidth=2.0, label=name)
    ax.set_title("MIND real-world replay: cumulative reward")
    ax.set_xlabel("round")
    ax.set_ylabel("cumulative reward")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _summary_table(policy_metrics: dict[str, dict[str, Any]], random_name: str = "random") -> list[dict[str, Any]]:
    random_ctr = float(policy_metrics.get(random_name, {}).get("avg_reward_mean", 0.0))
    rows = []
    for name, metrics in sorted(policy_metrics.items(), key=lambda kv: kv[1]["cumulative_reward_mean"], reverse=True):
        ctr = float(metrics["avg_reward_mean"])
        rows.append(
            {
                "method": name,
                "n_reps": int(metrics["n_reps"]),
                "cumulative_reward_mean": float(metrics["cumulative_reward_mean"]),
                "cumulative_reward_std": float(metrics["cumulative_reward_std"]),
                "ctr": ctr,
                "cumulative_regret_mean": float(metrics["cumulative_regret_mean"]),
                "cumulative_regret_std": float(metrics["cumulative_regret_std"]),
                "ctr_lift_vs_random": float((ctr - random_ctr) / random_ctr) if random_ctr > 0 else math.nan,
            }
        )
    return rows


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run MIND real-world replay baselines beyond the quick GPPVAE comparison.")
    ap.add_argument("--mind-version", choices=["demo", "small", "large"], default="small")
    ap.add_argument("--max-train-rounds", type=int, default=4096)
    ap.add_argument("--validation-rounds", type=int, default=1024)
    ap.add_argument("--max-dev-rounds", type=int, default=1024)
    ap.add_argument("--ts-rounds", type=int, default=256)
    ap.add_argument("--max-candidates", type=int, default=0)
    ap.add_argument("--sample-users", type=int, default=10000)
    ap.add_argument("--stream-public-week", action="store_true", default=True)
    ap.add_argument("--no-stream-public-week", dest="stream_public_week", action="store_false")
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--eval-reps", type=int, default=3)
    ap.add_argument("--warm-start-rounds", type=int, default=256)
    ap.add_argument("--baseline-tune-rounds", type=int, default=128)
    ap.add_argument("--baseline-tune-reps", type=int, default=2)
    ap.add_argument("--linear-prior-grid", type=str, default="1.0,10.0")
    ap.add_argument("--linear-reward-noise-grid", type=str, default="0.25,0.5")
    ap.add_argument("--linear-sample-scale-grid", type=str, default="0.5,0.75")
    ap.add_argument("--sw-window-grid", type=str, default="64,256,512")
    ap.add_argument("--ds-discount-grid", type=str, default="0.97,0.995,1.0")
    ap.add_argument("--linear-logistic-epochs", type=int, default=20)
    ap.add_argument("--linear-logistic-lr", type=float, default=1e-2)
    ap.add_argument("--linear-logistic-weight-decay", type=float, default=1e-4)
    ap.add_argument("--reuse-quick-compare-dir", type=Path, default=PROJECT_ROOT / "saves/MIND_GPPVAE_BANDIT/_quick_compare_latest")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--include-larl", action="store_true", help="Run the expensive fixed-position LARL adapter.")
    ap.add_argument("--max-larl-actions", type=int, default=64, help="Refuse position-LARL if padded candidate count exceeds this.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    device = _require_cuda()
    _set_seed(int(args.seed))
    torch.set_float32_matmul_precision("high")

    run_name = datetime.now().strftime("%y%m%d_%H%M%S_%f") + "_MIND_REALWORLD_BASELINES"
    out_dir = args.out_dir or (PROJECT_ROOT / "generative_ts" / "artifacts" / "saves" / "MIND_REALWORLD_BASELINES" / run_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    live_dir = PROJECT_ROOT / "generative_ts" / "artifacts" / "saves" / "MIND_REALWORLD_BASELINES" / "_latest"

    train_bundle, validation_bundle, eval_bundle = _build_splits(args)
    rounds = _rounds_from_bundle(eval_bundle, limit=int(args.ts_rounds))
    validation_policy_rounds = _rounds_from_bundle(validation_bundle, limit=int(args.baseline_tune_rounds))
    if not rounds:
        raise RuntimeError("empty evaluation rounds")
    if not validation_policy_rounds:
        raise RuntimeError("empty validation rounds")

    run_meta = {
        "run_name": run_name,
        "device": str(device),
        "cuda": {
            "sys_executable": sys.executable,
            "torch_version": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "is_available": bool(torch.cuda.is_available()),
            "device_count": int(torch.cuda.device_count()),
            "device_name": torch.cuda.get_device_name(0),
        },
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "train_summary": bundle_summary(train_bundle),
        "validation_summary": bundle_summary(validation_bundle),
        "eval_summary": bundle_summary(eval_bundle),
        "tested_condition": {
            "target": "MIND real-world replay over displayed candidate sets",
            "fixed_variables": {
                "split": "public-week chronological stream" if args.stream_public_week else "train/dev split",
                "train_rounds": int(train_bundle.num_rounds),
                "validation_rounds": int(validation_bundle.num_rounds),
                "eval_rounds_available": int(eval_bundle.num_rounds),
                "eval_rounds_used": int(len(rounds)),
                "warm_start_rounds": int(args.warm_start_rounds),
                "eval_reps": int(args.eval_reps),
            },
            "changed_variables": "policy/baseline algorithm and validation-selected hyperparameters",
            "success_criteria": "higher replay cumulative reward / CTR within displayed candidate sets",
        },
    }
    _save_json(out_dir / "run_meta.json", run_meta)

    print(f"[RUN] {run_name}", flush=True)
    print(f"[CUDA] {torch.cuda.get_device_name(0)} | torch={torch.__version__} cuda={torch.version.cuda}", flush=True)
    print(f"[TRAIN] {train_bundle.num_rounds} [VAL] {validation_bundle.num_rounds} [EVAL] {eval_bundle.num_rounds}", flush=True)
    print(f"[EVAL USED] rounds={len(rounds)} reps={args.eval_reps}", flush=True)

    linear_logistic_metrics = _train_linear_logistic_baseline(
        train_bundle=train_bundle,
        validation_bundle=validation_bundle,
        eval_bundle=eval_bundle,
        device=device,
        epochs=int(args.linear_logistic_epochs),
        batch_size=32,
        lr=float(args.linear_logistic_lr),
        weight_decay=float(args.linear_logistic_weight_decay),
        seed=int(args.seed),
    )
    _save_json(out_dir / "linear_logistic_metrics.json", linear_logistic_metrics)
    linear_ts_prior_mean = torch.tensor(linear_logistic_metrics["linear_ts_prior_mean"], device=device, dtype=torch.float32)

    prior_grid = _parse_float_grid(args.linear_prior_grid)
    noise_grid = _parse_float_grid(args.linear_reward_noise_grid)
    sample_scale_grid = _parse_float_grid(args.linear_sample_scale_grid)
    window_grid = _parse_int_grid(args.sw_window_grid)
    discount_grid = _parse_float_grid(args.ds_discount_grid)
    selected_linear_ts_cfgs: dict[str, LinearTSConfig] = {}
    baseline_tuning: dict[str, Any] = {
        "selection_metric": "validation_cumulative_reward_mean",
        "linear_ts_prior_mean": "offline_linear_logistic",
    }
    vanilla_equivalent_window = int(args.warm_start_rounds) + max(len(validation_policy_rounds), len(rounds))
    window_grid = sorted(set(window_grid + [vanilla_equivalent_window]))
    discount_grid = sorted(set(discount_grid + [1.0]))
    for policy_name, mode in [("vanilla-TS", "vanilla"), ("SW-TS", "sw"), ("DS-TS", "ds")]:
        result = _tune_linear_ts_baseline(
            mode=mode,
            validation_rounds=validation_policy_rounds,
            train_bundle=train_bundle,
            warm_start_rounds=int(args.warm_start_rounds),
            device=device,
            prior_mean=linear_ts_prior_mean,
            prior_grid=prior_grid,
            noise_grid=noise_grid,
            sample_scale_grid=sample_scale_grid,
            window_grid=window_grid,
            discount_grid=discount_grid,
            base_window=64,
            base_discount=0.97,
            reps=int(args.baseline_tune_reps),
            seed=int(args.seed) + 2000,
        )
        baseline_tuning[policy_name] = result
        selected_linear_ts_cfgs[policy_name] = _linear_ts_config_from_dict(result["best"]["config"])
        print(
            f"[LINEAR TUNE] {policy_name} best={result['best']['config']} "
            f"reward={result['best']['validation_cumulative_reward_mean']:.3f}",
            flush=True,
        )
    _save_json(out_dir / "linear_ts_tuning.json", baseline_tuning)

    include_larl = bool(args.include_larl)
    larl_skip_reason = ""
    if include_larl and int(train_bundle.max_candidates) > int(args.max_larl_actions):
        include_larl = False
        larl_skip_reason = (
            f"requested but skipped: padded candidate positions={train_bundle.max_candidates} exceeds "
            f"--max-larl-actions={args.max_larl_actions}; position-LARL would require large per-position "
            "LinUCB matrices and is not a faithful variable-candidate contextual adapter"
        )

    selected_related, related_tuning = _select_related_configs(
        _related_grid(include_larl=include_larl),
        validation_policy_rounds,
        train_bundle=train_bundle,
        warm_start_rounds=int(args.warm_start_rounds),
        device=device,
        reps=int(args.baseline_tune_reps),
        seed=int(args.seed) + 3000,
        out_dir=out_dir,
    )
    _save_json(out_dir / "related_baseline_tuning.json", related_tuning)

    policy_rollouts: dict[str, list[dict[str, Any]]] = {
        "random": [],
        "vanilla-TS": [],
        "SW-TS": [],
        "DS-TS": [],
    }
    for name in selected_related:
        policy_rollouts[name] = []

    for rep in range(int(args.eval_reps)):
        seed = int(args.seed) + 1000 + rep
        policy_rollouts["random"].append(_rollout_random(rounds, device=device, seed=seed))
        for name, mode in [("vanilla-TS", "vanilla"), ("SW-TS", "sw"), ("DS-TS", "ds")]:
            policy_rollouts[name].append(
                _rollout_linear_ts(
                    rounds,
                    train_bundle=train_bundle,
                    warm_start_rounds=int(args.warm_start_rounds),
                    device=device,
                    mode=mode,
                    cfg=selected_linear_ts_cfgs[name],
                    seed=seed,
                    prior_mean=linear_ts_prior_mean,
                )
            )
        for name, cfg in selected_related.items():
            policy_rollouts[name].append(
                _rollout_related(
                    cfg,
                    rounds,
                    train_bundle=train_bundle,
                    warm_start_rounds=int(args.warm_start_rounds),
                    device=device,
                    seed=seed + 5000,
                )
            )
        print(f"[EVAL REP {rep}] done", flush=True)
        _save_json(out_dir / "policy_rollouts_partial.json", policy_rollouts)

    policy_metrics = {name: _aggregate_rollouts(rollouts) for name, rollouts in policy_rollouts.items()}

    quick_dir = Path(args.reuse_quick_compare_dir)
    reused_quick_compare: dict[str, Any] = {"source": str(quick_dir), "loaded": False}
    if quick_dir.exists():
        quick_metrics_path = quick_dir / "policy_metrics.json"
        quick_rollouts_path = quick_dir / "policy_rollouts.json"
        if quick_metrics_path.exists() and quick_rollouts_path.exists():
            quick_metrics = json.loads(quick_metrics_path.read_text(encoding="utf-8"))
            quick_rollouts = json.loads(quick_rollouts_path.read_text(encoding="utf-8"))
            for name in ["gen-TS"]:
                if name in quick_metrics and name in quick_rollouts:
                    policy_metrics[name] = quick_metrics[name]
                    policy_rollouts[name] = quick_rollouts[name]
            reused_quick_compare = {
                "source": str(quick_dir),
                "loaded": True,
                "reused_policies": [name for name in ["gen-TS"] if name in policy_metrics],
                "note": "gen-TS was reused from the existing quick-compare artifact on the same MIND split/protocol.",
            }

    unsupported = {
        "L2TS": "not run: current adapter assumes a discrete HMM observation model, not variable-size contextual MIND candidate sets",
    }
    if not include_larl:
        unsupported["LARL"] = larl_skip_reason or (
            "not run by default for raw MIND: the available adapter treats padded candidate positions as fixed arms; "
            "this is both computationally heavy and not a faithful variable-candidate contextual LARL implementation"
        )
    adapter_notes = {
        "LARL": "position-arm adapter; does not use article/context features and falls back if a padded position is selected",
        "RNLPS": "variable-candidate adapter using user/article interaction features",
        "NeuralPES": "variable-candidate adapter using user/article interaction features",
        "TS-Gen-position": "fixed candidate-position Bernoulli adapter; not a full TS-Gen potential-outcome generator for MIND articles",
        "PS-AR-position": "fixed candidate-position Bernoulli adapter; not a full autoregressive outcome generator for MIND articles",
    }

    summary = _summary_table(policy_metrics)
    _save_json(out_dir / "policy_rollouts.json", policy_rollouts)
    _save_json(out_dir / "policy_metrics.json", policy_metrics)
    _save_json(out_dir / "summary_table.json", summary)
    _save_json(out_dir / "unsupported_baselines.json", unsupported)
    _save_json(out_dir / "adapter_notes.json", adapter_notes)
    _save_json(out_dir / "reused_quick_compare.json", reused_quick_compare)
    _plot_rollouts(policy_rollouts, policy_metrics, out_dir / "policy_rollout_curves.png")

    if live_dir.exists():
        shutil.rmtree(live_dir)
    shutil.copytree(out_dir, live_dir)

    print("[SUMMARY]", flush=True)
    for row in summary:
        print(
            f"{row['method']}: reward={row['cumulative_reward_mean']:.3f}±{row['cumulative_reward_std']:.3f} "
            f"CTR={row['ctr']:.4f} regret={row['cumulative_regret_mean']:.3f}",
            flush=True,
        )
    print(f"[SAVE] {out_dir}", flush=True)


if __name__ == "__main__":
    main()
