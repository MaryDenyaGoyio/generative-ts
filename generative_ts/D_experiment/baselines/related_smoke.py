from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

import numpy as np

from generative_ts.paths import SAVES_ROOT
from generative_ts.B_pipeline.bandit.baselines import (
    L2TSAgent,
    LARLAgent,
    NeuralPESAgent,
    PSARAgent,
    RNLPSAgent,
    TSGenAgent,
    beta_prior_from_offline,
)
from generative_ts.D_experiment.baselines.smoke_envs import (
    ARLatentBandit,
    HMMGaussianBandit,
    MetaBernoulliBandit,
    SmokeResult,
    make_offline_meta_rewards,
)


def _run_loop(
    algorithm: str,
    task: str,
    horizon: int,
    seed: int,
    select_fn: Callable[[], int],
    update_fn: Callable[[int, float], None],
    reward_fn: Callable[[int], float],
    optimal_mean_fn: Callable[[], float],
    mean_reward_fn: Callable[[int], float],
    pre_step_fn: Callable[[], None] | None = None,
    notes: str = "",
) -> SmokeResult:
    cumulative_reward = 0.0
    cumulative_regret = 0.0
    for _ in range(horizon):
        if pre_step_fn is not None:
            pre_step_fn()
        action = int(select_fn())
        cumulative_regret += optimal_mean_fn() - mean_reward_fn(action)
        reward = float(reward_fn(action))
        cumulative_reward += reward
        update_fn(action, reward)
    return SmokeResult(
        algorithm=algorithm,
        task=task,
        horizon=horizon,
        cumulative_reward=float(cumulative_reward),
        cumulative_regret=float(cumulative_regret),
        seed=int(seed),
        notes=notes,
    )


def run_l2ts(seed: int, horizon: int) -> SmokeResult:
    env = HMMGaussianBandit(seed=seed, horizon=horizon)
    agent = L2TSAgent(
        transition=env.transition,
        emission=env.emission,
        num_actions=2,
        reward_var=env.reward_std**2 + 0.05,
        seed=seed,
    )
    current_x = {"value": 0}

    def pre_step() -> None:
        current_x["value"] = env.step_context()

    return _run_loop(
        algorithm="L2TS",
        task="HMMGaussianBandit",
        horizon=horizon,
        seed=seed,
        select_fn=lambda: agent.select(current_x["value"]),
        update_fn=agent.update,
        reward_fn=env.reward,
        optimal_mean_fn=env.optimal_mean,
        mean_reward_fn=env.mean_reward,
        pre_step_fn=pre_step,
        notes="Known HMM filter smoke test; original online-EM code is vendored in repos/hmm-bandits.",
    )


def run_larl(seed: int, horizon: int) -> SmokeResult:
    env = ARLatentBandit(seed=seed, horizon=horizon, num_actions=2)
    agent = LARLAgent(num_actions=2, s=2, alpha=1.0, lambda_reg=1.0, seed=seed)
    return _run_loop(
        algorithm="LARL",
        task="ARLatentBandit",
        horizon=horizon,
        seed=seed,
        select_fn=agent.select,
        update_fn=agent.update,
        reward_fn=env.reward,
        optimal_mean_fn=env.optimal_mean,
        mean_reward_fn=env.mean_reward,
        pre_step_fn=env.advance,
        notes="Fixed-s Latent AR LinUCB using the public paper state construction.",
    )


def run_rnlps(seed: int, horizon: int) -> SmokeResult:
    env = ARLatentBandit(seed=seed, horizon=horizon, num_actions=2)
    agent = RNLPSAgent(
        num_actions=2,
        candidate_dim=env.candidates().shape[1],
        feature_dim=12,
        hidden_dim=12,
        train_steps=1,
        lr=5e-3,
        seed=seed,
    )
    candidates = {"value": env.candidates()}

    def pre_step() -> None:
        env.advance()
        candidates["value"] = env.candidates()

    return _run_loop(
        algorithm="RNLPS",
        task="ARLatentBandit",
        horizon=horizon,
        seed=seed,
        select_fn=lambda: agent.select(candidates["value"]),
        update_fn=agent.update,
        reward_fn=env.reward,
        optimal_mean_fn=env.optimal_mean,
        mean_reward_fn=env.mean_reward,
        pre_step_fn=pre_step,
        notes="PyTorch recurrent feature map plus Gaussian linear posterior.",
    )


def run_neuralpes(seed: int, horizon: int) -> SmokeResult:
    env = ARLatentBandit(seed=seed, horizon=horizon, num_actions=2)
    agent = NeuralPESAgent(
        num_actions=2,
        candidate_dim=env.candidates().shape[1],
        ensemble_size=3,
        hidden_dim=12,
        lookback=3,
        train_steps=1,
        lr=5e-3,
        seed=seed,
    )
    candidates = {"value": env.candidates()}

    def pre_step() -> None:
        env.advance()
        candidates["value"] = env.candidates()

    return _run_loop(
        algorithm="NeuralPES",
        task="ARLatentBandit",
        horizon=horizon,
        seed=seed,
        select_fn=lambda: agent.select(candidates["value"]),
        update_fn=agent.update,
        reward_fn=env.reward,
        optimal_mean_fn=env.optimal_mean,
        mean_reward_fn=env.mean_reward,
        pre_step_fn=pre_step,
        notes="Direct implementation because no public NeuralPES repository was found.",
    )


def run_psar(seed: int, horizon: int) -> SmokeResult:
    offline, probs = make_offline_meta_rewards(seed=seed, tasks=50, arms=5, horizon=30)
    prior = beta_prior_from_offline(offline)
    env = MetaBernoulliBandit(probs=probs, seed=seed + 100)
    agent = PSARAgent(prior=prior, num_imagined=64, seed=seed)
    return _run_loop(
        algorithm="PS-AR",
        task="MetaBernoulliBandit",
        horizon=horizon,
        seed=seed,
        select_fn=agent.select,
        update_fn=agent.update,
        reward_fn=env.reward,
        optimal_mean_fn=env.optimal_mean,
        mean_reward_fn=lambda a: float(env.probs[int(a)]),
        notes="Bernoulli finite-population imputation smoke test.",
    )


def run_tsgen(seed: int, horizon: int) -> SmokeResult:
    offline, probs = make_offline_meta_rewards(seed=seed + 1, tasks=50, arms=5, horizon=30)
    prior = beta_prior_from_offline(offline)
    env = MetaBernoulliBandit(probs=probs, seed=seed + 200)
    agent = TSGenAgent(prior=prior, seed=seed)
    return _run_loop(
        algorithm="TS-Gen",
        task="MetaBernoulliBandit",
        horizon=horizon,
        seed=seed,
        select_fn=agent.select,
        update_fn=agent.update,
        reward_fn=env.reward,
        optimal_mean_fn=env.optimal_mean,
        mean_reward_fn=lambda a: float(env.probs[int(a)]),
        notes="Generative posterior sample of a complete Bernoulli task.",
    )


RUNNERS: dict[str, Callable[[int, int], SmokeResult]] = {
    "l2ts": run_l2ts,
    "larl": run_larl,
    "rnlps": run_rnlps,
    "neuralpes": run_neuralpes,
    "psar": run_psar,
    "tsgen": run_tsgen,
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Run lightweight smoke tests for related baseline adapters.")
    ap.add_argument("--algorithms", nargs="*", default=list(RUNNERS), choices=list(RUNNERS))
    ap.add_argument("--horizon", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--out",
        type=Path,
        default=SAVES_ROOT / "related_baselines/smoke_results.json",
    )
    args = ap.parse_args()

    results = []
    for i, name in enumerate(args.algorithms):
        result = RUNNERS[name](args.seed + i, args.horizon)
        results.append(result.as_dict())
        print(
            f"{result.algorithm:10s} task={result.task:20s} "
            f"T={result.horizon:3d} reward={result.cumulative_reward:8.3f} "
            f"regret={result.cumulative_regret:8.3f}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
