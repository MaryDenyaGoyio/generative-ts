from __future__ import annotations
from generative_ts.paths import SAVES_ROOT as ARTIFACT_SAVES_ROOT

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from generative_ts.paths import PROJECT_ROOT

from generative_ts.B_pipeline.bandit.baselines import LARLAgent, NeuralPESAgent, RNLPSAgent
from generative_ts.D_experiment.synthetic.ps_vs_ts.framework_strength.experiments import (
    AR1LinearEnv,
    DiscountedGaussianTS,
    SlidingWindowGaussianTS,
    StructuredGPNonlinearEnv,
)
from generative_ts.D_experiment.synthetic.ps_vs_ts.run_periodic_forgetting import PeriodicCondition, PeriodicLatentBanditEnv
from generative_ts.A_model.models.gpp_vae.bandit import SpectralGPPVAEBandit, SpectralGPPVAETSAgent
from generative_ts.A_model.models.gpp_vae.spectral_gaussian_latent import SpectralGaussianLatentModel, SpectralGaussianLatentTSAgent


@dataclass(frozen=True)
class EnvSpec:
    setting: str
    condition: str
    horizon: int
    num_actions: int
    seed_offset: int
    params: dict[str, Any]


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(int(seed))


def _periodic_features(env: PeriodicLatentBanditEnv, t: int) -> np.ndarray:
    rows = []
    t_norm = float(t) / max(env.horizon - 1, 1)
    for a in range(env.num_actions):
        one_hot = np.zeros(env.num_actions, dtype=np.float32)
        one_hot[a] = 1.0
        sign = env.signs[int(a)]
        rows.append(np.concatenate([[sign], one_hot, [t_norm, 1.0]]).astype(np.float32))
    return np.asarray(rows, dtype=np.float32)


def _make_env(spec: EnvSpec, seed: int):
    if spec.setting == "ar1":
        sigma_theta = float(spec.params.get("sigma_theta", 0.18))
        rho = float(spec.params["rho"])
        sigma_eps = math.sqrt(rho) * sigma_theta
        return AR1LinearEnv(
            horizon=spec.horizon,
            gamma=float(spec.params.get("gamma", 0.96)),
            sigma_theta=sigma_theta,
            sigma_eps=sigma_eps,
            seed=seed,
        )
    if spec.setting == "periodic":
        cond = PeriodicCondition(
            periodic_amp=float(spec.params["periodic_amp"]),
            period=float(spec.params.get("period", 24.0)),
            drift_amp=float(spec.params.get("drift_amp", 0.25)),
            noise_sigma=float(spec.params.get("noise_sigma", 0.35)),
        )
        return PeriodicLatentBanditEnv(horizon=spec.horizon, condition=cond, seed=seed)
    if spec.setting == "structured":
        return StructuredGPNonlinearEnv(
            horizon=spec.horizon,
            sigma_eps=float(spec.params.get("sigma_eps", 0.25)),
            seed=seed,
            num_actions=3,
        )
    raise ValueError(f"unknown setting: {spec.setting}")


def _features(env, spec: EnvSpec, t: int) -> np.ndarray:
    if spec.setting == "periodic":
        return _periodic_features(env, t)
    return env.candidate_features(t)


def _offline_dataset(spec: EnvSpec, n_sequences: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = _rng(seed)
    features = []
    actions = []
    rewards = []
    for i in range(int(n_sequences)):
        env = _make_env(spec, seed + 1009 * i)
        f_seq = []
        a_seq = []
        r_seq = []
        for t in range(spec.horizon):
            cand = _features(env, spec, t)
            action = int(rng.integers(cand.shape[0]))
            reward = float(env.reward(t, action))
            f_seq.append(cand[action])
            a_seq.append(action)
            r_seq.append(reward)
        features.append(f_seq)
        actions.append(a_seq)
        rewards.append(r_seq)
    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(actions, dtype=np.int64),
        np.asarray(rewards, dtype=np.float32),
    )


def _linear_latent_reward_params(env, spec: EnvSpec) -> tuple[np.ndarray, np.ndarray]:
    if spec.setting == "ar1":
        return np.asarray(env.beta, dtype=float), np.asarray(env.mu, dtype=float)
    if spec.setting == "periodic":
        return np.asarray(env.signs, dtype=float), np.zeros(env.num_actions, dtype=float)
    raise ValueError(f"{spec.setting} does not expose a scalar linear latent observation model")


def _offline_gaussian_latent_dataset(spec: EnvSpec, n_sequences: int, seed: int) -> np.ndarray:
    rng = _rng(seed)
    observations = []
    for i in range(int(n_sequences)):
        env = _make_env(spec, seed + 1009 * i)
        slopes, intercepts = _linear_latent_reward_params(env, spec)
        y_seq = []
        for t in range(spec.horizon):
            action = int(rng.integers(spec.num_actions))
            slope = float(slopes[action])
            if abs(slope) < 1e-12:
                raise ValueError("Cannot transform an action with zero latent slope")
            reward = float(env.reward(t, action))
            y_seq.append((reward - float(intercepts[action])) / slope)
        observations.append(y_seq)
    return np.asarray(observations, dtype=np.float32)


def _true_scalar_latent_kernel(spec: EnvSpec) -> np.ndarray | None:
    if spec.setting == "ar1":
        gamma = float(spec.params.get("gamma", 0.96))
        sigma_theta = float(spec.params.get("sigma_theta", 0.18))
        t = np.arange(spec.horizon, dtype=float)
        tau = np.abs(t[:, None] - t[None, :])
        variance = sigma_theta**2 / max(1.0 - gamma**2, 1e-12)
        return variance * (gamma**tau)
    if spec.setting == "periodic":
        return _make_env(spec, seed=12345).kernel.copy()
    return None


def _kernel_alignment(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    pred = np.asarray(pred, dtype=float)
    target = np.asarray(target, dtype=float)
    mask = ~np.eye(target.shape[0], dtype=bool)
    p = pred[mask]
    q = target[mask]
    p0 = p - p.mean()
    q0 = q - q.mean()
    corr = float((p0 @ q0) / max(np.linalg.norm(p0) * np.linalg.norm(q0), 1e-12))
    rel = float(np.linalg.norm(p - q) / max(np.linalg.norm(q), 1e-12))
    return {"kernel_true_corr_offdiag": corr, "kernel_true_rel_fro_offdiag": rel}


def _train_ours(
    spec: EnvSpec,
    *,
    offline_sequences: int,
    epochs: int,
    batch_size: int,
    lr: float,
    kernel_lr: float,
    reward_std_lr: float | None,
    latent_dim: int,
    rank: int,
    num_frequencies: int,
    frequency_grid: str,
    kernel_bandwidth_scale: float,
    learn_kernel_bandwidth_scale: bool,
    lambda_spec: float,
    lambda_loading: float,
    lambda_residual: float,
    device: torch.device,
    seed: int,
) -> tuple[SpectralGPPVAEBandit, list[dict[str, float]]]:
    features, actions, rewards = _offline_dataset(spec, offline_sequences, seed)
    loader = DataLoader(
        TensorDataset(
            torch.as_tensor(features, dtype=torch.float32),
            torch.as_tensor(actions, dtype=torch.long),
            torch.as_tensor(rewards, dtype=torch.float32),
        ),
        batch_size=int(batch_size),
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    model = SpectralGPPVAEBandit(
        horizon=spec.horizon,
        feature_dim=features.shape[-1],
        latent_dim=int(latent_dim),
        rank=int(rank),
        num_frequencies=int(num_frequencies),
        frequency_grid=str(frequency_grid),
        site_hidden_dims=(32, 32),
        decoder_hidden_dims=(32, 32),
        min_site_std=0.05,
        reward_std_init=max(float(np.std(rewards)), 0.1),
        kernel_bandwidth_scale=float(kernel_bandwidth_scale),
        learn_kernel_bandwidth_scale=bool(learn_kernel_bandwidth_scale),
        lambda_spec=float(lambda_spec),
        lambda_loading=float(lambda_loading),
        lambda_residual=float(lambda_residual),
    ).to(device)
    kernel_param_ids = {id(p) for p in model.kernel.parameters()}
    reward_std_param_ids = {id(model.raw_reward_std)}
    base_params = [p for p in model.parameters() if id(p) not in kernel_param_ids and id(p) not in reward_std_param_ids]
    param_groups = [
        {"params": base_params, "lr": float(lr)},
        {"params": list(model.kernel.parameters()), "lr": float(kernel_lr)},
        {"params": [model.raw_reward_std], "lr": float(lr if reward_std_lr is None else reward_std_lr)},
    ]
    opt = torch.optim.Adam(param_groups)
    history: list[dict[str, float]] = []
    for epoch in range(int(epochs)):
        totals: dict[str, float] = {}
        n_batches = 0
        model.train()
        for f_b, a_b, r_b in loader:
            f_b = f_b.to(device, non_blocking=True)
            a_b = a_b.to(device, non_blocking=True)
            r_b = r_b.to(device, non_blocking=True)
            loss = model.loss(f_b, a_b, r_b, n_samples=1)
            opt.zero_grad()
            loss["total_loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            opt.step()
            model.kernel.sanitize_parameters()
            for k, v in loss.items():
                totals[k] = totals.get(k, 0.0) + float(v.detach().cpu())
            n_batches += 1
        row = {"epoch": float(epoch + 1)}
        for k, v in totals.items():
            row[k] = v / max(n_batches, 1)
        row["reward_std"] = float(model.reward_std.detach().cpu())
        for k, v in model.kernel.debug_info().items():
            if k != "kernel_type":
                row[f"kernel_{k}"] = float(v)
        history.append(row)
    model.eval()
    return model, history


def _train_gaussian_ours(
    spec: EnvSpec,
    *,
    offline_sequences: int,
    epochs: int,
    batch_size: int,
    kernel_lr: float,
    latent_dim: int,
    rank: int,
    num_frequencies: int,
    frequency_grid: str,
    kernel_bandwidth_scale: float,
    learn_kernel_bandwidth_scale: bool,
    obs_std_init: float | None,
    learn_obs_std: bool,
    lambda_spec: float,
    lambda_loading: float,
    lambda_residual: float,
    device: torch.device,
    seed: int,
) -> tuple[SpectralGaussianLatentModel, list[dict[str, float]]]:
    del latent_dim
    observations = _offline_gaussian_latent_dataset(spec, offline_sequences, seed)
    loader = DataLoader(
        TensorDataset(torch.as_tensor(observations, dtype=torch.float32)),
        batch_size=int(batch_size),
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    init_std = float(np.std(observations)) if obs_std_init is None else float(obs_std_init)
    model = SpectralGaussianLatentModel(
        horizon=spec.horizon,
        rank=int(rank),
        num_frequencies=int(num_frequencies),
        frequency_grid=str(frequency_grid),
        obs_std_init=max(init_std, 1e-3),
        learn_obs_std=bool(learn_obs_std),
        kernel_bandwidth_scale=float(kernel_bandwidth_scale),
        learn_kernel_bandwidth_scale=bool(learn_kernel_bandwidth_scale),
        lambda_spec=float(lambda_spec),
        lambda_loading=float(lambda_loading),
        lambda_residual=float(lambda_residual),
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(kernel_lr))
    history: list[dict[str, float]] = []
    true_kernel = _true_scalar_latent_kernel(spec)
    for epoch in range(int(epochs)):
        totals: dict[str, float] = {}
        n_batches = 0
        model.train()
        for (y_b,) in loader:
            y_b = y_b.to(device, non_blocking=True)
            loss = model.negative_log_likelihood(y_b)
            opt.zero_grad()
            loss["total_loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            opt.step()
            model.sanitize_parameters()
            for k, v in loss.items():
                totals[k] = totals.get(k, 0.0) + float(v.detach().cpu())
            n_batches += 1
        row = {"epoch": float(epoch + 1)}
        for k, v in totals.items():
            row[k] = v / max(n_batches, 1)
        row.update(model.debug_info())
        if true_kernel is not None:
            with torch.no_grad():
                pred_kernel = model.prior_covariance(dtype=torch.float64).detach().cpu().numpy()
            row.update(_kernel_alignment(pred_kernel, true_kernel))
        history.append(row)
    model.eval()
    return model, history


def _baseline_agent(name: str, spec: EnvSpec, env, seed: int):
    num_actions = spec.num_actions
    if name == "LARL":
        s = 8 if spec.setting != "periodic" else 24
        return LARLAgent(num_actions=num_actions, s=s, alpha=1.0, lambda_reg=1.0, seed=seed)
    if name == "DS-TS":
        if spec.setting == "ar1":
            noise_var = float(env.sigma_eps**2 + env.sigma_theta**2)
        elif spec.setting == "periodic":
            noise_var = float(env.condition.noise_sigma**2 + env.condition.periodic_amp**2 + env.condition.drift_amp**2)
        else:
            noise_var = float(0.25**2 + 0.5)
        return DiscountedGaussianTS(num_actions=num_actions, discount=0.97, noise_var=noise_var, seed=seed)
    if name == "SW-TS":
        window = 40 if spec.horizon <= 200 else 48
        if spec.setting == "periodic":
            window = 24
        if spec.setting == "ar1":
            noise_var = float(env.sigma_eps**2 + env.sigma_theta**2)
        elif spec.setting == "periodic":
            noise_var = float(env.condition.noise_sigma**2 + env.condition.periodic_amp**2 + env.condition.drift_amp**2)
        else:
            noise_var = float(0.25**2 + 0.5)
        return SlidingWindowGaussianTS(num_actions=num_actions, window=window, noise_var=noise_var, seed=seed)
    cand_dim = _features(env, spec, 0).shape[1]
    if name == "RNLPS":
        return RNLPSAgent(
            num_actions=num_actions,
            candidate_dim=cand_dim,
            feature_dim=16,
            hidden_dim=16,
            train_steps=1,
            lr=3e-3,
            max_train_examples=32,
            seed=seed,
        )
    if name == "NeuralPES":
        return NeuralPESAgent(
            num_actions=num_actions,
            candidate_dim=cand_dim,
            ensemble_size=3,
            hidden_dim=16,
            lookback=4,
            train_steps=1,
            lr=3e-3,
            max_train_examples=32,
            seed=seed,
        )
    raise ValueError(name)


def _run_episode(
    spec: EnvSpec,
    algorithm: str,
    model: SpectralGPPVAEBandit | SpectralGaussianLatentModel | None,
    seed: int,
) -> dict[str, Any]:
    env = _make_env(spec, seed)
    if algorithm == "Ours-SpectralGPPVAE":
        if model is None:
            raise ValueError("model is required for Ours-SpectralGPPVAE")
        agent = SpectralGPPVAETSAgent(model, seed=seed + 9000, n_samples=1)
    elif algorithm == "Ours-GaussianSpectralTS":
        if model is None:
            raise ValueError("model is required for Ours-GaussianSpectralTS")
        slopes, intercepts = _linear_latent_reward_params(env, spec)
        agent = SpectralGaussianLatentTSAgent(model, slopes=slopes, intercepts=intercepts, seed=seed + 9000)
    else:
        agent = _baseline_agent(algorithm, spec, env, seed + 9000)
    reward_sum = 0.0
    regret_sum = 0.0
    for t in range(spec.horizon):
        cand = _features(env, spec, t)
        if algorithm == "Ours-SpectralGPPVAE":
            action = int(agent.select(t, cand))
        elif algorithm == "Ours-GaussianSpectralTS":
            action = int(agent.select(t))
        elif algorithm in {"RNLPS", "NeuralPES"}:
            action = int(agent.select(cand))
        else:
            action = int(agent.select())
        regret_sum += float(env.optimal_mean(t) - env.mean(t, action))
        reward = float(env.reward(t, action))
        reward_sum += reward
        if algorithm == "Ours-SpectralGPPVAE":
            agent.update(t, cand[action], reward)
        elif algorithm == "Ours-GaussianSpectralTS":
            agent.update(t, action, reward)
        else:
            agent.update(action, reward)
    out = {
        "setting": spec.setting,
        "condition": spec.condition,
        "algorithm": algorithm,
        "seed": int(seed),
        "horizon": int(spec.horizon),
        "cumulative_reward": float(reward_sum),
        "cumulative_regret": float(regret_sum),
    }
    if spec.setting == "periodic":
        out["normalized_regret"] = float(regret_sum / max(env.max_regret_scale(), 1e-12))
    return out


def _mean_se(values: list[float]) -> tuple[float, float]:
    x = np.asarray(values, dtype=float)
    se = float(x.std(ddof=1) / math.sqrt(x.size)) if x.size > 1 else 0.0
    return float(x.mean()), se


def _summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    keys = sorted({(r["setting"], r["condition"], r["algorithm"]) for r in rows})
    for setting, condition, algorithm in keys:
        subset = [r for r in rows if (r["setting"], r["condition"], r["algorithm"]) == (setting, condition, algorithm)]
        regrets = [float(r["cumulative_regret"]) for r in subset]
        rewards = [float(r["cumulative_reward"]) for r in subset]
        mean_r, se_r = _mean_se(regrets)
        mean_y, se_y = _mean_se(rewards)
        item = {
            "setting": setting,
            "condition": condition,
            "algorithm": algorithm,
            "n": len(subset),
            "mean_regret": mean_r,
            "se_regret": se_r,
            "mean_reward": mean_y,
            "se_reward": se_y,
        }
        if "normalized_regret" in subset[0]:
            vals = [float(r["normalized_regret"]) for r in subset]
            item["mean_normalized_regret"], item["se_normalized_regret"] = _mean_se(vals)
        out.append(item)
    return out


def _plot(summary: list[dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for setting in sorted({r["setting"] for r in summary}):
        rows = [r for r in summary if r["setting"] == setting]
        conditions = sorted({r["condition"] for r in rows})
        algorithms = sorted({r["algorithm"] for r in rows})
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        if len(conditions) > 1:
            x = np.arange(len(conditions), dtype=float)
            width = 0.8 / max(len(algorithms), 1)
            for i, alg in enumerate(algorithms):
                vals = []
                err = []
                x_present = []
                for c in conditions:
                    matches = [row for row in rows if row["condition"] == c and row["algorithm"] == alg]
                    if not matches:
                        continue
                    r = matches[0]
                    x_present.append(float(np.where(np.asarray(conditions) == c)[0][0]))
                    vals.append(float(r.get("mean_normalized_regret", r["mean_regret"])))
                    err.append(float(r.get("se_normalized_regret", r["se_regret"])))
                if vals:
                    x_alg = np.asarray(x_present, dtype=float) + (i - (len(algorithms) - 1) / 2) * width
                    ax.bar(x_alg, vals, width=width, yerr=err, capsize=2, label=alg)
            ax.set_xticks(x)
            ax.set_xticklabels(conditions, rotation=20, ha="right")
        else:
            rows = sorted(rows, key=lambda r: float(r["mean_regret"]))
            x = np.arange(len(rows))
            ax.bar(x, [float(r["mean_regret"]) for r in rows], yerr=[float(r["se_regret"]) for r in rows], capsize=2)
            ax.set_xticks(x)
            ax.set_xticklabels([r["algorithm"] for r in rows], rotation=25, ha="right")
        ax.set_ylabel("normalized regret" if setting == "periodic" else "cumulative regret")
        ax.set_title(setting)
        ax.grid(True, axis="y", alpha=0.3)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels, fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / f"{setting}_regret.png", dpi=180)
        plt.close(fig)


def _specs(args: argparse.Namespace) -> list[EnvSpec]:
    specs: list[EnvSpec] = []
    for rho in args.rho:
        specs.append(
            EnvSpec(
                setting="ar1",
                condition=f"rho={float(rho):g}",
                horizon=int(args.horizon),
                num_actions=2,
                seed_offset=100000 + int(round(1000 * float(rho))),
                params={"rho": float(rho), "gamma": 0.96, "sigma_theta": 0.18},
            )
        )
    for amp in args.periodic_amp:
        specs.append(
            EnvSpec(
                setting="periodic",
                condition=f"amp={float(amp):g}",
                horizon=int(args.periodic_horizon),
                num_actions=2,
                seed_offset=200000 + int(round(1000 * float(amp))),
                params={"periodic_amp": float(amp), "period": 24.0, "drift_amp": 0.25, "noise_sigma": 0.35},
            )
        )
    if not bool(getattr(args, "skip_structured", False)):
        specs.append(
            EnvSpec(
                setting="structured",
                condition="multi_timescale",
                horizon=int(args.horizon),
                num_actions=3,
                seed_offset=300000,
                params={"sigma_eps": 0.25},
            )
        )
    return specs


def main() -> None:
    parser = argparse.ArgumentParser(description="Learned spectral GPPVAE synthetic benchmark.")
    parser.add_argument("--out-dir", type=Path, default=ARTIFACT_SAVES_ROOT / 'spectral_gppvae_synthetic')
    parser.add_argument("--horizon", type=int, default=200)
    parser.add_argument("--periodic-horizon", type=int, default=240)
    parser.add_argument("--rho", type=float, nargs="*", default=[0.05, 0.2, 1.0, 5.0, 20.0])
    parser.add_argument("--periodic-amp", type=float, nargs="*", default=[0.0, 0.4, 0.8, 1.2])
    parser.add_argument("--offline-sequences", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--kernel-lr", type=float, default=1e-2)
    parser.add_argument("--reward-std-lr", type=float, default=None)
    parser.add_argument("--test-seeds", type=int, default=15)
    parser.add_argument("--latent-dim", type=int, default=3)
    parser.add_argument("--rank", type=int, default=3)
    parser.add_argument("--num-frequencies", type=int, default=64)
    parser.add_argument("--frequency-grid", choices=["log", "fourier"], default="fourier")
    parser.add_argument("--kernel-bandwidth-scale", type=float, default=1.0)
    parser.add_argument("--fix-kernel-bandwidth-scale", action="store_true")
    parser.add_argument("--lambda-spec", type=float, default=1e-4)
    parser.add_argument("--lambda-loading", type=float, default=1e-4)
    parser.add_argument("--lambda-residual", type=float, default=1e-4)
    parser.add_argument("--algorithms", nargs="*", default=["Ours-SpectralGPPVAE", "LARL", "DS-TS", "SW-TS", "RNLPS", "NeuralPES"])
    parser.add_argument("--gaussian-obs-std", type=float, default=None)
    parser.add_argument("--fix-gaussian-obs-std", action="store_true")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--skip-structured", action="store_true")
    args = parser.parse_args()

    if args.quick:
        args.offline_sequences = min(args.offline_sequences, 32)
        args.epochs = min(args.epochs, 3)
        args.test_seeds = min(args.test_seeds, 2)
        args.rho = args.rho[:1]
        args.periodic_amp = args.periodic_amp[:1]
        args.horizon = min(args.horizon, 40)
        args.periodic_horizon = min(args.periodic_horizon, 48)
        args.batch_size = min(args.batch_size, 8)
        args.num_frequencies = min(args.num_frequencies, 16)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but torch.cuda.is_available() is False")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    protocol = {
        "description": (
            "Learned spectral synthetic benchmark. Ours-SpectralGPPVAE uses random-policy offline "
            "pretraining, not true simulator kernels. Ours-GaussianSpectralTS is a simplified "
            "diagnostic with y_t = theta_t + eps_t after the known scalar linear reward transform."
        ),
        "args": vars(args) | {"out_dir": str(args.out_dir), "device": str(device)},
        "torch": {
            "version": torch.__version__,
            "cuda": torch.version.cuda,
            "cuda_available": bool(torch.cuda.is_available()),
            "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        },
    }
    (args.out_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    rows: list[dict[str, Any]] = []
    train_history: dict[str, Any] = {}
    for spec in _specs(args):
        print(f"[TRAIN] {spec.setting} {spec.condition}", flush=True)
        model = None
        gaussian_model = None
        if "Ours-SpectralGPPVAE" in args.algorithms:
            model, hist = _train_ours(
                spec,
                offline_sequences=int(args.offline_sequences),
                epochs=int(args.epochs),
                batch_size=int(args.batch_size),
                lr=float(args.lr),
                kernel_lr=float(args.kernel_lr),
                reward_std_lr=None if args.reward_std_lr is None else float(args.reward_std_lr),
                latent_dim=int(args.latent_dim),
                rank=int(args.rank),
                num_frequencies=int(args.num_frequencies),
                frequency_grid=str(args.frequency_grid),
                kernel_bandwidth_scale=float(args.kernel_bandwidth_scale),
                learn_kernel_bandwidth_scale=not bool(args.fix_kernel_bandwidth_scale),
                lambda_spec=float(args.lambda_spec),
                lambda_loading=float(args.lambda_loading),
                lambda_residual=float(args.lambda_residual),
                device=device,
                seed=int(args.seed + spec.seed_offset),
            )
            train_history[f"{spec.setting}:{spec.condition}"] = hist
            (args.out_dir / "train_history.json").write_text(json.dumps(train_history, indent=2), encoding="utf-8")
        if "Ours-GaussianSpectralTS" in args.algorithms and spec.setting in {"ar1", "periodic"}:
            gaussian_model, hist = _train_gaussian_ours(
                spec,
                offline_sequences=int(args.offline_sequences),
                epochs=int(args.epochs),
                batch_size=int(args.batch_size),
                kernel_lr=float(args.kernel_lr),
                latent_dim=int(args.latent_dim),
                rank=int(args.rank),
                num_frequencies=int(args.num_frequencies),
                frequency_grid=str(args.frequency_grid),
                kernel_bandwidth_scale=float(args.kernel_bandwidth_scale),
                learn_kernel_bandwidth_scale=not bool(args.fix_kernel_bandwidth_scale),
                obs_std_init=None if args.gaussian_obs_std is None else float(args.gaussian_obs_std),
                learn_obs_std=not bool(args.fix_gaussian_obs_std),
                lambda_spec=float(args.lambda_spec),
                lambda_loading=float(args.lambda_loading),
                lambda_residual=float(args.lambda_residual),
                device=device,
                seed=int(args.seed + spec.seed_offset),
            )
            train_history[f"{spec.setting}:{spec.condition}:gaussian"] = hist
            (args.out_dir / "train_history.json").write_text(json.dumps(train_history, indent=2), encoding="utf-8")

        for alg in args.algorithms:
            if alg == "Ours-GaussianSpectralTS" and spec.setting not in {"ar1", "periodic"}:
                print(f"[SKIP] {spec.setting} {spec.condition} {alg}: no scalar linear latent observation transform", flush=True)
                continue
            print(f"[TEST] {spec.setting} {spec.condition} {alg}", flush=True)
            for seed_idx in range(int(args.test_seeds)):
                seed = int(args.seed + spec.seed_offset + 17 * seed_idx)
                alg_model = gaussian_model if alg == "Ours-GaussianSpectralTS" else model
                rows.append(_run_episode(spec, alg, alg_model, seed))
            summary = _summarize(rows)
            (args.out_dir / "episode_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
            (args.out_dir / "test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            _plot(summary, args.out_dir)

    summary = _summarize(rows)
    (args.out_dir / "episode_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (args.out_dir / "test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _plot(summary, args.out_dir)
    print(f"[DONE] wrote {args.out_dir / 'test_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
