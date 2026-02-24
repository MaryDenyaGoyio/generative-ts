from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_DIR = PROJECT_ROOT / "repos"
if REPO_DIR.exists():
    repo_str = str(REPO_DIR)
    if repo_str not in sys.path:
        sys.path.append(repo_str)

from ..utils.checkpoint import load_model_from_checkpoint
from ..dataset.ar1 import AR1_ts
from ..dataset.gp import GP_ts


class _GPCache:
    def __init__(self, model: GP_ts, jitter: float = 1e-8) -> None:
        self.model = model
        self.jitter = float(jitter)
        self.idx = np.array([], dtype=int)
        self.y = np.array([], dtype=float)
        self.L = None

    def _k(self, t1, t2):
        return self.model._kernel(t1, t2) + self.model.v

    def _rebuild(self, idx, y):
        if idx.size == 0:
            self.idx = idx
            self.y = y
            self.L = None
            return
        K_MM = self._k(idx, idx)
        jitter = self.jitter
        eye = np.eye(len(idx))
        for _ in range(5):
            try:
                self.L = np.linalg.cholesky(K_MM + (self.model.sigma_Y ** 2 + jitter) * eye)
                self.idx = idx
                self.y = y
                return
            except np.linalg.LinAlgError:
                jitter *= 10.0
        raise np.linalg.LinAlgError("GP cholesky failed")

    def _append(self, t_new: int, y_new: float) -> None:
        if self.idx.size == 0:
            k_nn = float(self._k([t_new], [t_new])[0, 0] + self.model.sigma_Y ** 2 + self.jitter)
            self.L = np.array([[np.sqrt(k_nn)]], dtype=float)
            self.idx = np.array([t_new], dtype=int)
            self.y = np.array([y_new], dtype=float)
            return

        k_new = self._k(self.idx, np.array([t_new])).reshape(-1)
        k_nn = float(self._k([t_new], [t_new])[0, 0] + self.model.sigma_Y ** 2)
        v = np.linalg.solve(self.L, k_new)
        diag = k_nn - float(np.dot(v, v))
        if diag <= 0.0:
            idx = np.append(self.idx, t_new)
            y = np.append(self.y, y_new)
            self._rebuild(idx, y)
            return

        L_new = np.zeros((self.idx.size + 1, self.idx.size + 1), dtype=float)
        L_new[:-1, :-1] = self.L
        L_new[-1, :-1] = v
        L_new[-1, -1] = np.sqrt(diag + self.jitter)
        self.L = L_new
        self.idx = np.append(self.idx, t_new)
        self.y = np.append(self.y, y_new)

    def sample_z_t(self, t_now: int, rewards: np.ndarray, idx: np.ndarray, n_samples: int) -> np.ndarray:
        idx = np.asarray(idx, dtype=int)
        y_obs = rewards[idx, 0] if idx.size else np.array([], dtype=float)

        if idx.size == 0:
            k_tt = float(self._k([t_now], [t_now])[0, 0])
            mean = 0.0
            var = k_tt
        else:
            if self.idx.size == 0:
                for t_i, y_i in zip(idx, y_obs):
                    self._append(int(t_i), float(y_i))
            elif idx.size < self.idx.size or not np.array_equal(self.idx, idx[: self.idx.size]):
                self._rebuild(idx, y_obs)
            elif idx.size > self.idx.size:
                for t_i, y_i in zip(idx[self.idx.size :], y_obs[self.idx.size :]):
                    self._append(int(t_i), float(y_i))

            k_tM = self._k(np.array([t_now]), self.idx).reshape(-1)
            alpha = np.linalg.solve(self.L.T, np.linalg.solve(self.L, self.y))
            mean = float(np.dot(k_tM, alpha))
            v = np.linalg.solve(self.L, k_tM)
            var = float(self._k([t_now], [t_now])[0, 0] - np.dot(v, v))
            var = max(var, 1e-12)

        samples = np.random.normal(mean, np.sqrt(var), n_samples)
        return samples.reshape(-1, 1)




def thompson_sampling(model, rewards_np: np.ndarray, latent_np: np.ndarray, n_samples: int = 1, fixed_arm_value: float | None = None, baseline=None):

    device = next(model.parameters()).device if model.typ == 'learned' else torch.device("cpu")

    rewards = torch.from_numpy(rewards_np).float().to(device)
    latent = latent_np[..., 0]

    K, T, D = rewards.shape
    if D != 1:  raise ValueError("Only supports x_dim=1")

    if K == 1 and fixed_arm_value is None:
        fixed_arm_value = float(rewards_np.mean())

    observed = [[] for _ in range(K)]
    regret, choices = [], []
    theta_samples = np.zeros((T, K, n_samples), dtype=float)


    use_gp_cache = isinstance(model, GP_ts)
    gp_caches = [_GPCache(model) for _ in range(K)] if use_gp_cache else None
    sample_arg = None
    if not use_gp_cache and hasattr(model, "sample_z_t"):
        try:
            params = inspect.signature(model.sample_z_t).parameters
            if "t_now" in params:
                sample_arg = "t_now"
            elif "target_t" in params:
                sample_arg = "target_t"
            elif "t" in params:
                sample_arg = "t"
        except (TypeError, ValueError):
            sample_arg = None

    for t in range(T):
        theta_draws = np.zeros(2 if K==1 else K, dtype=float)

        # K arms
        for k in range(K):
            idx = np.asarray(observed[k], dtype=int)

            if use_gp_cache:
                z_np = gp_caches[k].sample_z_t(t, rewards_np[k], idx, n_samples)[:, 0]
            else:
                obs = rewards[k, torch.as_tensor(idx, device=device)] if idx.size else torch.empty(0, D, device=device)
                # Unified interface: sample z_t | Y_M
                if sample_arg == "target_t":
                    z_t = model.sample_z_t(obs, target_t=t, mask=idx if idx.size else None, n_samples=n_samples)
                elif sample_arg == "t":
                    z_t = model.sample_z_t(obs, t=t, mask=idx if idx.size else None, n_samples=n_samples)
                else:
                    z_t = model.sample_z_t(obs, t_now=t, mask=idx if idx.size else None, n_samples=n_samples)
                z_np = z_t[:, 0].cpu().numpy() if isinstance(z_t, torch.Tensor) else z_t[:, 0]

            theta_draws[k], theta_samples[t, k] = float(z_np[0]), z_np

        if K==1:    theta_draws[1] = fixed_arm_value # Fixed arm (K=1 only)

        # Select arm
        chosen = int(theta_draws.argmax())

        # Update observations
        if K==1 and chosen == 0:    observed[0].append(t)
        elif not K==1:  observed[chosen].append(t)

        # Regret
        if K==1:
            best_value = max(latent[0, t], fixed_arm_value)
            chosen_value = latent[0, t] if chosen == 0 else fixed_arm_value
        else:
            best_value = float(latent[:, t].max())
            chosen_value = float(latent[chosen, t])

        regret.append(float(best_value - chosen_value))
        choices.append(chosen)

    return {
        "choices": np.asarray(choices, dtype=int),
        "regret": np.asarray(regret, dtype=float),
        "theta_samples": theta_samples,
    }



def _plot_run(model, rewards, latent, out, colors, arm_idx=0, post_samples=100, save_path=None, fixed_arm_value=None, baseline=None, fast_plot=False):
    device = next(model.parameters()).device if model.typ == 'learned' else torch.device("cpu")

    theta_samples = out.get("theta_samples")
    T = theta_samples.shape[0]
    t = np.arange(T)

    choices = out.get("choices")
    mask_idx = np.sort(np.where(choices == arm_idx)[0] if choices is not None else np.arange(0))

    if mask_idx.size:
        x_obs = torch.from_numpy(rewards[arm_idx, mask_idx]).float().to(device)
        mask_arg = mask_idx
    else:
        x_obs = torch.empty(0, rewards.shape[-1], device=device)
        mask_arg = None

    # plot
    fig, (ax_main, ax_post, ax_reg) = plt.subplots(
        3, 1, figsize=(8, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1.5, 1]}
    )

    # 1st: K=1 (one-arm) vs K>=2 (multi-arm)
    is_one_arm = fixed_arm_value is not None
    num_plot_arms = 2 if is_one_arm else len(colors)

    for k in range(num_plot_arms):
        c = colors[k] if k < len(colors) else "gray"

        if is_one_arm and k == 1:
            # Fixed arm
            ax_main.axhline(fixed_arm_value, color=c, linestyle="-", linewidth=2, alpha=0.7, label="Fixed arm")
            if choices is not None:
                picked = np.where(choices == 1)[0]
                if picked.size:
                    ax_main.scatter(picked, [fixed_arm_value] * len(picked), s=10, color=c, alpha=0.9, marker="s")
        else:
            # Model arm(s)
            arm_k = 0 if is_one_arm else k
            label = "Model arm latent" if is_one_arm else None
            ax_main.scatter(t, latent[arm_k, :T, 0], s=10, color=c, alpha=0.5, label=label)

            post_label = "Model arm posterior" if is_one_arm else None
            ax_main.plot(t, theta_samples[:, arm_k, 0], linestyle="--", color=c, alpha=0.7, label=post_label)

            samples_k = theta_samples[:, arm_k]
            if samples_k.shape[1] > 1:
                mean_k = samples_k.mean(axis=1)
                std_k = samples_k.std(axis=1, ddof=0)
                ax_main.fill_between(t, mean_k - 2 * std_k, mean_k + 2 * std_k, color=c, alpha=0.3, linewidth=0)

            if choices is not None:
                picked = np.where(choices == k)[0]
                if picked.size:
                    ax_main.scatter(picked, latent[arm_k, :T, 0][picked], s=10, color=c, alpha=0.9, marker="s")

    if is_one_arm:
        ax_main.legend(loc="upper right", fontsize=8)

    ax_main.set_ylabel("latent")

    # 2nd: posterior (fast mode uses cached samples)
    if fast_plot:
        samples_k = theta_samples[:, arm_idx]
        if samples_k.ndim == 1:
            mu = samples_k
            sigma = np.zeros_like(mu)
        else:
            mu = samples_k.mean(axis=1)
            sigma = samples_k.std(axis=1, ddof=0)
    else:
        with torch.no_grad():
            post = model.posterior(x_obs, T, post_samples, mask=mask_arg, verbose=0)
        mu, sigma = post["z_mean"], post["z_std"]
        if mu.ndim > 1:
            mu, sigma = mu[:T, 0], sigma[:T, 0]

    arm_color = colors[arm_idx]
    arm_rewards = rewards[arm_idx, :T, 0]
    arm_latent = latent[arm_idx, :T, 0]

    ax_post.scatter(t, arm_rewards, s=10, color=arm_color, alpha=0.2, label="outcome")
    if mask_idx.size:   ax_post.scatter(mask_idx, arm_rewards[mask_idx], s=10, color=arm_color, alpha=0.9)

    ax_post.plot(t, arm_latent, color=arm_color, alpha=0.5, label="latent")

    ax_post.plot(t, mu, color=arm_color, linestyle="--", linewidth=2, label="posterior $\\mu$")
    ax_post.fill_between(t, mu - 2 * sigma, mu + 2 * sigma, color=arm_color, alpha=0.2)

    ax_post.set_ylabel("posterior")
    ax_post.legend(loc="upper right", fontsize=8)

    # 3rd
    ax_reg.plot(t, np.cumsum(out["regret"]), color="black")

    ax_reg.set_ylabel("cumulative regret")
    ax_reg.set_xlabel("t")
    fig.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)

    plt.close(fig)



def run_ts(
    run_dir: str | Path,
    num_arms: int,
    instance_indices: list[int] | int | None = None,
    n_samples: int = 1,
    n_reps: int = 1,
    save_dir: str | Path | None = None,
    force_recompute: bool = False,
    baseline: str | None = None,  # "ar1" or "gp"
    dataset_path: str | Path | None = None,  # baseline 전용: 데이터셋 직접 지정
    make_plots: bool = False,
    plot_config: dict | None = None,
    gp_tau_override: float | None = None,
    run_label: str | None = None,
):

    plot_cfg = plot_config or {}

    # baseline 전용 모드: dataset_path로 직접 실행
    if baseline is not None and dataset_path is not None:
        data_dir = Path(dataset_path)
        if not data_dir.exists():
            candidate = PROJECT_ROOT / dataset_path
            if candidate.exists():  data_dir = candidate
        if not data_dir.exists():   raise FileNotFoundError(f"dataset not found: {dataset_path}")

        # config 로드 (data_dir/config.json)
        from datetime import datetime
        config_path = data_dir / "config.json"
        if not config_path.exists():    raise FileNotFoundError(f"config.json not found in {data_dir}")
        with open(config_path, 'r') as f:   config = json.load(f)

        # 모델 생성
        if baseline.lower() == "ar1":
            model = AR1_ts(config_dict=config)
        elif baseline.lower() == "gp":
            if gp_tau_override is not None:
                config_data = config.get("data")
                if not isinstance(config_data, dict):
                    raise KeyError("config['data'] is required for GP baseline")
                config_data = config_data.copy()
                config_data["tau"] = float(gp_tau_override)
                config = config.copy()
                config["data"] = config_data
            model = GP_ts(config_dict=config)
        else:
            raise ValueError(f"Unknown baseline: {baseline}")

        # saves 폴더에 저장: YYMMDD_HHMMSS_AR1_stdYX
        data_cfg = config.get("data", {})
        if "sigma2_Y" in data_cfg:
            std_Y = float(np.sqrt(float(data_cfg["sigma2_Y"])))
        else:
            std_Y = data_cfg.get("std_Y", 1)
        timestamp = datetime.now().strftime("%y%m%d_%H%M%S")
        save_name = f"{timestamp}_{baseline.upper()}_stdY{std_Y}"
        save_dir = PROJECT_ROOT / "generative_ts" / "saves" / save_name / "ts" if save_dir is None else Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

    else:
        # 기존 모드: checkpoint 기반
        run_path = Path(run_dir)
        if not run_path.exists():
            candidate = PROJECT_ROOT / "generative_ts" / "saves" / str(run_dir)
            if candidate.exists():  run_path = candidate
        if not run_path.exists():   raise FileNotFoundError(f"run_dir not found: {run_dir}")

        save_dir = run_path / "ts" if save_dir is None else Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        with open(run_path / "config.json", "r") as f:
            config = json.load(f)

        if config.get("model_type") in {"GP_HYPER", "GP"}:
            resume = None
        else:
            resume = load_model_from_checkpoint(run_path)
            config = resume["config"]

        if baseline is None:
            if config.get("model_type") in {"GP_HYPER", "GP"}:
                gp_final = run_path / "gp_hyper_final.json"
                if not gp_final.exists():
                    raise FileNotFoundError(f"gp_hyper_final.json not found: {gp_final}")
                with open(gp_final, "r") as f:
                    gp_vals = json.load(f)
                if "data" in config:
                    cfg_override = {"data": dict(config["data"])}
                else:
                    dataset_cfg_path = Path(config["dataset_path"]) / "config.json"
                    if not dataset_cfg_path.exists():
                        raise FileNotFoundError(f"dataset config not found: {dataset_cfg_path}")
                    with open(dataset_cfg_path, "r") as df:
                        cfg_override = {"data": json.load(df)["data"]}
                cfg_override["data"]["tau"] = float(gp_vals["tau"])
                cfg_override["data"]["v"] = float(gp_vals["v"])
                sigma2_y = float(gp_vals["sigma_y"])
                cfg_override["data"]["sigma2_Y"] = sigma2_y
                cfg_override["data"]["std_Y"] = float(np.sqrt(sigma2_y))
                model = GP_ts(config_dict=cfg_override)
            else:
                model = resume["model"].eval()
        elif baseline.lower() == "ar1":
            model = AR1_ts(config_dict=config)
        elif baseline.lower() == "gp":
            model = GP_ts(config_dict=config)
        else:
            raise ValueError(f"Unknown baseline: {baseline}")

        dataset_path = config.get("dataset_path")
        if dataset_path is None:    raise KeyError("dataset_path not found")

        data_dir = Path(dataset_path)
        if not data_dir.exists():
            candidate = PROJECT_ROOT / dataset_path
            if candidate.exists():  data_dir = candidate
        if not data_dir.exists():   raise FileNotFoundError(f"dataset not found: {dataset_path}")

    Y = np.load(data_dir / "outcome_Y.npy")
    theta = np.load(data_dir / "latent_theta.npy")

    # instance_indices 처리
    if isinstance(instance_indices, int):
        instance_indices = [instance_indices]
    elif instance_indices is None:
        # K=1일 때는 데이터 개수만큼, K>=2일 때는 num_arms씩 묶음
        if num_arms == 1:
            instance_indices = list(range(len(Y)))
        else:
            instance_indices = list(range(0, len(Y), num_arms))

    fixed_arm_values = None
    if num_arms == 1:
        fixed_arm_values = {int(idx): float(Y[int(idx)].mean()) for idx in instance_indices}

    # batch 실행 여부 판단
    is_batch = len(instance_indices) > 1
    result_path = save_dir / f"TS_K{num_arms}.npz"

    # 기존 결과 로드
    existing_results = {}
    if result_path.exists() and not force_recompute:
        with np.load(result_path) as data:
            if "instance_idx" in data and "choices" in data and "regret" in data and "theta_samples" in data:
                inst = data["instance_idx"]
                n_samples_arr = data["n_samples"] if "n_samples" in data else [n_samples] * len(inst)
                n_reps_arr = data["n_reps"] if "n_reps" in data else [n_reps] * len(inst)
                for i, idx in enumerate(inst):
                    key = (int(idx), int(n_samples_arr[i]), int(n_reps_arr[i]))
                    existing_results[key] = {
                        "choices": data["choices"][i],
                        "regret": data["regret"][i],
                        "theta_samples": data["theta_samples"][i],
                    }

    all_results = {"choices": [], "regret": [], "theta_samples": [], "instance_idx": [], "n_samples": [], "n_reps": []}

    desc = f"{run_label} | TS K={num_arms}" if run_label else f"Running TS K={num_arms}"
    for idx in tqdm(instance_indices, desc=desc):
        key = (idx, n_samples, n_reps)

        # 이미 있고 조건이 일치하면 재사용
        if key in existing_results and not force_recompute:
            all_results["choices"].append(existing_results[key]["choices"])
            all_results["regret"].append(existing_results[key]["regret"])
            all_results["theta_samples"].append(existing_results[key]["theta_samples"])
            all_results["instance_idx"].append(idx)
            all_results["n_samples"].append(n_samples)
            all_results["n_reps"].append(n_reps)
            continue

        # 새로 계산
        start, end = idx, idx + num_arms
        if end > len(Y):
            raise ValueError(f"instance {idx} out of bounds (K={num_arms}, N={len(Y)})")

        rewards, latent = Y[start:end], theta[start:end]
        fixed_arm_value = fixed_arm_values.get(idx) if fixed_arm_values is not None else None

        # n_reps만큼 반복하여 평균
        rep_results = {"choices": [], "regret": [], "theta_samples": []}
        for _ in range(n_reps):
            out = thompson_sampling(model, rewards, latent, n_samples, fixed_arm_value=fixed_arm_value, baseline=baseline)
            rep_results["choices"].append(out["choices"])
            rep_results["regret"].append(out["regret"])
            rep_results["theta_samples"].append(out["theta_samples"])

        # 평균 또는 첫 번째 결과 저장 (n_reps=1이면 동일)
        all_results["choices"].append(rep_results["choices"][0] if n_reps == 1 else np.mean(rep_results["choices"], axis=0))
        all_results["regret"].append(rep_results["regret"][0] if n_reps == 1 else np.mean(rep_results["regret"], axis=0))
        all_results["theta_samples"].append(rep_results["theta_samples"][0] if n_reps == 1 else np.mean(rep_results["theta_samples"], axis=0))
        all_results["instance_idx"].append(idx)
        all_results["n_samples"].append(n_samples)
        all_results["n_reps"].append(n_reps)

        # 각 instance마다 저장 (중간에 끊겨도 복구 가능)
        if is_batch:
            save_dict = {
                "choices": np.array(all_results["choices"]),
                "regret": np.array(all_results["regret"]),
                "theta_samples": np.array(all_results["theta_samples"]),
                "instance_idx": np.array(all_results["instance_idx"]),
                "n_samples": np.array(all_results["n_samples"]),
                "n_reps": np.array(all_results["n_reps"]),
            }
            if fixed_arm_values is not None:
                save_dict["fixed_arm_values"] = np.array(
                    [fixed_arm_values[int(i)] for i in all_results["instance_idx"]],
                    dtype=float,
                )
            np.savez_compressed(result_path, **save_dict)

    save_dict = {
        "choices": np.array(all_results["choices"]),
        "regret": np.array(all_results["regret"]),
        "theta_samples": np.array(all_results["theta_samples"]),
        "instance_idx": np.array(all_results["instance_idx"]),
        "n_samples": np.array(all_results["n_samples"]),
        "n_reps": np.array(all_results["n_reps"]),
    }
    if fixed_arm_values is not None:
        save_dict["fixed_arm_values"] = np.array(
            [fixed_arm_values[int(i)] for i in all_results["instance_idx"]],
            dtype=float,
        )
    np.savez_compressed(result_path, **save_dict)

    if make_plots:
        _generate_ts_plots(
            model=model,
            rewards_array=Y,
            latent_array=theta,
            results=all_results,
            instance_indices=instance_indices,
            num_arms=num_arms,
            fixed_arm_value=fixed_arm_values,
            save_dir=save_dir,
            baseline=baseline,
            plot_config=plot_cfg,
        )

    if is_batch:
        cum = np.cumsum(np.array(all_results["regret"]), axis=1)
        mean_regret = cum.mean(axis=0)
        out_json = save_dir / "mean_regret.json"
        out_png = save_dir / "mean_regret.png"
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump({"mean_regret": mean_regret.tolist()}, f, indent=2)
        plt.figure(figsize=(8, 4))
        plt.plot(mean_regret, color="black")
        plt.xlabel("t")
        plt.ylabel("mean cumulative regret")
        plt.title("Mean cumulative regret")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_png, dpi=150)
        plt.close()

    return all_results if is_batch else all_results["choices"][0]


def _generate_ts_plots(
    *,
    model,
    rewards_array: np.ndarray,
    latent_array: np.ndarray,
    results: dict[str, list[np.ndarray]],
    instance_indices: list[int],
    num_arms: int,
    fixed_arm_value: float | dict[int, float] | None,
    save_dir: Path,
    baseline: str | None,
    plot_config: dict[str, int | float],
) -> None:
    arm_idx = int(plot_config.get("arm_idx", 0))
    post_samples = int(plot_config.get("post_samples", 100))
    fast_plot = bool(plot_config.get("fast_plot", False)) or (baseline in {"gp", "ar1"} and "fast_plot" not in plot_config)
    max_plots = int(plot_config.get("max_plots", 10))

    if max_plots > 0 and len(instance_indices) > max_plots:
        instance_indices = list(instance_indices)[:max_plots]
        for key in ("choices", "regret", "theta_samples"):
            if key in results:
                results[key] = results[key][:max_plots]

    cmap = plt.get_cmap("tab10", max(num_arms, 1))
    colors = [cmap(i) for i in range(max(num_arms, 1))]

    plot_dir = Path(save_dir) / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    for i, idx in enumerate(instance_indices):
        start, end = idx, idx + num_arms
        rewards = rewards_array[start:end]
        latent = latent_array[start:end]

        out = {
            "choices": results["choices"][i],
            "regret": results["regret"][i],
            "theta_samples": results["theta_samples"][i],
        }

        instance_path = plot_dir / f"instance_K{num_arms}_idx{idx}.png"
        run_plot_path = plot_dir / f"TS_K{num_arms}_idx{idx}.png"

        t = np.arange(rewards.shape[1])
        fig, ax = plt.subplots(figsize=(8, 4))

        fixed_value = None
        if num_arms == 1:
            if isinstance(fixed_arm_value, dict):
                fixed_value = fixed_arm_value.get(idx)
            if fixed_value is None:
                fixed_value = float(rewards.mean())

        if fixed_value is not None:
            c_vrnn = colors[0]
            c_fixed = colors[1] if len(colors) > 1 else "gray"
            ax.scatter(t, rewards[0, :, 0], s=12, color=c_vrnn, alpha=0.25, label="VRNN arm outcome")
            ax.plot(t, latent[0, :, 0], color=c_vrnn, alpha=0.5, label="VRNN arm latent")
            ax.axhline(fixed_value, color=c_fixed, linestyle="-", linewidth=2, alpha=0.7, label=f"Fixed arm ({fixed_value:.2f})")
            ax.legend(loc="upper right", fontsize=8)
        else:
            for k, c in enumerate(colors[:num_arms]):
                ax.scatter(t, rewards[k, :, 0], s=12, color=c, alpha=0.25)
                ax.plot(t, latent[k, :, 0], color=c, alpha=0.5)

        ax.set_title("Bandit instance")
        ax.set_xlabel("t")
        ax.set_ylabel("reward / latent")
        fig.tight_layout()
        fig.savefig(instance_path, dpi=150)
        plt.close(fig)

        _plot_run(
            model,
            rewards,
            latent,
            out,
            colors,
            arm_idx=arm_idx,
            post_samples=post_samples,
            save_path=run_plot_path,
            fixed_arm_value=fixed_value,
            baseline=baseline,
            fast_plot=fast_plot,
        )





def compare_cumulative_regret(npz_paths: list[str | Path], labels: list[str], save_path: str | Path):
    """
    여러 TS 결과의 cumulative regret 비교

    Parameters:
    -----------
    npz_paths : list[str | Path]
        TS_K{num_arms}.npz 파일 경로 리스트
    labels : list[str]
        각 결과의 라벨
    save_path : str | Path
        저장할 그림 경로
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    for npz_path, label in zip(npz_paths, labels):
        with np.load(npz_path) as data:
            regrets = data["regret"]  # (N, T)

        # cumulative regret 계산
        cum_regrets = np.cumsum(regrets, axis=1)  # (N, T)

        # 평균 및 표준편차
        mean_cum = cum_regrets.mean(axis=0)
        std_cum = cum_regrets.std(axis=0)

        t = np.arange(len(mean_cum))

        ax.plot(t, mean_cum, label=label, linewidth=2)
        ax.fill_between(t, mean_cum - 2 * std_cum, mean_cum + 2 * std_cum, alpha=0.2)

    ax.set_xlabel("t")
    ax.set_ylabel("Cumulative Regret (±2σ)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {save_path}")
