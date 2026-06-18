from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from generative_ts.dataset.gp import GP_ts
from generative_ts.dataset.gp_add import GP_add_ts
from generative_ts.dataset.gp_matern import GP_matern_ts
from generative_ts.dataset.gp_rq import GP_rq_ts


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_existing_path(raw: str | Path, extra_roots: list[Path] | None = None) -> Path:
    raw_path = Path(raw)
    candidates = [raw_path, PROJECT_ROOT / raw_path, PROJECT_ROOT / "generative_ts" / raw_path]
    if extra_roots:
        candidates.extend(root / raw_path for root in extra_roots)
        candidates.extend(root / raw_path.name for root in extra_roots)
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"path not found: {raw}")


def _resolve_run_dir(run_dir: str | Path) -> Path:
    raw = Path(run_dir)
    candidates = [raw, PROJECT_ROOT / raw, PROJECT_ROOT / "generative_ts" / "artifacts" / "saves" / raw, PROJECT_ROOT / "generative_ts" / "artifacts" / "saves" / "GP" / raw]
    for path in candidates:
        if path.exists():
            return path
    matches = sorted((PROJECT_ROOT / "generative_ts" / "artifacts" / "saves" / "GP").glob(f"*{raw.name}*"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"run_dir not found: {run_dir}")


def _load_gp_model_and_data(run_dir: Path):
    config = _read_json(run_dir / "config.json")
    ds_raw = config.get("dataset_path")
    if ds_raw is None:
        raise KeyError(f"dataset_path not found in {run_dir / 'config.json'}")
    data_dir = _resolve_existing_path(
        ds_raw,
        extra_roots=[PROJECT_ROOT / "generative_ts" / "dataset", PROJECT_ROOT / "generative_ts" / "dataset" / "gp_data"],
    )
    data_config = _read_json(data_dir / "config.json")
    data_cfg = dict(data_config["data"])

    gp_final_path = run_dir / "gp_hyper_final.json"
    gp_vals = _read_json(gp_final_path) if gp_final_path.exists() else {}
    model_type = str(config.get("model_type", "GP"))
    dataset_name = data_dir.name.lower()

    if model_type == "GP_ADD" or "gp_add" in dataset_name:
        if "tau1" in gp_vals:
            data_cfg["tau1"] = float(gp_vals["tau1"])
        if "tau2" in gp_vals:
            data_cfg["tau2"] = float(gp_vals["tau2"])
        model_cls = GP_add_ts
    elif model_type == "GP_RQ" or "gp_rq" in dataset_name:
        if "tau" in gp_vals:
            data_cfg["tau"] = float(gp_vals["tau"])
        if "alpha" in gp_vals:
            data_cfg["alpha"] = float(gp_vals["alpha"])
        model_cls = GP_rq_ts
    elif "gp_matern" in dataset_name:
        if "tau" in gp_vals:
            data_cfg["tau"] = float(gp_vals["tau"])
        model_cls = GP_matern_ts
    else:
        if "tau" in gp_vals:
            data_cfg["tau"] = float(gp_vals["tau"])
        model_cls = GP_ts

    if "nu2" in gp_vals:
        data_cfg["v"] = math.sqrt(max(float(gp_vals["nu2"]), 0.0))
    elif "v" in gp_vals:
        data_cfg["v"] = float(gp_vals["v"])
    if "sigma2_Y" in gp_vals:
        data_cfg["sigma2_Y"] = float(gp_vals["sigma2_Y"])
        data_cfg["std_Y"] = math.sqrt(float(gp_vals["sigma2_Y"]))
    elif "sigma_y" in gp_vals:
        data_cfg["sigma2_Y"] = float(gp_vals["sigma_y"])
        data_cfg["std_Y"] = math.sqrt(float(gp_vals["sigma_y"]))

    model = model_cls(config_dict={"data": data_cfg})
    rewards = np.load(data_dir / "outcome_Y.npy").astype(np.float32)
    latent = np.load(data_dir / "latent_theta.npy").astype(np.float32)
    if rewards.ndim != 3 or rewards.shape[-1] != 1:
        raise ValueError(f"expected outcome_Y shape (N,T,1), got {rewards.shape}")
    if latent.shape != rewards.shape:
        raise ValueError(f"latent_theta shape {latent.shape} does not match outcome_Y {rewards.shape}")
    return model, rewards[..., 0], latent[..., 0], data_dir, data_cfg, gp_vals


def _expand_paths(base: np.ndarray, n_reps: int) -> np.ndarray:
    return np.repeat(np.asarray(base, dtype=np.float32), int(n_reps), axis=0)


def _policy_k1_gpu(
    *,
    policy: str,
    model,
    rewards_base: np.ndarray,
    latent_base: np.ndarray,
    n_reps: int,
    fixed_arm_value: float,
    device: torch.device,
    path_batch_size: int,
    seed: int,
    store_raw: bool = True,
):
    if policy not in {"TS", "PS"}:
        raise ValueError(f"unknown policy: {policy}")

    n_instances, horizon = rewards_base.shape
    n_reps = int(n_reps)
    n_paths = n_instances * n_reps
    sigma2_y = float(model.sigma2_Y)
    c_value = float(fixed_arm_value)

    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))

    prior_kernel = torch.as_tensor(model._get_static_kernel(horizon)["K"], dtype=torch.float32, device=device)
    out_final_reg = np.empty((n_paths,), dtype=np.float32)
    if store_raw:
        out_a = np.empty((n_paths, horizon), dtype=np.int64)
        out_star = np.empty((n_paths, horizon), dtype=np.int64)
        out_reg = np.empty((n_paths, horizon), dtype=np.float32)
        out_score = np.empty((n_paths, horizon), dtype=np.float32)
        out_score_std = np.empty((n_paths, horizon), dtype=np.float32)
        out_mu = np.empty((n_paths, horizon), dtype=np.float32)
        out_std = np.empty((n_paths, horizon), dtype=np.float32)

    rewards_all = _expand_paths(rewards_base, n_reps)
    latent_all = _expand_paths(latent_base, n_reps)

    with torch.inference_mode():
      for start in range(0, n_paths, int(path_batch_size)):
        end = min(n_paths, start + int(path_batch_size))
        rewards = torch.as_tensor(rewards_all[start:end], dtype=torch.float32, device=device)
        latent = torch.as_tensor(latent_all[start:end], dtype=torch.float32, device=device)
        batch = int(end - start)
        c = torch.full((batch,), c_value, dtype=torch.float32, device=device)

        mu = torch.zeros((batch, horizon), dtype=torch.float32, device=device)
        sigma = prior_kernel.expand(batch, horizon, horizon).clone()
        final_reg_buf = torch.zeros((batch,), dtype=torch.float32, device=device)

        if store_raw:
            a_buf = torch.empty((batch, horizon), dtype=torch.long, device=device)
            star_buf = torch.empty((batch, horizon), dtype=torch.long, device=device)
            reg_buf = torch.empty((batch, horizon), dtype=torch.float32, device=device)
            score_buf = torch.empty((batch, horizon), dtype=torch.float32, device=device)
            score_std_buf = torch.empty((batch, horizon), dtype=torch.float32, device=device)
            mu_buf = torch.empty((batch, horizon), dtype=torch.float32, device=device)
            std_buf = torch.empty((batch, horizon), dtype=torch.float32, device=device)

        for t in range(horizon):
            mu_t = mu[:, t]
            var_t = torch.clamp(sigma[:, t, t], min=1e-12)

            if policy == "TS":
                draw_var = var_t
            elif t + 1 >= horizon:
                draw_var = torch.zeros_like(var_t)
            else:
                future = horizon - t - 1
                k_future = sigma[:, t + 1 :, t]
                future_cov = sigma[:, t + 1 :, t + 1 :].clone()
                jitter = 1e-6
                diag = future_cov.diagonal(dim1=-2, dim2=-1)
                diag.add_(sigma2_y + jitter)
                try:
                    chol = torch.linalg.cholesky(future_cov)
                except RuntimeError:
                    for _ in range(5):
                        next_jitter = jitter * 10.0
                        diag.add_(next_jitter - jitter)
                        jitter = next_jitter
                        chol, info = torch.linalg.cholesky_ex(future_cov)
                        if not bool(torch.any(info)):
                            break
                    else:
                        raise RuntimeError(f"PS future covariance Cholesky failed at t={t} after jitter={jitter:g}")
                else:
                    info = None
                if info is not None and bool(torch.any(info)):
                    for _ in range(5):
                        next_jitter = jitter * 10.0
                        diag.add_(next_jitter - jitter)
                        jitter = next_jitter
                        chol, info = torch.linalg.cholesky_ex(future_cov)
                        if not bool(torch.any(info)):
                            break
                    else:
                        raise RuntimeError(f"PS future covariance Cholesky failed at t={t} after jitter={jitter:g}")
                # k^T C^{-1} k = ||L^{-1} k||^2, so one triangular solve is enough.
                tri = torch.linalg.solve_triangular(chol, k_future.unsqueeze(-1), upper=False).squeeze(-1)
                draw_var = torch.sum(tri * tri, dim=1)
                draw_var = torch.minimum(torch.clamp(draw_var, min=0.0), var_t)

            draw_std = torch.sqrt(torch.clamp(draw_var, min=0.0))
            score = mu_t + draw_std * torch.randn((batch,), dtype=torch.float32, device=device, generator=generator)
            choose_gp = score >= c
            chosen = (~choose_gp).to(torch.long)
            best = torch.maximum(latent[:, t], c)
            chosen_value = torch.where(choose_gp, latent[:, t], c)
            regret_t = best - chosen_value
            final_reg_buf += regret_t

            if store_raw:
                star = (latent[:, t] < c).to(torch.long)
                a_buf[:, t] = chosen
                star_buf[:, t] = star
                reg_buf[:, t] = regret_t
                score_buf[:, t] = score
                score_std_buf[:, t] = draw_std
                mu_buf[:, t] = mu_t
                std_buf[:, t] = torch.sqrt(var_t)

            if t + 1 >= horizon:
                continue
            obs_idx = torch.nonzero(choose_gp, as_tuple=False).squeeze(1)
            if obs_idx.numel() == 0:
                continue
            obs_var = torch.clamp(sigma[obs_idx, t, t] + sigma2_y, min=1e-12)
            resid = rewards[obs_idx, t] - mu[obs_idx, t]
            k_vec = sigma[obs_idx, t + 1 :, t]
            gain = k_vec / obs_var[:, None]
            mu[obs_idx, t + 1 :] = mu[obs_idx, t + 1 :] + gain * resid[:, None]
            sigma[obs_idx, t + 1 :, t + 1 :] = (
                sigma[obs_idx, t + 1 :, t + 1 :]
                - (k_vec[:, :, None] * k_vec[:, None, :]) / obs_var[:, None, None]
            )
            sigma[obs_idx, t + 1 :, t + 1 :] = 0.5 * (
                sigma[obs_idx, t + 1 :, t + 1 :] + sigma[obs_idx, t + 1 :, t + 1 :].transpose(-1, -2)
            )

        sl = slice(start, end)
        out_final_reg[sl] = final_reg_buf.cpu().numpy()
        if store_raw:
            out_a[sl] = a_buf.cpu().numpy()
            out_star[sl] = star_buf.cpu().numpy()
            out_reg[sl] = reg_buf.cpu().numpy()
            out_score[sl] = score_buf.cpu().numpy()
            out_score_std[sl] = score_std_buf.cpu().numpy()
            out_mu[sl] = mu_buf.cpu().numpy()
            out_std[sl] = std_buf.cpu().numpy()

    def by_instance(arr: np.ndarray) -> np.ndarray:
        return arr.reshape(n_instances, n_reps, horizon)

    final_by_instance = out_final_reg.reshape(n_instances, n_reps)
    if not store_raw:
        return {
            "final_cumulative_regret_raw": final_by_instance,
            "n_reps": np.full((n_instances,), n_reps, dtype=np.int64),
            "fixed_arm_values": np.full((n_instances,), c_value, dtype=np.float32),
        }

    result = {
        "a_pi_raw": by_instance(out_a),
        "a_star_raw": by_instance(out_star),
        "reg_star_pi_raw": by_instance(out_reg),
        "score_raw": by_instance(out_score),
        "score_std_raw": by_instance(out_score_std),
        "mu_sample_raw": by_instance(out_mu),
        "std_sample_raw": by_instance(out_std),
        "a_pi": by_instance(out_a).mean(axis=1),
        "a_star": by_instance(out_star)[:, 0, :],
        "reg_star_pi": by_instance(out_reg).mean(axis=1),
        "score": by_instance(out_score).mean(axis=1),
        "score_std": by_instance(out_score_std).mean(axis=1),
        "mu_sample": by_instance(out_mu).mean(axis=1)[:, :, None, None],
        "std_sample": by_instance(out_std).mean(axis=1)[:, :, None, None],
        "n_reps": np.full((n_instances,), n_reps, dtype=np.int64),
        "fixed_arm_values": np.full((n_instances,), c_value, dtype=np.float32),
    }
    if policy == "TS":
        result["theta_samples_raw"] = result["score_raw"][:, :, :, None, None]
        result["theta_samples"] = result["score"][:, :, None, None]
    else:
        result["ps_estimate_raw"] = result["score_raw"]
        result["ps_estimate"] = result["score"]
    return result


def _save_npz(path: Path, result: dict, instance_indices: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(result)
    payload["instance_idx"] = np.asarray(instance_indices, dtype=np.int64)
    np.savez(path, **payload)


def _cum_stats(reg_raw: np.ndarray):
    arr = np.asarray(reg_raw, dtype=np.float64)
    if arr.ndim == 2:
        paths = arr
    elif arr.ndim == 3:
        paths = arr.reshape(arr.shape[0] * arr.shape[1], arr.shape[2])
    else:
        raise ValueError(f"unexpected regret shape: {arr.shape}")
    cum = np.cumsum(paths, axis=1)
    mean = cum.mean(axis=0)
    std = cum.std(axis=0, ddof=0)
    return mean, std, cum[:, -1]


def _plot_compare(ts_result: dict, ps_result: dict, out_path: Path) -> None:
    ts_mean, ts_std, _ = _cum_stats(ts_result["reg_star_pi_raw"])
    ps_mean, ps_std, _ = _cum_stats(ps_result["reg_star_pi_raw"])
    x = np.arange(1, len(ts_mean) + 1)

    plt.figure(figsize=(7.2, 4.4))
    for label, mean, std, color in [
        ("TS", ts_mean, ts_std, "#1f77b4"),
        ("PS", ps_mean, ps_std, "#d62728"),
    ]:
        plt.plot(x, mean, label=label, color=color, linewidth=2.0)
        plt.fill_between(x, mean - std, mean + std, color=color, alpha=0.15, linewidth=0)
    plt.xlabel("t")
    plt.ylabel("cumulative regret")
    plt.title("GP one-arm bandit: TS vs PS")
    plt.grid(alpha=0.25)
    plt.legend(frameon=False)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close()


def _summary(policy_result: dict) -> dict:
    if "final_cumulative_regret_raw" in policy_result:
        final = np.asarray(policy_result["final_cumulative_regret_raw"], dtype=np.float64).reshape(-1)
        return {
            "final_cumulative_regret_mean": float(final.mean()),
            "final_cumulative_regret_std": float(final.std(ddof=0)),
            "mean_curve_final": float(final.mean()),
            "std_curve_final": float(final.std(ddof=0)),
        }
    mean, std, final = _cum_stats(policy_result["reg_star_pi_raw"])
    return {
        "final_cumulative_regret_mean": float(final.mean()),
        "final_cumulative_regret_std": float(final.std(ddof=0)),
        "mean_curve_final": float(mean[-1]),
        "std_curve_final": float(std[-1]),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare GP Thompson Sampling and Predictive Sampling on K=1 toy bandits.")
    parser.add_argument("--run-dir", required=True, help="Existing GP run directory.")
    parser.add_argument("--num-instances", type=int, default=100)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--n-reps", type=int, default=1)
    parser.add_argument("--fixed-arm-value", type=float, default=0.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--path-batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260515)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA is unavailable in this Python context; stopping instead of CPU fallback.")
    device = torch.device(args.device)
    _ = torch.randn(1, device=device)

    run_dir = _resolve_run_dir(args.run_dir)
    model, rewards_all, latent_all, data_dir, data_cfg, gp_vals = _load_gp_model_and_data(run_dir)

    stop = min(args.start_index + args.num_instances, rewards_all.shape[0])
    instance_indices = np.arange(args.start_index, stop, dtype=np.int64)
    rewards_base = rewards_all[instance_indices]
    latent_base = latent_all[instance_indices]

    out_dir = run_dir / "ps"
    ts_result = _policy_k1_gpu(
        policy="TS",
        model=model,
        rewards_base=rewards_base,
        latent_base=latent_base,
        n_reps=args.n_reps,
        fixed_arm_value=args.fixed_arm_value,
        device=device,
        path_batch_size=args.path_batch_size,
        seed=args.seed,
    )
    ps_result = _policy_k1_gpu(
        policy="PS",
        model=model,
        rewards_base=rewards_base,
        latent_base=latent_base,
        n_reps=args.n_reps,
        fixed_arm_value=args.fixed_arm_value,
        device=device,
        path_batch_size=args.path_batch_size,
        seed=args.seed + 1,
    )

    ts_path = out_dir / "TS_K1_for_PS_compare.npz"
    ps_path = out_dir / "PS_K1.npz"
    _save_npz(ts_path, ts_result, instance_indices)
    _save_npz(ps_path, ps_result, instance_indices)

    plot_path = out_dir / "GP_K1_TS_vs_PS_cumulative_regret.png"
    _plot_compare(ts_result, ps_result, plot_path)

    summary = {
        "run_dir": str(run_dir),
        "data_dir": str(data_dir),
        "instance_indices": [int(instance_indices[0]), int(instance_indices[-1])] if len(instance_indices) else [],
        "n_instances": int(len(instance_indices)),
        "n_reps": int(args.n_reps),
        "fixed_arm_value": float(args.fixed_arm_value),
        "device": str(device),
        "policy_indexing": "at Python index t, PS conditions on sampled noisy outcomes at indices t+1,...,T-1",
        "model_data_cfg": data_cfg,
        "learned_gp_hyper": gp_vals,
        "TS": _summary(ts_result),
        "PS": _summary(ps_result),
        "outputs": {
            "ts_npz": str(ts_path),
            "ps_npz": str(ps_path),
            "plot": str(plot_path),
        },
    }
    summary_path = out_dir / "TS_vs_PS_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
