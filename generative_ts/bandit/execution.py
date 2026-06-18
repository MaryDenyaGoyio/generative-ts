from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_DIR = PROJECT_ROOT / "generative_ts" / "external" / "repos"
if REPO_DIR.exists():
    repo_str = str(REPO_DIR)
    if repo_str not in sys.path:
        sys.path.append(repo_str)

from ..dataset.ar1 import AR1_ts
from ..dataset.gp import GP_ts
from ..dataset.gp_add import GP_add_ts
from ..dataset.gp_rq import GP_rq_ts
from ..models.gpp_vae import GPP_VAE_ts
from ..models.vrnn import VRNN_ts
from ..models.checkpoint import load_model_from_checkpoint
from .info import one_arm_gaussian_info_metrics
from .ts import thompson_sampling


def ts_model(
    run_dir: str | Path,
    num_arms: int,
    instance_indices: list[int] | int | None = None,
    n_samples: int = 1,
    n_reps: int = 1,
    save_dir: str | Path | None = None,
    force_recompute: bool = False,
    baseline: str | None = None,
    dataset_path: str | Path | None = None,
    make_plots: bool = False,
    plot_config: dict | None = None,
    gp_tau_override: float | None = None,
    run_label: str | None = None,
    use_gpu: bool = False,
    gpu_device: str = "cuda:0",
    strict_gpu: bool = False,
    fixed_arm_value: float | None = None,
    sample_kwargs: dict | None = None,
):
    _ = make_plots, plot_config
    sample_kwargs = {} if sample_kwargs is None else dict(sample_kwargs)

    if baseline is not None and dataset_path is not None:
        ds_raw = str(dataset_path)
        ds_candidates = [Path(ds_raw)]
        ds_candidates += [PROJECT_ROOT / ds_raw] if ds_raw.startswith("generative_ts/") else [PROJECT_ROOT / "generative_ts" / ds_raw]
        ds_base = PROJECT_ROOT / "generative_ts" / "dataset"
        gp_base = ds_base / "gp_data"
        name = Path(ds_raw).name
        variants = [
            name,
            name.replace("stdY1.0", "stdY1"),
            name.replace("_sigmaf1", ""),
            name.replace("_sigmaf1.0", ""),
            name.replace("_sigmaf1", "").replace("stdY1.0", "stdY1"),
        ]
        ds_candidates += [root / v for root in (ds_base, gp_base) for v in variants]
        data_dir = next((p for p in ds_candidates if p.exists()), None)
        if data_dir is None:
            for root in (ds_base, gp_base):
                if not root.exists():
                    continue
                for v in variants:
                    m = sorted(root.glob(f"{v}*"))
                    if m:
                        data_dir = m[0]
                        break
                if data_dir is not None:
                    break
        if data_dir is None:
            raise FileNotFoundError(f"dataset not found: {dataset_path}")

        cfg_path = data_dir / "config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"config.json not found in {data_dir}")
        config = json.loads(cfg_path.read_text(encoding="utf-8"))
        b = baseline.lower()
        if b == "ar1":
            model = AR1_ts(config_dict=config)
        elif b == "gp":
            if gp_tau_override is not None:
                cfg_data = config.get("data")
                if not isinstance(cfg_data, dict):
                    raise KeyError("config['data'] is required for GP baseline")
                config = dict(config)
                config["data"] = dict(cfg_data)
                config["data"]["tau"] = float(gp_tau_override)
            model = GP_ts(config_dict=config)
        else:
            raise ValueError(f"Unknown baseline: {baseline}")
        if save_dir is not None:
            out_dir = Path(save_dir)
        else:
            data_cfg = config.get("data", {})
            std_y = float(np.sqrt(float(data_cfg["sigma2_Y"]))) if "sigma2_Y" in data_cfg else data_cfg.get("std_Y", 1)
            out_dir = PROJECT_ROOT / "generative_ts" / "artifacts" / "saves" / f"{datetime.now().strftime('%y%m%d_%H%M%S')}_{b.upper()}_stdY{std_y}" / "ts"
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        run_name = str(run_dir)
        run_path = Path(run_name)
        if not run_path.exists():
            direct = PROJECT_ROOT / "generative_ts" / "artifacts" / "saves" / run_name
            if direct.exists():
                run_path = direct
            else:
                saves_root = PROJECT_ROOT / "generative_ts" / "artifacts" / "saves"
                match = next((p for p in saves_root.glob(f"*{run_name}*") if p.exists()), None)
                if match is None:
                    match = next((p for p in saves_root.rglob(f"*{run_name}*") if p.exists()), None)
                run_path = match if match is not None else direct
        if not run_path.exists():
            raise FileNotFoundError(f"run_dir not found: {run_dir}")

        out_dir = Path(save_dir) if save_dir is not None else run_path / "ts"
        out_dir.mkdir(parents=True, exist_ok=True)

        config = json.loads((run_path / "config.json").read_text(encoding="utf-8"))
        is_gp_run = config.get("model_type") in {"GP_HYPER", "GP", "GP_FIX", "GP_fix", "GP_ADD", "GP_RQ"}
        resume = None if is_gp_run else load_model_from_checkpoint(run_path)
        cfg = config if resume is None else resume["config"]

        if baseline is None:
            if is_gp_run:
                gp_final = run_path / "gp_hyper_final.json"
                if not gp_final.exists():
                    raise FileNotFoundError(f"gp_hyper_final.json not found: {gp_final}")
                gp_vals = json.loads(gp_final.read_text(encoding="utf-8"))
                if "data" in cfg:
                    data_cfg = dict(cfg["data"])
                else:
                    ds_raw = str(cfg["dataset_path"])
                    ds_candidates = [Path(ds_raw), PROJECT_ROOT / ds_raw, PROJECT_ROOT / "generative_ts" / ds_raw]
                    ds_resolved = next((p for p in ds_candidates if p.exists()), None)
                    if ds_resolved is None:
                        raise FileNotFoundError(f"dataset config not found: {cfg['dataset_path']}")
                    ds_cfg = json.loads((ds_resolved / "config.json").read_text(encoding="utf-8"))
                    data_cfg = ds_cfg["data"]
                if config.get("model_type") == "GP_ADD":
                    data_cfg["tau1"] = float(gp_vals["tau1"])
                    data_cfg["tau2"] = float(gp_vals["tau2"])
                elif config.get("model_type") == "GP_RQ":
                    data_cfg["tau"] = float(gp_vals["tau"])
                    data_cfg["alpha"] = float(gp_vals.get("alpha", data_cfg.get("alpha", 1.0)))
                else:
                    data_cfg["tau"] = float(gp_vals["tau"])
                if "nu2" in gp_vals:
                    nu2 = float(gp_vals["nu2"])
                elif "v" in gp_vals:
                    nu2 = float(gp_vals["v"]) ** 2
                else:
                    raise KeyError(f"gp_hyper_final.json missing both 'nu2' and 'v': {gp_final}")
                data_cfg["v"] = float(np.sqrt(max(nu2, 0.0)))
                if "sigma2_Y" in gp_vals:
                    sigma2_y = float(gp_vals["sigma2_Y"])
                elif "sigma_y" in gp_vals:
                    sigma2_y = float(gp_vals["sigma_y"])
                else:
                    raise KeyError(f"gp_hyper_final.json missing both 'sigma2_Y' and 'sigma_y': {gp_final}")
                data_cfg["sigma2_Y"] = sigma2_y
                data_cfg["std_Y"] = float(np.sqrt(sigma2_y))
                if config.get("model_type") == "GP_ADD":
                    model = GP_add_ts(config_dict={"data": data_cfg})
                elif config.get("model_type") == "GP_RQ":
                    model = GP_rq_ts(config_dict={"data": data_cfg})
                else:
                    model = GP_ts(config_dict={"data": data_cfg})
            else:
                model = resume["model"].eval()
        elif baseline.lower() == "ar1":
            model = AR1_ts(config_dict=cfg)
        elif baseline.lower() == "gp":
            model = GP_ts(config_dict=cfg)
        else:
            raise ValueError(f"Unknown baseline: {baseline}")

        ds_raw = str(cfg.get("dataset_path", ""))
        ds_candidates = [Path(ds_raw), PROJECT_ROOT / ds_raw, PROJECT_ROOT / "generative_ts" / ds_raw]
        ds_base = PROJECT_ROOT / "generative_ts" / "dataset"
        gp_base = ds_base / "gp_data"
        name = Path(ds_raw).name
        variants = [
            name,
            name.replace("stdY1.0", "stdY1"),
            name.replace("_sigmaf1", ""),
            name.replace("_sigmaf1.0", ""),
            name.replace("_sigmaf1", "").replace("stdY1.0", "stdY1"),
        ]
        ds_candidates += [root / v for root in (ds_base, gp_base) for v in variants]
        data_dir = next((p for p in ds_candidates if p.exists()), None)
        if data_dir is None:
            for root in (ds_base, gp_base):
                if not root.exists():
                    continue
                for v in variants:
                    m = sorted(root.glob(f"{v}*"))
                    if m:
                        data_dir = m[0]
                        break
                if data_dir is not None:
                    break
        if data_dir is None:
            raise FileNotFoundError(f"dataset not found: {cfg.get('dataset_path')}")

    y_all = np.load(data_dir / "outcome_Y.npy")
    theta_all = np.load(data_dir / "latent_theta.npy")
    if isinstance(instance_indices, int):
        instance_indices = [instance_indices]
    elif instance_indices is None:
        step = 1 if num_arms == 1 else num_arms
        instance_indices = list(range(0, len(y_all), step))
    else:
        instance_indices = list(instance_indices)

    if num_arms == 1:
        if fixed_arm_value is None:
            fixed_arm_values = {int(idx): 0.0 for idx in instance_indices}
        else:
            fixed_arm_values = {int(idx): float(fixed_arm_value) for idx in instance_indices}
    else:
        fixed_arm_values = None
    is_batch = len(instance_indices) > 1
    result_path = out_dir / f"TS_K{num_arms}.npz"

    cached = {}
    if result_path.exists() and not force_recompute:
        with np.load(result_path) as data:
            has_new = all(k in data for k in ("instance_idx", "a_pi", "reg_star_pi", "theta_samples"))
            has_old = all(k in data for k in ("instance_idx", "choices", "regret", "theta_samples"))
            if has_new or has_old:
                a_key, reg_key = ("a_pi", "reg_star_pi") if has_new else ("choices", "regret")
                inst = data["instance_idx"]
                n_samples_arr = data["n_samples"] if "n_samples" in data else [n_samples] * len(inst)
                n_reps_arr = data["n_reps"] if "n_reps" in data else [n_reps] * len(inst)
                saved_fixed = data["fixed_arm_values"] if "fixed_arm_values" in data else None
                for i, idx in enumerate(inst):
                    if num_arms == 1 and fixed_arm_values is not None:
                        expected_c = fixed_arm_values.get(int(idx), None)
                        if expected_c is None:
                            continue
                        if saved_fixed is None:
                            # Backward compatibility: older K=1 TS files were generated with c=0
                            # but did not store fixed_arm_values.
                            if abs(float(expected_c)) > 1e-12:
                                continue
                        else:
                            if abs(float(saved_fixed[i]) - float(expected_c)) > 1e-12:
                                continue
                    cached[(int(idx), int(n_samples_arr[i]), int(n_reps_arr[i]))] = {
                        "a_pi": data[a_key][i],
                        "a_star": data["a_star"][i] if "a_star" in data else None,
                        "reg_star_pi": data[reg_key][i],
                        "theta_samples": data["theta_samples"][i],
                        "mu_sample": data["mu_sample"][i] if "mu_sample" in data else None,
                        "std_sample": data["std_sample"][i] if "std_sample" in data else None,
                        "ts_delta": data["ts_delta"][i] if "ts_delta" in data else None,
                        "ts_info": data["ts_info"][i] if "ts_info" in data else None,
                        "ts_gamma": data["ts_gamma"][i] if "ts_gamma" in data else None,
                        "ts_p_choose": data["ts_p_choose"][i] if "ts_p_choose" in data else None,
                    }

    def _finalize_cached_row(idx: int, row: dict):
        out = {
            "a_pi": row["a_pi"],
            "a_star": row["a_star"],
            "reg_star_pi": row["reg_star_pi"],
            "theta_samples": row["theta_samples"],
            "mu_sample": row["mu_sample"],
            "std_sample": row["std_sample"],
        }
        if out["a_star"] is None:
            theta_blk = np.asarray(theta_all[idx : idx + num_arms], dtype=float)[..., 0]
            if num_arms == 1:
                c = fixed_arm_values.get(idx) if fixed_arm_values is not None else None
                if c is None:
                    raise ValueError("fixed arm value is required for K=1")
                out["a_star"] = (theta_blk[0] >= float(c)).astype(int)
            else:
                out["a_star"] = np.argmax(theta_blk, axis=0).astype(int)
        if out["mu_sample"] is None or out["std_sample"] is None:
            shp = np.asarray(out["theta_samples"], dtype=float).shape
            out["mu_sample"] = np.full(shp, np.nan, dtype=float)
            out["std_sample"] = np.full(shp, np.nan, dtype=float)
        for key in ("ts_delta", "ts_info", "ts_gamma", "ts_p_choose"):
            if row.get(key) is not None:
                out[key] = row[key]
        if num_arms == 1 and ("ts_delta" not in out) and np.all(np.isfinite(out["mu_sample"])) and np.all(np.isfinite(out["std_sample"])):
            c = fixed_arm_values.get(idx) if fixed_arm_values is not None else 0.0
            mu_arr = np.asarray(out["mu_sample"], dtype=float)
            std_arr = np.asarray(out["std_sample"], dtype=float)
            if mu_arr.ndim == 3:
                mu_arr = mu_arr[:, 0, 0]
                std_arr = std_arr[:, 0, 0]
            elif mu_arr.ndim == 2:
                mu_arr = mu_arr[0] if mu_arr.shape[0] == 1 else mu_arr[:, 0]
                std_arr = std_arr[0] if std_arr.shape[0] == 1 else std_arr[:, 0]
            metrics = one_arm_gaussian_info_metrics(mu_arr, std_arr, sigma2_y=float(model.sigma2_Y), c=float(c))
            for key in ("ts_delta", "ts_info", "ts_gamma", "ts_p_choose"):
                out[key] = np.asarray(metrics[key], dtype=np.float32)
        return out

    result_by_idx = {}
    for idx in instance_indices:
        key = (idx, n_samples, n_reps)
        if key in cached and not force_recompute:
            result_by_idx[idx] = _finalize_cached_row(idx, cached[key])

    pending = [int(idx) for idx in instance_indices if int(idx) not in result_by_idx]
    desc = f"{run_label} | TS K={num_arms}" if run_label else f"Running TS K={num_arms}"
    use_gpu_batch = bool(use_gpu and isinstance(model, (GP_ts, GP_add_ts, GP_rq_ts, VRNN_ts, GPP_VAE_ts)) and len(pending) > 0)
    if use_gpu_batch:
        if isinstance(model, GPP_VAE_ts):
            base_batch = 64 if num_arms == 1 else 32
        else:
            base_batch = 128 if num_arms == 1 else 64
        rep_count = max(1, int(n_reps))
        # Keep instance batching reasonably large and chunk repetitions separately.
        # This avoids collapsing to batch_size=1 when n_reps is large (for example 100).
        if rep_count <= 8:
            rep_chunk = rep_count
        elif rep_count <= 32:
            rep_chunk = 8
        else:
            rep_chunk = 16
        batch_size = max(1, base_batch // max(1, rep_chunk))
        for s in tqdm(range(0, len(pending), batch_size), desc=f"{desc} [GPU batch]"):
            idx_batch = pending[s : s + batch_size]
            rewards_batch = np.stack([np.asarray(y_all[idx : idx + num_arms], dtype=np.float32) for idx in idx_batch], axis=0)
            latent_batch = np.stack([np.asarray(theta_all[idx : idx + num_arms], dtype=np.float32) for idx in idx_batch], axis=0)
            fixed_batch = (np.asarray([fixed_arm_values[idx] for idx in idx_batch], dtype=np.float32) if fixed_arm_values is not None else None)
            if rep_count > 1:
                B = len(idx_batch)
                acc_a_pi = [None] * B
                acc_reg = [None] * B
                acc_theta = [None] * B
                acc_mu = [None] * B
                acc_std = [None] * B
                acc_delta = [None] * B
                acc_info = [None] * B
                acc_p = [None] * B
                acc_counts = [0] * B
                keep_a_star = [None] * B
                for rep_start in range(0, rep_count, rep_chunk):
                    rep_this = min(rep_chunk, rep_count - rep_start)
                    rewards_rep = np.repeat(rewards_batch, rep_this, axis=0)
                    latent_rep = np.repeat(latent_batch, rep_this, axis=0)
                    fixed_rep = (None if fixed_batch is None else np.repeat(fixed_batch, rep_this, axis=0))
                    out_b = thompson_sampling(
                        model,
                        rewards_rep,
                        latent_rep,
                        n_samples,
                        fixed_arm_value=fixed_rep,
                        baseline=baseline,
                        use_gpu=True,
                        gpu_device=gpu_device,
                        strict_gpu=strict_gpu,
                        sample_kwargs=sample_kwargs,
                    )
                    a_pi = np.asarray(out_b["a_pi"]).reshape(rep_this, B, -1)
                    a_star = np.asarray(out_b["a_star"]).reshape(rep_this, B, -1)
                    reg_star_pi = np.asarray(out_b["reg_star_pi"]).reshape(rep_this, B, -1)
                    theta_samples = np.asarray(out_b["theta_samples"]).reshape(rep_this, B, *np.asarray(out_b["theta_samples"]).shape[1:])
                    mu_sample = np.asarray(out_b["mu_sample"]).reshape(rep_this, B, *np.asarray(out_b["mu_sample"]).shape[1:])
                    std_sample = np.asarray(out_b["std_sample"]).reshape(rep_this, B, *np.asarray(out_b["std_sample"]).shape[1:])
                    ts_delta = np.asarray(out_b["ts_delta"]).reshape(rep_this, B, -1) if "ts_delta" in out_b else None
                    ts_info = np.asarray(out_b["ts_info"]).reshape(rep_this, B, -1) if "ts_info" in out_b else None
                    ts_p_choose = np.asarray(out_b["ts_p_choose"]).reshape(rep_this, B, -1) if "ts_p_choose" in out_b else None
                    for j in range(B):
                        if keep_a_star[j] is None:
                            keep_a_star[j] = a_star[0, j]
                        if acc_a_pi[j] is None:
                            acc_a_pi[j] = np.sum(a_pi[:, j], axis=0, dtype=np.float64)
                            acc_reg[j] = np.sum(reg_star_pi[:, j], axis=0, dtype=np.float64)
                            acc_theta[j] = np.sum(theta_samples[:, j], axis=0, dtype=np.float64)
                            acc_mu[j] = np.sum(mu_sample[:, j], axis=0, dtype=np.float64)
                            acc_std[j] = np.sum(std_sample[:, j], axis=0, dtype=np.float64)
                            if ts_delta is not None and ts_info is not None:
                                acc_delta[j] = np.sum(ts_delta[:, j], axis=0, dtype=np.float64)
                                acc_info[j] = np.sum(ts_info[:, j], axis=0, dtype=np.float64)
                                acc_p[j] = np.sum(ts_p_choose[:, j], axis=0, dtype=np.float64) if ts_p_choose is not None else None
                        else:
                            acc_a_pi[j] += np.sum(a_pi[:, j], axis=0, dtype=np.float64)
                            acc_reg[j] += np.sum(reg_star_pi[:, j], axis=0, dtype=np.float64)
                            acc_theta[j] += np.sum(theta_samples[:, j], axis=0, dtype=np.float64)
                            acc_mu[j] += np.sum(mu_sample[:, j], axis=0, dtype=np.float64)
                            acc_std[j] += np.sum(std_sample[:, j], axis=0, dtype=np.float64)
                            if ts_delta is not None and ts_info is not None and acc_delta[j] is not None:
                                acc_delta[j] += np.sum(ts_delta[:, j], axis=0, dtype=np.float64)
                                acc_info[j] += np.sum(ts_info[:, j], axis=0, dtype=np.float64)
                                if ts_p_choose is not None and acc_p[j] is not None:
                                    acc_p[j] += np.sum(ts_p_choose[:, j], axis=0, dtype=np.float64)
                        acc_counts[j] += rep_this
                for j, idx in enumerate(idx_batch):
                    denom = float(acc_counts[j])
                    row = {
                        "a_pi": (acc_a_pi[j] / denom).astype(np.float32),
                        "a_star": keep_a_star[j],
                        "reg_star_pi": (acc_reg[j] / denom).astype(np.float32),
                        "theta_samples": (acc_theta[j] / denom).astype(np.float32),
                        "mu_sample": (acc_mu[j] / denom).astype(np.float32),
                        "std_sample": (acc_std[j] / denom).astype(np.float32),
                    }
                    if acc_delta[j] is not None and acc_info[j] is not None:
                        delta_mean = acc_delta[j] / denom
                        info_mean = acc_info[j] / denom
                        row["ts_delta"] = delta_mean.astype(np.float32)
                        row["ts_info"] = info_mean.astype(np.float32)
                        row["ts_gamma"] = np.divide(
                            delta_mean * delta_mean,
                            info_mean,
                            out=np.full_like(delta_mean, np.nan, dtype=np.float64),
                            where=info_mean > 1e-15,
                        ).astype(np.float32)
                        if acc_p[j] is not None:
                            row["ts_p_choose"] = (acc_p[j] / denom).astype(np.float32)
                    result_by_idx[int(idx)] = row
            else:
                out_b = thompson_sampling(
                    model,
                    rewards_batch,
                    latent_batch,
                    n_samples,
                    fixed_arm_value=fixed_batch,
                    baseline=baseline,
                    use_gpu=True,
                    gpu_device=gpu_device,
                    strict_gpu=strict_gpu,
                    sample_kwargs=sample_kwargs,
                )
                for j, idx in enumerate(idx_batch):
                    result_by_idx[int(idx)] = {
                        "a_pi": out_b["a_pi"][j],
                        "a_star": out_b["a_star"][j],
                        "reg_star_pi": out_b["reg_star_pi"][j],
                        "theta_samples": out_b["theta_samples"][j],
                        "mu_sample": out_b["mu_sample"][j],
                        "std_sample": out_b["std_sample"][j],
                    }
                    for key in ("ts_delta", "ts_info", "ts_gamma", "ts_p_choose"):
                        if key in out_b:
                            result_by_idx[int(idx)][key] = out_b[key][j]
        pending = [int(idx) for idx in instance_indices if int(idx) not in result_by_idx]

    if pending:
        for idx in tqdm(pending, desc=desc):
            start, end = idx, idx + num_arms
            if end > len(y_all):
                raise ValueError(f"instance {idx} out of bounds (K={num_arms}, N={len(y_all)})")
            rewards, latent = y_all[start:end], theta_all[start:end]
            fixed_arm_value = fixed_arm_values.get(idx) if fixed_arm_values is not None else None

            rep_a, rep_star, rep_reg, rep_theta, rep_mu, rep_std = [], [], [], [], [], []
            rep_delta, rep_info, rep_p = [], [], []
            for _ in range(n_reps):
                out = thompson_sampling(
                    model,
                    rewards,
                    latent,
                    n_samples,
                    fixed_arm_value=fixed_arm_value,
                    baseline=baseline,
                    use_gpu=use_gpu,
                    gpu_device=gpu_device,
                    strict_gpu=strict_gpu,
                    sample_kwargs=sample_kwargs,
                )
                rep_a.append(out["a_pi"])
                rep_star.append(out["a_star"])
                rep_reg.append(out["reg_star_pi"])
                rep_theta.append(out["theta_samples"])
                rep_mu.append(out["mu_sample"])
                rep_std.append(out["std_sample"])
                if "ts_delta" in out and "ts_info" in out:
                    rep_delta.append(out["ts_delta"])
                    rep_info.append(out["ts_info"])
                    if "ts_p_choose" in out:
                        rep_p.append(out["ts_p_choose"])

            row = {
                "a_pi": rep_a[0] if n_reps == 1 else np.mean(rep_a, axis=0),
                "a_star": rep_star[0],
                "reg_star_pi": rep_reg[0] if n_reps == 1 else np.mean(rep_reg, axis=0),
                "theta_samples": rep_theta[0] if n_reps == 1 else np.mean(rep_theta, axis=0),
                "mu_sample": rep_mu[0] if n_reps == 1 else np.mean(rep_mu, axis=0),
                "std_sample": rep_std[0] if n_reps == 1 else np.mean(rep_std, axis=0),
            }
            if rep_delta and rep_info:
                delta_mean = rep_delta[0] if n_reps == 1 else np.mean(rep_delta, axis=0)
                info_mean = rep_info[0] if n_reps == 1 else np.mean(rep_info, axis=0)
                row["ts_delta"] = np.asarray(delta_mean, dtype=np.float32)
                row["ts_info"] = np.asarray(info_mean, dtype=np.float32)
                row["ts_gamma"] = np.divide(
                    np.asarray(delta_mean, dtype=float) ** 2,
                    np.asarray(info_mean, dtype=float),
                    out=np.full_like(np.asarray(delta_mean, dtype=float), np.nan, dtype=float),
                    where=np.asarray(info_mean, dtype=float) > 1e-15,
                ).astype(np.float32)
                if rep_p:
                    row["ts_p_choose"] = np.asarray(rep_p[0] if n_reps == 1 else np.mean(rep_p, axis=0), dtype=np.float32)
            result_by_idx[idx] = row

    all_results = {
        "a_pi": [], "a_star": [], "reg_star_pi": [], "theta_samples": [], "mu_sample": [], "std_sample": [],
        "instance_idx": [], "n_samples": [], "n_reps": [],
    }
    for idx in instance_indices:
        if idx not in result_by_idx:
            raise RuntimeError(f"missing TS result for idx={idx}")
        row = result_by_idx[idx]
        all_results["a_pi"].append(row["a_pi"])
        all_results["a_star"].append(row["a_star"])
        all_results["reg_star_pi"].append(row["reg_star_pi"])
        all_results["theta_samples"].append(row["theta_samples"])
        all_results["mu_sample"].append(row["mu_sample"])
        all_results["std_sample"].append(row["std_sample"])
        for key in ("ts_delta", "ts_info", "ts_gamma", "ts_p_choose"):
            if key in row:
                all_results.setdefault(key, []).append(row[key])
        all_results["instance_idx"].append(idx)
        all_results["n_samples"].append(n_samples)
        all_results["n_reps"].append(n_reps)

    save_dict = {
        "a_pi": np.array(all_results["a_pi"]),
        "a_star": np.array(all_results["a_star"]),
        "reg_star_pi": np.array(all_results["reg_star_pi"]),
        "theta_samples": np.array(all_results["theta_samples"]),
        "mu_sample": np.array(all_results["mu_sample"]),
        "std_sample": np.array(all_results["std_sample"]),
        "instance_idx": np.array(all_results["instance_idx"]),
        "n_samples": np.array(all_results["n_samples"]),
        "n_reps": np.array(all_results["n_reps"]),
    }
    for key in ("ts_delta", "ts_info", "ts_gamma", "ts_p_choose"):
        if key in all_results and len(all_results[key]) == len(all_results["instance_idx"]):
            save_dict[key] = np.array(all_results[key])
    if fixed_arm_values is not None:
        save_dict["fixed_arm_values"] = np.array([fixed_arm_values[int(i)] for i in all_results["instance_idx"]], dtype=float)
    np.savez(result_path, **save_dict)
    return all_results if is_batch else all_results["a_pi"][0]


__all__ = ["ts_model"]
