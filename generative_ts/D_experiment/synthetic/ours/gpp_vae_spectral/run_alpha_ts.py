from __future__ import annotations
from generative_ts.paths import LOGS_ROOT as ARTIFACT_LOGS_ROOT, PLOTS_ROOT as ARTIFACT_PLOTS_ROOT, SAVES_ROOT as ARTIFACT_SAVES_ROOT

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from generative_ts.D_experiment.synthetic.execution import ts_model
from generative_ts.B_pipeline.training.checkpoint import load_model_from_checkpoint


from generative_ts.paths import PROJECT_ROOT
RUN_DIR = ARTIFACT_SAVES_ROOT / "GPP_VAE" / "260410_082001_GPP_VAE_lmbd0_data_gpvae_soft_blob_T30_lt5_a1_r3_sig0.1_N1000"
PLOTS_DIR = ARTIFACT_PLOTS_ROOT / "ts" / "alpha_reg_by_gpp_vae"
LOGS_DIR = ARTIFACT_LOGS_ROOT


def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def _fmt_vec(vs: list[float]) -> str:
    return "_".join(_fmt(v) for v in vs)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=str, default=str(RUN_DIR))
    parser.add_argument("--num-arms", type=int, default=10)
    parser.add_argument("--num-sequences", type=int, default=1000)
    parser.add_argument("--n-reps", type=int, default=10)
    parser.add_argument("--fixed-arm-value", type=float, default=None)
    parser.add_argument("--reward-target", type=float, nargs=2, default=[0.0, 0.0])
    parser.add_argument("--alphas", type=float, nargs="*", default=None)
    parser.add_argument("--reward-calibration", type=str, default="affine", choices=["none", "affine"])
    parser.add_argument("--calib-sequences", type=int, default=256)
    return parser.parse_args()


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if x.size == 0 or y.size == 0 or x.size != y.size:
        return float("nan")
    x_std = float(np.std(x))
    y_std = float(np.std(y))
    if x_std <= 0 or y_std <= 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _resolve_dataset_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def _fit_reward_affine(
    run_dir: Path,
    *,
    num_sequences: int,
    reward_target: list[float],
    max_sequences: int,
) -> dict:
    resume = load_model_from_checkpoint(run_dir)
    model = resume["model"]
    model.eval()
    cfg = resume["config"]
    dataset_path = _resolve_dataset_path(cfg["dataset_path"])
    y_all = np.load(dataset_path / "outcome_Y.npy").astype(np.float32, copy=False)
    theta_all = np.load(dataset_path / "latent_theta.npy").astype(np.float32, copy=False)
    num_fit = min(int(num_sequences), int(y_all.shape[0]))
    if int(max_sequences) > 0:
        num_fit = min(num_fit, int(max_sequences))
    if num_fit <= 0:
        raise ValueError("No sequences available for reward calibration")

    theta_dim = int(model.theta_dim)
    latent_dim = min(theta_dim, int(theta_all.shape[-1]))
    target = np.asarray(reward_target, dtype=np.float64).reshape(latent_dim)
    device = next(model.parameters()).device
    chunk = 64
    kernel = model.kernel()
    obs_idx = torch.arange(y_all.shape[1], device=device, dtype=torch.long)
    pred_chunks: list[np.ndarray] = []
    var_chunks: list[np.ndarray] = []

    with torch.inference_mode():
        for start in range(0, num_fit, chunk):
            end = min(start + chunk, num_fit)
            y_batch = torch.as_tensor(y_all[start:end], dtype=torch.float32, device=device)
            mu_obs, std_obs = model.vae.encode(y_batch)
            theta_mean, _ = model._posterior_from_encoder_batch(mu_obs, std_obs, obs_idx, kernel)
            pred_chunks.append(theta_mean[..., :latent_dim].detach().cpu().numpy().astype(np.float64, copy=False))
            theta_cov = model._posterior_from_encoder_batch(mu_obs, std_obs, obs_idx, kernel)[1]
            var_chunks.append(
                torch.diagonal(theta_cov[..., :latent_dim, :, :], dim1=-2, dim2=-1)
                .transpose(1, 2)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64, copy=False)
            )

    pred = np.concatenate(pred_chunks, axis=0).reshape(-1, latent_dim)
    pred_var = np.concatenate(var_chunks, axis=0).reshape(-1, latent_dim)
    true = theta_all[:num_fit, :, :latent_dim].reshape(-1, latent_dim).astype(np.float64, copy=False)
    x_aug = np.concatenate([pred, np.ones((pred.shape[0], 1), dtype=np.float64)], axis=1)
    coef, *_ = np.linalg.lstsq(x_aug, true, rcond=None)
    linear = coef[:-1, :]
    bias = coef[-1, :]
    pred_aligned = pred @ linear + bias
    pred_var_aligned = pred_var @ (linear ** 2)

    utility_true = -np.sum((true - target) ** 2, axis=1)
    utility_raw = -np.sum((pred - target) ** 2, axis=1)
    utility_aligned = -np.sum((pred_aligned - target) ** 2, axis=1)
    u_x = np.column_stack([utility_aligned, np.ones_like(utility_aligned)])
    u_coef, *_ = np.linalg.lstsq(u_x, utility_true, rcond=None)
    utility_scale = float(u_coef[0])
    utility_bias = float(u_coef[1])
    utility_recal = utility_scale * utility_aligned + utility_bias
    resid = true - pred_aligned
    var_scale = float(np.mean(resid ** 2) / max(np.mean(pred_var_aligned), 1e-12))

    return {
        "method": "affine",
        "num_sequences": int(num_fit),
        "matrix": linear.T.astype(np.float32).tolist(),
        "bias": bias.astype(np.float32).tolist(),
        "utility_scale": utility_scale,
        "utility_bias": utility_bias,
        "var_scale": var_scale,
        "utility_corr_raw": _safe_corr(utility_true, utility_raw),
        "utility_corr_aligned": _safe_corr(utility_true, utility_aligned),
        "utility_corr_recal": _safe_corr(utility_true, utility_recal),
        "utility_mean_true": float(np.mean(utility_true)),
        "utility_mean_raw": float(np.mean(utility_raw)),
        "utility_mean_aligned": float(np.mean(utility_aligned)),
        "utility_mean_recal": float(np.mean(utility_recal)),
        "utility_mse_raw": float(np.mean((utility_true - utility_raw) ** 2)),
        "utility_mse_aligned": float(np.mean((utility_true - utility_aligned) ** 2)),
        "utility_mse_recal": float(np.mean((utility_true - utility_recal) ** 2)),
    }


def main() -> None:
    args = _parse_args()
    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        raise FileNotFoundError(f"run dir not found: {run_dir}")

    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    ds_name = Path(cfg["dataset_path"]).name
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    if args.alphas:
        alpha_grid = [float(x) for x in args.alphas]
    else:
        alpha_grid = [round(x, 1) for x in np.linspace(0.0, 1.0, 11)]
    num_arms = int(args.num_arms)
    num_sequences = int(args.num_sequences)
    n_reps = int(args.n_reps)
    reward_target = [float(x) for x in args.reward_target]
    fixed_arm_value = None if args.fixed_arm_value is None else float(args.fixed_arm_value)
    target_tag = _fmt_vec(reward_target)
    indices = list(range(0, num_sequences, num_arms))
    fixed_tag = "" if num_arms != 1 or fixed_arm_value is None else f"_fixed{_fmt(fixed_arm_value)}"
    reward_calibration = None
    calib_tag = ""
    if args.reward_calibration == "affine":
        reward_calibration = _fit_reward_affine(
            run_dir,
            num_sequences=num_sequences,
            reward_target=reward_target,
            max_sequences=int(args.calib_sequences),
        )
        calib_tag = "_affine"
        print(
            "[CALIB] affine "
            f"num_sequences={reward_calibration['num_sequences']} "
            f"utility_corr_raw={reward_calibration['utility_corr_raw']:.6f} "
            f"utility_corr_aligned={reward_calibration['utility_corr_aligned']:.6f} "
            f"utility_corr_recal={reward_calibration['utility_corr_recal']:.6f} "
            f"utility_scale={reward_calibration['utility_scale']:.6f} "
            f"var_scale={reward_calibration['var_scale']:.6f}",
            flush=True,
        )

    rows = []
    for alpha in alpha_grid:
        print(f"[ALPHA] start alpha={_fmt(alpha)} run={run_dir.name}", flush=True)
        out_dir = run_dir / "ts_alpha" / f"K{num_arms}{fixed_tag}_c{target_tag}{calib_tag}" / f"alpha{_fmt(alpha)}"
        sample_kwargs = {
            "alpha": float(alpha),
            "reward_target": reward_target,
        }
        if reward_calibration is not None:
            sample_kwargs["reward_affine_matrix"] = reward_calibration["matrix"]
            sample_kwargs["reward_affine_bias"] = reward_calibration["bias"]
            sample_kwargs["reward_utility_scale"] = reward_calibration["utility_scale"]
            sample_kwargs["reward_utility_bias"] = reward_calibration["utility_bias"]
            sample_kwargs["reward_var_scale"] = reward_calibration["var_scale"]
        ts_model(
            run_dir=run_dir,
            num_arms=num_arms,
            instance_indices=indices,
            n_samples=1,
            n_reps=n_reps,
            save_dir=out_dir,
            force_recompute=True,
            make_plots=False,
            run_label=f"{run_dir.name}|alpha={_fmt(alpha)}",
            use_gpu=True,
            gpu_device="cuda:0",
            strict_gpu=True,
            fixed_arm_value=fixed_arm_value,
            sample_kwargs=sample_kwargs,
        )
        with np.load(out_dir / f"TS_K{num_arms}.npz") as d:
            reg_star_pi = np.asarray(d["reg_star_pi"], dtype=float)
            final_cum_reg = float(np.mean(np.cumsum(reg_star_pi, axis=1)[:, -1]))
            mean_inst_reg = float(np.mean(reg_star_pi))
        print(
            f"[ALPHA] done alpha={_fmt(alpha)} "
            f"mean_final_cumulative_regret={final_cum_reg:.6f} "
            f"mean_instantaneous_regret={mean_inst_reg:.6f}",
            flush=True,
        )
        rows.append(
            {
                "alpha": float(alpha),
                "mean_final_cumulative_regret": final_cum_reg,
                "mean_instantaneous_regret": mean_inst_reg,
                "run_dir": str(run_dir),
                "save_dir": str(out_dir),
                "num_arms": int(num_arms),
                "num_sequences": int(num_sequences),
                "num_instances": len(indices),
                "n_reps": int(n_reps),
                "fixed_arm_value": fixed_arm_value,
                "reward_definition": {
                    "type": "latent_quadratic",
                    "formula": "u(theta_t) = -||theta_t - c_star||^2",
                    "c_star": reward_target,
                },
                "reward_calibration": reward_calibration,
            }
        )

    summary = {
        "run_dir": str(run_dir),
        "dataset": ds_name,
        "num_arms": num_arms,
        "num_sequences": num_sequences,
        "num_instances": len(indices),
        "n_reps": n_reps,
        "fixed_arm_value": fixed_arm_value,
        "reward_definition": {
            "type": "latent_quadratic",
            "formula": "u(theta_t) = -||theta_t - c_star||^2",
            "c_star": reward_target,
        },
        "reward_calibration": reward_calibration,
        "rows": rows,
    }
    summary_path = LOGS_DIR / f"gpp_vae_alpha_ts_summary_{run_dir.name}_K{num_arms}{fixed_tag}_c{target_tag}{calib_tag}.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    latest_summary_path = LOGS_DIR / "gpp_vae_alpha_ts_summary.json"
    latest_summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7.0, 5.2))
    xs = [r["alpha"] for r in rows]
    ys = [r["mean_final_cumulative_regret"] for r in rows]
    ax.plot(xs, ys, color="tab:blue", marker="o", linewidth=2.2)
    ax.set_xlim(1.0, 0.0)
    base_vals = np.asarray([r["mean_final_cumulative_regret"] for r in rows if abs(float(r["alpha"]) - 1.0) < 1e-12], dtype=float)
    y_top = 0.0
    if base_vals.size:
        y_top = 2.0 * max(0.0, float(np.nanmax(base_vals)))
    if y_top <= 0:
        all_vals = np.asarray(ys, dtype=float)
        y_top = max(1.0, 2.0 * max(0.0, float(np.nanmax(all_vals))) if all_vals.size else 1.0)
    ax.set_ylim(0.0, y_top)
    ax.set_xlabel("alpha")
    ax.set_ylabel("cumulative regret")
    ax.set_title(
        f"GPP_VAE: reg vs alpha for soft-blob data, "
        f"K={num_arms}{'' if fixed_arm_value is None else f', fixed={fixed_arm_value:g}'}, "
        f"c*=({reward_target[0]:g}, {reward_target[1]:g})"
        f"{'' if reward_calibration is None else ', affine-calibrated'}"
    )
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    out_path = PLOTS_DIR / f"GPP_VAE_alpha_reg_for_gpvae_soft_blob_K{num_arms}_nreps{n_reps}{fixed_tag}_c{target_tag}{calib_tag}.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[DONE] plot saved to {out_path}", flush=True)
    print(f"[DONE] summary saved to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
