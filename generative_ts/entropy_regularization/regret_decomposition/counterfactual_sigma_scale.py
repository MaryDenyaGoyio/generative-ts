#!/usr/bin/env python3
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from generative_ts.models.checkpoint import load_model_from_checkpoint
from generative_ts.train.utils import load_outcome


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "generative_ts" / "artifacts" / "plots" / "ts" / "counterfactual_sigma_scale"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _load_case(run_dir: Path) -> tuple[object, np.ndarray, np.ndarray]:
    resume = load_model_from_checkpoint(run_dir)
    model = resume["model"]
    cfg = resume["config"]
    y = load_outcome(cfg["dataset_path"]).astype(np.float32)[..., 0]
    theta = np.load(Path(cfg["dataset_path"]) / "latent_theta.npy").astype(np.float32)[..., 0]
    return model, y, theta


def _mean_final_regret(ts_path: Path) -> float:
    with np.load(ts_path) as data:
        reg = np.asarray(data["reg_star_pi"], dtype=np.float32)
    return float(reg.sum(axis=1).mean())


def _counterfactual_ts_sigma_scaled(
    model,
    y_np: np.ndarray,
    theta_np: np.ndarray,
    alpha: float,
    c: float = 0.0,
    seed: int = 0,
    gpu_device: str = "cuda:0",
):
    rewards_arr = np.asarray(y_np, dtype=np.float32)
    latent_arr = np.asarray(theta_np, dtype=np.float32)
    if rewards_arr.ndim != 2 or latent_arr.ndim != 2:
        raise ValueError(f"expected (N,T) arrays, got {rewards_arr.shape}, {latent_arr.shape}")

    bsz, horizon = rewards_arr.shape
    device = torch.device(gpu_device)
    rewards = torch.as_tensor(rewards_arr, dtype=torch.float32, device=device)
    latent = torch.as_tensor(latent_arr, dtype=torch.float32, device=device)
    c_t = torch.full((bsz,), float(c), dtype=torch.float32, device=device)

    with torch.inference_mode():
        base_k = torch.as_tensor(model._get_static_kernel(horizon)["K"], dtype=torch.float32, device=device)
        sigma2_y = float(model.sigma2_Y)
        sigma = base_k.view(1, horizon, horizon).expand(bsz, horizon, horizon).clone()
        mu = torch.zeros((bsz, horizon), dtype=torch.float32, device=device)
        reg = torch.zeros((bsz, horizon), dtype=torch.float32, device=device)
        choose = torch.zeros((bsz, horizon), dtype=torch.bool, device=device)
        useless = torch.zeros((bsz, horizon), dtype=torch.bool, device=device)
        p_choose = torch.zeros((bsz, horizon), dtype=torch.float32, device=device)
        sd_used = torch.zeros((bsz, horizon), dtype=torch.float32, device=device)

        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))
        sqrt2 = float(np.sqrt(2.0))

        for t in range(horizon):
            mu_t = mu[:, t]
            var_t = torch.clamp(sigma[:, t, t], min=1e-12)
            sd_t = torch.sqrt(var_t)
            scaled_sd = float(alpha) * sd_t
            sd_used[:, t] = scaled_sd

            if float(alpha) == 0.0:
                draw = mu_t
                choose_stoch = mu_t >= c_t
                p_choose[:, t] = (mu_t >= c_t).float()
            else:
                draw = mu_t + scaled_sd * torch.randn((bsz,), generator=gen, device=device, dtype=torch.float32)
                z = (mu_t - c_t) / torch.clamp(scaled_sd, min=1e-12)
                p_choose[:, t] = 0.5 * (1.0 + torch.erf(z / sqrt2))
                choose_stoch = draw >= c_t

            choose[:, t] = choose_stoch
            best = torch.maximum(latent[:, t], c_t)
            chosen_val = torch.where(choose_stoch, latent[:, t], c_t)
            reg[:, t] = best - chosen_val
            useless[:, t] = (latent[:, t] < c_t) & choose_stoch

            if bool(choose_stoch.any()):
                idx = torch.nonzero(choose_stoch, as_tuple=False).squeeze(1)
                k_vec = sigma[idx, :, t]
                s = torch.clamp(sigma[idx, t, t] + sigma2_y, min=1e-12)
                gain = k_vec / s[:, None]
                resid = rewards[idx, t] - mu[idx, t]
                mu[idx, :] = mu[idx, :] + gain * resid[:, None]
                sigma[idx, :, :] = sigma[idx, :, :] - (k_vec[:, :, None] * k_vec[:, None, :]) / s[:, None, None]

    reg_np = reg.cpu().numpy()
    useless_np = useless.cpu().numpy()
    choose_np = choose.cpu().numpy()
    p_np = p_choose.cpu().numpy()
    sd_np = sd_used.cpu().numpy()
    return {
        "alpha": float(alpha),
        "mean_final_regret": float(reg_np.sum(axis=1).mean()),
        "mean_useless_crossings": float(useless_np.sum(axis=1).mean()),
        "choose_stochastic_rate": float(choose_np.mean()),
        "mean_choose_prob": float(p_np.mean()),
        "mean_sigma_used": float(sd_np.mean()),
    }


def _counterfactual_ts_sigma_scaled_one(
    model,
    y_np: np.ndarray,
    theta_np: np.ndarray,
    alpha: float,
    c: float = 0.0,
    seed: int = 0,
):
    rewards = np.asarray(y_np, dtype=np.float32).reshape(-1)
    theta_true = np.asarray(theta_np, dtype=np.float32).reshape(-1)
    horizon = int(rewards.shape[0])
    mu = np.zeros(horizon, dtype=np.float32)
    sigma = np.zeros(horizon, dtype=np.float32)
    sigma_used = np.zeros(horizon, dtype=np.float32)
    draw = np.zeros(horizon, dtype=np.float32)
    p_choose = np.zeros(horizon, dtype=np.float32)
    a_pi = np.zeros(horizon, dtype=np.int64)
    a_star = np.zeros(horizon, dtype=np.int64)
    reg = np.zeros(horizon, dtype=np.float32)
    obs = []
    rng = np.random.default_rng(int(seed))

    for t in range(horizon):
        post = model.posterior(np.asarray([rewards[s] for s in obs], dtype=np.float32), T=t + 1, N=0, mask=np.asarray(obs, dtype=int), mode="local", cache_key="cf")
        if t == 0 and len(obs) == 0:
            # posterior(... target_t=t) with empty mask is simpler and exact
            post_t = model.posterior(np.zeros((0,), dtype=np.float32), T=t + 1, N=0, mask=np.asarray([], dtype=int), mode="local", cache_key="cf", target_t=t)
            mu_t = float(post_t["z_mean_t"])
            var_t = float(post_t["z_var_t"])
        else:
            post_t = model.posterior(
                np.asarray([rewards[s] for s in obs], dtype=np.float32),
                T=t + 1,
                N=0,
                mask=np.asarray(obs, dtype=int),
                mode="local",
                cache_key="cf",
                target_t=t,
            )
            mu_t = float(post_t["z_mean_t"])
            var_t = float(post_t["z_var_t"])

        sd_t = float(np.sqrt(max(var_t, 1e-12)))
        sd_use = float(alpha) * sd_t
        mu[t] = mu_t
        sigma[t] = sd_t
        sigma_used[t] = sd_use
        a_star[t] = int(theta_true[t] >= c)

        if float(alpha) == 0.0:
            draw_t = mu_t
            p_t = float(mu_t >= c)
        else:
            draw_t = float(rng.normal(mu_t, sd_use))
            p_t = float(0.5 * (1.0 + math.erf((mu_t - c) / (max(sd_use, 1e-12) * np.sqrt(2.0)))))

        draw[t] = draw_t
        p_choose[t] = p_t
        choose_stoch = bool(draw_t >= c)
        a_pi[t] = int(choose_stoch)
        reg[t] = float(max(theta_true[t], c) - (theta_true[t] if choose_stoch else c))
        if choose_stoch:
            obs.append(t)

    model.reset_kernel("cf")
    return {
        "theta_true": theta_true,
        "y": rewards,
        "mu": mu,
        "sigma": sigma,
        "sigma_used": sigma_used,
        "draw": draw,
        "p_choose": p_choose,
        "a_pi": a_pi,
        "a_star": a_star,
        "reg": reg,
        "c": float(c),
    }


def _run_case(
    label: str,
    run_l0: Path,
    run_l01: Path | None,
    alphas: list[float],
    max_instances: int | None = None,
    seed: int = 0,
):
    model, y, theta = _load_case(run_l0)
    if max_instances is not None:
        y = y[:max_instances]
        theta = theta[:max_instances]

    rows = []
    for j, alpha in enumerate(alphas):
        rows.append(
            _counterfactual_ts_sigma_scaled(
                model=model,
                y_np=y,
                theta_np=theta,
                alpha=alpha,
                c=0.0,
                seed=seed + j,
            )
        )

    actual_l01 = None
    if run_l01 is not None:
        actual_l01 = _mean_final_regret(run_l01 / "ts" / "TS_K1.npz")

    return {
        "label": label,
        "run_l0": str(run_l0),
        "run_l01": (str(run_l01) if run_l01 is not None else None),
        "n_instances": int(y.shape[0]),
        "actual_lmbd0_regret": _mean_final_regret(run_l0 / "ts" / "TS_K1.npz"),
        "actual_lmbd0.1_regret": actual_l01,
        "counterfactual": rows,
    }


def _plot(results: list[dict], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    panels = [
        ("mean_final_regret", "mean final regret"),
        ("mean_useless_crossings", "mean useless crossings"),
        ("choose_stochastic_rate", "choose stochastic rate"),
        ("mean_sigma_used", "mean used sigma"),
    ]
    for ax, (key, ylabel) in zip(axes.ravel(), panels):
        for res in results:
            xs = [r["alpha"] for r in res["counterfactual"]]
            ys = [r[key] for r in res["counterfactual"]]
            ax.plot(xs, ys, marker="o", linewidth=1.8, label=res["label"])
            if key == "mean_final_regret":
                ax.axhline(
                    res["actual_lmbd0_regret"],
                    linestyle="--",
                    linewidth=1.0,
                    alpha=0.5,
                    color=ax.lines[-1].get_color(),
                )
                if res["actual_lmbd0.1_regret"] is not None:
                    ax.axhline(
                        res["actual_lmbd0.1_regret"],
                        linestyle=":",
                        linewidth=1.2,
                        alpha=0.9,
                        color=ax.lines[-1].get_color(),
                    )
        ax.set_xlabel("alpha")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
        if key == "mean_final_regret":
            ax.set_title("--: actual lmbd=0,  : : actual lmbd=0.1")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _safe_name(label: str) -> str:
    return (
        label.replace("GP_ADD ", "GP_ADD_")
        .replace("GP ", "GP_")
        .replace("(", "")
        .replace(")", "")
        .replace(", ", "_")
        .replace("=", "")
        .replace(" ", "_")
        .replace("/", "_")
    )


def _plot_case_reg_vs_alpha(res: dict, out_path: Path) -> None:
    xs = [r["alpha"] for r in res["counterfactual"]]
    ys = [r["mean_final_regret"] for r in res["counterfactual"]]
    fig, ax = plt.subplots(figsize=(6.0, 4.4))
    ax.plot(xs, ys, marker="o", linewidth=2.0, color="tab:blue")
    ax.axhline(res["actual_lmbd0_regret"], linestyle="--", color="tab:gray", alpha=0.7, label="actual lmbd=0")
    if res["actual_lmbd0.1_regret"] is not None:
        ax.axhline(res["actual_lmbd0.1_regret"], linestyle=":", color="tab:red", alpha=0.9, label="actual lmbd=0.1")
    ax.set_xlabel("alpha")
    ax.set_ylabel("cumulative regret")
    ax.set_title(res["label"])
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_instance_compare(label: str, left: dict, right: dict, alpha_left: float, alpha_right: float, out_path: Path) -> None:
    fig = plt.figure(figsize=(11.5, 8.6))
    gs = fig.add_gridspec(4, 2, height_ratios=[2.2, 0.8, 1.4, 1.0], hspace=0.12, wspace=0.14)
    horizon = left["theta_true"].shape[0]
    t = np.arange(1, horizon + 1)
    y_lo = float(min(left["y"].min(), right["y"].min(), left["theta_true"].min(), right["theta_true"].min()))
    y_hi = float(max(left["y"].max(), right["y"].max(), left["theta_true"].max(), right["theta_true"].max()))

    for col, (payload, alpha_val) in enumerate([(left, alpha_left), (right, alpha_right)]):
        ax1 = fig.add_subplot(gs[0, col])
        ax2 = fig.add_subplot(gs[1, col], sharex=ax1)
        ax3 = fig.add_subplot(gs[2, col], sharex=ax1)
        ax4 = fig.add_subplot(gs[3, col], sharex=ax1)

        ax1.scatter(t, payload["y"], s=5, color="black", alpha=0.55, label="Y_t")
        ax1.fill_between(t, payload["mu"] - 2 * payload["sigma"], payload["mu"] + 2 * payload["sigma"], color="tab:green", alpha=0.18, label="mu ± 2σ")
        ax1.fill_between(t, payload["mu"] - 2 * payload["sigma_used"], payload["mu"] + 2 * payload["sigma_used"], color="gold", alpha=0.22, label="mu ± 2ασ")
        ax1.plot(t, payload["mu"], color="tab:green", linewidth=1.5, alpha=0.95, label="mu_t")
        ax1.plot(t, payload["draw"], color="goldenrod", linewidth=1.1, linestyle="--", alpha=0.95, label="sampled draw")
        ax1.plot(t, payload["theta_true"], color="tab:blue", linewidth=1.6, linestyle="--", alpha=0.95, label="θ*_t")
        ax1.axhline(payload["c"], color="gray", linestyle="--", linewidth=1.0)
        ax1.set_ylim(y_lo, y_hi)
        ax1.set_ylabel("latent")
        ax1.set_title(f"alpha = {alpha_val:g}")
        if col == 1:
            ax1.legend(loc="upper right", fontsize=8, frameon=False)

        ax2.step(t, payload["a_star"], where="mid", color="tab:blue", linewidth=1.2, label="A*_t")
        ax2.step(t, payload["a_pi"], where="mid", color="goldenrod", linewidth=1.2, label="A^pi_t")
        ax2.set_ylim(-0.1, 1.1)
        ax2.set_ylabel("action")
        if col == 0:
            ax2.legend(loc="upper left", fontsize=8, frameon=False)

        ax3.plot(t, np.cumsum(payload["reg"]), color="tab:blue", linewidth=1.8)
        ax3.set_ylabel("cum regret")

        ax4.plot(t, payload["sigma"], color="tab:green", linewidth=1.4, label="σ_t")
        ax4.plot(t, payload["sigma_used"], color="goldenrod", linewidth=1.4, label="ασ_t")
        ax4.set_ylabel("unc")
        ax4.set_xlabel("t")
        ax4.set_ylim(bottom=0.0)
        if col == 0:
            ax4.legend(loc="upper left", fontsize=8, frameon=False)

        for ax in (ax1, ax2, ax3, ax4):
            ax.grid(True, alpha=0.18)
            ax.tick_params(labelbottom=(ax is ax4))

    fig.suptitle(label, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    alphas = [1.0, 0.75, 0.5, 0.25, 0.1, 0.0]
    cases = [
        (
            "GP (τ=1, ν²=10, σ²ʏ=0.1)",
            ROOT / "generative_ts" / "artifacts" / "saves" / "GP" / "260306_040515_GP_lmbd0_data_gp_T300_τ1_ν²10_σ²ʏ0.1",
            ROOT / "generative_ts" / "artifacts" / "saves" / "GP" / "260306_040656_GP_lmbd0.1_data_gp_T300_τ1_ν²10_σ²ʏ0.1",
        ),
        (
            "GP (τ=1, ν²=10, σ²ʏ=1)",
            ROOT / "generative_ts" / "artifacts" / "saves" / "GP" / "260206_033005_GP_lmbd0_data_gp_T300_τ1_ν²10_σ²ʏ1",
            ROOT / "generative_ts" / "artifacts" / "saves" / "GP" / "260206_033145_GP_lmbd0.1_data_gp_T300_τ1_ν²10_σ²ʏ1",
        ),
        (
            "GP_ADD (τ₁=1, τ₂=5, ν²=10, σ²ʏ=0.1)",
            ROOT / "generative_ts" / "artifacts" / "saves" / "GP_ADD" / "260312_191446_GP_ADD_lmbd0_data_gp_add_T300_τ₁1_τ₂5_ν²10_σ²ʏ0.1",
            ROOT / "generative_ts" / "artifacts" / "saves" / "GP_ADD" / "260312_191532_GP_ADD_lmbd0.1_data_gp_add_T300_τ₁1_τ₂5_ν²10_σ²ʏ0.1",
        ),
        (
            "GP_ADD (τ₁=1, τ₂=5, ν²=10, σ²ʏ=1)",
            ROOT / "generative_ts" / "artifacts" / "saves" / "GP_ADD" / "260312_191621_GP_ADD_lmbd0_data_gp_add_T300_τ₁1_τ₂5_ν²10_σ²ʏ1",
            ROOT / "generative_ts" / "artifacts" / "saves" / "GP_ADD" / "260312_191706_GP_ADD_lmbd0.1_data_gp_add_T300_τ₁1_τ₂5_ν²10_σ²ʏ1",
        ),
    ]

    results = []
    for i, (label, run0, run01) in enumerate(cases):
        results.append(_run_case(label, run0, run01, alphas=alphas, max_instances=None, seed=20260313 + 100 * i))

    json_path = OUT_DIR / "sigma_scale_summary.json"
    png_path = OUT_DIR / "sigma_scale_summary.png"
    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    _plot(results, png_path)

    for i, res in enumerate(results):
        case_name = _safe_name(res["label"])
        _plot_case_reg_vs_alpha(res, OUT_DIR / f"{case_name}_reg_vs_alpha.png")
        best = min(res["counterfactual"], key=lambda r: r["mean_final_regret"])
        model, y_all, theta_all = _load_case(Path(res["run_l0"]))
        idx0 = 0
        left = _counterfactual_ts_sigma_scaled_one(model, y_all[idx0], theta_all[idx0], alpha=1.0, c=0.0, seed=20260313 + 1000 * i + 1)
        right = _counterfactual_ts_sigma_scaled_one(model, y_all[idx0], theta_all[idx0], alpha=float(best["alpha"]), c=0.0, seed=20260313 + 1000 * i + 2)
        _plot_instance_compare(
            res["label"],
            left,
            right,
            alpha_left=1.0,
            alpha_right=float(best["alpha"]),
            out_path=OUT_DIR / f"{case_name}_idx0_compare.png",
        )

    print(json_path)
    print(png_path)
    for res in results:
        rows = res["counterfactual"]
        best = min(rows, key=lambda r: r["mean_final_regret"])
        print(
            f"{res['label']}: actual l0={res['actual_lmbd0_regret']:.4f}, "
            f"actual l0.1={res['actual_lmbd0.1_regret']:.4f}, "
            f"best alpha={best['alpha']:.2f} => {best['mean_final_regret']:.4f}, "
            f"useless={best['mean_useless_crossings']:.2f}, choose_rate={best['choose_stochastic_rate']:.4f}"
        )


if __name__ == "__main__":
    main()
