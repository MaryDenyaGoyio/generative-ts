from __future__ import annotations
from generative_ts.paths import PLOTS_ROOT as ARTIFACT_PLOTS_ROOT

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from generative_ts.paths import PROJECT_ROOT

from generative_ts.D_experiment.synthetic.ps_vs_ts.search_ps_underperforming_two_arm import _additive_rbf_kernel, _ps_draw_var_flat


def _normal_nll_and_mean(y: torch.Tensor, cov: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    chol = torch.linalg.cholesky(cov)
    one = torch.ones_like(y)
    alpha_y = torch.cholesky_solve(y[:, None], chol).squeeze(1)
    alpha_1 = torch.cholesky_solve(one[:, None], chol).squeeze(1)
    mean_hat = torch.sum(alpha_y) / torch.sum(alpha_1)
    resid = y - mean_hat
    alpha_r = torch.cholesky_solve(resid[:, None], chol).squeeze(1)
    quad = torch.dot(resid, alpha_r)
    logdet = 2.0 * torch.sum(torch.log(torch.diagonal(chol)))
    n = y.numel()
    nll = 0.5 * (quad + logdet + n * math.log(2.0 * math.pi))
    return nll, mean_hat


def _fit_grid(
    *,
    y_train: torch.Tensor,
    train_t: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
) -> dict:
    best: dict | None = None
    for tau_l in args.fit_tau_long:
        for amp_l in args.fit_amp_long:
            for tau_f in args.fit_tau_fast:
                for amp_f in args.fit_amp_fast:
                    for sigma2_y in args.fit_sigma2_y:
                        kernel = _additive_rbf_kernel(
                            horizon=train_t.numel(),
                            tau_long=float(tau_l),
                            amp_long=float(amp_l),
                            tau_fast=float(tau_f),
                            amp_fast=float(amp_f),
                            device=device,
                        )
                        cov = kernel + (float(sigma2_y) + 1e-6) * torch.eye(train_t.numel(), dtype=torch.float32, device=device)
                        nll, mean_hat = _normal_nll_and_mean(y_train, cov)
                        row = {
                            "tau_long": float(tau_l),
                            "amp_long": float(amp_l),
                            "tau_fast": float(tau_f),
                            "amp_fast": float(amp_f),
                            "sigma2_y": float(sigma2_y),
                            "mean": float(mean_hat.item()),
                            "nll": float(nll.item()),
                            "kernel_train": kernel,
                        }
                        if best is None or row["nll"] < best["nll"]:
                            best = row
    assert best is not None
    return best


def _posterior_eval(
    *,
    y_train: torch.Tensor,
    train_t_abs: torch.Tensor,
    eval_t_abs: torch.Tensor,
    spec: dict,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    all_t = torch.cat([train_t_abs, eval_t_abs])
    diff = all_t[:, None] - all_t[None, :]
    k_long = float(spec["amp_long"]) ** 2 * torch.exp(-0.5 * diff.square() / (float(spec["tau_long"]) ** 2))
    k_fast = float(spec["amp_fast"]) ** 2 * torch.exp(-0.5 * diff.square() / (float(spec["tau_fast"]) ** 2))
    kernel = k_long + k_fast
    n_train = train_t_abs.numel()
    k_tt = kernel[:n_train, :n_train]
    k_et = kernel[n_train:, :n_train]
    k_ee = kernel[n_train:, n_train:]
    cov_train = k_tt + (float(spec["sigma2_y"]) + 1e-6) * torch.eye(n_train, dtype=torch.float32, device=device)
    chol = torch.linalg.cholesky(cov_train)
    resid = y_train - float(spec["mean"])
    alpha = torch.cholesky_solve(resid[:, None], chol)
    mu_eval = float(spec["mean"]) + (k_et @ alpha).squeeze(1)
    beta = torch.cholesky_solve(k_et.T, chol)
    sigma_eval = k_ee - k_et @ beta
    sigma_eval = 0.5 * (sigma_eval + sigma_eval.T) + 1e-6 * torch.eye(eval_t_abs.numel(), dtype=torch.float32, device=device)
    return mu_eval, sigma_eval


def _sample_full_path(
    *,
    total_horizon: int,
    true_tau_long: float,
    true_amp_long: float,
    true_tau_fast: float,
    true_amp_fast: float,
    true_mean: float,
    sigma2_y: float,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    kernel = _additive_rbf_kernel(
        horizon=total_horizon,
        tau_long=true_tau_long,
        amp_long=true_amp_long,
        tau_fast=true_tau_fast,
        amp_fast=true_amp_fast,
        device=device,
    )
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    eye = torch.eye(total_horizon, dtype=torch.float32, device=device)
    jitter = 1e-6
    for _ in range(8):
        chol, info = torch.linalg.cholesky_ex(kernel + jitter * eye)
        if not bool(torch.any(info)):
            break
        jitter *= 10.0
    else:
        raise RuntimeError(f"true kernel Cholesky failed after jitter={jitter:g}")
    theta = true_mean + torch.randn((total_horizon,), dtype=torch.float32, device=device, generator=generator) @ chol.T
    reward = theta + math.sqrt(float(sigma2_y)) * torch.randn(theta.shape, dtype=torch.float32, device=device, generator=generator)
    return theta, reward


def _run_safe_risky_with_initial_posterior(
    *,
    policy: str,
    theta_eval: torch.Tensor,
    reward_eval: torch.Tensor,
    init_mu: torch.Tensor,
    init_sigma: torch.Tensor,
    sigma2_y_model: float,
    n_reps: int,
    path_batch_size: int,
    seed: int,
    store_raw: bool,
) -> dict:
    if policy not in {"TS", "PS"}:
        raise ValueError(policy)
    device = theta_eval.device
    horizon = theta_eval.numel()
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    final_regrets = torch.empty((n_reps,), dtype=torch.float32, device=device)
    if store_raw:
        regret_raw = torch.empty((n_reps, horizon), dtype=torch.float32, device=device)
        action_raw = torch.empty((n_reps, horizon), dtype=torch.int8, device=device)
    with torch.inference_mode():
        for start in range(0, n_reps, path_batch_size):
            end = min(n_reps, start + path_batch_size)
            batch = end - start
            mu = init_mu.expand(batch, horizon).clone()
            sigma = init_sigma.expand(batch, horizon, horizon).clone()
            cum_reg = torch.zeros((batch,), dtype=torch.float32, device=device)
            for t in range(horizon):
                mu_t = mu[:, t]
                var_t = torch.clamp(sigma[:, t, t], min=1e-12)
                if policy == "TS":
                    draw_var = var_t
                else:
                    draw_var = torch.minimum(torch.clamp(_ps_draw_var_flat(sigma, t=t, sigma2_y=sigma2_y_model), min=0.0), var_t)
                draw = mu_t + torch.sqrt(torch.clamp(draw_var, min=0.0)) * torch.randn(
                    (batch,), dtype=torch.float32, device=device, generator=generator
                )
                choose_risky = draw > 0.0
                reg_t = torch.where(theta_eval[t] > 0.0, torch.where(choose_risky, 0.0, theta_eval[t]), torch.where(choose_risky, -theta_eval[t], 0.0))
                cum_reg += reg_t
                if store_raw:
                    regret_raw[start:end, t] = reg_t
                    action_raw[start:end, t] = choose_risky.to(torch.int8)
                if t + 1 >= horizon or not bool(choose_risky.any()):
                    continue
                idx = torch.nonzero(choose_risky, as_tuple=False).squeeze(1)
                obs_var = torch.clamp(sigma[idx, t, t] + float(sigma2_y_model), min=1e-12)
                resid = reward_eval[t] - mu[idx, t]
                k_vec = sigma[idx, t + 1 :, t]
                gain = k_vec / obs_var[:, None]
                mu[idx, t + 1 :] = mu[idx, t + 1 :] + gain * resid[:, None]
                sigma[idx, t + 1 :, t + 1 :] = (
                    sigma[idx, t + 1 :, t + 1 :]
                    - (k_vec[:, :, None] * k_vec[:, None, :]) / obs_var[:, None, None]
                )
                sigma[idx, t + 1 :, t + 1 :] = 0.5 * (
                    sigma[idx, t + 1 :, t + 1 :] + sigma[idx, t + 1 :, t + 1 :].transpose(-1, -2)
                )
            final_regrets[start:end] = cum_reg
    final_np = final_regrets.cpu().numpy()
    out = {
        "final_cumulative_regret_raw": final_np,
        "final_cumulative_regret_mean": float(final_np.mean()),
        "final_cumulative_regret_std": float(final_np.std(ddof=0)),
    }
    if store_raw:
        out["regret_raw"] = regret_raw.cpu().numpy()
        out["action_raw"] = action_raw.cpu().numpy()
    return out


def _plot(ts: dict, ps: dict, path: Path) -> None:
    x = np.arange(1, ts["regret_raw"].shape[-1] + 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7.2, 4.4))
    for label, reg, color in [("TS", ts["regret_raw"], "#1f77b4"), ("PS", ps["regret_raw"], "#d62728")]:
        cum = np.cumsum(np.asarray(reg, dtype=float), axis=1)
        mean = cum.mean(axis=0)
        std = cum.std(axis=0)
        plt.plot(x, mean, label=label, color=color, linewidth=2.0)
        plt.fill_between(x, mean - std, mean + std, color=color, alpha=0.13, linewidth=0)
    plt.xlabel("t")
    plt.ylabel("cumulative regret")
    plt.title("Fitted GP model: TS vs PS")
    plt.grid(alpha=0.25)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def _write_rows(rows: list[dict], path: Path) -> None:
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search fitted GP cases where PS is worse than TS.")
    parser.add_argument("--train-horizon", type=int, default=40)
    parser.add_argument("--eval-horizon", type=int, default=300)
    parser.add_argument("--n-seeds", type=int, default=64)
    parser.add_argument("--n-reps", type=int, default=512)
    parser.add_argument("--validate-reps", type=int, default=20000)
    parser.add_argument("--true-tau-long", type=float, default=50.0)
    parser.add_argument("--true-amp-long", type=float, default=0.8)
    parser.add_argument("--true-tau-fast", type=float, default=3.0)
    parser.add_argument("--true-amp-fast", type=float, default=0.3)
    parser.add_argument("--true-mean", type=float, default=0.0)
    parser.add_argument("--true-sigma2-y", type=float, default=0.1)
    parser.add_argument("--fit-tau-long", type=float, nargs="+", default=[20.0, 50.0, 100.0])
    parser.add_argument("--fit-amp-long", type=float, nargs="+", default=[0.3, 0.8, 1.2])
    parser.add_argument("--fit-tau-fast", type=float, nargs="+", default=[0.5, 1.0, 3.0])
    parser.add_argument("--fit-amp-fast", type=float, nargs="+", default=[0.0, 0.3, 0.8])
    parser.add_argument("--fit-sigma2-y", type=float, nargs="+", default=[0.03, 0.1, 0.3])
    parser.add_argument("--path-batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20260516)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out-dir", default=str(ARTIFACT_PLOTS_ROOT / 'ts/gp_fitted_ps_vs_ts'))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA is unavailable in this Python context; stopping instead of CPU fallback.")
    device = torch.device(args.device)
    _ = torch.randn(1, device=device)
    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    total_horizon = args.train_horizon + args.eval_horizon
    train_t = torch.arange(args.train_horizon, dtype=torch.float32, device=device)
    eval_t = torch.arange(args.train_horizon, total_horizon, dtype=torch.float32, device=device)
    rows: list[dict] = []
    for i in range(args.n_seeds):
        seed = args.seed + i
        theta, reward = _sample_full_path(
            total_horizon=total_horizon,
            true_tau_long=args.true_tau_long,
            true_amp_long=args.true_amp_long,
            true_tau_fast=args.true_tau_fast,
            true_amp_fast=args.true_amp_fast,
            true_mean=args.true_mean,
            sigma2_y=args.true_sigma2_y,
            seed=seed,
            device=device,
        )
        y_train = reward[: args.train_horizon]
        spec = _fit_grid(y_train=y_train, train_t=train_t, args=args, device=device)
        init_mu, init_sigma = _posterior_eval(
            y_train=y_train,
            train_t_abs=train_t,
            eval_t_abs=eval_t,
            spec=spec,
            device=device,
        )
        ts = _run_safe_risky_with_initial_posterior(
            policy="TS",
            theta_eval=theta[args.train_horizon :],
            reward_eval=reward[args.train_horizon :],
            init_mu=init_mu,
            init_sigma=init_sigma,
            sigma2_y_model=float(spec["sigma2_y"]),
            n_reps=args.n_reps,
            path_batch_size=args.path_batch_size,
            seed=seed + 100001,
            store_raw=False,
        )
        ps = _run_safe_risky_with_initial_posterior(
            policy="PS",
            theta_eval=theta[args.train_horizon :],
            reward_eval=reward[args.train_horizon :],
            init_mu=init_mu,
            init_sigma=init_sigma,
            sigma2_y_model=float(spec["sigma2_y"]),
            n_reps=args.n_reps,
            path_batch_size=args.path_batch_size,
            seed=seed + 100002,
            store_raw=False,
        )
        gap = ps["final_cumulative_regret_mean"] - ts["final_cumulative_regret_mean"]
        row = {
            "seed": int(seed),
            "train_mean_observed": float(y_train.mean().item()),
            "eval_theta_mean": float(theta[args.train_horizon :].mean().item()),
            "eval_positive_fraction": float((theta[args.train_horizon :] > 0.0).to(torch.float32).mean().item()),
            "fit_mean": float(spec["mean"]),
            "fit_tau_long": float(spec["tau_long"]),
            "fit_amp_long": float(spec["amp_long"]),
            "fit_tau_fast": float(spec["tau_fast"]),
            "fit_amp_fast": float(spec["amp_fast"]),
            "fit_sigma2_y": float(spec["sigma2_y"]),
            "fit_nll": float(spec["nll"]),
            "ts_final_regret_mean": ts["final_cumulative_regret_mean"],
            "ps_final_regret_mean": ps["final_cumulative_regret_mean"],
            "ps_minus_ts": float(gap),
        }
        rows.append(row)
        print(f"[{i + 1}/{args.n_seeds}] seed={seed} gap PS-TS={gap:.4f} fit_mean={spec['mean']:.3f}", flush=True)

    rows = sorted(rows, key=lambda r: r["ps_minus_ts"], reverse=True)
    csv_path = out_dir / "fitted_gp_ps_minus_ts_scan.csv"
    _write_rows(rows, csv_path)
    top = rows[0]

    seed = int(top["seed"])
    theta, reward = _sample_full_path(
        total_horizon=total_horizon,
        true_tau_long=args.true_tau_long,
        true_amp_long=args.true_amp_long,
        true_tau_fast=args.true_tau_fast,
        true_amp_fast=args.true_amp_fast,
        true_mean=args.true_mean,
        sigma2_y=args.true_sigma2_y,
        seed=seed,
        device=device,
    )
    y_train = reward[: args.train_horizon]
    spec = _fit_grid(y_train=y_train, train_t=train_t, args=args, device=device)
    init_mu, init_sigma = _posterior_eval(y_train=y_train, train_t_abs=train_t, eval_t_abs=eval_t, spec=spec, device=device)
    ts = _run_safe_risky_with_initial_posterior(
        policy="TS",
        theta_eval=theta[args.train_horizon :],
        reward_eval=reward[args.train_horizon :],
        init_mu=init_mu,
        init_sigma=init_sigma,
        sigma2_y_model=float(spec["sigma2_y"]),
        n_reps=args.validate_reps,
        path_batch_size=args.path_batch_size,
        seed=seed + 200001,
        store_raw=True,
    )
    ps = _run_safe_risky_with_initial_posterior(
        policy="PS",
        theta_eval=theta[args.train_horizon :],
        reward_eval=reward[args.train_horizon :],
        init_mu=init_mu,
        init_sigma=init_sigma,
        sigma2_y_model=float(spec["sigma2_y"]),
        n_reps=args.validate_reps,
        path_batch_size=args.path_batch_size,
        seed=seed + 200002,
        store_raw=True,
    )
    npz_path = out_dir / "top_validated_raw.npz"
    np.savez(
        npz_path,
        theta_eval=theta[args.train_horizon :].cpu().numpy(),
        reward_eval=reward[args.train_horizon :].cpu().numpy(),
        y_train=y_train.cpu().numpy(),
        init_mu=init_mu.cpu().numpy(),
        init_sigma=init_sigma.cpu().numpy(),
        ts_regret_raw=ts["regret_raw"],
        ps_regret_raw=ps["regret_raw"],
        ts_action_raw=ts["action_raw"],
        ps_action_raw=ps["action_raw"],
        ts_final_cumulative_regret_raw=ts["final_cumulative_regret_raw"],
        ps_final_cumulative_regret_raw=ps["final_cumulative_regret_raw"],
    )
    plot_path = out_dir / "top_validated_ts_vs_ps_cumulative_regret.png"
    _plot(ts, ps, plot_path)
    ts_final = np.asarray(ts["final_cumulative_regret_raw"], dtype=float).reshape(-1)
    ps_final = np.asarray(ps["final_cumulative_regret_raw"], dtype=float).reshape(-1)
    gap = ps_final - ts_final
    summary = {
        "protocol": "GP model is fit on a training block by marginal likelihood grid search; fitted posterior starts TS/PS on future block",
        "true_data_model": {
            "safe_arm": "R_{t,0}=0",
            "risky_arm": "theta_{1:T} ~ GP(true_mean, K_long + K_fast), R=theta+epsilon",
            "true_mean": args.true_mean,
            "tau_long": args.true_tau_long,
            "amp_long": args.true_amp_long,
            "tau_fast": args.true_tau_fast,
            "amp_fast": args.true_amp_fast,
            "sigma2_y": args.true_sigma2_y,
            "train_horizon": args.train_horizon,
            "eval_horizon": args.eval_horizon,
        },
        "scan": {"n_seeds": args.n_seeds, "n_reps": args.n_reps, "top_ps_worse": rows[:20], "csv": str(csv_path)},
        "validation": {
            "seed": seed,
            "fit_spec": {k: float(v) for k, v in spec.items() if not k.startswith("kernel_")},
            "train_mean_observed": float(y_train.mean().item()),
            "eval_theta_mean": float(theta[args.train_horizon :].mean().item()),
            "eval_positive_fraction": float((theta[args.train_horizon :] > 0.0).to(torch.float32).mean().item()),
            "n_reps": args.validate_reps,
            "TS": {
                "final_cumulative_regret_mean": ts["final_cumulative_regret_mean"],
                "final_cumulative_regret_std": ts["final_cumulative_regret_std"],
                "risky_rate": float(np.asarray(ts["action_raw"], dtype=float).mean()),
            },
            "PS": {
                "final_cumulative_regret_mean": ps["final_cumulative_regret_mean"],
                "final_cumulative_regret_std": ps["final_cumulative_regret_std"],
                "risky_rate": float(np.asarray(ps["action_raw"], dtype=float).mean()),
            },
            "ps_minus_ts": float(gap.mean()),
            "gap_se": float(gap.std(ddof=1) / math.sqrt(gap.size)),
            "gap_95ci": [
                float(gap.mean() - 1.96 * gap.std(ddof=1) / math.sqrt(gap.size)),
                float(gap.mean() + 1.96 * gap.std(ddof=1) / math.sqrt(gap.size)),
            ],
            "fraction_ps_worse_paths": float(np.mean(gap > 0.0)),
            "npz": str(npz_path),
            "plot": str(plot_path),
        },
    }
    summary_path = out_dir / "fitted_gp_ps_minus_ts_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
