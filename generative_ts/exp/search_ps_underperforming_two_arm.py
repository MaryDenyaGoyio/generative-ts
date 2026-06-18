from __future__ import annotations

import argparse
import csv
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


def _rbf_kernel(t: torch.Tensor, tau: float, amp: float) -> torch.Tensor:
    diff = t[:, None] - t[None, :]
    return float(amp) ** 2 * torch.exp(-0.5 * diff.square() / (float(tau) ** 2))


def _additive_rbf_kernel(
    *,
    horizon: int,
    tau_long: float,
    amp_long: float,
    tau_fast: float,
    amp_fast: float,
    device: torch.device,
) -> torch.Tensor:
    t = torch.arange(horizon, dtype=torch.float32, device=device)
    return _rbf_kernel(t, tau_long, amp_long) + _rbf_kernel(t, tau_fast, amp_fast)


def _single_rbf_kernel(*, horizon: int, tau: float, amp: float, device: torch.device) -> torch.Tensor:
    t = torch.arange(horizon, dtype=torch.float32, device=device)
    return _rbf_kernel(t, tau, amp)


def _sample_two_arm_data(
    *,
    n_instances: int,
    horizon: int,
    sigma2_y: float,
    tau_long: float,
    amp_long: float,
    tau_fast: float,
    amp_fast: float,
    arm_offsets: tuple[float, float],
    safe_arm_zero: bool,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    kernel = _additive_rbf_kernel(
        horizon=horizon,
        tau_long=tau_long,
        amp_long=amp_long,
        tau_fast=tau_fast,
        amp_fast=amp_fast,
        device=device,
    )
    eye = torch.eye(horizon, dtype=torch.float32, device=device)
    jitter = 1e-6
    for _ in range(8):
        chol, info = torch.linalg.cholesky_ex(kernel + jitter * eye)
        if not bool(torch.any(info)):
            break
        jitter *= 10.0
    else:
        raise RuntimeError(f"data kernel Cholesky failed after jitter={jitter:g}")
    eps = torch.randn((n_instances, 2, horizon), dtype=torch.float32, device=device, generator=generator)
    theta = torch.einsum("bkt,st->bks", eps, chol)
    offset = torch.as_tensor(arm_offsets, dtype=torch.float32, device=device).view(1, 2, 1)
    theta = theta + offset
    reward = theta + math.sqrt(float(sigma2_y)) * torch.randn(theta.shape, dtype=torch.float32, device=device, generator=generator)
    if safe_arm_zero:
        theta[:, 0, :] = 0.0
        reward[:, 0, :] = 0.0
    return theta, reward, kernel


def _ps_draw_var_flat(
    sigma_flat: torch.Tensor,
    *,
    t: int,
    sigma2_y: float,
) -> torch.Tensor:
    horizon = int(sigma_flat.shape[-1])
    if t + 1 >= horizon:
        return torch.zeros((sigma_flat.shape[0],), dtype=sigma_flat.dtype, device=sigma_flat.device)
    k_future = sigma_flat[:, t + 1 :, t]
    future_cov = sigma_flat[:, t + 1 :, t + 1 :].clone()
    diag = future_cov.diagonal(dim1=-2, dim2=-1)
    jitter = 1e-6
    diag.add_(float(sigma2_y) + jitter)
    try:
        chol = torch.linalg.cholesky(future_cov)
        info = None
    except RuntimeError:
        info = torch.ones((sigma_flat.shape[0],), dtype=torch.int32, device=sigma_flat.device)
        chol = None
    if info is not None:
        for _ in range(6):
            if chol is not None and not bool(torch.any(info)):
                break
            next_jitter = jitter * 10.0
            diag.add_(next_jitter - jitter)
            jitter = next_jitter
            chol, info = torch.linalg.cholesky_ex(future_cov)
        if bool(torch.any(info)):
            raise RuntimeError(f"PS Cholesky failed at t={t}, jitter={jitter:g}")
    tri = torch.linalg.solve_triangular(chol, k_future.unsqueeze(-1), upper=False).squeeze(-1)
    return torch.sum(tri * tri, dim=1)


def _run_policy_two_arm(
    *,
    policy: str,
    theta_base: torch.Tensor,
    reward_base: torch.Tensor,
    model_kernel: torch.Tensor,
    sigma2_y_model: float,
    n_reps: int,
    path_batch_size: int,
    seed: int,
    store_raw: bool,
    safe_arm_zero: bool,
    model_arm_offsets: tuple[float, float],
) -> dict:
    if policy not in {"TS", "PS"}:
        raise ValueError(f"unknown policy={policy}")
    device = theta_base.device
    n_instances, n_arms, horizon = theta_base.shape
    if n_arms != 2:
        raise ValueError("this runner is for K=2 only")
    n_paths = int(n_instances) * int(n_reps)
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))

    theta_all = theta_base.repeat_interleave(int(n_reps), dim=0)
    reward_all = reward_base.repeat_interleave(int(n_reps), dim=0)
    final_regrets = torch.empty((n_paths,), dtype=torch.float32, device=device)
    if store_raw:
        regret_raw = torch.empty((n_paths, horizon), dtype=torch.float32, device=device)
        action_raw = torch.empty((n_paths, horizon), dtype=torch.long, device=device)

    with torch.inference_mode():
        for start in range(0, n_paths, int(path_batch_size)):
            end = min(n_paths, start + int(path_batch_size))
            batch = end - start
            theta = theta_all[start:end]
            reward = reward_all[start:end]
            mu = torch.zeros((batch, 2, horizon), dtype=torch.float32, device=device)
            mu = mu + torch.as_tensor(model_arm_offsets, dtype=torch.float32, device=device).view(1, 2, 1)
            sigma = model_kernel.expand(batch, 2, horizon, horizon).clone()
            if safe_arm_zero:
                mu[:, 0, :] = 0.0
                sigma[:, 0, :, :] = 0.0
            cum_reg = torch.zeros((batch,), dtype=torch.float32, device=device)

            for t in range(horizon):
                mu_t = mu[:, :, t]
                var_t = torch.clamp(sigma[:, :, t, t], min=1e-12)
                if policy == "TS":
                    draw_var = var_t
                else:
                    flat_sigma = sigma.reshape(batch * 2, horizon, horizon)
                    draw_var = _ps_draw_var_flat(flat_sigma, t=t, sigma2_y=sigma2_y_model).reshape(batch, 2)
                    draw_var = torch.minimum(torch.clamp(draw_var, min=0.0), var_t)
                score = mu_t + torch.sqrt(torch.clamp(draw_var, min=0.0)) * torch.randn(
                    (batch, 2),
                    dtype=torch.float32,
                    device=device,
                    generator=generator,
                )
                chosen = torch.argmax(score, dim=1)
                best_value, _ = torch.max(theta[:, :, t], dim=1)
                chosen_value = theta[torch.arange(batch, device=device), chosen, t]
                reg_t = best_value - chosen_value
                cum_reg += reg_t
                if store_raw:
                    regret_raw[start:end, t] = reg_t
                    action_raw[start:end, t] = chosen

                if t + 1 >= horizon:
                    continue
                for arm in range(2):
                    mask = chosen == arm
                    if not bool(mask.any()):
                        continue
                    idx = torch.nonzero(mask, as_tuple=False).squeeze(1)
                    obs_var = torch.clamp(sigma[idx, arm, t, t] + float(sigma2_y_model), min=1e-12)
                    resid = reward[idx, arm, t] - mu[idx, arm, t]
                    k_vec = sigma[idx, arm, t + 1 :, t]
                    gain = k_vec / obs_var[:, None]
                    mu[idx, arm, t + 1 :] = mu[idx, arm, t + 1 :] + gain * resid[:, None]
                    sigma[idx, arm, t + 1 :, t + 1 :] = (
                        sigma[idx, arm, t + 1 :, t + 1 :]
                        - (k_vec[:, :, None] * k_vec[:, None, :]) / obs_var[:, None, None]
                    )
                    sigma[idx, arm, t + 1 :, t + 1 :] = 0.5 * (
                        sigma[idx, arm, t + 1 :, t + 1 :]
                        + sigma[idx, arm, t + 1 :, t + 1 :].transpose(-1, -2)
                    )
            final_regrets[start:end] = cum_reg

    final_np = final_regrets.detach().cpu().numpy().reshape(n_instances, n_reps)
    out = {
        "final_cumulative_regret_raw": final_np,
        "final_cumulative_regret_mean": float(final_np.mean()),
        "final_cumulative_regret_std": float(final_np.reshape(-1).std(ddof=0)),
    }
    if store_raw:
        out["regret_raw"] = regret_raw.detach().cpu().numpy().reshape(n_instances, n_reps, horizon)
        out["action_raw"] = action_raw.detach().cpu().numpy().reshape(n_instances, n_reps, horizon)
    return out


def _scan(
    *,
    theta: torch.Tensor,
    reward: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
) -> list[dict]:
    rows = []
    model_specs = []
    for tau in args.model_tau:
        for amp in args.model_amp:
            for sigma2_y in args.model_sigma2_y:
                model_specs.append({"kernel": "rbf", "tau": float(tau), "amp": float(amp), "sigma2_y": float(sigma2_y)})
    for tau_l in args.model_add_tau_long:
        for tau_f in args.model_add_tau_fast:
            for amp_l in args.model_add_amp_long:
                for amp_f in args.model_add_amp_fast:
                    for sigma2_y in args.model_sigma2_y:
                        model_specs.append(
                            {
                                "kernel": "add_rbf",
                                "tau_long": float(tau_l),
                                "amp_long": float(amp_l),
                                "tau_fast": float(tau_f),
                                "amp_fast": float(amp_f),
                                "sigma2_y": float(sigma2_y),
                            }
                        )

    for i, spec in enumerate(model_specs, start=1):
        if spec["kernel"] == "rbf":
            model_kernel = _single_rbf_kernel(
                horizon=args.horizon,
                tau=spec["tau"],
                amp=spec["amp"],
                device=device,
            )
        else:
            model_kernel = _additive_rbf_kernel(
                horizon=args.horizon,
                tau_long=spec["tau_long"],
                amp_long=spec["amp_long"],
                tau_fast=spec["tau_fast"],
                amp_fast=spec["amp_fast"],
                device=device,
            )
        model_kernel = model_kernel + args.model_jitter * torch.eye(args.horizon, dtype=torch.float32, device=device)
        print(f"[{i}/{len(model_specs)}] {spec}", flush=True)
        ts = _run_policy_two_arm(
            policy="TS",
            theta_base=theta,
            reward_base=reward,
            model_kernel=model_kernel,
            sigma2_y_model=spec["sigma2_y"],
            n_reps=args.n_reps,
            path_batch_size=args.path_batch_size,
            seed=args.seed + 1000 * i,
            store_raw=False,
            safe_arm_zero=args.safe_arm_zero,
            model_arm_offsets=(float(args.model_arm_offsets[0]), float(args.model_arm_offsets[1])),
        )
        ps = _run_policy_two_arm(
            policy="PS",
            theta_base=theta,
            reward_base=reward,
            model_kernel=model_kernel,
            sigma2_y_model=spec["sigma2_y"],
            n_reps=args.n_reps,
            path_batch_size=args.path_batch_size,
            seed=args.seed + 1000 * i + 1,
            store_raw=False,
            safe_arm_zero=args.safe_arm_zero,
            model_arm_offsets=(float(args.model_arm_offsets[0]), float(args.model_arm_offsets[1])),
        )
        row = {
            **spec,
            "ts_final_regret_mean": ts["final_cumulative_regret_mean"],
            "ps_final_regret_mean": ps["final_cumulative_regret_mean"],
            "ps_minus_ts": ps["final_cumulative_regret_mean"] - ts["final_cumulative_regret_mean"],
            "ts_final_regret_std": ts["final_cumulative_regret_std"],
            "ps_final_regret_std": ps["final_cumulative_regret_std"],
        }
        rows.append(row)
        print(f"  gap PS-TS={row['ps_minus_ts']:.4f}", flush=True)
    return sorted(rows, key=lambda r: r["ps_minus_ts"], reverse=True)


def _write_rows(rows: list[dict], path: Path) -> None:
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _plot_validated(ts: dict, ps: dict, path: Path) -> None:
    ts_reg = np.asarray(ts["regret_raw"], dtype=float).reshape(-1, ts["regret_raw"].shape[-1])
    ps_reg = np.asarray(ps["regret_raw"], dtype=float).reshape(-1, ps["regret_raw"].shape[-1])
    ts_cum = np.cumsum(ts_reg, axis=1)
    ps_cum = np.cumsum(ps_reg, axis=1)
    x = np.arange(1, ts_cum.shape[1] + 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7.2, 4.4))
    for label, arr, color in [("TS", ts_cum, "#1f77b4"), ("PS", ps_cum, "#d62728")]:
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        plt.plot(x, mean, color=color, linewidth=2.0, label=label)
        plt.fill_between(x, mean - std, mean + std, color=color, alpha=0.14, linewidth=0)
    plt.xlabel("t")
    plt.ylabel("cumulative regret")
    plt.title("Two-arm GP data: TS vs PS")
    plt.grid(alpha=0.25)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def _validate_top(
    *,
    rows: list[dict],
    theta: torch.Tensor,
    reward: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
    out_dir: Path,
) -> dict:
    top = rows[0]
    if top["kernel"] == "rbf":
        model_kernel = _single_rbf_kernel(
            horizon=args.horizon,
            tau=top["tau"],
            amp=top["amp"],
            device=device,
        )
    else:
        model_kernel = _additive_rbf_kernel(
            horizon=args.horizon,
            tau_long=top["tau_long"],
            amp_long=top["amp_long"],
            tau_fast=top["tau_fast"],
            amp_fast=top["amp_fast"],
            device=device,
        )
    model_kernel = model_kernel + args.model_jitter * torch.eye(args.horizon, dtype=torch.float32, device=device)
    ts = _run_policy_two_arm(
        policy="TS",
        theta_base=theta,
        reward_base=reward,
        model_kernel=model_kernel,
        sigma2_y_model=float(top["sigma2_y"]),
        n_reps=args.validate_reps,
        path_batch_size=args.path_batch_size,
        seed=args.seed + 777001,
        store_raw=True,
        safe_arm_zero=args.safe_arm_zero,
        model_arm_offsets=(float(args.model_arm_offsets[0]), float(args.model_arm_offsets[1])),
    )
    ps = _run_policy_two_arm(
        policy="PS",
        theta_base=theta,
        reward_base=reward,
        model_kernel=model_kernel,
        sigma2_y_model=float(top["sigma2_y"]),
        n_reps=args.validate_reps,
        path_batch_size=args.path_batch_size,
        seed=args.seed + 777002,
        store_raw=True,
        safe_arm_zero=args.safe_arm_zero,
        model_arm_offsets=(float(args.model_arm_offsets[0]), float(args.model_arm_offsets[1])),
    )
    npz_path = out_dir / "top_validated_raw.npz"
    np.savez(
        npz_path,
        ts_regret_raw=ts["regret_raw"],
        ps_regret_raw=ps["regret_raw"],
        ts_action_raw=ts["action_raw"],
        ps_action_raw=ps["action_raw"],
        ts_final_cumulative_regret_raw=ts["final_cumulative_regret_raw"],
        ps_final_cumulative_regret_raw=ps["final_cumulative_regret_raw"],
    )
    plot_path = out_dir / "top_validated_ts_vs_ps_cumulative_regret.png"
    _plot_validated(ts, ps, plot_path)
    return {
        "model_spec": top,
        "n_instances": int(theta.shape[0]),
        "n_reps": int(args.validate_reps),
        "TS": {
            "final_cumulative_regret_mean": ts["final_cumulative_regret_mean"],
            "final_cumulative_regret_std": ts["final_cumulative_regret_std"],
        },
        "PS": {
            "final_cumulative_regret_mean": ps["final_cumulative_regret_mean"],
            "final_cumulative_regret_std": ps["final_cumulative_regret_std"],
        },
        "ps_minus_ts": ps["final_cumulative_regret_mean"] - ts["final_cumulative_regret_mean"],
        "npz": str(npz_path),
        "plot": str(plot_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search K=2 GP settings where predictive sampling is worse than TS.")
    parser.add_argument("--horizon", type=int, default=300)
    parser.add_argument("--n-instances", type=int, default=128)
    parser.add_argument("--n-reps", type=int, default=3)
    parser.add_argument("--validate-reps", type=int, default=20)
    parser.add_argument("--data-tau-long", type=float, default=20.0)
    parser.add_argument("--data-amp-long", type=float, default=1.0)
    parser.add_argument("--data-tau-fast", type=float, default=3.0)
    parser.add_argument("--data-amp-fast", type=float, default=0.3)
    parser.add_argument("--data-sigma2-y", type=float, default=0.1)
    parser.add_argument("--data-arm-offsets", type=float, nargs=2, default=[0.0, 0.0])
    parser.add_argument("--safe-arm-zero", action="store_true")
    parser.add_argument("--model-arm-offsets", type=float, nargs=2, default=[0.0, 0.0])
    parser.add_argument("--model-tau", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0])
    parser.add_argument("--model-amp", type=float, nargs="+", default=[0.3, 1.0, 2.0])
    parser.add_argument("--model-sigma2-y", type=float, nargs="+", default=[0.03, 0.1, 0.3, 1.0])
    parser.add_argument("--model-add-tau-long", type=float, nargs="+", default=[20.0])
    parser.add_argument("--model-add-tau-fast", type=float, nargs="+", default=[0.5, 1.0, 3.0])
    parser.add_argument("--model-add-amp-long", type=float, nargs="+", default=[1.0])
    parser.add_argument("--model-add-amp-fast", type=float, nargs="+", default=[0.1, 0.3, 1.0])
    parser.add_argument("--model-jitter", type=float, default=1e-6)
    parser.add_argument("--path-batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20260516)
    parser.add_argument("--out-dir", default="plots/ts/predictive_sampling_two_arm_mismatch")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA is unavailable in this Python context; stopping instead of CPU fallback.")
    device = torch.device(args.device)
    _ = torch.randn(1, device=device)
    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    theta, reward, data_kernel = _sample_two_arm_data(
        n_instances=args.n_instances,
        horizon=args.horizon,
        sigma2_y=args.data_sigma2_y,
        tau_long=args.data_tau_long,
        amp_long=args.data_amp_long,
        tau_fast=args.data_tau_fast,
        amp_fast=args.data_amp_fast,
        arm_offsets=(float(args.data_arm_offsets[0]), float(args.data_arm_offsets[1])),
        safe_arm_zero=bool(args.safe_arm_zero),
        device=device,
        seed=args.seed,
    )
    rows = _scan(theta=theta, reward=reward, args=args, device=device)
    _write_rows(rows, out_dir / "two_arm_ps_minus_ts_scan.csv")

    validation = _validate_top(rows=rows, theta=theta, reward=reward, args=args, device=device, out_dir=out_dir)
    summary = {
        "data_model": {
            "theta": "independent arms, N(0, K_L + K_F)",
            "tau_long": args.data_tau_long,
            "amp_long": args.data_amp_long,
            "tau_fast": args.data_tau_fast,
            "amp_fast": args.data_amp_fast,
            "sigma2_y": args.data_sigma2_y,
            "arm_offsets": [float(args.data_arm_offsets[0]), float(args.data_arm_offsets[1])],
            "safe_arm_zero": bool(args.safe_arm_zero),
        },
        "model_prior_mean": [float(args.model_arm_offsets[0]), float(args.model_arm_offsets[1])],
        "scan": {
            "n_instances": args.n_instances,
            "n_reps": args.n_reps,
            "top_ps_worse": rows[:20],
            "csv": str(out_dir / "two_arm_ps_minus_ts_scan.csv"),
        },
        "validation": validation,
    }
    summary_path = out_dir / "two_arm_ps_minus_ts_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
