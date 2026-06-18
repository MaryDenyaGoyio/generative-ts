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


def _normal_cdf(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def _sample_latent_ar1(n_paths: int, horizon: int, rho: float, device: torch.device, seed: int) -> torch.Tensor:
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    x = torch.empty((n_paths, horizon), dtype=torch.float32, device=device)
    x[:, 0] = torch.randn((n_paths,), dtype=torch.float32, device=device, generator=generator)
    noise_scale = math.sqrt(max(1.0 - float(rho) ** 2, 0.0))
    for t in range(1, horizon):
        x[:, t] = float(rho) * x[:, t - 1] + noise_scale * torch.randn(
            (n_paths,), dtype=torch.float32, device=device, generator=generator
        )
    return x


def _resample_particles(particles: torch.Tensor, weights: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    n_paths, n_particles = particles.shape
    idx = torch.multinomial(weights, num_samples=n_particles, replacement=True, generator=generator)
    return torch.gather(particles, 1, idx)


def _run_policy(
    *,
    policy: str,
    latent: torch.Tensor,
    rho: float,
    n_particles: int,
    device: torch.device,
    seed: int,
    resample_floor: float,
) -> dict:
    if policy not in {"TS", "PS", "greedy"}:
        raise ValueError(f"unknown policy={policy}")
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    n_paths, horizon = latent.shape
    noise_scale = math.sqrt(max(1.0 - float(rho) ** 2, 1e-12))

    particles = torch.randn((n_paths, n_particles), dtype=torch.float32, device=device, generator=generator)
    regret = torch.empty((n_paths, horizon), dtype=torch.float32, device=device)
    action = torch.empty((n_paths, horizon), dtype=torch.int8, device=device)

    for t in range(horizon):
        sign_particles = torch.where(particles >= 0.0, torch.ones_like(particles), -torch.ones_like(particles))
        if policy == "TS":
            sampled_idx = torch.randint(n_particles, (n_paths,), dtype=torch.long, device=device, generator=generator)
            sampled = particles[torch.arange(n_paths, device=device), sampled_idx]
            choose_risky = sampled >= 0.0
        elif policy == "greedy":
            choose_risky = sign_particles.mean(dim=1) > 0.0
        else:
            p_next_plus = _normal_cdf(float(rho) * particles / noise_scale)
            sampled_next_plus = torch.rand((n_paths,), dtype=torch.float32, device=device, generator=generator) < p_next_plus.mean(dim=1)
            weights = torch.where(sampled_next_plus[:, None], p_next_plus, 1.0 - p_next_plus)
            weights = weights / torch.clamp(weights.sum(dim=1, keepdim=True), min=1e-12)
            ps_mean_reward = torch.sum(weights * sign_particles, dim=1)
            choose_risky = ps_mean_reward > 0.0

        true_reward = torch.where(latent[:, t] >= 0.0, torch.ones((n_paths,), device=device), -torch.ones((n_paths,), device=device))
        optimal_risky = true_reward > 0.0
        regret[:, t] = (choose_risky != optimal_risky).to(torch.float32)
        action[:, t] = choose_risky.to(torch.int8)

        if t + 1 >= horizon:
            continue

        observed_plus = latent[:, t] >= 0.0
        if bool(choose_risky.any()):
            match = (particles >= 0.0) == observed_plus[:, None]
            weights = match.to(torch.float32)
            weights = weights + float(resample_floor)
            weights = weights / torch.clamp(weights.sum(dim=1, keepdim=True), min=1e-12)
            update_idx = torch.nonzero(choose_risky, as_tuple=False).squeeze(1)
            particles[update_idx] = _resample_particles(
                particles[update_idx],
                weights[update_idx],
                generator,
            )

        particles = float(rho) * particles + noise_scale * torch.randn(
            particles.shape, dtype=torch.float32, device=device, generator=generator
        )

    reg_np = regret.detach().cpu().numpy()
    action_np = action.detach().cpu().numpy()
    final = reg_np.sum(axis=1)
    return {
        "regret_raw": reg_np,
        "action_raw": action_np,
        "final_cumulative_regret_mean": float(final.mean()),
        "final_cumulative_regret_std": float(final.std(ddof=0)),
        "risky_rate_mean": float(action_np.mean()),
    }


def _plot(results: dict[str, dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7.2, 4.4))
    colors = {"TS": "#1f77b4", "PS": "#d62728", "greedy": "#2ca02c"}
    for name, result in results.items():
        reg = np.asarray(result["regret_raw"], dtype=float)
        cum = np.cumsum(reg, axis=1)
        mean = cum.mean(axis=0)
        std = cum.std(axis=0)
        x = np.arange(1, reg.shape[1] + 1)
        plt.plot(x, mean, label=name, color=colors.get(name), linewidth=2.0)
        plt.fill_between(x, mean - std, mean + std, color=colors.get(name), alpha=0.12, linewidth=0)
    plt.xlabel("t")
    plt.ylabel("cumulative regret")
    plt.title("Thresholded GP risky arm: TS vs PS")
    plt.grid(alpha=0.25)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Particle check for TS vs PS on a thresholded AR(1) GP risky arm.")
    parser.add_argument("--horizon", type=int, default=300)
    parser.add_argument("--n-paths", type=int, default=5000)
    parser.add_argument("--n-particles", type=int, default=1024)
    parser.add_argument("--rho", type=float, default=-0.8)
    parser.add_argument("--resample-floor", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=20260516)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out-dir", default="plots/ts/threshold_gp_particle_ps_vs_ts")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA is unavailable in this Python context; stopping instead of CPU fallback.")
    device = torch.device(args.device)
    _ = torch.randn(1, device=device)
    latent = _sample_latent_ar1(
        n_paths=args.n_paths,
        horizon=args.horizon,
        rho=args.rho,
        device=device,
        seed=args.seed,
    )
    results = {
        "TS": _run_policy(
            policy="TS",
            latent=latent,
            rho=args.rho,
            n_particles=args.n_particles,
            device=device,
            seed=args.seed + 1,
            resample_floor=args.resample_floor,
        ),
        "PS": _run_policy(
            policy="PS",
            latent=latent,
            rho=args.rho,
            n_particles=args.n_particles,
            device=device,
            seed=args.seed + 2,
            resample_floor=args.resample_floor,
        ),
        "greedy": _run_policy(
            policy="greedy",
            latent=latent,
            rho=args.rho,
            n_particles=args.n_particles,
            device=device,
            seed=args.seed + 3,
            resample_floor=args.resample_floor,
        ),
    }
    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = out_dir / "threshold_gp_ts_vs_ps_cumulative_regret.png"
    _plot(results, plot_path)
    ts_final = np.asarray(results["TS"]["regret_raw"], dtype=float).sum(axis=1)
    ps_final = np.asarray(results["PS"]["regret_raw"], dtype=float).sum(axis=1)
    gap = ps_final - ts_final
    summary = {
        "setting": {
            "latent": "X_t = rho X_{t-1} + sqrt(1-rho^2) eps_t",
            "risky_reward": "sign(X_t)",
            "safe_reward": 0.0,
            "rho": args.rho,
            "horizon": args.horizon,
            "n_paths": args.n_paths,
            "n_particles": args.n_particles,
            "note": "particle approximation; PS conditions on one sampled next reward sign",
        },
        "results": {
            name: {
                "final_cumulative_regret_mean": result["final_cumulative_regret_mean"],
                "final_cumulative_regret_std": result["final_cumulative_regret_std"],
                "risky_rate_mean": result["risky_rate_mean"],
            }
            for name, result in results.items()
        },
        "ps_minus_ts": float(gap.mean()),
        "gap_se": float(gap.std(ddof=1) / math.sqrt(gap.size)),
        "gap_95ci": [
            float(gap.mean() - 1.96 * gap.std(ddof=1) / math.sqrt(gap.size)),
            float(gap.mean() + 1.96 * gap.std(ddof=1) / math.sqrt(gap.size)),
        ],
        "outputs": {"plot": str(plot_path)},
    }
    summary_path = out_dir / "threshold_gp_ts_ps_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
