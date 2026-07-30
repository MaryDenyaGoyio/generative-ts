from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from generative_ts.C_analysis.regret_decomposition.decomposition import _reg_dec
from generative_ts.B_pipeline.bandit.thompson_sampling import thompson_sampling
from generative_ts.A_model.models.gp import GP_ts
from generative_ts.D_experiment.entropy_regularization.regret_decomposition.dec_indmix_quick import RESULT_JSON, OUT_DIR, model_from_row, sample_paths


def normal_cdf(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(x / np.sqrt(2.0)))


def theta_info_by_t(
    *,
    model: GP_ts,
    a_pi: np.ndarray,
    y: np.ndarray,
    K_star_np: np.ndarray,
    sigma2_star: float,
    device: torch.device,
) -> np.ndarray:
    a_pi_t = torch.as_tensor(a_pi, dtype=torch.long, device=device)
    y_t = torch.as_tensor(y[..., 0], dtype=torch.float32, device=device)
    B, K, T = y_t.shape
    K_star = torch.as_tensor(K_star_np, dtype=torch.float32, device=device)
    K_dag = torch.as_tensor(np.asarray(model._get_static_kernel(T)["K"], dtype=np.float32), dtype=torch.float32, device=device)
    Sigma_star = K_star.view(1, 1, T, T).expand(B, K, T, T).clone()
    Sigma_dag = K_dag.view(1, 1, T, T).expand(B, K, T, T).clone()
    mu_dag = torch.zeros((B, K, T), dtype=torch.float32, device=device)
    batch_idx = torch.arange(B, device=device)
    info_t = torch.empty((T,), dtype=torch.float32, device=device)

    with torch.inference_mode():
        for t in range(T):
            mu0, mu1 = mu_dag[:, 0, t], mu_dag[:, 1, t]
            v0 = torch.clamp(Sigma_dag[:, 0, t, t], min=1e-12)
            v1 = torch.clamp(Sigma_dag[:, 1, t, t], min=1e-12)
            p1 = normal_cdf((mu1 - mu0) / torch.sqrt(v0 + v1))
            p0 = 1.0 - p1

            vs0 = torch.clamp(Sigma_star[:, 0, t, t], min=1e-12)
            vs1 = torch.clamp(Sigma_star[:, 1, t, t], min=1e-12)
            i0 = 0.5 * torch.log1p(vs0 / float(sigma2_star))
            i1 = 0.5 * torch.log1p(vs1 / float(sigma2_star))
            info_t[t] = torch.mean(p0 * i0 + p1 * i1)

            chosen = a_pi_t[:, t]
            for a in range(K):
                obs = torch.nonzero(chosen == a, as_tuple=False).squeeze(1)
                if int(obs.numel()) == 0:
                    continue
                y_obs = y_t[obs, a, t]

                s_star = torch.clamp(Sigma_star[obs, a, t, t] + float(sigma2_star), min=1e-12)
                if t + 1 < T:
                    k_star = Sigma_star[obs, a, t + 1 :, t]
                    Sigma_star[obs, a, t + 1 :, t + 1 :] = (
                        Sigma_star[obs, a, t + 1 :, t + 1 :]
                        - (k_star[:, :, None] * k_star[:, None, :]) / s_star[:, None, None]
                    )

                s_dag = torch.clamp(Sigma_dag[obs, a, t, t] + float(model.sigma2_Y), min=1e-12)
                resid = y_obs - mu_dag[obs, a, t]
                if t + 1 < T:
                    k_dag = Sigma_dag[obs, a, t + 1 :, t]
                    gain = k_dag / s_dag[:, None]
                    mu_dag[obs, a, t + 1 :] = mu_dag[obs, a, t + 1 :] + gain * resid[:, None]
                    Sigma_dag[obs, a, t + 1 :, t + 1 :] = (
                        Sigma_dag[obs, a, t + 1 :, t + 1 :]
                        - (k_dag[:, :, None] * k_dag[:, None, :]) / s_dag[:, None, None]
                    )

    return info_t.detach().cpu().numpy().astype(float)


def run_lambda(
    *,
    row: dict,
    theta: np.ndarray,
    y: np.ndarray,
    K_star_np: np.ndarray,
    sigma2_star: float,
    n_reps: int,
    ts_batch_size: int,
    seed: int,
    device: torch.device,
) -> dict:
    n_paths, num_arms, T, _ = theta.shape
    model = model_from_row(row, T, float(row.get("sigma_f", 1.0)))
    K_star_t = torch.as_tensor(K_star_np, dtype=torch.float32, device=device)
    K_dag_t = torch.as_tensor(np.asarray(model._get_static_kernel(T)["K"], dtype=float), dtype=torch.float32, device=device)

    ids_all = np.tile(np.arange(n_paths), int(n_reps))
    a_pi_rows = np.empty((len(ids_all), T), dtype=np.int64)
    reg_star_pi_rows = np.empty((len(ids_all), T), dtype=np.float64)
    y_rows = y[ids_all]
    theta_rows = theta[ids_all]

    np.random.seed(seed)
    torch.manual_seed(seed)
    for start in range(0, len(ids_all), ts_batch_size):
        ids = ids_all[start : start + ts_batch_size]
        out = thompson_sampling(
            model,
            y[ids],
            theta[ids],
            n_samples=1,
            use_gpu=True,
            gpu_device=str(device),
            strict_gpu=True,
        )
        a_pi_rows[start : start + len(ids)] = np.asarray(out["a_pi"], dtype=np.int64)
        reg_star_pi_rows[start : start + len(ids)] = np.asarray(out["reg_star_pi"], dtype=np.float64)

    reg_star_dag = np.empty_like(reg_star_pi_rows)
    reg_dag_pi = np.empty_like(reg_star_pi_rows)
    iterator = tqdm(range(len(ids_all)), desc=f"DEC+bound lambda={row['lambda']:g}", unit="path", leave=False)
    for pos in iterator:
        out_dec = _reg_dec(
            model=model,
            y=y_rows[pos, :, :, 0].astype(float),
            theta_star=theta_rows[pos, :, :, 0].astype(float),
            a_pi=a_pi_rows[pos],
            c=np.nan,
            num_arms=num_arms,
            need_sample_moments=False,
            K_star=K_star_t,
            sigma2_star=float(sigma2_star),
            K_dag=K_dag_t,
            sigma2_dag=float(model.sigma2_Y),
        )
        reg_star_dag[pos] = np.asarray(out_dec["reg_star_dag"], dtype=np.float64)
        reg_dag_pi[pos] = np.asarray(out_dec["reg_dag_pi"], dtype=np.float64)

    info_t = theta_info_by_t(
        model=model,
        a_pi=a_pi_rows,
        y=y_rows,
        K_star_np=K_star_np,
        sigma2_star=float(sigma2_star),
        device=device,
    )
    delta_dag_pi_t = np.nanmean(reg_dag_pi, axis=0)
    gamma_t = np.divide(
        delta_dag_pi_t * delta_dag_pi_t,
        info_t,
        out=np.full_like(delta_dag_pi_t, np.nan, dtype=float),
        where=info_t > 1e-12,
    )
    I_theta = float(np.nansum(info_t))
    Gamma_max = float(np.nanmax(gamma_t))
    Gamma_mean = float(np.nanmean(gamma_t))
    bound_max = float(np.sqrt(max(Gamma_max, 0.0) * I_theta / float(T)))
    bound_mean = float(np.sqrt(max(Gamma_mean, 0.0) * I_theta / float(T)))
    return {
        "lambda": float(row["lambda"]),
        "tau": float(row["tau"]),
        "nu2": float(row["nu2"]),
        "sigma2_Y": float(row["sigma2_Y"]),
        "reg_star_pi_per_t": float(np.nanmean(reg_star_pi_rows)),
        "reg_star_dag_per_t": float(np.nanmean(reg_star_dag)),
        "reg_dag_pi_per_t": float(np.nanmean(reg_dag_pi)),
        "abs_reg_dag_pi_per_t": float(abs(np.nanmean(reg_dag_pi))),
        "I_theta": I_theta,
        "I_theta_per_t": float(I_theta / float(T)),
        "Gamma_theta_max": Gamma_max,
        "Gamma_theta_mean": Gamma_mean,
        "theta_bound_max_per_t": bound_max,
        "theta_bound_mean_per_t": bound_mean,
        "closure_error_per_t": float(np.nanmean(reg_star_dag) + np.nanmean(reg_dag_pi) - np.nanmean(reg_star_pi_rows)),
        "info_t": info_t.tolist(),
        "gamma_t": gamma_t.tolist(),
        "delta_dag_pi_t": delta_dag_pi_t.tolist(),
        "n_history_paths": int(len(ids_all)),
        "n_paths": int(n_paths),
        "n_reps": int(n_reps),
        "T": int(T),
    }


def plot_summary(rows: list[dict], out_prefix: Path) -> None:
    rows = sorted(rows, key=lambda r: r["lambda"])
    lam = np.asarray([r["lambda"] for r in rows], dtype=float)
    star_dag = np.asarray([r["reg_star_dag_per_t"] for r in rows], dtype=float)
    total = np.asarray([r["reg_star_pi_per_t"] for r in rows], dtype=float)
    dag_pi_abs = np.asarray([r["abs_reg_dag_pi_per_t"] for r in rows], dtype=float)
    bmax = np.asarray([r["theta_bound_max_per_t"] for r in rows], dtype=float)
    bmean = np.asarray([r["theta_bound_mean_per_t"] for r in rows], dtype=float)

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(lam, star_dag, marker="o", linewidth=2.0, label=r"$\Delta(A^\dagger;A^*)/T$")
    ax.plot(lam, total, marker="s", linewidth=2.0, label=r"$\Delta(A^\pi;A^*)/T$")
    ax.plot(lam, dag_pi_abs, marker="^", linewidth=2.0, label=r"$|\Delta(A^\dagger;A^\pi)|/T$")
    ax.plot(lam, bmax, marker="D", linewidth=2.0, label=r"$\sqrt{\Gamma^\theta_{\max} I^\theta/T}$")
    ax.plot(lam, bmean, marker="v", linewidth=1.8, linestyle="--", label=r"$\sqrt{\bar\Gamma^\theta I^\theta/T}$")
    ax.set_xlabel("lambda")
    ax.set_ylabel("value")
    ax.set_ylim(bottom=0.0)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    ax.set_title("Independent mixture: theta-information bound quick check")
    fig.tight_layout()
    fig.savefig(out_prefix.with_name(out_prefix.name + "_summary.png"), dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    sc = ax.scatter(dag_pi_abs, bmax, c=lam, cmap="viridis", s=70, zorder=3)
    lo = 0.0
    hi = float(max(dag_pi_abs.max(), bmax.max()) * 1.08)
    ax.plot([lo, hi], [lo, hi], color="gray", alpha=0.5, linestyle="--")
    for x, y, l in zip(dag_pi_abs, bmax, lam):
        ax.annotate(f"{l:g}", (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.grid(alpha=0.25)
    ax.set_xlabel(r"$|\Delta(A^\dagger;A^\pi)|/T$")
    ax.set_ylabel(r"$\sqrt{\Gamma^\theta_{\max} I^\theta/T}$")
    ax.set_title("Dagger-policy term vs theta bound")
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("lambda")
    fig.tight_layout()
    fig.savefig(out_prefix.with_name(out_prefix.name + "_dag_pi_abs_vs_bound.png"), dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    sc = ax.scatter(dag_pi_abs, bmean, c=lam, cmap="viridis", s=70, zorder=3)
    lo = 0.0
    hi = float(max(dag_pi_abs.max(), bmean.max()) * 1.08)
    ax.plot([lo, hi], [lo, hi], color="gray", alpha=0.5, linestyle="--")
    for x, y, l in zip(dag_pi_abs, bmean, lam):
        ax.annotate(f"{l:g}", (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.grid(alpha=0.25)
    ax.set_xlabel(r"$|\Delta(A^\dagger;A^\pi)|/T$")
    ax.set_ylabel(r"$\sqrt{\bar\Gamma^\theta I^\theta/T}$")
    ax.set_title("Dagger-policy term vs mean-theta bound")
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("lambda")
    fig.tight_layout()
    fig.savefig(out_prefix.with_name(out_prefix.name + "_dag_pi_abs_vs_mean_bound.png"), dpi=180)
    plt.close(fig)

    example = min(rows, key=lambda r: abs(r["lambda"] - 0.2))
    t = np.arange(1, int(example["T"]) + 1)
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.2), sharex=True)
    axes[0].plot(t, example["gamma_t"], color="#1f5d54")
    axes[0].set_ylabel(r"$\Gamma_t^\theta$")
    axes[0].grid(alpha=0.25)
    axes[1].plot(t, example["info_t"], color="#456990")
    axes[1].set_ylabel(r"$I_t^\theta$")
    axes[1].set_xlabel("t")
    axes[1].grid(alpha=0.25)
    fig.suptitle(rf"Timewise $\Gamma_t^\theta$ and $I_t^\theta$ at $\lambda={example['lambda']:g}$")
    fig.tight_layout()
    fig.savefig(out_prefix.with_name(out_prefix.name + "_timewise_lambda0p2.png"), dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sc = ax.scatter(example["gamma_t"], example["info_t"], c=t, cmap="viridis", s=24, alpha=0.85)
    ax.set_xlabel(r"$\Gamma_t^\theta$")
    ax.set_ylabel(r"$I_t^\theta$")
    ax.grid(alpha=0.25)
    ax.set_title(rf"Timewise $I_t^\theta$ vs $\Gamma_t^\theta$ at $\lambda={example['lambda']:g}$")
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("t")
    fig.tight_layout()
    fig.savefig(out_prefix.with_name(out_prefix.name + "_GammaTheta_vs_ITheta_by_t_lambda0p2.png"), dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-paths", type=int, default=100)
    parser.add_argument("--n-reps", type=int, default=3)
    parser.add_argument("--max-lambda", type=float, default=1.0)
    parser.add_argument("--ts-batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20260501)
    args = parser.parse_args()

    if (not torch.cuda.is_available()) or int(torch.cuda.device_count()) < 1:
        raise RuntimeError("CUDA is required for theta bound quick run.")
    device = torch.device("cuda:0")
    torch.empty(1, device=device)

    data = json.loads(RESULT_JSON.read_text(encoding="utf-8"))
    summary = data["summaries"][0]
    rows = [r for r in summary["rows"] if float(r["lambda"]) <= float(args.max_lambda) + 1e-12]
    T = int(data["args"]["T"])
    theta, y, K_true = sample_paths(
        T=T,
        n_paths=int(args.n_paths),
        seed=int(args.seed),
        tau_l=float(summary["tau_l"]),
        amp_l=float(summary["amp_l"]),
        tau_f=float(summary["tau_f"]),
        amp_f=float(summary["amp_f"]),
        sigma2_y=float(summary["sigma2_y"]),
    )

    out_rows = []
    for i, row in enumerate(rows, 1):
        print(f"[{i}/{len(rows)}] lambda={float(row['lambda']):g}", flush=True)
        result = run_lambda(
            row=row,
            theta=theta,
            y=y,
            K_star_np=K_true,
            sigma2_star=float(summary["sigma2_y"]),
            n_reps=int(args.n_reps),
            ts_batch_size=int(args.ts_batch_size),
            seed=int(args.seed) + 1009 + int(10000 * float(row["lambda"])),
            device=device,
        )
        out_rows.append(result)
        print(
            f"  star_dag={result['reg_star_dag_per_t']:.4f} "
            f"|dag_pi|={result['abs_reg_dag_pi_per_t']:.4f} "
            f"Bmax={result['theta_bound_max_per_t']:.4f} "
            f"I/T={result['I_theta_per_t']:.4f} "
            f"Gmax={result['Gamma_theta_max']:.4f}",
            flush=True,
        )

    out_prefix = OUT_DIR / f"indmix_theta_bound_quick_n{args.n_paths}_rep{args.n_reps}_lte{args.max_lambda:g}"
    out_json = out_prefix.with_suffix(".json")
    out_json.write_text(json.dumps({"args": vars(args), "rows": out_rows}, indent=2), encoding="utf-8")
    plot_summary(out_rows, out_prefix)
    print(f"wrote {out_json}")
    print(f"wrote {out_prefix.with_name(out_prefix.name + '_summary.png')}")
    print(f"wrote {out_prefix.with_name(out_prefix.name + '_dag_pi_abs_vs_bound.png')}")
    print(f"wrote {out_prefix.with_name(out_prefix.name + '_dag_pi_abs_vs_mean_bound.png')}")
    print(f"wrote {out_prefix.with_name(out_prefix.name + '_timewise_lambda0p2.png')}")
    print(f"wrote {out_prefix.with_name(out_prefix.name + '_GammaTheta_vs_ITheta_by_t_lambda0p2.png')}")


if __name__ == "__main__":
    main()
