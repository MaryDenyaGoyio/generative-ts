from __future__ import annotations
from generative_ts.paths import PLOTS_ROOT as ARTIFACT_PLOTS_ROOT

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from generative_ts.B_pipeline.bandit.thompson_sampling import thompson_sampling
from generative_ts.A_model.models.gp import GP_ts


from generative_ts.paths import PROJECT_ROOT
OUT_DIR = ARTIFACT_PLOTS_ROOT / "ts" / "lambda_u_shape_standard_bandit"


@dataclass(frozen=True)
class Setting:
    tau_c: float
    amp_c: float
    tau_d: float
    amp_d: float
    sigma2_y: float
    sigma_f: float
    name: str


def rbf_cov(T: int, tau: float, amp: float) -> np.ndarray:
    t = np.arange(T, dtype=np.float64)
    diff = t[:, None] - t[None, :]
    return (amp**2) * np.exp(-0.5 * (diff**2) / (tau**2))


def sample_gp(rng: np.random.Generator, cov: np.ndarray, n: int) -> np.ndarray:
    jitter = 1e-6 * np.eye(cov.shape[0])
    return rng.multivariate_normal(np.zeros(cov.shape[0]), cov + jitter, size=n).astype(np.float32)


def make_common_idio_data(setting: Setting, T: int, n_paths: int, seed: int):
    rng = np.random.default_rng(seed)
    C = sample_gp(rng, rbf_cov(T, setting.tau_c, setting.amp_c), n_paths)
    D = sample_gp(rng, rbf_cov(T, setting.tau_d, setting.amp_d), n_paths)
    eps = rng.normal(0.0, np.sqrt(setting.sigma2_y), size=(n_paths, 2, T)).astype(np.float32)

    mean = np.empty((n_paths, 2, T), dtype=np.float32)
    mean[:, 0, :] = C
    mean[:, 1, :] = C + D
    reward = mean + eps

    # Existing TS code expects rows grouped as [arm0_path0, arm1_path0, arm0_path1, ...].
    latent_theta = mean.reshape(n_paths * 2, T, 1)
    outcome_y = reward.reshape(n_paths * 2, T, 1)
    return latent_theta, outcome_y


def gp_entropy_from_kernel(K: torch.Tensor, v: torch.Tensor, eye: torch.Tensor) -> torch.Tensor:
    T = K.shape[0]
    K64 = K.to(dtype=torch.float64)
    v64 = v.to(dtype=torch.float64)
    eye64 = eye.to(dtype=torch.float64)
    Sigma0 = K64 + (v64**2) * torch.ones_like(K64)
    logdet = None
    # Large-tau RBF kernels are nearly singular. Compute entropy in float64
    # with explicit jitter; float32 slogdet creates artificial local spikes.
    for i in range(8):
        jitter = 1e-6 * (10**i)
        try:
            L = torch.linalg.cholesky(Sigma0 + jitter * eye64)
            logdet = 2.0 * torch.sum(torch.log(torch.diag(L)))
            break
        except RuntimeError:
            continue
    if logdet is None:
        raise RuntimeError("non-PD Sigma0 in entropy")
    return 0.5 * (T * np.log(2 * np.pi * np.e) + logdet)


def gp_fit_metrics(
    Y_rows: np.ndarray,
    setting: Setting,
    hyp: dict,
    device: torch.device,
) -> dict:
    Y = torch.as_tensor(Y_rows[..., 0], dtype=torch.float32, device=device)
    N, T = Y.shape
    t = torch.arange(T, dtype=torch.float32, device=device)
    eye = torch.eye(T, dtype=torch.float32, device=device)
    ones = torch.ones((T, T), dtype=torch.float32, device=device)
    tau = torch.tensor(float(hyp["tau"]), dtype=torch.float32, device=device)
    v = torch.tensor(float(np.sqrt(max(hyp["nu2"], 0.0))), dtype=torch.float32, device=device)
    sigma2 = torch.tensor(float(hyp["sigma2_Y"]), dtype=torch.float32, device=device)
    diff = t[:, None] - t[None, :]
    K = (setting.sigma_f**2) * torch.exp(-0.5 * (diff**2) / (tau**2))
    Sigma0 = K + (v**2) * ones
    Cmat = Sigma0 + sigma2 * eye
    L = torch.linalg.cholesky(Cmat + 1e-6 * eye)
    logdet = 2.0 * torch.sum(torch.log(torch.diag(L)))
    alpha = torch.cholesky_solve(Y.T, L)
    ll = -0.5 * (torch.sum(Y * alpha.T, dim=1) + logdet + T * np.log(2 * np.pi))

    C_inv = torch.cholesky_inverse(L)
    mu = Sigma0 @ alpha
    diff_mu = Y.T - mu
    sq = torch.sum(diff_mu**2, dim=0)
    tr_Cinv = torch.trace(C_inv)
    tr_Sigma = sigma2 * (T - sigma2 * tr_Cinv)
    eq_loglik = -0.5 * (T * (np.log(2 * np.pi) + torch.log(sigma2)) + (sq + tr_Sigma) / sigma2)
    quad_post = torch.sum(mu * alpha, dim=0)
    kl = 0.5 * (sigma2 * tr_Cinv + quad_post - T - T * torch.log(sigma2) + logdet)
    elbo = eq_loglik - kl
    ent = gp_entropy_from_kernel(K, v, eye)
    out = {
        "log_likelihood": float(ll.mean().detach().cpu()),
        "elbo": float(elbo.mean().detach().cpu()),
        "nll": float((-ll).mean().detach().cpu()),
        "kl": float(kl.mean().detach().cpu()),
        "ent": float(ent.detach().cpu()),
        "ent_scaled": float(float(hyp["lambda"]) * ent.detach().cpu()),
    }
    out.update({f"{k}_per_t": float(vv) / float(T) for k, vv in out.items()})
    return out


def fit_single_gp(
    Y_rows: np.ndarray,
    setting: Setting,
    lam: float,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
    init_hyp: dict | None = None,
) -> dict:
    torch.manual_seed(seed)
    Y = torch.as_tensor(Y_rows[..., 0], dtype=torch.float32, device=device)
    N, T = Y.shape
    t = torch.arange(T, dtype=torch.float32, device=device)
    eye = torch.eye(T, dtype=torch.float32, device=device)
    if init_hyp is None:
        init_tau = setting.tau_c
        init_v = 0.1
        init_sigma2 = setting.sigma2_y
    else:
        init_tau = float(init_hyp["tau"])
        init_v = float(np.sqrt(max(init_hyp["nu2"], 1e-12)))
        init_sigma2 = float(init_hyp["sigma2_Y"])
    log_tau = torch.tensor(np.log(max(init_tau, 1e-3)), dtype=torch.float32, device=device, requires_grad=True)
    log_v = torch.tensor(np.log(max(init_v, 1e-6)), dtype=torch.float32, device=device, requires_grad=True)
    log_sigma2 = torch.tensor(np.log(max(init_sigma2, 1e-6)), dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([log_tau, log_v, log_sigma2], lr=lr)

    for _ in range(epochs):
        if batch_size and batch_size < N:
            idx = torch.randperm(N, device=device)[:batch_size]
            Yb = Y[idx]
        else:
            Yb = Y
        tau = torch.exp(log_tau)
        v = torch.exp(log_v)
        sigma2 = torch.exp(log_sigma2)
        diff = t[:, None] - t[None, :]
        K = (setting.sigma_f**2) * torch.exp(-0.5 * (diff**2) / (tau**2))
        Cmat = K + (v**2) * torch.ones_like(K) + sigma2 * eye
        L = torch.linalg.cholesky(Cmat + 1e-6 * eye)
        alpha = torch.cholesky_solve(Yb.T, L)
        logdet = 2.0 * torch.sum(torch.log(torch.diag(L)))
        ll = -0.5 * (torch.sum(Yb * alpha.T, dim=1) + logdet + T * np.log(2 * np.pi))
        ent = gp_entropy_from_kernel(K, v, eye)
        loss = -(ll.mean() - float(lam) * ent)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    return {
        "lambda": float(lam),
        "tau": float(torch.exp(log_tau).detach().cpu()),
        "nu2": float(torch.exp(log_v).detach().cpu() ** 2),
        "sigma2_Y": float(torch.exp(log_sigma2).detach().cpu()),
        "objective": float((-loss).detach().cpu()),
    }


def eval_ts(
    latent_theta: np.ndarray,
    outcome_y: np.ndarray,
    setting: Setting,
    hyp: dict,
    n_reps: int,
    batch_size: int,
    seed: int,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_paths = latent_theta.shape[0] // 2
    T = latent_theta.shape[1]
    model_cfg = {
        "data": {
            "T": T,
            "tau": hyp["tau"],
            "v": np.sqrt(max(hyp["nu2"], 0.0)),
            "sigma2_Y": hyp["sigma2_Y"],
            "std_Y": np.sqrt(hyp["sigma2_Y"]),
            "sigma_f": setting.sigma_f,
        }
    }
    model = GP_ts(config_dict=model_cfg)
    reg_sum = np.zeros((n_paths, T), dtype=np.float64)
    path_rewards = outcome_y.reshape(n_paths, 2, T, 1)
    path_latent = latent_theta.reshape(n_paths, 2, T, 1)
    ids_all = np.tile(np.arange(n_paths), int(n_reps))
    chunk_size = int(batch_size) if int(batch_size) > 0 else len(ids_all)
    np.random.seed(seed)
    torch.manual_seed(seed)
    for start in range(0, len(ids_all), chunk_size):
        ids = ids_all[start : start + chunk_size]
        out = thompson_sampling(
            model,
            path_rewards[ids],
            path_latent[ids],
            n_samples=1,
            use_gpu=True,
            gpu_device="cuda:0",
            strict_gpu=True,
        )
        np.add.at(reg_sum, ids, np.asarray(out["reg_star_pi"], dtype=np.float64))
    reg = reg_sum / float(n_reps)
    return {
        "mean_cum_regret": float(reg.sum(axis=1).mean()),
        "std_cum_regret": float(reg.sum(axis=1).std()),
        "mean_inst_regret": float(reg.mean()),
        "mean_regret_per_t": float(reg.mean()),
    }


def score_curve(rows: list[dict]) -> dict:
    rows = sorted(rows, key=lambda x: x["lambda"])
    base = next(x for x in rows if abs(x["lambda"]) < 1e-12)
    best = min(rows, key=lambda x: x["mean_cum_regret"])
    last = rows[-1]
    drop_pct = 100.0 * (base["mean_cum_regret"] - best["mean_cum_regret"]) / max(base["mean_cum_regret"], 1e-12)
    rise_pct = 100.0 * (last["mean_cum_regret"] - best["mean_cum_regret"]) / max(best["mean_cum_regret"], 1e-12)
    smooth_penalty = float(np.mean(np.abs(np.diff([x["mean_cum_regret"] for x in rows], n=2)))) if len(rows) >= 3 else 0.0
    return {
        "base_regret": base["mean_cum_regret"],
        "best_lambda": best["lambda"],
        "best_regret": best["mean_cum_regret"],
        "last_lambda": last["lambda"],
        "last_regret": last["mean_cum_regret"],
        "drop_pct": drop_pct,
        "rise_from_best_pct": rise_pct,
        "smooth_penalty": smooth_penalty,
    }


def plot_curve(rows: list[dict], setting: Setting, out_path: Path) -> None:
    rows = sorted(rows, key=lambda x: x["lambda"])
    lam = [x["lambda"] for x in rows]
    reg = [x.get("mean_regret_per_t", x["mean_cum_regret"] / 300.0) for x in rows]
    tau = [x["tau"] for x in rows]
    sig = [x["sigma2_Y"] for x in rows]
    nu2 = [x["nu2"] for x in rows]
    fig, axes = plt.subplots(2, 1, figsize=(7, 7), sharex=True)
    axes[0].plot(lam, reg, marker="o", color="#1f5d54")
    axes[0].set_ylabel("mean regret / T")
    axes[0].set_title(setting.name)
    axes[0].grid(alpha=0.25)
    axes[0].set_ylim(bottom=0.0)
    axes[1].plot(lam, tau, marker="o", label="tau")
    axes[1].plot(lam, sig, marker="s", label="sigma2_Y")
    axes[1].plot(lam, nu2, marker="^", label="nu2")
    axes[1].set_xlabel("lambda")
    axes[1].set_ylabel("learned hyperparameter")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_metric_diagnostics(rows: list[dict], setting: Setting, out_prefix: Path) -> list[Path]:
    rows = sorted(rows, key=lambda x: x["lambda"])
    lam = np.asarray([x["lambda"] for x in rows], dtype=float)
    ll = np.asarray([x["log_likelihood"] for x in rows], dtype=float)
    elbo = np.asarray([x["elbo"] for x in rows], dtype=float)
    nll = np.asarray([x["nll"] for x in rows], dtype=float)
    kl = np.asarray([x["kl"] for x in rows], dtype=float)
    ent = np.asarray([x["ent"] for x in rows], dtype=float)
    paths: list[Path] = []

    fig, ax1 = plt.subplots(figsize=(7, 4.6))
    ax1.plot(lam, elbo, marker="o", label="ELBO", color="#1f5d54")
    ax1.plot(lam, ll, marker="s", label="Log likelihood", color="#456990")
    ax1.set_xlabel("lambda")
    ax1.set_ylabel("ELBO, log likelihood")
    ax1.grid(alpha=0.25)
    ax2 = ax1.twinx()
    ax2.plot(lam, ent, marker="^", label="ENT", color="#c44536")
    ax2.set_ylabel("ENT")
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="best")
    fig.suptitle(setting.name)
    fig.tight_layout()
    path = out_prefix.with_name(out_prefix.name + "_elbo_ent_likelihood.png")
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.plot(lam, elbo, marker="o", label="ELBO")
    ax.plot(lam, nll, marker="s", label="NLL")
    ax.plot(lam, kl, marker="^", label="KL")
    ax.set_xlabel("lambda")
    ax.set_ylabel("value")
    ax.grid(alpha=0.25)
    ax.legend()
    ax.set_title(setting.name)
    fig.tight_layout()
    path = out_prefix.with_name(out_prefix.name + "_elbo_nll_kl.png")
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    sc = ax.scatter(kl, nll, c=lam, cmap="viridis", s=55)
    for x, y, l in zip(kl, nll, lam):
        ax.annotate(f"{l:g}", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.set_xlabel("KL")
    ax.set_ylabel("NLL")
    ax.set_xlim(left=0.0)
    ax.set_ylim(bottom=0.0)
    ax.grid(alpha=0.25)
    fig.colorbar(sc, ax=ax, label="lambda")
    ax.set_title(setting.name)
    fig.tight_layout()
    path = out_prefix.with_name(out_prefix.name + "_kl_vs_nll.png")
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    sc = ax.scatter(ent, elbo, c=lam, cmap="plasma", s=55)
    for x, y, l in zip(ent, elbo, lam):
        ax.annotate(f"{l:g}", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.set_xlabel("ENT")
    ax.set_ylabel("ELBO")
    ax.grid(alpha=0.25)
    fig.colorbar(sc, ax=ax, label="lambda")
    ax.set_title(setting.name)
    fig.tight_layout()
    path = out_prefix.with_name(out_prefix.name + "_ent_vs_elbo.png")
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(path)
    return paths


def run_setting(args, setting: Setting, lambdas: list[float]) -> dict:
    latent_theta, outcome_y = make_common_idio_data(setting, args.T, args.n_paths, args.seed)
    rows = []
    device = torch.device("cuda:0")
    prev_hyp = None
    for lam in lambdas:
        hyp = fit_single_gp(
            outcome_y,
            setting,
            lam=lam,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed + int(10000 * lam) + 17,
            device=device,
            init_hyp=prev_hyp if args.warm_start else None,
        )
        prev_hyp = hyp
        metrics = eval_ts(
            latent_theta,
            outcome_y,
            setting,
            hyp,
            n_reps=args.n_reps,
            batch_size=args.ts_batch_size,
            seed=args.seed + 101,
        )
        fit_metrics = gp_fit_metrics(outcome_y, setting, hyp, device)
        row = {**asdict(setting), **hyp, **metrics, **fit_metrics}
        rows.append(row)
        print(
            f"{setting.name} lambda={lam:g} regret={metrics['mean_cum_regret']:.3f} "
            f"tau={hyp['tau']:.3f} sig2={hyp['sigma2_Y']:.3f} nu2={hyp['nu2']:.4f}",
            flush=True,
        )
    summary = {**asdict(setting), **score_curve(rows), "rows": rows}
    return summary


def parse_lambdas(raw: str) -> list[float]:
    return [float(x) for x in raw.split(",") if x.strip()]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--T", type=int, default=300)
    p.add_argument("--n-paths", type=int, default=400)
    p.add_argument("--n-reps", type=int, default=1)
    p.add_argument("--epochs", type=int, default=250)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--ts-batch-size", type=int, default=1536)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=20260501)
    p.add_argument("--lambdas", type=str, default="0,0.05,0.1,0.15,0.2,0.25,0.3,0.4,0.5,0.7,1.0")
    p.add_argument("--mode", choices=["coarse", "final"], default="coarse")
    p.add_argument("--warm-start", action="store_true")
    args = p.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lambdas = parse_lambdas(args.lambdas)
    if args.mode == "final":
        settings = [
            Setting(tau_c=2.5, amp_c=2.2, tau_d=30.0, amp_d=1.5, sigma2_y=0.3, sigma_f=1.5, name="cid_T300_tc2p5_ac2p2_td30_ad1p5_s2y0p3_sf1p5"),
        ]
    else:
        settings = [
            Setting(tau_c=1.5, amp_c=2.0, tau_d=30.0, amp_d=1.5, sigma2_y=0.3, sigma_f=1.5, name="cid_tc1p5_ac2_td30_ad1p5_s2y0p3"),
            Setting(tau_c=2.0, amp_c=2.0, tau_d=30.0, amp_d=1.5, sigma2_y=0.3, sigma_f=1.5, name="cid_tc2_ac2_td30_ad1p5_s2y0p3"),
            Setting(tau_c=3.0, amp_c=2.0, tau_d=30.0, amp_d=1.5, sigma2_y=0.3, sigma_f=1.5, name="cid_tc3_ac2_td30_ad1p5_s2y0p3"),
            Setting(tau_c=3.0, amp_c=2.5, tau_d=30.0, amp_d=1.5, sigma2_y=0.3, sigma_f=1.5, name="cid_tc3_ac2p5_td30_ad1p5_s2y0p3"),
            Setting(tau_c=3.0, amp_c=2.0, tau_d=20.0, amp_d=1.5, sigma2_y=0.3, sigma_f=1.5, name="cid_tc3_ac2_td20_ad1p5_s2y0p3"),
            Setting(tau_c=3.0, amp_c=2.0, tau_d=40.0, amp_d=1.5, sigma2_y=0.3, sigma_f=1.5, name="cid_tc3_ac2_td40_ad1p5_s2y0p3"),
            Setting(tau_c=3.0, amp_c=2.0, tau_d=30.0, amp_d=1.2, sigma2_y=0.3, sigma_f=1.2, name="cid_tc3_ac2_td30_ad1p2_s2y0p3"),
        ]

    summaries = []
    for setting in settings:
        summary = run_setting(args, setting, lambdas)
        summaries.append(summary)
        plot_curve(summary["rows"], setting, OUT_DIR / f"{setting.name}_curve.png")
        plot_metric_diagnostics(summary["rows"], setting, OUT_DIR / f"{setting.name}_metrics")

    ranked = sorted(summaries, key=lambda s: (-s["drop_pct"], -s["rise_from_best_pct"], s["smooth_penalty"]))
    out_json = OUT_DIR / f"standard_common_idio_{args.mode}.json"
    out_json.write_text(json.dumps({"args": vars(args), "summaries": ranked}, indent=2), encoding="utf-8")
    best = ranked[0]
    print("\nBEST")
    print(json.dumps({k: best[k] for k in best if k != "rows"}, indent=2))
    print(f"wrote {out_json}")


if __name__ == "__main__":
    main()
