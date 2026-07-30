from __future__ import annotations
from generative_ts.paths import PLOTS_ROOT as ARTIFACT_PLOTS_ROOT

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


from generative_ts.paths import PROJECT_ROOT as ROOT
OUT_DIR = ARTIFACT_PLOTS_ROOT / "ts" / "lambda_u_shape_standard_bandit"
RESULT_JSON = OUT_DIR / "indmix_minrusso_L20_a1_F3_a0p3_s0p1_final.json"


def rbf_cov(T: int, tau: float, amp: float) -> np.ndarray:
    t = np.arange(T, dtype=np.float64)
    diff = t[:, None] - t[None, :]
    return (amp**2) * np.exp(-0.5 * diff**2 / tau**2)


def sample_paths(
    *,
    T: int,
    n_paths: int,
    seed: int,
    tau_l: float,
    amp_l: float,
    tau_f: float,
    amp_f: float,
    sigma2_y: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    K_true = rbf_cov(T, tau_l, amp_l) + rbf_cov(T, tau_f, amp_f)
    L = np.linalg.cholesky(K_true + 1e-8 * np.eye(T))
    z = rng.standard_normal((n_paths, 2, T))
    theta = np.einsum("nat,st->nas", z, L.T).astype(np.float32)
    eps = rng.normal(0.0, np.sqrt(sigma2_y), size=(n_paths, 2, T)).astype(np.float32)
    y = theta + eps
    return theta[..., None], y[..., None], K_true


def model_from_row(row: dict, T: int, sigma_f: float) -> GP_ts:
    return GP_ts(
        config_dict={
            "data": {
                "T": int(T),
                "tau": float(row["tau"]),
                "v": float(np.sqrt(max(float(row["nu2"]), 0.0))),
                "sigma2_Y": float(row["sigma2_Y"]),
                "std_Y": float(np.sqrt(float(row["sigma2_Y"]))),
                "sigma_f": float(sigma_f),
            }
        }
    )


def run_lambda(
    *,
    row: dict,
    theta: np.ndarray,
    y: np.ndarray,
    K_star: torch.Tensor,
    sigma2_star: float,
    n_reps: int,
    ts_batch_size: int,
    seed: int,
    device: torch.device,
) -> dict:
    n_paths, num_arms, T, _ = theta.shape
    model = model_from_row(row, T, float(row.get("sigma_f", 1.0)))
    K_dag = torch.as_tensor(np.asarray(model._get_static_kernel(T)["K"], dtype=float), dtype=torch.float32, device=device)

    ids_all = np.tile(np.arange(n_paths), int(n_reps))
    a_pi_rows = np.empty((len(ids_all), T), dtype=np.int64)
    reg_star_pi_rows = np.empty((len(ids_all), T), dtype=np.float64)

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
    iterator = tqdm(range(len(ids_all)), desc=f"DEC lambda={row['lambda']:g}", unit="path", leave=False)
    for pos in iterator:
        idx = int(ids_all[pos])
        out_dec = _reg_dec(
            model=model,
            y=y[idx, :, :, 0].astype(float),
            theta_star=theta[idx, :, :, 0].astype(float),
            a_pi=a_pi_rows[pos],
            c=np.nan,
            num_arms=num_arms,
            need_sample_moments=False,
            K_star=K_star,
            sigma2_star=float(sigma2_star),
            K_dag=K_dag,
            sigma2_dag=float(model.sigma2_Y),
        )
        reg_star_dag[pos] = np.asarray(out_dec["reg_star_dag"], dtype=np.float64)
        reg_dag_pi[pos] = np.asarray(out_dec["reg_dag_pi"], dtype=np.float64)

    total = reg_star_pi_rows.mean()
    star_dag = reg_star_dag.mean()
    dag_pi = reg_dag_pi.mean()
    closure = star_dag + dag_pi - total
    return {
        "lambda": float(row["lambda"]),
        "tau": float(row["tau"]),
        "nu2": float(row["nu2"]),
        "sigma2_Y": float(row["sigma2_Y"]),
        "reg_star_pi_per_t": float(total),
        "reg_star_dag_per_t": float(star_dag),
        "reg_dag_pi_per_t": float(dag_pi),
        "closure_error_per_t": float(closure),
        "n_history_paths": int(len(ids_all)),
        "n_paths": int(n_paths),
        "n_reps": int(n_reps),
        "T": int(T),
    }


def plot_rows(rows: list[dict], out_path: Path) -> None:
    rows = sorted(rows, key=lambda x: x["lambda"])
    lam = np.asarray([r["lambda"] for r in rows], dtype=float)
    total = np.asarray([r["reg_star_pi_per_t"] for r in rows], dtype=float)
    star_dag = np.asarray([r["reg_star_dag_per_t"] for r in rows], dtype=float)
    dag_pi = np.asarray([r["reg_dag_pi_per_t"] for r in rows], dtype=float)

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(lam, total, marker="o", linewidth=2.0, label=r"$\Delta(A^\pi;A^*)$")
    ax.plot(lam, star_dag, marker="s", linewidth=2.0, label=r"$\Delta(A^\dagger;A^*)$")
    ax.plot(lam, dag_pi, marker="^", linewidth=2.0, label=r"$\Delta(A^\dagger;A^\pi)$")
    ax.set_xlabel("lambda")
    ax.set_ylabel("regret / T")
    ax.set_ylim(bottom=0.0)
    ax.grid(alpha=0.25)
    ax.legend()
    ax.set_title("Independent mixture: quick DEC decomposition")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n-paths", type=int, default=100)
    p.add_argument("--n-reps", type=int, default=3)
    p.add_argument("--max-lambda", type=float, default=1.0)
    p.add_argument("--ts-batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=20260501)
    args = p.parse_args()

    if (not torch.cuda.is_available()) or int(torch.cuda.device_count()) < 1:
        raise RuntimeError("CUDA is required for this quick DEC run.")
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
    K_star = torch.as_tensor(K_true, dtype=torch.float32, device=device)

    out_rows = []
    for i, row in enumerate(rows, 1):
        print(f"[{i}/{len(rows)}] lambda={float(row['lambda']):g}", flush=True)
        out_rows.append(
            run_lambda(
                row=row,
                theta=theta,
                y=y,
                K_star=K_star,
                sigma2_star=float(summary["sigma2_y"]),
                n_reps=int(args.n_reps),
                ts_batch_size=int(args.ts_batch_size),
                seed=int(args.seed) + 1009 + int(10000 * float(row["lambda"])),
                device=device,
            )
        )
        print(
            "  "
            f"reg={out_rows[-1]['reg_star_pi_per_t']:.4f} "
            f"star_dag={out_rows[-1]['reg_star_dag_per_t']:.4f} "
            f"dag_pi={out_rows[-1]['reg_dag_pi_per_t']:.4f} "
            f"closure={out_rows[-1]['closure_error_per_t']:.2e}",
            flush=True,
        )

    out_json = OUT_DIR / f"indmix_minrusso_quick_dec_n{args.n_paths}_rep{args.n_reps}_lte{args.max_lambda:g}.json"
    out_png = out_json.with_suffix(".png")
    payload = {"args": vars(args), "rows": out_rows}
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    plot_rows(out_rows, out_png)
    print(f"wrote {out_json}")
    print(f"wrote {out_png}")


if __name__ == "__main__":
    main()
