from __future__ import annotations
from generative_ts.paths import DATASETS_ROOT
from generative_ts.paths import PLOTS_ROOT as ARTIFACT_PLOTS_ROOT

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
import numpy as np
import torch
from tqdm import tqdm

from generative_ts.C_analysis.regret_decomposition.decomposition import (
    _cuda_device,
    _eig_decomp_batched,
    _kernel_inverse,
    _posterior_moments_batched_from_kinv,
)


from generative_ts.paths import PLOTS_ROOT, PROJECT_ROOT as ROOT
IN_JSON = (
    PLOTS_ROOT
    / "ts"
    / "satisficing_ts_bound"
    / "RBF_satisficing_theta_dagpi_vs_bound_start_t10_gamma_mean.json"
)
OUT_DIR = ARTIFACT_PLOTS_ROOT / "ts" / "satisficing_star_dag_formula_check"


def _rbf_cov_torch(T: int, tau: float, nu2: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    idx = torch.arange(int(T), dtype=dtype, device=device)
    diff = idx[:, None] - idx[None, :]
    K = torch.exp(-0.5 * diff * diff / (float(tau) ** 2))
    return K + float(nu2) * torch.ones((int(T), int(T)), dtype=dtype, device=device)


def _load_y_for_run(run_dir: Path, instance_idx: np.ndarray) -> np.ndarray:
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    ds_raw = Path(str(cfg["dataset_path"]))
    ds = ds_raw if ds_raw.is_absolute() else ROOT / ds_raw
    if not ds.exists():
        ds = DATASETS_ROOT / "gp" / ds_raw.name
    y_all = np.load(ds / "outcome_Y.npy", mmap_mode="r")
    return np.asarray(y_all[np.asarray(instance_idx, dtype=int), :, 0], dtype=float)


def _normal_pdf(z: torch.Tensor) -> torch.Tensor:
    return torch.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _conditional_star_dag_delta(
    row: dict,
    *,
    device: torch.device,
    dtype: torch.dtype,
    chunk_size: int,
) -> tuple[float, float]:
    run_dir = Path(row["run_dir"])
    ts_path = run_dir / "ts" / "TS_K1.npz"
    dec_path = run_dir / "ts" / "DEC_K1.npz"
    with np.load(ts_path, allow_pickle=True) as ts:
        instance_idx = np.asarray(ts["instance_idx"], dtype=int)
        a_pi = np.asarray(ts["a_pi"], dtype=int)
        c = np.asarray(ts["fixed_arm_values"], dtype=float) if "fixed_arm_values" in ts else np.zeros(a_pi.shape[0], dtype=float)
    with np.load(dec_path, allow_pickle=True) as dec:
        reg_star_dag = np.asarray(dec["reg_star_dag"], dtype=float)

    y_full = _load_y_for_run(run_dir, instance_idx)
    obs_mask = np.asarray(a_pi == 0, dtype=bool)
    B, T = obs_mask.shape

    K_star = _rbf_cov_torch(
        T=T,
        tau=float(row["tau_true"]),
        nu2=float(row["nu2_true"]),
        device=device,
        dtype=dtype,
    )
    K_dag = _rbf_cov_torch(
        T=T,
        tau=float(row["tau_model"]),
        nu2=float(row["nu2_model"]),
        device=device,
        dtype=dtype,
    )
    K_star_inv = _kernel_inverse(K_star, dtype=dtype)
    K_dag_inv = _kernel_inverse(K_dag, dtype=dtype)

    formula = np.empty((B, T), dtype=float)
    for start in range(0, B, int(chunk_size)):
        end = min(B, start + int(chunk_size))
        y_chunk = y_full[start:end]
        mask_chunk = obs_mask[start:end]
        c_chunk = torch.as_tensor(c[start:end], dtype=dtype, device=device).reshape(-1, 1)

        mu_star, Sigma_star = _posterior_moments_batched_from_kinv(
            K_star_inv,
            float(row["sigma2_y_true"]),
            y_chunk,
            mask_chunk,
        )
        mu_dag, Sigma_dag = _posterior_moments_batched_from_kinv(
            K_dag_inv,
            float(row["sigma2_y_model"]),
            y_chunk,
            mask_chunk,
        )

        eig_star, U_star = _eig_decomp_batched(Sigma_star)
        Sigma_star_sqrt = (U_star * torch.sqrt(eig_star).unsqueeze(-2)) @ U_star.transpose(-1, -2)
        Sigma_star_inv_sqrt = (U_star * (1.0 / torch.sqrt(eig_star)).unsqueeze(-2)) @ U_star.transpose(-1, -2)
        Sigma_mid = Sigma_star_sqrt @ Sigma_dag @ Sigma_star_sqrt
        eig_mid, U_mid = _eig_decomp_batched(Sigma_mid)
        Sigma_mid_sqrt = (U_mid * torch.sqrt(eig_mid).unsqueeze(-2)) @ U_mid.transpose(-1, -2)
        M = Sigma_star_inv_sqrt @ Sigma_mid_sqrt @ Sigma_star_inv_sqrt
        Cdiag = torch.diagonal(Sigma_star @ M.transpose(-1, -2), dim1=-2, dim2=-1)

        std_star = torch.sqrt(torch.clamp(torch.diagonal(Sigma_star, dim1=-2, dim2=-1), min=1e-12))
        std_dag = torch.sqrt(torch.clamp(torch.diagonal(Sigma_dag, dim1=-2, dim2=-1), min=1e-12))

        z_star = (mu_star - c_chunk) / std_star
        term_star = (mu_star - c_chunk) * torch.special.ndtr(z_star) + std_star * _normal_pdf(z_star)

        z_dag = (mu_dag - c_chunk) / std_dag
        term_dag = (mu_star - c_chunk) * torch.special.ndtr(z_dag) + (Cdiag / std_dag) * _normal_pdf(z_dag)

        delta = term_star - term_dag
        formula[start:end] = delta.detach().cpu().numpy()

    empirical_full = float(np.nanmean(reg_star_dag))
    formula_full = float(np.nanmean(formula))
    start_idx = int(row.get("start_t", 10)) - 1
    empirical_suffix = float(np.nanmean(reg_star_dag[:, start_idx:]))
    formula_suffix = float(np.nanmean(formula[:, start_idx:]))
    return empirical_full, formula_full, empirical_suffix, formula_suffix


def _plot(rows: list[dict], x_key: str, y_key: str, stem: str, title: str) -> Path:
    x = np.asarray([r[x_key] for r in rows], dtype=float)
    y = np.asarray([r[y_key] for r in rows], dtype=float)
    lmbd = np.asarray([r["lmbd"] for r in rows], dtype=float)

    positive = lmbd[lmbd > 0.0]
    norm = None
    if positive.size:
        norm = SymLogNorm(linthresh=float(np.nanmin(positive)), vmin=0.0, vmax=float(np.nanmax(lmbd)), base=10)

    fig, ax = plt.subplots(figsize=(8.5, 7.4))
    sc = ax.scatter(x, y, c=lmbd, cmap="viridis", norm=norm, s=18, alpha=0.72, edgecolors="none")
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label(r"$\lambda$ (symlog)")
    if positive.size:
        cbar.set_ticks([t for t in [0.0, 0.01, 0.1, 1.0] if t <= float(np.nanmax(lmbd))])

    hi = max(float(np.nanmax(x)), float(np.nanmax(y))) * 1.06
    ax.plot([0, hi], [0, hi], color="black", linestyle="--", linewidth=1.0, alpha=0.45)
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_xlabel(r"Empirical $\overline{\Delta}(A^\dagger;A^*)$ from DEC")
    ax.set_ylabel(r"Conditional formula using $M(\mathcal{F}_T)$")
    ax.set_title(title)
    ax.grid(True, alpha=0.22)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{stem}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    device = _cuda_device("cuda")
    dtype = torch.float32 if args.dtype == "float32" else torch.float64
    source_rows = json.loads(IN_JSON.read_text(encoding="utf-8"))["rows"]
    if args.limit is not None:
        source_rows = source_rows[: int(args.limit)]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.limit is None else f"_limit{args.limit}"
    json_path = OUT_DIR / f"RBF_star_dag_empirical_vs_conditional_formula{suffix}.json"

    rows: list[dict] = []
    done: set[str] = set()
    if json_path.exists() and not args.no_resume:
        cached = json.loads(json_path.read_text(encoding="utf-8")).get("rows", [])
        rows.extend(cached)
        done = {str(r["run_dir"]) for r in cached if "run_dir" in r}

    todo = [r for r in source_rows if str(r["run_dir"]) not in done]
    iterator = tqdm(todo, desc="conditional formula", unit="run")
    for row in iterator:
        try:
            empirical_full, formula_full, empirical_suffix, formula_suffix = _conditional_star_dag_delta(
                row,
                device=device,
                dtype=dtype,
                chunk_size=int(args.chunk_size),
            )
        except Exception as err:
            iterator.write(f"skip {row['run_dir']}: {err}")
            continue
        rows.append(
            {
                "tau_true": float(row["tau_true"]),
                "nu2_true": float(row["nu2_true"]),
                "sigma2_y_true": float(row["sigma2_y_true"]),
                "lmbd": float(row["lmbd"]),
                "tau_model": float(row["tau_model"]),
                "nu2_model": float(row["nu2_model"]),
                "sigma2_y_model": float(row["sigma2_y_model"]),
                "start_t": int(row.get("start_t", 10)),
                "empirical_full": empirical_full,
                "formula_full": formula_full,
                "empirical_suffix": empirical_suffix,
                "formula_suffix": formula_suffix,
                "run_dir": row["run_dir"],
            }
        )
        if len(rows) % 10 == 0:
            json_path.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")

    json_path.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
    full_png = _plot(
        rows,
        "empirical_full",
        "formula_full",
        f"RBF_star_dag_empirical_vs_conditional_formula_fullT{suffix}",
        r"$\overline{\Delta}_T(A^\dagger;A^*)$: empirical vs conditional formula",
    )
    suffix_png = _plot(
        rows,
        "empirical_suffix",
        "formula_suffix",
        f"RBF_star_dag_empirical_vs_conditional_formula_start_t10{suffix}",
        r"$\overline{\Delta}_{t\geq 10}(A^\dagger;A^*)$: empirical vs conditional formula",
    )

    x = np.asarray([r["empirical_full"] for r in rows], dtype=float)
    y = np.asarray([r["formula_full"] for r in rows], dtype=float)
    xs = np.asarray([r["empirical_suffix"] for r in rows], dtype=float)
    ys = np.asarray([r["formula_suffix"] for r in rows], dtype=float)
    print(f"rows={len(rows)}")
    print(f"fullT mean abs error={np.nanmean(np.abs(x-y)):.6g}")
    print(f"start_t10 mean abs error={np.nanmean(np.abs(xs-ys)):.6g}")
    print(full_png)
    print(suffix_png)
    print(json_path)


if __name__ == "__main__":
    main()
