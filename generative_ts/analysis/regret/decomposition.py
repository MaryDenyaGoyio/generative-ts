from __future__ import annotations
from generative_ts.paths import DATASETS_ROOT

import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from generative_ts.modeling.models.gp import GP_ts
from generative_ts.modeling.models.gp import GP_add_ts
from generative_ts.modeling.models.gp import GP_matern_ts
from generative_ts.modeling.models.gp import GP_rq_ts
from generative_ts.pipeline.training.checkpoint import load_model_from_checkpoint
from generative_ts.analysis.information_theoretic.gaussian import (
    one_arm_gaussian_info_metrics,
)
from generative_ts.infrastructure.datasets import load_latent, load_outcome

def _cuda_device(gpu_device: str = "cuda") -> torch.device:
    if (not torch.cuda.is_available()) or int(torch.cuda.device_count()) < 1:
        raise RuntimeError("CUDA GPU is required for decomposition (CPU path is deprecated).")
    device = torch.device(gpu_device)
    try:
        torch.empty(1, device=device)
    except Exception as err:
        raise RuntimeError(f"failed to initialize CUDA device={gpu_device}: {err}") from err
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    except Exception:
        pass
    return device


def _load_path(ckpt_arg: str | Path, dataset_path: str | Path | None = None) -> tuple[Path, Path, object]:
    ckpt_raw, saves_root, ckpt = str(ckpt_arg), Path("generative_ts") / "artifacts" / "saves", Path(str(ckpt_arg))
    if not ckpt.exists():
        ckpt = saves_root / ckpt_raw
    if not ckpt.exists():
        ckpt = next((p for p in saves_root.rglob(f"*{ckpt_raw}*") if p.is_dir() and (p / "config.json").exists()), ckpt)
    if not ckpt.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_arg}")
    cfg = json.loads((ckpt / "config.json").read_text())

    dataset_path = cfg.get("dataset_path") if dataset_path is None else dataset_path
    if not dataset_path:
        raise ValueError("dataset_path not found in checkpoint config")

    ds_raw = str(dataset_path)
    ds = Path(ds_raw)
    if not ds.exists():
        root = Path.cwd()
        name = Path(ds_raw).name
        variants = list(dict.fromkeys((name, name.replace("stdY1.0", "stdY1"), name.replace("_sigmaf1", ""), name.replace("_sigmaf1.0", ""))))
        direct = next((p for p in (root / ds_raw, root / "generative_ts" / ds_raw) if p.exists()), None)
        if direct is not None:
            ds = direct
        else:
            for r in (DATASETS_ROOT, DATASETS_ROOT / "gp"):
                if not r.exists():
                    continue
                for v in variants:
                    p = r / v
                    if p.exists():
                        ds = p
                        break
                    m = next(iter(sorted(r.glob(f"{v}*"))), None)
                    if m is not None:
                        ds = m
                        break
                if ds.exists():
                    break

    model_type = str(cfg.get("model_type", "")).upper()
    if model_type in {"GP", "GP_HYPER", "GP_FIX", "GP_ADD", "GP_RQ"}:
        cfg_path = ds / "config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"config.json not found in {ds}")
        ds_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        data_cfg = dict(ds_cfg["data"]) if isinstance(ds_cfg, dict) and "data" in ds_cfg else dict(ds_cfg)
        final_path = ckpt / "gp_hyper_final.json"
        if final_path.exists():
            final_cfg = json.loads(final_path.read_text())
            if model_type == "GP_ADD":
                data_cfg["tau1"] = float(final_cfg.get("tau1", data_cfg.get("tau1", 1.0)))
                data_cfg["tau2"] = float(final_cfg.get("tau2", data_cfg.get("tau2", 1.0)))
            elif model_type == "GP_RQ":
                data_cfg["tau"] = float(final_cfg.get("tau", data_cfg.get("tau", 1.0)))
                data_cfg["alpha"] = float(final_cfg.get("alpha", data_cfg.get("alpha", 1.0)))
            else:
                data_cfg["tau"] = float(final_cfg.get("tau", data_cfg.get("tau", 1.0)))
            nu2 = float(final_cfg.get("nu2", float(final_cfg.get("v", data_cfg.get("v", 1.0))) ** 2))
            data_cfg["v"] = float(np.sqrt(max(nu2, 0.0)))
            data_cfg["sigma2_Y"] = float(final_cfg.get("sigma2_Y", final_cfg.get("sigma_y", data_cfg.get("sigma2_Y", 1.0))))
        if model_type == "GP_ADD":
            model = GP_add_ts(config_dict={"data": data_cfg})
        elif model_type == "GP_RQ":
            model = GP_rq_ts(config_dict={"data": data_cfg})
        else:
            model = GP_ts(config_dict={"data": data_cfg})
    else:
        resume = load_model_from_checkpoint(ckpt)
        model = resume["model"]
        if hasattr(model, "eval"):
            model.eval()
    return ckpt, ds, model


def _chol_decomp(mat: torch.Tensor, base_jitter: float = 1e-10):
    eye = torch.eye(mat.shape[0], dtype=mat.dtype, device=mat.device)
    sym = 0.5 * (mat + mat.T)
    for i in range(8):
        try:
            return torch.linalg.cholesky(sym + (base_jitter * (10**i)) * eye)
        except RuntimeError:
            pass
    raise RuntimeError("torch cholesky failed")


def _eig_decomp(mat: torch.Tensor, base_jitter: float = 1e-10):
    eye = torch.eye(mat.shape[0], dtype=mat.dtype, device=mat.device)
    sym = 0.5 * (mat + mat.T)
    for i in range(8):
        try:
            vals, vecs = torch.linalg.eigh(sym + (base_jitter * (10**i)) * eye)
            if torch.isfinite(vals).all():
                return torch.clamp(vals, min=1e-12), vecs
        except RuntimeError:
            pass
    raise RuntimeError("torch eigh failed")


def _chol_decomp_batched(mat: torch.Tensor, base_jitter: float = 1e-10):
    n = int(mat.shape[-1])
    eye = torch.eye(n, dtype=mat.dtype, device=mat.device).expand(*mat.shape[:-2], n, n)
    sym = 0.5 * (mat + mat.transpose(-1, -2))
    for i in range(8):
        try:
            return torch.linalg.cholesky(sym + (base_jitter * (10**i)) * eye)
        except RuntimeError:
            pass
    raise RuntimeError("batched torch cholesky failed")


def _eig_decomp_batched(mat: torch.Tensor, base_jitter: float = 1e-10):
    n = int(mat.shape[-1])
    eye = torch.eye(n, dtype=mat.dtype, device=mat.device).expand(*mat.shape[:-2], n, n)
    sym = 0.5 * (mat + mat.transpose(-1, -2))
    for i in range(8):
        try:
            vals, vecs = torch.linalg.eigh(sym + (base_jitter * (10**i)) * eye)
            if torch.isfinite(vals).all():
                return torch.clamp(vals, min=1e-12), vecs
        except RuntimeError:
            pass
    raise RuntimeError("batched torch eigh failed")


def _posterior_moments(K_TT: torch.Tensor, sigma2_y: float, y_obs: np.ndarray, mask_idx: np.ndarray):
    T = int(K_TT.shape[0])
    M = torch.as_tensor(np.asarray(mask_idx, dtype=int), dtype=torch.long, device=K_TT.device)
    if int(M.numel()) == 0:
        return torch.zeros(T, dtype=K_TT.dtype, device=K_TT.device), 0.5 * (K_TT + K_TT.T)
    y = torch.as_tensor(np.asarray(y_obs, dtype=float), dtype=K_TT.dtype, device=K_TT.device).reshape(-1, 1)
    K_TM = K_TT[:, M]
    C_MM = K_TT.index_select(0, M).index_select(1, M) + float(sigma2_y) * torch.eye(int(M.numel()), dtype=K_TT.dtype, device=K_TT.device)
    L = _chol_decomp(C_MM)
    alpha = torch.cholesky_solve(y, L)
    V = torch.linalg.solve_triangular(L, K_TM.T, upper=False)
    mu = (K_TM @ alpha).reshape(-1)
    Sigma = K_TT - (V.T @ V)
    Sigma = 0.5 * (Sigma + Sigma.T)
    return mu, Sigma


def _kernel_inverse(K_TT: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    K_t = K_TT.to(dtype)
    Lk = _chol_decomp(K_t)
    eye = torch.eye(K_t.shape[0], dtype=dtype, device=K_t.device)
    return torch.cholesky_solve(eye, Lk)


def _posterior_moments_batched_from_kinv(
    K_inv: torch.Tensor,
    sigma2_y: float,
    y_full: np.ndarray,
    obs_mask: np.ndarray,
):
    B, T = obs_mask.shape
    dtype = K_inv.dtype
    device = K_inv.device
    y_t = torch.as_tensor(np.asarray(y_full, dtype=float), dtype=dtype, device=device)
    mask_t = torch.as_tensor(np.asarray(obs_mask, dtype=float), dtype=dtype, device=device)
    rhs = (mask_t * y_t / float(sigma2_y)).unsqueeze(-1)
    diag = torch.diag_embed(mask_t / float(sigma2_y))
    A = K_inv.unsqueeze(0).expand(B, T, T) + diag
    L = _chol_decomp_batched(A)
    mu = torch.cholesky_solve(rhs, L).squeeze(-1)
    Sigma = torch.cholesky_inverse(L)
    Sigma = 0.5 * (Sigma + Sigma.transpose(-1, -2))
    return mu, Sigma


def _theta_dag(
    K_star: torch.Tensor,
    sigma2_star,
    K_dag: torch.Tensor,
    sigma2_dag,
    y_obs: np.ndarray,
    mask_idx: np.ndarray,
    theta_star: np.ndarray,
):
    with torch.inference_mode():
        mu_star_t, Sigma_star_t = _posterior_moments(K_star, sigma2_star, y_obs, mask_idx)
        mu_dag_t, Sigma_dag_t = _posterior_moments(K_dag, sigma2_dag, y_obs, mask_idx)
        sigma_star_t = torch.sqrt(torch.clamp(torch.diag(Sigma_star_t), min=1e-12))
        sigma_dag_t = torch.sqrt(torch.clamp(torch.diag(Sigma_dag_t), min=1e-12))

        mu_star64, mu_dag64 = mu_star_t.to(torch.float64), mu_dag_t.to(torch.float64)
        Sigma_star64, Sigma_dag64 = Sigma_star_t.to(torch.float64), Sigma_dag_t.to(torch.float64)
        eig_corr, U_corr = _eig_decomp(Sigma_star64)
        Sigma_corr_sqrt = (U_corr * torch.sqrt(eig_corr)) @ U_corr.T
        Sigma_corr_inv_sqrt = (U_corr * (1.0 / torch.sqrt(eig_corr))) @ U_corr.T
        Sigma_mid = Sigma_corr_sqrt @ Sigma_dag64 @ Sigma_corr_sqrt
        eig_mid, U_mid = _eig_decomp(Sigma_mid)
        Sigma_mid_sqrt = (U_mid * torch.sqrt(eig_mid)) @ U_mid.T
        A_ot = Sigma_corr_inv_sqrt @ Sigma_mid_sqrt @ Sigma_corr_inv_sqrt
        theta_star_t = torch.as_tensor(theta_star, dtype=torch.float64, device=K_star.device)
        theta_dag_t = mu_dag64 + A_ot @ (theta_star_t - mu_star64)
        if not torch.isfinite(theta_dag_t).all():
            raise RuntimeError("OT mapping produced non-finite theta_dag")
        return (
            theta_dag_t.detach().cpu().numpy(),
            mu_star_t.detach().cpu().numpy(),
            sigma_star_t.detach().cpu().numpy(),
            mu_dag_t.detach().cpu().numpy(),
            sigma_dag_t.detach().cpu().numpy(),
        )


def _posterior_group_from_indices(
    K_TT: torch.Tensor,
    sigma2_y: float,
    y_group: np.ndarray,
    mask_idx: np.ndarray,
):
    K64 = K_TT.to(torch.float64)
    T = int(K64.shape[0])
    G = int(y_group.shape[0])
    if int(mask_idx.size) == 0:
        mu = torch.zeros((G, T), dtype=torch.float64, device=K64.device)
        Sigma = 0.5 * (K64 + K64.T)
        return mu, Sigma

    M = torch.as_tensor(np.asarray(mask_idx, dtype=int), dtype=torch.long, device=K64.device)
    y_obs = torch.as_tensor(np.asarray(y_group[:, mask_idx], dtype=float).T, dtype=torch.float64, device=K64.device)
    K_TM = K64[:, M]
    C_MM = K64.index_select(0, M).index_select(1, M) + float(sigma2_y) * torch.eye(int(M.numel()), dtype=torch.float64, device=K64.device)
    L = _chol_decomp(C_MM)
    alpha = torch.cholesky_solve(y_obs, L)
    V = torch.linalg.solve_triangular(L, K_TM.T, upper=False)
    mu = (K_TM @ alpha).T
    Sigma = K64 - (V.T @ V)
    Sigma = 0.5 * (Sigma + Sigma.T)
    return mu, Sigma


def _reg_dec_maskcache_num_arms1(
    y: np.ndarray,
    theta_star: np.ndarray,
    a_pi: np.ndarray,
    c: np.ndarray,
    K_star,
    sigma2_star: float,
    K_dag,
    sigma2_dag: float,
):
    B, T = int(y.shape[0]), int(y.shape[1])
    obs_mask = np.asarray(a_pi == 0, dtype=bool)
    packed = np.packbits(obs_mask, axis=1)
    _, inv = np.unique(packed, axis=0, return_inverse=True)

    a_star_all = np.empty((B, T), dtype=int)
    a_dag_all = np.empty((B, T), dtype=int)
    reg_star_pi_all = np.empty((B, T), dtype=float)
    reg_star_dag_all = np.empty((B, T), dtype=float)
    reg_dag_pi_all = np.empty((B, T), dtype=float)

    for gid in range(int(inv.max()) + 1):
        rows = np.flatnonzero(inv == gid)
        if rows.size == 0:
            continue
        mask_idx = np.where(obs_mask[rows[0]])[0]
        y_group = np.asarray(y[rows], dtype=float)
        theta_group = np.asarray(theta_star[rows], dtype=float)
        c_group = np.asarray(c[rows], dtype=float).reshape(-1, 1)

        mu_star_t, Sigma_star_t = _posterior_group_from_indices(K_star, sigma2_star, y_group, mask_idx)
        mu_dag_t, Sigma_dag_t = _posterior_group_from_indices(K_dag, sigma2_dag, y_group, mask_idx)

        eig_corr, U_corr = _eig_decomp(Sigma_star_t)
        Sigma_corr_sqrt = (U_corr * torch.sqrt(eig_corr)) @ U_corr.T
        Sigma_corr_inv_sqrt = (U_corr * (1.0 / torch.sqrt(eig_corr))) @ U_corr.T
        Sigma_mid = Sigma_corr_sqrt @ Sigma_dag_t @ Sigma_corr_sqrt
        eig_mid, U_mid = _eig_decomp(Sigma_mid)
        Sigma_mid_sqrt = (U_mid * torch.sqrt(eig_mid)) @ U_mid.T
        A_ot = Sigma_corr_inv_sqrt @ Sigma_mid_sqrt @ Sigma_corr_inv_sqrt

        theta_t = torch.as_tensor(theta_group, dtype=torch.float64, device=K_star.device)
        theta_dag_t = mu_dag_t + (theta_t - mu_star_t) @ A_ot.T
        theta_dag = theta_dag_t.detach().cpu().numpy()

        a_star = np.where(theta_group >= c_group, 0, 1).astype(int)
        a_dag = np.where(theta_dag >= c_group, 0, 1).astype(int)
        r_star = np.where(a_star == 0, theta_group, c_group)
        r_dag = np.where(a_dag == 0, theta_group, c_group)
        r_pi = np.where(np.asarray(a_pi[rows], dtype=int) == 0, theta_group, c_group)

        a_star_all[rows] = a_star
        a_dag_all[rows] = a_dag
        reg_star_pi_all[rows] = r_star - r_pi
        reg_star_dag_all[rows] = r_star - r_dag
        reg_dag_pi_all[rows] = r_dag - r_pi

    return {
        "a_star": a_star_all,
        "a_dag": a_dag_all,
        "a_pi": np.asarray(a_pi, dtype=int),
        "reg_star_pi": reg_star_pi_all,
        "reg_star_dag": reg_star_dag_all,
        "reg_dag_pi": reg_dag_pi_all,
    }


def _theta_dag_batched(
    K_star: torch.Tensor,
    sigma2_star,
    K_dag: torch.Tensor,
    sigma2_dag,
    y_full: np.ndarray,
    obs_mask: np.ndarray,
    theta_star: np.ndarray,
    chunk_size: int = 64,
    return_aux: bool = True,
):
    B = int(obs_mask.shape[0])
    theta_dag_all = []
    mu_star_all, sigma_star_all, mu_dag_all, sigma_dag_all = ([] if return_aux else None), ([] if return_aux else None), ([] if return_aux else None), ([] if return_aux else None)
    with torch.inference_mode():
        kinv_cache: dict[tuple[str, str], torch.Tensor] = {}

        def _get_kinv(which: str, dtype: torch.dtype) -> torch.Tensor:
            key = (which, str(dtype))
            if key not in kinv_cache:
                K_src = K_star if which == "star" else K_dag
                kinv_cache[key] = _kernel_inverse(K_src, dtype=dtype)
            return kinv_cache[key]

        def _solve_chunk(y_chunk, mask_chunk, theta_chunk_np):
            last_err: Exception | None = None
            for dtype in (torch.float32, torch.float64):
                try:
                    theta_chunk = torch.as_tensor(theta_chunk_np, dtype=dtype, device=K_star.device)
                    mu_star_t, Sigma_star_t = _posterior_moments_batched_from_kinv(_get_kinv("star", dtype), sigma2_star, y_chunk, mask_chunk)
                    mu_dag_t, Sigma_dag_t = _posterior_moments_batched_from_kinv(_get_kinv("dag", dtype), sigma2_dag, y_chunk, mask_chunk)

                    eig_corr, U_corr = _eig_decomp_batched(Sigma_star_t)
                    Sigma_corr_sqrt = (U_corr * torch.sqrt(eig_corr).unsqueeze(-2)) @ U_corr.transpose(-1, -2)
                    Sigma_corr_inv_sqrt = (U_corr * (1.0 / torch.sqrt(eig_corr)).unsqueeze(-2)) @ U_corr.transpose(-1, -2)
                    Sigma_mid = Sigma_corr_sqrt @ Sigma_dag_t @ Sigma_corr_sqrt
                    eig_mid, U_mid = _eig_decomp_batched(Sigma_mid)
                    Sigma_mid_sqrt = (U_mid * torch.sqrt(eig_mid).unsqueeze(-2)) @ U_mid.transpose(-1, -2)
                    A_ot = Sigma_corr_inv_sqrt @ Sigma_mid_sqrt @ Sigma_corr_inv_sqrt
                    theta_dag_t = mu_dag_t + (A_ot @ (theta_chunk - mu_star_t).unsqueeze(-1)).squeeze(-1)
                    if not torch.isfinite(theta_dag_t).all():
                        raise RuntimeError("batched OT mapping produced non-finite theta_dag")
                    if not return_aux:
                        return theta_dag_t.detach().cpu().numpy()
                    sigma_star_t = torch.sqrt(torch.clamp(torch.diagonal(Sigma_star_t, dim1=-2, dim2=-1), min=1e-12))
                    sigma_dag_t = torch.sqrt(torch.clamp(torch.diagonal(Sigma_dag_t, dim1=-2, dim2=-1), min=1e-12))
                    return (
                        theta_dag_t.detach().cpu().numpy(),
                        mu_star_t.detach().cpu().numpy(),
                        sigma_star_t.detach().cpu().numpy(),
                        mu_dag_t.detach().cpu().numpy(),
                        sigma_dag_t.detach().cpu().numpy(),
                    )
                except RuntimeError as err:
                    last_err = err

            n_local = int(mask_chunk.shape[0])
            if n_local > 1:
                mid = n_local // 2
                left = _solve_chunk(y_chunk[:mid], mask_chunk[:mid], theta_chunk_np[:mid])
                right = _solve_chunk(y_chunk[mid:], mask_chunk[mid:], theta_chunk_np[mid:])
                if not return_aux:
                    return np.concatenate([left, right], axis=0)
                return tuple(np.concatenate([l, r], axis=0) for l, r in zip(left, right))

            mask_idx = np.where(np.asarray(mask_chunk[0], dtype=bool))[0]
            theta_dag_a, mu_star_a, sigma_star_a, mu_dag_a, sigma_dag_a = _theta_dag(
                K_star=K_star,
                sigma2_star=sigma2_star,
                K_dag=K_dag,
                sigma2_dag=sigma2_dag,
                y_obs=np.asarray(y_chunk[0], dtype=float)[mask_idx],
                mask_idx=mask_idx,
                theta_star=np.asarray(theta_chunk_np[0], dtype=float),
            )
            if not return_aux:
                return theta_dag_a[None, :]
            return (
                theta_dag_a[None, :],
                mu_star_a[None, :],
                sigma_star_a[None, :],
                mu_dag_a[None, :],
                sigma_dag_a[None, :],
            )

        for start in range(0, B, int(chunk_size)):
            end = min(B, start + int(chunk_size))
            y_chunk = y_full[start:end]
            mask_chunk = obs_mask[start:end]
            out = _solve_chunk(y_chunk, mask_chunk, theta_star[start:end])
            if not return_aux:
                theta_dag_all.append(out)
            else:
                theta_dag_all.append(out[0])
                mu_star_all.append(out[1])
                sigma_star_all.append(out[2])
                mu_dag_all.append(out[3])
                sigma_dag_all.append(out[4])

    if not return_aux:
        return np.concatenate(theta_dag_all, axis=0)
    return (
        np.concatenate(theta_dag_all, axis=0),
        np.concatenate(mu_star_all, axis=0),
        np.concatenate(sigma_star_all, axis=0),
        np.concatenate(mu_dag_all, axis=0),
        np.concatenate(sigma_dag_all, axis=0),
    )


def _reg_dec_batched_num_arms1(
    model,
    y: np.ndarray,
    theta_star: np.ndarray,
    a_pi: np.ndarray,
    c: np.ndarray,
    K_star,
    sigma2_star: float,
    K_dag,
    sigma2_dag: float,
    chunk_size: int = 64,
    return_aux: bool = True,
):
    if not return_aux:
        return _reg_dec_maskcache_num_arms1(
            y=y,
            theta_star=theta_star,
            a_pi=a_pi,
            c=c,
            K_star=K_star,
            sigma2_star=sigma2_star,
            K_dag=K_dag,
            sigma2_dag=sigma2_dag,
        )

    if return_aux:
        theta_dag_DT, mu_star_DT, sigma_star_DT, mu_dag_DT, sigma_dag_DT = _theta_dag_batched(
            K_star=K_star,
            sigma2_star=sigma2_star,
            K_dag=K_dag,
            sigma2_dag=sigma2_dag,
            y_full=y,
            obs_mask=(a_pi == 0),
            theta_star=theta_star,
            chunk_size=chunk_size,
            return_aux=True,
        )
    else:
        theta_dag_DT = _theta_dag_batched(
            K_star=K_star,
            sigma2_star=sigma2_star,
            K_dag=K_dag,
            sigma2_dag=sigma2_dag,
            y_full=y,
            obs_mask=(a_pi == 0),
            theta_star=theta_star,
            chunk_size=chunk_size,
            return_aux=False,
        )
        mu_star_DT = sigma_star_DT = mu_dag_DT = sigma_dag_DT = None

    c = np.asarray(c, dtype=float).reshape(-1, 1)
    a_star = np.where(theta_star >= c, 0, 1).astype(int)
    a_dag = np.where(theta_dag_DT >= c, 0, 1).astype(int)
    r_star = np.where(a_star == 0, theta_star, c)
    r_dag = np.where(a_dag == 0, theta_star, c)
    r_pi = np.where(a_pi == 0, theta_star, c)
    reg_star_pi = r_star - r_pi
    reg_star_dag = r_star - r_dag
    reg_dag_pi = r_dag - r_pi

    out = {
        "a_star": a_star,
        "a_dag": a_dag,
        "a_pi": a_pi,
        "reg_star_pi": reg_star_pi,
        "reg_star_dag": reg_star_dag,
        "reg_dag_pi": reg_dag_pi,
    }
    if return_aux:
        out.update(
            {
                "theta_dag_seq": theta_dag_DT[:, None, :],
                "mu_star": mu_star_DT[:, None, :],
                "std_star": sigma_star_DT[:, None, :],
                "mu_dag": mu_dag_DT[:, None, :],
                "std_dag": sigma_dag_DT[:, None, :],
            }
        )
    return out


def _reg_dec(
    model,
    y: np.ndarray,
    theta_star: np.ndarray,
    a_pi: np.ndarray,
    c: float,
    num_arms: int,
    need_sample_moments: bool,
    K_star,
    sigma2_star: float,
    K_dag,
    sigma2_dag: float,
):
    T = int(y.shape[1])
    theta_dag_DT = np.zeros_like(theta_star)
    mu_star_DT, sigma_star_DT = np.zeros_like(theta_star), np.zeros_like(theta_star)
    mu_dag_DT, sigma_dag_DT = np.zeros_like(theta_star), np.zeros_like(theta_star)

    mu_dag_Ft, sigma_dag_Ft = None, None
    if need_sample_moments:
        mu_dag_Ft, sigma_dag_Ft = np.zeros((num_arms, T), dtype=float), np.zeros((num_arms, T), dtype=float)
        model.reset_kernel()
        obs_idx_Ft = [[] for _ in range(num_arms)]
        for t in range(T):
            for a in range(num_arms):
                M_a = np.asarray(obs_idx_Ft[a], dtype=int)
                y_obs_a = y[a, M_a]
                post_a = model.posterior(
                    y_obs_a,
                    T=T,
                    N=0,
                    mask=(M_a if M_a.size else []),
                    mode="local",
                    cache_key=a,
                    target_t=t,
                )
                mu_dag_Ft[a, t] = float(post_a["z_mean_t"])
                sigma_dag_Ft[a, t] = float(np.sqrt(max(float(post_a["z_var_t"]), 1e-12)))
            a_t = int(a_pi[t])
            if 0 <= a_t < num_arms:
                obs_idx_Ft[a_t].append(t)

    for a in range(num_arms):
        M_a = np.where(a_pi == a)[0]
        y_obs = y[a, M_a]
        theta_dag_a, mu_star_a, sigma_star_a, mu_dag_a, sigma_dag_a = _theta_dag(
            K_star=K_star,
            sigma2_star=sigma2_star,
            K_dag=K_dag,
            sigma2_dag=sigma2_dag,
            y_obs=y_obs,
            mask_idx=M_a,
            theta_star=theta_star[a],
        )
        theta_dag_DT[a], mu_star_DT[a], sigma_star_DT[a], mu_dag_DT[a], sigma_dag_DT[a] = (
            theta_dag_a,
            mu_star_a,
            sigma_star_a,
            mu_dag_a,
            sigma_dag_a,
        )

    if num_arms == 1:
        a_star = np.where(theta_star[0] >= c, 0, 1).astype(int)
        a_dag = np.where(theta_dag_DT[0] >= c, 0, 1).astype(int)
        r_star = np.where(a_star == 0, theta_star[0], c)
        r_dag = np.where(a_dag == 0, theta_star[0], c)
        r_pi = np.where(a_pi == 0, theta_star[0], c)
        reg_star_pi, reg_star_dag, reg_dag_pi = (r_star - r_pi), (r_star - r_dag), (r_dag - r_pi)
    else:
        t_idx = np.arange(T, dtype=int)
        a_star = np.argmax(theta_star, axis=0).astype(int)
        a_dag = np.argmax(theta_dag_DT, axis=0).astype(int)
        r_star = theta_star[a_star, t_idx]
        r_dag = theta_star[a_dag, t_idx]
        r_pi = theta_star[a_pi, t_idx]
        reg_star_pi, reg_star_dag, reg_dag_pi = (r_star - r_pi), (r_star - r_dag), (r_dag - r_pi)

    return {
        "a_star": a_star,
        "a_dag": a_dag,
        "a_pi": a_pi,
        "reg_star_pi": reg_star_pi,
        "reg_star_dag": reg_star_dag,
        "reg_dag_pi": reg_dag_pi,
        "theta_dag_seq": theta_dag_DT,
        "mu_star": mu_star_DT,
        "std_star": sigma_star_DT,
        "mu_dag": mu_dag_DT,
        "std_dag": sigma_dag_DT,
        "mu_sample": mu_dag_Ft,
        "std_sample": sigma_dag_Ft,
    }


def run_reg_dec(
    ckpt: str | Path,
    idx: int | None = 0,
    num_arms: int = 1,
    dataset_path: str | Path | None = None,
    save_to_dec: bool = True,
    indices: np.ndarray | list[int] | None = None,
    force: bool = False,
    gpu_device: str = "cuda",
    show_progress: bool = False,
    progress_desc: str | None = None,
    progress_position: int = 1,
    reg_only: bool = False,
    use_batched: bool = True,
):
    device = _cuda_device(gpu_device)

    # ---------------- 0) load ----------------
    ckpt_path, ds_path, model = _load_path(ckpt, dataset_path)
    if not isinstance(model, (GP_ts, GP_add_ts, GP_rq_ts, GP_matern_ts)):
        raise ValueError("regret decomposition currently supports GP, GP_FIX, GP_ADD, GP_RQ, and GP_MATERN checkpoints only.")
    data_cfg_path = Path(ds_path) / "config.json"
    if not data_cfg_path.exists():
        raise FileNotFoundError(f"config.json not found in {ds_path}")
    data_cfg = json.loads(data_cfg_path.read_text(encoding="utf-8"))
    true_data_cfg = data_cfg["data"] if "data" in data_cfg else data_cfg
    if "tau1" in true_data_cfg and "tau2" in true_data_cfg:
        true_model = GP_add_ts(config_dict={"data": true_data_cfg})
    elif "alpha" in true_data_cfg:
        true_model = GP_rq_ts(config_dict={"data": true_data_cfg})
    elif "beta" in true_data_cfg:
        true_model = GP_matern_ts(config_dict={"data": true_data_cfg})
    else:
        true_model = GP_ts(config_dict={"data": true_data_cfg})
    ts_path = ckpt_path / "ts" / f"TS_K{num_arms}.npz"
    if not ts_path.exists():
        raise FileNotFoundError(f"TS result not found: {ts_path} (run run_ts.py first)")

    y_all_DT = load_outcome(ds_path, mmap_mode="r")
    theta_star_all_DT = load_latent(ds_path, mmap_mode="r")
    if theta_star_all_DT is None:
        raise FileNotFoundError(f"latent trajectory is required for regret decomposition: {ds_path}")
    with np.load(ts_path) as d:
        inst_arr = np.asarray(d["instance_idx"], dtype=int)
        a_pi_all = np.asarray(d["a_pi"], dtype=int) if "a_pi" in d else np.asarray(d["choices"], dtype=int)
        theta_samples_all = (None if idx is None else np.asarray(d["theta_samples"], dtype=float))
        c_all = np.asarray(d["fixed_arm_values"], dtype=float) if (num_arms == 1 and "fixed_arm_values" in d) else None
    n_rows, T = int(inst_arr.shape[0]), int(a_pi_all.shape[1])
    K_star = torch.as_tensor(np.asarray(true_model._get_static_kernel(T)["K"], dtype=float), dtype=torch.float32, device=device)
    K_dag = torch.as_tensor(np.asarray(model._get_static_kernel(T)["K"], dtype=float), dtype=torch.float32, device=device)
    dec_keys = ("a_dag", "reg_star_dag", "reg_dag_pi", "theta_dag_seq", "mu_star", "std_star", "mu_dag", "std_dag")
    dec_path = ckpt_path / "ts" / f"DEC_K{num_arms}.npz"
    dec_save = {}
    if dec_path.exists():
        with np.load(dec_path) as d_dec:
            dec_save = {k: d_dec[k] for k in d_dec.files}
    if "instance_idx" not in dec_save or np.asarray(dec_save["instance_idx"]).shape != inst_arr.shape or not np.array_equal(np.asarray(dec_save["instance_idx"], dtype=int), inst_arr):
        dec_save = {"instance_idx": inst_arr.copy()}

    if idx is None:
        select = np.ones(n_rows, dtype=bool)
        if indices is not None:
            idx_set = set(np.asarray(indices, dtype=int).tolist())
            select &= np.asarray([int(x) in idx_set for x in inst_arr], dtype=bool)
        if not force:
            if "a_dag" in dec_save and np.asarray(dec_save["a_dag"]).shape[0] == n_rows:
                a_dag_arr = np.asarray(dec_save["a_dag"])
                done = (a_dag_arr != -1) if a_dag_arr.ndim == 1 else np.any(a_dag_arr != -1, axis=tuple(range(1, a_dag_arr.ndim)))
                select &= ~done
            elif reg_only and "reg_star_dag" in dec_save and np.asarray(dec_save["reg_star_dag"]).shape[0] == n_rows:
                rsd = np.asarray(dec_save["reg_star_dag"], dtype=float)
                done = np.any(np.isfinite(rsd), axis=tuple(range(1, rsd.ndim)))
                select &= ~done
        target_pos = np.flatnonzero(select)
        if target_pos.size == 0:
            return 0, n_rows

        save_specs = [
            ("a_dag", (n_rows, T), np.int64, -1),
            ("reg_star_dag", (n_rows, T), np.float64, np.nan),
            ("reg_dag_pi", (n_rows, T), np.float64, np.nan),
        ]
        if not reg_only:
            save_specs.extend(
                [
                    ("theta_dag_seq", (n_rows, num_arms, T), np.float64, np.nan),
                    ("mu_star", (n_rows, num_arms, T), np.float64, np.nan),
                    ("std_star", (n_rows, num_arms, T), np.float64, np.nan),
                    ("mu_dag", (n_rows, num_arms, T), np.float64, np.nan),
                    ("std_dag", (n_rows, num_arms, T), np.float64, np.nan),
                ]
            )
        for key, shape, dtype, fill in save_specs:
            dec_save[key] = (np.asarray(dec_save[key]).copy() if (key in dec_save and np.asarray(dec_save[key]).shape == shape) else np.full(shape, fill, dtype=dtype))

        if num_arms == 1 and use_batched:
            chunk_size = 128
            iterator = tqdm(
                range(0, int(target_pos.size), chunk_size),
                desc=(progress_desc or f"DEC {Path(ckpt_path).name}"),
                unit="chunk",
                leave=False,
                position=progress_position,
            ) if show_progress else range(0, int(target_pos.size), chunk_size)
            updated = 0
            for start in iterator:
                end = min(int(target_pos.size), start + chunk_size)
                pos_chunk = target_pos[start:end]
                idx_chunk = inst_arr[pos_chunk].astype(int)
                y_chunk = y_all_DT[idx_chunk, :, 0].astype(float)
                theta_chunk = theta_star_all_DT[idx_chunk, :, 0].astype(float)
                a_pi_chunk = np.asarray(a_pi_all[pos_chunk], dtype=int)
                c_chunk = np.asarray(c_all[pos_chunk], dtype=float) if c_all is not None else np.zeros(len(pos_chunk), dtype=float)
                out = _reg_dec_batched_num_arms1(
                    model=model,
                    y=y_chunk,
                    theta_star=theta_chunk,
                    a_pi=a_pi_chunk,
                    c=c_chunk,
                    K_star=K_star,
                    sigma2_star=true_model.sigma2_Y,
                    K_dag=K_dag,
                    sigma2_dag=model.sigma2_Y,
                    chunk_size=chunk_size,
                    return_aux=(not reg_only),
                )
                save_keys = ("a_dag", "reg_star_dag", "reg_dag_pi") if reg_only else dec_keys
                for key in save_keys:
                    dec_save[key][pos_chunk] = out[key]
                updated += int(len(pos_chunk))
                if show_progress:
                    iterator.set_postfix(updated=f"{updated}/{n_rows}")

            np.savez(dec_path, **dec_save)
            return updated, n_rows

        updated = 0
        iterator = tqdm(
            target_pos,
            desc=(progress_desc or f"DEC {Path(ckpt_path).name}"),
            unit="idx",
            leave=False,
            position=progress_position,
        ) if show_progress else target_pos
        for pos in iterator:
            idx_i = int(inst_arr[pos])
            sl = slice(idx_i, idx_i + num_arms)
            y_DT = y_all_DT[sl, :, 0].astype(float)
            theta_star_DT = theta_star_all_DT[sl, :, 0].astype(float)
            out = _reg_dec(
                model=model,
                y=y_DT,
                theta_star=theta_star_DT,
                a_pi=a_pi_all[pos],
                c=(float(c_all[pos]) if c_all is not None else np.nan),
                num_arms=num_arms,
                need_sample_moments=False,
                K_star=K_star,
                sigma2_star=true_model.sigma2_Y,
                K_dag=K_dag,
                sigma2_dag=model.sigma2_Y,
            )
            save_keys = ("a_dag", "reg_star_dag", "reg_dag_pi") if reg_only else dec_keys
            for key in save_keys:
                dec_save[key][pos] = out[key]
            updated += 1

        np.savez(dec_path, **dec_save)
        return updated, n_rows

    hit = np.flatnonzero(inst_arr == int(idx))
    if hit.size == 0:
        raise IndexError(f"idx {idx} not found in {ts_path}")
    i = int(hit[0])
    sl = slice(idx, idx + num_arms)
    y_DT = y_all_DT[sl, :, 0].astype(float)
    theta_star_DT = theta_star_all_DT[sl, :, 0].astype(float)
    theta_sample_Ft = np.asarray(theta_samples_all[i], dtype=float)
    c_saved = float(c_all[i]) if c_all is not None else np.nan
    c = c_saved if num_arms == 1 else np.nan
    if num_arms == 1 and not np.isfinite(c):
        raise KeyError(f"'fixed_arm_values' missing in {ts_path}; cannot reconstruct fixed arm value")
    theta_sample_Ft = theta_sample_Ft if theta_sample_Ft.ndim == 3 else theta_sample_Ft[..., None]  # (T,K,S)
    theta_sample_Ft = theta_sample_Ft[:, :num_arms, :]
    out = _reg_dec(
        model=model,
        y=y_DT,
        theta_star=theta_star_DT,
        a_pi=a_pi_all[i],
        c=c,
        num_arms=num_arms,
        need_sample_moments=True,
        K_star=K_star,
        sigma2_star=true_model.sigma2_Y,
        K_dag=K_dag,
        sigma2_dag=model.sigma2_Y,
    )

    if save_to_dec:
        for key in dec_keys:
            val = np.asarray(out[key])
            is_int = (key == "a_dag")
            fill, dtype = (-1, np.int64) if is_int else (np.nan, np.float64)
            shape = (n_rows,) + val.shape
            arr = np.asarray(dec_save[key]).copy() if (key in dec_save and np.asarray(dec_save[key]).shape == shape) else np.full(shape, fill, dtype=dtype)
            arr[i] = val
            dec_save[key] = arr
        np.savez(dec_path, **dec_save)

    payload = {
        "y_all": y_DT,
        "c": (float(c) if num_arms == 1 else None),
        "sigma2_y": float(model.sigma2_Y),
        "a_star": out["a_star"],
        "a_dag": out["a_dag"],
        "a_pi": out["a_pi"],
        "reg_star_dag": out["reg_star_dag"],
        "reg_dag_pi": out["reg_dag_pi"],
        "reg_star_pi": out["reg_star_pi"],
        "theta_star_seq": theta_star_DT,
        "theta_dag_seq": out["theta_dag_seq"],
        "theta_sample_seq": theta_sample_Ft[:, :, 0].T,
        "mu_star": out["mu_star"],
        "std_star": out["std_star"],
        "mu_dag": out["mu_dag"],
        "std_dag": out["std_dag"],
        "mu_sample": out["mu_sample"],
        "std_sample": out["std_sample"],
    }
    if num_arms == 1 and out["mu_sample"] is not None and out["std_sample"] is not None:
        metrics = one_arm_gaussian_info_metrics(
            mu=np.asarray(out["mu_sample"], dtype=float)[0],
            std=np.asarray(out["std_sample"], dtype=float)[0],
            sigma2_y=float(model.sigma2_Y),
            c=float(c),
        )
        for key in ("ts_delta", "ts_info", "ts_gamma", "ts_p_choose", "ts_expected_post_entropy"):
            payload[key] = np.asarray(metrics[key], dtype=np.float64)
    return payload


__all__ = ["_load_path", "run_reg_dec"]
