import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from datetime import datetime

from ..base import Model

REPO_ROOT = Path(__file__).resolve().parents[2] / "repos" / "GP-VAE"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PLOT_DIR = PROJECT_ROOT / "generative_ts" / "artifacts" / "plots"
PLOT_DIR.mkdir(exist_ok=True)
LIB_DIR = REPO_ROOT / "lib"
for path in (REPO_ROOT, LIB_DIR):
    if path.exists():
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.append(path_str)

try:
    import tensorflow as tf
except ImportError as exc:  # pragma: no cover - optional dependency
    raise ImportError("GPVAE_ts requires TensorFlow. Install tensorflow>=2.0") from exc

if not tf.executing_eagerly():
    try:  # pragma: no cover - called once
        tf.compat.v1.enable_eager_execution()
    except Exception:
        pass

if not hasattr(tf, "sparse_add"):
    tf.sparse_add = tf.sparse.add  # type: ignore[attr-defined]

from lib import models as repo_models  # type: ignore  # noqa: E402
from lib.models import (  # type: ignore  # noqa: E402
    GP_VAE as _RepoGPVAE,
    BandedJointEncoder,
    BernoulliDecoder,
    DiagonalEncoder,
    GaussianDecoder,
    ImagePreprocessor,
    JointEncoder,
)
import lib.nn_utils as nn_utils  # type: ignore  # noqa: E402
from lib.nn_utils import make_cnn  # type: ignore  # noqa: E402
from lib import gp_kernel as gp_kernel_mod  # type: ignore  # noqa: E402

ENCODER_MAP = {
    "diagonal": DiagonalEncoder,
    "joint": JointEncoder,
    "banded": BandedJointEncoder,
}

_ORIG_MAKE_CNN = getattr(nn_utils, "make_cnn", None)


def _ts_make_cnn(*args, **kwargs):
    return _ORIG_MAKE_CNN(*args, **kwargs)


if _ORIG_MAKE_CNN is not None and not getattr(nn_utils.make_cnn, "_ts_wrapped", False):
    nn_utils.make_cnn = _ts_make_cnn  # type: ignore[assignment]
    nn_utils.make_cnn._ts_wrapped = True  # type: ignore[attr-defined]
    # BandedJointEncoder captures `make_cnn` from lib.models namespace.
    repo_models.make_cnn = nn_utils.make_cnn  # type: ignore[attr-defined]


def _ts_log_precision_failure(precision_matrix: np.ndarray, reason: str, case: str) -> None:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    npy_path = PLOT_DIR / f"gpvae_precision_failure_{timestamp}.npy"
    png_path = PLOT_DIR / f"gpvae_precision_failure_{timestamp}.png"
    np.save(npy_path, precision_matrix)
    plt.figure(figsize=(6, 5))
    plt.imshow(precision_matrix, cmap="viridis")
    plt.colorbar()
    plt.title("GPVAE $B^T B$ (failure)")
    plt.tight_layout()
    plt.savefig(png_path, dpi=150)
    plt.close()
    banner = [
        "",
        "=" * 72,
        "[GPVAE] precision failure detected",
        f"Case        : {case}",
        f"Reason      : {reason}",
        f"Matrix shape: {precision_matrix.shape}",
        f"Numpy dump  : {npy_path}",
        f"Heatmap     : {png_path}",
        "=" * 72,
        "",
    ]
    print("\n".join(banner))


def _ts_process_precision(encoder, mapped_covar_proc: tf.Tensor) -> None:
    if getattr(encoder, "_ts_logged_precision_failure", False):
        return
    try:
        batch_size = mapped_covar_proc.shape.as_list()[0]
        time_length = mapped_covar_proc.shape.as_list()[1]
        mapped_reshaped = tf.reshape(mapped_covar_proc, [batch_size, encoder.z_size, 2 * time_length])
        dense_shape = [batch_size, encoder.z_size, time_length, time_length]
        idxs_1 = np.repeat(np.arange(batch_size), encoder.z_size * (2 * time_length - 1))
        idxs_2 = np.tile(np.repeat(np.arange(encoder.z_size), (2 * time_length - 1)), batch_size)
        idxs_3 = np.tile(
            np.concatenate([np.arange(time_length), np.arange(time_length - 1)]),
            batch_size * encoder.z_size,
        )
        idxs_4 = np.tile(
            np.concatenate([np.arange(time_length), np.arange(1, time_length)]),
            batch_size * encoder.z_size,
        )
        idxs_all = np.stack([idxs_1, idxs_2, idxs_3, idxs_4], axis=1)
        with tf.device("/cpu:0"):
            mapped_values = tf.reshape(mapped_reshaped[:, :, :-1], [-1])
            prec_sparse = tf.sparse.SparseTensor(indices=idxs_all, values=mapped_values, dense_shape=dense_shape)
            prec_sparse = tf.sparse.reorder(prec_sparse)
            prec_tril = tf.sparse_add(tf.zeros(prec_sparse.dense_shape, dtype=tf.float32), prec_sparse)
            eye = tf.eye(
                num_rows=prec_tril.shape.as_list()[-1],
                batch_shape=prec_tril.shape.as_list()[:-2],
            )
            prec_tril = prec_tril + eye
            prec_dense = prec_tril.numpy()
    except Exception:
        return

    prec_upper = prec_dense[0, 0]
    precision_matrix = prec_upper.T @ prec_upper

    all_finite = np.isfinite(precision_matrix).all()
    if not all_finite:
        _ts_log_precision_failure(precision_matrix, "precision matrix has non-finite entries", "precision_nonfinite_before_inverse")
        encoder._ts_logged_precision_failure = True
        return

    if not getattr(encoder, "_ts_saved_precision", False):
        np.save(PLOT_DIR / "gpvae_encoder_precision.npy", precision_matrix)
        encoder._ts_saved_precision = True

    try:
        covariance_matrix = np.linalg.inv(precision_matrix)
    except np.linalg.LinAlgError as err:
        _ts_log_precision_failure(precision_matrix, f"LinAlgError during inversion: {err}", "inverse_failure")
        encoder._ts_logged_precision_failure = True
        return

    if not np.isfinite(covariance_matrix).all():
        _ts_log_precision_failure(precision_matrix, "inverse produced non-finite values", "inverse_failure")
        encoder._ts_logged_precision_failure = True
        return

    if not getattr(encoder, "_ts_saved_covariance", False):
        np.save(PLOT_DIR / "gpvae_encoder_covariance.npy", covariance_matrix)
        encoder._ts_saved_covariance = True


if not getattr(BandedJointEncoder, "_ts_debug_wrapped", False):
    _ORIG_BANDED_CALL = BandedJointEncoder.__call__

    def _ts_debug_banded_call(self, x):
        mapped = self.net(x)
        num_dim = len(mapped.shape.as_list())
        perm = list(range(num_dim - 2)) + [num_dim - 1, num_dim - 2]
        mapped_transposed = tf.transpose(mapped, perm=perm)
        mapped_covar = mapped_transposed[:, self.z_size:]
        if self.data_type == "physionet":
            mapped_covar_proc = tf.nn.sigmoid(mapped_covar)
        else:
            mapped_covar_proc = tf.nn.softplus(mapped_covar)
        _ts_process_precision(self, mapped_covar_proc)
        return _ORIG_BANDED_CALL(self, x)

    BandedJointEncoder.__call__ = _ts_debug_banded_call
    BandedJointEncoder._ts_debug_wrapped = True

DECODER_MAP = {
    "gaussian": GaussianDecoder,
    "bernoulli": BernoulliDecoder,
}


def _to_numpy(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        arr = x.detach().cpu().numpy()
    else:
        arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    return arr.astype(np.float32, copy=False)


def _ensure_2d(array: np.ndarray) -> np.ndarray:
    if array.ndim == 1:
        return array[:, None]
    return array


def _parse_observations(
    y_given,
    T: int,
    data_dim: int,
    mask=None,
) -> Tuple[np.ndarray, np.ndarray]:
    y_np = np.asarray(y_given, dtype=np.float32)
    y_np = _ensure_2d(y_np)
    if mask is None:
        obs_idx = np.arange(min(T, y_np.shape[0]), dtype=np.int64)
        y_obs = y_np[: obs_idx.size]
    else:
        mask_arr = np.asarray(mask)
        if mask_arr.dtype == bool:
            obs_idx = np.where(mask_arr)[0]
            if obs_idx.size == y_np.shape[0]:
                y_obs = y_np
            elif mask_arr.size == y_np.shape[0]:
                y_obs = y_np[obs_idx]
            else:
                raise ValueError("mask boolean size mismatch")
        else:
            obs_idx = mask_arr.astype(np.int64)
            y_obs = y_np
    full = np.zeros((T, data_dim), dtype=np.float32)
    clipped = np.clip(obs_idx, 0, T - 1)
    for row, t in zip(y_obs, clipped):
        if row.shape[-1] != data_dim:
            raise ValueError(f"Expected data_dim={data_dim}, got {row.shape[-1]}")
        full[t] = row
    missing_mask = np.ones_like(full, dtype=np.float32)
    missing_mask[clipped] = 0.0
    return full, missing_mask


class GPVAE_ts(Model, nn.Module):

    def __init__(self, config: Dict) -> None:
        nn.Module.__init__(self)
        self.typ = "learned"
        cfg = config.copy()
        model_cfg = cfg.get("model", {}).copy()
        optim_cfg = cfg.get("optim", {}).copy()

        self.latent_dim = int(model_cfg.get("latent_dim"))
        self.data_dim = int(model_cfg.get("data_dim"))
        self.time_length = int(model_cfg.get("time_length"))
        self.length_scale_param = float(model_cfg.get("length_scale", 1.0))
        self.v_param = float(model_cfg.get("v", 0.0))
        self.kernel_stability = float(model_cfg.get("kernel_stability", 1e-6))

        encoder_key = model_cfg.get("encoder_type", "banded").lower()
        decoder_key = model_cfg.get("decoder_type", "gaussian").lower()
        encoder_cls = ENCODER_MAP.get(encoder_key)
        decoder_cls = DECODER_MAP.get(decoder_key)
        if encoder_cls is None or decoder_cls is None:
            raise ValueError(f"Unknown encoder/decoder: {encoder_key}, {decoder_key}")

        encoder_sizes = tuple(int(v) for v in model_cfg.get("encoder_sizes", (64, 64)))
        decoder_sizes = tuple(int(v) for v in model_cfg.get("decoder_sizes", (64, 64)))

        image_preproc = None
        if "image_shape" in model_cfg:
            cnn_sizes = tuple(int(v) for v in model_cfg.get("cnn_sizes", (256,)))
            kernel_size = int(model_cfg.get("cnn_kernel_size", 3))
            image_preproc = ImagePreprocessor(tuple(model_cfg["image_shape"]), cnn_sizes, kernel_size)

        vae_kwargs = {
            "latent_dim": self.latent_dim,
            "data_dim": self.data_dim,
            "time_length": self.time_length,
            "encoder_sizes": encoder_sizes,
            "decoder_sizes": decoder_sizes,
            "encoder": encoder_cls,
            "decoder": decoder_cls,
            "image_preprocessor": image_preproc,
            "beta": float(model_cfg.get("beta", 1.0)),
            "M": int(model_cfg.get("M", 1)),
            "K": int(model_cfg.get("K", 1)),
            "window_size": int(model_cfg.get("window_size", 3)),
        }

        kernel_spec = str(model_cfg.get("kernel", "cauchy")).lower()
        kernel_name = kernel_spec
        patch_original = None
        wants_v = False
        if kernel_spec in {"rbf+v"}:
            kernel_name = "rbf"
            wants_v = True
        elif kernel_spec == "rbf" and self.v_param != 0.0:
            wants_v = True
        if wants_v:
            original_rbf = gp_kernel_mod.rbf_kernel
            repo_original_rbf = getattr(repo_models, "rbf_kernel", original_rbf)
            class_original_rbf = _RepoGPVAE.__init__.__globals__.get("rbf_kernel", original_rbf)

            def rbf_with_v(T, length_scale):
                base = original_rbf(T, length_scale)
                ones = tf.ones_like(base)
                result = base + tf.cast(self.v_param, base.dtype) * ones
                if self.kernel_stability > 0:
                    size = tf.shape(base)[-1]
                    eye = tf.eye(size, dtype=base.dtype)
                    result = result + tf.cast(self.kernel_stability, base.dtype) * eye
                return result

            gp_kernel_mod.rbf_kernel = rbf_with_v
            setattr(repo_models, "rbf_kernel", rbf_with_v)
            _RepoGPVAE.__init__.__globals__["rbf_kernel"] = rbf_with_v
            patch_original = (original_rbf, repo_original_rbf, class_original_rbf)

        try:
            self.model = _RepoGPVAE(
                **vae_kwargs,
                kernel=kernel_name,
                sigma=float(model_cfg.get("sigma", 1.0)),
                length_scale=self.length_scale_param,
                kernel_scales=int(model_cfg.get("kernel_scales", 1)),
            )
            self._log_kernel_stats()
        finally:
            if patch_original is not None:
                original_rbf, repo_original_rbf, class_original_rbf = patch_original
                gp_kernel_mod.rbf_kernel = original_rbf
                setattr(repo_models, "rbf_kernel", repo_original_rbf)
                _RepoGPVAE.__init__.__globals__["rbf_kernel"] = class_original_rbf

        lr = float(optim_cfg.get("learning_rate", 1e-3))
        self.grad_clip = float(optim_cfg.get("grad_clip", 1e4))
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
        self._trainable_vars = None
        self.supports_forward = False
        self.kernel_debug_info = {}

    def _log_kernel_stats(self) -> None:
        try:
            prior = self.model._get_prior()
            cov = prior.covariance()
            cov0 = cov[0]
            eigvals = tf.linalg.eigvalsh(cov0)
            min_eig = float(tf.reduce_min(eigvals).numpy())
            max_eig = float(tf.reduce_max(eigvals).numpy())
            cond = max_eig / max(min_eig, 1e-12)
            self.kernel_debug_info = {
                "length_scale": self.length_scale_param,
                "v": self.v_param,
            }
        except Exception:
            pass


    def _ensure_ready(self) -> None:
        if self._trainable_vars is None:
            dummy = tf.zeros((1, self.time_length, self.data_dim), dtype=tf.float32)
            self.model.compute_loss(dummy)
            self._trainable_vars = self.model.trainable_variables

    def fit_epoch(self, loader, beta: float = 1.0):
        del beta
        self._ensure_ready()
        total_loss = total_nll = total_kl = 0.0
        num_batches = 0
        for batch in loader:
            data = batch[0] if isinstance(batch, (tuple, list)) else batch
            np_data = _to_numpy(data)
            tf_x = tf.convert_to_tensor(np_data)
            with tf.GradientTape() as tape:
                loss, nll, kl = self.model.compute_loss(tf_x, return_parts=True)
            grads = tape.gradient(loss, self._trainable_vars)
            grads = [
                tf.zeros_like(var) if grad is None else grad
                for grad, var in zip(grads, self._trainable_vars)
            ]
            grads = [
                tf.where(tf.math.is_finite(g), g, tf.zeros_like(g)) for g in grads
            ]
            if np.isfinite(self.grad_clip) and self.grad_clip > 0:
                grads, _ = tf.clip_by_global_norm(grads, self.grad_clip)
            self.optimizer.apply_gradients(zip(grads, self._trainable_vars))
            total_loss += float(loss.numpy())
            total_nll += float(nll.numpy())
            total_kl += float(kl.numpy())
            num_batches += 1
        if num_batches == 0:
            return {}
        scale = 1.0 / num_batches
        return {
            "total_loss": torch.tensor(total_loss * scale, dtype=torch.float32),
            "nll_loss": torch.tensor(total_nll * scale, dtype=torch.float32),
            "kld_loss": torch.tensor(total_kl * scale, dtype=torch.float32),
        }

    @torch.no_grad()
    def posterior(self, y_given, T: int, N: int, mask=None, verbose: int = 0):
        del verbose
        if T != self.time_length:
            raise ValueError(f"Model time_length {self.time_length} != requested {T}")
        self._ensure_ready()

        full, _ = _parse_observations(y_given, T, self.data_dim, mask)
        tf_x = tf.convert_to_tensor(full[None, ...], dtype=tf.float32)
        posterior_dist = self.model.encode(tf_x)

        mean_tensor = posterior_dist.mean()
        std_tensor = posterior_dist.stddev()
        if (
            tf.math.reduce_any(tf.math.logical_or(tf.math.is_nan(mean_tensor), tf.math.is_inf(mean_tensor)))
            or tf.math.reduce_any(tf.math.logical_or(tf.math.is_nan(std_tensor), tf.math.is_inf(std_tensor)))
        ):
            self._debug_posterior_failure(posterior_dist, tf_x, mean_tensor, std_tensor)

        z_mean = mean_tensor.numpy()[0].transpose(1, 0)
        z_std = std_tensor.numpy()[0].transpose(1, 0)

        mu_samples, x_samples = [], []
        theta_samples = []
        num_samples = max(1, int(N))
        for _ in range(num_samples):
            z_sample = posterior_dist.sample()
            px = self.model.decode(z_sample)
            theta_samples.append(z_sample.numpy()[0].transpose(1, 0))
            mu_samples.append(px.mean().numpy()[0])
            x_samples.append(px.sample().numpy()[0])

        mu_arr = np.stack(mu_samples, axis=0)
        x_arr = np.stack(x_samples, axis=0)
        mean_mu = mu_arr.mean(axis=0)
        std_mu = mu_arr.std(axis=0, ddof=0)

        decoder_std = px.stddev().numpy()[0]
        total_std = np.sqrt(std_mu ** 2 + decoder_std ** 2)

        return {
            "theta_samples": np.stack(theta_samples, axis=0),
            "theta_mean": z_mean,
            "theta_std": z_std,
            "z_samples": np.stack(theta_samples, axis=0),
            "z_mean": z_mean,
            "z_std": z_std,
            "mu_samples": mu_arr,
            "mu_std": std_mu,
            "x_sigma": decoder_std,
            "x_samples": x_arr,
            "mean_samples": mean_mu,
            "var_samples": total_std,
        }

    def sample_z_t(self, y_obs, target_t: int, mask=None, n_samples: int = 1) -> torch.Tensor:
        if target_t >= self.time_length:
            raise ValueError(f"target_t {target_t} >= model horizon {self.time_length}")
        post = self.posterior(y_obs, self.time_length, max(1, n_samples), mask=mask)
        z_np = post["z_samples"][:, target_t]
        return torch.from_numpy(z_np.astype(np.float32, copy=False))

    def _debug_posterior_failure(self, posterior_dist, tf_x, mean_tensor, std_tensor):
        try:
            mean_np = mean_tensor.numpy()
            std_np = std_tensor.numpy()
            print("[posterior-debug] encoder mean[:5,0]:", mean_np[0, 0, :5])
            print("[posterior-debug] encoder std[:5,0]:", std_np[0, 0, :5])
        except Exception as exc:
            print(f"[posterior-debug] failed to inspect encoder outputs: {exc}")
        try:
            scale_dense = posterior_dist.scale.to_dense().numpy()
            diag = np.diagonal(scale_dense[0, 0], axis1=-2, axis2=-1)
            print("[posterior-debug] scale_tril diag[:5]:", diag[:5])
            print("[posterior-debug] scale_tril diag min/max:", float(diag.min()), float(diag.max()))
        except Exception as exc:
            print(f"[posterior-debug] failed to inspect scale_tril: {exc}")
        try:
            input_np = tf_x.numpy()[0, :5, 0]
            print("[posterior-debug] observed y[:5]:", input_np)
        except Exception as exc:
            print(f"[posterior-debug] failed to print input: {exc}")
