import importlib
import pickle
import sys
import types
from pathlib import Path
from typing import Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import Model

# ---------------- import with dummy ----------------  
from importlib.machinery import ModuleSpec

def _ensure_stub_module(name: str):
    if name in sys.modules:
        return
    stub = types.ModuleType(name)
    stub.__spec__ = ModuleSpec(name, loader=None)
    sys.modules[name] = stub

for _optional in ("h5py", "dask", "dask.array", "pandas"):
    _ensure_stub_module(_optional)

REPO_ROOT = Path(__file__).resolve().parents[2] / "repos" / "GPPVAE"
PYSRC_DIR = REPO_ROOT / "pysrc"
FACEPLACE_DIR = PYSRC_DIR / "faceplace"
for path in (PYSRC_DIR, FACEPLACE_DIR):
    if path.exists():
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.append(path_str)
from faceplace.gp import GP
from faceplace.data_parser import FaceDataset

def _load_train_module():
    module_name = "faceplace.train_gppvae"
    if module_name in sys.modules:
        return sys.modules[module_name]

    dummy_dir = FACEPLACE_DIR / "_ts_dummy"
    dummy_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = dummy_dir / "vae_cfg.p"
    if not cfg_path.exists():
        with open(cfg_path, "wb") as f:
            pickle.dump({"zdim": 1, "nf": 1, "vy": 1e-3}, f)
    weights_dir = dummy_dir / "weights"
    weights_dir.mkdir(exist_ok=True)
    weights_path = weights_dir / "weights.00000.pt"
    if not weights_path.exists():
        torch.save({}, weights_path)
    out_dir = dummy_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    argv_backup = sys.argv[:]
    sys.argv = [
        "train_gppvae.py",
        "--vae_cfg",
        str(cfg_path),
        "--vae_weights",
        str(weights_path),
        "--outdir",
        str(out_dir),
    ]
    module = importlib.import_module(module_name)
    sys.argv = argv_backup
    return module

TRAIN_GPPVAE = _load_train_module()

def FaceDataset_ts(sequences: torch.Tensor) -> FaceDataset:
    seq = torch.as_tensor(sequences, dtype=torch.float32).cpu()
    if seq.dim() == 2:
        seq = seq.unsqueeze(-1)
    if seq.dim() != 3:
        raise ValueError(f"Expected sequences with shape (N, T, D), got {seq.shape}")
    N, T, D = seq.shape
    Y = seq.reshape(-1, D)
    time_idx = torch.arange(T, dtype=torch.float32).repeat(N).unsqueeze(-1)
    W = torch.zeros_like(time_idx)
    return FaceDataset(Y, time_idx, W)


class GP_ts(GP):

    def __init__(self, *args, noise_epsilon: float = 1e-2, **kwargs):
        super().__init__(*args, **kwargs)
        self.noise_epsilon = float(noise_epsilon)
        self.lvs.requires_grad_(False)

    def get_vs(self) -> torch.Tensor:
        device = self.lvs.device
        dtype = self.lvs.dtype
        return torch.tensor([1.0, self.noise_epsilon], device=device, dtype=dtype)


# ---------------- 1) custom FaceVAE ----------------  
class FaceVAE_ts(nn.Module):

    def __init__(
        self,
        x_dim: int,
        theta_dim: int,
        encoder_hidden_dims: Iterable[int],
        decoder_hidden_dims: Iterable[int],
        *,
        identity: bool = False,
        min_std: float = 1e-3,
        recon_std: float = 1.0,
    ) -> None:
        super().__init__()
        self.identity = identity
        self.x_dim = x_dim
        self.theta_dim = theta_dim
        self.min_std = min_std
        self.K = x_dim

        sigma = torch.tensor(float(recon_std), dtype=torch.float32)
        self.register_buffer("sigma_y", sigma)
        self.register_buffer("vy", sigma ** 2)

        if identity and x_dim != theta_dim:
            raise ValueError("identity VAE requires x_dim == theta_dim")

        if identity:
            self.encoder_net = nn.Identity()
            self.decoder_net = nn.Identity()
            self._dummy = nn.Parameter(torch.zeros(1))
        else:
            self.encoder_net = self._make_mlp(x_dim, encoder_hidden_dims, 2 * theta_dim)
            self.decoder_net = self._make_mlp(theta_dim, decoder_hidden_dims, x_dim)

    @staticmethod
    def _make_mlp(input_dim: int, hidden_dims: Iterable[int], output_dim: int) -> nn.Sequential:
        layers: list[nn.Module] = []
        prev = input_dim
        for hidden in hidden_dims:
            layers.append(nn.Linear(prev, hidden))
            prev = hidden
        layers.append(nn.Linear(prev, output_dim))
        return nn.Sequential(*layers)

    def _reshape_input(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, ...]]:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        if x.dim() < 2:
            raise ValueError(f"Unsupported input dim: {x.dim()}")
        leading = x.shape[:-1]
        x_flat = x.reshape(-1, x.shape[-1])
        return x_flat, leading

    def encode(self, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        y_flat, leading_shape = self._reshape_input(y)
        if self.identity:
            mu = y_flat
            std = torch.full_like(mu, self.min_std)
        else:
            stats = self.encoder_net(y_flat)
            mu, raw_std = stats.split(self.theta_dim, dim=-1)
            std = F.softplus(raw_std) + self.min_std
        mu = mu.view(*leading_shape, self.theta_dim)
        std = std.view(*leading_shape, self.theta_dim)
        return mu, std

    def decode(self, theta: torch.Tensor) -> torch.Tensor:
        original_shape = theta.shape
        theta_flat = theta.view(-1, original_shape[-1])
        if self.identity:
            recon = theta_flat
        else:
            recon = self.decoder_net(theta_flat)
        return recon.view(*original_shape[:-1], self.x_dim)

    def nll(self, x: torch.Tensor, xr: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.dim() == xr.dim() - 1:
            x = x.unsqueeze(1)
        diff = (xr - x).view(x.shape[0], -1)
        mse = (diff ** 2).mean(1, keepdim=True)
        nll = mse / (2 * self.vy) + 0.5 * torch.log(self.vy)
        return nll, mse

    def forward(self, x: torch.Tensor, eps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        zm, zs = self.encode(x)
        z = zm + eps * zs
        xr = self.decode(z)
        nll, mse = self.nll(x, xr)
        kld = -0.5 * (1 + 2 * torch.log(zs) - zm ** 2 - zs ** 2).sum(1, keepdim=True) / self.K
        elbo = nll + kld
        return elbo, mse, nll, kld



# ---------------- 2) custom Vmodel ----------------  
class Vmodel_ts(nn.Module):

    @staticmethod
    def _stable_cholesky(matrix: torch.Tensor, eye: torch.Tensor, jitter: float = 1e-4) -> torch.Tensor:
        diag_mean = matrix.diagonal().abs().mean()
        scale = torch.clamp(diag_mean, min=1.0)
        adj_jitter = float(jitter) * scale
        adjusted = (matrix + adj_jitter * eye).double()
        try:
            chol = torch.linalg.cholesky(adjusted).to(matrix.dtype)
            return chol
        except RuntimeError as err:
            eigvals_raw = torch.linalg.eigvalsh(matrix.double()).cpu()
            eigvals_adj = torch.linalg.eigvalsh(adjusted).cpu()
            step = 10
            max_samples = 30

            def _format_entries(vals):
                entries = []
                for k in range(max_samples):
                    idx = k * step
                    if idx >= vals.numel():
                        break
                    entries.append((idx + 1, float(vals[idx].item())))
                return entries

            raw_entries = _format_entries(eigvals_raw)
            adj_entries = _format_entries(eigvals_adj)
            if raw_entries:
                msg = " | ".join(f"{rank}th:{val:.6e}" for rank, val in raw_entries)
                print(f"[EIGVAL raw] step{step}: {msg}")
            if adj_entries:
                msg = " | ".join(f"{rank}th:{val:.6e}" for rank, val in adj_entries)
                print(f"[EIGVAL adj] step{step}: {msg}")
            print(diag_mean)
            raise err

    def __init__(
        self,
        length_scale: float,
        sigma_f: float,
        alpha: float,
        v: float,
        T: int,
    ) -> None:
        super().__init__()
        self.T = T
        self.raw_length_scale = nn.Parameter(torch.log(torch.tensor(float(length_scale))))
        self.raw_sigma_f = nn.Parameter(torch.log(torch.tensor(float(sigma_f))))
        self.raw_alpha = nn.Parameter(torch.log(torch.tensor(float(alpha + 1e-6))))
        self.raw_v = nn.Parameter(torch.log(torch.tensor(float(v))))
        tp = torch.arange(T, dtype=torch.float32)
        self.register_buffer("time_points", tp)

    def _kernel(self) -> torch.Tensor:
        tp = self.time_points
        diff = tp[:, None] - tp[None, :]
        ls = torch.exp(self.raw_length_scale) + 1e-6
        base = torch.exp(-0.5 * (diff ** 2) / (ls ** 2))
        sigma_f = torch.exp(self.raw_sigma_f)
        v = torch.exp(self.raw_v)
        kernel = (sigma_f ** 2) * base + v
        return kernel

    def kernel_with_alpha(self) -> torch.Tensor:
        kernel = self._kernel()
        alpha = torch.exp(self.raw_alpha)
        eye = torch.eye(self.T, device=kernel.device, dtype=kernel.dtype)
        return kernel + alpha * eye

    def forward(self, d: torch.Tensor, w: torch.Tensor = None) -> torch.Tensor:
        kernel = self.kernel_with_alpha()
        eye = torch.eye(self.T, device=kernel.device, dtype=kernel.dtype)
        chol = self._stable_cholesky(kernel, eye)
        idx = d.long()
        if idx.dim() > 1:
            idx = idx.squeeze(-1)
        return chol.index_select(0, idx)



# ---------------- 3) GPPVAE for TS ----------------  
class GPPVAE_ts(Model, nn.Module):

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.typ = "learned"

        cfg = config.copy()
        vae_cfg = cfg.get("vae").copy()
        kernel_cfg = cfg.get("kernel").copy()
        optim_cfg = cfg.get("optim", {})

        self.vae = FaceVAE_ts(**vae_cfg)
        self.gp = GP_ts(n_rand_effs=1, vsum2one=True)
        self.vm = Vmodel_ts(**kernel_cfg)
        self.vae_lr = float(optim_cfg.get("vae_lr", 1e-3))
        self.gp_lr = float(optim_cfg.get("gp_lr", 1e-3))

        sigma_y = torch.tensor(float(vae_cfg["recon_std"]), dtype=torch.float32)
        self.register_buffer("sigma_y", sigma_y)
        self.posterior_jitter = 1e-6


        self.x_dim, self.theta_dim = vae_cfg["x_dim"], vae_cfg["theta_dim"]
        
        TRAIN_GPPVAE.vae_cfg = {"zdim": self.theta_dim}
    
    def fit_epoch(
        self,
        ordered_loader,
        shuffled_loader,
        Dt,
        Wt,
        vae_optimizer: torch.optim.Optimizer,
        gp_optimizer: torch.optim.Optimizer,
        beta: float = 1.0
    ):

        Zm, Zs = TRAIN_GPPVAE.encode_Y(self.vae, ordered_loader)

        if torch.distributed.is_initialized() is False:
            with torch.no_grad():
                # recover first sequence from current training subset
                dataset = ordered_loader.dataset

                ls = torch.exp(self.vm.raw_length_scale).item()
                sf = torch.exp(self.vm.raw_sigma_f).item()
                alpha = torch.exp(self.vm.raw_alpha).item()
                vv = torch.exp(self.vm.raw_v).item()
                print(f"kernel ls {ls:.4f} sigma_f {sf:.4f} alpha {alpha:.4f} v {vv:.4f}")

        eps = torch.randn_like(Zs)
        Z = Zm + eps * Zs

        Vs = [self.vm(Dt)]
        with torch.no_grad():
            gp_nll_exact = self.gp.nll(Z, Vs)
            gp_nll_exact_val = float(gp_nll_exact.mean().cpu().item()) / self.vae.K

        Zb, Vbs, vbs, gp_nll = self.gp.taylor_coeff(Z, Vs)

        stats = TRAIN_GPPVAE.backprop_and_update(
            self.vae,
            self.gp,
            self.vm,
            shuffled_loader,
            Dt,
            Wt,
            eps,
            Zb,
            Vbs,
            vbs,
            vae_optimizer,
            gp_optimizer,
        )

        recon = stats.get("recon_term", 0.0)
        pen = stats.get("pen_term", 0.0)
        gp_loss = float(gp_nll.mean().detach().cpu()) / self.vae.K
        if torch.distributed.is_initialized() is False:
            print(f"gp nll exact {gp_nll_exact_val:.6f} | taylor {gp_loss:.6f}")

        device = self.sigma_y.device
        losses = {
            "nll_loss": torch.tensor(recon, dtype=torch.float32, device=device),
            "gp_loss": torch.tensor(gp_loss, dtype=torch.float32, device=device),
            "pen_loss": torch.tensor(pen, dtype=torch.float32, device=device),
            "kld_loss": torch.tensor(pen+gp_loss, dtype=torch.float32, device=device)
        }
        losses["total_loss"] = losses["nll_loss"] + losses["kld_loss"]
        gp_params = {
            "length_scale": float(torch.exp(self.vm.raw_length_scale).detach().cpu().item()),
            "sigma_f": float(torch.exp(self.vm.raw_sigma_f).detach().cpu().item()),
            "alpha": float(torch.exp(self.vm.raw_alpha).detach().cpu().item()),
            "v": float(torch.exp(self.vm.raw_v).detach().cpu().item()),
        }
        gp_vs = self.gp.get_vs().detach().cpu().tolist()
        loss_payload = {k: float(v.detach().cpu().item()) for k, v in losses.items()}
        log_payload = {
            "gp_params": gp_params,
            "gp_weights": gp_vs,
            "gp_nll_exact": gp_nll_exact_val,
            "gp_nll_taylor": gp_loss,
            "vae_recon_term": float(recon),
            "vae_pen_term": float(pen),
            "losses": loss_payload,
        }
        return losses, log_payload

    @torch.no_grad()
    def posterior(self, y_given, T: int, N: int, mask=None, verbose: int = 0):

        # set data
        device = next(self.parameters()).device
        y_tensor = torch.as_tensor(y_given, dtype=torch.float32, device=device)
        while y_tensor.dim() > 2 and 1 in y_tensor.shape:
            y_tensor = y_tensor.squeeze()
        if y_tensor.dim() == 0:     y_tensor = y_tensor.view(1, 1)
        elif y_tensor.dim() == 1:   y_tensor = y_tensor.unsqueeze(-1)
        elif y_tensor.dim() > 2:    raise ValueError(f"Expected (T_obs, D), got {y_tensor.shape}")

        if mask is None:
            obs_idx = torch.arange(min(y_tensor.size(0), T), device=device, dtype=torch.long)
            y_obs = y_tensor[: obs_idx.numel()]
        else:
            mask_tensor = torch.as_tensor(mask, device=device)
            obs_idx = (
                torch.where(mask_tensor)[0]
                if mask_tensor.dtype == torch.bool
                else mask_tensor.long()
            )
            if y_tensor.size(0) == obs_idx.numel():         y_obs = y_tensor
            elif mask_tensor.numel() == y_tensor.size(0):   y_obs = y_tensor.index_select(0, obs_idx)
            else:   raise ValueError("Observed values and mask size mismatch")

        # compute posterior
        kernel = self.vm._kernel()
        if kernel.size(0) != T: raise ValueError(f"Kernel length {kernel.size(0)} != requested T {T}")

        jitter = self.posterior_jitter
        eye_T = torch.eye(T, device=device, dtype=kernel.dtype)
        alpha_val = getattr(self.vm, "alpha", None)
        alpha_term = alpha_val.to(device=device, dtype=kernel.dtype) if alpha_val is not None else torch.tensor(0.0, device=device, dtype=kernel.dtype)
        base_kernel = kernel + alpha_term * eye_T

        if obs_idx.numel() == 0:
            theta_mean = torch.zeros(T, self.theta_dim, device=device, dtype=kernel.dtype)
            theta_cov = base_kernel.unsqueeze(0).expand(self.theta_dim, T, T).clone()
        else:
            # 1. q(θ_t | Y_t) = N( μ(Y_t), σ(Y_t) )
            mu_obs, std_obs = self.vae.encode(y_obs) 
            mu_obs, std_obs = mu_obs.to(device), std_obs.to(device)

            # 2. p(θ_1:T | θ_obs)
            eye_obs = torch.eye(obs_idx.numel(), device=device, dtype=kernel.dtype)
            K_MM = kernel.index_select(0, obs_idx).index_select(1, obs_idx) + alpha_term * eye_obs
            K_TM = kernel.index_select(1, obs_idx)
            theta_mean_list = []
            theta_cov_list = []
            def _chol_obs(mat):
                return Vmodel_ts._stable_cholesky(mat, eye_obs)

            for d in range(self.theta_dim):
                noise = torch.diag(std_obs[:, d].pow(2))
                chol = _chol_obs(K_MM + noise)
                alpha = torch.cholesky_solve(mu_obs[:, d].unsqueeze(-1), chol)
                mean_d = K_TM @ alpha
                solve = torch.cholesky_solve(K_TM.transpose(0, 1), chol)
                cov_d = base_kernel - K_TM @ solve
                cov_d = 0.5 * (cov_d + cov_d.transpose(0, 1))
                theta_mean_list.append(mean_d.squeeze(-1))
                theta_cov_list.append(cov_d)
            theta_mean = torch.stack(theta_mean_list, dim=1)
            theta_cov = torch.stack(theta_cov_list, dim=0)

        theta_samples = torch.zeros(N, T, self.theta_dim, device=device, dtype=kernel.dtype)
        for d in range(self.theta_dim):
            chol = Vmodel_ts._stable_cholesky(theta_cov[d], eye_T)
            eps = torch.randn(N, T, device=device, dtype=kernel.dtype)
            theta_samples[:, :, d] = theta_mean[:, d] + eps @ chol.transpose(0, 1)

        sigma = self.sigma_y.to(device)
        flat_theta = theta_samples.view(-1, self.theta_dim)
        mu_samples = self.vae.decode(flat_theta).view(N, T, self.x_dim)
        mu_mean = mu_samples.mean(dim=0)
        mu_std = mu_samples.std(dim=0, unbiased=False)

        y_samples = mu_samples + sigma * torch.randn_like(mu_samples)
        total_std = torch.sqrt(mu_std ** 2 + sigma ** 2)

        diag = torch.stack(
            [torch.diagonal(cov, dim1=-2, dim2=-1) for cov in theta_cov], dim=1
        ).transpose(0, 1)
        theta_std = torch.sqrt(torch.clamp(diag, min=1e-9))

        return {
            "z_samples": mu_samples.cpu().numpy(),
            "z_mean": mu_mean.cpu().numpy(),
            "z_std": mu_std.cpu().numpy(),
            "x_samples": y_samples.cpu().numpy(),
            "mean_samples": mu_mean.cpu().numpy(),
            "var_samples": total_std.cpu().numpy()
        }

    def sample_z_t(self, y_obs, target_t: int, mask=None, n_samples: int = 1) -> torch.Tensor:
        if mask is None:
            obs_prefix = y_obs[: target_t + 1]
        else:
            obs_prefix = y_obs
        post = self.posterior(obs_prefix, T=target_t + 1, N=n_samples, mask=mask)
        return torch.from_numpy(post["z_samples"][:, target_t]).to(torch.float32)
