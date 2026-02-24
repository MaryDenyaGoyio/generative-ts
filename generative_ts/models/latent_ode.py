import numpy as np
import torch
import torch.nn as nn
from torch.distributions.normal import Normal
from torch.distributions import kl_divergence
import sys
import os
from pathlib import Path

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Add latent_ode to path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
latent_ode_path = os.path.join(project_root, 'latent_ode')
if latent_ode_path not in sys.path:
    sys.path.append(latent_ode_path)

sys.path.append(str(Path(__file__).parent.parent))
from models.base import Model

# Import the original LatentODE implementation
from latent_ode.lib.latent_ode import LatentODE
from latent_ode.lib.create_latent_ode_model import create_LatentODE_model


def create_LatentODE_ts_model(args, input_dim, z0_prior, obsrv_std, device,
                             classif_per_tp=False, n_labels=1):
    """
    Custom create function that uses identity decoder for p(x_t | z_t) = N(z_t, std_Y^2).
    Simply calls the original function and replaces the decoder.
    """
    # Use the actual input_dim from the data
    # For 1D time series data (like our AR1 dataset), input_dim should be 1
    # This gives enc_input_dim = 1 * 2 = 2, and GRU input = 20*2 + 2 = 42
    adjusted_input_dim = input_dim  # Use the actual input dimension
    model = create_LatentODE_model(
        args=args,
        input_dim=adjusted_input_dim,
        z0_prior=z0_prior,
        obsrv_std=obsrv_std,
        device=device,
        classif_per_tp=classif_per_tp,
        n_labels=n_labels
    )

    # Replace decoder with identity mapping for p(x_t | z_t) = N(z_t, std_Y^2)
    model.decoder = nn.Identity().to(device)

    return model


class LatentODE_ts(LatentODE, Model):
    """
    LatentODE for time series with custom decoder p(x_t | z_t) = N(z_t, std_Y^2).
    Inherits from original LatentODE and overrides decoder behavior.
    """

    def __init__(self, config):
        # Extract parameters from config
        self.x_dim = getattr(config, 'x_dim', 1)
        self.z_dim = getattr(config, 'z_dim', 2)
        # Use config's std_Y if available, otherwise default to 0.1
        std_y = getattr(config, 'std_Y', 0.1)
        self.log_obsrv_std = nn.Parameter(torch.log(torch.tensor(std_y)))

        # LatentODE specific params
        rec_dims = getattr(config, 'rec_dims', 20)
        rec_layers = getattr(config, 'rec_layers', 1)
        gen_layers = getattr(config, 'gen_layers', 1)
        units = getattr(config, 'units', 100)
        gru_units = getattr(config, 'gru_units', 100)
        z0_encoder = getattr(config, 'z0_encoder', "odernn")

        # Create args object (same pattern as original)
        class Args:
            def __init__(self, z_dim):
                self.latents = z_dim
                self.rec_dims = rec_dims
                self.rec_layers = rec_layers
                self.gen_layers = gen_layers
                self.units = units
                self.gru_units = gru_units
                self.z0_encoder = z0_encoder
                self.poisson = False
                self.classif = False
                self.linear_classif = False
                self.dataset = None  # Add dataset attribute

        args = Args(self.z_dim)

        # Create z0 prior
        z0_prior = Normal(torch.zeros(self.z_dim).to(DEVICE), torch.ones(self.z_dim).to(DEVICE))

        # Use our custom create function that returns a LatentODE_ts instance
        model = create_LatentODE_ts_model(
            args=args,
            input_dim=self.x_dim,
            z0_prior=z0_prior,
            obsrv_std=0.1, # This value is now ignored, as we use self.log_obsrv_std
            device=DEVICE,
            classif_per_tp=False,
            n_labels=1
        )

        # Initialize parent class with the created components
        super().__init__(
            input_dim=model.input_dim,
            latent_dim=model.latent_dim,
            encoder_z0=model.encoder_z0,
            decoder=model.decoder,
            diffeq_solver=model.diffeq_solver,
            z0_prior=model.z0_prior,
            device=model.device,
            obsrv_std=model.obsrv_std,
            use_binary_classif=model.use_binary_classif,
            use_poisson_proc=model.use_poisson_proc,
            linear_classifier=model.linear_classifier,
            classif_per_tp=model.classif_per_tp,
            n_labels=model.n_labels,
            train_classif_w_reconstr=model.train_classif_w_reconstr
        )
        self.typ = 'learned'

    def get_gaussian_likelihood(self, truth, pred_y, mask=None):
        obsrv_std = torch.exp(self.log_obsrv_std)
        
        # Dimensions
        n_traj_samples, n_batch, n_timepoints, n_dims = pred_y.size()
        
        # Reshape truth to match pred_y
        truth = truth.unsqueeze(0).repeat(n_traj_samples, 1, 1, 1)
        
        # Gaussian likelihood
        dist = Normal(pred_y, obsrv_std)
        
        if mask is not None:
            mask = mask.unsqueeze(0).repeat(n_traj_samples, 1, 1, 1)
            log_pxz = dist.log_prob(truth) * mask
        else:
            log_pxz = dist.log_prob(truth)
            
        # Sum over dimensions and time
        log_pxz = log_pxz.sum(-1).sum(-1)
        
        return log_pxz

    # LatentODE doesn't use forward() method - it uses compute_all_losses() and posterior() instead

    def compute_all_losses(self, batch_dict, n_traj_samples=1, kl_coef=1.0):
        """
        Custom implementation that bypasses the parent's likelihood computation.
        """
        observed_data_with_mask = batch_dict["observed_data"]  # (B, T, 2*D)
        observed_tp = batch_dict["tp_to_predict"]
        if hasattr(observed_tp, 'to'):
            observed_tp = observed_tp.to(self.device)

        # Extract original data without mask for likelihood computation
        n_data_dims = observed_data_with_mask.size(-1) // 2
        observed_data_only = observed_data_with_mask[..., :n_data_dims]  # (B, T, D)

        # Get latent variables by encoding (uses data with mask)
        first_point_mu, first_point_std = self.encoder_z0(
            observed_data_with_mask, observed_tp,
            run_backwards=True)

        # Sample z0 using reparameterization trick
        means_z0 = first_point_mu.repeat(n_traj_samples, 1, 1)
        sigma_z0 = first_point_std.repeat(n_traj_samples, 1, 1)
        first_point_enc = means_z0 + sigma_z0 * torch.randn_like(sigma_z0)

        # KL divergence between encoder and prior
        kldiv_z0 = kl_divergence(Normal(first_point_mu, first_point_std), self.z0_prior)
        kldiv_z0 = torch.mean(kldiv_z0, (1,2))

        # Get latent trajectory using ODE
        sol_y = self.diffeq_solver(first_point_enc, observed_tp)

        # Custom likelihood: p(x_t | z_t) = N(z_t[:x_dim], std_Y^2)
        pred_y_sliced = sol_y[..., :self.x_dim]  # Take first x_dim dimensions

        # Compute likelihood using original data only
        likelihood = self.get_gaussian_likelihood(
            observed_data_only, pred_y_sliced, mask=batch_dict["observed_mask"]
        )

        # Total loss (negative ELBO)
        loss = -torch.mean(likelihood) + kl_coef * torch.mean(kldiv_z0)

        results = {
            "loss": loss,
            "likelihood": torch.mean(likelihood),
            "kl_first_p": torch.mean(kldiv_z0),
            "std_first_p": torch.mean(first_point_std),
            "mse": loss,  # placeholder
            "kl_loss": torch.mean(kldiv_z0),  # KL divergence component
            "nll_loss": -torch.mean(likelihood),  # Negative log-likelihood component
            "ce_loss": torch.tensor(0.0)  # placeholder (not used for LatentODE)
        }

        return results

    def posterior_sample(self, x_given, T):
        """
        Single trajectory sampling with custom decoder p(x_t | z_t) = N(z_t[:x_dim], std_Y^2)
        """
        if x_given.dim() == 3:
            x_given = x_given.squeeze(1)
        elif x_given.dim() == 1:
            x_given = x_given.unsqueeze(1)

        T_0 = x_given.shape[0]

        with torch.no_grad():
            # Prepare data with mask concatenated
            # LatentODE encoder expects data in format (n_traj, n_timepoints, n_dims)
            x_obs = x_given.unsqueeze(0).to(DEVICE)  # (1, T_0, x_dim)
            mask_obs = torch.ones_like(x_obs).to(DEVICE)  # (1, T_0, x_dim)
            x_obs_with_mask = torch.cat([x_obs, mask_obs], dim=-1)  # (1, T_0, 2*x_dim)

            time_obs = torch.linspace(0, float(T_0-1)/(T-1), T_0).to(DEVICE)
            time_full = torch.linspace(0, 1, T).to(DEVICE)

            # Encode initial state using data with mask
            first_point_mu, first_point_std = self.encoder_z0(
                x_obs_with_mask, time_obs, run_backwards=True)

            # Sample z0
            first_point_enc = first_point_mu + first_point_std * torch.randn_like(first_point_std)

            # Get latent trajectory using ODE
            sol_y = self.diffeq_solver(first_point_enc, time_full)

            # Extract predictions: take first x_dim dimensions
            pred_x = sol_y[..., :self.x_dim]  # (1, 1, T, x_dim)
            pred_x = pred_x.squeeze(0).squeeze(0)  # (T, x_dim)

            # Our custom decoder: p(x_t | z_t) = N(z_t[:x_dim], std_Y^2)
            means = pred_x.cpu().numpy()  # z_t[:x_dim] as mean
            stds = np.full_like(means, torch.exp(self.log_obsrv_std).item())  # fixed std_Y
            samples = np.random.normal(means, stds)

            # Use actual observations for conditioning phase
            if T_0 > 0:
                samples[:T_0] = x_given.cpu().numpy()

        return means, stds, samples

    def posterior_batch(self, x_given, T, N, verbose=2):
        """
        배치 처리된 LatentODE posterior sampling - 획기적 성능 개선
        """
        if x_given.dim() == 2 and x_given.shape[1] != 1:
            x_given = x_given.unsqueeze(1)

        T_0 = x_given.shape[0]

        with torch.no_grad():
            # 배치 데이터 준비: (N, T_0, x_dim)
            x_obs_batch = x_given.unsqueeze(0).repeat(N, 1, 1).to(DEVICE)
            mask_obs_batch = torch.ones_like(x_obs_batch).to(DEVICE)
            x_obs_with_mask_batch = torch.cat([x_obs_batch, mask_obs_batch], dim=-1)

            time_obs = torch.linspace(0, float(T_0-1)/(T-1), T_0).to(DEVICE)
            time_full = torch.linspace(0, 1, T).to(DEVICE)

            # 배치 인코딩: (N, z_dim)
            first_point_mu, first_point_std = self.encoder_z0(
                x_obs_with_mask_batch, time_obs, run_backwards=True)

            # 배치 z0 샘플링: (N, z_dim)
            noise_batch = torch.randn_like(first_point_std)
            first_point_enc_batch = first_point_mu + first_point_std * noise_batch

            # 배치 ODE 솔빙 - 각 샘플별로 처리 (ODE solver 배치 처리 한계)
            sol_y_batch = []
            for i in range(N):
                sol_y_i = self.diffeq_solver(first_point_enc_batch[i:i+1], time_full)
                sol_y_batch.append(sol_y_i.squeeze(0))  # (T, z_dim)

            # 배치 결과 스택: (N, T, z_dim)
            sol_y_batch = torch.stack(sol_y_batch)

            # 배치 디코딩 (identity decoder: x = z[:x_dim])
            x_dim = x_given.shape[-1]
            x_means_batch = sol_y_batch[:, :, :x_dim]  # (N, T, x_dim)

            # 배치 노이즈 추가
            x_stds_batch = torch.full_like(x_means_batch, self.std_Y)
            noise_batch = torch.randn_like(x_means_batch) * x_stds_batch
            x_samples_batch = x_means_batch + noise_batch

            # GPU→CPU 변환
            means_np = x_means_batch.cpu().numpy()  # (N, T, x_dim)
            stds_np = x_stds_batch.cpu().numpy()
            samples_np = x_samples_batch.cpu().numpy()

            # Vectorized 통계 계산
            mean_samples = means_np.mean(axis=0)  # (T, x_dim)
            var_alea = (stds_np ** 2).mean(axis=0)
            var_epis = means_np.var(axis=0)
            var_samples = np.sqrt(var_alea + var_epis)

            # Reconstruction 통계
            recon_samples = samples_np[:, :T_0, :]
            recon_mean = recon_samples.mean(axis=0)
            recon_std = recon_samples.std(axis=0)

            return {
                'mean_samples': mean_samples,
                'var_samples': var_samples,
                'x_samples': samples_np,
                'mu_samples': means_np,
                'mu_std': means_np.std(axis=0, ddof=0),
                'x_sigma': stds_np.mean(axis=0),
                'recon_mean': recon_mean,
                'recon_std': recon_std,
                'recon_samples': recon_samples
            }

    def posterior_sequential(self, x_given, T, N, verbose=2):
        """
        기존 순차 처리 방식 (fallback용)
        """
        if x_given.dim() == 2 and x_given.shape[1] != 1:
            x_given = x_given.unsqueeze(1)

        T_0 = x_given.shape[0]
        samples = []
        means = []
        stds = []

        for i in range(N):
            if i % 100 == 0 and verbose > 1:
                pass  # Remove noisy sampling output

            sample_mean, sample_std, sample_traj = self.posterior_sample(x_given, T)
            means.append(sample_mean)
            stds.append(sample_std)
            samples.append(sample_traj)

        # Convert to arrays and compute statistics
        means = np.stack(means)      # (N, T, x_dim)
        stds = np.stack(stds)        # (N, T, x_dim)
        samples = np.stack(samples)  # (N, T, x_dim)

        # Compute posterior statistics
        mean_samples = means.mean(axis=0)
        var_alea = (stds ** 2).mean(axis=0)
        var_epis = means.var(axis=0)
        var_samples = np.sqrt(var_alea + var_epis)

        # Reconstruction statistics
        recon_samples = samples[:, :T_0, :]
        recon_mean = np.mean(recon_samples, axis=0)
        recon_std = np.std(recon_samples, axis=0)

        return {
            'mean_samples': mean_samples,
            'var_samples': var_samples,
            'x_samples': samples,
            'mu_samples': means,
            'mu_std': means.std(axis=0, ddof=0),
            'x_sigma': stds.mean(axis=0),
            'recon_mean': recon_mean,
            'recon_std': recon_std,
            'recon_samples': recon_samples
        }

    def posterior_y(self, x_given, T, N, verbose=2):
        """
        Observation posterior: p(x_{1:T} | x_{1:t_0}) - 배치 처리 우선, 실패시 순차 처리
        """
        try:
            return self.posterior_batch(x_given, T, N, verbose)
        except Exception as e:
            if verbose > 0:
                print(f"LatentODE batch processing failed: {e}, using sequential fallback")
            return self.posterior_sequential(x_given, T, N, verbose)

    def posterior(self, x_given, T, N, mask=None, verbose=2):
        """
        Latent posterior with mask support
        """
        post = self.posterior_y(x_given, T, N, verbose)
        try:
            post.update(self.posterior_latent(x_given, T, N, verbose))
        except Exception:
            pass
        return post

    def posterior_latent(self, x_given, T, N, verbose=2):
        """
        Latent posterior: q(z_0 | x_{1:t_0}) -> z_{1:T}
        Returns latent state trajectory from posterior initial condition
        """
        T_0 = x_given.size(0)
        device = x_given.device

        # Prepare input with mask (LatentODE expects data+mask concatenated)
        x_data = x_given.unsqueeze(0).unsqueeze(-1)  # (1, T_0, 1)
        mask_data = torch.ones_like(x_data)  # (1, T_0, 1)
        x_with_mask = torch.cat([x_data, mask_data], dim=-1)  # (1, T_0, 2)
        time_points_obs = torch.linspace(0, 1, T_0, device=device)
        time_points_full = torch.linspace(0, T_0/T, T, device=device)  # Extend timeline

        z_samples = []
        z_means = []
        z_stds = []

        for n in range(N):
            # Infer initial latent state q(z_0 | x_{1:T_0})
            z0_mu, z0_std = self.encoder_z0(x_with_mask, time_points_obs, run_backwards=True)

            # Sample z_0 from posterior
            z0_sample = z0_mu + z0_std * torch.randn_like(z0_std)

            # Generate full trajectory z_{1:T} from z_0 via ODE
            sol_z = self.diffeq_solver(z0_sample, time_points_full)  # (1, 1, T, latent_dim)

            # Extract trajectory
            z_traj = sol_z[0, 0, :, :]  # (T, latent_dim)

            z_samples.append(z_traj.cpu().numpy())
            if n == 0:  # For mean/std computation
                z_means = z0_mu.expand(T, -1).cpu().numpy()  # Constant posterior mean
                z_stds = z0_std.expand(T, -1).cpu().numpy()  # Constant posterior std

        z_samples = np.stack(z_samples, axis=0)  # (N, T, latent_dim)

        # For 1D case, squeeze last dimension
        if z_samples.shape[-1] == 1:
            z_samples = z_samples.squeeze(-1)
            z_means = z_means.squeeze(-1) if z_means.ndim > 1 else z_means
            z_stds = z_stds.squeeze(-1) if z_stds.ndim > 1 else z_stds

        return {
            'z_samples': z_samples,
            'z_mean': z_means,
            'z_std': z_stds
        }
