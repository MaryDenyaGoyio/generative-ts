import math
import numpy as np

import torch
import torch.nn as nn

from generative_ts.infrastructure.external import require_external_repository
from ..base import BanditPosteriorModel

require_external_repository("VariationalRecurrentNeuralNetwork")
from VariationalRecurrentNeuralNetwork.model import VRNN

class VRNN_ts(VRNN, BanditPosteriorModel):

    def __init__(self, x_dim, z_dim, h_dim, n_layers, std_Y, lmbd=0, lr_std=False, verbose=0):
        if int(x_dim) != int(z_dim):
            raise ValueError(
                "VRNN_ts uses the identity decoder p(x_t | z_t), "
                f"so x_dim must equal z_dim; got {x_dim} and {z_dim}"
            )
        if float(std_Y) <= 0:
            raise ValueError(f"std_Y must be positive, got {std_Y}")
        super().__init__(x_dim=x_dim, h_dim=h_dim, z_dim=z_dim, n_layers=n_layers)

        self.lmbd = float(lmbd)
        log_std_y = torch.tensor(float(std_Y), dtype=torch.float32).log()
        if lr_std:
            self.log_std_y = nn.Parameter(log_std_y)
        else:
            self.register_buffer("log_std_y", log_std_y)
        self.verbose = int(verbose)
        self.typ = "learned"
    

    def _reparameterized_sample(self, mean, std):
        eps = torch.empty_like(std).normal_()
        return eps.mul(std).add_(mean)


    def forward(self, x):
        kld_loss, nll_loss, ent_loss = 0, 0, 0
        
        h = torch.zeros(self.n_layers, x.size(1), self.h_dim, device=x.device)
        for t in range(x.size(0)):
            phi_x_t = self.phi_x(x[t])
            
            # encoder q( z_t | x_t, h_t-1 )
            enc_t = self.enc(torch.cat([phi_x_t, h[-1]], 1))
            enc_mean_t = self.enc_mean(enc_t)
            enc_std_t = self.enc_std(enc_t)
            
            # prior p( z_t | h_t-1 )
            prior_t = self.prior(h[-1])
            prior_mean_t = self.prior_mean(prior_t)
            prior_std_t = self.prior_std(prior_t)
            
            z_t = self._reparameterized_sample(enc_mean_t, enc_std_t)
            phi_z_t = self.phi_z(z_t)
            
            # decoder p( x_t | z_t, h_t-1 ) = N(z_t, std_Y^2)
            dec_mean_t = z_t 
            dec_std_t = torch.ones_like(dec_mean_t) * torch.exp(self.log_std_y)
            
            # recurrence h_t = f(h_t-1, z_t, x_t)
            _, h = self.rnn(torch.cat([phi_x_t, phi_z_t], 1).unsqueeze(0), h)
            
            # losses
            kld_loss += self._kld_gauss(enc_mean_t, enc_std_t, prior_mean_t, prior_std_t)
            nll_loss += self._nll_gauss(dec_mean_t, dec_std_t, x[t])
            ent_loss += self.lmbd * self._entropy_gauss(prior_std_t)
            
        return {
            'kld_loss': kld_loss,
            'nll_loss': nll_loss, 
            'ent_loss': ent_loss
        }
    



    def posterior(self, x_given, T, N, mask=None, verbose=0, alpha=1.0):

        device = x_given.device

        # set Mask
        if mask is None:
            # wo Mask
            T_0 = x_given.size(0)
            M_set = set(range(T_0))
            obs_dict = {t: x_given[t] for t in range(T_0)}
        else:
            # with Mask
            mask_arr = np.asarray(mask)
            M_idx = np.where(mask_arr)[0] if mask_arr.dtype == bool else mask_arr
            M_set = set(M_idx.tolist())
            obs_dict = {t: x_given[i] for i, t in enumerate(M_idx)}
            T_0 = None

        with torch.no_grad():
            means_batch = torch.zeros(N, T, self.x_dim, device=device)
            stds_batch = torch.zeros(N, T, self.x_dim, device=device)
            samples_batch = torch.zeros(N, T, self.x_dim, device=device)

            means_z_batch = torch.zeros(N, T, self.x_dim, device=device)
            stds_z_batch = torch.zeros(N, T, self.x_dim, device=device)
            samples_z_batch = torch.zeros(N, T, self.x_dim, device=device)

            # h_0 = 0
            h_batch = torch.zeros(self.n_layers, N, self.h_dim, device=device)

            for t in range(T):

                if t in M_set:
                    # Observed: q(z_t | x_t, h_{t-1})
                    x_t = obs_dict[t]
                    if x_t.dim() == 0:  # scalar
                        x_t = x_t.unsqueeze(0).unsqueeze(0).repeat(N, 1)  # (N, 1)
                    elif x_t.dim() == 1:  # (D,)
                        x_t = x_t.unsqueeze(0).repeat(N, 1)  # (N, D)
                    elif x_t.dim() == 2:  # (1, D)
                        x_t = x_t.repeat(N, 1)  # (N, D)
                    else:   x_t = x_t.unsqueeze(0).repeat(N, 1)  # fallback

                    phi_x_t = self.phi_x(x_t)
                    enc_t = self.enc(torch.cat([phi_x_t, h_batch[-1]], 1))
                    enc_mean_t = self.enc_mean(enc_t)
                    enc_std_t = self.enc_std(enc_t)

                    enc_std_eff_t = enc_std_t * float(alpha)
                    z_t = self._reparameterized_sample(enc_mean_t, enc_std_eff_t)

                    # p( x_t | z_t, h_t-1 ) = N(z_t, (σ_Y)^2)
                    x_mean = z_t  # (N, x_dim)
                    x_std = torch.ones_like(x_mean) * torch.exp(self.log_std_y)
                    x_sample = self._reparameterized_sample(x_mean, x_std)

                else:
                    # Missing: p(z_t | h_{t-1})
                    prior_t = self.prior(h_batch[-1])
                    prior_mean_t = self.prior_mean(prior_t)
                    prior_std_t = self.prior_std(prior_t)

                    z_t = self._reparameterized_sample(prior_mean_t, prior_std_t)

                    # p( x_t | z_t, h_t-1 ) = N(z_t, (σ_Y)^2)
                    x_mean = z_t
                    x_std = torch.ones_like(x_mean) * torch.exp(self.log_std_y)
                    x_sample = self._reparameterized_sample(x_mean, x_std)

                    phi_x_t = self.phi_x(x_sample)

                    enc_mean_t = prior_mean_t
                    enc_std_eff_t = prior_std_t

                # h_t = f(h_t-1, z_t, x_t)
                phi_z_t = self.phi_z(z_t)
                h_combined = torch.cat([phi_x_t, phi_z_t], 1)
                _, h_batch = self.rnn(h_combined.unsqueeze(0), h_batch)


                # Save
                samples_batch[:, t] = x_sample
                means_batch[:, t] = x_mean
                stds_batch[:, t] = x_std

                samples_z_batch[:, t] = z_t
                means_z_batch[:, t] = enc_mean_t
                stds_z_batch[:, t] = enc_std_eff_t

            # Convert
            means_np = means_batch.cpu().numpy()  # (N, T, D)
            stds_np = stds_batch.cpu().numpy()
            y_samples = samples_batch.cpu().numpy()

            means_z_np = means_z_batch.cpu().numpy()  # (N, T, D)
            stds_z_np = stds_z_batch.cpu().numpy()
            z_samples = samples_z_batch.cpu().numpy()

            mean_y_samples = means_np.mean(axis=0)  # (T, D)
            var_alea = (stds_np ** 2).mean(axis=0)
            var_epis = means_np.var(axis=0)
            var_y_samples = np.sqrt(var_alea + var_epis)

            mean_z_samples = means_z_np.mean(axis=0)  # (T, D)
            var_z_alea = (stds_z_np ** 2).mean(axis=0)
            var_z_epis = means_z_np.var(axis=0)
            var_z_samples = np.sqrt(var_z_alea + var_z_epis)

            return {
                'mean_samples': mean_y_samples,
                'var_samples': var_y_samples,
                'x_samples': y_samples,
                'mu_samples': means_np,
                'mu_std': means_np.std(axis=0, ddof=0),
                'x_sigma': stds_np.mean(axis=0),

                'z_mean': mean_z_samples,
                'z_std': var_z_samples,
                'z_samples': z_samples
            }



    def sample_z_t(self, x_obs, t_now, mask=None, n_samples=1, alpha=1.0):

        device = next(self.parameters()).device

        if x_obs is None:   x_obs = torch.empty(0, self.x_dim, device=device)
        else:
            x_obs = x_obs.to(device)
            if x_obs.dim() == 1:    x_obs = x_obs.unsqueeze(0)

        # set Mask
        if mask is None:
            mask_arr = list(range(x_obs.size(0)))
        else:
            mask_arr = list(np.asarray(mask).astype(int))

        obs_dict = {int(t): x_obs[i] for i, t in enumerate(mask_arr)}
        mask_set = set(mask_arr)

        # h_0 = 0
        h = torch.zeros(self.n_layers, n_samples, self.h_dim, device=device)

        for t in range(t_now + 1):

            if t in mask_set:
                # Observed: q(z_t | x_t, h_{t-1})
                x_t = obs_dict[t]
                if x_t.dim() == 0:
                    x_t = x_t.view(1, 1)
                elif x_t.dim() == 1:
                    x_t = x_t.unsqueeze(0)
                x_rep = x_t.repeat(n_samples, 1)

                phi_x_t = self.phi_x(x_rep)
                enc_t = self.enc(torch.cat([phi_x_t, h[-1]], 1))
                enc_mean_t = self.enc_mean(enc_t)
                enc_std_t = self.enc_std(enc_t)

                mu_t, sigma_t = enc_mean_t, enc_std_t * float(alpha)
                z_t = self._reparameterized_sample(mu_t, sigma_t)

            else:
                # Missing: p(z_t | h_{t-1})
                prior_t = self.prior(h[-1])
                prior_mean_t = self.prior_mean(prior_t)
                prior_std_t = self.prior_std(prior_t)

                mu_t, sigma_t = prior_mean_t, prior_std_t
                z_t = self._reparameterized_sample(mu_t, sigma_t)

                # p( x_t | z_t, h_t-1 ) = N(z_t, (σ_Y)^2)
                x_mean = z_t
                x_std = torch.ones_like(x_mean) * torch.exp(self.log_std_y)
                x_rep = self._reparameterized_sample(x_mean, x_std)

                phi_x_t = self.phi_x(x_rep)

            # h_t = f(h_t-1, z_t, x_t)
            phi_z_t = self.phi_z(z_t)
            _, h = self.rnn(torch.cat([phi_x_t, phi_z_t], 1).unsqueeze(0), h)


            if t == t_now:
                return {
                    "z": z_t.detach().cpu(),
                    "mu": mu_t.detach().cpu(),
                    "sigma": sigma_t.detach().cpu(),
                }

    def _entropy_gauss(self, std):
        return 0.5 * torch.log(2 * math.pi * math.e * std.pow(2)).sum()
    
    def _nll_gauss(self, mean, std, x):
        EPS = torch.tensor(torch.finfo(std.dtype).eps, device=std.device, dtype=std.dtype)
        pi = torch.tensor(torch.pi, device=std.device, dtype=std.dtype)
        return torch.sum(torch.log(std + EPS) + torch.log(2*pi)/2 + (x - mean).pow(2)/(2*std.pow(2)))
