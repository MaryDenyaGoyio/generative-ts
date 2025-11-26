"""
generative_ts/dataset/gp_samples_T300_tau10_v10_stdY1.0_sigmaf1 데이터를
단일 RBF 커널 GP로 바로 학습하는 최소 코드. (뀰임은 안다고 쓰자)
"""

import json
import math
from pathlib import Path

import numpy as np
import torch

torch.set_default_dtype(torch.float64)
DATA_DIR = Path("generative_ts/dataset/gp_samples_T300_tau10_v10_stdY1.0_sigmaf1")


def rbf(t1, t2, log_tau, log_sigma_f):
    diff = t1[:, None] - t2[None, :]
    tau, sigma_f = torch.exp(log_tau), torch.exp(log_sigma_f)
    return sigma_f**2 * torch.exp(-0.5 * diff**2 / tau**2)


def gp_nll(t, y, log_tau, log_sigma_f, log_sigma_n):
    K = rbf(t, t, log_tau, log_sigma_f)
    K = K + 1e-6 * torch.eye(len(t))
    L = torch.linalg.cholesky(K)
    alpha = torch.cholesky_solve(y[:, None], L)
    n = len(t)
    return (
        0.5 * y @ alpha.squeeze()
        + torch.sum(torch.log(torch.diag(L)))
        + 0.5 * n * math.log(2 * math.pi)
    )


def posterior(t_train, y_train, t_star, log_tau, log_sigma_f):
    K = rbf(t_train, t_train, log_tau, log_sigma_f) + 1e-6 * torch.eye(len(t_train))
    Ks = rbf(t_star, t_train, log_tau, log_sigma_f)
    L = torch.linalg.cholesky(K)
    alpha = torch.cholesky_solve(y_train[:, None], L)
    mean = Ks @ alpha
    v = torch.cholesky_solve(Ks.T, L)
    cov = rbf(t_star, t_star, log_tau, log_sigma_f) - Ks @ v
    std = torch.sqrt(torch.diag(cov).clamp_min(1e-9))
    return mean.squeeze(), std


def main():
    cfg = json.load(open(DATA_DIR / "config.json"))
    y = torch.from_numpy(np.load(DATA_DIR / "outcome_Y.npy")[0, :, 0])
    t = torch.arange(len(y))

    log_tau = torch.tensor(math.log(cfg["data"]["tau"]), requires_grad=True)
    log_sigma_f = torch.tensor(math.log(cfg["data"]["sigma_f"]), requires_grad=True)
    # 노이즈 항은 제거했으므로 최적화 변수에서 제외
    opt = torch.optim.Adam([log_tau, log_sigma_f], lr=5e-2)

    for step in range(201):
        opt.zero_grad()
        loss = gp_nll(t, y, log_tau, log_sigma_f, log_sigma_n=torch.tensor(-20.0))
        loss.backward()
        opt.step()
        if step % 50 == 0:
            print(
                f"{step:03d} NLL={loss.item():.2f} "
                f"tau={torch.exp(log_tau).item():.2f} "
                f"sigma_f={torch.exp(log_sigma_f).item():.2f}"
            )

    mean, std = posterior(t, y, t, log_tau, log_sigma_f)
    print(f"MSE: {torch.mean((mean - y) ** 2).item():.3f}")


if __name__ == "__main__":
    main()
