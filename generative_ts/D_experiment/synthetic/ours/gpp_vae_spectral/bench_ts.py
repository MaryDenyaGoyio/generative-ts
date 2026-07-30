import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from generative_ts.B_pipeline.bandit.thompson_sampling import thompson_sampling
from generative_ts.A_model.models.gpp_vae import GPP_VAE_ts


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark GPP_VAE Thompson sampling slow vs fast path.")
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--num-instances", type=int, default=64)
    ap.add_argument("--n-reps", type=int, default=1)
    ap.add_argument("--n-samples", type=int, default=1)
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    ds = Path(cfg["dataset_path"])
    y_all = np.load(ds / "outcome_Y.npy").astype(np.float32)
    theta_all = np.load(ds / "latent_theta.npy").astype(np.float32)
    n = min(int(args.num_instances), y_all.shape[0])
    rewards = y_all[:n, None, :, :]
    latent = theta_all[:n, None, :, :]

    print(f"sys_executable={sys.executable}")
    print(f"torch_version={torch.__version__}")
    print(f"cuda_available={torch.cuda.is_available()} cuda_count={torch.cuda.device_count()} cuda_build={torch.version.cuda}")
    print(f"dataset={ds}")
    print(f"num_instances={n}")
    print(f"shape_rewards={rewards.shape}")

    model = GPP_VAE_ts(cfg["model"]).to(torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    slow = []
    for _ in range(int(args.n_reps)):
        slow.append(
            thompson_sampling(
                model,
                rewards,
                latent,
                n_samples=int(args.n_samples),
                fixed_arm_value=np.zeros((n,), dtype=np.float32),
                use_gpu=False,
            )
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.perf_counter()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t2 = time.perf_counter()
    fast = thompson_sampling(
        model,
        np.repeat(rewards, int(args.n_reps), axis=0) if int(args.n_reps) > 1 else rewards,
        np.repeat(latent, int(args.n_reps), axis=0) if int(args.n_reps) > 1 else latent,
        n_samples=int(args.n_samples),
        fixed_arm_value=np.zeros((n * int(args.n_reps),), dtype=np.float32) if int(args.n_reps) > 1 else np.zeros((n,), dtype=np.float32),
        use_gpu=True,
        strict_gpu=torch.cuda.is_available(),
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t3 = time.perf_counter()

    print(f"slow_elapsed={t1 - t0:.6f}")
    print(f"fast_elapsed={t3 - t2:.6f}")
    print(f"slow_a_shape={np.asarray(slow[0]['a_pi']).shape}")
    print(f"fast_a_shape={np.asarray(fast['a_pi']).shape}")


if __name__ == "__main__":
    main()
