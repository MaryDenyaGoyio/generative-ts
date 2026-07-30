import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from generative_ts.A_model.models.gpp_vae import GPP_VAE_ts
from generative_ts.B_pipeline.training.utils import DEVICE, prepare_train_data


def _run_loop_mode(model: GPP_VAE_ts, y: torch.Tensor) -> dict[str, torch.Tensor]:
    device = y.device
    kernel = model.kernel()
    ent_term = (
        model.ent_lambda * model._prior_entropy(kernel)
        if model.ent_lambda != 0.0
        else torch.tensor(0.0, device=device)
    )
    mu_star, std_star = model.vae.encode(y)
    obs_idx = torch.arange(y.size(1), device=device, dtype=torch.long)
    batch_loss = torch.tensor(0.0, device=device)
    batch_recon = torch.tensor(0.0, device=device)
    batch_qstar = torch.tensor(0.0, device=device)
    batch_logz = torch.tensor(0.0, device=device)
    for b in range(y.size(0)):
        mu_obs = mu_star[b]
        std_obs = std_star[b]
        theta_mean, theta_cov = model._posterior_from_encoder(mu_obs, std_obs, obs_idx, kernel)
        theta_samples = model._sample_theta(theta_mean, theta_cov, model.train_samples)
        mu_samples = model.vae.decode(theta_samples)
        recon_log = model._log_likelihood(y[b], mu_samples)
        qstar_log = model._expected_log_qstar(theta_mean, theta_cov, mu_obs, std_obs)
        log_z = model._log_z(mu_obs, std_obs, kernel)
        batch_loss = batch_loss + (-(recon_log - qstar_log + log_z))
        batch_recon = batch_recon + (-recon_log)
        batch_qstar = batch_qstar + (-qstar_log)
        batch_logz = batch_logz + log_z

    batch_loss = batch_loss / y.size(0) + ent_term
    batch_recon = batch_recon / y.size(0)
    batch_qstar = batch_qstar / y.size(0)
    batch_logz = batch_logz / y.size(0)
    batch_kld = -batch_qstar - batch_logz
    return {
        "total_loss": batch_loss,
        "nll_loss": batch_recon,
        "kld_loss": batch_kld,
        "ent_loss": ent_term,
        "qstar_term": batch_qstar,
        "logz_term": batch_logz,
    }


def _time_mode(model: GPP_VAE_ts, loader, mode: str, epochs: int) -> tuple[float, dict[str, float]]:
    last = None
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for epoch in range(epochs):
        if mode == "vectorized":
            last = model.fit_epoch(loader, beta=1.0, debug_epoch=epoch)
            continue
        totals = None
        num_batches = 0
        for batch in loader:
            data = batch[0] if isinstance(batch, (tuple, list)) else batch
            y = data.to(DEVICE, non_blocking=True)
            if y.dim() == 2:
                y = y.unsqueeze(-1)
            out = _run_loop_mode(model, y)
            model.optimizer.zero_grad()
            out["total_loss"].backward()
            model.optimizer.step()
            model._sanitize_kernel_params()
            if totals is None:
                totals = {k: 0.0 for k in out}
            for k, v in out.items():
                totals[k] += float(v.detach().cpu().item())
            num_batches += 1
        last = {
            k: torch.tensor(v / max(1, num_batches), device=DEVICE, dtype=torch.float32)
            for k, v in (totals or {}).items()
        }
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    numeric = {} if last is None else {k: float(v.detach().cpu().item()) for k, v in last.items()}
    return elapsed, numeric


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark one or more GPP_VAE fit_epoch passes.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--num-sequences", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--mode", choices=["vectorized", "loop", "both"], default="both")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if args.num_sequences is not None:
        cfg["train"]["num_sequences"] = int(args.num_sequences)
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = int(args.batch_size)
    data_ctx = prepare_train_data(cfg["dataset_path"], cfg["train"])
    loader = data_ctx["loader"]
    if args.max_batches is not None:
        batches = []
        for i, batch in enumerate(loader):
            if i >= args.max_batches:
                break
            batches.append(batch)
        loader = DataLoader(
            TensorDataset(torch.cat([batch[0] for batch in batches], dim=0)),
            batch_size=cfg["train"]["batch_size"],
            shuffle=False,
            num_workers=0,
            pin_memory=DEVICE.type == "cuda",
        )

    print(f"device={DEVICE}")
    print(f"sys_executable={sys.executable}")
    print(f"torch_version={torch.__version__}")
    print(f"cuda_available={torch.cuda.is_available()} cuda_count={torch.cuda.device_count()} cuda_build={torch.version.cuda}")
    print(f"train_num_sequences={cfg['train']['num_sequences']}")
    print(f"train_batch_size={cfg['train']['batch_size']}")
    if args.max_batches is not None:
        print(f"max_batches={args.max_batches}")

    base_model = GPP_VAE_ts(cfg["model"]).to(DEVICE)
    base_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
    modes = ["vectorized", "loop"] if args.mode == "both" else [args.mode]
    for mode in modes:
        model = GPP_VAE_ts(cfg["model"]).to(DEVICE)
        model.load_state_dict(base_state, strict=True)
        elapsed, numeric = _time_mode(model, loader, mode=mode, epochs=args.epochs)
        print(f"mode={mode}")
        print(f"epochs={args.epochs}")
        print(f"elapsed={elapsed:.6f}")
        print(json.dumps(numeric, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
