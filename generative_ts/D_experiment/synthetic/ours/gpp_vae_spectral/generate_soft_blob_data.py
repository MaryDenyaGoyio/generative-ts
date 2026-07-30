from generative_ts.paths import DATASETS_ROOT
from generative_ts.paths import PLOTS_ROOT as ARTIFACT_PLOTS_ROOT
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np


def rbf_covariance(tmax: int, length_scale: float) -> np.ndarray:
    t = np.arange(tmax, dtype=np.float64)
    diff = t[:, None] - t[None, :]
    cov = np.exp(-0.5 * (diff ** 2) / (length_scale ** 2))
    cov += 1e-8 * np.eye(tmax, dtype=np.float64)
    return cov


def sample_paths(batch: int, tmax: int, length_scale: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cov = rbf_covariance(tmax, length_scale)
    mean = np.zeros(tmax, dtype=np.float64)
    x = rng.multivariate_normal(mean, cov, size=batch)
    y = rng.multivariate_normal(mean, cov, size=batch)
    return np.stack([x, y], axis=-1).astype(np.float32)


def render_soft_blob(
    traj: np.ndarray,
    px: int,
    py: int,
    amplitude: float,
    radius: float,
    noise_std: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed + 1)

    traj_px = traj.copy()
    traj_px[:, :, 0] = traj_px[:, :, 0] * (px / 5.0) + (0.5 * px)
    traj_px[:, :, 1] = traj_px[:, :, 1] * (py / 5.0) + (0.5 * py)

    grid_x = np.arange(px, dtype=np.float32).reshape(1, 1, px, 1)
    grid_y = np.arange(py, dtype=np.float32).reshape(1, 1, 1, py)
    x_t = traj_px[:, :, 0].reshape(traj_px.shape[0], traj_px.shape[1], 1, 1)
    y_t = traj_px[:, :, 1].reshape(traj_px.shape[0], traj_px.shape[1], 1, 1)
    sq_dist = (grid_x - x_t) ** 2 + (grid_y - y_t) ** 2
    mean_frames = amplitude * np.exp(-0.5 * sq_dist / (radius ** 2))
    noise = rng.normal(loc=0.0, scale=noise_std, size=mean_frames.shape).astype(np.float32)
    frames = mean_frames.astype(np.float32) + noise
    return traj_px.astype(np.float32), frames.astype(np.float32)


def weighted_heatmap(video: np.ndarray) -> np.ndarray:
    tmax = video.shape[0]
    weights = np.arange(4, 4 + tmax, dtype=np.float32).reshape(tmax, 1, 1)
    return (weights * video).sum(axis=0) / weights.sum()


def plot_examples(
    videos: np.ndarray,
    traj: np.ndarray,
    traj_px: np.ndarray,
    out_path: Path,
    nplots: int = 4,
) -> None:
    del traj_px
    nplots = min(nplots, videos.shape[0])
    fig, ax = plt.subplots(2, nplots, figsize=(3.2 * nplots, 6.4))
    if nplots == 1:
        ax = np.asarray(ax).reshape(2, 1)

    max_abs = float(np.abs(videos).max())
    cmap = plt.cm.coolwarm_r
    norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=max_abs)

    for i in range(nplots):
        heat = weighted_heatmap(videos[i])
        ax[0, i].imshow(heat, origin="lower", cmap=cmap, norm=norm)
        ax[0, i].set_title(f"seq {i}")
        ax[0, i].axis("off")

        ax[1, i].plot(traj[i, :, 0], traj[i, :, 1], linewidth=1.5)
        ax[1, i].scatter(traj[i, -1, 0], traj[i, -1, 1], s=30)
        ax[1, i].set_xlim(-2.75, 2.75)
        ax[1, i].set_ylim(-2.75, 2.75)
        ax[1, i].set_aspect("equal", adjustable="box")
        ax[1, i].set_title("latent path")

    fig.suptitle("GPVAE-style Soft Blob Synthetic Data", fontsize=16)
    cbar = fig.colorbar(
        plt.cm.ScalarMappable(cmap=cmap, norm=norm),
        ax=ax[0, :].tolist(),
        fraction=0.03,
        pad=0.04,
    )
    cbar.set_label("frame value")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_frame_strip(videos: np.ndarray, out_path: Path, seq_idx: int = 0) -> None:
    tmax = videos.shape[1]
    times = np.linspace(0, tmax - 1, 6, dtype=int)
    fig, ax = plt.subplots(1, len(times), figsize=(2.6 * len(times), 2.8))
    max_abs = float(np.abs(videos).max())
    cmap = plt.cm.coolwarm_r
    norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=max_abs)

    for j, t in enumerate(times):
        ax[j].imshow(videos[seq_idx, t], origin="lower", cmap=cmap, norm=norm)
        ax[j].set_title(f"t={t}")
        ax[j].axis("off")

    fig.suptitle(f"Soft Blob Frames (seq {seq_idx})", fontsize=15)
    cbar = fig.colorbar(
        plt.cm.ScalarMappable(cmap=cmap, norm=norm),
        ax=ax.tolist(),
        fraction=0.03,
        pad=0.04,
    )
    cbar.set_label("frame value")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate GPVAE-style soft blob synthetic data.")
    parser.add_argument("--batch", type=int, default=1000)
    parser.add_argument("--tmax", type=int, default=30)
    parser.add_argument("--px", type=int, default=32)
    parser.add_argument("--py", type=int, default=32)
    parser.add_argument("--length-scale", type=float, default=5.0)
    parser.add_argument("--amplitude", type=float, default=1.0)
    parser.add_argument("--radius", type=float, default=3.0)
    parser.add_argument("--noise-std", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    tag = (
        f"gpvae_soft_blob_T{args.tmax}"
        f"_lt{args.length_scale:g}"
        f"_a{args.amplitude:g}"
        f"_r{args.radius:g}"
        f"_sig{args.noise_std:g}"
        f"_N{args.batch}"
    )
    data_dir = DATASETS_ROOT / "gpp_vae_spectral" / tag
    plot_dir = ARTIFACT_PLOTS_ROOT / 'post'
    data_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    traj = sample_paths(args.batch, args.tmax, args.length_scale, args.seed)
    traj_px, videos = render_soft_blob(
        traj=traj,
        px=args.px,
        py=args.py,
        amplitude=args.amplitude,
        radius=args.radius,
        noise_std=args.noise_std,
        seed=args.seed,
    )

    np.save(data_dir / "theta.npy", traj)
    np.save(data_dir / "theta_px.npy", traj_px)
    np.save(data_dir / "y.npy", videos)
    np.save(data_dir / "outcome_Y.npy", videos.reshape(args.batch, args.tmax, -1).astype(np.float32))
    np.save(data_dir / "latent_theta.npy", traj.astype(np.float32))
    with open(data_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "data": {
                    "process": "gpvae_soft_blob",
                    "n_samples": args.batch,
                    "T": args.tmax,
                    "D": args.px * args.py,
                    "theta_dim": 2,
                    "px": args.px,
                    "py": args.py,
                    "length_scale": args.length_scale,
                    "amplitude": args.amplitude,
                    "radius": args.radius,
                    "sigma2_Y": args.noise_std ** 2,
                    "seed": args.seed,
                }
            },
            f,
            indent=2,
        )
    with open(data_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "batch": args.batch,
                "tmax": args.tmax,
                "px": args.px,
                "py": args.py,
                "length_scale": args.length_scale,
                "amplitude": args.amplitude,
                "radius": args.radius,
                "noise_std": args.noise_std,
                "seed": args.seed,
            },
            f,
            indent=2,
        )

    plot_examples(
        videos=videos,
        traj=traj,
        traj_px=traj_px,
        out_path=plot_dir / f"{tag}_examples.png",
        nplots=4,
    )
    plot_frame_strip(
        videos=videos,
        out_path=plot_dir / f"{tag}_frames.png",
        seq_idx=0,
    )

    print(f"saved data: {data_dir}")
    print(f"saved plot: {plot_dir / f'{tag}_examples.png'}")
    print(f"saved plot: {plot_dir / f'{tag}_frames.png'}")


if __name__ == "__main__":
    main()
