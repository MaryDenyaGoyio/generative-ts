import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_config(path: Path) -> dict:
    with path.open("r") as f:
        return json.load(f)


def rbf_kernel(times: np.ndarray, tau: float, sigma_f: float) -> np.ndarray:
    diff = times[:, None] - times[None, :]
    return (sigma_f ** 2) * np.exp(-0.5 * diff ** 2 / (tau ** 2))


def safe_inverse(mat: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.inv(mat)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(mat)


def plot_matrix(
    matrix: np.ndarray,
    matrix_title: str,
    eig_title: str,
    output_path: Path | None,
    show: bool,
    reciprocal_eigs: bool = False,
) -> None:
    eigvals = np.linalg.eigvalsh(matrix)
    eigvals_sorted = np.sort(eigvals)[::-1]

    n_plots = 3 if reciprocal_eigs else 2
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 5))
    ax_mat = axes[0]
    ax_eig = axes[1]

    im = ax_mat.imshow(matrix, origin="lower", cmap="viridis")
    fig.colorbar(im, ax=ax_mat, fraction=0.046, pad=0.04)
    ax_mat.set_title(matrix_title)
    ax_mat.set_xlabel("t_j")
    ax_mat.set_ylabel("t_i")

    ax_eig.plot(np.arange(len(eigvals_sorted)), eigvals_sorted, marker="o", lw=1)
    ax_eig.set_title(eig_title)
    ax_eig.set_xlabel("sorted index")
    ax_eig.set_ylabel("eigenvalue")
    ax_eig.grid(True, alpha=0.3)

    if reciprocal_eigs:
        ax_recip = axes[2]
        recip_vals = np.divide(
            1.0,
            eigvals_sorted,
            out=np.full_like(eigvals_sorted, np.inf),
            where=np.abs(eigvals_sorted) > 1e-12,
        )
        ax_recip.plot(np.arange(len(recip_vals)), recip_vals, marker="o", lw=1)
        ax_recip.set_title("1 / eigenvalues")
        ax_recip.set_xlabel("sorted index")
        ax_recip.set_ylabel("1 / eigenvalue")
        ax_recip.grid(True, alpha=0.3)

    fig.tight_layout()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300)

    if show:
        plt.show()

    plt.close(fig)


def visualize_kernel(
    config_path: Path,
    output_path: Path | None = None,
    output_inv_path: Path | None = None,
    output_eps_inv_path: Path | None = None,
    show: bool = False,
    v_override: float | None = None,
    tau_override: float | None = None,
    eps: float = 0.0,
    reciprocal_eigs: bool = False,
) -> None:
    cfg = load_config(config_path)
    data_cfg = cfg["data"]
    T = data_cfg["T"]
    tau = data_cfg["tau"] if tau_override is None else tau_override
    sigma_f = data_cfg["sigma_f"]
    v = data_cfg.get("v", 0.0) if v_override is None else v_override

    time_idx = np.arange(T, dtype=float)
    kernel = rbf_kernel(time_idx, tau=tau, sigma_f=sigma_f) + v
    if output_path is not None or show:
        plot_matrix(
            kernel,
            "RBF Kernel Matrix",
            "Kernel Eigenvalues",
            output_path,
            show,
            reciprocal_eigs=reciprocal_eigs,
        )
        show = False  # avoid showing additional plots automatically

    if output_inv_path is not None:
        kernel_inv = safe_inverse(kernel)
        plot_matrix(
            kernel_inv,
            "K^{-1} Matrix",
            "Eigenvalues of K^{-1}",
            output_inv_path,
            False,
        )

    if output_eps_inv_path is not None:
        if eps == 0.0:
            raise ValueError("epsilon must be non-zero to compute (K + εI)^{-1}")
        kernel_eps = kernel + (eps * np.eye(T))
        kernel_eps_inv = safe_inverse(kernel_eps)
        plot_matrix(
            kernel_eps_inv,
            "(K + εI)^{-1} Matrix",
            "Eigenvalues of (K + εI)^{-1}",
            output_eps_inv_path,
            False,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize GP RBF kernel and eigenvalues.")
    parser.add_argument(
        "--config",
        default="generative_ts/dataset/gp_samples_T300_tau10_v10_stdY1.0_sigmaf1/config.json",
        type=Path,
        help="Path to dataset config JSON.",
    )
    parser.add_argument(
        "--output",
        default=Path("plots/gp_kernel_visualization.png"),
        type=Path,
        help="Path to save the visualization figure.",
    )
    parser.add_argument(
        "--output-inv",
        type=Path,
        default=None,
        help="Optional path for plotting K^{-1}.",
    )
    parser.add_argument(
        "--output-eps-inv",
        type=Path,
        default=None,
        help="Optional path for plotting (K + εI)^{-1}.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the figure interactively instead of saving.",
    )
    parser.add_argument(
        "--v",
        type=float,
        default=None,
        help="Override for v hyperparameter (defaults to config value).",
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=None,
        help="Override for tau hyperparameter (defaults to config value).",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.0,
        help="Diagonal jitter ε used in K + εI before inverting.",
    )
    parser.add_argument(
        "--plot-reciprocal-eigs",
        action="store_true",
        help="Also plot 1 / eigenvalues for the base kernel figure.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    visualize_kernel(
        args.config,
        Path(args.output) if args.output is not None else None,
        Path(args.output_inv) if args.output_inv is not None else None,
        Path(args.output_eps_inv) if args.output_eps_inv is not None else None,
        show=args.show,
        v_override=args.v,
        tau_override=args.tau,
        eps=args.epsilon,
        reciprocal_eigs=args.plot_reciprocal_eigs,
    )
