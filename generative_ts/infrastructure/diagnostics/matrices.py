from __future__ import annotations

from datetime import datetime

import numpy as np

from generative_ts.paths import PLOTS_ROOT


def save_matrix_snapshot(matrix: np.ndarray, filename: str) -> None:
    PLOTS_ROOT.mkdir(parents=True, exist_ok=True)
    np.save(PLOTS_ROOT / filename, np.asarray(matrix))


def record_matrix_failure(
    matrix: np.ndarray,
    *,
    reason: str,
    case: str,
    stem: str,
    title: str,
) -> None:
    import matplotlib.pyplot as plt

    PLOTS_ROOT.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    npy_path = PLOTS_ROOT / f"{stem}_{timestamp}.npy"
    png_path = PLOTS_ROOT / f"{stem}_{timestamp}.png"
    np.save(npy_path, np.asarray(matrix))

    plt.figure(figsize=(6, 5))
    plt.imshow(matrix, cmap="viridis")
    plt.colorbar()
    plt.title(title)
    plt.tight_layout()
    plt.savefig(png_path, dpi=150)
    plt.close()

    banner = [
        "",
        "=" * 72,
        f"[diagnostic] {title}",
        f"Case        : {case}",
        f"Reason      : {reason}",
        f"Matrix shape: {matrix.shape}",
        f"Numpy dump  : {npy_path}",
        f"Heatmap     : {png_path}",
        "=" * 72,
        "",
    ]
    print("\n".join(banner))
