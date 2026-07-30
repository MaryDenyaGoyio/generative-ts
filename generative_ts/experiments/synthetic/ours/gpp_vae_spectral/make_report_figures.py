"""Build report figures for the learned Gaussian spectral TS experiments."""

from __future__ import annotations
from generative_ts.paths import SAVES_ROOT as ARTIFACT_SAVES_ROOT

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


from generative_ts.paths import PROJECT_ROOT as ROOT
CORE_SUMMARY = ARTIFACT_SAVES_ROOT / 'spectral_gaussian_core_regret_strong_kernel/test_summary.json'
OURS_SUMMARY = ARTIFACT_SAVES_ROOT / 'spectral_gaussian_ours_only_fourier_strong_kernel/test_summary.json'
OUT_DIR = ARTIFACT_SAVES_ROOT / 'report_figures'

ALGORITHMS = ["Ours-GaussianSpectralTS", "LARL", "DS-TS", "SW-TS"]
LABELS = {
    "Ours-GaussianSpectralTS": "Ours",
    "LARL": "LARL",
    "DS-TS": "DS-TS",
    "SW-TS": "SW-TS",
}
COLORS = {
    "Ours-GaussianSpectralTS": "#1f77b4",
    "LARL": "#2ca02c",
    "DS-TS": "#ff7f0e",
    "SW-TS": "#d62728",
}


def _read_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _condition_value(condition: str) -> float:
    match = re.search(r"=([0-9.]+)$", condition)
    if not match:
        raise ValueError(f"Unsupported condition label: {condition}")
    return float(match.group(1))


def _merged_rows(setting: str) -> list[dict]:
    """Use completed core baselines and replace Ours with the 20-seed rerun."""
    rows = [r for r in _read_rows(CORE_SUMMARY) if r["setting"] == setting]
    rows = [r for r in rows if r["algorithm"] != "Ours-GaussianSpectralTS"]
    rows.extend(r for r in _read_rows(OURS_SUMMARY) if r["setting"] == setting)
    return rows


def _table(rows: list[dict], metric: str, se_metric: str) -> dict[tuple[str, float], tuple[float, float]]:
    out = {}
    for row in rows:
        out[(row["algorithm"], _condition_value(row["condition"]))] = (
            float(row[metric]),
            float(row[se_metric]),
        )
    return out


def _draw_bar_and_line(
    *,
    rows: list[dict],
    x_values: list[float],
    x_label: str,
    y_label: str,
    title: str,
    out_path: Path,
    metric: str,
    se_metric: str,
) -> None:
    data = _table(rows, metric, se_metric)
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0), constrained_layout=True)
    bar_ax, line_ax = axes

    x = np.arange(len(x_values))
    width = 0.18
    offsets = (np.arange(len(ALGORITHMS)) - (len(ALGORITHMS) - 1) / 2) * width

    for offset, algorithm in zip(offsets, ALGORITHMS):
        means = [data[(algorithm, value)][0] for value in x_values]
        ses = [data[(algorithm, value)][1] for value in x_values]
        bar_ax.bar(
            x + offset,
            means,
            width=width,
            yerr=ses,
            capsize=3,
            color=COLORS[algorithm],
            alpha=0.86,
            label=LABELS[algorithm],
            edgecolor="white",
            linewidth=0.6,
        )

    bar_ax.set_title("Grouped bar")
    bar_ax.set_xlabel(x_label)
    bar_ax.set_ylabel(y_label)
    bar_ax.set_xticks(x)
    bar_ax.set_xticklabels([f"{value:g}" for value in x_values])
    bar_ax.grid(axis="y", alpha=0.25)

    for algorithm in ALGORITHMS:
        means = [data[(algorithm, value)][0] for value in x_values]
        ses = np.array([data[(algorithm, value)][1] for value in x_values])
        y = np.array(means)
        line_ax.plot(
            x_values,
            y,
            marker="o",
            linewidth=2.0,
            markersize=5,
            color=COLORS[algorithm],
            label=LABELS[algorithm],
        )
        line_ax.fill_between(x_values, y - ses, y + ses, color=COLORS[algorithm], alpha=0.13)

    line_ax.set_title("Line plot")
    line_ax.set_xlabel(x_label)
    line_ax.set_ylabel(y_label)
    line_ax.grid(alpha=0.25)
    if max(x_values) / min(v for v in x_values if v > 0) >= 20:
        line_ax.set_xscale("log")
        line_ax.set_xticks(x_values)
        line_ax.set_xticklabels([f"{value:g}" for value in x_values])

    handles, labels = line_ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(ALGORITHMS), frameon=False)
    fig.suptitle(title, y=1.03, fontsize=14)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _draw_bar_and_line(
        rows=_merged_rows("ar1"),
        x_values=[0.05, 0.2, 1.0, 5.0, 20.0],
        x_label=r"Noise-to-drift ratio $\rho$",
        y_label="Cumulative regret",
        title="S1: AR(1) Noise-to-Drift Stress Test",
        out_path=OUT_DIR / "s1_gaussian_spectral_regret.png",
        metric="mean_regret",
        se_metric="se_regret",
    )
    _draw_bar_and_line(
        rows=_merged_rows("periodic"),
        x_values=[0.0, 0.4, 0.8, 1.2],
        x_label=r"Periodic amplitude $a_{\mathrm{per}}$",
        y_label="Normalized regret",
        title="S2: Periodic Kernel and Information Durability",
        out_path=OUT_DIR / "s2_gaussian_spectral_normalized_regret.png",
        metric="mean_normalized_regret",
        se_metric="se_normalized_regret",
    )


if __name__ == "__main__":
    main()
