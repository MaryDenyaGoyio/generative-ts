from __future__ import annotations
from generative_ts.paths import (
    MIND_DATA_ROOT,
    PLOTS_ROOT as ARTIFACT_PLOTS_ROOT,
)

import argparse
import json
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from generative_ts.paths import PROJECT_ROOT
TIME_FMT = "%m/%d/%Y %I:%M:%S %p"


@dataclass
class ImpressionRow:
    timestamp: datetime
    n_candidates: int
    n_clicked: int


def _parse_impressions(raw: str) -> tuple[int, int]:
    n_candidates = 0
    n_clicked = 0
    for token in raw.split():
        if "-" not in token:
            continue
        _, label = token.rsplit("-", 1)
        try:
            y = int(label)
        except ValueError:
            continue
        n_candidates += 1
        n_clicked += int(y == 1)
    return n_candidates, n_clicked


def _load_rows(zip_path: Path, max_rows: int | None) -> list[ImpressionRow]:
    rows: list[ImpressionRow] = []
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open("behaviors.tsv") as f:
            for raw in f:
                line = raw.decode("utf-8").rstrip("\n")
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) != 5:
                    continue
                _, _, time_str, _, impressions_raw = parts
                n_candidates, n_clicked = _parse_impressions(impressions_raw)
                if n_candidates <= 0:
                    continue
                rows.append(
                    ImpressionRow(
                        timestamp=datetime.strptime(time_str, TIME_FMT),
                        n_candidates=n_candidates,
                        n_clicked=n_clicked,
                    )
                )
                if max_rows is not None and len(rows) >= int(max_rows):
                    break
    rows.sort(key=lambda row: row.timestamp)
    return rows


def _hour_key(dt: datetime) -> datetime:
    return dt.replace(minute=0, second=0, microsecond=0)


def _hourly_stats(rows: list[ImpressionRow]) -> dict[str, np.ndarray]:
    grouped: dict[datetime, list[ImpressionRow]] = defaultdict(list)
    for row in rows:
        grouped[_hour_key(row.timestamp)].append(row)
    hours = sorted(grouped)
    counts = np.asarray([len(grouped[h]) for h in hours], dtype=np.float64)
    cand = np.asarray([sum(r.n_candidates for r in grouped[h]) for h in hours], dtype=np.float64)
    clicked = np.asarray([sum(r.n_clicked for r in grouped[h]) for h in hours], dtype=np.float64)
    click_rate = clicked / np.maximum(cand, 1.0)
    hour_of_day = np.asarray([h.hour for h in hours], dtype=np.int64)
    elapsed_hours = np.asarray([(h - hours[0]).total_seconds() / 3600.0 for h in hours], dtype=np.float64)
    return {
        "elapsed_hours": elapsed_hours,
        "counts": counts,
        "click_rate": click_rate,
        "hour_of_day": hour_of_day,
    }


def _hour_of_day_stats(hourly: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    values: dict[int, list[float]] = defaultdict(list)
    counts: dict[int, list[float]] = defaultdict(list)
    for hod, rate, n in zip(hourly["hour_of_day"], hourly["click_rate"], hourly["counts"], strict=True):
        values[int(hod)].append(float(rate))
        counts[int(hod)].append(float(n))
    hours = np.arange(24)
    mean_rate = np.asarray([np.mean(values[h]) if values[h] else np.nan for h in hours])
    std_rate = np.asarray([np.std(values[h]) if values[h] else np.nan for h in hours])
    mean_count = np.asarray([np.mean(counts[h]) if counts[h] else np.nan for h in hours])
    return {"hour": hours, "mean_click_rate": mean_rate, "std_click_rate": std_rate, "mean_count": mean_count}


def _autocorr(x: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size < 3:
        return np.arange(max_lag + 1), np.full(max_lag + 1, np.nan)
    x = x - x.mean()
    denom = float(np.dot(x, x))
    vals = []
    for lag in range(max_lag + 1):
        if lag == 0:
            vals.append(1.0)
        elif lag >= x.size or denom <= 0:
            vals.append(np.nan)
        else:
            vals.append(float(np.dot(x[:-lag], x[lag:]) / denom))
    return np.arange(max_lag + 1), np.asarray(vals)


def _interarrival_seconds(rows: list[ImpressionRow]) -> np.ndarray:
    ts = np.asarray([row.timestamp.timestamp() for row in rows], dtype=np.float64)
    if ts.size < 2:
        return np.asarray([], dtype=np.float64)
    return np.diff(ts)


def _plot(rows: list[ImpressionRow], out_dir: Path, stem: str) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    hourly = _hourly_stats(rows)
    hod = _hour_of_day_stats(hourly)
    lags, ac_rate = _autocorr(hourly["click_rate"], max_lag=72)
    _, ac_count = _autocorr(np.log1p(hourly["counts"]), max_lag=72)
    inter = _interarrival_seconds(rows)

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.0))
    axes = axes.reshape(-1)

    axes[0].plot(hourly["elapsed_hours"], hourly["counts"], linewidth=1.7)
    axes[0].set_title("impressions per hour")
    axes[0].set_xlabel("elapsed hour")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(hourly["elapsed_hours"], hourly["click_rate"], linewidth=1.7)
    axes[1].set_title("candidate click rate per hour")
    axes[1].set_xlabel("elapsed hour")
    axes[1].grid(True, alpha=0.3)

    axes[2].errorbar(hod["hour"], hod["mean_click_rate"], yerr=hod["std_click_rate"], marker="o", capsize=2)
    axes[2].set_title("click rate by hour of day")
    axes[2].set_xlabel("hour of day")
    axes[2].set_xticks(np.arange(0, 24, 3))
    axes[2].grid(True, alpha=0.3)

    axes[3].plot(lags, ac_rate, label="click rate")
    axes[3].plot(lags, ac_count, label="log count")
    axes[3].axvline(24, color="black", linestyle="--", linewidth=1.0, alpha=0.5)
    axes[3].axvline(48, color="black", linestyle="--", linewidth=1.0, alpha=0.3)
    axes[3].set_title("hourly autocorrelation")
    axes[3].set_xlabel("lag hour")
    axes[3].grid(True, alpha=0.3)
    axes[3].legend(frameon=False)

    fig.tight_layout()
    plot_path = out_dir / f"{stem}_time_stats.png"
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)

    summary = {
        "n_impressions": int(len(rows)),
        "time_min": rows[0].timestamp.isoformat() if rows else None,
        "time_max": rows[-1].timestamp.isoformat() if rows else None,
        "n_hour_bins": int(hourly["elapsed_hours"].size),
        "mean_candidates_per_impression": float(np.mean([r.n_candidates for r in rows])) if rows else None,
        "mean_clicked_per_impression": float(np.mean([r.n_clicked for r in rows])) if rows else None,
        "overall_candidate_click_rate": float(sum(r.n_clicked for r in rows) / max(sum(r.n_candidates for r in rows), 1)),
        "hourly_click_rate_mean": float(np.nanmean(hourly["click_rate"])),
        "hourly_click_rate_std": float(np.nanstd(hourly["click_rate"])),
        "hourly_count_mean": float(np.nanmean(hourly["counts"])),
        "hourly_count_std": float(np.nanstd(hourly["counts"])),
        "interarrival_seconds_median": float(np.median(inter)) if inter.size else None,
        "interarrival_seconds_p90": float(np.quantile(inter, 0.9)) if inter.size else None,
        "interarrival_seconds_p99": float(np.quantile(inter, 0.99)) if inter.size else None,
        "autocorr_click_rate_lag_1h": float(ac_rate[1]) if ac_rate.size > 1 else None,
        "autocorr_click_rate_lag_24h": float(ac_rate[24]) if ac_rate.size > 24 else None,
        "autocorr_count_lag_24h": float(ac_count[24]) if ac_count.size > 24 else None,
        "plot_path": str(plot_path),
    }
    (out_dir / f"{stem}_time_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--zip",
        type=Path,
        default=MIND_DATA_ROOT / "MINDsmall_train.zip",
    )
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--out-dir", type=Path, default=ARTIFACT_PLOTS_ROOT / 'mind_time_stats')
    args = ap.parse_args()

    rows = _load_rows(args.zip, max_rows=args.max_rows)
    summary = _plot(rows, args.out_dir, args.zip.stem)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
