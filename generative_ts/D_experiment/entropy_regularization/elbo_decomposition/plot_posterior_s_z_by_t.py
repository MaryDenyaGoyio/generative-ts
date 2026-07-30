from __future__ import annotations
from generative_ts.paths import PLOTS_ROOT as ARTIFACT_PLOTS_ROOT

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


from generative_ts.paths import SAVES_ROOT
OUT_DIR = ARTIFACT_PLOTS_ROOT / "ts" / "posterior_s_z_by_t"
DEFAULT_TS = (
    SAVES_ROOT
    / "GP"
    / "260306_075312_GP_lmbd0_data_gp_T300_τ5_ν²5_σ²ʏ0.1"
    / "ts"
    / "TS_K1.npz"
)


def _safe_stem(s: str) -> str:
    return (
        s.replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace(",", "_")
        .replace("=", "")
        .replace("^", "")
        .replace("\\", "")
        .replace("/", "_")
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ts", type=Path, default=DEFAULT_TS)
    parser.add_argument("--label", type=str, default="tau5_nu2_5_sigma2y0.1")
    parser.add_argument("--instance", type=int, default=0)
    parser.add_argument("--tail-start", type=int, default=100)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    with np.load(args.ts, allow_pickle=True) as data:
        mu = np.asarray(data["mu_sample"][:, :, 0, 0], dtype=float)
        std = np.asarray(data["std_sample"][:, :, 0, 0], dtype=float)
        reg = np.asarray(data["reg_star_pi"], dtype=float)
        a_pi = np.asarray(data["a_pi"], dtype=int) if "a_pi" in data.files else None

    n_trial, horizon = mu.shape
    idx = int(args.instance)
    if idx < 0 or idx >= n_trial:
        raise ValueError(f"instance must be in [0,{n_trial - 1}], got {idx}")

    t = np.arange(1, horizon + 1)
    s = std[idx]
    z = mu[idx] / std[idx]
    tail_idx = max(0, int(args.tail_start) - 1)

    s_inst_tail = float(np.mean(s[tail_idx:]))
    z_inst_tail = float(np.mean(z[tail_idx:]))
    abs_z_inst_tail = float(np.mean(np.abs(z[tail_idx:])))

    s_all_tail = float(np.mean(std[:, tail_idx:]))
    z_all_tail = float(np.mean(mu[:, tail_idx:] / std[:, tail_idx:]))
    abs_z_all_tail = float(np.mean(np.abs(mu[:, tail_idx:] / std[:, tail_idx:])))

    rows = [
        {
            "t": int(tt),
            "S_t": float(ss),
            "Z_t": float(zz),
            "mu_t": float(mm),
            "regret_t": float(rr),
            "A_t": None if a_pi is None else int(aa),
        }
        for tt, ss, zz, mm, rr, aa in zip(
            t,
            s,
            z,
            mu[idx],
            reg[idx],
            np.zeros_like(t) if a_pi is None else a_pi[idx],
        )
    ]
    summary = {
        "ts_path": str(args.ts),
        "label": str(args.label),
        "instance": idx,
        "n_trial": int(n_trial),
        "horizon": int(horizon),
        "tail_start": int(args.tail_start),
        "instance_tail_mean_S": s_inst_tail,
        "instance_tail_mean_Z": z_inst_tail,
        "instance_tail_mean_abs_Z": abs_z_inst_tail,
        "all_trial_tail_mean_S": s_all_tail,
        "all_trial_tail_mean_Z": z_all_tail,
        "all_trial_tail_mean_abs_Z": abs_z_all_tail,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{_safe_stem(args.label)}_instance{idx}_S_Z_by_t"
    png_path = args.out_dir / f"{stem}.png"
    csv_path = args.out_dir / f"{stem}.csv"
    json_path = args.out_dir / f"{stem}.json"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")

    mu_inst_tail = float(np.mean(mu[idx, tail_idx:]))
    mu_all_tail = float(np.mean(mu[:, tail_idx:]))
    summary["instance_tail_mean_mu"] = mu_inst_tail
    summary["all_trial_tail_mean_mu"] = mu_all_tail

    fig, axes = plt.subplots(3, 1, figsize=(11, 10.2), sharex=True)

    axes[0].plot(t, s, color="tab:blue", linewidth=1.5, label=r"instance $S_t$")
    axes[0].axhline(s_inst_tail, color="tab:blue", linestyle="--", linewidth=1.0, label=rf"instance tail mean = {s_inst_tail:.3g}")
    axes[0].axhline(s_all_tail, color="black", linestyle=":", linewidth=1.2, label=rf"all-trial tail mean = {s_all_tail:.3g}")
    axes[0].axvspan(int(args.tail_start), horizon, color="gray", alpha=0.08)
    axes[0].set_ylabel(r"$S_t=\sqrt{\Sigma_t}$")
    axes[0].grid(True, alpha=0.24)
    axes[0].legend(loc="best", fontsize=8)

    axes[1].plot(t, mu[idx], color="tab:green", linewidth=1.3, label=r"instance $\mu_t$")
    axes[1].axhline(0.0, color="black", linestyle="-", linewidth=0.8, alpha=0.4, label="zero")
    axes[1].axhline(mu_inst_tail, color="tab:green", linestyle="--", linewidth=1.0, label=rf"instance tail mean = {mu_inst_tail:.3g}")
    axes[1].axhline(mu_all_tail, color="black", linestyle=":", linewidth=1.2, label=rf"all-trial tail mean = {mu_all_tail:.3g}")
    axes[1].axvspan(int(args.tail_start), horizon, color="gray", alpha=0.08)
    axes[1].set_ylabel(r"$\mu_t$")
    axes[1].grid(True, alpha=0.24)
    axes[1].legend(loc="best", fontsize=8)

    axes[2].plot(t, z, color="tab:orange", linewidth=1.3, label=r"instance $Z_t=\mu_t/S_t$")
    axes[2].axhline(0.0, color="black", linestyle="-", linewidth=0.8, alpha=0.4, label="zero")
    axes[2].axhline(z_inst_tail, color="tab:orange", linestyle="--", linewidth=1.0, label=rf"instance tail mean = {z_inst_tail:.3g}")
    axes[2].axhline(z_all_tail, color="black", linestyle=":", linewidth=1.2, label=rf"all-trial tail mean = {z_all_tail:.3g}")
    axes[2].axvspan(int(args.tail_start), horizon, color="gray", alpha=0.08)
    axes[2].set_xlabel(r"time $t$")
    axes[2].set_ylabel(r"$Z_t=\mu_t/S_t$")
    axes[2].grid(True, alpha=0.24)
    axes[2].legend(loc="best", fontsize=8)

    fig.suptitle(
        rf"Posterior scale and signal-to-noise over time: {args.label}, instance {idx}"
        "\n"
        rf"tail starts at $t={int(args.tail_start)}$; "
        rf"all-trial tail mean $|Z|$ = {abs_z_all_tail:.3g}",
        y=0.99,
    )
    fig.savefig(png_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(json.dumps(summary, indent=2))
    print(png_path)
    print(csv_path)
    print(json_path)


if __name__ == "__main__":
    main()
