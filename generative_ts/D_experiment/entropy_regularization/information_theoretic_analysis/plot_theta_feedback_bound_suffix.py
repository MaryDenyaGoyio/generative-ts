from __future__ import annotations
from generative_ts.paths import PLOTS_ROOT as ARTIFACT_PLOTS_ROOT, SAVES_ROOT as ARTIFACT_SAVES_ROOT

import argparse
import csv
import json
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr


from generative_ts.paths import PROJECT_ROOT as ROOT
SAVE_ROOT = ARTIFACT_SAVES_ROOT / "GP"
OUT_DIR = ARTIFACT_PLOTS_ROOT / "ts" / "theta_feedback_bound_suffix_learned_gp"

RUN_RE = re.compile(
    r"(?P<stamp>[^/]+)_GP_lmbd(?P<lmbd>[0-9.]+)_data_gp_T(?P<T>[0-9]+)"
    r"_τ(?P<tau>[0-9.]+)_ν²(?P<nu2>[0-9.]+)_σ²ʏ(?P<sigma2_y>[0-9.]+)$"
)


def _fmt(v: float) -> str:
    x = float(v)
    return str(int(x)) if x.is_integer() else f"{x:g}"


def _log_error(est: float, true: float) -> float:
    est = float(est)
    true = float(true)
    if true == 0.0:
        return abs(est - true)
    if est <= 0.0:
        return float("inf")
    return abs(math.log(est / true))


def _rel_error(est: float, true: float) -> float:
    est = float(est)
    true = float(true)
    if true == 0.0:
        return abs(est - true)
    return abs(est - true) / abs(true)


def _parse_run(run_dir: Path) -> dict[str, float] | None:
    match = RUN_RE.match(run_dir.name)
    if match is None:
        return None
    if abs(float(match.group("lmbd"))) > 1e-12:
        return None
    return {
        "T": int(match.group("T")),
        "tau_true": float(match.group("tau")),
        "nu2_true": float(match.group("nu2")),
        "sigma2_y_true": float(match.group("sigma2_y")),
        "lmbd": float(match.group("lmbd")),
    }


def _load_hyper(run_dir: Path) -> dict[str, float] | None:
    hyper_path = run_dir / "gp_hyper_final.json"
    if not hyper_path.exists():
        return None
    with hyper_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return {
        "tau_model": float(raw["tau"]),
        "nu2_model": float(raw["nu2"]),
        "sigma2_y_model": float(raw["sigma2_Y"]),
        "ent_lambda": float(raw.get("ent_lambda", 0.0)),
        "train_tau": bool(raw.get("train_tau", True)),
        "train_nu2": bool(raw.get("train_nu2", True)),
        "train_sigma2_y": bool(raw.get("train_sigma2_y", True)),
    }


def _candidate_row(run_dir: Path) -> dict | None:
    meta = _parse_run(run_dir)
    if meta is None:
        return None
    hyper = _load_hyper(run_dir)
    if hyper is None:
        return None
    ts_path = run_dir / "ts" / "TS_K1.npz"
    if not ts_path.exists():
        return None

    log_errors = {
        "tau": _log_error(hyper["tau_model"], meta["tau_true"]),
        "nu2": _log_error(hyper["nu2_model"], meta["nu2_true"]),
        "sigma2_y": _log_error(hyper["sigma2_y_model"], meta["sigma2_y_true"]),
    }
    rel_errors = {
        "tau": _rel_error(hyper["tau_model"], meta["tau_true"]),
        "nu2": _rel_error(hyper["nu2_model"], meta["nu2_true"]),
        "sigma2_y": _rel_error(hyper["sigma2_y_model"], meta["sigma2_y_true"]),
    }
    return {
        **meta,
        **hyper,
        "run_dir": str(run_dir),
        "ts_path": str(ts_path),
        "max_log_error": max(log_errors.values()),
        "max_rel_error": max(rel_errors.values()),
        "log_error_tau": log_errors["tau"],
        "log_error_nu2": log_errors["nu2"],
        "log_error_sigma2_y": log_errors["sigma2_y"],
        "rel_error_tau": rel_errors["tau"],
        "rel_error_nu2": rel_errors["nu2"],
        "rel_error_sigma2_y": rel_errors["sigma2_y"],
    }


def _select_candidates(save_root: Path, max_log_error: float, dedupe: bool) -> list[dict]:
    rows = []
    for run_dir in sorted(save_root.glob("*")):
        if not run_dir.is_dir():
            continue
        row = _candidate_row(run_dir)
        if row is None:
            continue
        if float(row["max_log_error"]) <= float(max_log_error):
            rows.append(row)

    rows.sort(
        key=lambda r: (
            float(r["tau_true"]),
            float(r["nu2_true"]),
            float(r["sigma2_y_true"]),
            float(r["max_log_error"]),
            str(r["run_dir"]),
        )
    )
    if not dedupe:
        return rows

    best_by_key: dict[tuple[float, float, float], dict] = {}
    for row in rows:
        key = (float(row["tau_true"]), float(row["nu2_true"]), float(row["sigma2_y_true"]))
        old = best_by_key.get(key)
        if old is None or float(row["max_log_error"]) < float(old["max_log_error"]):
            best_by_key[key] = row
    return sorted(
        best_by_key.values(),
        key=lambda r: (float(r["tau_true"]), float(r["nu2_true"]), float(r["sigma2_y_true"])),
    )


def _add_bound_stats(row: dict, start_t: int) -> dict:
    with np.load(row["ts_path"], allow_pickle=True) as data:
        reg = np.asarray(data["reg_star_pi"], dtype=float)
        a_pi = np.asarray(data["a_pi"])
        mu = np.asarray(data["mu_sample"][:, :, 0, 0], dtype=float)
        std = np.asarray(data["std_sample"][:, :, 0, 0], dtype=float)
        n_reps = np.asarray(data["n_reps"], dtype=int) if "n_reps" in data else np.ones(reg.shape[0], dtype=int)

    start_idx = int(start_t) - 1
    if start_idx < 0 or start_idx >= reg.shape[1]:
        raise ValueError(f"invalid start_t={start_t} for T={reg.shape[1]}: {row['ts_path']}")
    if not np.all(n_reps == 1):
        raise ValueError(f"raw TS paths are not stored for n_reps>1: {row['ts_path']}")
    if not np.all((a_pi == 0) | (a_pi == 1)):
        raise ValueError(f"a_pi must be binary to compute I(theta;F_T): {row['ts_path']}")

    sigma2_y = float(row["sigma2_y_model"])
    z = mu / std
    phi = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    p_choose = ndtr(z)
    delta = std * phi
    info = p_choose * 0.5 * np.log1p((std * std) / sigma2_y)
    path_info = (np.asarray(a_pi == 0, dtype=float) * 0.5 * np.log1p((std * std) / sigma2_y)).sum(axis=1)

    delta_t = delta.mean(axis=0)
    info_t = info.mean(axis=0)
    gamma_t = np.divide(
        delta_t**2,
        info_t,
        out=np.full_like(delta_t, np.nan, dtype=float),
        where=info_t > 1e-15,
    )

    Tprime = int(reg.shape[1] - start_idx)
    sum_info = float(np.nansum(info_t[start_idx:]))
    theta_path_mi = float(np.nanmean(path_info))
    max_gamma = float(np.nanmax(gamma_t[start_idx:]))
    bound_sum = float(math.sqrt(Tprime * max_gamma * theta_path_mi))
    bound_avg = bound_sum / float(Tprime)
    regret_sum = float(reg[:, start_idx:].sum(axis=1).mean())
    regret_avg = regret_sum / float(Tprime)
    analytic_regret_sum = float(np.nansum(delta_t[start_idx:]))
    analytic_regret_avg = analytic_regret_sum / float(Tprime)

    return {
        **row,
        "start_t": int(start_t),
        "Tprime": Tprime,
        "mean_suffix_cumulative_regret": regret_sum,
        "mean_suffix_average_regret": regret_avg,
        "analytic_suffix_cumulative_regret": analytic_regret_sum,
        "analytic_suffix_average_regret": analytic_regret_avg,
        "sum_feedback_Itheta": sum_info,
        "avg_feedback_Itheta": sum_info / float(Tprime),
        "theta_path_mi": theta_path_mi,
        "theta_path_mi_per_step": theta_path_mi / float(reg.shape[1]),
        "theta_path_mi_minus_sum_feedback_Itheta": theta_path_mi - float(np.nansum(info_t)),
        "max_suffix_GammaTheta_t": max_gamma,
        "theta_feedback_bound_sum": bound_sum,
        "theta_feedback_bound_avg": bound_avg,
        "satisfies_bound": bool(regret_avg <= bound_avg),
    }


def _write_rows(rows: list[dict], csv_path: Path, json_path: Path) -> None:
    json_path.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
    fieldnames = [
        "tau_true",
        "nu2_true",
        "sigma2_y_true",
        "tau_model",
        "nu2_model",
        "sigma2_y_model",
        "max_log_error",
        "max_rel_error",
        "start_t",
        "Tprime",
        "mean_suffix_cumulative_regret",
        "mean_suffix_average_regret",
        "analytic_suffix_cumulative_regret",
        "analytic_suffix_average_regret",
        "sum_feedback_Itheta",
        "avg_feedback_Itheta",
        "theta_path_mi",
        "theta_path_mi_per_step",
        "theta_path_mi_minus_sum_feedback_Itheta",
        "max_suffix_GammaTheta_t",
        "theta_feedback_bound_sum",
        "theta_feedback_bound_avg",
        "satisfies_bound",
        "run_dir",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows([{k: r.get(k) for k in fieldnames} for r in rows])


def _make_plot(rows: list[dict], out_path: Path, tight_xlim: bool) -> None:
    x = np.asarray([r["mean_suffix_average_regret"] for r in rows], dtype=float)
    y = np.asarray([r["theta_feedback_bound_avg"] for r in rows], dtype=float)
    tau = np.asarray([r["tau_true"] for r in rows], dtype=float)
    start_t = int(rows[0]["start_t"]) if rows else 1

    fig, ax = plt.subplots(figsize=(11.5, 8.2))
    sc = ax.scatter(x, y, c=tau, cmap="viridis", s=34, alpha=0.9, edgecolors="k", linewidths=0.25)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label(r"true $\tau$")

    for r in rows:
        ax.annotate(
            rf"({_fmt(r['tau_true'])},{_fmt(r['nu2_true'])},{_fmt(r['sigma2_y_true'])})",
            (float(r["mean_suffix_average_regret"]), float(r["theta_feedback_bound_avg"])),
            xytext=(2, 2),
            textcoords="offset points",
            fontsize=4.8,
            alpha=0.68,
        )

    hi = max(float(np.nanmax(x)), float(np.nanmax(y))) * 1.06
    ax.plot([0.0, hi], [0.0, hi], color="black", linestyle="--", linewidth=1.0, alpha=0.45, label=r"$y=x$")
    ax.set_ylim(0.0, float(np.nanmax(y)) * 1.08)
    if tight_xlim:
        ax.set_xlim(0.0, float(np.nanmax(x)) * 1.08)
    else:
        ax.set_xlim(0.0, hi)

    ax.set_xlabel(rf"Empirical suffix average regret, $t\geq {start_t}$")
    ax.set_ylabel(
        rf"$\sqrt{{T'\max_{{t\geq {start_t}}}\widehat{{\Gamma}}^{{\theta}}_t"
        r"\,I(\theta_{1:T};\mathcal{F}_T)}/T'$"
    )
    ax.set_title(
        r"Learned RBF GP, $\lambda=0$: regret vs max-$\Gamma^\theta_t$ path-information bound"
        "\n"
        r"labels = $(\tau,\nu^2,\sigma_Y^2)$, filtered by learned hyperparameter closeness"
    )
    ax.grid(True, alpha=0.22)
    ax.legend(loc="lower right")
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _make_three_color_plot(rows: list[dict], out_path: Path, tight_xlim: bool) -> None:
    x = np.asarray([r["mean_suffix_average_regret"] for r in rows], dtype=float)
    y = np.asarray([r["theta_feedback_bound_avg"] for r in rows], dtype=float)
    start_t = int(rows[0]["start_t"]) if rows else 1
    color_specs = [
        ("tau_true", r"color = true $\tau$", r"$\tau$"),
        ("sigma2_y_true", r"color = true $\sigma_Y^2$", r"$\sigma_Y^2$"),
        ("nu2_true", r"color = true $\nu^2$", r"$\nu^2$"),
    ]

    hi = max(float(np.nanmax(x)), float(np.nanmax(y))) * 1.06
    x_hi = float(np.nanmax(x)) * 1.08 if tight_xlim else hi
    y_hi = float(np.nanmax(y)) * 1.08

    fig, axes = plt.subplots(1, 3, figsize=(20.0, 6.2), sharex=True, sharey=True)
    for ax, (key, title, cbar_label) in zip(axes, color_specs):
        c = np.asarray([r[key] for r in rows], dtype=float)
        sc = ax.scatter(
            x,
            y,
            c=c,
            cmap="viridis",
            s=28,
            alpha=0.9,
            edgecolors="k",
            linewidths=0.2,
        )
        ax.plot([0.0, hi], [0.0, hi], color="black", linestyle="--", linewidth=1.0, alpha=0.45)
        ax.set_xlim(0.0, x_hi)
        ax.set_ylim(0.0, y_hi)
        ax.set_title(title)
        ax.grid(True, alpha=0.22)
        cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label(cbar_label)

    axes[0].set_ylabel(
        rf"$\sqrt{{T'\max_{{t\geq {start_t}}}\widehat{{\Gamma}}^{{\theta}}_t"
        r"\,I(\theta_{1:T};\mathcal{F}_T)}/T'$"
    )
    for ax in axes:
        ax.set_xlabel(rf"Empirical suffix average regret, $t\geq {start_t}$")

    fig.suptitle(
        r"Learned RBF GP, $\lambda=0$: regret vs max-$\Gamma^\theta_t$ path-information bound"
        "\n"
        r"same points, colored by each data hyperparameter",
        y=1.04,
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-root", type=Path, default=SAVE_ROOT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--start-t", type=int, default=5)
    parser.add_argument("--max-log-error", type=float, default=0.05)
    parser.add_argument("--no-dedupe", action="store_true")
    args = parser.parse_args()

    candidates = _select_candidates(
        save_root=args.save_root,
        max_log_error=float(args.max_log_error),
        dedupe=not bool(args.no_dedupe),
    )
    rows = []
    skipped = 0
    for r in candidates:
        try:
            rows.append(_add_bound_stats(r, start_t=int(args.start_t)))
        except ValueError as exc:
            if "n_reps>1" in str(exc):
                skipped += 1
                continue
            raise

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = (
        f"GP_learned_lmbd0_close{float(args.max_log_error):g}"
        f"_K1_start_t{int(args.start_t)}_regret_vs_maxGamma_pathMI_bound"
    )
    png_path = args.out_dir / f"{stem}.png"
    tight_path = args.out_dir / f"{stem}_tight_xlim.png"
    three_path = args.out_dir / f"{stem}_three_color_subplots.png"
    three_tight_path = args.out_dir / f"{stem}_three_color_subplots_tight_xlim.png"
    csv_path = args.out_dir / f"{stem}.csv"
    json_path = args.out_dir / f"{stem}.json"

    _write_rows(rows, csv_path=csv_path, json_path=json_path)
    _make_plot(rows, png_path, tight_xlim=False)
    _make_plot(rows, tight_path, tight_xlim=True)
    _make_three_color_plot(rows, three_path, tight_xlim=False)
    _make_three_color_plot(rows, three_tight_path, tight_xlim=True)

    n_ok = sum(bool(r["satisfies_bound"]) for r in rows)
    print(f"rows={len(rows)} skipped_n_reps_gt1={skipped} satisfies={n_ok}/{len(rows)} max_log_error={float(args.max_log_error):g}")
    print(png_path)
    print(tight_path)
    print(three_path)
    print(three_tight_path)
    print(csv_path)
    print(json_path)


if __name__ == "__main__":
    main()
