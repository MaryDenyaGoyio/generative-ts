from __future__ import annotations
from generative_ts.paths import (
    PLOTS_ROOT as ARTIFACT_PLOTS_ROOT,
    SAVES_ROOT as ARTIFACT_SAVES_ROOT,
)

import json
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from generative_ts.C_analysis.information_theoretic.gaussian import (
    one_arm_gaussian_info_metrics,
)


def _trimmed_mean(x, trim_ratio: float = 0.05) -> float:
    v = np.asarray(x, dtype=float).reshape(-1)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan")
    if trim_ratio <= 0:
        return float(np.mean(v))
    k = int(np.floor(v.size * trim_ratio))
    if 2 * k >= v.size:
        return float(np.mean(v))
    s = np.sort(v)
    return float(np.mean(s[k : v.size - k]))


def _iter_run_cfgs(model_type: str | None = None, run_names: set[str] | None = None):
    saves_root = ARTIFACT_SAVES_ROOT
    if model_type == "GP_HYPER":
        roots = [saves_root / "GP"]
    elif model_type:
        roots = [saves_root / model_type]
    else:
        roots = [saves_root]
    for root in roots:
        if not root.exists():
            continue
        for cfg_path in sorted(root.rglob("config.json")):
            run_dir = cfg_path.parent
            if run_names is not None and run_dir.name not in run_names:
                continue
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            actual_model = str(cfg.get("model_type", run_dir.parent.name))
            if model_type is not None and actual_model != model_type:
                continue
            yield run_dir, cfg, actual_model


def plot_ts(
    payload: dict | list[dict],
    idx: int = 0,
    out_dir: str | Path | None = None,
):
    def _prob_gt_c(mu, sigma, c):
        mu = np.asarray(mu, dtype=float)
        sigma = np.clip(np.asarray(sigma, dtype=float), 1e-12, None)
        z = (mu - float(c)) / (sigma * np.sqrt(2.0))
        return 0.5 * (1.0 + np.vectorize(np.math.erf)(z))

    def _fmt(v):
        x = float(v)
        return str(int(x)) if x.is_integer() else f"{x:g}"

    def _hyp_from_ckpt(ckpt_name: str):
        model = None
        m = re.search(r"_(GP_RQ|GP_ADD|GP|GPP_VAE|GPPVAE|VRNN|LS4|LatentODE|GPVAE)(?:_|$)", ckpt_name)
        if m:
            model = m.group(1)
        first = lambda pats: next(
            (
                float(mm.group(1))
                for pat in pats
                for mm in [re.search(pat, ckpt_name)]
                if mm is not None
            ),
            None,
        )
        return {
            "model": model,
            "alpha": first([r"alpha([0-9.]+)"]),
            "lmbd": first([r"lmbd([0-9.]+)"]),
            "tau": first([r"τ([0-9.]+)", r"tau([0-9.]+)"]),
            "tau1": first([r"τ₁([0-9.]+)", r"τ1([0-9.]+)", r"tau1([0-9.]+)"]),
            "tau2": first([r"τ₂([0-9.]+)", r"τ2([0-9.]+)", r"tau2([0-9.]+)"]),
            "nu2": first([r"ν²([0-9.]+)", r"nu²([0-9.]+)", r"ν\^2([0-9.]+)", r"nu\^2([0-9.]+)", r"nu2([0-9.]+)"]),
            "sigma2y": first([r"σ²ʏ([0-9.]+)", r"σ\^2Y([0-9.]+)", r"sigma²ʏ([0-9.]+)", r"sigma\^2Y([0-9.]+)", r"sigma2Y([0-9.]+)"]),
        }

    def _name_from_hyp(model: str | None, hyp: dict, k_tag: str, idx_local: int):
        parts = []
        if hyp.get("alpha") is not None:
            parts.append(f"alpha{_fmt(hyp['alpha'])}")
        if hyp.get("lmbd") is not None:
            parts.append(f"lmbd{_fmt(hyp['lmbd'])}")
        if hyp.get("tau1") is not None:
            parts.append(f"τ₁{_fmt(hyp['tau1'])}")
        if hyp.get("tau2") is not None:
            parts.append(f"τ₂{_fmt(hyp['tau2'])}")
        if hyp.get("tau") is not None:
            parts.append(f"τ{_fmt(hyp['tau'])}")
        if hyp.get("nu2") is not None:
            parts.append(f"ν²{_fmt(hyp['nu2'])}")
        if hyp.get("sigma2y") is not None:
            parts.append(f"σ²ʏ{_fmt(hyp['sigma2y'])}")
        hyp_str = "_".join(parts) if parts else "hyp"
        model_str = model if model else "MODEL"
        return f"{model_str}_reg_dec_{hyp_str}_{k_tag}_idx{idx_local}"

    def _KT(arr, T_hint=None):
        if arr is None:
            return None
        x = np.asarray(arr)
        if x.ndim == 1:
            return x.reshape(1, -1)
        if x.ndim == 2:
            if T_hint is not None and x.shape[0] == T_hint and x.shape[1] != T_hint:
                return x.T
            return x
        if x.ndim >= 3:
            y = x[..., 0]
            return y.T if y.ndim == 2 else y.reshape(y.shape[0], -1)
        return None

    def _draw_column(axes_col, payload_local, title_suffix: str, n_arm_rows: int, show_info: bool):
        if "mu_star" in payload_local:
            shp = np.asarray(payload_local["mu_star"]).shape
            num_arms, T_local = int(shp[0]), int(shp[1])
        elif "mu_sample" in payload_local:
            x = np.asarray(payload_local["mu_sample"])
            if x.ndim >= 3:
                T_local, num_arms = int(x.shape[0]), int(x.shape[1])
            else:
                num_arms, T_local = (int(x.shape[0]), int(x.shape[1])) if x.shape[0] <= x.shape[1] else (int(x.shape[1]), int(x.shape[0]))
        else:
            x = np.asarray(payload_local["theta_sample_seq"])
            if x.ndim == 3:
                T_local, num_arms = int(x.shape[0]), int(x.shape[1])
            else:
                num_arms, T_local = (int(x.shape[0]), int(x.shape[1])) if x.shape[0] <= x.shape[1] else (int(x.shape[1]), int(x.shape[0]))
        t = np.arange(1, T_local + 1)
        c = payload_local.get("c")
        n_actions = num_arms + int(num_arms == 1)

        y = _KT(payload_local.get("y_all"), T_local)
        theta_star = _KT(payload_local.get("theta_star_seq"), T_local)
        theta_dag = _KT(payload_local.get("theta_dag_seq"), T_local)
        theta_sample = _KT(payload_local.get("theta_sample_seq"), T_local)
        mu_star = _KT(payload_local.get("mu_star"), T_local)
        std_star = _KT(payload_local.get("std_star"), T_local)
        mu_dag = _KT(payload_local.get("mu_dag"), T_local)
        std_dag = _KT(payload_local.get("std_dag"), T_local)
        mu_sample = _KT(payload_local.get("mu_sample"), T_local)
        std_sample = _KT(payload_local.get("std_sample"), T_local)
        if mu_sample is None or std_sample is None:
            raise KeyError("payload must include both mu_sample and std_sample")
        if show_info and not all(k in payload_local for k in ("ts_delta", "ts_info", "ts_gamma")):
            if c is not None and payload_local.get("sigma2_y") is not None:
                metrics = one_arm_gaussian_info_metrics(
                    mu=mu_sample[0],
                    std=std_sample[0],
                    sigma2_y=float(payload_local["sigma2_y"]),
                    c=float(c),
                )
                payload_local = dict(payload_local)
                payload_local.update(metrics)
        dag_same_as_star = (
            (mu_star is not None and mu_dag is not None and np.allclose(mu_star, mu_dag, atol=1e-7, rtol=1e-5))
            and (std_star is not None and std_dag is not None and np.allclose(std_star, std_dag, atol=1e-7, rtol=1e-5))
            and (theta_star is not None and theta_dag is not None and np.allclose(theta_star, theta_dag, atol=1e-7, rtol=1e-5))
        )

        n_arm_local = int(mu_sample.shape[0]) if mu_sample is not None else num_arms
        arm_ylims, unc_ylims = [], []
        for arr in (y, mu_sample, mu_star, mu_dag):
            if arr is not None and np.size(arr) and np.any(np.isfinite(arr)):
                arm_ylims.append((float(np.nanmin(arr)), float(np.nanmax(arr))))
        for arr in (std_star, std_dag, std_sample):
            if arr is not None and np.size(arr) and np.any(np.isfinite(arr)):
                unc_ylims.append((float(np.nanmin(arr)), float(np.nanmax(arr))))
        arm_lo, arm_hi = (min(v[0] for v in arm_ylims), max(v[1] for v in arm_ylims)) if arm_ylims else (-1.0, 1.0)
        unc_lo, unc_hi = (min(v[0] for v in unc_ylims), max(v[1] for v in unc_ylims)) if unc_ylims else (0.0, 1.0)
        if abs(arm_hi - arm_lo) < 1e-12:
            arm_lo, arm_hi = arm_lo - 0.5, arm_hi + 0.5
        if abs(unc_hi - unc_lo) < 1e-12:
            unc_lo, unc_hi = 0.0, unc_hi + 0.5
        unc_lo = 0.0

        # 1) latent panels (arm-wise)
        for k in range(n_arm_rows):
            ax = axes_col[k]
            if k >= n_arm_local:
                ax.axis("off")
                continue
            if y is not None and y.ndim == 2 and k < y.shape[0]:
                ax.scatter(t, y[k], s=10, c="black", alpha=0.55, label=r"$Y_{\leq T}$" if k == 0 else "_nolegend_")
            if mu_sample is not None and std_sample is not None:
                ax.fill_between(t, mu_sample[k] - 2 * std_sample[k], mu_sample[k] + 2 * std_sample[k], color="gold", alpha=0.2, label=r"$\theta'_t\mid \mathcal{F}_t$" if k == 0 else "_nolegend_")
                ax.plot(t, mu_sample[k], c="gold", alpha=0.25, label="_nolegend_")
            if theta_sample is not None and theta_sample.ndim == 2 and k < theta_sample.shape[0]:
                ax.plot(t, theta_sample[k], c="gold", linestyle="--", linewidth=1.5, alpha=0.5, label=r"$\theta'_t$" if k == 0 else "_nolegend_")
            if (not dag_same_as_star) and mu_dag is not None and std_dag is not None:
                ax.fill_between(t, mu_dag[k] - 2 * std_dag[k], mu_dag[k] + 2 * std_dag[k], color="green", alpha=0.2, label=r"$\theta'_{\leq T}\mid \mathcal{H}_T$" if k == 0 else "_nolegend_")
                ax.plot(t, mu_dag[k], c="green", alpha=0.25, label="_nolegend_")
            if (not dag_same_as_star) and theta_dag is not None and theta_dag.ndim == 2 and k < theta_dag.shape[0]:
                ax.plot(t, theta_dag[k], c="green", linestyle="--", linewidth=1.5, alpha=0.9, label=r"$\theta'_{\leq T}$" if k == 0 else "_nolegend_")
            if mu_star is not None and std_star is not None:
                ax.fill_between(t, mu_star[k] - 2 * std_star[k], mu_star[k] + 2 * std_star[k], color="blue", alpha=0.2, label=r"$\theta_{\leq T}\mid \mathcal{H}_T$" if k == 0 else "_nolegend_")
                ax.plot(t, mu_star[k], c="blue", alpha=0.25, label="_nolegend_")
            if theta_star is not None and theta_star.ndim == 2 and k < theta_star.shape[0]:
                ax.plot(t, theta_star[k], c="blue", linestyle="--", linewidth=1.5, alpha=0.9, label=r"$\theta_{\leq T}$" if k == 0 else "_nolegend_")
            if c is not None and n_actions == 2 and k == 0:
                ax.axhline(c, color="black", linestyle="--", linewidth=1.2, alpha=0.8)
            ax.set_ylim(arm_lo, arm_hi)
            ax.set_ylabel(f"latent a={k}")
            if k == 0:
                ax.legend(loc="upper right", fontsize=9)
                ax.set_title(title_suffix, fontsize=11)

        # 2) action
        act_row = n_arm_rows
        ax = axes_col[act_row]
        a_pi = np.asarray(payload_local.get("a_pi"))
        a_star = np.asarray(payload_local.get("a_star")) if "a_star" in payload_local else None
        a_dag = np.asarray(payload_local.get("a_dag")) if "a_dag" in payload_local else None
        if a_star is not None and np.size(a_star):
            ax.step(t, a_star, c="blue", where="mid", linewidth=1.5, label=r"$A_t^*$")
        if (not dag_same_as_star) and a_dag is not None and np.size(a_dag):
            ax.step(t, a_dag, c="green", where="mid", linewidth=1.5, label=r"$A_t^\dagger$")
        if a_pi is not None and np.size(a_pi):
            ax.step(t, a_pi, c="gold", where="mid", linewidth=1.5, label=r"$A_t^\pi$")
        act_max = int(np.nanmax(np.concatenate([x for x in (a_pi, a_star, a_dag) if x is not None and np.size(x)]))) if any(x is not None and np.size(x) for x in (a_pi, a_star, a_dag)) else n_actions - 1
        ax.set_ylim(-0.05, act_max + 0.05)
        ax.set_yticks(list(range(act_max + 1)))
        ax.set_ylabel("action")
        ax.legend(loc="upper left", fontsize=11)

        # 3) cumulative regret
        reg_row = n_arm_rows + 1
        ax = axes_col[reg_row]
        if (not dag_same_as_star) and "reg_star_dag" in payload_local:
            ax.plot(t, np.cumsum(payload_local["reg_star_dag"]), c="green", linewidth=1.5, label=r"$\sum_{s\leq t}\Delta_s^{*,\dagger}$")
        if "reg_dag_pi" in payload_local:
            ax.plot(t, np.cumsum(payload_local["reg_dag_pi"]), c="gold", linewidth=1.5, label=r"$\sum_{s\leq t}\Delta_s^{\dagger,\pi}$")
        reg_pi = payload_local["reg_star_pi"] if "reg_star_pi" in payload_local else payload_local.get("regret")
        if reg_pi is not None:
            ax.plot(t, np.cumsum(reg_pi), c="blue", linewidth=1.5, zorder=3, label=r"$\sum_{s\leq t}\Delta_s^\pi$")
        ax.set_ylabel("cumulative regret")
        ax.legend(loc="upper left", fontsize=11)

        if show_info:
            info_row = n_arm_rows + 2
            ax = axes_col[info_row]
            delta = np.asarray(payload_local.get("ts_delta"), dtype=float).reshape(-1)
            info = np.asarray(payload_local.get("ts_info"), dtype=float).reshape(-1)
            gamma = np.asarray(payload_local.get("ts_gamma"), dtype=float).reshape(-1)
            if delta.size == T_local:
                ax.plot(t, delta, c="tab:blue", linewidth=1.4, label=r"$\Delta_t(\pi^{\mathrm{TS}})$")
            if info.size == T_local:
                ax.plot(t, info, c="tab:green", linewidth=1.4, label=r"$I_t$")
            ax.set_ylabel(r"$\Delta_t,\ I_t$")
            ax.grid(True, alpha=0.3)
            ax2 = ax.twinx()
            if gamma.size == T_local:
                gamma_plot = np.where(np.isfinite(gamma), gamma, np.nan)
                ax2.plot(t, gamma_plot, c="tab:red", linewidth=1.2, alpha=0.9, label=r"$\Gamma_t$")
                pos = gamma_plot[np.isfinite(gamma_plot) & (gamma_plot > 0)]
                if pos.size and float(np.nanmax(pos)) / max(float(np.nanmin(pos)), 1e-12) > 100.0:
                    ax2.set_yscale("log")
                    lo = max(float(np.nanquantile(pos, 0.01)), 1e-12)
                    hi = max(float(np.nanquantile(pos, 0.99)), lo * 10.0)
                    ax2.set_ylim(lo, hi)
            ax2.set_ylabel(r"$\Gamma_t$")
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=9)

        # 4) uncertainty panels (arm-wise)
        unc0 = n_arm_rows + 2 + int(show_info)
        for k in range(n_arm_rows):
            ax = axes_col[unc0 + k]
            if k >= n_arm_local:
                ax.axis("off")
                continue
            if std_star is not None:
                ax.plot(t, std_star[k], c="blue", label=r"$\sqrt{\mathrm{Var}[\theta_{\leq T}\mid \mathcal{H}_T]}$" if k == 0 else "_nolegend_")
            if (not dag_same_as_star) and std_dag is not None:
                ax.plot(t, std_dag[k], c="green", label=r"$\sqrt{\mathrm{Var}[\theta'_{\leq T}\mid \mathcal{H}_T]}$" if k == 0 else "_nolegend_")
            if std_sample is not None:
                ax.plot(t, std_sample[k], c="gold", label=r"$\sqrt{\mathrm{Var}[\theta'_{\leq T}\mid \mathcal{F}_t]}$" if k == 0 else "_nolegend_")
            ax.set_ylim(unc_lo, unc_hi)
            ax.set_ylabel(f"unc a={k}")
            if k == 0:
                ax.legend(loc="upper left", fontsize=9)

        if n_arm_rows == 1:
            prob_ax = axes_col[-1]
            if std_star is not None and mu_star is not None and c is not None:
                prob_ax.plot(t, _prob_gt_c(mu_star[0], std_star[0], c), c="blue", linewidth=1.5, label=r"$P(\theta_t > c \mid \mathcal{H}_T)$")
            if (not dag_same_as_star) and std_dag is not None and mu_dag is not None and c is not None:
                prob_ax.plot(t, _prob_gt_c(mu_dag[0], std_dag[0], c), c="green", linewidth=1.5, label=r"$P(\theta_t^\dagger > c \mid \mathcal{H}_T)$")
            if std_sample is not None and mu_sample is not None and c is not None:
                prob_ax.plot(t, _prob_gt_c(mu_sample[0], std_sample[0], c), c="gold", linewidth=1.5, label=r"$P(\theta_t^\dagger > c \mid \mathcal{F}_t)$")
            prob_ax.set_ylim(0.0, 1.0)
            prob_ax.set_ylabel("prob")
            prob_ax.legend(loc="upper left", fontsize=9)
            prob_ax.grid(True, alpha=0.3)

        axes_col[-1].set_xlabel("t")

    payloads = [payload] if isinstance(payload, dict) else list(payload)
    if len(payloads) == 0:
        raise ValueError("payload is empty")
    ckpt_name = Path(str(payloads[0].get("ckpt", "run"))).name
    out_dir = Path(out_dir) if out_dir else ARTIFACT_PLOTS_ROOT / 'ts/reg_dec'
    out_dir.mkdir(parents=True, exist_ok=True)

    def _n_arms(p):
        if "mu_star" in p:
            return int(np.asarray(p["mu_star"]).shape[0])
        if "mu_sample" in p:
            x = np.asarray(p["mu_sample"])
            if x.ndim == 2:
                return int(x.shape[0]) if x.shape[0] <= x.shape[1] else int(x.shape[1])
            return int(x.shape[1])
        if "theta_sample_seq" in p:
            x = np.asarray(p["theta_sample_seq"])
            return int(x.shape[1]) if x.ndim == 3 else int(x.shape[0])
        raise KeyError("payload must contain one of: mu_star, mu_sample, theta_sample_seq")

    n_arm_rows = max(_n_arms(p) for p in payloads)
    has_info = n_arm_rows == 1 and any(
        all(k in p for k in ("ts_delta", "ts_info", "ts_gamma"))
        or (p.get("sigma2_y") is not None and p.get("c") is not None)
        for p in payloads
    )
    n_rows = (6 if has_info else 5) if n_arm_rows == 1 else 2 * n_arm_rows + 2
    height_ratios = ([3, 1, 2, 1.25, 1, 0.8] if has_info else [3, 1, 2, 1, 0.8]) if n_arm_rows == 1 else ([1.6] * n_arm_rows + [1.0, 2.0] + [1.1] * n_arm_rows)
    k_tag = f"K{_n_arms(payloads[0])}"
    parsed = [_hyp_from_ckpt(Path(str(p.get("ckpt", "run"))).name) for p in payloads]
    n_cols = len(payloads)
    if n_cols == 1:
        fig, axes = plt.subplots(n_rows, 1, figsize=(14, 12 if n_arm_rows == 1 else max(12, 1.7 * n_rows)), sharex=True, gridspec_kw={"height_ratios": height_ratios})
        _draw_column(axes, payloads[0], ckpt_name, n_arm_rows, has_info)
        title = _name_from_hyp(parsed[0].get("model"), parsed[0], k_tag, idx)
    else:
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(12 * n_cols, 11 if n_arm_rows == 1 else max(12, 1.7 * n_rows)), sharex="col", gridspec_kw={"height_ratios": height_ratios})
        for c, payload_col in enumerate(payloads):
            _draw_column(axes[:, c], payload_col, Path(str(payload_col.get("ckpt", f"run_{c}"))).name, n_arm_rows, has_info)
        row_groups = (
            [list(range(0, n_arm_rows)), [n_arm_rows], [n_arm_rows + 1]]
            + ([[n_arm_rows + 2]] if has_info else [])
            + [[n_arm_rows + 2 + int(has_info)], [n_arm_rows + 3 + int(has_info)]]
            if n_arm_rows == 1
            else [list(range(0, n_arm_rows)), [n_arm_rows], [n_arm_rows + 1], list(range(n_arm_rows + 2, n_rows))]
        )
        for rows in row_groups:
            ys = [axes[r, c].get_ylim() for r in rows for c in range(n_cols) if axes[r, c].has_data()]
            if not ys:
                continue
            lo, hi = min(y[0] for y in ys), max(y[1] for y in ys)
            lo, hi = (lo - 1.0, hi + 1.0) if abs(hi - lo) < 1e-9 else (lo, hi)
            pad = 0.03 * (hi - lo)
            lo_padded, hi_padded = lo - pad, hi + pad
            if rows and rows[0] == n_arm_rows + 2 + int(has_info):
                lo_padded = 0.0
            if rows and rows[0] == n_arm_rows + 3 + int(has_info):
                lo_padded, hi_padded = 0.0, 1.0
            for r in rows:
                for c in range(n_cols):
                    if axes[r, c].has_data():
                        axes[r, c].set_ylim(lo_padded, hi_padded)
        model_vals = [p.get("model") for p in parsed if p.get("model") is not None]
        model_common = model_vals[0] if model_vals and all(m == model_vals[0] for m in model_vals) else None
        common_hyp = {}
        for key in ("lmbd", "tau", "nu2", "sigma2y"):
            vals = [p.get(key) for p in parsed if p.get(key) is not None]
            if vals and all(abs(float(v) - float(vals[0])) <= 1e-12 for v in vals):
                common_hyp[key] = vals[0]
        title = _name_from_hyp(model_common, common_hyp, k_tag, idx)

    fig.suptitle(title)
    try:
        fig.tight_layout(h_pad=0.2)
    except ValueError:
        # Matplotlib can over-expand tight_layout for mixed linear/log twin axes.
        fig.subplots_adjust(top=0.93, bottom=0.06, hspace=0.16)
    fig.subplots_adjust(hspace=0.08)
    out_path = out_dir / f"{title}.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _load_TS(run_names: set[str] | None = None, model_type: str | None = None):
    ts_subdir = "ts"
    runs = []
    for run_dir, cfg, actual_model in _iter_run_cfgs(model_type=model_type, run_names=run_names):

        name = Path(str(cfg.get("dataset_path", ""))).name
        first = lambda pats: next(
            (
                float(m.group(1))
                for pat in pats
                for m in [re.search(pat, name)]
                if m is not None
                for _ in [m.group(1)]
            ),
            None,
        )
        data_tau = first([r"\u03c4([0-9.]+)", r"tau([0-9.]+)"])
        data_nu2 = first([r"\u03bd²([0-9.]+)", r"nu²([0-9.]+)", r"\u03bd\^2([0-9.]+)", r"nu\^2([0-9.]+)", r"nu2([0-9.]+)"])
        if data_nu2 is None:
            nu = first([r"\u03bd([0-9.]+)", r"nu([0-9.]+)"])
            data_nu2 = None if nu is None else nu ** 2
        data_sigma2y = first([r"σ²ʏ([0-9.]+)", r"σ\^2Y([0-9.]+)", r"sigma²ʏ([0-9.]+)", r"sigma\^2Y([0-9.]+)", r"sigma2Y([0-9.]+)"])
        if data_tau is None or data_nu2 is None or data_sigma2y is None:
            continue

        ts_path = run_dir / ts_subdir / "TS_K1.npz"
        if not ts_path.exists():
            continue
        try:
            with np.load(ts_path) as data:
                key = "reg_star_pi" if "reg_star_pi" in data else ("regret" if "regret" in data else None)
                if key is None:
                    continue
                reg = np.asarray(data[key], dtype=float)
                if reg.size == 0:
                    continue
                regret = float(np.mean(np.cumsum(reg, axis=-1)[..., -1]))
        except Exception:
            continue

        gp_final = run_dir / "gp_hyper_final.json"
        model_tau = None
        if gp_final.exists():
            try:
                model_tau = float(json.loads(gp_final.read_text(encoding="utf-8")).get("tau"))
            except Exception:
                model_tau = None
        if model_tau is None:
            model_tau = cfg.get("train", {}).get("gp_init_tau")
            try:
                model_tau = float(model_tau)
            except Exception:
                model_tau = None
        lmbd = cfg.get("train", {}).get("gp_ent_lambda", 0.0)
        if gp_final.exists():
            try:
                lmbd = float(json.loads(gp_final.read_text(encoding="utf-8")).get("ent_lambda", lmbd))
            except Exception:
                pass
        try:
            lmbd = float(lmbd)
        except Exception:
            lmbd = 0.0
        runs.append({
            "run": run_dir.name,
            "model_type": actual_model,
            "data_tau": float(data_tau),
            "data_nu2": float(data_nu2),
            "data_sigma2y": float(data_sigma2y),
            "model_tau": model_tau,
            "lmbd": lmbd,
            "regret": float(regret),
        })
    return runs


def plot_regret_hyp(
    by: str | None = None,
    run_names: set[str] | None = None,
    model_type: str | None = None,
):
    if by is None:
        raise ValueError("plot_regret_hyp requires by in {'tau','sigma2y','nu2'}")
    out_root = ARTIFACT_PLOTS_ROOT / 'ts'

    by = by.lower()
    if by not in {"tau", "sigma2y", "nu2"}:
        raise ValueError(f"unknown by={by}; choose tau/sigma2y/nu2")

    records = _load_TS(run_names=run_names, model_type=model_type)
    if not records:
        label = model_type if model_type else "selected runs"
        print(f"No runs for {label}.")
        return []
    model_set = {str(r.get("model_type", "")) for r in records}
    model_label = sorted(model_set)[0] if len(model_set) == 1 else "MIXED"
    fmt = lambda v: str(int(v)) if float(v).is_integer() else f"{v:g}"

    line_key = {"tau": "data_tau", "sigma2y": "data_sigma2y", "nu2": "data_nu2"}[by]
    line_sym = {"tau": "τ", "sigma2y": "σ²ʏ", "nu2": "ν²"}[by]
    if by == "tau":
        fixed_keys = [("data_sigma2y", "σ²ʏ"), ("data_nu2", "ν²")]
    elif by == "sigma2y":
        fixed_keys = [("data_tau", "τ"), ("data_nu2", "ν²")]
    else:
        fixed_keys = [("data_tau", "τ"), ("data_sigma2y", "σ²ʏ")]

    y_label = "cumulative regret"
    out_dir = out_root / f"lmbd_reg_by_{line_sym}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_paths = []
    fk1, fs1 = fixed_keys[0]
    fk2, fs2 = fixed_keys[1]
    pairs = sorted({(float(r[fk1]), float(r[fk2])) for r in records})
    for v1, v2 in pairs:
        group = [
            r for r in records
            if abs(float(r[fk1]) - v1) <= 1e-12 and abs(float(r[fk2]) - v2) <= 1e-12
        ]
        if not group:
            continue
        series = {}
        for r in group:
            if r.get(line_key) is None:
                continue
            c_line, l = float(r[line_key]), float(r["lmbd"])
            series.setdefault(c_line, {}).setdefault(l, []).append(float(r["regret"]))
        if not series:
            continue

        colors = sorted(series.keys())
        cmin, cmax = min(colors), max(colors)
        cmap, norm = plt.cm.coolwarm_r, plt.Normalize(vmin=cmin, vmax=(cmax if cmax > cmin else cmin + 1.0))
        plt.figure(figsize=(8, 6))
        base_vals = []
        for c in colors:
            l_vals = sorted(series[c].keys())
            r_vals = np.array([np.mean(series[c][l]) for l in l_vals], dtype=float)
            if not len(l_vals):
                continue
            base_idx = int(np.argmin(np.abs(np.asarray(l_vals, dtype=float))))
            base_vals.append(float(r_vals[base_idx]))
            col = cmap(norm(c))
            plt.plot(l_vals, r_vals, color=col, linewidth=1.5, alpha=0.9, label=f"{line_sym}={fmt(c)}")
            plt.scatter(l_vals, r_vals, color=col, s=30, edgecolors="k", linewidths=0.3)
        plt.xlabel("lmbd")
        plt.ylabel(y_label)
        plt.title(f"{model_label}: reg vs lmbd for {fs1}={fmt(v1)}, {fs2}={fmt(v2)}")
        plt.grid(True, alpha=0.3)
        y_top = 0.0
        if base_vals:
            y_top = 2.0 * max(0.0, float(np.nanmax(base_vals)))
        if y_top <= 0:
            all_vals = [float(v) for c in colors for l in series[c].keys() for v in series[c][l]]
            y_top = max(1.0, 2.0 * max(0.0, float(np.nanmax(all_vals))) if all_vals else 1.0)
        plt.ylim(0.0, y_top)
        plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), label=line_sym)
        plt.legend(fontsize=8, ncol=2)
        fname = f"{model_label}_lmbd_reg_by_{line_sym}_for_{fs1}={fmt(v1)}_{fs2}={fmt(v2)}.png"
        out_path = out_dir / fname
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        out_paths.append(out_path)
    return out_paths


def plot_regret_hyp_add(run_names: set[str] | None = None):
    out_root = ARTIFACT_PLOTS_ROOT / 'ts'
    out_dir = out_root / "lmbd_reg_by_τ₁_τ₂"
    out_dir.mkdir(parents=True, exist_ok=True)

    def fmt(v):
        x = float(v)
        return str(int(x)) if x.is_integer() else f"{x:g}"

    def first(name: str, pats):
        for pat in pats:
            m = re.search(pat, name)
            if m is not None:
                try:
                    return float(m.group(1))
                except Exception:
                    pass
        return None

    rows = []
    for run_dir, cfg, actual_model in _iter_run_cfgs(model_type="GP_ADD", run_names=run_names):
        ds_name = Path(str(cfg.get("dataset_path", ""))).name
        tau1 = first(ds_name, [r"τ₁([0-9.]+)", r"τ1([0-9.]+)", r"tau1([0-9.]+)"])
        tau2 = first(ds_name, [r"τ₂([0-9.]+)", r"τ2([0-9.]+)", r"tau2([0-9.]+)"])
        nu2 = first(ds_name, [r"ν²([0-9.]+)", r"nu²([0-9.]+)", r"ν\^2([0-9.]+)", r"nu\^2([0-9.]+)", r"nu2([0-9.]+)"])
        sigma2 = first(ds_name, [r"σ²ʏ([0-9.]+)", r"σ\^2Y([0-9.]+)", r"sigma²ʏ([0-9.]+)", r"sigma\^2Y([0-9.]+)", r"sigma2Y([0-9.]+)"])
        if None in {tau1, tau2, nu2, sigma2}:
            continue
        ts_path = run_dir / "ts" / "TS_K1.npz"
        if not ts_path.exists():
            continue
        try:
            with np.load(ts_path) as data:
                key = "reg_star_pi" if "reg_star_pi" in data else ("regret" if "regret" in data else None)
                if key is None:
                    continue
                reg = np.asarray(data[key], dtype=float)
                if reg.size == 0:
                    continue
                regret = float(np.mean(np.cumsum(reg, axis=-1)[..., -1]))
        except Exception:
            continue
        lmbd = cfg.get("train", {}).get("gp_ent_lambda", 0.0)
        gp_final = run_dir / "gp_hyper_final.json"
        if gp_final.exists():
            try:
                lmbd = float(json.loads(gp_final.read_text(encoding="utf-8")).get("ent_lambda", lmbd))
            except Exception:
                pass
        try:
            lmbd = float(lmbd)
        except Exception:
            lmbd = 0.0
        rows.append(
            {
                "run": run_dir.name,
                "model_type": actual_model,
                "tau1": float(tau1),
                "tau2": float(tau2),
                "nu2": float(nu2),
                "sigma2y": float(sigma2),
                "lmbd": lmbd,
                "regret": regret,
            }
        )

    if not rows:
        print("No GP_ADD TS runs found.")
        return []

    out_paths = []
    pairs = sorted({(float(r["sigma2y"]), float(r["nu2"])) for r in rows})
    for sigma2, nu2 in pairs:
        group = [
            r for r in rows
            if abs(float(r["sigma2y"]) - sigma2) <= 1e-12 and abs(float(r["nu2"]) - nu2) <= 1e-12
        ]
        if not group:
            continue
        tau_pairs = sorted({(float(r["tau1"]), float(r["tau2"])) for r in group})
        if not tau_pairs:
            continue
        max_tau1 = max(t1 for t1, _ in tau_pairs)
        max_tau2 = max(t2 for _, t2 in tau_pairs)
        tau_max = max(max_tau1, max_tau2, 1.0)

        fig, ax = plt.subplots(figsize=(8, 6))
        fig.subplots_adjust(right=0.82)

        def tau_color(tau1: float, tau2: float):
            r = float(tau1) / float(tau_max)
            b = float(tau2) / float(tau_max)
            return (1.0 - b, 1.0 - max(r, b), 1.0 - r)

        base_vals = []
        for tau1, tau2 in tau_pairs:
            rows_tau = [
                r for r in group
                if abs(float(r["tau1"]) - tau1) <= 1e-12 and abs(float(r["tau2"]) - tau2) <= 1e-12
            ]
            rows_tau = sorted(rows_tau, key=lambda r: float(r["lmbd"]))
            if not rows_tau:
                continue
            x = np.asarray([float(r["lmbd"]) for r in rows_tau], dtype=float)
            y = np.asarray([float(r["regret"]) for r in rows_tau], dtype=float)
            base_idx = int(np.argmin(np.abs(x)))
            base_vals.append(float(y[base_idx]))
            color = tau_color(tau1, tau2)
            ax.plot(x, y, color=color, linewidth=1.8, alpha=0.95, label=f"(τ₁, τ₂) = ({fmt(tau1)}, {fmt(tau2)})")
            ax.scatter(x, y, color=color, s=30, edgecolors="k", linewidths=0.3, zorder=3)

        ax.set_xlabel("lmbd")
        ax.set_ylabel("cumulative regret")
        ax.set_title(f"GP_ADD: reg vs lmbd for σ²ʏ={fmt(sigma2)}, ν²={fmt(nu2)}")
        ax.grid(True, alpha=0.3)
        y_top = 0.0
        if base_vals:
            y_top = 2.0 * max(0.0, float(np.nanmax(base_vals)))
        if y_top <= 0:
            all_vals = np.asarray([float(r["regret"]) for r in group], dtype=float)
            y_top = max(1.0, 2.0 * max(0.0, float(np.nanmax(all_vals))) if all_vals.size else 1.0)
        ax.set_ylim(0.0, y_top)
        ax.legend(fontsize=8, loc="upper right")

        # Small color plane: τ₁ -> red, τ₂ -> blue, 0 -> white.
        plane_ax = fig.add_axes([0.845, 0.445, 0.11, 0.11])
        grid_n = 40
        gx = np.linspace(0.0, tau_max, grid_n)
        gy = np.linspace(0.0, tau_max, grid_n)
        img = np.zeros((grid_n, grid_n, 3), dtype=float)
        for i, t1 in enumerate(gy):
            for j, t2 in enumerate(gx):
                img[i, j] = tau_color(t1, t2)
        plane_ax.imshow(img, origin="lower", extent=[0.0, gx[-1], 0.0, gy[-1]], aspect="equal")
        plane_ax.set_xticks([0.0, gx[-1]])
        plane_ax.set_yticks([0.0, gy[-1]])
        plane_ax.tick_params(labelsize=7, pad=1)
        plane_ax.set_xlabel("τ₂", fontsize=8, labelpad=1)
        plane_ax.set_ylabel("τ₁", fontsize=8, labelpad=1)

        fname = f"GP_ADD_lmbd_reg_by_τ₁_τ₂_for_σ²ʏ={fmt(sigma2)}_ν²={fmt(nu2)}.png"
        out_path = out_dir / fname
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        out_paths.append(out_path)
    return out_paths


def plot_tau1_tau2_by_lmbd(run_names: set[str] | None = None):
    out_dir = ARTIFACT_PLOTS_ROOT / 'hyp/tau1_tau2_by_lmbd'
    out_dir.mkdir(parents=True, exist_ok=True)

    def _fmt(v: float) -> str:
        return str(int(v)) if float(v).is_integer() else f"{v:g}"

    def _first(name: str, pats):
        for pat in pats:
            m = re.search(pat, name)
            if m is not None:
                try:
                    return float(m.group(1))
                except Exception:
                    pass
        return None

    def _tau_color(tau1: float, tau2: float, tau_max: float):
        r = float(tau1) / float(tau_max)
        b = float(tau2) / float(tau_max)
        return (1.0 - b, 1.0 - max(r, b), 1.0 - r)

    def _lmbd_level(lmbd: float) -> float:
        if lmbd <= 0:
            return 0.0
        return float(np.clip(1.0 + np.log10(float(lmbd) / 0.01), 1.0, 3.0))

    rows = []
    for run_dir, cfg, actual_model in _iter_run_cfgs(model_type="GP_ADD", run_names=run_names):
        if actual_model != "GP_ADD":
            continue
        ds_name = Path(str(cfg.get("dataset_path", ""))).name
        tau1_true = _first(ds_name, [r"τ₁([0-9.]+)", r"τ1([0-9.]+)", r"tau1([0-9.]+)"])
        tau2_true = _first(ds_name, [r"τ₂([0-9.]+)", r"τ2([0-9.]+)", r"tau2([0-9.]+)"])
        nu2 = _first(ds_name, [r"ν²([0-9.]+)", r"nu²([0-9.]+)", r"ν\^2([0-9.]+)", r"nu\^2([0-9.]+)", r"nu2([0-9.]+)"])
        sigma2 = _first(ds_name, [r"σ²ʏ([0-9.]+)", r"σ\^2Y([0-9.]+)", r"sigma²ʏ([0-9.]+)", r"sigma\^2Y([0-9.]+)", r"sigma2Y([0-9.]+)"])
        if None in {tau1_true, tau2_true, nu2, sigma2}:
            continue
        final_path = run_dir / "gp_hyper_final.json"
        if not final_path.exists():
            continue
        try:
            final = json.loads(final_path.read_text(encoding="utf-8"))
            tau1_learned = float(final["tau1"])
            tau2_learned = float(final["tau2"])
            lmbd = float(final.get("ent_lambda", cfg.get("train", {}).get("gp_ent_lambda", 0.0)))
        except Exception:
            continue
        rows.append(
            {
                "tau1_true": float(tau1_true),
                "tau2_true": float(tau2_true),
                "tau1_learned": tau1_learned,
                "tau2_learned": tau2_learned,
                "nu2": float(nu2),
                "sigma2y": float(sigma2),
                "lmbd": lmbd,
            }
        )

    if not rows:
        return []

    out_paths = []
    combos = sorted({(float(r["sigma2y"]), float(r["nu2"])) for r in rows})
    for sigma2, nu2 in combos:
        group = [
            r for r in rows
            if abs(float(r["sigma2y"]) - sigma2) <= 1e-12
            and abs(float(r["nu2"]) - nu2) <= 1e-12
        ]
        if not group:
            continue
        tau_pairs = sorted({(float(r["tau1_true"]), float(r["tau2_true"])) for r in group})
        tau_max = max([10.0] + [t1 for t1, _ in tau_pairs] + [t2 for _, t2 in tau_pairs])

        fig, ax = plt.subplots(figsize=(8, 8))
        for tau1_true, tau2_true in tau_pairs:
            tau_rows = sorted(
                [
                    r for r in group
                    if abs(float(r["tau1_true"]) - tau1_true) <= 1e-12
                    and abs(float(r["tau2_true"]) - tau2_true) <= 1e-12
                ],
                key=lambda r: float(r["lmbd"]),
            )
            if not tau_rows:
                continue
            color = _tau_color(tau1_true, tau2_true, tau_max)
            xs = np.asarray([float(r["tau1_learned"]) for r in tau_rows], dtype=float)
            ys = np.asarray([float(r["tau2_learned"]) for r in tau_rows], dtype=float)
            ls = np.asarray([float(r["lmbd"]) for r in tau_rows], dtype=float)

            ax.plot(xs, ys, color=color, linewidth=1.8, alpha=0.95, label=f"(τ₁, τ₂) = ({_fmt(tau1_true)}, {_fmt(tau2_true)})")
            for x, y, lmbd in zip(xs, ys, ls):
                g = 1.0 - _lmbd_level(float(lmbd)) / 3.0
                ax.scatter([x], [y], s=42, color=[(g, g, g)], edgecolors="k", linewidths=0.35, alpha=0.98, zorder=3)
                if 0.0 <= float(x) <= 10.0 and 0.0 <= float(y) <= 10.0:
                    ax.text(
                        float(x) + 0.08,
                        float(y) + 0.08,
                        _fmt(lmbd),
                        fontsize=8,
                        alpha=0.85,
                        ha="left",
                        va="bottom",
                        clip_on=True,
                    )

        ax.set_xlim(0.0, 10.0)
        ax.set_ylim(0.0, 10.0)
        ax.set_box_aspect(1)
        ax.set_xlabel("τ₁")
        ax.set_ylabel("τ₂")
        ax.set_title(f"GP_ADD: τ₁ vs τ₂ by lmbd for σ²ʏ={_fmt(sigma2)}, ν²={_fmt(nu2)}")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8, loc="upper right")

        out_path = out_dir / f"GP_ADD_tau1_tau2_by_lmbd_for_σ²ʏ={_fmt(sigma2)}_ν²={_fmt(nu2)}.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        out_paths.append(out_path)
    return out_paths


def plot_regret_hyp_hyp(
    run_names: set[str] | None = None,
    y_by: str = "tau",
    model_type: str | None = None,
):
    if y_by not in {"tau", "lmbd"}:
        raise ValueError("plot_regret_hyp_hyp requires y_by in {'tau','lmbd'}")
    out_root = ARTIFACT_PLOTS_ROOT / 'ts'
    records = _load_TS(run_names=run_names, model_type=model_type)
    if not records:
        label = model_type if model_type else "selected runs"
        print(f"No runs for {label}.")
        return []
    model_set = {str(r.get("model_type", "")) for r in records}
    model_label = sorted(model_set)[0] if len(model_set) == 1 else "MIXED"
    fmt = lambda v: str(int(v)) if float(v).is_integer() else f"{v:g}"

    out_paths = []
    out_dir = out_root / ("τ_tau_by_Δreg_each_lmbd" if y_by == "tau" else "τ_lmbd_by_Δreg_each_lmbd")
    out_dir.mkdir(parents=True, exist_ok=True)
    fmt = lambda v: str(int(v)) if float(v).is_integer() else f"{v:g}"
    fmt_sigma = lambda v: f"{float(v):.1f}" if abs(float(v) - round(float(v))) < 1e-12 else f"{float(v):g}"

    keys = sorted({(float(r["data_sigma2y"]), float(r["data_nu2"])) for r in records})
    for sigma2, nu2_val in keys:
        rows = [
            r for r in records
            if r.get("model_tau") is not None
            and abs(float(r["data_sigma2y"]) - sigma2) <= 1e-12
            and abs(float(r["data_nu2"]) - nu2_val) <= 1e-12
        ]
        if not rows:
            continue

        # data τ별 baseline: |model τ - data τ| 최소 run의 regret
        baseline = {}
        for tau in sorted({float(r["data_tau"]) for r in rows}):
            cands = [r for r in rows if abs(float(r["data_tau"]) - tau) <= 1e-12]
            cands = sorted(cands, key=lambda r: (abs(float(r["model_tau"]) - tau), abs(float(r["lmbd"]))))
            baseline[tau] = float(cands[0]["regret"])

        x = np.asarray([float(r["data_tau"]) for r in rows], dtype=float)
        if y_by == "tau":
            y = np.asarray([float(r["model_tau"]) for r in rows], dtype=float)
            y_label = "model tau"
            y_lim = (0, 10)
            name_mid = "τ_tau_by_Δreg_each_lmbd"
        else:
            y = np.asarray([float(r["lmbd"]) for r in rows], dtype=float)
            y_label = "model lmbd"
            y_lim = (float(np.nanmin(y)), float(np.nanmax(y))) if y.size else (0.0, 1.0)
            if abs(y_lim[1] - y_lim[0]) <= 1e-12:
                y_lim = (y_lim[0] - 0.05, y_lim[1] + 0.05)
            name_mid = "τ_lmbd_by_Δreg_each_lmbd"
        reg = np.asarray([float(r["regret"]) for r in rows], dtype=float)
        dreg = np.asarray([float(r["regret"]) - baseline[float(r["data_tau"])] for r in rows], dtype=float)
        y_ok = ((0.0 <= y) & (y <= 10.0)) if y_by == "tau" else np.ones_like(y, dtype=bool)
        mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(reg) & np.isfinite(dreg) & (0.0 <= x) & (x <= 5.0) & y_ok
        if not np.any(mask):
            continue
        x, y, reg, dreg = x[mask], y[mask], reg[mask], dreg[mask]

        vmax = float(np.nanmax(np.abs(dreg))) if dreg.size else 1.0
        vmax = 1.0 if vmax <= 1e-12 else vmax
        norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

        plt.figure(figsize=(9, 7))
        sc = plt.scatter(x, y, c=dreg, cmap="coolwarm_r", norm=norm, s=90, edgecolors="k", linewidths=0.6, zorder=3)
        x_lo, x_hi = 0.0, 5.0
        y_lo, y_hi = y_lim
        x_eps = 0.01 * (x_hi - x_lo if x_hi > x_lo else 1.0)
        y_eps = 0.01 * (y_hi - y_lo if y_hi > y_lo else 1.0)
        for xi, yi, ri in zip(x, y, reg):
            xt = min(max(float(xi) + x_eps, x_lo + x_eps), x_hi - x_eps)
            yt = min(max(float(yi) + y_eps, y_lo + y_eps), y_hi - y_eps)
            plt.text(xt, yt, f"{ri:.2f}", fontsize=9, alpha=0.85, clip_on=True)
        plt.xlabel("data τ")
        plt.ylabel(y_label)
        plt.title(f"{model_label}: data τ vs {y_label} (color = Δregret) σ²ʏ={fmt(sigma2)}")
        plt.grid(True, alpha=0.3)
        plt.xlim(0, 5)
        plt.ylim(*y_lim)
        plt.colorbar(sc, label="Δ regret (vs tau=τ baseline)")

        out_path = out_dir / f"{model_label}_{name_mid}_for_σ²ʏ={fmt_sigma(sigma2)}_ν²={fmt(nu2_val)}.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        out_paths.append(out_path)
    return out_paths


def plot_regret_components_lmbd_by_tau(
    run_names: set[str] | None = None,
    model_type: str | None = None,
    sigma2_filter: float | None = None,
    nu2_filter: float | None = None,
):
    records = []
    def _fmt(v: float) -> str:
        return str(int(v)) if float(v).is_integer() else f"{v:g}"

    def _lmbd_level(lmbd: float) -> float:
        if lmbd <= 0:
            return 0.0
        return float(np.clip(1.0 + np.log10(float(lmbd) / 0.01), 1.0, 3.0))

    for run_dir, cfg, actual_model in _iter_run_cfgs(model_type=model_type, run_names=run_names):
        name = Path(str(cfg.get("dataset_path", ""))).name
        first = lambda pats: next((float(m.group(1)) for pat in pats for m in [re.search(pat, name)] if m is not None), None)
        data_tau = first([r"τ([0-9.]+)", r"tau([0-9.]+)"])
        data_nu2 = first([r"ν²([0-9.]+)", r"nu²([0-9.]+)", r"ν\^2([0-9.]+)", r"nu\^2([0-9.]+)", r"nu2([0-9.]+)"])
        if data_nu2 is None:
            nu = first([r"ν([0-9.]+)", r"nu([0-9.]+)"])
            data_nu2 = None if nu is None else nu ** 2
        data_sigma2y = first([r"σ²ʏ([0-9.]+)", r"σ\^2Y([0-9.]+)", r"sigma²ʏ([0-9.]+)", r"sigma\^2Y([0-9.]+)", r"sigma2Y([0-9.]+)"])
        if data_tau is None or data_nu2 is None or data_sigma2y is None:
            continue
        if sigma2_filter is not None and abs(float(data_sigma2y) - float(sigma2_filter)) > 1e-12:
            continue
        if nu2_filter is not None and abs(float(data_nu2) - float(nu2_filter)) > 1e-12:
            continue

        ts_path = run_dir / "ts" / "TS_K1.npz"
        dec_path = run_dir / "ts" / "DEC_K1.npz"
        if (not ts_path.exists()) or (not dec_path.exists()):
            continue
        try:
            with np.load(ts_path) as d_ts:
                k = "reg_star_pi" if "reg_star_pi" in d_ts else ("regret" if "regret" in d_ts else None)
                if k is None:
                    continue
                reg_star_pi = np.asarray(d_ts[k], dtype=float)
            with np.load(dec_path) as d_dec:
                if ("reg_star_dag" not in d_dec) or ("reg_dag_pi" not in d_dec):
                    continue
                reg_star_dag = np.asarray(d_dec["reg_star_dag"], dtype=float)
                reg_dag_pi = np.asarray(d_dec["reg_dag_pi"], dtype=float)
            val_pi = float(np.nanmean(np.cumsum(reg_star_pi, axis=-1)[..., -1]))
            val_sd = float(np.nanmean(np.cumsum(reg_star_dag, axis=-1)[..., -1]))
            val_dp = float(np.nanmean(np.cumsum(reg_dag_pi, axis=-1)[..., -1]))
        except Exception:
            continue

        lmbd = cfg.get("train", {}).get("gp_ent_lambda", 0.0)
        gp_final = run_dir / "gp_hyper_final.json"
        if gp_final.exists():
            try:
                lmbd = float(json.loads(gp_final.read_text(encoding="utf-8")).get("ent_lambda", lmbd))
            except Exception:
                pass
        try:
            lmbd = float(lmbd)
        except Exception:
            lmbd = 0.0

        model_name = actual_model
        records.append({
            "model": model_name,
            "tau": float(data_tau),
            "sigma2": float(data_sigma2y),
            "nu2": float(data_nu2),
            "lmbd": lmbd,
            "reg_star_pi": val_pi,
            "reg_star_dag": val_sd,
            "reg_dag_pi": val_dp,
        })

    if not records:
        return []

    out_dir = ARTIFACT_PLOTS_ROOT / 'ts/lmbd_reg3_by_τ'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_paths = []

    combos = sorted({(r["model"], r["sigma2"], r["nu2"], r["tau"]) for r in records})
    for model, sigma2, nu2, tau in combos:
        rows = [r for r in records if r["model"] == model and abs(r["sigma2"] - sigma2) <= 1e-12 and abs(r["nu2"] - nu2) <= 1e-12 and abs(r["tau"] - tau) <= 1e-12]
        by_l = {}
        for r in rows:
            by_l.setdefault(float(r["lmbd"]), {"pi": [], "sd": [], "dp": []})
            by_l[float(r["lmbd"])]["pi"].append(float(r["reg_star_pi"]))
            by_l[float(r["lmbd"])]["sd"].append(float(r["reg_star_dag"]))
            by_l[float(r["lmbd"])]["dp"].append(float(r["reg_dag_pi"]))
        if not by_l:
            continue
        l_vals = sorted(by_l.keys())
        y_pi = np.array([np.mean(by_l[l]["pi"]) for l in l_vals], dtype=float)
        y_sd = np.array([np.mean(by_l[l]["sd"]) for l in l_vals], dtype=float)
        y_dp = np.array([np.mean(by_l[l]["dp"]) for l in l_vals], dtype=float)

        plt.figure(figsize=(8, 6))
        plt.plot(l_vals, y_pi, color="black", linewidth=1.8, marker="o", markersize=3.5, label="reg_star_pi")
        plt.plot(l_vals, y_sd, color="blue", linewidth=1.8, marker="o", markersize=3.5, label="reg_star_dag")
        plt.plot(l_vals, y_dp, color="green", linewidth=1.8, marker="o", markersize=3.5, label="reg_dag_pi")
        plt.xlabel("lmbd")
        plt.ylabel("cumulative regret")
        plt.title(f"{model}: lmbd vs reg (τ={_fmt(tau)}, σ²ʏ={_fmt(sigma2)}, ν²={_fmt(nu2)})")
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=9)
        out_path = out_dir / f"{model}_lmbd_reg3_by_τ={_fmt(tau)}_for_σ²ʏ={_fmt(sigma2)}_ν²={_fmt(nu2)}.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        out_paths.append(out_path)

    return out_paths


def plot_lmbd_reg_by_tau_components(
    model_type: str = "GP",
    sigma2: float = 0.1,
    nu2: float = 10.0,
    run_names: set[str] | None = None,
):
    def _fmt(v: float) -> str:
        return str(int(v)) if float(v).is_integer() else f"{v:g}"

    def _lmbd_level(lmbd: float) -> float:
        if lmbd <= 0:
            return 0.0
        return float(np.clip(1.0 + np.log10(float(lmbd) / 0.01), 1.0, 3.0))

    records = []
    for run_dir, cfg, _actual_model in _iter_run_cfgs(model_type=model_type, run_names=run_names):
        dname = Path(str(cfg.get("dataset_path", ""))).name
        first = lambda pats: next((float(m.group(1)) for pat in pats for m in [re.search(pat, dname)] if m is not None), None)
        data_tau = first([r"τ([0-9.]+)", r"tau([0-9.]+)"])
        data_nu2 = first([r"ν²([0-9.]+)", r"nu²([0-9.]+)", r"ν\^2([0-9.]+)", r"nu\^2([0-9.]+)", r"nu2([0-9.]+)"])
        if data_nu2 is None:
            nu = first([r"ν([0-9.]+)", r"nu([0-9.]+)"])
            data_nu2 = None if nu is None else nu ** 2
        data_sigma2 = first([r"σ²ʏ([0-9.]+)", r"σ\^2Y([0-9.]+)", r"sigma²ʏ([0-9.]+)", r"sigma\^2Y([0-9.]+)", r"sigma2Y([0-9.]+)"])
        if data_tau is None or data_nu2 is None or data_sigma2 is None:
            continue
        if abs(float(data_sigma2) - float(sigma2)) > 1e-12 or abs(float(data_nu2) - float(nu2)) > 1e-12:
            continue

        ts_path = run_dir / "ts" / "TS_K1.npz"
        dec_path = run_dir / "ts" / "DEC_K1.npz"
        if (not ts_path.exists()) or (not dec_path.exists()):
            continue
        try:
            with np.load(ts_path) as dts:
                k = "reg_star_pi" if "reg_star_pi" in dts else ("regret" if "regret" in dts else None)
                if k is None:
                    continue
                reg_star_pi = np.asarray(dts[k], dtype=float)
                val_pi = _trimmed_mean(np.cumsum(reg_star_pi, axis=-1)[..., -1], trim_ratio=0.05)
            with np.load(dec_path) as ddc:
                if ("reg_star_dag" not in ddc) or ("reg_dag_pi" not in ddc):
                    continue
                reg_star_dag = np.asarray(ddc["reg_star_dag"], dtype=float)
                reg_dag_pi = np.asarray(ddc["reg_dag_pi"], dtype=float)
                val_sd = _trimmed_mean(np.cumsum(reg_star_dag, axis=-1)[..., -1], trim_ratio=0.05)
                val_dp = _trimmed_mean(np.cumsum(reg_dag_pi, axis=-1)[..., -1], trim_ratio=0.05)
        except Exception:
            continue

        lmbd = cfg.get("train", {}).get("gp_ent_lambda", 0.0)
        gp_final = run_dir / "gp_hyper_final.json"
        if gp_final.exists():
            try:
                lmbd = float(json.loads(gp_final.read_text(encoding="utf-8")).get("ent_lambda", lmbd))
            except Exception:
                pass
        try:
            lmbd = float(lmbd)
        except Exception:
            lmbd = 0.0

        records.append({
            "tau": float(data_tau),
            "lmbd": lmbd,
            "reg_star_pi": val_pi,
            "reg_star_dag": val_sd,
            "reg_dag_pi": val_dp,
        })

    if not records:
        return []

    tau_vals = sorted({r["tau"] for r in records})
    cmin, cmax = min(tau_vals), max(tau_vals)
    cmap = plt.cm.coolwarm_r
    norm = plt.Normalize(vmin=cmin, vmax=(cmax if cmax > cmin else cmin + 1.0))

    def _draw(comp_key: str, out_path: Path, title: str, alpha: float, overlay_pi: bool = False):
        series = {}
        for r in records:
            t, l, y = float(r["tau"]), float(r["lmbd"]), float(r[comp_key])
            series.setdefault(t, {}).setdefault(l, []).append(y)
        series_pi = {}
        if overlay_pi:
            for r in records:
                t, l, y = float(r["tau"]), float(r["lmbd"]), float(r["reg_star_pi"])
                series_pi.setdefault(t, {}).setdefault(l, []).append(y)
        plt.figure(figsize=(8, 6))
        base_vals = []
        for t in tau_vals:
            if t not in series:
                continue
            l_vals = sorted(series[t].keys())
            y_vals = np.array([np.mean(series[t][l]) for l in l_vals], dtype=float)
            if not len(l_vals):
                continue
            base_idx = int(np.argmin(np.abs(np.asarray(l_vals, dtype=float))))
            base_vals.append(float(y_vals[base_idx]))
            col = cmap(norm(t))
            if overlay_pi and t in series_pi:
                l0 = sorted(series_pi[t].keys())
                y0 = np.array([np.mean(series_pi[t][l]) for l in l0], dtype=float)
                plt.plot(l0, y0, color=col, linewidth=1.2, alpha=0.25)
            plt.plot(l_vals, y_vals, color=col, linewidth=1.6, alpha=alpha, label=f"τ={_fmt(t)}")
            plt.scatter(l_vals, y_vals, color=col, s=28, edgecolors="k", linewidths=0.25, alpha=alpha)
        plt.xlabel("lmbd")
        plt.ylabel("cumulative regret")
        plt.title(title)
        plt.grid(True, alpha=0.3)
        y_top = 0.0
        if base_vals:
            y_top = 2.0 * max(0.0, float(np.nanmax(base_vals)))
        if y_top <= 0:
            all_vals = [float(r[comp_key]) for r in records]
            y_top = max(1.0, 2.0 * max(0.0, float(np.nanmax(all_vals))) if all_vals else 1.0)
        if comp_key == "reg_dag_pi":
            comp_vals = [float(r[comp_key]) for r in records]
            y_min = min(0.0, float(np.nanmin(comp_vals)) if comp_vals else 0.0)
            y_min = 1.1 * y_min if y_min < 0 else y_min
            plt.ylim(y_min, y_top)
        else:
            plt.ylim(0.0, y_top)
        plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), label="τ")
        plt.legend(fontsize=8, ncol=2)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()

    out_dir = ARTIFACT_PLOTS_ROOT / 'ts/lmbd_reg_by_τ'
    p1 = out_dir / f"{model_type}_lmbd_reg_by_τ_for_σ²ʏ={_fmt(sigma2)}_ν²={_fmt(nu2)}.png"
    p2 = out_dir / f"{model_type}_lmbd_reg_star_dag_by_τ_for_σ²ʏ={_fmt(sigma2)}_ν²={_fmt(nu2)}.png"
    p3 = out_dir / f"{model_type}_lmbd_reg_dag_pi_by_τ_for_σ²ʏ={_fmt(sigma2)}_ν²={_fmt(nu2)}.png"
    _draw("reg_star_pi", p1, f"{model_type}: lmbd vs reg_star_pi for σ²ʏ={_fmt(sigma2)}, ν²={_fmt(nu2)}", alpha=0.95)
    _draw("reg_star_dag", p2, f"{model_type}: lmbd vs reg_star_dag for σ²ʏ={_fmt(sigma2)}, ν²={_fmt(nu2)}", alpha=0.95, overlay_pi=True)
    _draw("reg_dag_pi", p3, f"{model_type}: lmbd vs reg_dag_pi for σ²ʏ={_fmt(sigma2)}, ν²={_fmt(nu2)}", alpha=0.95, overlay_pi=True)
    return [p1, p2, p3]


def plot_reg_star_dag_vs_reg_dag_pi_by_tau_each_lmbd(
    model_type: str = "GP",
    run_names: set[str] | None = None,
):
    def _fmt(v: float) -> str:
        return str(int(v)) if float(v).is_integer() else f"{v:g}"

    def _lmbd_level(lmbd: float) -> float:
        if lmbd <= 0:
            return 0.0
        return float(np.clip(1.0 + np.log10(float(lmbd) / 0.01), 1.0, 3.0))

    records = []
    for run_dir, cfg, _actual_model in _iter_run_cfgs(model_type=model_type, run_names=run_names):

        dname = Path(str(cfg.get("dataset_path", ""))).name
        first = lambda pats: next((float(m.group(1)) for pat in pats for m in [re.search(pat, dname)] if m is not None), None)
        data_tau = first([r"τ([0-9.]+)", r"tau([0-9.]+)"])
        data_nu2 = first([r"ν²([0-9.]+)", r"nu²([0-9.]+)", r"ν\^2([0-9.]+)", r"nu\^2([0-9.]+)", r"nu2([0-9.]+)"])
        if data_nu2 is None:
            nu = first([r"ν([0-9.]+)", r"nu([0-9.]+)"])
            data_nu2 = None if nu is None else nu ** 2
        data_sigma2 = first([r"σ²ʏ([0-9.]+)", r"σ\^2Y([0-9.]+)", r"sigma²ʏ([0-9.]+)", r"sigma\^2Y([0-9.]+)", r"sigma2Y([0-9.]+)"])
        if data_tau is None or data_nu2 is None or data_sigma2 is None:
            continue

        ts_path = run_dir / "ts" / "TS_K1.npz"
        dec_path = run_dir / "ts" / "DEC_K1.npz"
        if (not ts_path.exists()) or (not dec_path.exists()):
            continue
        try:
            with np.load(dec_path) as ddc:
                if ("reg_star_dag" not in ddc) or ("reg_dag_pi" not in ddc):
                    continue
                reg_star_dag = np.asarray(ddc["reg_star_dag"], dtype=float)
                reg_dag_pi = np.asarray(ddc["reg_dag_pi"], dtype=float)
                val_sd = float(np.nanmean(np.cumsum(reg_star_dag, axis=-1)[..., -1]))
                val_dp = float(np.nanmean(np.cumsum(reg_dag_pi, axis=-1)[..., -1]))
        except Exception:
            continue

        lmbd = cfg.get("train", {}).get("gp_ent_lambda", 0.0)
        gp_final = run_dir / "gp_hyper_final.json"
        if gp_final.exists():
            try:
                lmbd = float(json.loads(gp_final.read_text(encoding="utf-8")).get("ent_lambda", lmbd))
            except Exception:
                pass
        try:
            lmbd = float(lmbd)
        except Exception:
            lmbd = 0.0

        records.append({
            "tau": float(data_tau),
            "sigma2": float(data_sigma2),
            "nu2": float(data_nu2),
            "lmbd": lmbd,
            "reg_star_dag": float(val_sd),
            "reg_dag_pi": float(val_dp),
        })

    if not records:
        return []

    out_dir = ARTIFACT_PLOTS_ROOT / 'ts/reg*†_reg†ᴨ_by_τ_each_lmbd'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_paths = []

    tau_cmap = plt.cm.coolwarm_r
    combos = sorted({(r["sigma2"], r["nu2"]) for r in records})
    for sigma2, nu2 in combos:
        rows = [
            r for r in records
            if abs(float(r["sigma2"]) - sigma2) <= 1e-12
            and abs(float(r["nu2"]) - nu2) <= 1e-12
        ]
        if not rows:
            continue

        tau_vals = sorted({r["tau"] for r in rows})
        tau_min, tau_max = min(tau_vals), max(tau_vals)
        tau_norm = plt.Normalize(vmin=tau_min, vmax=(tau_max if tau_max > tau_min else tau_min + 1.0))
        fig, ax = plt.subplots(figsize=(8, 8))
        all_vals = []
        baseline_lines = []
        for tau in tau_vals:
            tau_rows = sorted(
                [r for r in rows if abs(float(r["tau"]) - tau) <= 1e-12],
                key=lambda r: float(r["lmbd"]),
            )
            if not tau_rows:
                continue
            base = tau_cmap(tau_norm(tau))
            xs = np.asarray([float(r["reg_star_dag"]) for r in tau_rows], dtype=float)
            ys = np.asarray([float(r["reg_dag_pi"]) for r in tau_rows], dtype=float)
            ls = np.asarray([float(r["lmbd"]) for r in tau_rows], dtype=float)
            all_vals.extend(xs.tolist())
            all_vals.extend(ys.tolist())
            zero_idx = np.where(np.isclose(ls, 0.0, atol=1e-12))[0]
            if zero_idx.size:
                z0 = float(xs[int(zero_idx[0])] + ys[int(zero_idx[0])])
                baseline_lines.append((base, z0))

            for i in range(len(tau_rows) - 1):
                ax.annotate(
                    "",
                    xy=(xs[i + 1], ys[i + 1]),
                    xytext=(xs[i], ys[i]),
                    arrowprops={
                        "arrowstyle": "->",
                        "color": base,
                        "lw": 1.8,
                        "alpha": 0.95,
                        "shrinkA": 0,
                        "shrinkB": 0,
                    },
                    zorder=2,
                )

            for x, y, lmbd in zip(xs, ys, ls):
                g = 1.0 - _lmbd_level(float(lmbd)) / 3.0
                ax.scatter(
                    [x],
                    [y],
                    s=42,
                    color=[(g, g, g)],
                    edgecolors="k",
                    linewidths=0.35,
                    alpha=0.98,
                )

        ax.axhline(0.0, color="black", linewidth=1.0, alpha=0.35)
        ax.axvline(0.0, color="black", linewidth=1.0, alpha=0.35)
        ax.set_xlabel("reg*†")
        ax.set_ylabel("reg†ᴨ")
        ax.set_title(f"{model_type}: reg*† vs reg†ᴨ by τ and lmbd for σ²ʏ={_fmt(sigma2)}, ν²={_fmt(nu2)}")
        ax.grid(True, alpha=0.25)
        if all_vals:
            lo, hi = float(np.nanmin(all_vals)), float(np.nanmax(all_vals))
            if abs(hi - lo) <= 1e-12:
                lo, hi = lo - 1.0, hi + 1.0
            pad = 0.05 * (hi - lo)
            lo, hi = lo - pad, hi + pad
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            x0, x1 = lo, hi
            for color, z0 in baseline_lines:
                y0, y1 = z0 - x0, z0 - x1
                ax.plot([x0, x1], [y0, y1], linestyle="--", linewidth=1.2, alpha=0.35, color=color, zorder=1)
        ax.set_box_aspect(1)
        fig.subplots_adjust(right=0.72)
        pos = ax.get_position()
        cbar_w = 0.010
        gap1 = 0.020
        gap2 = 0.045
        cax_tau = fig.add_axes([pos.x1 + gap1, pos.y0, cbar_w, pos.height])
        cax_lmbd = fig.add_axes([pos.x1 + gap1 + cbar_w + gap2, pos.y0, cbar_w, pos.height])

        cb_tau = fig.colorbar(
            plt.cm.ScalarMappable(norm=tau_norm, cmap=tau_cmap),
            cax=cax_tau,
        )
        cb_tau.ax.tick_params(labelsize=8)
        cax_tau.text(0.5, -0.045, "τ", transform=cax_tau.transAxes, ha="center", va="top")
        cb_lmbd = fig.colorbar(
            plt.cm.ScalarMappable(norm=plt.Normalize(vmin=0.0, vmax=3.0), cmap=plt.cm.Greys),
            cax=cax_lmbd,
        )
        cb_lmbd.ax.tick_params(labelsize=8)
        cax_lmbd.text(0.5, -0.045, "lmbd", transform=cax_lmbd.transAxes, ha="center", va="top")
        cb_lmbd.set_ticks([0.0, 1.0, 2.0, 3.0])
        cb_lmbd.set_ticklabels(["0", "0.01", "0.1", "1"])

        out_path = out_dir / f"{model_type}_reg*†_reg†ᴨ_by_τ_each_lmbd_for_σ²ʏ={_fmt(sigma2)}_ν²={_fmt(nu2)}.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        out_paths.append(out_path)

    return out_paths


def plot_reg_star_dag_vs_reg_dag_pi_by_tau1_tau2_each_lmbd(
    run_names: set[str] | None = None,
    n_limit: int | None = None,
):
    def _fmt(v: float) -> str:
        return str(int(v)) if float(v).is_integer() else f"{v:g}"

    def _lmbd_level(lmbd: float) -> float:
        if lmbd <= 0:
            return 0.0
        return float(np.clip(1.0 + np.log10(float(lmbd) / 0.01), 1.0, 3.0))

    def _first(name: str, pats):
        for pat in pats:
            m = re.search(pat, name)
            if m is not None:
                try:
                    return float(m.group(1))
                except Exception:
                    pass
        return None

    def _tau_color(tau1: float, tau2: float, tau_max: float):
        r = float(tau1) / float(tau_max)
        b = float(tau2) / float(tau_max)
        return (1.0 - b, 1.0 - max(r, b), 1.0 - r)

    records = []
    for run_dir, cfg, actual_model in _iter_run_cfgs(model_type="GP_ADD", run_names=run_names):
        if actual_model != "GP_ADD":
            continue
        ds_name = Path(str(cfg.get("dataset_path", ""))).name
        tau1 = _first(ds_name, [r"τ₁([0-9.]+)", r"τ1([0-9.]+)", r"tau1([0-9.]+)"])
        tau2 = _first(ds_name, [r"τ₂([0-9.]+)", r"τ2([0-9.]+)", r"tau2([0-9.]+)"])
        nu2 = _first(ds_name, [r"ν²([0-9.]+)", r"nu²([0-9.]+)", r"ν\^2([0-9.]+)", r"nu\^2([0-9.]+)", r"nu2([0-9.]+)"])
        sigma2 = _first(ds_name, [r"σ²ʏ([0-9.]+)", r"σ\^2Y([0-9.]+)", r"sigma²ʏ([0-9.]+)", r"sigma\^2Y([0-9.]+)", r"sigma2Y([0-9.]+)"])
        if None in {tau1, tau2, nu2, sigma2}:
            continue

        ts_path = run_dir / "ts" / "TS_K1.npz"
        dec_path = run_dir / "ts" / "DEC_K1.npz"
        if (not ts_path.exists()) or (not dec_path.exists()):
            continue
        try:
            with np.load(dec_path) as ddc:
                inst = np.asarray(ddc["instance_idx"], dtype=int) if "instance_idx" in ddc else None
                if ("reg_star_dag" not in ddc) or ("reg_dag_pi" not in ddc):
                    continue
                reg_star_dag = np.asarray(ddc["reg_star_dag"], dtype=float)
                reg_dag_pi = np.asarray(ddc["reg_dag_pi"], dtype=float)
                if n_limit is not None:
                    if inst is not None:
                        keep = np.argsort(inst)[: int(n_limit)]
                        reg_star_dag = reg_star_dag[keep]
                        reg_dag_pi = reg_dag_pi[keep]
                    else:
                        reg_star_dag = reg_star_dag[: int(n_limit)]
                        reg_dag_pi = reg_dag_pi[: int(n_limit)]
                val_sd = float(np.nanmean(np.cumsum(reg_star_dag, axis=-1)[..., -1]))
                val_dp = float(np.nanmean(np.cumsum(reg_dag_pi, axis=-1)[..., -1]))
        except Exception:
            continue

        lmbd = cfg.get("train", {}).get("gp_ent_lambda", 0.0)
        gp_final = run_dir / "gp_hyper_final.json"
        if gp_final.exists():
            try:
                lmbd = float(json.loads(gp_final.read_text(encoding="utf-8")).get("ent_lambda", lmbd))
            except Exception:
                pass
        try:
            lmbd = float(lmbd)
        except Exception:
            lmbd = 0.0

        records.append({
            "tau1": float(tau1),
            "tau2": float(tau2),
            "sigma2": float(sigma2),
            "nu2": float(nu2),
            "lmbd": lmbd,
            "reg_star_dag": float(val_sd),
            "reg_dag_pi": float(val_dp),
        })

    if not records:
        return []

    out_dir = ARTIFACT_PLOTS_ROOT / (
        "ts/reg*†_reg†ᴨ_by_τ₁_τ₂_each_lmbd"
        if n_limit is None
        else f"ts/reg*†_reg†ᴨ_by_τ₁_τ₂_each_lmbd_N{int(n_limit)}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_paths = []

    combos = sorted({(r["sigma2"], r["nu2"]) for r in records})
    for sigma2, nu2 in combos:
        rows = [
            r for r in records
            if abs(float(r["sigma2"]) - float(sigma2)) <= 1e-12
            and abs(float(r["nu2"]) - float(nu2)) <= 1e-12
        ]
        if not rows:
            continue

        tau_pairs = sorted({(r["tau1"], r["tau2"]) for r in rows})
        tau_max = max(max(t1 for t1, _ in tau_pairs), max(t2 for _, t2 in tau_pairs), 1.0)

        fig, ax = plt.subplots(figsize=(8, 8))
        fig.subplots_adjust(right=0.78)

        all_vals = []
        baseline_lines = []
        for tau1, tau2 in tau_pairs:
            tau_rows = sorted(
                [r for r in rows if abs(float(r["tau1"]) - float(tau1)) <= 1e-12 and abs(float(r["tau2"]) - float(tau2)) <= 1e-12],
                key=lambda r: float(r["lmbd"]),
            )
            if not tau_rows:
                continue
            color = _tau_color(tau1, tau2, tau_max)
            xs = np.asarray([float(r["reg_star_dag"]) for r in tau_rows], dtype=float)
            ys = np.asarray([float(r["reg_dag_pi"]) for r in tau_rows], dtype=float)
            ls = np.asarray([float(r["lmbd"]) for r in tau_rows], dtype=float)
            all_vals.extend(xs.tolist())
            all_vals.extend(ys.tolist())
            zero_idx = np.where(np.isclose(ls, 0.0, atol=1e-12))[0]
            if zero_idx.size:
                baseline_lines.append((color, float(xs[int(zero_idx[0])] + ys[int(zero_idx[0])])))

            for i in range(len(tau_rows) - 1):
                ax.annotate(
                    "",
                    xy=(xs[i + 1], ys[i + 1]),
                    xytext=(xs[i], ys[i]),
                    arrowprops={
                        "arrowstyle": "->",
                        "color": color,
                        "lw": 1.8,
                        "alpha": 0.95,
                        "shrinkA": 0,
                        "shrinkB": 0,
                    },
                    zorder=2,
                )

            ax.plot([], [], color=color, linewidth=2.0, label=f"(τ₁, τ₂) = ({_fmt(tau1)}, {_fmt(tau2)})")

            for x, y, lmbd in zip(xs, ys, ls):
                g = 1.0 - _lmbd_level(float(lmbd)) / 3.0
                ax.scatter([x], [y], s=42, color=[(g, g, g)], edgecolors="k", linewidths=0.35, alpha=0.98, zorder=3)

        ax.axhline(0.0, color="black", linewidth=1.0, alpha=0.35)
        ax.axvline(0.0, color="black", linewidth=1.0, alpha=0.35)
        ax.set_xlabel("reg*†")
        ax.set_ylabel("reg†ᴨ")
        ax.set_title(f"GP_ADD: reg*† vs reg†ᴨ by τ₁, τ₂ and lmbd for σ²ʏ={_fmt(sigma2)}, ν²={_fmt(nu2)}")
        ax.grid(True, alpha=0.25)
        if all_vals:
            lo, hi = float(np.nanmin(all_vals)), float(np.nanmax(all_vals))
            if abs(hi - lo) <= 1e-12:
                lo, hi = lo - 1.0, hi + 1.0
            pad = 0.05 * (hi - lo)
            lo, hi = lo - pad, hi + pad
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            for color, z0 in baseline_lines:
                ax.plot([lo, hi], [z0 - lo, z0 - hi], linestyle="--", linewidth=1.2, alpha=0.35, color=color, zorder=1)
        ax.set_box_aspect(1)
        ax.legend(fontsize=8, loc="upper right")

        pos = ax.get_position()
        plane_size = 0.10
        plane_ax = fig.add_axes([pos.x1 + 0.03, pos.y0 + 0.5 * pos.height - 0.5 * plane_size, plane_size, plane_size])
        grid_n = 40
        gx = np.linspace(0.0, tau_max, grid_n)
        gy = np.linspace(0.0, tau_max, grid_n)
        img = np.zeros((grid_n, grid_n, 3), dtype=float)
        for i, t1 in enumerate(gy):
            for j, t2 in enumerate(gx):
                img[i, j] = _tau_color(t1, t2, tau_max)
        plane_ax.imshow(img, origin="lower", extent=[0.0, gx[-1], 0.0, gy[-1]], aspect="equal")
        plane_ax.set_xticks([0.0, gx[-1]])
        plane_ax.set_yticks([0.0, gy[-1]])
        plane_ax.tick_params(labelsize=7, pad=1)
        plane_ax.set_xlabel("τ₂", fontsize=8, labelpad=1)
        plane_ax.set_ylabel("τ₁", fontsize=8, labelpad=1)

        cbar_w = 0.012
        cax_lmbd = fig.add_axes([pos.x1 + 0.03 + plane_size + 0.03, pos.y0, cbar_w, pos.height])
        cb_lmbd = fig.colorbar(
            plt.cm.ScalarMappable(norm=plt.Normalize(vmin=0.0, vmax=3.0), cmap=plt.cm.Greys),
            cax=cax_lmbd,
        )
        cb_lmbd.ax.tick_params(labelsize=8)
        cax_lmbd.text(0.5, -0.045, "lmbd", transform=cax_lmbd.transAxes, ha="center", va="top")
        cb_lmbd.set_ticks([0.0, 1.0, 2.0, 3.0])
        cb_lmbd.set_ticklabels(["0", "0.01", "0.1", "1"])

        suffix = "" if n_limit is None else f"_N{int(n_limit)}"
        out_path = out_dir / f"GP_ADD_reg*†_reg†ᴨ_by_τ₁_τ₂_each_lmbd{suffix}_for_σ²ʏ={_fmt(sigma2)}_ν²={_fmt(nu2)}.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        out_paths.append(out_path)

    return out_paths


def plot_regret_hyp_rq(run_names: set[str] | None = None):
    out_root = ARTIFACT_PLOTS_ROOT / 'ts'
    out_dir = out_root / "lmbd_reg_by_τ_α"
    out_dir.mkdir(parents=True, exist_ok=True)

    def fmt(v):
        x = float(v)
        return str(int(x)) if x.is_integer() else f"{x:g}"

    def first(name: str, pats):
        for pat in pats:
            m = re.search(pat, name)
            if m is not None:
                try:
                    return float(m.group(1))
                except Exception:
                    pass
        return None

    def tau_alpha_color(tau: float, alpha: float, vmax: float):
        r = float(tau) / float(vmax)
        b = float(alpha) / float(vmax)
        return (1.0 - b, 1.0 - max(r, b), 1.0 - r)

    rows = []
    for run_dir, cfg, actual_model in _iter_run_cfgs(model_type="GP_RQ", run_names=run_names):
        if actual_model != "GP_RQ":
            continue
        ds_name = Path(str(cfg.get("dataset_path", ""))).name
        tau = first(ds_name, [r"τ([0-9.]+)", r"tau([0-9.]+)"])
        alpha = first(ds_name, [r"α([0-9.]+)", r"alpha([0-9.]+)"])
        nu2 = first(ds_name, [r"ν²([0-9.]+)", r"nu²([0-9.]+)", r"ν\^2([0-9.]+)", r"nu\^2([0-9.]+)", r"nu2([0-9.]+)"])
        sigma2 = first(ds_name, [r"σ²ʏ([0-9.]+)", r"σ\^2Y([0-9.]+)", r"sigma²ʏ([0-9.]+)", r"sigma\^2Y([0-9.]+)", r"sigma2Y([0-9.]+)"])
        if None in {tau, alpha, nu2, sigma2}:
            continue
        ts_path = run_dir / "ts" / "TS_K1.npz"
        if not ts_path.exists():
            continue
        try:
            with np.load(ts_path) as data:
                key = "reg_star_pi" if "reg_star_pi" in data else ("regret" if "regret" in data else None)
                if key is None:
                    continue
                reg = np.asarray(data[key], dtype=float)
                if reg.size == 0:
                    continue
                regret = float(np.mean(np.cumsum(reg, axis=-1)[..., -1]))
        except Exception:
            continue
        lmbd = cfg.get("train", {}).get("gp_ent_lambda", 0.0)
        gp_final = run_dir / "gp_hyper_final.json"
        if gp_final.exists():
            try:
                lmbd = float(json.loads(gp_final.read_text(encoding="utf-8")).get("ent_lambda", lmbd))
            except Exception:
                pass
        try:
            lmbd = float(lmbd)
        except Exception:
            lmbd = 0.0
        rows.append(
            {
                "run": run_dir.name,
                "tau": float(tau),
                "alpha": float(alpha),
                "nu2": float(nu2),
                "sigma2y": float(sigma2),
                "lmbd": lmbd,
                "regret": regret,
            }
        )

    if not rows:
        print("No GP_RQ TS runs found.")
        return []

    out_paths = []
    pairs = sorted({(float(r["sigma2y"]), float(r["nu2"])) for r in rows})
    for sigma2, nu2 in pairs:
        group = [
            r for r in rows
            if abs(float(r["sigma2y"]) - sigma2) <= 1e-12 and abs(float(r["nu2"]) - nu2) <= 1e-12
        ]
        if not group:
            continue
        tau_alpha_pairs = sorted({(float(r["tau"]), float(r["alpha"])) for r in group})
        if not tau_alpha_pairs:
            continue
        vmax = max([1.0] + [t for t, _ in tau_alpha_pairs] + [a for _, a in tau_alpha_pairs])

        fig, ax = plt.subplots(figsize=(8, 6))
        fig.subplots_adjust(right=0.82)

        base_vals = []
        for tau, alpha in tau_alpha_pairs:
            rows_pair = [
                r for r in group
                if abs(float(r["tau"]) - tau) <= 1e-12 and abs(float(r["alpha"]) - alpha) <= 1e-12
            ]
            rows_pair = sorted(rows_pair, key=lambda r: float(r["lmbd"]))
            if not rows_pair:
                continue
            x = np.asarray([float(r["lmbd"]) for r in rows_pair], dtype=float)
            y = np.asarray([float(r["regret"]) for r in rows_pair], dtype=float)
            base_idx = int(np.argmin(np.abs(x)))
            base_vals.append(float(y[base_idx]))
            color = tau_alpha_color(tau, alpha, vmax)
            ax.plot(x, y, color=color, linewidth=1.8, alpha=0.95, label=f"(τ, α) = ({fmt(tau)}, {fmt(alpha)})")
            ax.scatter(x, y, color=color, s=30, edgecolors="k", linewidths=0.3, zorder=3)

        ax.set_xlabel("lmbd")
        ax.set_ylabel("cumulative regret")
        ax.set_title(f"GP_RQ: reg vs lmbd for σ²ʏ={fmt(sigma2)}, ν²={fmt(nu2)}")
        ax.grid(True, alpha=0.3)
        y_top = 0.0
        if base_vals:
            y_top = 2.0 * max(0.0, float(np.nanmax(base_vals)))
        if y_top <= 0:
            all_vals = np.asarray([float(r["regret"]) for r in group], dtype=float)
            y_top = max(1.0, 2.0 * max(0.0, float(np.nanmax(all_vals))) if all_vals.size else 1.0)
        ax.set_ylim(0.0, y_top)
        ax.legend(fontsize=8, loc="upper right")

        plane_ax = fig.add_axes([0.845, 0.445, 0.11, 0.11])
        grid_n = 40
        gx = np.linspace(0.0, vmax, grid_n)
        gy = np.linspace(0.0, vmax, grid_n)
        img = np.zeros((grid_n, grid_n, 3), dtype=float)
        for i, t in enumerate(gy):
            for j, a in enumerate(gx):
                img[i, j] = tau_alpha_color(t, a, vmax)
        plane_ax.imshow(img, origin="lower", extent=[0.0, gx[-1], 0.0, gy[-1]], aspect="equal")
        plane_ax.set_xticks([0.0, gx[-1]])
        plane_ax.set_yticks([0.0, gy[-1]])
        plane_ax.tick_params(labelsize=7, pad=1)
        plane_ax.set_xlabel("α", fontsize=8, labelpad=1)
        plane_ax.set_ylabel("τ", fontsize=8, labelpad=1)

        fname = f"GP_RQ_lmbd_reg_by_τ_α_for_σ²ʏ={fmt(sigma2)}_ν²={fmt(nu2)}.png"
        out_path = out_dir / fname
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        out_paths.append(out_path)
    return out_paths


def plot_tau_alpha_by_lmbd(run_names: set[str] | None = None):
    out_dir = ARTIFACT_PLOTS_ROOT / 'hyp/tau_alpha_by_lmbd'
    out_dir.mkdir(parents=True, exist_ok=True)

    def _fmt(v: float) -> str:
        return str(int(v)) if float(v).is_integer() else f"{v:g}"

    def _first(name: str, pats):
        for pat in pats:
            m = re.search(pat, name)
            if m is not None:
                try:
                    return float(m.group(1))
                except Exception:
                    pass
        return None

    def _tau_alpha_color(tau: float, alpha: float, vmax: float):
        r = float(tau) / float(vmax)
        b = float(alpha) / float(vmax)
        return (1.0 - b, 1.0 - max(r, b), 1.0 - r)

    def _lmbd_level(lmbd: float) -> float:
        if lmbd <= 0:
            return 0.0
        return float(np.clip(1.0 + np.log10(float(lmbd) / 0.01), 1.0, 3.0))

    rows = []
    for run_dir, cfg, actual_model in _iter_run_cfgs(model_type="GP_RQ", run_names=run_names):
        if actual_model != "GP_RQ":
            continue
        ds_name = Path(str(cfg.get("dataset_path", ""))).name
        tau_true = _first(ds_name, [r"τ([0-9.]+)", r"tau([0-9.]+)"])
        alpha_true = _first(ds_name, [r"α([0-9.]+)", r"alpha([0-9.]+)"])
        nu2 = _first(ds_name, [r"ν²([0-9.]+)", r"nu²([0-9.]+)", r"ν\^2([0-9.]+)", r"nu\^2([0-9.]+)", r"nu2([0-9.]+)"])
        sigma2 = _first(ds_name, [r"σ²ʏ([0-9.]+)", r"σ\^2Y([0-9.]+)", r"sigma²ʏ([0-9.]+)", r"sigma\^2Y([0-9.]+)", r"sigma2Y([0-9.]+)"])
        if None in {tau_true, alpha_true, nu2, sigma2}:
            continue
        final_path = run_dir / "gp_hyper_final.json"
        if not final_path.exists():
            continue
        try:
            final = json.loads(final_path.read_text(encoding="utf-8"))
            tau_learned = float(final["tau"])
            alpha_learned = float(final["alpha"])
            lmbd = float(final.get("ent_lambda", cfg.get("train", {}).get("gp_ent_lambda", 0.0)))
        except Exception:
            continue
        rows.append(
            {
                "tau_true": float(tau_true),
                "alpha_true": float(alpha_true),
                "tau_learned": tau_learned,
                "alpha_learned": alpha_learned,
                "nu2": float(nu2),
                "sigma2y": float(sigma2),
                "lmbd": lmbd,
            }
        )

    if not rows:
        return []

    out_paths = []
    combos = sorted({(float(r["sigma2y"]), float(r["nu2"])) for r in rows})
    for sigma2, nu2 in combos:
        group = [
            r for r in rows
            if abs(float(r["sigma2y"]) - sigma2) <= 1e-12
            and abs(float(r["nu2"]) - nu2) <= 1e-12
        ]
        if not group:
            continue
        tau_alpha_pairs = sorted({(float(r["tau_true"]), float(r["alpha_true"])) for r in group})
        vmax = max([5.0] + [t for t, _ in tau_alpha_pairs] + [a for _, a in tau_alpha_pairs])

        fig, ax = plt.subplots(figsize=(8, 8))
        for tau_true, alpha_true in tau_alpha_pairs:
            pair_rows = sorted(
                [
                    r for r in group
                    if abs(float(r["tau_true"]) - tau_true) <= 1e-12
                    and abs(float(r["alpha_true"]) - alpha_true) <= 1e-12
                ],
                key=lambda r: float(r["lmbd"]),
            )
            if not pair_rows:
                continue
            color = _tau_alpha_color(tau_true, alpha_true, vmax)
            xs = np.asarray([float(r["tau_learned"]) for r in pair_rows], dtype=float)
            ys = np.asarray([float(r["alpha_learned"]) for r in pair_rows], dtype=float)
            ls = np.asarray([float(r["lmbd"]) for r in pair_rows], dtype=float)
            ax.plot(xs, ys, color=color, linewidth=1.8, alpha=0.95, label=f"(τ, α) = ({_fmt(tau_true)}, {_fmt(alpha_true)})")
            for x, y, lmbd in zip(xs, ys, ls):
                g = 1.0 - _lmbd_level(float(lmbd)) / 3.0
                ax.scatter([x], [y], s=42, color=[(g, g, g)], edgecolors="k", linewidths=0.35, alpha=0.98, zorder=3)
                if 0.0 <= float(x) <= 10.0 and 0.0 <= float(y) <= 10.0:
                    ax.text(float(x) + 0.08, float(y) + 0.08, _fmt(lmbd), fontsize=8, alpha=0.85, ha="left", va="bottom", clip_on=True)

        ax.set_xlim(0.0, 10.0)
        ax.set_ylim(0.0, 10.0)
        ax.set_box_aspect(1)
        ax.set_xlabel("τ")
        ax.set_ylabel("α")
        ax.set_title(f"GP_RQ: τ vs α by lmbd for σ²ʏ={_fmt(sigma2)}, ν²={_fmt(nu2)}")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8, loc="upper right")

        out_path = out_dir / f"GP_RQ_tau_alpha_by_lmbd_for_σ²ʏ={_fmt(sigma2)}_ν²={_fmt(nu2)}.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        out_paths.append(out_path)
    return out_paths


def plot_log_tau_log_alpha_by_lmbd(run_names: set[str] | None = None):
    out_dir = ARTIFACT_PLOTS_ROOT / 'hyp/tau_alpha_by_lmbd'
    out_dir.mkdir(parents=True, exist_ok=True)

    def _fmt(v: float) -> str:
        return str(int(v)) if float(v).is_integer() else f"{v:g}"

    def _first(name: str, pats):
        for pat in pats:
            m = re.search(pat, name)
            if m is not None:
                try:
                    return float(m.group(1))
                except Exception:
                    pass
        return None

    def _tau_alpha_color(tau: float, alpha: float, vmax: float):
        r = float(tau) / float(vmax)
        b = float(alpha) / float(vmax)
        return (1.0 - b, 1.0 - max(r, b), 1.0 - r)

    def _lmbd_level(lmbd: float) -> float:
        if lmbd <= 0:
            return 0.0
        return float(np.clip(1.0 + np.log10(float(lmbd) / 0.01), 1.0, 3.0))

    rows = []
    for run_dir, cfg, actual_model in _iter_run_cfgs(model_type="GP_RQ", run_names=run_names):
        if actual_model != "GP_RQ":
            continue
        ds_name = Path(str(cfg.get("dataset_path", ""))).name
        tau_true = _first(ds_name, [r"τ([0-9.]+)", r"tau([0-9.]+)"])
        alpha_true = _first(ds_name, [r"α([0-9.]+)", r"alpha([0-9.]+)"])
        nu2 = _first(ds_name, [r"ν²([0-9.]+)", r"nu²([0-9.]+)", r"ν\^2([0-9.]+)", r"nu\^2([0-9.]+)", r"nu2([0-9.]+)"])
        sigma2 = _first(ds_name, [r"σ²ʏ([0-9.]+)", r"σ\^2Y([0-9.]+)", r"sigma²ʏ([0-9.]+)", r"sigma\^2Y([0-9.]+)", r"sigma2Y([0-9.]+)"])
        if None in {tau_true, alpha_true, nu2, sigma2}:
            continue
        final_path = run_dir / "gp_hyper_final.json"
        if not final_path.exists():
            continue
        try:
            final = json.loads(final_path.read_text(encoding="utf-8"))
            tau_learned = float(final["tau"])
            alpha_learned = float(final["alpha"])
            lmbd = float(final.get("ent_lambda", cfg.get("train", {}).get("gp_ent_lambda", 0.0)))
        except Exception:
            continue
        if tau_learned <= 0 or alpha_learned <= 0:
            continue
        rows.append(
            {
                "tau_true": float(tau_true),
                "alpha_true": float(alpha_true),
                "tau_learned": tau_learned,
                "alpha_learned": alpha_learned,
                "nu2": float(nu2),
                "sigma2y": float(sigma2),
                "lmbd": lmbd,
            }
        )

    if not rows:
        return []

    out_paths = []
    combos = sorted({(float(r["sigma2y"]), float(r["nu2"])) for r in rows})
    for sigma2, nu2 in combos:
        group = [
            r for r in rows
            if abs(float(r["sigma2y"]) - sigma2) <= 1e-12
            and abs(float(r["nu2"]) - nu2) <= 1e-12
        ]
        if not group:
            continue
        tau_alpha_pairs = sorted({(float(r["tau_true"]), float(r["alpha_true"])) for r in group})
        vmax = max([5.0] + [t for t, _ in tau_alpha_pairs] + [a for _, a in tau_alpha_pairs])

        fig, ax = plt.subplots(figsize=(8, 8))
        for tau_true, alpha_true in tau_alpha_pairs:
            pair_rows = sorted(
                [
                    r for r in group
                    if abs(float(r["tau_true"]) - tau_true) <= 1e-12
                    and abs(float(r["alpha_true"]) - alpha_true) <= 1e-12
                ],
                key=lambda r: float(r["lmbd"]),
            )
            if not pair_rows:
                continue
            color = _tau_alpha_color(tau_true, alpha_true, vmax)
            xs = np.asarray([float(r["tau_learned"]) for r in pair_rows], dtype=float)
            ys = np.asarray([float(r["alpha_learned"]) for r in pair_rows], dtype=float)
            ls = np.asarray([float(r["lmbd"]) for r in pair_rows], dtype=float)

            ax.plot(xs, ys, color=color, linewidth=1.8, alpha=0.95, label=f"(τ, α) = ({_fmt(tau_true)}, {_fmt(alpha_true)})")
            for x, y, lmbd in zip(xs, ys, ls):
                g = 1.0 - _lmbd_level(float(lmbd)) / 3.0
                ax.scatter([x], [y], s=42, color=[(g, g, g)], edgecolors="k", linewidths=0.35, alpha=0.98, zorder=3)
                ax.text(float(x) * 1.03, float(y) * 1.03, _fmt(lmbd), fontsize=8, alpha=0.85, ha="left", va="bottom")

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_box_aspect(1)
        ax.set_xlabel("τ")
        ax.set_ylabel("α")
        ax.set_title(f"GP_RQ: log τ vs log α by lmbd for σ²ʏ={_fmt(sigma2)}, ν²={_fmt(nu2)}")
        ax.grid(True, alpha=0.25, which="both")
        ax.legend(fontsize=8, loc="upper right")

        out_path = out_dir / f"GP_RQ_log_tau_log_alpha_by_lmbd_for_σ²ʏ={_fmt(sigma2)}_ν²={_fmt(nu2)}.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        out_paths.append(out_path)
    return out_paths


def plot_reg_star_dag_vs_reg_dag_pi_by_tau_alpha_each_lmbd(
    run_names: set[str] | None = None,
):
    def _fmt(v: float) -> str:
        return str(int(v)) if float(v).is_integer() else f"{v:g}"

    def _lmbd_level(lmbd: float) -> float:
        if lmbd <= 0:
            return 0.0
        return float(np.clip(1.0 + np.log10(float(lmbd) / 0.01), 1.0, 3.0))

    def _first(name: str, pats):
        for pat in pats:
            m = re.search(pat, name)
            if m is not None:
                try:
                    return float(m.group(1))
                except Exception:
                    pass
        return None

    def _tau_alpha_color(tau: float, alpha: float, vmax: float):
        r = float(tau) / float(vmax)
        b = float(alpha) / float(vmax)
        return (1.0 - b, 1.0 - max(r, b), 1.0 - r)

    records = []
    for run_dir, cfg, actual_model in _iter_run_cfgs(model_type="GP_RQ", run_names=run_names):
        if actual_model != "GP_RQ":
            continue
        ds_name = Path(str(cfg.get("dataset_path", ""))).name
        tau = _first(ds_name, [r"τ([0-9.]+)", r"tau([0-9.]+)"])
        alpha = _first(ds_name, [r"α([0-9.]+)", r"alpha([0-9.]+)"])
        nu2 = _first(ds_name, [r"ν²([0-9.]+)", r"nu²([0-9.]+)", r"ν\^2([0-9.]+)", r"nu\^2([0-9.]+)", r"nu2([0-9.]+)"])
        sigma2 = _first(ds_name, [r"σ²ʏ([0-9.]+)", r"σ\^2Y([0-9.]+)", r"sigma²ʏ([0-9.]+)", r"sigma\^2Y([0-9.]+)", r"sigma2Y([0-9.]+)"])
        if None in {tau, alpha, nu2, sigma2}:
            continue

        ts_path = run_dir / "ts" / "TS_K1.npz"
        dec_path = run_dir / "ts" / "DEC_K1.npz"
        if (not ts_path.exists()) or (not dec_path.exists()):
            continue
        try:
            with np.load(dec_path) as ddc:
                if ("reg_star_dag" not in ddc) or ("reg_dag_pi" not in ddc):
                    continue
                reg_star_dag = np.asarray(ddc["reg_star_dag"], dtype=float)
                reg_dag_pi = np.asarray(ddc["reg_dag_pi"], dtype=float)
                val_sd = float(np.nanmean(np.cumsum(reg_star_dag, axis=-1)[..., -1]))
                val_dp = float(np.nanmean(np.cumsum(reg_dag_pi, axis=-1)[..., -1]))
        except Exception:
            continue

        lmbd = cfg.get("train", {}).get("gp_ent_lambda", 0.0)
        gp_final = run_dir / "gp_hyper_final.json"
        if gp_final.exists():
            try:
                lmbd = float(json.loads(gp_final.read_text(encoding="utf-8")).get("ent_lambda", lmbd))
            except Exception:
                pass
        try:
            lmbd = float(lmbd)
        except Exception:
            lmbd = 0.0

        records.append({
            "tau": float(tau),
            "alpha": float(alpha),
            "sigma2": float(sigma2),
            "nu2": float(nu2),
            "lmbd": lmbd,
            "reg_star_dag": float(val_sd),
            "reg_dag_pi": float(val_dp),
        })

    if not records:
        return []

    out_dir = ARTIFACT_PLOTS_ROOT / 'ts/reg*†_reg†ᴨ_by_τ_α_each_lmbd'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_paths = []

    combos = sorted({(r["sigma2"], r["nu2"]) for r in records})
    for sigma2, nu2 in combos:
        rows = [
            r for r in records
            if abs(float(r["sigma2"]) - float(sigma2)) <= 1e-12
            and abs(float(r["nu2"]) - float(nu2)) <= 1e-12
        ]
        if not rows:
            continue
        tau_alpha_pairs = sorted({(r["tau"], r["alpha"]) for r in rows})
        vmax = max([1.0] + [t for t, _ in tau_alpha_pairs] + [a for _, a in tau_alpha_pairs])

        fig, ax = plt.subplots(figsize=(8, 8))
        fig.subplots_adjust(right=0.78)
        all_vals = []
        baseline_lines = []
        for tau, alpha in tau_alpha_pairs:
            pair_rows = sorted(
                [r for r in rows if abs(float(r["tau"]) - float(tau)) <= 1e-12 and abs(float(r["alpha"]) - float(alpha)) <= 1e-12],
                key=lambda r: float(r["lmbd"]),
            )
            if not pair_rows:
                continue
            color = _tau_alpha_color(tau, alpha, vmax)
            xs = np.asarray([float(r["reg_star_dag"]) for r in pair_rows], dtype=float)
            ys = np.asarray([float(r["reg_dag_pi"]) for r in pair_rows], dtype=float)
            ls = np.asarray([float(r["lmbd"]) for r in pair_rows], dtype=float)
            all_vals.extend(xs.tolist())
            all_vals.extend(ys.tolist())
            zero_idx = np.where(np.isclose(ls, 0.0, atol=1e-12))[0]
            if zero_idx.size:
                baseline_lines.append((color, float(xs[int(zero_idx[0])] + ys[int(zero_idx[0])])))

            for i in range(len(pair_rows) - 1):
                ax.annotate(
                    "",
                    xy=(xs[i + 1], ys[i + 1]),
                    xytext=(xs[i], ys[i]),
                    arrowprops={"arrowstyle": "->", "color": color, "lw": 1.8, "alpha": 0.95, "shrinkA": 0, "shrinkB": 0},
                    zorder=2,
                )
            ax.plot([], [], color=color, linewidth=2.0, label=f"(τ, α) = ({_fmt(tau)}, {_fmt(alpha)})")
            for x, y, lmbd in zip(xs, ys, ls):
                g = 1.0 - _lmbd_level(float(lmbd)) / 3.0
                ax.scatter([x], [y], s=42, color=[(g, g, g)], edgecolors="k", linewidths=0.35, alpha=0.98, zorder=3)

        ax.axhline(0.0, color="black", linewidth=1.0, alpha=0.35)
        ax.axvline(0.0, color="black", linewidth=1.0, alpha=0.35)
        ax.set_xlabel("reg*†")
        ax.set_ylabel("reg†ᴨ")
        ax.set_title(f"GP_RQ: reg*† vs reg†ᴨ by τ, α and lmbd for σ²ʏ={_fmt(sigma2)}, ν²={_fmt(nu2)}")
        ax.grid(True, alpha=0.25)
        if all_vals:
            lo, hi = float(np.nanmin(all_vals)), float(np.nanmax(all_vals))
            if abs(hi - lo) <= 1e-12:
                lo, hi = lo - 1.0, hi + 1.0
            pad = 0.05 * (hi - lo)
            lo, hi = lo - pad, hi + pad
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            for color, z0 in baseline_lines:
                ax.plot([lo, hi], [z0 - lo, z0 - hi], linestyle="--", linewidth=1.2, alpha=0.35, color=color, zorder=1)
        ax.set_box_aspect(1)
        ax.legend(fontsize=8, loc="upper right")

        pos = ax.get_position()
        plane_size = 0.10
        plane_ax = fig.add_axes([pos.x1 + 0.03, pos.y0 + 0.5 * pos.height - 0.5 * plane_size, plane_size, plane_size])
        grid_n = 40
        gx = np.linspace(0.0, vmax, grid_n)
        gy = np.linspace(0.0, vmax, grid_n)
        img = np.zeros((grid_n, grid_n, 3), dtype=float)
        for i, t in enumerate(gy):
            for j, a in enumerate(gx):
                img[i, j] = _tau_alpha_color(t, a, vmax)
        plane_ax.imshow(img, origin="lower", extent=[0.0, gx[-1], 0.0, gy[-1]], aspect="equal")
        plane_ax.set_xticks([0.0, gx[-1]])
        plane_ax.set_yticks([0.0, gy[-1]])
        plane_ax.tick_params(labelsize=7, pad=1)
        plane_ax.set_xlabel("α", fontsize=8, labelpad=1)
        plane_ax.set_ylabel("τ", fontsize=8, labelpad=1)

        cbar_w = 0.012
        cax_lmbd = fig.add_axes([pos.x1 + 0.03 + plane_size + 0.03, pos.y0, cbar_w, pos.height])
        cb_lmbd = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(vmin=0.0, vmax=3.0), cmap=plt.cm.Greys), cax=cax_lmbd)
        cb_lmbd.ax.tick_params(labelsize=8)
        cax_lmbd.text(0.5, -0.045, "lmbd", transform=cax_lmbd.transAxes, ha="center", va="top")
        cb_lmbd.set_ticks([0.0, 1.0, 2.0, 3.0])
        cb_lmbd.set_ticklabels(["0", "0.01", "0.1", "1"])

        out_path = out_dir / f"GP_RQ_reg*†_reg†ᴨ_by_τ_α_each_lmbd_for_σ²ʏ={_fmt(sigma2)}_ν²={_fmt(nu2)}.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        out_paths.append(out_path)
    return out_paths


def plot_reg_scatter_components(model_type: str = "GP", run_names: set[str] | None = None):
    x_pi, y_sd, y_dp = [], [], []
    for run_dir, _cfg, _actual_model in _iter_run_cfgs(model_type=model_type, run_names=run_names):
        ts_path = run_dir / "ts" / "TS_K1.npz"
        dec_path = run_dir / "ts" / "DEC_K1.npz"
        if (not ts_path.exists()) or (not dec_path.exists()):
            continue
        try:
            with np.load(ts_path) as dts:
                key = "reg_star_pi" if "reg_star_pi" in dts else ("regret" if "regret" in dts else None)
                if key is None:
                    continue
                reg_star_pi = np.asarray(dts[key], dtype=float)
            with np.load(dec_path) as ddc:
                if ("reg_star_dag" not in ddc) or ("reg_dag_pi" not in ddc):
                    continue
                reg_star_dag = np.asarray(ddc["reg_star_dag"], dtype=float)
                reg_dag_pi = np.asarray(ddc["reg_dag_pi"], dtype=float)
        except Exception:
            continue
        x_pi.append(_trimmed_mean(np.cumsum(reg_star_pi, axis=-1)[..., -1], trim_ratio=0.05))
        y_sd.append(_trimmed_mean(np.cumsum(reg_star_dag, axis=-1)[..., -1], trim_ratio=0.05))
        y_dp.append(_trimmed_mean(np.cumsum(reg_dag_pi, axis=-1)[..., -1], trim_ratio=0.05))

    if not x_pi:
        return None

    x_pi = np.asarray(x_pi, dtype=float)
    y_sd = np.asarray(y_sd, dtype=float)
    y_dp = np.asarray(y_dp, dtype=float)

    plt.figure(figsize=(8, 8))
    plt.scatter(x_pi, y_sd, s=28, c="green", alpha=0.8, label=r"$\mathrm{reg}^{*,\dagger}$")
    plt.scatter(x_pi, y_dp, s=28, c="gold", alpha=0.8, label=r"$\mathrm{reg}^{\dagger,\pi}$")
    plt.axhline(0.0, color="black", linewidth=1.0, alpha=0.5)
    plt.axvline(0.0, color="black", linewidth=1.0, alpha=0.5)
    plt.xlabel(r"$\mathrm{reg}^{*,\pi}$")
    plt.ylabel("component regret")
    plt.title(f"{model_type}: regret-component scatter")
    plt.grid(True, alpha=0.25)
    plt.legend()

    out_dir = ARTIFACT_PLOTS_ROOT / 'ts/reg_scatter'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{model_type}_reg_scatter_components.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path


def plot_reg_scatter_single_run(run_dir: str | Path):
    run_dir = Path(run_dir)
    ts_path = run_dir / "ts" / "TS_K1.npz"
    dec_path = run_dir / "ts" / "DEC_K1.npz"
    if (not ts_path.exists()) or (not dec_path.exists()):
        return None

    with np.load(ts_path) as dts:
        key = "reg_star_pi" if "reg_star_pi" in dts else ("regret" if "regret" in dts else None)
        if key is None:
            return None
        reg_star_pi = np.asarray(dts[key], dtype=float)
    with np.load(dec_path) as ddc:
        if ("reg_star_dag" not in ddc) or ("reg_dag_pi" not in ddc):
            return None
        reg_star_dag = np.asarray(ddc["reg_star_dag"], dtype=float)
        reg_dag_pi = np.asarray(ddc["reg_dag_pi"], dtype=float)

    x_pi = np.cumsum(reg_star_pi, axis=-1)[..., -1]
    y_sd = np.cumsum(reg_star_dag, axis=-1)[..., -1]
    y_dp = np.cumsum(reg_dag_pi, axis=-1)[..., -1]

    plt.figure(figsize=(8, 8))
    plt.scatter(x_pi, y_sd, s=22, c="green", alpha=0.75, label=r"$\mathrm{reg}^{*,\dagger}$")
    plt.scatter(x_pi, y_dp, s=22, c="gold", alpha=0.75, label=r"$\mathrm{reg}^{\dagger,\pi}$")
    plt.axhline(0.0, color="black", linewidth=1.0, alpha=0.5)
    plt.axvline(0.0, color="black", linewidth=1.0, alpha=0.5)
    plt.xlabel(r"$\mathrm{reg}^{*,\pi}$")
    plt.ylabel("component regret")
    plt.title(run_dir.name)
    plt.grid(True, alpha=0.25)
    plt.legend()

    out_dir = ARTIFACT_PLOTS_ROOT / 'ts/reg_scatter'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{run_dir.name}_reg_scatter_components.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path


__all__ = [
    "plot_ts",
    "plot_regret_hyp",
    "plot_regret_hyp_add",
    "plot_tau1_tau2_by_lmbd",
    "plot_regret_hyp_hyp",
    "plot_regret_components_lmbd_by_tau",
    "plot_lmbd_reg_by_tau_components",
    "plot_reg_star_dag_vs_reg_dag_pi_by_tau_each_lmbd",
    "plot_reg_star_dag_vs_reg_dag_pi_by_tau1_tau2_each_lmbd",
    "plot_reg_scatter_components",
    "plot_reg_scatter_single_run",
]
