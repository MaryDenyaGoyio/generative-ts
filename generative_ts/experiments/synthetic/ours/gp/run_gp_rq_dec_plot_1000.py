from __future__ import annotations
from generative_ts.paths import SAVES_ROOT as ARTIFACT_SAVES_ROOT

from pathlib import Path

from tqdm import tqdm

from generative_ts.methods.entropy_regularization.regret import run_reg_dec
from generative_ts.methods.entropy_regularization.plotting import (
    plot_reg_star_dag_vs_reg_dag_pi_by_tau_alpha_each_lmbd,
    plot_regret_hyp_rq,
    plot_tau_alpha_by_lmbd,
)


from generative_ts.paths import PROJECT_ROOT
SAVE_ROOT = ARTIFACT_SAVES_ROOT / "GP_RQ"


def main() -> None:
    runs = sorted(
        p for p in SAVE_ROOT.glob("*GP_RQ*")
        if p.is_dir() and (p / "gp_hyper_final.json").exists() and (p / "ts" / "TS_K1.npz").exists()
    )
    print(f"[PIPELINE][GP_RQ] DEC target runs={len(runs)}", flush=True)

    dec_bar = tqdm(runs, desc="GP_RQ DEC", unit="run")
    for run_dir in dec_bar:
        updated, total = run_reg_dec(Path(run_dir), idx=None, force=False)
        dec_bar.set_postfix(updated=f"{updated}/{total}")

    print("[PIPELINE][GP_RQ] plot refresh start", flush=True)
    p1 = plot_regret_hyp_rq()
    p2 = plot_reg_star_dag_vs_reg_dag_pi_by_tau_alpha_each_lmbd()
    p3 = plot_tau_alpha_by_lmbd()
    print(f"[PIPELINE][GP_RQ] plots refreshed: lmbd_reg={len(p1)}, reg_scatter={len(p2)}, hyp={len(p3)}", flush=True)


if __name__ == "__main__":
    main()
