from __future__ import annotations

from generative_ts.methods.entropy_regularization.plotting import (
    plot_reg_star_dag_vs_reg_dag_pi_by_tau1_tau2_each_lmbd,
    plot_regret_hyp_add,
)
from generative_ts.experiments.synthetic.ours.gp.run_dec_gp_add_all import main as dec_main
from generative_ts.experiments.synthetic.ours.gp.run_ts_gp_add_all import main as ts_main


def main() -> None:
    print("[PIPELINE][GP_ADD] TS N=1000 start", flush=True)
    ts_main()
    print("[PIPELINE][GP_ADD] DEC start", flush=True)
    dec_main()
    print("[PIPELINE][GP_ADD] plot refresh start", flush=True)
    p1 = plot_regret_hyp_add()
    p2 = plot_reg_star_dag_vs_reg_dag_pi_by_tau1_tau2_each_lmbd()
    print(f"[PIPELINE][GP_ADD] plots refreshed: lmbd_reg={len(p1)}, reg_scatter={len(p2)}", flush=True)


if __name__ == "__main__":
    main()
