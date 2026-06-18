from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from generative_ts.bandit.dec import run_reg_dec
from generative_ts.bandit.plot import plot_regret_hyp, plot_ts


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    main260306 = root / "LaTeX" / "Bayesian_Generative_TS" / "MAIN" / "260306"
    main260306.mkdir(parents=True, exist_ok=True)

    run_names: set[str] = set()
    for nu2 in [0, 1, 2, 3, 4, 5, 10]:
        for p in (root / "generative_ts" / "artifacts" / "saves" / "GP").iterdir():
            if not p.is_dir():
                continue
            name = p.name
            if f"τ1_ν²{nu2}_σ²ʏ0.1" in name:
                run_names.add(name)

    plot_regret_hyp(by="nu2", run_names=run_names, model_type="GP")
    src = root / "generative_ts" / "artifacts" / "plots" / "ts" / "lmbd_reg_by_ν²" / "GP_lmbd_reg_by_ν²_for_τ=1_σ²ʏ=0.1.png"
    (main260306 / src.name).write_bytes(src.read_bytes())

    runs = [
        root / "generative_ts" / "artifacts" / "saves" / "GP" / "260306_032143_GP_lmbd1_data_gp_T300_τ5_ν²0_σ²ʏ0.1",
        root / "generative_ts" / "artifacts" / "saves" / "GP" / "260306_040824_GP_lmbd1_data_gp_T300_τ1_ν²10_σ²ʏ0.1",
    ]

    for run_dir in runs:
        payload = run_reg_dec(run_dir, idx=0, save_to_dec=True)
        payload["ckpt"] = str(run_dir.name)
        out = Path(plot_ts(payload, idx=0))
        (main260306 / out.name).write_bytes(out.read_bytes())

        t = np.arange(1, len(payload["reg_star_pi"]) + 1)
        fig, ax = plt.subplots(figsize=(9, 5.5))
        ax.plot(
            t,
            np.cumsum(payload["reg_star_pi"]),
            c="blue",
            linewidth=2.0,
            label="cum reg_pi",
        )
        ax.plot(
            t,
            np.cumsum(payload["reg_star_dag"]),
            c="green",
            linewidth=1.8,
            label="cum reg_star_dag",
        )
        ax.plot(
            t,
            np.cumsum(payload["reg_dag_pi"]),
            c="goldenrod",
            linewidth=1.8,
            label="cum reg_dag_pi",
        )
        ax.set_xlabel("t")
        ax.set_ylabel("cumulative regret")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=10)
        ax.set_title(run_dir.name)
        overlay_name = f"GP_reg_components_idx_overlay_{run_dir.name}.png"
        fig.savefig(main260306 / overlay_name, dpi=150, bbox_inches="tight")
        plt.close(fig)

    print("done")


if __name__ == "__main__":
    main()
