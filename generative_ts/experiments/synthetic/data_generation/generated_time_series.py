from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from generative_ts.infrastructure.datasets import save_generated_dataset
from generative_ts.modeling.processes import AR1, GP, GP_ADD, GP_MATERN, GP_RQ
from generative_ts.paths import DATASETS_ROOT


def _fmt_val(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


def _build_process(process: str, data_config: dict):
    sigma2 = data_config.get("sigma2_Y")
    if sigma2 is None:
        sigma2 = float(data_config.get("std_Y", 1.0)) ** 2

    if process == "gp":
        generator = GP(**data_config)
        nu2 = float(data_config["v"]) ** 2
        label = (
            f"T{_fmt_val(data_config['T'])}_\u03c4{_fmt_val(data_config['tau'])}"
            f"_\u03bd\u00b2{_fmt_val(nu2)}_\u03c3\u00b2\u028f{_fmt_val(sigma2)}"
        )
    elif process == "gp_add":
        generator = GP_ADD(**data_config)
        nu2 = float(data_config["v"]) ** 2
        label = (
            f"T{_fmt_val(data_config['T'])}_\u03c4\u2081{_fmt_val(data_config['tau1'])}"
            f"_\u03c4\u2082{_fmt_val(data_config['tau2'])}_\u03bd\u00b2{_fmt_val(nu2)}"
            f"_\u03c3\u00b2\u028f{_fmt_val(sigma2)}"
        )
    elif process == "gp_rq":
        generator = GP_RQ(**data_config)
        nu2 = float(data_config["v"]) ** 2
        label = (
            f"T{_fmt_val(data_config['T'])}_\u03c4{_fmt_val(data_config['tau'])}"
            f"_\u03b1{_fmt_val(data_config['alpha'])}_\u03bd\u00b2{_fmt_val(nu2)}"
            f"_\u03c3\u00b2\u028f{_fmt_val(sigma2)}"
        )
    elif process == "gp_matern":
        generator = GP_MATERN(**data_config)
        nu2 = float(data_config["v"]) ** 2
        label = (
            f"T{_fmt_val(data_config['T'])}_\u03c4{_fmt_val(data_config['tau'])}"
            f"_\u03b2{_fmt_val(data_config['beta'])}_\u03bd\u00b2{_fmt_val(nu2)}"
            f"_\u03c3\u00b2\u028f{_fmt_val(sigma2)}"
        )
    elif process == "ar1":
        generator = AR1(**data_config)
        sigma2_state = float(data_config["sigma"]) ** 2
        label = (
            f"T{_fmt_val(data_config['T'])}_\u03c6{_fmt_val(data_config['phi'])}"
            f"_\u03c3\u00b2{_fmt_val(sigma2_state)}_\u03c3\u00b2\u028f{_fmt_val(sigma2)}"
        )
    else:
        raise ValueError(f"Unsupported process: {process}")

    return generator, label


def generate_dataset(
    config_path: str | Path,
    n_samples: int = 10000,
    save_dir: str | Path | None = None,
    process: str = "gp",
):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    data_config = config["data"]
    process = str(config.get("process", process)).lower()
    generator, config_label = _build_process(process, data_config)

    destination = (
        DATASETS_ROOT / process / f"{process}_samples_{config_label}"
        if save_dir is None
        else Path(save_dir)
    )
    outcome, latent, _ = generator.data(n_samples=n_samples)
    samples_y = np.asarray(outcome)
    samples_theta = np.asarray(latent)
    save_generated_dataset(
        destination,
        outcome=samples_y,
        latent=samples_theta,
        config=config,
    )
    return destination, samples_y, samples_theta


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate a synthetic time-series dataset.")
    parser.add_argument("config_path")
    parser.add_argument("n_samples", type=int)
    parser.add_argument("process")
    parser.add_argument("--save-dir")
    args = parser.parse_args()

    dataset_dir, samples_y, samples_theta = generate_dataset(
        args.config_path,
        n_samples=args.n_samples,
        save_dir=args.save_dir,
        process=args.process,
    )
    print(f"Dataset saved to: {dataset_dir}")
    print(f"Y shape: {samples_y.shape}, theta shape: {samples_theta.shape}")


if __name__ == "__main__":
    main()
