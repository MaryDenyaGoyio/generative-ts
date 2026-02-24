"""
USE:
  python run_ts.py -c <name-or-path> [options]

EX:
  python run_ts.py -c ar1
  python run_ts.py -c 250925_114532_VRNN_stdY1
  python run_ts.py -c generative_ts/saves/250925_114532_VRNN_stdY1 
"""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

project_root = Path(__file__).parent
sys.path.append(str(project_root))

repos_dir = project_root / "repos"
if repos_dir.exists() and str(repos_dir) not in sys.path:
    sys.path.append(str(repos_dir))

from generative_ts.bandit.ts import run_ts as run_thompson_sampling


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Thompson Sampling experiments")
    parser.add_argument('target', nargs='?', help='Baseline (ar1/gp) or checkpoint name/path')
    parser.add_argument('-c', '--config', help='Baseline name (ar1/gp) or checkpoint name/path')
    parser.add_argument('--compare', action='store_true', help='Compare mean regret across runs (grouped by model)')

    parser.add_argument('--num-arms', type=int, default=1, help='Number of arms')
    parser.add_argument('--instances', type=int, default=100, nargs='+', help='Single count (e.g., 1000 -> 0..999) or explicit indices')
    parser.add_argument('--repeats', type=int, default=1, help='Number of stochastic repetitions per instance')
    parser.add_argument('--gp-tau', type=float, help='Override GP tau when using baseline=gp')
    parser.add_argument('--plot', action='store_true', help='Generate diagnostic plots after running TS')
    parser.add_argument('--force', action='store_true', help='Recompute even if cached results exist')
    parser.add_argument('--all', action='store_true', help='Run TS for all matching checkpoints')
    parser.add_argument('--model-type', type=str, help='Filter checkpoints by model_type (e.g., GP, GPP_VAE)')
    parser.add_argument('--date', type=str, help='Filter checkpoints by YYMMDD prefix')
    parser.add_argument('--max-parallel', type=int, default=1, help='Max parallel TS runs when using --all')
    return parser.parse_args()


def resolve_path(name: str, *, base: Path | None = None, fuzzy: bool = False) -> Path:
    path = Path(name)
    if path.exists():
        return path

    if base is None:
        return path

    candidate = base / name
    if candidate.exists():
        return candidate

    if fuzzy:
        matches = sorted(p for p in base.glob(f"*{name}*") if p.exists())
        if matches:
            return matches[0]
        matches = sorted(p for p in base.rglob(f"*{name}*") if p.exists())
        if matches:
            return matches[0]

    return candidate


def compute_instance_indices(num_arms: int, instances: list[int] | int | None) -> list[int] | None:
    if instances is None:
        return None
    if isinstance(instances, int):
        limit = instances
        step = 1 if num_arms == 1 else num_arms
        return list(range(0, limit, step))
    if len(instances) == 1:
        limit = instances[0]
        step = 1 if num_arms == 1 else num_arms
        return list(range(0, limit, step))
    return list(instances)


def select_dataset(baseline: str, dataset_root: Path) -> Path:
    if not dataset_root.exists():
        print(f"Dataset root not found: {dataset_root}")
        sys.exit(1)

    if baseline.lower() == "gp":
        gp_root = dataset_root / "gp_data"
        if gp_root.exists():
            dataset_root = gp_root

    candidates = sorted(d for d in dataset_root.iterdir() if d.is_dir() and d.name.lower().startswith(baseline.lower()))
    if not candidates:
        print(f"No datasets found starting with '{baseline}' in {dataset_root}")
        sys.exit(1)

    print(f"Found {len(candidates)} dataset(s) for baseline '{baseline}':")
    for idx, cand in enumerate(candidates, 1):
        print(f"  {idx}: {cand.name}")

    while True:
        choice = input("Select dataset number: ").strip()
        if not choice.isdigit():
            print("Please enter a valid number.")
            continue
        choice_idx = int(choice)
        if 1 <= choice_idx <= len(candidates):
            return candidates[choice_idx - 1]
        print("Choice out of range. Try again.")


def _iter_run_dirs(saves_dir: Path):
    if not saves_dir.exists():
        return []
    run_dirs = []
    for cfg_path in saves_dir.rglob("config.json"):
        run_dir = cfg_path.parent
        if run_dir.name in {'_fail', '_past'}:
            continue
        if any(part in {'_fail', '_past'} for part in run_dir.parts):
            continue
        run_dirs.append(run_dir)
    return sorted(set(run_dirs))


def _read_model_type(run_dir: Path) -> str:
    cfg_path = run_dir / "config.json"
    if not cfg_path.exists():
        return "UNKNOWN"
    try:
        cfg = json.loads(cfg_path.read_text())
    except Exception:
        return "UNKNOWN"
    model_type = str(cfg.get("model_type", "UNKNOWN"))
    if model_type in {"GP_HYPER", "GP"}:
        return "GP"
    return model_type


def _latest_date_prefix(run_dirs: list[Path]) -> str | None:
    dates = []
    for d in run_dirs:
        parts = d.name.split("_")
        if parts and len(parts[0]) == 6 and parts[0].isdigit():
            dates.append(parts[0])
    return max(dates) if dates else None


def prompt_for_config() -> str | None:
    baseline_options = ['ar1', 'gp']
    saves_dir = project_root / "generative_ts" / "saves"

    entries: list[tuple[str, str]] = [(f"[baseline] {opt}", opt) for opt in baseline_options]

    if saves_dir.exists():
        for run_path in _iter_run_dirs(saves_dir):
            name = run_path.name
            parts = name.split("_")
            if len(parts) >= 3:
                date = parts[0]
                model = "_".join(parts[2:])
                label = f"{date}: {model}"
            else:
                label = name
            entries.append((f"[checkpoint] {label}", str(run_path)))

    if not entries:
        print("No baselines or checkpoints available.")
        return None

    print("Available configurations:")
    for idx, (label, _) in enumerate(entries, 1):
        print(f"  {idx}: {label}")

    while True:
        try:
            choice = input("Select number or enter name/path: ").strip()
        except EOFError:
            return None
        if not choice:
            return None
        if choice.isdigit():
            index = int(choice)
            if 1 <= index <= len(entries):
                return entries[index - 1][1]
            print("Choice out of range. Try again.")
            continue
        return choice


def prepare_paths(
    run_id: str | None,
    baseline: str | None,
):
    saves_dir = project_root / "generative_ts" / "saves"
    dataset_root = project_root / "generative_ts" / "dataset"

    run_path: Path | None = None
    dataset_path: Path | None = None
    run_label = run_id

    if run_id:
        run_candidate = resolve_path(run_id, base=saves_dir, fuzzy=True)
        if not run_candidate.exists():
            print(f"Checkpoint not found: {run_candidate}")
            if saves_dir.exists():
                print("Available checkpoints:")
                for entry in _iter_run_dirs(saves_dir):
                    print(f"   {entry.name}")
            sys.exit(1)
        run_path = run_candidate
        run_label = run_candidate.name

    if baseline:
        dataset_path = select_dataset(baseline, dataset_root)

    return run_label, run_path, dataset_path


def compare_runs() -> None:
    saves_dir = project_root / "generative_ts" / "saves"
    plots_dir = project_root / "plots" / "regret"
    plots_dir.mkdir(parents=True, exist_ok=True)

    runs = []
    if not saves_dir.exists():
        print("No saves directory.")
        return

    for run_path in _iter_run_dirs(saves_dir):
        config_path = run_path / "config.json"
        ts_path = run_path / "ts" / "TS_K1.npz"
        if not config_path.exists() or not ts_path.exists():
            continue
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        model_type = cfg.get("model_type", "UNKNOWN")
        if model_type == "GP_HYPER":
            model_type = "GP"
        runs.append((model_type, run_path, ts_path))

    if not runs:
        print("No TS results found.")
        return

    grouped = {}
    for model_type, run_path, ts_path in runs:
        grouped.setdefault(model_type, []).append((run_path, ts_path))

    model_types = sorted(grouped.keys())
    if not model_types:
        print("No model types found.")
        return

    print("Available model types:")
    for idx, name in enumerate(model_types, 1):
        print(f"  {idx}: {name}")
    choice = input("Select model number: ").strip()
    if not choice.isdigit():
        print("Invalid choice.")
        return
    sel = int(choice)
    if sel < 1 or sel > len(model_types):
        print("Choice out of range.")
        return
    model_type = model_types[sel - 1]
    items = grouped[model_type]

    plt.figure(figsize=(8, 4))
    json_out = []
    for run_path, ts_path in items:
        data = np.load(ts_path)
        regret = data["regret"]
        cum = np.cumsum(regret, axis=1)
        mean_regret = cum.mean(axis=0)
        label = run_path.name
        plt.plot(mean_regret, linewidth=1.5, label=label)
        json_out.append({
            "run": label,
            "mean_regret": mean_regret.tolist(),
        })

        plt.xlabel("t")
        plt.ylabel("mean cumulative regret")
    plt.title(f"Mean regret - {model_type}")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=7)
    plt.tight_layout()
    out_png = plots_dir / f"{model_type}.png"
    plt.savefig(out_png, dpi=150)
    plt.close()

    out_json = plots_dir / f"{model_type}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"model_type": model_type, "runs": json_out}, f, indent=2)

    print(f"saved: {out_png}")


def _run_ts_worker(run_dir: Path, num_arms: int, instance_indices: list[int] | None, repeats: int, force: bool, make_plots: bool) -> None:
    run_label = run_dir.name
    print(f"[TS START] {run_label}", flush=True)
    run_thompson_sampling(
        run_dir,
        num_arms=num_arms,
        instance_indices=instance_indices,
        n_samples=1,
        n_reps=repeats,
        force_recompute=force,
        make_plots=make_plots,
        run_label=run_label,
    )
    print(f"[TS END] {run_label}", flush=True)


def main() -> None:
    args = parse_arguments()
    if args.all:
        saves_dir = project_root / "generative_ts" / "saves"
        run_dirs = _iter_run_dirs(saves_dir)
        if args.model_type:
            run_dirs = [d for d in run_dirs if _read_model_type(d) == args.model_type]
        date_prefix = args.date or _latest_date_prefix(run_dirs)
        if date_prefix:
            run_dirs = [d for d in run_dirs if d.name.startswith(date_prefix)]
        if not run_dirs:
            print("No matching checkpoints found.")
            return
        print(f"[ALL] runs: {len(run_dirs)} (date={date_prefix or 'ALL'})")
        instance_indices = compute_instance_indices(args.num_arms, args.instances)
        if args.max_parallel <= 1:
            for run_dir in tqdm(run_dirs, desc="TS runs", unit="run"):
                _run_ts_worker(run_dir, args.num_arms, instance_indices, args.repeats, args.force, args.plot)
            return

        from concurrent.futures import ProcessPoolExecutor, as_completed
        max_workers = min(args.max_parallel, len(run_dirs))
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            futures = [
                ex.submit(_run_ts_worker, run_dir, args.num_arms, instance_indices, args.repeats, args.force, args.plot)
                for run_dir in run_dirs
            ]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="TS runs", unit="run"):
                _ = fut.result()
        return

    if args.compare:
        compare_runs()
        return

    cfg_arg = args.config or args.target
    if not cfg_arg:
        cfg_arg = prompt_for_config()
        if not cfg_arg:
            print("No configuration selected. Exiting.")
            sys.exit(1)

    cfg_lower = cfg_arg.lower()
    baseline = cfg_lower if cfg_lower in {'ar1', 'gp'} else None
    run_id = None if baseline else cfg_arg

    run_label, run_path, dataset_path = prepare_paths(run_id, baseline)
    instance_indices = compute_instance_indices(args.num_arms, args.instances)

    summary = {
        "mode": "baseline" if baseline else "checkpoint",
        "source": baseline or run_label,
        "num_arms": args.num_arms,
        "instances": instance_indices if (instance_indices and len(instance_indices) <= 10) else (len(instance_indices) if instance_indices else "auto"),
        "repeats": args.repeats,
        "n_samples": 1,
        "force_recompute": args.force,
        "generate_plots": args.plot,
    }
    if baseline:
        summary["dataset"] = str(dataset_path)
        if args.gp_tau is not None:
            summary["gp_tau_override"] = args.gp_tau

    print("-" * 50)
    print("Thompson Sampling Configuration:")
    print(json.dumps(summary, indent=2))
    print("-" * 50)

    run_kwargs = {
        "num_arms": args.num_arms,
        "instance_indices": instance_indices,
        "n_samples": 1,
        "n_reps": args.repeats,
        "force_recompute": args.force,
        "make_plots": args.plot,
        "gp_tau_override": args.gp_tau,
        "run_label": run_label,
    }

    if baseline:
        run_thompson_sampling(
            run_dir=baseline,
            baseline=baseline,
            dataset_path=str(dataset_path),
            **run_kwargs,
        )
    else:
        run_thompson_sampling(
            run_dir=str(run_path),
            **run_kwargs,
        )

    print("✅ [END] Thompson sampling finished")


if __name__ == '__main__':
    main()
