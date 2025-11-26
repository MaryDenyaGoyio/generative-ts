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

project_root = Path(__file__).parent
sys.path.append(str(project_root))

repos_dir = project_root / "repos"
if repos_dir.exists() and str(repos_dir) not in sys.path:
    sys.path.append(str(repos_dir))

from generative_ts.bandit.ts import run_ts as run_thompson_sampling


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Thompson Sampling experiments")
    parser.add_argument('-c', '--config', help='Baseline name (ar1/gp) or checkpoint name/path')

    parser.add_argument('--num-arms', type=int, default=1, help='Number of arms')
    parser.add_argument('--instances', type=int, default=100, nargs='+', help='Single count (e.g., 1000 -> 0..999) or explicit indices')
    parser.add_argument('--repeats', type=int, default=1, help='Number of stochastic repetitions per instance')
    parser.add_argument('--plot', action='store_true', help='Generate diagnostic plots after running TS')
    parser.add_argument('--force', action='store_true', help='Recompute even if cached results exist')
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


def prompt_for_config() -> str | None:
    baseline_options = ['ar1', 'gp']
    saves_dir = project_root / "generative_ts" / "saves"

    entries: list[tuple[str, str]] = [(f"[baseline] {opt}", opt) for opt in baseline_options]

    if saves_dir.exists():
        for run_path in sorted(p for p in saves_dir.iterdir() if p.is_dir() and p.name != '_fail'):
            entries.append((f"[checkpoint] {run_path.name}", str(run_path)))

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
                for entry in sorted(p for p in saves_dir.iterdir() if p.is_dir()):
                    print(f"   {entry.name}")
            sys.exit(1)
        run_path = run_candidate
        run_label = run_candidate.name

    if baseline:
        dataset_path = select_dataset(baseline, dataset_root)

    return run_label, run_path, dataset_path


def main() -> None:
    args = parse_arguments()

    cfg_arg = args.config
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
