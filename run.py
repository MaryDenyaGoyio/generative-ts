"""
USE:
  python run.py -c <config>
  python run.py -r <checkpoint>

EX:
  python run.py
  python run.py -c vrnn
  python run.py -r 250925_114532_VRNN_stdY1
"""

import argparse
import json
import sys
from pathlib import Path

project_root = Path(__file__).parent
sys.path.append(str(project_root))

repos_dir = project_root / "repos"
if repos_dir.exists() and str(repos_dir) not in sys.path:   sys.path.append(str(repos_dir))

from generative_ts.train import train_model
from generative_ts.utils.checkpoint import load_model_from_checkpoint


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Training script for generative time series models")
    parser.add_argument('-c', '--config', help='Config name or path')
    parser.add_argument('-r', '--resume', help='Checkpoint name or path')
    return parser.parse_args()


def resolve_path(name: str | None, *, base: str = "", suffix: str | None = None, fuzzy: bool = False, files_only: bool = False) -> Path:
    def valid(p: Path) -> bool:
        return p.exists() and (not files_only or p.is_file())

    if name is None:
        return Path("")

    path = Path(name)
    if valid(path):  return path

    if not base:  return path

    base_path = Path(base)
    for p in [base_path / f"{name}{suffix}" if suffix and not name.endswith(suffix) else None, base_path / name]:
        if p and valid(p):  return p

    if fuzzy:
        for p in base_path.glob(f"*{name}*"):   
            if valid(p):  return p

    return path


# ---------------- Resume ----------------
def prepare_resume(checkpoint_name: str):
    ckpt_path = resolve_path(checkpoint_name, base='generative_ts/saves', fuzzy=True)

    if not ckpt_path.exists():
        if ckpt_path and str(ckpt_path) != ".":    print(f"Checkpoint not found: {ckpt_path}")
        saves_dir = Path('generative_ts/saves')
        if saves_dir.exists():
            candidates = sorted(p for p in saves_dir.iterdir() if p.is_dir())
            if not candidates:
                print("No checkpoints found")
                sys.exit(1)
            print("Available checkpoints:")
            for idx, entry in enumerate(candidates, 1):
                print(f"  {idx}: {entry.name}")

            while True:
                choice = input("Select checkpoint number: ").strip()
                if not choice.isdigit():
                    print("Please enter a valid number.")
                    continue
                choice_idx = int(choice)
                if 1 <= choice_idx <= len(candidates):
                    ckpt_path = candidates[choice_idx - 1]
                    break
                print("Choice out of range. Try again.")
        else:
            sys.exit(1)

    resume = load_model_from_checkpoint(ckpt_path)
    config = resume['config']
    config.update({
        'resume': True,
        'resume_epoch': resume['epoch'],
        'resume_losses': resume.get('all_losses', {}),
        'resume_path': str(ckpt_path),
        'loaded_model': resume['model'],
    })
    return config


# ---------------- New ----------------
def prepare_new(config_name: str, args: argparse.Namespace):
    config_path = resolve_path(config_name, base='generative_ts/config', suffix='.json', files_only=True)

    if not config_path.exists() or not config_path.is_file():
        if config_path and str(config_path) != ".":    print(f"Config file not found: {config_path}")
        config_dir = Path('generative_ts/config')
        if config_dir.exists():
            candidates = sorted(config_dir.glob('*.json'))
            if not candidates:
                print("No config files found")
                sys.exit(1)
            print("Available config files:")
            for idx, entry in enumerate(candidates, 1):
                print(f"  {idx}: {entry.name}")

            while True:
                choice = input("Select config number: ").strip()
                if not choice.isdigit():
                    print("Please enter a valid number.")
                    continue
                choice_idx = int(choice)
                if 1 <= choice_idx <= len(candidates):
                    config_path = candidates[choice_idx - 1]
                    break
                print("Choice out of range. Try again.")
        else:
            sys.exit(1)

    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)

    config['resume'] = False
    return config


def main() -> None:
    args = parse_arguments()
    config = prepare_resume(args.resume) if args.resume else prepare_new(args.config, args)

    print("-" * 50)
    print("Experiment Configuration:")
    if config.get('resume'):    print(f"[RESUME] : {Path(config['resume_path']).name} epoch {config['resume_epoch']}")
    print(json.dumps({k: v for k, v in config.items() if not k.startswith('resume_') and k != 'loaded_model'}, indent=2))
    print("-" * 50)

    train_model(config)

    print(f"✅ [END] {config['model_type']} training ended")


if __name__ == '__main__':
    main()
