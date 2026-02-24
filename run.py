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
import math
import re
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
    parser.add_argument('--all', action='store_true', help='Run parallel training (interactive)')
    parser.add_argument('--max-parallel', type=int, default=5, help='Max parallel jobs for --all')
    return parser.parse_args()


def resolve_path(name: str | None, *, base: str = "", suffix: str | None = None, fuzzy: bool = False, files_only: bool = False) -> Path:
    def valid(p: Path) -> bool:
        if not p.exists():
            return False
        if files_only:
            return p.is_file()
        if p.is_dir():
            return (p / "config.json").exists() or (p / "model_LS4.pth").exists()
        return p.is_file()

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
            if valid(p):
                return p
        for p in base_path.rglob(f"*{name}*"):
            if valid(p):
                return p

    return path


# ---------------- Resume ----------------
def prepare_resume(checkpoint_name: str):
    ckpt_path = resolve_path(checkpoint_name, base='generative_ts/saves', fuzzy=True)

    if not ckpt_path.exists():
        if ckpt_path and str(ckpt_path) != ".":    print(f"Checkpoint not found: {ckpt_path}")
        saves_dir = Path('generative_ts/saves')
        if saves_dir.exists():
            candidates = sorted({p.parent for p in saves_dir.rglob("config.json")})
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
    resume_history = resume.get('history', resume.get('all_losses', {}))
    config.update({
        'resume': True,
        'resume_epoch': resume['epoch'],
        'resume_history': resume_history,
        'resume_losses': resume_history,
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


def _select_from_list(title: str, options: list[str]) -> str:
    if not options:
        print(f"No options found: {title}")
        sys.exit(1)
    print(title)
    for idx, entry in enumerate(options, 1):
        print(f"  {idx}: {entry}")
    while True:
        choice = input("Select number: ").strip()
        if not choice.isdigit():
            print("Please enter a valid number.")
            continue
        choice_idx = int(choice)
        if 1 <= choice_idx <= len(options):
            return options[choice_idx - 1]
        print("Choice out of range. Try again.")


def prepare_interactive():
    config_dir = Path('generative_ts/config')
    if not config_dir.exists():
        print("Config directory not found.")
        sys.exit(1)
    config_files = sorted(config_dir.glob('*.json'))
    if not config_files:
        print("No config files found.")
        sys.exit(1)

    # model list (by model_type)
    model_map = {}
    for cfg in config_files:
        try:
            data = json.loads(cfg.read_text())
        except Exception:
            continue
        model_type = str(data.get('model_type', '')).strip()
        if not model_type:
            continue
        model_map.setdefault(model_type, cfg)

    model_choices = [f"{k} ({model_map[k].name})" for k in sorted(model_map.keys())]
    chosen = _select_from_list("Available models:", model_choices)
    model_type = chosen.split(" (", 1)[0]
    config_path = model_map[model_type]

    # dataset list
    dataset_dir = Path('generative_ts/dataset')
    dataset_candidates = []
    if dataset_dir.exists():
        for cfg in dataset_dir.rglob('config.json'):
            if "_past" in cfg.parts:
                continue
            dataset_candidates.append(cfg.parent)
    dataset_candidates = sorted(set(dataset_candidates))
    dataset_choices = [str(p) for p in dataset_candidates]
    dataset_path = _select_from_list("Available datasets:", dataset_choices)

    config = json.loads(config_path.read_text())
    config['resume'] = False
    config['dataset_path'] = dataset_path

    model_key = str(config.get("model_type", "")).upper().replace("-", "_")
    if model_key in {"GPP_VAE", "GPPVAE"}:
        model_cfg = config.setdefault("model", {})
        kernel_cfg = model_cfg.setdefault("kernel", {})
        vae_cfg = model_cfg.setdefault("vae", {})
        optim_cfg = model_cfg.setdefault("optim", {})

        lmbd = _prompt_value_single("1) lmbd", default=0.0)
        if lmbd is not None:
            model_cfg["ent_lambda"] = float(lmbd)

        fix_opts = input("2) fix params [1: tau, 2: nu, 3: sigma²ʏ] (comma/space or Enter to skip): ").strip()
        fix_set = set()
        if fix_opts:
            for tok in re.split(r"[ ,]+", fix_opts):
                if tok in {"1", "2", "3"}:
                    fix_set.add(tok)

        if "1" in fix_set:
            tau = _prompt_value_single("2-1) tau")
            if tau is not None:
                kernel_cfg["length_scale"] = float(tau)
                model_cfg["tau_train"] = False
        if "2" in fix_set:
            nu = _prompt_value_single("2-2) nu")
            if nu is not None:
                kernel_cfg["v"] = float(nu)
                kernel_cfg["v_lr"] = False
        if "3" in fix_set:
            sigma2 = _prompt_value_single("2-3) sigma²ʏ")
            if sigma2 is not None:
                vae_cfg["recon_std"] = math.sqrt(float(sigma2))
                optim_cfg["sigma_y_lr"] = 0.0
    elif model_key == "GP":
        train_cfg = config.setdefault("train", {})
        lmbd = _prompt_value_single("1) lmbd", default=0.0)
        if lmbd is not None:
            train_cfg["gp_ent_lambda"] = float(lmbd)
        fix_opts = input("2) fix params [1: tau, 2: nu, 3: sigma²ʏ] (comma/space or Enter to skip): ").strip()
        fix_set = set()
        if fix_opts:
            for tok in re.split(r"[ ,]+", fix_opts):
                if tok in {"1", "2", "3"}:
                    fix_set.add(tok)
        train_params = ["tau", "v", "sigma_y"]
        if "1" in fix_set:
            tau = _prompt_value_single("2-1) tau")
            if tau is not None:
                train_cfg["gp_init_tau"] = float(tau)
                train_params = [p for p in train_params if p != "tau"]
        if "2" in fix_set:
            nu = _prompt_value_single("2-2) nu")
            if nu is not None:
                train_cfg["gp_init_v"] = float(nu)
                train_params = [p for p in train_params if p != "v"]
        if "3" in fix_set:
            sigma2 = _prompt_value_single("2-3) sigma²ʏ")
            if sigma2 is not None:
                train_cfg["gp_init_sigma_y"] = math.sqrt(float(sigma2))
                train_params = [p for p in train_params if p != "sigma_y"]
        train_cfg["gp_train_params"] = train_params
    return config


def _fmt_val(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def _prompt_value_list(label: str) -> list[float]:
    values: list[float] = []
    while True:
        if not values:
            prompt = f"{label}: "
        else:
            prompt = f"{label} ({', '.join(map(_fmt_val, values))}, ): "
        s = input(prompt).strip()
        if s == "":
            break
        try:
            values.append(float(s))
        except Exception:
            print("Invalid value, stop.")
            break
    return values


def _prompt_value_single(label: str, default: float | None = None) -> float | None:
    while True:
        suffix = f" (default={_fmt_val(default)})" if default is not None else ""
        s = input(f"{label}{suffix}: ").strip()
        if s == "":
            return default
        try:
            return float(s)
        except Exception:
            print("Invalid value. Try again.")


def _choose_from_options(label: str, options: list[float], title: str | None = None) -> float:
    if not options:
        print(f"No options for {label}")
        raise SystemExit(1)
    print(title or f"Not found. {label} options:")
    for idx, v in enumerate(options, 1):
        print(f"  {idx}: {_fmt_val(v)}")
    while True:
        s = input("Select number: ").strip()
        if not s.isdigit():
            print("Please enter a valid number.")
            continue
        i = int(s)
        if 1 <= i <= len(options):
            return options[i - 1]
        print("Choice out of range.")


def _prompt_range(label: str, options: list[float]) -> list[float]:
    options = sorted(options)
    while True:
        s = input(f"{label} [{', '.join(_fmt_val(v) for v in options)}]: ").strip()
        if s == "":
            start = _choose_from_options(label, options, title=f"{label} options:")
        elif s.lower() == "all":
            return options
        try:
            start = float(s) if s != "" else start
        except Exception:
            start = _choose_from_options(label, options)
        if start not in options:
            start = _choose_from_options(label, options)
        s2 = input(f"{_fmt_val(start)} ~ ").strip()
        if s2 == "":
            return [start]
        try:
            end = float(s2)
        except Exception:
            end = _choose_from_options(label, options)
        if end not in options:
            end = _choose_from_options(label, options)
        lo, hi = (start, end) if start <= end else (end, start)
        return [v for v in options if lo <= v <= hi]


def _parse_dataset_params(path: Path) -> tuple[float | None, float | None, float | None]:
    name = path.name
    tau = nu2 = sigma2 = None
    for pat in (r"τ([0-9.]+)", r"tau([0-9.]+)"):
        m = re.search(pat, name)
        if m:
            try:
                tau = float(m.group(1))
                break
            except Exception:
                pass
    for pat in (r"ν²([0-9.]+)", r"nu²([0-9.]+)", r"ν\^2([0-9.]+)", r"nu\^2([0-9.]+)", r"nu2([0-9.]+)"):
        m = re.search(pat, name)
        if m:
            try:
                nu2 = float(m.group(1))
                break
            except Exception:
                pass
    if nu2 is None:
        m = re.search(r"ν([0-9.]+)", name)
        if m:
            try:
                nu2 = float(m.group(1)) ** 2
            except Exception:
                pass
    for pat in (r"σ²ʏ([0-9.]+)", r"σ\^2Y([0-9.]+)", r"sigma²ʏ([0-9.]+)", r"sigma\\^2Y([0-9.]+)"):
        m = re.search(pat, name)
        if m:
            try:
                sigma2 = float(m.group(1))
                break
            except Exception:
                pass
    return tau, nu2, sigma2


def prepare_parallel_runs(max_parallel: int):
    dataset_root = Path('generative_ts/dataset/gp_data')
    datasets = sorted([p for p in dataset_root.iterdir() if p.is_dir()])
    if not datasets:
        print("No datasets found in generative_ts/dataset/gp_data")
        raise SystemExit(1)
    tau_vals = sorted({t for p in datasets if (t := _parse_dataset_params(p)[0]) is not None})
    sigma2_vals = sorted({s for p in datasets if (s := _parse_dataset_params(p)[2]) is not None})
    nu_vals = sorted({v for p in datasets if (v := _parse_dataset_params(p)[1]) is not None})
    sel_tau = _prompt_range("τ", tau_vals)
    print(f"[CONFIRM] τ = {', '.join(_fmt_val(v) for v in sel_tau)}")
    sel_sigma2 = _prompt_range("σ²ʏ", sigma2_vals)
    print(f"[CONFIRM] σ²ʏ = {', '.join(_fmt_val(v) for v in sel_sigma2)}")
    sel_nu = _prompt_range("ν²", nu_vals)
    print(f"[CONFIRM] ν² = {', '.join(_fmt_val(v) for v in sel_nu)}")

    selected_datasets = [
        p for p in datasets
        if (t := _parse_dataset_params(p)[0]) in sel_tau
        and (s := _parse_dataset_params(p)[2]) in sel_sigma2
        and (v := _parse_dataset_params(p)[1]) in sel_nu
    ]
    if not selected_datasets:
        print("No datasets matched selected τ/ν range")
        raise SystemExit(1)
    chosen_model = _select_from_list("MODEL:", ["GP"])
    if chosen_model != "GP":
        print("현재 --all은 GP만 지원합니다.")
        raise SystemExit(1)
    lmbd_vals = _prompt_value_list("1) lmbd")
    if not lmbd_vals:
        lmbd_vals = [0.0]
    print(f"[CONFIRM] lmbd = {', '.join(_fmt_val(v) for v in lmbd_vals)}")
    fix_opts = input("2) fix params [1: tau, 2: nu, 3: sigma²ʏ] (comma/space or Enter to skip): ").strip()
    fix_set = set()
    if fix_opts:
        for tok in re.split(r"[ ,]+", fix_opts):
            if tok in {"1", "2", "3"}:
                fix_set.add(tok)

    fixed_tau_vals = _prompt_value_list("2-1) tau") if "1" in fix_set else []
    fixed_nu_vals = _prompt_value_list("2-2) nu") if "2" in fix_set else []
    fixed_sigma2_vals = _prompt_value_list("2-3) sigma²ʏ") if "3" in fix_set else []
    if "1" in fix_set: print(f"[CONFIRM] fix tau = {', '.join(_fmt_val(v) for v in fixed_tau_vals)}")
    if "2" in fix_set: print(f"[CONFIRM] fix nu = {', '.join(_fmt_val(v) for v in fixed_nu_vals)}")
    if "3" in fix_set: print(f"[CONFIRM] fix sigma²ʏ = {', '.join(_fmt_val(v) for v in fixed_sigma2_vals)}")

    base_cfg_path = resolve_path("gp", base='generative_ts/config', suffix='.json', files_only=True)
    if not base_cfg_path.exists():
        print("GP config not found in generative_ts/config")
        raise SystemExit(1)
    base_cfg = json.loads(base_cfg_path.read_text())

    run_cfgs = []
    for ds in selected_datasets:
        for lmbd in lmbd_vals:
            tau_list = fixed_tau_vals or [None]
            nu_list = fixed_nu_vals or [None]
            sigma2_list = fixed_sigma2_vals or [None]
            for tau in tau_list:
                for nu in nu_list:
                    for sigma2 in sigma2_list:
                        cfg = json.loads(json.dumps(base_cfg))
                        cfg['dataset_path'] = str(ds)
                        train_cfg = cfg.setdefault('train', {})
                        train_cfg['gp_objective'] = 'elbo'
                        train_cfg['gp_ent_lambda'] = float(lmbd)
                        train_params = ['tau', 'v', 'sigma_y']
                        if tau is not None:
                            train_cfg['gp_init_tau'] = float(tau)
                            train_params = [p for p in train_params if p != 'tau']
                        if nu is not None:
                            train_cfg['gp_init_v'] = float(nu)
                            train_params = [p for p in train_params if p != 'v']
                        if sigma2 is not None:
                            train_cfg['gp_init_sigma_y'] = float(math.sqrt(float(sigma2)))
                            train_params = [p for p in train_params if p != 'sigma_y']
                        train_cfg['gp_train_params'] = train_params
                        run_cfgs.append(cfg)

    return run_cfgs

def run_parallel(configs: list[dict], max_parallel: int):
    tmp_dir = Path('generative_ts/config/_auto')
    tmp_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path('generative_ts/logs/all')
    log_dir.mkdir(parents=True, exist_ok=True)
    cfg_paths = []
    for i, cfg in enumerate(configs):
        p = tmp_dir / f'gp_auto_{i:03d}.json'
        p.write_text(json.dumps(cfg, indent=2))
        cfg_paths.append(p)

    import subprocess
    import time
    active = []
    pending = list(cfg_paths)
    while pending or active:
        while pending and len(active) < max_parallel:
            cfg_path = pending.pop(0)
            log_path = log_dir / f"{cfg_path.stem}.log"
            log_f = open(log_path, "w", encoding="utf-8")
            proc = subprocess.Popen(
                [sys.executable, str(Path(__file__)), '-c', str(cfg_path)],
                stdout=log_f,
                stderr=None,
            )
            active.append((proc, cfg_path, log_f))
        time.sleep(1)
        still = []
        for proc, cfg_path, log_f in active:
            if proc.poll() is None:
                still.append((proc, cfg_path, log_f))
            else:
                print(f"[DONE] {cfg_path.name}")
                try:
                    log_f.close()
                except Exception:
                    pass
        active = still


def main() -> None:
    args = parse_arguments()
    if args.all:
        configs = prepare_parallel_runs(args.max_parallel)
        print(f"[ALL] queued runs: {len(configs)} (max_parallel={args.max_parallel})")
        run_parallel(configs, args.max_parallel)
        return
    if args.resume:
        config = prepare_resume(args.resume)
    elif args.config:
        config = prepare_new(args.config, args)
    else:
        config = prepare_interactive()

    print("-" * 50)
    print("Experiment Configuration:")
    if config.get('resume'):    print(f"[RESUME] : {Path(config['resume_path']).name} epoch {config['resume_epoch']}")
    print(json.dumps({k: v for k, v in config.items() if not k.startswith('resume_') and k != 'loaded_model'}, indent=2))
    print("-" * 50)

    train_model(config)

    print(f"✅ [END] {config['model_type']} training ended")


if __name__ == '__main__':
    main()
