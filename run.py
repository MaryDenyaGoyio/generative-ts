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
import os
import re
import subprocess
import sys
from pathlib import Path
import numpy as np
from tqdm import tqdm

project_root = Path(__file__).parent
sys.path.append(str(project_root))

repos_dir = project_root / "repos"
if repos_dir.exists() and str(repos_dir) not in sys.path:   sys.path.append(str(repos_dir))

def resolve_path(name, base='', suffix=None, fuzzy=False, files_only=False):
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
    if valid(path):
        return path
    if not base:
        return path

    base_path = Path(base)
    candidates = [
        base_path / f"{name}{suffix}" if suffix and not str(name).endswith(suffix) else None,
        base_path / str(name),
    ]
    for p in candidates:
        if p is not None and valid(p):
            return p

    if fuzzy:
        for p in base_path.glob(f"*{name}*"):
            if valid(p):
                return p
        for p in base_path.rglob(f"*{name}*"):
            if valid(p):
                return p
    return path


def iter_run_dirs(saves_dir: Path, exclude_parts=("_fail", "_past")):
    if not saves_dir.exists():
        return []
    run_dirs = []
    for cfg_path in saves_dir.rglob("config.json"):
        run_dir = cfg_path.parent
        if run_dir.name in exclude_parts:
            continue
        if any(part in exclude_parts for part in run_dir.parts):
            continue
        run_dirs.append(run_dir)
    return sorted(set(run_dirs))


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Training script for generative time series models")
    parser.add_argument('-c', '--config', help='Config name or path')
    parser.add_argument('-r', '--resume', help='Checkpoint name or path')
    parser.add_argument('-cpu', '--cpu', action='store_true', help='Force CPU execution')
    parser.add_argument('--all', action='store_true', help='Run parallel training (interactive)')
    parser.add_argument('--max-parallel', type=int, default=5, help='Max parallel jobs for --all')
    return parser.parse_args()


# ---------------- Resume ----------------
def prepare_resume(checkpoint_name: str):
    from generative_ts.models.checkpoint import load_model_from_checkpoint
    ckpt_path = resolve_path(checkpoint_name, base='saves', fuzzy=True)

    if not ckpt_path.exists():
        if ckpt_path and str(ckpt_path) != ".":    print(f"Checkpoint not found: {ckpt_path}")
        saves_dir = Path('saves')
        if saves_dir.exists():
            candidates = iter_run_dirs(saves_dir, exclude_parts=("_past", "_fail"))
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

        fix_opts = input("2) fix params [1: tau, 2: ν², 3: sigma²ʏ] (comma/space or Enter to skip): ").strip()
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
            nu2 = _prompt_value_single("2-2) ν²")
            if nu2 is not None:
                kernel_cfg["v"] = math.sqrt(float(nu2))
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
        fix_opts = input("2) fix params [1: tau, 2: ν², 3: sigma²ʏ] (comma/space or Enter to skip): ").strip()
        fix_set = set()
        if fix_opts:
            for tok in re.split(r"[ ,]+", fix_opts):
                if tok in {"1", "2", "3"}:
                    fix_set.add(tok)
        train_params = ["tau", "v", "sigma2_y"]
        if "1" in fix_set:
            tau = _prompt_value_single("2-1) tau")
            if tau is not None:
                train_cfg["gp_init_tau"] = float(tau)
                train_params = [p for p in train_params if p != "tau"]
        if "2" in fix_set:
            nu2 = _prompt_value_single("2-2) ν²")
            if nu2 is not None:
                train_cfg["gp_init_v"] = math.sqrt(float(nu2))
                train_params = [p for p in train_params if p != "v"]
        if "3" in fix_set:
            sigma2 = _prompt_value_single("2-3) sigma²ʏ")
            if sigma2 is not None:
                train_cfg["gp_init_sigma2_y"] = float(sigma2)
                train_params = [p for p in train_params if p != "sigma2_y"]
        train_cfg["gp_train_params"] = train_params
    elif model_key == "GP_ADD":
        train_cfg = config.setdefault("train", {})
        lmbd = _prompt_value_single("1) lmbd", default=0.0)
        if lmbd is not None:
            train_cfg["gp_ent_lambda"] = float(lmbd)
        fix_opts = input("2) fix params [1: τ₁, 2: τ₂, 3: ν², 4: sigma²ʏ] (comma/space or Enter to skip): ").strip()
        fix_set = set()
        if fix_opts:
            for tok in re.split(r"[ ,]+", fix_opts):
                if tok in {"1", "2", "3", "4"}:
                    fix_set.add(tok)
        train_params = ["tau1", "tau2", "v", "sigma2_y"]
        if "1" in fix_set:
            tau1 = _prompt_value_single("2-1) τ₁")
            if tau1 is not None:
                train_cfg["gp_init_tau1"] = float(tau1)
                train_params = [p for p in train_params if p != "tau1"]
        if "2" in fix_set:
            tau2 = _prompt_value_single("2-2) τ₂")
            if tau2 is not None:
                train_cfg["gp_init_tau2"] = float(tau2)
                train_params = [p for p in train_params if p != "tau2"]
        if "3" in fix_set:
            nu2 = _prompt_value_single("2-3) ν²")
            if nu2 is not None:
                train_cfg["gp_init_v"] = math.sqrt(float(nu2))
                train_params = [p for p in train_params if p != "v"]
        if "4" in fix_set:
            sigma2 = _prompt_value_single("2-4) sigma²ʏ")
            if sigma2 is not None:
                train_cfg["gp_init_sigma2_y"] = float(sigma2)
                train_params = [p for p in train_params if p != "sigma2_y"]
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


def _lmbd_options() -> list[float]:
    vals = [round(0.01 * i, 2) for i in range(0, 11)] + [round(0.1 * i, 1) for i in range(1, 11)]
    return sorted(set(float(v) for v in vals))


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


def _prompt_dense_range(label: str, lo_b: float, hi_b: float, step: float) -> list[float]:
    lo_b = float(lo_b)
    hi_b = float(hi_b)
    step = float(step)
    if step <= 0:
        raise ValueError("step must be > 0")
    if lo_b > hi_b:
        lo_b, hi_b = hi_b, lo_b
    digits = max(0, len(f"{step:.10f}".rstrip("0").split(".")[-1]) if "." in f"{step:.10f}".rstrip("0") else 0)

    def _grid():
        n = int(round((hi_b - lo_b) / step))
        return [round(lo_b + i * step, digits) for i in range(n + 1)]

    while True:
        s = input(f"{label} [{_fmt_val(lo_b)} ~ {_fmt_val(hi_b)}]: ").strip()
        if s == "":
            print("값을 입력하세요.")
            continue
        if s.lower() == "all":
            return _grid()
        try:
            start = float(s)
        except Exception:
            print("Invalid value. Try again.")
            continue
        s2 = input(f"{_fmt_val(start)} ~ ").strip()
        if s2 == "":
            end = start
        else:
            try:
                end = float(s2)
            except Exception:
                print("Invalid value. Try again.")
                continue
        lo, hi = (start, end) if start <= end else (end, start)
        lo = max(lo, lo_b)
        hi = min(hi, hi_b)
        k0 = int(math.ceil((lo - lo_b) / step - 1e-12))
        k1 = int(math.floor((hi - lo_b) / step + 1e-12))
        if k0 > k1:
            print(f"Empty range in [{_fmt_val(lo_b)} ~ {_fmt_val(hi_b)}]. Try again.")
            continue
        return [round(lo_b + k * step, digits) for k in range(k0, k1 + 1)]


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


def _prompt_range(
    label: str,
    options: list[float],
    *,
    dense_int: bool = False,
    dense_min: int | None = None,
    dense_max: int | None = None,
) -> list[float]:
    options = sorted(options)
    if dense_int:
        lo_b = int(min(options)) if dense_min is None else int(dense_min)
        hi_b = int(max(options)) if dense_max is None else int(dense_max)
        if lo_b > hi_b:
            lo_b, hi_b = hi_b, lo_b
    while True:
        if dense_int:
            s = input(f"{label} [{lo_b} ~ {hi_b}]: ").strip()
        else:
            s = input(f"{label} [{', '.join(_fmt_val(v) for v in options)}]: ").strip()
        if s == "":
            if dense_int:
                print("값을 입력하세요.")
                continue
            start = _choose_from_options(label, options, title=f"{label} options:")
        elif s.lower() == "all":
            if dense_int:
                return [float(v) for v in range(lo_b, hi_b + 1)]
            return options
        try:
            start = float(s) if s != "" else start
        except Exception:
            if dense_int:
                print("Invalid value. Try again.")
                continue
            start = _choose_from_options(label, options)
        if not dense_int and start not in options:
            start = _choose_from_options(label, options)
        s2 = input(f"{_fmt_val(start)} ~ ").strip()
        if s2 == "":
            if dense_int:
                if not (lo_b <= int(round(start)) <= hi_b):
                    print(f"Out of range. Use [{lo_b} ~ {hi_b}].")
                    continue
                return [float(int(round(start)))]
            return [start]
        try:
            end = float(s2)
        except Exception:
            if dense_int:
                print("Invalid value. Try again.")
                continue
            end = _choose_from_options(label, options)
        if not dense_int and end not in options:
            end = _choose_from_options(label, options)
        lo, hi = (start, end) if start <= end else (end, start)
        if dense_int:
            lo_i, hi_i = int(np.ceil(lo)), int(np.floor(hi))
            lo_i, hi_i = max(lo_i, lo_b), min(hi_i, hi_b)
            if lo_i > hi_i:
                print(f"Empty range in [{lo_b} ~ {hi_b}]. Try again.")
                continue
            return [float(v) for v in range(lo_i, hi_i + 1)]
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


def _parse_dataset_params_add(path: Path) -> tuple[float | None, float | None, float | None, float | None]:
    name = path.name
    tau1 = tau2 = nu2 = sigma2 = None
    for pat in (r"τ₁([0-9.]+)", r"τ1([0-9.]+)", r"tau1([0-9.]+)"):
        m = re.search(pat, name)
        if m:
            try:
                tau1 = float(m.group(1))
                break
            except Exception:
                pass
    for pat in (r"τ₂([0-9.]+)", r"τ2([0-9.]+)", r"tau2([0-9.]+)"):
        m = re.search(pat, name)
        if m:
            try:
                tau2 = float(m.group(1))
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
    for pat in (r"σ²ʏ([0-9.]+)", r"σ\^2Y([0-9.]+)", r"sigma²ʏ([0-9.]+)", r"sigma\\^2Y([0-9.]+)"):
        m = re.search(pat, name)
        if m:
            try:
                sigma2 = float(m.group(1))
                break
            except Exception:
                pass
    return tau1, tau2, nu2, sigma2


def _gp_dataset_dir_name(T: int, tau: float, nu2: float, sigma2: float) -> str:
    return f"gp_T{_fmt_val(T)}_τ{_fmt_val(tau)}_ν²{_fmt_val(nu2)}_σ²ʏ{_fmt_val(sigma2)}"


def _gp_add_dataset_dir_name(T: int, tau1: float, tau2: float, nu2: float, sigma2: float) -> str:
    return f"gp_add_T{_fmt_val(T)}_τ₁{_fmt_val(tau1)}_τ₂{_fmt_val(tau2)}_ν²{_fmt_val(nu2)}_σ²ʏ{_fmt_val(sigma2)}"


def _ensure_gp_dataset(
    dataset_root: Path,
    *,
    T: int,
    tau: float,
    nu2: float,
    sigma2: float,
    sigma_f: float = 1.0,
    n_samples: int = 1000,
) -> tuple[Path, bool]:
    ds = dataset_root / _gp_dataset_dir_name(T, tau, nu2, sigma2)
    if (ds / "config.json").exists() and (ds / "outcome_Y.npy").exists() and (ds / "latent_theta.npy").exists():
        return ds, False

    from generative_ts.dataset.data import GP

    dataset_root.mkdir(parents=True, exist_ok=True)
    ds.mkdir(parents=True, exist_ok=True)
    v = float(math.sqrt(max(float(nu2), 0.0)))
    gen = GP(T=int(T), tau=float(tau), v=v, sigma_f=float(sigma_f), sigma2_Y=float(sigma2))
    y_np, th_np, _ = gen.data(n_samples=int(n_samples))
    np.save(ds / "outcome_Y.npy", np.asarray(y_np))
    np.save(ds / "latent_theta.npy", np.asarray(th_np))
    cfg = {
        "data": {
            "T": int(T),
            "tau": float(tau),
            "v": v,
            "sigma_f": float(sigma_f),
            "sigma2_Y": float(sigma2),
            "std_Y": float(math.sqrt(float(sigma2))),
        }
    }
    (ds / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return ds, True


def _ensure_gp_add_dataset(
    dataset_root: Path,
    *,
    T: int,
    tau1: float,
    tau2: float,
    nu2: float,
    sigma2: float,
    sigma_f: float = 1.0,
    n_samples: int = 1000,
) -> tuple[Path, bool]:
    ds = dataset_root / _gp_add_dataset_dir_name(T, tau1, tau2, nu2, sigma2)
    if (ds / "config.json").exists() and (ds / "outcome_Y.npy").exists() and (ds / "latent_theta.npy").exists():
        return ds, False

    from generative_ts.dataset.data import GP_ADD

    dataset_root.mkdir(parents=True, exist_ok=True)
    ds.mkdir(parents=True, exist_ok=True)
    v = float(math.sqrt(max(float(nu2), 0.0)))
    gen = GP_ADD(T=int(T), tau1=float(tau1), tau2=float(tau2), v=v, sigma_f=float(sigma_f), sigma2_Y=float(sigma2))
    y_np, th_np, _ = gen.data(n_samples=int(n_samples))
    np.save(ds / "outcome_Y.npy", np.asarray(y_np))
    np.save(ds / "latent_theta.npy", np.asarray(th_np))
    cfg = {
        "data": {
            "T": int(T),
            "tau1": float(tau1),
            "tau2": float(tau2),
            "v": v,
            "sigma_f": float(sigma_f),
            "sigma2_Y": float(sigma2),
            "std_Y": float(math.sqrt(float(sigma2))),
        }
    }
    (ds / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return ds, True


def prepare_parallel_runs(max_parallel: int):
    config_dir = Path('generative_ts/config')
    model_types = []
    if config_dir.exists():
        for cfg in sorted(config_dir.glob('*.json')):
            try:
                mt = str(json.loads(cfg.read_text()).get('model_type', '')).strip()
            except Exception:
                mt = ''
            if mt:
                model_types.append(mt)
    model_choices = sorted(set(model_types)) or ["GP"]
    chosen_model = _select_from_list("MODEL:", model_choices)
    if chosen_model == "GP":
        dataset_root = Path('generative_ts/dataset/gp_data')
        dataset_root.mkdir(parents=True, exist_ok=True)
        datasets = sorted([p for p in dataset_root.iterdir() if p.is_dir()])
        if not datasets:
            print("No datasets found in generative_ts/dataset/gp_data")
            raise SystemExit(1)
        sigma2_vals = sorted({s for p in datasets if (s := _parse_dataset_params(p)[2]) is not None})
        sel_tau = _prompt_dense_range("τ", 0.1, 10.0, 0.1)
        print(f"[CONFIRM] τ = {', '.join(_fmt_val(v) for v in sel_tau)}")
        sel_sigma2 = _prompt_range("σ²ʏ", sigma2_vals)
        print(f"[CONFIRM] σ²ʏ = {', '.join(_fmt_val(v) for v in sel_sigma2)}")
        sel_nu = _prompt_dense_range("ν²", 0.0, 10.0, 0.1)
        print(f"[CONFIRM] ν² = {', '.join(_fmt_val(v) for v in sel_nu)}")

        ds_map = {}
        for p in datasets:
            t, v, s = _parse_dataset_params(p)
            if t is None or v is None or s is None:
                continue
            ds_map[(float(t), float(v), float(s))] = p

        selected_datasets = []
        made = 0
        for tau in sel_tau:
            for sigma2 in sel_sigma2:
                for nu2 in sel_nu:
                    key = (float(tau), float(nu2), float(sigma2))
                    ds = ds_map.get(key)
                    if ds is None:
                        ds, created = _ensure_gp_dataset(
                            dataset_root,
                            T=300,
                            tau=float(tau),
                            nu2=float(nu2),
                            sigma2=float(sigma2),
                            sigma_f=1.0,
                            n_samples=1000,
                        )
                        ds_map[key] = ds
                        if created:
                            made += 1
                            print(f"[DATA] generated: {ds}")
                    selected_datasets.append(ds)
        fixed_labels = ["1: tau", "2: ν²", "3: sigma²ʏ"]
        fix_prompt_map = {"1": ("2-1) tau", "tau"), "2": ("2-2) ν²", "ν²"), "3": ("2-3) sigma²ʏ", "sigma²ʏ")}
        base_cfg_name = "gp"
        additive = False
    elif chosen_model == "GP_ADD":
        dataset_root = Path('generative_ts/dataset/gp_add_data')
        dataset_root.mkdir(parents=True, exist_ok=True)
        datasets = sorted([p for p in dataset_root.iterdir() if p.is_dir()])
        sigma2_vals = sorted({s for p in datasets if (s := _parse_dataset_params_add(p)[3]) is not None}) or [0.1, 1.0]
        sel_tau1 = _prompt_dense_range("τ₁", 0.1, 10.0, 0.1)
        print(f"[CONFIRM] τ₁ = {', '.join(_fmt_val(v) for v in sel_tau1)}")
        sel_tau2 = _prompt_dense_range("τ₂", 0.1, 10.0, 0.1)
        print(f"[CONFIRM] τ₂ = {', '.join(_fmt_val(v) for v in sel_tau2)}")
        sel_sigma2 = _prompt_range("σ²ʏ", sigma2_vals)
        print(f"[CONFIRM] σ²ʏ = {', '.join(_fmt_val(v) for v in sel_sigma2)}")
        sel_nu = _prompt_dense_range("ν²", 0.0, 10.0, 0.1)
        print(f"[CONFIRM] ν² = {', '.join(_fmt_val(v) for v in sel_nu)}")

        ds_map = {}
        for p in datasets:
            t1, t2, v, s = _parse_dataset_params_add(p)
            if t1 is None or t2 is None or v is None or s is None:
                continue
            ds_map[(float(t1), float(t2), float(v), float(s))] = p

        selected_datasets = []
        made = 0
        for tau1 in sel_tau1:
            for tau2 in sel_tau2:
                for sigma2 in sel_sigma2:
                    for nu2 in sel_nu:
                        key = (float(tau1), float(tau2), float(nu2), float(sigma2))
                        ds = ds_map.get(key)
                        if ds is None:
                            ds, created = _ensure_gp_add_dataset(
                                dataset_root,
                                T=300,
                                tau1=float(tau1),
                                tau2=float(tau2),
                                nu2=float(nu2),
                                sigma2=float(sigma2),
                                sigma_f=1.0,
                                n_samples=1000,
                            )
                            ds_map[key] = ds
                            if created:
                                made += 1
                                print(f"[DATA] generated: {ds}")
                        selected_datasets.append(ds)
        fixed_labels = ["1: τ₁", "2: τ₂", "3: ν²", "4: sigma²ʏ"]
        fix_prompt_map = {"1": ("2-1) τ₁", "tau1"), "2": ("2-2) τ₂", "tau2"), "3": ("2-3) ν²", "ν²"), "4": ("2-4) sigma²ʏ", "sigma²ʏ")}
        base_cfg_name = "gp_add"
        additive = True
    else:
        print("현재 기본 범위 학습(run.py)은 GP, GP_ADD만 지원합니다.")
        raise SystemExit(1)

    selected_datasets = sorted(set(selected_datasets))
    if made > 0:
        print(f"[DATA] generated total: {made}")
    lmbd_vals = _prompt_range("1) lmbd", _lmbd_options())
    print(f"[CONFIRM] lmbd = {', '.join(_fmt_val(v) for v in lmbd_vals)}")
    fix_opts = input(f"2) fix params [{', '.join(fixed_labels)}] (comma/space or Enter to skip): ").strip()
    fix_set = set()
    if fix_opts:
        for tok in re.split(r"[ ,]+", fix_opts):
            if tok in fix_prompt_map:
                fix_set.add(tok)

    fixed_values = {key: _prompt_value_list(prompt) if key in fix_set else [] for key, (prompt, _) in fix_prompt_map.items()}
    for key in sorted(fix_set):
        prompt, label = fix_prompt_map[key]
        print(f"[CONFIRM] fix {label} = {', '.join(_fmt_val(v) for v in fixed_values[key])}")

    base_cfg_path = resolve_path(base_cfg_name, base='generative_ts/config', suffix='.json', files_only=True)
    if not base_cfg_path.exists():
        print(f"{base_cfg_name} config not found in generative_ts/config")
        raise SystemExit(1)
    base_cfg = json.loads(base_cfg_path.read_text())

    run_cfgs = []
    for ds in selected_datasets:
        for lmbd in lmbd_vals:
            tau_a_list = fixed_values["1"] or [None]
            tau_b_list = fixed_values["2"] or [None]
            nu2_list = (fixed_values["3"] if additive else fixed_values["2"]) or [None]
            sigma2_list = (fixed_values["4"] if additive else fixed_values["3"]) or [None]
            sigma2_list = sigma2_list or [None]
            for tau_a in tau_a_list:
                for tau_b in (tau_b_list if additive else [None]):
                    for nu2 in nu2_list:
                        for sigma2 in sigma2_list:
                            cfg = json.loads(json.dumps(base_cfg))
                            cfg['dataset_path'] = str(ds)
                            train_cfg = cfg.setdefault('train', {})
                            train_cfg['gp_objective'] = 'elbo'
                            train_cfg['gp_ent_lambda'] = float(lmbd)
                            train_cfg['gp_post_samples'] = 0
                            train_params = ['tau1', 'tau2', 'v', 'sigma2_y'] if additive else ['tau', 'v', 'sigma2_y']
                            if tau_a is not None:
                                train_cfg['gp_init_tau1' if additive else 'gp_init_tau'] = float(tau_a)
                                train_params = [p for p in train_params if p != ('tau1' if additive else 'tau')]
                            if additive and tau_b is not None:
                                train_cfg['gp_init_tau2'] = float(tau_b)
                                train_params = [p for p in train_params if p != 'tau2']
                            if nu2 is not None:
                                train_cfg['gp_init_v'] = math.sqrt(float(nu2))
                                train_params = [p for p in train_params if p != 'v']
                            if sigma2 is not None:
                                train_cfg['gp_init_sigma2_y'] = float(sigma2)
                                train_params = [p for p in train_params if p != 'sigma2_y']
                            train_cfg['gp_train_params'] = train_params
                            run_cfgs.append(cfg)

    return run_cfgs

def run_parallel(configs: list[dict], max_parallel: int, force_cpu: bool = False):
    tmp_dir = Path('generative_ts/config/_auto')
    tmp_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path('generative_ts/logs/all')
    log_dir.mkdir(parents=True, exist_ok=True)
    cfg_paths = []
    for i, cfg in enumerate(configs):
        p = tmp_dir / f'gp_auto_{i:03d}.json'
        p.write_text(json.dumps(cfg, indent=2))
        cfg_paths.append(p)

    import time

    def _epochs_from_cfg(cfg_path: Path) -> int:
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            tr = cfg.get("train", {})
            return int(tr.get("gp_epochs", tr.get("n_epochs", 1000)))
        except Exception:
            return 1000

    def _tail_epoch_progress(log_path: Path) -> tuple[int | None, int | None]:
        try:
            with open(log_path, "rb") as f:
                f.seek(0, 2)
                size = f.tell()
                f.seek(max(0, size - 65536))
                text = f.read().decode("utf-8", errors="ignore")
        except Exception:
            return None, None
        # tqdm line: "... | 17/1000 [..]"
        m_tqdm = re.findall(r"\|\s*(\d+)/(\d+)\s*\[", text)
        if m_tqdm:
            e, t = int(m_tqdm[-1][0]), int(m_tqdm[-1][1])
            return min(max(e, 0), max(t, 1)), max(t, 1)
        # periodic log line: "[10/1000] obj=..."
        m_log = re.findall(r"\[(\d+)/(\d+)\]", text)
        if m_log:
            e, t = int(m_log[-1][0]), int(m_log[-1][1])
            return min(e + 1, max(t, 1)), max(t, 1)
        return None, None

    total_runs = len(cfg_paths)
    done_count = 0.0
    overall_bar = tqdm(total=total_runs, desc="[ALL]", position=1, leave=True, dynamic_ncols=True)
    current_bar = tqdm(total=1, desc="[GP] waiting", position=0, leave=True, dynamic_ncols=True)
    current_key = None
    cpu_count = max(1, int(os.cpu_count() or 1))
    # CPU 병렬 시 BLAS/torch thread 과구독 방지
    if max_parallel > 1:
        threads_per_worker = max(1, cpu_count // (max_parallel * 2))
    else:
        threads_per_worker = max(1, cpu_count // 2)

    active = []
    pending = list(cfg_paths)
    try:
        while pending or active:
            local_active = len(active)

            while pending and local_active < max_parallel:
                cfg_path = pending.pop(0)
                log_path = log_dir / f"{cfg_path.stem}.log"
                log_f = open(log_path, "w", encoding="utf-8")
                env = os.environ.copy()
                env["PYTHONUNBUFFERED"] = "1"
                if force_cpu:
                    env["OMP_NUM_THREADS"] = str(threads_per_worker)
                    env["MKL_NUM_THREADS"] = str(threads_per_worker)
                    env["OPENBLAS_NUM_THREADS"] = str(threads_per_worker)
                    env["NUMEXPR_NUM_THREADS"] = str(threads_per_worker)
                    env["VECLIB_MAXIMUM_THREADS"] = str(threads_per_worker)
                    env["TORCH_NUM_THREADS"] = str(threads_per_worker)
                    env["TORCH_NUM_INTEROP_THREADS"] = "1"
                proc = subprocess.Popen(
                    [sys.executable, str(Path(__file__)), '-c', str(cfg_path)] + (['--cpu'] if force_cpu else []),
                    stdout=log_f,
                    stderr=log_f,
                    env=env,
                )
                active.append(
                    {
                        "proc": proc,
                        "cfg_path": cfg_path,
                        "log_f": log_f,
                        "log_path": log_path,
                        "total_epoch": _epochs_from_cfg(cfg_path),
                    }
                )
                local_active += 1

            if active:
                mon = active[0]
                cfg_path = mon["cfg_path"]
                log_path = mon["log_path"]
                total_epoch = mon["total_epoch"]
                if current_key != cfg_path:
                    current_key = cfg_path
                    current_bar.reset(total=max(1, int(total_epoch)))
                    current_bar.set_description(f"[GP] {cfg_path.stem}")
                ep, ep_total = _tail_epoch_progress(log_path)
                if ep_total is not None and int(ep_total) != int(current_bar.total):
                    now = int(current_bar.n)
                    current_bar.reset(total=max(1, int(ep_total)))
                    current_bar.n = min(now, current_bar.total)
                if ep is not None:
                    current_bar.n = min(int(ep), int(current_bar.total))
                current_bar.refresh()

                # [ALL] = done + partial progress of active jobs
                partial = 0.0
                for a in active:
                    a_ep, a_tot = _tail_epoch_progress(a["log_path"])
                    if a_ep is not None and a_tot is not None and a_tot > 0:
                        partial += float(a_ep) / float(a_tot)
                    else:
                        partial += 0.0
                overall_bar.n = min(float(total_runs), done_count + partial)
                overall_bar.refresh()
            else:
                current_key = None
                current_bar.reset(total=1)
                current_bar.set_description("[GP] waiting")
                current_bar.n = 0
                current_bar.refresh()
                overall_bar.n = min(float(total_runs), done_count)
                overall_bar.refresh()

            time.sleep(0.5)
            still = []
            done = 0
            for a in active:
                proc = a["proc"]
                cfg_path = a["cfg_path"]
                if proc.poll() is None:
                    still.append(a)
                else:
                    done += 1
                    if current_key == cfg_path:
                        current_key = None
                        current_bar.reset(total=1)
                        current_bar.set_description("[GP] waiting")
                        current_bar.n = 0
                        current_bar.refresh()
                    try:
                        a["log_f"].close()
                    except Exception:
                        pass
            if done:
                done_count += float(done)
                overall_bar.n = min(float(total_runs), done_count)
                overall_bar.refresh()
            active = still
    finally:
        for item in active:
            try:
                item["log_f"].close()
            except Exception:
                pass
        current_bar.close()
        overall_bar.close()


def main() -> None:
    args = parse_arguments()
    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        if "TORCH_NUM_THREADS" not in os.environ:
            os.environ["TORCH_NUM_THREADS"] = str(max(1, int((os.cpu_count() or 1) // 2)))
        if "OMP_NUM_THREADS" not in os.environ:
            os.environ["OMP_NUM_THREADS"] = os.environ["TORCH_NUM_THREADS"]
        if "MKL_NUM_THREADS" not in os.environ:
            os.environ["MKL_NUM_THREADS"] = os.environ["TORCH_NUM_THREADS"]
        if "OPENBLAS_NUM_THREADS" not in os.environ:
            os.environ["OPENBLAS_NUM_THREADS"] = os.environ["TORCH_NUM_THREADS"]

    from generative_ts.train import train_model

    if args.all or (not args.resume and not args.config):
        configs = prepare_parallel_runs(args.max_parallel)
        run_parallel(configs, args.max_parallel, force_cpu=bool(args.cpu))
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
