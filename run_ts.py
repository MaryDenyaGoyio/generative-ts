"""
USE:
  python run_ts.py
  python run_ts.py -P
  python run_ts.py -D
"""

import argparse
import json
import re
import sys
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from collections import deque
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

project_root = Path(__file__).parent
sys.path.append(str(project_root))

repos_dir = project_root / "repos"
if repos_dir.exists() and str(repos_dir) not in sys.path:
    sys.path.append(str(repos_dir))

from generative_ts.bandit.plot import plot_regret_hyp, plot_regret_hyp_hyp
from generative_ts.bandit.dec import run_reg_dec
from generative_ts.bandit.run_ts import ts_model as run_thompson_sampling


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Thompson Sampling experiments")
    parser.add_argument("-c", "--config", help="Checkpoint name/path (single run)")
    parser.add_argument("--K", dest="num_arms", type=int, default=1, help="Number of arms")
    parser.add_argument("--N", dest="instances", type=int, nargs="+", default=[100], help="Single count (e.g., 1000 -> 0..999) or explicit indices")
    parser.add_argument("--N_smp", dest="repeats", type=int, default=1, help="Number of stochastic repetitions per instance")
    parser.add_argument("--force", action="store_true", help="Recompute even if cached results exist")
    parser.add_argument("-P", dest="plot", action="store_true", help="Plot mode")
    parser.add_argument("-D", dest="dec", action="store_true", help="Generate DEC_K*.npz from existing TS_K*.npz")
    return parser.parse_args()


def _cuda_device_count() -> int:
    try:
        if not torch.cuda.is_available():
            return 0
        return int(torch.cuda.device_count())
    except Exception:
        return 0


def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def _pick(title: str, options: list[str]) -> str:
    if not options:
        raise ValueError(f"{title}: no options")
    print(title)
    for i, x in enumerate(options, 1):
        print(f"  {i}: {x}")
    while True:
        s = input("Select number: ").strip()
        if s.isdigit() and 1 <= int(s) <= len(options):
            return options[int(s) - 1]
        print("Invalid selection.")

def _pick_key(title: str, options: list[tuple[str, str]]) -> str:
    if not options:
        raise ValueError(f"{title}: no options")
    print(title)
    for i, (_, label) in enumerate(options, 1):
        print(f"  {i}: {label}")
    while True:
        s = input("Select number: ").strip()
        if s.isdigit() and 1 <= int(s) <= len(options):
            return options[int(s) - 1][0]
        print("Invalid selection.")


def _pick_value(label: str, options: list[float]) -> float:
    print(f"Not found [{', '.join(f'{i}. {_fmt(v)}' for i, v in enumerate(options, 1))}]:")
    while True:
        s = input("Select number: ").strip()
        if s.isdigit() and 1 <= int(s) <= len(options):
            return options[int(s) - 1]
        print("Invalid selection.")


def _prompt_range(label: str, options: list[float]) -> list[float]:
    options = sorted(options)
    while True:
        s = input(f"{label} [{', '.join(_fmt(v) for v in options)}]: ").strip()
        if s.lower() == "all":
            return options
        try:
            lo = float(s) if s else _pick_value(label, options)
        except Exception:
            lo = _pick_value(label, options)
        if lo not in options:
            lo = _pick_value(label, options)
        s2 = input(f"{_fmt(lo)} ~ ").strip()
        if s2 == "":
            return [lo]
        try:
            hi = float(s2)
        except Exception:
            hi = _pick_value(label, options)
        if hi not in options:
            hi = _pick_value(label, options)
        a, b = (lo, hi) if lo <= hi else (hi, lo)
        return [v for v in options if a <= v <= b]


def _parse_dataset_params(dataset_path: str) -> tuple[float | None, float | None, float | None]:
    name = Path(dataset_path).name

    def _first(pats):
        for pat in pats:
            m = re.search(pat, name)
            if m:
                try:
                    return float(m.group(1))
                except Exception:
                    pass
        return None

    tau = _first([r"τ([0-9.]+)", r"tau([0-9.]+)"])
    nu2 = _first([r"ν²([0-9.]+)", r"nu²([0-9.]+)", r"ν\^2([0-9.]+)", r"nu\^2([0-9.]+)", r"nu2([0-9.]+)"])
    if nu2 is None:
        nu = _first([r"ν([0-9.]+)", r"nu([0-9.]+)"])
        nu2 = None if nu is None else nu ** 2
    sigma2 = _first([r"σ²ʏ([0-9.]+)", r"σ\^2Y([0-9.]+)", r"sigma²ʏ([0-9.]+)", r"sigma\^2Y([0-9.]+)", r"sigma2Y([0-9.]+)"])
    return tau, nu2, sigma2


def _parse_dataset_params_add(dataset_path: str) -> tuple[float | None, float | None, float | None, float | None]:
    name = Path(dataset_path).name

    def _first(pats):
        for pat in pats:
            m = re.search(pat, name)
            if m:
                try:
                    return float(m.group(1))
                except Exception:
                    pass
        return None

    tau1 = _first([r"τ1([0-9.]+)", r"tau1([0-9.]+)"])
    tau2 = _first([r"τ2([0-9.]+)", r"tau2([0-9.]+)"])
    nu2 = _first([r"ν²([0-9.]+)", r"nu²([0-9.]+)", r"ν\^2([0-9.]+)", r"nu\^2([0-9.]+)", r"nu2([0-9.]+)"])
    sigma2 = _first([r"σ²ʏ([0-9.]+)", r"σ\^2Y([0-9.]+)", r"sigma²ʏ([0-9.]+)", r"sigma\^2Y([0-9.]+)", r"sigma2Y([0-9.]+)"])
    return tau1, tau2, nu2, sigma2


def _collect_model_runs(saves_dir: Path, model: str, num_arms: int, require_ts: bool) -> list[dict]:
    model_dir = saves_dir / model
    if not model_dir.exists():
        raise FileNotFoundError(f"model dir not found: {model_dir}")
    rows = []
    for cfg_path in sorted(model_dir.rglob("config.json")):
        run_dir = cfg_path.parent
        if run_dir.name in {"_fail", "_past"} or any(p in {"_fail", "_past"} for p in run_dir.parts):
            continue
        if require_ts and not (run_dir / "ts" / f"TS_K{num_arms}.npz").exists():
            continue
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        # GP TS는 학습 완료 산출물(gp_hyper_final.json)이 필요
        if str(cfg.get("model_type", "")).upper() in {"GP", "GP_HYPER", "GP_ADD"}:
            if not (run_dir / "gp_hyper_final.json").exists():
                continue
        if str(cfg.get("model_type", "")).upper() == "GP_ADD":
            tau1, tau2, nu2, sigma2 = _parse_dataset_params_add(str(cfg.get("dataset_path", "")))
            if tau1 is None or tau2 is None or nu2 is None or sigma2 is None:
                continue
            rows.append({"run_dir": run_dir, "tau1": float(tau1), "tau2": float(tau2), "sigma2": float(sigma2), "nu2": float(nu2)})
        else:
            tau, nu2, sigma2 = _parse_dataset_params(str(cfg.get("dataset_path", "")))
            if tau is None or nu2 is None or sigma2 is None:
                continue
            rows.append({"run_dir": run_dir, "tau": float(tau), "sigma2": float(sigma2), "nu2": float(nu2)})
    return rows


def _select_runs(
    args: argparse.Namespace,
    require_ts: bool,
    model: str | None = None,
    prompt_order: list[str] | None = None,
) -> tuple[str, list[Path]]:
    saves_dir = project_root / "generative_ts" / "artifacts" / "saves"
    models = sorted([d.name for d in saves_dir.iterdir() if d.is_dir() and not d.name.startswith("_")]) if saves_dir.exists() else []
    model = model or _pick("MODEL:", models)
    rows = _collect_model_runs(saves_dir=saves_dir, model=model, num_arms=args.num_arms, require_ts=require_ts)
    if not rows:
        raise RuntimeError(f"No runs found for model={model} (require_ts={require_ts}).")

    is_add = str(model).upper() == "GP_ADD"
    ranges = {"sigma2y": None, "nu2": None}
    field = {"sigma2y": "sigma2", "nu2": "nu2"}
    prompt_label = {"sigma2y": "σ²ʏ", "nu2": "ν²"}
    if is_add:
        ranges.update({"tau1": None, "tau2": None})
        field.update({"tau1": "tau1", "tau2": "tau2"})
        prompt_label.update({"tau1": "τ1", "tau2": "τ2"})
        default_order = ["tau1", "tau2", "sigma2y", "nu2"]
    else:
        ranges.update({"tau": None})
        field.update({"tau": "tau"})
        prompt_label.update({"tau": "τ"})
        default_order = ["tau", "sigma2y", "nu2"]
    order = [k for k in (prompt_order or default_order) if k in field]
    for k in field:
        if k not in order:
            order.append(k)
    cand = rows
    for k in order:
        vals = sorted({r[field[k]] for r in cand})
        if not vals:
            raise RuntimeError("No runs matched the previous selections.")
        ranges[k] = _prompt_range(prompt_label[k], vals)
        print(f"[CONFIRM] {prompt_label[k]} = {', '.join(_fmt(v) for v in ranges[k])}")
        cand = [r for r in cand if r[field[k]] in ranges[k]]

    selected = [r["run_dir"] for r in cand]
    if not selected:
        raise RuntimeError("No runs matched selected range.")
    return model, sorted(set(selected))


def _run_ts_worker(
    run_dir: Path,
    num_arms: int,
    instance_indices: list[int],
    repeats: int,
    force: bool,
    use_gpu: bool = True,
    gpu_device: str = "cuda:0",
    strict_gpu: bool = True,
) -> None:
    run_label = run_dir.name
    print(f"[TS START] {run_label}", flush=True)
    run_thompson_sampling(
        run_dir=run_dir,
        num_arms=num_arms,
        instance_indices=instance_indices,
        n_samples=1,
        n_reps=repeats,
        force_recompute=force,
        make_plots=False,
        run_label=run_label,
        use_gpu=use_gpu,
        gpu_device=gpu_device,
        strict_gpu=strict_gpu,
    )
    print(f"[TS END] {run_label}", flush=True)


def _run_dec_worker(
    run_dir: Path,
    num_arms: int,
    force: bool,
    show_progress: bool = False,
    progress_position: int = 1,
    gpu_device: str = "cuda",
) -> tuple[int, int]:
    return run_reg_dec(
        ckpt=run_dir,
        idx=None,
        num_arms=num_arms,
        force=force,
        gpu_device=gpu_device,
        show_progress=show_progress,
        progress_desc=f"{run_dir.name}/DEC_K{num_arms}",
        progress_position=progress_position,
    )


def _refresh_delta_tau_tau(run_dirs: list[Path], done_dirs: list[Path]) -> None:
    selected_names = {p.name for p in run_dirs}
    if not selected_names or not done_dirs:
        return
    plot_regret_hyp_hyp(
        run_names=selected_names,
        y_by="tau",
    )
    plot_regret_hyp_hyp(
        run_names=selected_names,
        y_by="lmbd",
    )


def main() -> None:
    args = parse_arguments()
    gpu_count = _cuda_device_count()
    if gpu_count < 1:
        raise RuntimeError("CUDA GPU is required. CPU mode is deprecated for TS/DEC.")

    if args.config:
        run_path = Path(args.config)
        if not run_path.exists():
            direct = project_root / "generative_ts" / "artifacts" / "saves" / args.config
            if direct.exists():
                run_path = direct
            else:
                raise FileNotFoundError(f"Checkpoint not found: {args.config}")
        if args.dec:
            n_ok, n_all = _run_dec_worker(
                run_dir=run_path,
                num_arms=args.num_arms,
                force=args.force,
                show_progress=True,
                progress_position=1,
                gpu_device="cuda:0",
            )
            print(f"[DEC] {run_path.name}: {n_ok}/{n_all}")
            return
        indices = list(range(0, args.instances[0], (1 if args.num_arms == 1 else args.num_arms))) if len(args.instances) == 1 else list(args.instances)
        run_thompson_sampling(
            run_dir=run_path,
            num_arms=args.num_arms,
            instance_indices=indices,
            n_samples=1,
            n_reps=args.repeats,
            force_recompute=args.force,
            make_plots=False,
            run_label=run_path.name,
            use_gpu=True,
            gpu_device="cuda:0",
            strict_gpu=True,
        )
        cfg_path = run_path / "config.json"
        if cfg_path.exists():
            try:
                _ = json.loads(cfg_path.read_text(encoding="utf-8"))
                _refresh_delta_tau_tau(run_dirs=[run_path], done_dirs=[run_path])
            except Exception:
                pass
        print("✅ [END] Thompson sampling finished")
        return

    dec_mode = bool(args.dec)
    plot_kind = None
    by = None
    y_by = None
    if dec_mode:
        plot_mode = False
    elif args.plot:
        plot_mode = True
    else:
        # default: TS mode
        plot_mode = False

    if plot_mode:
        plot_kind = _pick("plot type:", ["reg_hyp", "reg_hyp_hyp"])
        saves_dir = project_root / "generative_ts" / "artifacts" / "saves"
        models = sorted([d.name for d in saves_dir.iterdir() if d.is_dir() and not d.name.startswith("_")]) if saves_dir.exists() else []
        model = _pick("MODEL:", models)
        if plot_kind == "reg_hyp":
            by = _pick_key("plot by:", [("tau", "τ"), ("sigma2y", "σ²ʏ"), ("nu2", "ν²")])
            prompt_order = [by] + [k for k in ["tau", "sigma2y", "nu2"] if k != by]
        else:
            y_by = _pick_key("y axis:", [("tau", "tau"), ("lmbd", "lmbd")])
            prompt_order = ["tau", "sigma2y", "nu2"]
        model, run_dirs = _select_runs(args, require_ts=True, model=model, prompt_order=prompt_order)
    else:
        model, run_dirs = _select_runs(args, require_ts=dec_mode)

    if plot_mode:
        if plot_kind == "reg_hyp":
            out_paths = plot_regret_hyp(
                by=by,
                run_names={p.name for p in run_dirs},
            )
            by_sym = {"tau": "τ", "sigma2y": "σ²ʏ", "nu2": "ν²"}[by]
            print(f"[PLOT] generated: {len(out_paths)}")
            print(f"[PLOT] dir: {(project_root / 'plots' / 'ts' / f'lmbd_reg_by_{by_sym}').as_posix()}")
        else:
            out_paths = plot_regret_hyp_hyp(
                run_names={p.name for p in run_dirs},
                y_by=y_by,
            )
            d = "τ_tau_by_Δreg_each_lmbd" if y_by == "tau" else "τ_lmbd_by_Δreg_each_lmbd"
            print(f"[PLOT] generated: {len(out_paths)}")
            print(f"[PLOT] dir: {(project_root / 'plots' / 'ts' / d).as_posix()}")
        return
    if dec_mode:
        print(f"[DEC] runs: {len(run_dirs)}")
        dec_max_parallel = min(gpu_count, len(run_dirs))
        if dec_max_parallel <= 1 or len(run_dirs) == 1:
            for run_dir in tqdm(run_dirs, desc="DEC runs", unit="run"):
                n_ok, n_all = _run_dec_worker(
                    run_dir=run_dir,
                    num_arms=args.num_arms,
                    force=args.force,
                    show_progress=True,
                    progress_position=1,
                    gpu_device="cuda:0",
                )
                print(f"[DEC] {run_dir.name}: {n_ok}/{n_all}")
            return
        max_workers = min(dec_max_parallel, len(run_dirs))
        run_q = deque(run_dirs)
        slot_q = deque(range(1, max_workers + 1))
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            fut_meta = {}
            while run_q and slot_q:
                run_dir = run_q.popleft()
                slot = slot_q.popleft()
                gpu_dev = f"cuda:{(slot - 1) % gpu_count}"
                fut = ex.submit(_run_dec_worker, run_dir, args.num_arms, args.force, True, slot, gpu_dev)
                fut_meta[fut] = (run_dir, slot)
            with tqdm(total=len(run_dirs), desc="DEC runs", unit="run", position=0) as pbar:
                while fut_meta:
                    done, _ = wait(set(fut_meta.keys()), return_when=FIRST_COMPLETED)
                    for fut in done:
                        run_dir, slot = fut_meta.pop(fut)
                        n_ok, n_all = fut.result()
                        print(f"[DEC] {run_dir.name}: {n_ok}/{n_all}")
                        pbar.update(1)
                        slot_q.append(slot)
                        if run_q and slot_q:
                            nxt = run_q.popleft()
                            nxt_slot = slot_q.popleft()
                            gpu_dev = f"cuda:{(nxt_slot - 1) % gpu_count}"
                            nxt_fut = ex.submit(_run_dec_worker, nxt, args.num_arms, args.force, True, nxt_slot, gpu_dev)
                            fut_meta[nxt_fut] = (nxt, nxt_slot)
        return

    indices = list(range(0, args.instances[0], (1 if args.num_arms == 1 else args.num_arms))) if len(args.instances) == 1 else list(args.instances)
    gpu_count_ts = gpu_count
    ts_max_parallel = min(gpu_count_ts, len(run_dirs))

    print(f"[TS] runs: {len(run_dirs)}")
    if ts_max_parallel <= 1 or len(run_dirs) == 1:
        done_dirs = []
        for run_dir in tqdm(run_dirs, desc="TS runs", unit="run"):
            _run_ts_worker(
                run_dir,
                args.num_arms,
                indices,
                args.repeats,
                args.force,
                True,
                "cuda:0",
                True,
            )
            done_dirs.append(run_dir)
            _refresh_delta_tau_tau(run_dirs=run_dirs, done_dirs=[run_dir])
        return

    max_workers = min(ts_max_parallel, len(run_dirs))
    run_q = deque(run_dirs)
    slot_q = deque(range(1, max_workers + 1))
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        fut_meta = {}
        while run_q and slot_q:
            run_dir = run_q.popleft()
            slot = slot_q.popleft()
            gpu_dev = f"cuda:{(slot - 1) % gpu_count_ts}"
            fut = ex.submit(
                _run_ts_worker,
                run_dir,
                args.num_arms,
                indices,
                args.repeats,
                args.force,
                True,
                gpu_dev,
                True,
            )
            fut_meta[fut] = (run_dir, slot)
        with tqdm(total=len(run_dirs), desc="TS runs", unit="run", position=0) as pbar:
            while fut_meta:
                done, _ = wait(set(fut_meta.keys()), return_when=FIRST_COMPLETED)
                for fut in done:
                    run_dir, slot = fut_meta.pop(fut)
                    _ = fut.result()
                    _refresh_delta_tau_tau(run_dirs=run_dirs, done_dirs=[run_dir])
                    pbar.update(1)
                    slot_q.append(slot)
                    if run_q and slot_q:
                        nxt = run_q.popleft()
                        nxt_slot = slot_q.popleft()
                        gpu_dev = f"cuda:{(nxt_slot - 1) % gpu_count_ts}"
                        nxt_fut = ex.submit(
                            _run_ts_worker,
                            nxt,
                            args.num_arms,
                            indices,
                            args.repeats,
                            args.force,
                            True,
                            gpu_dev,
                            True,
                        )
                        fut_meta[nxt_fut] = (nxt, nxt_slot)


if __name__ == "__main__":
    main()
