#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Multi-GPU or single-GPU benchmark scheduler.

The scheduler launches one isolated training subprocess per task, binds it to
an explicit CUDA device, and applies per-model/per-dataset YAML overrides.
Parent-process preloading is optional and only warms OS cache for subprocesses;
it does not imply a shared Python object cache.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


_ENV_DEFAULT_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*):-([^}]*)\}")


def _expand_config_path_value(value: str) -> str:
    """Expand ``$VAR`` and portable ``${VAR:-fallback}`` YAML path values."""
    value = _ENV_DEFAULT_PATTERN.sub(
        lambda match: os.environ.get(match.group(1), match.group(2)), str(value)
    )
    return os.path.expanduser(os.path.expandvars(value))


# ============================================================================
# Data structures
# ============================================================================

@dataclass
class Task:
    cmd: str
    name: str
    gpu_id: int
    log_dir: Path
    proc: Optional[subprocess.Popen] = None
    start_time: float = 0.0
    end_time: float = 0.0
    returncode: Optional[int] = None


@dataclass
class BenchmarkConfig:
    name: str = "Benchmark"
    seed: int = 2026
    k_folds: int = 5
    cv_strategy: str = "stratified"
    baseline_config: str = "configs/base.yaml"
    datasets: List[Dict[str, Any]] = field(default_factory=list)
    models: List[Dict[str, Any]] = field(default_factory=list)
    output_root: str = "log/benchmark"
    gpus: List[int] = field(default_factory=lambda: [0])
    max_parallel: int = 1
    skip_existing: bool = True
    # Training subprocesses cannot reuse the parent Python cache; keep disabled by default.
    preload_datasets: bool = False


# ============================================================================
# GPU / Config parsing
# ============================================================================

def detect_gpus() -> List[int]:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        return [int(line.strip()) for line in result.stdout.strip().split("\n") if line.strip()]
    except Exception:
        return [0]


def parse_gpus(spec: str) -> List[int]:
    if str(spec).strip().lower() == "auto":
        return detect_gpus()
    parts = str(spec).split(",")
    gpus = []
    for p in parts:
        p = p.strip()
        if "-" in p:
            lo, hi = p.split("-", 1)
            gpus.extend(range(int(lo), int(hi) + 1))
        elif p:
            gpus.append(int(p))
    return sorted(set(gpus))


def _normalize_overrides(overrides: Any) -> List[str]:
    if isinstance(overrides, dict):
        return [f"{k}={v}" for k, v in overrides.items()]
    if isinstance(overrides, (list, tuple)):
        return [str(v) for v in overrides]
    return []


def _parse_named_entries(raw_entries: Any, kind: str) -> List[Dict[str, Any]]:
    """Parse string or mapping entries with optional config overrides."""
    entries: List[Dict[str, Any]] = []
    for item in raw_entries or []:
        if isinstance(item, str):
            entries.append({"name": item, "dataset": item, "overrides": []})
        elif isinstance(item, dict):
            name = item.get("name", "")
            if not name:
                print(f"[WARN] skipping invalid {kind} entry: {item}", file=sys.stderr)
                continue
            entry = dict(item)
            entry["name"] = str(name)
            entry["dataset"] = str(item.get("dataset", name))
            entry["overrides"] = _normalize_overrides(item.get("overrides", {}))
            entries.append(entry)
        else:
            print(f"[WARN] skipping invalid {kind} entry: {item}", file=sys.stderr)
    return entries


def load_benchmark_config(yaml_path: str, project_root: Path) -> BenchmarkConfig:
    """Load benchmark YAML and normalize its model/dataset overrides."""
    try:
        import yaml
    except ImportError:
        print("[ERROR] PyYAML not installed", file=sys.stderr)
        sys.exit(1)

    with open(yaml_path, "r") as f:
        raw = yaml.safe_load(f)

    bm = raw.get("benchmark", {})
    cfg = BenchmarkConfig()
    cfg.name = bm.get("name", cfg.name)
    cfg.seed = int(bm.get("seed", cfg.seed))
    cfg.k_folds = int(bm.get("k_folds", cfg.k_folds))
    cfg.cv_strategy = str(bm.get("cv_strategy", cfg.cv_strategy))
    cfg.output_root = _expand_config_path_value(str(bm.get("output_root", cfg.output_root)))
    cfg.skip_existing = bool(bm.get("skip_existing", cfg.skip_existing))
    cfg.preload_datasets = bool(bm.get("preload_datasets", cfg.preload_datasets))

    # Resolve baseline_config relative to the repository root when needed.
    baseline = bm.get("baseline_config", cfg.baseline_config)
    bl_path = Path(baseline)
    if not bl_path.is_absolute():
        bl_path = project_root / bl_path
    cfg.baseline_config = str(bl_path.resolve())

    # Resolve the portable output path after environment expansion.
    out_path = Path(cfg.output_root)
    if not out_path.is_absolute():
        out_path = project_root / out_path
    cfg.output_root = str(out_path.resolve())

    # String and mapping forms share one parsing contract.
    cfg.datasets = _parse_named_entries(bm.get("datasets", []), "dataset")
    cfg.models = _parse_named_entries(bm.get("models", []), "model")

    # GPU
    gpu_spec = bm.get("gpus", "0")
    if isinstance(gpu_spec, (list, tuple)):
        cfg.gpus = [int(g) for g in gpu_spec]
    else:
        cfg.gpus = parse_gpus(str(gpu_spec))

    cfg.max_parallel = max(1, int(bm.get("max_parallel", 1)))

    return cfg


# ============================================================================
# Optional parent-process preload
# ============================================================================

def preload_for_benchmark(cfg: BenchmarkConfig, project_root: Path):
    """Optionally warm the parent process and OS cache for benchmark datasets.

    Benchmark tasks use independent Python subprocesses, so this cannot share
    a global Python cache with training. It is useful only for OS page-cache
    warming or cache diagnostics and should stay disabled for broad sweeps.
    """
    if not cfg.preload_datasets:
        return

    # Read the graph roots and presets needed for cache warming.
    try:
        import yaml
        with open(cfg.baseline_config, "r") as f:
            base = yaml.safe_load(f)
    except Exception:
        print("[Preload] unable to read baseline config; skipping preload")
        return

    data_cfg = base.get("data", {})
    presets = data_cfg.get("presets", {})
    roots = data_cfg.get("roots", {})
    pyg_root = _expand_config_path_value(str(roots.get("pyg_dir", "data/pyg")))
    max_nodes = int(data_cfg.get("max_nodes", 0))
    scan_mode = data_cfg.get("scan_mode", "hilbert")

    # Make repository modules importable for the cache helper.
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from data.global_cache import preload_directory

    preloaded: set[str] = set()
    for dataset_entry in cfg.datasets:
        ds_name = str(dataset_entry.get("dataset", dataset_entry.get("name", ""))).strip().lower()
        if ds_name in preloaded:
            continue
        preloaded.add(ds_name)
        if ds_name == "lung":
            # Lung uses separate LUAD and LUSC graph directories.
            luad_dir = Path(pyg_root) / "LUAD_pyg"
            lusc_dir = Path(pyg_root) / "LUSC_pyg"
            for d in [luad_dir, lusc_dir]:
                if d.is_dir():
                    preload_directory(str(d), max_nodes=max_nodes, scan_mode=scan_mode,
                                      num_threads=8, verbose=True)
        else:
            preset = presets.get(ds_name, {})
            subdir = preset.get("pyg_subdir", f"{ds_name.upper()}_pyg")
            pyg_dir = Path(pyg_root) / subdir
            if pyg_dir.is_dir():
                preload_directory(str(pyg_dir), max_nodes=max_nodes, scan_mode=scan_mode,
                                  num_threads=8, verbose=True)

    print("[Preload] Parent preload completed; child processes inherit COW pages.")
    print(f"[Preload] Cache statistics: {__import__('data.global_cache', fromlist=['get_cache_stats']).get_cache_stats()}")


# ============================================================================
# Task-command construction.
# ============================================================================

def build_task_commands(cfg: BenchmarkConfig, project_root: Path) -> List[Tuple[str, str]]:
    """Generate training commands for every model-by-dataset combination."""
    tasks = []
    train_script = project_root / "train.py"

    for model_entry in cfg.models:
        model_name = model_entry["name"]
        overrides = model_entry.get("overrides", [])

        for dataset_entry in cfg.datasets:
            dataset_name = str(dataset_entry["name"])
            dataset_base = str(dataset_entry.get("dataset", dataset_name))
            dataset_overrides = dataset_entry.get("overrides", [])
            exp_id = f"{model_name}__{dataset_name}"
            exp_dir = Path(cfg.output_root) / dataset_name / model_name

            # Build the scheduler-owned override list.
            override_list = [
                f"model.name={model_name}",
                f"data.dataset={dataset_base}",
                f"data.preload=false",  # Benchmark children never preload whole directories.
                f"cv.enabled=true",
                f"cv.n_splits={cfg.k_folds}",
                f"cv.strategy={cfg.cv_strategy}",
                f"cv.seed={cfg.seed}",
                f"data.paths.output_root={exp_dir}",
                f"project.output_tag={model_name}_{dataset_name}",
                f"runtime.seed={cfg.seed}",
            ]
            # Add per-dataset overrides.
            for ov in dataset_overrides:
                if ov not in override_list:
                    override_list.append(ov)
            # Add per-model overrides.
            for ov in overrides:
                if ov not in override_list:
                    override_list.append(ov)

            cmd_parts = [
                sys.executable, str(train_script),
                "--config", cfg.baseline_config,
            ]
            for ov in override_list:
                cmd_parts += ["--override", ov]

            cmd = " ".join(f'"{p}"' if " " in str(p) else str(p) for p in cmd_parts)
            tasks.append((exp_id, cmd))

    return tasks


# ============================================================================
# Task scheduling and execution.
# ============================================================================

def run_all(tasks: List[Tuple[str, str]], gpus: List[int], output_root: Path,
            skip_existing: bool = True, max_parallel_per_gpu: int = 1):
    """Start all tasks with bounded parallelism and wait for completion."""
    n_gpus = len(gpus)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = output_root / "logs" / stamp
    log_dir.mkdir(parents=True, exist_ok=True)
    success_dir = output_root / "state" / "success"
    failed_dir = output_root / "state" / "failed"
    success_dir.mkdir(parents=True, exist_ok=True)
    failed_dir.mkdir(parents=True, exist_ok=True)

    scheduled = []
    for i, (exp_id, cmd) in enumerate(tasks):
        gpu_id = gpus[i % n_gpus]
        scheduled.append(Task(
            cmd=cmd, name=exp_id, gpu_id=gpu_id,
            log_dir=log_dir,
        ))

    print(f"\n[Scheduler] {len(scheduled)} tasks -> {n_gpus} GPUs")
    gpu_task_count = {}
    for t in scheduled:
        gpu_task_count[t.gpu_id] = gpu_task_count.get(t.gpu_id, 0) + 1
    for gid, cnt in sorted(gpu_task_count.items()):
        print(f"  GPU {gid}: {cnt} tasks")

    pending: List[Task] = []
    for t in scheduled:
        if skip_existing:
            exp_dirs = [output_root / t.name.replace("__", "/")]
            if "__" in t.name:
                left, right = t.name.split("__", 1)
                exp_dirs.append(output_root / right / left)
            success_marker = success_dir / f"{t.name}.ok"
            has_cv_summary = any(list(exp_dir.glob("*/cv_summary.json")) for exp_dir in exp_dirs)
            if has_cv_summary or success_marker.exists():
                (failed_dir / f"{t.name}.fail").unlink(missing_ok=True)
                print(f"  [skip] {t.name}")
                continue
        pending.append(t)

    active: List[Task] = []
    gpu_active = {gid: 0 for gid in gpus}
    max_parallel_per_gpu = max(1, int(max_parallel_per_gpu))

    def _start_task(t: Task) -> None:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(t.gpu_id)
        env["PASSMIL_LOG_TO_FILE"] = "1"  # Child process reduces terminal-only output.
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

        log_file = t.log_dir / f"{t.name}.log"
        log_file.parent.mkdir(parents=True, exist_ok=True)

        with open(log_file, "w") as lf:
            lf.write(f"# exp_id={t.name}\n")
            lf.write(f"# GPU={t.gpu_id}\n")
            lf.write(f"# CMD={t.cmd}\n")
            lf.write(f"# Started={datetime.now()}\n\n")

        t.proc = subprocess.Popen(
            t.cmd, shell=True, env=env,
            stdout=open(log_file, "a"), stderr=subprocess.STDOUT,
            cwd=str(Path(__file__).resolve().parent),
        )
        t.start_time = time.time()
        active.append(t)
        gpu_active[t.gpu_id] += 1
        print(f"  [{t.name}] started (GPU {t.gpu_id})")

    def _launch_available() -> None:
        for t in list(pending):
            if gpu_active.get(t.gpu_id, 0) >= max_parallel_per_gpu:
                continue
            pending.remove(t)
            _start_task(t)

    _launch_available()

    if not active and not pending:
        print("[Scheduler] All tasks are complete or skipped.")
        return

    # Wait for the active and queued tasks.
    print(f"\n[Scheduler] Waiting for {len(active) + len(pending)} tasks...\n")
    while active or pending:
        for t in list(active):
            if t.proc is not None:
                ret = t.proc.poll()
                if ret is not None:
                    t.returncode = ret
                    t.end_time = time.time()
                    elapsed = t.end_time - t.start_time
                    status = "OK" if ret == 0 else f"FAIL({ret})"
                    print(f"  [{t.name}] {status} elapsed={elapsed:.0f}s GPU {t.gpu_id}")

                    # Write a durable task-status marker.
                    success_marker = success_dir / f"{t.name}.ok"
                    failed_marker = failed_dir / f"{t.name}.fail"
                    if ret == 0:
                        success_marker.write_text(f"rc=0 elapsed={elapsed:.0f}s")
                        failed_marker.unlink(missing_ok=True)
                    else:
                        failed_marker.write_text(f"rc={ret} elapsed={elapsed:.0f}s")
                        success_marker.unlink(missing_ok=True)

                    active.remove(t)
                    gpu_active[t.gpu_id] = max(0, gpu_active.get(t.gpu_id, 0) - 1)
        _launch_available()
        if active or pending:
            time.sleep(2)

    # Summary.
    print(f"\n{'='*60}")
    scheduled_names = {t.name for t in scheduled}
    ok_markers = [success_dir / f"{name}.ok" for name in scheduled_names if (success_dir / f"{name}.ok").exists()]
    fail_markers = [failed_dir / f"{name}.fail" for name in scheduled_names if (failed_dir / f"{name}.fail").exists()]
    ok_count = len(ok_markers)
    fail_count = len(fail_markers)
    print(f"[Scheduler] Completed: {ok_count} succeeded / {fail_count} failed")
    if fail_count:
        for fpath in fail_markers:
            print(f"  FAIL: {fpath.stem} → {fpath.read_text().strip()}")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Multi-GPU Benchmark Scheduler")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to benchmark_config.yaml")
    parser.add_argument("--gpus", type=str, default=None,
                        help="GPU list (overrides the YAML gpus field)")
    parser.add_argument("--task-file", type=str, default=None,
                        help="Read custom task commands from a file")
    parser.add_argument("--tasks", nargs="*", default=None,
                        help="Specify task commands directly")
    parser.add_argument("--no-preload", action="store_true",
                        help="Disable parent preload (each child loads data independently)")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent

    # Load configuration.
    if args.config:
        cfg = load_benchmark_config(args.config, project_root)
    else:
        cfg = BenchmarkConfig()

    # CLI GPU override.
    if args.gpus is not None:
        cfg.gpus = parse_gpus(args.gpus)
    if args.no_preload:
        cfg.preload_datasets = False

    # Collect tasks.
    raw_tasks: List[str] = []
    if args.task_file:
        with open(args.task_file, "r") as f:
            raw_tasks = [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]
    if args.tasks:
        raw_tasks.extend(args.tasks)

    if args.config and not raw_tasks:
        # Build tasks from benchmark configuration.
        print(f"[Scheduler] Configuration: {cfg.name}")
        print(f"  Datasets: {[d['name'] for d in cfg.datasets]}")
        print(f"  Models: {[m['name'] for m in cfg.models]}")
        print(f"  GPUs: {cfg.gpus}")
        print(f"  K-Folds: {cfg.k_folds}")

        # Optional parent preload; disabled by default (see preload_for_benchmark).
        if cfg.preload_datasets:
            print("\n[Preload] Loading data in parent process...")
            preload_for_benchmark(cfg, project_root)

        # Build tasks.
        task_pairs = build_task_commands(cfg, project_root)

        # Execute.
        run_all(
            task_pairs,
            cfg.gpus,
            Path(cfg.output_root),
            cfg.skip_existing,
            max_parallel_per_gpu=cfg.max_parallel,
        )

        # Generate result tables.
        table_script = project_root / "scripts" / "generate_benchmark_table.py"
        if table_script.exists():
            print("\n[Scheduler] Generating result tables...")
            subprocess.run([
                sys.executable, str(table_script),
                "--run-root", cfg.output_root,
                "--benchmark-config", args.config,
                "--csv", f"{cfg.output_root}/benchmark_results.csv",
                "--tex", f"{cfg.output_root}/benchmark_results.tex",
            ])
    elif raw_tasks:
        # Direct-command mode.
        if cfg.preload_datasets:
            print("[WARN] Direct-command mode cannot preload because datasets are unknown.", file=sys.stderr)
        tasks = [(f"task{i:03d}", cmd) for i, cmd in enumerate(raw_tasks)]
        output_root = project_root / "outputs" / "benchmarks"
        run_all(tasks, cfg.gpus, output_root, skip_existing=False, max_parallel_per_gpu=cfg.max_parallel)
    else:
        print("[Scheduler] Error: provide --config, --task-file, or --tasks.", file=sys.stderr)
        print("\nExamples:")
        print("  python scripts/run_benchmarks.py --config configs/benchmark_config.yaml")
        print("  python scripts/run_benchmarks.py --gpus 0,1,2 --task-file tasks.txt")
        sys.exit(1)


if __name__ == "__main__":
    main()
