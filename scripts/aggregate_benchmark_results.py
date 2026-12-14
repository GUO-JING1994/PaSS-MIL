#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate benchmark output directories into publication-ready CSV and LaTeX.

``benchmark_results.csv`` contains one model per row and one dataset-metric
pair per column. ``benchmark_results.tex`` is ready to paste into an Overleaf
table. Missing metrics are rendered as ``-``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _find_json(path: Path, name: str) -> Optional[Path]:
    """Recursively find the newest path matching a JSON filename."""
    candidates = sorted(path.rglob(name))
    return candidates[-1] if candidates else None


def _try_load(p: Optional[Path]) -> Dict[str, Any]:
    if p is None or not p.exists():
        return {}
    try:
        with open(p, "r") as f:
            return json.load(f)
    except Exception:
        return {}


def _fmt_mean_std(mean: Any, std: Any, decimals: int = 4) -> str:
    """Format a mean and standard deviation."""
    try:
        m = float(mean)
        s = float(std) if std is not None else 0.0
        return f"{m:.{decimals}f} ± {s:.{decimals}f}"
    except (TypeError, ValueError):
        return "-"


def _fmt_mean_only(mean: Any, decimals: int = 4) -> str:
    """Format a mean when no standard deviation is available."""
    try:
        return f"{float(mean):.{decimals}f}"
    except (TypeError, ValueError):
        return "-"


def _extract_cv_metrics(cv_summary: Dict[str, Any]) -> Dict[str, str]:
    """Extract formatted metrics from ``cv_summary.json``."""
    out: Dict[str, str] = {}

    # AUC
    val_metrics = cv_summary.get("val_metrics", {})
    if val_metrics:
        auc = val_metrics.get("auc", {})
        out["AUC"] = _fmt_mean_std(auc.get("mean"), auc.get("std"))
        acc = val_metrics.get("acc", {})
        out["ACC"] = _fmt_mean_std(acc.get("mean"), acc.get("std"))
        f1 = val_metrics.get("f1_macro", {})
        out["F1"] = _fmt_mean_std(f1.get("mean"), f1.get("std"))
        bacc = val_metrics.get("balanced_acc", {})
        out["BACC"] = _fmt_mean_std(bacc.get("mean"), bacc.get("std"))

    # C-Index (survival)
    cidx = val_metrics.get("c_index", {})
    cidx_mean = cidx.get("mean") if cidx else None
    if cidx_mean is not None:
        out["C_INDEX"] = _fmt_mean_std(cidx.get("mean"), cidx.get("std"))

    # Best val score
    best_val_acc = cv_summary.get("best_val_acc", {})
    if best_val_acc and best_val_acc.get("mean") is not None:
        out["BEST_VAL_ACC"] = _fmt_mean_std(best_val_acc.get("mean"), best_val_acc.get("std"))

    return out


def _build_benchmark_table(
    run_root: Path,
    models: List[str],
    datasets: List[str],
) -> Tuple[List[str], List[Dict[str, str]]]:
    """Build a benchmark table with models as rows and metrics as columns.

    Returns:
        (columns, rows) where rows are list of dicts.
    """
    # Determine which metrics are available
    all_metrics: set = set()
    raw_data: Dict[str, Dict[str, Dict[str, str]]] = {}  # model -> dataset -> {metric: value}

    for model in models:
        raw_data[model] = {}
        for dataset in datasets:
            exp_dir = run_root / dataset / model
            cv_path = _find_json(exp_dir, "cv_summary.json")
            cv_data = _try_load(cv_path)

            if cv_data:
                metrics = _extract_cv_metrics(cv_data)
            else:
                # Try single-fold summary as fallback
                summary_path = _find_json(exp_dir, "summary.json")
                summary_data = _try_load(summary_path)
                if summary_data:
                    best_val = summary_data.get("best_val", {}) or {}
                    final_test = summary_data.get("final_test", {}) or {}
                    metrics = {
                        "AUC": _fmt_mean_only(best_val.get("auc") or final_test.get("auc")),
                        "ACC": _fmt_mean_only(best_val.get("acc") or final_test.get("acc")),
                        "F1": _fmt_mean_only(best_val.get("f1_macro") or final_test.get("f1_macro")),
                        "BACC": _fmt_mean_only(best_val.get("balanced_acc") or final_test.get("balanced_acc")),
                    }
                else:
                    metrics = {"STATUS": "FAILED"}

            raw_data[model][dataset] = metrics
            all_metrics.update(metrics.keys())

    # Determine which metrics to show as columns
    # Priority order for classification: AUC, ACC, F1, BACC
    # For survival: C_INDEX
    priority = ["AUC", "ACC", "F1", "BACC", "C_INDEX", "BEST_VAL_ACC"]
    sorted_metrics = [m for m in priority if m in all_metrics]
    # Add any remaining metrics
    for m in sorted(all_metrics):
        if m not in sorted_metrics:
            sorted_metrics.append(m)

    # Build columns: Model, {Dataset}_{Metric} per metric
    columns = ["Model"]
    for metric in sorted_metrics:
        for dataset in datasets:
            columns.append(f"{dataset}_{metric}")

    rows: List[Dict[str, str]] = []
    for model in models:
        row = {"Model": model}
        for metric in sorted_metrics:
            for dataset in datasets:
                col = f"{dataset}_{metric}"
                val = raw_data.get(model, {}).get(dataset, {}).get(metric, "-")
                row[col] = val if val else "-"
        rows.append(row)

    return columns, rows


def _write_csv(path: Path, columns: List[str], rows: List[Dict[str, str]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_latex(path: Path, columns: List[str], rows: List[Dict[str, str]]) -> None:
    """Write LaTeX table suitable for direct pasting into Overleaf."""
    n_cols = len(columns)
    col_spec = "l" + "c" * (n_cols - 1)

    lines: List[str] = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"  \centering")
    lines.append(r"  \caption{Benchmark Results (5-Fold CV)}")
    lines.append(r"  \label{tab:benchmark}")
    lines.append(r"  \small")
    lines.append(f"  \\begin{{tabular}}{{{col_spec}}}")
    lines.append(r"    \toprule")

    # Header
    header_parts = []
    for col in columns:
        # Escape LaTeX special chars
        h = col.replace("_", r"\_")
        header_parts.append(h)
    lines.append("    " + " & ".join(header_parts) + r" \\")
    lines.append(r"    \midrule")

    # Rows
    for row in rows:
        row_parts = []
        for col in columns:
            val = row.get(col, "-")
            val = str(val).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
            row_parts.append(val)
        lines.append("    " + " & ".join(row_parts) + r" \\")

    lines.append(r"    \bottomrule")
    lines.append(r"  \end{tabular}")
    lines.append(r"\end{table}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Aggregate benchmark results into CSV/LaTeX tables")
    p.add_argument("--run-root", required=True, help="Benchmark output root directory")
    p.add_argument("--benchmark-config", default="", help="Path to benchmark_config.yaml (reads models/datasets)")
    p.add_argument("--models", default="", help="JSON list or comma-separated model names (override)")
    p.add_argument("--datasets", default="", help="JSON list or comma-separated dataset names (override)")
    p.add_argument("--csv", default="benchmark_results.csv", help="Output CSV path")
    p.add_argument("--tex", default="benchmark_results.tex", help="Output LaTeX path")
    return p.parse_args()


def _entry_names(entries: Any) -> List[str]:
    names: List[str] = []
    for item in entries or []:
        if isinstance(item, str):
            names.append(item)
        elif isinstance(item, dict) and item.get("name"):
            names.append(str(item["name"]))
    return names


def main() -> None:
    args = parse_args()
    run_root = Path(args.run_root).expanduser().resolve()

    models: List[str] = []
    datasets: List[str] = []

    # Prefer model and dataset names from benchmark_config.yaml.
    bm_cfg_path = args.benchmark_config
    if bm_cfg_path:
        bm_path = Path(bm_cfg_path).expanduser().resolve()
        if bm_path.exists():
            try:
                import yaml
                with open(bm_path, "r") as f:
                    bm = yaml.safe_load(f)
                bm_section = bm.get("benchmark", {}) if bm else {}
                models = _entry_names(bm_section.get("models", []))
                datasets = _entry_names(bm_section.get("datasets", []))
            except Exception:
                pass

    # CLI override: --models / --datasets
    if args.models:
        try:
            models = json.loads(args.models)
        except json.JSONDecodeError:
            models = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.datasets:
        try:
            datasets = json.loads(args.datasets)
        except json.JSONDecodeError:
            datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]

    # Fall back to discovery from the output directory structure.
    if not models or not datasets:
        if run_root.exists():
            discovered_models = set()
            discovered_datasets = set()
            for child in run_root.iterdir():
                if child.is_dir() and not child.name.startswith(".") and child.name not in ("logs", "state"):
                    discovered_datasets.add(child.name)
                    for sub in child.iterdir():
                        if sub.is_dir():
                            discovered_models.add(sub.name)
            if not models:
                models = sorted(discovered_models)
            if not datasets:
                datasets = sorted(discovered_datasets)

    if not models or not datasets:
        print("[generate_benchmark_table] No models/datasets found. Check run-root.")
        return

    print(f"[generate_benchmark_table] models={models}, datasets={datasets}")

    columns, rows = _build_benchmark_table(run_root, models, datasets)
    csv_path = Path(args.csv).expanduser().resolve()
    tex_path = Path(args.tex).expanduser().resolve()

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    _write_csv(csv_path, columns, rows)
    _write_latex(tex_path, columns, rows)

    print(f"[generate_benchmark_table] {len(rows)} models x {len(datasets)} datasets")
    print(f"  CSV: {csv_path}")
    print(f"  TEX: {tex_path}")


if __name__ == "__main__":
    main()
