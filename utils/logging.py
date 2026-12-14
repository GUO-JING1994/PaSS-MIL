#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Structured logging for ``history.csv`` and ``summary.json``.

``history.csv`` stores one flat row per epoch; ``summary.json`` stores the
best validation and final-test results without deep nesting. Output locations
are selected by ``bootstrap.py`` or ``runner.py`` through
``config.data.paths.output_root`` or ``out_dir_override``; this module owns
only the file schema and payload.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from utils.seed import get_reproducibility_state


# ---- CSV History ----

# Classification CSV columns.
_CLASSIFICATION_CSV_COLUMNS = [
    "epoch",
    "train_loss", "train_acc",
    "val_loss", "val_acc", "val_auc", "val_auc_macro", "val_auc_micro",
    "val_f1_macro", "val_f1_weighted", "val_balanced_acc",
    "val_precision_macro", "val_recall_macro",
    "val_calibrated_threshold", "val_calibrated_acc",
    "val_calibrated_f1_macro", "val_calibrated_balanced_acc",
    "val_calibrated_precision_macro", "val_calibrated_recall_macro",
    "test_loss", "test_acc", "test_auc", "test_auc_macro", "test_auc_micro",
    "test_f1_macro", "test_balanced_acc",
    "test_calibrated_threshold", "test_calibrated_acc",
    "test_calibrated_f1_macro", "test_calibrated_balanced_acc",
    "test_calibrated_precision_macro", "test_calibrated_recall_macro",
    "train_s_i_mean", "train_s_i_sparsity",
    "val_s_i_mean", "val_s_i_sparsity",
    "train_budget_loss", "train_smoothness_loss",
    "val_budget_loss", "val_smoothness_loss",
    "train_grad_norm", "lr",
    "train_time_sec", "val_time_sec", "test_time_sec",
    "monitor_metric", "val_score", "best_val_score",
]

# Survival CSV columns.
_SURVIVAL_CSV_COLUMNS = [
    "epoch",
    "train_loss", "train_c_index",
    "val_loss", "val_c_index",
    "test_loss", "test_c_index",
    "train_s_i_mean", "train_s_i_sparsity",
    "val_s_i_mean", "val_s_i_sparsity",
    "train_budget_loss", "train_smoothness_loss",
    "val_budget_loss", "val_smoothness_loss",
    "train_grad_norm", "lr",
    "train_time_sec", "val_time_sec", "test_time_sec",
    "monitor_metric", "val_score", "best_val_score",
]


def _is_survival(config: Any) -> bool:
    return str(getattr(config.data, "task_type", "classification")).strip().lower() == "survival"


def get_csv_columns(config: Any) -> List[str]:
    """Return CSV field names for the configured task type."""
    return _SURVIVAL_CSV_COLUMNS if _is_survival(config) else _CLASSIFICATION_CSV_COLUMNS


def write_history_csv(
    path: Path,
    rows: List[Dict[str, Any]],
    columns: Optional[List[str]] = None,
) -> None:
    """Write training history rows to CSV."""
    if not rows:
        return

    cols = columns or list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


# ---- Summary JSON ----

def build_summary_dict(
    config: Any,
    best_val_score: float,
    best_val_acc: float,
    best_val_detail: Optional[Dict[str, Any]],
    best_val_epoch: Optional[int],
    monitor_metric: str,
    best_test_ckpt: Optional[str] = None,
    final_test: Optional[Dict[str, Any]] = None,
    train_count: int = 0,
    val_count: int = 0,
    test_count: int = 0,
    split_strategy: str = "",
    total_epochs: int = 0,
    early_stopped: bool = False,
    model_stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a flat summary dictionary.

    For K-fold CV, ``final_test`` and ``best_test_ckpt`` are ``None``.
    """
    task_type = str(getattr(config.data, "task_type", "classification")).strip().lower()
    is_surv = task_type == "survival"

    summary: Dict[str, Any] = {
        "dataset": str(getattr(config.data, "dataset", "unknown")),
        "task_type": task_type,
        "model": str(getattr(config.model, "name", "passmil")),
        "optimizer": str(getattr(config.train, "optimizer", "adamw")),
        "lr": float(config.train.lr),
        "weight_decay": float(config.train.weight_decay),
        "epochs_total": total_epochs,
        "early_stopped": early_stopped,
        "split_strategy": split_strategy,
        "train_count": train_count,
        "val_count": val_count,
        "test_count": test_count,
        "monitor_metric": monitor_metric,
        "best_val_score": float(best_val_score),
        "best_val_acc": float(best_val_acc),
        "best_val_epoch": best_val_epoch,
        "reproducibility": {
            "seed": int(getattr(config.runtime, "seed", 0)),
            "deterministic": bool(getattr(config.runtime, "deterministic", True)),
            "deterministic_warn_only": bool(
                getattr(config.runtime, "deterministic_warn_only", True)
            ),
            **get_reproducibility_state(),
        },
    }

    if model_stats:
        summary["model_stats"] = {
            "params": model_stats.get("params"),
            "params_fmt": model_stats.get("params_fmt"),
            "flops_estimate": model_stats.get("flops_estimate"),
            "flops_fmt": model_stats.get("flops_fmt"),
            "flops_note": model_stats.get("flops_note"),
            "mac_bytes": model_stats.get("mac_bytes"),
            "mac_fmt": model_stats.get("mac_fmt"),
        }

    if best_val_detail:
        summary["best_val"] = {
            "loss": best_val_detail.get("loss"),
            "acc": best_val_detail.get("acc"),
            "auc": best_val_detail.get("auc"),
            "auc_macro": best_val_detail.get("auc_macro"),
            "auc_micro": best_val_detail.get("auc_micro"),
            "f1_macro": best_val_detail.get("f1_macro"),
            "f1_weighted": best_val_detail.get("f1_weighted"),
            "balanced_acc": best_val_detail.get("balanced_acc"),
            "calibrated_threshold": best_val_detail.get("calibrated_threshold"),
            "calibrated_acc": best_val_detail.get("calibrated_acc"),
            "calibrated_f1_macro": best_val_detail.get("calibrated_f1_macro"),
            "calibrated_f1_weighted": best_val_detail.get("calibrated_f1_weighted"),
            "calibrated_balanced_acc": best_val_detail.get("calibrated_balanced_acc"),
            "calibrated_precision_macro": best_val_detail.get("calibrated_precision_macro"),
            "calibrated_recall_macro": best_val_detail.get("calibrated_recall_macro"),
            "calibrated_confusion_matrix": best_val_detail.get("calibrated_confusion_matrix"),
            "c_index": best_val_detail.get("c_index"),
            "precision_macro": best_val_detail.get("precision_macro"),
            "recall_macro": best_val_detail.get("recall_macro"),
        }

    if best_test_ckpt:
        summary["best_test_ckpt"] = best_test_ckpt

    if final_test:
        summary["final_test"] = {
            "loss": final_test.get("loss"),
            "acc": final_test.get("acc"),
            "auc": final_test.get("auc"),
            "auc_macro": final_test.get("auc_macro"),
            "auc_micro": final_test.get("auc_micro"),
            "f1_macro": final_test.get("f1_macro"),
            "f1_weighted": final_test.get("f1_weighted"),
            "balanced_acc": final_test.get("balanced_acc"),
            "calibrated_threshold": final_test.get("calibrated_threshold"),
            "calibrated_acc": final_test.get("calibrated_acc"),
            "calibrated_f1_macro": final_test.get("calibrated_f1_macro"),
            "calibrated_f1_weighted": final_test.get("calibrated_f1_weighted"),
            "calibrated_balanced_acc": final_test.get("calibrated_balanced_acc"),
            "calibrated_precision_macro": final_test.get("calibrated_precision_macro"),
            "calibrated_recall_macro": final_test.get("calibrated_recall_macro"),
            "calibrated_confusion_matrix": final_test.get("calibrated_confusion_matrix"),
            "c_index": final_test.get("c_index"),
            "precision_macro": final_test.get("precision_macro"),
            "recall_macro": final_test.get("recall_macro"),
            "confusion_matrix": final_test.get("confusion_matrix"),
        }

    return summary


def write_summary_json(path: Path, summary: Dict[str, Any]) -> None:
    """Write ``summary.json``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)


# Cross-validation aggregation.

def build_cv_summary(
    fold_summaries: List[Dict[str, Any]],
    n_splits: int,
    strategy: str,
    has_test: bool = False,
) -> Dict[str, Any]:
    """Compute mean and standard deviation from fold summaries for reporting."""
    import torch

    def _safe_values(key: str, subkey: Optional[str] = None):
        vals = []
        for s in fold_summaries:
            if subkey:
                d = s.get(key, {}) or {}
                v = d.get(subkey)
            else:
                v = s.get(key)
            if v is not None:
                try:
                    vals.append(float(v))
                except (TypeError, ValueError):
                    pass
        return vals

    def _mean_std(values: List[float]):
        if not values:
            return {"mean": None, "std": None, "count": 0}
        t = torch.tensor(values, dtype=torch.float64)
        return {
            "mean": float(t.mean().item()),
            "std": float(t.std(unbiased=False).item()),
            "count": len(values),
        }

    cv_summary = {
        "n_splits": n_splits,
        "strategy": strategy,
        "has_test": has_test,
        "best_val_acc": _mean_std(_safe_values("best_val_acc")),
        "best_val_score": _mean_std(_safe_values("best_val_score")),
    }

    val_metrics = [
        "loss", "acc", "auc", "auc_macro", "auc_micro",
        "f1_macro", "f1_weighted", "balanced_acc",
        "precision_macro", "recall_macro", "c_index",
        "calibrated_threshold", "calibrated_acc",
        "calibrated_f1_macro", "calibrated_f1_weighted",
        "calibrated_balanced_acc", "calibrated_precision_macro",
        "calibrated_recall_macro",
    ]
    cv_summary["val_metrics"] = {
        m: _mean_std(_safe_values("best_val", m)) for m in val_metrics
    }

    if has_test:
        cv_summary["test_metrics"] = {
            m: _mean_std(_safe_values("final_test", m)) for m in val_metrics
        }

    return cv_summary
