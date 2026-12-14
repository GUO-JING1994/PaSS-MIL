#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Fixed-width console output for each epoch.

Classification and survival/regression tasks select their appropriate metric
layout without relying on a third-party table package.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

from utils.metrics import format_bytes_as_gb, format_metric, format_percent
from utils.types import EvalDetail, TrainDetail


# ---- Column widths ----
_METRIC_W = 18
_VALUE_W = 14

_SEP_LINE = "─" * 110
_THIN_SEP = "-" * 110


def _fmt(val: str, width: int = _VALUE_W) -> str:
    return f"{val:>{width}}"


def _print_header(task_type: str, epoch: int, total: int, has_test: bool) -> None:
    is_surv = task_type == "survival"
    tag = "SURV" if is_surv else "CLS"
    print(f"\n{_SEP_LINE}")
    print(f"  Epoch {epoch:4d}/{total:<4d}  [{tag}]  {'[Train/Val/Test]' if has_test else '[Train/Val]'}")
    print(_THIN_SEP)

    col_train = _fmt("Train")
    col_val = _fmt("Val")
    cols = f"{'Metric':<{_METRIC_W}}{col_train}{col_val}"
    if has_test:
        cols += _fmt("Test")
    cols += _fmt("Best")
    print(cols)
    print(_THIN_SEP)


def _row(metric: str, train_val: str, val_val: str, test_val: str = "", best_val: str = "", has_test: bool = False) -> str:
    line = f"  {metric:<{_METRIC_W-2}}{_fmt(train_val)}{_fmt(val_val)}"
    if has_test:
        line += _fmt(test_val)
    line += _fmt(best_val)
    return line


def print_epoch_metrics_table(
    epoch: int,
    train_detail: TrainDetail,
    val_detail: EvalDetail,
    best_val_score: float,
    monitor_name: str,
    monitor_value: float,
    lr: float,
    train_time_sec: float,
    val_time_sec: float,
    prev_row: Dict[str, Any] | None,
    test_detail: EvalDetail | None = None,
    test_time_sec: float | None = None,
    include_test: bool | None = None,
    task_type: str = "classification",
    total_epochs: int | None = None,
) -> None:
    has_test = bool(include_test) if include_test is not None else (test_detail is not None)
    task_norm = str(task_type).strip().lower()
    is_survival = task_norm == "survival"

    _print_header(task_norm, epoch, int(total_epochs) if total_epochs is not None else epoch, has_test)

    # ---- Shared metrics ----
    t_loss = f"{train_detail.result.loss:.4f}"
    v_loss = f"{val_detail.result.loss:.4f}"
    ts_loss = f"{test_detail.result.loss:.4f}" if test_detail else "-"

    t_si_mean = f"{train_detail.s_i_mean:.4f}"
    v_si_mean = f"{val_detail.s_i_mean:.4f}"
    ts_si_mean = f"{test_detail.s_i_mean:.4f}" if test_detail else "-"

    t_si_sp = format_percent(train_detail.s_i_sparsity)
    v_si_sp = format_percent(val_detail.s_i_sparsity)
    ts_si_sp = format_percent(test_detail.s_i_sparsity) if test_detail else "-"
    t_reg = f"{train_detail.result.budget_loss:.0e}/{train_detail.result.smoothness_loss:.0e}"
    v_reg = f"{val_detail.result.budget_loss:.0e}/{val_detail.result.smoothness_loss:.0e}"
    ts_reg = (
        f"{test_detail.result.budget_loss:.0e}/{test_detail.result.smoothness_loss:.0e}"
        if test_detail
        else "-"
    )

    t_grad = f"{train_detail.grad_norm:.4f}"
    t_mem = format_bytes_as_gb(train_detail.memory_peak_bytes)
    t_time_str = f"{train_time_sec:.1f}s"
    v_time_str = f"{val_time_sec:.1f}s"
    ts_time_str = f"{test_time_sec:.1f}s" if test_time_sec else "-"
    lr_str = f"{lr:.3e}"

    if is_survival:
        # Survival-only metrics.
        v_ci = format_metric(val_detail.c_index)
        ts_ci = format_metric(test_detail.c_index) if test_detail else "-"

        monitor_label = monitor_name.upper()
        v_monitor = format_metric(monitor_value)
        b_monitor = format_metric(best_val_score)

        lines = [
            ("Loss",              t_loss,          v_loss,          ts_loss,       "-"),
            ("C-Index",           "-",             v_ci,            ts_ci,         "-"),
            (monitor_label,       "-",             v_monitor,       "-",           b_monitor),
            ("Grad Norm",         t_grad,          "-",             "-",           "-"),
            ("s_i Mean",          t_si_mean,       v_si_mean,       ts_si_mean,    "-"),
            ("s_i Sparsity",      t_si_sp,         v_si_sp,         ts_si_sp,      "-"),
            ("Reg b/s",           t_reg,           v_reg,           ts_reg,        "-"),
            ("alpha fwd/bwd",     f"{train_detail.alpha_fwd:.4f}/{train_detail.alpha_bwd:.4f}", "-", "-", "-"),
            ("Memory Peak",       t_mem,           "-",             "-",           "-"),
            ("Time",              t_time_str,      v_time_str,      ts_time_str,   "-"),
            ("LR",                lr_str,          "-",             "-",           "-"),
        ]
    else:
        # Classification-only metrics.
        t_acc = format_percent(train_detail.result.acc)
        v_acc = format_percent(val_detail.result.acc)
        ts_acc = format_percent(test_detail.result.acc) if test_detail else "-"

        v_auc = format_percent(val_detail.auc_macro)
        ts_auc = format_percent(test_detail.auc_macro) if test_detail else "-"

        v_f1 = format_percent(val_detail.f1_macro)
        ts_f1 = format_percent(test_detail.f1_macro) if test_detail else "-"

        v_bal = format_percent(val_detail.balanced_acc)
        ts_bal = format_percent(test_detail.balanced_acc) if test_detail else "-"

        monitor_label = monitor_name.upper()
        v_monitor = format_percent(monitor_value)
        b_monitor = format_percent(best_val_score)

        lines = [
            ("Loss",              t_loss,          v_loss,          ts_loss,       "-"),
            ("Accuracy",          t_acc,           v_acc,           ts_acc,        "-"),
            ("AUC Macro",         "-",             v_auc,           ts_auc,        "-"),
            ("F1 Macro",          "-",             v_f1,            ts_f1,         "-"),
            ("Balanced Acc",      "-",             v_bal,           ts_bal,        "-"),
            (monitor_label,       "-",             v_monitor,       "-",           b_monitor),
            ("Grad Norm",         t_grad,          "-",             "-",           "-"),
            ("s_i Mean",          t_si_mean,       v_si_mean,       ts_si_mean,    "-"),
            ("s_i Sparsity",      t_si_sp,         v_si_sp,         ts_si_sp,      "-"),
            ("Reg b/s",           t_reg,           v_reg,           ts_reg,        "-"),
            ("alpha fwd/bwd",     f"{train_detail.alpha_fwd:.4f}/{train_detail.alpha_bwd:.4f}", "-", "-", "-"),
            ("Memory Peak",       t_mem,           "-",             "-",           "-"),
            ("Time",              t_time_str,      v_time_str,      ts_time_str,   "-"),
            ("LR",                lr_str,          "-",             "-",           "-"),
        ]

    for metric, tv, vv, tsv, bv in lines:
        print(_row(metric, tv, vv, tsv, bv, has_test))

    print(_SEP_LINE)

    # ---- Trend delta ----
    if prev_row is not None:
        d_score = float(monitor_value) - float(prev_row.get("val_score", 0.0))
        d_loss = float(val_detail.result.loss) - float(prev_row.get("val_loss", 0.0))
        if is_survival:
            tail = f"val_c_index={format_metric(val_detail.c_index)}"
        else:
            tail = f"val_auc_macro={format_percent(val_detail.auc_macro)}"
        print(f"  [Δ] {monitor_label}: {d_score:+.6f}  |  val_loss: {d_loss:+.4f}  |  {tail}")
        print(_THIN_SEP)


def print_final_summary(
    best_val_score: float,
    best_val_acc: float,
    best_val_epoch: int | None,
    monitor_name: str,
    final_test: Dict[str, Any] | None = None,
    task_type: str = "classification",
) -> None:
    """Print the final training summary."""
    is_surv = str(task_type).strip().lower() == "survival"
    print(f"\n{'='*80}")
    print("  TRAINING FINISHED")
    print(f"  Best Val Score ({monitor_name}): {best_val_score:.6f}")
    print(f"  Best Val Acc:                   {best_val_acc:.4f}")
    if best_val_epoch is not None:
        print(f"  Best Epoch:                     {best_val_epoch}")
    if final_test:
        print(f"{_THIN_SEP}")
        print("  Final Test Results:")
        for k, v in final_test.items():
            if k == "confusion_matrix":
                continue
            if isinstance(v, float):
                print(f"    {k:<20s}: {v:.6f}")
            else:
                print(f"    {k:<20s}: {v}")
    print(f"{'='*80}\n")


# ---- Misclassification summary ----

def summarize_misclassification_frequency(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    counts: Dict[str, int] = {}
    for record in records:
        for item in record.get("misclassified", []):
            slide_id = str(item["slide_id"])
            counts[slide_id] = counts.get(slide_id, 0) + 1
    return [
        {"slide_id": slide_id, "count": cnt}
        for slide_id, cnt in sorted(counts.items(), key=lambda x: (-x[1], x[0]))
    ]
