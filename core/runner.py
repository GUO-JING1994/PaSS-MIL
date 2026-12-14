#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Main training entry point built from ConfigLoader and modular core stages."""

from __future__ import annotations

import math
import os
import sys
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
import shutil
from typing import Any, Dict, List, Sequence

import torch

from core.bootstrap import bootstrap_training, resolve_dataset_artifacts, resolve_device
from core.distributed import cleanup_distributed, setup_distributed
from utils.ema import build_ema
from data import load_predefined_kfold_splits, split_kfold_dataset_paths
from core.epoch_eval import run_eval_epoch_single
from core.epoch_eval_ddp import run_eval_epoch_ddp
from core.epoch_train import run_train_epoch_ddp
from utils.logging import (
    build_cv_summary,
    build_summary_dict,
    get_csv_columns,
    write_history_csv,
    write_summary_json,
)
from utils.metrics import (
    compute_binary_threshold_metrics,
    find_best_binary_threshold,
    compute_precision_recall_balanced_from_confusion_matrix,
    format_metric,
    format_percent,
    print_confusion_matrix,
    print_misclassified,
    to_json_float,
    to_json_float_list,
)
from models.registry import ModelRegistry
from utils.reporting import print_epoch_metrics_table, print_final_summary
from utils.visualization import run_visualization_pass, select_visualization_paths
from utils.config_loader import ConfigLoader
from utils.checkpoint import load_model_state_dict
from utils.seed import set_seed


def _checkpoint_config_snapshot(cfg: Any) -> Dict[str, Any]:
    """Keep model metadata reproducible without embedding local data paths."""
    snapshot = ConfigLoader.to_dict(cfg)
    data_cfg = snapshot.get("data")
    if isinstance(data_cfg, dict):
        for key in ("paths", "roots"):
            if key in data_cfg:
                data_cfg[key] = "<external-data-location>"
    return snapshot


def _save_best_checkpoint(
    best_ckpt: Path,
    epoch: int,
    model: Any,
    optimizer: Any,
    best_val_metric: float,
    monitor_metric: str,
    cfg: Any,
    ema: Any | None = None,
    threshold_calibration: Dict[str, Any] | None = None,
    force: bool = False,
) -> None:
    checkpoint_cfg = getattr(getattr(cfg, "train", {}), "checkpoint", {}) or {}
    if isinstance(checkpoint_cfg, dict):
        save_best = bool(checkpoint_cfg.get("save_best", True))
        save_optimizer = bool(checkpoint_cfg.get("save_optimizer", False))
    else:
        save_best = bool(getattr(checkpoint_cfg, "save_best", True))
        save_optimizer = bool(getattr(checkpoint_cfg, "save_optimizer", False))

    if not save_best and not force:
        return

    payload = {
        "epoch": epoch,
        "model": model.state_dict(),
        "best_val_metric": best_val_metric,
        "monitor_metric": monitor_metric,
        "config": _checkpoint_config_snapshot(cfg),
    }
    if save_optimizer:
        payload["optimizer"] = optimizer.state_dict()
    if ema is not None:
        payload["ema"] = ema.state_dict()
    if threshold_calibration is not None:
        payload["threshold_calibration"] = threshold_calibration
    torch.save(payload, best_ckpt)


def _unwrap_model(model: Any) -> Any:
    return model.module if hasattr(model, "module") else model


def _scheduler_step(cfg: Any, scheduler: Any, monitor_value: float) -> None:
    if scheduler is None:
        return
    if str(cfg.scheduler.name).lower() == "plateau":
        scheduler.step(monitor_value)
    else:
        scheduler.step()


def _resolve_monitor_metric(cfg: Any, detail: Any) -> tuple[str, float]:
    metric = str(getattr(cfg.eval, "metric_type", "acc")).strip().lower()
    mapping = {
        "acc": ("acc", float(detail.result.acc)),
        "accuracy": ("acc", float(detail.result.acc)),
        "macro_f1": ("macro_f1", float(detail.f1_macro)),
        "f1_macro": ("macro_f1", float(detail.f1_macro)),
        "weighted_f1": ("weighted_f1", float(detail.f1_weighted)),
        "f1_weighted": ("weighted_f1", float(detail.f1_weighted)),
        "balanced_acc": ("balanced_acc", float(detail.balanced_acc)),
        "balanced_accuracy": ("balanced_acc", float(detail.balanced_acc)),
        "auc": ("auc", float(detail.auc)),
        "auc_roc": ("auc", float(detail.auc)),
        "c_index": ("c_index", float(getattr(detail, "c_index", float("nan")))),
    }
    if metric not in mapping:
        raise ValueError(f"Unsupported eval.metric_type: {metric}")
    name, value = mapping[metric]
    if math.isnan(value):
        return name, float("-inf")
    return name, value


def _regularization_kwargs(train_cfg: Any) -> Dict[str, float]:
    legacy_lambda_sparse = float(getattr(train_cfg, "lambda_sparse", 0.0))
    if legacy_lambda_sparse != 0.0:
        raise ValueError(
            "train.lambda_sparse is a retired compatibility field and has no paper-defined "
            "meaning. Use lambda_entropy, lambda_budget, and/or lambda_smooth explicitly."
        )
    return {
        "lambda_entropy": float(getattr(train_cfg, "lambda_entropy", 0.0)),
        "lambda_budget": float(getattr(train_cfg, "lambda_budget", 0.0)),
        "lambda_smooth": float(
            getattr(train_cfg, "lambda_smooth", getattr(train_cfg, "lambda_smoothness", 0.0))
        ),
        "budget_rho": float(getattr(train_cfg, "budget_rho", 0.1)),
    }


def _threshold_calibration_cfg(cfg: Any) -> Dict[str, Any]:
    eval_cfg = getattr(cfg, "eval", {}) or {}
    raw = getattr(eval_cfg, "threshold_calibration", {}) if not isinstance(eval_cfg, dict) else eval_cfg.get("threshold_calibration", {})
    return dict(raw or {})


def _threshold_calibration_enabled(cfg: Any) -> bool:
    raw = _threshold_calibration_cfg(cfg)
    return bool(raw.get("enabled", False)) and int(getattr(cfg.data, "num_classes", 0)) == 2


def _calibrate_threshold_from_detail(cfg: Any, detail: Any) -> Dict[str, Any] | None:
    if not _threshold_calibration_enabled(cfg):
        return None
    if not getattr(detail, "targets", None) or not getattr(detail, "probs", None):
        return None
    calib_cfg = _threshold_calibration_cfg(cfg)
    metric = str(calib_cfg.get("metric", "macro_f1"))
    positive_class = int(calib_cfg.get("positive_class", 1))
    result = find_best_binary_threshold(
        probs=detail.probs,
        targets=detail.targets,
        metric=metric,
        positive_class=positive_class,
    )
    result["source"] = "validation"
    return result


def _apply_threshold_to_detail(cfg: Any, detail: Any, calibration: Dict[str, Any] | None) -> Dict[str, Any] | None:
    if calibration is None:
        return None
    if not getattr(detail, "targets", None) or not getattr(detail, "probs", None):
        return None
    return compute_binary_threshold_metrics(
        probs=detail.probs,
        targets=detail.targets,
        threshold=float(calibration["threshold"]),
        positive_class=int(calibration.get("positive_class", 1)),
    )


def _prefixed_threshold_metrics(metrics: Dict[str, Any] | None, prefix: str = "calibrated") -> Dict[str, Any]:
    if not metrics:
        return {}
    keys = (
        "threshold",
        "positive_class",
        "metric",
        "source",
        "acc",
        "f1_macro",
        "f1_weighted",
        "precision_macro",
        "recall_macro",
        "balanced_acc",
        "confusion_matrix",
    )
    return {f"{prefix}_{key}": metrics.get(key) for key in keys if key in metrics}


def _print_auc_per_class(split_name: str, detail: Any) -> None:
    per_class = list(getattr(detail, "auc_per_class", []) or [])
    if not per_class:
        return
    values = ", ".join(
        f"class_{idx}={format_percent(val)}" for idx, val in enumerate(per_class)
    )
    print(f"[{split_name}] auc_per_class: {values}")


def _print_startup(
    cfg: Any,
    artifacts: Any,
    device: torch.device,
    is_distributed: bool,
    world_size: int,
    fold_index: int | None = None,
    total_folds: int | None = None,
) -> None:
    print("=" * 80)
    print("PaSS-MIL Training Start")
    if fold_index is not None and total_folds is not None:
        print(f"fold={fold_index + 1}/{total_folds}")
    print(
        f"dataset={cfg.data.dataset}, task_type={artifacts.task_type}, split_strategy={artifacts.split_strategy}"
    )
    print(f"distributed={is_distributed}, world_size={world_size}, device={device}")
    print(f"train={len(artifacts.train_paths)}, val={len(artifacts.val_paths)}, test={len(artifacts.test_paths)}")
    print(f"label_dist train={artifacts.train_label_dist}, val={artifacts.val_label_dist}, test={artifacts.test_label_dist}")
    print(f"in_channels={artifacts.in_channels}, d_model={cfg.model.d_model}, max_nodes={cfg.data.max_nodes}")
    print("=" * 80)


def _run_final_test(cfg: Any, artifacts: Any, device: torch.device, best_ckpt: Path) -> Dict[str, Any] | None:
    base_model = _unwrap_model(artifacts.ddp_model)

    if not artifacts.test_paths:
        return None

    threshold_calibration = None
    if best_ckpt.exists():
        ckpt = torch.load(best_ckpt, map_location=device)
        load_model_state_dict(base_model, ckpt, strict=True)
        raw_threshold = ckpt.get("threshold_calibration")
        if isinstance(raw_threshold, dict):
            threshold_calibration = dict(raw_threshold)

    test_detail = run_eval_epoch_single(
        model=base_model,
        paths=artifacts.test_paths,
        label_map=artifacts.label_map,
        label_source=str(cfg.data.label_source),
        criterion=artifacts.criterion,
        device=device,
        **_regularization_kwargs(cfg.train),
        max_nodes=int(cfg.data.max_nodes),
        num_classes=int(cfg.data.num_classes),
        s_i_sparsity_threshold=float(cfg.train.s_i_sparsity_threshold),
        desc="Test(best)",
        show_progress=True,
        task_type=artifacts.task_type,
        survival_time_map=artifacts.survival_time_map,
        survival_censorship_map=artifacts.survival_censorship_map,
        scan_mode=getattr(cfg.data, "scan_mode", None),
        anchor_mode=getattr(cfg.model.estimator, "anchor_mode", "cluster_medoid"),
        anchor_num=int(cfg.model.estimator.anchor_num),
    )

    if artifacts.task_type == "survival":
        print(
            f"[Test Final] loss={test_detail.result.loss:.4f}, "
            f"c_index={format_metric(test_detail.c_index)}"
        )
        return {
            "loss": test_detail.result.loss,
            "c_index": to_json_float(test_detail.c_index),
            "sample_count": int(test_detail.sample_count),
        }

    cm_tensor = torch.tensor(test_detail.confusion_matrix, dtype=torch.float64)
    precision_macro, recall_macro, balanced_acc = compute_precision_recall_balanced_from_confusion_matrix(cm_tensor)
    calibrated_test = _apply_threshold_to_detail(cfg, test_detail, threshold_calibration)

    print(
        f"[Test Final] loss={test_detail.result.loss:.4f}, "
        f"acc={test_detail.result.acc * 100:.2f}%, "
        f"auc_macro={test_detail.auc_macro:.4f}, auc_micro={test_detail.auc_micro:.4f}"
    )
    print_confusion_matrix("Test Final", test_detail.confusion_matrix)
    print_misclassified("Test Final", test_detail.misclassified, int(cfg.eval.miscls_print_limit))
    _print_auc_per_class("Test Final", test_detail)

    result = {
        "loss": test_detail.result.loss,
        "acc": test_detail.result.acc,
        "auc": to_json_float(test_detail.auc),
        "auc_macro": to_json_float(test_detail.auc_macro),
        "auc_micro": to_json_float(test_detail.auc_micro),
        "auc_per_class": to_json_float_list(test_detail.auc_per_class),
        "f1_macro": test_detail.f1_macro,
        "f1_weighted": test_detail.f1_weighted,
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "balanced_acc": float(balanced_acc),
        "confusion_matrix": test_detail.confusion_matrix,
    }
    result.update(_prefixed_threshold_metrics(calibrated_test))
    return result


def _mean_std(values: Sequence[float]) -> Dict[str, Any]:
    if not values:
        return {"mean": None, "std": None, "count": 0}
    tensor = torch.tensor(list(values), dtype=torch.float64)
    return {
        "mean": float(tensor.mean().item()),
        "std": float(tensor.std(unbiased=False).item()),
        "count": int(tensor.numel()),
    }


def _mean_std_non_null(values: Sequence[Any]) -> Dict[str, Any]:
    cleaned: List[float] = []
    for raw in values:
        try:
            val = float(raw)
        except Exception:
            continue
        if math.isnan(val) or math.isinf(val):
            continue
        cleaned.append(val)
    return _mean_std(cleaned)


def _pack_eval_metrics(detail: Any, threshold_metrics: Dict[str, Any] | None = None) -> Dict[str, Any]:
    result = {
        "loss": float(detail.result.loss),
        "acc": float(detail.result.acc),
        "c_index": to_json_float(getattr(detail, "c_index", float("nan"))),
        "auc": to_json_float(detail.auc),
        "auc_macro": to_json_float(detail.auc_macro),
        "auc_micro": to_json_float(detail.auc_micro),
        "auc_per_class": to_json_float_list(detail.auc_per_class),
        "f1_macro": float(detail.f1_macro),
        "f1_weighted": float(detail.f1_weighted),
        "precision_macro": float(detail.precision_macro),
        "recall_macro": float(detail.recall_macro),
        "balanced_acc": float(detail.balanced_acc),
        "confusion_matrix": detail.confusion_matrix,
        "sample_count": int(detail.sample_count),
    }
    result.update(_prefixed_threshold_metrics(threshold_metrics))
    return result


def _parse_selected_folds(selected: Any, n_splits: int) -> List[int]:
    if selected is None:
        return list(range(n_splits))

    if isinstance(selected, str):
        text = selected.strip()
        if not text:
            return list(range(n_splits))
        raw_items = [seg.strip() for seg in text.split(",") if seg.strip()]
        picked = [int(seg) for seg in raw_items]
    elif isinstance(selected, (list, tuple, set)):
        picked = [int(v) for v in selected]
    else:
        picked = [int(selected)]

    picked = sorted(set(picked))
    if not picked:
        return list(range(n_splits))

    for fold_idx in picked:
        if fold_idx < 0 or fold_idx >= n_splits:
            raise ValueError(f"Invalid fold index {fold_idx}; valid range is [0, {n_splits - 1}].")
    return picked


def _is_cv_enabled(cfg: Any) -> bool:
    cv_cfg = dict(getattr(cfg, "cv", {}) or {})
    return bool(cv_cfg.get("enabled", False)) and int(cv_cfg.get("n_splits", 1)) >= 2


def _run_training_single_split(
    config: Any,
    device: torch.device,
    rank: int,
    world_size: int,
    local_rank: int,
    is_distributed: bool,
    is_main: bool,
    fold_index: int | None,
    total_folds: int | None,
    fold_seed: int,
    split_override: tuple | None,
    out_dir_override: Path | None,
) -> Dict[str, Any]:
    set_seed(
        int(fold_seed),
        deterministic=bool(getattr(config.runtime, "deterministic", True)),
        warn_only=bool(getattr(config.runtime, "deterministic_warn_only", True)),
    )

    artifacts = bootstrap_training(
        config=config,
        device=device,
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        is_distributed=is_distributed,
        is_main=is_main,
        split_override=split_override,
        out_dir_override=out_dir_override,
    )
    base_model = _unwrap_model(artifacts.ddp_model)

    # base_model = torch.compile(base_model)

    ema = build_ema(config, base_model)
    ema_cfg = dict(getattr(config.train, "ema", {}) or {})
    use_ema_for_eval = bool(ema_cfg.get("use_for_eval", True)) if ema is not None else False
    use_ema_for_save = bool(ema_cfg.get("use_for_save", True)) if ema is not None else False

    history: List[Dict[str, Any]] = []
    periodic_tests: List[Dict[str, Any]] = []
    best_val_score = float("-inf")
    best_val_acc = -1.0
    best_test_acc = -1.0
    best_test_ckpt: Path | None = None
    epochs_no_improve = 0
    best_val_detail: Dict[str, Any] | None = None
    best_val_epoch: int | None = None

    if is_main and artifacts.test_paths:
        best_test_ckpt = artifacts.out_dir / "best_test.pt"

    if is_main:
        _print_startup(
            config,
            artifacts,
            device,
            is_distributed,
            world_size,
            fold_index=fold_index,
            total_folds=total_folds,
        )
        ConfigLoader.save_yaml(config, artifacts.out_dir / "final_config.yaml")

    test_interval = int(config.eval.test_interval)
    include_test_column = bool(artifacts.test_paths) and test_interval > 0

    epoch_prefix = ""
    if fold_index is not None and total_folds is not None:
        epoch_prefix = f"[Fold {fold_index + 1}/{total_folds}] "

    for epoch in range(1, int(config.train.epochs) + 1):
        artifacts.train_sampler.set_epoch(epoch)

        # if epoch > 1:
        #     exit(-1)

        t0 = time.perf_counter()
        train_detail = run_train_epoch_ddp(
            model=artifacts.ddp_model,
            loader=artifacts.train_loader,
            label_map=artifacts.label_map,
            label_source=str(config.data.label_source),
            optimizer=artifacts.optimizer,
            criterion=artifacts.criterion,
            device=device,
            **_regularization_kwargs(config.train),
            max_nodes=int(config.data.max_nodes),
            use_checkpoint=bool(config.train.use_checkpoint),
            grad_clip=float(config.train.grad_clip),
            s_i_sparsity_threshold=float(config.train.s_i_sparsity_threshold),
            rank=rank,
            epoch_desc=f"{epoch_prefix}Train {epoch}/{config.train.epochs}",
            task_type=artifacts.task_type,
            survival_time_map=artifacts.survival_time_map,
            survival_censorship_map=artifacts.survival_censorship_map,
            scan_mode=getattr(config.data, "scan_mode", None),
            ema=ema,
            accum_steps=int(getattr(config.train, "accum_steps", 1)),
            use_amp=bool(getattr(config.train, "use_amp", False)),
            anchor_mode=getattr(config.model.estimator, "anchor_mode", "cluster_medoid"),
            anchor_num=int(config.model.estimator.anchor_num),
        )
        train_time = time.perf_counter() - t0

        t1 = time.perf_counter()
        eval_context = ema.apply_to(base_model) if (ema is not None and use_ema_for_eval) else nullcontext()
        with eval_context:
            val_detail = run_eval_epoch_ddp(
                model=base_model,
                paths=artifacts.val_paths,
                label_map=artifacts.label_map,
                label_source=str(config.data.label_source),
                criterion=artifacts.criterion,
                device=device,
                **_regularization_kwargs(config.train),
                max_nodes=int(config.data.max_nodes),
                num_classes=int(config.data.num_classes),
                s_i_sparsity_threshold=float(config.train.s_i_sparsity_threshold),
                desc=f"{epoch_prefix}Val {epoch}/{config.train.epochs}",
                rank=rank,
                world_size=world_size,
                is_main=is_main,
                task_type=artifacts.task_type,
                survival_time_map=artifacts.survival_time_map,
                survival_censorship_map=artifacts.survival_censorship_map,
                scan_mode=getattr(config.data, "scan_mode", None),
                anchor_mode=getattr(config.model.estimator, "anchor_mode", "cluster_medoid"),
                anchor_num=int(config.model.estimator.anchor_num),
            )
        val_time = time.perf_counter() - t1

        val_threshold_metrics = _calibrate_threshold_from_detail(config, val_detail)
        monitor_name, monitor_value = _resolve_monitor_metric(config, val_detail)
        if val_detail.result.acc > best_val_acc:
            best_val_acc = val_detail.result.acc

        improved = monitor_value > (best_val_score + float(config.train.early_stop.min_delta))
        save_best_pending = False
        if improved:
            best_val_score = monitor_value
            epochs_no_improve = 0
            save_best_pending = bool(is_main)
        else:
            epochs_no_improve += 1

        if save_best_pending:
            if ema is not None and use_ema_for_eval:
                _save_best_checkpoint(
                    best_ckpt=artifacts.best_ckpt,
                    epoch=epoch,
                    model=base_model,
                    optimizer=artifacts.optimizer,
                    best_val_metric=best_val_score,
                    monitor_metric=monitor_name,
                    cfg=config,
                    ema=ema,
                    threshold_calibration=val_threshold_metrics,
                )
                save_best_pending = False
            else:
                if ema is not None and use_ema_for_save:
                    with ema.apply_to(base_model):
                        _save_best_checkpoint(
                            best_ckpt=artifacts.best_ckpt,
                            epoch=epoch,
                            model=base_model,
                            optimizer=artifacts.optimizer,
                            best_val_metric=best_val_score,
                            monitor_metric=monitor_name,
                            cfg=config,
                            ema=ema,
                            threshold_calibration=val_threshold_metrics,
                        )
                else:
                    _save_best_checkpoint(
                        best_ckpt=artifacts.best_ckpt,
                        epoch=epoch,
                        model=base_model,
                        optimizer=artifacts.optimizer,
                        best_val_metric=best_val_score,
                        monitor_metric=monitor_name,
                        cfg=config,
                        ema=ema,
                        threshold_calibration=val_threshold_metrics,
                    )
                save_best_pending = False
            best_val_detail = _pack_eval_metrics(val_detail, val_threshold_metrics)
            best_val_epoch = int(epoch)

        _scheduler_step(config, artifacts.scheduler, monitor_value)

        test_detail = None
        test_time = None
        test_threshold_metrics = None
        if artifacts.test_paths and test_interval > 0 and epoch % test_interval == 0:
            t2 = time.perf_counter()
            test_context = ema.apply_to(base_model) if (ema is not None and use_ema_for_eval) else nullcontext()
            with test_context:
                test_detail = run_eval_epoch_ddp(
                    model=base_model,
                    paths=artifacts.test_paths,
                    label_map=artifacts.label_map,
                    label_source=str(config.data.label_source),
                    criterion=artifacts.criterion,
                    device=device,
                    **_regularization_kwargs(config.train),
                    max_nodes=int(config.data.max_nodes),
                    num_classes=int(config.data.num_classes),
                    s_i_sparsity_threshold=float(config.train.s_i_sparsity_threshold),
                    desc=f"{epoch_prefix}Test {epoch}/{config.train.epochs}",
                    rank=rank,
                    world_size=world_size,
                    is_main=is_main,
                    task_type=artifacts.task_type,
                    survival_time_map=artifacts.survival_time_map,
                    survival_censorship_map=artifacts.survival_censorship_map,
                    scan_mode=getattr(config.data, "scan_mode", None),
                    anchor_mode=getattr(config.model.estimator, "anchor_mode", "cluster_medoid"),
                    anchor_num=int(config.model.estimator.anchor_num),
                )
            test_time = time.perf_counter() - t2
            test_threshold_metrics = _apply_threshold_to_detail(config, test_detail, val_threshold_metrics)
            if is_main:
                periodic_tests.append(
                    {
                        "epoch": epoch,
                        "loss": float(test_detail.result.loss),
                        "acc": float(test_detail.result.acc),
                        "c_index": to_json_float(getattr(test_detail, "c_index", float("nan"))),
                        "auc": to_json_float(test_detail.auc),
                        "auc_macro": to_json_float(test_detail.auc_macro),
                        "auc_micro": to_json_float(test_detail.auc_micro),
                        "auc_per_class": to_json_float_list(test_detail.auc_per_class),
                    }
                )
                if test_detail.result.acc > best_test_acc:
                    best_test_acc = float(test_detail.result.acc)
                    if best_test_ckpt is not None:
                        if ema is not None and use_ema_for_eval:
                            _save_best_checkpoint(
                                best_ckpt=best_test_ckpt,
                                epoch=epoch,
                                model=base_model,
                                optimizer=artifacts.optimizer,
                                best_val_metric=best_val_score,
                                monitor_metric=monitor_name,
                                cfg=config,
                                ema=ema,
                                threshold_calibration=val_threshold_metrics,
                            )
                        else:
                            if ema is not None and use_ema_for_save:
                                with ema.apply_to(base_model):
                                    _save_best_checkpoint(
                                        best_ckpt=best_test_ckpt,
                                        epoch=epoch,
                                        model=base_model,
                                        optimizer=artifacts.optimizer,
                                        best_val_metric=best_val_score,
                                        monitor_metric=monitor_name,
                                        cfg=config,
                                        ema=ema,
                                        threshold_calibration=val_threshold_metrics,
                                    )
                            else:
                                _save_best_checkpoint(
                                    best_ckpt=best_test_ckpt,
                                    epoch=epoch,
                                    model=base_model,
                                    optimizer=artifacts.optimizer,
                                    best_val_metric=best_val_score,
                                    monitor_metric=monitor_name,
                                    cfg=config,
                                    ema=ema,
                                    threshold_calibration=val_threshold_metrics,
                                )

        if is_main:
            row = {
                "epoch": epoch,
                "train_loss": train_detail.result.loss,
                "train_acc": train_detail.result.acc,
                "train_c_index": to_json_float(getattr(train_detail, "c_index", float("nan"))),
                "val_loss": val_detail.result.loss,
                "val_acc": val_detail.result.acc,
                "val_c_index": to_json_float(getattr(val_detail, "c_index", float("nan"))),
                "val_auc": to_json_float(val_detail.auc),
                "val_auc_macro": to_json_float(val_detail.auc_macro),
                "val_auc_micro": to_json_float(val_detail.auc_micro),
                "val_auc_per_class": to_json_float_list(val_detail.auc_per_class),
                "val_f1_macro": float(val_detail.f1_macro),
                "val_f1_weighted": float(val_detail.f1_weighted),
                "val_balanced_acc": float(val_detail.balanced_acc),
                "val_precision_macro": float(val_detail.precision_macro),
                "val_recall_macro": float(val_detail.recall_macro),
                "val_calibrated_threshold": None,
                "val_calibrated_acc": None,
                "val_calibrated_f1_macro": None,
                "val_calibrated_balanced_acc": None,
                "val_calibrated_precision_macro": None,
                "val_calibrated_recall_macro": None,
                "best_val_score": to_json_float(best_val_score),
                "best_val_acc": best_val_acc,
                "monitor_metric": monitor_name,
                "val_score": to_json_float(monitor_value),
                "lr": float(artifacts.optimizer.param_groups[0]["lr"]),
                "train_time_sec": train_time,
                "val_time_sec": val_time,
                "train_s_i_mean": train_detail.s_i_mean,
                "train_s_i_sparsity": train_detail.s_i_sparsity,
                "train_budget_loss": float(train_detail.result.budget_loss),
                "train_smoothness_loss": float(train_detail.result.smoothness_loss),
                "val_s_i_mean": val_detail.s_i_mean,
                "val_s_i_sparsity": val_detail.s_i_sparsity,
                "val_budget_loss": float(val_detail.result.budget_loss),
                "val_smoothness_loss": float(val_detail.result.smoothness_loss),
                "train_grad_norm": train_detail.grad_norm,
                "test_loss": None,
                "test_acc": None,
                "test_c_index": None,
                "test_auc": None,
                "test_auc_macro": None,
                "test_auc_micro": None,
                "test_auc_per_class": None,
                "test_f1_macro": None,
                "test_f1_weighted": None,
                "test_balanced_acc": None,
                "test_precision_macro": None,
                "test_recall_macro": None,
                "test_calibrated_threshold": None,
                "test_calibrated_acc": None,
                "test_calibrated_f1_macro": None,
                "test_calibrated_balanced_acc": None,
                "test_calibrated_precision_macro": None,
                "test_calibrated_recall_macro": None,
                "test_time_sec": None,
            }
            if val_threshold_metrics is not None:
                row.update(
                    {
                        "val_calibrated_threshold": float(val_threshold_metrics["threshold"]),
                        "val_calibrated_acc": float(val_threshold_metrics["acc"]),
                        "val_calibrated_f1_macro": float(val_threshold_metrics["f1_macro"]),
                        "val_calibrated_balanced_acc": float(val_threshold_metrics["balanced_acc"]),
                        "val_calibrated_precision_macro": float(val_threshold_metrics["precision_macro"]),
                        "val_calibrated_recall_macro": float(val_threshold_metrics["recall_macro"]),
                    }
                )
            if test_detail is not None:
                row.update(
                    {
                        "test_loss": float(test_detail.result.loss),
                        "test_acc": float(test_detail.result.acc),
                        "test_c_index": to_json_float(getattr(test_detail, "c_index", float("nan"))),
                        "test_auc": to_json_float(test_detail.auc),
                        "test_auc_macro": to_json_float(test_detail.auc_macro),
                        "test_auc_micro": to_json_float(test_detail.auc_micro),
                        "test_auc_per_class": to_json_float_list(test_detail.auc_per_class),
                        "test_f1_macro": float(test_detail.f1_macro),
                        "test_f1_weighted": float(test_detail.f1_weighted),
                        "test_balanced_acc": float(test_detail.balanced_acc),
                        "test_precision_macro": float(test_detail.precision_macro),
                        "test_recall_macro": float(test_detail.recall_macro),
                        "test_time_sec": test_time,
                    }
                )
                if test_threshold_metrics is not None:
                    row.update(
                        {
                            "test_calibrated_threshold": float(test_threshold_metrics["threshold"]),
                            "test_calibrated_acc": float(test_threshold_metrics["acc"]),
                            "test_calibrated_f1_macro": float(test_threshold_metrics["f1_macro"]),
                            "test_calibrated_balanced_acc": float(test_threshold_metrics["balanced_acc"]),
                            "test_calibrated_precision_macro": float(test_threshold_metrics["precision_macro"]),
                            "test_calibrated_recall_macro": float(test_threshold_metrics["recall_macro"]),
                        }
                    )
            prev_row = history[-1] if history else None
            history.append(row)
            print_epoch_metrics_table(
                epoch=epoch,
                train_detail=train_detail,
                val_detail=val_detail,
                best_val_score=best_val_score,
                monitor_name=monitor_name,
                monitor_value=monitor_value,
                lr=row["lr"],
                train_time_sec=train_time,
                val_time_sec=val_time,
                prev_row=prev_row,
                test_detail=test_detail,
                test_time_sec=test_time,
                include_test=include_test_column,
                task_type=artifacts.task_type,
                total_epochs=int(config.train.epochs),
            )
            if artifacts.task_type != "survival":
                print_confusion_matrix(f"Val Epoch {epoch:03d}", val_detail.confusion_matrix)
                print_misclassified(
                    f"Val Epoch {epoch:03d}", val_detail.misclassified, int(config.eval.miscls_print_limit)
                )
                _print_auc_per_class(f"Val Epoch {epoch:03d}", val_detail)
                if test_detail is not None:
                    print_confusion_matrix(f"Test Epoch {epoch:03d}", test_detail.confusion_matrix)
                    print_misclassified(
                        f"Test Epoch {epoch:03d}",
                        test_detail.misclassified,
                        int(config.eval.miscls_print_limit),
                    )
                    _print_auc_per_class(f"Test Epoch {epoch:03d}", test_detail)

            if bool(config.visualization.enabled) and int(config.visualization.interval) > 0 and epoch % int(config.visualization.interval) == 0:
                vis_paths = select_visualization_paths(
                    val_paths=artifacts.val_paths,
                    test_paths=artifacts.test_paths,
                    vis_sample_names=list(config.visualization.sample_names),
                    vis_samples_per_epoch=int(config.visualization.samples_per_epoch),
                    epoch=epoch,
                    seed=int(fold_seed),
                )
                run_visualization_pass(
                    model=base_model,
                    vis_paths=vis_paths,
                    label_map=artifacts.label_map,
                    label_source=str(config.data.label_source),
                    max_nodes=int(config.data.max_nodes),
                    device=device,
                    out_dir=artifacts.out_dir,
                    epoch=epoch,
                    task_type=artifacts.task_type,
                    scan_mode=getattr(config.data, "scan_mode", None),
                    anchor_mode=getattr(config.model.estimator, "anchor_mode", "cluster_medoid"),
                    anchor_num=int(config.model.estimator.anchor_num),
                )

            checkpoint_cfg = dict(getattr(config.train, "checkpoint", {}) or {})
            if bool(checkpoint_cfg.get("save_last", False)):
                _save_best_checkpoint(
                    best_ckpt=artifacts.out_dir / "last.pt",
                    epoch=epoch,
                    model=base_model,
                    optimizer=artifacts.optimizer,
                    best_val_metric=monitor_value,
                    monitor_metric=monitor_name,
                    cfg=config,
                    ema=ema,
                    threshold_calibration=val_threshold_metrics,
                    force=True,
                )

        if int(config.train.early_stop.patience) > 0 and epochs_no_improve >= int(config.train.early_stop.patience):
            if is_main:
                print(f"Early stopping at epoch {epoch}")
            break

    if not is_main:
        return {}

    final_test = _run_final_test(config, artifacts, device, artifacts.best_ckpt)

    # Ensure the final-test checkpoint is retained even when periodic tests miss the best epoch.
    final_test_acc = None
    if isinstance(final_test, dict):
        final_test_acc = final_test.get("acc", None)
        if (
            isinstance(final_test_acc, (int, float))
            and artifacts.best_ckpt.exists()
            and best_test_ckpt is not None
            and float(final_test_acc) > best_test_acc
        ):
            shutil.copy2(artifacts.best_ckpt, best_test_ckpt)
            best_test_acc = float(final_test_acc)

    # Persist a flat epoch history for direct tabular analysis.
    if artifacts.out_dir is not None:
        csv_columns = get_csv_columns(config)
        write_history_csv(artifacts.out_dir / "history.csv", history, columns=csv_columns)

    # Estimate model statistics for the experiment summary.
    model_stats = None
    if is_main:
        try:
            from utils.model_stats import compute_and_log_model_stats
            model_stats = compute_and_log_model_stats(base_model, config)
        except Exception:
            pass

    # Write one flat summary instead of a parallel metrics.json artifact.
    summary = build_summary_dict(
        config=config,
        best_val_score=best_val_score,
        best_val_acc=best_val_acc,
        best_val_detail=best_val_detail,
        best_val_epoch=int(best_val_epoch) if best_val_epoch is not None else None,
        monitor_metric=monitor_name,
        best_test_ckpt=str(best_test_ckpt) if best_test_ckpt is not None else None,
        final_test=final_test,
        train_count=len(artifacts.train_paths),
        val_count=len(artifacts.val_paths),
        test_count=len(artifacts.test_paths),
        split_strategy=str(artifacts.split_strategy),
        total_epochs=epoch,
        early_stopped=(int(config.train.early_stop.patience) > 0 and epochs_no_improve >= int(config.train.early_stop.patience)),
        model_stats=model_stats,
    )
    summary["fold_index"] = None if fold_index is None else int(fold_index)

    if artifacts.out_dir is not None:
        write_summary_json(artifacts.out_dir / "summary.json", summary)

    print_final_summary(
        best_val_score=best_val_score,
        best_val_acc=best_val_acc,
        best_val_epoch=int(best_val_epoch) if best_val_epoch is not None else None,
        monitor_name=monitor_name,
        final_test=final_test,
        task_type=artifacts.task_type,
    )
    if artifacts.out_dir is not None:
        print(f"  Output dir: {artifacts.out_dir}")
    return summary


def _run_kfold_cv(
    config: Any,
    device: torch.device,
    rank: int,
    world_size: int,
    local_rank: int,
    is_distributed: bool,
    is_main: bool,
) -> None:
    """Run K-fold CV with train/validation folds and report mean plus standard deviation."""
    cv_cfg = dict(getattr(config, "cv", {}) or {})
    n_splits = int(cv_cfg.get("n_splits", 5))
    strategy = str(cv_cfg.get("split_type", cv_cfg.get("strategy", "stratified"))).strip().lower()
    shuffle = bool(cv_cfg.get("shuffle", True))
    split_seed = int(cv_cfg.get("seed", int(config.runtime.seed)))
    selected_folds = _parse_selected_folds(cv_cfg.get("selected_folds", None), n_splits=n_splits)

    label_map, all_paths, _, censorship_map, _, _, task_type = resolve_dataset_artifacts(config)
    split_label_map = label_map
    survival_stratified = task_type == "survival" and strategy in {
        "stratified",
        "stratified_group",
    }
    if survival_stratified:
        if censorship_map is None:
            raise RuntimeError("Survival censorship map is required for stratified CV.")
        # These full-cohort bins are used only to balance fold allocation. The
        # loss labels are refitted from uncensored training samples in bootstrap.
        split_label_map = {
            slide_id: int(label) * 2 + int(float(censorship_map[slide_id]) >= 0.5)
            for slide_id, label in label_map.items()
        }
    predefined_split_dir = cv_cfg.get("predefined_split_dir")
    if predefined_split_dir:
        split_dir = Path(str(predefined_split_dir))
        if not split_dir.is_absolute():
            split_dir = Path(__file__).resolve().parents[1] / split_dir
        fold_entries = load_predefined_kfold_splits(
            paths=all_paths,
            split_dir=split_dir,
            n_splits=n_splits,
        )
        cv_split_strategy = "predefined"
    else:
        fold_entries, cv_split_strategy = split_kfold_dataset_paths(
            all_paths=all_paths,
            label_map=split_label_map,
            n_splits=n_splits,
            seed=split_seed,
            strategy=strategy,
            shuffle=shuffle,
        )
    if survival_stratified:
        cv_split_strategy = f"kfold_{strategy}_survival_bin_censorship"
        for entry in fold_entries:
            entry["split_strategy"] = cv_split_strategy
            train_events = sum(
                float(censorship_map[path.stem]) == 0.0
                for path in entry["train_paths"]
            )
            val_events = sum(
                float(censorship_map[path.stem]) == 0.0
                for path in entry["val_paths"]
            )
            if train_events == 0 or val_events == 0:
                raise RuntimeError(
                    f"Survival fold {entry['fold_index']} has insufficient events: "
                    f"train_events={train_events}, val_events={val_events}."
                )

    selected_set = set(selected_folds)
    fold_entries = [entry for entry in fold_entries if int(entry["fold_index"]) in selected_set]
    fold_entries = sorted(fold_entries, key=lambda item: int(item["fold_index"]))
    if not fold_entries:
        raise RuntimeError("No runnable fold remains after selected_folds filtering.")

    run_root: Path | None = None
    if is_main:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        tag = str(config.project.output_tag)
        out_root = Path(config.data.paths.output_root)
        run_root = out_root / f"{stamp}_{config.data.dataset}_{tag}_cv{n_splits}"
        run_root.mkdir(parents=True, exist_ok=True)

        ConfigLoader.save_yaml(config, run_root / "final_config.yaml")

    fold_summaries: List[Dict[str, Any]] = []
    for entry in fold_entries:
        fold_idx = int(entry["fold_index"])
        if is_main:
            print(f"\n[CV] Fold {fold_idx + 1}/{n_splits} ({len(fold_summaries) + 1}/{len(fold_entries)})")

        split_override = (
            list(entry["train_paths"]),
            list(entry["val_paths"]),
            [],  # CV mode has no per-fold test set.
            str(entry["split_strategy"]),
        )
        fold_out_dir = run_root / f"fold_{fold_idx:02d}" if (is_main and run_root is not None) else None

        fold_summary = _run_training_single_split(
            config=config,
            device=device,
            rank=rank,
            world_size=world_size,
            local_rank=local_rank,
            is_distributed=is_distributed,
            is_main=is_main,
            fold_index=fold_idx,
            total_folds=n_splits,
            fold_seed=int(config.runtime.seed),
            split_override=split_override,
            out_dir_override=fold_out_dir,
        )
        if is_main:
            fold_summaries.append(fold_summary)

    if is_main and run_root is not None:
        cv_summary = build_cv_summary(
            fold_summaries=fold_summaries,
            n_splits=n_splits,
            strategy=strategy,
            has_test=False,  # K-fold CV has no held-out test split here.
        )
        cv_summary["split_seed"] = split_seed
        cv_summary["selected_folds"] = selected_folds
        cv_summary["split_strategy"] = cv_split_strategy
        write_summary_json(run_root / "cv_summary.json", cv_summary)
        print(f"\n{'='*80}")
        print(f"  K-Fold CV Finished. Summary: {run_root / 'cv_summary.json'}")
        print(f"{'='*80}")


def run_training(config: Any) -> None:
    """Route to K-fold CV or a standard train/validation/test run.

    Hyperparameter scripts delegate to this entry point, so configuration
    merging and checkpoint behavior stay identical to regular training.
    """
    enable_ddp = bool(getattr(config.runtime, "enable_ddp", False))
    is_distributed, rank, world_size, local_rank = setup_distributed(
        str(config.distributed.backend),
        timeout_minutes=int(config.distributed.timeout_minutes),
        enable_distributed=enable_ddp,
    )

    try:
        device = resolve_device(config.runtime, local_rank=local_rank, is_distributed=is_distributed)
        is_main = rank == 0

        if _is_cv_enabled(config):
            _run_kfold_cv(
                config=config,
                device=device,
                rank=rank,
                world_size=world_size,
                local_rank=local_rank,
                is_distributed=is_distributed,
                is_main=is_main,
            )
            return

        # Standard single split, also used by the tuning pipeline.
        _run_training_single_split(
            config=config,
            device=device,
            rank=rank,
            world_size=world_size,
            local_rank=local_rank,
            is_distributed=is_distributed,
            is_main=is_main,
            fold_index=None,
            total_folds=None,
            fold_seed=int(config.runtime.seed),
            split_override=None,
            out_dir_override=None,
        )

    finally:
        cleanup_distributed()


def run_training_main(argv: List[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)

    enable_ddp = False
    gpu_id: int | None = None
    filtered_args: List[str] = []

    i = 0
    while i < len(args):
        token = args[i]
        if token == "--enable-ddp":
            enable_ddp = True
            i += 1
            continue
        if token == "--single-gpu":
            enable_ddp = False
            i += 1
            continue
        if token == "--gpu-id":
            if i + 1 >= len(args):
                raise ValueError("--gpu-id requires an integer value")
            gpu_id = int(args[i + 1])
            i += 2
            continue
        if token.startswith("--gpu-id="):
            gpu_id = int(token.split("=", 1)[1])
            i += 1
            continue

        filtered_args.append(token)
        i += 1

    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    if not enable_ddp:
        for env_key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
            os.environ.pop(env_key, None)

    root = Path(__file__).resolve().parents[1]
    base_config = root / "configs" / "base.yaml"
    config_path, overrides = ConfigLoader.parse_cli_args(filtered_args, default_config=base_config)

    # Merge a task YAML over the shared base configuration.
    if Path(config_path).resolve() != base_config.resolve() and base_config.exists():
        with open(base_config, "r", encoding="utf-8") as f:
            import yaml as _yaml
            base_dict = _yaml.safe_load(f) or {}
        config = ConfigLoader.load(config_path, overrides=overrides, default_dict=base_dict)
    else:
        config = ConfigLoader.load(config_path, overrides=overrides)

    config.runtime.enable_ddp = bool(enable_ddp)
    config.runtime.single_gpu = (not enable_ddp)
    if gpu_id is not None:
        config.runtime.gpu_id = int(gpu_id)

    if not enable_ddp:
        max_workers = max(1, min((os.cpu_count() or 4) - 1, 8))
        current_workers = int(config.data.loader.num_workers)
        tuned_workers = max(0, min(current_workers, max_workers))
        if tuned_workers != current_workers:
            print(
                f"[Runtime] adjusted data.loader.num_workers for single-process mode: "
                f"{current_workers} -> {tuned_workers}"
            )
            config.data.loader.num_workers = tuned_workers

    print(
        f"[Runtime] mode={'ddp' if enable_ddp else 'single-gpu'} "
        f"cuda_visible_devices={os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')}"
    )
    run_training(config)
