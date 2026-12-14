#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Evaluation logic shared by local and distributed execution."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
from torch import nn
from utils.progress import safe_progress, is_tty

from core.batch_ops import move_data_to_device
from utils.metrics import (
    compute_auc_ovr_components,
    compute_c_index,
    compute_confusion_matrix,
    compute_f1_from_confusion_matrix,
    compute_precision_recall_balanced_from_confusion_matrix,
    safe_ratio,
)
from utils.modulation import (
    collect_modulation_stats_from_outputs,
    finalize_modulation_stats,
    make_modulation_accumulator,
)
from utils.types import EpochResult, EvalDetail
from models.losses import compute_structural_regularization


def run_eval_epoch_single(
    model: nn.Module,
    paths: Sequence[Path],
    label_map: Dict[str, int],
    label_source: str,
    criterion: nn.Module,
    device: torch.device,
    lambda_entropy: float,
    lambda_budget: float,
    lambda_smooth: float,
    budget_rho: float,
    max_nodes: int,
    num_classes: int,
    s_i_sparsity_threshold: float,
    desc: str,
    show_progress: bool,
    task_type: str = "classification",
    survival_time_map: Dict[str, float] | None = None,
    survival_censorship_map: Dict[str, float] | None = None,
    scan_mode: str | None = None,
    anchor_mode: str | None = None,
    anchor_num: int | None = None,
) -> EvalDetail:
    model.train(False)

    total_loss = 0.0
    total_cls = 0.0
    total_sparse = 0.0
    total_entropy = 0.0
    total_budget = 0.0
    total_smoothness = 0.0
    total_correct = 0
    total_count = 0
    all_targets: List[int] = []
    all_preds: List[int] = []
    all_probs: List[torch.Tensor] = []
    misclassified: List[Dict[str, Any]] = []
    inference_times: List[Dict[str, Any]] = []
    risk_scores: List[float] = []
    event_times: List[float] = []
    censorships: List[float] = []

    s_i_sum = 0.0
    s_i_sq_sum = 0.0
    s_i_count = 0.0
    s_i_sparse_count = 0.0

    modulation_acc = make_modulation_accumulator()
    inference_time_sum_ms = 0.0
    inference_time_count = 0.0

    task_norm = str(task_type).strip().lower()
    is_survival = task_norm == "survival"

    with torch.no_grad():
        pbar = safe_progress(paths, desc=desc, disable=(not show_progress))
        for path in pbar:
            x, edge_index, mamba_idx, target, _, event_time, censorship, anchor_idx, coords = move_data_to_device(
                path=path,
                label_map=label_map,
                label_source=label_source,
                max_nodes=max_nodes,
                device=device,
                task_type=task_norm,
                survival_time_map=survival_time_map,
                survival_censorship_map=survival_censorship_map,
                scan_mode=scan_mode,
                anchor_mode=anchor_mode,
                anchor_num=anchor_num,
            )

            infer_start = time.perf_counter()
            outputs = model(
                x=x,
                edge_index=edge_index,
                mamba_idx=mamba_idx,
                coords=coords,
                anchor_idx=anchor_idx,
                use_checkpoint=False,
                empty_cuda_cache=False,
                slide_id=path.stem,
            )
            infer_ms = (time.perf_counter() - infer_start) * 1000.0

            collect_modulation_stats_from_outputs(outputs, modulation_acc)

            logits = outputs["logits"]
            if is_survival:
                if censorship is None or event_time is None:
                    raise ValueError("Missing survival info for evaluation.")
                if criterion.__class__.__name__ == "CoxSurvLoss":
                    risks = logits.view(-1)
                    cls_loss = criterion(risks, censorship)
                    risk_value = float(risks.view(-1).item())
                else:
                    hazards = torch.sigmoid(logits)
                    survival = torch.cumprod(1 - hazards, dim=1)
                    cls_loss = criterion(hazards, survival, target, censorship)
                    risk_value = float((-torch.sum(survival, dim=1)).item())

                risk_scores.append(risk_value)
                event_times.append(float(event_time.item()))
                censorships.append(float(censorship.item()))
            else:
                probs = torch.softmax(logits, dim=1).squeeze(0).detach().cpu()
                cls_loss = criterion(logits.float(), target)
            sparse_loss, entropy_loss, budget_loss, smoothness_loss = compute_structural_regularization(
                outputs["s_i"],
                edge_index=edge_index,
                lambda_entropy=lambda_entropy,
                lambda_budget=lambda_budget,
                lambda_smooth=lambda_smooth,
                budget_rho=budget_rho,
            )
            loss = cls_loss + sparse_loss

            s_i = outputs["s_i"].detach().to(torch.float32)
            s_i_sum += float(s_i.sum().item())
            s_i_sq_sum += float((s_i * s_i).sum().item())
            s_i_count += float(s_i.numel())
            s_i_sparse_count += float((s_i < s_i_sparsity_threshold).sum().item())

            if not is_survival:
                pred = int(logits.argmax(dim=1).item())
                true_label = int(target.item())
                total_correct += int(pred == true_label)
                all_targets.append(true_label)
                all_preds.append(pred)
                all_probs.append(probs)

                if pred != true_label:
                    misclassified.append(
                        {
                            "slide_id": path.stem,
                            "true": true_label,
                            "pred": pred,
                            "probs": [float(v) for v in probs.tolist()],
                        }
                    )

            total_count += 1

            total_loss += float(loss.item())
            total_cls += float(cls_loss.item())
            total_sparse += float(sparse_loss.item())
            total_entropy += float(entropy_loss.item())
            total_budget += float(budget_loss.item())
            total_smoothness += float(smoothness_loss.item())
            inference_time_sum_ms += infer_ms
            inference_time_count += 1.0
            inference_times.append({"slide_id": path.stem, "inference_time_ms": infer_ms})

            if show_progress and is_tty() and total_count > 0:
                try:
                    pbar.set_postfix(
                        loss=f"{total_loss / total_count:.4f}",
                        acc=f"{(total_correct / total_count) * 100:.2f}%" if not is_survival else "nan",
                    )
                except AttributeError:
                    pass

    acc_value = (total_correct / max(total_count, 1)) if not is_survival else float("nan")
    epoch_result = EpochResult(
        loss=total_loss / max(total_count, 1),
        cls_loss=total_cls / max(total_count, 1),
        sparse_loss=total_sparse / max(total_count, 1),
        acc=acc_value,
        entropy_loss=total_entropy / max(total_count, 1),
        budget_loss=total_budget / max(total_count, 1),
        smoothness_loss=total_smoothness / max(total_count, 1),
    )

    auc_macro = float("nan")
    auc_micro = float("nan")
    auc_per_class = [float("nan") for _ in range(max(num_classes, 0))]
    if not is_survival and all_targets:
        cm_tensor = compute_confusion_matrix(all_targets, all_preds, num_classes=num_classes)
        f1_macro, f1_weighted = compute_f1_from_confusion_matrix(cm_tensor)
        precision_macro, recall_macro, balanced_acc = compute_precision_recall_balanced_from_confusion_matrix(cm_tensor)
        probs_tensor = torch.stack(all_probs, dim=0).to(torch.float64)
        targets_tensor = torch.tensor(all_targets, dtype=torch.long)
        auc_macro, auc_micro, auc_per_class = compute_auc_ovr_components(
            probs=probs_tensor,
            targets=targets_tensor,
            num_classes=num_classes,
        )
        confusion_matrix = cm_tensor.tolist()
    else:
        f1_macro = 0.0
        f1_weighted = 0.0
        precision_macro = 0.0
        recall_macro = 0.0
        balanced_acc = 0.0
        confusion_matrix = [] if is_survival else [[0 for _ in range(num_classes)] for _ in range(num_classes)]

    s_i_mean = safe_ratio(s_i_sum, s_i_count, default=0.0)
    s_i_var = max(safe_ratio(s_i_sq_sum, s_i_count, default=0.0) - (s_i_mean * s_i_mean), 0.0)
    s_i_std = math.sqrt(s_i_var)
    s_i_sparsity = safe_ratio(s_i_sparse_count, s_i_count, default=0.0)

    modulation = finalize_modulation_stats(
        mod_sum=float(modulation_acc["sum"]),
        mod_count=float(modulation_acc["count"]),
        mod_min=float(modulation_acc["min"]),
        mod_max=float(modulation_acc["max"]),
        clamp_min_count=float(modulation_acc["clamp_min_count"]),
        clamp_max_count=float(modulation_acc["clamp_max_count"]),
    )

    c_index = compute_c_index(risk_scores, event_times, censorships) if is_survival else float("nan")

    return EvalDetail(
        result=epoch_result,
        auc=auc_macro,
        auc_macro=auc_macro,
        auc_micro=auc_micro,
        auc_per_class=auc_per_class,
        f1_macro=f1_macro,
        f1_weighted=f1_weighted,
        precision_macro=float(precision_macro),
        recall_macro=float(recall_macro),
        balanced_acc=float(balanced_acc),
        confusion_matrix=confusion_matrix,
        misclassified=misclassified,
        sample_count=total_count,
        loss_sum=total_loss,
        cls_sum=total_cls,
        sparse_sum=total_sparse,
        entropy_sum=total_entropy,
        budget_sum=total_budget,
        smoothness_sum=total_smoothness,
        targets=all_targets,
        probs=[p.tolist() for p in all_probs],
        c_index=c_index,
        survival_risk_scores=risk_scores,
        survival_event_times=event_times,
        survival_censorships=censorships,
        s_i_mean=s_i_mean,
        s_i_std=s_i_std,
        s_i_sparsity=s_i_sparsity,
        s_i_sum=s_i_sum,
        s_i_sq_sum=s_i_sq_sum,
        s_i_count=s_i_count,
        s_i_sparse_count=s_i_sparse_count,
        modulation_mean=float(modulation["mean"]),
        modulation_min=float(modulation["min"]),
        modulation_max=float(modulation["max"]),
        modulation_clamp_min_ratio=float(modulation["clamp_min_ratio"]),
        modulation_clamp_max_ratio=float(modulation["clamp_max_ratio"]),
        modulation_sum=float(modulation_acc["sum"]),
        modulation_count=float(modulation_acc["count"]),
        modulation_min_raw=float(modulation_acc["min"]),
        modulation_max_raw=float(modulation_acc["max"]),
        modulation_clamp_min_count=float(modulation_acc["clamp_min_count"]),
        modulation_clamp_max_count=float(modulation_acc["clamp_max_count"]),
        inference_times=inference_times,
        inference_time_ms_mean=safe_ratio(inference_time_sum_ms, inference_time_count, default=float("nan")),
        inference_time_sum_ms=inference_time_sum_ms,
        inference_time_count=inference_time_count,
    )
