#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Distributed evaluation reduction helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
import torch.distributed as dist
from torch import nn

from core.distributed import is_dist_initialized, shard_paths_for_rank
from core.epoch_eval import run_eval_epoch_single
from utils.metrics import (
    compute_auc_ovr_components,
    compute_c_index,
    compute_f1_from_confusion_matrix,
    compute_precision_recall_balanced_from_confusion_matrix,
)
from utils.types import EpochResult, EvalDetail


def run_eval_epoch_ddp(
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
    rank: int,
    world_size: int,
    is_main: bool,
    task_type: str = "classification",
    survival_time_map: Dict[str, float] | None = None,
    survival_censorship_map: Dict[str, float] | None = None,
    scan_mode: str | None = None,
    anchor_mode: str | None = None,
    anchor_num: int | None = None,
) -> EvalDetail:
    local_paths = shard_paths_for_rank(paths, rank=rank, world_size=world_size)
    local_desc = f"{desc} [R{rank}]" if world_size > 1 else desc
    local_detail = run_eval_epoch_single(
        model=model,
        paths=local_paths,
        label_map=label_map,
        label_source=label_source,
        criterion=criterion,
        device=device,
        lambda_entropy=lambda_entropy,
        lambda_budget=lambda_budget,
        lambda_smooth=lambda_smooth,
        budget_rho=budget_rho,
        max_nodes=max_nodes,
        num_classes=num_classes,
        s_i_sparsity_threshold=s_i_sparsity_threshold,
        desc=local_desc,
        show_progress=is_main,
        task_type=task_type,
        survival_time_map=survival_time_map,
        survival_censorship_map=survival_censorship_map,
        scan_mode=scan_mode,
        anchor_mode=anchor_mode,
        anchor_num=anchor_num,
    )

    task_norm = str(task_type).strip().lower()
    is_survival = task_norm == "survival"

    if not is_survival:
        local_cm = torch.tensor(local_detail.confusion_matrix, dtype=torch.int64, device=device)
        if is_dist_initialized():
            dist.all_reduce(local_cm, op=dist.ReduceOp.SUM)
        cm_cpu = local_cm.detach().cpu()
        f1_macro, f1_weighted = compute_f1_from_confusion_matrix(cm_cpu)
        precision_macro, recall_macro, balanced_acc = compute_precision_recall_balanced_from_confusion_matrix(cm_cpu)

        payload = {
            "targets": local_detail.targets,
            "probs": local_detail.probs,
            "misclassified": local_detail.misclassified,
            "inference_times": local_detail.inference_times,
        }
        gathered: List[Dict[str, Any]] = [payload]
        if is_dist_initialized():
            gathered = [{} for _ in range(world_size)]
            dist.all_gather_object(gathered, payload)

        merged_targets: List[int] = []
        merged_probs: List[List[float]] = []
        merged_misclassified: List[Dict[str, Any]] = []
        merged_inference_times: List[Dict[str, Any]] = []
        for item in gathered:
            merged_targets.extend([int(v) for v in item.get("targets", [])])
            merged_probs.extend(item.get("probs", []))
            merged_misclassified.extend(item.get("misclassified", []))
            merged_inference_times.extend(item.get("inference_times", []))

        auc_macro = float("nan")
        auc_micro = float("nan")
        auc_per_class = [float("nan") for _ in range(max(num_classes, 0))]
        if merged_targets and merged_probs and is_main:
            auc_macro, auc_micro, auc_per_class = compute_auc_ovr_components(
                probs=torch.tensor(merged_probs, dtype=torch.float64),
                targets=torch.tensor(merged_targets, dtype=torch.long),
                num_classes=num_classes,
            )

        sample_count = max(len(merged_targets), 1)
        c_index = float("nan")
        survival_risks: List[float] = []
        survival_times: List[float] = []
        survival_cens: List[float] = []
    else:
        payload = {
            "risk_scores": local_detail.survival_risk_scores,
            "event_times": local_detail.survival_event_times,
            "censorships": local_detail.survival_censorships,
            "inference_times": local_detail.inference_times,
        }
        gathered = [payload]
        if is_dist_initialized():
            gathered = [{} for _ in range(world_size)]
            dist.all_gather_object(gathered, payload)

        survival_risks = []
        survival_times = []
        survival_cens = []
        merged_inference_times: List[Dict[str, Any]] = []
        for item in gathered:
            survival_risks.extend([float(v) for v in item.get("risk_scores", [])])
            survival_times.extend([float(v) for v in item.get("event_times", [])])
            survival_cens.extend([float(v) for v in item.get("censorships", [])])
            merged_inference_times.extend(item.get("inference_times", []))

        sample_count = max(len(survival_times), 1)
        c_index = compute_c_index(survival_risks, survival_times, survival_cens) if is_main else float("nan")

        auc_macro = float("nan")
        auc_micro = float("nan")
        auc_per_class = [float("nan") for _ in range(max(num_classes, 0))]
        f1_macro = 0.0
        f1_weighted = 0.0
        precision_macro = 0.0
        recall_macro = 0.0
        balanced_acc = 0.0
        cm_cpu = torch.zeros((0, 0), dtype=torch.int64)
        merged_targets = []
        merged_probs = []
        merged_misclassified = []
    loss_sum = local_detail.loss_sum
    cls_sum = local_detail.cls_sum
    sparse_sum = local_detail.sparse_sum
    entropy_sum = local_detail.entropy_sum
    budget_sum = local_detail.budget_sum
    smoothness_sum = local_detail.smoothness_sum

    if is_dist_initialized():
        totals = torch.tensor(
            [loss_sum, cls_sum, sparse_sum, entropy_sum, budget_sum, smoothness_sum],
            dtype=torch.float64,
            device=device,
        )
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        loss_sum, cls_sum, sparse_sum, entropy_sum, budget_sum, smoothness_sum = (
            float(totals[0].item()), float(totals[1].item()), float(totals[2].item()),
            float(totals[3].item()), float(totals[4].item()), float(totals[5].item()),
        )

    acc_value = (
        float(sum(cm_cpu[i, i].item() for i in range(num_classes))) / sample_count
        if not is_survival
        else float("nan")
    )

    return EvalDetail(
        result=EpochResult(
            loss=loss_sum / sample_count,
            cls_loss=cls_sum / sample_count,
            sparse_loss=sparse_sum / sample_count,
            acc=acc_value,
            entropy_loss=entropy_sum / sample_count,
            budget_loss=budget_sum / sample_count,
            smoothness_loss=smoothness_sum / sample_count,
        ),
        auc=auc_macro,
        auc_macro=auc_macro,
        auc_micro=auc_micro,
        auc_per_class=auc_per_class,
        f1_macro=f1_macro,
        f1_weighted=f1_weighted,
        precision_macro=float(precision_macro),
        recall_macro=float(recall_macro),
        balanced_acc=float(balanced_acc),
        confusion_matrix=cm_cpu.tolist() if not is_survival else [],
        misclassified=merged_misclassified if (is_main and not is_survival) else [],
        sample_count=sample_count,
        loss_sum=loss_sum,
        cls_sum=cls_sum,
        sparse_sum=sparse_sum,
        entropy_sum=entropy_sum,
        budget_sum=budget_sum,
        smoothness_sum=smoothness_sum,
        targets=merged_targets if (is_main and not is_survival) else [],
        probs=merged_probs if (is_main and not is_survival) else [],
        c_index=c_index,
        survival_risk_scores=survival_risks if is_main else [],
        survival_event_times=survival_times if is_main else [],
        survival_censorships=survival_cens if is_main else [],
        s_i_mean=local_detail.s_i_mean,
        s_i_std=local_detail.s_i_std,
        s_i_sparsity=local_detail.s_i_sparsity,
        s_i_sum=local_detail.s_i_sum,
        s_i_sq_sum=local_detail.s_i_sq_sum,
        s_i_count=local_detail.s_i_count,
        s_i_sparse_count=local_detail.s_i_sparse_count,
        modulation_mean=local_detail.modulation_mean,
        modulation_min=local_detail.modulation_min,
        modulation_max=local_detail.modulation_max,
        modulation_clamp_min_ratio=local_detail.modulation_clamp_min_ratio,
        modulation_clamp_max_ratio=local_detail.modulation_clamp_max_ratio,
        modulation_sum=local_detail.modulation_sum,
        modulation_count=local_detail.modulation_count,
        modulation_min_raw=local_detail.modulation_min_raw,
        modulation_max_raw=local_detail.modulation_max_raw,
        modulation_clamp_min_count=local_detail.modulation_clamp_min_count,
        modulation_clamp_max_count=local_detail.modulation_clamp_max_count,
        inference_times=merged_inference_times if is_main else [],
        inference_time_ms_mean=local_detail.inference_time_ms_mean,
        inference_time_sum_ms=local_detail.inference_time_sum_ms,
        inference_time_count=local_detail.inference_time_count,
    )
