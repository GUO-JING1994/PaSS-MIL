#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Data structures emitted by training and evaluation loops."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class EpochResult:
    loss: float
    cls_loss: float
    sparse_loss: float
    acc: float
    entropy_loss: float = 0.0
    budget_loss: float = 0.0
    smoothness_loss: float = 0.0


@dataclass
class EvalDetail:
    result: EpochResult
    auc: float
    auc_macro: float
    auc_micro: float
    auc_per_class: List[float]
    f1_macro: float
    f1_weighted: float
    precision_macro: float
    recall_macro: float
    balanced_acc: float
    confusion_matrix: List[List[int]]
    misclassified: List[Dict[str, Any]]
    sample_count: int
    loss_sum: float
    cls_sum: float
    sparse_sum: float
    targets: List[int]
    probs: List[List[float]]
    s_i_mean: float
    s_i_std: float
    s_i_sparsity: float
    s_i_sum: float
    s_i_sq_sum: float
    s_i_count: float
    s_i_sparse_count: float
    modulation_mean: float
    modulation_min: float
    modulation_max: float
    modulation_clamp_min_ratio: float
    modulation_clamp_max_ratio: float
    modulation_sum: float
    modulation_count: float
    modulation_min_raw: float
    modulation_max_raw: float
    modulation_clamp_min_count: float
    modulation_clamp_max_count: float
    inference_times: List[Dict[str, Any]]
    inference_time_ms_mean: float
    inference_time_sum_ms: float
    inference_time_count: float
    c_index: float = float("nan")
    entropy_sum: float = 0.0
    budget_sum: float = 0.0
    smoothness_sum: float = 0.0
    survival_risk_scores: List[float] = field(default_factory=list)
    survival_event_times: List[float] = field(default_factory=list)
    survival_censorships: List[float] = field(default_factory=list)


@dataclass
class TrainDetail:
    result: EpochResult
    grad_norm: float
    s_i_mean: float
    s_i_std: float
    s_i_sparsity: float
    alpha_fwd: float
    alpha_bwd: float
    modulation_mean: float
    modulation_min: float
    modulation_max: float
    modulation_clamp_min_ratio: float
    modulation_clamp_max_ratio: float
    memory_peak_bytes: float
    c_index: float = float("nan")
