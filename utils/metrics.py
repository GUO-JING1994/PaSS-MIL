#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Metrics and metric-formatting helpers."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import torch


def to_json_float(value: float) -> float | None:
    if math.isnan(value) or math.isinf(value):
        return None
    return float(value)


def to_json_float_list(values: Sequence[float]) -> List[float | None]:
    return [to_json_float(float(v)) for v in values]


def safe_ratio(numerator: float, denominator: float, default: float = float("nan")) -> float:
    if denominator <= 0:
        return default
    return float(numerator) / float(denominator)


def format_metric(value: float) -> str:
    if math.isnan(value) or math.isinf(value):
        return "nan"
    return f"{value:.4f}"


def format_percent(value: float) -> str:
    if math.isnan(value) or math.isinf(value):
        return "nan"
    return f"{value * 100.0:.2f}%"


def format_bytes_as_gb(num_bytes: float) -> str:
    if math.isnan(num_bytes) or math.isinf(num_bytes):
        return "nan"
    return f"{num_bytes / (1024.0 ** 3):.2f} GB"


def compute_confusion_matrix(targets: Sequence[int], preds: Sequence[int], num_classes: int) -> torch.Tensor:
    cm = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    for t, p in zip(targets, preds):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    return cm


def compute_f1_from_confusion_matrix(cm: torch.Tensor) -> Tuple[float, float]:
    num_classes = int(cm.size(0))
    if num_classes == 0:
        return 0.0, 0.0

    supports = cm.sum(dim=1).to(torch.float64)
    total_support = float(supports.sum().item())

    per_class_f1: List[float] = []
    for c in range(num_classes):
        tp = float(cm[c, c].item())
        fp = float(cm[:, c].sum().item() - cm[c, c].item())
        fn = float(cm[c, :].sum().item() - cm[c, c].item())
        denom = (2.0 * tp) + fp + fn
        per_class_f1.append((2.0 * tp / denom) if denom > 0 else 0.0)

    f1_macro = float(sum(per_class_f1) / len(per_class_f1))
    if total_support > 0:
        f1_weighted = float(
            sum(per_class_f1[i] * float(supports[i].item()) for i in range(num_classes)) / total_support
        )
    else:
        f1_weighted = 0.0
    return f1_macro, f1_weighted


def compute_precision_recall_balanced_from_confusion_matrix(cm: torch.Tensor) -> Tuple[float, float, float]:
    """Compute macro precision, recall, and balanced accuracy from a confusion matrix."""

    num_classes = int(cm.size(0))
    if num_classes == 0:
        return 0.0, 0.0, 0.0

    precision_list: List[float] = []
    recall_list: List[float] = []

    for c in range(num_classes):
        tp = float(cm[c, c].item())
        fp = float(cm[:, c].sum().item() - cm[c, c].item())
        fn = float(cm[c, :].sum().item() - cm[c, c].item())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        precision_list.append(precision)
        recall_list.append(recall)

    precision_macro = float(sum(precision_list) / len(precision_list))
    recall_macro = float(sum(recall_list) / len(recall_list))
    balanced_acc = recall_macro
    return precision_macro, recall_macro, balanced_acc


def compute_binary_threshold_metrics(
    probs: Sequence[Sequence[float]] | torch.Tensor,
    targets: Sequence[int] | torch.Tensor,
    threshold: float,
    positive_class: int = 1,
) -> Dict[str, Any]:
    probs_tensor = torch.as_tensor(probs, dtype=torch.float64)
    targets_tensor = torch.as_tensor(targets, dtype=torch.long).view(-1)
    if probs_tensor.dim() != 2 or probs_tensor.size(1) != 2:
        raise ValueError("Binary threshold calibration requires probs with shape [N, 2].")
    if targets_tensor.numel() != probs_tensor.size(0):
        raise ValueError("targets length must match probs rows.")

    pos = int(positive_class)
    if pos not in (0, 1):
        raise ValueError("positive_class must be 0 or 1 for binary calibration.")
    neg = 1 - pos
    pos_scores = probs_tensor[:, pos]
    preds = torch.full_like(targets_tensor, fill_value=neg)
    preds[pos_scores >= float(threshold)] = pos

    cm = compute_confusion_matrix(targets_tensor.tolist(), preds.tolist(), num_classes=2)
    correct = float((preds == targets_tensor).sum().item())
    total = max(int(targets_tensor.numel()), 1)
    f1_macro, f1_weighted = compute_f1_from_confusion_matrix(cm)
    precision_macro, recall_macro, balanced_acc = compute_precision_recall_balanced_from_confusion_matrix(cm)
    return {
        "threshold": float(threshold),
        "positive_class": pos,
        "acc": correct / total,
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "balanced_acc": float(balanced_acc),
        "confusion_matrix": cm.tolist(),
    }


def find_best_binary_threshold(
    probs: Sequence[Sequence[float]] | torch.Tensor,
    targets: Sequence[int] | torch.Tensor,
    metric: str = "macro_f1",
    positive_class: int = 1,
) -> Dict[str, Any]:
    probs_tensor = torch.as_tensor(probs, dtype=torch.float64)
    targets_tensor = torch.as_tensor(targets, dtype=torch.long).view(-1)
    if probs_tensor.dim() != 2 or probs_tensor.size(1) != 2:
        raise ValueError("Binary threshold calibration requires probs with shape [N, 2].")
    if targets_tensor.numel() == 0:
        raise ValueError("Cannot calibrate threshold on an empty target list.")

    pos = int(positive_class)
    scores = probs_tensor[:, pos].detach().cpu()
    unique_scores = sorted({float(v) for v in scores.tolist()})
    candidates = {0.0, 0.5, 1.0}
    candidates.update(unique_scores)
    for left, right in zip(unique_scores, unique_scores[1:]):
        candidates.add((left + right) * 0.5)

    metric_key = str(metric).strip().lower()
    metric_alias = {
        "f1": "f1_macro",
        "macro_f1": "f1_macro",
        "f1_macro": "f1_macro",
        "balanced_acc": "balanced_acc",
        "balanced_accuracy": "balanced_acc",
        "bacc": "balanced_acc",
        "acc": "acc",
        "accuracy": "acc",
    }
    if metric_key not in metric_alias:
        raise ValueError(f"Unsupported threshold calibration metric: {metric}")
    selected_metric = metric_alias[metric_key]

    best: Dict[str, Any] | None = None
    best_key: Tuple[float, float, float, float] | None = None
    for threshold in sorted(candidates):
        item = compute_binary_threshold_metrics(
            probs=probs_tensor,
            targets=targets_tensor,
            threshold=float(threshold),
            positive_class=pos,
        )
        tie_key = (
            float(item[selected_metric]),
            float(item["balanced_acc"]),
            float(item["f1_macro"]),
            -abs(float(threshold) - 0.5),
        )
        if best_key is None or tie_key > best_key:
            best_key = tie_key
            best = item

    if best is None:
        raise RuntimeError("Failed to calibrate binary threshold.")
    best["metric"] = selected_metric
    return best


def compute_average_ranks(values: torch.Tensor) -> torch.Tensor:
    values = values.detach().to(torch.float64).cpu().view(-1)
    if values.numel() == 0:
        return values

    sorted_vals, order = torch.sort(values)
    ranks = torch.zeros(values.numel(), dtype=torch.float64)
    i = 0
    n = int(values.numel())

    while i < n:
        j = i + 1
        while j < n and sorted_vals[j].item() == sorted_vals[i].item():
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j

    return ranks


def compute_binary_auc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    scores = scores.detach().to(torch.float64).cpu().view(-1)
    labels = labels.detach().to(torch.int64).cpu().view(-1)

    pos_mask = labels == 1
    n_pos = int(pos_mask.sum().item())
    n_neg = int(labels.numel() - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    ranks = compute_average_ranks(scores)
    sum_ranks_pos = float(ranks[pos_mask].sum().item())
    auc = (sum_ranks_pos - (n_pos * (n_pos + 1) / 2.0)) / float(n_pos * n_neg)
    return float(max(0.0, min(1.0, auc)))


def compute_auc_ovr(
    probs: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    average: str = "macro",
) -> float:
    avg = str(average).strip().lower()
    if avg not in {"macro", "micro"}:
        raise ValueError(f"Unsupported AUC average: {average}")

    macro_auc, micro_auc, _ = compute_auc_ovr_components(
        probs=probs,
        targets=targets,
        num_classes=num_classes,
    )
    return micro_auc if avg == "micro" else macro_auc


def compute_auc_ovr_components(
    probs: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
) -> Tuple[float, float, List[float]]:
    if probs.numel() == 0 or targets.numel() == 0 or num_classes <= 0:
        return float("nan"), float("nan"), [float("nan") for _ in range(max(num_classes, 0))]

    targets = targets.to(torch.int64)
    per_class: List[float] = []
    for c in range(num_classes):
        labels_c = (targets == c).to(torch.int64)
        auc_c = compute_binary_auc(probs[:, c], labels_c)
        per_class.append(auc_c)

    cleaned = [v for v in per_class if not math.isnan(v) and not math.isinf(v)]
    macro_auc = float(sum(cleaned) / len(cleaned)) if cleaned else float("nan")

    labels = torch.nn.functional.one_hot(targets, num_classes=num_classes)
    micro_auc = compute_binary_auc(probs.view(-1), labels.to(torch.int64).view(-1))
    return macro_auc, micro_auc, per_class


def print_confusion_matrix(split_name: str, confusion_matrix: Sequence[Sequence[int]]) -> None:
    from utils.progress import is_tty
    if not is_tty():
        return  # Avoid verbose per-sample output in file logs.
    print(f"[{split_name}] confusion_matrix (rows=true, cols=pred):")
    for cls_idx, row in enumerate(confusion_matrix):
        print(f"  class_{cls_idx}: {list(row)}")


def print_misclassified(split_name: str, misclassified: Sequence[Dict[str, Any]], limit: int) -> None:
    total = len(misclassified)
    if total == 0:
        print(f"[{split_name}] misclassified: 0")
        return

    from utils.progress import is_tty

    # File-log mode reports aggregate counts instead of individual samples.
    if not is_tty():
        from collections import Counter
        true_counts = Counter(item.get("true", item.get("true_label", "?")) for item in misclassified)
        pred_counts = Counter(item.get("pred", item.get("pred_label", "?")) for item in misclassified)
        print(f"[{split_name}] misclassified: {total} (true_dist={dict(true_counts)}, pred_dist={dict(pred_counts)})")
        return

    print(f"[{split_name}] misclassified: {total}")
    shown = list(misclassified if limit <= 0 else misclassified[:limit])
    for item in shown:
        probs = item.get("probs", [])
        probs_str = ", ".join(f"{float(v):.4f}" for v in probs)
        print(
            f"  - {item['slide_id']}: true={item['true']} pred={item['pred']} "
            f"probs=[{probs_str}]"
        )

    if limit > 0 and total > limit:
        print(f"  ... ({total - limit} more)")


def compute_c_index(
    risk_scores: Sequence[float],
    event_times: Sequence[float],
    censorships: Sequence[float],
) -> float:
    """Compute concordance index for right-censored data.

    Higher risk_scores indicate higher risk (shorter survival).
    censorships: 1 = censored, 0 = event observed.
    """
    n = len(risk_scores)
    if n < 2:
        return float("nan")

    concordant = 0.0
    tied = 0.0
    permissible = 0.0

    for i in range(n):
        if int(censorships[i]) != 0:
            continue
        t_i = float(event_times[i])
        r_i = float(risk_scores[i])
        for j in range(n):
            t_j = float(event_times[j])
            if t_j <= t_i:
                continue
            permissible += 1.0
            r_j = float(risk_scores[j])
            if r_i > r_j:
                concordant += 1.0
            elif r_i == r_j:
                tied += 1.0

    if permissible <= 0:
        return float("nan")
    return float((concordant + 0.5 * tied) / permissible)
