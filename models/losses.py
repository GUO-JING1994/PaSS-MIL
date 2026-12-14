#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Loss utilities for class-imbalanced MIL."""

from __future__ import annotations

from typing import Iterable, Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def compute_class_weights(
    class_counts: Iterable[float],
    strategy: str,
    beta: float = 0.9999,
    normalize: bool = True,
) -> Tensor:
    counts = torch.tensor(list(class_counts), dtype=torch.float32)
    counts = counts.clamp_min(1.0)
    strategy_norm = str(strategy).strip().lower()

    if strategy_norm == "inverse_freq":
        weights = 1.0 / counts
    elif strategy_norm == "effective_num":
        if not (0.0 < beta < 1.0):
            raise ValueError("class_weight_beta must be in (0, 1) for effective_num.")
        weights = (1.0 - beta) / (1.0 - torch.pow(beta, counts))
    else:
        raise ValueError(f"Unsupported class weight strategy: {strategy}")

    if normalize:
        weights = weights / weights.mean().clamp_min(1e-12)
    return weights


def resolve_class_weight_strategy(strategy: str, class_counts: Iterable[float]) -> str:
    strategy_norm = str(strategy).strip().lower()
    if strategy_norm != "auto":
        return strategy_norm

    counts = torch.tensor(list(class_counts), dtype=torch.float32).clamp_min(1.0)
    imbalance = float(counts.max().item() / counts.min().item())
    return "effective_num" if imbalance >= 2.0 else "inverse_freq"


class ClassBalancedFocalLoss(nn.Module):
    """Class-balanced focal loss for multi-class classification.

    Args:
        gamma: Focusing parameter.
        class_weights: Per-class alpha weights, shape [C].
        reduction: "mean" | "sum" | "none".
    """

    def __init__(
        self,
        gamma: float = 2.0,
        class_weights: Optional[Tensor] = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.reduction = str(reduction)
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.detach().clone())
        else:
            self.class_weights = None

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        if logits.dim() != 2:
            raise ValueError("logits must be [B, C].")
        if targets.dim() != 1:
            targets = targets.view(-1)

        log_probs = F.log_softmax(logits, dim=1)
        probs = log_probs.exp()
        target_log_probs = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        target_probs = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        focal_factor = torch.pow(1.0 - target_probs, self.gamma)
        loss = -focal_factor * target_log_probs

        if self.class_weights is not None:
            weights = self.class_weights.to(device=logits.device, dtype=loss.dtype)
            loss = loss * weights.gather(0, targets)

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "none":
            return loss
        raise ValueError(f"Unsupported reduction: {self.reduction}")


def _nll_surv_loss(
    hazards: Tensor,
    survival: Tensor | None,
    labels: Tensor,
    censorships: Tensor,
    alpha: float = 0.4,
    eps: float = 1e-7,
) -> Tensor:
    """Negative log-likelihood for discrete-time survival modeling."""
    batch_size = int(labels.numel())
    labels = labels.view(batch_size, 1)
    censorships = censorships.view(batch_size, 1).float()
    if survival is None:
        survival = torch.cumprod(1 - hazards, dim=1)

    survival_padded = torch.cat([torch.ones_like(censorships), survival], dim=1)
    uncensored_loss = -(1 - censorships) * (
        torch.log(torch.gather(survival_padded, 1, labels).clamp(min=eps))
        + torch.log(torch.gather(hazards, 1, labels).clamp(min=eps))
    )
    censored_loss = -censorships * torch.log(
        torch.gather(survival_padded, 1, labels + 1).clamp(min=eps)
    )
    neg_l = censored_loss + uncensored_loss
    loss = (1 - alpha) * neg_l + alpha * uncensored_loss
    return loss.mean()


def _ce_surv_loss(
    hazards: Tensor,
    survival: Tensor | None,
    labels: Tensor,
    censorships: Tensor,
    alpha: float = 0.4,
    eps: float = 1e-7,
) -> Tensor:
    batch_size = int(labels.numel())
    labels = labels.view(batch_size, 1)
    censorships = censorships.view(batch_size, 1).float()
    if survival is None:
        survival = torch.cumprod(1 - hazards, dim=1)

    survival_padded = torch.cat([torch.ones_like(censorships), survival], dim=1)
    reg = -(1 - censorships) * (
        torch.log(torch.gather(survival_padded, 1, labels).clamp(min=eps))
        + torch.log(torch.gather(hazards, 1, labels).clamp(min=eps))
    )
    ce_l = -censorships * torch.log(
        torch.gather(survival, 1, labels).clamp(min=eps)
    ) - (1 - censorships) * torch.log(
        1 - torch.gather(survival, 1, labels).clamp(min=eps)
    )
    loss = (1 - alpha) * ce_l + alpha * reg
    return loss.mean()


class NLLSurvLoss:
    def __init__(self, alpha: float = 0.15) -> None:
        self.alpha = float(alpha)

    def __call__(self, hazards: Tensor, survival: Tensor | None, labels: Tensor, censorships: Tensor) -> Tensor:
        return _nll_surv_loss(hazards, survival, labels, censorships, alpha=self.alpha)


class CrossEntropySurvLoss:
    def __init__(self, alpha: float = 0.15) -> None:
        self.alpha = float(alpha)

    def __call__(self, hazards: Tensor, survival: Tensor | None, labels: Tensor, censorships: Tensor) -> Tensor:
        return _ce_surv_loss(hazards, survival, labels, censorships, alpha=self.alpha)


class CoxSurvLoss:
    def __call__(self, risks: Tensor, censorships: Tensor) -> Tensor:
        # Cox partial likelihood loss; risks are 1D scores.
        risks = risks.view(-1)
        censorships = censorships.view(-1).float()
        exp_risk = torch.exp(risks)
        n = risks.numel()
        r_mat = (risks.view(1, n) <= risks.view(n, 1)).float()
        loss = -torch.mean((risks - torch.log(torch.sum(exp_risk * r_mat, dim=1))) * (1 - censorships))
        return loss


def compute_spatial_smoothness_loss(
    s_i: Tensor,
    edge_index: Tensor | None,
    lambda_smooth: float = 0.0,
) -> Tensor:
    """Graph smoothness over the spatial kNN edges.

    The score tensor is expected in graph/node order, matching ``edge_index``.
    This is intentionally not computed on ``s_i_seq`` because the Mamba scan
    order is a sequence view, while the smoothness prior is spatial.
    """
    weight = float(lambda_smooth)
    s_flat = s_i.reshape(-1).float()
    if weight <= 0.0 or edge_index is None or edge_index.numel() == 0 or s_flat.numel() <= 1:
        return s_flat.sum() * 0.0

    if edge_index.dim() != 2 or edge_index.size(0) != 2:
        raise ValueError("edge_index must have shape [2, E] for spatial smoothness.")

    src = edge_index[0].long()
    dst = edge_index[1].long()
    valid = (src >= 0) & (dst >= 0) & (src < s_flat.numel()) & (dst < s_flat.numel()) & (src != dst)
    if not bool(valid.any().item()):
        return s_flat.sum() * 0.0

    diff = s_flat[src[valid]] - s_flat[dst[valid]]
    return s_flat.new_tensor(weight) * diff.pow(2).mean()


def compute_structural_regularization(
    s_i: Tensor,
    edge_index: Tensor | None = None,
    lambda_entropy: float = 0.01,
    lambda_budget: float = 0.01,
    lambda_smooth: float = 0.0,
    budget_rho: float = 0.1,
    eps: float = 1e-8,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Budgeted routing + optional legacy entropy + spatial smoothness.

    Under the ABMIL head, ``s_i`` no longer serves as the pooling weight.
    The default regularizer therefore avoids entropy sharpening and instead
    keeps the structural modulation active but spatially continuous:

    L = lambda_budget * (mean(s_i) - rho)^2
      + lambda_smooth * mean_{(i,j) in E} (s_i - s_j)^2

    ``lambda_entropy`` is retained only for backward-compatible ablations.

    Args:
        s_i: Structural scores with shape ``[N, 1]`` or ``[1, N, 1]`` in
            ``[0, 1]``. The scores remain in graph/node order here.
        edge_index: Region-level spatial kNN edges with shape ``[2, E]`` and
            graph-order alignment to ``s_i``.
        lambda_entropy: Legacy entropy-sharpening coefficient; keep zero for
            the independent ABMIL paper path.
        lambda_budget: Coefficient for the mean structural-activation budget.
        lambda_smooth: Coefficient for spatial continuity over kNN edges.
        budget_rho: Target mean activation rate (default: 0.1).
        eps: Numerical stability constant.

    Returns:
        (total_reg, entropy_loss, budget_loss, smoothness_loss)
    """
    # AMP can produce fp16 s_i. In fp16, eps=1e-8 underflows to zero and
    # sparse bags can hit 0 * log(0) -> NaN. Keep this regularizer in fp32.
    s_flat = s_i.reshape(-1).float()

    # 1) Legacy entropy regularization. Keep off for ABMIL fair-head runs.
    if float(lambda_entropy) > 0.0:
        p_i = s_flat / s_flat.sum().clamp_min(eps)
        log_p = torch.where(p_i > 0, torch.log(p_i.clamp_min(eps)), torch.zeros_like(p_i))
        entropy = -(p_i * log_p).sum()
        entropy_loss = s_flat.new_tensor(float(lambda_entropy)) * entropy
    else:
        entropy_loss = s_flat.sum() * 0.0

    # 2) Keep modulation active without making s_i an aggregation weight.
    avg_activation = s_flat.mean()
    budget_loss = s_flat.new_tensor(float(lambda_budget)) * (avg_activation - float(budget_rho)) ** 2

    # 3) The spatial prior is evaluated on the region graph, not scan order.
    smoothness_loss = compute_spatial_smoothness_loss(
        s_i=s_flat,
        edge_index=edge_index,
        lambda_smooth=lambda_smooth,
    )

    total_reg = entropy_loss + budget_loss + smoothness_loss
    return total_reg, entropy_loss, budget_loss, smoothness_loss


def compute_sparse_regularization(
    s_i: Tensor,
    lambda_entropy: float = 0.01,
    lambda_budget: float = 0.01,
    budget_rho: float = 0.1,
    eps: float = 1e-8,
) -> tuple[Tensor, Tensor, Tensor]:
    """Backward-compatible wrapper for the old entropy + budget regularizer."""
    total_reg, entropy_loss, budget_loss, _ = compute_structural_regularization(
        s_i=s_i,
        edge_index=None,
        lambda_entropy=lambda_entropy,
        lambda_budget=lambda_budget,
        lambda_smooth=0.0,
        budget_rho=budget_rho,
        eps=eps,
    )
    return total_reg, entropy_loss, budget_loss
