#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Shared ABMIL aggregation head for fair MIL benchmark comparisons."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def initialize_mil_weights(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)


class ABMILAggregator(nn.Module):
    """Ilse et al. attention aggregation over bag tokens.

    Input can be [N, D] or [B, N, D]. The returned attention is [B, K, N].
    """

    def __init__(
        self,
        input_dim: int,
        attn_dim: int = 128,
        num_heads: int = 1,
        gated: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or attn_dim <= 0 or num_heads <= 0:
            raise ValueError("input_dim, attn_dim and num_heads must be positive.")

        self.input_dim = int(input_dim)
        self.attn_dim = int(attn_dim)
        self.num_heads = int(num_heads)
        self.gated = bool(gated)

        if self.gated:
            self.attention_v = nn.Sequential(nn.Linear(input_dim, attn_dim), nn.Tanh())
            self.attention_u = nn.Sequential(nn.Linear(input_dim, attn_dim), nn.Sigmoid())
            self.attention_weights = nn.Linear(attn_dim, num_heads)
            self.attention = None
        else:
            layers: list[nn.Module] = [nn.Linear(input_dim, attn_dim), nn.Tanh()]
            if dropout and float(dropout) > 0:
                layers.append(nn.Dropout(float(dropout)))
            layers.append(nn.Linear(attn_dim, num_heads))
            self.attention = nn.Sequential(*layers)

        self.apply(initialize_mil_weights)

    def forward(
        self,
        features: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        if features.dim() == 2:
            h = features.unsqueeze(0)
        elif features.dim() == 3:
            h = features
        else:
            raise ValueError("ABMILAggregator expects features with shape [N,D] or [B,N,D].")

        if h.size(1) == 0:
            raise ValueError("ABMILAggregator received an empty bag.")

        if self.gated:
            scores = self.attention_weights(self.attention_v(h) * self.attention_u(h))
        else:
            scores = self.attention(h)
        scores = scores.transpose(1, 2)  # [B, K, N]
        raw_scores = scores

        if mask is not None:
            valid = mask.bool()
            if valid.dim() == 1:
                valid = valid.unsqueeze(0)
            if valid.shape != (h.size(0), h.size(1)):
                raise ValueError(
                    f"mask shape must be [B,N]={tuple((h.size(0), h.size(1)))}, got {tuple(valid.shape)}."
                )
            if not bool(valid.any(dim=1).all().item()):
                raise ValueError("Each bag must contain at least one valid token.")
            scores = scores.masked_fill(~valid.unsqueeze(1), torch.finfo(scores.dtype).min)

        attention = F.softmax(scores, dim=-1)
        pooled = torch.bmm(attention, h)  # [B, K, D]
        if self.num_heads == 1:
            pooled = pooled.squeeze(1)
        else:
            pooled = pooled.flatten(1)
        return pooled, attention, raw_scores


class ABMILHead(nn.Module):
    """Shared bag-level ABMIL aggregation plus classifier."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        attn_dim: int = 128,
        num_heads: int = 1,
        gated: bool = False,
        dropout: float = 0.0,
        classifier_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.aggregator = ABMILAggregator(
            input_dim=input_dim,
            attn_dim=attn_dim,
            num_heads=num_heads,
            gated=gated,
            dropout=dropout,
        )
        pooled_dim = input_dim * num_heads
        self.classifier = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Dropout(float(classifier_dropout)),
            nn.Linear(pooled_dim, num_classes),
        )
        self.classifier.apply(initialize_mil_weights)

    def forward(
        self,
        features: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        pooled, attention, raw_scores = self.aggregator(features, mask=mask)
        logits = self.classifier(pooled)
        return logits, attention, pooled, raw_scores


def logits_to_mil_tuple(
    logits: Tensor,
    attention: Optional[Tensor] = None,
    features: Optional[Tensor] = None,
    pooled_feature: Optional[Tensor] = None,
    survival: bool = False,
    extra: Optional[Dict[str, Any]] = None,
):
    """Return the tuple API used by the legacy MILAdapter."""

    y_hat = torch.topk(logits, 1, dim=1)[1]
    results: Dict[str, Any] = dict(extra or {})
    if features is not None:
        results["features"] = features
    if pooled_feature is not None:
        results["pooled_feature"] = pooled_feature

    if survival:
        results["raw_logits"] = logits
        hazards = torch.sigmoid(logits)
        survival_curve = torch.cumprod(1 - hazards, dim=1)
        return hazards, survival_curve, y_hat, attention, results

    y_prob = F.softmax(logits, dim=1)
    return logits, y_prob, y_hat, attention, results
