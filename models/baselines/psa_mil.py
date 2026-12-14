#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PSA-MIL reference wrapper with the shared ABMIL benchmark head.

Source: https://github.com/SharonPeled/PSA-MIL
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, Optional

import torch
from torch import Tensor, nn

from models.aggregation.abmil_head import ABMILHead, logits_to_mil_tuple


_THIRD_PARTY_ROOT = Path(
    os.environ.get("PASSMIL_THIRD_PARTY_DIR", Path(__file__).resolve().parents[2] / "third_party")
)
_PSA_ROOT = _THIRD_PARTY_ROOT / "PSA-MIL"


def _import_spatial_mil():
    if not _PSA_ROOT.exists():
        raise ImportError(f"PSA-MIL reference repo not found: {_PSA_ROOT}")
    root = str(_PSA_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    if "src.configs" not in sys.modules:
        configs_stub = ModuleType("src.configs")

        class _Configs:
            _values: Dict[str, Any] = {"ATTN_MAP_SAVE_PATH": None, "ATTN_MAP_SAVE_DICT": None}

            @classmethod
            def get(cls, key: str, default: Any = None) -> Any:
                return cls._values.get(key, default)

            @classmethod
            def set(cls, key: str, value: Any) -> None:
                cls._values[key] = value

        configs_stub.Configs = _Configs
        sys.modules["src.configs"] = configs_stub
    from src.components.models.SpatialMultiHeadAttentionMIL import SpatialMultiHeadAttentionMIL

    return SpatialMultiHeadAttentionMIL


def _fallback_coords(n_tokens: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    pos = torch.arange(n_tokens, device=device, dtype=dtype)
    return torch.stack([pos, torch.zeros_like(pos)], dim=1)


def _compact_coords(coords: Tensor) -> Tensor:
    if coords.dim() == 3 and coords.size(0) == 1:
        coords = coords.squeeze(0)
    if coords.dim() != 2 or coords.size(1) < 2:
        raise ValueError("PSA-MIL requires coords with shape [N,2].")
    coords2 = coords[:, :2].float()
    if coords2.numel() == 0:
        return coords2
    rounded = torch.round(coords2 * 1000000.0) if float(coords2.max().item()) <= 1.5 else torch.round(coords2)
    _, x_inv = torch.unique(rounded[:, 0], sorted=True, return_inverse=True)
    _, y_inv = torch.unique(rounded[:, 1], sorted=True, return_inverse=True)
    return torch.stack([x_inv, y_inv], dim=1).to(dtype=coords2.dtype)


def _distance_and_indices(coords: Tensor) -> tuple[Tensor, Tensor]:
    # Official PSA-MIL precomputes full pairwise distance/sorted indices in the
    # dataset on CPU, then moves only local-k slices to GPU inside attention.
    coords = coords.detach().to(device="cpu", dtype=torch.float32)
    distance = torch.cdist(coords.unsqueeze(0), coords.unsqueeze(0), p=2)
    indices = torch.argsort(distance, dim=-1)
    return distance, indices


class PSAMIL_ABMIL(nn.Module):
    """Official PSA token interaction module followed by shared ABMIL."""

    def __init__(
        self,
        in_dim: int,
        n_classes: int,
        attn_dim: int = 128,
        num_heads: int = 4,
        depth: int = 1,
        num_layers_adapter: int = 1,
        dropout: float = 0.0,
        qkv_bias: bool = True,
        reg_terms: Optional[Dict[str, Any]] = None,
        survival: bool = False,
    ) -> None:
        super().__init__()
        SpatialMultiHeadAttentionMIL = _import_spatial_mil()
        self.psa = SpatialMultiHeadAttentionMIL(
            num_classes=n_classes,
            embed_dim=in_dim,
            attn_dim=attn_dim,
            num_heads=num_heads,
            depth=depth,
            num_layers_adapter=num_layers_adapter,
            patch_drop_rate=0.0,
            qkv_bias=qkv_bias,
            reg_terms=reg_terms
            or {
                "DECAY_TYPE": "Gaussian",
                "DECAY_CLIP": 0.001,
                "DECAY_LR_SCALE": 100,
                "DIV_LOSS": "gaussian_binning",
            },
            pool_type="avg",
            drop_rate=dropout,
        )
        # We use PSA only as token interaction; its original pooling head is frozen.
        for param in self.psa.head.parameters():
            param.requires_grad = False
        out_dim = attn_dim * num_heads
        self.abmil_head = ABMILHead(
            input_dim=out_dim,
            num_classes=n_classes,
            attn_dim=128,
            gated=False,
            classifier_dropout=dropout if dropout else 0.0,
        )
        self.classifier = self.abmil_head.classifier
        self.survival = survival

    def forward(self, x: Tensor, coords: Optional[Tensor] = None):
        if x.dim() == 2:
            x = x.unsqueeze(0)
        elif x.dim() != 3 or x.size(0) != 1:
            raise ValueError("PSAMIL_ABMIL expects one bag with shape [N,D] or [1,N,D].")

        if coords is None:
            coords = _fallback_coords(x.size(1), device=x.device, dtype=x.dtype)
        coords_model = _compact_coords(coords).to(device="cpu", dtype=torch.float32)
        distance, indices = _distance_and_indices(coords_model)
        row = coords_model[:, 1].unsqueeze(0)
        col = coords_model[:, 0].unsqueeze(0)

        features = self.psa.forward_features(
            x,
            distance=distance,
            indices=indices,
            row=row,
            col=col,
            inference=True,
            slide_uuid=None,
            logger=None,
        )
        logits, attention, pooled, raw_attention = self.abmil_head(features)
        return logits_to_mil_tuple(
            logits,
            attention=attention,
            features=features,
            pooled_feature=pooled,
            survival=self.survival,
            extra={"raw_attention": raw_attention},
        )
