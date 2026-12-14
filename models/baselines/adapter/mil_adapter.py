#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Adapt external tuple-style MIL models to the repository dict contract.

Classification references return ``(logits, probabilities, prediction,
attention, metadata)`` and survival references return
``(hazards, survival_curve, prediction, attention, metadata)``. The adapter
normalizes both forms to a dictionary. External baselines have no structural
signal estimator, so they receive a graph-order zero ``s_i`` tensor; this
makes shared structural-loss reporting explicitly inactive rather than using a
surrogate mechanism.
"""

from __future__ import annotations

from typing import Any, Dict

import torch
from torch import nn


class MILAdapter(nn.Module):
    """Adapt a standard ``forward(x) -> tuple`` model to the training interface.

    Args:
        model: Constructed external MIL reference model.
        survival: Selects the survival tuple unpacking contract.
        in_dim: Retained compatibility metadata for external model wrappers.
    """

    def __init__(
        self,
        model: nn.Module,
        survival: bool = False,
        in_dim: int = 1024,
        apply_mamba_order: bool = True,
        needs_coords: bool = False,
    ) -> None:
        super().__init__()
        self.wrapped_model = model
        self._survival = survival
        self._in_dim = in_dim
        self._apply_mamba_order = bool(apply_mamba_order)
        self._needs_coords = bool(needs_coords)

    @staticmethod
    def _validate_order(mamba_idx: torch.Tensor, n_tokens: int) -> None:
        if mamba_idx.dim() != 1 or mamba_idx.numel() != n_tokens:
            raise ValueError("mamba_idx must be a 1D permutation with length matching x.")
        if mamba_idx.dtype != torch.long:
            raise TypeError("mamba_idx must be torch.long.")
        expected = torch.arange(n_tokens, device=mamba_idx.device, dtype=torch.long)
        if not torch.equal(torch.sort(mamba_idx).values, expected):
            raise ValueError("mamba_idx is not a valid 0..N-1 permutation.")

    @staticmethod
    def _fallback_coords(n_tokens: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        pos = torch.arange(n_tokens, device=device, dtype=dtype)
        return torch.stack([pos, torch.zeros_like(pos)], dim=1)

    def _call_wrapped(self, x: torch.Tensor, coords: torch.Tensor | None):
        if self._needs_coords:
            return self.wrapped_model(x, coords=coords)
        return self.wrapped_model(x)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor | None = None,
        mamba_idx: torch.Tensor | None = None,
        coords: torch.Tensor | None = None,
        use_checkpoint: bool = False,
        empty_cuda_cache: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Return a normalized dict from an external MIL forward call.

        External models consume patch features only. When their benchmark
        contract needs an ordered scan, this adapter applies ``mamba_idx`` to
        both features and coordinates before invoking the wrapped model.
        """
        if x.dim() != 2:
            raise ValueError("MILAdapter expects one bag with x shape [N,D].")

        if self._apply_mamba_order and mamba_idx is not None:
            self._validate_order(mamba_idx, x.size(0))
            x = x[mamba_idx]
            if coords is not None:
                coords = coords[mamba_idx]

        if self._needs_coords and coords is None:
            coords = self._fallback_coords(x.size(0), device=x.device, dtype=x.dtype)

        result = self._call_wrapped(x, coords)

        if isinstance(result, dict):
            logits = result["logits"]
            y_prob = result.get("Y_prob")
            y_hat = result.get("Y_hat")
            attention = result.get("attention", result.get("attn"))
            features = result.get("features", result.get("embeddings"))
        elif torch.is_tensor(result):
            logits = result
            y_prob = torch.softmax(logits, dim=1) if not self._survival else None
            y_hat = torch.topk(logits, 1, dim=1)[1]
            attention = None
            features = None
        else:
            results_dict = {}
            if self._survival:
                # Survival tuple: (hazards, S, prediction, attention, metadata).
                hazards, survival, y_hat, attention, results_dict = result
                logits = results_dict.get("raw_logits", hazards) if isinstance(results_dict, dict) else hazards
                y_prob = survival
            else:
                # Classification tuple: (logits, probabilities, prediction, attention, metadata).
                logits, y_prob, y_hat, attention, results_dict = result
            features = None
            if isinstance(results_dict, dict):
                features = results_dict.get("features")
                if attention is None:
                    attention = results_dict.get("attention", results_dict.get("attn"))

        if logits.dim() == 1:
            logits = logits.unsqueeze(0)
        if y_prob is None and not self._survival:
            y_prob = torch.softmax(logits, dim=1)
        if y_hat is None:
            y_hat = torch.topk(logits, 1, dim=1)[1]

        # External baselines have no estimator, so structural regularization is exactly zero.
        s_i = torch.zeros(x.size(0), 1, device=logits.device, dtype=logits.dtype)

        outputs = {
            "logits": logits,
            "s_i": s_i,
            "Y_prob": y_prob,
            "Y_hat": y_hat,
        }
        if attention is not None:
            outputs["attention"] = attention
            outputs["attn"] = attention
        if features is not None:
            outputs["features"] = features
            outputs["embeddings"] = features
        return outputs

    def relocate(self) -> None:
        """Retain the historical MambaMIL ``relocate`` convenience interface."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(device)
        if hasattr(self.wrapped_model, "relocate"):
            self.wrapped_model.relocate()
