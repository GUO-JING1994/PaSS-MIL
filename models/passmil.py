#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PaSS-MIL end-to-end model.

The paper method is implemented as four independent stages:

1. ``StructuralSignalEstimator`` produces graph-order structural scores
   ``s_i`` from a region-level kNN graph and slide-level anchor context.
2. ``mamba_idx`` maps graph-order patches into the requested scan order.
   Features and ``s_i`` use the exact same permutation, preserving patch and
   coordinate correspondence before sequential processing.
3. A token backbone applies structure-guided, token-wise ``Delta t``
   modulation. The default is aligned bidirectional Mamba2; SRMamba and
   2DMamba variants are explicit experimental backbones.
4. A separate ABMIL head aggregates encoded tokens and predicts the task.

``s_i`` is a modulation signal in the default PaSS-MIL path. It is not reused
as final MIL attention or a pooling weight.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from torch import Tensor, nn

from models.aggregation.abmil_head import ABMILHead
from models.backbones.modulated_mamba2 import ModulatedMamba2
from models.estimators.structural_signal_estimator import StructuralSignalEstimator


class PaSSMIL(nn.Module):
    """PaSS-MIL with a structural signal estimator and independent ABMIL head."""

    @staticmethod
    def _as_bool(value: Any, default: bool = False) -> bool:
        if value is None:
            return default
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        text = str(value).strip().lower()
        if text in {"1", "true", "yes", "y", "on"}:
            return True
        if text in {"0", "false", "no", "n", "off"}:
            return False
        return default

    @classmethod
    def _normalize_ablation_cfg(cls, ablation_cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        raw = dict(ablation_cfg or {})

        replace_block_x = str(raw.get("replace_block_x", "passmil")).strip().lower()
        if replace_block_x in {"", "default", "passmil", "none"}:
            replace_block_x = "passmil"
        elif replace_block_x in {"standard", "baseline", "mamba", "mamba2", "standard_mamba"}:
            replace_block_x = "standard"
        else:
            raise ValueError(
                "ablation.replace_block_x must be passmil or standard."
            )

        pooling_mode = str(raw.get("pooling_mode", "abmil")).strip().lower()
        if pooling_mode not in {"abmil", "weighted_si", "mean", "max"}:
            raise ValueError("ablation.pooling_mode must be abmil, weighted_si, mean, or max.")

        normalized = {
            "enabled": cls._as_bool(raw.get("enabled", False), default=False),
            "disable_attn": cls._as_bool(raw.get("disable_attn", False), default=False),
            "disable_gat": cls._as_bool(raw.get("disable_gat", False), default=False),
            "disable_governor": cls._as_bool(raw.get("disable_governor", False), default=False),
            "disable_bidirectional": cls._as_bool(raw.get("disable_bidirectional", False), default=False),
            "force_uniform_si": cls._as_bool(raw.get("force_uniform_si", False), default=False),
            "replace_block_x": replace_block_x,
            "pooling_mode": pooling_mode,
        }

        if not normalized["enabled"]:
            normalized.update(
                {
                    "disable_attn": False,
                    "disable_gat": False,
                    "disable_governor": False,
                    "disable_bidirectional": False,
                    "force_uniform_si": False,
                    "replace_block_x": "passmil",
                    "pooling_mode": "abmil",
                }
            )
            return normalized

        # This ablation removes structural modulation and structural pooling.
        if replace_block_x == "standard":
            normalized["disable_governor"] = True
            normalized["disable_bidirectional"] = True
            normalized["force_uniform_si"] = True
            if normalized["pooling_mode"] == "weighted_si":
                normalized["pooling_mode"] = "mean"

        return normalized

    def __init__(
        self,
        in_channels: int,
        d_model: int,
        num_classes: int,
        estimator_hidden_channels: Optional[int] = None,
        estimator_heads: int = 4,
        estimator_anchor_num: int = 128,
        estimator_anchor_mode: str = "cluster_medoid",
        estimator_anchor_attn_heads: int = 4,
        estimator_signal_source: str = "structural",
        estimator_gat_dropout: float = 0.0,
        estimator_attn_dropout: float = 0.0,
        estimator_attn_chunk_size: Optional[int] = 4096,
        estimator_score_bias_init: Optional[float] = None,
        estimator_score_centering: bool = False,
        estimator_score_center_target_mean: float = 0.5,
        estimator_score_temperature: float = 1.0,
        mamba_kwargs: Optional[Dict[str, Any]] = None,
        token_backbone: str = "bimamba2",
        token_backbone_kwargs: Optional[Dict[str, Any]] = None,
        classifier_dropout: float = 0.3,
        pool_eps: float = 1e-8,
        ablation_cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()

        if in_channels <= 0 or d_model <= 0:
            raise ValueError("in_channels and d_model must be positive.")
        if num_classes <= 0:
            raise ValueError("num_classes must be positive.")

        self.ablation = self._normalize_ablation_cfg(ablation_cfg)
        self.disable_governor = bool(self.ablation["disable_governor"])
        self.disable_bidirectional = bool(self.ablation["disable_bidirectional"])
        self.force_uniform_si = bool(self.ablation["force_uniform_si"])
        self.pooling_mode = str(self.ablation["pooling_mode"])

        hidden_channels = estimator_hidden_channels or in_channels

        self.estimator_signal_source = str(estimator_signal_source).strip().lower()
        if self.estimator_signal_source not in {"structural", "coordinate_only"}:
            raise ValueError("estimator.signal_source must be structural or coordinate_only.")
        self.structural_signal_estimator = None
        self.coordinate_score_head = None
        if self.estimator_signal_source == "structural":
            self.structural_signal_estimator = StructuralSignalEstimator(
                in_channels=in_channels,
                hidden_channels=hidden_channels,
                heads=estimator_heads,
                anchor_num=estimator_anchor_num,
                anchor_mode=estimator_anchor_mode,
                anchor_attn_heads=estimator_anchor_attn_heads,
                gat_dropout=estimator_gat_dropout,
                attn_dropout=estimator_attn_dropout,
                attn_chunk_size=estimator_attn_chunk_size,
                score_bias_init=estimator_score_bias_init,
                score_centering=estimator_score_centering,
                score_center_target_mean=estimator_score_center_target_mean,
                score_temperature=estimator_score_temperature,
                use_local_gat=(not bool(self.ablation["disable_gat"])),
                use_global_attn=(not bool(self.ablation["disable_attn"])),
            )
        else:
            self.coordinate_score_head = nn.Sequential(
                nn.Linear(2, hidden_channels),
                nn.GELU(),
                nn.LayerNorm(hidden_channels),
                nn.Linear(hidden_channels, 1),
                nn.Sigmoid(),
            )

        # This changes feature width only; graph and sequence indices are untouched.
        self.input_proj = nn.Identity() if in_channels == d_model else nn.Linear(in_channels, d_model)

        mamba_cfg = dict(mamba_kwargs or {})
        self.token_backbone = self._normalize_token_backbone_name(token_backbone)
        self.token_backbone_kwargs = dict(token_backbone_kwargs or {})
        self.mamba_fwd, self.mamba_bwd = self._build_token_backbone(
            d_model=int(d_model),
            mamba_cfg=mamba_cfg,
            backbone_kwargs=self.token_backbone_kwargs,
        )

        self.abmil_head = ABMILHead(
            input_dim=d_model,
            num_classes=num_classes,
            attn_dim=128,
            gated=False,
            classifier_dropout=classifier_dropout,
        )
        self.pool_eps = float(pool_eps)

    @property
    def classifier(self) -> nn.Module:
        return self.abmil_head.classifier

    @property
    def mil_aggregation_head(self) -> ABMILHead:
        """Canonical name for the independent ABMIL aggregation/task head."""
        return self.abmil_head

    @staticmethod
    def _normalize_token_backbone_name(value: Any) -> str:
        name = str(value or "bimamba2").strip().lower().replace("-", "_")
        aliases = {
            "": "bimamba2",
            "default": "bimamba2",
            "mamba2": "bimamba2",
            "bimamba": "bimamba2",
            "bi_mamba": "bimamba2",
            "bimamba2": "bimamba2",
            "srmamba": "srmamba",
            "sr_mamba": "srmamba",
            "srmamba_style": "srmamba",
            "sr_mamba_style": "srmamba",
            "2dmamba": "2dmamba",
            "2d_mamba": "2dmamba",
            "mamba2d": "2dmamba",
        }
        if name not in aliases:
            raise ValueError("token_backbone must be bimamba2, srmamba, or 2dmamba.")
        return aliases[name]

    def _build_token_backbone(
        self,
        d_model: int,
        mamba_cfg: Dict[str, Any],
        backbone_kwargs: Dict[str, Any],
    ) -> tuple[nn.Module, Optional[nn.Module]]:
        """Construct a token-only backbone while retaining the estimator and ABMIL."""
        if self.token_backbone == "bimamba2":
            return (
                ModulatedMamba2(d_model=d_model, **mamba_cfg),
                ModulatedMamba2(d_model=d_model, **mamba_cfg),
            )

        if self.token_backbone == "srmamba":
            from models.backbones.srmamba import PaSSSRMamba

            sr_cfg = dict(mamba_cfg)
            for key in ("rate", "fusion"):
                if key in backbone_kwargs:
                    sr_cfg[key] = backbone_kwargs[key]
            return PaSSSRMamba(d_model=d_model, **sr_cfg), None

        if self.token_backbone == "2dmamba":
            from models.backbones.two_dimensional_mamba import PaSSMIL2DMambaTokenBackbone

            two_d_cfg: Dict[str, Any] = {
                "n_layers": 1,
                "d_state": 16,
                "d_conv": int(mamba_cfg.get("d_conv", 4)),
                "expand": int(mamba_cfg.get("expand", 2)),
                "alpha_init": float(mamba_cfg.get("alpha_init", 0.1)),
                "modulation_clamp": mamba_cfg.get("modulation_clamp", (0.1, 10.0)),
                "max_grid_tokens": 1024,
                "max_grid_side": 64,
                "grid_cap_mode": "coarsen",
            }
            for key in (
                "n_layers",
                "d_state",
                "d_conv",
                "expand",
                "dt_rank",
                "alpha_init",
                "modulation_clamp",
                "rms_norm_eps",
                "max_grid_tokens",
                "max_grid_side",
                "grid_cap_mode",
            ):
                if key in backbone_kwargs:
                    two_d_cfg[key] = backbone_kwargs[key]
            return PaSSMIL2DMambaTokenBackbone(d_model=d_model, **two_d_cfg), None

        raise AssertionError(f"Unhandled token backbone: {self.token_backbone}")

    @staticmethod
    def _validate_mamba_idx(mamba_idx: Tensor, n_nodes: int) -> None:
        if mamba_idx.dim() != 1:
            raise ValueError("mamba_idx must be one-dimensional.")
        if mamba_idx.dtype != torch.long:
            raise TypeError("mamba_idx must use torch.long indices.")
        if mamba_idx.numel() != n_nodes:
            raise ValueError("mamba_idx length must match the number of nodes.")

        # A full permutation guarantees that each patch has one scan position.
        sorted_idx = torch.sort(mamba_idx).values
        expected = torch.arange(n_nodes, device=mamba_idx.device, dtype=torch.long)
        if not torch.equal(sorted_idx, expected):
            raise ValueError("mamba_idx must be a permutation of [0, N).")

    @staticmethod
    def _invert_permutation(mamba_idx: Tensor) -> Tensor:
        inv = torch.empty_like(mamba_idx)
        inv[mamba_idx] = torch.arange(mamba_idx.numel(), device=mamba_idx.device, dtype=mamba_idx.dtype)
        return inv

    @staticmethod
    def _read_modulation_stats(mamba_module: Optional[nn.Module]) -> Dict[str, float]:
        raw = getattr(mamba_module, "last_modulation_stats", None)
        if not isinstance(raw, dict):
            return {}
        keys = (
            "mean",
            "min",
            "max",
            "count",
            "clamp_min_count",
            "clamp_max_count",
        )
        if "count" in raw:
            return {
                key: float(raw[key])
                for key in keys
                if key in raw and raw[key] is not None
            }

        branches = []
        for name, item in raw.items():
            if name.endswith("including_padding") or not isinstance(item, dict):
                continue
            parsed = PaSSMIL._read_modulation_stats_from_raw(item)
            if parsed.get("count", 0.0) > 0:
                branches.append(parsed)
        if not branches:
            return {}
        total = sum(row["count"] for row in branches)
        return {
            "count": total,
            "mean": sum(row["mean"] * row["count"] for row in branches) / total,
            "min": min(row["min"] for row in branches),
            "max": max(row["max"] for row in branches),
            "clamp_min_count": sum(row.get("clamp_min_count", 0.0) for row in branches),
            "clamp_max_count": sum(row.get("clamp_max_count", 0.0) for row in branches),
        }

    @staticmethod
    def _read_modulation_stats_from_raw(raw: Dict[str, Any]) -> Dict[str, float]:
        keys = (
            "mean",
            "min",
            "max",
            "count",
            "clamp_min_count",
            "clamp_max_count",
        )
        return {
            key: float(raw[key])
            for key in keys
            if key in raw and raw[key] is not None
        }

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        mamba_idx: Tensor,
        coords: Optional[Tensor] = None,
        anchor_idx: Optional[Tensor] = None,
        use_checkpoint: bool = False,
        empty_cuda_cache: bool = False,
        slide_id: Optional[str] = None,
    ) -> Dict[str, Tensor]:
        """
        Args:
            x: Graph-order patch features with shape ``[N, D_in]``.
            edge_index: Region-level spatial kNN edges with shape ``[2, E]``.
            mamba_idx: A graph-order-to-sequence permutation with shape ``[N]``.
                ``x[mamba_idx]`` and ``s_i[mamba_idx]`` are aligned scan inputs.
            coords: Graph-order patch coordinates with shape ``[N, 2]`` when a
                coordinate-aware experimental backbone is selected.

        Returns:
            A dictionary containing task logits, ABMIL outputs, graph-order
            ``s_i``, sequence-order ``s_i_seq``, and graph/sequence token features.
        """
        if x.dim() != 2:
            raise ValueError("x must have shape [N, D].")
        if edge_index.dim() != 2 or edge_index.size(0) != 2:
            raise ValueError("edge_index must have shape [2, E].")

        n_nodes = x.size(0)
        self._validate_mamba_idx(mamba_idx, n_nodes)

        # A. Estimate s_i in graph/node order from regional and slide context.
        if self.force_uniform_si:
            s_i = torch.ones((n_nodes, 1), device=x.device, dtype=x.dtype)
        elif self.estimator_signal_source == "coordinate_only":
            if coords is None or coords.dim() != 2 or coords.size(1) < 2:
                raise ValueError("coordinate_only signal requires coords with shape [N, 2].")
            if self.coordinate_score_head is None:
                raise RuntimeError("coordinate_score_head is uninitialized.")
            s_i = self.coordinate_score_head(coords[:, :2].to(dtype=x.dtype))
        else:
            if self.structural_signal_estimator is None:
                raise RuntimeError("structural signal estimator is uninitialized.")
            s_i = self.structural_signal_estimator(
                x=x,
                edge_index=edge_index,
                batch_size=1,
                batch=None,
                use_checkpoint=use_checkpoint,
                empty_cuda_cache=empty_cuda_cache,
                anchor_idx=anchor_idx,
                slide_id=slide_id,
            )  # [N, 1]

        # B. The returned structural signal is the modulation signal.
        s_i_modulation = s_i

        # C. Apply one shared permutation; this is the graph-to-scan alignment.
        x_model = self.input_proj(x)  # [N, d_model]
        x_seq = x_model[mamba_idx]  # [N, d_model]
        s_i_original_seq = s_i[mamba_idx]  # [N, 1]
        s_i_seq = s_i_modulation[mamba_idx]  # [N, 1]

        x_seq = x_seq.unsqueeze(0)  # [1, N, d_model]
        s_i_seq_batch = s_i_seq.unsqueeze(0)  # [1, N, 1]

        # D. Token interaction. All variants retain the same aligned score
        # field, structural signal estimator, and ABMIL head; only the state-space
        # backbone changes.
        y_fwd = None
        y_bwd_rev = None
        if self.token_backbone == "bimamba2":
            fwd_modulation = None if self.disable_governor else s_i_seq_batch
            y_fwd = self.mamba_fwd(x_seq, modulation_signal=fwd_modulation)  # [1, N, d_model]

            if self.disable_bidirectional:
                y_seq = y_fwd.squeeze(0)
            else:
                if self.mamba_bwd is None:
                    raise RuntimeError("bimamba2 requires a backward Mamba branch.")
                x_rev = torch.flip(x_seq, dims=[1])
                s_rev = torch.flip(s_i_seq_batch, dims=[1])
                bwd_modulation = None if self.disable_governor else s_rev
                y_bwd_rev = self.mamba_bwd(x_rev, modulation_signal=bwd_modulation)
                y_bwd = torch.flip(y_bwd_rev, dims=[1])
                y_seq = (0.5 * (y_fwd + y_bwd)).squeeze(0)
        elif self.token_backbone == "srmamba":
            y_seq = self.mamba_fwd(
                x_seq,
                s_i_seq_batch,
                enable_modulation=(not self.disable_governor),
            ).squeeze(0)
        elif self.token_backbone == "2dmamba":
            if coords is None:
                raise ValueError("2DMamba token backbone requires aligned coords [N,2].")
            if coords.dim() != 2 or coords.size(0) != n_nodes or coords.size(1) < 2:
                raise ValueError("2DMamba token backbone requires coords with shape [N,2].")
            coords_seq = coords[mamba_idx, :2]
            y_seq = self.mamba_fwd(
                x_seq,
                s_i_seq_batch,
                coords_seq,
                enable_modulation=(not self.disable_governor),
            ).squeeze(0)
        else:  # pragma: no cover - validated at construction
            raise AssertionError(f"Unhandled token backbone: {self.token_backbone}")

        # E. Default PaSS-MIL uses independent ABMIL; structural pooling is ablation-only.
        attention = None
        raw_attention = None
        if self.pooling_mode == "abmil":
            logits, attention, pooled_batch, raw_attention = self.abmil_head(y_seq.unsqueeze(0))
            pooled_feature = pooled_batch.squeeze(0)
        elif self.pooling_mode == "weighted_si":
            weights = s_i_seq / s_i_seq.sum(dim=0, keepdim=True).clamp_min(self.pool_eps)
            pooled_feature = torch.sum(weights * y_seq, dim=0)
            logits = self.classifier(pooled_feature.unsqueeze(0))
        elif self.pooling_mode == "max":
            pooled_feature = y_seq.max(dim=0).values
            logits = self.classifier(pooled_feature.unsqueeze(0))
        else:
            pooled_feature = y_seq.mean(dim=0)
            logits = self.classifier(pooled_feature.unsqueeze(0))

        # Restore graph order for coordinate-aligned visualization and spatial analysis.
        inv_idx = self._invert_permutation(mamba_idx)
        node_features = y_seq[inv_idx]  # [N, d_model]

        modulation_fwd_stats = self._read_modulation_stats(self.mamba_fwd)
        modulation_bwd_stats = (
            self._read_modulation_stats(self.mamba_bwd)
            if self.token_backbone == "bimamba2" and not self.disable_bidirectional
            else {}
        )
        backbone_raw_stats = getattr(self.mamba_fwd, "last_modulation_stats", None)
        grid_stats = getattr(self.mamba_fwd, "last_grid_stats", None)

        result = {
            "logits": logits,
            "pooled_feature": pooled_feature,
            "attention": attention,
            "attn": attention,
            "raw_attention": raw_attention,
            "s_i": s_i,
            "s_i_original": s_i,
            "s_i_original_seq": s_i_original_seq,
            "s_i_modulation": s_i_modulation,
            "s_i_seq": s_i_seq,
            "sequence_features": y_seq,
            "node_features": node_features,
            "modulation_fwd_stats": modulation_fwd_stats,
            "modulation_bwd_stats": modulation_bwd_stats,
            "token_backbone": self.token_backbone,
            "backbone_modulation_stats": backbone_raw_stats,
            "backbone_grid_stats": grid_stats,
            "ablation": dict(self.ablation),
        }
        return result
