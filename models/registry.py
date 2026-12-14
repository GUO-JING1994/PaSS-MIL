#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Model registry for PaSS-MIL and benchmark adapters.

All models are instantiated via ModelRegistry.build("model_name").
Supports the native PaSS-MIL model and external MIL baselines
(ABMIL, TransMIL, MambaMIL, S4MIL, CLAM, DSMIL, etc.).

External-style models are wrapped via MILAdapter to produce a dict-output
interface compatible with the PaSS-MIL training loop. Benchmark builders use the
shared ABMIL head so only token interaction/backbone modules differ.

Third-party source and license details are in ``third_party/LICENSES.md``.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

import torch
from torch import nn

from models.baselines.adapter.mil_adapter import MILAdapter


# ============================================================
# Model Registry
# ============================================================

class ModelRegistry:
    """Model registry with lazy construction via factory functions."""

    _builders: Dict[str, Callable[..., nn.Module]] = {}

    @classmethod
    def register(cls, name: str):
        def decorator(builder: Callable[..., nn.Module]):
            cls._builders[name.strip().lower()] = builder
            return builder
        return decorator

    @classmethod
    def build(cls, name: str, **kwargs) -> nn.Module:
        key = name.strip().lower()
        if key not in cls._builders:
            available = ", ".join(sorted(cls._builders.keys()))
            raise KeyError(f"Unknown model '{name}'. Available: {available}")
        return cls._builders[key](**kwargs)

    @classmethod
    def list_models(cls) -> list:
        return sorted(cls._builders.keys())

    @classmethod
    def is_registered(cls, name: str) -> bool:
        return name.strip().lower() in cls._builders


# ============================================================
# Built-in: PaSS-MIL
# ============================================================

@ModelRegistry.register("passmil")
def _build_passmil(
    in_channels: int,
    num_classes: int,
    d_model: int = 256,
    estimator_hidden_channels: int = 256,
    estimator_heads: int = 4,
    estimator_anchor_num: int = 128,
    estimator_anchor_mode: str = "cluster_medoid",
    estimator_anchor_attn_heads: int = 4,
    estimator_signal_source: str = "structural",
    estimator_attn_chunk_size: int = 2048,
    estimator_score_bias_init: float | None = None,
    estimator_score_centering: bool = False,
    estimator_score_center_target_mean: float = 0.5,
    estimator_score_temperature: float = 1.0,
    mamba_kwargs: Optional[Dict[str, Any]] = None,
    token_backbone: str = "bimamba2",
    token_backbone_kwargs: Optional[Dict[str, Any]] = None,
    classifier_dropout: float = 0.0,
    ablation_cfg: Optional[Dict[str, Any]] = None,
    **__,
) -> nn.Module:
    from models.passmil import PaSSMIL

    _mk = dict(mamba_kwargs or {})
    _mk.setdefault("d_state", 128)
    _mk.setdefault("d_conv", 4)
    _mk.setdefault("expand", 2)
    _mk.setdefault("headdim", 64)
    _mk.setdefault("ngroups", 1)
    _mk.setdefault("chunk_size", 128)
    _mk.setdefault("use_mem_eff_path", True)

    return PaSSMIL(
        in_channels=in_channels,
        d_model=d_model,
        num_classes=num_classes,
        estimator_hidden_channels=estimator_hidden_channels,
        estimator_heads=estimator_heads,
        estimator_anchor_num=estimator_anchor_num,
        estimator_anchor_mode=estimator_anchor_mode,
        estimator_anchor_attn_heads=estimator_anchor_attn_heads,
        estimator_signal_source=estimator_signal_source,
        estimator_attn_chunk_size=estimator_attn_chunk_size,
        estimator_score_bias_init=estimator_score_bias_init,
        estimator_score_centering=estimator_score_centering,
        estimator_score_center_target_mean=estimator_score_center_target_mean,
        estimator_score_temperature=estimator_score_temperature,
        mamba_kwargs=_mk,
        token_backbone=token_backbone,
        token_backbone_kwargs=token_backbone_kwargs or {},
        classifier_dropout=classifier_dropout,
        ablation_cfg=ablation_cfg or {},
    )


# PaSS-MIL internal backbone replacements keep the structural signal estimator,
# aligned s_i -> dt modulation, input projection, and ABMIL aggregation.
# They are distinct from standalone srmamba_mil / 2dmamba_mil
# benchmark models, which own their whole MIL pipeline.
@ModelRegistry.register("passmil_srmamba_estimator")
@ModelRegistry.register("passmil_srmamba")
def _build_passmil_srmamba_estimator(**kwargs) -> nn.Module:
    payload = dict(kwargs)
    payload["token_backbone"] = "srmamba"
    return _build_passmil(**payload)


@ModelRegistry.register("passmil_2dmamba_estimator")
@ModelRegistry.register("passmil_2dmamba")
def _build_passmil_2dmamba_estimator(**kwargs) -> nn.Module:
    payload = dict(kwargs)
    payload["token_backbone"] = "2dmamba"
    return _build_passmil(**payload)


# ============================================================
# MambaMIL repo models (need MambaMIL's own mamba package)
# ============================================================

@ModelRegistry.register("mamba_mil")
def _build_mamba_mil(
    in_dim: int,
    n_classes: int,
    dropout: float = 0.0,
    act: str = "gelu",
    survival: bool = False,
    layer: int = 2,
    rate: int = 10,
    mamba_type: str = "Mamba",
    **__,
) -> nn.Module:
    from models.baselines.mamba_mil import MambaMIL as _MM
    raw = _MM(in_dim=in_dim, n_classes=n_classes, dropout=dropout,
              act=act, survival=survival, layer=layer, rate=rate, type=mamba_type)
    return MILAdapter(raw, survival=survival, in_dim=in_dim)


@ModelRegistry.register("mamba_mil_4dir")
@ModelRegistry.register("four_direction_mamba_mil")
def _build_four_direction_mamba_mil(
    in_dim: int,
    n_classes: int,
    dropout: float = 0.0,
    act: str = "gelu",
    survival: bool = False,
    layer: int = 2,
    **__,
) -> nn.Module:
    from models.baselines.mamba_mil import FourDirectionMambaMIL

    raw = FourDirectionMambaMIL(
        in_dim=in_dim,
        n_classes=n_classes,
        dropout=dropout,
        act=act,
        survival=survival,
        layer=layer,
    )
    return MILAdapter(
        raw,
        survival=survival,
        in_dim=in_dim,
        apply_mamba_order=False,
        needs_coords=True,
    )


@ModelRegistry.register("srmamba_mil")
def _build_srmamba_mil(
    in_dim: int,
    n_classes: int,
    dropout: float = 0.0,
    act: str = "gelu",
    survival: bool = False,
    layer: int = 2,
    rate: int = 10,
    **__,
) -> nn.Module:
    from models.baselines.mamba_mil import MambaMIL as _MM
    raw = _MM(in_dim=in_dim, n_classes=n_classes, dropout=dropout,
              act=act, survival=survival, layer=layer, rate=rate, type="SRMamba")
    return MILAdapter(raw, survival=survival, in_dim=in_dim)


@ModelRegistry.register("abmil")
def _build_abmil(
    in_dim: int,
    n_classes: int,
    dropout: float = 0.0,
    act: str = "relu",
    survival: bool = False,
    **__,
) -> nn.Module:
    from models.baselines.abmil import DAttention
    raw = DAttention(in_dim=in_dim, n_classes=n_classes, dropout=dropout, act=act)
    return MILAdapter(raw, survival=survival, in_dim=in_dim)


@ModelRegistry.register("gatmil")
def _build_gated_mil(
    in_dim: int,
    n_classes: int,
    dropout: float = 0.0,
    act: str = "relu",
    survival: bool = False,
    **__,
) -> nn.Module:
    from models.baselines.abmil import GatedAttention
    raw = GatedAttention(in_dim=in_dim, n_classes=n_classes, dropout=dropout, act=act)
    return MILAdapter(raw, survival=survival, in_dim=in_dim)


@ModelRegistry.register("trans_mil")
def _build_transmil(
    in_dim: int,
    n_classes: int,
    dropout: float = 0.0,
    act: str = "gelu",
    survival: bool = False,
    **__,
) -> nn.Module:
    from models.baselines.trans_mil import TransMIL
    raw = TransMIL(in_dim=in_dim, n_classes=n_classes, dropout=dropout, act=act)
    return MILAdapter(raw, survival=survival, in_dim=in_dim)


@ModelRegistry.register("s4_mil")
def _build_s4mil(
    in_dim: int,
    n_classes: int,
    dropout: float = 0.0,
    act: str = "gelu",
    survival: bool = False,
    d_model: int = 512,
    d_state: int = 64,
    **__,
) -> nn.Module:
    from models.baselines.s4_mil import S4Model
    raw = S4Model(in_dim=in_dim, n_classes=n_classes, dropout=dropout,
                   act=act, d_model=d_model, d_state=d_state, survival=survival)
    return MILAdapter(raw, survival=survival, in_dim=in_dim)


@ModelRegistry.register("mean_mil")
def _build_mean_mil(in_dim: int, n_classes: int, **__) -> nn.Module:
    from models.baselines.mean_max_mil import MeanMIL
    raw = MeanMIL(in_dim=in_dim, n_classes=n_classes)
    return MILAdapter(raw, survival=False, in_dim=in_dim)


@ModelRegistry.register("max_mil")
def _build_max_mil(in_dim: int, n_classes: int, **__) -> nn.Module:
    from models.baselines.mean_max_mil import MaxMIL
    raw = MaxMIL(in_dim=in_dim, n_classes=n_classes)
    return MILAdapter(raw, survival=False, in_dim=in_dim)


# ============================================================
# 2DMamba repo exclusive models
# ============================================================

@ModelRegistry.register("clam_sb")
def _build_clam_sb(
    in_dim: int = 1024,
    n_classes: int = 2,
    dropout: float = 0.0,
    survival: bool = False,
    **__,
) -> nn.Module:
    from models.baselines.clam import CLAM_SB_ABMIL
    raw = CLAM_SB_ABMIL(n_classes=n_classes, dropout=dropout, embed_dim=in_dim, survival=survival)
    return MILAdapter(raw, survival=survival, in_dim=in_dim)


@ModelRegistry.register("dsmil")
def _build_dsmil(
    in_dim: int,
    n_classes: int,
    dropout: float = 0.0,
    survival: bool = False,
    **__,
) -> nn.Module:
    from models.baselines.dsmil import DSMIL_ABMIL
    raw = DSMIL_ABMIL(in_size=in_dim, num_class=n_classes, dropout=dropout, survival=survival)
    return MILAdapter(raw, survival=survival, in_dim=in_dim)


@ModelRegistry.register("dtfd_mil")
def _build_dfdt(
    in_dim: int,
    n_classes: int,
    dropout: float = 0.0,
    survival: bool = False,
    **__,
) -> nn.Module:
    from models.baselines.dtfd_mil import DTFD_ABMIL
    raw = DTFD_ABMIL(in_dim=in_dim, num_cls=n_classes, dropout=dropout, survival=survival)
    return MILAdapter(raw, survival=survival, in_dim=in_dim)


@ModelRegistry.register("mamba_mil_2d")
@ModelRegistry.register("2dmamba_mil")
def _build_mamba_mil_2d(
    in_dim: int,
    n_classes: int,
    dropout: float = 0.0,
    survival: bool = False,
    mambamil_dim: int = 128,
    mambamil_layer: int = 1,
    mambamil_state_dim: int = 16,
    mambamil_inner_layernorms: bool = False,
    pscan: bool = True,
    cuda_pscan: bool = False,
    mamba_2d_pad_token: str = "trainable",
    mamba_2d_patch_size: int = 1,
    pos_emb_type: Optional[str] = None,
    pos_emb_dropout: float = 0.0,
    patch_encoder_batch_size: int = 128,
    **__,
) -> nn.Module:
    import argparse

    if pos_emb_type is not None:
        pos_emb_text = str(pos_emb_type).strip()
        pos_emb_type = None if pos_emb_text.lower() in {"", "none", "null"} else pos_emb_text

    args = argparse.Namespace()
    args.in_dim = in_dim
    args.n_classes = n_classes
    args.drop_out = float(dropout)
    args.act = "gelu"
    args.survival = survival
    args.model_type = "2DMambaMIL"
    args.patch_encoder_batch_size = int(patch_encoder_batch_size)
    args.mambamil_dim = int(mambamil_dim)
    args.mambamil_layer = int(mambamil_layer)
    args.mambamil_state_dim = int(mambamil_state_dim)
    args.mambamil_inner_layernorms = bool(mambamil_inner_layernorms)
    args.pscan = bool(pscan)
    args.cuda_pscan = bool(cuda_pscan)
    args.mamba_2d_max_w = 1
    args.mamba_2d_max_h = 1
    args.mamba_2d_pad_token = str(mamba_2d_pad_token)
    args.mamba_2d_patch_size = int(mamba_2d_patch_size)
    args.pos_emb_type = pos_emb_type
    args.pos_emb_dropout = float(pos_emb_dropout)

    from models.baselines.mamba_mil_2d import MambaMIL2D as _M2D
    raw = _M2D(args=args)
    return MILAdapter(raw, survival=survival, in_dim=in_dim, needs_coords=True)


@ModelRegistry.register("psa_mil")
def _build_psa_mil(
    in_dim: int,
    n_classes: int,
    dropout: float = 0.0,
    survival: bool = False,
    attn_dim: int = 128,
    num_heads: int = 4,
    depth: int = 1,
    num_layers_adapter: int = 1,
    qkv_bias: bool = True,
    reg_terms: Optional[Dict[str, Any]] = None,
    **__,
) -> nn.Module:
    from models.baselines.psa_mil import PSAMIL_ABMIL
    raw = PSAMIL_ABMIL(
        in_dim=in_dim,
        n_classes=n_classes,
        attn_dim=int(attn_dim),
        num_heads=int(num_heads),
        depth=int(depth),
        num_layers_adapter=int(num_layers_adapter),
        qkv_bias=bool(qkv_bias),
        reg_terms=reg_terms,
        dropout=dropout,
        survival=survival,
    )
    return MILAdapter(raw, survival=survival, in_dim=in_dim, needs_coords=True)


def list_available_models() -> list:
    """List all registered model names."""
    return ModelRegistry.list_models()
