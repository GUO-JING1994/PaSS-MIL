#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Model parameter counts, FLOP estimates, and memory-access estimates.

FLOPs are approximate forward-pass costs for a representative node count ``N``;
MIL model cost depends directly on the slide bag size.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn


def _fmt_value(val: float) -> str:
    """Format a scalar using K/M/G units with two decimal places."""
    if abs(val) >= 1e9:
        return f"{val / 1e9:.2f} G"
    elif abs(val) >= 1e6:
        return f"{val / 1e6:.2f} M"
    elif abs(val) >= 1e3:
        return f"{val / 1e3:.2f} K"
    else:
        return f"{val:.2f}"


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def estimate_flops_mamba2(d_model: int, d_state: int, d_conv: int, expand: int,
                          headdim: int, ngroups: int, seqlen: int) -> float:
    """Estimate forward FLOPs for one Mamba2 block at batch size one.

    Components:
      - in_proj:  Linear(d_model -> d_in_proj)  → seqlen * d_model * d_in_proj
      - conv1d:   seqlen * d_conv * conv_dim
      - SSM scan: seqlen * d_state * nheads * headdim (approximate)
      - out_proj: Linear(d_inner -> d_model)  → seqlen * d_inner * d_model
      - gate/mlp: seqlen * d_mlp * 2

    The actual fused Triton kernel has a different operation profile.
    """
    d_inner = expand * d_model
    d_ssm = d_inner  # default; could be smaller
    nheads = d_ssm // headdim
    conv_dim = d_ssm + 2 * ngroups * d_state
    d_in_proj = 2 * d_inner + 2 * ngroups * d_state + nheads
    d_mlp = max(0, (d_in_proj - 2 * d_ssm - 2 * ngroups * d_state - nheads) // 2)

    flops = 0.0
    # in_proj
    flops += seqlen * d_model * d_in_proj
    # conv1d
    flops += seqlen * d_conv * conv_dim
    # activation (SiLU)
    flops += seqlen * conv_dim
    # split + SSM scan (rough)
    flops += seqlen * d_state * nheads * headdim * 2
    # RMSNorm
    flops += seqlen * d_ssm * 2
    # gate + mlp
    if d_mlp > 0:
        flops += seqlen * d_mlp * 3
    # out_proj
    flops += seqlen * d_inner * d_model
    return flops


def estimate_flops_gat(in_channels: int, hidden_channels: int, heads: int,
                        num_nodes: int, num_edges: int) -> float:
    """Estimate GATConv forward FLOPs."""
    out_per_head = hidden_channels // heads
    # Linear projection + attention
    flops = num_nodes * in_channels * hidden_channels  # linear
    flops += num_edges * out_per_head * 2  # message passing (rough)
    flops += num_nodes * hidden_channels  # aggregation
    return flops


def estimate_flops_global_attn(in_channels: int, anchor_num: int, attn_heads: int,
                                num_nodes: int) -> float:
    """Estimate global anchor-attention forward FLOPs."""
    # Q * K^T: num_nodes * anchor_num * in_channels
    # softmax + V: num_nodes * anchor_num * in_channels
    flops = 2.0 * num_nodes * anchor_num * in_channels
    # output projection
    flops += num_nodes * in_channels * in_channels
    return flops


def compute_model_stats(
    model: nn.Module,
    num_nodes: int = 5000,
    num_edges: Optional[int] = None,
    in_channels: int = 1536,
    d_model: int = 256,
    num_classes: int = 2,
    d_state: int = 128,
    d_conv: int = 4,
    expand: int = 2,
    headdim: int = 64,
    ngroups: int = 1,
    estimator_hidden: int = 256,
    estimator_heads: int = 4,
    estimator_anchor_num: int = 128,
    estimator_anchor_attn_heads: int = 4,
    classifier_dropout: float = 0.0,
    bidirectional: bool = True,
    use_gat: bool = True,
    use_global_attn: bool = True,
    use_governor: bool = True,
) -> Dict[str, Any]:
    """Compute model statistics.

    Args:
        num_nodes: representative node count used for FLOP estimation.
        num_edges: representative edge count; defaults to ``num_nodes * 8``.

    Returns:
        dict with params, flops, mac, and formatted strings
    """
    if num_edges is None:
        num_edges = num_nodes * 8  # Default average degree is eight.

    # ---- Params ----
    total_params = count_parameters(model, trainable_only=True)

    # ---- FLOPs ----
    flops = 0.0

    # Structural Signal Estimator
    if use_gat:
        flops += estimate_flops_gat(
            in_channels, estimator_hidden, estimator_heads, num_nodes, num_edges
        )
    if use_global_attn:
        flops += estimate_flops_global_attn(
            in_channels, estimator_anchor_num, estimator_anchor_attn_heads, num_nodes
        )

    # Input projection (if needed)
    if in_channels != d_model:
        flops += num_nodes * in_channels * d_model  # Linear

    # Mamba2 (bi-directional)
    n_directions = 2 if bidirectional else 1
    for _ in range(n_directions):
        flops += estimate_flops_mamba2(
            d_model, d_state, d_conv, expand, headdim, ngroups, num_nodes
        )

    # Governor modulation
    if use_governor:
        flops += num_nodes * 3  # exp + clamp + multiply

    # Pooling (weighted sum)
    flops += num_nodes * d_model  # weighted sum

    # Classifier
    flops += d_model * num_classes  # Linear
    if classifier_dropout > 0:
        flops += d_model  # dropout (trivial)

    # ---- MAC (Memory Access Cost) ----
    # Approximate forward-pass memory reads and writes in bytes.
    # Weight reads + Activation reads/writes
    mac_bytes = 0.0
    # Weight bytes (fp32 = 4 bytes per param, read once per forward)
    mac_bytes += total_params * 4
    # Input features (read once)
    mac_bytes += num_nodes * in_channels * 4
    # Intermediate activations (rough: read + write for each major op)
    mac_bytes += num_nodes * d_model * 4 * 8  # rough: ~8x d_model activations r/w
    mac_bytes += num_nodes * estimator_hidden * 4 * 3  # Estimator activations

    # ---- Format ----
    return {
        "params": total_params,
        "params_fmt": _fmt_value(total_params),
        "flops_estimate": flops,
        "flops_fmt": _fmt_value(flops),
        "flops_note": f"Forward-pass estimate based on N={num_nodes}, E={num_edges}",
        "mac_bytes": mac_bytes,
        "mac_fmt": _fmt_value(mac_bytes) + "B",
        "num_nodes_for_estimate": num_nodes,
        "num_edges_for_estimate": num_edges,
    }


def compute_and_log_model_stats(
    model: nn.Module,
    config: Any,
    num_nodes: int = 5000,
) -> Dict[str, Any]:
    """Read model parameters from config and compute statistics."""
    mamba_cfg = getattr(config.model, "mamba", None)
    estimator_cfg = getattr(config.model, "estimator", None)
    ablation = dict(getattr(config, "ablation", {}) or {})

    d_model = int(getattr(config.model, "d_model", 256))
    num_classes = int(getattr(config.data, "num_classes", 2))
    in_channels = 1536  # UNI2 default; could be read from config

    # Mamba params
    d_state = int(mamba_cfg.d_state) if mamba_cfg else 128
    d_conv = int(mamba_cfg.d_conv) if mamba_cfg else 4
    expand = int(mamba_cfg.expand) if mamba_cfg else 2
    headdim = int(mamba_cfg.headdim) if mamba_cfg else 64
    ngroups = int(mamba_cfg.ngroups) if mamba_cfg else 1

    # Structural Signal Estimator parameters
    estimator_hidden = int(estimator_cfg.hidden_channels) if estimator_cfg else 256
    estimator_heads = int(estimator_cfg.heads) if estimator_cfg else 4
    estimator_anchor_num = int(estimator_cfg.anchor_num) if estimator_cfg else 128
    estimator_anchor_attn_heads = int(estimator_cfg.anchor_attn_heads) if estimator_cfg else 4

    # Ablation
    use_gat = not bool(ablation.get("disable_gat", False))
    use_global_attn = not bool(ablation.get("disable_attn", False))
    use_governor = not bool(ablation.get("disable_governor", False))
    bidirectional = not bool(ablation.get("disable_bidirectional", False))

    return compute_model_stats(
        model=model,
        num_nodes=num_nodes,
        in_channels=in_channels,
        d_model=d_model,
        num_classes=num_classes,
        d_state=d_state,
        d_conv=d_conv,
        expand=expand,
        headdim=headdim,
        ngroups=ngroups,
        estimator_hidden=estimator_hidden,
        estimator_heads=estimator_heads,
        estimator_anchor_num=estimator_anchor_num,
        estimator_anchor_attn_heads=estimator_anchor_attn_heads,
        classifier_dropout=float(getattr(config.model, "classifier_dropout", 0.0)),
        bidirectional=bidirectional,
        use_gat=use_gat,
        use_global_attn=use_global_attn,
        use_governor=use_governor,
    )
