#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Structural Signal Estimator built from a region graph and slide anchors.

The estimator operates in graph/node order. A sparse kNN graph over WSI patch
coordinates provides region-level context through GAT, while cross-attention
from every patch to a small anchor set provides slide-level context. The
sigmoid output ``s_i`` has shape ``[N, 1]`` and is later reordered with the
same permutation as the patch features before it modulates Mamba time steps.
It is deliberately not an MIL attention weight.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Dict, Optional

import torch
from torch import Tensor, nn
from torch.utils import checkpoint as torch_checkpoint
from torch_geometric.nn import GATConv


class StructuralSignalEstimator(nn.Module):
    """Estimate one structural signal per patch in graph/node order.

    Args:
        x: Patch features with shape ``[N, D]``.
        edge_index: Directed region-level kNN edges with shape ``[2, E]``.
        anchor_idx: Cached graph-order patch indices used to form the
            slide-level anchor set for ``cluster_medoid`` and ``random_patch``.

    Returns:
        A sigmoid structural signal ``s_i`` with shape ``[N, 1]``. The caller
        owns sequence reordering so signal-feature alignment stays explicit.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        heads: int = 4,
        anchor_num: int = 128,
        anchor_attn_heads: int = 4,
        gat_dropout: float = 0.0,
        attn_dropout: float = 0.0,
        attn_chunk_size: Optional[int] = 4096,
        add_self_loops: bool = False,
        use_local_gat: bool = True,
        use_global_attn: bool = True,
        anchor_mode: str = "cluster_medoid",
        score_bias_init: Optional[float] = None,
        score_centering: bool = False,
        score_center_target_mean: float = 0.5,
        score_temperature: float = 1.0,
    ) -> None:
        super().__init__()

        if in_channels <= 0 or hidden_channels <= 0:
            raise ValueError("in_channels and hidden_channels must be positive.")
        if heads <= 0 or hidden_channels % heads != 0:
            raise ValueError("heads must be positive and divide hidden_channels.")
        if anchor_num <= 0:
            raise ValueError("anchor_num must be positive.")
        if anchor_attn_heads <= 0 or in_channels % anchor_attn_heads != 0:
            raise ValueError("anchor_attn_heads must be positive and divide in_channels.")
        if attn_chunk_size is not None and attn_chunk_size <= 0:
            raise ValueError("attn_chunk_size must be None or a positive integer.")
        anchor_mode = str(anchor_mode).strip().lower()
        if anchor_mode not in {"none", "cluster_medoid", "random", "random_patch", "centroid"}:
            raise ValueError("anchor_mode must be none, cluster_medoid, random, random_patch, or centroid.")

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.heads = heads
        self.anchor_num = anchor_num
        self.anchor_mode = anchor_mode
        self.attn_chunk_size = attn_chunk_size
        self.use_local_gat = bool(use_local_gat)
        self.use_global_attn = bool(use_global_attn) and anchor_mode != "none"
        self._centroid_cache: Dict[str, Tensor] = {}
        self.score_bias_init = None if score_bias_init is None else float(score_bias_init)
        self.score_centering = bool(score_centering)
        self.score_center_target_mean = float(score_center_target_mean)
        self.score_temperature = float(score_temperature)
        if not 0.0 < self.score_center_target_mean < 1.0:
            raise ValueError("score_center_target_mean must be in (0, 1).")
        if self.score_temperature <= 0.0:
            raise ValueError("score_temperature must be positive.")

        self.gat = None
        if self.use_local_gat:
            self.gat = GATConv(
                in_channels=in_channels,
                out_channels=hidden_channels // heads,
                heads=heads,
                concat=True,
                dropout=gat_dropout,
                add_self_loops=add_self_loops,
                bias=True,
            )

        self.anchors = None
        self.global_attn = None
        if self.use_global_attn:
            if anchor_mode == "random":
                self.anchors = nn.Parameter(torch.empty(anchor_num, in_channels))
            self.global_attn = nn.MultiheadAttention(
                embed_dim=in_channels,
                num_heads=anchor_attn_heads,
                dropout=attn_dropout,
                batch_first=True,
            )

        self.global_proj = nn.Linear(in_channels, hidden_channels, bias=False) if hidden_channels != in_channels else nn.Identity()
        self.layer_norm = nn.LayerNorm(hidden_channels)
        self.score_head = nn.Linear(hidden_channels, 1)
        self.sigmoid = nn.Sigmoid()
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        if isinstance(self.anchors, nn.Parameter):
            nn.init.xavier_uniform_(self.anchors)
        if isinstance(self.global_proj, nn.Linear):
            nn.init.xavier_uniform_(self.global_proj.weight)
        nn.init.xavier_uniform_(self.score_head.weight)
        if self.score_bias_init is None:
            nn.init.zeros_(self.score_head.bias)
        else:
            nn.init.constant_(self.score_head.bias, self.score_bias_init)
        nn.init.ones_(self.layer_norm.weight)
        nn.init.zeros_(self.layer_norm.bias)

    @staticmethod
    def _validate_inputs(x: Tensor, edge_index: Tensor, batch: Optional[Tensor]) -> None:
        if x.dim() != 2:
            raise ValueError(f"x must have shape [N, D], got {x.dim()} dimensions.")
        if edge_index.dim() != 2 or edge_index.size(0) != 2:
            raise ValueError("edge_index must have shape [2, E].")
        if edge_index.dtype != torch.long:
            raise TypeError("edge_index must use torch.long indices.")
        if batch is not None:
            if batch.dim() != 1:
                raise ValueError("batch must be a one-dimensional tensor.")
            if batch.numel() != x.size(0):
                raise ValueError("batch length must equal the number of nodes.")

    def _attn_forward(self, query: Tensor, key_value: Tensor) -> Tensor:
        if self.global_attn is None:
            raise RuntimeError("global_attn is disabled; _attn_forward must not be called.")
        context = nullcontext()
        if query.is_cuda and torch.are_deterministic_algorithms_enabled():
            if hasattr(torch.nn, "attention") and hasattr(torch.nn.attention, "sdpa_kernel"):
                context = torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
            elif hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "sdp_kernel"):
                context = torch.backends.cuda.sdp_kernel(
                    enable_flash=False,
                    enable_math=True,
                    enable_mem_efficient=False,
                    enable_cudnn=False,
                )
        with context:
            out, _ = self.global_attn(query, key_value, key_value, need_weights=False)
        return out

    def _run_attention_with_optional_checkpoint(self, query: Tensor, key_value: Tensor, use_checkpoint: bool) -> Tensor:
        if use_checkpoint and query.requires_grad:
            return torch_checkpoint.checkpoint(self._attn_forward, query, key_value, use_reentrant=False)
        return self._attn_forward(query, key_value)

    def _compute_global_context(
        self,
        x: Tensor,
        use_checkpoint: bool,
        empty_cuda_cache: bool,
        anchor_idx: Optional[Tensor] = None,
        slide_id: Optional[str] = None,
    ) -> Tensor:
        if self.global_attn is None:
            raise RuntimeError("global_attn is disabled; _compute_global_context must not be called.")

        query = x.unsqueeze(0)
        if self.anchor_mode in {"cluster_medoid", "random_patch"}:
            if anchor_idx is None:
                raise ValueError(
                    f"anchor_mode={self.anchor_mode} requires anchor_idx. "
                    "Ensure the PyG sample stores anchor_idx_k{K} and the loader resolves it."
                )
            if anchor_idx.dim() != 1 or anchor_idx.dtype != torch.long:
                raise ValueError("anchor_idx must be a one-dimensional torch.long tensor.")
            if anchor_idx.numel() <= 0:
                raise ValueError("anchor_idx must not be empty.")
            anchors = x[anchor_idx]
        elif self.anchor_mode == "centroid":
            if anchor_idx is None:
                raise ValueError("anchor_mode=centroid requires medoid anchor_idx for K-means initialization.")
            cache_key = str(slide_id or "")
            cached = self._centroid_cache.get(cache_key) if cache_key else None
            if cached is None:
                with torch.no_grad():
                    n_nodes = int(x.size(0))
                    sample_count = min(n_nodes, 2048)
                    sample_idx = torch.div(
                        torch.arange(sample_count, device=x.device, dtype=torch.long) * n_nodes,
                        max(sample_count, 1),
                        rounding_mode="floor",
                    )
                    sample = x[sample_idx].float()
                    centers = x[anchor_idx].float().clone()
                    for _ in range(2):
                        labels = torch.cdist(sample, centers).argmin(dim=1)
                        sums = torch.zeros_like(centers)
                        sums.index_add_(0, labels, sample)
                        counts = torch.bincount(labels, minlength=centers.size(0)).to(centers.dtype).unsqueeze(1)
                        centers = torch.where(counts > 0, sums / counts.clamp_min(1), centers)
                    anchors = centers.to(dtype=x.dtype)
                    if cache_key:
                        self._centroid_cache[cache_key] = anchors.detach().to(device="cpu", dtype=torch.float16)
            else:
                anchors = cached.to(device=x.device, dtype=x.dtype, non_blocking=True)
        else:
            if self.anchors is None:
                raise RuntimeError("learnable anchors are uninitialized; _compute_global_context must not be called.")
            anchors = self.anchors
        if anchors.dtype != x.dtype:
            anchors = anchors.to(dtype=x.dtype)
        key_value = anchors.unsqueeze(0)

        if self.attn_chunk_size is None or x.size(0) <= self.attn_chunk_size:
            return self._run_attention_with_optional_checkpoint(query, key_value, use_checkpoint).squeeze(0)

        chunk_outputs = []
        n_nodes = x.size(0)
        for start in range(0, n_nodes, self.attn_chunk_size):
            end = min(start + self.attn_chunk_size, n_nodes)
            out_chunk = self._run_attention_with_optional_checkpoint(query[:, start:end, :], key_value, use_checkpoint)
            chunk_outputs.append(out_chunk)
            if empty_cuda_cache and torch.cuda.is_available():
                with torch.no_grad():
                    torch.cuda.empty_cache()

        return torch.cat(chunk_outputs, dim=1).squeeze(0)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        batch_size: int = 1,
        batch: Optional[Tensor] = None,
        use_checkpoint: bool = False,
        empty_cuda_cache: bool = False,
        anchor_idx: Optional[Tensor] = None,
        slide_id: Optional[str] = None,
    ) -> Tensor:
        self._validate_inputs(x, edge_index, batch)
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        try:
            h_local = None
            h_global = None

            if self.gat is not None:
                h_local = self.gat(x, edge_index)

            if self.global_attn is not None:
                h_global = self._compute_global_context(
                    x=x,
                    use_checkpoint=use_checkpoint,
                    empty_cuda_cache=empty_cuda_cache,
                    anchor_idx=anchor_idx,
                    slide_id=slide_id,
                )
                h_global = self.global_proj(h_global)

            if h_local is not None and h_global is not None:
                h_fused = self.layer_norm(h_local + h_global)
            elif h_local is not None:
                h_fused = self.layer_norm(h_local)
            elif h_global is not None:
                h_fused = self.layer_norm(h_global)
            else:
                h_fused = self.layer_norm(self.global_proj(x))

            score_logits = self.score_head(h_fused)
            if self.score_centering:
                target_logit = torch.logit(score_logits.new_tensor(self.score_center_target_mean))
                score_logits = (score_logits - score_logits.mean(dim=0, keepdim=True)) * self.score_temperature + target_logit
            return self.sigmoid(score_logits)
        except RuntimeError as exc:
            raise RuntimeError(
                "StructuralSignalEstimator forward failed; check available memory and input shapes."
            ) from exc
