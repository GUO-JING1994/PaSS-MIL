#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Graph sample I/O that preserves graph-order and scan-order contracts.

Stored PyG samples keep patch features and coordinates in graph/node order.
``mamba_idx`` is a permutation into the requested scan order, so callers must
apply it to every token-aligned quantity together. Truncation is performed in
that scan order and then reindexes the region-level graph consistently.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple
import hashlib
import os
import warnings

import torch
from torch_geometric.data import Data


SCAN_MODE_ATTRS = {
    "hilbert": "scan_idx_hilbert",
    "raster_lr": "scan_idx_raster_lr",
    "raster_tb": "scan_idx_raster_tb",
    "zigzag": "scan_idx_zigzag",
    "snake": "scan_idx_snake",
}
RANDOM_SCAN_MODES = {"random", "rand", "random_path"}

ANCHOR_MODES = {"none", "cluster_medoid", "random", "random_patch", "centroid"}


def _normalize_scan_mode(scan_mode: Optional[str]) -> str:
    if scan_mode is None:
        return ""
    return str(scan_mode).strip().lower()


def _normalize_anchor_mode(anchor_mode: Optional[str]) -> str:
    if anchor_mode is None:
        return "none"
    mode = str(anchor_mode).strip().lower()
    if mode in {"", "default"}:
        return "none"
    return mode


def _anchor_attr(anchor_num: int) -> str:
    return f"anchor_idx_k{int(anchor_num)}"


def _anchor_num_from_attr(attr: str) -> int:
    try:
        return int(str(attr).rsplit("k", 1)[1])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"Invalid anchor attribute name: {attr}") from exc


def _evenly_spaced_anchor_idx(n_nodes: int, anchor_num: int) -> torch.Tensor:
    """Deterministic real-patch fallback used only after max_nodes truncation."""
    n_nodes = int(n_nodes)
    if n_nodes <= 0:
        return torch.empty(0, dtype=torch.long)
    k_eff = min(int(anchor_num), n_nodes)
    if k_eff <= 0:
        return torch.empty(0, dtype=torch.long)
    return torch.div(
        torch.arange(k_eff, dtype=torch.long) * n_nodes,
        k_eff,
        rounding_mode="floor",
    )


def resolve_anchor_idx(
    data: Data,
    anchor_mode: Optional[str],
    anchor_num: int,
    path: Optional[Path] = None,
) -> Optional[torch.Tensor]:
    """
    Resolve real-patch anchors from Data.

    Returns None for modes that should use the model's learnable/random anchors.
    Raises a clear error for cluster_medoid if the requested preprocessed field
    is missing or invalid.
    """
    mode = _normalize_anchor_mode(anchor_mode)
    if mode not in ANCHOR_MODES:
        raise ValueError(f"Unsupported anchor_mode '{mode}'. Expected one of {sorted(ANCHOR_MODES)}.")

    if mode in {"none", "random"}:
        return None

    if mode == "random_patch":
        n_nodes = int(data.x.size(0))
        k_eff = min(int(anchor_num), n_nodes)
        source = str(path) if path is not None else "<Data>"
        if k_eff <= 0:
            raise ValueError(f"{source} has no nodes for random real-patch anchors.")
        seed_base = int(getattr(data, "anchor_seed", 2026))
        digest = hashlib.sha256(f"{seed_base}|{source}|{n_nodes}|{k_eff}".encode("utf-8")).hexdigest()
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(digest[:16], 16) % (2**63 - 1))
        return torch.randperm(n_nodes, generator=generator, dtype=torch.long)[:k_eff]

    attr = _anchor_attr(anchor_num)
    source = str(path) if path is not None else "<Data>"
    if not hasattr(data, attr) or getattr(data, attr) is None:
        available = sorted(k for k in data.keys() if str(k).startswith("anchor_idx_k"))
        raise KeyError(
            f"{source} missing required {attr} for anchor_mode={mode}. "
            f"Available anchor fields: {available or 'none'}. "
            "Re-run preprocessing/h5_to_pyg.py with --anchor_mode cluster_medoid and matching --anchor_nums."
        )

    idx = getattr(data, attr).long().view(-1)
    if idx.numel() == 0:
        raise ValueError(f"{source} has empty {attr}; cannot use {mode} anchors.")

    n_nodes = int(data.x.size(0))
    invalid = (idx < 0) | (idx >= n_nodes)
    if bool(invalid.any().item()):
        bad = idx[invalid][:8].tolist()
        raise ValueError(
            f"{source} has invalid {attr} values outside [0, {n_nodes}): {bad}"
        )
    return idx


def _random_scan_seed() -> int:
    raw = os.environ.get("PASSMIL_RANDOM_SCAN_SEED", "2026")
    try:
        return int(raw)
    except ValueError:
        warnings.warn(
            f"Invalid PASSMIL_RANDOM_SCAN_SEED={raw!r}; falling back to 2026.",
            RuntimeWarning,
        )
        return 2026


def _deterministic_random_scan_idx(n_nodes: int, source: str, seed: int | None = None) -> torch.Tensor:
    seed_value = _random_scan_seed() if seed is None else int(seed)
    digest = hashlib.sha256(f"scan_random|{seed_value}|{source}|{n_nodes}".encode("utf-8")).hexdigest()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(digest[:16], 16) % (2**63 - 1))
    return torch.randperm(int(n_nodes), generator=generator, dtype=torch.long)


def _resolve_scan_idx(data: Data, scan_mode: Optional[str], source: Optional[str] = None) -> torch.Tensor:
    n_nodes = int(data.x.size(0))
    mode = _normalize_scan_mode(scan_mode)
    source_key = str(source or getattr(data, "slide_id", "<unknown>"))

    if mode in {"", "auto", "default", "mamba"}:
        if hasattr(data, "mamba_idx") and data.mamba_idx is not None:
            idx = data.mamba_idx
        else:
            idx = torch.arange(n_nodes, dtype=torch.long)
    elif mode in RANDOM_SCAN_MODES:
        idx = _deterministic_random_scan_idx(n_nodes=n_nodes, source=source_key)
    elif mode in SCAN_MODE_ATTRS:
        attr = SCAN_MODE_ATTRS[mode]
        if hasattr(data, attr) and getattr(data, attr) is not None:
            idx = getattr(data, attr)
        elif mode == "hilbert" and hasattr(data, "mamba_idx") and data.mamba_idx is not None:
            idx = data.mamba_idx
        elif hasattr(data, "mamba_idx") and data.mamba_idx is not None:
            warnings.warn(
                f"scan_mode '{mode}' not found in data; falling back to mamba_idx.",
                RuntimeWarning,
            )
            idx = data.mamba_idx
        else:
            warnings.warn(
                f"scan_mode '{mode}' not found in data; falling back to identity order.",
                RuntimeWarning,
            )
            idx = torch.arange(n_nodes, dtype=torch.long)
    else:
        warnings.warn(
            f"Unsupported scan_mode '{mode}'; falling back to mamba_idx.",
            RuntimeWarning,
        )
        if hasattr(data, "mamba_idx") and data.mamba_idx is not None:
            idx = data.mamba_idx
        else:
            idx = torch.arange(n_nodes, dtype=torch.long)

    idx = idx.long()
    if idx.numel() != n_nodes:
        raise ValueError(
            f"scan index length mismatch: mode={mode}, expected={n_nodes}, got={idx.numel()}"
        )
    return idx


def safe_torch_load(path: Path, map_location: str = "cpu") -> Data:
    try:
        obj = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        obj = torch.load(path, map_location=map_location)
    if not isinstance(obj, Data):
        raise TypeError(f"{path} is not a torch_geometric.data.Data object: {type(obj)}")
    return obj


def truncate_graph_by_mamba_order(data: Data, max_nodes: int) -> Data:
    if max_nodes <= 0 or data.x.size(0) <= max_nodes:
        return data

    n_nodes = data.x.size(0)
    if not hasattr(data, "mamba_idx") or data.mamba_idx is None:
        raise ValueError("Data.mamba_idx is required for truncation.")

    mamba_idx = data.mamba_idx.long()
    if mamba_idx.numel() != n_nodes:
        raise ValueError("mamba_idx length mismatch with x.")

    keep_old_ids = mamba_idx[:max_nodes]
    new_x = data.x[keep_old_ids]
    new_mamba_idx = torch.arange(max_nodes, dtype=torch.long)

    mapping = torch.full((n_nodes,), -1, dtype=torch.long)
    mapping[keep_old_ids] = torch.arange(max_nodes, dtype=torch.long)

    src = data.edge_index[0].long()
    dst = data.edge_index[1].long()
    edge_mask = (mapping[src] >= 0) & (mapping[dst] >= 0)
    new_src = mapping[src[edge_mask]]
    new_dst = mapping[dst[edge_mask]]

    if new_src.numel() == 0:
        self_loop = torch.arange(max_nodes, dtype=torch.long)
        new_edge_index = torch.stack([self_loop, self_loop], dim=0)
    else:
        new_edge_index = torch.stack([new_src, new_dst], dim=0)

    new_data = Data(
        x=new_x,
        edge_index=new_edge_index,
        mamba_idx=new_mamba_idx,
        y=data.y if hasattr(data, "y") else None,
    )
    if hasattr(data, "pos") and data.pos is not None:
        new_data.pos = data.pos[keep_old_ids]

    for mode, attr in SCAN_MODE_ATTRS.items():
        if hasattr(data, attr) and getattr(data, attr) is not None:
            old_idx = getattr(data, attr).long().view(-1)
            if old_idx.numel() == n_nodes:
                kept_order = old_idx[mapping[old_idx] >= 0]
                setattr(new_data, attr, mapping[kept_order].long())

    for attr in list(data.keys()):
        attr = str(attr)
        if not attr.startswith("anchor_idx_k"):
            continue
        old_anchor = getattr(data, attr)
        if old_anchor is None:
            continue
        old_anchor = old_anchor.long().view(-1)
        valid_anchor = old_anchor[(old_anchor >= 0) & (old_anchor < n_nodes)]
        kept_anchor = valid_anchor[mapping[valid_anchor] >= 0]
        new_anchor = mapping[kept_anchor].long()
        target_k = _anchor_num_from_attr(attr)
        target_eff = min(target_k, max_nodes)
        if new_anchor.numel() < target_eff:
            fallback = _evenly_spaced_anchor_idx(max_nodes, target_k)
            new_anchor = torch.unique(torch.cat([new_anchor, fallback]), sorted=True)[:target_eff]
        setattr(new_data, attr, new_anchor.long())

    for attr in ("anchor_mode", "anchor_feature_norm", "anchor_seed", "anchor_nums"):
        if hasattr(data, attr):
            setattr(new_data, attr, getattr(data, attr))
    return new_data


def load_graph(
    path: Path,
    label_map: Dict[str, int],
    max_nodes: int,
    scan_mode: Optional[str] = None,
) -> Tuple[Data, int, str]:
    # Reuse CPU-resident graph objects when the optional cache is populated.
    from data.global_cache import get_cached_graph

    cached = get_cached_graph(str(path.parent), path.stem, max_nodes)
    if cached is not None:
        if hasattr(cached, "y") and cached.y is not None:
            label = int(cached.y.view(-1)[0].item())
        else:
            label = int(label_map.get(path.stem, -1))
        return cached, label, path.stem

    # Cache miss: load the CPU graph from disk.
    data = safe_torch_load(path, map_location="cpu")

    if not hasattr(data, "x") or not hasattr(data, "edge_index"):
        raise ValueError(f"{path} missing x/edge_index fields.")

    data.x = data.x.float()
    data.edge_index = data.edge_index.long()

    data.mamba_idx = _resolve_scan_idx(data, scan_mode, source=path.stem)

    if hasattr(data, "y") and data.y is not None:
        label = int(data.y.view(-1)[0].item())
    else:
        if path.stem not in label_map:
            raise KeyError(f"Label not found for {path.stem}")
        label = int(label_map[path.stem])
        data.y = torch.tensor([label], dtype=torch.long)

    data = truncate_graph_by_mamba_order(data, max_nodes=max_nodes)
    return data, label, path.stem
