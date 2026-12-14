#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Load one graph-order WSI bag and move its tensors to the training device."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import torch

from data.graph_io import load_graph, resolve_anchor_idx
from utils.nvtx import nvtx


def resolve_target_label(
    path: Path,
    data_label: int,
    label_map: Dict[str, int],
    label_source: str,
) -> int:
    if label_source == "csv":
        if path.stem not in label_map:
            raise KeyError(f"CSV label not found for {path.stem}")
        return int(label_map[path.stem])

    if label_source == "pt":
        return int(data_label)

    raise ValueError(f"Unsupported label_source: {label_source}")


def move_data_to_device(
    path: Path,
    label_map: Dict[str, int],
    label_source: str,
    max_nodes: int,
    device: torch.device,
    task_type: str = "classification",
    survival_time_map: Dict[str, float] | None = None,
    survival_censorship_map: Dict[str, float] | None = None,
    scan_mode: str | None = None,
    anchor_mode: str | None = None,
    anchor_num: int | None = None,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Any,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Load a bag without altering graph or scan order.

    Returns ``(x, edge_index, mamba_idx, target, data, event_time,
    censorship, anchor_idx, coords)``. ``x`` and ``coords`` follow graph/node
    order; ``mamba_idx`` is the graph-order-to-scan permutation consumed by
    PaSS-MIL. Index tensors remain ``torch.long`` while feature/coordinate
    tensors are placed on ``device`` with non-blocking transfers when possible.
    """
    with nvtx.annotate("load graph"):
        data, data_label, _ = load_graph(
            path,
            label_map=label_map,
            max_nodes=max_nodes,
            scan_mode=scan_mode,
        )

    with nvtx.annotate("resolve target label"):
        target_label = resolve_target_label(
            path=path,
            data_label=data_label,
            label_map=label_map,
            label_source=label_source,
        )

    x = data.x.to(device, non_blocking=True)
    edge_index = data.edge_index.to(device, non_blocking=True)
    mamba_idx = data.mamba_idx.to(device, non_blocking=True)
    coords = None
    if hasattr(data, "pos") and data.pos is not None:
        coords = data.pos.to(device, non_blocking=True).to(dtype=x.dtype)
    anchor_idx = None
    if anchor_num is not None:
        resolved_anchor_idx = resolve_anchor_idx(
            data=data,
            anchor_mode=anchor_mode,
            anchor_num=int(anchor_num),
            path=path,
        )
        if resolved_anchor_idx is not None:
            anchor_idx = resolved_anchor_idx.to(device, non_blocking=True)
    target = torch.tensor([target_label], dtype=torch.long, device=device)

    task_norm = str(task_type).strip().lower()
    if task_norm == "survival":
        if survival_time_map is None or survival_censorship_map is None:
            raise ValueError("survival_time_map and survival_censorship_map are required for survival task.")
        if path.stem not in survival_time_map or path.stem not in survival_censorship_map:
            raise KeyError(f"Survival info not found for {path.stem}")
        event_time = torch.tensor([survival_time_map[path.stem]], dtype=torch.float32, device=device)
        censorship = torch.tensor([survival_censorship_map[path.stem]], dtype=torch.float32, device=device)
        return x, edge_index, mamba_idx, target, data, event_time, censorship, anchor_idx, coords

    return x, edge_index, mamba_idx, target, data, None, None, anchor_idx, coords
