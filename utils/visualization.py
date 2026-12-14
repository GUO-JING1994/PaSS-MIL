#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Structural-signal visualization helpers."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
from torch import nn

from core.batch_ops import move_data_to_device


def select_visualization_paths(
    val_paths: Sequence[Path],
    test_paths: Sequence[Path],
    vis_sample_names: Sequence[str],
    vis_samples_per_epoch: int,
    epoch: int,
    seed: int,
) -> List[Path]:
    pool = list(val_paths) + list(test_paths)
    if not pool or vis_samples_per_epoch <= 0:
        return []

    if vis_sample_names:
        wanted = set(str(x).strip() for x in vis_sample_names if str(x).strip())
        selected = [p for p in pool if p.stem in wanted]
        return selected[:vis_samples_per_epoch]

    rng = random.Random(seed + epoch * 1009)
    k = min(vis_samples_per_epoch, len(pool))
    return rng.sample(pool, k=k)


def visualize_s_i_heatmap(
    coords: torch.Tensor,
    s_i_seq: torch.Tensor,
    mamba_idx: torch.Tensor,
    save_path: Path,
    title: str,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[Warning] matplotlib unavailable, skip heatmap {save_path.name}: {exc}")
        return

    if coords.dim() != 2 or coords.size(1) < 2:
        raise ValueError("coords must be [N,2] or [N,>=2]")

    seq_scores = s_i_seq.detach().to(torch.float32).view(-1)
    idx = mamba_idx.detach().to(torch.long).view(-1)
    graph_scores = torch.zeros_like(seq_scores)
    graph_scores[idx] = seq_scores

    coords_np = coords.detach().cpu().numpy()
    score_np = graph_scores.detach().cpu().numpy()

    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.0, 6.0))
    scatter = ax.scatter(
        coords_np[:, 0],
        coords_np[:, 1],
        c=score_np,
        s=14,
        cmap="magma",
        alpha=0.95,
        linewidths=0.0,
    )
    ax.invert_yaxis()
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("s_i")
    fig.tight_layout()
    fig.savefig(save_path, dpi=220)
    plt.close(fig)


def run_visualization_pass(
    model: nn.Module,
    vis_paths: Sequence[Path],
    label_map: Dict[str, int],
    label_source: str,
    max_nodes: int,
    device: torch.device,
    out_dir: Path,
    epoch: int,
    task_type: str = "classification",
    scan_mode: str | None = None,
    anchor_mode: str | None = None,
    anchor_num: int | None = None,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    if not vis_paths:
        return records

    vis_dir = out_dir / "visualizations"
    model.train(False)

    with torch.no_grad():
        for path in vis_paths:
            try:
                x, edge_index, mamba_idx, target, data, _, _, anchor_idx, coords = move_data_to_device(
                    path=path,
                    label_map=label_map,
                    label_source=label_source,
                    max_nodes=max_nodes,
                    device=device,
                    task_type=task_type,
                    scan_mode=scan_mode,
                    anchor_mode=anchor_mode,
                    anchor_num=anchor_num,
                )
                outputs = model(
                    x=x,
                    edge_index=edge_index,
                    mamba_idx=mamba_idx,
                    coords=coords,
                    anchor_idx=anchor_idx,
                    use_checkpoint=False,
                    empty_cuda_cache=False,
                    slide_id=path.stem,
                )
                pred = int(outputs["logits"].argmax(dim=1).item())
                true_label = int(target.item())

                if not hasattr(data, "pos") or data.pos is None or "s_i_seq" not in outputs:
                    records.append(
                        {
                            "epoch": int(epoch),
                            "slide_id": path.stem,
                            "saved": False,
                            "reason": "missing_pos_or_s_i_seq",
                            "true": true_label,
                            "pred": pred,
                        }
                    )
                    continue

                save_path = vis_dir / f"s_i_heatmap_{path.stem}_epoch{epoch:03d}.png"
                visualize_s_i_heatmap(
                    coords=data.pos,
                    s_i_seq=outputs["s_i_seq"],
                    mamba_idx=data.mamba_idx,
                    save_path=save_path,
                    title=f"s_i heatmap | {path.stem} | epoch {epoch:03d}",
                )
                records.append(
                    {
                        "epoch": int(epoch),
                        "slide_id": path.stem,
                        "saved": True,
                        "path": str(save_path),
                        "true": true_label,
                        "pred": pred,
                    }
                )
            except Exception as exc:
                records.append(
                    {
                        "epoch": int(epoch),
                        "slide_id": path.stem,
                        "saved": False,
                        "reason": f"error: {exc}",
                    }
                )

    return records
