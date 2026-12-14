#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""One training epoch with DDP reduction, accumulation, and mixed precision.

Each WSI bag is forwarded and differentiated independently. Dividing the
per-bag loss by ``accum_steps`` before backpropagation makes each optimizer
update the mean of the accumulated bag gradients; no attention or loss term is
smoothed across bags. This preserves the single-bag MIL objective while
allowing a larger effective optimization batch.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Sequence

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from utils.progress import safe_progress

from core.batch_ops import move_data_to_device
from core.distributed import is_dist_initialized
from utils.ema import ModelEMA
from utils.metrics import safe_ratio
from utils.modulation import (
    collect_modulation_stats_from_outputs,
    finalize_modulation_stats,
    make_modulation_accumulator,
)
from utils.types import EpochResult, TrainDetail
from utils.nvtx import nvtx
from models.losses import compute_structural_regularization


def compute_grad_norm_l2(parameters: Sequence[torch.nn.Parameter]) -> float:
    grads = [p.grad.detach() for p in parameters if p.grad is not None]
    if not grads:
        return 0.0
    norms = torch.stack([g.norm(2) for g in grads])
    return float(norms.norm(2).item())


def run_train_epoch_ddp(
    model: nn.Module,
    loader: DataLoader,
    label_map: Dict[str, int],
    label_source: str,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    lambda_entropy: float,
    lambda_budget: float,
    lambda_smooth: float,
    budget_rho: float,
    max_nodes: int,
    use_checkpoint: bool,
    grad_clip: float,
    s_i_sparsity_threshold: float,
    rank: int,
    epoch_desc: str,
    task_type: str = "classification",
    survival_time_map: Dict[str, float] | None = None,
    survival_censorship_map: Dict[str, float] | None = None,
    scan_mode: str | None = None,
    ema: ModelEMA | None = None,
    accum_steps: int = 1,
    use_amp: bool = False,
    anchor_mode: str | None = None,
    anchor_num: int | None = None,
) -> TrainDetail:
    model.train(True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # Accumulate independent bag gradients before one optimizer update.
    _accum_steps = max(int(accum_steps), 1)

    # Use a scaler only for CUDA autocast; CPU paths retain their original dtype.
    scaler: torch.amp.GradScaler | None = (
        torch.amp.GradScaler('cuda', enabled=True) if use_amp and device.type == "cuda" else None
    )
    _amp_enabled = scaler is not None

    local_loss_sum = 0.0
    local_cls_sum = 0.0
    local_sparse_sum = 0.0
    local_entropy_sum = 0.0
    local_budget_sum = 0.0
    local_smoothness_sum = 0.0
    local_correct = 0.0
    local_count = 0.0
    local_s_i_sum = 0.0
    local_s_i_sq_sum = 0.0
    local_s_i_count = 0.0
    local_s_i_sparse_count = 0.0
    local_grad_norm_sum = 0.0
    local_grad_norm_count = 0.0

    local_mod = make_modulation_accumulator()
    iterator = safe_progress(loader, desc=epoch_desc, total=len(loader), disable=(rank != 0))

    task_norm = str(task_type).strip().lower()
    is_survival = task_norm == "survival"

    # Start with no residual gradients from an earlier accumulation window.
    optimizer.zero_grad(set_to_none=True)

    num_batches = len(loader)

    for batch_idx, path in enumerate(iterator):
        if not isinstance(path, Path):
            path = Path(path)

        with nvtx.annotate("move data"):
            x, edge_index, mamba_idx, target, _, event_time, censorship, anchor_idx, coords = move_data_to_device(
                path=path,
                label_map=label_map,
                label_source=label_source,
                max_nodes=max_nodes,
                device=device,
                task_type=task_norm,
                survival_time_map=survival_time_map,
                survival_censorship_map=survival_censorship_map,
                scan_mode=scan_mode,
                anchor_mode=anchor_mode,
                anchor_num=anchor_num,
            )

        # Forward pass; PaSS-MIL receives graph-order tensors and mamba_idx together.
        with nvtx.annotate("model forward"):
            with torch.amp.autocast('cuda', enabled=_amp_enabled):
                outputs = model(
                    x=x,
                    edge_index=edge_index,
                    mamba_idx=mamba_idx,
                    coords=coords,
                    anchor_idx=anchor_idx,
                    use_checkpoint=use_checkpoint,
                    empty_cuda_cache=False,
                    slide_id=path.stem,
                )

        collect_modulation_stats_from_outputs(outputs, local_mod)
        logits = outputs["logits"]

        # Classification/survival and structural losses remain bag-local.
        with nvtx.annotate("loss compute"):
            if is_survival:
                if censorship is None:
                    raise ValueError("Missing censorship for survival task.")
                if criterion.__class__.__name__ == "CoxSurvLoss":
                    risks = logits.view(-1)
                    raw_cls_loss = criterion(risks, censorship)
                else:
                    hazards = torch.sigmoid(logits)
                    survival = torch.cumprod(1 - hazards, dim=1)
                    raw_cls_loss = criterion(hazards, survival, target, censorship)
            else:
                raw_cls_loss = criterion(logits.float(), target)
            raw_sparse_loss, entropy_loss, budget_loss, smoothness_loss = compute_structural_regularization(
                outputs["s_i"],
                edge_index=edge_index,
                lambda_entropy=lambda_entropy,
                lambda_budget=lambda_budget,
                lambda_smooth=lambda_smooth,
                budget_rho=budget_rho,
            )
            raw_loss = raw_cls_loss + raw_sparse_loss

        # Record graph-order structural-score statistics per bag.
        s_i = outputs["s_i"].detach().to(torch.float32)
        local_s_i_sum += float(s_i.sum().item())
        local_s_i_sq_sum += float((s_i * s_i).sum().item())
        local_s_i_count += float(s_i.numel())
        local_s_i_sparse_count += float((s_i < s_i_sparsity_threshold).sum().item())

        # Scaling before backward makes an update equal the mean bag gradient.
        scaled_loss = raw_loss / _accum_steps

        with nvtx.annotate("model backward"):
            if _amp_enabled:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

        # Classification accuracy is not defined for survival losses.
        if not is_survival:
            pred = logits.argmax(dim=1)
            local_correct += float((pred == target).sum().item())
        local_count += 1.0

        # Log unscaled losses so history rows remain comparable across accumulation settings.
        local_loss_sum += float(raw_loss.item())
        local_cls_sum += float(raw_cls_loss.item())
        local_sparse_sum += float(raw_sparse_loss.item())
        local_entropy_sum += float(entropy_loss.item())
        local_budget_sum += float(budget_loss.item())
        local_smoothness_sum += float(smoothness_loss.item())

        # Step at the requested boundary and flush the final partial window.
        is_last_batch = (batch_idx + 1) == num_batches
        is_accum_boundary = (batch_idx + 1) % _accum_steps == 0
        should_step = is_accum_boundary or is_last_batch

        if should_step:
            # Unscale before clipping so the threshold remains in true gradient units.
            with nvtx.annotate("grad norm"):
                if _amp_enabled:
                    scaler.unscale_(optimizer)

                if grad_clip > 0:
                    grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item()
                    )
                else:
                    grad_norm = compute_grad_norm_l2(list(model.parameters()))

            local_grad_norm_sum += grad_norm
            local_grad_norm_count += 1.0

            # Apply the accumulated update.
            if _amp_enabled:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            # EMA tracks only committed parameter updates, never partial accumulation states.
            if ema is not None:
                ema.update(model)

            # Begin the next accumulation window from zero gradients.
            optimizer.zero_grad(set_to_none=True)

        # Best-effort interactive progress only; file logging may not expose this method.
        if rank == 0 and local_count > 0:
            try:
                iterator.set_postfix(
                    loss=f"{local_loss_sum / local_count:.4f}",
                    acc=f"{(local_correct / local_count) * 100:.2f}%"
                    if not is_survival
                    else "nan",
                )
            except AttributeError:
                pass  # File-mode progress intentionally has no set_postfix method.

    # Aggregate scalar totals across ranks after all local bags are processed.
    totals = torch.tensor(
        [
            local_loss_sum,
            local_cls_sum,
            local_sparse_sum,
            local_entropy_sum,
            local_budget_sum,
            local_smoothness_sum,
            local_correct,
            local_count,
            local_s_i_sum,
            local_s_i_sq_sum,
            local_s_i_count,
            local_s_i_sparse_count,
            local_grad_norm_sum,
            local_grad_norm_count,
        ],
        dtype=torch.float64,
        device=device,
    )

    if is_dist_initialized():
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)

    mod_scalars = torch.tensor(
        [
            local_mod["sum"],
            local_mod["count"],
            local_mod["clamp_min_count"],
            local_mod["clamp_max_count"],
        ],
        dtype=torch.float64,
        device=device,
    )
    mod_min_tensor = torch.tensor(
        local_mod["min"] if local_mod["count"] > 0 else float("inf"),
        dtype=torch.float64,
        device=device,
    )
    mod_max_tensor = torch.tensor(
        local_mod["max"] if local_mod["count"] > 0 else float("-inf"),
        dtype=torch.float64,
        device=device,
    )
    if is_dist_initialized():
        dist.all_reduce(mod_scalars, op=dist.ReduceOp.SUM)
        dist.all_reduce(mod_min_tensor, op=dist.ReduceOp.MIN)
        dist.all_reduce(mod_max_tensor, op=dist.ReduceOp.MAX)

    module_ref = model.module if isinstance(model, DDP) else model

    # Only native PaSS-MIL exposes alpha; external MIL baselines use the default.
    def _get_alpha(model_obj: nn.Module, attr: str) -> float:
        if hasattr(model_obj, attr):
            return float(getattr(model_obj, attr).learnable_alpha.detach().item())
        # External baselines are wrapped once by MILAdapter.
        if hasattr(model_obj, "wrapped_model") and hasattr(model_obj.wrapped_model, attr):
            return float(getattr(model_obj.wrapped_model, attr).learnable_alpha.detach().item())
        return 0.0

    alpha_tensor = torch.tensor(
        [
            _get_alpha(module_ref, "mamba_fwd"),
            _get_alpha(module_ref, "mamba_bwd"),
        ],
        dtype=torch.float64,
        device=device,
    )
    if is_dist_initialized():
        dist.all_reduce(alpha_tensor, op=dist.ReduceOp.SUM)
        alpha_tensor /= float(dist.get_world_size())

    peak_memory = float(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0.0
    peak_memory_tensor = torch.tensor(peak_memory, dtype=torch.float64, device=device)
    if is_dist_initialized():
        dist.all_reduce(peak_memory_tensor, op=dist.ReduceOp.MAX)

    total_count = max(int(totals[7].item()), 1)
    acc_value = float(totals[6].item()) / total_count if not is_survival else float("nan")
    result = EpochResult(
        loss=float(totals[0].item()) / total_count,
        cls_loss=float(totals[1].item()) / total_count,
        sparse_loss=float(totals[2].item()) / total_count,
        acc=acc_value,
        entropy_loss=float(totals[3].item()) / total_count,
        budget_loss=float(totals[4].item()) / total_count,
        smoothness_loss=float(totals[5].item()) / total_count,
    )

    s_i_count = float(totals[10].item())
    s_i_mean = safe_ratio(float(totals[8].item()), s_i_count, default=0.0)
    s_i_var = max(
        safe_ratio(float(totals[9].item()), s_i_count, default=0.0) - (s_i_mean * s_i_mean), 0.0
    )
    s_i_std = math.sqrt(s_i_var)
    s_i_sparsity = safe_ratio(float(totals[11].item()), s_i_count, default=0.0)

    modulation = finalize_modulation_stats(
        mod_sum=float(mod_scalars[0].item()),
        mod_count=float(mod_scalars[1].item()),
        mod_min=float(mod_min_tensor.item()),
        mod_max=float(mod_max_tensor.item()),
        clamp_min_count=float(mod_scalars[2].item()),
        clamp_max_count=float(mod_scalars[3].item()),
    )

    grad_norm = safe_ratio(float(totals[12].item()), float(totals[13].item()), default=0.0)
    return TrainDetail(
        result=result,
        grad_norm=grad_norm,
        s_i_mean=s_i_mean,
        s_i_std=s_i_std,
        s_i_sparsity=s_i_sparsity,
        alpha_fwd=float(alpha_tensor[0].item()),
        alpha_bwd=float(alpha_tensor[1].item()),
        modulation_mean=float(modulation["mean"]),
        modulation_min=float(modulation["min"]),
        modulation_max=float(modulation["max"]),
        modulation_clamp_min_ratio=float(modulation["clamp_min_ratio"]),
        modulation_clamp_max_ratio=float(modulation["clamp_max_ratio"]),
        memory_peak_bytes=float(peak_memory_tensor.item()),
    )
