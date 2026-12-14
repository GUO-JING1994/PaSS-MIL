#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Distributed-data-parallel initialization and helpers."""

from __future__ import annotations

import os
from datetime import timedelta
from typing import List, Sequence, Tuple

import torch
import torch.distributed as dist


def is_dist_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def setup_distributed(dist_backend: str, timeout_minutes: int, enable_distributed: bool = False) -> Tuple[bool, int, int, int]:
    if not enable_distributed:
        return False, 0, 1, 0

    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        return False, 0, 1, 0

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    if dist_backend == "auto":
        backend = "nccl" if torch.cuda.is_available() else "gloo"
    else:
        backend = dist_backend

    if backend == "nccl" and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    dist.init_process_group(
        backend=backend,
        init_method="env://",
        timeout=timedelta(minutes=max(timeout_minutes, 1)),
    )
    return True, rank, world_size, local_rank


def cleanup_distributed() -> None:
    if is_dist_initialized():
        dist.destroy_process_group()


def shard_paths_for_rank(paths: Sequence, rank: int, world_size: int) -> List:
    if world_size <= 1:
        return list(paths)
    return list(paths[rank::world_size])
