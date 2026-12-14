#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Path-only dataset and deterministic DataLoader construction."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler


class PathDataset(Dataset):
    """Store slide graph file paths without loading graph tensors in workers."""

    def __init__(self, paths: Sequence[Path]) -> None:
        self.paths = list(paths)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> Path:
        return self.paths[index]


def collate_single_path(batch: List[Path]) -> Path:
    return batch[0]


class _EpochNoOpSampler:
    """Provide the distributed sampler ``set_epoch`` interface in local runs."""

    def set_epoch(self, _: int) -> None:
        return


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def build_train_loader(
    train_paths: Sequence[Path],
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    rank: int,
    world_size: int,
    prefetch_factor: int = 2,
    persistent_workers: bool = True,
    seed: int = 0,
) -> Tuple[PathDataset, Any, DataLoader]:
    train_dataset = PathDataset(train_paths)
    generator = torch.Generator()
    generator.manual_seed(int(seed) + int(rank))

    # Worker options are shared across distributed and local loaders.
    shared_kwargs: dict = dict(
        collate_fn=collate_single_path,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=_seed_worker,
        generator=generator,
    )
    if num_workers > 0:
        shared_kwargs["prefetch_factor"] = prefetch_factor
        shared_kwargs["persistent_workers"] = persistent_workers

    if world_size > 1:
        train_sampler: Any = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=False,
            seed=int(seed),
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=train_sampler,
            **shared_kwargs,
        )
    else:
        train_sampler = _EpochNoOpSampler()
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            **shared_kwargs,
        )

    return train_dataset, train_sampler, train_loader
