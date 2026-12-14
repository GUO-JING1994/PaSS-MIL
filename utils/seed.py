#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Random-seed and reproducibility configuration."""

from __future__ import annotations

import os
import random
from typing import Any, Dict

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = True, warn_only: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch with explicit deterministic controls.

    The setting is applied on every call so a later non-deterministic run does
    not inherit global PyTorch state from an earlier deterministic experiment.
    """
    seed = int(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("TRITON_CACHE_AUTOTUNING", "1")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = bool(deterministic)

    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False

    try:
        torch.set_float32_matmul_precision("highest")
    except Exception:
        pass

    torch.use_deterministic_algorithms(bool(deterministic), warn_only=bool(warn_only))


def get_reproducibility_state() -> Dict[str, Any]:
    deterministic_enabled = False
    if hasattr(torch, "are_deterministic_algorithms_enabled"):
        deterministic_enabled = bool(torch.are_deterministic_algorithms_enabled())

    return {
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "triton_cache_autotuning": os.environ.get("TRITON_CACHE_AUTOTUNING"),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "deterministic_algorithms": deterministic_enabled,
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cuda_matmul_allow_tf32": bool(
            getattr(getattr(torch.backends, "cuda", object()), "matmul", object()).allow_tf32
        )
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul")
        else None,
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
    }
