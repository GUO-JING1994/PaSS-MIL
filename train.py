#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Single-process PaSS-MIL training entry point driven by YAML configuration."""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "2026")
os.environ.setdefault("TRITON_CACHE_AUTOTUNING", "1")

from core.runner import run_training_main


if __name__ == "__main__":
    # This launcher clears torchrun variables so the runner uses non-DDP mode.
    os.environ.pop("RANK", None)
    os.environ.pop("WORLD_SIZE", None)
    os.environ.pop("LOCAL_RANK", None)
    run_training_main()
