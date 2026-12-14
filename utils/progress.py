#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Terminal-aware progress reporting for interactive and file-log execution."""

from __future__ import annotations

import os
import sys
import time
from typing import Any, Iterator, Optional, TypeVar

T = TypeVar("T")


def is_tty() -> bool:
    """Return whether stdout is attached to an interactive terminal."""
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


def is_logging_to_file() -> bool:
    """Return whether the current process should use file-log output."""
    if os.environ.get("PASSMIL_LOG_TO_FILE", "") == "1":
        return True
    return not is_tty()


def safe_progress(
    iterable: Any,
    desc: str = "",
    total: Optional[int] = None,
    leave: bool = False,
    disable: bool = False,
    file_mode_interval: int = 50,
) -> Iterator[T]:
    """Use tqdm in a terminal and periodic counts in a file log.

    Args:
        iterable: source iterable.
        total: item count when ``iterable`` has no ``__len__``.
        file_mode_interval: number of items between file-log updates.
    """
    if total is None:
        try:
            total = len(iterable)
        except TypeError:
            total = 0

    if disable or (total is not None and total == 0):
        yield from iterable
        return

    if is_tty():
        from tqdm import tqdm

        yield from tqdm(iterable, desc=desc, total=total, leave=leave, ncols=100, mininterval=0.5)
        return

    # File logs must remain readable without terminal carriage-return updates.
    t0 = time.time()
    for i, item in enumerate(iterable):
        yield item
        if (i + 1) % file_mode_interval == 0 or (i + 1) == total:
            elapsed = time.time() - t0
            speed = (i + 1) / elapsed if elapsed > 0 else 0
            print(
                f"  [{desc}] {i + 1}/{total} ({100 * (i + 1) / total:.0f}%) "
                f"speed={speed:.1f}/s elapsed={elapsed:.0f}s",
                flush=True,
            )


def should_show_detail(limit: int = 0) -> bool:
    """Return whether verbose outputs such as confusion matrices should be shown."""
    if limit <= 0 and is_tty():
        return True
    if limit > 0:
        return True
    return False
