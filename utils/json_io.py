#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""JSON serialization helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


def write_json_safely(path: Path, payload: Dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
    except OSError as exc:
        print(f"[Warning] Failed to write JSON: {path} ({exc})")
