#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Aggregation of modulation statistics."""

from __future__ import annotations

from typing import Any, Dict


def make_modulation_accumulator() -> Dict[str, float]:
    return {
        "sum": 0.0,
        "count": 0.0,
        "min": float("inf"),
        "max": float("-inf"),
        "clamp_min_count": 0.0,
        "clamp_max_count": 0.0,
    }


def update_modulation_accumulator(acc: Dict[str, float], stats: Dict[str, Any] | None) -> None:
    if not isinstance(stats, dict):
        return

    count = float(stats.get("count", 0.0) or 0.0)
    if count <= 0:
        return

    mean = float(stats.get("mean", 0.0))
    min_val = float(stats.get("min", mean))
    max_val = float(stats.get("max", mean))
    clamp_min_count = float(stats.get("clamp_min_count", 0.0) or 0.0)
    clamp_max_count = float(stats.get("clamp_max_count", 0.0) or 0.0)

    acc["sum"] += mean * count
    acc["count"] += count
    acc["min"] = min(acc["min"], min_val)
    acc["max"] = max(acc["max"], max_val)
    acc["clamp_min_count"] += clamp_min_count
    acc["clamp_max_count"] += clamp_max_count


def collect_modulation_stats_from_outputs(outputs: Dict[str, Any], acc: Dict[str, float]) -> None:
    update_modulation_accumulator(acc, outputs.get("modulation_fwd_stats"))
    update_modulation_accumulator(acc, outputs.get("modulation_bwd_stats"))


def finalize_modulation_stats(
    mod_sum: float,
    mod_count: float,
    mod_min: float,
    mod_max: float,
    clamp_min_count: float,
    clamp_max_count: float,
) -> Dict[str, float]:
    if mod_count <= 0:
        return {
            "mean": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "clamp_min_ratio": float("nan"),
            "clamp_max_ratio": float("nan"),
        }

    return {
        "mean": mod_sum / mod_count,
        "min": mod_min,
        "max": mod_max,
        "clamp_min_ratio": clamp_min_count / mod_count,
        "clamp_max_ratio": clamp_max_count / mod_count,
    }
