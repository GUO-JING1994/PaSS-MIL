#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Process-local CPU graph cache for repeated read-only sample access."""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from torch_geometric.data import Data

from data.graph_io import safe_torch_load, truncate_graph_by_mamba_order, _resolve_scan_idx

_LOCK = threading.Lock()
# {(pyg_dir_abs, max_nodes): {slide_id: Data}}
_CACHE: Dict[Tuple[str, int], Dict[str, Data]] = {}

# Cache statistics are kept separately from the graph objects.
_CACHE_HITS: int = 0
_CACHE_MISSES: int = 0


def _normalize_key(pyg_dir: str, max_nodes: int) -> Tuple[str, int]:
    return (os.path.abspath(pyg_dir), int(max_nodes))


def get_cache_stats() -> Dict[str, int]:
    with _LOCK:
        return {"hits": _CACHE_HITS, "misses": _CACHE_MISSES, "entries": sum(len(v) for v in _CACHE.values())}


def preload_directory(
    pyg_dir: str,
    max_nodes: int = 0,
    scan_mode: Optional[str] = None,
    num_threads: int = 8,
    verbose: bool = True,
) -> Dict[str, Data]:
    """Preload all ``.pt`` graphs in a directory; repeated calls are idempotent."""
    key = _normalize_key(pyg_dir, max_nodes)
    with _LOCK:
        if key in _CACHE:
            if verbose:
                print(f"[GlobalCache] cache hit (max_nodes={max_nodes}): {len(_CACHE[key])} graphs", flush=True)
            return _CACHE[key]
        _CACHE[key] = {}

    cache = _CACHE[key]
    pyg_path = Path(pyg_dir)
    pt_files = sorted(pyg_path.glob("*.pt"))
    if not pt_files:
        print(f"[GlobalCache] warning: no .pt files under {pyg_dir}", flush=True)
        return cache

    if verbose:
        print(
            f"[GlobalCache] preloading {len(pt_files)} .pt graphs "
            f"(max_nodes={max_nodes}, workers={num_threads})...",
            flush=True,
        )

    def _load_one(fpath: Path):
        sid = fpath.stem
        if sid in cache:
            return
        try:
            data = safe_torch_load(fpath, map_location="cpu")
            data.x = data.x.float()
            data.edge_index = data.edge_index.long()
            data.mamba_idx = _resolve_scan_idx(data, scan_mode, source=sid)
            if max_nodes > 0 and data.x.size(0) > max_nodes:
                data = truncate_graph_by_mamba_order(data, max_nodes)
            cache[sid] = data
        except Exception as e:
            print(f"[GlobalCache] failed to load {fpath.name}: {e}", flush=True)

    if num_threads > 1 and len(pt_files) > 10:
        from multiprocessing.pool import ThreadPool
        with ThreadPool(num_threads) as pool:
            pool.map(_load_one, pt_files)
    else:
        for fpath in pt_files:
            _load_one(fpath)

    if verbose:
        print(f"[GlobalCache] preload complete: {len(cache)} cached graphs", flush=True)
    return cache


def get_cached_graph(
    pyg_dir: str,
    slide_id: str,
    max_nodes: int = 0,
) -> Optional[Data]:
    """Return a read-only cached graph; ``.to(device)`` creates a device copy."""
    key = _normalize_key(pyg_dir, max_nodes)
    with _LOCK:
        global _CACHE_HITS, _CACHE_MISSES
        cache = _CACHE.get(key)
        if cache is not None and slide_id in cache:
            _CACHE_HITS += 1
            return cache[slide_id]
        _CACHE_MISSES += 1
        return None


def has_cache(pyg_dir: str, max_nodes: int = 0) -> bool:
    key = _normalize_key(pyg_dir, max_nodes)
    with _LOCK:
        return key in _CACHE


def clear_cache(pyg_dir: Optional[str] = None, max_nodes: Optional[int] = None):
    """Clear one cache entry or every entry when no key is supplied."""
    with _LOCK:
        global _CACHE
        if pyg_dir is None and max_nodes is None:
            _CACHE.clear()
        elif pyg_dir is not None and max_nodes is not None:
            key = _normalize_key(pyg_dir, max_nodes)
            _CACHE.pop(key, None)
        elif pyg_dir is not None:
            abs_dir = os.path.abspath(pyg_dir)
            keys_to_del = [k for k in _CACHE if k[0] == abs_dir]
            for k in keys_to_del:
                del _CACHE[k]
