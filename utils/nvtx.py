#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""NVTX compatibility layer that degrades to a no-op when unavailable."""

from __future__ import annotations


class _DummyAnnotate:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def __call__(self, func):
        return func


class _DummyNvtx:
    def annotate(self, *_args, **_kwargs):
        return _DummyAnnotate()


try:
    import nvtx as nvtx  # type: ignore
except Exception:
    nvtx = _DummyNvtx()
