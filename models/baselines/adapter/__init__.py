#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""MIL model adapters with a shared dictionary output contract.

External baselines keep their original forward and backward implementations.
The adapter only normalizes their tuple outputs so that every model exposes at
least ``logits`` and ``s_i`` to the common training and evaluation loops.
"""

from .mil_adapter import MILAdapter

__all__ = ["MILAdapter"]
