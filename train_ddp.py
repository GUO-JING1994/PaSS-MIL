#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Distributed PaSS-MIL training entry point driven by YAML configuration."""

from __future__ import annotations

import sys

from core.runner import run_training_main


if __name__ == "__main__":
    run_training_main(["--enable-ddp", *sys.argv[1:]])
