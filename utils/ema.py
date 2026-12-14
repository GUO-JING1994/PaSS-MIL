#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""EMA utilities for model parameters."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Iterable, Tuple

import torch


def _unwrap_model(model: Any) -> Any:
    return model.module if hasattr(model, "module") else model


def _iter_named_params(model: Any) -> Iterable[Tuple[str, torch.nn.Parameter]]:
    base = _unwrap_model(model)
    for name, param in base.named_parameters():
        if param.requires_grad:
            yield name, param


class ModelEMA:
    def __init__(
        self,
        model: Any,
        decay: float = 0.9999,
        update_every: int = 1,
        start_step: int = 0,
        store_fp32: bool = True,
    ) -> None:
        self.decay = float(decay)
        self.update_every = max(int(update_every), 1)
        self.start_step = max(int(start_step), 0)
        self.store_fp32 = bool(store_fp32)
        self.num_updates = 0
        self.shadow: Dict[str, torch.Tensor] = {}
        self._backup: Dict[str, torch.Tensor] = {}

        for name, param in _iter_named_params(model):
            data = param.detach()
            if self.store_fp32:
                data = data.float()
            self.shadow[name] = data.clone()

    def update(self, model: Any) -> None:
        self.num_updates += 1
        if self.num_updates <= self.start_step:
            return
        if (self.num_updates - self.start_step) % self.update_every != 0:
            return

        decay = self.decay
        for name, param in _iter_named_params(model):
            if name not in self.shadow:
                continue
            data = param.detach()
            if self.store_fp32:
                data = data.float()
            self.shadow[name].mul_(decay).add_(data, alpha=1.0 - decay)

    def copy_to(self, model: Any) -> None:
        for name, param in _iter_named_params(model):
            if name not in self.shadow:
                continue
            param.data.copy_(self.shadow[name].to(device=param.device, dtype=param.dtype))

    def store(self, model: Any) -> None:
        self._backup = {}
        for name, param in _iter_named_params(model):
            self._backup[name] = param.detach().clone()

    def restore(self, model: Any) -> None:
        if not self._backup:
            return
        for name, param in _iter_named_params(model):
            if name in self._backup:
                param.data.copy_(self._backup[name])
        self._backup = {}

    @contextmanager
    def apply_to(self, model: Any):
        self.store(model)
        self.copy_to(model)
        try:
            yield
        finally:
            self.restore(model)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "decay": self.decay,
            "update_every": self.update_every,
            "start_step": self.start_step,
            "store_fp32": self.store_fp32,
            "num_updates": int(self.num_updates),
            "shadow": self.shadow,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.update_every = int(state.get("update_every", self.update_every))
        self.start_step = int(state.get("start_step", self.start_step))
        self.store_fp32 = bool(state.get("store_fp32", self.store_fp32))
        self.num_updates = int(state.get("num_updates", 0))
        shadow = state.get("shadow", {})
        if isinstance(shadow, dict):
            self.shadow = shadow


def build_ema(config: Any, model: Any) -> ModelEMA | None:
    cfg = dict(getattr(config.train, "ema", {}) or {})
    if not bool(cfg.get("enabled", False)):
        return None
    decay = float(cfg.get("decay", 0.9999))
    update_every = int(cfg.get("update_every", 1))
    start_step = int(cfg.get("start_step", 0))
    store_fp32 = bool(cfg.get("store_fp32", True))
    return ModelEMA(
        model=model,
        decay=decay,
        update_every=update_every,
        start_step=start_step,
        store_fp32=store_fp32,
    )
