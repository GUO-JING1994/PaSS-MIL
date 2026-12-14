#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Optimizer and learning-rate scheduler construction."""

from __future__ import annotations

from itertools import chain
from typing import Any, Iterable, Sequence

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau


def _as_float_tuple(value: Any, default: Sequence[float]) -> tuple[float, float]:
    if value is None:
        return (float(default[0]), float(default[1]))
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return (float(value[0]), float(value[1]))
    raise ValueError("betas must be a list or tuple with exactly two values.")


def _unwrap_model(model: Any) -> Any:
    return model.module if hasattr(model, "module") else model


def _unique_params(params: Iterable[torch.nn.Parameter]) -> list[torch.nn.Parameter]:
    seen: set[int] = set()
    uniq: list[torch.nn.Parameter] = []
    for param in params:
        if param is None or not param.requires_grad:
            continue
        param_id = id(param)
        if param_id in seen:
            continue
        seen.add(param_id)
        uniq.append(param)
    return uniq


def _collect_params(modules: Iterable[Any]) -> list[torch.nn.Parameter]:
    return _unique_params(chain.from_iterable(mod.parameters() for mod in modules if mod is not None))


def _resolve_muon_modules(model: Any) -> tuple[list[Any], list[Any], list[Any]]:
    if hasattr(model, "body") and hasattr(model, "head"):
        body_modules = [getattr(model, "body")]
        head_modules = [getattr(model, "head")]
        embed_module = getattr(model, "embed", None)
        embed_modules = [embed_module] if embed_module is not None else []
        return body_modules, head_modules, embed_modules

    body_modules: list[Any] = []
    for name in ("structural_signal_estimator", "mamba_fwd", "mamba_bwd"):
        module = getattr(model, name, None)
        if module is not None:
            body_modules.append(module)

    head_modules: list[Any] = []
    classifier = getattr(model, "classifier", None)
    if classifier is not None:
        head_modules.append(classifier)

    embed_modules: list[Any] = []
    input_proj = getattr(model, "input_proj", None)
    if input_proj is not None:
        embed_modules.append(input_proj)

    if not body_modules:
        body_modules = [model]

    return body_modules, head_modules, embed_modules


def build_optimizer(config: Any, model: Any) -> Optimizer:
    name = str(getattr(config.train, "optimizer", "adamw")).strip().lower()
    if not name:
        name = "adamw"

    if name in {"adamw", "adam"}:
        adamw_cfg = dict(getattr(config.train, "adamw", {}) or {})
        betas = adamw_cfg.get("betas")
        kwargs: dict[str, Any] = {}
        if betas is not None:
            kwargs["betas"] = _as_float_tuple(betas, (0.9, 0.999))
        return torch.optim.AdamW(
            model.parameters(),
            lr=float(config.train.lr),
            weight_decay=float(config.train.weight_decay),
            **kwargs,
        )

    if name in {"sgd", "momentum", "sgd_momentum"}:
        sgd_cfg = dict(getattr(config.train, "sgd", {}) or {})
        lr = float(sgd_cfg.get("lr", config.train.lr))
        momentum = float(sgd_cfg.get("momentum", 0.9))
        weight_decay = float(sgd_cfg.get("weight_decay", config.train.weight_decay))
        nesterov = bool(sgd_cfg.get("nesterov", False))
        return torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov,
        )

    if name == "muon":
        try:
            from muon import MuonWithAuxAdam, SingleDeviceMuonWithAuxAdam
        except Exception as exc:  # pragma: no cover - import guard
            raise ImportError("The Muon optimizer is not installed or unavailable.") from exc

        muon_cfg = dict(getattr(config.train, "muon", {}) or {})
        muon_lr = float(muon_cfg.get("muon_lr", 2.0e-2))
        muon_weight_decay = float(muon_cfg.get("muon_weight_decay", 1.0e-2))
        adam_lr = float(muon_cfg.get("adam_lr", config.train.lr))
        adam_weight_decay = float(muon_cfg.get("adam_weight_decay", config.train.weight_decay))
        adam_betas = _as_float_tuple(muon_cfg.get("adam_betas"), (0.9, 0.95))

        base_model = _unwrap_model(model)
        body_modules, head_modules, embed_modules = _resolve_muon_modules(base_model)

        body_params = _collect_params(body_modules)
        nonhidden_params = _unique_params(_collect_params(head_modules) + _collect_params(embed_modules))
        excluded_ids = {id(param) for param in nonhidden_params}
        body_params = [param for param in body_params if id(param) not in excluded_ids]

        hidden_weights = [param for param in body_params if param.ndim >= 2]
        hidden_gains_biases = [param for param in body_params if param.ndim < 2]
        aux_params = _unique_params(hidden_gains_biases + nonhidden_params)

        param_groups: list[dict[str, Any]] = []
        if hidden_weights:
            param_groups.append(
                dict(
                    params=hidden_weights,
                    use_muon=True,
                    lr=muon_lr,
                    weight_decay=muon_weight_decay,
                )
            )
        if aux_params:
            param_groups.append(
                dict(
                    params=aux_params,
                    use_muon=False,
                    lr=adam_lr,
                    betas=adam_betas,
                    weight_decay=adam_weight_decay,
                )
            )

        if not param_groups:
            raise ValueError("Muon received no trainable parameters.")

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return MuonWithAuxAdam(param_groups)
        return SingleDeviceMuonWithAuxAdam(param_groups)

    raise ValueError(f"Unsupported optimizer: {name}")


def build_scheduler(config: Any, optimizer: Optimizer):
    name = str(config.scheduler.name).lower()
    if name == "none":
        return None

    if name == "plateau":
        return ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=float(config.scheduler.plateau.factor),
            patience=int(config.scheduler.plateau.patience),
            min_lr=float(config.scheduler.min_lr),
        )

    if name == "cosine":
        t_max = int(config.scheduler.cosine.t_max)
        if t_max <= 0:
            t_max = int(config.train.epochs)
        return CosineAnnealingLR(
            optimizer,
            T_max=max(1, t_max),
            eta_min=float(config.scheduler.min_lr),
        )

    raise ValueError(f"Unsupported scheduler name: {config.scheduler.name}")
