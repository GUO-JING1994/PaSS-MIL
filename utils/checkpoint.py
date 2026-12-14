"""Checkpoint state-dict compatibility helpers.

Training checkpoints store model state under ``model``. Depending on the
save/load context, PyTorch can add ``module.`` (DDP) or ``_orig_mod.``
(``torch.compile``) prefixes. These helpers normalize only key names and never
transform tensors, so an ordinary single-process checkpoint takes the same
numerical loading path as before.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Dict

import torch
from torch import Tensor, nn

_WRAPPER_PREFIXES = ("module.", "_orig_mod.")


def extract_model_state(checkpoint: Any) -> Dict[str, Tensor]:
    """Extract a tensor state-dict from a checkpoint or raw mapping."""
    raw_state = checkpoint.get("model", checkpoint) if isinstance(checkpoint, Mapping) else checkpoint
    if not isinstance(raw_state, Mapping):
        raise TypeError("Checkpoint must be a state-dict or contain a 'model' state-dict.")

    state = dict(raw_state)
    if not state or not all(isinstance(key, str) and isinstance(value, Tensor) for key, value in state.items()):
        raise TypeError("Checkpoint model state must be a non-empty mapping of string keys to tensors.")
    return state


def _strip_wrapper_prefixes(state: Mapping[str, Tensor]) -> Dict[str, Tensor]:
    normalized = dict(state)
    while normalized and all(key.startswith(_WRAPPER_PREFIXES) for key in normalized):
        normalized = {key.split(".", 1)[1]: value for key, value in normalized.items()}
    return normalized


def normalize_state_dict_keys(model: nn.Module, state: Mapping[str, Tensor]) -> Dict[str, Tensor]:
    """Choose the state-key variant with the greatest overlap with ``model``.

    The original state wins ties. Wrapper-prefix removal is sufficient for the
    DDP and compiled save forms used by this repository and deliberately avoids
    permissive tensor casting or shape adaptation.
    """
    original = dict(state)
    stripped = _strip_wrapper_prefixes(original)
    expected = set(model.state_dict())
    candidates = (original, stripped)
    return max(candidates, key=lambda candidate: sum(key in expected for key in candidate))


def load_model_state_dict(
    model: nn.Module,
    checkpoint: Any,
    *,
    strict: bool = True,
) -> torch.nn.modules.module._IncompatibleKeys:
    """Load a compatible state-dict without modifying parameter values or dtypes."""
    state = extract_model_state(checkpoint)
    return model.load_state_dict(normalize_state_dict_keys(model, state), strict=bool(strict))
