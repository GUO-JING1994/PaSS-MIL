#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""YAML configuration loading with defaults, overrides, and dot-path access."""

from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple

import yaml


_ENV_DEFAULT_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*):-([^}]*)\}")


class ConfigNode(dict):
    """Dictionary node that also supports attribute-style access."""

    def __getattr__(self, name: str) -> Any:
        if name in self:
            return self[name]
        raise AttributeError(f"Config key not found: {name}")

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def __delattr__(self, name: str) -> None:
        del self[name]


def _to_confignode(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return ConfigNode({k: _to_confignode(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_confignode(v) for v in obj]
    return obj


def _to_plain_dict(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {k: _to_plain_dict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_plain_dict(v) for v in obj]
    return obj


def _deep_update(base: MutableMapping[str, Any], extra: Mapping[str, Any]) -> MutableMapping[str, Any]:
    for key, value in extra.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), MutableMapping):
            _deep_update(base[key], value)
        else:
            base[key] = deepcopy(value)
    return base


def _is_missing(value: Any) -> bool:
    return value is None or value == ""


def _ensure_path(tree: MutableMapping[str, Any], path: Sequence[str]) -> MutableMapping[str, Any]:
    cur: MutableMapping[str, Any] = tree
    for key in path:
        if key not in cur or not isinstance(cur[key], MutableMapping):
            cur[key] = {}
        cur = cur[key]
    return cur


def _set_by_dotpath(tree: MutableMapping[str, Any], dotpath: str, value: Any) -> None:
    parts = [p for p in dotpath.split(".") if p]
    if not parts:
        return
    parent = _ensure_path(tree, parts[:-1])
    parent[parts[-1]] = value


def _get_by_path(tree: Mapping[str, Any], path: Sequence[str]) -> Any:
    cur: Any = tree
    for key in path:
        if not isinstance(cur, Mapping) or key not in cur:
            return None
        cur = cur[key]
    return cur


def _parse_override(item: str) -> Tuple[str, Any]:
    if "=" not in item:
        raise ValueError(f"Override must be key=value, got: {item}")
    key, raw = item.split("=", 1)
    key = key.strip()
    if not key:
        raise ValueError(f"Empty override key in: {item}")
    value = yaml.safe_load(raw)
    return key, value


def _apply_dataset_preset(cfg: MutableMapping[str, Any]) -> None:
    data_cfg = cfg.setdefault("data", {})
    if not bool(data_cfg.get("use_preset", True)):
        return

    dataset = str(data_cfg.get("dataset", "")).strip()
    presets = data_cfg.get("presets", {})
    if not dataset or not isinstance(presets, Mapping):
        return
    if dataset not in presets:
        raise KeyError(f"Unknown dataset preset: {dataset}")

    preset = presets[dataset]
    if not isinstance(preset, Mapping):
        raise TypeError(f"Preset for dataset '{dataset}' must be a mapping.")

    preset_defaults = data_cfg.get("preset_defaults", {})
    roots = data_cfg.get("roots", {})
    resolved_preset = _resolve_preset_paths(preset, roots)

    if isinstance(preset_defaults, Mapping):
        for key in ("train_ratio", "val_ratio", "num_classes"):
            if _is_missing(resolved_preset.get(key)) and key in preset_defaults:
                resolved_preset[key] = preset_defaults[key]

    paths_cfg = data_cfg.setdefault("paths", {})
    for key in ("pyg_dir", "label_csv", "output_root"):
        if _is_missing(paths_cfg.get(key)) and key in resolved_preset:
            paths_cfg[key] = resolved_preset[key]

    for key in ("train_ratio", "val_ratio", "num_classes", "task_type", "classification_granularity"):
        if _is_missing(data_cfg.get(key)) and key in resolved_preset:
            data_cfg[key] = resolved_preset[key]


def _expand_paths(cfg: MutableMapping[str, Any]) -> None:
    def _expand_path_value(value: str) -> str:
        # ``${NAME:-fallback}`` keeps the committed configuration portable
        # while retaining the audited local path when no environment override
        # is supplied. Plain ``$NAME`` remains supported by expandvars.
        value = _ENV_DEFAULT_PATTERN.sub(
            lambda match: os.environ.get(match.group(1), match.group(2)), value
        )
        return str(Path(os.path.expanduser(os.path.expandvars(value))))

    data_paths = _get_by_path(cfg, ["data", "paths"]) or {}
    if isinstance(data_paths, MutableMapping):
        for key, value in list(data_paths.items()):
            if isinstance(value, str) and value:
                data_paths[key] = _expand_path_value(value)

    data_roots = _get_by_path(cfg, ["data", "roots"]) or {}
    if isinstance(data_roots, MutableMapping):
        for key, value in list(data_roots.items()):
            if isinstance(value, str) and value:
                data_roots[key] = _expand_path_value(value)


def _resolve_preset_paths(preset: Mapping[str, Any], roots: Mapping[str, Any]) -> Dict[str, Any]:
    resolved = dict(preset)

    pyg_root = roots.get("pyg_dir") or roots.get("pyg_root") or roots.get("pyg_path")
    label_root = roots.get("label_dir") or roots.get("label_root") or roots.get("label_path")
    output_root = roots.get("output_root") or roots.get("output_dir") or roots.get("output_path")

    if _is_missing(resolved.get("pyg_dir")):
        subdir = resolved.get("pyg_subdir") or resolved.get("pyg_folder")
        if subdir:
            resolved["pyg_dir"] = str(Path(str(pyg_root)) / str(subdir)) if pyg_root else str(subdir)

    if _is_missing(resolved.get("label_csv")):
        label_file = resolved.get("label_file") or resolved.get("label_name")
        if label_file:
            resolved["label_csv"] = (
                str(Path(str(label_root)) / str(label_file)) if label_root else str(label_file)
            )

    if _is_missing(resolved.get("output_root")):
        out_subdir = resolved.get("output_subdir") or resolved.get("output_folder")
        if out_subdir:
            resolved["output_root"] = (
                str(Path(str(output_root)) / str(out_subdir)) if output_root else str(out_subdir)
            )

    return resolved


class ConfigLoader:
    """Load YAML, apply defaults and overrides, then return a ``ConfigNode``."""

    @staticmethod
    def load(
        config_path: str | Path,
        overrides: Iterable[str] | None = None,
        default_dict: Mapping[str, Any] | None = None,
    ) -> ConfigNode:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            parsed = yaml.safe_load(f) or {}
        if not isinstance(parsed, Mapping):
            raise TypeError("Top-level YAML content must be a mapping.")

        base: Dict[str, Any] = deepcopy(default_dict) if default_dict else {}
        _deep_update(base, parsed)

        if overrides:
            for item in overrides:
                dot_key, value = _parse_override(item)
                _set_by_dotpath(base, dot_key, value)

        _apply_dataset_preset(base)
        _expand_paths(base)

        return _to_confignode(base)

    @staticmethod
    def parse_cli_args(
        argv: Sequence[str],
        default_config: str | Path,
    ) -> Tuple[Path, List[str]]:
        config_path = Path(default_config)
        overrides: List[str] = []

        i = 0
        while i < len(argv):
            token = argv[i]
            if token in ("--config", "-c"):
                if i + 1 >= len(argv):
                    raise ValueError("--config requires a value")
                config_path = Path(argv[i + 1])
                i += 2
                continue
            if token.startswith("--config="):
                config_path = Path(token.split("=", 1)[1])
                i += 1
                continue

            if token in ("--override", "-o"):
                if i + 1 >= len(argv):
                    raise ValueError("--override requires key=value")
                overrides.append(argv[i + 1])
                i += 2
                continue
            if token.startswith("--override="):
                overrides.append(token.split("=", 1)[1])
                i += 1
                continue

            if token.startswith("--") and "=" in token:
                overrides.append(token[2:])
                i += 1
                continue

            if "=" in token:
                overrides.append(token)
                i += 1
                continue

            raise ValueError(
                f"Unrecognized argument: {token}. Use --config <file> and --override key=value."
            )

        return config_path, overrides

    @staticmethod
    def to_dict(config: Mapping[str, Any]) -> Dict[str, Any]:
        return _to_plain_dict(config)

    @staticmethod
    def save_yaml(config: Mapping[str, Any], output_path: str | Path) -> None:
        """Write the effective configuration as YAML for direct ``--config`` reuse."""

        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = ConfigLoader.to_dict(config)
        with open(target, "w", encoding="utf-8") as f:
            yaml.safe_dump(payload, f, allow_unicode=True, sort_keys=False)
