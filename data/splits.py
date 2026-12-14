#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Labels, sample discovery, and reproducible dataset splits.

``stratified_group`` uses the TCGA patient identifier embedded in each slide
name. All slides from one patient are assigned to exactly one fold, preventing
patient-level leakage while balancing labels (or survival strata) across folds.
"""

from __future__ import annotations

import csv
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch


def _normalize_columns(df: pd.DataFrame) -> Dict[str, str]:
    return {str(col).strip().lower(): str(col) for col in df.columns}


def _resolve_required_columns(
    df: pd.DataFrame,
    required: Sequence[str],
    csv_path: Path,
    strict_headers: bool,
) -> Dict[str, str]:
    column_map = _normalize_columns(df)
    resolved: Dict[str, str] = {}
    missing: List[str] = []

    for name in required:
        key = str(name).strip().lower()
        if key in column_map:
            resolved[key] = column_map[key]
        else:
            missing.append(name)

    if missing:
        if strict_headers:
            raise KeyError(
                f"CSV header mismatch for {csv_path}. Missing columns: {missing}. "
                "Please check normalized CSV headers."
            )
        if df.shape[1] < len(required):
            raise KeyError(
                f"CSV columns < required count for {csv_path}. Missing columns: {missing}."
            )
        # Fallback to positional columns when header is absent and strict_headers is False.
        for idx, name in enumerate(required):
            resolved[str(name).strip().lower()] = df.columns[idx]

    return resolved


@dataclass
class SurvivalLabelData:
    label_map: Dict[str, int]
    time_map: Dict[str, float]
    censorship_map: Dict[str, float]
    bins: List[float]
    n_bins: int


def fit_survival_labels_from_training(
    time_map: Dict[str, float],
    censorship_map: Dict[str, float],
    fit_slide_ids: Sequence[str],
    n_bins: int,
) -> SurvivalLabelData:
    """Fit discrete-time boundaries on training events and label all samples."""
    fit_ids = [
        str(slide_id)
        for slide_id in fit_slide_ids
        if str(slide_id) in time_map and str(slide_id) in censorship_map
    ]
    uncensored_times = np.asarray(
        [time_map[slide_id] for slide_id in fit_ids if float(censorship_map[slide_id]) == 0.0],
        dtype=float,
    )
    if uncensored_times.size == 0:
        raise ValueError("No uncensored training samples; cannot fit survival bins.")

    requested_bins = max(int(n_bins), 1)
    try:
        _, raw_bins = pd.qcut(
            pd.Series(uncensored_times),
            q=requested_bins,
            retbins=True,
            duplicates="drop",
        )
    except ValueError:
        raw_bins = np.linspace(
            float(uncensored_times.min()),
            float(uncensored_times.max()),
            num=requested_bins + 1,
        )

    raw_bins = np.unique(np.asarray(raw_bins, dtype=float))
    if raw_bins.size < 2:
        raise ValueError("Failed to fit survival bins from uncensored training samples.")

    internal_edges = raw_bins[1:-1]
    label_map = {
        slide_id: int(np.searchsorted(internal_edges, float(time_value), side="right"))
        for slide_id, time_value in time_map.items()
        if slide_id in censorship_map
    }
    actual_bins = int(internal_edges.size + 1)

    # Endpoints are descriptive only; searchsorted above safely maps samples
    # outside the observed training-event range into the first/last interval.
    eps = 1e-6
    fitted_bins = [float(raw_bins[0]) - eps, *internal_edges.tolist(), float(raw_bins[-1]) + eps]
    return SurvivalLabelData(
        label_map=label_map,
        time_map=dict(time_map),
        censorship_map=dict(censorship_map),
        bins=fitted_bins,
        n_bins=actual_bins,
    )


def load_label_map(
    csv_path: Path,
    slide_id_col: str = "slide_id",
    label_col: str = "label",
    strict_headers: bool = True,
) -> Dict[str, int]:
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    if df.shape[0] == 0:
        return {}

    resolved = _resolve_required_columns(
        df,
        required=[slide_id_col, label_col],
        csv_path=csv_path,
        strict_headers=strict_headers,
    )
    slide_col = resolved[str(slide_id_col).strip().lower()]
    label_col_name = resolved[str(label_col).strip().lower()]

    df = df[[slide_col, label_col_name]].copy()
    df[slide_col] = df[slide_col].astype(str).str.strip()
    df[label_col_name] = pd.to_numeric(df[label_col_name], errors="coerce")
    df = df.dropna(subset=[slide_col, label_col_name])

    if df.empty:
        return {}

    label_counts = df.groupby(slide_col)[label_col_name].nunique()
    conflicts = label_counts[label_counts > 1]
    if not conflicts.empty:
        raise ValueError(f"Label conflicts detected in {csv_path}: {list(conflicts.index)[:5]}")

    labels: Dict[str, int] = {}
    for _, row in df.iterrows():
        slide_id = str(row[slide_col]).strip()
        labels[slide_id] = int(row[label_col_name])
    return labels


def load_survival_labels(
    csv_path: Path,
    n_bins: int,
    slide_id_col: str = "slide_id",
    time_col: str = "survival_months",
    censorship_col: str = "censorship",
    strict_headers: bool = True,
) -> SurvivalLabelData:
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    if df.shape[0] == 0:
        return SurvivalLabelData({}, {}, {}, [], 0)

    resolved = _resolve_required_columns(
        df,
        required=[slide_id_col, time_col, censorship_col],
        csv_path=csv_path,
        strict_headers=strict_headers,
    )
    slide_col = resolved[str(slide_id_col).strip().lower()]
    time_col_name = resolved[str(time_col).strip().lower()]
    censorship_col_name = resolved[str(censorship_col).strip().lower()]

    df = df[[slide_col, time_col_name, censorship_col_name]].copy()
    df[slide_col] = df[slide_col].astype(str).str.strip()
    df[time_col_name] = pd.to_numeric(df[time_col_name], errors="coerce")
    df[censorship_col_name] = pd.to_numeric(df[censorship_col_name], errors="coerce")
    df = df.dropna(subset=[slide_col, time_col_name, censorship_col_name])
    if df.empty:
        return SurvivalLabelData({}, {}, {}, [], 0)

    df = df[df[censorship_col_name].isin([0, 1, 0.0, 1.0])].copy()
    if df.empty:
        raise ValueError(f"No valid censorship entries found in {csv_path}.")

    df[censorship_col_name] = df[censorship_col_name].astype(int)
    n_bins = max(int(n_bins), 1)

    uncensored = df[df[censorship_col_name] == 0]
    if uncensored.empty:
        raise ValueError(f"No uncensored samples found in {csv_path}; cannot build time bins.")

    try:
        _, bins = pd.qcut(uncensored[time_col_name], q=n_bins, retbins=True, duplicates="drop")
    except ValueError:
        bins = np.linspace(df[time_col_name].min(), df[time_col_name].max(), num=n_bins + 1)

    bins = list(np.array(bins, dtype=float).tolist())
    if len(bins) < 2:
        raise ValueError(f"Failed to build survival bins from {csv_path}.")

    eps = 1e-6
    bins[0] = min(bins[0], float(df[time_col_name].min()) - eps)
    bins[-1] = max(bins[-1], float(df[time_col_name].max()) + eps)

    disc_labels = pd.cut(
        df[time_col_name],
        bins=bins,
        labels=False,
        right=False,
        include_lowest=True,
    )
    df = df.assign(disc_label=disc_labels)
    df = df.dropna(subset=["disc_label"]).copy()
    df["disc_label"] = df["disc_label"].astype(int)

    label_map: Dict[str, int] = {}
    time_map: Dict[str, float] = {}
    censorship_map: Dict[str, float] = {}

    for _, row in df.iterrows():
        slide_id = str(row[slide_col]).strip()
        label_map[slide_id] = int(row["disc_label"])
        time_map[slide_id] = float(row[time_col_name])
        censorship_map[slide_id] = float(row[censorship_col_name])

    actual_bins = int(max(df["disc_label"].max(), 0) + 1)
    return SurvivalLabelData(
        label_map=label_map,
        time_map=time_map,
        censorship_map=censorship_map,
        bins=bins,
        n_bins=actual_bins,
    )


def collect_lung_pt_files(luad_dir: Path, lusc_dir: Path) -> Tuple[List[Path], Dict[str, int]]:
    luad_paths = sorted(luad_dir.glob("*.pt"))
    lusc_paths = sorted(lusc_dir.glob("*.pt"))
    if not luad_paths or not lusc_paths:
        raise FileNotFoundError(
            f"Lung dataset requires both LUAD and LUSC pt files. "
            f"Found luad={len(luad_paths)} lusc={len(lusc_paths)}."
        )

    label_map: Dict[str, int] = {}
    for path in luad_paths:
        label_map[path.stem] = 0
    for path in lusc_paths:
        if path.stem in label_map:
            raise ValueError(f"Duplicate slide_id across LUAD/LUSC: {path.stem}")
        label_map[path.stem] = 1

    all_paths = luad_paths + lusc_paths
    return all_paths, label_map


def collect_labeled_pt_files(pyg_dir: Path, label_map: Dict[str, int]) -> List[Path]:
    pt_files = sorted(pyg_dir.glob("*.pt"))
    matched = [p for p in pt_files if p.stem in label_map]
    if not matched:
        raise FileNotFoundError(
            f"No labeled .pt files found under {pyg_dir}. "
            "Please verify csv labels and pt file names."
        )
    return matched


def stratified_split(
    paths: Sequence[Path],
    label_map: Dict[str, int],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Tuple[List[Path], List[Path], List[Path]]:
    by_label: Dict[int, List[Path]] = {}
    for p in paths:
        by_label.setdefault(label_map[p.stem], []).append(p)

    rng = random.Random(seed)
    train_paths: List[Path] = []
    val_paths: List[Path] = []
    test_paths: List[Path] = []

    for _, items in by_label.items():
        items = list(items)
        rng.shuffle(items)
        n = len(items)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        n_train = min(max(n_train, 1), n)
        n_val = min(max(n_val, 1), max(n - n_train, 0))
        n_test = n - n_train - n_val
        if n_test < 0:
            n_val = max(n_val + n_test, 0)
            n_test = n - n_train - n_val

        train_paths.extend(items[:n_train])
        val_paths.extend(items[n_train:n_train + n_val])
        test_paths.extend(items[n_train + n_val:])

    rng.shuffle(train_paths)
    rng.shuffle(val_paths)
    rng.shuffle(test_paths)
    return train_paths, val_paths, test_paths


def split_dataset_paths(
    all_paths: Sequence[Path],
    label_map: Dict[str, int],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Tuple[List[Path], List[Path], List[Path], str]:
    test_paths_from_name = [p for p in all_paths if p.stem.startswith("test_")]
    trainval_paths = [p for p in all_paths if not p.stem.startswith("test_")]

    if test_paths_from_name:
        train_paths, val_paths, _ = stratified_split(
            trainval_paths,
            label_map=label_map,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
        )
        return train_paths, val_paths, test_paths_from_name, "named_test_split"

    train_paths, val_paths, test_paths = stratified_split(
        all_paths,
        label_map=label_map,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )
    return train_paths, val_paths, test_paths, "stratified_random_split"


def _round_robin_to_folds(items: Sequence[Path], n_splits: int) -> List[List[Path]]:
    folds: List[List[Path]] = [[] for _ in range(n_splits)]
    for idx, item in enumerate(items):
        folds[idx % n_splits].append(item)
    return folds


_TCGA_PATIENT_RE = re.compile(r"^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})(?:-|\.|$)", re.IGNORECASE)


def _sample_group_id(path: Path) -> str:
    """Return a patient group for TCGA slides, or a unique sample group otherwise."""

    match = _TCGA_PATIENT_RE.match(path.stem)
    if match is not None:
        return match.group(1).upper()
    return path.stem


def _build_stratified_group_folds(
    pool: Sequence[Path],
    label_map: Dict[str, int],
    n_splits: int,
    rng: random.Random,
    shuffle: bool,
) -> List[List[Path]]:
    """Assign whole patient groups while balancing per-stratum slide counts."""

    grouped_paths: Dict[str, List[Path]] = {}
    for path in pool:
        grouped_paths.setdefault(_sample_group_id(path), []).append(path)

    groups_by_label: Dict[int, List[List[Path]]] = {}
    for group_id, group_paths in grouped_paths.items():
        labels = {int(label_map[path.stem]) for path in group_paths}
        if len(labels) != 1:
            raise ValueError(
                f"Group {group_id} contains conflicting labels/strata: {sorted(labels)}."
            )
        label = labels.pop()
        groups_by_label.setdefault(label, []).append(group_paths)

    fold_buckets: List[List[Path]] = [[] for _ in range(n_splits)]
    fold_label_counts: Dict[int, List[int]] = {
        label: [0] * n_splits for label in groups_by_label
    }

    for label in sorted(groups_by_label):
        label_groups = list(groups_by_label[label])
        if len(label_groups) < n_splits:
            raise ValueError(
                f"Stratum {label} has only {len(label_groups)} patient groups, "
                f"fewer than n_splits={n_splits}. Reduce n_bins or n_splits."
            )
        if shuffle:
            rng.shuffle(label_groups)
        label_groups.sort(key=len, reverse=True)
        for group_paths in label_groups:
            fold_idx = min(
                range(n_splits),
                key=lambda idx: (
                    fold_label_counts[label][idx],
                    len(fold_buckets[idx]),
                    idx,
                ),
            )
            fold_buckets[fold_idx].extend(group_paths)
            fold_label_counts[label][fold_idx] += len(group_paths)

    return fold_buckets


def build_kfold_splits(
    paths: Sequence[Path],
    label_map: Dict[str, int],
    n_splits: int,
    seed: int,
    strategy: str = "stratified",
    shuffle: bool = True,
    fixed_test_paths: Sequence[Path] | None = None,
) -> List[Dict[str, object]]:
    """Build deterministic K-fold splits.

    Each returned item has the following structure:
    {
      "fold_index": int,
      "train_paths": List[Path],
      "val_paths": List[Path],
      "test_paths": List[Path],
      "split_strategy": str,
    }
    """

    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")

    pool = list(paths)
    if len(pool) < n_splits:
        raise ValueError(f"Sample count {len(pool)} is smaller than n_splits={n_splits}.")

    strategy_norm = str(strategy).strip().lower()
    if strategy_norm not in {"stratified", "stratified_group", "random"}:
        raise ValueError("strategy must be 'stratified', 'stratified_group', or 'random'.")

    rng = random.Random(int(seed))

    if strategy_norm == "stratified_group":
        for p in pool:
            if p.stem not in label_map:
                raise KeyError(f"Sample {p.stem} is missing from label_map for grouped stratified K-fold.")
        fold_buckets = _build_stratified_group_folds(
            pool=pool,
            label_map=label_map,
            n_splits=n_splits,
            rng=rng,
            shuffle=shuffle,
        )
    elif strategy_norm == "stratified":
        by_label: Dict[int, List[Path]] = {}
        for p in pool:
            if p.stem not in label_map:
                raise KeyError(f"Sample {p.stem} is missing from label_map for stratified K-fold.")
            by_label.setdefault(int(label_map[p.stem]), []).append(p)

        fold_buckets: List[List[Path]] = [[] for _ in range(n_splits)]
        for items in by_label.values():
            items_local = list(items)
            if shuffle:
                rng.shuffle(items_local)
            label_folds = _round_robin_to_folds(items_local, n_splits=n_splits)
            for fold_idx in range(n_splits):
                fold_buckets[fold_idx].extend(label_folds[fold_idx])
    else:
        items_local = list(pool)
        if shuffle:
            rng.shuffle(items_local)
        fold_buckets = _round_robin_to_folds(items_local, n_splits=n_splits)

    fold_splits: List[Dict[str, object]] = []
    for fold_idx in range(n_splits):
        val_paths = list(fold_buckets[fold_idx])
        train_paths: List[Path] = []
        for other_idx in range(n_splits):
            if other_idx == fold_idx:
                continue
            train_paths.extend(fold_buckets[other_idx])

        if not train_paths or not val_paths:
            raise RuntimeError(
                f"Fold {fold_idx} is empty: train={len(train_paths)}, val={len(val_paths)}."
            )

        if shuffle:
            rng.shuffle(train_paths)
            rng.shuffle(val_paths)

        fold_splits.append(
            {
                "fold_index": int(fold_idx),
                "train_paths": train_paths,
                "val_paths": val_paths,
                "test_paths": list(fixed_test_paths or []),
                "split_strategy": f"kfold_{strategy_norm}",
            }
        )

    return fold_splits


def split_kfold_dataset_paths(
    all_paths: Sequence[Path],
    label_map: Dict[str, int],
    n_splits: int,
    seed: int,
    strategy: str,
    shuffle: bool,
) -> Tuple[List[Dict[str, object]], str]:
    """Build K-fold splits while honoring the repository's named-test convention.

    - ``test_*.pt`` files form a fixed external test set and do not enter CV.
    - Otherwise all samples enter CV; each fold has train/validation only.
    """

    test_paths_from_name = [p for p in all_paths if p.stem.startswith("test_")]
    trainval_paths = [p for p in all_paths if not p.stem.startswith("test_")]

    if test_paths_from_name:
        folds = build_kfold_splits(
            paths=trainval_paths,
            label_map=label_map,
            n_splits=n_splits,
            seed=seed,
            strategy=strategy,
            shuffle=shuffle,
            fixed_test_paths=test_paths_from_name,
        )
        return folds, f"kfold_{str(strategy).lower()}_named_test_split"

    folds = build_kfold_splits(
        paths=all_paths,
        label_map=label_map,
        n_splits=n_splits,
        seed=seed,
        strategy=strategy,
        shuffle=shuffle,
        fixed_test_paths=[],
    )
    return folds, f"kfold_{str(strategy).lower()}"


def load_predefined_kfold_splits(
    paths: Sequence[Path],
    split_dir: Path,
    n_splits: int,
) -> List[Dict[str, object]]:
    """Load validated fixed fold membership from ``fold_XX.csv`` files."""
    available = {path.stem: path for path in paths}
    if len(available) != len(paths):
        raise ValueError("PyG paths contain duplicate slide identifiers.")

    folds: List[Dict[str, object]] = []
    for fold_index in range(int(n_splits)):
        csv_path = split_dir / f"fold_{fold_index:02d}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing predefined split file: {csv_path}")

        assignments: Dict[str, str] = {}
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if set(reader.fieldnames or []) != {"slide_id", "partition"}:
                raise ValueError(f"{csv_path} must contain exactly slide_id,partition columns.")
            for row in reader:
                slide_id = str(row["slide_id"]).strip()
                partition = str(row["partition"]).strip().lower()
                if slide_id in assignments:
                    raise ValueError(f"{csv_path} contains duplicate slide_id: {slide_id}")
                if partition not in {"train", "val"}:
                    raise ValueError(f"{csv_path} has unsupported partition: {partition}")
                assignments[slide_id] = partition

        unknown = sorted(set(assignments) - set(available))
        missing = sorted(set(available) - set(assignments))
        if unknown or missing:
            raise ValueError(
                f"{csv_path} does not match the available PyG graphs; "
                f"unknown={len(unknown)}, missing={len(missing)}."
            )

        train_paths = [available[slide_id] for slide_id, part in assignments.items() if part == "train"]
        val_paths = [available[slide_id] for slide_id, part in assignments.items() if part == "val"]
        if not train_paths or not val_paths:
            raise ValueError(f"{csv_path} must contain both train and val samples.")
        folds.append(
            {
                "fold_index": fold_index,
                "train_paths": train_paths,
                "val_paths": val_paths,
                "test_paths": [],
                "split_strategy": "predefined",
            }
        )
    return folds


def maybe_limit(paths: Sequence[Path], limit: int) -> List[Path]:
    if limit <= 0:
        return list(paths)
    return list(paths)[:limit]


def _compute_class_weights_from_counts(
    counts: torch.Tensor,
    strategy: str,
    beta: float,
    normalize: bool,
) -> torch.Tensor:
    strategy_norm = str(strategy).strip().lower()
    if strategy_norm == "inverse_freq":
        weights = 1.0 / counts
    elif strategy_norm == "effective_num":
        if not (0.0 < beta < 1.0):
            raise ValueError("class_weight_beta must be in (0, 1) for effective_num.")
        weights = (1.0 - beta) / (1.0 - torch.pow(beta, counts))
    else:
        raise ValueError(f"Unsupported class weight strategy: {strategy}")

    if normalize:
        weights = weights / weights.mean().clamp_min(1e-12)
    return weights


def build_class_weights(
    train_paths: Sequence[Path],
    label_map: Dict[str, int],
    num_classes: int,
    strategy: str = "inverse_freq",
    beta: float = 0.9999,
    normalize: bool = True,
) -> torch.Tensor:
    counts = torch.zeros(num_classes, dtype=torch.float32)
    for p in train_paths:
        counts[label_map[p.stem]] += 1
    counts = counts.clamp_min(1.0)
    return _compute_class_weights_from_counts(
        counts=counts,
        strategy=strategy,
        beta=beta,
        normalize=normalize,
    )


def compute_label_distribution(paths: Sequence[Path], label_map: Dict[str, int], num_classes: int) -> List[int]:
    counts = [0 for _ in range(num_classes)]
    for p in paths:
        label = int(label_map[p.stem])
        if 0 <= label < num_classes:
            counts[label] += 1
    return counts
