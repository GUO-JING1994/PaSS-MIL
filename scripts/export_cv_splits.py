#!/usr/bin/env python
"""Export deterministic cross-validation memberships for a PaSS-MIL task."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.bootstrap import resolve_dataset_artifacts
from data.splits import split_kfold_dataset_paths
from utils.config_loader import ConfigLoader


def _load_task_config(config_path: Path):
    base_path = PROJECT_ROOT / "configs" / "base.yaml"
    with base_path.open("r", encoding="utf-8") as handle:
        import yaml

        base = yaml.safe_load(handle) or {}
    return ConfigLoader.load(config_path, default_dict=base)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export fixed PaSS-MIL cross-validation splits.")
    parser.add_argument("--config", required=True, help="Task YAML under configs/tasks.")
    parser.add_argument("--output-dir", required=True, help="Directory for fold_XX.csv files.")
    args = parser.parse_args()

    config = _load_task_config(Path(args.config))
    label_map, paths, _, censorship_map, _, _, task_type = resolve_dataset_artifacts(config)
    cv = config.cv
    strategy = str(getattr(cv, "strategy", "stratified")).strip().lower()
    n_splits = int(getattr(cv, "n_splits", 5))
    seed = int(getattr(cv, "seed", config.runtime.seed))
    shuffle = bool(getattr(cv, "shuffle", True))

    split_labels = label_map
    if str(task_type).lower() == "survival" and strategy in {"stratified", "stratified_group"}:
        if censorship_map is None:
            raise RuntimeError("Survival censorship values are required for split export.")
        split_labels = {
            slide_id: int(label) * 2 + int(float(censorship_map[slide_id]) >= 0.5)
            for slide_id, label in label_map.items()
        }

    folds, split_strategy = split_kfold_dataset_paths(
        all_paths=paths,
        label_map=split_labels,
        n_splits=n_splits,
        seed=seed,
        strategy=strategy,
        shuffle=shuffle,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for fold in folds:
        fold_index = int(fold["fold_index"])
        rows = [(path.stem, "train") for path in fold["train_paths"]]
        rows.extend((path.stem, "val") for path in fold["val_paths"])
        rows.sort()
        with (output_dir / f"fold_{fold_index:02d}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["slide_id", "partition"])
            writer.writerows(rows)

    manifest = {
        "dataset": str(config.data.dataset),
        "task_type": str(task_type),
        "n_splits": n_splits,
        "seed": seed,
        "strategy": split_strategy,
        "sample_count": len(paths),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
