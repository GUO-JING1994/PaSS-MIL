# Fixed Cross-Validation Splits

Each task directory contains five `fold_XX.csv` files with `slide_id` and
`partition` columns. They record the final cross-validation membership for the
matched PyG graph set used by the project. `manifest.json` records the task,
sample count, seed, and split strategy.

When `cv.enabled=true`, task configurations load these files through
`cv.predefined_split_dir`. The loader rejects a split when its slide identifiers
do not exactly match the available PyG graphs. This avoids silent changes due to
missing, extra, or renamed features.
