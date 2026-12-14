# PaSS-MIL

PaSS-MIL is a multiple-instance learning method for whole-slide image analysis.
It estimates a graph-order structural signal for every patch, reorders the
patches with a spatial scan path, modulates bidirectional Mamba token updates,
and aggregates tokens with an independent ABMIL prediction head.

## Supported Tasks

Classification: BRACS 3-class, BRACS 7-class, BRCA subtype, LUAD-versus-LUSC,
and PANDA 6-class grading.

Survival prediction: BRCA, KIRC, KIRP, LUAD, and STAD. Classification reports
ACC, macro-F1, and AUC. Survival prediction reports C-index. All final task
configurations are under `configs/tasks/`.

## Environment

Create a CUDA-compatible Python environment, install the PyTorch build matching
your CUDA runtime, then install the repository requirements:

```bash
conda create -n passmil python=3.10 -y
conda activate passmil
python -m pip install --upgrade pip wheel ninja packaging "setuptools<82"
python -m pip install -r requirements.txt
```

`mamba-ssm` and `causal-conv1d` must match the installed PyTorch and CUDA
versions. When wheels are unavailable, build both projects from source with
`--no-build-isolation`; set `CUDA_HOME` to the CUDA toolkit root, set
`CAUSAL_CONV1D_FORCE_BUILD=TRUE` or `MAMBA_FORCE_BUILD=TRUE`, and limit parallel
jobs through `MAX_JOBS`. Verify the installation with:

```bash
python -c "import torch, causal_conv1d, mamba_ssm; print(torch.cuda.is_available())"
```

## Data Layout

Only metadata is tracked. Place slide features and generated PyG graphs outside
Git, then point the code to them with `PASSMIL_DATA_ROOT`.

```text
data/
  features/<dataset>/h5_files/        # CLAM-style H5 features, not tracked
  pyg/
    BRACS_pyg/
    BRCA_pyg/
    PANDA_pyg/
    LUAD_pyg/
    LUSC_pyg/
    KIRC_pyg/
    KIRP_pyg/
    STAD_pyg/                         # PyG .pt graphs, not tracked
metadata/
  labels/
    classification/
    survival/
```

Each feature H5 must contain patch features and patch coordinates. Each label
CSV uses `slide_id` and `label`; survival CSV files additionally use
`survival_months` and `censorship`. See `docs/data_layout.md` for graph fields,
scan paths, anchors, and patient-level split behavior.

## Feature Preparation

BRACS features are prepared from WSIs with the CLAM patch extraction workflow,
then encoded as CLAM-style H5 features with UNI2-h. For the other datasets, use
the official UNI2-h pre-extracted features distributed through Hugging Face or
the official UNI2-h release. Raw WSIs and pre-extracted features are not part
of this repository.

Convert H5 features to PyG graphs, region-level KNN edges, cached anchors, and
Hilbert/Raster/Snake/Zigzag scan permutations:

```bash
python preprocessing/h5_to_pyg.py \
  --h5_dir data/features/BRACS/h5_files \
  --output_dir data/pyg/BRACS_pyg \
  --csv_path metadata/labels/classification/BRACS_7.csv \
  --scan_mode hilbert \
  --anchor_mode cluster_medoid \
  --anchor_nums 16,32,40,48,64,80,96,128
```

## Five-Fold Reproduction

Set `PASSMIL_DATA_ROOT` to the directory containing the PyG dataset folders.
The task YAML is merged over `configs/base.yaml`; it keeps the final paper
hyperparameters, AMP setting, seed, checkpoint selection, loss, and metric.

```bash
export PASSMIL_DATA_ROOT=/path/to/pyg
export PASSMIL_OUTPUT_ROOT=outputs

python train.py \
  --config configs/tasks/classification/bracs_7class.yaml \
  --override cv.enabled=true \
  --override cv.n_splits=5 \
  --override cv.seed=2026
```

Use the corresponding YAML in `configs/tasks/classification/` or
`configs/tasks/survival/` for another task. Configurations that specify
`stratified_group` keep all slides from a patient in one fold. Survival bins
are fitted from uncensored training samples in each fold, with time-bin and
censorship strata used by the split protocol. Each run stores per-fold metrics
and a `cv_summary.json` with mean and standard deviation. Final memberships
are versioned in `metadata/splits/` and are validated against the available
PyG identifiers before training starts.

The BRCA classification folds use deterministic patient-level grouped
stratification with seed 2026.

## Optional Analyses

The default task YAMLs remain unchanged. The following optional launchers run
separate output directories using command-line overrides only:

```bash
bash scripts/run_ablation.sh configs/tasks/classification/brca.yaml
bash scripts/run_robustness_scan.sh configs/tasks/classification/brca.yaml
```

`run_ablation.sh` compares the full model with no structural regularization
and an unmodulated Mamba variant. `run_robustness_scan.sh` repeats the selected
task across the stored Hilbert, raster, zigzag, and snake scan orders. Both
scripts run five-fold CV by default and honor `PASSMIL_DATA_ROOT`,
`PASSMIL_OUTPUT_ROOT`, `PYTHON_BIN`, `CV_SEED`, and `CV_FOLDS`.

Optional benchmark execution is documented in `docs/benchmarks.md`:

```bash
bash scripts/run_benchmarks.sh configs/benchmark_config.yaml
```

## License

Original PaSS-MIL code is released under the MIT License. External baseline
adapters and optional source checkouts have their own license obligations;
read `third_party/LICENSES.md` before redistributing or enabling them.
