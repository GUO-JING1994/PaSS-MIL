#!/usr/bin/env bash
set -euo pipefail

config_path="${1:-configs/tasks/classification/brca.yaml}"
python_bin="${PYTHON_BIN:-python}"
output_root="${PASSMIL_OUTPUT_ROOT:-outputs}"
cv_seed="${CV_SEED:-2026}"
cv_folds="${CV_FOLDS:-5}"

if [[ ! -f "${config_path}" ]]; then
  echo "Configuration not found: ${config_path}" >&2
  exit 1
fi

run_variant() {
  local tag="$1"
  shift
  PASSMIL_OUTPUT_ROOT="${output_root}/ablations" \
    "${python_bin}" train.py \
      --config "${config_path}" \
      --override "project.output_tag=${tag}" \
      --override "cv.enabled=true" \
      --override "cv.n_splits=${cv_folds}" \
      --override "cv.seed=${cv_seed}" \
      "$@"
}

run_variant "full"
run_variant "no_structural_regularizer" \
  --override "ablation.enabled=false" \
  --override "train.lambda_entropy=0.0" \
  --override "train.lambda_budget=0.0" \
  --override "train.lambda_smooth=0.0"
run_variant "unmodulated_mamba" \
  --override "ablation.enabled=true" \
  --override "ablation.replace_block_x=standard" \
  --override "train.lambda_entropy=0.0" \
  --override "train.lambda_budget=0.0" \
  --override "train.lambda_smooth=0.0"
