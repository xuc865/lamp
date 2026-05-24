#!/usr/bin/env bash
# Reviewer #3 Comment 1 — Feature / representation visualization (t-SNE, retrieval maps)
# Trains LAMP if needed, then exports features for visualization notebooks
set -euo pipefail
source "$(dirname "$0")/common.sh"

CFG="$(rebuttal_cfg unified_b2n)"
DATASETS="${DATASETS:-caltech101 food101 imagenet}"
IMB=10
SEED=1
VIZ_OUT="${OUT}/visualization/r3_c1"
mkdir -p "${VIZ_OUT}"

for ds in ${DATASETS}; do
  MODEL_DIR="$(b2n_train_dir "$ds" "$IMB" "$SEED")"
  if [[ ! -d "${MODEL_DIR}/MultiModalPromptLearner" ]]; then
    run_b2n_full "$ds" "$IMB" "$SEED" "$CFG"
  fi
  VLOG="$(step_log_file "r3_c1_export_${ds}")"
  run_python_logged "${VLOG}" python "${REPO_ROOT}/tools/rebuttal/export_features.py" \
    --root "${DATA}" \
    --dataset "${ds}" \
    --model-dir "${MODEL_DIR}" \
    --config-file "${CFG}" \
    --output-dir "${VIZ_OUT}/${ds}" \
    --split train test \
    --subsample-classes base new \
    --max-samples 2000
done

log "Done R3-C1. Features saved under ${VIZ_OUT}/ (use t-SNE / UMAP offline)."
