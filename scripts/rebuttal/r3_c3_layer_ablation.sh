#!/usr/bin/env bash
# Reviewer #3 Comment 3 — Layer insertion ablation
#   early [1-6] | mid [4-8] | late [6-12] (default) | all [1-12]
set -euo pipefail
source "$(dirname "$0")/common.sh"

REBUTTAL_DIR="$(dirname "$0")/../../configs/trainers/PromptLT/rebuttal"
DATASETS="${DATASETS:-caltech101 food101 imagenet}"
IMB_LIST="${IMB_LIST:-10 20}"
SEED_LIST="${SEED_LIST:-1 2 3}"

declare -A LAYER_CFG=(
  [early]="${REBUTTAL_DIR}/layers_early.yaml"
  [mid]="${REBUTTAL_DIR}/layers_mid.yaml"
  [late]="${REBUTTAL_DIR}/layers_late.yaml"
  [all]="${REBUTTAL_DIR}/layers_all.yaml"
)

for name in early mid late all; do
  cfg="${LAYER_CFG[$name]}"
  log "=== R3-C3: layers=${name} ==="
  export TAG="layers_${name}"
  export DATASETS IMB_LIST SEED_LIST
  export CFG_YAML="${cfg}"
  export EXTRA_OPTS=""
  bash "$(dirname "$0")/lib/run_b2n_grid.sh"
done

log "Done R3-C3."
