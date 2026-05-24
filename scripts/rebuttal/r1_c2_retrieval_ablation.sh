#!/usr/bin/env bash
# Reviewer #1 Comment 2 — MPP retrieval query ablation
#   visual-only (default) | text-only | joint visual-text
# Metrics: HM-A, HM-M on long-tailed B2N (report via collect script)
set -euo pipefail
source "$(dirname "$0")/common.sh"

CFG="$(rebuttal_cfg unified_b2n)"
DATASETS="${DATASETS:-caltech101 oxford_flowers stanford_cars food101 imagenet}"
IMB_LIST="${IMB_LIST:-10 20}"
SEED_LIST="${SEED_LIST:-1 2 3}"

for MODE in visual text joint; do
  log "=== R1-C2: retrieval=${MODE} ==="
  export TAG="retrieval_${MODE}"
  export DATASETS IMB_LIST SEED_LIST
  export CFG_YAML="${CFG}"
  export EXTRA_OPTS="TRAINER.LAMP.RETRIEVAL_MODE ${MODE}"
  bash "$(dirname "$0")/lib/run_b2n_grid.sh"
done

log "Done R1-C2."
