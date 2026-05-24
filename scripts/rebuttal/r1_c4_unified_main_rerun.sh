#!/usr/bin/env bash
# Reviewer #1 Comment 4 — Rerun main B2N tables with unified hyper-parameters
# Uses configs/trainers/PromptLT/rebuttal/unified_b2n.yaml
# Full grid: all B2N datasets x imb {10,20,50} x seeds {1..5}
set -euo pipefail
source "$(dirname "$0")/common.sh"

CFG="$(rebuttal_cfg unified_b2n)"
export TAG=unified_main
export DATASETS="${DATASETS:-${B2N_DATASETS}}"
export IMB_LIST="${IMB_LIST:-${IMB_RATIOS}}"
export SEED_LIST="${SEED_LIST:-${SEEDS}}"
export CFG_YAML="${CFG}"
export EXTRA_OPTS=""

bash "$(dirname "$0")/lib/run_b2n_grid.sh"

log "Done R1-C4. Export hyper-param table:"
log "  cat configs/trainers/PromptLT/rebuttal/unified_b2n.yaml > ${OUT}/hyperparam_table_unified.yaml"
