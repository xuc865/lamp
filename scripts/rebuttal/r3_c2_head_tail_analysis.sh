#!/usr/bin/env bash
# Reviewer #3 Comment 2 — Head vs tail: class features & prompt activation by frequency group
set -euo pipefail
source "$(dirname "$0")/common.sh"

CFG="$(rebuttal_cfg unified_b2n)"
DATASETS="${DATASETS:-imagenet food101}"
IMB=10
SEED=1
AN_OUT="${OUT}/analysis/r3_c2"

for ds in ${DATASETS}; do
  MODEL_DIR="$(b2n_train_dir "$ds" "$IMB" "$SEED")"
  if [[ ! -d "${MODEL_DIR}/MultiModalPromptLearner" ]]; then
    run_b2n_full "$ds" "$IMB" "$SEED" "$CFG" \
      TRAINER.LAMP.LOG_LBO_STATS True \
      TRAINER.LAMP.LBO_STATS_DIR "$(b2n_train_dir "$ds" "$IMB" "$SEED" headtail)/lbo_stats"
  fi
  mkdir -p "${AN_OUT}/${ds}"
  ALOG="$(step_log_file "r3_c2_${ds}")"
  run_python_logged "${ALOG}" python "${REPO_ROOT}/tools/rebuttal/head_tail_analysis.py" \
    --root "${DATA}" \
    --dataset "${ds}" \
    --model-dir "${MODEL_DIR}" \
    --config-file "${CFG}" \
    --imbalance-ratio "${IMB}" \
    --output-dir "${AN_OUT}/${ds}" \
    --head-ratio 0.2
done

log "Done R3-C2. See ${AN_OUT}/"
