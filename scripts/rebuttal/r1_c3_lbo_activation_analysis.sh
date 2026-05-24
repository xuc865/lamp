#!/usr/bin/env bash
# Reviewer #1 Comment 3 — LBO prompt activation distribution during training
# Logs per-epoch JSONL under output/lbo_stats/ (no extra benchmark table required)
set -euo pipefail
source "$(dirname "$0")/common.sh"

CFG="$(rebuttal_cfg unified_b2n)"
DATASETS="${DATASETS:-imagenet food101}"
IMB_LIST="${IMB_LIST:-10}"
SEED_LIST="${SEED_LIST:-1}"

export TAG=lbo_activation_log
export DATASETS IMB_LIST SEED_LIST
export CFG_YAML="${CFG}"
export EXTRA_OPTS="TRAINER.LAMP.LOG_LBO_STATS True"

for ds in ${DATASETS}; do
  for imb in ${IMB_LIST}; do
    for seed in ${SEED_LIST}; do
      export TAG="lbo_act_${ds}_imb${imb}_s${seed}"
      run_lamp_train "$ds" "$imb" "$seed" "$CFG" \
        TRAINER.LAMP.LOG_LBO_STATS True \
        TRAINER.LAMP.LBO_STATS_DIR "$(b2n_train_dir "$ds" "$imb" "$seed" "${TAG}")/lbo_stats"
    done
  done
done

log "Done R1-C3. Plot with: python tools/rebuttal/plot_lbo_activation.py --root ${OUT}/b2n"
