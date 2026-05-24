#!/usr/bin/env bash
# Reviewer #2 Comment 1 — Stability on small datasets (FGVC-Aircraft, DTD, EuroSAT)
# 10 seeds, report mean ± std; optional prompt activation dumps
set -euo pipefail
source "$(dirname "$0")/common.sh"

CFG="$(rebuttal_cfg unified_b2n)"
export SEEDS="${SEEDS:-1 2 3 4 5 6 7 8 9 10}"
export DATASETS="${DATASETS:-fgvc_aircraft dtd eurosat}"
export IMB_LIST="${IMB_LIST:-10 20}"
export SEED_LIST="${SEEDS}"
export CFG_YAML="${CFG}"

log "=== R2-C1a: standard LAMP ==="
export TAG=small_ds_std
export EXTRA_OPTS="TRAINER.LAMP.LOG_LBO_STATS False"
bash "$(dirname "$0")/lib/run_b2n_grid.sh"

log "=== R2-C1b: with per-run LBO activation logs ==="
for ds in ${DATASETS}; do
  for imb in ${IMB_LIST}; do
    for seed in ${SEEDS}; do
      TAG="small_ds_act_${ds}_imb${imb}_s${seed}"
      run_b2n_full "$ds" "$imb" "$seed" "$CFG" \
        TRAINER.LAMP.LOG_LBO_STATS True \
        TRAINER.LAMP.LBO_STATS_DIR "$(b2n_train_dir "$ds" "$imb" "$seed" "${TAG}")/lbo_stats"
    done
  done
done

python "${REPO_ROOT}/tools/rebuttal/collect_b2n_results.py" \
  --root "${OUT}/b2n" --datasets "${DATASETS}" \
  --aggregate mean_std --out "${OUT}/tables/r2_c1_small_ds.csv" || true

log "Done R2-C1."
