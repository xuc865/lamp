#!/usr/bin/env bash
# Reviewer #1 Comment 1 — Base-to-New transductive LBO calibration ablation
# Compare: (A) LAMP with new-class unlabeled LBO calibration (default)
#          (B) LAMP without calibration (inductive-style new test)
# Optional: run baselines under the same protocol (Candle / MaPLe with LA)
#
# Outputs:
#   ${OUT}/b2n/.../TAG=calib_on|calib_off/...
set -euo pipefail
source "$(dirname "$0")/common.sh"

CFG="$(rebuttal_cfg unified_b2n)"
# Representative subset for quick rebuttal; set DATASETS="${B2N_DATASETS}" for full table
DATASETS="${DATASETS:-caltech101 oxford_flowers food101 fgvc_aircraft imagenet}"
IMB_LIST="${IMB_LIST:-10 20}"
SEED_LIST="${SEED_LIST:-1 2 3}"

log "=== R1-C1a: LAMP + new-class LBO calibration (transductive) ==="
export TAG=calib_on
export DATASETS IMB_LIST SEED_LIST
export CFG_YAML="${CFG}"
export EXTRA_OPTS="TRAINER.LAMP.NEW_CLASS_LBO_CALIB True"
bash "$(dirname "$0")/lib/run_b2n_grid.sh"

log "=== R1-C1b: LAMP w/o new-class LBO calibration ==="
export TAG=calib_off
export EXTRA_OPTS="TRAINER.LAMP.NEW_CLASS_LBO_CALIB False"
bash "$(dirname "$0")/lib/run_b2n_grid.sh"

log "=== R1-C1c (optional): baselines on same B2N protocol — uncomment to run ==="
# for BT in ${BASELINE_TRAINERS}; do
#   case "$BT" in
#     Candle) BCFG="$(cfg_path vit_b16_bs128_lr0.003)" ;;
#     MaPLe)  BCFG="$(cfg_path ../MaPLe/vit_b16_c2_ep5_batch4_2ctx)" ;;
#     MMA)    BCFG="$(cfg_path ../MultiModalAdapter/vit_b16_ep5)" ;;
#     TCP)    BCFG="$(cfg_path ../TCP/vit_b16_ep100_ctxv1)" ;;
#   esac
#   for ds in ${DATASETS}; do
#     for imb in ${IMB_LIST}; do
#       for seed in ${SEED_LIST}; do
#         run_baseline_train "$BT" "$ds" "$imb" "$seed" "$BCFG"
#       done
#     done
#   done
# done

log "Done R1-C1. Summarize HM-A / HM-M with: python tools/rebuttal/collect_b2n_results.py --root ${OUT}/b2n"
