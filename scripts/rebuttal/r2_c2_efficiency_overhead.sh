#!/usr/bin/env bash
# Reviewer #2 Comment 2 — Training / inference overhead of dynamic retrieval
# Delegates to tools/rebuttal/benchmark_efficiency.py (same hardware, batch size)
set -euo pipefail
source "$(dirname "$0")/common.sh"

BENCH_OUT="${OUT}/efficiency/r2_c2"
mkdir -p "${BENCH_OUT}"

for ds in ${EFF_DATASETS}; do
  for trainer in LAMP Candle MaPLe MMA; do
  case "$trainer" in
    LAMP)   cfg="$(rebuttal_cfg unified_b2n)" ;;
    Candle) cfg="$(cfg_path vit_b16_bs128_lr0.003)" ;;
    MaPLe)  cfg="${REPO_ROOT}/configs/trainers/MaPLe/vit_b16_c2_ep5_batch4_2ctx.yaml" ;;
    MMA)    cfg="${REPO_ROOT}/configs/trainers/MultiModalAdapter/vit_b16_ep5.yaml" ;;
  esac
  log "Benchmark ${trainer} on ${ds}"
  BLOG="$(step_log_file "eff_r2_${trainer}_${ds}")"
  run_python_logged "${BLOG}" python "${REPO_ROOT}/tools/rebuttal/benchmark_efficiency.py" \
    --root "${DATA}" \
    --dataset "${ds}" \
    --trainer "${trainer}" \
    --config-file "${cfg}" \
    --output "${BENCH_OUT}/${trainer}_${ds}.json" \
    --train-batches 50 \
    --eval-batches 20 \
    || warn "Benchmark failed for ${trainer}/${ds}"
  done
done

log "Done R2-C2. Results in ${BENCH_OUT}/"
