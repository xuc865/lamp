#!/usr/bin/env bash
# Reviewer #3 Comment 4 — Extended efficiency vs CoOp, CoCoOp, MaPLe, TCP, MMA, Candle, LAMP
# Multiple datasets; train time, inference time, peak GPU memory, tunable params
set -euo pipefail
source "$(dirname "$0")/common.sh"

BENCH_OUT="${OUT}/efficiency/r3_c4"
mkdir -p "${BENCH_OUT}"

TRAINERS="${EFF_TRAINERS:-LAMP Candle MaPLe MMA TCP CoOp CoCoOp}"
# Note: CoOp/CoCoOp need configs under configs/trainers/CoOp — add if available in your fork

for ds in ${EFF_DATASETS}; do
  for trainer in ${TRAINERS}; do
    case "$trainer" in
      LAMP)   cfg="$(rebuttal_cfg unified_b2n)" ;;
      Candle) cfg="$(cfg_path vit_b16_bs128_lr0.003)" ;;
      MaPLe)  cfg="${REPO_ROOT}/configs/trainers/MaPLe/vit_b16_c2_ep5_batch4_2ctx.yaml" ;;
      MMA)    cfg="${REPO_ROOT}/configs/trainers/MultiModalAdapter/vit_b16_ep5.yaml" ;;
      TCP)    cfg="${REPO_ROOT}/configs/trainers/TCP/vit_b16_ep100_ctxv1.yaml" ;;
      CoOp|CoCoOp)
        warn "Skip ${trainer}: add trainer config to repo or remove from EFF_TRAINERS"
        continue
        ;;
      *) warn "Unknown trainer ${trainer}"; continue ;;
    esac
    BLOG="$(step_log_file "eff_r3_${trainer}_${ds}")"
    run_python_logged "${BLOG}" python "${REPO_ROOT}/tools/rebuttal/benchmark_efficiency.py" \
      --root "${DATA}" \
      --dataset "${ds}" \
      --trainer "${trainer}" \
      --config-file "${cfg}" \
      --output "${BENCH_OUT}/${trainer}_${ds}.json" \
      --train-batches 100 \
      --eval-batches 50 \
      --count-params
  done
done

python "${REPO_ROOT}/tools/rebuttal/summarize_efficiency.py" \
  --input-dir "${BENCH_OUT}" \
  --out "${OUT}/tables/r3_c4_efficiency.csv" || true

log "Done R3-C4."
