#!/usr/bin/env bash
# Run ALL rebuttal experiments in priority order with full logs + artifacts on disk.
#
# Usage:
#   export DATA=/path/to/datasets
#   export OUT=/path/to/rebuttal_outputs
#   bash scripts/rebuttal/run_all_rebuttal.sh
#
# Quick smoke (subset, ~1–2 GPUs·days depending on data):
#   QUICK=1 bash scripts/rebuttal/run_all_rebuttal.sh
#
# Stop on first failure (default): CONTINUE_ON_FAIL=0
# Keep going:                  CONTINUE_ON_FAIL=1
#
# Skip phases already done: SKIP_P0=1 SKIP_P1=1 ...
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=common.sh
source "${ROOT}/common.sh"

if [[ "${DATA}" == "/path/to/datasets" ]]; then
  echo "[error] Set DATA to your dataset root, e.g. export DATA=/data/datasets"
  exit 1
fi

export REBUTTAL_RUN_ID="${REBUTTAL_RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
export LOG_ROOT="${LOG_ROOT:-${OUT}/logs}"
export REBUTTAL_MANIFEST="${OUT}/runs/${REBUTTAL_RUN_ID}/manifest.tsv"
mkdir -p "${OUT}/runs/${REBUTTAL_RUN_ID}" "${OUT}/tables" "${LOG_ROOT}/${REBUTTAL_RUN_ID}"

printf 'timestamp\texit_code\tlog_file\n' >"${REBUTTAL_MANIFEST}"
cp "${REPO_ROOT}/configs/trainers/PromptLT/rebuttal/unified_b2n.yaml" \
  "${OUT}/runs/${REBUTTAL_RUN_ID}/hyperparam_unified_b2n.yaml" 2>/dev/null || true

{
  echo "REBUTTAL_RUN_ID=${REBUTTAL_RUN_ID}"
  echo "DATA=${DATA}"
  echo "OUT=${OUT}"
  echo "QUICK=${QUICK:-0}"
  echo "SEEDS=${SEEDS}"
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
} >"${OUT}/runs/${REBUTTAL_RUN_ID}/env.txt"

if [[ "${QUICK:-0}" == "1" ]]; then
  export DATASETS="${DATASETS:-caltech101 food101 imagenet}"
  export IMB_LIST="${IMB_LIST:-10}"
  export SEED_LIST="${SEED_LIST:-1 2}"
  export SEEDS="${SEEDS:-1 2}"
  export EPOCHS_B2N="${EPOCHS_B2N:-10}"
  export LOAD_EPOCH="${LOAD_EPOCH:-10}"
  log "QUICK=1: reduced datasets / epochs / seeds"
fi

run_phase() {
  local phase_id="$1"
  local skip_var="SKIP_${phase_id}"
  if [[ "${!skip_var:-0}" == "1" ]]; then
    log "Skip ${phase_id} (${skip_var}=1)"
    return 0
  fi
  local script_name="$2"
  local logf
  logf="$(step_log_file "${phase_id}_${script_name%.sh}")"
  log "======== Phase ${phase_id}: ${script_name} ========"
  if run_python_logged "${logf}" bash "${ROOT}/${script_name}"; then
    log "Phase ${phase_id} OK"
  else
    local ec=$?
    warn "Phase ${phase_id} FAILED (exit ${ec}), see ${logf}"
    if [[ "${CONTINUE_ON_FAIL}" != "1" ]]; then
      exit "${ec}"
    fi
  fi
}

collect_all_results() {
  local clog
  clog="$(step_log_file "collect_results")"
  run_python_logged "${clog}" python "${REPO_ROOT}/tools/rebuttal/collect_b2n_results.py" \
    --root "${OUT}/b2n" \
    --aggregate mean_std \
    --out "${OUT}/tables/${REBUTTAL_RUN_ID}_b2n_mean_std.csv" || true
  run_python_logged "${clog}" python "${REPO_ROOT}/tools/rebuttal/collect_b2n_results.py" \
    --root "${OUT}/b2n" \
    --out "${OUT}/tables/${REBUTTAL_RUN_ID}_b2n_all.csv" || true
  if [[ -d "${OUT}/efficiency" ]]; then
    run_python_logged "${clog}" python "${REPO_ROOT}/tools/rebuttal/summarize_efficiency.py" \
      --input-dir "${OUT}/efficiency" \
      --out "${OUT}/tables/${REBUTTAL_RUN_ID}_efficiency.csv" || true
  fi
}

log "Run ID: ${REBUTTAL_RUN_ID}"
log "Logs:   ${LOG_ROOT}/${REBUTTAL_RUN_ID}/"
log "Output: ${OUT}/"
log "Manifest: ${REBUTTAL_MANIFEST}"

# ---------- Priority P0: core rebuttal claims (run first) ----------
# R1-C1 transductive LBO calibration on/off
# R1-C2 retrieval visual / text / joint
run_phase "P0" "r1_c1_b2n_lbo_calibration.sh"
run_phase "P0" "r1_c2_retrieval_ablation.sh"

# ---------- Priority P1: unified config + mechanism ablations ----------
run_phase "P1" "r1_c4_unified_main_rerun.sh"
run_phase "P1" "r1_c3_lbo_activation_analysis.sh"
run_phase "P1" "r3_c3_layer_ablation.sh"

# ---------- Priority P2: statistics & small datasets ----------
run_phase "P2" "r1_c6_multi_seed_stats.sh"
run_phase "P2" "r2_c1_small_dataset_stability.sh"

# ---------- Priority P3: cross-dataset / domain-generalization epochs ----------
run_phase "P3" "r1_c5_cd_dg_epochs.sh"

# ---------- Priority P4: analysis (uses checkpoints from above) ----------
run_phase "P4" "r3_c2_head_tail_analysis.sh"
run_phase "P4" "r3_c1_visualization_export.sh"

# ---------- Priority P5: efficiency (independent of full training) ----------
run_phase "P5" "r2_c2_efficiency_overhead.sh"
run_phase "P5" "r3_c4_efficiency_extended.sh"

collect_all_results

log "All phases finished."
log "Artifacts:"
log "  - Per-job logs:     ${LOG_ROOT}/${REBUTTAL_RUN_ID}/*.log"
log "  - Train/test logs:  \${OUT}/b2n/**/train.log, test_base.log, test_new.log"
log "  - Metrics JSON:     \${OUT}/b2n/**/metrics_*.json"
log "  - Checkpoints:      \${OUT}/b2n/**/MultiModalPromptLearner/"
log "  - LBO stats:        \${OUT}/b2n/**/lbo_stats/*.jsonl"
log "  - Summary tables:   ${OUT}/tables/${REBUTTAL_RUN_ID}_*.csv"
log "  - Run manifest:     ${REBUTTAL_MANIFEST}"
