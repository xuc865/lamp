#!/usr/bin/env bash
# Master launcher for rebuttal experiments (run subsets in parallel on your cluster).
#   export DATA=/data/datasets OUT=/data/lamp_rebuttal
#   bash scripts/rebuttal/00_run_all.sh [section]
#
# Sections: r1 | r2 | r3 | all
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
SEC="${1:-all}"

run_r1() {
  bash "${ROOT}/r1_c1_b2n_lbo_calibration.sh"
  bash "${ROOT}/r1_c2_retrieval_ablation.sh"
  bash "${ROOT}/r1_c3_lbo_activation_analysis.sh"
  bash "${ROOT}/r1_c4_unified_main_rerun.sh"
  bash "${ROOT}/r1_c5_cd_dg_epochs.sh"
  bash "${ROOT}/r1_c6_multi_seed_stats.sh"
}

run_r2() {
  bash "${ROOT}/r2_c1_small_dataset_stability.sh"
  bash "${ROOT}/r2_c2_efficiency_overhead.sh"
}

run_r3() {
  bash "${ROOT}/r3_c1_visualization_export.sh"
  bash "${ROOT}/r3_c2_head_tail_analysis.sh"
  bash "${ROOT}/r3_c3_layer_ablation.sh"
  bash "${ROOT}/r3_c4_efficiency_extended.sh"
}

case "$SEC" in
  r1) run_r1 ;;
  r2) run_r2 ;;
  r3) run_r3 ;;
  all)
    run_r1
    run_r2
    run_r3
    ;;
  *)
    echo "Unknown section: $SEC (use r1|r2|r3|all)"
    exit 1
    ;;
esac
