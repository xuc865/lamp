#!/usr/bin/env bash
# Reviewer #1 Comment 6 — Mean ± std over multiple runs (5 seeds by default)
# Same as unified main rerun but emphasizes SEEDS=1..5 for statistics.
# After runs: python tools/rebuttal/collect_b2n_results.py --aggregate std
set -euo pipefail
source "$(dirname "$0")/common.sh"

export SEEDS="${SEEDS:-1 2 3 4 5}"
export TAG=multi_seed_stats
export DATASETS="${DATASETS:-${B2N_DATASETS}}"
export IMB_LIST="${IMB_LIST:-${IMB_RATIOS}}"
export SEED_LIST="${SEEDS}"
export CFG_YAML="$(rebuttal_cfg unified_b2n)"
export EXTRA_OPTS=""

bash "$(dirname "$0")/lib/run_b2n_grid.sh"

COLLECT_LOG="$(step_log_file r1_c6_collect)"
run_python_logged "${COLLECT_LOG}" python "${REPO_ROOT}/tools/rebuttal/collect_b2n_results.py" \
  --root "${OUT}/b2n" \
  --aggregate mean_std \
  --out "${OUT}/tables/r1_c6_mean_std.csv" || warn "collect failed (see ${COLLECT_LOG})"

log "Done R1-C6."
