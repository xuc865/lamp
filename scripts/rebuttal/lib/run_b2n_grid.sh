#!/usr/bin/env bash
# Grid runner: datasets x imb x seeds
# Env: DATASETS, IMB_LIST, SEED_LIST, CFG_YAML, EXTRA_OPTS (space-separated yacs opts)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"

DATASETS="${DATASETS:?set DATASETS}"
IMB_LIST="${IMB_LIST:?set IMB_LIST}"
SEED_LIST="${SEED_LIST:-${SEEDS}}"
CFG_YAML="${CFG_YAML:?set CFG_YAML}"
EXTRA_OPTS="${EXTRA_OPTS:-}"

if [[ -n "${EXTRA_OPTS// }" ]]; then
  read -r -a _opts <<< "${EXTRA_OPTS}"
else
  _opts=()
fi
for ds in ${DATASETS}; do
  for imb in ${IMB_LIST}; do
    for seed in ${SEED_LIST}; do
      run_b2n_full "$ds" "$imb" "$seed" "$CFG_YAML" "${_opts[@]}"
    done
  done
done
