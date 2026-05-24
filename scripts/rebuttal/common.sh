#!/usr/bin/env bash
# Shared settings for all rebuttal experiments.
# Usage:
#   export DATA=/path/to/datasets
#   export OUT=/path/to/rebuttal_outputs
#   source scripts/rebuttal/common.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PROMPTLT_ROOT="${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

# ---------- user paths (override before sourcing) ----------
export DATA="${DATA:-/path/to/datasets}"
export OUT="${OUT:-${REPO_ROOT}/output/rebuttal}"

# ---------- training defaults ----------
export TRAINER="${TRAINER:-LAMP}"
export CFG_PKG="${CFG_PKG:-PromptLT}"          # configs live under configs/trainers/PromptLT
export CFG_REBUTTAL="${CFG_REBUTTAL:-${CFG_PKG}/rebuttal}"

export SEEDS="${SEEDS:-1 2 3 4 5}"
export IMB_RATIOS="${IMB_RATIOS:-10 20 50}"
export SHOTS="${SHOTS:-16}"
export EPOCHS_B2N="${EPOCHS_B2N:-50}"
export LOAD_EPOCH="${LOAD_EPOCH:-50}"

# B2N datasets (Table 2/3 style)
export B2N_DATASETS="${B2N_DATASETS:-caltech101 oxford_flowers stanford_cars food101 fgvc_aircraft sun397 dtd eurosat ucf101 imagenet}"

# Small / efficiency subsets
export SMALL_DATASETS="${SMALL_DATASETS:-fgvc_aircraft dtd eurosat}"
export EFF_DATASETS="${EFF_DATASETS:-eurosat caltech101 food101 imagenet oxford_flowers}"

# Baselines for fair comparison (Reviewer #1 Comment 1 / #3 Comment 4)
export BASELINE_TRAINERS="${BASELINE_TRAINERS:-Candle MaPLe MMA TCP}"

# GPU
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# Logging / run manifest (set by run_all_rebuttal.sh)
export REBUTTAL_RUN_ID="${REBUTTAL_RUN_ID:-}"
export LOG_ROOT="${LOG_ROOT:-${OUT}/logs}"
export CONTINUE_ON_FAIL="${CONTINUE_ON_FAIL:-0}"

log() { printf '\033[1;32m[rebuttal]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[rebuttal]\033[0m %s\n' "$*"; }

# Full stdout/stderr tee to log file; also append to master manifest.
run_python_logged() {
  local log_file="$1"
  shift
  mkdir -p "$(dirname "${log_file}")"
  {
    echo "=========="
    echo "TIME_START=$(date -Iseconds 2>/dev/null || date)"
    echo "PWD=${REPO_ROOT}"
    echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
    echo "CMD=$*"
    echo "=========="
  } >>"${log_file}"
  set +e
  (
    cd "${REPO_ROOT}" || exit 1
    "$@"
  ) 2>&1 | tee -a "${log_file}"
  local ec=${PIPESTATUS[0]}
  set -e
  {
    echo "TIME_END=$(date -Iseconds 2>/dev/null || date)"
    echo "EXIT_CODE=${ec}"
    echo ""
  } >>"${log_file}"
  if [[ -n "${REBUTTAL_MANIFEST:-}" ]]; then
    printf '%s\t%s\t%s\n' "$(date -Iseconds 2>/dev/null || date)" "${ec}" "${log_file}" >>"${REBUTTAL_MANIFEST}"
  fi
  return "${ec}"
}

step_log_file() {
  local step_name="$1"
  local run_id="${REBUTTAL_RUN_ID:-manual}"
  echo "${LOG_ROOT}/${run_id}/${step_name}.log"
}

cfg_path() {
  local name="$1"
  echo "${REPO_ROOT}/configs/trainers/${CFG_PKG}/${name}.yaml"
}

rebuttal_cfg() {
  local name="$1"
  echo "${REPO_ROOT}/configs/trainers/${CFG_REBUTTAL}/${name}.yaml"
}

b2n_train_dir() {
  local dataset="$1" imb="$2" seed="$3" tag="${4:-}"
  local sub="train_base"
  if [[ -n "$tag" ]]; then
    echo "${OUT}/b2n/${sub}/${dataset}/imb${imb}/shots${SHOTS}/${TRAINER}/${tag}/seed${seed}"
  else
    echo "${OUT}/b2n/${sub}/${dataset}/imb${imb}/shots${SHOTS}/${TRAINER}/seed${seed}"
  fi
}

b2n_test_dir() {
  local dataset="$1" imb="$2" seed="$3" split="$4" tag="${5:-}"
  local sub="test_${split}"
  if [[ -n "$tag" ]]; then
    echo "${OUT}/b2n/${sub}/${dataset}/imb${imb}/shots${SHOTS}/${TRAINER}/${tag}/seed${seed}"
  else
    echo "${OUT}/b2n/${sub}/${dataset}/imb${imb}/shots${SHOTS}/${TRAINER}/seed${seed}"
  fi
}

run_lamp_train() {
  local dataset="$1" imb="$2" seed="$3" cfg_yaml="$4"
  shift 4
  local extra_opts=("$@")
  local out_dir
  out_dir="$(b2n_train_dir "$dataset" "$imb" "$seed" "${TAG:-}")"
  mkdir -p "$out_dir"
  log "TRAIN ${dataset} imb=${imb} seed=${seed} -> ${out_dir}"
  local logf="${out_dir}/train.log"
  run_python_logged "${logf}" python "${REPO_ROOT}/train.py" \
    --root "${DATA}" \
    --seed "${seed}" \
    --trainer "${TRAINER}" \
    --dataset-config-file "${REPO_ROOT}/configs/datasets/${dataset}.yaml" \
    --config-file "${cfg_yaml}" \
    --output-dir "${out_dir}" \
    OPTIM.MAX_EPOCH "${EPOCHS_B2N}" \
    DATASET.IMBALANCE_RATIO "${imb}" \
    DATASET.NUM_SHOTS "${SHOTS}" \
    DATASET.SUBSAMPLE_CLASSES base \
    TASK B2N \
    TRAINER.PHASE train \
    TRAINER.TASK B2N \
    ${extra_opts[@]+"${extra_opts[@]}"}
}

run_lamp_test() {
  local dataset="$1" imb="$2" seed="$3" split="$4" cfg_yaml="$5"
  shift 5
  local extra_opts=("$@")
  local model_dir out_dir
  model_dir="$(b2n_train_dir "$dataset" "$imb" "$seed" "${TAG:-}")"
  out_dir="$(b2n_test_dir "$dataset" "$imb" "$seed" "$split" "${TAG:-}")"
  mkdir -p "$out_dir"
  log "TEST ${dataset} imb=${imb} seed=${seed} split=${split} -> ${out_dir}"
  local logf="${out_dir}/test_${split}.log"
  run_python_logged "${logf}" python "${REPO_ROOT}/train.py" \
    --root "${DATA}" \
    --seed "${seed}" \
    --trainer "${TRAINER}" \
    --dataset-config-file "${REPO_ROOT}/configs/datasets/${dataset}.yaml" \
    --config-file "${cfg_yaml}" \
    --output-dir "${out_dir}" \
    --model-dir "${model_dir}" \
    --load-epoch "${LOAD_EPOCH}" \
    --eval-only \
    DATASET.IMBALANCE_RATIO "${imb}" \
    DATASET.NUM_SHOTS "${SHOTS}" \
    DATASET.SUBSAMPLE_CLASSES "${split}" \
    TASK B2N \
    TRAINER.PHASE test \
    TRAINER.TASK B2N \
    ${extra_opts[@]+"${extra_opts[@]}"}
}

run_b2n_full() {
  local dataset="$1" imb="$2" seed="$3" cfg_yaml="$4"
  shift 4
  local extra=("$@")
  run_lamp_train "$dataset" "$imb" "$seed" "$cfg_yaml" "${extra[@]}"
  run_lamp_test "$dataset" "$imb" "$seed" base "$cfg_yaml" "${extra[@]}"
  run_lamp_test "$dataset" "$imb" "$seed" new "$cfg_yaml" "${extra[@]}"
}

run_baseline_train() {
  local trainer="$1" dataset="$2" imb="$3" seed="$4" cfg_yaml="$5"
  shift 5
  local out="${OUT}/b2n/train_base/${dataset}/imb${imb}/shots${SHOTS}/${trainer}/seed${seed}"
  mkdir -p "$out"
  log "BASELINE TRAIN ${trainer} ${dataset} seed=${seed}"
  python "${REPO_ROOT}/train.py" \
    --root "${DATA}" \
    --seed "${seed}" \
    --trainer "${trainer}" \
    --dataset-config-file "${REPO_ROOT}/configs/datasets/${dataset}.yaml" \
    --config-file "${cfg_yaml}" \
    --output-dir "${out}" \
    OPTIM.MAX_EPOCH "${EPOCHS_B2N}" \
    DATASET.IMBALANCE_RATIO "${imb}" \
    DATASET.NUM_SHOTS "${SHOTS}" \
    DATASET.SUBSAMPLE_CLASSES base \
    TASK B2N \
    TRAINER.PHASE train \
    TRAINER.TASK B2N \
    "$@"
}
