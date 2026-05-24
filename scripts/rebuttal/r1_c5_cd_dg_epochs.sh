#!/usr/bin/env bash
# Reviewer #1 Comment 5 — Cross-dataset (CD) & domain generalization (DG) epoch study
# Train long-tailed ImageNet (source), eval on target domains / datasets.
# Compare MAX_EPOCH in {1, 10, 50} to clarify appendix "1 epoch" setting.
set -euo pipefail
source "$(dirname "$0")/common.sh"

SRC_CFG="$(cfg_path imb_vit_b16_imagenet)"
CD_CFG="$(cfg_path imb_vit_b16_cross_datasets)"
IMB=100
SHOTS=100

# ---------- Cross-dataset (LT-CDGB) ----------
CD_TARGETS="${CD_TARGETS:-caltech101 oxford_flowers stanford_cars food101 fgvc_aircraft sun397 dtd eurosat ucf101 oxford_pets}"

for EPOCHS in 1 10 50; do
  log "=== R1-C5 CD: train source epochs=${EPOCHS} ==="
  for seed in ${SEEDS}; do
    TRAIN_DIR="${OUT}/cd/train/imagenet/imb${IMB}/ep${EPOCHS}/seed${seed}"
    mkdir -p "${TRAIN_DIR}"
    run_python_logged "${TRAIN_DIR}/train.log" python "${REPO_ROOT}/train.py" \
      --root "${DATA}" --seed "${seed}" --trainer "${TRAINER}" \
      --dataset-config-file "${REPO_ROOT}/configs/datasets/imagenet.yaml" \
      --config-file "${SRC_CFG}" \
      --output-dir "${TRAIN_DIR}" \
      OPTIM.MAX_EPOCH "${EPOCHS}" \
      DATASET.IMBALANCE_RATIO "${IMB}" \
      DATASET.NUM_SHOTS "${SHOTS}" \
      DATASET.SUBSAMPLE_CLASSES all \
      TASK CD TRAINER.TASK XD TRAINER.PHASE train

    for tgt in ${CD_TARGETS}; do
      EVAL_DIR="${OUT}/cd/eval/ep${EPOCHS}/seed${seed}/${tgt}"
      mkdir -p "${EVAL_DIR}"
      run_python_logged "${EVAL_DIR}/eval.log" python "${REPO_ROOT}/train.py" \
        --root "${DATA}" --seed "${seed}" --trainer "${TRAINER}" \
        --dataset-config-file "${REPO_ROOT}/configs/datasets/imagenet.yaml" \
        --dataset-new-config-file "${REPO_ROOT}/configs/datasets/${tgt}_new.yaml" \
        --config-file "${CD_CFG}" \
        --output-dir "${EVAL_DIR}" \
        --model-dir "${TRAIN_DIR}" --load-epoch "${EPOCHS}" --eval-only \
        DATASET.IMBALANCE_RATIO "${IMB}" DATASET.NUM_SHOTS "${SHOTS}" \
        TASK CD TRAINER.TASK XD TRAINER.PHASE test
    done
  done
done

# ---------- Domain generalization (LT-DGB) ----------
DG_TARGETS="${DG_TARGETS:-imagenet_a imagenetv2 imagenet_sketch imagenet_r}"

for EPOCHS in 1 10 50; do
  log "=== R1-C5 DG: train source epochs=${EPOCHS} ==="
  for seed in ${SEEDS}; do
    TRAIN_DIR="${OUT}/dg/train/imagenet/imb${IMB}/ep${EPOCHS}/seed${seed}"
    mkdir -p "${TRAIN_DIR}"
    run_python_logged "${TRAIN_DIR}/train.log" python "${REPO_ROOT}/train.py" \
      --root "${DATA}" --seed "${seed}" --trainer "${TRAINER}" \
      --dataset-config-file "${REPO_ROOT}/configs/datasets/imagenet.yaml" \
      --config-file "${SRC_CFG}" \
      --output-dir "${TRAIN_DIR}" \
      OPTIM.MAX_EPOCH "${EPOCHS}" \
      DATASET.IMBALANCE_RATIO "${IMB}" \
      DATASET.NUM_SHOTS "${SHOTS}" \
      DATASET.SUBSAMPLE_CLASSES all \
      TASK CD TRAINER.TASK XD TRAINER.PHASE train

    for tgt in ${DG_TARGETS}; do
      EVAL_DIR="${OUT}/dg/eval/ep${EPOCHS}/seed${seed}/${tgt}"
      mkdir -p "${EVAL_DIR}"
      run_python_logged "${EVAL_DIR}/eval.log" python "${REPO_ROOT}/train.py" \
        --root "${DATA}" --seed "${seed}" --trainer "${TRAINER}" \
        --dataset-config-file "${REPO_ROOT}/configs/datasets/imagenet.yaml" \
        --dataset-new-config-file "${REPO_ROOT}/configs/datasets/${tgt}_new.yaml" \
        --config-file "${CD_CFG}" \
        --output-dir "${EVAL_DIR}" \
        --model-dir "${TRAIN_DIR}" --load-epoch "${EPOCHS}" --eval-only \
        DATASET.IMBALANCE_RATIO "${IMB}" DATASET.NUM_SHOTS "${SHOTS}" \
        TASK CD TRAINER.TASK XD TRAINER.PHASE test
    done
  done
done

log "Done R1-C5."
