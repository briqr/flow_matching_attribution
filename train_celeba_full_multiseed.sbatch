#!/bin/bash
#SBATCH --job-name=celeba-full-seeds
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=12
#SBATCH --time=12:00:00
#SBATCH --array=0
#SBATCH --output=%x-%A_%a.log
#SBATCH --error=%x-%A_%a.log

# Train the full-data reference. To train additional seeds, set SEEDS and --array.
#   SEEDS=1,2,3,4 sbatch --array=0-3%4 train_celeba_full_multiseed.sbatch

set -euo pipefail

RAE_ROOT="${RAE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
if [[ -n "${RAE_ENV:-}" ]]; then
    source "$RAE_ENV"
fi
MODEL_ROOT="${MODEL_ROOT:-$RAE_ROOT/checkpoints}"
CONFIG="${CONFIG:-$RAE_ROOT/configs/celeba_hq.yaml}"
DATA="${DATA:?Set DATA to the CelebA-HQ ImageFolder training split}"

TARGET_EPOCHS="${TARGET_EPOCHS:-700}"
PYTHON="${PYTHON:-python}"

IFS=',' read -r -a SEED_LIST <<< "${SEEDS:-0}"
NUM_SEEDS="${#SEED_LIST[@]}"

TASK="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"
if (( TASK < 0 || TASK >= NUM_SEEDS )); then
    echo "Array task ${TASK} out of range 0..$((NUM_SEEDS - 1))" >&2
    exit 2
fi

TRAIN_SEED="${SEED_LIST[$TASK]}"
EXPERIMENT_NAME="celeba_rae_full_seed${TRAIN_SEED}"
printf -v EPOCH_TAG "%07d" "${TARGET_EPOCHS}"
EXPECTED_CHECKPOINT="${MODEL_ROOT}/${EXPERIMENT_NAME}/checkpoints/ep-${EPOCH_TAG}.pt"

for REQUIRED in "${RAE_ROOT}/src/train.py" "${CONFIG}"; do
    test -f "${REQUIRED}" || { echo "Missing required file: ${REQUIRED}" >&2; exit 1; }
done

if test -f "${EXPECTED_CHECKPOINT}"; then
    echo "Checkpoint already exists; skipping: ${EXPECTED_CHECKPOINT}"
    exit 0
fi

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-0}"
export TOKENIZERS_PARALLELISM=false
hostnames="$(scontrol show hostnames "$SLURM_JOB_NODELIST")"
export MASTER_ADDR="${hostnames%%$'\n'*}"
export MASTER_PORT="${MASTER_PORT:-$((20000 + SLURM_JOB_ID % 20000))}"

export RAE_ROOT MODEL_ROOT CONFIG DATA
export RESULTS="${MODEL_ROOT}"
export PYTHON EXPERIMENT_NAME TARGET_EPOCHS TRAIN_SEED

echo "============================================================"
echo "matched-seed FULL baseline"
echo "seed=${TRAIN_SEED} target_epochs=${TARGET_EPOCHS}"
echo "experiment=${EXPERIMENT_NAME}"
echo "expected=${EXPECTED_CHECKPOINT}"
echo "============================================================"

cd "${RAE_ROOT}"

srun --ntasks=4 --ntasks-per-node=4 --gpus-per-task=1 --gpu-bind=single:1 bash -c '
  set -euo pipefail
  export RANK="${SLURM_PROCID}" WORLD_SIZE="${SLURM_NTASKS}" LOCAL_RANK=0

  exec "${PYTHON}" -u src/train.py \
      --config "${CONFIG}" \
      --data-path "${DATA}" \
      --results-dir "${RESULTS}" \
      --image-size 256 \
      --precision fp32 \
      --compile \
      --global-seed "${TRAIN_SEED}" \
      --max-epochs "${TARGET_EPOCHS}"
'
