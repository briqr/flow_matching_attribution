#!/bin/bash

#SBATCH --job-name=dino-k12-ms-512
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --time=00:20:00
#SBATCH --array=0-159
#SBATCH --output=%x-%A_%a.log
#SBATCH --error=%x-%A_%a.log

set -euo pipefail

source "${RAE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/paper_eval_env.sh"


CHUNK_SIZE=16
NUM_CHUNKS=32

# Each seed uses 32 array tasks. Adjust --array if SEEDS changes.
IFS=',' read -r -a seed_list <<< "${SEEDS:-0,1,2,3,4}"
seed_index=$((SLURM_ARRAY_TASK_ID / NUM_CHUNKS))
TRAIN_SEED="${seed_list[$seed_index]:?Array task has no corresponding seed}"
CHUNK=$((SLURM_ARRAY_TASK_ID % NUM_CHUNKS))

START=$((CHUNK * CHUNK_SIZE))
END=$((START + CHUNK_SIZE - 1))
(( END > 511 )) && END=511

IDS=$(seq -s, "$START" "$END")

OUT_ROOT="${OUT_ROOT:-$FULL_DIR/evaluation/dino-k12-multiseed-ep${EPOCH}-n512}"

printf -v CHUNK_TAG "%03d" "$CHUNK"

OUT="$OUT_ROOT/seed${TRAIN_SEED}/chunk_${CHUNK_TAG}"

LOCO_TEMPLATE="celeba_rae_dino_k12_cluster{cluster:02d}_removed_seed${TRAIN_SEED}"
mkdir -p "$OUT"

echo "========================================"
echo "seed       : $TRAIN_SEED"
echo "chunk      : $CHUNK"
echo "sample ids : $START-$END"
echo "full       : $FULL_EXPERIMENT"
echo "LOCO       : $LOCO_TEMPLATE"
echo "output     : $OUT"
echo "========================================"

"$PYTHON" -m attrib.eval_k12_independent_rollout_rankings \
    --config "$CONFIG" \
    --model-root "$MODEL_ROOT" \
    --output-dir "$OUT" \
    --epoch "$EPOCH" \
    --initial-noise "$SHARED_NOISE_512" \
    --sample-ids "$IDS" \
    --clusters "0,1,2,3,4,5,6,7,8,9,10,11" \
    --full-experiment "$FULL_EXPERIMENT" \
    --loco-template "$LOCO_TEMPLATE" \
    --times "0.9,0.7,0.5,0.3,0.1,0.05,0.02,0.0" \
    --max-ode-dt 0.02 \
    --batch-size 4 \
    --class-label 0 \
    --device cuda \
    --resume

echo "DONE seed=$TRAIN_SEED chunk=$CHUNK"
