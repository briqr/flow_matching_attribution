#!/bin/bash
#SBATCH --job-name=grad-512
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --time=12:00:00
#SBATCH --array=0-511%8
#SBATCH --output=%x-%A_%a.log
#SBATCH --error=%x-%A_%a.log

set -euo pipefail
source "${RAE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/paper_eval_env.sh"

SAMPLE_ID="${SLURM_ARRAY_TASK_ID}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"
GRADIENT_LAYER="${GRADIENT_LAYER:-auto}"

printf -v EPOCH_TAG "%07d" "$EPOCH"
printf -v SAMPLE_TAG "%03d" "$SAMPLE_ID"
CKPT="$FULL_DIR/checkpoints/ep-${EPOCH_TAG}.pt"
GRAD_ROOT="${GRAD_ROOT:-$FULL_DIR/attribution/gradient-k12-ep${EPOCH}-shared-n512}"
OUT="$GRAD_ROOT/query_${SAMPLE_TAG}"

if test -s "$OUT/cluster_rankings.csv"; then
  echo "Already complete: $OUT/cluster_rankings.csv"
  exit 0
fi
mkdir -p "$OUT"

"$PYTHON" -m attrib.evaluate_fm_gradient_similarity \
  --config "$CONFIG" \
  --ckpt "$CKPT" \
  --latent-cache "$LATENT_CACHE" \
  --semantic-clusters "$DINO_K12" \
  --initial-noise "$SHARED_NOISE_512" \
  --sample-ids "$SAMPLE_ID" \
  --times "0.9,0.7,0.5,0.3,0.1,0.05,0.02" \
  --max-ode-dt 0.005 \
  --class-label 0 \
  --train-batch-size "$TRAIN_BATCH_SIZE" \
  --gradient-layer "$GRADIENT_LAYER" \
  --topk-samples 100 \
  --no-save-per-time-sample-scores \
  --device cuda \
  --output-dir "$OUT"
