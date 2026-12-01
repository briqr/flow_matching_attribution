#!/bin/bash
#SBATCH --job-name=matched-cf-512
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --time=12:00:00
#SBATCH --array=0-31%8
#SBATCH --output=%x-%A_%a.log
#SBATCH --error=%x-%A_%a.log

set -euo pipefail
source "${RAE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/paper_eval_env.sh"
OUT_ROOT="${OUT_ROOT:-$FULL_DIR/attribution/matched-cf-k12-ep${EPOCH}-n512}"
printf -v EPOCH_TAG "%07d" "$EPOCH"
CKPT="$FULL_DIR/checkpoints/ep-${EPOCH_TAG}.pt"

CHUNK=16
START=$((SLURM_ARRAY_TASK_ID * CHUNK))
END=$((START + CHUNK - 1))
IDS=$(seq -s, "$START" "$END")
printf -v TAG "%03d" "$SLURM_ARRAY_TASK_ID"
OUT="$OUT_ROOT/chunk_$TAG"
mkdir -p "$OUT"

"$PYTHON" -m attrib.eval_cluster_mass_and_deletion_rankings \
  --config "$CONFIG" \
  --ckpt "$CKPT" \
  --latent-cache "$LATENT_CACHE" \
  --semantic-clusters "$DINO_K12" \
  --initial-noise "$SHARED_NOISE_512" \
  --sample-ids "$IDS" \
  --times "0.9,0.7,0.5,0.3,0.1,0.05,0.02" \
  --max-ode-dt 0.005 \
  --topk-clusters 12 \
  --class-label 0 \
  --support-backend stream \
  --support-chunk-size 512 \
  --device cuda \
  --output-dir "$OUT"
