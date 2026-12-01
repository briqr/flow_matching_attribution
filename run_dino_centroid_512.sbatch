#!/bin/bash
#SBATCH --job-name=dino-centroid-512
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.log
#SBATCH --error=%x-%j.log

set -euo pipefail
source "${RAE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/paper_eval_env.sh"

printf -v EPOCH_TAG "%07d" "$EPOCH"
CKPT="$FULL_DIR/checkpoints/ep-${EPOCH_TAG}.pt"
DINO_CENTROID_OUT="${DINO_CENTROID_OUT:-$FULL_DIR/attribution/dino-endpoint-centroid-ep${EPOCH}-n512}"
mkdir -p "$DINO_CENTROID_OUT"

"$PYTHON" -m attrib.evaluate_pooled_dino_centroid_512 \
  --config "$CONFIG" \
  --ckpt "$CKPT" \
  --initial-noise "$SHARED_NOISE_512" \
  --dino-cluster-file "$DINO_K12" \
  --sample-ids all \
  --available-clusters "0,1,2,3,4,5,6,7,8,9,10,11" \
  --batch-size 16 \
  --max-ode-dt 0.02 \
  --device cuda \
  --output-dir "$DINO_CENTROID_OUT"
