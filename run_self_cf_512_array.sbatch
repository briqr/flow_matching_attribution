#!/bin/bash
#SBATCH --job-name=self-cf-512
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --time=24:00:00
#SBATCH --array=0-31%8
#SBATCH --output=%x-%A_%a.log
#SBATCH --error=%x-%A_%a.log

set -euo pipefail
source "${RAE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/paper_eval_env.sh"

CF_SCORE="${CF_SCORE:-both}"
default_root="$FULL_DIR/attribution/self-consistent-cf-k12-n512"
if [[ "$CF_SCORE" != both ]]; then
    default_root="$default_root-$CF_SCORE"
fi
OUT_ROOT="${OUT_ROOT:-$default_root}"

CHUNK=16
START=$((SLURM_ARRAY_TASK_ID * CHUNK))
END=$((START + CHUNK - 1))
IDS=$(seq -s, "$START" "$END")
printf -v TAG "%03d" "$SLURM_ARRAY_TASK_ID"
OUT="$OUT_ROOT/chunk_$TAG"
mkdir -p "$OUT"

"$PYTHON" -m attrib.eval_self_consistent_cf_deletions \
  --latent-cache "$LATENT_CACHE" \
  --cluster-file "$DINO_K12" \
  --initial-noise "$SHARED_NOISE_512" \
  --sample-ids "$IDS" \
  --clusters "0,1,2,3,4,5,6,7,8,9,10,11" \
  --score "$CF_SCORE" \
  --times "0.9,0.7,0.5,0.3,0.1,0.05,0.02" \
  --start-t 0.9999 \
  --max-ode-dt 0.02 \
  --batch-size 2 \
  --support-backend stream \
  --support-chunk-size 512 \
  --device cuda \
  --output-dir "$OUT"
