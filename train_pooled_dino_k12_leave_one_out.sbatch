#!/bin/bash
#SBATCH --job-name=rae-dino-k12-loo
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=12
#SBATCH --time=12:00:00
#SBATCH --array=0-11%2
#SBATCH --output=%x-%A_%a.log
#SBATCH --error=%x-%A_%a.log

set -euo pipefail

# Submit from the RAE repo root, or export RAE_ROOT before submitting.
export RAE_ROOT="${RAE_ROOT:-${SLURM_SUBMIT_DIR:?Set RAE_ROOT to the RAE repo root}}"
exec bash "${RAE_ROOT}/train_loco.sh"
