#!/bin/bash
set -euo pipefail

# Paths can be overridden before sbatch. Activate the training environment
# before submission, or set RAE_ENV to an activation script.
if [[ -n "${RAE_ENV:-}" ]]; then
    export PYTHONPATH="${PYTHONPATH:-}"
    source "$RAE_ENV"
fi
cd "${RAE_ROOT:?Set RAE_ROOT to the RAE repo root}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
PYTHON="${PYTHON:-python}"
CONFIG="${CONFIG:-$RAE_ROOT/configs/celeba_hq.yaml}"
DATA="${DATA:?Set DATA to the CelebA-HQ ImageFolder training split}"
RESULTS="${RESULTS:-${MODEL_ROOT:-$RAE_ROOT/checkpoints}}"
CLUSTER_FILE="${CLUSTER_FILE:-${DINO_K12:-$RAE_ROOT/data/pooled_dino_k12.pth}}"
REMOVAL_ROOT="${REMOVAL_ROOT:-$RAE_ROOT/data/removal_sets/pooled_rae_dino_k12}"
TRAIN_SEED="${TRAIN_SEED:-0}"
TARGET_EPOCHS="${TARGET_EPOCHS:-700}"

# For a subset of jobs, set CLUSTER_IDS and submit a matching --array range.
IFS=',' read -r -a cluster_ids <<< "${CLUSTER_IDS:-0,1,2,3,4,5,6,7,8,9,10,11}"
task="${SLURM_ARRAY_TASK_ID:?Submit as a Slurm array}"
if (( task >= ${#cluster_ids[@]} )); then
    echo "Array task $task has no entry in CLUSTER_IDS." >&2
    exit 1
fi
cluster_id="${cluster_ids[$task]}"
printf -v cluster_tag '%02d' "$cluster_id"
printf -v subset_tag '%03d' "$cluster_id"
printf -v epoch_tag '%07d' "$TARGET_EPOCHS"

export EXPERIMENT_NAME="celeba_rae_dino_k12_cluster${cluster_tag}_removed_seed${TRAIN_SEED}"
checkpoint="$RESULTS/$EXPERIMENT_NAME/checkpoints/ep-${epoch_tag}.pt"
if [[ -f "$checkpoint" ]]; then
    echo "Checkpoint already exists: $checkpoint"
    exit 0
fi

manifest_args=()
if [[ -n "${MANIFEST:-}" ]]; then
    manifest_args=(--manifest "$MANIFEST")
fi
"$PYTHON" -m attrib.make_removal_subset \
    --cluster-file "$CLUSTER_FILE" \
    --cluster-id "$cluster_id" \
    --semantic-space pooled_rae_dino \
    --output-dir "$REMOVAL_ROOT" \
    --data-path "$DATA" "${manifest_args[@]}"

SUBSET_INDICES="$REMOVAL_ROOT/cluster-$subset_tag/attributed/keep_indices.pt"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-0}"
export TOKENIZERS_PARALLELISM=false
hostnames="$(scontrol show hostnames "$SLURM_JOB_NODELIST")"
export MASTER_ADDR="${hostnames%%$'\n'*}"
export MASTER_PORT="${MASTER_PORT:-$((20000 + SLURM_JOB_ID % 20000))}"

export PYTHON CONFIG DATA RESULTS TRAIN_SEED TARGET_EPOCHS SUBSET_INDICES
echo "Training $EXPERIMENT_NAME through epoch $TARGET_EPOCHS"

srun --ntasks=4 --ntasks-per-node=4 --gpus-per-task=1 --gpu-bind=single:1 bash -c '
    set -euo pipefail
    export RANK="$SLURM_PROCID" WORLD_SIZE="$SLURM_NTASKS" LOCAL_RANK=0

    exec "$PYTHON" -u src/train.py \
        --config "$CONFIG" \
        --data-path "$DATA" \
        --results-dir "$RESULTS" \
        --image-size 256 \
        --precision fp32 \
        --compile \
        --global-seed "$TRAIN_SEED" \
        --subset-indices "$SUBSET_INDICES" \
        --max-epochs "$TARGET_EPOCHS"
'
