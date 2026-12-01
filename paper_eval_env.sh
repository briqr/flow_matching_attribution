# Source from evaluation jobs submitted at the repository root.
RAE_ROOT="${RAE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
if [[ -n "${RAE_ENV:-}" ]]; then
    source "$RAE_ENV"
fi
cd "$RAE_ROOT"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
PYTHON="${PYTHON:-python}"
CONFIG="${CONFIG:-$RAE_ROOT/configs/celeba_hq.yaml}"
MODEL_ROOT="${MODEL_ROOT:-$RAE_ROOT/checkpoints}"
FULL_EXPERIMENT="${FULL_EXPERIMENT:-celeba_rae_full_seed0}"
FULL_DIR="$MODEL_ROOT/$FULL_EXPERIMENT"
LATENT_CACHE="${LATENT_CACHE:-$RAE_ROOT/data/rae_latents}"
DINO_K12="${DINO_K12:-$RAE_ROOT/data/pooled_dino_k12.pth}"
SHARED_NOISE_512="${SHARED_NOISE_512:-$RAE_ROOT/data/shared_noise_512.pt}"
EPOCH="${EPOCH:-700}"
