# Tracing Generated Samples to Training-Data Clusters in Flow-Matching Models

Accepted at **Attrib** (oral) and **PriGM** NeurIPS 2026 workshops.
[arXiv](https://arxiv.org/abs/2608.30081).

We use RAE as the underlying flow-matching model, [RAE at `a4d18c4`](https://github.com/bytetriper/RAE/tree/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041).
The main training script was modified to add suport for LOCO (leave-one-cluster-out) training.

Checkpoints are being released on huggingface. 

## Setup

Use Python 3.10, PyTorch 2.6, and torchvision 0.21. From the repository root, install the remaining dependencies and set the input paths.

```bash
python -m pip install -r requirements-attribution.txt
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export CONFIG=configs/stage2/training/CelebA256/DiTDH-S_DINOv2-B.yaml
export DATA=YOU_DATASETS_PATH/celeba_hq/train
```

Use the original run config and artifacts to reproduce the paper. For a new run, start from [the example config](configs/celeba_hq.example.yaml) and set the decoder and normalization paths. The cache and cluster assignments must follow the training split's image order.

## Experiments

Run the Slurm scripts from the repository root with your site's account and partition. See [paper_eval_env.sh](paper_eval_env.sh) for the default checkpoint, latent-cache, partition, and shared-noise paths.

| Step | Where to start |
| --- | --- |
| Cache latents and form DINOv2 clusters | `python -m attrib.cache_rae_latents --help` and `python -m attrib.cluster_pooled_rae_dino --help` |
| Train the full model and LOCO models | [Full training](train_celeba_full_multiseed.sbatch) and [LOCO training](train_pooled_dino_k12_leave_one_out.sbatch). Set `TRAIN_SEED` for each LOCO run. |
| Evaluate the main table | [LOCO rollouts](run_dino_k12_multiseed_rollouts_512_array.sbatch), [closed-form scores](run_matched_cf_512_array.sbatch), [gradient similarity](run_gradient_512_array.sbatch), and [DINOv2 centroid](run_dino_centroid_512.sbatch). The other similarity baselines are in [src/attrib](src/attrib). |
| Score analytical trajectories | [Consistent CF](run_self_cf_512_array.sbatch). Set `CF_SCORE=mass` to run only the analytical-trajectory mass score. |
| Summarize the scores | `python -m attrib.summarize_loco_table --help` |

## Citation

```bibtex
@misc{briq2026tracing,
  title         = {Tracing Generated Samples to Training-Data Clusters in Flow-Matching Models},
  author        = {Briq, Rania and Fried, Ohad and Kamp, Michael and Kesselheim, Stefan},
  year          = {2026},
  eprint        = {2608.30081},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2608.30081}
  note          = {Accepted at the {Attrib} and {PriGM} workshops at {NeurIPS} 2026}
}
```
