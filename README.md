# Tracing Generated Samples to Training-Data Clusters in Flow-Matching Models

This repository covers the CelebA-HQ RAE experiments with DINOv2-defined clusters. It includes leave-one-cluster-out (LOCO) training, the single-seed and seed-averaged evaluations, attribution without learned trajectories, and the clustering appendix. The SiT/VAE and CLIP-defined-cluster ablations are outside this release. The main table's CLIP baselines score the DINOv2-defined clusters and can be run on the same checkpoints.

The model and training infrastructure comes from [RAE at `a4d18c4`](https://github.com/bytetriper/RAE/tree/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041). See [RAE_README.md](RAE_README.md) and [LICENSE](LICENSE). The Stage-2 trainer adds subset indices, a seed override, and a stopping budget.

Attribution code and experiment entry points are in [src/attrib](src/attrib). Add the repository's `src` directory to `PYTHONPATH` as shown below, then run the commands from the repository root. The same path lets a notebook or external script import `from attrib.cf_removal import closed_form_full`. The RAE trainer and upstream tools live directly under `src/`.

## Setup

Use Python 3.10 and install PyTorch 2.6 and torchvision 0.21 for your CUDA environment. From the repository root, install the remaining dependencies.

```bash
python -m pip install -r requirements-attribution.txt
```

Set `DATA` to the 28,000-image CelebA-HQ training split in ImageFolder layout. Use the same image ordering for the cache, partition, and full and LOCO training. The original run's config, RAE decoder and normalization statistics, dataset, shared evaluation noise, and checkpoints are separate inputs. Look for the saved `config.yaml` in the full model's run directory. To reproduce the printed values, use the saved run config, partition, and noise and match the original checkpoint pairing. [configs/celeba_hq.example.yaml](configs/celeba_hq.example.yaml) is a starting point for new runs based on the upstream DiTDH-S configuration. Set the decoder and normalization paths before running it.

```bash
export RAE_ROOT="$PWD"
export PYTHONPATH="$RAE_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export CONFIG=/absolute/path/to/celeba_hq_config.yaml
export DATA=/absolute/path/to/celeba_hq/train
export MODEL_ROOT="$PWD/checkpoints"
export LATENT_CACHE="$PWD/data/rae_latents"
export DINO_K12="$PWD/data/pooled_dino_k12.pth"
export SHARED_NOISE_512="$PWD/data/shared_noise_512.pt"
export EPOCH=700
```

Use the original noise tensor if you have it. The following command creates a shared query set for a new run.

```bash
python -m attrib.make_shared_noise --config "$CONFIG" --output "$SHARED_NOISE_512" --seed 0
```

Submit Slurm jobs from the repository root. Add your site's `sbatch --account` and `--partition` options when needed. Activate the Python environment before submission, or set `RAE_ENV` to an activation script.

## Cache, partition, and train

If you already have the original latent cache and cluster assignments, set the paths above to those artifacts. Run the following commands to generate them.

```bash
python -m attrib.cache_rae_latents --config "$CONFIG" --data-path "$DATA" --output-dir "$LATENT_CACHE"
python -m attrib.cluster_pooled_rae_dino --latent-cache "$LATENT_CACHE" \
  --num-clusters 12 --output "$DINO_K12"
export MANIFEST="$LATENT_CACHE/manifest.json"
```

The cache and partition share the dataset index order. Keep the matching manifest alongside them. Use a fresh cache directory when the data, encoder configuration, or shard settings change.

The released launchers default to five LOCO training seeds, `0,1,2,3,4`, for evaluation against the same seed-0 full model. Confirm the original seed list and reference checkpoint before comparing to the paper. Train the full-data reference and one LOCO model per cluster and seed.

```bash
SEEDS=0 sbatch --array=0 train_celeba_full_multiseed.sbatch
for seed in 0 1 2 3 4; do
  TRAIN_SEED="$seed" sbatch train_pooled_dino_k12_leave_one_out.sbatch
done
```

The full and LOCO launchers call the same trainer. The LOCO launcher builds `keep_indices.pt` for the specified cluster and passes it through `--subset-indices`.

## Main RAE table

Once the checkpoints are ready, run the oracle rollouts, trajectory-based CF, gradient similarity, and endpoint centroid jobs. The rollout array covers 32 chunks of 16 queries per training seed and passes all 12 cluster IDs. For seed 0 only, set `SEEDS=0` and submit the rollout job with `--array=0-31`.

```bash
export ROLLOUTS="$PWD/results/dino_rollouts"
export MATCHED_CF="$PWD/results/matched_cf"
export GRAD_ROOT="$PWD/results/gradient"
export DINO_CENTROID_OUT="$PWD/results/dino_centroid"

OUT_ROOT="$ROLLOUTS" sbatch run_dino_k12_multiseed_rollouts_512_array.sbatch
OUT_ROOT="$MATCHED_CF" sbatch run_matched_cf_512_array.sbatch
sbatch run_gradient_512_array.sbatch
sbatch run_dino_centroid_512.sbatch
```

After the centroid job writes the generated endpoints, score the DINOv2 nearest-member baseline.

```bash
endpoints="$DINO_CENTROID_OUT/full_model_endpoints.pt"
python -m attrib.evaluate_pooled_dino_nearest_member_512 \
  --endpoint-file "$endpoints" --dino-cluster-file "$DINO_K12" \
  --output-dir results/dino_member
```

For the main table's CLIP rows, use the original training embeddings if available. The feature extractor is a new implementation using the same encoder as the query scorer. Its default model is `openai/clip-vit-base-patch32`. The scorer computes CLIP centroids inside DINOv2 clusters and finds the nearest member of each cluster.

```bash
python -m attrib.extract_clip_features --data-path "$DATA" --output data/clip_features.pth
python -m attrib.evaluate_clip_in_dino_clusters \
  --config "$CONFIG" --endpoint-file "$endpoints" --dino-cluster-file "$DINO_K12" \
  --clip-feature-file data/clip_features.pth --manifest "$LATENT_CACHE/manifest.json" \
  --output-dir results/clip_in_dino
```

The archive also contained a centroid baseline that maps each CLIP centroid to the DINO group of its nearest training member. Its evaluator, [evaluate_clip_to_dino_mapped_baselines.py](src/attrib/evaluate_clip_to_dino_mapped_baselines.py), reads the original CLIP partition and outputs a separate score CSV. The two centroid definitions can produce different rankings. Confirm which one produced the paper row before reproducing that number.

Once the score jobs finish, run the table aggregator. To include the direct CLIP rows, add `results/clip_in_dino/static_scores_long.csv` under `--scores-csv` and add `clip_in_dino_centroid clip_in_dino_nearest_member` under `--methods`.

```bash
python -m attrib.summarize_loco_table --rollout-root "$ROLLOUTS" \
  --seeds 0 1 2 3 4 --reference-seed 0 --partition "$DINO_K12" \
  --matched-cf-root "$MATCHED_CF" --gradient-root "$GRAD_ROOT" \
  --scores-csv "$DINO_CENTROID_OUT/static_scores_long.csv" results/dino_member/static_scores_long.csv \
  --methods cf_matched_mass cf_matched_deletion gradient:grad_cos_cluster_mean \
            dino_endpoint_centroid dino_endpoint_nearest_member \
  --output-dir results/main_table
```

This writes `table_metrics.csv`, `per_query.csv`, and `seed_pair_agreement.csv`. The table shows selected endpoint RMS, Top-1 agreement, and Spearman correlation. The seed-averaged target averages each cluster's RMS over the requested seeds before ranking clusters.

## Attribution without learned trajectories

Straight-interpolant scoring uses a generated endpoint and fresh noise. Consistent CF independently integrates the full-data and LOCO closed-form fields from the same initial noise to score endpoint displacement. The evaluator also supports analytical trajectory mass. It sums the full-support posterior weights of each cluster at the saved states of the full-data trajectory and reports the trapezoidal time average from the first to the last requested time. The mass calculation uses the entire partition even when only some clusters are requested for output.

```bash
python -m attrib.evaluate_nda_fm_linear_interpolant --latent-cache "$LATENT_CACHE" \
  --semantic-clusters "$DINO_K12" --endpoint-file "$DINO_CENTROID_OUT/full_model_endpoints.pt" \
  --corruption-mode resample --support-backend stream --support-chunk-size 512 \
  --output-dir results/straight_interpolant
OUT_ROOT="$PWD/results/consistent_cf" sbatch run_self_cf_512_array.sbatch
```

The Slurm job computes both scores by default. To compute mass alone and skip all LOCO integrations, run `CF_SCORE=mass OUT_ROOT="$PWD/results/consistent_cf_mass" sbatch run_self_cf_512_array.sbatch`. When running `python -m attrib.eval_self_consistent_cf_deletions` directly, use `--score mass` for the same behavior.

Combine the results after both runs finish.

```bash
python -m attrib.summarize_loco_table --rollout-root "$ROLLOUTS" \
  --seeds 0 --scores-csv results/straight_interpolant/static_scores_long.csv \
  --consistent-cf-root results/consistent_cf \
  --methods nda_fm_linear_mass_resample nda_fm_linear_deletion_resample cf_self_endpoint \
  --output-dir results/no_learned_trajectory_table
```

Add `cf_self_mass` to `--methods` to include the new mass row. If you ran only the mass job, point `--consistent-cf-root` at that output and select `cf_self_mass` instead of `cf_self_endpoint`.

## Clustering appendix

```bash
python -m attrib.sweep_pooled_dino_k --latent-cache "$LATENT_CACHE" \
  --k-values 10,12,16,24 --output-dir results/clustering
```

The script saves cluster sizes and mean assigned cosine for each partition. Use the original clustering seeds and restart settings when reproducing the appendix values.
