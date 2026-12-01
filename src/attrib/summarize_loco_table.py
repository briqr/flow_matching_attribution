#!/usr/bin/env python3
"""Summarize endpoint RMS, Top-1 agreement, and Spearman from LOCO outputs."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate_512_with_bootstrap_optional_selfcf import (
    discover_gradients,
    discover_matched_cf,
    discover_rollouts,
    discover_self_cf,
    load_pt,
    method_query_metrics,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout-root", type=Path, required=True,
                        help="Directory containing seed<S>/chunk_*/rollout_cluster_metrics.csv.")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--reference-seed", type=int, default=0)
    parser.add_argument("--clusters", type=int, nargs="+", default=list(range(12)))
    parser.add_argument("--num-samples", type=int, default=512,
                        help="Require sample IDs from zero through N-1.")
    parser.add_argument("--scores-csv", type=Path, nargs="+", default=[],
                        help="CSV columns: sample_id, cluster, method, score.")
    parser.add_argument("--methods", nargs="+", help="Select these scorer names from the inputs.")
    parser.add_argument("--matched-cf-root", type=Path)
    parser.add_argument("--gradient-root", type=Path)
    parser.add_argument("--consistent-cf-root", type=Path)
    parser.add_argument("--partition", type=Path, help="Add the cluster-size baseline to the single-seed table.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.reference_seed not in args.seeds:
        parser.error("--seeds must include --reference-seed")
    if len(args.seeds) != len(set(args.seeds)):
        parser.error("--seeds must be unique")
    if len(args.clusters) < 2 or len(args.clusters) != len(set(args.clusters)):
        parser.error("--clusters needs at least two distinct IDs")
    if args.num_samples < 1:
        parser.error("--num-samples must be positive")
    return args


def check_grid(frame, value, grid, description):
    values = frame.set_index(["sample_id", "cluster"])[value]
    if not values.index.is_unique:
        raise ValueError(f"{description} contains duplicate sample/cluster pairs.")
    values = values.reindex(grid)
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError(f"{description} is missing finite values for the requested sample/cluster grid.")
    return values


def score_inputs(args):
    frames = [pd.read_csv(path) for path in args.scores_csv]
    if args.matched_cf_root:
        frames.append(discover_matched_cf(args.matched_cf_root, args.clusters))
    if args.gradient_root:
        frames.append(discover_gradients(args.gradient_root, args.clusters))
    if args.consistent_cf_root:
        frames.append(discover_self_cf(args.consistent_cf_root, args.clusters))
    if not frames:
        raise ValueError("Provide at least one score CSV or score directory.")
    scores = pd.concat([frame[["sample_id", "cluster", "method", "score"]] for frame in frames])
    if args.methods:
        missing = set(args.methods) - set(scores.method)
        if missing:
            raise ValueError(f"Missing methods: {sorted(missing)}")
        scores = scores[scores.method.isin(args.methods)]
    return scores


def rank_oracle(oracle, scores, panel, clusters):
    target = "endpoint_latent_rms"
    oracle = oracle.rename(target).reset_index()
    scored = method_query_metrics(scores, oracle, clusters, target)
    scored.insert(0, "oracle", panel)
    summary = scored.groupby("method").agg(
        selected_rms=("selected_effect", "mean"),
        top1=("top1", "mean"),
        spearman=("spearman", "mean"),
        num_queries=("sample_id", "size"),
    ).reset_index()
    summary.loc[len(summary)] = ["random_cluster", oracle[target].mean(), 1 / len(clusters), 0.0,
                                 oracle.sample_id.nunique()]
    summary.loc[len(summary)] = ["oracle", oracle.groupby("sample_id")[target].max().mean(),
                                 1.0, 1.0, oracle.sample_id.nunique()]
    summary["top1_percent"] = 100 * summary.pop("top1")
    summary.insert(0, "oracle", panel)
    return scored, summary


def main():
    args = parse_args()
    clusters = sorted(args.clusters)
    grid = pd.MultiIndex.from_product(
        [range(args.num_samples), clusters], names=["sample_id", "cluster"]
    )
    effects = {}
    for seed in args.seeds:
        rollouts = discover_rollouts(args.rollout_root / f"seed{seed}", clusters)
        effects[seed] = check_grid(rollouts, "endpoint_latent_rms", grid, f"Seed {seed}")

    scores = score_inputs(args)
    requested = scores.sample_id.between(0, args.num_samples - 1) & scores.cluster.isin(clusters)
    scores = scores.loc[requested]
    if scores.empty:
        raise ValueError("No method scores overlap the requested queries and clusters.")
    for method, frame in scores.groupby("method"):
        check_grid(frame, "score", grid, method)

    reference = effects[args.reference_seed]
    single_scores = scores
    if args.partition:
        labels = load_pt(args.partition)["labels"]
        if isinstance(labels, (list, tuple)):
            labels = labels[0]
        counts = pd.Series(np.asarray(labels).reshape(-1)).value_counts()
        size_scores = grid.to_frame(index=False)
        size_scores["score"] = size_scores.cluster.map(counts)
        check_grid(size_scores, "score", grid, "Cluster size")
        size_scores["method"] = "cluster_size"
        single_scores = pd.concat([scores, size_scores], ignore_index=True)
    single = rank_oracle(reference, single_scores, "single_seed", clusters)
    panels = [single]

    stability_rows = []
    if len(effects) > 1:
        average = pd.DataFrame(effects).mean(axis=1)
        reference_scores = reference.rename("score").reset_index()
        reference_scores["method"] = f"loco_seed_{args.reference_seed}"
        multi_scores = pd.concat([scores, reference_scores], ignore_index=True)
        panels.append(rank_oracle(average, multi_scores, "seed_averaged", clusters))

        for first, second in combinations(effects, 2):
            first_scores = effects[first].rename("score").reset_index()
            first_scores["method"] = "loco"
            per_query = method_query_metrics(
                first_scores, effects[second].rename("endpoint_latent_rms").reset_index(),
                clusters, "endpoint_latent_rms",
            )
            stability_rows.append({
                "seed_a": first,
                "seed_b": second,
                "top1_percent": 100 * per_query.top1.mean(),
                "spearman": per_query.spearman.mean(),
            })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.concat([per_query for per_query, _ in panels]).to_csv(args.output_dir / "per_query.csv", index=False)
    pd.concat([summary for _, summary in panels]).to_csv(args.output_dir / "table_metrics.csv", index=False)
    if stability_rows:
        pd.DataFrame(stability_rows).to_csv(args.output_dir / "seed_pair_agreement.csv", index=False)


if __name__ == "__main__":
    main()
