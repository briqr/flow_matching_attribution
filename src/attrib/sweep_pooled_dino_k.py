#!/usr/bin/env python3
"""Sweep k for pooled RAE-DINO spherical k-means.

This script is designed to choose a clustering granularity for group-wise
training-data attribution, not merely to maximize k-means fit.

For each k and random seed it reports:
  * mean assigned cosine and its distribution
  * cosine silhouette score on a fixed subsample
  * cluster-size balance statistics
  * mean deletion fraction implied by deleting one full cluster

Across seeds for the same k it reports:
  * pairwise adjusted Rand index (ARI)
  * pairwise normalized mutual information (NMI)

The best-objective run for every k is saved in the same format as the existing
pooled RAE-DINO cluster file.

Example:
  PYTHONPATH=src python -u -m attrib.sweep_pooled_dino_k \
    --features-file /path/cluster_pooled_rae_dino_cosine_24.pth \
    --output-dir /path/pooled_dino_k_sweep \
    --k-values 6,8,10,12,16,20,24,32 \
    --seeds 0,1,2 \
    --num-restarts 1 \
    --device cuda
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from .cluster_pooled_rae_dino import (
    assign_cosine,
    load_pooled_features,
    spherical_kmeans,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--features-file",
        type=Path,
        default=None,
        help=(
            "Existing pooled-DINO cluster file containing x_org/features. "
            "Using this avoids rereading all latent shards."
        ),
    )
    p.add_argument(
        "--latent-cache",
        type=Path,
        default=None,
        help="Required only when --features-file is not supplied.",
    )
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--k-values",
        default="6,8,10,12,16,20,24,32",
    )
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--num-restarts", type=int, default=1)
    p.add_argument("--max-iters", type=int, default=50)
    p.add_argument("--tol", type=float, default=1e-6)
    p.add_argument("--assignment-chunk-size", type=int, default=4096)
    p.add_argument(
        "--silhouette-sample-size",
        type=int,
        default=3000,
    )
    p.add_argument(
        "--silhouette-seed",
        type=int,
        default=12345,
    )
    p.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )
    return p.parse_args()


def torch_load(path: Path) -> Any:
    try:
        return torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        return torch.load(path, map_location="cpu")


def unwrap(value: Any) -> torch.Tensor:
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError("Empty list/tuple tensor payload.")
        value = value[0]
    tensor = torch.as_tensor(value)
    if tensor.ndim > 1 and tensor.shape[0] == 1:
        tensor = tensor[0]
    return tensor


def parse_ints(text: str) -> list[int]:
    values = [int(x.strip()) for x in text.split(",") if x.strip()]
    if not values:
        raise ValueError("Expected a nonempty integer list.")
    if len(values) != len(set(values)):
        raise ValueError(f"Duplicate values: {values}")
    return values


def load_features(
    *,
    features_file: Path | None,
    latent_cache: Path | None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if features_file is not None:
        payload = torch_load(features_file)
        if not isinstance(payload, dict):
            raise TypeError(
                f"{features_file} must contain a dictionary."
            )
        source = None
        for key in ("x_org", "features"):
            if key in payload:
                source = payload[key]
                break
        if source is None:
            raise KeyError(
                f"{features_file} has neither x_org nor features."
            )
        features = torch.as_tensor(source).float()
        if features.ndim == 3 and features.shape[0] == 1:
            features = features[0]
        features = F.normalize(features.flatten(1), dim=1)
        metadata = {
            "feature_source": str(features_file),
            "feature_loading": "reused x_org/features",
            "num_images": int(features.shape[0]),
            "feature_dimension": int(features.shape[1]),
        }
        return features, metadata

    if latent_cache is None:
        raise ValueError(
            "Supply either --features-file or --latent-cache."
        )
    features, metadata = load_pooled_features(latent_cache)
    metadata["feature_source"] = str(latent_cache)
    metadata["feature_loading"] = "pooled latent cache"
    metadata["feature_dimension"] = int(features.shape[1])
    return features, metadata


def entropy_statistics(counts: torch.Tensor) -> tuple[float, float]:
    probabilities = counts.float() / counts.sum()
    entropy = float(
        -(probabilities * probabilities.clamp_min(1e-12).log()).sum()
    )
    normalized = entropy / math.log(len(counts))
    effective = math.exp(entropy)
    return normalized, effective


def run_metrics(
    *,
    features: torch.Tensor,
    labels: torch.Tensor,
    centers: torch.Tensor,
    objective: float,
    k: int,
    seed: int,
    iterations: int,
    assignment_chunk_size: int,
    silhouette_indices: torch.Tensor,
) -> dict[str, Any]:
    device = centers.device
    _, assigned_cosine = assign_cosine(
        features.to(device),
        centers,
        assignment_chunk_size,
    )
    assigned_cosine = assigned_cosine.detach().cpu()

    counts = torch.bincount(labels, minlength=k)
    mean_size = float(counts.float().mean())
    std_size = float(counts.float().std(unbiased=False))
    normalized_entropy, effective_clusters = entropy_statistics(counts)

    silhouette = float("nan")
    try:
        from sklearn.metrics import silhouette_score

        sample_features = features[silhouette_indices].numpy()
        sample_labels = labels[silhouette_indices].numpy()
        if np.unique(sample_labels).size > 1:
            silhouette = float(
                silhouette_score(
                    sample_features,
                    sample_labels,
                    metric="cosine",
                )
            )
    except Exception as exc:
        print(
            f"WARNING: silhouette failed for k={k}, seed={seed}: "
            f"{type(exc).__name__}: {exc}"
        )

    quantiles = torch.quantile(
        assigned_cosine,
        torch.tensor([0.1, 0.5, 0.9]),
    )

    return {
        "k": k,
        "seed": seed,
        "objective_mean_assigned_cosine": objective,
        "assigned_cosine_p10": float(quantiles[0]),
        "assigned_cosine_median": float(quantiles[1]),
        "assigned_cosine_p90": float(quantiles[2]),
        "silhouette_cosine": silhouette,
        "iterations": iterations,
        "min_cluster_size": int(counts.min()),
        "p10_cluster_size": float(
            torch.quantile(counts.float(), 0.1)
        ),
        "median_cluster_size": float(counts.float().median()),
        "p90_cluster_size": float(
            torch.quantile(counts.float(), 0.9)
        ),
        "max_cluster_size": int(counts.max()),
        "mean_cluster_size": mean_size,
        "cluster_size_cv": std_size / max(mean_size, 1e-12),
        "min_cluster_fraction": float(counts.min() / counts.sum()),
        "max_cluster_fraction": float(counts.max() / counts.sum()),
        "mean_full_cluster_deletion_fraction": 1.0 / k,
        "normalized_cluster_entropy": normalized_entropy,
        "effective_num_clusters": effective_clusters,
        "cluster_sizes": counts.tolist(),
    }


def mean_or_nan(values: list[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    if np.all(np.isnan(array)):
        return float("nan")
    return float(np.nanmean(array))


def std_or_nan(values: list[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    if np.all(np.isnan(array)):
        return float("nan")
    return float(np.nanstd(array))


def pairwise_stability(
    labels_by_seed: list[torch.Tensor],
) -> tuple[float, float, float, float]:
    if len(labels_by_seed) < 2:
        nan = float("nan")
        return nan, nan, nan, nan

    from sklearn.metrics import (
        adjusted_rand_score,
        normalized_mutual_info_score,
    )

    ari_values: list[float] = []
    nmi_values: list[float] = []
    for first, second in itertools.combinations(labels_by_seed, 2):
        a = first.numpy()
        b = second.numpy()
        ari_values.append(float(adjusted_rand_score(a, b)))
        nmi_values.append(
            float(normalized_mutual_info_score(a, b))
        )

    return (
        float(np.mean(ari_values)),
        float(np.std(ari_values)),
        float(np.mean(nmi_values)),
        float(np.std(nmi_values)),
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    clean_rows = []
    for row in rows:
        clean_rows.append(
            {
                key: (
                    json.dumps(value)
                    if isinstance(value, (list, dict))
                    else value
                )
                for key, value in row.items()
            }
        )
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(clean_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(clean_rows)


def save_line_plot(
    *,
    ks: list[int],
    means: list[float],
    stds: list[float] | None,
    ylabel: str,
    title: str,
    output: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(ks, means, marker="o")
    if stds is not None and not all(math.isnan(x) for x in stds):
        lower = np.asarray(means) - np.asarray(stds)
        upper = np.asarray(means) + np.asarray(stds)
        ax.fill_between(ks, lower, upper, alpha=0.2)
    ax.set_xlabel("Number of clusters k")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    k_values = sorted(parse_ints(args.k_values))
    seeds = parse_ints(args.seeds)
    if min(k_values) < 2:
        raise ValueError("Every k must be at least 2.")

    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")

    print(f"Device: {device}")
    features, feature_metadata = load_features(
        features_file=args.features_file,
        latent_cache=args.latent_cache,
    )
    features = F.normalize(features.float(), dim=1)
    num_images = int(features.shape[0])

    silhouette_generator = torch.Generator().manual_seed(
        args.silhouette_seed
    )
    silhouette_count = min(
        args.silhouette_sample_size,
        num_images,
    )
    silhouette_indices = torch.randperm(
        num_images,
        generator=silhouette_generator,
    )[:silhouette_count]

    all_run_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for k in k_values:
        print(f"\n{'=' * 72}\nSWEEP k={k}\n{'=' * 72}")
        labels_by_seed: list[torch.Tensor] = []
        run_rows: list[dict[str, Any]] = []
        best_run: dict[str, Any] | None = None

        for seed in seeds:
            print(f"\n--- k={k}, seed={seed} ---")
            labels, centers, objective, iterations = spherical_kmeans(
                features,
                k=k,
                seed=seed,
                restarts=args.num_restarts,
                max_iters=args.max_iters,
                tol=args.tol,
                chunk_size=args.assignment_chunk_size,
                device=device,
            )
            row = run_metrics(
                features=features,
                labels=labels,
                centers=centers.to(device),
                objective=objective,
                k=k,
                seed=seed,
                iterations=iterations,
                assignment_chunk_size=args.assignment_chunk_size,
                silhouette_indices=silhouette_indices,
            )
            run_rows.append(row)
            all_run_rows.append(row)
            labels_by_seed.append(labels)

            if (
                best_run is None
                or objective
                > best_run["objective_mean_assigned_cosine"]
            ):
                best_run = {
                    **row,
                    "labels": labels,
                    "centers": centers,
                }

        assert best_run is not None

        ari_mean, ari_std, nmi_mean, nmi_std = (
            pairwise_stability(labels_by_seed)
        )

        summary = {
            "k": k,
            "num_images": num_images,
            "num_seeds": len(seeds),
            "mean_assigned_cosine":
                mean_or_nan([
                    r["objective_mean_assigned_cosine"]
                    for r in run_rows
                ]),
            "std_assigned_cosine":
                std_or_nan([
                    r["objective_mean_assigned_cosine"]
                    for r in run_rows
                ]),
            "mean_silhouette_cosine":
                mean_or_nan([
                    r["silhouette_cosine"]
                    for r in run_rows
                ]),
            "std_silhouette_cosine":
                std_or_nan([
                    r["silhouette_cosine"]
                    for r in run_rows
                ]),
            "mean_pairwise_ari": ari_mean,
            "std_pairwise_ari": ari_std,
            "mean_pairwise_nmi": nmi_mean,
            "std_pairwise_nmi": nmi_std,
            "mean_cluster_size_cv":
                mean_or_nan([
                    r["cluster_size_cv"]
                    for r in run_rows
                ]),
            "std_cluster_size_cv":
                std_or_nan([
                    r["cluster_size_cv"]
                    for r in run_rows
                ]),
            "best_min_cluster_size":
                best_run["min_cluster_size"],
            "best_median_cluster_size":
                best_run["median_cluster_size"],
            "best_max_cluster_size":
                best_run["max_cluster_size"],
            "best_min_cluster_fraction":
                best_run["min_cluster_fraction"],
            "best_max_cluster_fraction":
                best_run["max_cluster_fraction"],
            "mean_full_cluster_deletion_fraction": 1.0 / k,
            "best_normalized_cluster_entropy":
                best_run["normalized_cluster_entropy"],
            "best_effective_num_clusters":
                best_run["effective_num_clusters"],
            "best_seed": best_run["seed"],
            "best_objective":
                best_run["objective_mean_assigned_cosine"],
            "best_cluster_sizes":
                best_run["cluster_sizes"],
        }
        summary_rows.append(summary)

        cluster_path = (
            args.output_dir
            / f"cluster_pooled_rae_dino_cosine_k{k:03d}.pth"
        )
        metadata = {
            **feature_metadata,
            "method": "spherical k-means",
            "distance": "cosine",
            "num_clusters": k,
            "best_seed": best_run["seed"],
            "seeds_evaluated": seeds,
            "num_restarts_per_seed": args.num_restarts,
            "max_iters": args.max_iters,
            "mean_assigned_cosine":
                best_run["objective_mean_assigned_cosine"],
            "silhouette_cosine":
                best_run["silhouette_cosine"],
            "pairwise_ari_mean": ari_mean,
            "pairwise_nmi_mean": nmi_mean,
            "cluster_sizes": best_run["cluster_sizes"],
            "sweep_summary": summary,
        }
        torch.save(
            {
                "labels": [best_run["labels"]],
                "centers": [best_run["centers"]],
                "x_org": features,
                "features": features,
                "metadata": metadata,
            },
            cluster_path,
        )
        cluster_path.with_suffix(".json").write_text(
            json.dumps(metadata, indent=2)
        )
        print(f"Saved best k={k} clustering: {cluster_path}")

    # Add marginal fit gain relative to previous k.
    for index, row in enumerate(summary_rows):
        if index == 0:
            row["delta_mean_cosine_from_previous_k"] = float("nan")
            row["delta_silhouette_from_previous_k"] = float("nan")
        else:
            previous = summary_rows[index - 1]
            row["delta_mean_cosine_from_previous_k"] = (
                row["mean_assigned_cosine"]
                - previous["mean_assigned_cosine"]
            )
            row["delta_silhouette_from_previous_k"] = (
                row["mean_silhouette_cosine"]
                - previous["mean_silhouette_cosine"]
            )

    write_csv(
        args.output_dir / "all_runs.csv",
        all_run_rows,
    )
    write_csv(
        args.output_dir / "k_summary.csv",
        summary_rows,
    )

    ks = [int(r["k"]) for r in summary_rows]

    save_line_plot(
        ks=ks,
        means=[
            float(r["mean_assigned_cosine"])
            for r in summary_rows
        ],
        stds=[
            float(r["std_assigned_cosine"])
            for r in summary_rows
        ],
        ylabel="Mean assigned cosine",
        title="Pooled RAE-DINO clustering fit",
        output=args.output_dir
        / "mean_assigned_cosine_vs_k.png",
    )
    save_line_plot(
        ks=ks,
        means=[
            float(r["mean_silhouette_cosine"])
            for r in summary_rows
        ],
        stds=[
            float(r["std_silhouette_cosine"])
            for r in summary_rows
        ],
        ylabel="Cosine silhouette",
        title="Cluster separation",
        output=args.output_dir / "silhouette_vs_k.png",
    )
    save_line_plot(
        ks=ks,
        means=[
            float(r["mean_pairwise_ari"])
            for r in summary_rows
        ],
        stds=[
            float(r["std_pairwise_ari"])
            for r in summary_rows
        ],
        ylabel="Pairwise ARI",
        title="Clustering stability across seeds",
        output=args.output_dir / "stability_ari_vs_k.png",
    )
    save_line_plot(
        ks=ks,
        means=[
            float(r["mean_pairwise_nmi"])
            for r in summary_rows
        ],
        stds=[
            float(r["std_pairwise_nmi"])
            for r in summary_rows
        ],
        ylabel="Pairwise NMI",
        title="Clustering stability across seeds",
        output=args.output_dir / "stability_nmi_vs_k.png",
    )
    save_line_plot(
        ks=ks,
        means=[
            float(r["mean_cluster_size_cv"])
            for r in summary_rows
        ],
        stds=[
            float(r["std_cluster_size_cv"])
            for r in summary_rows
        ],
        ylabel="Cluster-size coefficient of variation",
        title="Cluster-size imbalance",
        output=args.output_dir
        / "cluster_size_cv_vs_k.png",
    )
    save_line_plot(
        ks=ks,
        means=[
            100.0 * float(r["mean_full_cluster_deletion_fraction"])
            for r in summary_rows
        ],
        stds=None,
        ylabel="Mean deleted training set (%)",
        title="Intervention size implied by one-cluster deletion",
        output=args.output_dir
        / "mean_deletion_fraction_vs_k.png",
    )

    manifest = {
        **feature_metadata,
        "k_values": k_values,
        "seeds": seeds,
        "num_restarts_per_seed": args.num_restarts,
        "max_iters": args.max_iters,
        "silhouette_sample_size": silhouette_count,
        "silhouette_seed": args.silhouette_seed,
        "device": str(device),
        "outputs": {
            "all_runs": str(args.output_dir / "all_runs.csv"),
            "summary": str(args.output_dir / "k_summary.csv"),
        },
    }
    (
        args.output_dir / "sweep_manifest.json"
    ).write_text(json.dumps(manifest, indent=2))

    print("\nSweep complete")
    print(f"Summary: {args.output_dir / 'k_summary.csv'}")


if __name__ == "__main__":
    main()
