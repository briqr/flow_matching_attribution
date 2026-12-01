#!/usr/bin/env python3
"""Cluster pooled normalized RAE/DINO latent maps with cosine k-means.

The cached Stage-2 RAE latent is a DINOv2-derived spatial feature map.  This
script mean-pools its HxW tokens, L2-normalizes each pooled vector, and runs
spherical k-means (assignment by cosine similarity; normalized mean updates).

Output is compatible with the existing CLIP clustering loaders:
    labels:  [Tensor[N]]
    centers: [Tensor[K,D]]
    x_org:   Tensor[N,D]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--latent-cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--num-clusters", type=int, default=24)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-restarts", type=int, default=3)
    p.add_argument("--max-iters", type=int, default=60)
    p.add_argument("--tol", type=float, default=1e-6)
    p.add_argument("--assignment-chunk-size", type=int, default=4096)
    p.add_argument(
        "--device", choices=["auto", "cpu", "cuda"], default="auto"
    )
    p.add_argument(
        "--compare-cluster-file",
        type=Path,
        default=None,
        help="Optional CLIP cluster file; writes NMI/ARI comparison.",
    )
    return p.parse_args()


def torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def unwrap(value: Any) -> torch.Tensor:
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError("Empty tensor list.")
        value = value[0]
    value = torch.as_tensor(value)
    if value.ndim > 1 and value.shape[0] == 1:
        value = value[0]
    return value


def load_pooled_features(cache: Path) -> tuple[torch.Tensor, dict[str, Any]]:
    manifest_path = cache / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    with manifest_path.open() as f:
        manifest = json.load(f)
    n = len(manifest)
    shards = sorted((cache / "shards").glob("shard-*.pt"))
    if not shards:
        raise FileNotFoundError(f"No shard-*.pt files under {cache / 'shards'}")

    sums = None
    counts = torch.zeros(n, dtype=torch.long)
    latent_shape = None
    for si, path in enumerate(shards):
        shard = torch_load(path)
        z = torch.as_tensor(shard["z"]).float()
        base = torch.as_tensor(shard["base_index"]).long().flatten()
        if z.ndim < 2:
            raise ValueError(f"Unexpected latent shape {tuple(z.shape)} in {path}")
        latent_shape = tuple(z.shape[1:])
        if z.ndim == 4:
            pooled = z.mean(dim=(-2, -1))
        elif z.ndim == 3:
            pooled = z.mean(dim=-1)
        else:
            pooled = z.flatten(1)
        if sums is None:
            sums = torch.zeros(n, pooled.shape[1], dtype=torch.float32)
        sums.index_add_(0, base, pooled)
        counts.index_add_(0, base, torch.ones_like(base))
        print(f"Loaded pooled features from {si+1}/{len(shards)}: {path.name}")

    assert sums is not None
    missing = torch.nonzero(counts == 0, as_tuple=False).flatten()
    if missing.numel():
        raise ValueError(f"Missing latent rows for {missing.numel()} base images.")
    features = sums / counts.clamp_min(1).unsqueeze(1)
    features = F.normalize(features, dim=1)
    metadata = {
        "latent_cache": str(cache),
        "manifest": str(manifest_path),
        "num_images": n,
        "latent_shape": latent_shape,
        "pooling": "spatial mean over cached normalized RAE/DINO feature map",
        "duplicate_variants": int((counts > 1).sum().item()),
        "min_variants_per_image": int(counts.min().item()),
        "max_variants_per_image": int(counts.max().item()),
    }
    return features, metadata


def assign_cosine(
    x: torch.Tensor, centers: torch.Tensor, chunk_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    labels = torch.empty(x.shape[0], dtype=torch.long, device=x.device)
    scores = torch.empty(x.shape[0], dtype=torch.float32, device=x.device)
    for start in range(0, x.shape[0], chunk_size):
        end = min(start + chunk_size, x.shape[0])
        sim = x[start:end] @ centers.T
        best, idx = sim.max(dim=1)
        labels[start:end] = idx
        scores[start:end] = best
    return labels, scores


def init_kmeans_pp(
    x: torch.Tensor, k: int, generator: torch.Generator, chunk_size: int
) -> torch.Tensor:
    n = x.shape[0]
    first = int(torch.randint(n, (1,), generator=generator, device=x.device).item())
    centers = [x[first].clone()]
    best_sim = x @ centers[0]
    for _ in range(1, k):
        # Cosine distance in [0,2]; square it for k-means++ weighting.
        weights = (1.0 - best_sim).clamp_min(1e-8).square()
        index = int(torch.multinomial(weights, 1, generator=generator).item())
        center = x[index].clone()
        centers.append(center)
        best_sim = torch.maximum(best_sim, x @ center)
    return F.normalize(torch.stack(centers), dim=1)


def spherical_kmeans(
    features_cpu: torch.Tensor,
    *,
    k: int,
    seed: int,
    restarts: int,
    max_iters: int,
    tol: float,
    chunk_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, float, int]:
    x = features_cpu.to(device=device, dtype=torch.float32)
    best = None
    for restart in range(restarts):
        gen = torch.Generator(device=device)
        gen.manual_seed(seed + 1009 * restart)
        centers = init_kmeans_pp(x, k, gen, chunk_size)
        previous_objective = None
        previous_labels = None
        used_iters = 0
        for iteration in range(max_iters):
            labels, scores = assign_cosine(x, centers, chunk_size)
            objective = float(scores.mean().item())
            sums = torch.zeros_like(centers)
            sums.index_add_(0, labels, x)
            counts = torch.bincount(labels, minlength=k)
            empty = torch.nonzero(counts == 0, as_tuple=False).flatten()
            if empty.numel():
                # Reinitialize empties to the currently least well represented points.
                worst = torch.topk(scores, k=empty.numel(), largest=False).indices
                sums[empty] = x[worst]
                counts[empty] = 1
            new_centers = F.normalize(sums, dim=1)
            used_iters = iteration + 1
            stable = previous_labels is not None and bool((labels == previous_labels).all())
            converged = (
                previous_objective is not None
                and abs(objective - previous_objective) <= tol
            )
            centers = new_centers
            previous_labels = labels
            previous_objective = objective
            print(
                f"restart {restart+1}/{restarts} iter {iteration+1}: "
                f"mean cosine={objective:.7f}"
            )
            if stable or converged:
                break
        labels, scores = assign_cosine(x, centers, chunk_size)
        objective = float(scores.mean().item())
        candidate = (
            labels.detach().cpu(), centers.detach().cpu(), objective, used_iters
        )
        if best is None or objective > best[2]:
            best = candidate
    assert best is not None
    return best


def compare_clusterings(labels_a: torch.Tensor, path_b: Path) -> dict[str, float]:
    payload = torch_load(path_b)
    labels_b = unwrap(payload["labels"]).long().flatten()
    if labels_b.numel() != labels_a.numel():
        raise ValueError(
            f"Comparison labels have {labels_b.numel()} rows; expected {labels_a.numel()}."
        )
    try:
        from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    except ImportError as exc:
        raise RuntimeError("Install scikit-learn to compute NMI and ARI.") from exc
    return {
        "nmi": float(normalized_mutual_info_score(labels_b.numpy(), labels_a.numpy())),
        "ari": float(adjusted_rand_score(labels_b.numpy(), labels_a.numpy())),
    }


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    features, metadata = load_pooled_features(args.latent_cache)
    labels, centers, objective, iters = spherical_kmeans(
        features,
        k=args.num_clusters,
        seed=args.seed,
        restarts=args.num_restarts,
        max_iters=args.max_iters,
        tol=args.tol,
        chunk_size=args.assignment_chunk_size,
        device=device,
    )
    counts = torch.bincount(labels, minlength=args.num_clusters)
    metadata.update(
        {
            "method": "spherical k-means",
            "distance": "cosine",
            "num_clusters": args.num_clusters,
            "seed": args.seed,
            "num_restarts": args.num_restarts,
            "iterations_best_restart": iters,
            "mean_assigned_cosine": objective,
            "cluster_sizes": counts.tolist(),
        }
    )
    if args.compare_cluster_file is not None:
        comparison = compare_clusterings(labels, args.compare_cluster_file)
        metadata["comparison_cluster_file"] = str(args.compare_cluster_file)
        metadata.update(comparison)
        print(f"NMI={comparison['nmi']:.6f}, ARI={comparison['ari']:.6f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "labels": [labels],
            "centers": [centers],
            "x_org": features,
            "features": features,
            "metadata": metadata,
        },
        args.output,
    )
    with args.output.with_suffix(".json").open("w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved pooled RAE-DINO clustering to {args.output}")


if __name__ == "__main__":
    main()
