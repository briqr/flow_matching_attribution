#!/usr/bin/env python3
"""
Create training subsets from trajectory attribution or a cluster partition.

Outputs:
  <output-dir>/attributed/keep_indices.pt
  <output-dir>/attributed/remove_indices.pt
  <output-dir>/attributed/metadata.json
  <output-dir>/attributed/removed_paths.txt

Optionally, an equally sized random control is written to:
  <output-dir>/control_random_global_seed<S>/
or
  <output-dir>/control_random_cluster_matched_seed<S>/

The saved keep_indices.pt is a plain sorted torch.LongTensor and can be passed
directly to the patched RAE Stage-2 training script with --subset-indices.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F


def torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def unwrap_single_run(value: Any) -> torch.Tensor:
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError("Encountered an empty list in the cluster file.")
        value = value[0]
    value = torch.as_tensor(value)
    if value.ndim > 1 and value.shape[0] == 1:
        value = value[0]
    return value


def parse_sample_ids(text: str, available: set[int]) -> list[int]:
    if text.strip().lower() == "all":
        return sorted(available)
    result = sorted({int(item.strip()) for item in text.split(",") if item.strip()})
    missing = sorted(set(result) - available)
    if missing:
        raise ValueError(f"Unknown trajectory sample IDs: {missing}")
    if not result:
        raise ValueError("No trajectory sample IDs were selected.")
    return result


def load_manifest(path: Path | None) -> list[dict[str, Any]] | None:
    if path is None:
        return None
    with path.open() as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, list):
        raise TypeError(f"{path} must contain a JSON list.")
    return manifest


def verify_imagefolder_order(
    data_path: Path | None,
    manifest: Sequence[Mapping[str, Any]] | None,
) -> None:
    if data_path is None or manifest is None:
        return
    try:
        from torchvision.datasets import ImageFolder
    except Exception as exc:
        raise RuntimeError(
            "--data-path order verification requires torchvision."
        ) from exc

    dataset = ImageFolder(str(data_path))
    if len(dataset.samples) != len(manifest):
        raise ValueError(
            f"ImageFolder contains {len(dataset.samples)} images but the manifest "
            f"contains {len(manifest)}."
        )

    mismatches = []
    for index, ((dataset_path, _), item) in enumerate(zip(dataset.samples, manifest)):
        manifest_path = str(item["path"])
        if Path(dataset_path).resolve() != Path(manifest_path).resolve():
            mismatches.append((index, dataset_path, manifest_path))
            if len(mismatches) == 5:
                break
    if mismatches:
        lines = "\n".join(
            f"  index {i}: ImageFolder={a!r}, manifest={b!r}"
            for i, a, b in mismatches
        )
        raise ValueError(
            "ImageFolder order does not match the attribution manifest:\n" + lines
        )


def load_cluster_payload(path: Path | None) -> tuple[torch.Tensor, Mapping[str, Any]]:
    if path is None:
        raise ValueError("This strategy/control requires --cluster-file.")
    obj = torch_load(path)
    if not isinstance(obj, Mapping):
        raise TypeError(f"{path} must contain a dictionary.")

    if "labels" not in obj:
        raise KeyError(f"{path} has no 'labels' field.")
    labels = unwrap_single_run(obj["labels"]).long().flatten()
    return labels, obj


def load_cluster_space(path: Path | None) -> tuple[torch.Tensor, torch.Tensor | None]:
    labels, obj = load_cluster_payload(path)

    features = None
    for key in ("x_org", "features"):
        if key in obj:
            features = torch.as_tensor(obj[key]).float()
            if features.ndim == 3 and features.shape[0] == 1:
                features = features[0]
            if features.ndim > 2:
                features = features.flatten(1)
            features = F.normalize(features, dim=1)
            break

    return labels, features


def record_indices(row: Mapping[str, Any], key: str, topk: int) -> list[int]:
    records = row.get(key)
    if not isinstance(records, list):
        raise KeyError(f"Summary row has no list field {key!r}.")
    return [int(record["base_index"]) for record in records[:topk]]


def select_removed_indices(
    rows: list[Mapping[str, Any]],
    strategy: str,
    topk: int,
    labels: torch.Tensor | None,
    features: torch.Tensor | None,
    knn_k: int,
    anchor_field: str,
) -> tuple[torch.Tensor, dict[str, Any]]:
    selected: set[int] = set()
    details: dict[str, Any] = {"strategy": strategy}

    if strategy == "final-winner":
        selected.update(int(row["final_weight_winner"]) for row in rows)

    elif strategy == "cumulative-weight-topk":
        for row in rows:
            selected.update(record_indices(row, "cumulative_weight_topk", topk))
        details["topk_per_trajectory"] = topk

    elif strategy == "cumulative-vector-topk":
        for row in rows:
            selected.update(record_indices(row, "cumulative_vector_norm_topk", topk))
        details["topk_per_trajectory"] = topk

    elif strategy in {"final-cluster", "cumulative-cluster"}:
        if labels is None:
            raise ValueError(f"{strategy} requires --cluster-file.")
        field = "final_cluster" if strategy == "final-cluster" else "cumulative_cluster_top1"
        clusters = sorted({int(row[field]) for row in rows})
        mask = torch.zeros_like(labels, dtype=torch.bool)
        for cluster in clusters:
            mask |= labels == cluster
        selected.update(torch.nonzero(mask, as_tuple=False).flatten().tolist())
        details["removed_clusters"] = clusters

    elif strategy == "clip-knn":
        if labels is None or features is None:
            raise ValueError("clip-knn requires --cluster-file containing x_org/features.")
        anchors = sorted({int(row[anchor_field]) for row in rows})
        k = min(int(knn_k), features.shape[0])
        for anchor in anchors:
            similarities = features[anchor] @ features.T
            neighbours = torch.topk(similarities, k=k, largest=True).indices
            selected.update(int(index) for index in neighbours.tolist())
        details["anchor_field"] = anchor_field
        details["anchors"] = anchors
        details["knn_k_per_anchor"] = k

    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    if not selected:
        raise RuntimeError("The removal strategy selected zero images.")

    removed = torch.tensor(sorted(selected), dtype=torch.long)
    return removed, details


def random_global_control(
    num_train: int,
    count: int,
    excluded: torch.Tensor,
    seed: int,
) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    allowed = torch.ones(num_train, dtype=torch.bool)
    allowed[excluded] = False
    candidates = torch.nonzero(allowed, as_tuple=False).flatten()
    if count > candidates.numel():
        raise ValueError("Not enough non-attributed images for the random control.")
    permutation = torch.randperm(candidates.numel(), generator=generator)
    return candidates[permutation[:count]].sort().values


def random_cluster_matched_control(
    labels: torch.Tensor,
    attributed_removed: torch.Tensor,
    seed: int,
) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    excluded = torch.zeros(labels.numel(), dtype=torch.bool)
    excluded[attributed_removed] = True
    output: list[torch.Tensor] = []

    removed_labels = labels[attributed_removed]
    for cluster in torch.unique(removed_labels, sorted=True).tolist():
        required = int((removed_labels == cluster).sum().item())
        candidates = torch.nonzero(
            (labels == cluster) & (~excluded),
            as_tuple=False,
        ).flatten()
        if required > candidates.numel():
            raise ValueError(
                f"Cluster {cluster} needs {required} control images but only "
                f"{candidates.numel()} remain. Use --control random-global for "
                "whole-cluster removal."
            )
        permutation = torch.randperm(candidates.numel(), generator=generator)
        output.append(candidates[permutation[:required]])

    return torch.cat(output).sort().values


def save_indices(indices: torch.Tensor, path: Path) -> None:
    # Separate jobs may prepare the same subset for different training seeds.
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            torch.save(indices, handle)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_subset(
    directory: Path,
    removed: torch.Tensor,
    num_train: int,
    manifest: Sequence[Mapping[str, Any]] | None,
    metadata: Mapping[str, Any],
) -> None:
    directory.mkdir(parents=True, exist_ok=True)

    removed = torch.unique(removed.long(), sorted=True)
    if removed.min().item() < 0 or removed.max().item() >= num_train:
        raise IndexError(
            f"Removed indices must lie in [0, {num_train}); got "
            f"[{removed.min().item()}, {removed.max().item()}]."
        )

    keep_mask = torch.ones(num_train, dtype=torch.bool)
    keep_mask[removed] = False
    keep = torch.nonzero(keep_mask, as_tuple=False).flatten()

    save_indices(removed, directory / "remove_indices.pt")
    save_indices(keep, directory / "keep_indices.pt")

    payload = dict(metadata)
    payload.update(
        {
            "num_train": num_train,
            "num_removed": int(removed.numel()),
            "num_kept": int(keep.numel()),
            "removed_indices": removed.tolist(),
        }
    )
    with (directory / "metadata.json").open("w") as handle:
        json.dump(payload, handle, indent=2)

    with (directory / "removed_paths.txt").open("w") as handle:
        for index in removed.tolist():
            if manifest is None:
                handle.write(f"{index}\n")
            else:
                handle.write(f"{index}\t{manifest[index]['path']}\n")

    print(
        f"{directory}: removed {removed.numel()} / {num_train}; "
        f"kept {keep.numel()}."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--summary-json", type=Path)
    source.add_argument("--cluster-id", type=int, help="Remove this cluster from --cluster-file.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--strategy",
        choices=[
            "final-winner",
            "cumulative-weight-topk",
            "cumulative-vector-topk",
            "final-cluster",
            "cumulative-cluster",
            "clip-knn",
        ],
    )
    parser.add_argument(
        "--sample-ids",
        default="all",
        help="Comma-separated trajectory sample IDs, or 'all'.",
    )
    parser.add_argument("--topk", type=int, default=1)
    parser.add_argument("--knn-k", type=int, default=100)
    parser.add_argument(
        "--anchor-field",
        choices=[
            "final_weight_winner",
            "cumulative_weight_top1",
            "cumulative_vector_top1",
        ],
        default="cumulative_weight_top1",
    )
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--data-path", type=Path, default=None)
    parser.add_argument("--num-train", type=int, default=None)
    parser.add_argument("--cluster-file", type=Path, default=None)
    parser.add_argument("--semantic-space", choices=["pooled_rae_dino", "clip"])
    parser.add_argument(
        "--control",
        choices=["none", "random-global", "random-cluster-matched"],
        default="random-global",
    )
    parser.add_argument("--control-seed", type=int, default=0)
    args = parser.parse_args()
    if args.cluster_id is not None:
        if args.cluster_file is None:
            parser.error("--cluster-id requires --cluster-file")
        if args.strategy is not None:
            parser.error("--strategy is for --summary-json")
    elif args.strategy is None:
        parser.error("--summary-json requires --strategy")
    return args


def write_cluster_subset(args: argparse.Namespace) -> None:
    labels, _ = load_cluster_payload(args.cluster_file)
    num_train = len(labels)
    manifest = load_manifest(args.manifest)
    if args.num_train is not None and args.num_train != num_train:
        raise ValueError(f"Cluster labels contain {num_train} images; expected {args.num_train}.")
    if manifest is not None and len(manifest) != num_train:
        raise ValueError(f"Manifest has {len(manifest)} rows; expected {num_train}.")
    if args.data_path is not None and manifest is None:
        from torchvision.datasets import ImageFolder

        dataset_size = len(ImageFolder(str(args.data_path)))
        if dataset_size != num_train:
            raise ValueError(f"ImageFolder has {dataset_size} images; expected {num_train}.")
    verify_imagefolder_order(args.data_path, manifest)

    removed = torch.where(labels == args.cluster_id)[0]
    if len(removed) == 0:
        raise ValueError(f"Cluster {args.cluster_id} is absent in {args.cluster_file}.")
    if len(removed) == num_train:
        raise ValueError(f"Removing cluster {args.cluster_id} leaves no training images.")

    strategy_space = {"pooled_rae_dino": "pooled-rae-dino", "clip": "clip"}
    strategy = "leave-one-cluster-out"
    if args.semantic_space is not None:
        strategy = f"leave-one-{strategy_space[args.semantic_space]}-cluster-out"
    directory = args.output_dir / f"cluster-{args.cluster_id:03d}" / "attributed"
    write_subset(directory, removed, num_train, manifest, {
        "kind": "attributed",
        "strategy": strategy,
        "semantic_space": args.semantic_space,
        "num_clusters": len(labels.unique()),
        "cluster_file": str(args.cluster_file),
        "cluster_id": args.cluster_id,
        "removed_clusters": [args.cluster_id],
        "num_base_images": num_train,
        "keep_indices": str(directory / "keep_indices.pt"),
        "remove_indices": str(directory / "remove_indices.pt"),
    })


def main() -> None:
    args = parse_args()
    if args.cluster_id is not None:
        write_cluster_subset(args)
        return

    with args.summary_json.open() as handle:
        summary = json.load(handle)
    if not isinstance(summary, list):
        raise TypeError("--summary-json must contain a list of trajectory records.")

    by_sample = {int(row["sample"]): row for row in summary}
    sample_ids = parse_sample_ids(args.sample_ids, set(by_sample))
    rows = [by_sample[index] for index in sample_ids]

    manifest = load_manifest(args.manifest)
    if args.num_train is not None:
        num_train = int(args.num_train)
    elif manifest is not None:
        num_train = len(manifest)
    else:
        raise ValueError("Provide either --manifest or --num-train.")

    verify_imagefolder_order(args.data_path, manifest)

    labels = None
    features = None
    if args.cluster_file is not None:
        labels, features = load_cluster_space(args.cluster_file)
        if labels.numel() != num_train:
            raise ValueError(
                f"Cluster labels contain {labels.numel()} images but num_train={num_train}."
            )
        if features is not None and features.shape[0] != num_train:
            raise ValueError(
                f"Semantic features contain {features.shape[0]} images but "
                f"num_train={num_train}."
            )

    removed, strategy_details = select_removed_indices(
        rows=rows,
        strategy=args.strategy,
        topk=args.topk,
        labels=labels,
        features=features,
        knn_k=args.knn_k,
        anchor_field=args.anchor_field,
    )

    common_metadata = {
        "summary_json": str(args.summary_json),
        "selected_trajectory_samples": sample_ids,
        **strategy_details,
    }

    write_subset(
        args.output_dir / "attributed",
        removed,
        num_train,
        manifest,
        {**common_metadata, "kind": "attributed"},
    )

    if args.control == "none":
        return

    if args.control == "random-global":
        control_removed = random_global_control(
            num_train=num_train,
            count=removed.numel(),
            excluded=removed,
            seed=args.control_seed,
        )
        control_name = f"control_random_global_seed{args.control_seed}"

    else:
        if labels is None:
            raise ValueError("random-cluster-matched requires --cluster-file.")
        control_removed = random_cluster_matched_control(
            labels=labels,
            attributed_removed=removed,
            seed=args.control_seed,
        )
        control_name = f"control_random_cluster_matched_seed{args.control_seed}"

    write_subset(
        args.output_dir / control_name,
        control_removed,
        num_train,
        manifest,
        {
            **common_metadata,
            "kind": args.control,
            "control_seed": args.control_seed,
            "matched_removal_count": int(removed.numel()),
        },
    )


if __name__ == "__main__":
    main()
