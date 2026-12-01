#!/usr/bin/env python3
"""Map static CLIP neighbors/prototypes onto pooled-DINO intervention groups.

This evaluates two cross-representation baselines against a DINO leave-one-group-
out oracle without retraining CLIP-group deletion models.

For each generated query image:

1. clip_nearest_sample_to_dino
   Score each DINO group by the maximum CLIP cosine similarity between the
   query and any training sample in that DINO group. The selected DINO group is
   therefore the group containing the globally nearest CLIP training sample.

2. clip_centroid_medoid_to_dino
   Find the nearest CLIP cluster centroid. A centroid is not a training sample,
   so it cannot literally belong to a DINO cluster. We map each CLIP centroid
   to its CLIP medoid: the member of that CLIP cluster nearest to the centroid.
   The centroid is then assigned to the DINO cluster containing that medoid.
   Each DINO group receives the maximum query-to-CLIP-centroid cosine among
   centroids mapped to it.

Outputs
-------
static_scores_long.csv
    sample_id,cluster,method,score
    Compatible with evaluate_512_with_bootstrap_optional_selfcf.py through
    --static-scores-csv.

mapped_selections.csv
    Selected sample, selected CLIP centroid, medoid, and mapped DINO groups.

clip_centroid_to_dino_mapping.csv
    CLIP centroid -> medoid training index -> DINO group.

summary.json
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import to_pil_image
from .clip_features import encode_clip_batch, load_clip_encoder
from .rollout_utils import torch_load, write_csv

from stage1 import RAE
from utils.model_utils import instantiate_from_config
from utils.train_utils import parse_configs

Tensor = torch.Tensor


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--endpoint-file", type=Path, required=True)
    p.add_argument("--clip-cluster-file", type=Path, required=True)
    p.add_argument("--dino-cluster-file", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--sample-ids", default="all")
    p.add_argument(
        "--available-clusters",
        default="0,1,2,3,4,5,6,7,8,9,10,11",
        help="DINO groups with matching retrained oracle models.",
    )
    p.add_argument(
        "--clip-model",
        default="openai/clip-vit-base-patch32",
    )
    p.add_argument("--decode-batch-size", type=int, default=16)
    p.add_argument("--clip-batch-size", type=int, default=32)
    p.add_argument(
        "--missing-score",
        type=float,
        default=-1.0e9,
        help="Score assigned when no CLIP centroid maps to a DINO group.",
    )
    p.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
    )
    return p.parse_args()




def unwrap(value: Any) -> Tensor:
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError("Encountered an empty tensor payload.")
        value = value[0]
    tensor = torch.as_tensor(value)
    if tensor.ndim > 1 and tensor.shape[0] == 1:
        tensor = tensor[0]
    return tensor


def parse_ints(text: str) -> list[int]:
    values = [int(x.strip()) for x in text.split(",") if x.strip()]
    if not values:
        raise ValueError("No integer values supplied.")
    return values


def parse_sample_ids(text: str, available_ids: list[int]) -> list[int]:
    if text.strip().lower() == "all":
        return available_ids
    requested = parse_ints(text)
    known = set(available_ids)
    missing = [x for x in requested if x not in known]
    if missing:
        raise KeyError(f"Endpoint file lacks sample IDs: {missing[:20]}")
    return requested


def load_endpoints(path: Path) -> tuple[Tensor, list[int], dict[str, Any]]:
    payload = torch_load(path)
    metadata: dict[str, Any] = {}
    sample_ids: list[int] | None = None

    if isinstance(payload, dict):
        metadata = {
            key: value
            for key, value in payload.items()
            if key not in {"endpoint", "endpoints", "x", "samples"}
        }
        if "sample_ids" in payload:
            sample_ids = [
                int(x)
                for x in torch.as_tensor(payload["sample_ids"]).flatten().tolist()
            ]
        for key in ("endpoint", "endpoints", "x", "samples"):
            if key in payload:
                endpoint = torch.as_tensor(payload[key]).float()
                break
        else:
            raise KeyError(
                f"{path} is a dict but has no endpoint/endpoints/x/samples field."
            )
    else:
        endpoint = torch.as_tensor(payload).float()

    if endpoint.ndim < 3:
        raise ValueError(f"Unexpected endpoint shape: {tuple(endpoint.shape)}")
    if sample_ids is None:
        sample_ids = list(range(endpoint.shape[0]))
    if len(sample_ids) != endpoint.shape[0]:
        raise ValueError(
            f"sample_ids/endpoints mismatch: {len(sample_ids)} vs "
            f"{endpoint.shape[0]}"
        )
    return endpoint, sample_ids, metadata


def load_labels(path: Path, expected: int) -> Tensor:
    payload = torch_load(path)
    if not isinstance(payload, dict) or "labels" not in payload:
        raise KeyError(f"{path} must contain a labels tensor.")
    labels = unwrap(payload["labels"]).long().flatten()
    if labels.numel() != expected:
        raise ValueError(f"{path} has {labels.numel()} labels; expected {expected}.")
    return labels


def load_clip_space(path: Path) -> tuple[Tensor, Tensor, Tensor]:
    payload = torch_load(path)
    if not isinstance(payload, dict) or "labels" not in payload:
        raise KeyError(f"{path} must contain labels.")
    labels = unwrap(payload["labels"]).long().flatten()

    feature_value = payload.get("x_org", payload.get("features"))
    if feature_value is None:
        raise KeyError(f"{path} has neither x_org nor features.")
    features = torch.as_tensor(feature_value).float()
    if features.ndim == 3 and features.shape[0] == 1:
        features = features[0]
    features = F.normalize(features.flatten(1), dim=1)

    clip_ids = torch.unique(labels, sorted=True)
    if "centers" in payload:
        centers_raw = unwrap(payload["centers"]).float()
        if centers_raw.ndim > 2:
            centers_raw = centers_raw.flatten(1)
        if centers_raw.shape[0] <= int(clip_ids.max()):
            raise ValueError(
                f"Centroid rows {centers_raw.shape[0]} do not cover CLIP ID "
                f"{int(clip_ids.max())}."
            )
        centers = centers_raw[clip_ids]
    else:
        centers = torch.stack(
            [features[labels == int(k)].mean(dim=0) for k in clip_ids]
        )
    centers = F.normalize(centers, dim=1)

    if labels.numel() != features.shape[0]:
        raise ValueError(
            f"CLIP labels/features mismatch: {labels.numel()} vs "
            f"{features.shape[0]}."
        )
    return labels, features, centers


@torch.no_grad()
def decode_endpoints(
    rae: RAE,
    endpoints: Tensor,
    device: torch.device,
    batch_size: int,
) -> list[Image.Image]:
    images: list[Image.Image] = []
    for start in range(0, endpoints.shape[0], batch_size):
        z = endpoints[start : start + batch_size].to(device)
        decoded = rae.decode(z).detach().float().cpu().clamp(0, 1)
        images.extend(to_pil_image(image).convert("RGB") for image in decoded)
    return images


@torch.no_grad()
def encode_clip(
    images: list[Image.Image],
    model_name: str,
    device: torch.device,
    batch_size: int,
) -> Tensor:
    processor, model = load_clip_encoder(model_name, device)
    batches = [
        encode_clip_batch(images[start:start + batch_size], processor, model, device)
        for start in range(0, len(images), batch_size)
    ]
    return torch.cat(batches)


def centroid_medoid_mapping(
    *,
    clip_labels: Tensor,
    clip_features: Tensor,
    clip_centers: Tensor,
    dino_labels: Tensor,
) -> tuple[Tensor, Tensor, list[dict[str, Any]]]:
    """Map each CLIP centroid to its nearest member, then to that member's DINO group."""
    clip_ids = torch.unique(clip_labels, sorted=True)
    if clip_ids.numel() != clip_centers.shape[0]:
        raise ValueError("CLIP ID/centroid count mismatch.")

    medoid_indices = torch.empty(clip_ids.numel(), dtype=torch.long)
    mapped_dino = torch.empty_like(medoid_indices)
    rows: list[dict[str, Any]] = []

    for pos, clip_id_tensor in enumerate(clip_ids):
        clip_id = int(clip_id_tensor)
        members = torch.nonzero(clip_labels == clip_id, as_tuple=False).flatten()
        if members.numel() == 0:
            raise RuntimeError(f"Empty CLIP cluster {clip_id}.")
        similarities = clip_features[members] @ clip_centers[pos]
        local = int(similarities.argmax())
        medoid = int(members[local])
        dino_group = int(dino_labels[medoid])

        medoid_indices[pos] = medoid
        mapped_dino[pos] = dino_group
        rows.append(
            {
                "clip_cluster": clip_id,
                "clip_centroid_position": pos,
                "medoid_training_index": medoid,
                "medoid_centroid_cosine": float(similarities[local]),
                "mapped_dino_cluster": dino_group,
                "clip_cluster_size": int(members.numel()),
            }
        )

    return medoid_indices, mapped_dino, rows


def max_scores_by_label(
    similarities: Tensor,
    labels: Tensor,
    cluster_ids: Tensor,
    missing_score: float,
) -> Tensor:
    """Maximum similarity per target label for [Q,N] similarities."""
    output = torch.full(
        (similarities.shape[0], cluster_ids.numel()),
        float(missing_score),
        dtype=similarities.dtype,
    )
    for pos, cluster_tensor in enumerate(cluster_ids):
        mask = labels == int(cluster_tensor)
        if bool(mask.any()):
            output[:, pos] = similarities[:, mask].max(dim=1).values
    return output


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")

    complete_endpoints, complete_ids, endpoint_metadata = load_endpoints(
        args.endpoint_file
    )
    sample_ids = parse_sample_ids(args.sample_ids, complete_ids)
    position = {sample_id: pos for pos, sample_id in enumerate(complete_ids)}
    selected_endpoints = complete_endpoints[
        [position[sample_id] for sample_id in sample_ids]
    ]

    clip_labels, train_clip, clip_centers = load_clip_space(
        args.clip_cluster_file
    )
    dino_labels = load_labels(
        args.dino_cluster_file, expected=train_clip.shape[0]
    )
    dino_cluster_ids = torch.unique(dino_labels, sorted=True)
    available_clusters = parse_ints(args.available_clusters)
    dino_id_set = set(int(x) for x in dino_cluster_ids.tolist())
    absent = [cluster for cluster in available_clusters if cluster not in dino_id_set]
    if absent:
        raise ValueError(
            f"Requested available DINO clusters absent from labels: {absent}"
        )

    if clip_labels.numel() != dino_labels.numel():
        raise ValueError(
            "CLIP and DINO cluster files do not refer to the same number of "
            "training images."
        )

    (
        rae_config,
        _model_config,
        _transport_config,
        _sampler_config,
        _guidance_config,
        _misc,
        _training,
        _eval,
    ) = parse_configs(args.config)
    rae: RAE = instantiate_from_config(rae_config).to(device)
    rae.eval().requires_grad_(False)

    print(f"Decoding {len(sample_ids)} endpoint latents.", flush=True)
    query_images = decode_endpoints(
        rae,
        selected_endpoints,
        device,
        args.decode_batch_size,
    )
    del rae
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("Encoding query images with CLIP.", flush=True)
    query_clip = encode_clip(
        query_images,
        args.clip_model,
        device,
        args.clip_batch_size,
    )
    if query_clip.shape[1] != train_clip.shape[1]:
        raise ValueError(
            f"Query CLIP dimension {query_clip.shape[1]} != stored training "
            f"dimension {train_clip.shape[1]}."
        )

    medoid_indices, centroid_to_dino, mapping_rows = centroid_medoid_mapping(
        clip_labels=clip_labels,
        clip_features=train_clip,
        clip_centers=clip_centers,
        dino_labels=dino_labels,
    )
    write_csv(
        args.output_dir / "clip_centroid_to_dino_mapping.csv",
        mapping_rows,
    )

    sample_similarity = query_clip @ train_clip.T
    centroid_similarity = query_clip @ clip_centers.T

    nn_group_scores = max_scores_by_label(
        sample_similarity,
        dino_labels,
        dino_cluster_ids,
        args.missing_score,
    )
    centroid_group_scores = max_scores_by_label(
        centroid_similarity,
        centroid_to_dino,
        dino_cluster_ids,
        args.missing_score,
    )

    global_nn_score, global_nn_index = sample_similarity.max(dim=1)
    global_centroid_score, global_centroid_pos = centroid_similarity.max(dim=1)

    selections: list[dict[str, Any]] = []
    long_rows: list[dict[str, Any]] = []
    available_set = set(available_clusters)

    for qpos, sample_id in enumerate(sample_ids):
        nn_index = int(global_nn_index[qpos])
        centroid_pos = int(global_centroid_pos[qpos])
        centroid_medoid = int(medoid_indices[centroid_pos])

        nn_all_pos = int(nn_group_scores[qpos].argmax())
        centroid_all_pos = int(centroid_group_scores[qpos].argmax())

        available_positions = [
            pos
            for pos, cluster in enumerate(dino_cluster_ids.tolist())
            if int(cluster) in available_set
        ]
        available_tensor = torch.tensor(available_positions, dtype=torch.long)
        nn_available_pos = int(
            available_tensor[nn_group_scores[qpos, available_tensor].argmax()]
        )
        centroid_available_pos = int(
            available_tensor[
                centroid_group_scores[qpos, available_tensor].argmax()
            ]
        )

        selections.append(
            {
                "sample_id": int(sample_id),
                "clip_nearest_training_index": nn_index,
                "clip_nearest_training_cosine": float(global_nn_score[qpos]),
                "clip_nearest_training_dino_cluster": int(dino_labels[nn_index]),
                "clip_nearest_centroid_position": centroid_pos,
                "clip_nearest_centroid_cosine": float(
                    global_centroid_score[qpos]
                ),
                "clip_nearest_centroid_medoid_index": centroid_medoid,
                "clip_nearest_centroid_medoid_dino_cluster": int(
                    dino_labels[centroid_medoid]
                ),
                "nn_mapped_top1_all_dino": int(dino_cluster_ids[nn_all_pos]),
                "centroid_medoid_mapped_top1_all_dino": int(
                    dino_cluster_ids[centroid_all_pos]
                ),
                "nn_mapped_top1_available_dino": int(
                    dino_cluster_ids[nn_available_pos]
                ),
                "centroid_medoid_mapped_top1_available_dino": int(
                    dino_cluster_ids[centroid_available_pos]
                ),
            }
        )

        for cluster_pos, cluster_tensor in enumerate(dino_cluster_ids):
            cluster = int(cluster_tensor)
            long_rows.append(
                {
                    "sample_id": int(sample_id),
                    "cluster": cluster,
                    "method": "clip_nearest_sample_to_dino",
                    "score": float(nn_group_scores[qpos, cluster_pos]),
                }
            )
            long_rows.append(
                {
                    "sample_id": int(sample_id),
                    "cluster": cluster,
                    "method": "clip_centroid_medoid_to_dino",
                    "score": float(centroid_group_scores[qpos, cluster_pos]),
                }
            )

    write_csv(args.output_dir / "mapped_selections.csv", selections)
    write_csv(args.output_dir / "static_scores_long.csv", long_rows)

    mapped_counts = {
        str(int(cluster)): int((centroid_to_dino == int(cluster)).sum())
        for cluster in dino_cluster_ids
    }
    agreement = sum(
        int(
            row["nn_mapped_top1_available_dino"]
            == row["centroid_medoid_mapped_top1_available_dino"]
        )
        for row in selections
    ) / len(selections)

    summary = {
        "num_queries": len(sample_ids),
        "num_training_images": int(train_clip.shape[0]),
        "num_clip_clusters": int(clip_centers.shape[0]),
        "num_dino_clusters": int(dino_cluster_ids.numel()),
        "available_dino_clusters": available_clusters,
        "clip_model": args.clip_model,
        "endpoint_file": str(args.endpoint_file),
        "clip_cluster_file": str(args.clip_cluster_file),
        "dino_cluster_file": str(args.dino_cluster_file),
        "centroid_mapping": (
            "Each CLIP centroid is mapped to the DINO cluster containing its "
            "nearest member (CLIP medoid)."
        ),
        "num_clip_centroids_mapped_to_each_dino_cluster": mapped_counts,
        "top1_agreement_between_two_mapped_baselines_available": agreement,
        "endpoint_metadata": endpoint_metadata,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )

    print(json.dumps(summary, indent=2, default=str))
    print(f"Saved outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
