#!/usr/bin/env python3
"""Score DINOv2-defined clusters by CLIP centroid and nearest-member cosine."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn.functional import normalize

from .evaluate_clip_to_dino_mapped_baselines import (
    decode_endpoints,
    encode_clip,
    load_endpoints,
    load_labels,
)
from utils.model_utils import instantiate_from_config
from .rollout_utils import torch_load, write_csv
from utils.train_utils import parse_configs


def load_training_features(path, manifest, clip_model):
    cache = torch_load(path)
    features = cache.get("features", cache.get("x_org"))
    if features is None:
        raise KeyError(f"{path} must contain 'features' or 'x_org'.")

    if "clip_model" in cache and cache["clip_model"] != clip_model:
        raise ValueError(f"{path} was encoded with {cache['clip_model']}, expected {clip_model}.")
    if manifest is not None and "image_paths" in cache:
        expected = [Path(row["path"]).resolve() for row in json.loads(manifest.read_text())]
        actual = [Path(path).resolve() for path in cache["image_paths"]]
        if expected != actual:
            raise ValueError("The training CLIP cache and DINO manifest have different image orders.")

    features = torch.as_tensor(features, dtype=torch.float32)
    if features.ndim == 3 and features.shape[0] == 1:
        features = features[0]
    return normalize(features.flatten(1), dim=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--endpoint-file", required=True, type=Path)
    parser.add_argument("--dino-cluster-file", required=True, type=Path)
    parser.add_argument("--clip-feature-file", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, help="Manifest used for the DINO partition.")
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    training = load_training_features(args.clip_feature_file, args.manifest, args.clip_model)
    labels = load_labels(args.dino_cluster_file, expected=len(training))
    endpoints, sample_ids, _ = load_endpoints(args.endpoint_file)
    device = torch.device(args.device)

    rae_config, *_ = parse_configs(args.config)
    rae = instantiate_from_config(rae_config).to(device).eval()
    images = decode_endpoints(rae, endpoints, device, args.batch_size)
    del rae
    queries = encode_clip(images, args.clip_model, device, args.batch_size)
    if queries.shape[1] != training.shape[1]:
        raise ValueError("Query and training CLIP embeddings have different dimensions.")

    rows = []
    for cluster in labels.unique(sorted=True).tolist():
        members = training[labels == cluster]
        center = normalize(members.mean(dim=0), dim=0)
        scores = {
            "clip_in_dino_centroid": (queries @ center).tolist(),
            "clip_in_dino_nearest_member": (queries @ members.T).amax(dim=1).tolist(),
        }
        for method, values in scores.items():
            rows.extend(
                {"sample_id": sample_id, "cluster": cluster, "method": method, "score": value}
                for sample_id, value in zip(sample_ids, values)
            )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "static_scores_long.csv", rows)


if __name__ == "__main__":
    main()
