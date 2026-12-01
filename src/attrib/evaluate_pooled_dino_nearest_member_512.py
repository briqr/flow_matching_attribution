#!/usr/bin/env python3
from pathlib import Path
import argparse

import pandas as pd
import torch
import torch.nn.functional as F
from .rollout_utils import torch_load as load, write_csv




def unwrap(x):
    if isinstance(x, (list, tuple)):
        x = x[0]
    x = torch.as_tensor(x)
    if x.ndim > 1 and x.shape[0] == 1:
        x = x[0]
    return x

def pool_endpoint(x):
    x = x.float()

    if x.ndim == 4:
        # [B, C, H, W] -> [B, C]
        x = x.mean(dim=(-2, -1))
    elif x.ndim == 3:
        # Matches the existing RAE/DINO evaluator:
        # [B, C, tokens] -> [B, C]
        x = x.mean(dim=-1)
    elif x.ndim == 2:
        pass
    else:
        raise ValueError(f"Unexpected endpoint shape: {tuple(x.shape)}")

    return F.normalize(x, dim=1)




def main():
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint-file", type=Path, required=True)
    p.add_argument("--dino-cluster-file", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--available-clusters", default="0,1,2,3,4,5,6,7,8,9,10,11")
    p.add_argument("--query-batch-size", type=int, default=32)
    p.add_argument("--support-chunk-size", type=int, default=4096)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)

    # ---------------------------------------------------------
    # Generated endpoint latents
    # ---------------------------------------------------------
    ep = load(args.endpoint_file)
    endpoints = torch.as_tensor(ep["endpoint"]).float()
    sample_ids = torch.as_tensor(
        ep.get("sample_ids", torch.arange(len(endpoints)))
    ).long()

    queries = pool_endpoint(endpoints)
    print("queries:", queries.shape)

    # ---------------------------------------------------------
    # Training DINO features + intervention labels
    # ---------------------------------------------------------
    obj = load(args.dino_cluster_file)

    labels = unwrap(obj["labels"]).long().flatten()

    features = obj.get("x_org", obj.get("features"))
    if features is None:
        raise KeyError(
            f"{args.dino_cluster_file} contains neither x_org nor features"
        )

    features = torch.as_tensor(features).float()
    if features.ndim == 3 and features.shape[0] == 1:
        features = features[0]

    features = F.normalize(features.flatten(1), dim=1)

    if len(features) != len(labels):
        raise ValueError(
            f"features/labels mismatch: {len(features)} vs {len(labels)}"
        )

    available = [
        int(x) for x in args.available_clusters.split(",") if x.strip()
    ]

    print("training features:", features.shape)
    print("clusters:", sorted(torch.unique(labels).tolist()))
    print("available:", available)

    # ---------------------------------------------------------
    # Exact nearest-member score:
    #
    # s(q,k) = max_{i: label_i=k} cos(q, f_i)
    #
    # We chunk support only to avoid storing Q x N similarity
    # matrix. Result is still exact, not ANN.
    # ---------------------------------------------------------
    Q = len(queries)
    K = len(available)

    scores = torch.full((Q, K), -float("inf"))

    for q0 in range(0, Q, args.query_batch_size):
        q1 = min(Q, q0 + args.query_batch_size)
        q = queries[q0:q1].to(device)

        batch_scores = torch.full(
            (q1 - q0, K),
            -float("inf"),
            device=device,
        )

        for s0 in range(0, len(features), args.support_chunk_size):
            s1 = min(len(features), s0 + args.support_chunk_size)

            f = features[s0:s1].to(device)
            lab = labels[s0:s1].to(device)

            sim = q @ f.T

            for j, cluster in enumerate(available):
                mask = lab == cluster
                if mask.any():
                    vals = sim[:, mask].amax(dim=1)
                    batch_scores[:, j] = torch.maximum(
                        batch_scores[:, j], vals
                    )

        scores[q0:q1] = batch_scores.cpu()

        print(
            f"queries {q0}:{q1} done",
            flush=True,
        )

    # ---------------------------------------------------------
    # Save evaluator-compatible long CSV
    # ---------------------------------------------------------
    rows = []

    for qi, sid in enumerate(sample_ids.tolist()):
        for j, cluster in enumerate(available):
            rows.append({
                "sample_id": int(sid),
                "cluster": int(cluster),
                "method": "dino_endpoint_nearest_member",
                "score": float(scores[qi, j]),
            })

    out = args.output_dir / "static_scores_long.csv"
    write_csv(out, rows)

    selections = []
    for qi, sid in enumerate(sample_ids.tolist()):
        j = int(scores[qi].argmax())
        selections.append({
            "sample_id": int(sid),
            "selected_cluster": available[j],
            "nearest_member_cosine": float(scores[qi, j]),
        })

    write_csv(
        args.output_dir / "dino_endpoint_nearest_member_selections.csv",
        selections,
    )

    print("\nsaved:")
    print(out)
    print(args.output_dir / "dino_endpoint_nearest_member_selections.csv")


if __name__ == "__main__":
    main()
