#!/usr/bin/env python3
"""Model-free NDA-style attribution for linear flow matching.

This evaluator never loads or calls the trained flow model.  For each query it
loads a generated endpoint q and a path-noise epsilon, constructs the prescribed
training interpolant

    x_t = (1 - t) q + t epsilon,       t=0 data, t=1 noise,

and evaluates the empirical finite-data closed-form optimum at (x_t, t).
It integrates two group scores over time:

    mass:      Lambda_k = sum_{i in C_k} lambda_i
    deletion:  RMS(v_CF^{-k} - v_CF)

The long-form output is directly consumable by the existing 512-query oracle
evaluator as a static-score file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from .rollout_utils import write_csv

from .cf_removal import ShardedSupport, SupportProvider, load_resident_support
from .eval_cluster_mass_and_deletion_rankings import (
    all_cluster_scores_at_state,
    load_cluster_labels,
    load_json,
    parse_times,
    trapezoid_integrate,
)

Tensor = torch.Tensor


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--latent-cache", type=Path, required=True)
    p.add_argument("--semantic-clusters", type=Path, required=True)
    p.add_argument(
        "--initial-noise",
        type=Path,
        default=None,
        help="Required only for --corruption-mode paired.",
    )
    p.add_argument("--endpoint-file", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--sample-ids",
        default="all",
        help=(
            "Query IDs to evaluate. IDs are matched through endpoint sample_ids "
            "and, in paired mode, through noise sample_ids."
        ),
    )
    p.add_argument(
        "--times",
        default="0.9,0.7,0.5,0.3,0.1,0.05,0.02",
        help="Descending FM times; repository convention is t=1 noise, t=0 data.",
    )
    p.add_argument("--query-batch-size", type=int, default=8)
    p.add_argument(
        "--corruption-mode",
        choices=["resample", "paired"],
        default="resample",
        help=(
            "resample: forward-corrupt each endpoint with fresh deterministic "
            "Gaussian noise (closest to NDA); paired: use its generation noise."
        ),
    )
    p.add_argument("--num-corruptions", type=int, default=1)
    p.add_argument("--corruption-seed", type=int, default=20260829)
    p.add_argument("--topk-clusters", type=int, default=10)
    p.add_argument(
        "--available-clusters",
        default="all",
        help="Comma-separated oracle groups to emit, or all semantic clusters.",
    )
    p.add_argument(
        "--support-backend", choices=["resident", "stream"], default="resident"
    )
    p.add_argument(
        "--support-storage-dtype",
        choices=["float16", "bfloat16", "float32"],
        default="float16",
    )
    p.add_argument("--support-chunk-size", type=int, default=2048)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return p.parse_args()


def torch_load(path: Path, *, weights_only: bool = False) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=weights_only)
    except TypeError:
        return torch.load(path, map_location="cpu")


def tensor_sha256(x: Tensor) -> str:
    return hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def load_named_tensor(
    path: Path,
    keys: tuple[str, ...],
    latent_shape: tuple[int, ...],
) -> tuple[Tensor, list[int] | None, dict[str, Any]]:
    payload = torch_load(path)
    ids: list[int] | None = None
    metadata: dict[str, Any] = {}
    if isinstance(payload, dict):
        if "sample_ids" in payload:
            ids = [int(x) for x in torch.as_tensor(payload["sample_ids"]).flatten()]
        metadata = {
            key: value
            for key, value in payload.items()
            if key not in set(keys) | {"sample_ids"}
        }
        for key in keys:
            if key in payload:
                value = payload[key]
                break
        else:
            raise KeyError(f"{path} has none of the tensor keys {keys}.")
    else:
        value = payload

    tensor = torch.as_tensor(value).float()
    if tensor.ndim != len(latent_shape) + 1 or tuple(tensor.shape[1:]) != latent_shape:
        raise ValueError(
            f"{path} has shape {tuple(tensor.shape)}; expected [N,{','.join(map(str, latent_shape))}]."
        )
    if ids is not None and len(ids) != tensor.shape[0]:
        raise ValueError(f"{path}: {len(ids)} sample IDs for {tensor.shape[0]} rows.")
    if ids is not None and len(set(ids)) != len(ids):
        raise ValueError(f"{path} contains duplicate sample IDs.")
    return tensor, ids, metadata


def parse_requested_ids(text: str, endpoint_ids: list[int]) -> list[int]:
    if text.strip().lower() == "all":
        requested = list(endpoint_ids)
    else:
        requested = [int(x.strip()) for x in text.split(",") if x.strip()]
    if not requested:
        raise ValueError("No sample IDs supplied.")
    endpoint_set = set(endpoint_ids)
    missing_endpoints = [x for x in requested if x not in endpoint_set]
    if missing_endpoints:
        raise KeyError(f"Endpoint file lacks sample IDs: {missing_endpoints[:20]}")
    return requested


def deterministic_resampled_noise(
    sample_ids: list[int],
    latent_shape: tuple[int, ...],
    base_seed: int,
    corruption_index: int,
) -> Tensor:
    """Draw batching-independent common noise for one Monte Carlo replicate."""
    pieces = []
    modulus = 2**63 - 1
    for sample_id in sample_ids:
        seed = (
            int(base_seed)
            + 1_000_003 * int(corruption_index)
            + 9_176 * int(sample_id)
        ) % modulus
        generator = torch.Generator(device="cpu").manual_seed(seed)
        pieces.append(torch.randn(latent_shape, generator=generator))
    return torch.stack(pieces)


def parse_available(text: str, cluster_ids: Tensor) -> list[int]:
    present = {int(x) for x in cluster_ids.tolist()}
    if text.strip().lower() == "all":
        return sorted(present)
    values = [int(x.strip()) for x in text.split(",") if x.strip()]
    absent = [x for x in values if x not in present]
    if absent:
        raise ValueError(f"Requested clusters absent from semantic labels: {absent}")
    return values




@torch.no_grad()
def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.query_batch_size <= 0 or args.num_corruptions <= 0:
        raise ValueError("Batch size and number of corruptions must be positive.")
    if args.corruption_mode == "paired" and args.initial_noise is None:
        raise ValueError("--corruption-mode paired requires --initial-noise.")
    if args.corruption_mode == "paired" and args.num_corruptions != 1:
        raise ValueError("Paired mode has exactly one path noise; use --num-corruptions 1.")

    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")

    cache_metadata = load_json(args.latent_cache / "metadata.json")
    latent_shape = tuple(cache_metadata["latent_shape"])
    num_base_images = int(cache_metadata["num_base_images"])
    _, labels_internal_cpu, original_cluster_ids = load_cluster_labels(
        args.semantic_clusters, num_base_images
    )
    num_clusters = int(original_cluster_ids.numel())
    available_clusters = parse_available(args.available_clusters, original_cluster_ids)

    all_endpoints, endpoint_ids_or_none, endpoint_metadata = load_named_tensor(
        args.endpoint_file, ("endpoint", "endpoints", "x", "samples"), latent_shape
    )
    endpoint_ids = (
        endpoint_ids_or_none
        if endpoint_ids_or_none is not None
        else list(range(all_endpoints.shape[0]))
    )
    sample_ids = parse_requested_ids(args.sample_ids, endpoint_ids)
    endpoint_position = {sample_id: pos for pos, sample_id in enumerate(endpoint_ids)}
    selected_endpoints = all_endpoints[
        [endpoint_position[sample_id] for sample_id in sample_ids]
    ].contiguous()

    noise_metadata: dict[str, Any] = {}
    paired_noise: Tensor | None = None
    if args.corruption_mode == "paired":
        assert args.initial_noise is not None
        all_noise, noise_ids, noise_metadata = load_named_tensor(
            args.initial_noise, ("noise", "initial_noise", "x"), latent_shape
        )
        if noise_ids is None:
            noise_ids = list(range(all_noise.shape[0]))
        noise_position = {sample_id: pos for pos, sample_id in enumerate(noise_ids)}
        missing_noise = [x for x in sample_ids if x not in noise_position]
        if missing_noise:
            raise KeyError(f"Noise file lacks sample IDs: {missing_noise[:20]}")
        paired_noise = all_noise[
            [noise_position[sample_id] for sample_id in sample_ids]
        ].contiguous()

    times_list = parse_times(args.times)
    times = torch.tensor(times_list, dtype=torch.float32)
    shard_paths = sorted((args.latent_cache / "shards").glob("shard-*.pt"))
    if not shard_paths:
        raise FileNotFoundError(f"No latent shards under {args.latent_cache / 'shards'}")
    if args.support_backend == "resident":
        dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }[args.support_storage_dtype]
        support: SupportProvider = load_resident_support(
            args.latent_cache,
            device=device,
            storage_dtype=dtype,
            chunk_size=args.support_chunk_size,
        )
    else:
        support = ShardedSupport(
            shard_paths=shard_paths, chunk_size=args.support_chunk_size
        )
    labels_internal = labels_internal_cpu.to(device)

    mass_history = torch.zeros(len(times_list), len(sample_ids), num_clusters)
    deletion_history = torch.zeros_like(mass_history)
    for corruption_index in range(args.num_corruptions):
        if paired_noise is not None:
            path_noise = paired_noise
        else:
            path_noise = deterministic_resampled_noise(
                sample_ids,
                latent_shape,
                args.corruption_seed,
                corruption_index,
            )
        for time_index, t in enumerate(times_list):
            mass_parts: list[Tensor] = []
            deletion_parts: list[Tensor] = []
            for start in range(0, len(sample_ids), args.query_batch_size):
                stop = min(start + args.query_batch_size, len(sample_ids))
                epsilon = path_noise[start:stop].to(device)
                endpoint = selected_endpoints[start:stop].to(device)
                # Exact linear FM corruption/interpolant; no learned trajectory.
                x_t = (1.0 - float(t)) * endpoint + float(t) * epsilon
                scores = all_cluster_scores_at_state(
                    x=x_t,
                    t=t,
                    support=support,
                    labels_internal=labels_internal,
                    num_clusters=num_clusters,
                )
                mass_parts.append(scores["cluster_mass"].cpu())
                deletion_parts.append(scores["deletion_velocity_rms"].cpu())
                print(
                    f"noise={corruption_index + 1}/{args.num_corruptions} "
                    f"t={t:.4f} queries {start}:{stop}/{len(sample_ids)}",
                    flush=True,
                )
            mass_history[time_index] += torch.cat(mass_parts)
            deletion_history[time_index] += torch.cat(deletion_parts)
    mass_history /= args.num_corruptions
    deletion_history /= args.num_corruptions
    integrated_mass, time_range = trapezoid_integrate(mass_history, times)
    integrated_deletion, deletion_range = trapezoid_integrate(
        deletion_history, times
    )
    if abs(time_range - deletion_range) > 1e-9 or time_range <= 0:
        raise RuntimeError("Invalid integration range.")
    mean_mass = integrated_mass / time_range
    mean_deletion = integrated_deletion / time_range

    cluster_to_internal = {
        int(cluster): pos for pos, cluster in enumerate(original_cluster_ids.tolist())
    }
    available_internal = torch.tensor(
        [cluster_to_internal[x] for x in available_clusters], dtype=torch.long
    )
    topk = min(args.topk_clusters, len(available_clusters))
    summary_rows: list[dict[str, Any]] = []
    long_rows: list[dict[str, Any]] = []
    time_rows: list[dict[str, Any]] = []

    for qpos, sample_id in enumerate(sample_ids):
        mass_available = mean_mass[qpos, available_internal]
        deletion_available = mean_deletion[qpos, available_internal]
        mass_values, mass_order = torch.sort(mass_available, descending=True)
        deletion_values, deletion_order = torch.sort(deletion_available, descending=True)
        mass_clusters = [available_clusters[int(x)] for x in mass_order]
        deletion_clusters = [available_clusters[int(x)] for x in deletion_order]
        summary_rows.append(
            {
                "sample_id": sample_id,
                "mass_top1": mass_clusters[0],
                "mass_top1_mean": float(mass_values[0]),
                "deletion_top1": deletion_clusters[0],
                "deletion_top1_mean_rms": float(deletion_values[0]),
                "top1_agree": mass_clusters[0] == deletion_clusters[0],
                "mass_topk_json": json.dumps(
                    [
                        {"cluster": mass_clusters[j], "score": float(mass_values[j])}
                        for j in range(topk)
                    ]
                ),
                "deletion_topk_json": json.dumps(
                    [
                        {
                            "cluster": deletion_clusters[j],
                            "score": float(deletion_values[j]),
                        }
                        for j in range(topk)
                    ]
                ),
            }
        )
        for cluster in available_clusters:
            internal = cluster_to_internal[cluster]
            long_rows.extend(
                [
                    {
                        "sample_id": sample_id,
                        "cluster": cluster,
                        "method": f"nda_fm_linear_mass_{args.corruption_mode}",
                        "score": float(mean_mass[qpos, internal]),
                    },
                    {
                        "sample_id": sample_id,
                        "cluster": cluster,
                        "method": f"nda_fm_linear_deletion_{args.corruption_mode}",
                        "score": float(mean_deletion[qpos, internal]),
                    },
                ]
            )
        for tidx, t in enumerate(times_list):
            for cluster in available_clusters:
                internal = cluster_to_internal[cluster]
                time_rows.append(
                    {
                        "sample_id": sample_id,
                        "t": t,
                        "cluster": cluster,
                        "mass": float(mass_history[tidx, qpos, internal]),
                        "deletion_velocity_rms": float(
                            deletion_history[tidx, qpos, internal]
                        ),
                    }
                )

    write_csv(args.output_dir / "cluster_rankings.csv", summary_rows)
    write_csv(args.output_dir / "static_scores_long.csv", long_rows)
    write_csv(args.output_dir / "scores_by_time_long.csv", time_rows)
    torch.save(
        {
            "method": "nda_fm_linear_interpolant",
            "time_convention": "t=1 noise, t=0 data",
            "sample_ids": torch.tensor(sample_ids),
            "times": times,
            "original_cluster_ids": original_cluster_ids,
            "available_clusters": torch.tensor(available_clusters),
            "cluster_mass_history": mass_history,
            "deletion_velocity_rms_history": deletion_history,
            "mean_cluster_mass": mean_mass,
            "mean_deletion_velocity_rms": mean_deletion,
            "integrated_time_range": time_range,
            "corruption_mode": args.corruption_mode,
            "num_corruptions": args.num_corruptions,
            "corruption_seed": args.corruption_seed,
            "initial_noise_sha256_selected": (
                tensor_sha256(paired_noise) if paired_noise is not None else None
            ),
            "endpoint_sha256_selected": tensor_sha256(selected_endpoints),
        },
        args.output_dir / "nda_fm_linear_scores.pt",
    )
    manifest = {
        "method": "NDA-style model-free FM attribution",
        "path": "x_t = (1-t) * endpoint + t * initial_noise",
        "trained_model_loaded": False,
        "latent_cache": str(args.latent_cache),
        "semantic_clusters": str(args.semantic_clusters),
        "corruption_mode": args.corruption_mode,
        "initial_noise": str(args.initial_noise) if args.initial_noise else None,
        "num_corruptions": args.num_corruptions,
        "corruption_seed": args.corruption_seed,
        "endpoint_file": str(args.endpoint_file),
        "sample_ids": sample_ids,
        "times": times_list,
        "integrated_time_range": time_range,
        "available_clusters": available_clusters,
        "support_backend": args.support_backend,
        "query_batch_size": args.query_batch_size,
        "noise_metadata": noise_metadata,
        "endpoint_metadata": endpoint_metadata,
    }
    (args.output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str)
    )
    print(f"Saved NDA-FM scores to {args.output_dir}")


if __name__ == "__main__":
    main()
