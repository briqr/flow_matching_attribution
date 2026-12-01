#!/usr/bin/env python3
r"""Score cluster mass and deletion gaps using empirical-CF trajectories.

Integrate the full-data empirical field and score each cluster's posterior
mass along that trajectory. The mass score is the trapezoidal time average
over the requested positive times.

For deletion gaps, also evolve an independent leave-one-cluster-out
trajectory from the same initial noise:

    dz_t^D/dt    = v_CF,D(z_t^D,t)
    dz_t^{-k}/dt = v_CF,D\k(z_t^{-k},t)

The finite empirical CF is singular at t=0. We integrate to --times[-1]
(default 0.02) and use the local denoised posterior mean

    z_hat_0 = z_t - t v_CF(z_t,t)

as the endpoint estimate.

Both scores use the cached latent support and supplied clustering.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from .rollout_utils import per_sample_rms, torch_load, trapezoid, write_csv

from .cf_removal import ShardedSupport, closed_form_full, load_resident_support
from .cf_subset_removal import build_removed_mask, closed_form_subset_deletion

Tensor = torch.Tensor




def unwrap(value: Any) -> Tensor:
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError("Empty tensor payload.")
        value = value[0]
    tensor = torch.as_tensor(value)
    if tensor.ndim > 1 and tensor.shape[0] == 1:
        tensor = tensor[0]
    return tensor


def parse_ids(text: str, total: int) -> list[int]:
    if text.strip().lower() == "all":
        return list(range(total))
    values = [int(x.strip()) for x in text.split(",") if x.strip()]
    if not values:
        raise ValueError("No sample IDs supplied.")
    bad = [x for x in values if x < 0 or x >= total]
    if bad:
        raise IndexError(f"Noise rows out of range: {bad}")
    return values


def parse_ints(text: str) -> list[int]:
    values = [int(x.strip()) for x in text.split(",") if x.strip()]
    if not values:
        raise ValueError("No cluster IDs supplied.")
    return values


def parse_times(text: str) -> list[float]:
    values = [float(x.strip()) for x in text.split(",") if x.strip()]
    if not values or any(first <= second for first, second in zip(values, values[1:])):
        raise ValueError(f"Times must be non-empty and descending: {values}")
    if not all(0.0 < t < 1.0 for t in values):
        raise ValueError("All target times must lie strictly inside (0,1).")
    return values


def load_noise(path: Path, latent_shape: tuple[int, ...]) -> Tensor:
    payload = torch_load(path)
    if isinstance(payload, dict):
        for key in ("noise", "initial_noise", "x"):
            if key in payload:
                payload = payload[key]
                break
        else:
            raise KeyError(f"{path} has no noise/initial_noise/x tensor.")
    noise = torch.as_tensor(payload).float()
    if tuple(noise.shape[1:]) != latent_shape:
        raise ValueError(
            f"Noise shape {tuple(noise.shape[1:])}; expected {latent_shape}."
        )
    return noise


@torch.no_grad()
def heun_snapshots(
    *,
    initial: Tensor,
    targets: list[float],
    max_dt: float,
    velocity: Callable[[Tensor, float], Tensor],
    start_t: float,
) -> list[Tensor]:
    x = initial.clone()
    current_t = float(start_t)
    snapshots: list[Tensor] = []

    for target_t in targets:
        distance = current_t - target_t
        if distance < 0:
            raise ValueError(f"Cannot integrate upward: {current_t} -> {target_t}")
        steps = max(1, math.ceil(distance / max_dt))
        dt = (target_t - current_t) / steps

        for _ in range(steps):
            next_t = current_t + dt
            first = velocity(x, current_t)
            predicted = x + dt * first
            second = velocity(predicted, next_t)
            x = x + 0.5 * dt * (first + second)
            current_t = next_t

        snapshots.append(x.detach().cpu())
    return snapshots




def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--latent-cache", type=Path, required=True)
    p.add_argument("--cluster-file", type=Path, required=True)
    p.add_argument("--initial-noise", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--sample-ids", default="all")
    p.add_argument("--clusters", default="0,1,2,3,4,5,6,7,8,9,10,11")
    p.add_argument(
        "--score", choices=["both", "mass", "gap"], default="both",
        help="Use mass to score only the full analytical trajectory and skip LOCO integration.",
    )
    p.add_argument(
        "--times",
        default="0.9,0.7,0.5,0.3,0.1,0.05,0.02",
    )
    p.add_argument("--start-t", type=float, default=0.9999)
    p.add_argument("--max-ode-dt", type=float, default=0.02)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument(
        "--support-backend",
        choices=["resident", "stream"],
        default="stream",
    )
    p.add_argument(
        "--support-storage-dtype",
        choices=["float16", "bfloat16", "float32"],
        default="float16",
    )
    p.add_argument("--support-chunk-size", type=int, default=512)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = p.parse_args()
    if not math.isfinite(args.max_ode_dt) or args.max_ode_dt <= 0:
        p.error("--max-ode-dt must be finite and positive.")
    if args.batch_size < 1:
        p.error("--batch-size must be positive.")
    score_mass = args.score in ("mass", "both")
    score_gap = args.score in ("gap", "both")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")

    metadata = json.loads((args.latent_cache / "metadata.json").read_text())
    latent_shape = tuple(metadata["latent_shape"])
    num_base_images = int(metadata["num_base_images"])

    cluster_obj = torch_load(args.cluster_file)
    if not isinstance(cluster_obj, dict) or "labels" not in cluster_obj:
        raise KeyError(f"{args.cluster_file} must contain labels.")
    labels = unwrap(cluster_obj["labels"]).long().flatten()
    if labels.numel() != num_base_images:
        raise ValueError(
            f"Cluster labels={labels.numel()} vs base images={num_base_images}."
        )

    all_noise = load_noise(args.initial_noise, latent_shape)
    sample_ids = parse_ids(args.sample_ids, int(all_noise.shape[0]))
    clusters = parse_ints(args.clusters)
    if len(clusters) != len(set(clusters)):
        p.error("--clusters must contain unique cluster IDs.")
    cluster_ids, cluster_indices = labels.unique(sorted=True, return_inverse=True)
    cluster_columns = {cluster: column for column, cluster in enumerate(cluster_ids.tolist())}
    unknown_clusters = sorted(set(clusters) - cluster_columns.keys())
    if unknown_clusters:
        p.error(f"Clusters absent from the partition: {unknown_clusters}")
    cluster_indices = cluster_indices.to(device)
    targets = parse_times(args.times)
    if not (targets[0] < args.start_t < 1.0):
        raise ValueError(
            f"Need first target < start_t < 1, got {targets[0]}, {args.start_t}."
        )

    shard_paths = sorted((args.latent_cache / "shards").glob("shard-*.pt"))
    if args.support_backend == "resident":
        dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }[args.support_storage_dtype]
        support = load_resident_support(
            args.latent_cache,
            device=device,
            storage_dtype=dtype,
            chunk_size=args.support_chunk_size,
        )
    else:
        if not shard_paths:
            raise FileNotFoundError(args.latent_cache / "shards")
        support = ShardedSupport(
            shard_paths=shard_paths,
            chunk_size=args.support_chunk_size,
        )

    removed_by_cluster = {
        cluster: torch.nonzero(labels == cluster, as_tuple=False).flatten().long()
        for cluster in clusters
    } if score_gap else {}
    rows: list[dict[str, Any]] = []

    for batch_start in range(0, len(sample_ids), args.batch_size):
        batch_ids = sample_ids[batch_start : batch_start + args.batch_size]
        noise = all_noise[batch_ids].to(device)
        batch = noise.shape[0]

        def full_velocity(x: Tensor, t: float) -> Tensor:
            return closed_form_full(x, t, support)[0]

        print(f"Full CF batch sample_ids={batch_ids}", flush=True)
        full_snapshots = heun_snapshots(
            initial=noise,
            targets=targets,
            max_dt=args.max_ode_dt,
            velocity=full_velocity,
            start_t=args.start_t,
        )
        if score_mass:
            mass_history = []
            for state, t in zip(full_snapshots, targets):
                full_v_final, mass = closed_form_full(
                    state.to(device), t, support,
                    cluster_indices=cluster_indices, num_clusters=len(cluster_columns),
                )
                assert mass is not None
                mass_history.append(mass.cpu())
            mass_at_times = torch.stack(mass_history)
            time_span = targets[0] - targets[-1]
            mean_mass = mass_at_times[0]
            if time_span > 0:
                ascending_times = -mass_at_times.new_tensor(targets, dtype=torch.float64)
                mean_mass = torch.trapezoid(mass_at_times, x=ascending_times, dim=0) / time_span
        if score_gap:
            full_final = full_snapshots[-1].to(device)
            if not score_mass:
                full_v_final = full_velocity(full_final, targets[-1])
            full_endpoint = (full_final - targets[-1] * full_v_final).cpu()

        for cluster in clusters:
            batch_rows: list[dict[str, Any]] = [
                {"sample_id": sample_id, "cluster": cluster}
                for sample_id in batch_ids
            ]
            if score_mass:
                column = cluster_columns[cluster]
                for pos, row in enumerate(batch_rows):
                    row["cf_self_mean_cluster_mass"] = mean_mass[pos, column].item()
                    for t, mass in zip(targets, mass_at_times[:, pos, column]):
                        row[f"cf_self_cluster_mass_t_{t:g}"] = mass.item()
            rows.extend(batch_rows)
            if not score_gap:
                continue

            removed = removed_by_cluster[cluster]
            removed_mask = build_removed_mask(
                [removed] * batch,
                num_base_images=num_base_images,
                device=device,
            )

            def deleted_velocity(x: Tensor, t: float) -> Tensor:
                result = closed_form_subset_deletion(
                    x=x,
                    t=float(t),
                    support=support,
                    removed_mask=removed_mask,
                )
                return result["deleted_velocity"].float()

            print(
                f"  cluster={cluster}, removed={removed.numel()}",
                flush=True,
            )
            deleted_snapshots = heun_snapshots(
                initial=noise,
                targets=targets,
                max_dt=args.max_ode_dt,
                velocity=deleted_velocity,
                start_t=args.start_t,
            )

            path_rms = torch.stack(
                [
                    per_sample_rms(deleted - full)
                    for deleted, full in zip(
                        deleted_snapshots, full_snapshots
                    )
                ],
                dim=0,
            )  # [T,B]

            path_times = np.asarray([1.0] + targets, dtype=float)
            path_values = np.concatenate(
                [
                    np.zeros((1, batch), dtype=float),
                    path_rms.numpy(),
                ],
                axis=0,
            )
            path_auc = -trapezoid(path_values, path_times, axis=0)

            deleted_final = deleted_snapshots[-1].to(device)
            deleted_v_final = deleted_velocity(
                deleted_final, targets[-1]
            )
            deleted_endpoint = (
                deleted_final
                - float(targets[-1]) * deleted_v_final
            ).detach().cpu()
            endpoint_rms = per_sample_rms(
                deleted_endpoint - full_endpoint
            ).numpy()
            max_path = path_rms.max(dim=0).values.numpy()

            for pos, row in enumerate(batch_rows):
                row.update({
                    "cf_self_endpoint_rms": float(endpoint_rms[pos]),
                    "cf_self_path_rms_auc": float(path_auc[pos]),
                    "cf_self_max_path_rms": float(max_path[pos]),
                    "endpoint_time_floor": float(targets[-1]),
                    "num_removed": int(removed.numel()),
                })
                for time_index, time_value in enumerate(targets):
                    row[f"cf_self_path_rms_t_{time_value:g}"] = float(
                        path_rms[time_index, pos]
                    )

        write_csv(args.output_dir / "self_consistent_cf_metrics.csv", rows)

    manifest = {
        "initial_noise": str(args.initial_noise),
        "latent_cache": str(args.latent_cache),
        "cluster_file": str(args.cluster_file),
        "sample_ids": [int(x) for x in sample_ids],
        "clusters": [int(x) for x in clusters],
        "times": targets,
        "start_t": float(args.start_t),
        "max_ode_dt": float(args.max_ode_dt),
        "support_backend": args.support_backend,
        "score": args.score,
        "mass_definition": (
            "Mean full-support posterior cluster probability along the analytical full-data trajectory"
            if score_mass else None
        ),
        "endpoint_definition": (
            "posterior mean x_t - t*v_CF at the final positive time"
        ),
        "generator_network_used": False,
    }
    (args.output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )
    print(
        f"Saved {len(rows)} rows to "
        f"{args.output_dir / 'self_consistent_cf_metrics.csv'}"
    )


if __name__ == "__main__":
    main()
