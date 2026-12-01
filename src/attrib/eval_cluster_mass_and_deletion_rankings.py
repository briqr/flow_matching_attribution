#!/usr/bin/env python3
"""Rank semantic clusters along learned RAE-DiT trajectories.

For every selected initial-noise row, this script evolves the learned model
trajectory x_t^theta and evaluates the empirical finite-data closed form at the
*SAME* state and time. It reports two cluster rankings:

1. Posterior-mass ranking
       Lambda_k(t) = sum_{i in C_k} lambda_i(x_t^theta, t)

2. Exact local closed-form deletion ranking
       delta v_k^CF(t) = v_CF^{-k}(x_t^theta,t) - v_CF(x_t^theta,t)
   ranked by its per-coordinate RMS norm.

Both scores are integrated over the requested trajectory times using the
trapezoidal rule. No hybrid or closed-form trajectory is evolved here: the
learned neural model supplies all x_t states.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterator

import matplotlib.pyplot as plt
import torch

from .cf_removal import (
    ResidentSupport,
    ShardedSupport,
    SupportProvider,
    integrate_network_heun,
    load_resident_support,
    update_log_weighted_sum,
)
from stage2.models import Stage2ModelProtocol
from utils.model_utils import instantiate_from_config
from utils.train_utils import parse_configs

Tensor = torch.Tensor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--latent-cache", type=Path, required=True)
    parser.add_argument("--semantic-clusters", type=Path, required=True)
    parser.add_argument("--initial-noise", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)

    parser.add_argument(
        "--sample-ids",
        default="all",
        help="Comma-separated rows from the saved noise tensor, or 'all'.",
    )
    parser.add_argument(
        "--times",
        default=(
            "0.9999,0.9995,0.999,0.998,0.997,0.995,0.9925,0.99,"
            "0.9875,0.985,0.98,0.975,0.95,0.9,0.8,0.7,0.6,0.5,"
            "0.4,0.3,0.2,0.1,0.05"
        ),
    )
    parser.add_argument("--max-ode-dt", type=float, default=0.005)
    parser.add_argument("--topk-clusters", type=int, default=10)
    parser.add_argument("--class-label", type=int, default=0)
    parser.add_argument("--highlight-cluster", type=int, default=6)

    parser.add_argument(
        "--support-backend",
        choices=["resident", "stream"],
        default="resident",
    )
    parser.add_argument(
        "--support-storage-dtype",
        choices=["float16", "bfloat16", "float32"],
        default="float16",
    )
    parser.add_argument("--support-chunk-size", type=int, default=2048)
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
    )
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open() as handle:
        return json.load(handle)


def unwrap_tensor(value: Any) -> Tensor:
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError("Empty tensor/list payload.")
        value = value[0]
    tensor = torch.as_tensor(value)
    if tensor.ndim > 1 and tensor.shape[0] == 1:
        tensor = tensor[0]
    return tensor


def load_cluster_labels(path: Path, expected: int) -> tuple[Tensor, Tensor, Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "labels" not in payload:
        raise KeyError(f"{path} does not contain a 'labels' tensor.")
    labels_original = unwrap_tensor(payload["labels"]).long().flatten()
    if labels_original.numel() != expected:
        raise ValueError(
            f"Cluster labels have {labels_original.numel()} rows; expected {expected}."
        )
    original_ids, labels_internal = torch.unique(
        labels_original, sorted=True, return_inverse=True
    )
    return labels_original, labels_internal, original_ids


def load_noise(path: Path, latent_shape: tuple[int, ...]) -> tuple[Tensor, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    metadata: dict[str, Any] = {}
    if isinstance(payload, dict):
        metadata = {key: value for key, value in payload.items() if key not in {"noise", "initial_noise", "x"}}
        for key in ("noise", "initial_noise", "x"):
            if key in payload:
                payload = payload[key]
                break
        else:
            raise KeyError(f"{path} is a dict but has no noise/initial_noise/x key.")
    noise = torch.as_tensor(payload).float()
    if noise.ndim != len(latent_shape) + 1:
        raise ValueError(f"Noise shape {tuple(noise.shape)} is incompatible with latent shape {latent_shape}.")
    if tuple(noise.shape[1:]) != latent_shape:
        raise ValueError(f"Noise latent shape {tuple(noise.shape[1:])}; expected {latent_shape}.")
    return noise, metadata


def parse_sample_ids(text: str, num_rows: int) -> list[int]:
    if text.strip().lower() == "all":
        return list(range(num_rows))
    values = [int(item) for item in text.split(",") if item.strip()]
    if not values:
        raise ValueError("No sample IDs supplied.")
    bad = [value for value in values if value < 0 or value >= num_rows]
    if bad:
        raise IndexError(f"Noise rows out of range 0..{num_rows - 1}: {bad}")
    return values


def parse_times(text: str) -> list[float]:
    values = [float(item) for item in text.split(",") if item.strip()]
    if not values or values != sorted(values, reverse=True):
        raise ValueError(f"Times must be non-empty and descending: {values}")
    if not all(0.0 < value < 1.0 for value in values):
        raise ValueError("All closed-form evaluation times must lie in (0,1).")
    return values


def tensor_sha256(tensor: Tensor) -> str:
    array = tensor.detach().contiguous().cpu().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


@torch.no_grad()
def all_cluster_scores_at_state(
    *,
    x: Tensor,
    t: float,
    support: SupportProvider,
    labels_internal: Tensor,
    num_clusters: int,
    compute_dtype: torch.dtype = torch.float32,
) -> dict[str, Tensor]:
    """Compute Lambda_k and ||v_CF^{-k}-v_CF||_RMS for every cluster.

    Accumulate the weight and weighted latent sum for each cluster separately.
    For a deletion, renormalize over the remaining clusters. This preserves
    their relative weights even if the removed cluster's mass rounds to one.
    """
    if not 0.0 < float(t) < 1.0:
        raise ValueError(f"Need t in (0,1), got {t}.")
    if num_clusters < 2:
        raise ValueError("Cluster deletion requires at least two clusters.")

    x_flat = x.to(dtype=compute_dtype).flatten(1)
    batch_size, latent_dim = x_flat.shape
    device = x.device
    labels_internal = labels_internal.to(device=device, dtype=torch.long)

    coefficient_dot = (1.0 - float(t)) / (float(t) ** 2)
    coefficient_norm = -0.5 * ((1.0 - float(t)) ** 2) / (float(t) ** 2)

    cluster_max = torch.full(
        (batch_size, num_clusters),
        -torch.inf,
        device=device,
        dtype=compute_dtype,
    )
    cluster_denominator = torch.zeros_like(cluster_max)
    # B x K x D. For B=20,K=24,D=768*16*16 this is about 0.38 GB fp32.
    cluster_numerator = torch.zeros(
        batch_size, num_clusters, latent_dim, device=device, dtype=compute_dtype
    )

    for z, z_norm2, base_index in support.iter_chunks(
        device=device, compute_dtype=compute_dtype
    ):
        z = z.flatten(1)
        logits = (
            coefficient_dot * (x_flat @ z.T)
            + coefficient_norm * z_norm2.unsqueeze(0)
        )
        chunk_labels = labels_internal[base_index]

        for cluster_tensor in torch.unique(chunk_labels):
            cluster = int(cluster_tensor.item())
            mask = chunk_labels == cluster
            maximum, denominator, numerator = update_log_weighted_sum(
                cluster_max[:, cluster],
                cluster_denominator[:, cluster],
                cluster_numerator[:, cluster],
                logits[:, mask],
                z[mask],
            )
            cluster_max[:, cluster] = maximum
            cluster_denominator[:, cluster] = denominator
            cluster_numerator[:, cluster] = numerator

    if bool((cluster_denominator <= 0).any()):
        bad = torch.nonzero(cluster_denominator <= 0, as_tuple=False).tolist()
        raise RuntimeError(f"Empty/numerically zero cluster partitions: {bad[:10]}")

    cluster_log_z = cluster_max + torch.log(cluster_denominator)
    cluster_mean = cluster_numerator / cluster_denominator.unsqueeze(2)

    full_log_z = torch.logsumexp(cluster_log_z, dim=1)
    cluster_mass = torch.exp(cluster_log_z - full_log_z.unsqueeze(1))
    posterior_mean = torch.einsum("bk,bkd->bd", cluster_mass, cluster_mean)

    deletion_rms = torch.empty(
        batch_size, num_clusters, device=device, dtype=compute_dtype
    )
    sqrt_dim = math.sqrt(latent_dim)

    cluster_ids = torch.arange(num_clusters, device=device)
    for removed_cluster in range(num_clusters):
        keep = cluster_ids != removed_cluster
        retained_log_z = torch.logsumexp(cluster_log_z[:, keep], dim=1)
        retained_cluster_weights = torch.exp(
            cluster_log_z[:, keep] - retained_log_z.unsqueeze(1)
        )
        deleted_mean = torch.einsum(
            "bk,bkd->bd",
            retained_cluster_weights,
            cluster_mean[:, keep],
        )
        delta_velocity = (posterior_mean - deleted_mean) / float(t)
        deletion_rms[:, removed_cluster] = (
            torch.linalg.vector_norm(delta_velocity, dim=1) / sqrt_dim
        )

    return {
        "cluster_mass": cluster_mass,
        "deletion_velocity_rms": deletion_rms,
        "posterior_mean": posterior_mean.view_as(x),
        "cluster_log_partition": cluster_log_z,
    }


def trapezoid_integrate(history: Tensor, times: Tensor) -> tuple[Tensor, float]:
    """Integrate a score history along its leading time dimension."""
    if history.shape[0] != times.numel():
        raise ValueError("History/time length mismatch.")
    cumulative = torch.zeros_like(history[0])
    total = 0.0
    for index in range(1, times.numel()):
        dt = float(times[index - 1] - times[index])
        if dt <= 0:
            raise ValueError("Times must be strictly descending.")
        cumulative += 0.5 * dt * (history[index - 1] + history[index])
        total += dt
    return cumulative, total


def rank_of_cluster(scores: Tensor, cluster_internal: int) -> int:
    return _rank_from_order(torch.argsort(scores, descending=True), cluster_internal)


def _rank_from_order(order: Tensor, cluster_internal: int) -> int:
    where = torch.nonzero(order == int(cluster_internal), as_tuple=False).flatten()
    return int(where[0].item()) + 1


def make_plots(
    *,
    output_dir: Path,
    sample_ids: list[int],
    times: Tensor,
    original_cluster_ids: Tensor,
    mass_history: Tensor,
    deletion_history: Tensor,
    cumulative_mass: Tensor,
    cumulative_deletion: Tensor,
    highlight_internal: int | None,
) -> list[str]:
    saved: list[str] = []
    num_samples = len(sample_ids)
    ncols = min(5, num_samples)
    nrows = math.ceil(num_samples / ncols)

    mass_winner = original_cluster_ids[mass_history.argmax(dim=2)]
    deletion_winner = original_cluster_ids[deletion_history.argmax(dim=2)]
    cumulative_mass_winner = original_cluster_ids[cumulative_mass.argmax(dim=1)]
    cumulative_deletion_winner = original_cluster_ids[cumulative_deletion.argmax(dim=1)]

    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.2 * nrows), squeeze=False)
    for pos, sample_id in enumerate(sample_ids):
        ax = axes.flat[pos]
        ax.step(times.numpy(), mass_winner[:, pos].numpy(), where="post", label="Instantaneous mass winner")
        ax.step(times.numpy(), deletion_winner[:, pos].numpy(), where="post", label="Instantaneous deletion winner")
        ax.axhline(int(cumulative_mass_winner[pos]), linestyle="--", label=f"Cumulative mass: {int(cumulative_mass_winner[pos])}")
        ax.axhline(int(cumulative_deletion_winner[pos]), linestyle=":", label=f"Cumulative deletion: {int(cumulative_deletion_winner[pos])}")
        ax.set_title(f"sample {sample_id}")
        ax.set_xlabel("t (noise 1 → data 0)")
        ax.set_ylabel("cluster ID")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=6)
    for ax in axes.flat[num_samples:]:
        ax.axis("off")
    fig.suptitle("Cluster winners along the learned-model trajectory")
    fig.tight_layout()
    path = output_dir / "mass_vs_deletion_cluster_winners.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    saved.append(str(path))

    if highlight_internal is not None:
        highlight_original = int(original_cluster_ids[highlight_internal])
        fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.2 * nrows), squeeze=False)
        for pos, sample_id in enumerate(sample_ids):
            ax = axes.flat[pos]
            ax.plot(times.numpy(), mass_history[:, pos, highlight_internal].numpy(), marker="o", label="Posterior mass")
            ax.plot(times.numpy(), deletion_history[:, pos, highlight_internal].numpy(), marker="o", label="Deletion velocity RMS")
            ax.set_title(f"sample {sample_id}")
            ax.set_xlabel("t (noise 1 → data 0)")
            ax.set_ylabel("score (different units)")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7)
        for ax in axes.flat[num_samples:]:
            ax.axis("off")
        fig.suptitle(f"Cluster {highlight_original}: mass and local deletion score over time")
        fig.tight_layout()
        path = output_dir / f"cluster_{highlight_original}_scores_over_time.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        saved.append(str(path))

    return saved


@torch.no_grad()
def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    print(f"Device: {device}")

    metadata = load_json(args.latent_cache / "metadata.json")
    latent_shape = tuple(metadata["latent_shape"])
    num_base_images = int(metadata["num_base_images"])

    labels_original, labels_internal_cpu, original_cluster_ids = load_cluster_labels(
        args.semantic_clusters, num_base_images
    )
    num_clusters = int(original_cluster_ids.numel())
    print(f"Clusters: {num_clusters}; training images: {num_base_images}")

    complete_noise, noise_metadata = load_noise(args.initial_noise, latent_shape)
    sample_ids = parse_sample_ids(args.sample_ids, int(complete_noise.shape[0]))
    selected_noise_cpu = complete_noise[sample_ids].clone()
    print(f"Loaded noise rows: {sample_ids}")
    print(f"Noise SHA256 (selected rows): {tensor_sha256(selected_noise_cpu)}")

    times_list = parse_times(args.times)
    if len(times_list) < 2 or len(set(times_list)) != len(times_list):
        raise ValueError("Provide at least two distinct, strictly descending times.")
    times = torch.tensor(times_list, dtype=torch.float32)

    (
        _rae_config,
        model_config,
        transport_config,
        _sampler_config,
        guidance_config,
        _misc,
        _training,
        _eval,
    ) = parse_configs(args.config)
    transport_params = transport_config.get("params", {})
    if str(transport_params.get("path_type", "Linear")).lower() != "linear":
        raise ValueError("This evaluator assumes a linear FM path.")
    if str(transport_params.get("prediction", "velocity")).lower() != "velocity":
        raise ValueError("This evaluator assumes velocity prediction.")
    if float(guidance_config.get("scale", 1.0)) != 1.0:
        raise ValueError("Use guidance scale 1.0.")

    model_config["ckpt"] = str(args.ckpt)
    model: Stage2ModelProtocol = instantiate_from_config(model_config).to(device)
    model.eval().requires_grad_(False)

    if args.support_backend == "resident":
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        print("Loading latent support onto the model device.")
        support: SupportProvider = load_resident_support(
            args.latent_cache,
            device=device,
            storage_dtype=dtype_map[args.support_storage_dtype],
            chunk_size=args.support_chunk_size,
        )
    else:
        shard_paths = sorted((args.latent_cache / "shards").glob("shard-*.pt"))
        if not shard_paths:
            raise FileNotFoundError(f"No latent shards under {args.latent_cache / 'shards'}")
        support = ShardedSupport(
            shard_paths=shard_paths,
            chunk_size=args.support_chunk_size,
        )

    labels_internal = labels_internal_cpu.to(device)
    x = selected_noise_cpu.to(device=device, dtype=torch.float32)
    y = torch.full(
        (len(sample_ids),), args.class_label, device=device, dtype=torch.long
    )

    mass_history: list[Tensor] = []
    deletion_history: list[Tensor] = []
    current_t = 1.0

    for target_t in times_list:
        print(f"Integrating learned model {current_t:.4f} -> {target_t:.4f}")
        x = integrate_network_heun(
            model=model,
            x=x,
            start_t=current_t,
            target_t=target_t,
            y=y,
            max_dt=args.max_ode_dt,
        )
        print(f"Evaluating all {num_clusters} cluster deletions at x_t^theta, t={target_t:.4f}")
        scores = all_cluster_scores_at_state(
            x=x,
            t=target_t,
            support=support,
            labels_internal=labels_internal,
            num_clusters=num_clusters,
        )
        mass_history.append(scores["cluster_mass"].detach().cpu())
        deletion_history.append(scores["deletion_velocity_rms"].detach().cpu())
        current_t = target_t

    mass_tensor = torch.stack(mass_history, dim=0)  # T,B,K
    deletion_tensor = torch.stack(deletion_history, dim=0)
    cumulative, integrated_range = trapezoid_integrate(
        torch.stack((mass_tensor, deletion_tensor), dim=1), times
    )
    cumulative_mass, cumulative_deletion = cumulative.unbind(0)
    mean_mass = cumulative_mass / integrated_range
    mean_deletion = cumulative_deletion / integrated_range

    topk = min(args.topk_clusters, num_clusters)
    summary: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []

    highlight_where = torch.nonzero(
        original_cluster_ids == int(args.highlight_cluster), as_tuple=False
    ).flatten()
    highlight_internal = int(highlight_where[0]) if highlight_where.numel() else None

    for pos, sample_id in enumerate(sample_ids):
        mass_values, mass_order = torch.sort(mean_mass[pos], descending=True)
        deletion_values, deletion_order = torch.sort(mean_deletion[pos], descending=True)
        mass_top_original = original_cluster_ids[mass_order]
        deletion_top_original = original_cluster_ids[deletion_order]

        row: dict[str, Any] = {
            "sample_id": sample_id,
            "mass_top1": int(mass_top_original[0]),
            "mass_top1_mean": float(mass_values[0]),
            "deletion_top1": int(deletion_top_original[0]),
            "deletion_top1_mean_rms": float(deletion_values[0]),
            "top1_agree": int(mass_top_original[0]) == int(deletion_top_original[0]),
        }
        if highlight_internal is not None:
            row.update(
                {
                    "highlight_cluster": int(args.highlight_cluster),
                    "highlight_mass_rank": _rank_from_order(mass_order, highlight_internal),
                    "highlight_mass_mean": float(mean_mass[pos, highlight_internal]),
                    "highlight_deletion_rank": _rank_from_order(deletion_order, highlight_internal),
                    "highlight_deletion_mean_rms": float(mean_deletion[pos, highlight_internal]),
                }
            )

        record = dict(row)
        record["mass_topk"] = [
            {"cluster": int(original_cluster_ids[index]), "mean_mass": float(mean_mass[pos, index])}
            for index in mass_order[:topk]
        ]
        record["deletion_topk"] = [
            {"cluster": int(original_cluster_ids[index]), "mean_delta_velocity_rms": float(mean_deletion[pos, index])}
            for index in deletion_order[:topk]
        ]
        summary.append(record)
        csv_rows.append(row)

    with (args.output_dir / "cluster_rankings_summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)

    with (args.output_dir / "cluster_rankings.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    time_rows: list[dict[str, Any]] = []
    mass_winners = original_cluster_ids[mass_tensor.argmax(dim=2)]
    deletion_winners = original_cluster_ids[deletion_tensor.argmax(dim=2)]
    for time_index, time_value in enumerate(times_list):
        for pos, sample_id in enumerate(sample_ids):
            item = {
                "sample_id": sample_id,
                "t": time_value,
                "mass_winner": int(mass_winners[time_index, pos]),
                "deletion_winner": int(deletion_winners[time_index, pos]),
                "mass_winner_value": float(mass_tensor[time_index, pos].max()),
                "deletion_winner_rms": float(deletion_tensor[time_index, pos].max()),
            }
            if highlight_internal is not None:
                item["highlight_mass"] = float(mass_tensor[time_index, pos, highlight_internal])
                item["highlight_deletion_rms"] = float(deletion_tensor[time_index, pos, highlight_internal])
            time_rows.append(item)

    with (args.output_dir / "cluster_rankings_by_time.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(time_rows[0].keys()))
        writer.writeheader()
        writer.writerows(time_rows)

    torch.save(
        {
            "sample_ids": torch.tensor(sample_ids),
            "times": times,
            "original_cluster_ids": original_cluster_ids,
            "cluster_mass_history": mass_tensor,
            "deletion_velocity_rms_history": deletion_tensor,
            "mean_cluster_mass": mean_mass,
            "mean_deletion_velocity_rms": mean_deletion,
            "integrated_time_range": integrated_range,
            "initial_noise_path": str(args.initial_noise),
            "initial_noise_sha256_selected": tensor_sha256(selected_noise_cpu),
        },
        args.output_dir / "cluster_rankings.pt",
    )

    saved_plots = make_plots(
        output_dir=args.output_dir,
        sample_ids=sample_ids,
        times=times,
        original_cluster_ids=original_cluster_ids,
        mass_history=mass_tensor,
        deletion_history=deletion_tensor,
        cumulative_mass=mean_mass,
        cumulative_deletion=mean_deletion,
        highlight_internal=highlight_internal,
    )

    manifest = {
        "checkpoint": str(args.ckpt),
        "initial_noise": str(args.initial_noise),
        "noise_metadata": noise_metadata,
        "selected_sample_ids": sample_ids,
        "selected_noise_sha256": tensor_sha256(selected_noise_cpu),
        "times": times_list,
        "max_ode_dt": args.max_ode_dt,
        "semantic_clusters": str(args.semantic_clusters),
        "support_backend": args.support_backend,
        "integrated_time_range": integrated_range,
        "plots": saved_plots,
    }
    with (args.output_dir / "run_manifest.json").open("w") as handle:
        json.dump(manifest, handle, indent=2, default=str)

    print("\nCumulative rankings:")
    for row in csv_rows:
        print(row)
    print(f"\nSaved outputs to: {args.output_dir}")


if __name__ == "__main__":
    main()
