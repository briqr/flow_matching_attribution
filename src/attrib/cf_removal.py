#!/usr/bin/env python3
"""Closed-form subset deletion utilities for linear flow matching.

Repository convention used by the supplied RAE evaluation code::

    x_t = (1 - t) z_i + t epsilon
    u_i = epsilon - z_i = (x_t - z_i) / t

For an empirical support set, the optimal velocity is

    v_CF(x_t, t) = (x_t - E[z | x_t]) / t.

Deleting a cluster removes its support points and renormalizes the posterior.
This module computes both the full and deleted empirical fields in one stable,
streaming pass and provides a Heun integrator for the hybrid field

    v_hybrid = v_theta + alpha * (v_CF^{-k} - v_CF).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Protocol

import torch
import torch.nn.functional as F

Tensor = torch.Tensor


class SupportProvider(Protocol):
    """Yield support chunks as ``(z, norm2, base_index)`` on a target device."""

    num_support: int

    def iter_chunks(
        self,
        *,
        device: torch.device,
        compute_dtype: torch.dtype,
    ) -> Iterator[tuple[Tensor, Tensor, Tensor]]:
        ...


@dataclass
class ResidentSupport:
    """Support stored once on a device and exposed in bounded chunks.

    ``z`` may be stored in fp16/bf16 to reduce memory. Each yielded chunk is
    converted to ``compute_dtype`` only for the current matrix multiplication.
    """

    z: Tensor
    norm2: Tensor
    base_index: Tensor
    chunk_size: int = 2048

    @property
    def num_support(self) -> int:
        return int(self.z.shape[0])

    def iter_chunks(
        self,
        *,
        device: torch.device,
        compute_dtype: torch.dtype,
    ) -> Iterator[tuple[Tensor, Tensor, Tensor]]:
        for start in range(0, self.num_support, self.chunk_size):
            end = min(start + self.chunk_size, self.num_support)
            yield (
                self.z[start:end].to(
                    device=device,
                    dtype=compute_dtype,
                    non_blocking=True,
                ),
                self.norm2[start:end].to(
                    device=device,
                    dtype=compute_dtype,
                    non_blocking=True,
                ),
                self.base_index[start:end].to(
                    device=device,
                    dtype=torch.long,
                    non_blocking=True,
                ),
            )


@dataclass
class ShardedSupport:
    """Low-memory support provider that reloads latent-cache shards per call."""

    shard_paths: list[Path]
    chunk_size: int = 2048

    @property
    def num_support(self) -> int:
        # Unknown without scanning all shards. Kept for protocol compatibility.
        return -1

    def iter_chunks(
        self,
        *,
        device: torch.device,
        compute_dtype: torch.dtype,
    ) -> Iterator[tuple[Tensor, Tensor, Tensor]]:
        for path in self.shard_paths:
            z_all, norm2_all, base_all = _load_support_shard(path)

            for start in range(0, int(z_all.shape[0]), self.chunk_size):
                end = min(start + self.chunk_size, int(z_all.shape[0]))
                yield (
                    z_all[start:end].to(
                        device=device,
                        dtype=compute_dtype,
                        non_blocking=True,
                    ),
                    norm2_all[start:end].to(
                        device=device,
                        dtype=compute_dtype,
                        non_blocking=True,
                    ),
                    base_all[start:end].to(
                        device=device,
                        dtype=torch.long,
                        non_blocking=True,
                    ),
                )

            del z_all, norm2_all, base_all


def _load_support_shard(path: Path) -> tuple[Tensor, Tensor, Tensor]:
    shard = torch.load(path, map_location="cpu", weights_only=True)
    z = shard["z"].flatten(1)
    norm2 = shard.get("norm2")
    if norm2 is None:
        norm2 = z.float().square().sum(dim=1)
    return z, norm2, shard["base_index"].long()


def load_resident_support(
    cache_dir: Path,
    *,
    device: torch.device,
    storage_dtype: torch.dtype = torch.float16,
    chunk_size: int = 2048,
) -> ResidentSupport:
    """Load all latent shards once, preserving cached support-point order."""

    shard_paths = sorted((cache_dir / "shards").glob("shard-*.pt"))
    if not shard_paths:
        raise FileNotFoundError(f"No shards found under {cache_dir / 'shards'}")

    z_parts: list[Tensor] = []
    norm_parts: list[Tensor] = []
    base_parts: list[Tensor] = []

    for path in shard_paths:
        z, norm2, base_index = _load_support_shard(path)
        z_parts.append(z.to(dtype=storage_dtype))
        norm_parts.append(norm2.float())
        base_parts.append(base_index)

    return ResidentSupport(
        z=torch.cat(z_parts, dim=0).to(device=device),
        norm2=torch.cat(norm_parts, dim=0).to(device=device),
        base_index=torch.cat(base_parts, dim=0).to(device=device),
        chunk_size=int(chunk_size),
    )


def _rescaled_weights(
    running_max: Tensor, logits: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    local_max = logits.max(dim=1).values
    new_max = torch.maximum(running_max, local_max)

    finite_old = torch.isfinite(running_max)
    finite_new = torch.isfinite(new_max)
    previous_scale = torch.where(
        finite_old & finite_new,
        torch.exp(running_max - new_max),
        torch.zeros_like(new_max),
    )

    # Each row can have an entirely masked chunk and no previous support.
    safe_max = torch.where(finite_new, new_max, 0.0)
    shifted = logits - safe_max.unsqueeze(1)
    exponentials = torch.where(
        torch.isfinite(logits) & finite_new.unsqueeze(1),
        torch.exp(shifted),
        torch.zeros_like(logits),
    )

    return new_max, previous_scale, exponentials


def update_log_weighted_sum(
    running_max: Tensor,
    denominator: Tensor,
    numerator: Tensor,
    logits: Tensor,
    z: Tensor,
    valid: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Stable streaming log-sum-exp plus weighted-vector accumulation."""
    if valid is not None:
        if valid.shape != logits.shape:
            raise ValueError(
                f"valid mask {tuple(valid.shape)} does not match logits "
                f"{tuple(logits.shape)}"
            )
        logits = logits.masked_fill(~valid, -torch.inf)

    new_max, previous_scale, exponentials = _rescaled_weights(running_max, logits)
    denominator = denominator * previous_scale + exponentials.sum(dim=1)
    numerator = (
        numerator * previous_scale.unsqueeze(1)
        + exponentials @ z
    )
    return new_max, denominator, numerator


@torch.no_grad()
def closed_form_full(
    x: Tensor,
    t: float,
    support: SupportProvider,
    *,
    cluster_indices: Tensor | None = None,
    num_clusters: int = 0,
) -> tuple[Tensor, Tensor | None]:
    """Return full-data velocity and, when requested, posterior cluster mass.

    Cluster indices are dense integers in [0, num_clusters), one per base
    image. Each support row contributes to the cluster of its base image.
    """
    if not 0.0 < t <= 1.0:
        raise ValueError(f"Closed form requires 0 < t <= 1, got {t}.")

    x_flat = x.float().flatten(1)
    batch_size = x_flat.shape[0]
    running_max = x_flat.new_full((batch_size,), -torch.inf)
    denominator = x_flat.new_zeros(batch_size)
    numerator = torch.zeros_like(x_flat)
    grouped = None
    if cluster_indices is not None:
        cluster_indices = cluster_indices.to(device=x.device, dtype=torch.long)
        grouped = x_flat.new_zeros((batch_size, num_clusters))

    coefficient_dot = (1.0 - t) / (t * t)
    coefficient_norm = -0.5 * ((1.0 - t) ** 2) / (t * t)
    for z, norm2, base_index in support.iter_chunks(
        device=x.device, compute_dtype=x_flat.dtype
    ):
        z = z.flatten(1)
        logits = coefficient_dot * (x_flat @ z.T) + coefficient_norm * norm2.unsqueeze(0)
        running_max, previous_scale, weights = _rescaled_weights(running_max, logits)
        denominator = denominator * previous_scale + weights.sum(dim=1)
        numerator = numerator * previous_scale.unsqueeze(1) + weights @ z
        if grouped is not None:
            groups = cluster_indices[base_index].expand_as(weights)
            grouped.mul_(previous_scale.unsqueeze(1)).scatter_add_(1, groups, weights)

    if bool((denominator <= 0).any()):
        raise RuntimeError("The full closed-form partition function is zero.")

    posterior_mean = numerator / denominator.unsqueeze(1)
    velocity = ((x_flat - posterior_mean) / t).reshape_as(x)
    if grouped is not None:
        grouped = grouped / denominator.unsqueeze(1)
    return velocity, grouped


@torch.no_grad()
def closed_form_cluster_deletion(
    x: Tensor,
    t: float,
    *,
    support: SupportProvider,
    cluster_labels: Tensor,
    removed_clusters: Tensor,
    compute_dtype: torch.dtype = torch.float32,
) -> dict[str, Tensor]:
    """Evaluate full and leave-cluster-out empirical FM fields.

    Args:
        x: State tensor ``[B, ...]``.
        t: Framework time in ``(0, 1]``; generation runs from 1 down to 0.
        support: Resident or sharded latent support.
        cluster_labels: Cluster label for each *base image*, indexed by the
            cached shards' ``base_index``.
        removed_clusters: One cluster id per batch row, shape ``[B]``.

    Returns:
        Full/deleted posterior means and velocities, the deletion perturbation,
        and the posterior mass removed by each intervention.
    """

    if not 0.0 < float(t) <= 1.0:
        raise ValueError(f"Closed form requires 0 < t <= 1, got {t}.")

    batch_size = int(x.shape[0])
    removed_clusters = torch.as_tensor(
        removed_clusters,
        device=x.device,
        dtype=torch.long,
    ).flatten()
    if removed_clusters.numel() != batch_size:
        raise ValueError(
            f"Need one removed cluster per state: {removed_clusters.numel()} "
            f"versus batch size {batch_size}."
        )

    labels = torch.as_tensor(cluster_labels, device=x.device, dtype=torch.long)
    x_flat = x.to(dtype=compute_dtype).flatten(1)
    latent_dim = int(x_flat.shape[1])

    full_max = torch.full(
        (batch_size,), -torch.inf, device=x.device, dtype=compute_dtype
    )
    full_den = torch.zeros(batch_size, device=x.device, dtype=compute_dtype)
    full_num = torch.zeros(
        batch_size, latent_dim, device=x.device, dtype=compute_dtype
    )

    keep_max = torch.full_like(full_max, -torch.inf)
    keep_den = torch.zeros_like(full_den)
    keep_num = torch.zeros_like(full_num)

    coefficient_dot = (1.0 - float(t)) / (float(t) * float(t))
    coefficient_norm = (
        -0.5 * ((1.0 - float(t)) ** 2) / (float(t) * float(t))
    )

    for z, z_norm2, base_index in support.iter_chunks(
        device=x.device,
        compute_dtype=compute_dtype,
    ):
        z = z.flatten(1)
        logits = (
            coefficient_dot * (x_flat @ z.T)
            + coefficient_norm * z_norm2.unsqueeze(0)
        )

        full_max, full_den, full_num = update_log_weighted_sum(
            full_max, full_den, full_num, logits, z
        )

        support_cluster = labels[base_index]
        keep = support_cluster.unsqueeze(0) != removed_clusters.unsqueeze(1)
        keep_max, keep_den, keep_num = update_log_weighted_sum(
            keep_max, keep_den, keep_num, logits, z, valid=keep
        )

    if bool((full_den <= 0).any()):
        raise RuntimeError("The full closed-form partition function is zero.")
    if bool((keep_den <= 0).any()):
        bad = torch.nonzero(keep_den <= 0, as_tuple=False).flatten().tolist()
        raise RuntimeError(
            "A removal left no retained support for batch rows " f"{bad}."
        )

    full_mean = full_num / full_den.unsqueeze(1)
    kept_mean = keep_num / keep_den.unsqueeze(1)

    full_velocity = (x_flat - full_mean) / float(t)
    deleted_velocity = (x_flat - kept_mean) / float(t)
    delta_velocity = deleted_velocity - full_velocity

    log_full_z = full_max + torch.log(full_den)
    log_keep_z = keep_max + torch.log(keep_den)
    log_retained_mass = (log_keep_z - log_full_z).clamp_max(0.0)
    retained_mass = torch.exp(log_retained_mass).clamp(0.0, 1.0)
    # expm1 is accurate when the removed mass is tiny.
    removed_mass = (-torch.expm1(log_retained_mass)).clamp(0.0, 1.0)

    shape = x.shape
    delta_rms = torch.linalg.vector_norm(delta_velocity, dim=1) / math.sqrt(
        latent_dim
    )

    return {
        "full_posterior_mean": full_mean.view(shape),
        "deleted_posterior_mean": kept_mean.view(shape),
        "full_velocity": full_velocity.view(shape),
        "deleted_velocity": deleted_velocity.view(shape),
        "delta_velocity": delta_velocity.view(shape),
        "removed_mass": removed_mass,
        "retained_mass": retained_mass,
        "delta_velocity_rms": delta_rms,
    }


def _clip_correction_ratio(
    delta: Tensor,
    network_velocity: Tensor,
    maximum_ratio: float | None,
) -> tuple[Tensor, Tensor]:
    """Optionally cap RMS(delta) / RMS(v_theta), per batch row."""

    batch_size = int(delta.shape[0])
    if maximum_ratio is None or maximum_ratio <= 0:
        return delta, torch.ones(batch_size, device=delta.device, dtype=delta.dtype)

    delta_flat = delta.flatten(1)
    network_flat = network_velocity.flatten(1)
    delta_norm = torch.linalg.vector_norm(delta_flat, dim=1)
    network_norm = torch.linalg.vector_norm(network_flat, dim=1).clamp_min(1e-12)
    allowed = float(maximum_ratio) * network_norm
    scale = torch.minimum(
        torch.ones_like(delta_norm),
        allowed / delta_norm.clamp_min(1e-12),
    )
    return delta * scale.view(-1, *([1] * (delta.ndim - 1))), scale


@torch.no_grad()
def hybrid_velocity(
    *,
    model,
    x: Tensor,
    t: float,
    y: Tensor,
    support: SupportProvider,
    cluster_labels: Tensor,
    removed_clusters: Tensor,
    alpha: Tensor,
    max_correction_ratio: float | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Evaluate ``v_theta + alpha * (v_CF^{-k} - v_CF)``."""

    t_tensor = torch.full(
        (x.shape[0],), float(t), device=x.device, dtype=x.dtype
    )
    network_velocity = model(x, t_tensor, y=y)
    deletion = closed_form_cluster_deletion(
        x,
        float(t),
        support=support,
        cluster_labels=cluster_labels,
        removed_clusters=removed_clusters,
    )

    delta, clip_scale = _clip_correction_ratio(
        deletion["delta_velocity"],
        network_velocity,
        max_correction_ratio,
    )
    alpha = torch.as_tensor(alpha, device=x.device, dtype=x.dtype).flatten()
    if alpha.numel() != x.shape[0]:
        raise ValueError("Need one alpha per hybrid trajectory.")

    velocity = network_velocity + alpha.view(
        -1, *([1] * (x.ndim - 1))
    ) * delta.to(dtype=x.dtype)

    deletion = dict(deletion)
    deletion["network_velocity"] = network_velocity
    deletion["applied_delta_velocity"] = delta
    deletion["correction_clip_scale"] = clip_scale
    return velocity, deletion


def integrate_heun(
    x: Tensor,
    start_t: float,
    target_t: float,
    max_dt: float,
    velocity: Callable[[Tensor, float], Tensor],
) -> Tensor:
    """Integrate a velocity function from high to low time with Heun."""
    if target_t > start_t:
        raise ValueError(f"Expected descending integration: {start_t} -> {target_t}")
    if target_t == start_t:
        return x
    if not math.isfinite(max_dt) or max_dt <= 0:
        raise ValueError(f"max_dt must be finite and positive, got {max_dt}.")

    num_steps = max(1, math.ceil((start_t - target_t) / max_dt))
    dt = (target_t - start_t) / num_steps
    current_t = float(start_t)
    for _ in range(num_steps):
        next_t = current_t + dt
        first_velocity = velocity(x, current_t)
        predicted = x + dt * first_velocity
        second_velocity = velocity(predicted, next_t)
        x = x + 0.5 * dt * (first_velocity + second_velocity)
        current_t = next_t
    return x


@torch.no_grad()
def integrate_network_heun(
    *,
    model,
    x: Tensor,
    start_t: float,
    target_t: float,
    y: Tensor,
    max_dt: float,
) -> Tensor:
    """Heun integration of the learned velocity from high to low time."""
    def velocity(state: Tensor, time: float) -> Tensor:
        batch_time = torch.full((state.shape[0],), time, device=state.device, dtype=state.dtype)
        return model(state, batch_time, y=y)

    return integrate_heun(x, start_t, target_t, max_dt, velocity)


@torch.no_grad()
def integrate_hybrid_heun(
    *,
    model,
    x: Tensor,
    start_t: float,
    target_t: float,
    y: Tensor,
    support: SupportProvider,
    cluster_labels: Tensor,
    removed_clusters: Tensor,
    alpha: Tensor,
    max_dt: float,
    cf_min_t: float,
    max_correction_ratio: float | None = None,
) -> Tensor:
    """Integrate the hybrid field, then continue with the learned field below
    ``cf_min_t`` where the finite empirical field becomes singular.
    """

    if target_t > start_t:
        raise ValueError(f"Expected descending integration: {start_t} -> {target_t}")

    current = x
    high_target = max(float(target_t), float(cf_min_t))

    if float(start_t) > float(cf_min_t):
        def velocity(state: Tensor, time: float) -> Tensor:
            value, _ = hybrid_velocity(
                model=model,
                x=state,
                t=time,
                y=y,
                support=support,
                cluster_labels=cluster_labels,
                removed_clusters=removed_clusters,
                alpha=alpha,
                max_correction_ratio=max_correction_ratio,
            )
            return value

        current = integrate_heun(current, start_t, high_target, max_dt, velocity)

    if float(target_t) < float(cf_min_t):
        network_start = min(float(start_t), float(cf_min_t))
        current = integrate_network_heun(
            model=model,
            x=current,
            start_t=network_start,
            target_t=float(target_t),
            y=y,
            max_dt=max_dt,
        )

    return current


@torch.no_grad()
def diagnostic_metrics(
    *,
    network_velocity: Tensor,
    deletion: dict[str, Tensor],
) -> dict[str, Tensor]:
    """Per-row local diagnostics for a closed-form deletion correction."""

    v_network = network_velocity.float().flatten(1)
    v_full = deletion["full_velocity"].float().flatten(1)
    delta = deletion["delta_velocity"].float().flatten(1)
    latent_dim = int(v_network.shape[1])

    network_rms = torch.linalg.vector_norm(v_network, dim=1) / math.sqrt(latent_dim)
    full_cf_rms = torch.linalg.vector_norm(v_full, dim=1) / math.sqrt(latent_dim)
    delta_rms = torch.linalg.vector_norm(delta, dim=1) / math.sqrt(latent_dim)

    return {
        "network_velocity_rms": network_rms,
        "full_cf_velocity_rms": full_cf_rms,
        "delta_velocity_rms": delta_rms,
        "delta_to_network_ratio": delta_rms / network_rms.clamp_min(1e-12),
        "network_full_cf_cosine": F.cosine_similarity(v_network, v_full, dim=1),
        "delta_network_cosine": F.cosine_similarity(delta, v_network, dim=1),
        "removed_mass": deletion["removed_mass"],
        "retained_mass": deletion["retained_mass"],
    }
