#!/usr/bin/env python3
"""Closed-form arbitrary-subset deletion for linear flow matching.

This complements ``cf_removal.py`` (cluster deletion).  It deletes an arbitrary
set of base-image indices per batch row, so the same hybrid estimator can be
validated against retrainings that removed one image, a CLIP k-NN set, a full
cluster, or a matched control set.

Repository time convention:
    x_t = (1 - t) z_i + t epsilon, generation t: 1 -> 0
    v_CF(x_t,t) = (x_t - E[z | x_t]) / t

Hybrid field:
    v_hybrid = v_theta + alpha * (v_CF^{-S} - v_CF)
"""
from __future__ import annotations

import math
from typing import Sequence

import torch

from .cf_removal import SupportProvider, integrate_heun, update_log_weighted_sum

Tensor = torch.Tensor


def build_removed_mask(
    removed_index_sets: Sequence[Tensor | Sequence[int]],
    *,
    num_base_images: int,
    device: torch.device,
) -> Tensor:
    """Return bool mask [B, N], true for deleted base images."""
    mask = torch.zeros(
        len(removed_index_sets), num_base_images, device=device, dtype=torch.bool
    )
    for row, indices in enumerate(removed_index_sets):
        idx = torch.as_tensor(indices, device=device, dtype=torch.long).flatten()
        if idx.numel() == 0:
            raise ValueError(f"Removal set {row} is empty.")
        if int(idx.min()) < 0 or int(idx.max()) >= num_base_images:
            raise IndexError(
                f"Removal set {row} contains index outside [0,{num_base_images})."
            )
        mask[row, torch.unique(idx)] = True
    return mask


@torch.no_grad()
def closed_form_subset_deletion(
    x: Tensor,
    t: float,
    support: SupportProvider,
    removed_mask: Tensor,
    *,
    compute_dtype: torch.dtype = torch.float32,
) -> dict[str, Tensor]:
    """Compute full and arbitrary-subset-deleted empirical FM fields.

    Args:
        x: state [B, ...]
        t: scalar framework time in (0,1]
        support: cached RAE latent support
        removed_mask: bool [B, N_base], one deletion set per row
    """
    if not 0.0 < float(t) <= 1.0:
        raise ValueError(f"Closed form requires 0 < t <= 1, got {t}.")

    x_flat = x.to(dtype=compute_dtype).flatten(1)
    batch_size, latent_dim = x_flat.shape
    removed_mask = torch.as_tensor(removed_mask, device=x.device, dtype=torch.bool)
    if removed_mask.ndim != 2 or removed_mask.shape[0] != batch_size:
        raise ValueError(
            f"removed_mask must be [B,N], got {tuple(removed_mask.shape)} for B={batch_size}."
        )

    full_max = torch.full((batch_size,), -torch.inf, device=x.device, dtype=compute_dtype)
    full_den = torch.zeros(batch_size, device=x.device, dtype=compute_dtype)
    full_num = torch.zeros(batch_size, latent_dim, device=x.device, dtype=compute_dtype)
    keep_max = torch.full_like(full_max, -torch.inf)
    keep_den = torch.zeros_like(full_den)
    keep_num = torch.zeros_like(full_num)

    coefficient_dot = (1.0 - float(t)) / (float(t) * float(t))
    coefficient_norm = -0.5 * ((1.0 - float(t)) ** 2) / (float(t) * float(t))

    for z, z_norm2, base_index in support.iter_chunks(
        device=x.device, compute_dtype=compute_dtype
    ):
        z_flat = z.flatten(1)
        logits = (
            coefficient_dot * (x_flat @ z_flat.T)
            + coefficient_norm * z_norm2.unsqueeze(0)
        )
        full_max, full_den, full_num = update_log_weighted_sum(
            full_max, full_den, full_num, logits, z_flat
        )
        keep = ~removed_mask[:, base_index]
        keep_max, keep_den, keep_num = update_log_weighted_sum(
            keep_max, keep_den, keep_num, logits, z_flat, valid=keep
        )

    if bool((full_den <= 0).any()):
        raise RuntimeError("Full closed-form partition function is zero.")
    if bool((keep_den <= 0).any()):
        bad = torch.nonzero(keep_den <= 0, as_tuple=False).flatten().tolist()
        raise RuntimeError(f"Deletion retained no support for rows {bad}.")

    full_mean = full_num / full_den.unsqueeze(1)
    kept_mean = keep_num / keep_den.unsqueeze(1)
    full_velocity = (x_flat - full_mean) / float(t)
    deleted_velocity = (x_flat - kept_mean) / float(t)
    delta_velocity = deleted_velocity - full_velocity
    removed_mass = 1.0 - keep_den * torch.exp(keep_max - full_max) / full_den

    shape = x.shape
    return {
        "full_mean": full_mean.reshape(shape),
        "kept_mean": kept_mean.reshape(shape),
        "full_velocity": full_velocity.reshape(shape),
        "deleted_velocity": deleted_velocity.reshape(shape),
        "delta_velocity": delta_velocity.reshape(shape),
        "removed_mass": removed_mass.clamp(0, 1),
    }


def _broadcast_alpha(alpha: float | Tensor, x: Tensor) -> Tensor:
    alpha_t = torch.as_tensor(alpha, device=x.device, dtype=x.dtype)
    if alpha_t.ndim == 0:
        return alpha_t
    if alpha_t.numel() != x.shape[0]:
        raise ValueError(f"Need one alpha per row, got {alpha_t.numel()} for B={x.shape[0]}.")
    return alpha_t.reshape(x.shape[0], *([1] * (x.ndim - 1)))


def _clip_delta_ratio(delta: Tensor, base: Tensor, max_ratio: float | None) -> Tensor:
    if max_ratio is None or max_ratio <= 0:
        return delta
    d = delta.float().flatten(1)
    b = base.float().flatten(1)
    d_rms = torch.linalg.vector_norm(d, dim=1) / math.sqrt(d.shape[1])
    b_rms = torch.linalg.vector_norm(b, dim=1) / math.sqrt(b.shape[1])
    scale = (float(max_ratio) * b_rms / d_rms.clamp_min(1e-12)).clamp(max=1.0)
    return delta * scale.reshape(delta.shape[0], *([1] * (delta.ndim - 1)))


@torch.no_grad()
def integrate_subset_hybrid_heun(
    *,
    model,
    x: Tensor,
    start_t: float,
    target_t: float,
    y: Tensor,
    support: SupportProvider,
    removed_mask: Tensor,
    alpha: float | Tensor = 1.0,
    max_dt: float = 0.02,
    cf_min_t: float = 0.02,
    max_correction_ratio: float | None = None,
) -> Tensor:
    """Integrate v_theta + alpha*(v_CF^{-S}-v_CF) with Heun."""
    if target_t > start_t:
        raise ValueError(f"Expected descending integration, got {start_t}->{target_t}.")
    if start_t == target_t:
        return x
    alpha_view = _broadcast_alpha(alpha, x)

    def velocity(state: Tensor, time_value: float) -> Tensor:
        t_batch = torch.full(
            (state.shape[0],), time_value, device=state.device, dtype=state.dtype
        )
        v_theta = model(state, t_batch, y=y)
        if time_value < cf_min_t or time_value <= 0:
            return v_theta
        cf = closed_form_subset_deletion(
            state, time_value, support, removed_mask
        )
        delta = cf["delta_velocity"].to(dtype=v_theta.dtype)
        delta = _clip_delta_ratio(delta, v_theta, max_correction_ratio)
        return v_theta + alpha_view * delta

    return integrate_heun(x, start_t, target_t, max_dt, velocity)
