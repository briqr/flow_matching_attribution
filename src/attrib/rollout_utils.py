"""Shared loading, sampling, and output helpers for the LOCO evaluators."""

from __future__ import annotations

import copy
import csv
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from .cf_removal import integrate_network_heun
if TYPE_CHECKING:
    from stage2.models import Stage2ModelProtocol

Tensor = torch.Tensor


def torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def parse_ints(text: str) -> list[int]:
    values = [int(x.strip()) for x in text.split(",") if x.strip()]
    if not values:
        raise ValueError("No integer values supplied.")
    return values


def find_checkpoint(model_dir: Path, epoch: int) -> Path:
    expected = model_dir / "checkpoints" / f"ep-{epoch:07d}.pt"
    if expected.exists():
        return expected
    candidates = sorted(model_dir.rglob(f"ep-{epoch:07d}.pt"))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Could not uniquely locate epoch {epoch} under {model_dir}: {candidates}"
        )
    return candidates[0]


def instantiate_model(
    model_config: Any, checkpoint: Path, device: torch.device
) -> Stage2ModelProtocol:
    from utils.model_utils import instantiate_from_config

    cfg = copy.deepcopy(model_config)
    cfg["ckpt"] = str(checkpoint)
    model: Stage2ModelProtocol = instantiate_from_config(cfg).to(device)
    return model.eval().requires_grad_(False)


def per_sample_rms(x: Tensor) -> Tensor:
    flat = x.float().flatten(1)
    return torch.linalg.vector_norm(flat, dim=1) / math.sqrt(flat.shape[1])


def load_noise(path: Path, sample_ids: list[int], latent_shape: tuple[int, ...]) -> Tensor:
    payload = torch_load(path)
    if isinstance(payload, dict):
        for key in ("noise", "initial_noise", "x"):
            if key in payload:
                payload = payload[key]
                break
        else:
            raise KeyError(f"{path} is a dictionary with no noise/initial_noise/x.")
    noise = torch.as_tensor(payload).float()
    if tuple(noise.shape[1:]) != latent_shape:
        raise ValueError(
            f"Noise latent shape {tuple(noise.shape[1:])}; expected {latent_shape}."
        )
    bad = [i for i in sample_ids if i < 0 or i >= noise.shape[0]]
    if bad:
        raise IndexError(f"Noise rows out of range: {bad}")
    return noise[sample_ids]


@torch.no_grad()
def integrate_snapshots(
    model: Stage2ModelProtocol,
    noise: Tensor,
    y: Tensor,
    times: list[float],
    max_dt: float,
) -> Tensor:
    x = noise.clone()
    current = 1.0
    snapshots = []
    for target in times:
        x = integrate_network_heun(
            model=model,
            x=x,
            start_t=current,
            target_t=target,
            y=y,
            max_dt=max_dt,
        )
        snapshots.append(x.detach().cpu())
        current = target
    return torch.stack(snapshots)  # [T,N,...]


@torch.no_grad()
def evaluate_velocity(
    model: Stage2ModelProtocol,
    states_cpu: Tensor,
    t: float,
    y_cpu: Tensor,
    device: torch.device,
    batch_size: int,
) -> Tensor:
    pieces = []
    for start in range(0, states_cpu.shape[0], batch_size):
        state = states_cpu[start : start + batch_size].to(device)
        y = y_cpu[start : start + batch_size].to(device)
        t_batch = torch.full(
            (state.shape[0],), t, device=device, dtype=state.dtype
        )
        pieces.append(model(state, t_batch, y=y).detach().float().cpu())
    return torch.cat(pieces)


def trapezoid(values: np.ndarray, times: np.ndarray, axis: int = 0) -> np.ndarray:
    integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return integrate(values, times, axis=axis)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Replace a metrics CSV only after writing it completely."""
    if not rows:
        return
    with NamedTemporaryFile(mode="w", newline="", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
