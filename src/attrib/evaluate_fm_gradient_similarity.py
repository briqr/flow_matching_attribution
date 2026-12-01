#!/usr/bin/env python3
"""Final-checkpoint gradient-similarity attribution for linear flow matching.

The script evaluates a generated query against every training image using the
same flow-matching objective that trained the model.

Repository convention
---------------------
    t = 0 : data
    t = 1 : noise
    x_t   = (1 - t) * x_data + t * epsilon
    u     = epsilon - x_data

For query q generated from initial noise epsilon_q, the query pseudo-example is
    x_t^q = (1 - t) * q + t * epsilon_q,
    u_q   = epsilon_q - q.

For every training latent z_i, common random numbers are used:
    x_t^i = (1 - t) * z_i + t * epsilon_q,
    u_i   = epsilon_q - z_i.

At every requested FM time, the script computes gradient dot product and
cosine similarity between the query and training losses. To make this feasible
for a DiT and a full image dataset, it computes the *exact gradient kernel of a
selected nn.Linear layer* without materializing its weight gradient. If H is
the layer input and R=dL/d(layer output), then

    dL/dW = R^T H

and the dot product of two per-example gradients is evaluated from H and R by
matrix identities. The bias term is included by default.

The default layer is an automatically detected final/output linear layer. This
is a final-layer Grad-Dot / Grad-Cos baseline, not a full-parameter gradient
baseline. The time-integrated cosine score is GAS-like normalization at one
model checkpoint; strict GAS additionally aggregates over *training
checkpoints*.

Outputs
-------
  fm_gradient_similarity.pt
      Per-time and time-integrated sample/cluster scores.
  query_summary.csv
      Top clusters for every query and score aggregation.
  cluster_rankings.csv
      Full cluster rankings.
  top_training_samples.csv
      Top attributed training images.
  gradient_cluster_winners.png
      Instantaneous cluster winner versus time-integrated winner.
  run_manifest.json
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
import torch.nn as nn
import torch.nn.functional as F

from .cf_removal import integrate_network_heun
from stage2.models import Stage2ModelProtocol
from utils.model_utils import instantiate_from_config
from utils.train_utils import parse_configs

Tensor = torch.Tensor


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--latent-cache", type=Path, required=True)
    p.add_argument("--semantic-clusters", type=Path, required=True)
    p.add_argument("--initial-noise", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)

    p.add_argument(
        "--selected-endpoints",
        type=Path,
        default=None,
        help=(
            "Optional selected_endpoints.pt produced by "
            "find_clip_selected_noises.py. If omitted, endpoints are generated "
            "again with --ckpt."
        ),
    )
    p.add_argument(
        "--sample-ids",
        default="all",
        help="Comma-separated rows in --initial-noise, or all.",
    )
    p.add_argument(
        "--times",
        default="0.9,0.7,0.5,0.3,0.1,0.05",
        help="FM times in (0,1). Order is used for integration and plots.",
    )
    p.add_argument("--max-ode-dt", type=float, default=0.005)
    p.add_argument("--class-label", type=int, default=0)
    p.add_argument("--train-batch-size", type=int, default=8)

    p.add_argument(
        "--gradient-layer",
        default="auto",
        help=(
            "Exact name from model.named_modules() of an nn.Linear layer. "
            "'auto' selects a likely final/output linear layer."
        ),
    )
    p.add_argument(
        "--include-bias",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument(
        "--list-linear-layers",
        action="store_true",
        help="Print candidate linear layers after loading the model and exit.",
    )

    p.add_argument("--topk-samples", type=int, default=100)
    p.add_argument("--highlight-cluster", type=int, default=6)
    p.add_argument(
        "--save-per-time-sample-scores",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
    )
    return p.parse_args()


def torch_load(path: Path, *, weights_only: bool = False) -> Any:
    try:
        return torch.load(
            path,
            map_location="cpu",
            weights_only=weights_only,
        )
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_json(path: Path) -> Any:
    with path.open() as handle:
        return json.load(handle)


def unwrap(value: Any) -> Tensor:
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError("Encountered an empty list/tuple tensor payload.")
        value = value[0]
    tensor = torch.as_tensor(value)
    if tensor.ndim > 1 and tensor.shape[0] == 1:
        tensor = tensor[0]
    return tensor


def parse_times(text: str) -> list[float]:
    values = [float(item.strip()) for item in text.split(",") if item.strip()]
    if not values:
        raise ValueError("No FM times supplied.")
    if not all(0.0 < value < 1.0 for value in values):
        raise ValueError(f"All FM times must lie in (0,1): {values}")
    if len(set(values)) != len(values):
        raise ValueError(f"FM times must be unique: {values}")
    return values


def parse_sample_ids(text: str, count: int) -> list[int]:
    if text.strip().lower() == "all":
        return list(range(count))
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values:
        raise ValueError("No sample IDs supplied.")
    invalid = [value for value in values if value < 0 or value >= count]
    if invalid:
        raise IndexError(f"Noise rows outside 0..{count - 1}: {invalid}")
    return values


def load_noise(path: Path, latent_shape: tuple[int, ...]) -> tuple[Tensor, dict[str, Any]]:
    payload = torch_load(path)
    metadata: dict[str, Any] = {}
    if isinstance(payload, dict):
        metadata = {
            key: value
            for key, value in payload.items()
            if key not in {"noise", "initial_noise", "x"}
        }
        for key in ("noise", "initial_noise", "x"):
            if key in payload:
                payload = payload[key]
                break
        else:
            raise KeyError(f"{path} has no noise/initial_noise/x tensor.")
    noise = torch.as_tensor(payload).float()
    if noise.ndim != len(latent_shape) + 1:
        raise ValueError(
            f"Noise shape {tuple(noise.shape)} is incompatible with "
            f"latent shape {latent_shape}."
        )
    if tuple(noise.shape[1:]) != latent_shape:
        raise ValueError(
            f"Noise latent shape {tuple(noise.shape[1:])}; expected {latent_shape}."
        )
    return noise, metadata


def load_endpoints(path: Path, latent_shape: tuple[int, ...]) -> Tensor:
    payload = torch_load(path)
    if isinstance(payload, dict):
        for key in ("endpoint", "endpoints", "x", "samples"):
            if key in payload:
                payload = payload[key]
                break
        else:
            raise KeyError(f"{path} has no endpoint/endpoints/x/samples tensor.")
    endpoint = torch.as_tensor(payload).float()
    if endpoint.ndim != len(latent_shape) + 1:
        raise ValueError(f"Unexpected endpoint shape: {tuple(endpoint.shape)}")
    if tuple(endpoint.shape[1:]) != latent_shape:
        raise ValueError(
            f"Endpoint latent shape {tuple(endpoint.shape[1:])}; "
            f"expected {latent_shape}."
        )
    return endpoint


def load_cluster_labels(path: Path, expected: int) -> tuple[Tensor, Tensor, Tensor]:
    payload = torch_load(path)
    if not isinstance(payload, dict) or "labels" not in payload:
        raise KeyError(f"{path} does not contain a labels tensor.")
    labels_original = unwrap(payload["labels"]).long().flatten()
    if labels_original.numel() != expected:
        raise ValueError(
            f"Cluster labels have {labels_original.numel()} rows; expected {expected}."
        )
    original_cluster_ids, labels_internal = torch.unique(
        labels_original,
        sorted=True,
        return_inverse=True,
    )
    return labels_original, labels_internal, original_cluster_ids


def tensor_sha256(tensor: Tensor) -> str:
    array = tensor.detach().contiguous().cpu().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def iter_latent_batches(
    shard_paths: list[Path],
    batch_size: int,
) -> Iterator[tuple[Tensor, Tensor]]:
    for shard_path in shard_paths:
        shard = torch_load(shard_path, weights_only=True)
        if not isinstance(shard, dict) or "z" not in shard or "base_index" not in shard:
            raise KeyError(f"Malformed latent shard: {shard_path}")
        z = torch.as_tensor(shard["z"])
        base_index = torch.as_tensor(shard["base_index"]).long().flatten()
        if z.shape[0] != base_index.numel():
            raise ValueError(
                f"z/base_index mismatch in {shard_path}: "
                f"{z.shape[0]} vs {base_index.numel()}"
            )
        for start in range(0, z.shape[0], batch_size):
            yield z[start : start + batch_size], base_index[start : start + batch_size]


def count_base_variants(shard_paths: list[Path], num_base_images: int) -> Tensor:
    counts = torch.zeros(num_base_images, dtype=torch.long)
    for shard_path in shard_paths:
        shard = torch_load(shard_path, weights_only=True)
        base_index = torch.as_tensor(shard["base_index"]).long().flatten()
        if base_index.numel() and (
            int(base_index.min()) < 0 or int(base_index.max()) >= num_base_images
        ):
            raise IndexError(f"base_index outside dataset range in {shard_path}")
        counts.index_add_(0, base_index, torch.ones_like(base_index))
    if bool((counts == 0).any()):
        missing = torch.nonzero(counts == 0, as_tuple=False).flatten().tolist()
        raise ValueError(f"Latent cache misses base images: {missing[:20]}")
    return counts


def choose_linear_layer(
    model: nn.Module,
    requested: str,
) -> tuple[str, nn.Linear]:
    linears = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
    ]
    if not linears:
        raise RuntimeError("The model contains no nn.Linear modules.")

    if requested != "auto":
        modules = dict(model.named_modules())
        if requested not in modules:
            raise KeyError(
                f"No module named {requested!r}. Use --list-linear-layers."
            )
        module = modules[requested]
        if not isinstance(module, nn.Linear):
            raise TypeError(f"{requested!r} is {type(module)}, not nn.Linear.")
        return requested, module

    preferred_tokens = (
        "final_layer.linear",
        "final_layer",
        "proj_out",
        "out_proj",
        "output",
        "final",
        "head",
    )
    preferred = [
        (name, module)
        for name, module in linears
        if any(token in name.lower() for token in preferred_tokens)
    ]
    return preferred[-1] if preferred else linears[-1]


class LinearCapture:
    def __init__(self, layer: nn.Linear) -> None:
        self.input: Tensor | None = None
        self.output: Tensor | None = None
        self.handle = layer.register_forward_hook(self._hook)

    def _hook(self, _module: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
        if not inputs or not torch.is_tensor(inputs[0]):
            raise TypeError("Selected linear layer did not receive a tensor input.")
        if not torch.is_tensor(output):
            raise TypeError("Selected linear layer did not return a tensor output.")
        self.input = inputs[0]
        self.output = output

    def clear(self) -> None:
        self.input = None
        self.output = None

    def close(self) -> None:
        self.handle.remove()


def flatten_tokens(tensor: Tensor) -> Tensor:
    if tensor.ndim < 2:
        raise ValueError(f"Expected batch and feature dimensions: {tuple(tensor.shape)}")
    return tensor.reshape(tensor.shape[0], -1, tensor.shape[-1])


def fm_linear_gradient_factors(
    *,
    model: Stage2ModelProtocol,
    capture: LinearCapture,
    x_t: Tensor,
    target_velocity: Tensor,
    t: float,
    y: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return H, R=dL/d(linear output), and per-example FM loss."""
    capture.clear()
    time = torch.full(
        (x_t.shape[0],),
        float(t),
        device=x_t.device,
        dtype=x_t.dtype,
    )
    with torch.enable_grad():
        prediction = model(x_t, time, y=y)
        if prediction.shape != target_velocity.shape:
            raise ValueError(
                f"Model output {tuple(prediction.shape)} != target "
                f"{tuple(target_velocity.shape)}"
            )
        loss_per_example = 0.5 * (
            prediction.float() - target_velocity.float()
        ).square().flatten(1).mean(dim=1)
        if capture.input is None or capture.output is None:
            raise RuntimeError("Selected linear layer was not executed in model forward.")
        output_gradient = torch.autograd.grad(
            loss_per_example.sum(),
            capture.output,
            retain_graph=False,
            create_graph=False,
            allow_unused=False,
        )[0]
    return (
        flatten_tokens(capture.input.detach().float()),
        flatten_tokens(output_gradient.detach().float()),
        loss_per_example.detach().float(),
    )


def linear_gradient_kernel(
    *,
    query_h: Tensor,
    query_r: Tensor,
    train_h: Tensor,
    train_r: Tensor,
    include_bias: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Exact dot/cosine for per-example gradients of one nn.Linear layer."""
    if query_h.shape[0] != 1 or query_r.shape[0] != 1:
        raise ValueError("Query gradient factors must contain exactly one example.")
    if train_h.shape[0] != train_r.shape[0]:
        raise ValueError("Training H/R batch mismatch.")
    if query_h.shape[-1] != train_h.shape[-1]:
        raise ValueError("Linear input-feature dimensions differ.")
    if query_r.shape[-1] != train_r.shape[-1]:
        raise ValueError("Linear output-feature dimensions differ.")

    qh = query_h[0]  # [A,H]
    qr = query_r[0]  # [A,O]

    cross_h = torch.einsum("ah,bch->bac", qh, train_h)
    cross_r = torch.einsum("ao,bco->bac", qr, train_r)
    dot = (cross_h * cross_r).sum(dim=(1, 2))

    q_h_gram = qh @ qh.T
    q_r_gram = qr @ qr.T
    query_norm2 = (q_h_gram * q_r_gram).sum()

    train_h_gram = torch.bmm(train_h, train_h.transpose(1, 2))
    train_r_gram = torch.bmm(train_r, train_r.transpose(1, 2))
    train_norm2 = (train_h_gram * train_r_gram).sum(dim=(1, 2))

    if include_bias:
        query_bias_gradient = qr.sum(dim=0)
        train_bias_gradient = train_r.sum(dim=1)
        dot = dot + train_bias_gradient @ query_bias_gradient
        query_norm2 = query_norm2 + query_bias_gradient.square().sum()
        train_norm2 = train_norm2 + train_bias_gradient.square().sum(dim=1)

    query_norm = torch.sqrt(query_norm2.clamp_min(0.0))
    train_norm = torch.sqrt(train_norm2.clamp_min(0.0))
    cosine = dot / (query_norm * train_norm).clamp_min(1e-30)
    cosine = cosine.clamp(-1.0, 1.0)
    return dot, cosine, train_norm, query_norm.expand_as(train_norm)


def time_average(history: Tensor, times: list[float]) -> tuple[Tensor, float]:
    """Trapezoidal average over arbitrary time order after sorting by t."""
    if history.shape[1] != len(times):
        raise ValueError("History/time mismatch.")
    if len(times) == 1:
        return history[:, 0].clone(), 0.0
    order = sorted(range(len(times)), key=lambda index: times[index], reverse=True)
    sorted_times = [times[index] for index in order]
    sorted_history = history[:, order]
    cumulative = torch.zeros_like(sorted_history[:, 0])
    total = 0.0
    for index in range(1, len(sorted_times)):
        dt = sorted_times[index - 1] - sorted_times[index]
        if dt <= 0:
            raise ValueError("Times must be distinct.")
        cumulative += 0.5 * dt * (
            sorted_history[:, index - 1] + sorted_history[:, index]
        )
        total += dt
    return cumulative / total, total


def aggregate_clusters(
    sample_scores: Tensor,
    labels_internal: Tensor,
    num_clusters: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return sum, mean, and positive-part sum for scores [...,N]."""
    flat = sample_scores.reshape(-1, sample_scores.shape[-1])
    expanded_labels = labels_internal.unsqueeze(0).expand(flat.shape[0], -1)
    cluster_sum = torch.zeros(
        flat.shape[0], num_clusters, dtype=flat.dtype
    )
    cluster_sum.scatter_add_(1, expanded_labels, flat)
    cluster_positive_sum = torch.zeros_like(cluster_sum)
    cluster_positive_sum.scatter_add_(
        1, expanded_labels, flat.clamp_min(0.0)
    )
    sizes = torch.bincount(labels_internal, minlength=num_clusters).to(flat.dtype)
    cluster_mean = cluster_sum / sizes.clamp_min(1).unsqueeze(0)
    output_shape = (*sample_scores.shape[:-1], num_clusters)
    return (
        cluster_sum.reshape(output_shape),
        cluster_mean.reshape(output_shape),
        cluster_positive_sum.reshape(output_shape),
    )


def rank_scores(scores: Tensor) -> Tensor:
    return torch.argsort(scores, descending=True)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_manifest(latent_cache: Path, expected: int) -> list[dict[str, Any]] | None:
    path = latent_cache / "manifest.json"
    if not path.exists():
        return None
    manifest = load_json(path)
    if not isinstance(manifest, list) or len(manifest) != expected:
        raise ValueError(
            f"Manifest at {path} does not contain {expected} rows."
        )
    return manifest


def save_winner_plot(
    *,
    output_path: Path,
    times: list[float],
    original_cluster_ids: Tensor,
    histories: dict[str, Tensor],
    integrated: dict[str, Tensor],
    sample_ids: list[int],
) -> None:
    methods = list(histories)
    num_queries = len(sample_ids)
    columns = min(4, num_queries)
    rows_per_method = math.ceil(num_queries / columns)
    fig, axes = plt.subplots(
        rows_per_method * len(methods),
        columns,
        figsize=(4.3 * columns, 3.2 * rows_per_method * len(methods)),
        squeeze=False,
    )
    for method_index, method in enumerate(methods):
        history = histories[method]  # [Q,T,K]
        final = integrated[method]  # [Q,K]
        winners = original_cluster_ids[history.argmax(dim=2)]
        cumulative_winners = original_cluster_ids[final.argmax(dim=1)]
        for query_pos, sample_id in enumerate(sample_ids):
            local_row, column = divmod(query_pos, columns)
            ax = axes[method_index * rows_per_method + local_row, column]
            ax.step(
                times,
                winners[query_pos].numpy(),
                where="mid",
                label="Instantaneous winner",
            )
            ax.axhline(
                int(cumulative_winners[query_pos]),
                linestyle="--",
                label="Time-integrated winner",
            )
            ax.set_title(f"{method} | query row {sample_id}")
            ax.set_xlabel("FM t (data 0, noise 1)")
            ax.set_ylabel("Cluster ID")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7)
        for query_pos in range(num_queries, rows_per_method * columns):
            local_row, column = divmod(query_pos, columns)
            axes[method_index * rows_per_method + local_row, column].axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    print(f"Device: {device}")

    cache_metadata = load_json(args.latent_cache / "metadata.json")
    latent_shape = tuple(cache_metadata["latent_shape"])
    num_base_images = int(cache_metadata["num_base_images"])
    shard_paths = sorted((args.latent_cache / "shards").glob("shard-*.pt"))
    if not shard_paths:
        raise FileNotFoundError(f"No latent shards in {args.latent_cache / 'shards'}")
    base_variant_count = count_base_variants(shard_paths, num_base_images)
    if int(base_variant_count.max()) > 1:
        print(
            "WARNING: latent cache contains augmented variants. Per-base "
            "gradient scores will be averaged over variants."
        )

    labels_original, labels_internal, original_cluster_ids = load_cluster_labels(
        args.semantic_clusters,
        num_base_images,
    )
    num_clusters = int(original_cluster_ids.numel())
    manifest = load_manifest(args.latent_cache, num_base_images)

    complete_noise, noise_metadata = load_noise(args.initial_noise, latent_shape)
    sample_ids = parse_sample_ids(args.sample_ids, complete_noise.shape[0])
    selected_noise_cpu = complete_noise[sample_ids].clone()

    (
        _rae_config,
        model_config,
        transport_config,
        _sampler_config,
        guidance_config,
        misc,
        _training,
        _eval,
    ) = parse_configs(args.config)
    params = transport_config.get("params", {})
    if str(params.get("path_type", "Linear")).lower() != "linear":
        raise ValueError("This evaluator requires a linear FM path.")
    if str(params.get("prediction", "velocity")).lower() != "velocity":
        raise ValueError("This evaluator requires velocity prediction.")
    if float(guidance_config.get("scale", 1.0)) != 1.0:
        raise ValueError("Use classifier-free guidance scale 1.0.")
    configured_shape = tuple(misc.get("latent_size", latent_shape))
    if configured_shape != latent_shape:
        raise ValueError(
            f"Config latent shape {configured_shape} != cache shape {latent_shape}."
        )

    model_config["ckpt"] = str(args.ckpt)
    model: Stage2ModelProtocol = instantiate_from_config(model_config).to(device)
    model.eval()
    model.requires_grad_(False)

    if args.list_linear_layers:
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                print(
                    f"{name}: in={module.in_features}, out={module.out_features}, "
                    f"bias={module.bias is not None}"
                )
        return

    layer_name, layer = choose_linear_layer(model, args.gradient_layer)
    layer.weight.requires_grad_(True)
    if layer.bias is not None:
        layer.bias.requires_grad_(True)
    capture = LinearCapture(layer)
    print(
        f"Gradient layer: {layer_name} "
        f"({layer.in_features} -> {layer.out_features}, "
        f"bias={layer.bias is not None and args.include_bias})"
    )

    selected_noise = selected_noise_cpu.to(device)
    query_labels = torch.full(
        (len(sample_ids),),
        args.class_label,
        device=device,
        dtype=torch.long,
    )

    if args.selected_endpoints is not None:
        complete_endpoints = load_endpoints(args.selected_endpoints, latent_shape)
        if complete_endpoints.shape[0] != complete_noise.shape[0]:
            raise ValueError(
                "Selected endpoint rows do not match initial-noise rows: "
                f"{complete_endpoints.shape[0]} vs {complete_noise.shape[0]}"
            )
        endpoints = complete_endpoints[sample_ids].to(device)
        endpoint_source = str(args.selected_endpoints)
    else:
        print("Generating query endpoints with the full model.")
        with torch.no_grad():
            endpoints = integrate_network_heun(
                model=model,
                x=selected_noise,
                start_t=1.0,
                target_t=0.0,
                y=query_labels,
                max_dt=args.max_ode_dt,
            )
        endpoint_source = f"generated from {args.ckpt}"

    times = parse_times(args.times)
    num_queries = len(sample_ids)
    dot_history = torch.empty(
        num_queries,
        len(times),
        num_base_images,
        dtype=torch.float32,
    )
    cosine_history = torch.empty_like(dot_history)
    train_norm_history = torch.empty_like(dot_history)
    query_loss_history = torch.empty(num_queries, len(times), dtype=torch.float32)
    query_norm_history = torch.empty_like(query_loss_history)

    variant_count_float = base_variant_count.float()

    for query_pos, sample_id in enumerate(sample_ids):
        epsilon = selected_noise[query_pos : query_pos + 1]
        endpoint = endpoints[query_pos : query_pos + 1]
        y_query = query_labels[query_pos : query_pos + 1]
        print(f"\nQuery {query_pos + 1}/{num_queries}: noise row {sample_id}")

        for time_pos, t in enumerate(times):
            print(f"  t={t:.6f}")
            x_query = (1.0 - t) * endpoint + t * epsilon
            u_query = epsilon - endpoint
            query_h, query_r, query_loss = fm_linear_gradient_factors(
                model=model,
                capture=capture,
                x_t=x_query,
                target_velocity=u_query,
                t=t,
                y=y_query,
            )
            query_loss_history[query_pos, time_pos] = query_loss.cpu()[0]

            dot_sum = torch.zeros(num_base_images, dtype=torch.float32)
            cosine_sum = torch.zeros_like(dot_sum)
            train_norm_sum = torch.zeros_like(dot_sum)
            query_norm_value: float | None = None

            for z_cpu, base_index in iter_latent_batches(
                shard_paths,
                args.train_batch_size,
            ):
                z = z_cpu.to(device=device, dtype=torch.float32, non_blocking=True)
                current_batch = z.shape[0]
                eps_batch = epsilon.expand(current_batch, *epsilon.shape[1:])
                x_train = (1.0 - t) * z + t * eps_batch
                u_train = eps_batch - z
                y_train = torch.full(
                    (current_batch,),
                    args.class_label,
                    device=device,
                    dtype=torch.long,
                )
                train_h, train_r, _train_loss = fm_linear_gradient_factors(
                    model=model,
                    capture=capture,
                    x_t=x_train,
                    target_velocity=u_train,
                    t=t,
                    y=y_train,
                )
                dot, cosine, train_norm, query_norm = linear_gradient_kernel(
                    query_h=query_h,
                    query_r=query_r,
                    train_h=train_h,
                    train_r=train_r,
                    include_bias=args.include_bias and layer.bias is not None,
                )
                index = base_index.long()
                dot_sum.index_add_(0, index, dot.detach().cpu().float())
                cosine_sum.index_add_(0, index, cosine.detach().cpu().float())
                train_norm_sum.index_add_(0, index, train_norm.detach().cpu().float())
                if query_norm_value is None:
                    query_norm_value = float(query_norm[0].detach().cpu())

            dot_history[query_pos, time_pos] = dot_sum / variant_count_float
            cosine_history[query_pos, time_pos] = cosine_sum / variant_count_float
            train_norm_history[query_pos, time_pos] = (
                train_norm_sum / variant_count_float
            )
            if query_norm_value is None:
                raise RuntimeError("No training latents were evaluated.")
            query_norm_history[query_pos, time_pos] = query_norm_value

    capture.close()

    integrated_dot, integrated_range = time_average(dot_history, times)
    integrated_cosine, integrated_range_2 = time_average(cosine_history, times)
    if abs(integrated_range - integrated_range_2) > 1e-12:
        raise RuntimeError("Inconsistent integration ranges.")

    dot_cluster_sum_t, dot_cluster_mean_t, dot_cluster_positive_sum_t = (
        aggregate_clusters(dot_history, labels_internal, num_clusters)
    )
    cos_cluster_sum_t, cos_cluster_mean_t, cos_cluster_positive_sum_t = (
        aggregate_clusters(cosine_history, labels_internal, num_clusters)
    )
    dot_cluster_sum, dot_cluster_mean, dot_cluster_positive_sum = (
        aggregate_clusters(integrated_dot, labels_internal, num_clusters)
    )
    cos_cluster_sum, cos_cluster_mean, cos_cluster_positive_sum = (
        aggregate_clusters(integrated_cosine, labels_internal, num_clusters)
    )

    integrated_methods = {
        "grad_dot_cluster_sum": dot_cluster_sum,
        "grad_dot_cluster_mean": dot_cluster_mean,
        "grad_dot_positive_sum": dot_cluster_positive_sum,
        "grad_cos_cluster_sum": cos_cluster_sum,
        "grad_cos_cluster_mean": cos_cluster_mean,
        "grad_cos_positive_sum": cos_cluster_positive_sum,
    }
    history_methods = {
        "grad_dot_cluster_sum": dot_cluster_sum_t,
        "grad_cos_cluster_sum": cos_cluster_sum_t,
        "grad_cos_cluster_mean": cos_cluster_mean_t,
    }

    query_rows: list[dict[str, Any]] = []
    cluster_rows: list[dict[str, Any]] = []
    for query_pos, sample_id in enumerate(sample_ids):
        row: dict[str, Any] = {
            "query_position": query_pos,
            "noise_row": sample_id,
        }
        for method, scores in integrated_methods.items():
            order = rank_scores(scores[query_pos])
            top_internal = int(order[0])
            top_original = int(original_cluster_ids[top_internal])
            row[f"{method}_top1"] = top_original
            row[f"{method}_top1_score"] = float(scores[query_pos, top_internal])
            where = torch.nonzero(
                original_cluster_ids[order] == int(args.highlight_cluster),
                as_tuple=False,
            ).flatten()
            row[f"{method}_highlight_rank"] = (
                int(where[0]) + 1 if where.numel() else None
            )
            for rank, internal in enumerate(order.tolist(), start=1):
                cluster_rows.append(
                    {
                        "query_position": query_pos,
                        "noise_row": sample_id,
                        "method": method,
                        "rank": rank,
                        "cluster": int(original_cluster_ids[internal]),
                        "score": float(scores[query_pos, internal]),
                        "cluster_size": int((labels_internal == internal).sum()),
                    }
                )
        query_rows.append(row)

    top_rows: list[dict[str, Any]] = []
    topk = min(args.topk_samples, num_base_images)
    for query_pos, sample_id in enumerate(sample_ids):
        for method, scores in (
            ("grad_dot", integrated_dot),
            ("grad_cos", integrated_cosine),
        ):
            values, indices = torch.topk(scores[query_pos], k=topk)
            for rank, (value, index) in enumerate(
                zip(values.tolist(), indices.tolist()),
                start=1,
            ):
                item: dict[str, Any] = {
                    "query_position": query_pos,
                    "noise_row": sample_id,
                    "method": method,
                    "rank": rank,
                    "base_index": int(index),
                    "cluster": int(labels_original[index]),
                    "score": float(value),
                }
                if manifest is not None and "path" in manifest[index]:
                    item["path"] = str(manifest[index]["path"])
                top_rows.append(item)

    write_csv(args.output_dir / "query_summary.csv", query_rows)
    write_csv(args.output_dir / "cluster_rankings.csv", cluster_rows)
    write_csv(args.output_dir / "top_training_samples.csv", top_rows)

    save_winner_plot(
        output_path=args.output_dir / "gradient_cluster_winners.png",
        times=times,
        original_cluster_ids=original_cluster_ids,
        histories=history_methods,
        integrated={key: integrated_methods[key] for key in history_methods},
        sample_ids=sample_ids,
    )

    payload: dict[str, Any] = {
        "sample_ids": torch.tensor(sample_ids),
        "times": torch.tensor(times),
        "original_cluster_ids": original_cluster_ids,
        "labels_original": labels_original,
        "query_loss_history": query_loss_history,
        "query_gradient_norm_history": query_norm_history,
        "training_gradient_norm_history": train_norm_history,
        "integrated_grad_dot": integrated_dot,
        "integrated_grad_cosine": integrated_cosine,
        "dot_cluster_sum_history": dot_cluster_sum_t,
        "dot_cluster_mean_history": dot_cluster_mean_t,
        "cosine_cluster_sum_history": cos_cluster_sum_t,
        "cosine_cluster_mean_history": cos_cluster_mean_t,
        "integrated_cluster_scores": integrated_methods,
        "integrated_time_range": integrated_range,
    }
    if args.save_per_time_sample_scores:
        payload["grad_dot_history"] = dot_history
        payload["grad_cosine_history"] = cosine_history
    torch.save(payload, args.output_dir / "fm_gradient_similarity.pt")

    manifest_out = {
        "method": (
            "Final-checkpoint FM Grad-Dot and Grad-Cos on one selected "
            "nn.Linear layer. Time-integrated Grad-Cos is GAS-like but is not "
            "strict multi-training-checkpoint GAS."
        ),
        "fm_convention": {
            "data_time": 0,
            "noise_time": 1,
            "x_t": "(1-t)*x_data + t*epsilon",
            "target_velocity": "epsilon - x_data",
            "query_noise": "the exact initial noise used to generate the query",
            "common_random_numbers": (
                "every training image is paired with the query's initial noise "
                "at the same FM time"
            ),
        },
        "checkpoint": str(args.ckpt),
        "initial_noise": str(args.initial_noise),
        "noise_metadata": noise_metadata,
        "selected_noise_rows": sample_ids,
        "selected_noise_sha256": tensor_sha256(selected_noise_cpu),
        "endpoint_source": endpoint_source,
        "latent_cache": str(args.latent_cache),
        "semantic_clusters": str(args.semantic_clusters),
        "gradient_layer": layer_name,
        "linear_in_features": layer.in_features,
        "linear_out_features": layer.out_features,
        "include_bias": bool(args.include_bias and layer.bias is not None),
        "times": times,
        "time_aggregation": (
            "trapezoidal average over FM time" if len(times) > 1 else "single time"
        ),
        "integrated_time_range": integrated_range,
        "num_queries": num_queries,
        "num_base_images": num_base_images,
        "num_clusters": num_clusters,
        "base_variant_count_min": int(base_variant_count.min()),
        "base_variant_count_max": int(base_variant_count.max()),
        "cluster_aggregations": {
            "sum": "total group influence; appropriate for whole-group removal but size-sensitive",
            "mean": "size-normalized mean member score",
            "positive_sum": "sum of positive member scores only",
        },
    }
    (args.output_dir / "run_manifest.json").write_text(
        json.dumps(manifest_out, indent=2, default=str)
    )

    print(f"\nSaved gradient attribution to {args.output_dir}")
    for row in query_rows:
        print(row)


if __name__ == "__main__":
    main()
