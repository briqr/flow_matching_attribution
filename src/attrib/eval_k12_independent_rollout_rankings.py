#!/usr/bin/env python3
"""Evaluate k-cluster leave-one-out models by independent latent rollouts.

This evaluator uses the same initial noise for the full model and each
leave-one-cluster-out model. It measures the actual accumulated intervention:

  endpoint_rms(k,j)
      = RMS(x_0^{-k,j} - x_0^{D,j})

  path_auc(k,j)
      = integral RMS(x_t^{-k,j} - x_t^{D,j}) dt

  matched_vector_integral_rms(k,j)
      = RMS(integral [v_{theta^{-k}}(x_t^D,t)-v_theta(x_t^D,t)] dt)

The first two are exact numerical rollout comparisons. The third is a cheaper
matched-path approximation that captures vector cancellation but not state
feedback.

When --local-cf-csv is supplied, the script also integrates the previously
computed CF deletion magnitudes and compares their cluster ranking with:
  * retrained endpoint RMS
  * retrained cumulative path deviation
  * matched-state integrated velocity vector RMS
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .rollout_utils import (
    evaluate_velocity,
    find_checkpoint,
    instantiate_model,
    integrate_snapshots,
    load_noise,
    parse_ints,
    per_sample_rms,
    trapezoid,
    write_csv,
)
from stage2.models import Stage2ModelProtocol
from utils.train_utils import parse_configs

Tensor = torch.Tensor


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--epoch", type=int, required=True)
    p.add_argument("--initial-noise", type=Path, required=True)
    p.add_argument("--sample-ids", default="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31")
    p.add_argument("--clusters", default="0,1,2,3,4,5,6,7,8,9,10,11")
    p.add_argument("--full-experiment", default="celeba_rae_full_seed0")
    p.add_argument(
        "--loco-template",
        default="celeba_rae_dino_k12_cluster{cluster:02d}_removed_seed0",
    )
    p.add_argument(
        "--times",
        default="0.9,0.7,0.5,0.3,0.1,0.05,0.02,0.0",
        help="Descending times. Must end at 0.0.",
    )
    p.add_argument("--max-ode-dt", type=float, default=0.02)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--class-label", type=int, default=0)
    p.add_argument(
        "--local-cf-csv",
        type=Path,
        default=None,
        help="local_residual_metrics.csv from the matched-state evaluator.",
    )
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def parse_times(text: str) -> list[float]:
    values = [float(x.strip()) for x in text.split(",") if x.strip()]
    if not values or values != sorted(values, reverse=True):
        raise ValueError(f"Times must be non-empty and descending: {values}")
    if values[-1] != 0.0:
        raise ValueError("--times must end at 0.0.")
    if values[0] >= 1.0 or values[-1] < 0.0:
        raise ValueError("Times must lie in [0,1), with endpoint 0.")
    return values


def spearman(values_a: np.ndarray, values_b: np.ndarray) -> float:
    ra = pd.Series(values_a).rank(method="average").to_numpy(dtype=float)
    rb = pd.Series(values_b).rank(method="average").to_numpy(dtype=float)
    if np.std(ra) == 0 or np.std(rb) == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def integrate_cf_scores(
    csv_path: Path,
    clusters: list[int],
    sample_ids: list[int],
) -> dict[tuple[int, int], float]:
    df = pd.read_csv(csv_path)
    required = {"cluster", "t", "sample_id", "cf_deletion_rms"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"CF CSV missing columns: {sorted(missing)}")
    df = df[
        df["cluster"].astype(int).isin(clusters)
        & df["sample_id"].astype(int).isin(sample_ids)
    ].copy()

    scores: dict[tuple[int, int], float] = {}
    for (sample_id, cluster), group in df.groupby(["sample_id", "cluster"]):
        group = group.sort_values("t")
        scores[(int(sample_id), int(cluster))] = float(
            trapezoid(
                group["cf_deletion_rms"].to_numpy(dtype=float),
                group["t"].to_numpy(dtype=float),
            )
        )
    return scores


def integrate_matched_velocity_delta(
    loco_model: Stage2ModelProtocol,
    states: list[Tensor],
    times: list[float],
    full_velocities: list[Tensor],
    labels: Tensor,
    device: torch.device,
    batch_size: int,
) -> Tensor:
    """Integrate the LOCO-minus-full velocity along the full model's path."""
    previous_delta = (
        evaluate_velocity(loco_model, states[0], times[0], labels, device, batch_size)
        - full_velocities[0]
    )
    integral = torch.zeros_like(previous_delta)
    for i, t in enumerate(times[1:], start=1):
        loco_velocity = evaluate_velocity(loco_model, states[i], t, labels, device, batch_size)
        delta = loco_velocity - full_velocities[i]
        integral = integral + 0.5 * (times[i - 1] - t) * (previous_delta + delta)
        previous_delta = delta
    return integral


def write_reports(
    rows: list[dict[str, Any]],
    args: argparse.Namespace,
    metrics_path: Path,
    sample_ids: list[int],
    clusters: list[int],
    times: list[float],
    full_ckpt: Path,
) -> None:
    metrics = pd.DataFrame(rows).drop_duplicates(
        ["sample_id", "cluster"], keep="last"
    )
    metrics.to_csv(metrics_path, index=False)

    cf_scores = None
    if args.local_cf_csv is not None:
        cf_scores = integrate_cf_scores(
            args.local_cf_csv, clusters, sample_ids
        )
        metrics["cf_cumulative_deletion_score"] = [
            cf_scores.get((int(row.sample_id), int(row.cluster)), np.nan)
            for row in metrics.itertuples()
        ]

    ranking_rows = []
    targets = [
        "endpoint_latent_rms",
        "path_latent_rms_auc",
        "matched_vector_integral_rms",
    ]

    for sample_id, group in metrics.groupby("sample_id"):
        group = group[group["cluster"].astype(int).isin(clusters)].sort_values("cluster")
        cluster_values = group["cluster"].astype(int).to_numpy()

        record: dict[str, Any] = {
            "sample_id": int(sample_id),
            "num_clusters": len(group),
        }

        if cf_scores is not None:
            cf = group["cf_cumulative_deletion_score"].to_numpy(dtype=float)
            cf_top = int(cluster_values[np.nanargmax(cf)])
            record["cf_top1_cluster"] = cf_top

            for target in targets:
                values = group[target].to_numpy(dtype=float)
                target_top = int(cluster_values[np.nanargmax(values)])
                record[f"{target}_top1_cluster"] = target_top
                record[f"cf_vs_{target}_spearman"] = spearman(cf, values)
                record[f"cf_vs_{target}_top1_agree"] = cf_top == target_top
        ranking_rows.append(record)

    ranking = pd.DataFrame(ranking_rows)
    ranking_path = args.output_dir / "rollout_ranking_agreement.csv"
    ranking.to_csv(ranking_path, index=False)

    summary: dict[str, Any] = {
        "epoch": args.epoch,
        "clusters": clusters,
        "num_samples": len(sample_ids),
        "times": times,
        "full_checkpoint": str(full_ckpt),
        "initial_noise": str(args.initial_noise),
        "metrics_csv": str(metrics_path),
    }

    if cf_scores is not None:
        for target in targets:
            rho_col = f"cf_vs_{target}_spearman"
            top_col = f"cf_vs_{target}_top1_agree"
            summary[target] = {
                "mean_spearman": float(ranking[rho_col].mean()),
                "median_spearman": float(ranking[rho_col].median()),
                "top1_agreement_fraction": float(ranking[top_col].mean()),
            }

    summary_path = args.output_dir / "rollout_ranking_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nSaved:\n  {metrics_path}\n  {ranking_path}\n  {summary_path}")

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

    sample_ids = parse_ints(args.sample_ids)
    clusters = parse_ints(args.clusters)
    times = parse_times(args.times)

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
        raise ValueError("Expected linear FM path.")
    if str(params.get("prediction", "velocity")).lower() != "velocity":
        raise ValueError("Expected velocity prediction.")
    if float(guidance_config.get("scale", 1.0)) != 1.0:
        raise ValueError("Use guidance scale 1.0.")

    latent_shape = tuple(misc.get("latent_size", (768, 16, 16)))
    noise_cpu = load_noise(args.initial_noise, sample_ids, latent_shape)
    y_cpu = torch.full(
        (len(sample_ids),), args.class_label, dtype=torch.long
    )

    full_ckpt = find_checkpoint(
        args.model_root / args.full_experiment, args.epoch
    )
    print(f"Full checkpoint: {full_ckpt}", flush=True)
    full_model = instantiate_model(model_config, full_ckpt, device)
    full_snapshots = integrate_snapshots(
        full_model,
        noise_cpu.to(device),
        y_cpu.to(device),
        times,
        args.max_ode_dt,
    )

    # Evaluate both fields on the full-model path for the matched-state metric.
    matched_times = [1.0] + [t for t in times if t > 0.0]
    matched_states = [noise_cpu] + [full_snapshots[times.index(t)] for t in matched_times[1:]]
    full_velocities = [
        evaluate_velocity(full_model, state, t, y_cpu, device, args.batch_size)
        for state, t in zip(matched_states, matched_times)
    ]

    metrics_path = args.output_dir / "rollout_cluster_metrics.csv"
    existing_rows: list[dict[str, Any]] = []
    completed_clusters: set[int] = set()
    if args.resume and metrics_path.exists():
        existing = pd.read_csv(metrics_path)
        existing_rows = existing.to_dict(orient="records")
        counts = existing.groupby("cluster")["sample_id"].nunique()
        completed_clusters = {
            int(k) for k, count in counts.items() if int(count) == len(sample_ids)
        }
        print(f"Resume: complete clusters={sorted(completed_clusters)}", flush=True)

    rows = list(existing_rows)

    for cluster in clusters:
        if cluster in completed_clusters:
            print(f"Skipping complete cluster {cluster}", flush=True)
            continue

        loco_dir = args.model_root / args.loco_template.format(cluster=cluster)
        loco_ckpt = find_checkpoint(loco_dir, args.epoch)
        print(f"\nCluster {cluster}: {loco_ckpt}", flush=True)
        loco_model = instantiate_model(model_config, loco_ckpt, device)

        loco_snapshots = integrate_snapshots(
            loco_model,
            noise_cpu.to(device),
            y_cpu.to(device),
            times,
            args.max_ode_dt,
        )

        latent_rms = torch.stack([
            per_sample_rms(loco_state - full_state)
            for loco_state, full_state in zip(loco_snapshots, full_snapshots)
        ])
        path_times = np.array([1.0] + times, dtype=float)
        # At t=1 the two trajectories start at the same noise.
        path_values = np.concatenate((np.zeros((1, len(sample_ids))), latent_rms.numpy()))
        path_auc = -trapezoid(path_values, path_times)
        endpoint_rms = latent_rms[-1]
        max_path_rms = latent_rms.max(dim=0).values
        vector_integral = integrate_matched_velocity_delta(
            loco_model, matched_states, matched_times, full_velocities,
            y_cpu, device, args.batch_size,
        )
        matched_vector_integral_rms = per_sample_rms(vector_integral)

        for pos, sample_id in enumerate(sample_ids):
            item = {
                "sample_id": int(sample_id),
                "cluster": int(cluster),
                "endpoint_latent_rms": float(endpoint_rms[pos]),
                "path_latent_rms_auc": float(path_auc[pos]),
                "max_path_latent_rms": float(max_path_rms[pos]),
                "matched_vector_integral_rms": float(
                    matched_vector_integral_rms[pos]
                ),
            }
            for ti, t in enumerate(times):
                item[f"latent_rms_t_{t:g}"] = float(latent_rms[ti, pos])
            rows.append(item)

        write_csv(metrics_path, rows)
        del loco_model, loco_snapshots, latent_rms, vector_integral
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del full_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    write_reports(rows, args, metrics_path, sample_ids, clusters, times, full_ckpt)


if __name__ == "__main__":
    main()
