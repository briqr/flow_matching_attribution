#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn.functional as F
from .rollout_utils import instantiate_model, torch_load as load, write_csv

from .cf_removal import integrate_network_heun
from utils.train_utils import parse_configs




def unwrap(value: Any) -> torch.Tensor:
    if isinstance(value, (list, tuple)):
        value = value[0]
    value = torch.as_tensor(value)
    if value.ndim > 1 and value.shape[0] == 1:
        value = value[0]
    return value


def parse_ids(text: str, n: int) -> list[int]:
    if text.strip().lower() == "all":
        return list(range(n))
    ids = [int(x.strip()) for x in text.split(",") if x.strip()]
    bad = [x for x in ids if x < 0 or x >= n]
    if bad:
        raise IndexError(f"Sample IDs outside 0..{n - 1}: {bad}")
    return ids


def parse_clusters(text: str) -> list[int]:
    values = [int(x.strip()) for x in text.split(",") if x.strip()]
    if not values:
        raise ValueError("No clusters supplied.")
    return values


def pool_endpoint(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 4:
        x = x.float().mean(dim=(-2, -1))
    elif x.ndim == 3:
        x = x.float().mean(dim=-1)
    else:
        x = x.float().flatten(1)
    return F.normalize(x, dim=1)




def load_cf(root: Path) -> pd.DataFrame:
    rows = []
    paths = sorted(root.rglob("cluster_rankings.pt"))
    if not paths:
        raise FileNotFoundError(f"No cluster_rankings.pt under {root}")
    for path in paths:
        obj = load(path)
        sample_ids = torch.as_tensor(obj["sample_ids"]).long().tolist()
        cluster_ids = torch.as_tensor(obj["original_cluster_ids"]).long().tolist()
        mass = torch.as_tensor(obj["mean_cluster_mass"]).float()
        deletion = torch.as_tensor(obj["mean_deletion_velocity_rms"]).float()
        for q, sample_id in enumerate(sample_ids):
            for c, cluster in enumerate(cluster_ids):
                rows.append({
                    "sample_id": int(sample_id),
                    "cluster": int(cluster),
                    "cf_mass": float(mass[q, c]),
                    "cf_deletion": float(deletion[q, c]),
                })
    return pd.DataFrame(rows).drop_duplicates(["sample_id", "cluster"], keep="last")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--initial-noise", type=Path, required=True)
    p.add_argument("--dino-cluster-file", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--sample-ids", default="all")
    p.add_argument("--available-clusters", default="0,1,2,3,4,5,6,7,8,9,10,11")
    p.add_argument("--matched-cf-root", type=Path, default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-ode-dt", type=float, default=0.02)
    p.add_argument("--class-label", type=int, default=0)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )

    (_rae, model_config, transport, _sampler, guidance, misc, _train, _eval) = parse_configs(args.config)
    params = transport.get("params", {})
    if str(params.get("path_type", "Linear")).lower() != "linear":
        raise ValueError("Expected linear FM path.")
    if str(params.get("prediction", "velocity")).lower() != "velocity":
        raise ValueError("Expected velocity prediction.")
    if float(guidance.get("scale", 1.0)) != 1.0:
        raise ValueError("Use guidance scale 1.0.")

    latent_shape = tuple(misc.get("latent_size", (768, 16, 16)))
    noise_obj = load(args.initial_noise)
    if isinstance(noise_obj, dict):
        for key in ("noise", "initial_noise", "x"):
            if key in noise_obj:
                noise_obj = noise_obj[key]
                break
    noise = torch.as_tensor(noise_obj).float()
    if tuple(noise.shape[1:]) != latent_shape:
        raise ValueError(f"Noise shape {tuple(noise.shape[1:])} != {latent_shape}")
    sample_ids = parse_ids(args.sample_ids, noise.shape[0])

    cluster_obj = load(args.dino_cluster_file)
    labels = unwrap(cluster_obj["labels"]).long().flatten()
    cluster_ids = torch.unique(labels, sorted=True)
    centers = unwrap(cluster_obj["centers"]).float().flatten(1)
    centers = F.normalize(centers[cluster_ids], dim=1)
    available = parse_clusters(args.available_clusters)
    missing = sorted(set(available) - set(cluster_ids.tolist()))
    if missing:
        raise ValueError(f"Unavailable cluster IDs: {missing}")

    model = instantiate_model(model_config, args.ckpt, device)

    endpoints = []
    for start in range(0, len(sample_ids), args.batch_size):
        ids = sample_ids[start:start + args.batch_size]
        x = noise[ids].to(device)
        y = torch.full((len(ids),), args.class_label, device=device, dtype=torch.long)
        print(f"Endpoint batch {start}:{start + len(ids)}", flush=True)
        endpoint = integrate_network_heun(
            model=model,
            x=x,
            start_t=1.0,
            target_t=0.0,
            y=y,
            max_dt=args.max_ode_dt,
        )
        endpoints.append(endpoint.detach().float().cpu())
    endpoints = torch.cat(endpoints)
    torch.save({
        "endpoint": endpoints,
        "sample_ids": torch.tensor(sample_ids),
        "checkpoint": str(args.ckpt),
        "initial_noise": str(args.initial_noise),
    }, args.output_dir / "full_model_endpoints.pt")

    scores = pool_endpoint(endpoints) @ centers.T
    long_rows = []
    selection_rows = []
    available_positions = [cluster_ids.tolist().index(k) for k in available]
    for q, sample_id in enumerate(sample_ids):
        for c, cluster in enumerate(cluster_ids.tolist()):
            long_rows.append({
                "sample_id": int(sample_id),
                "cluster": int(cluster),
                "method": "dino_endpoint_centroid",
                "score": float(scores[q, c]),
            })
        all_pos = int(scores[q].argmax())
        avail_local = int(scores[q, available_positions].argmax())
        avail_pos = available_positions[avail_local]
        selection_rows.append({
            "sample_id": int(sample_id),
            "top1_all_12": int(cluster_ids[all_pos]),
            "top1_all_12_cosine": float(scores[q, all_pos]),
            "top1_available_10": int(cluster_ids[avail_pos]),
            "top1_available_10_cosine": float(scores[q, avail_pos]),
        })

    static_path = args.output_dir / "static_scores_long.csv"
    write_csv(static_path, long_rows)
    write_csv(args.output_dir / "dino_endpoint_centroid_selections.csv", selection_rows)

    summary = {
        "num_queries": len(sample_ids),
        "all_clusters": cluster_ids.tolist(),
        "available_clusters": available,
        "static_scores_csv": str(static_path),
    }

    if args.matched_cf_root is not None:
        centroid = pd.DataFrame(long_rows).rename(columns={"score": "centroid"})
        cf = load_cf(args.matched_cf_root)
        merged = centroid.merge(cf, on=["sample_id", "cluster"], how="inner")
        agreement_rows = []
        for sample_id, group in merged.groupby("sample_id"):
            group = group.sort_values("cluster")
            all_group = group
            avail_group = group[group["cluster"].isin(available)]
            row = {"sample_id": int(sample_id)}
            for label, subset in (("all12", all_group), ("available10", avail_group)):
                c_top = int(subset.loc[subset["centroid"].idxmax(), "cluster"])
                m_top = int(subset.loc[subset["cf_mass"].idxmax(), "cluster"])
                d_top = int(subset.loc[subset["cf_deletion"].idxmax(), "cluster"])
                row.update({
                    f"centroid_top1_{label}": c_top,
                    f"cf_mass_top1_{label}": m_top,
                    f"cf_deletion_top1_{label}": d_top,
                    f"centroid_equals_cf_mass_{label}": c_top == m_top,
                    f"centroid_equals_cf_deletion_{label}": c_top == d_top,
                    f"rho_centroid_cf_mass_{label}": subset["centroid"].corr(subset["cf_mass"], method="spearman"),
                    f"rho_centroid_cf_deletion_{label}": subset["centroid"].corr(subset["cf_deletion"], method="spearman"),
                })
            agreement_rows.append(row)
        agreement = pd.DataFrame(agreement_rows)
        agreement.to_csv(args.output_dir / "centroid_vs_cf_agreement.csv", index=False)
        summary["cf_comparison"] = {
            "num_common_queries": int(len(agreement)),
            "top1_agreement_mass_all12": float(agreement["centroid_equals_cf_mass_all12"].mean()),
            "top1_agreement_deletion_all12": float(agreement["centroid_equals_cf_deletion_all12"].mean()),
            "top1_agreement_mass_available10": float(agreement["centroid_equals_cf_mass_available10"].mean()),
            "top1_agreement_deletion_available10": float(agreement["centroid_equals_cf_deletion_available10"].mean()),
            "mean_rho_mass_available10": float(agreement["rho_centroid_cf_mass_available10"].mean()),
            "mean_rho_deletion_available10": float(agreement["rho_centroid_cf_deletion_available10"].mean()),
        }

    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
