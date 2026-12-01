#!/usr/bin/env python3
"""Aggregate chunked 512-query runs and compute paired bootstrap intervals.

Methods discovered:
- matched CF deletion and posterior mass from cluster_rankings.pt files;
- self-consistent CF endpoint/path scores from self_consistent_cf_metrics.csv;
- gradient methods from cluster_rankings.csv;
- optional static methods supplied as a long CSV:
      sample_id,cluster,method,score

Targets:
- endpoint_latent_rms
- path_latent_rms_auc
from chunked rollout_cluster_metrics.csv files.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch


def load_pt(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def percentile_interval(values: np.ndarray) -> tuple[float, float]:
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = pd.Series(a).rank(method="average").to_numpy(dtype=float)
    rb = pd.Series(b).rank(method="average").to_numpy(dtype=float)
    if np.std(ra) == 0 or np.std(rb) == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def discover_rollouts(root: Path, clusters: list[int]) -> pd.DataFrame:
    paths = sorted(root.rglob("rollout_cluster_metrics.csv"))
    if not paths:
        raise FileNotFoundError(f"No rollout_cluster_metrics.csv under {root}")
    frames = [pd.read_csv(path) for path in paths]
    df = pd.concat(frames, ignore_index=True)
    df["sample_id"] = df["sample_id"].astype(int)
    df["cluster"] = df["cluster"].astype(int)
    df = df[df["cluster"].isin(clusters)]
    return df.drop_duplicates(["sample_id", "cluster"], keep="last")


def discover_matched_cf(root: Path, clusters: list[int]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    paths = sorted(root.rglob("cluster_rankings.pt"))
    if not paths:
        raise FileNotFoundError(f"No cluster_rankings.pt under {root}")
    for path in paths:
        obj = load_pt(path)
        sample_ids = torch.as_tensor(obj["sample_ids"]).long().tolist()
        cluster_ids = torch.as_tensor(
            obj["original_cluster_ids"]
        ).long().tolist()
        deletion = torch.as_tensor(
            obj["mean_deletion_velocity_rms"]
        ).float()
        mass = torch.as_tensor(obj["mean_cluster_mass"]).float()
        for query_pos, sample_id in enumerate(sample_ids):
            for cluster_pos, cluster in enumerate(cluster_ids):
                if int(cluster) not in clusters:
                    continue
                rows.extend(
                    [
                        {
                            "sample_id": int(sample_id),
                            "cluster": int(cluster),
                            "method": "cf_matched_deletion",
                            "score": float(deletion[query_pos, cluster_pos]),
                        },
                        {
                            "sample_id": int(sample_id),
                            "cluster": int(cluster),
                            "method": "cf_matched_mass",
                            "score": float(mass[query_pos, cluster_pos]),
                        },
                    ]
                )
    return pd.DataFrame(rows).drop_duplicates(
        ["sample_id", "cluster", "method"], keep="last"
    )


def discover_self_cf(root: Path, clusters: list[int]) -> pd.DataFrame:
    paths = sorted(root.rglob("self_consistent_cf_metrics.csv"))
    if not paths:
        raise FileNotFoundError(
            f"No self_consistent_cf_metrics.csv under {root}"
        )
    df = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    df["sample_id"] = df["sample_id"].astype(int)
    df["cluster"] = df["cluster"].astype(int)
    df = df[df["cluster"].isin(clusters)]
    methods = {
        "cf_self_endpoint_rms": "cf_self_endpoint",
        "cf_self_path_rms_auc": "cf_self_path",
        "cf_self_mean_cluster_mass": "cf_self_mass",
    }
    scores = []
    for column, method in methods.items():
        if column in df:
            frame = df[["sample_id", "cluster", column]].dropna(subset=[column])
            scores.append(frame.rename(columns={column: "score"}).assign(method=method))
    if not scores:
        raise ValueError(f"No consistent CF score columns under {root}")
    return pd.concat(scores, ignore_index=True)[["sample_id", "cluster", "method", "score"]].drop_duplicates(
        ["sample_id", "cluster", "method"], keep="last"
    )


def discover_gradients(root: Path, clusters: list[int]) -> pd.DataFrame:
    paths = sorted(root.rglob("cluster_rankings.csv"))
    if not paths:
        raise FileNotFoundError(f"No gradient cluster_rankings.csv under {root}")
    frames = []
    for path in paths:
        df = pd.read_csv(path)
        needed = {"noise_row", "method", "cluster", "score"}
        if not needed.issubset(df.columns):
            continue
        df = df.rename(columns={"noise_row": "sample_id"}).copy()
        df["method"] = "gradient:" + df["method"].astype(str)
        frames.append(df[["sample_id", "cluster", "method", "score"]])
    if not frames:
        raise RuntimeError("No compatible gradient ranking files.")
    df = pd.concat(frames, ignore_index=True)
    df["sample_id"] = df["sample_id"].astype(int)
    df["cluster"] = df["cluster"].astype(int)
    df = df[df["cluster"].isin(clusters)]
    return df.drop_duplicates(
        ["sample_id", "cluster", "method"], keep="last"
    )


def method_query_metrics(
    scores: pd.DataFrame,
    target: pd.DataFrame,
    clusters: list[int],
    target_name: str,
) -> pd.DataFrame:
    rows = []
    merged = scores.merge(
        target[["sample_id", "cluster", target_name]],
        on=["sample_id", "cluster"],
        how="inner",
    )

    for (sample_id, method), group in merged.groupby(
        ["sample_id", "method"]
    ):
        group = group[group["cluster"].isin(clusters)].sort_values("cluster")
        if group["cluster"].nunique() != len(clusters):
            continue
        score = group["score"].to_numpy(dtype=float)
        truth = group[target_name].to_numpy(dtype=float)
        cluster_values = group["cluster"].to_numpy(dtype=int)
        selected_pos = int(np.nanargmax(score))
        oracle_pos = int(np.nanargmax(truth))
        selected = float(truth[selected_pos])
        oracle = float(truth[oracle_pos])
        true_order = np.argsort(-truth, kind="stable")
        selected_rank = int(
            np.where(true_order == selected_pos)[0][0]
        ) + 1
        rows.append(
            {
                "sample_id": int(sample_id),
                "method": str(method),
                "target": target_name,
                "selected_cluster": int(cluster_values[selected_pos]),
                "oracle_cluster": int(cluster_values[oracle_pos]),
                "selected_effect": selected,
                "oracle_effect": oracle,
                "oracle_fraction": selected / oracle if oracle > 0 else np.nan,
                "oracle_regret": oracle - selected,
                "random_expected_effect": float(np.mean(truth)),
                "top1": int(selected_pos == oracle_pos),
                "selected_true_rank": selected_rank,
                "spearman": spearman(score, truth),
            }
        )
    return pd.DataFrame(rows)


def bootstrap_method(
    group: pd.DataFrame,
    rng: np.random.Generator,
    draws: int,
) -> dict[str, Any]:
    n = len(group)
    index = rng.integers(0, n, size=(draws, n))
    metrics = {}
    for column in (
        "selected_effect",
        "oracle_fraction",
        "oracle_regret",
        "top1",
        "selected_true_rank",
        "spearman",
    ):
        values = group[column].to_numpy(dtype=float)
        boot = np.nanmean(values[index], axis=1)
        low, high = percentile_interval(boot)
        metrics[column] = float(np.nanmean(values))
        metrics[f"{column}_ci_low"] = low
        metrics[f"{column}_ci_high"] = high
    metrics["num_queries"] = n
    metrics["mean_random_expected_effect"] = float(
        group["random_expected_effect"].mean()
    )
    metrics["mean_oracle_effect"] = float(group["oracle_effect"].mean())
    return metrics


def bootstrap_pairs(
    per_query: pd.DataFrame,
    rng: np.random.Generator,
    draws: int,
) -> pd.DataFrame:
    rows = []
    for target_name, target_group in per_query.groupby("target"):
        methods = sorted(target_group["method"].unique())
        for first, second in itertools.combinations(methods, 2):
            a = target_group[target_group["method"] == first][
                ["sample_id", "selected_effect", "selected_cluster"]
            ].rename(
                columns={
                    "selected_effect": "effect_a",
                    "selected_cluster": "cluster_a",
                }
            )
            b = target_group[target_group["method"] == second][
                ["sample_id", "selected_effect", "selected_cluster"]
            ].rename(
                columns={
                    "selected_effect": "effect_b",
                    "selected_cluster": "cluster_b",
                }
            )
            pair = a.merge(b, on="sample_id", how="inner")
            if pair.empty:
                continue
            difference = (
                pair["effect_a"] - pair["effect_b"]
            ).to_numpy(dtype=float)
            n = len(difference)
            index = rng.integers(0, n, size=(draws, n))
            boot_mean = difference[index].mean(axis=1)
            boot_win = (difference[index] > 0).mean(axis=1)
            mean_low, mean_high = percentile_interval(boot_mean)
            win_low, win_high = percentile_interval(boot_win)

            disagree = pair["cluster_a"] != pair["cluster_b"]
            d_dis = difference[disagree.to_numpy()]
            rows.append(
                {
                    "target": target_name,
                    "method_a": first,
                    "method_b": second,
                    "num_paired_queries": n,
                    "num_selection_disagreements": int(disagree.sum()),
                    "mean_effect_difference_a_minus_b": float(
                        difference.mean()
                    ),
                    "mean_difference_ci_low": mean_low,
                    "mean_difference_ci_high": mean_high,
                    "a_larger_fraction": float((difference > 0).mean()),
                    "a_larger_fraction_ci_low": win_low,
                    "a_larger_fraction_ci_high": win_high,
                    "median_effect_difference_a_minus_b": float(
                        np.median(difference)
                    ),
                    "mean_difference_on_disagreements": (
                        float(d_dis.mean()) if len(d_dis) else np.nan
                    ),
                    "a_larger_fraction_on_disagreements": (
                        float((d_dis > 0).mean()) if len(d_dis) else np.nan
                    ),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rollout-root", type=Path, required=True)
    p.add_argument("--matched-cf-root", type=Path, required=True)
    p.add_argument("--self-cf-root", type=Path, default=None)
    p.add_argument("--gradient-root", type=Path, required=True)
    p.add_argument("--static-scores-csv", type=Path, default=None)
    p.add_argument("--clusters", default="0,1,2,3,4,5,6,7,8,9")
    p.add_argument("--bootstrap-draws", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20260802)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    clusters = [
        int(x.strip()) for x in args.clusters.split(",") if x.strip()
    ]
    rollout = discover_rollouts(args.rollout_root, clusters)
    score_frames = [
        discover_matched_cf(args.matched_cf_root, clusters),
        discover_gradients(args.gradient_root, clusters),
    ]
    if args.self_cf_root is not None:
        self_cf_paths = sorted(
            args.self_cf_root.rglob("self_consistent_cf_metrics.csv")
        )
        if self_cf_paths:
            score_frames.append(discover_self_cf(args.self_cf_root, clusters))
        else:
            print(
                "WARNING: no self_consistent_cf_metrics.csv found under "
                f"{args.self_cf_root}; continuing without self-consistent CF."
            )
    if args.static_scores_csv is not None:
        static = pd.read_csv(args.static_scores_csv)
        required = {"sample_id", "cluster", "method", "score"}
        if not required.issubset(static.columns):
            raise KeyError(
                f"Static score CSV needs {sorted(required)}."
            )
        score_frames.append(static[list(required)])

    scores = pd.concat(score_frames, ignore_index=True)
    scores["sample_id"] = scores["sample_id"].astype(int)
    scores["cluster"] = scores["cluster"].astype(int)
    scores = scores.drop_duplicates(
        ["sample_id", "cluster", "method"], keep="last"
    )

    targets = ["endpoint_latent_rms", "path_latent_rms_auc"]
    per_query = pd.concat(
        [
            method_query_metrics(scores, rollout, clusters, target)
            for target in targets
        ],
        ignore_index=True,
    )

    rng = np.random.default_rng(args.seed)
    summary_rows = []
    for (target_name, method), group in per_query.groupby(
        ["target", "method"]
    ):
        row = {"target": target_name, "method": method}
        row.update(
            bootstrap_method(
                group.reset_index(drop=True),
                rng,
                args.bootstrap_draws,
            )
        )
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    pairwise = bootstrap_pairs(
        per_query, rng, args.bootstrap_draws
    )

    rollout.to_csv(
        args.output_dir / "rollout_cluster_metrics_merged.csv",
        index=False,
    )
    scores.to_csv(
        args.output_dir / "all_attribution_scores_long.csv",
        index=False,
    )
    per_query.to_csv(
        args.output_dir / "method_metrics_per_query.csv",
        index=False,
    )
    summary.to_csv(
        args.output_dir / "method_summary_bootstrap.csv",
        index=False,
    )
    pairwise.to_csv(
        args.output_dir / "pairwise_selected_effect_bootstrap.csv",
        index=False,
    )

    manifest = {
        "clusters": clusters,
        "bootstrap_draws": args.bootstrap_draws,
        "bootstrap_unit": "query/noise row",
        "conditional_on": (
            "the same fixed full and ten leave-one-cluster-out model bank"
        ),
        "num_rollout_queries": int(rollout["sample_id"].nunique()),
        "methods": sorted(scores["method"].unique().tolist()),
    }
    (args.output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )

    print("\nMethod summary:")
    print(summary.to_string(index=False))
    print("\nPairwise selected-effect intervals:")
    print(pairwise.to_string(index=False))


if __name__ == "__main__":
    main()
