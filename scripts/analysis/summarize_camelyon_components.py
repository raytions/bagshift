#!/usr/bin/env python3
"""Summarize the complete CAMELYON16 tissue-component selector curve."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[2]


def metrics(group: pd.DataFrame) -> pd.Series:
    labels = group.label.to_numpy()
    probabilities = group.probability.to_numpy()
    return pd.Series({
        "auroc": roc_auc_score(labels, probabilities),
        "auprc": average_precision_score(labels, probabilities),
        "balanced_accuracy": balanced_accuracy_score(labels, probabilities >= 0.5),
    })


def stratified_sample(labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return np.concatenate([
        rng.choice(index, len(index), replace=True)
        for value in np.unique(labels)
        for index in [np.flatnonzero(labels == value)]
    ])


def metric_value(labels: np.ndarray, probabilities: np.ndarray, name: str) -> float:
    if name == "auroc":
        return float(roc_auc_score(labels, probabilities))
    if name == "auprc":
        return float(average_precision_score(labels, probabilities))
    if name == "balanced_accuracy":
        return float(balanced_accuracy_score(labels, probabilities >= 0.5))
    raise ValueError(name)


def paired_bootstrap(labels, component, random, name, iterations, rng):
    if len(np.unique(labels)) < 2:
        raise ValueError("paired bootstrap requires both label classes")
    observed = metric_value(labels, component, name) - metric_value(labels, random, name)
    draws = np.empty(iterations)
    for iteration in range(iterations):
        index = stratified_sample(labels, rng)
        draws[iteration] = (
            metric_value(labels[index], component[index], name)
            - metric_value(labels[index], random[index], name)
        )
    return {
        "component_minus_matched_random": observed,
        "ci_95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "bootstrap_probability_gt_0": float((draws > 0).mean()),
        "iterations": iterations,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--records",
        default=ROOT / "artifacts/results/camelyon16/components/slide_records.csv",
        type=Path,
    )
    parser.add_argument("--bootstrap-iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    output_dir = args.output_dir or args.records.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.records, dtype={"slide_id": str})
    # Official normal slides have no tumour stage; retain them in grouped analyses.
    frame["stage"] = frame["stage"].fillna("Normal")

    deterministic = frame[frame.draw == -1]
    random = frame[frame.policy == "component_matched_random"]
    deterministic_metrics = deterministic.groupby(
        ["policy", "components", "seed"], group_keys=False
    ).apply(metrics, include_groups=False).reset_index()
    random_metrics = random.groupby(
        ["policy", "components", "seed", "draw"], group_keys=False
    ).apply(metrics, include_groups=False).reset_index()
    metric_rows = pd.concat([deterministic_metrics, random_metrics], ignore_index=True)
    metric_rows.to_csv(output_dir / "metrics_by_seed_draw.csv", index=False)

    curve_rows = []
    seed_differences = []
    for count in sorted(frame.loc[frame.components > 0, "components"].unique()):
        component_seed = deterministic_metrics[
            (deterministic_metrics.policy == "tissue_components")
            & (deterministic_metrics.components == count)
        ].set_index("seed")
        random_seed = random_metrics[
            random_metrics.components == count
        ].groupby("seed")[["auroc", "auprc", "balanced_accuracy"]].mean()
        for policy, values in (
            ("tissue_components", component_seed),
            ("component_matched_random", random_seed),
        ):
            row = {"components": int(count), "policy": policy}
            for name in ("auroc", "auprc", "balanced_accuracy"):
                row[f"{name}_mean"] = float(values[name].mean())
                row[f"{name}_sd_across_seeds"] = float(values[name].std(ddof=1))
            curve_rows.append(row)
        for name in ("auroc", "auprc", "balanced_accuracy"):
            differences = component_seed[name] - random_seed[name]
            seed_differences.append({
                "components": int(count),
                "metric": name,
                "mean": float(differences.mean()),
                "sd": float(differences.std(ddof=1)),
                "positive_seeds": int((differences > 0).sum()),
                "n_seeds": int(len(differences)),
            })
    pd.DataFrame(curve_rows).to_csv(output_dir / "component_curve.csv", index=False)
    pd.DataFrame(seed_differences).to_csv(output_dir / "paired_seed_differences.csv", index=False)

    averaged = frame.groupby(
        ["policy", "components", "slide_id", "label", "stage"], as_index=False
    ).agg(probability=("probability", "mean"))
    bootstrap = {}
    rng = np.random.default_rng(args.seed)
    for count in sorted(frame.loc[frame.components > 0, "components"].unique()):
        subset = averaged[averaged.components == count]
        pivot = subset.pivot(
            index=["slide_id", "label"], columns="policy", values="probability"
        ).dropna()
        labels = pivot.index.get_level_values("label").to_numpy()
        bootstrap[str(int(count))] = {
            name: paired_bootstrap(
                labels,
                pivot.tissue_components.to_numpy(),
                pivot.component_matched_random.to_numpy(),
                name,
                args.bootstrap_iterations,
                rng,
            )
            for name in ("auroc", "auprc", "balanced_accuracy")
        }

    # Selection and lesion retention do not depend on model seed. Remove model
    # duplicates before counting selector observations.
    evidence_frame = frame.drop_duplicates(
        ["policy", "components", "draw", "slide_id"]
    ).copy()
    evidence_frame["retains_any_tumor"] = evidence_frame.selected_tumor_patches > 0
    denominator = evidence_frame.reference_tumor_fraction_sum.replace(0, np.nan)
    evidence_frame["tumor_fraction_retained"] = (
        evidence_frame.selected_tumor_fraction_sum / denominator
    )
    evidence = evidence_frame[
        (evidence_frame.label == 1) & (evidence_frame.components > 0)
    ].groupby(["policy", "components", "stage"], as_index=False).agg(
        n_observations=("slide_id", "size"),
        unique_slides=("slide_id", "nunique"),
        any_tumor_retention_rate=("retains_any_tumor", "mean"),
        mean_tumor_fraction_retained=("tumor_fraction_retained", "mean"),
    )
    evidence.to_csv(output_dir / "lesion_retention.csv", index=False)
    cardinality = frame[frame.components > 0].groupby(
        ["policy", "components"], as_index=False
    ).agg(
        median_selected_fraction=("selected_fraction", "median"),
        mean_selected_fraction=("selected_fraction", "mean"),
        min_selected_fraction=("selected_fraction", "min"),
        max_selected_fraction=("selected_fraction", "max"),
    )
    cardinality.to_csv(output_dir / "cardinality.csv", index=False)

    summary = {
        "status": "post_hoc_exploratory",
        "estimand": "component selector minus exact-cardinality random selection",
        "aggregation": (
            "Metrics are averaged over draws within each model seed before paired seed "
            "differences; slide bootstrap compares predictions averaged over seeds and draws."
        ),
        "paired_bootstrap": bootstrap,
        "files": {
            "curve": "component_curve.csv",
            "paired_seed_differences": "paired_seed_differences.csv",
            "lesion_retention": "lesion_retention.csv",
            "cardinality": "cardinality.csv",
            "metrics": "metrics_by_seed_draw.csv",
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
