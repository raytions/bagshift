#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


def metric_value(metric: str, labels: np.ndarray, probabilities: np.ndarray) -> float:
    if metric == "auroc":
        return float(roc_auc_score(labels, probabilities))
    if metric == "balanced_accuracy":
        return float(balanced_accuracy_score(labels, probabilities >= 0.5))
    raise ValueError(metric)


def records(data: dict, policy: str) -> dict[str, dict]:
    rows = data["cohorts"]["cptac_external"][policy]["patient_records"]
    result = {str(row["patient_id"]): row for row in rows}
    if len(result) != len(rows):
        raise ValueError("duplicate patient_id")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--metric", choices=("auroc", "balanced_accuracy"), required=True)
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
    sources = {
        "baseline_full": records(baseline, "full"),
        "baseline_spatial": records(baseline, "spatial_window_128"),
        "candidate_full": records(candidate, "full"),
        "candidate_spatial": records(candidate, "spatial_window_128"),
    }
    ids = set(sources["baseline_full"])
    if any(set(source) != ids for source in sources.values()):
        raise ValueError("prediction files do not contain identical patient IDs")
    patient_ids = sorted(ids)
    labels = np.asarray([sources["baseline_full"][pid]["label"] for pid in patient_ids])
    for pid, label in zip(patient_ids, labels, strict=True):
        if any(source[pid]["label"] != label for source in sources.values()):
            raise ValueError(f"label mismatch for {pid}")
    probabilities = {
        name: np.asarray([source[pid]["probability"] for pid in patient_ids])
        for name, source in sources.items()
    }
    def degradation(prefix: str, sample: np.ndarray) -> float:
        return metric_value(args.metric, labels[sample], probabilities[f"{prefix}_full"][sample]) - metric_value(
            args.metric, labels[sample], probabilities[f"{prefix}_spatial"][sample]
        )
    full_sample = np.arange(len(labels))
    observed_baseline = degradation("baseline", full_sample)
    observed_candidate = degradation("candidate", full_sample)
    strata: dict[int, list[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        strata[int(label)].append(index)
    strata_arrays = [np.asarray(value) for value in strata.values()]
    rng = np.random.default_rng(args.seed)
    differences = np.empty(args.iterations)
    for iteration in range(args.iterations):
        sample = np.concatenate([
            rng.choice(indices, size=len(indices), replace=True) for indices in strata_arrays
        ])
        differences[iteration] = degradation("candidate", sample) - degradation("baseline", sample)
    result = {
        "metric": args.metric,
        "n": len(labels),
        "iterations": args.iterations,
        "seed": args.seed,
        "baseline_file": str(args.baseline),
        "candidate_file": str(args.candidate),
        "baseline_degradation": observed_baseline,
        "candidate_degradation": observed_candidate,
        "candidate_minus_baseline_degradation": observed_candidate - observed_baseline,
        "difference_ci_95": np.quantile(differences, [0.025, 0.975]).tolist(),
        "bootstrap_probability_candidate_worse": float(np.mean(differences > 0)),
        "stratification": "patient_label",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
