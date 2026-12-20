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
    raise ValueError(f"Unsupported metric: {metric}")


def align_records(baseline: list[dict], candidate: list[dict]) -> list[tuple[dict, dict]]:
    left = {record["patient_id"]: record for record in baseline}
    right = {record["patient_id"]: record for record in candidate}
    if len(left) != len(baseline) or len(right) != len(candidate):
        raise ValueError("Duplicate patient_id in prediction records")
    if left.keys() != right.keys():
        raise ValueError("Prediction files do not contain identical patient IDs")
    pairs = []
    for patient_id in sorted(left):
        a, b = left[patient_id], right[patient_id]
        if a["label"] != b["label"]:
            raise ValueError(f"Label mismatch for patient {patient_id}")
        pairs.append((a, b))
    return pairs


def paired_patient_bootstrap(
    baseline: list[dict], candidate: list[dict], metric: str,
    iterations: int = 10_000, seed: int = 3407,
) -> dict:
    pairs = align_records(baseline, candidate)
    labels = np.asarray([a["label"] for a, _ in pairs], dtype=np.int64)
    baseline_probability = np.asarray([a["probability"] for a, _ in pairs])
    candidate_probability = np.asarray([b["probability"] for _, b in pairs])
    strata: dict[int, list[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        strata[int(label)].append(index)
    rng = np.random.default_rng(seed)
    deltas = np.empty(iterations, dtype=np.float64)
    stratum_indices = [np.asarray(indices, dtype=np.int64) for indices in strata.values()]
    for iteration in range(iterations):
        sampled = np.concatenate(
            [rng.choice(indices, size=len(indices), replace=True) for indices in stratum_indices]
        )
        deltas[iteration] = metric_value(
            metric, labels[sampled], candidate_probability[sampled]
        ) - metric_value(metric, labels[sampled], baseline_probability[sampled])
    baseline_value = metric_value(metric, labels, baseline_probability)
    candidate_value = metric_value(metric, labels, candidate_probability)
    return {
        "metric": metric, "n": len(pairs), "strata": len(strata),
        "iterations": iterations, "seed": seed,
        "baseline": baseline_value, "candidate": candidate_value,
        "observed_delta": candidate_value - baseline_value,
        "delta_ci_95": np.quantile(deltas, [0.025, 0.975]).tolist(),
        "bootstrap_probability_delta_gt_0": float(np.mean(deltas > 0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--cohort", default="cptac_external")
    parser.add_argument("--policy", default="spatial_window_128")
    parser.add_argument("--metric", choices=("auroc", "balanced_accuracy"), required=True)
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
    result = paired_patient_bootstrap(
        baseline["cohorts"][args.cohort][args.policy]["patient_records"],
        candidate["cohorts"][args.cohort][args.policy]["patient_records"],
        args.metric, args.iterations, args.seed,
    )
    result.update({
        "baseline_file": str(args.baseline), "candidate_file": str(args.candidate),
        "cohort": args.cohort, "policy": args.policy,
        "stratification": "patient_label",
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
