#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score


def metric_value(metric: str, labels: np.ndarray, predictions: np.ndarray) -> float:
    if metric == "qwk":
        return float(cohen_kappa_score(labels, predictions, weights="quadratic"))
    if metric == "balanced_accuracy":
        return float(balanced_accuracy_score(labels, predictions))
    raise ValueError(f"Unsupported metric: {metric}")


def align_records(baseline: list[dict], candidate: list[dict]) -> list[tuple[dict, dict]]:
    left = {record["slide_id"]: record for record in baseline}
    right = {record["slide_id"]: record for record in candidate}
    if len(left) != len(baseline) or len(right) != len(candidate):
        raise ValueError("Duplicate slide_id in prediction records")
    if left.keys() != right.keys():
        raise ValueError("Prediction files do not contain identical slide IDs")
    pairs = []
    for slide_id in sorted(left):
        a, b = left[slide_id], right[slide_id]
        if (a["label"], a["provider"]) != (b["label"], b["provider"]):
            raise ValueError(f"Label/provider mismatch for slide {slide_id}")
        pairs.append((a, b))
    return pairs


def paired_stratified_bootstrap(
    baseline: list[dict], candidate: list[dict], metric: str,
    iterations: int = 10_000, seed: int = 3407,
) -> dict:
    pairs = align_records(baseline, candidate)
    labels = np.asarray([a["label"] for a, _ in pairs], dtype=np.int64)
    baseline_predictions = np.asarray([a["prediction"] for a, _ in pairs], dtype=np.int64)
    candidate_predictions = np.asarray([b["prediction"] for _, b in pairs], dtype=np.int64)
    strata: dict[tuple[str, int], list[int]] = defaultdict(list)
    for index, (record, _) in enumerate(pairs):
        strata[(record["provider"], int(record["label"]))].append(index)
    rng = np.random.default_rng(seed)
    deltas = np.empty(iterations, dtype=np.float64)
    stratum_indices = [np.asarray(indices, dtype=np.int64) for indices in strata.values()]
    for iteration in range(iterations):
        sampled = np.concatenate(
            [rng.choice(indices, size=len(indices), replace=True) for indices in stratum_indices]
        )
        deltas[iteration] = metric_value(
            metric, labels[sampled], candidate_predictions[sampled]
        ) - metric_value(metric, labels[sampled], baseline_predictions[sampled])
    baseline_value = metric_value(metric, labels, baseline_predictions)
    candidate_value = metric_value(metric, labels, candidate_predictions)
    return {
        "metric": metric,
        "n": len(pairs),
        "strata": len(strata),
        "iterations": iterations,
        "seed": seed,
        "baseline": baseline_value,
        "candidate": candidate_value,
        "observed_delta": candidate_value - baseline_value,
        "delta_ci_95": np.quantile(deltas, [0.025, 0.975]).tolist(),
        "bootstrap_probability_delta_gt_0": float(np.mean(deltas > 0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--metric", choices=("qwk", "balanced_accuracy"), required=True)
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
    result = paired_stratified_bootstrap(
        baseline["policies"][args.policy]["records"],
        candidate["policies"][args.policy]["records"],
        args.metric, args.iterations, args.seed,
    )
    result.update({
        "baseline_file": str(args.baseline),
        "candidate_file": str(args.candidate),
        "policy": args.policy,
        "stratification": "provider_x_label",
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
