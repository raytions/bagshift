#!/usr/bin/env python3
"""Probability-level diagnostics for prediction averaging versus patch union.

This script consumes only saved per-case predictions.  It complements the
decision-level QWK/balanced-accuracy results with ranking and proper-scoring
metrics, so aggregation-order effects are not attributed to a fixed decision
threshold alone.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean, stdev


ROOT = Path(__file__).resolve().parents[2]
PANDA_SEEDS = (3407, 2027, 17)
CAMELYON_SEEDS = (3407, 2027, 17, 101, 911)
KS = (5, 20)
EPS = 1e-12


def sample_stats(values: list[float]) -> dict[str, object]:
    return {
        "values": values,
        "mean": mean(values),
        "sample_sd": stdev(values) if len(values) > 1 else 0.0,
    }


def average_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and values[order[stop]] == values[order[start]]:
            stop += 1
        rank = (start + 1 + stop) / 2.0
        for index in order[start:stop]:
            ranks[index] = rank
        start = stop
    return ranks


def pearson(left: list[float], right: list[float]) -> float:
    left_mean, right_mean = mean(left), mean(right)
    numerator = sum((x - left_mean) * (y - right_mean) for x, y in zip(left, right))
    left_scale = math.sqrt(sum((x - left_mean) ** 2 for x in left))
    right_scale = math.sqrt(sum((y - right_mean) ** 2 for y in right))
    return numerator / (left_scale * right_scale)


def spearman(labels: list[int], scores: list[float]) -> float:
    return pearson(average_ranks([float(x) for x in labels]), average_ranks(scores))


def binary_auc(labels: list[int], scores: list[float]) -> float:
    ranks = average_ranks(scores)
    positives = sum(labels)
    negatives = len(labels) - positives
    positive_rank_sum = sum(rank for rank, label in zip(ranks, labels) if label == 1)
    return (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def multiclass_auc(labels: list[int], probabilities: list[list[float]]) -> float:
    class_count = len(probabilities[0])
    values = []
    for class_index in range(class_count):
        binary_labels = [int(label == class_index) for label in labels]
        if 0 < sum(binary_labels) < len(binary_labels):
            values.append(binary_auc(binary_labels, [row[class_index] for row in probabilities]))
    return mean(values)


def multiclass_scores(labels: list[int], probabilities: list[list[float]]) -> dict[str, float]:
    class_count = len(probabilities[0])
    expected = [sum(index * probability for index, probability in enumerate(row)) for row in probabilities]
    log_loss = -mean(math.log(max(row[label], EPS)) for label, row in zip(labels, probabilities))
    brier = mean(
        sum((probability - float(index == label)) ** 2 for index, probability in enumerate(row))
        for label, row in zip(labels, probabilities)
    )
    ranked_probability_score = mean(
        sum(
            (sum(row[: index + 1]) - float(label <= index)) ** 2
            for index in range(class_count - 1)
        )
        / (class_count - 1)
        for label, row in zip(labels, probabilities)
    )
    return {
        "expected_grade_spearman": spearman(labels, expected),
        "macro_ovr_auroc": multiclass_auc(labels, probabilities),
        "log_loss": log_loss,
        "multiclass_brier": brier,
        "ranked_probability_score": ranked_probability_score,
    }


def binary_scores(labels: list[int], probabilities: list[float]) -> dict[str, float]:
    predictions = [int(probability >= 0.5) for probability in probabilities]
    positives = sum(labels)
    negatives = len(labels) - positives
    true_positives = sum(label == prediction == 1 for label, prediction in zip(labels, predictions))
    true_negatives = sum(label == prediction == 0 for label, prediction in zip(labels, predictions))
    return {
        "auroc": binary_auc(labels, probabilities),
        "log_loss": -mean(
            label * math.log(max(probability, EPS))
            + (1 - label) * math.log(max(1 - probability, EPS))
            for label, probability in zip(labels, probabilities)
        ),
        "brier": mean((probability - label) ** 2 for label, probability in zip(labels, probabilities)),
        "predicted_positive_rate": mean(predictions),
        "sensitivity": true_positives / positives,
        "specificity": true_negatives / negatives,
    }


def aligned_panda_records(data: dict, k: int, method: str) -> tuple[list[int], list[list[float]]]:
    branch = data["results"]["ensemble" if method == "prediction_average" else "union"]
    rows = branch[str(k)]["spatial"]["records"]
    return [int(row["label"]) for row in rows], [row["probabilities"] for row in rows]


def aligned_camelyon_records(data: dict, k: int, method: str) -> tuple[list[int], list[float]]:
    rows = data[method][str(k)]["records"]
    return [int(row["label"]) for row in rows], [float(row["probability"]) for row in rows]


def summarize_task(raw: dict[int, dict], task: str, k: int) -> dict[str, object]:
    methods = ("prediction_average", "union_before_mil")
    per_method: dict[str, dict[str, dict[str, object]]] = {}
    seed_metrics: dict[str, dict[int, dict[str, float]]] = {method: {} for method in methods}
    for method in methods:
        for seed, data in raw.items():
            if task == "panda":
                labels, probabilities = aligned_panda_records(data, k, method)
                seed_metrics[method][seed] = multiclass_scores(labels, probabilities)
            else:
                labels, probabilities = aligned_camelyon_records(data, k, method)
                seed_metrics[method][seed] = binary_scores(labels, probabilities)
        metric_names = next(iter(seed_metrics[method].values())).keys()
        per_method[method] = {
            metric: sample_stats([seed_metrics[method][seed][metric] for seed in raw])
            for metric in metric_names
        }
    differences = {
        metric: sample_stats([
            seed_metrics["union_before_mil"][seed][metric]
            - seed_metrics["prediction_average"][seed][metric]
            for seed in raw
        ])
        for metric in seed_metrics["prediction_average"][next(iter(raw))]
    }
    return {"methods": per_method, "union_minus_prediction_average": differences}


def main() -> None:
    panda = {
        seed: json.loads((ROOT / f"artifacts/results/panda/k_ensemble_v2_s{seed}.json").read_text())
        for seed in PANDA_SEEDS
    }
    camelyon = {
        seed: json.loads((ROOT / f"artifacts/results/camelyon16/k_window_s{seed}.json").read_text())
        for seed in CAMELYON_SEEDS
    }
    output = {
        "definition": "Probability-level diagnostics from saved per-case predictions; no model was retrained.",
        "interpretation": {
            "higher_is_better": ["expected_grade_spearman", "macro_ovr_auroc", "auroc", "sensitivity", "specificity"],
            "lower_is_better": ["log_loss", "multiclass_brier", "ranked_probability_score", "brier"],
        },
        "panda": {str(k): summarize_task(panda, "panda", k) for k in KS},
        "camelyon16": {str(k): summarize_task(camelyon, "camelyon16", k) for k in KS},
    }
    destination = ROOT / "artifacts/results/aggregation_probability_quality.json"
    destination.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
