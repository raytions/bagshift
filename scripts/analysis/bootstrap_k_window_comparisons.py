#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parents[2]
SEEDS = (3407, 2027, 17)
KS = (1, 2, 5, 10, 20)
COMPARISONS = {
    "spatial_union_minus_spatial_average": ("ensemble_spatial", "union_spatial"),
    "spatial_union_minus_cardinality_random": ("cardinality_random", "union_spatial"),
    "spatial_union_minus_budget_union": ("union_budget", "union_spatial"),
}


def records(data: dict, task: str, k: int, strategy: str) -> list[dict]:
    result = data["results"]
    key = str(k)
    if task == "panda":
        if strategy == "ensemble_spatial":
            return result["ensemble"][key]["spatial"]["records"]
        if strategy == "union_spatial":
            return result["union"][key]["spatial"]["records"]
        if strategy == "union_budget":
            return result["union"][key]["budget"]["records"]
        if strategy == "cardinality_random":
            return result["cardinality_matched_random"][key]["records"]
    else:
        if strategy == "ensemble_spatial":
            return result["ensemble"][key]["spatial"]["patient_records"]
        if strategy == "union_spatial":
            return result["union"][key]["spatial"]["patient_records"]
        if strategy == "union_budget":
            return result["union"][key]["budget"]["patient_records"]
        if strategy == "cardinality_random":
            return result["cardinality_matched_random"][key]["patient_records"]
    raise ValueError((task, strategy))


def metric(task: str, name: str, labels: np.ndarray, probabilities: np.ndarray) -> float:
    predictions = probabilities.argmax(axis=1) if task == "panda" else (probabilities >= 0.5)
    if task == "panda":
        if name == "qwk":
            classes = 6
            confusion = np.bincount(
                labels * classes + predictions.astype(int), minlength=classes * classes
            ).reshape(classes, classes)
            observed = confusion / confusion.sum()
            expected = np.outer(confusion.sum(axis=1), confusion.sum(axis=0))
            expected = expected / expected.sum()
            indices = np.arange(classes)
            weights = ((indices[:, None] - indices[None, :]) / (classes - 1)) ** 2
            denominator = float((weights * expected).sum())
            return float(1 - (weights * observed).sum() / denominator)
        if name == "balanced_accuracy":
            return float(np.mean([
                np.mean(predictions[labels == label] == label) for label in np.unique(labels)
            ]))
    else:
        if name == "auroc":
            ranks = rankdata(probabilities, method="average")
            positive = labels == 1
            n_positive, n_negative = int(positive.sum()), int((~positive).sum())
            return float(
                (ranks[positive].sum() - n_positive * (n_positive + 1) / 2)
                / (n_positive * n_negative)
            )
        if name == "balanced_accuracy":
            return float(np.mean([
                np.mean(predictions[labels == label] == label) for label in (0, 1)
            ]))
    raise ValueError((task, name))


def one_seed(
    left: list[dict], right: list[dict], task: str, metric_name: str,
    iterations: int, seed: int,
) -> dict:
    id_key = "slide_id" if task == "panda" else "patient_id"
    left_map = {str(row[id_key]): row for row in left}
    right_map = {str(row[id_key]): row for row in right}
    if left_map.keys() != right_map.keys():
        raise ValueError("unaligned records")
    ids = sorted(left_map)
    labels = np.asarray([left_map[key]["label"] for key in ids], dtype=int)
    if task == "panda":
        left_prob = np.asarray([left_map[key]["probabilities"] for key in ids])
        right_prob = np.asarray([right_map[key]["probabilities"] for key in ids])
        strata: dict[tuple[int, int], list[int]] = defaultdict(list)
        for index, key in enumerate(ids):
            strata[(int(left_map[key]["provider"]), int(labels[index]))].append(index)
    else:
        left_prob = np.asarray([left_map[key]["probability"] for key in ids])
        right_prob = np.asarray([right_map[key]["probability"] for key in ids])
        strata = defaultdict(list)
        for index, label in enumerate(labels):
            strata[(0, int(label))].append(index)
    np.arange(len(ids))
    observed = metric(task, metric_name, labels, right_prob) - metric(
        task, metric_name, labels, left_prob
    )
    rng = np.random.default_rng(seed)
    draws = np.empty(iterations)
    arrays = [np.asarray(value) for value in strata.values()]
    for iteration in range(iterations):
        sample = np.concatenate([
            rng.choice(indices, len(indices), replace=True) for indices in arrays
        ])
        draws[iteration] = metric(task, metric_name, labels[sample], right_prob[sample]) - metric(
            task, metric_name, labels[sample], left_prob[sample]
        )
    return {
        "n": len(ids), "observed_delta": observed,
        "delta_ci_95": np.quantile(draws, [0.025, 0.975]).tolist(),
        "bootstrap_probability_delta_gt_0": float(np.mean(draws > 0)),
        "draws": draws,
    }


def shared_case_seed_average_bootstrap(
    left_by_seed: list[list[dict]], right_by_seed: list[list[dict]],
    task: str, metric_name: str, iterations: int, seed: int,
) -> np.ndarray:
    id_key = "slide_id" if task == "panda" else "patient_id"
    left_maps = [{str(row[id_key]): row for row in rows} for rows in left_by_seed]
    right_maps = [{str(row[id_key]): row for row in rows} for rows in right_by_seed]
    ids = sorted(left_maps[0])
    if any(set(mapping) != set(ids) for mapping in [*left_maps, *right_maps]):
        raise ValueError("unaligned records across fitted seeds")
    labels = np.asarray([left_maps[0][key]["label"] for key in ids], dtype=int)
    if task == "panda":
        left_prob = [np.asarray([mapping[key]["probabilities"] for key in ids]) for mapping in left_maps]
        right_prob = [np.asarray([mapping[key]["probabilities"] for key in ids]) for mapping in right_maps]
        strata: dict[tuple[int, int], list[int]] = defaultdict(list)
        for index, key in enumerate(ids):
            strata[(int(left_maps[0][key]["provider"]), int(labels[index]))].append(index)
    else:
        left_prob = [np.asarray([mapping[key]["probability"] for key in ids]) for mapping in left_maps]
        right_prob = [np.asarray([mapping[key]["probability"] for key in ids]) for mapping in right_maps]
        strata = defaultdict(list)
        for index, label in enumerate(labels):
            strata[(0, int(label))].append(index)
    arrays = [np.asarray(value) for value in strata.values()]
    rng = np.random.default_rng(seed)
    draws = np.empty(iterations)
    for iteration in range(iterations):
        sample = np.concatenate([
            rng.choice(indices, len(indices), replace=True) for indices in arrays
        ])
        deltas = [
            metric(task, metric_name, labels[sample], right[sample])
            - metric(task, metric_name, labels[sample], left[sample])
            for left, right in zip(left_prob, right_prob, strict=True)
        ]
        draws[iteration] = float(np.mean(deltas))
    return draws


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--ks", type=int, nargs="+", default=KS)
    parser.add_argument("--primary-only", action="store_true")
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "artifacts/results/k_window_paired_bootstrap.json",
    )
    args = parser.parse_args()
    raw = {
        task: {
            seed: json.loads(
                (ROOT / f"artifacts/results/{task}/k_ensemble_v2_s{seed}.json").read_text()
            )
            for seed in SEEDS
        }
        for task in ("panda", "nsclc")
    }
    output = {
        "definition": "candidate metric minus baseline metric; positive favors the candidate",
        "bootstrap": "provider-by-grade for PANDA and label-stratified patient bootstrap for CPTAC; seed-average CI conditions on the three fitted models",
        "iterations": args.iterations, "seeds": list(SEEDS), "results": {},
    }
    task_metrics = (
        ("panda", ("qwk",) if args.primary_only else ("qwk", "balanced_accuracy")),
        ("nsclc", ("auroc",) if args.primary_only else ("auroc", "balanced_accuracy")),
    )
    for task, metrics in task_metrics:
        output["results"][task] = {}
        for k in args.ks:
            output["results"][task][str(k)] = {}
            for comparison, (baseline, candidate) in COMPARISONS.items():
                output["results"][task][str(k)][comparison] = {}
                for metric_name in metrics:
                    seed_results = []
                    left_records = []
                    right_records = []
                    for seed in SEEDS:
                        left = records(raw[task][seed], task, k, baseline)
                        right = records(raw[task][seed], task, k, candidate)
                        result = one_seed(
                            left, right,
                            task, metric_name, args.iterations, seed + 100 * k,
                        )
                        result.pop("draws")
                        left_records.append(left)
                        right_records.append(right)
                        result["seed"] = seed
                        seed_results.append(result)
                    mean_draws = shared_case_seed_average_bootstrap(
                        left_records, right_records, task, metric_name,
                        args.iterations, 9000 + 100 * k,
                    )
                    output["results"][task][str(k)][comparison][metric_name] = {
                        "per_seed": seed_results,
                        "mean_observed_delta": float(np.mean([
                            result["observed_delta"] for result in seed_results
                        ])),
                        "seed_average_conditional_ci_95": np.quantile(
                            mean_draws, [0.025, 0.975]
                        ).tolist(),
                        "bootstrap_probability_mean_delta_gt_0": float(np.mean(mean_draws > 0)),
                    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
