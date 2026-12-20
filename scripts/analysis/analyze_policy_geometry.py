#!/usr/bin/env python3
"""Analyze equal-cardinality policy effects without mixing prediction scales."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


SEEDS = (3407, 2027, 17)
POLICIES = ("random_budget_128", "spatial_window_128")
PANDA_FILES = {
    "Attention": "attention_s{seed}_records.json",
    "CLAM-SB": "clam_s{seed}.json",
    "CLAM-SB + views": "clam_views_s{seed}.json",
    "DSMIL": "dsmil_s{seed}.json",
    "DSMIL + views": "dsmil_views_s{seed}.json",
    "TransMIL": "transmil_s{seed}.json",
    "TransMIL + views": "transmil_views_s{seed}.json",
    "Attention + views + CVaR + EMA": "v2_s{seed}_records.json",
}
NSCLC_FILES = {
    "Attention": "attention_s{seed}_records.json",
    "CLAM-SB + views": "clam_views_s{seed}.json",
    "DSMIL + views": "dsmil_views_s{seed}.json",
    "TransMIL + views": "transmil_views_s{seed}_records.json",
    "Attention + views + CVaR + EMA": "v2_s{seed}_records.json",
}


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def keyed(rows: list[dict], key: str) -> dict[str, dict]:
    result = {str(row[key]): row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"duplicate {key}")
    return result


def bootstrap_mean(values: np.ndarray, iterations: int, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    estimates = np.empty(iterations, dtype=float)
    for index in range(iterations):
        estimates[index] = values[rng.integers(0, len(values), len(values))].mean()
    return np.quantile(estimates, [0.025, 0.975]).tolist()


def summarize(values: np.ndarray) -> dict:
    return {
        "mean": float(values.mean()),
        "sample_sd": float(values.std(ddof=1)),
        "mean_absolute": float(np.abs(values).mean()),
    }


def panda_seed(path: Path, iterations: int, seed: int) -> dict:
    policies = read(path)["policies"]
    full = keyed(policies["full"]["records"], "slide_id")
    output: dict[str, dict] = {}
    for policy_index, policy in enumerate(POLICIES):
        stressed = keyed(policies[policy]["records"], "slide_id")
        if full.keys() != stressed.keys():
            raise ValueError(f"unaligned PANDA records in {path}: {policy}")
        by_grade: dict[str, dict] = {}
        for grade in range(6):
            soft, hard, error, transitions = [], [], [], Counter()
            for slide_id, base in full.items():
                if int(base["label"]) != grade:
                    continue
                shifted = stressed[slide_id]
                if shifted["label"] != base["label"] or shifted["provider"] != base["provider"]:
                    raise ValueError(f"PANDA metadata mismatch: {slide_id}")
                full_soft = float(np.dot(np.arange(6), base["probabilities"]))
                shifted_soft = float(np.dot(np.arange(6), shifted["probabilities"]))
                full_hard = int(base["prediction"])
                shifted_hard = int(shifted["prediction"])
                soft.append(shifted_soft - full_soft)
                hard.append(shifted_hard - full_hard)
                error.append(abs(shifted_hard - grade) - abs(full_hard - grade))
                transitions[f"{full_hard}->{shifted_hard}"] += 1
            soft_values = np.asarray(soft, dtype=float)
            hard_values = np.asarray(hard, dtype=float)
            error_values = np.asarray(error, dtype=float)
            by_grade[str(grade)] = {
                "n": len(soft),
                "soft_expected_grade_shift": {
                    **summarize(soft_values),
                    "ci_95": bootstrap_mean(
                        soft_values, iterations, seed + 1000 * policy_index + grade
                    ),
                },
                "hard_grade_shift": summarize(hard_values),
                "hard_absolute_error_change": summarize(error_values),
                "hard_transition_counts": dict(sorted(transitions.items())),
            }
        output[policy] = {"by_reference_grade": by_grade}
    return {"file": str(path), "policies": output}


def nsclc_seed(path: Path, iterations: int, seed: int) -> dict:
    policies = read(path)["cohorts"]["cptac_external"]
    full = keyed(policies["full"]["patient_records"], "patient_id")
    output: dict[str, dict] = {}
    for policy_index, policy in enumerate(POLICIES):
        stressed = keyed(policies[policy]["patient_records"], "patient_id")
        if full.keys() != stressed.keys():
            raise ValueError(f"unaligned CPTAC records in {path}: {policy}")
        by_class: dict[str, dict] = {}
        for label, name in ((0, "LUAD"), (1, "LSCC")):
            probability_shift, true_class_margin_shift = [], []
            paired_patient_shifts = []
            for patient_id, base in full.items():
                if int(base["label"]) != label:
                    continue
                shifted = stressed[patient_id]
                if shifted["label"] != base["label"]:
                    raise ValueError(f"CPTAC label mismatch: {patient_id}")
                delta = float(shifted["probability"] - base["probability"])
                probability_shift.append(delta)
                true_class_margin_shift.append((2 * label - 1) * delta)
                paired_patient_shifts.append({
                    "patient_id": patient_id,
                    "p_lscc_shift": delta,
                    "true_class_margin_shift": (2 * label - 1) * delta,
                })
            probability_values = np.asarray(probability_shift, dtype=float)
            margin_values = np.asarray(true_class_margin_shift, dtype=float)
            by_class[name] = {
                "label": label,
                "n": len(probability_values),
                "p_lscc_shift": {
                    **summarize(probability_values),
                    "ci_95": bootstrap_mean(
                        probability_values, iterations, seed + 1000 * policy_index + label
                    ),
                },
                "true_class_margin_shift": {
                    **summarize(margin_values),
                    "ci_95": bootstrap_mean(
                        margin_values, iterations, seed + 2000 * policy_index + label
                    ),
                },
                "paired_patient_shifts": paired_patient_shifts,
            }
        output[policy] = {"by_reference_class": by_class}
    return {"file": str(path), "policies": output}


def aggregate_panda(seeds: list[dict]) -> dict:
    output: dict[str, dict] = {}
    for policy in POLICIES:
        by_grade = {}
        for grade in range(6):
            entries = [item["policies"][policy]["by_reference_grade"][str(grade)] for item in seeds]
            by_grade[str(grade)] = {}
            for field in ("soft_expected_grade_shift", "hard_grade_shift", "hard_absolute_error_change"):
                values = np.asarray([entry[field]["mean"] for entry in entries])
                by_grade[str(grade)][field] = {
                    "mean_across_seeds": float(values.mean()),
                    "sample_sd_across_seeds": float(values.std(ddof=1)),
                    "per_seed": values.tolist(),
                }
        output[policy] = {"by_reference_grade": by_grade}
    return output


def aggregate_nsclc(seeds: list[dict], iterations: int) -> dict:
    output: dict[str, dict] = {}
    for policy in POLICIES:
        by_class = {}
        for name in ("LUAD", "LSCC"):
            entries = [item["policies"][policy]["by_reference_class"][name] for item in seeds]
            by_class[name] = {}
            for field in ("p_lscc_shift", "true_class_margin_shift"):
                values = np.asarray([entry[field]["mean"] for entry in entries])
                by_class[name][field] = {
                    "mean_across_seeds": float(values.mean()),
                    "sample_sd_across_seeds": float(values.std(ddof=1)),
                    "per_seed": values.tolist(),
                }
            shift_maps = [
                {
                    row["patient_id"]: row["true_class_margin_shift"]
                    for row in entry["paired_patient_shifts"]
                }
                for entry in entries
            ]
            patient_ids = sorted(shift_maps[0])
            if any(set(mapping) != set(patient_ids) for mapping in shift_maps):
                raise ValueError(f"unaligned CPTAC patients for {policy} {name}")
            patient_seed_mean = np.asarray([
                np.mean([mapping[patient_id] for mapping in shift_maps])
                for patient_id in patient_ids
            ])
            by_class[name]["true_class_margin_shift"]["conditional_patient_bootstrap_ci_95"] = (
                bootstrap_mean(patient_seed_mean, iterations, 7000 + len(patient_ids))
            )
        output[policy] = {"by_reference_class": by_class}
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("artifacts/results"))
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/results/policy_geometry.json")
    )
    args = parser.parse_args()
    result = {
        "definitions": {
            "panda_soft_shift": "E[grade|policy] - E[grade|full] from class probabilities",
            "panda_hard_shift": "argmax_grade(policy) - argmax_grade(full)",
            "cptac_probability": "stored probability is P(LSCC); label 0 is LUAD and label 1 is LSCC",
            "cptac_true_class_margin_shift": "(2*y-1)*(P_LSCC(policy)-P_LSCC(full)); negative means reduced true-class margin for either class",
            "dispersion": "sample SD across paired case-level prediction shifts; this is not a variance-component estimate",
        },
        "panda": {},
        "cptac_external": {},
    }
    for method, pattern in PANDA_FILES.items():
        seeds = [
            panda_seed(args.root / "panda" / pattern.format(seed=seed), args.iterations, seed)
            for seed in SEEDS
        ]
        result["panda"][method] = {"seeds": seeds, "aggregate": aggregate_panda(seeds)}
    for method, pattern in NSCLC_FILES.items():
        seeds = [
            nsclc_seed(args.root / "nsclc" / pattern.format(seed=seed), args.iterations, seed)
            for seed in SEEDS
        ]
        result["cptac_external"][method] = {
            "seeds": seeds,
            "aggregate": aggregate_nsclc(seeds, args.iterations),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
