#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SEEDS = (3407, 2027, 17)
KS = (1, 2, 5, 10, 20)
POLICIES = ("budget", "spatial")


def stats(values: list[float]) -> dict:
    array = np.asarray(values, dtype=float)
    return {
        "values": values,
        "mean": float(array.mean()),
        "sample_sd": float(array.std(ddof=1)),
    }


def main() -> None:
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
        "definition": "probability averaging versus exact patch union over the same K selector draws, with a fixed per-slide reference pool and a per-case cardinality-matched random control",
        "seeds": list(SEEDS),
        "ks": list(KS),
        "panda": {},
        "cptac_external": {},
    }
    for k in KS:
        output["panda"][str(k)] = {}
        output["cptac_external"][str(k)] = {}
        for policy in POLICIES:
            panda_rows = [raw["panda"][seed]["results"]["ensemble"][str(k)][policy] for seed in SEEDS]
            nsclc_rows = [raw["nsclc"][seed]["results"]["ensemble"][str(k)][policy] for seed in SEEDS]
            output["panda"][str(k)][policy] = {
                key: stats([row[key] for row in panda_rows])
                for key in (
                    "qwk", "balanced_accuracy", "qwk_degradation_from_full",
                    "mean_expected_grade_shift", "mean_absolute_expected_grade_shift",
                    "mean_unique_selected_coordinates", "mean_coverage_fraction",
                )
            }
            output["cptac_external"][str(k)][policy] = {
                key: stats([row[key] for row in nsclc_rows])
                for key in (
                    "auroc", "balanced_accuracy", "auroc_degradation_from_full",
                    "balanced_accuracy_degradation_from_full", "mean_coverage_fraction",
                )
            }
            for label in ("LUAD", "LSCC"):
                output["cptac_external"][str(k)][policy][f"true_class_margin_shift_{label}"] = stats([
                    row["true_class_margin_shift_by_reference_class"][label]
                    for row in nsclc_rows
                ])
            panda_union = [raw["panda"][seed]["results"]["union"][str(k)][policy] for seed in SEEDS]
            nsclc_union = [raw["nsclc"][seed]["results"]["union"][str(k)][policy] for seed in SEEDS]
            output["panda"][str(k)][policy]["union"] = {
                key: stats([row[key] for row in panda_union])
                for key in (
                    "qwk", "balanced_accuracy", "qwk_degradation_from_full",
                    "mean_expected_grade_shift", "mean_selected_coordinates",
                    "mean_coverage_fraction",
                )
            }
            output["cptac_external"][str(k)][policy]["union"] = {
                key: stats([row[key] for row in nsclc_union])
                for key in (
                    "auroc", "balanced_accuracy", "auroc_degradation_from_full",
                    "balanced_accuracy_degradation_from_full", "mean_coverage_fraction",
                )
            }
        panda_control = [
            raw["panda"][seed]["results"]["cardinality_matched_random"][str(k)]
            for seed in SEEDS
        ]
        nsclc_control = [
            raw["nsclc"][seed]["results"]["cardinality_matched_random"][str(k)]
            for seed in SEEDS
        ]
        output["panda"][str(k)]["cardinality_matched_random"] = {
            key: stats([row[key] for row in panda_control])
            for key in (
                "qwk", "balanced_accuracy", "qwk_degradation_from_full",
                "mean_selected_coordinates", "mean_coverage_fraction",
            )
        }
        output["cptac_external"][str(k)]["cardinality_matched_random"] = {
            key: stats([row[key] for row in nsclc_control])
            for key in (
                "auroc", "balanced_accuracy", "auroc_degradation_from_full",
                "balanced_accuracy_degradation_from_full", "mean_coverage_fraction",
            )
        }
    destination = ROOT / "artifacts/results/k_window_ensemble_summary.json"
    destination.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
