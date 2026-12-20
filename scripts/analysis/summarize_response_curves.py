#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


ROOT = Path("artifacts/results")
SEEDS = (3407, 2027, 17)
METHODS = (
    "attention", "clam", "clam_views", "dsmil", "dsmil_views",
    "transmil", "transmil_views", "v2",
)
PANDA_POLICIES = ("full", "random_keep_0.75", "random_keep_0.5", "random_budget_128", "spatial_window_128")
NSCLC_POLICIES = ("full", "random_budget_128", "spatial_window_128")


def find_result(task: str, method: str, seed: int) -> Path:
    directory = ROOT / task
    candidates = [
        directory / f"{method}_s{seed}_records.json",
        directory / f"{method}_s{seed}.json",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(candidates)


def stats(values: list[float]) -> dict:
    return {
        "values": values,
        "mean": float(np.mean(values)),
        "sample_sd": float(np.std(values, ddof=1)),
    }


def main() -> None:
    result = {"seeds": list(SEEDS), "panda": {}, "cptac_external": {}}
    for method in METHODS:
        panda_values = {policy: [] for policy in PANDA_POLICIES}
        cptac_values = {
            policy: {metric: [] for metric in ("auroc", "balanced_accuracy")}
            for policy in NSCLC_POLICIES
        }
        for seed in SEEDS:
            panda = json.loads(find_result("panda", method, seed).read_text())
            nsclc = json.loads(find_result("nsclc", method, seed).read_text())
            for policy in PANDA_POLICIES:
                panda_values[policy].append(100 * panda["policies"][policy]["qwk"])
            for policy in NSCLC_POLICIES:
                patient = nsclc["cohorts"]["cptac_external"][policy]["patient"]
                for metric in cptac_values[policy]:
                    cptac_values[policy][metric].append(100 * patient[metric])
        result["panda"][method] = {policy: stats(values) for policy, values in panda_values.items()}
        result["cptac_external"][method] = {
            policy: {metric: stats(values) for metric, values in metrics.items()}
            for policy, metrics in cptac_values.items()
        }
        result["panda"][method]["spatial_degradation"] = stats([
            full - spatial for full, spatial in zip(
                panda_values["full"], panda_values["spatial_window_128"], strict=True
            )
        ])
        for metric in ("auroc", "balanced_accuracy"):
            result["cptac_external"][method][f"spatial_{metric}_degradation"] = stats([
                full - spatial for full, spatial in zip(
                    cptac_values["full"][metric], cptac_values["spatial_window_128"][metric], strict=True
                )
            ])
    destination = ROOT / "response_curve_summary.json"
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print(destination)


if __name__ == "__main__":
    main()
