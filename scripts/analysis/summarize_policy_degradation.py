#!/usr/bin/env python3
from __future__ import annotations

import json
import statistics
from pathlib import Path


SEEDS = (3407, 2027, 17)
METHODS = (
    "attention", "clam", "clam_views", "dsmil", "dsmil_views",
    "transmil", "transmil_views", "v2_views", "v2_cvar", "v2",
)


def stats(values: list[float]) -> dict:
    return {
        "values": values,
        "mean": statistics.mean(values),
        "sample_sd": statistics.stdev(values),
    }


def panda_summary(root: Path) -> dict:
    output = {}
    for method in METHODS:
        files = [root / f"{method}_s{seed}.json" for seed in SEEDS]
        if not all(path.exists() for path in files):
            continue
        records = [json.loads(path.read_text())["policies"] for path in files]
        output[method] = {}
        for metric in ("qwk", "balanced_accuracy"):
            full = [100 * record["full"][metric] for record in records]
            spatial = [100 * record["spatial_window_128"][metric] for record in records]
            degradation = [clean - stressed for clean, stressed in zip(full, spatial, strict=True)]
            output[method][metric] = {
                "full": stats(full), "spatial_128": stats(spatial),
                "degradation": stats(degradation),
            }
    return output


def cptac_summary(root: Path) -> dict:
    output = {}
    for method in METHODS:
        files = [root / f"{method}_s{seed}.json" for seed in SEEDS]
        if not all(path.exists() for path in files):
            continue
        records = [
            json.loads(path.read_text())["cohorts"]["cptac_external"]
            for path in files
        ]
        output[method] = {}
        for metric in ("auroc", "balanced_accuracy"):
            full = [100 * record["full"]["patient"][metric] for record in records]
            spatial = [
                100 * record["spatial_window_128"]["patient"][metric]
                for record in records
            ]
            degradation = [clean - stressed for clean, stressed in zip(full, spatial, strict=True)]
            output[method][metric] = {
                "full": stats(full), "spatial_128": stats(spatial),
                "degradation": stats(degradation),
            }
    return output


def main() -> None:
    result = {
        "definition": "degradation = full metric - spatial-window-128 metric; lower is better",
        "seeds": list(SEEDS),
        "panda": panda_summary(Path("artifacts/results/panda")),
        "cptac_external": cptac_summary(Path("artifacts/results/nsclc")),
    }
    destination = Path("artifacts/results/policy_degradation_summary.json")
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
