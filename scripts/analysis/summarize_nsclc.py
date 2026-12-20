#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


SEEDS = ("s3407", "s2027", "s17")
METHODS = ("attention", "core")
LEVELS = ("slide", "patient")
METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "auroc")


def stats(values: list[float]) -> dict:
    return {"values": values, "mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="artifacts/results/nsclc")
    parser.add_argument("--output", default="artifacts/results/nsclc/summary.json")
    args = parser.parse_args()
    root = Path(args.root)
    raw = {
        method: {
            seed: json.loads((root / f"{method}_{seed}.json").read_text())["cohorts"]
            for seed in SEEDS
        }
        for method in METHODS
    }
    output = {"seeds": list(SEEDS), "cohorts": {}}
    for cohort in raw["attention"][SEEDS[0]]:
        output["cohorts"][cohort] = {}
        for policy in raw["attention"][SEEDS[0]][cohort]:
            row = {"methods": {}, "paired_core_minus_attention": {}}
            for method in METHODS:
                row["methods"][method] = {
                    level: {
                        metric: stats([raw[method][seed][cohort][policy][level][metric] for seed in SEEDS])
                        for metric in METRICS
                    }
                    for level in LEVELS
                }
            for level in LEVELS:
                row["paired_core_minus_attention"][level] = {}
                for metric in METRICS:
                    values = [
                        raw["core"][seed][cohort][policy][level][metric]
                        - raw["attention"][seed][cohort][policy][level][metric]
                        for seed in SEEDS
                    ]
                    row["paired_core_minus_attention"][level][metric] = {
                        **stats(values), "positive_pairs": sum(value > 0 for value in values)
                    }
            output["cohorts"][cohort][policy] = row
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2) + "\n")
    print(destination)


if __name__ == "__main__":
    main()
