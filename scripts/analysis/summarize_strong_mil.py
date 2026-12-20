#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


SEEDS = ("s3407", "s2027", "s17")
METHODS = ("attention", "core", "clam", "dsmil", "transmil", "v2")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def stats(values: list[float]) -> dict:
    return {"values": values, "mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}


def result_path(root: Path, method: str, seed: str, benchmark: str) -> Path:
    if benchmark == "panda" and method == "core" and seed == "s3407":
        return root / "ablation_worst_s3407.json"
    return root / f"{method}_{seed}.json"


def summarize_panda(root: Path) -> dict:
    raw = {
        method: {seed: load(result_path(root, method, seed, "panda"))["policies"] for seed in SEEDS}
        for method in METHODS
    }
    policies = list(raw["clam"][SEEDS[0]])
    output = {"seeds": list(SEEDS), "policies": {}}
    metrics = ("accuracy", "balanced_accuracy", "macro_f1", "qwk")
    for policy in policies:
        row = {"methods": {}, "paired_v2_minus": {}}
        for method in METHODS:
            row["methods"][method] = {
                metric: stats([raw[method][seed][policy][metric] for seed in SEEDS])
                for metric in metrics
            }
        for baseline in METHODS[:-1]:
            row["paired_v2_minus"][baseline] = {}
            for metric in metrics:
                values = [
                    raw["v2"][seed][policy][metric] - raw[baseline][seed][policy][metric]
                    for seed in SEEDS
                ]
                row["paired_v2_minus"][baseline][metric] = {
                    **stats(values), "positive_pairs": sum(value > 0 for value in values)
                }
        output["policies"][policy] = row
    return output


def summarize_nsclc(root: Path) -> dict:
    raw = {
        method: {seed: load(result_path(root, method, seed, "nsclc"))["cohorts"] for seed in SEEDS}
        for method in METHODS
    }
    policies = list(raw["clam"][SEEDS[0]]["tcga_internal"])
    output = {"seeds": list(SEEDS), "cohorts": {}}
    metrics = ("accuracy", "balanced_accuracy", "macro_f1", "auroc")
    for cohort in raw["clam"][SEEDS[0]]:
        output["cohorts"][cohort] = {}
        for policy in policies:
            row = {"methods": {}, "paired_v2_minus": {}}
            for method in METHODS:
                row["methods"][method] = {
                    level: {
                        metric: stats([
                            raw[method][seed][cohort][policy][level][metric] for seed in SEEDS
                        ])
                        for metric in metrics
                    }
                    for level in ("slide", "patient")
                }
            for baseline in METHODS[:-1]:
                row["paired_v2_minus"][baseline] = {}
                for level in ("slide", "patient"):
                    row["paired_v2_minus"][baseline][level] = {}
                    for metric in metrics:
                        values = [
                            raw["v2"][seed][cohort][policy][level][metric]
                            - raw[baseline][seed][cohort][policy][level][metric]
                            for seed in SEEDS
                        ]
                        row["paired_v2_minus"][baseline][level][metric] = {
                            **stats(values), "positive_pairs": sum(value > 0 for value in values)
                        }
            output["cohorts"][cohort][policy] = row
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=("panda", "nsclc"), required=True)
    parser.add_argument("--root", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    root = Path(args.root or f"artifacts/results/{args.benchmark}")
    summary = summarize_panda(root) if args.benchmark == "panda" else summarize_nsclc(root)
    destination = Path(args.output or root / "strong_mil_summary.json")
    destination.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
