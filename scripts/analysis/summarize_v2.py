#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


SEEDS = ("s3407", "s2027", "s17")
METHODS = ("attention", "core", "v2_views", "v2_cvar", "v2")
NSCLC_METHODS = ("attention", "core", "v2_views", "v2_cvar", "v2")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def stats(values: list[float]) -> dict:
    return {"values": values, "mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}


def summarize_nsclc(root: Path) -> dict:
    raw = {
        method: {seed: load(root / f"{method}_{seed}.json")["cohorts"] for seed in SEEDS}
        for method in NSCLC_METHODS
    }
    output = {"seeds": list(SEEDS), "cohorts": {}}
    metrics = ("accuracy", "balanced_accuracy", "macro_f1", "auroc")
    for cohort in raw["attention"][SEEDS[0]]:
        output["cohorts"][cohort] = {}
        for policy in raw["attention"][SEEDS[0]][cohort]:
            row = {"methods": {}, "paired": {}}
            for method in NSCLC_METHODS:
                row["methods"][method] = {
                    level: {
                        metric: stats([raw[method][seed][cohort][policy][level][metric] for seed in SEEDS])
                        for metric in metrics
                    }
                    for level in ("slide", "patient")
                }
            for baseline in ("attention", "core"):
                comparison = f"v2_minus_{baseline}"
                row["paired"][comparison] = {}
                for level in ("slide", "patient"):
                    row["paired"][comparison][level] = {}
                    for metric in metrics:
                        values = [
                            raw["v2"][seed][cohort][policy][level][metric]
                            - raw[baseline][seed][cohort][policy][level][metric]
                            for seed in SEEDS
                        ]
                        row["paired"][comparison][level][metric] = {
                            **stats(values), "positive_pairs": sum(value > 0 for value in values)
                        }
            output["cohorts"][cohort][policy] = row
    return output


def summarize_panda(root: Path) -> dict:
    def panda_path(method: str, seed: str) -> Path:
        if method == "core" and seed == "s3407":
            return root / "ablation_worst_s3407.json"
        return root / f"{method}_{seed}.json"

    raw = {
        method: {seed: load(panda_path(method, seed))["policies"] for seed in SEEDS}
        for method in METHODS
    }
    output = {"seeds": list(SEEDS), "policies": {}}
    metrics = ("accuracy", "balanced_accuracy", "macro_f1", "qwk")
    for policy in raw["attention"][SEEDS[0]]:
        row = {"methods": {}, "paired": {}}
        for method in METHODS:
            row["methods"][method] = {
                metric: stats([raw[method][seed][policy][metric] for seed in SEEDS])
                for metric in metrics
            }
            row["methods"][method]["provider_qwk"] = {
                provider: stats([raw[method][seed][policy][provider]["qwk"] for seed in SEEDS])
                for provider in ("karolinska", "radboud")
            }
        for baseline in ("attention", "core"):
            comparison = f"v2_minus_{baseline}"
            row["paired"][comparison] = {}
            for metric in metrics:
                values = [
                    raw["v2"][seed][policy][metric] - raw[baseline][seed][policy][metric]
                    for seed in SEEDS
                ]
                row["paired"][comparison][metric] = {
                    **stats(values), "positive_pairs": sum(value > 0 for value in values)
                }
        output["policies"][policy] = row
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=("nsclc", "panda"), required=True)
    parser.add_argument("--root", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    root = Path(args.root or f"artifacts/results/{args.benchmark}")
    summary = summarize_nsclc(root) if args.benchmark == "nsclc" else summarize_panda(root)
    destination = Path(args.output or root / "v2_summary.json")
    destination.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
