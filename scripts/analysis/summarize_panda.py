#!/usr/bin/env python3
"""Aggregate the fixed three-seed PANDA evaluation without rounding inputs."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


SEEDS = ("s3407", "s2027", "s17")
METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "qwk")


def load(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def result_path(root: Path, method: str, seed: str, all_patches: bool = False) -> Path:
    suffix = "_all_patches" if all_patches else ""
    if method == "attention":
        return root / f"attention_{seed}{suffix}.json"
    if seed == "s3407" and not all_patches:
        return root / "ablation_worst_s3407.json"
    return root / f"core_{seed}{suffix}.json"


def stats(values: list[float]) -> dict[str, float | list[float]]:
    return {
        "values": values,
        "mean": statistics.mean(values),
        "sample_sd": statistics.stdev(values),
    }


def aggregate(root: Path, all_patches: bool = False) -> dict:
    raw = {
        method: {
            seed: load(result_path(root, method, seed, all_patches))["policies"]
            for seed in SEEDS
        }
        for method in ("attention", "core")
    }
    policies = list(raw["attention"][SEEDS[0]])
    output: dict = {"seeds": list(SEEDS), "policies": {}}
    for policy in policies:
        policy_result = {"methods": {}, "paired_core_minus_attention": {}}
        for method in ("attention", "core"):
            policy_result["methods"][method] = {
                metric: stats([raw[method][seed][policy][metric] for seed in SEEDS])
                for metric in METRICS
            }
            policy_result["methods"][method]["provider_qwk"] = {
                provider: stats(
                    [raw[method][seed][policy][provider]["qwk"] for seed in SEEDS]
                )
                for provider in ("karolinska", "radboud")
            }
        for metric in METRICS:
            deltas = [
                raw["core"][seed][policy][metric]
                - raw["attention"][seed][policy][metric]
                for seed in SEEDS
            ]
            policy_result["paired_core_minus_attention"][metric] = {
                **stats(deltas),
                "positive_pairs": sum(value > 0 for value in deltas),
            }
        output["policies"][policy] = policy_result
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="artifacts/results/panda")
    parser.add_argument("--output", default="artifacts/results/panda/summary.json")
    args = parser.parse_args()
    root = Path(args.root)
    summary = {
        "reference_512": aggregate(root),
        "all_patches": aggregate(root, all_patches=True),
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
