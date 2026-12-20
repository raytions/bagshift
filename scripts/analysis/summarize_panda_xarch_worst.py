#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


SEEDS = (3407, 2027, 17, 101, 911)
ARCHITECTURES = ("clam", "dsmil", "transmil")
POLICIES = ("full", "random_budget_128", "spatial_window_128")


def load_metric(root: Path, architecture: str, objective: str, seed: int, policy: str) -> float:
    path = root / f"{architecture}_{objective}_s{seed}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return float(payload["policies"][policy]["qwk"])


def mean_sd(values: np.ndarray) -> dict[str, float]:
    return {"mean": float(values.mean()), "sd": float(values.std(ddof=1))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("artifacts/results/panda/xarch_objective"))
    parser.add_argument("--json-output", type=Path, default=Path("artifacts/results/panda/xarch_objective/summary.json"))
    parser.add_argument("--markdown-output", type=Path, default=Path("artifacts/results/panda/xarch_objective/summary.md"))
    args = parser.parse_args()

    summary: dict[str, dict] = {}
    rows = []
    for architecture in ARCHITECTURES:
        values = {
            objective: {
                policy: np.asarray([
                    load_metric(args.root, architecture, objective, seed, policy)
                    for seed in SEEDS
                ])
                for policy in POLICIES
            }
            for objective in ("matched", "worst")
        }
        arch_summary: dict[str, dict] = {"seeds": list(SEEDS), "objectives": {}, "paired_worst_minus_matched": {}}
        for objective in ("matched", "worst"):
            degradation = {
                "budget": values[objective]["full"] - values[objective]["random_budget_128"],
                "spatial": values[objective]["full"] - values[objective]["spatial_window_128"],
            }
            arch_summary["objectives"][objective] = {
                policy: {**mean_sd(metric_values), "per_seed": metric_values.tolist()}
                for policy, metric_values in values[objective].items()
            }
            arch_summary["objectives"][objective]["budget_degradation"] = {
                **mean_sd(degradation["budget"]), "per_seed": degradation["budget"].tolist()
            }
            arch_summary["objectives"][objective]["spatial_degradation"] = {
                **mean_sd(degradation["spatial"]), "per_seed": degradation["spatial"].tolist()
            }
        for policy in POLICIES:
            delta = values["worst"][policy] - values["matched"][policy]
            arch_summary["paired_worst_minus_matched"][policy] = {
                **mean_sd(delta), "positive_seeds": int((delta > 0).sum()), "per_seed": delta.tolist()
            }
        for name, restricted in (("budget_degradation", "random_budget_128"), ("spatial_degradation", "spatial_window_128")):
            matched_deg = values["matched"]["full"] - values["matched"][restricted]
            worst_deg = values["worst"]["full"] - values["worst"][restricted]
            delta = matched_deg - worst_deg
            arch_summary["paired_worst_minus_matched"][name] = {
                **mean_sd(delta), "positive_seeds": int((delta > 0).sum()), "per_seed": delta.tolist()
            }
        summary[architecture] = arch_summary

        for objective in ("matched", "worst"):
            obj = arch_summary["objectives"][objective]
            rows.append(
                f"| {architecture.upper()} | {objective} | "
                f"{100*obj['full']['mean']:.2f}±{100*obj['full']['sd']:.2f} | "
                f"{100*obj['random_budget_128']['mean']:.2f}±{100*obj['random_budget_128']['sd']:.2f} | "
                f"{100*obj['spatial_window_128']['mean']:.2f}±{100*obj['spatial_window_128']['sd']:.2f} | "
                f"{100*obj['budget_degradation']['mean']:.2f} | "
                f"{100*obj['spatial_degradation']['mean']:.2f} |"
            )
        paired = arch_summary["paired_worst_minus_matched"]
        rows.append(
            f"| {architecture.upper()} | worst−matched | "
            f"{100*paired['full']['mean']:+.2f} ({paired['full']['positive_seeds']}/5) | "
            f"{100*paired['random_budget_128']['mean']:+.2f} ({paired['random_budget_128']['positive_seeds']}/5) | "
            f"{100*paired['spatial_window_128']['mean']:+.2f} ({paired['spatial_window_128']['positive_seeds']}/5) | "
            f"{100*paired['budget_degradation']['mean']:+.2f} ({paired['budget_degradation']['positive_seeds']}/5) | "
            f"{100*paired['spatial_degradation']['mean']:+.2f} ({paired['spatial_degradation']['positive_seeds']}/5) |"
        )

    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    args.json_output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    markdown = "\n".join([
        "# PANDA cross-architecture objective comparison",
        "",
        "All values are percentage-point QWK, mean±sample SD over five paired model/selector seeds.",
        "For degradation-improvement rows, positive means worst-policy training reduces degradation.",
        "",
        "| Architecture | Objective | Reference | Budget-128 | Spatial-128 | Δ Budget | Δ Spatial |",
        "|---|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ])
    args.markdown_output.write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
