#!/usr/bin/env python3
from __future__ import annotations

import json
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SEEDS = (3407, 2027, 17, 101, 911)
SOURCES = {
    "0.25": (ROOT / "artifacts/results/panda/alpha_sweep", "alpha025"),
    "0.50": (ROOT / "artifacts/results/panda/objective_matrix", "matched"),
    "1.00": (ROOT / "artifacts/results/panda/objective_matrix", "matched_heavy"),
    "1.50": (ROOT / "artifacts/results/panda/alpha_sweep", "alpha150"),
    "2.00": (ROOT / "artifacts/results/panda/alpha_sweep", "alpha200"),
}
WORST_SOURCE = (ROOT / "artifacts/results/panda/objective_matrix", "minimax")
POLICIES = ("full", "random_budget_128", "spatial_window_128")


def mean_sd(values: list[float]) -> list[float]:
    return [statistics.mean(values), statistics.stdev(values)]


def load(source: tuple[Path, str], seed: int) -> dict:
    directory, prefix = source
    return json.loads((directory / f"{prefix}_s{seed}.json").read_text())


def metrics(source: tuple[Path, str]) -> dict:
    runs = {seed: load(source, seed) for seed in SEEDS}
    output: dict[str, object] = {"seeds": list(SEEDS), "policies": {}}
    for policy in POLICIES:
        qwk = [100 * runs[seed]["policies"][policy]["qwk"] for seed in SEEDS]
        bacc = [
            100 * runs[seed]["policies"][policy]["balanced_accuracy"] for seed in SEEDS
        ]
        output["policies"][policy] = {
            "qwk": qwk, "qwk_mean_sd": mean_sd(qwk),
            "balanced_accuracy": bacc, "balanced_accuracy_mean_sd": mean_sd(bacc),
        }
    full = output["policies"]["full"]["qwk"]
    budget = output["policies"]["random_budget_128"]["qwk"]
    spatial = output["policies"]["spatial_window_128"]["qwk"]
    output["delta_budget_qwk"] = [a - b for a, b in zip(full, budget, strict=True)]
    output["delta_spatial_qwk"] = [a - b for a, b in zip(full, spatial, strict=True)]
    output["delta_budget_qwk_mean_sd"] = mean_sd(output["delta_budget_qwk"])
    output["delta_spatial_qwk_mean_sd"] = mean_sd(output["delta_spatial_qwk"])
    return output


def paired(candidate: dict, baseline: dict) -> dict:
    output = {}
    for policy in POLICIES:
        values = [
            a - b for a, b in zip(
                candidate["policies"][policy]["qwk"],
                baseline["policies"][policy]["qwk"], strict=True,
            )
        ]
        output[policy] = {
            "qwk": values, "qwk_mean_sd": mean_sd(values),
            "positive_seeds": sum(value > 0 for value in values),
        }
    return output


def fmt(pair: list[float]) -> str:
    return f"{pair[0]:.2f}±{pair[1]:.2f}"


def main() -> None:
    output_path = ROOT / "artifacts/results/panda/alpha_sweep_summary.json"
    markdown_path = ROOT / "artifacts/results/panda/alpha_sweep_summary.md"
    curves = {alpha: metrics(source) for alpha, source in SOURCES.items()}
    worst = metrics(WORST_SOURCE)
    output = {
        "definition": "fixed average restricted-policy weight alpha; full test curve reported",
        "seeds": list(SEEDS), "alpha": curves, "worst_policy": worst,
        "alpha_minus_worst": {alpha: paired(row, worst) for alpha, row in curves.items()},
    }
    output_path.write_text(json.dumps(output, indent=2) + "\n")

    lines = [
        "| Control | Reference QWK | Budget-128 QWK | Spatial-128 QWK | Δ Budget | Δ Spatial |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for alpha, row in curves.items():
        lines.append(
            f"| Average α={alpha} | {fmt(row['policies']['full']['qwk_mean_sd'])} | "
            f"{fmt(row['policies']['random_budget_128']['qwk_mean_sd'])} | "
            f"{fmt(row['policies']['spatial_window_128']['qwk_mean_sd'])} | "
            f"{fmt(row['delta_budget_qwk_mean_sd'])} | {fmt(row['delta_spatial_qwk_mean_sd'])} |"
        )
    lines.append(
        f"| Worst policy | {fmt(worst['policies']['full']['qwk_mean_sd'])} | "
        f"{fmt(worst['policies']['random_budget_128']['qwk_mean_sd'])} | "
        f"{fmt(worst['policies']['spatial_window_128']['qwk_mean_sd'])} | "
        f"{fmt(worst['delta_budget_qwk_mean_sd'])} | {fmt(worst['delta_spatial_qwk_mean_sd'])} |"
    )
    lines.extend(["", "Paired alpha minus worst-policy spatial QWK:", ""])
    for alpha, comparison in output["alpha_minus_worst"].items():
        cell = comparison["spatial_window_128"]
        lines.append(
            f"- α={alpha}: {fmt(cell['qwk_mean_sd'])}; "
            f"{cell['positive_seeds']}/5 seeds favor fixed reweighting."
        )
    markdown_path.write_text("\n".join(lines) + "\n")
    print(markdown_path)


if __name__ == "__main__":
    main()
