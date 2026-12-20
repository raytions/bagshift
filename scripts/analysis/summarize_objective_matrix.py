from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


VARIANTS = (
    "full", "random", "spatial", "matched", "matched_heavy", "kl", "minimax", "worst"
)
POLICIES = (
    "full",
    "random_keep_0.75",
    "random_keep_0.5",
    "random_budget_128",
    "spatial_window_128",
)


def mean_sd(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def load_runs(input_dir: Path) -> dict[str, dict[int, dict]]:
    runs: dict[str, dict[int, dict]] = {variant: {} for variant in VARIANTS}
    for variant in VARIANTS:
        for path in sorted(input_dir.glob(f"{variant}_s*.json")):
            seed = int(path.stem.rsplit("_s", 1)[1])
            runs[variant][seed] = json.loads(path.read_text(encoding="utf-8"))
    return runs


def summarize(runs: dict[str, dict[int, dict]]) -> dict:
    summary: dict[str, dict] = {}
    for variant, seed_runs in runs.items():
        if not seed_runs:
            continue
        row: dict[str, object] = {"seeds": sorted(seed_runs)}
        for policy in POLICIES:
            qwk = [100 * run["policies"][policy]["qwk"] for run in seed_runs.values()]
            bacc = [
                100 * run["policies"][policy]["balanced_accuracy"]
                for run in seed_runs.values()
            ]
            row[policy] = {
                "qwk": qwk,
                "qwk_mean_sd": mean_sd(qwk),
                "balanced_accuracy": bacc,
                "balanced_accuracy_mean_sd": mean_sd(bacc),
            }
        full = row["full"]["qwk"]
        spatial = row["spatial_window_128"]["qwk"]
        budget = row["random_budget_128"]["qwk"]
        row["delta_spatial_qwk"] = [a - b for a, b in zip(full, spatial, strict=True)]
        row["delta_budget_qwk"] = [a - b for a, b in zip(full, budget, strict=True)]
        row["delta_spatial_qwk_mean_sd"] = mean_sd(row["delta_spatial_qwk"])
        row["delta_budget_qwk_mean_sd"] = mean_sd(row["delta_budget_qwk"])
        summary[variant] = row
    return summary


def format_pair(pair: tuple[float, float] | list[float]) -> str:
    return f"{pair[0]:.2f}±{pair[1]:.2f}"


def markdown(summary: dict) -> str:
    lines = [
        "| Training control | Seeds | Reference QWK | Budget-128 QWK | Spatial-128 QWK | Δ Budget | Δ Spatial |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    labels = {
        "full": "Reference only",
        "random": "Random deletion only",
        "spatial": "Spatial crops only",
        "matched": "Matched policy mixture",
        "matched_heavy": "Matched policy mixture (2× policy weight)",
        "kl": "Matched + reference KL",
        "minimax": "Reference + pure worst-view CE",
        "worst": "Matched + worst-view CE",
    }
    for variant in VARIANTS:
        if variant not in summary:
            continue
        row = summary[variant]
        lines.append(
            "| "
            + " | ".join(
                [
                    labels[variant],
                    str(len(row["seeds"])),
                    format_pair(row["full"]["qwk_mean_sd"]),
                    format_pair(row["random_budget_128"]["qwk_mean_sd"]),
                    format_pair(row["spatial_window_128"]["qwk_mean_sd"]),
                    format_pair(row["delta_budget_qwk_mean_sd"]),
                    format_pair(row["delta_spatial_qwk_mean_sd"]),
                ]
            )
            + " |"
        )
    lines.extend(["", "Per-seed spatial degradation:", ""])
    for variant in VARIANTS:
        if variant in summary:
            values = "/".join(f"{value:.2f}" for value in summary[variant]["delta_spatial_qwk"])
            lines.append(f"- {labels[variant]}: {values}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("artifacts/results/panda/objective_matrix"))
    parser.add_argument("--json", type=Path, default=Path("artifacts/results/panda/objective_matrix_summary.json"))
    parser.add_argument("--markdown", type=Path, default=Path("artifacts/results/panda/objective_matrix_summary.md"))
    args = parser.parse_args()
    summary = summarize(load_runs(args.input_dir))
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    args.markdown.write_text(markdown(summary), encoding="utf-8")
    print(args.markdown)


if __name__ == "__main__":
    main()
