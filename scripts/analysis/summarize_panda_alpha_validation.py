#!/usr/bin/env python3
from __future__ import annotations

import json
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "artifacts/results/panda/alpha_validation"
SEEDS = (3407, 2027, 17, 101, 911)
DRAWS = tuple(range(10))
ALPHAS = {"0.25": "025", "0.50": "050", "1.00": "100", "1.50": "150", "2.00": "200"}
POLICIES = (
    "full", "random_keep_0.75", "random_keep_0.5",
    "random_budget_128", "spatial_window_128",
)


def mean_sd(values: list[float]) -> list[float]:
    return [statistics.mean(values), statistics.stdev(values)]


def main() -> None:
    rows: dict[str, dict] = {}
    for alpha, suffix in ALPHAS.items():
        seed_scores: list[float] = []
        seed_reference: list[float] = []
        seed_spatial: list[float] = []
        per_seed: dict[str, dict] = {}
        for seed in SEEDS:
            runs = [
                json.loads((INPUT / f"alpha{suffix}_s{seed}_d{draw}.json").read_text())
                for draw in DRAWS
            ]
            draw_scores = [
                100 * statistics.mean(run["policies"][policy]["qwk"] for policy in POLICIES)
                for run in runs
            ]
            reference = 100 * statistics.mean(run["policies"]["full"]["qwk"] for run in runs)
            spatial = 100 * statistics.mean(
                run["policies"]["spatial_window_128"]["qwk"] for run in runs
            )
            score = statistics.mean(draw_scores)
            seed_scores.append(score)
            seed_reference.append(reference)
            seed_spatial.append(spatial)
            per_seed[str(seed)] = {
                "policy_mean_qwk": score,
                "reference_qwk": reference,
                "spatial_qwk": spatial,
                "draw_policy_mean_qwk": draw_scores,
            }
        rows[alpha] = {
            "per_seed": per_seed,
            "policy_mean_qwk": mean_sd(seed_scores),
            "reference_qwk": mean_sd(seed_reference),
            "spatial_qwk": mean_sd(seed_spatial),
        }
    selected = max(rows, key=lambda alpha: (rows[alpha]["policy_mean_qwk"][0], -float(alpha)))
    output = {
        "status": "retrospective; test alpha curve was observed before restricted-policy validation evaluation",
        "selection_rule": "single global alpha maximizing five-policy validation mean QWK across five model seeds and ten selector draws",
        "policies": list(POLICIES),
        "seeds": list(SEEDS),
        "draws": list(DRAWS),
        "alpha": rows,
        "selected_alpha": selected,
    }
    json_path = ROOT / "artifacts/results/panda/alpha_validation_summary.json"
    md_path = ROOT / "artifacts/results/panda/alpha_validation_summary.md"
    json_path.write_text(json.dumps(output, indent=2) + "\n")
    lines = [
        "| Alpha | Validation policy-mean QWK | Reference QWK | Spatial QWK |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for alpha, row in rows.items():
        lines.append(
            f"| {alpha} | {row['policy_mean_qwk'][0]:.2f}±{row['policy_mean_qwk'][1]:.2f} | "
            f"{row['reference_qwk'][0]:.2f}±{row['reference_qwk'][1]:.2f} | "
            f"{row['spatial_qwk'][0]:.2f}±{row['spatial_qwk'][1]:.2f} |"
        )
    lines.extend(["", f"Selected global alpha: **{selected}**."])
    md_path.write_text("\n".join(lines) + "\n")
    print(md_path)


if __name__ == "__main__":
    main()
