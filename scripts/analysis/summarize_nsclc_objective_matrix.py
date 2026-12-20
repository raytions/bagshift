from __future__ import annotations

import json
import statistics
from pathlib import Path


INPUT = Path("artifacts/results/nsclc/objective_matrix")
OUTPUT_JSON = Path("artifacts/results/nsclc/objective_matrix_summary.json")
OUTPUT_MD = Path("artifacts/results/nsclc/objective_matrix_summary.md")
VARIANTS = ("matched", "matched_heavy", "minimax")
COHORTS = ("tcga_internal", "cptac_external")
SEEDS = (3407, 2027, 17, 101, 911)


def mean_sd(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def pair_text(pair: tuple[float, float] | list[float]) -> str:
    return f"{pair[0]:.2f}±{pair[1]:.2f}"


def main() -> None:
    summary: dict[str, dict] = {}
    labels = {
        "matched": "Matched policy mixture",
        "matched_heavy": "Matched mixture (2× policy weight)",
        "minimax": "Reference + pure worst-view CE",
    }
    for variant in VARIANTS:
        runs = []
        used_seeds = []
        for seed in SEEDS:
            path = INPUT / f"{variant}_s{seed}.json"
            if path.exists():
                runs.append(json.loads(path.read_text(encoding="utf-8")))
                used_seeds.append(seed)
        if not runs:
            continue
        row: dict[str, object] = {"seeds": used_seeds, "cohorts": {}}
        for cohort in COHORTS:
            full_auc = [100 * run["cohorts"][cohort]["full"]["patient"]["auroc"] for run in runs]
            spatial_auc = [
                100 * run["cohorts"][cohort]["spatial_window_128"]["patient"]["auroc"]
                for run in runs
            ]
            full_bacc = [
                100 * run["cohorts"][cohort]["full"]["patient"]["balanced_accuracy"]
                for run in runs
            ]
            spatial_bacc = [
                100 * run["cohorts"][cohort]["spatial_window_128"]["patient"]["balanced_accuracy"]
                for run in runs
            ]
            delta_auc = [a - b for a, b in zip(full_auc, spatial_auc, strict=True)]
            row["cohorts"][cohort] = {
                "full_auc": full_auc,
                "spatial_auc": spatial_auc,
                "delta_auc": delta_auc,
                "full_bacc": full_bacc,
                "spatial_bacc": spatial_bacc,
                "full_auc_mean_sd": mean_sd(full_auc),
                "spatial_auc_mean_sd": mean_sd(spatial_auc),
                "delta_auc_mean_sd": mean_sd(delta_auc),
                "full_bacc_mean_sd": mean_sd(full_bacc),
                "spatial_bacc_mean_sd": mean_sd(spatial_bacc),
            }
        summary[variant] = row

    lines = [
        "| Training control | Seeds | CPTAC Full AUROC | CPTAC Spatial AUROC | Δ AUROC | CPTAC Full BAcc | CPTAC Spatial BAcc |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for variant in VARIANTS:
        if variant not in summary:
            continue
        row = summary[variant]
        cohort = row["cohorts"]["cptac_external"]
        lines.append(
            "| "
            + " | ".join([
                labels[variant],
                str(len(row["seeds"])),
                pair_text(cohort["full_auc_mean_sd"]),
                pair_text(cohort["spatial_auc_mean_sd"]),
                pair_text(cohort["delta_auc_mean_sd"]),
                pair_text(cohort["full_bacc_mean_sd"]),
                pair_text(cohort["spatial_bacc_mean_sd"]),
            ])
            + " |"
        )
    lines.extend(["", "Per-seed CPTAC spatial AUROC degradation:", ""])
    for variant in VARIANTS:
        if variant in summary:
            values = summary[variant]["cohorts"]["cptac_external"]["delta_auc"]
            lines.append(f"- {labels[variant]}: " + "/".join(f"{value:.2f}" for value in values))
    OUTPUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    OUTPUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUTPUT_MD)


if __name__ == "__main__":
    main()
