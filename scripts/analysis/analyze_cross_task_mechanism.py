#!/usr/bin/env python3
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SEEDS = (3407, 2027, 17)
K = "20"
ITERATIONS = 10_000


def load(task: str, seed: int) -> dict:
    path = ROOT / f"artifacts/results/{task}/k_ensemble_v2_s{seed}.json"
    return json.loads(path.read_text())["results"]


def rows(data: dict, task: str, strategy: str) -> list[dict]:
    record_key = "records" if task == "panda" else "patient_records"
    if strategy == "budget_average":
        return data["ensemble"][K]["budget"][record_key]
    if strategy == "spatial_average":
        return data["ensemble"][K]["spatial"][record_key]
    if strategy == "spatial_union":
        return data["union"][K]["spatial"][record_key]
    raise ValueError(strategy)


def arrays(task: str, strategy_rows: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    labels = np.asarray([row["label"] for row in strategy_rows], dtype=int)
    if task == "panda":
        policy = np.asarray([row["probabilities"] for row in strategy_rows])
        full = np.asarray([row["full_probabilities"] for row in strategy_rows])
        strata = [(int(row["provider"]), int(row["label"])) for row in strategy_rows]
    else:
        policy = np.asarray([row["probability"] for row in strategy_rows])
        full = np.asarray([row["full_probability"] for row in strategy_rows])
        strata = [(0, int(row["label"])) for row in strategy_rows]
    return labels, policy, full, strata


def balanced_accuracy(labels: np.ndarray, predictions: np.ndarray) -> float:
    return float(np.mean([
        np.mean(predictions[labels == label] == label) for label in np.unique(labels)
    ]))


def statistics_for(task: str, strategy_rows: list[dict], sample: np.ndarray | None = None) -> dict:
    labels, policy, full, _ = arrays(task, strategy_rows)
    if sample is not None:
        labels, policy, full = labels[sample], policy[sample], full[sample]
    if task == "panda":
        policy_prediction = policy.argmax(axis=1)
        full_prediction = full.argmax(axis=1)
        directional = ((policy - full) @ np.arange(6)) / 5.0
        chance = 1 / 6
    else:
        policy_prediction = (policy >= 0.5).astype(int)
        full_prediction = (full >= 0.5).astype(int)
        directional = (2 * labels - 1) * (policy - full)
        chance = 1 / 2
    full_bacc = balanced_accuracy(labels, full_prediction)
    policy_bacc = balanced_accuracy(labels, policy_prediction)
    skill_loss = 1 - (policy_bacc - chance) / (full_bacc - chance)
    correct = full_prediction == labels
    return {
        "full_balanced_accuracy": full_bacc,
        "policy_balanced_accuracy": policy_bacc,
        "above_chance_skill_loss": float(skill_loss),
        "directional_shift": float(directional.mean()),
        "reference_disagreement": float(np.mean(policy_prediction != full_prediction)),
        "reference_disagreement_when_full_correct": float(
            np.mean(policy_prediction[correct] != full_prediction[correct])
        ),
    }


def stratified_indices(strata: list, rng: np.random.Generator) -> np.ndarray:
    groups: dict[tuple, list[int]] = defaultdict(list)
    for index, value in enumerate(strata):
        groups[tuple(value)].append(index)
    return np.concatenate([
        rng.choice(np.asarray(indices), len(indices), replace=True)
        for indices in groups.values()
    ])


def summarize_task(task: str) -> dict:
    data = {seed: load(task, seed) for seed in SEEDS}
    strategies = ("budget_average", "spatial_average", "spatial_union")
    output: dict[str, object] = {"strategies": {}}
    for strategy in strategies:
        seed_rows = {seed: rows(data[seed], task, strategy) for seed in SEEDS}
        observed = {seed: statistics_for(task, seed_rows[seed]) for seed in SEEDS}
        _, _, _, strata = arrays(task, seed_rows[SEEDS[0]])
        rng = np.random.default_rng(41 if task == "panda" else 43)
        draws = {metric: np.empty(ITERATIONS) for metric in next(iter(observed.values()))}
        for iteration in range(ITERATIONS):
            sample = stratified_indices(strata, rng)
            per_seed = [statistics_for(task, seed_rows[seed], sample) for seed in SEEDS]
            for metric in draws:
                draws[metric][iteration] = np.mean([value[metric] for value in per_seed])
        output["strategies"][strategy] = {
            "per_seed": observed,
            "seed_mean": {
                metric: float(np.mean([value[metric] for value in observed.values()]))
                for metric in draws
            },
            "conditional_ci_95": {
                metric: np.quantile(values, [0.025, 0.975]).tolist()
                for metric, values in draws.items()
            },
        }

    dispersion_key = (
        "mean_within_slide_expected_grade_sd" if task == "panda"
        else "mean_within_patient_probability_sd"
    )
    scale = 5.0 if task == "panda" else 1.0
    output["within_case_draw_dispersion"] = {}
    for policy in ("budget", "spatial"):
        values = [data[seed]["ensemble"][K][policy][dispersion_key] / scale for seed in SEEDS]
        output["within_case_draw_dispersion"][policy] = {
            "values": values, "mean": float(np.mean(values)),
            "sample_sd": float(np.std(values, ddof=1)),
        }
    output["within_case_draw_dispersion"]["spatial_minus_budget"] = float(
        output["within_case_draw_dispersion"]["spatial"]["mean"]
        - output["within_case_draw_dispersion"]["budget"]["mean"]
    )
    return output


def pct(value: float) -> str:
    return f"{100 * value:.2f}"


def main() -> None:
    panda = summarize_task("panda")
    cptac = summarize_task("nsclc")
    panda_excess = panda["within_case_draw_dispersion"]["spatial_minus_budget"]
    cptac_excess = cptac["within_case_draw_dispersion"]["spatial_minus_budget"]
    output = {
        "hypothesis": "localized coverage creates persistent directional response beyond finite draw variance",
        "k": int(K), "seeds": list(SEEDS), "iterations": ITERATIONS,
        "bootstrap_scope": "conditional on three fitted models; provider-grade PANDA and label-stratified CPTAC",
        "panda": panda, "cptac": cptac,
        "cross_task": {
            "dispersion_excess_ratio_panda_over_cptac": float(panda_excess / cptac_excess),
        },
    }
    json_path = ROOT / "artifacts/results/cross_task_mechanism.json"
    md_path = ROOT / "artifacts/results/cross_task_mechanism.md"
    json_path.write_text(json.dumps(output, indent=2) + "\n")

    lines = [
        "# Cross-task localized-coverage mechanism (K=20)", "",
        "Values average the same three fitted Attention models. Skill loss is the loss of above-chance balanced accuracy.", "",
        "| Task | Strategy | Skill loss | Directional shift | Ref. disagreement | Disagreement if ref. correct |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for task_name, result in (("PANDA", panda), ("CPTAC", cptac)):
        for strategy in ("budget_average", "spatial_average", "spatial_union"):
            row = result["strategies"][strategy]["seed_mean"]
            lines.append(
                f"| {task_name} | {strategy.replace('_', ' ')} | "
                f"{pct(row['above_chance_skill_loss'])}% | {row['directional_shift']:+.4f} | "
                f"{pct(row['reference_disagreement'])}% | "
                f"{pct(row['reference_disagreement_when_full_correct'])}% |"
            )
    lines.extend(["", "Normalized within-case SD across 20 draws:", ""])
    for task_name, result in (("PANDA", panda), ("CPTAC", cptac)):
        dispersion = result["within_case_draw_dispersion"]
        lines.append(
            f"- {task_name}: budget {dispersion['budget']['mean']:.4f}, "
            f"spatial {dispersion['spatial']['mean']:.4f}, "
            f"excess {dispersion['spatial_minus_budget']:.4f}."
        )
    lines.append(
        f"- PANDA/CPTAC ratio of spatial-minus-budget excess: "
        f"{output['cross_task']['dispersion_excess_ratio_panda_over_cptac']:.2f}x."
    )
    md_path.write_text("\n".join(lines) + "\n")
    print(md_path)


if __name__ == "__main__":
    main()
