#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "patient_bootstrap", SCRIPT_DIR / "paired_patient_bootstrap.py"
)
BOOTSTRAP = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(BOOTSTRAP)

SEEDS = (3407, 2027, 17)
METRICS = ("auroc", "balanced_accuracy")
POLICIES = ("full", "spatial_window_128")
COMPARISONS = {
    "clam_views_minus_clam": ("clam_s{seed}_records.json", "clam_views_s{seed}.json"),
    "dsmil_views_minus_dsmil": ("dsmil_s{seed}_records.json", "dsmil_views_s{seed}.json"),
    "transmil_views_minus_transmil": ("transmil_s{seed}_records.json", "transmil_views_s{seed}_records.json"),
    "transmil_noppeg_views_minus_noppeg": (
        "transmil_noppeg_s{seed}_records.json", "transmil_noppeg_views_s{seed}_records.json"
    ),
    "v2_minus_transmil_views": ("transmil_views_s{seed}_records.json", "v2_s{seed}_records.json"),
    "v2_minus_clam_views": ("clam_views_s{seed}.json", "v2_s{seed}_records.json"),
}


def run_job(job: tuple) -> tuple[str, dict]:
    root, output_root, comparison, baseline, candidate, seed, policy, metric, iterations = job
    baseline_path = Path(root) / baseline.format(seed=seed)
    candidate_path = Path(root) / candidate.format(seed=seed)
    baseline_data = json.loads(baseline_path.read_text(encoding="utf-8"))
    candidate_data = json.loads(candidate_path.read_text(encoding="utf-8"))
    cohort = "cptac_external"
    result = BOOTSTRAP.paired_patient_bootstrap(
        baseline_data["cohorts"][cohort][policy]["patient_records"],
        candidate_data["cohorts"][cohort][policy]["patient_records"],
        metric, iterations=iterations, seed=seed,
    )
    result.update({
        "comparison": comparison, "baseline_file": str(baseline_path),
        "candidate_file": str(candidate_path), "cohort": cohort, "policy": policy,
        "stratification": "patient_label",
    })
    policy_slug = "spatial128" if policy == "spatial_window_128" else policy
    destination = Path(output_root) / f"{comparison}_{policy_slug}_s{seed}_{metric}.json"
    return str(destination), result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="artifacts/results/nsclc")
    parser.add_argument("--output", default="artifacts/results/nsclc/bootstrap")
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    jobs = [
        (args.root, args.output, comparison, baseline, candidate, seed, policy, metric, args.iterations)
        for comparison, (baseline, candidate) in COMPARISONS.items()
        for seed in SEEDS for policy in POLICIES for metric in METRICS
    ]
    Path(args.output).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for destination, result in executor.map(run_job, jobs):
            Path(destination).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print(destination)


if __name__ == "__main__":
    main()
