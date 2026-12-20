#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "paired_bootstrap", SCRIPT_DIR / "paired_stratified_bootstrap.py"
)
BOOTSTRAP = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(BOOTSTRAP)

SEEDS = (3407, 2027, 17)
METRICS = ("qwk", "balanced_accuracy")
COMPARISONS = {
    "transmil_views_minus_attention": ("attention_s{seed}_records.json", "transmil_views_s{seed}.json"),
    "v2_cvar_minus_transmil_views": ("transmil_views_s{seed}.json", "v2_cvar_s{seed}_records.json"),
    "loo_views_minus_attention": ("attention_s{seed}_records.json", "loo_spatial_views_s{seed}.json"),
    "loo_cvar_minus_loo_views": ("loo_spatial_views_s{seed}.json", "loo_spatial_cvar_s{seed}.json"),
}


def run_job(job: tuple) -> tuple[str, dict]:
    root, output_root, comparison, baseline_name, candidate_name, seed, metric, iterations = job
    baseline_path = Path(root) / baseline_name.format(seed=seed)
    candidate_path = Path(root) / candidate_name.format(seed=seed)
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    policy = "spatial_window_128"
    result = BOOTSTRAP.paired_stratified_bootstrap(
        baseline["policies"][policy]["records"],
        candidate["policies"][policy]["records"],
        metric, iterations=iterations, seed=seed,
    )
    result.update({
        "comparison": comparison,
        "baseline_file": str(baseline_path),
        "candidate_file": str(candidate_path),
        "policy": policy,
        "stratification": "provider_x_label",
    })
    destination = Path(output_root) / f"{comparison}_s{seed}_{metric}.json"
    return str(destination), result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="artifacts/results/panda")
    parser.add_argument("--output", default="artifacts/results/panda/bootstrap")
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    jobs = [
        (args.root, args.output, comparison, baseline, candidate, seed, metric, args.iterations)
        for comparison, (baseline, candidate) in COMPARISONS.items()
        for seed in SEEDS
        for metric in METRICS
    ]
    Path(args.output).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for destination, result in executor.map(run_job, jobs):
            Path(destination).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print(destination)


if __name__ == "__main__":
    main()
