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

SEEDS = (3407, 2027, 17, 101, 911)
ARCHITECTURES = ("clam", "dsmil", "transmil")
POLICIES = ("full", "random_budget_128", "spatial_window_128")


def run_job(job: tuple) -> tuple[str, dict]:
    root, output, architecture, seed, policy, iterations = job
    root, output = Path(root), Path(output)
    baseline_path = root / f"{architecture}_matched_s{seed}.json"
    candidate_path = root / f"{architecture}_worst_s{seed}.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    result = BOOTSTRAP.paired_stratified_bootstrap(
        baseline["policies"][policy]["records"],
        candidate["policies"][policy]["records"],
        "qwk", iterations=iterations, seed=seed,
    )
    result.update({
        "architecture": architecture,
        "comparison": "worst_minus_matched",
        "policy": policy,
        "stratification": "provider_x_label",
        "baseline_file": str(baseline_path),
        "candidate_file": str(candidate_path),
    })
    destination = output / f"{architecture}_worst_minus_matched_s{seed}_{policy}_qwk.json"
    return str(destination), result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="artifacts/results/panda/xarch_objective")
    parser.add_argument("--output", default="artifacts/results/panda/xarch_objective/bootstrap")
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    jobs = [
        (args.root, args.output, architecture, seed, policy, args.iterations)
        for architecture in ARCHITECTURES
        for seed in SEEDS
        for policy in POLICIES
    ]
    Path(args.output).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for destination, result in executor.map(run_job, jobs):
            Path(destination).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print(destination)


if __name__ == "__main__":
    main()
