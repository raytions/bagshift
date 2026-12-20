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
POLICIES = ("full", "random_budget_128", "spatial_window_128")


def run_job(job: tuple) -> tuple[str, dict]:
    root, output, seed, policy, iterations = job
    root, output = Path(root), Path(output)
    fixed_path = root / "alpha_sweep" / f"alpha200_s{seed}.json"
    worst_path = root / "objective_matrix" / f"minimax_s{seed}.json"
    fixed = json.loads(fixed_path.read_text(encoding="utf-8"))
    worst = json.loads(worst_path.read_text(encoding="utf-8"))
    result = BOOTSTRAP.paired_stratified_bootstrap(
        fixed["policies"][policy]["records"],
        worst["policies"][policy]["records"],
        "qwk", iterations=iterations, seed=seed,
    )
    result.update({
        "comparison": "worst_minus_fixed_alpha_2",
        "policy": policy,
        "stratification": "provider_x_label",
        "baseline_file": str(fixed_path),
        "candidate_file": str(worst_path),
    })
    destination = output / f"worst_minus_alpha200_s{seed}_{policy}_qwk.json"
    return str(destination), result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="artifacts/results/panda")
    parser.add_argument(
        "--output", default="artifacts/results/panda/alpha_sweep/bootstrap"
    )
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--workers", type=int, default=15)
    args = parser.parse_args()
    jobs = [
        (args.root, args.output, seed, policy, args.iterations)
        for seed in SEEDS for policy in POLICIES
    ]
    Path(args.output).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for destination, result in executor.map(run_job, jobs):
            Path(destination).write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8"
            )
            print(destination)


if __name__ == "__main__":
    main()
