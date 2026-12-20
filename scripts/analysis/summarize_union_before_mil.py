#!/usr/bin/env python3
"""Union-before-MIL across MIL architectures on PANDA (K-window protocol).

Inputs are ``evaluate_k_window_ensemble.py`` outputs.  Comparisons, metric and
stratified (provider x grade) bootstrap are the helpers of
``bootstrap_k_window_comparisons.py``, imported unchanged:
spatial union vs spatial probability average, vs cardinality-matched random,
and vs budget union.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import bootstrap_k_window_comparisons as bk  # noqa: E402

OUT = ROOT / "artifacts/results/union_before_mil"
GROUPS = {
    "attention_v2": {
        **{s: ROOT / f"artifacts/results/panda/k_ensemble_v2_s{s}.json" for s in (3407, 2027, 17)},
        **{s: OUT / f"k_window_attention_v2_s{s}.json" for s in (101, 911)},
    },
    **{
        f"{arch}{variant}": {s: OUT / f"k_window_{arch}{variant}_s{s}.json" for s in (3407, 2027, 17)}
        for arch in ("clam", "dsmil", "transmil") for variant in ("", "_views")
    },
}
STRATEGIES = {
    "full": None, "ensemble_spatial": ("ensemble", "spatial"), "union_spatial": ("union", "spatial"),
    "union_budget": ("union", "budget"), "ensemble_budget": ("ensemble", "budget"),
    "cardinality_random": ("cardinality_matched_random", None),
}


def value(result: dict, k: int, strategy: str, metric: str) -> float:
    if strategy == "full":
        return result["full"][metric]
    block, policy = STRATEGIES[strategy]
    entry = result[block][str(k)]
    return (entry[policy] if policy else entry)[metric]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--ks", type=int, nargs="+", default=list(bk.KS))
    args = parser.parse_args()
    summary = {"definition": "candidate minus baseline; positive favors the spatial union",
               "bootstrap": "PANDA provider-by-grade stratified; seed-average CI conditions on fitted models",
               "iterations": args.iterations, "groups": {}}
    for group, files in GROUPS.items():
        raw = {seed: json.loads(path.read_text()) for seed, path in files.items()}
        for seed, data in raw.items():
            if data["seed"] != seed or data["draws"] != 20:
                raise ValueError(f"{group} s{seed}: unexpected seed/draws")
        seeds = list(raw)
        entry = {"seeds": seeds, "architecture": raw[seeds[0]]["architecture"],
                 "checkpoints": {s: raw[s]["checkpoint"] for s in seeds}, "metrics": {}, "comparisons": {}}
        for k in args.ks:
            entry["metrics"][str(k)] = {
                strategy: {metric: {"values": (v := [value(raw[s]["results"], k, strategy, metric) for s in seeds]),
                                    "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))}
                           for metric in ("qwk", "balanced_accuracy")}
                for strategy in STRATEGIES
            }
            entry["comparisons"][str(k)] = {}
            for comparison, (baseline, candidate) in bk.COMPARISONS.items():
                left = [bk.records(raw[s], "panda", k, baseline) for s in seeds]
                right = [bk.records(raw[s], "panda", k, candidate) for s in seeds]
                observed = [seed_delta(lhs, rhs) for lhs, rhs in zip(left, right)]
                draws = bk.shared_case_seed_average_bootstrap(
                    left, right, "panda", "qwk", args.iterations, 9000 + 100 * k
                )
                entry["comparisons"][str(k)][comparison] = {
                    "qwk_per_seed_delta": observed, "mean_delta": float(np.mean(observed)),
                    "seeds_positive": int(np.sum(np.asarray(observed) > 0)),
                    "ci_95": np.quantile(draws, [0.025, 0.975]).tolist(),
                    "probability_gt_0": float(np.mean(draws > 0)),
                }
        summary["groups"][group] = entry
        print(group, "done", flush=True)
    (OUT / "union_before_mil_summary.json").write_text(json.dumps(summary, indent=1))
    (OUT / "union_before_mil_tables.md").write_text(markdown(summary))
    print(markdown(summary))


def seed_delta(left: list[dict], right: list[dict]) -> float:
    """Observed QWK(right) - QWK(left) on the shared slides of one fitted seed."""
    left_map, right_map = ({row["slide_id"]: row for row in rows} for rows in (left, right))
    if left_map.keys() != right_map.keys():
        raise ValueError("unaligned records")
    ids = sorted(left_map)
    labels = np.asarray([left_map[i]["label"] for i in ids], dtype=int)
    def prob(m):
        return np.asarray([m[i]["probabilities"] for i in ids])
    return bk.metric("panda", "qwk", labels, prob(right_map)) - bk.metric("panda", "qwk", labels, prob(left_map))


def markdown(summary: dict) -> str:
    lines = []
    for k in ("5", "20"):
        lines += [f"### K = {k}: QWK x100, mean (SD) over seeds", "",
                  "| model | seeds | full | spatial avg | spatial union | budget union | card.-matched random |"
                  " union - avg [95% CI] | union - card. random [95% CI] |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for group, entry in summary["groups"].items():
            if k not in entry["metrics"]:
                continue
            m = entry["metrics"][k]
            def cell(s):
                return f"{100 * m[s]['qwk']['mean']:.2f} ({100 * m[s]['qwk']['sd']:.2f})"
            c = entry["comparisons"][k]
            def diff(name):
                return (f"{100 * c[name]['mean_delta']:+.2f} [{100 * c[name]['ci_95'][0]:+.2f}, "
                                             f"{100 * c[name]['ci_95'][1]:+.2f}] ({c[name]['seeds_positive']}/{len(entry['seeds'])})")
            lines.append(f"| {group} | {len(entry['seeds'])} | " + " | ".join(
                cell(s) for s in ("full", "ensemble_spatial", "union_spatial", "union_budget", "cardinality_random")
            ) + f" | {diff('spatial_union_minus_spatial_average')} | {diff('spatial_union_minus_cardinality_random')} |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
