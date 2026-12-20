#!/usr/bin/env python3
"""Strong-baseline arms under the BagShift paired 128-patch selector protocol.

Records come from ``scripts/eval/run_coverage_selector_eval.py --tag <arm>``
(same reference bags, seeds, draws and selector RNG for every arm).  Metrics,
units and the stratified bootstrap are ``analyze_fraction.task_a`` unchanged
(10,000 resamples, seed 3407):

* within arm: (dispersed, X) pairs, exactly as analyze_coverage_selectors.py;
* across arms: for each selector, (baseline arm, arm) pairs -> arm - baseline,
  paired by seed, slide and draw.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import analyze_fraction as af  # noqa: E402

POLICIES = ("dispersed", "localized", "stratified", "kcenter")
ARMS = ("reference", "matched", "mhim", "midropout")
SEEDS = (3407, 2027, 17, 101, 911)
DATASETS = ("panda", "camelyon16")
COMPARISONS = (("reference", "matched"), ("reference", "mhim"), ("reference", "midropout"),
               ("matched", "mhim"), ("matched", "midropout"))


def load(results: Path, dataset: str, arm: str) -> dict:
    data: dict = {"seeds": list(SEEDS)}
    logits, full = [], []
    for seed in SEEDS:
        payload = json.loads((results / f"{dataset}_{arm}_s{seed}_coverage_records.json").read_text())
        block = payload["cohorts"]["test"]
        ids = [s["slide_id"] for s in block["slides"]]
        if "ids" not in data:
            data.update(ids=ids, slides=block["slides"], labels=np.asarray([s["label"] for s in block["slides"]]))
        elif ids != data["ids"]:
            raise ValueError("slide order differs between seeds")
        position = {slide_id: i for i, slide_id in enumerate(ids)}
        draws = payload["config"]["draws"]
        array = np.full((len(POLICIES), 1, draws, len(ids), len(block["slides"][0]["full_logits"])), np.nan)
        for rec in block["records"]:
            array[POLICIES.index(rec["policy"]), 0, rec["draw"], position[rec["slide_id"]]] = rec["logits"]
        logits.append(array)
        full.append([s["full_logits"] for s in block["slides"]])
    data["logits"] = np.stack(logits)  # [S, P, 1, D, n, C]
    if np.isnan(data["logits"]).any():
        raise ValueError("missing observations")
    data["full_logits"] = np.asarray(full)
    data["selected_count"] = np.full((1, len(data["ids"])), 128)
    return data


def pair(dataset: str, data: dict, logits: np.ndarray, names: tuple[str, str]) -> dict:
    af.POLICIES, af.CONDITIONS = names, ("b128",)
    result = af.task_a(dataset, {**data, "logits": logits})
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "artifacts/results/strong_baselines")
    args = parser.parse_args()
    summary: dict = {}
    for dataset in DATASETS:
        arms = {arm: load(args.results, dataset, arm) for arm in ARMS}
        ids = arms["reference"]["ids"]
        if any(a["ids"] != ids for a in arms.values()):
            raise ValueError("arms are not evaluated on the same slides")
        entry: dict = {"within_arm": {}, "across_arms": {}}
        for arm, data in arms.items():
            arm_entry: dict = {}
            for other in POLICIES[1:]:
                result = pair(dataset, data, data["logits"][:, [0, POLICIES.index(other)]], ("dispersed", other))
                arm_entry["full"] = result["full"]
                arm_entry["unit"], arm_entry["n_units"] = result["unit"], result["n_units"]
                for name, block in result["conditions"]["b128"].items():
                    if name == "selected_count":
                        continue
                    metric = arm_entry.setdefault(name, {})
                    metric["dispersed"], metric[other] = block["dispersed"], block[other]
                    metric[f"{other}_minus_dispersed"] = block["localized_minus_dispersed"]  # task_a: policy[1] - policy[0]
            entry["within_arm"][arm] = arm_entry
            print(dataset, arm, "done", flush=True)
        for base, arm in COMPARISONS:
            key = f"{arm}_minus_{base}"
            entry["across_arms"][key] = {}
            for p, policy in enumerate(POLICIES):
                stacked = np.stack([arms[base]["logits"][:, p], arms[arm]["logits"][:, p]], axis=1)
                result = pair(dataset, arms[base], stacked, (base, arm))
                cond = result["conditions"]["b128"]
                entry["across_arms"][key][policy] = {
                    name: block["localized_minus_dispersed"] for name, block in cond.items()
                    if name not in {"selected_count", "disagreement_rate"}
                }
        summary[dataset] = entry
    args.results.joinpath("strong_baselines_summary.json").write_text(json.dumps(summary, indent=1))
    args.results.joinpath("strong_baselines_tables.md").write_text(markdown(summary))
    print(markdown(summary))


def markdown(summary: dict) -> str:
    def cell(v):
        return f"{100 * v['mean']:.2f} ({100 * v['sd_across_seeds']:.2f})"
    def diff(v):
        return (f"{100 * v['mean']:+.2f} [{100 * v['ci_95'][0]:+.2f}, {100 * v['ci_95'][1]:+.2f}]"
                          f" ({v['runs_positive']}/{v['runs_total']} >0)")
    lines = []
    for dataset, entry in summary.items():
        first = entry["within_arm"]["reference"]
        metrics = [m for m in first if isinstance(first[m], dict) and "dispersed" in first[m]]
        for name in metrics:
            lines += [f"### {dataset}: {name} (unit {first['unit']}, n={first['n_units']}; mean over 5 seeds (SD))", "",
                      "| arm | full | dispersed | localized | stratified | kcenter | loc - disp [95% CI] |",
                      "|---|---:|---:|---:|---:|---:|---:|"]
            for arm, block in entry["within_arm"].items():
                full = block["full"].get(name)
                lines.append(" | ".join([f"| {arm}", cell(full) if full else "-",
                                         *(cell(block[name][p]) for p in POLICIES),
                                         diff(block[name]["localized_minus_dispersed"]) + " |"]))
            lines.append("")
            if name == "disagreement_rate":
                continue
            lines += [f"#### {dataset}: {name}, paired arm differences", "",
                      "| comparison | " + " | ".join(POLICIES) + " |", "|---|" + "---:|" * len(POLICIES)]
            for key, block in entry["across_arms"].items():
                lines.append(f"| {key} | " + " | ".join(diff(block[p][name]) for p in POLICIES) + " |")
            lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
