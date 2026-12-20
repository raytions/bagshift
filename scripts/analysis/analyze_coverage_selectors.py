#!/usr/bin/env python3
"""Summarise coverage-aware selector records (run_coverage_selector_eval.py).

Metrics, units and the stratified bootstrap are ``analyze_fraction.task_a``
unchanged (10,000 resamples, seed 3407).  Each comparison is run as a
(dispersed, X) pair so ``X - dispersed`` is the paired difference.  The
recomputed dispersed/localized logits are checked against the stored
fraction b128 records.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import analyze_fraction as af  # noqa: E402

RESULTS = ROOT / "artifacts/results/coverage_selectors"
POLICIES = ("dispersed", "localized", "stratified", "kcenter")


def load(dataset: str, cohort: str) -> dict:
    data: dict = {"seeds": list(af.SEEDS[dataset])}
    logits, full = [], []
    for seed in data["seeds"]:
        payload = json.loads((RESULTS / f"{dataset}_attention_s{seed}_coverage_records.json").read_text())
        block = payload["cohorts"][cohort]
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
    data["logits"] = np.stack(logits)
    if np.isnan(data["logits"]).any():
        raise ValueError("missing observations")
    data["full_logits"] = np.asarray(full)
    return data


def stored_check(dataset: str, cohort: str, data: dict) -> float:
    """Max |logit| difference of recomputed dispersed/localized vs stored b128 records."""
    stored = af.load(dataset, cohort)
    b128 = af.CONDITIONS.index("b128")
    order = [stored["ids"].index(i) for i in data["ids"]]
    ours = data["logits"][:, :2, 0]                     # [S, 2, D, n, C]
    theirs = stored["logits"][:, :, b128][:, :, :, order]
    return float(np.abs(ours - theirs).max())


def main() -> None:
    summary = {}
    originals = af.POLICIES, af.CONDITIONS
    for dataset, cohorts in af.COHORTS.items():
        for cohort in cohorts:
            key = dataset if cohort == "test" else f"{dataset}:{cohort}"
            data = load(dataset, cohort)
            af.POLICIES, af.CONDITIONS = originals  # task_a below patches these module globals
            entry = {"max_abs_logit_diff_vs_stored_b128": stored_check(dataset, cohort, data)}
            for other in POLICIES[1:]:
                p = (0, POLICIES.index(other))
                af.POLICIES, af.CONDITIONS = ("dispersed", other), ("b128",)
                pair = {**data, "logits": data["logits"][:, p],
                        "selected_count": np.full((1, len(data["ids"])), 128)}
                result = af.task_a(dataset, pair)
                cond = result["conditions"]["b128"]
                entry["full"] = result["full"]
                entry["unit"], entry["n_units"] = result["unit"], result["n_units"]
                for name, block in cond.items():
                    if name == "selected_count":
                        continue
                    metric = entry.setdefault(name, {})
                    metric["dispersed"] = block["dispersed"]
                    metric[other] = block[other]
                    metric[f"{other}_minus_dispersed"] = block.pop("localized_minus_dispersed")
            summary[key] = entry
            print(key, "stored check", entry["max_abs_logit_diff_vs_stored_b128"], flush=True)
    (RESULTS / "coverage_summary.json").write_text(json.dumps(summary, indent=1))
    lines = []
    for key, entry in summary.items():
        lines += [f"### {key} (unit: {entry['unit']}, n={entry['n_units']}; "
                  f"max |logit| diff vs stored b128 = {entry['max_abs_logit_diff_vs_stored_b128']:.2e})", "",
                  "| metric | full | dispersed | localized | stratified | kcenter | strat - disp [95% CI] | kcenter - disp [95% CI] | loc - disp [95% CI] |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name, metric in entry.items():
            if not isinstance(metric, dict) or "dispersed" not in metric:
                continue
            full = entry["full"].get(name)
            def cell(v):
                return f"{100 * v['mean']:.2f} ({100 * v['sd_across_seeds']:.2f})"
            def diff(v):
                return f"{100 * v['mean']:+.2f} [{100 * v['ci_95'][0]:+.2f}, {100 * v['ci_95'][1]:+.2f}] ({v['runs_positive']}/{v['runs_total']} >0)"
            lines.append(" | ".join([
                f"| {name}", cell(full) if full else "-",
                *(cell(metric[p]) for p in POLICIES),
                diff(metric["stratified_minus_dispersed"]), diff(metric["kcenter_minus_dispersed"]),
                diff(metric["localized_minus_dispersed"]) + " |",
            ]))
        lines.append("")
    (RESULTS / "coverage_tables.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
