#!/usr/bin/env python3
"""Coverage selectors x MIL architecture (records of scripts/run/run_coverage_selectors_arch.sh).

Statistics are ``confirmatory_holm_bootstrap.analyse`` unchanged: metric per model
seed and selector draw on the same cases, averaged over seeds and draws; one
stratified case-level bootstrap (10,000 resamples, seed 3407) shared by every
(architecture, selector) cell, so all contrasts are paired; Holm within each
dataset x metric family.  Units and strata follow ``analyze_fraction.task_a``:
PANDA slides by (provider, ISUP), QWK of the argmax grade; NSCLC CPTAC patients
(mean P(LUSC) over the patient's slides) by label; CAMELYON slides by label.
CAMELYON17 is analysed per held-out center and pooled as in
``summarize_camelyon17_loco.py`` (mean over centers, sign and Holm counts).
Deterministic top-k selectors (one draw) are tiled over the draws.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("chb", ROOT / "scripts/analysis/confirmatory_holm_bootstrap.py")
chb = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(chb)

RECORDS = Path(os.environ.get("BAGSHIFT_ARTIFACT_ROOT", str(ROOT / "artifacts/coverage_selectors_arch"))) / "records"
OUT = ROOT / "artifacts/results/coverage_selectors_arch"
ARCHS = ("attention", "clam", "dsmil", "transmil")
ARCH_LABEL = {"attention": "ABMIL", "clam": "CLAM-SB", "dsmil": "DSMIL", "transmil": "TransMIL"}
POLICIES = ("full", "dispersed", "localized", "stratified", "kcenter", "topk", "topk_self")
SELECTORS = POLICIES[2:]
SEEDS3, SEEDS5 = (3407, 2027, 17), (3407, 2027, 17, 101, 911)
# name -> (records dataset, cohort, tag prefix, seeds, metrics)
TASKS = {
    "PANDA": ("panda", "test", "", SEEDS3, ("qwk",)),
    "NSCLC TCGA→CPTAC": ("nsclc", "cptac_external", "", SEEDS3, ("auroc", "balanced_accuracy")),
    "CAMELYON16": ("camelyon16", "test", "", SEEDS5, ("auroc", "balanced_accuracy")),
    **{f"CAMELYON17 center {c}": ("camelyon16", "test", f"c17_center{c}_", SEEDS5, ("auroc", "balanced_accuracy"))
       for c in range(5)},
}


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def units(dataset: str, slides: list[dict]):
    """(membership [units, slides] or None, unit labels, strata keys)."""
    labels = np.asarray([s["label"] for s in slides])
    if dataset == "panda":
        return None, labels, [(s["provider"], int(s["label"])) for s in slides]
    if dataset != "nsclc":
        return None, labels, [int(v) for v in labels]
    patients = sorted({s["patient_id"] for s in slides})
    index = {p: i for i, p in enumerate(patients)}
    member = np.zeros((len(patients), len(slides)))
    for j, s in enumerate(slides):
        member[index[s["patient_id"]], j] = 1
    unit_labels = []
    for row in member:
        values = set(labels[row > 0].tolist())
        if len(values) != 1:
            raise ValueError("conflicting patient labels")
        unit_labels.append(values.pop())
    return member, np.asarray(unit_labels), [int(v) for v in unit_labels]


def scores(dataset: str, logits: np.ndarray, member) -> np.ndarray:
    """logits [..., n, C] -> PANDA argmax grade, else P(class 1) per unit."""
    prob = softmax(logits)
    if dataset == "panda":
        return prob.argmax(-1)
    p1 = prob[..., 1]
    return p1 if member is None else p1 @ member.T / member.sum(1)


def load_tag(records: Path, dataset: str, cohort: str, tag: str, seeds):
    """-> cells {policy: [S, D, n_units]}, labels, strata, slide ids."""
    per_policy: dict[str, list] = {}
    ids = member = labels = strata = None
    for seed in seeds:
        payload = json.loads((records / f"{dataset}_{tag}_s{seed}_coverage_records.json").read_text())
        block = payload["cohorts"][cohort]
        slides = sorted(block["slides"], key=lambda s: s["slide_id"])
        if ids is None:
            ids = [s["slide_id"] for s in slides]
            member, labels, strata = units(dataset, slides)
        elif ids != [s["slide_id"] for s in slides]:
            raise ValueError(f"{tag}: cases differ between seeds")
        position = {i: k for k, i in enumerate(ids)}
        draws = payload["config"]["draws"]
        classes = len(slides[0]["full_logits"])
        logits = {}
        for r in block["records"]:
            array = logits.setdefault(r["policy"], np.full((draws, len(ids), classes), np.nan))
            array[r["draw"], position[r["slide_id"]]] = r["logits"]
        for policy, array in logits.items():
            if np.isnan(array[0]).any():
                raise ValueError(f"{tag} s{seed} {policy}: missing records")
            if np.isnan(array).all(axis=(1, 2)).any():  # deterministic selector stored as draw 0 only
                if not np.isnan(array[1:]).all():
                    raise ValueError(f"{tag} s{seed} {policy}: partial draws")
                array[:] = array[0]
            if np.isnan(array).any():
                raise ValueError(f"{tag} s{seed} {policy}: missing records")
        logits["full"] = np.repeat(np.asarray([s["full_logits"] for s in slides])[None], draws, axis=0)
        for policy, array in logits.items():
            per_policy.setdefault(policy, []).append(scores(dataset, array, member))
    cells = {p: np.stack(v) for p, v in per_policy.items() if len(v) == len(seeds)}
    return cells, labels, strata, ids


def contrasts(archs, cells):
    rows = []
    for arch in archs:
        rows.append(chb.contrast(f"{arch}:dispersed-full", (arch, "dispersed"), (arch, "full"), f"{arch}: dispersed − full"))
        for policy in SELECTORS:
            if (arch, policy) in cells:
                rows.append(chb.contrast(f"{arch}:{policy}-dispersed", (arch, policy), (arch, "dispersed"),
                                         f"{arch}: {policy} − dispersed"))
        for policy in ("stratified", "kcenter"):
            rows.append(chb.contrast(f"{arch}:{policy}-topk", (arch, policy), (arch, "topk"),
                                     f"{arch}: {policy} − topk"))
    return rows


def run_task(records: Path, dataset, cohort, prefix, seeds, metrics, archs=ARCHS,
             cluster_by_patient: bool = False):
    cells, labels, strata, ids = {}, None, None, None
    for arch in archs:
        tag_cells, tag_labels, tag_strata, tag_ids = load_tag(records, dataset, cohort, prefix + arch, seeds)
        if ids is None:
            labels, strata, ids = tag_labels, tag_strata, tag_ids
        elif tag_ids != ids:
            raise ValueError(f"{prefix}{arch}: cases differ between architectures")
        cells.update({(arch, p): v for p, v in tag_cells.items()})
    rows = contrasts(archs, cells)
    cluster_ids = [sid.rsplit("_node_", 1)[0] for sid in ids] if cluster_by_patient else None
    return {m: chb.analyse(chb.named(cells), labels, strata, m, rows, cluster_ids=cluster_ids) for m in metrics}


def pooled_centers(per_center: dict) -> dict:
    """Mean over CAMELYON17 held-out centers, as summarize_camelyon17_loco.py."""
    out = {}
    for metric in ("auroc", "balanced_accuracy"):
        cells, rows = {}, {}
        for result in per_center.values():
            for name, cell in result[metric]["cells"].items():
                cells.setdefault(name, []).append(cell["mean"])
            for row in result[metric]["contrasts"]:
                rows.setdefault(row["id"], []).append((row["delta"], row["significant_holm_0.05"], row["ci_95"]))
        out[metric] = {
            "cells": {k: {"mean": float(np.mean(v)), "per_center": v} for k, v in cells.items()},
            "contrasts": {
                k: {"mean": float(np.mean([d for d, _, _ in v])), "per_center": [d for d, _, _ in v],
                    "centers_same_sign": int(sum(np.sign(d) == np.sign(np.mean([x for x, _, _ in v])) for d, _, _ in v)),
                    "centers_holm_significant": int(sum(s for _, s, _ in v)),
                    "centers_ci_above_0": int(sum(ci[0] > 0 for _, _, ci in v)),
                    "centers_ci_below_0": int(sum(ci[1] < 0 for _, _, ci in v))}
                for k, v in rows.items()
            },
        }
    return out


def fmt_delta(row) -> str:
    star = "*" if row["significant_holm_0.05"] else ""
    return f"{100 * row['delta']:+.2f} [{100 * row['ci_95'][0]:+.2f}, {100 * row['ci_95'][1]:+.2f}]{star}"


def task_table(name: str, result: dict) -> list[str]:
    lines = []
    for metric, block in result.items():
        rows = {r["id"]: r for r in block["contrasts"]}
        lines += [f"### {name} — {metric} (n={block['n_cases']} units, Holm family = {len(rows)} contrasts)", "",
                  "| arch | full | dispersed | " + " | ".join(f"{p} − disp" for p in SELECTORS)
                  + " | kcenter − topk | stratified − topk |",
                  "|---|---:|---:|" + "---:|" * (len(SELECTORS) + 2)]
        for arch in ARCHS:
            def cell(p):
                return block["cells"].get(f"{arch}|{p}")
            def value(p):
                return f"{100 * cell(p)['mean']:.2f} ± {100 * (cell(p)['seed_sd'] or 0):.2f}"
            def delta(key):
                return fmt_delta(rows[key]) if key in rows else "—"
            lines.append(f"| {ARCH_LABEL[arch]} | {value('full')} | {value('dispersed')} | "
                         + " | ".join(f"{value(p)}<br>{delta(f'{arch}:{p}-dispersed')}" if cell(p) else "—" for p in SELECTORS)
                         + f" | {delta(f'{arch}:kcenter-topk')} | {delta(f'{arch}:stratified-topk')} |")
        lines.append("")
    return lines


def pooled_table(pooled: dict) -> list[str]:
    lines = []
    for metric, block in pooled.items():
        lines += [f"### CAMELYON17 LOCO pooled over 5 held-out centers — {metric}", "",
                  "Cells: mean over centers. Δ: mean over centers (centers with the same sign / Holm-significant).", "",
                  "| arch | full | dispersed | " + " | ".join(f"{p} − disp" for p in SELECTORS) + " | kcenter − topk |",
                  "|---|---:|---:|" + "---:|" * (len(SELECTORS) + 1)]
        for arch in ARCHS:
            c = block["contrasts"]
            def delta(key):
                return (f"{100 * c[key]['mean']:+.2f} ({c[key]['centers_same_sign']}/5, "
                                             f"{c[key]['centers_holm_significant']}/5)") if key in c else "—"
            lines.append(f"| {ARCH_LABEL[arch]} | {100 * block['cells'][f'{arch}|full']['mean']:.2f} | "
                         f"{100 * block['cells'][f'{arch}|dispersed']['mean']:.2f} | "
                         + " | ".join(delta(f"{arch}:{p}-dispersed") for p in SELECTORS)
                         + f" | {delta(f'{arch}:kcenter-topk')} |")
        lines.append("")
    return lines


COMPACT = (("PANDA", "qwk"), ("NSCLC TCGA→CPTAC", "auroc"), ("NSCLC TCGA→CPTAC", "balanced_accuracy"),
           ("CAMELYON16", "auroc"), ("CAMELYON16", "balanced_accuracy"))


def compact_table(results: dict, pooled: dict) -> list[str]:
    """One row per (dataset, metric, arch): dispersed level and every selector − dispersed."""
    head = ["| dataset | metric | arch | full | dispersed | " + " | ".join(SELECTORS) + " |",
            "|---|---|---|---:|---:|" + "---:|" * len(SELECTORS)]
    lines = ["## Selector − dispersed, all architectures (×100; [95% CI], * Holm p<0.05; "
             "CAMELYON17: mean over 5 held-out centers (centers same sign/Holm-significant))", "", *head]
    for task, metric in COMPACT:
        block = results[task][metric]
        rows = {r["id"]: r for r in block["contrasts"]}
        for arch in ARCHS:
            cells = [fmt_delta(rows[k]) if (k := f"{arch}:{p}-dispersed") in rows else "—" for p in SELECTORS]
            lines.append(f"| {task} | {metric} | {ARCH_LABEL[arch]} | {100 * block['cells'][f'{arch}|full']['mean']:.2f} | "
                         f"{100 * block['cells'][f'{arch}|dispersed']['mean']:.2f} | " + " | ".join(cells) + " |")
    for metric, block in pooled.items():
        c = block["contrasts"]
        for arch in ARCHS:
            cells = [f"{100 * c[k]['mean']:+.2f} ({c[k]['centers_same_sign']}/5, {c[k]['centers_holm_significant']}/5)"
                     if (k := f"{arch}:{p}-dispersed") in c else "—" for p in SELECTORS]
            lines.append(f"| CAMELYON17 LOCO | {metric} | {ARCH_LABEL[arch]} | {100 * block['cells'][f'{arch}|full']['mean']:.2f} | "
                         f"{100 * block['cells'][f'{arch}|dispersed']['mean']:.2f} | " + " | ".join(cells) + " |")
    return lines + [""]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path, default=RECORDS)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--only-c17", action="store_true",
                        help="Reuse non-CAMELYON17 tasks from existing results.json and recompute CAMELYON17 centers.")
    args = parser.parse_args()
    results = {}
    existing_path = args.output_dir / "results.json"
    if args.only_c17 and existing_path.exists():
        results = json.loads(existing_path.read_text())["per_task"]
    for name, (dataset, cohort, prefix, seeds, metrics) in TASKS.items():
        if args.only_c17 and not name.startswith("CAMELYON17") and name in results:
            continue
        print(name, flush=True)
        results[name] = run_task(
            args.records, dataset, cohort, prefix, seeds, metrics,
            cluster_by_patient=name.startswith("CAMELYON17"),
        )
    pooled = pooled_centers({k: v for k, v in results.items() if k.startswith("CAMELYON17")})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "results.json").write_text(json.dumps({"per_task": results, "camelyon17_pooled": pooled}, indent=1))
    lines = compact_table(results, pooled)
    for name, result in results.items():
        lines += task_table(name, result)
    lines += pooled_table(pooled)
    (args.output_dir / "tables.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
