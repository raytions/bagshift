#!/usr/bin/env python3
"""Case-level paired bootstrap + Holm correction for policy contrasts (protocol: docs/45).

Every cell is (arm, policy). Its statistic is the metric computed per model
seed and selector draw on the same cases, then averaged over seeds and draws.
One bootstrap resample draws test cases with replacement inside strata and is
shared by every cell, so all contrasts are paired. Two-sided bootstrap p-values
are Holm-adjusted within one family.

Tasks:
  main          PANDA objective matrix + CAMELYON16 (main-table seeds)
  confirmatory  pre-registered family P1-P5, C1-C3 on seeds 6101..6505
  camelyon      generic CAMELYON-style directory ({arm}_s{seed}_draw{d}.json)
  coverage      run_coverage_selector_eval records ({dataset}_{tag}_s{seed}_coverage_records.json):
                per tag selector − dispersed and dispersed − full, plus --compare tag pairs per selector
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
from analyze_fraction import fast_auroc, fast_bacc, fast_qwk  # noqa: E402

ITERATIONS, BOOT_SEED = 10_000, 3407
REF, BUDGET, SPATIAL = "full", "random_budget_128", "spatial_window_128"
POLICY_LABEL = {REF: "Ref.", BUDGET: "Budget-128", SPATIAL: "Spatial-128"}
METRICS = {"qwk": fast_qwk, "auroc": fast_auroc, "balanced_accuracy": fast_bacc}
MAIN_SEEDS = (3407, 2027, 17, 101, 911)
CONFIRM_SEEDS = (6101, 6202, 6303, 6404, 6505)


# ------------------------------------------------------------------ statistics
def holm(p_values) -> np.ndarray:
    """Holm step-down adjusted p-values (same order as the input)."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p, kind="stable")
    adjusted = np.minimum(1.0, (len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.maximum.accumulate(adjusted)
    return out


def bootstrap_p(samples: np.ndarray) -> float:
    two_sided = 2 * min((samples <= 0).mean(), (samples >= 0).mean())
    return float(min(1.0, max(two_sided, 1 / (len(samples) + 1))))


def strata_indices(keys) -> list[np.ndarray]:
    groups = defaultdict(list)
    for index, key in enumerate(keys):
        groups[key].append(index)
    return [np.asarray(v) for v in groups.values()]


def analyse(cells: dict, labels, strata_keys, metric: str, contrasts: list[dict],
            iterations: int = ITERATIONS, cluster_ids=None) -> dict:
    """cells: name -> scores [S, D, n]; contrasts: {id, a, b} meaning cell a - cell b.

    When cluster_ids is given (e.g., CAMELYON17 constructed patient groups of 5 slides),
    bootstrap resamples whole clusters with replacement, matching summarize_frontend_shift_unified.py.
    """
    names = list(cells)
    stacked = np.stack([cells[name] for name in names])  # [K, S, D, n]
    labels = np.asarray(labels)
    function = METRICS[metric]

    def statistic(index):
        return function(labels[index], stacked[..., index]).mean(axis=(1, 2))  # [K]

    observed = statistic(np.arange(len(labels)))
    per_seed = function(labels, stacked).mean(-1)  # [K, S]
    rng = np.random.default_rng(BOOT_SEED)
    boot = np.full((iterations, len(names)), np.nan)
    if cluster_ids is not None:
        clusters = strata_indices(cluster_ids)
        n_clusters = len(clusters)
        for i in range(iterations):
            chosen = rng.integers(0, n_clusters, size=n_clusters)
            idx = np.concatenate([clusters[c] for c in chosen])
            if len(np.unique(labels[idx])) < 2:
                continue
            boot[i] = statistic(idx)
        n_groups = n_clusters
    else:
        groups = strata_indices(strata_keys)
        for i in range(iterations):
            boot[i] = statistic(np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups]))
        n_groups = len(groups)
    valid = ~np.isnan(boot[:, 0])
    boot_valid = boot[valid]
    position = {name: k for k, name in enumerate(names)}
    rows = []
    for contrast in contrasts:
        a, b = position[contrast["a"]], position[contrast["b"]]
        samples = boot_valid[:, a] - boot_valid[:, b]
        seed_delta = per_seed[a] - per_seed[b]
        rows.append({
            **contrast, "delta": float(observed[a] - observed[b]),
            "ci_95": [float(v) for v in np.quantile(samples, [0.025, 0.975])],
            "p_bootstrap": bootstrap_p(samples),
            "seed_delta_sd": float(seed_delta.std(ddof=1)) if len(seed_delta) > 1 else None,
            "seeds_same_sign": int((np.sign(seed_delta) == np.sign(observed[a] - observed[b])).sum()),
            "n_seeds": int(len(seed_delta)),
        })
    for row, adjusted in zip(rows, holm([r["p_bootstrap"] for r in rows])):
        row["p_holm"] = float(adjusted)
        row["significant_holm_0.05"] = bool(adjusted < 0.05)
    return {
        "metric": metric, "n_cases": int(len(labels)), "strata": n_groups,
        "bootstrap": {
            "iterations": iterations,
            "n_valid": int(valid.sum()),
            "seed": BOOT_SEED,
            "resampling_unit": "patient_group_cluster" if cluster_ids is not None else "case_stratified",
        },
        "cells": {
            name: {"mean": float(observed[k]), "seed_sd": float(per_seed[k].std(ddof=1)) if per_seed.shape[1] > 1 else None,
                   "ci_95": [float(v) for v in np.quantile(boot_valid[:, k], [0.025, 0.975])]}
            for k, name in enumerate(names)
        },
        "contrasts": rows,
    }


# ------------------------------------------------------------------ loading
def _stack(files_by_seed, value_key, policies):
    """files_by_seed: [[path per draw] per seed] -> (scores {policy: [S, D, n]}, labels, records)."""
    slide_ids, scores = None, {p: [] for p in policies}
    for draws in files_by_seed:
        per_policy = {p: [] for p in policies}
        for path in draws:
            payload = json.loads(Path(path).read_text())["policies"]
            for policy in policies:
                records = sorted(payload[policy]["records"], key=lambda r: r["slide_id"])
                ids = [r["slide_id"] for r in records]
                if slide_ids is None:
                    slide_ids, first = ids, records
                if ids != slide_ids:
                    raise ValueError(f"{path}: slide set differs")
                per_policy[policy].append([r[value_key] for r in records])
        for policy in policies:
            scores[policy].append(per_policy[policy])
    return {p: np.asarray(v, dtype=float) for p, v in scores.items()}, first


def _check_same_cases(arm, records, first):
    """Arms of one dataset must share case list and labels (paired contrasts)."""
    key = [(r["slide_id"], r["label"]) for r in records]
    if first.setdefault("cases", key) != key:
        raise ValueError(f"arm {arm}: cases differ from the first arm")


def load_panda(directory: Path, arms, seeds):
    cells, records, first = {}, None, {}
    for arm in arms:
        scores, records = _stack([[directory / f"{arm}_s{s}.json"] for s in seeds], "prediction", (REF, BUDGET, SPATIAL))
        cells.update({(arm, p): v for p, v in scores.items()})
        _check_same_cases(arm, records, first)
    labels = [r["label"] for r in records]
    return cells, labels, [(r["provider"], r["label"]) for r in records]


def load_camelyon(directory: Path, arms, seeds, draws=10, pattern="{arm}_s{seed}_draw{draw}.json"):
    cells, records, first = {}, None, {}
    for arm in arms:
        files = [[directory / pattern.format(arm=arm, seed=s, draw=d) for d in range(draws)] for s in seeds]
        scores, records = _stack(files, "probability", (REF, BUDGET, SPATIAL))
        cells.update({(arm, p): v for p, v in scores.items()})
        _check_same_cases(arm, records, first)
    labels = [r["label"] for r in records]
    return cells, labels, labels


COVERAGE_POLICIES = ("full", "dispersed", "localized", "stratified", "kcenter")


def load_coverage(directory: Path, tags, seeds, dataset="camelyon16", return_slide_ids: bool = False):
    """Binary coverage records -> cells (tag, policy) of P(class 1), shape [S, D, n]; full is tiled over draws."""
    cells, first = {}, {}
    for tag in tags:
        per_policy = {p: [] for p in COVERAGE_POLICIES}
        for seed in seeds:
            cohort = json.loads((directory / f"{dataset}_{tag}_s{seed}_coverage_records.json").read_text())["cohorts"]["test"]
            slides = sorted(cohort["slides"], key=lambda r: r["slide_id"])
            _check_same_cases(tag, slides, first)
            position = {r["slide_id"]: i for i, r in enumerate(slides)}
            draws = 1 + max(r["draw"] for r in cohort["records"])
            logits = {p: np.full((draws, len(slides), 2), np.nan) for p in COVERAGE_POLICIES[1:]}
            for r in cohort["records"]:
                logits[r["policy"]][r["draw"], position[r["slide_id"]]] = r["logits"]
            logits["full"] = np.repeat(np.asarray([r["full_logits"] for r in slides])[None], draws, axis=0)
            for policy, value in logits.items():
                if np.isnan(value).any():
                    raise ValueError(f"{tag} s{seed} {policy}: missing records")
                per_policy[policy].append(1 / (1 + np.exp(value[..., 0] - value[..., 1])))  # softmax[:, 1]
        cells.update({(tag, p): np.stack(v) for p, v in per_policy.items()})
    slide_ids = [sid for sid, _ in first["cases"]]
    labels = [label for _, label in first["cases"]]
    if return_slide_ids:
        return cells, labels, labels, slide_ids
    return cells, labels, labels


def coverage_contrasts(tags, compare):
    rows = []
    for tag in tags:
        rows.append(contrast(f"{tag}:disp-full", (tag, "dispersed"), (tag, "full"), f"{tag}: dispersed − full"))
        for policy in ("localized", "stratified", "kcenter"):
            rows.append(contrast(f"{tag}:{policy}-disp", (tag, policy), (tag, "dispersed"), f"{tag}: {policy} − dispersed"))
    for a, b in compare:
        for policy in COVERAGE_POLICIES:
            rows.append(contrast(f"{a}-{b}:{policy}", (a, policy), (b, policy), f"{policy}: {a} − {b}"))
    return rows


def coverage_table(result: dict, tags, scale: float = 100) -> str:
    lines = ["| model | " + " | ".join(COVERAGE_POLICIES) + " |", "|---|" + "---:|" * len(COVERAGE_POLICIES)]
    for tag in tags:
        values = [result["cells"][f"{tag}|{p}"] for p in COVERAGE_POLICIES]
        lines.append(f"| {tag} | " + " | ".join(
            f"{scale * v['mean']:.2f} ± {scale * (v['seed_sd'] or 0):.2f}" for v in values) + " |")
    return "\n".join(lines) + "\n"


def run_coverage(directory: Path, tags, seeds, compare, metrics=("auroc", "balanced_accuracy"),
                 cluster_by_patient: bool = False):
    cells, labels, strata, slide_ids = load_coverage(directory, tags, seeds, return_slide_ids=True)
    cluster_ids = [sid.rsplit("_node_", 1)[0] for sid in slide_ids] if cluster_by_patient else None
    results = {
        m: analyse(named(cells), labels, strata, m, coverage_contrasts(tags, compare), cluster_ids=cluster_ids)
        for m in metrics
    }
    text = "".join(coverage_table(results[m], tags) + "\n" + markdown(directory.name, results[m]) + "\n" for m in metrics)
    return results, text


def named(cells):
    return {f"{arm}|{policy}": v for (arm, policy), v in cells.items()}


def contrast(cid, a, b, label):
    return {"id": cid, "a": "|".join(a), "b": "|".join(b), "label": label}


def main_table_contrasts(arms, reference_arm):
    rows = []
    for arm in arms:
        rows.append(contrast(f"{arm}:gap", (arm, SPATIAL), (arm, BUDGET), f"{arm}: spatial − budget"))
        if arm != reference_arm:
            for policy in (REF, BUDGET, SPATIAL):
                rows.append(contrast(f"{arm}-{reference_arm}:{policy}", (arm, policy), (reference_arm, policy),
                                     f"{POLICY_LABEL[policy]}: {arm} − {reference_arm}"))
    return rows


# ------------------------------------------------------------------ reporting
def markdown(title: str, result: dict, scale: float = 100) -> str:
    lines = [f"### {title} ({result['metric']}, ×{scale:g}; n={result['n_cases']} cases)", "",
             "| contrast | Δ | 95% CI | p (boot) | p (Holm) | seeds same sign |", "|---|---:|---:|---:|---:|---:|"]
    for row in result["contrasts"]:
        star = " **✓**" if row["significant_holm_0.05"] else ""
        lines.append(
            f"| {row['id']} {row['label']} | {scale * row['delta']:+.2f} | "
            f"[{scale * row['ci_95'][0]:+.2f}, {scale * row['ci_95'][1]:+.2f}] | {row['p_bootstrap']:.4f} | "
            f"{row['p_holm']:.4f}{star} | {row['seeds_same_sign']}/{row['n_seeds']} |")
    return "\n".join(lines) + "\n"


def cell_table(result: dict, arms, scale: float = 100) -> str:
    lines = ["| arm | Ref. | Budget-128 | Spatial-128 |", "|---|---:|---:|---:|"]
    for arm in arms:
        values = [result["cells"][f"{arm}|{p}"] for p in (REF, BUDGET, SPATIAL)]
        lines.append(f"| {arm} | " + " | ".join(
            f"{scale * v['mean']:.2f} ± {scale * (v['seed_sd'] or 0):.2f}" for v in values) + " |")
    return "\n".join(lines) + "\n"


def run_main(out: Path):
    panda_arms = ["full", "random", "spatial", "matched", "matched_heavy", "kl", "minimax", "worst"]
    cells, labels, strata = load_panda(ROOT / "artifacts/results/panda/objective_matrix", panda_arms, MAIN_SEEDS)
    alpha_dir = ROOT / "artifacts/results/panda/alpha_sweep"
    extra, *_ = load_panda(alpha_dir, ["alpha200"], MAIN_SEEDS)
    cells.update(extra)
    panda_arms.append("alpha200")
    panda = analyse(named(cells), labels, strata, "qwk", main_table_contrasts(panda_arms, "full"))
    cam_arms = ["reference", "matched"]
    cells, labels, strata = load_camelyon(ROOT / "artifacts/results/camelyon16", cam_arms, MAIN_SEEDS)
    camelyon = {m: analyse(named(cells), labels, strata, m, main_table_contrasts(cam_arms, "reference"))
                for m in ("auroc", "balanced_accuracy")}
    return {"panda": panda, "camelyon16": camelyon}, (
        "## PANDA objective matrix (QWK)\n\n" + cell_table(panda, panda_arms) + "\n" + markdown("PANDA", panda)
        + "\n## CAMELYON16\n\n" + cell_table(camelyon["auroc"], cam_arms) + "\n" + markdown("CAMELYON16", camelyon["auroc"])
        + "\n" + cell_table(camelyon["balanced_accuracy"], cam_arms) + "\n"
        + markdown("CAMELYON16", camelyon["balanced_accuracy"]))


def run_confirmatory(out: Path, seeds=CONFIRM_SEEDS):
    base = ROOT / "artifacts/results/confirmatory_frozen_alpha"
    p_arms = ["full", "matched_heavy", "worst"]
    p_cells, p_labels, p_strata = load_panda(base / "panda", p_arms, seeds)
    c_arms = ["reference", "matched"]
    c_cells, c_labels, c_strata = load_camelyon(base / "camelyon16", c_arms, seeds)
    panda_family = [
        contrast("P1", ("full", SPATIAL), ("full", BUDGET), "reference-only: spatial − budget"),
        contrast("P2", ("matched_heavy", SPATIAL), ("full", SPATIAL), "spatial: matched(α=1) − reference-only"),
        contrast("P3", ("matched_heavy", SPATIAL), ("matched_heavy", BUDGET), "matched(α=1): spatial − budget"),
        contrast("P4", ("worst", SPATIAL), ("matched_heavy", SPATIAL), "spatial: worst − matched(α=1)"),
        contrast("P5", ("matched_heavy", REF), ("full", REF), "reference: matched(α=1) − reference-only"),
    ]
    camelyon_family = [
        contrast("C1", ("reference", SPATIAL), ("reference", BUDGET), "reference-only: spatial − budget"),
        contrast("C2", ("matched", SPATIAL), ("reference", SPATIAL), "spatial: matched − reference-only"),
        contrast("C3", ("matched", SPATIAL), ("matched", BUDGET), "matched: spatial − budget"),
    ]
    panda = analyse(named(p_cells), p_labels, p_strata, "qwk", panda_family)
    camelyon = analyse(named(c_cells), c_labels, c_strata, "auroc", camelyon_family)
    # One Holm family across both datasets (m = 8), as pre-registered.
    rows = panda["contrasts"] + camelyon["contrasts"]
    for row, adjusted in zip(rows, holm([r["p_bootstrap"] for r in rows])):
        row["p_holm"] = float(adjusted)
        row["significant_holm_0.05"] = bool(adjusted < 0.05)
    return {"seeds": list(seeds), "holm_family_size": len(rows), "panda": panda, "camelyon16": camelyon}, (
        "## PANDA (QWK)\n\n" + cell_table(panda, p_arms) + "\n" + markdown("PANDA", panda)
        + "\n## CAMELYON16 (AUROC)\n\n" + cell_table(camelyon, c_arms) + "\n" + markdown("CAMELYON16", camelyon))


def run_camelyon(directory: Path, arms, seeds, draws, reference_arm, metrics=("auroc", "balanced_accuracy")):
    cells, labels, strata = load_camelyon(directory, arms, seeds, draws)
    results = {m: analyse(named(cells), labels, strata, m, main_table_contrasts(arms, reference_arm)) for m in metrics}
    text = "".join(cell_table(results[m], arms) + "\n" + markdown(directory.name, results[m]) + "\n" for m in metrics)
    return results, text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("main", "confirmatory", "camelyon", "coverage"))
    parser.add_argument("--tags", nargs="*", help="coverage task: record tags")
    parser.add_argument("--compare", nargs="*", default=[], help="coverage task: tagA:tagB pairs (A − B)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dir", type=Path, help="camelyon task: records directory")
    parser.add_argument("--arms", nargs="*")
    parser.add_argument("--seeds", nargs="*", type=int)
    parser.add_argument("--draws", type=int, default=10)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.task == "main":
        result, text = run_main(args.output_dir)
    elif args.task == "confirmatory":
        result, text = run_confirmatory(args.output_dir)
    elif args.task == "coverage":
        result, text = run_coverage(args.dir, args.tags, args.seeds, [c.split(":") for c in args.compare])
    else:
        result, text = run_camelyon(args.dir, args.arms, args.seeds, args.draws, args.arms[0])
    name = args.name or f"{args.task}_holm_bootstrap"
    (args.output_dir / f"{name}.json").write_text(json.dumps(result, indent=2))
    (args.output_dir / f"{name}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
