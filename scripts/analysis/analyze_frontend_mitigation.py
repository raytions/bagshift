#!/usr/bin/env python3
"""Plan C (P0-d): Analyze same-budget mitigation comparison (budgets 512 & 128 + K1 boundary)
under the unified single-draw per-seed paired bootstrap protocol.

Computes:
  1. Absolute single-draw metrics (AUROC, BAcc, Sens, Spec, SmallSens, Tumor Retention)
     for full, K1, K1_kcenter512, and at budgets 512/128: random, stratified, kcenter, topk.
  2. Paired differences vs full bag (variant - full) with 95% bootstrap CIs (including kcenter - full!).
  3. Paired differences vs same-budget random cap (mitigation - random) with 95% bootstrap CIs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from summarize_frontend_shift_unified import (
    _cell_matrices,
    bootstrap_weights,
    ci,
    cohort_rng,
    eval_metrics_from_avg,
    extract_scores,
)

ROOT = Path(__file__).resolve().parents[2]


def analyse_dataset(records: pd.DataFrame, dataset_name: str = "") -> tuple[dict, pd.DataFrame]:
    variants = sorted(records.variant.unique())
    contrasts = []
    # Every variant vs full
    for v in variants:
        if v != "full":
            contrasts.append((f"{v} - full", (v, False, "full"), ("full", False, "full")))
    # Every mitigation vs same-budget random
    for b in (512, 128):
        for m in ("stratified", "kcenter", "topk"):
            v = f"cap{b}_{m}"
            r = f"cap{b}_random"
            if v in variants and r in variants:
                contrasts.append((f"{v} - {r}", (v, False, "full"), (r, False, "full")))
    if "K1_kcenter512" in variants and "K1" in variants:
        contrasts.append(("K1_kcenter512 - K1", ("K1_kcenter512", False, "full"), ("K1", False, "full")))

    per_center = {}
    for c, g in records.groupby("center"):
        slides = g.drop_duplicates("slide_id").set_index("slide_id").sort_index()
        weights = bootstrap_weights(slides.reset_index(), cohort_rng(dataset_name, int(c)))
        label = slides.label.values
        small = (label == 1) & slides.stage.str.lower().isin(["micro", "itc"]).values
        cache = {}

        def get_m(k):
            if k not in cache:
                scores, _ = extract_scores(g, slides.index, k, "single_draw")
                comp, hit_pos = _cell_matrices(scores, label)
                cache[k] = eval_metrics_from_avg(comp, hit_pos, label, small, weights)
            return cache[k]

        c_out = {}
        for name, ka, kb in contrasts:
            ma, mb = get_m(ka), get_m(kb)
            entry = {}
            for metric in ("auroc", "bacc", "sens", "spec", "small_sens"):
                entry[metric] = ma[metric] - mb[metric]
                entry[f"{metric}_a"] = float(ma[metric][0])
                entry[f"{metric}_b"] = float(mb[metric][0])
                entry[f"valid_{metric}"] = ma[f"valid_{metric}"] & mb[f"valid_{metric}"]
            c_out[name] = entry
        per_center[c] = c_out

    summary = {}
    rows = []
    groups = list(per_center.values())
    for name, _, _ in contrasts:
        res = {}
        for metric in ("auroc", "bacc", "sens", "spec", "small_sens"):
            valid = np.all([g[name][f"valid_{metric}"] for g in groups], axis=0)
            vals = np.mean([g[name][metric] for g in groups], axis=0)
            res[metric] = ci(vals, valid)
            res[f"{metric}_a"] = float(np.mean([g[name][f"{metric}_a"] for g in groups]))
            res[f"{metric}_b"] = float(np.mean([g[name][f"{metric}_b"] for g in groups]))
        summary[name] = res
        rows.append({
            "contrast": name,
            "auroc_a": round(res["auroc_a"], 2), "auroc_b": round(res["auroc_b"], 2),
            "d_auroc": round(res["auroc"]["estimate"], 2),
            "auroc_ci": f"[{res['auroc']['ci_low']:.2f}, {res['auroc']['ci_high']:.2f}]",
            "bacc_a": round(res["bacc_a"], 2), "bacc_b": round(res["bacc_b"], 2),
            "d_bacc": round(res["bacc"]["estimate"], 2),
            "bacc_ci": f"[{res['bacc']['ci_low']:.2f}, {res['bacc']['ci_high']:.2f}]",
            "sens_a": round(res["sens_a"], 2), "sens_b": round(res["sens_b"], 2),
            "d_sens": round(res["sens"]["estimate"], 2),
            "sens_ci": f"[{res['sens']['ci_low']:.2f}, {res['sens']['ci_high']:.2f}]",
            "spec_a": round(res["spec_a"], 2), "spec_b": round(res["spec_b"], 2),
            "small_a": round(res["small_sens_a"], 2), "small_b": round(res["small_sens_b"], 2),
            "d_small": round(res["small_sens"]["estimate"], 2),
            "small_ci": f"[{res['small_sens']['ci_low']:.2f}, {res['small_sens']['ci_high']:.2f}]",
        })

    # Tumor retention on annotated positives (first seed)
    first_seed = records.seed.iloc[0]
    ret_rows = []
    for v, g in records[(records.seed == first_seed) & (records.label == 1) & (records.annotated) & (records.reference_tumor_patches > 0)].groupby("variant"):
        for stage, sg in g.groupby("stage"):
            ret_rows.append({
                "variant": v, "stage": stage, "n_annotated": int(sg.slide_id.nunique()),
                "lesion_retained": round(100.0 * float((sg.selected_tumor_patches > 0).mean()), 1),
                "tumor_patch_share": round(100.0 * float((sg.selected_tumor_patches / sg.reference_tumor_patches).mean()), 1),
            })
    return {"contrasts": summary, "retention": ret_rows}, pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record-dir", type=Path, default=ROOT / "artifacts/results/frontend_shift_c/p0d_records")
    parser.add_argument("--c16-uni2-csv", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts/results/frontend_shift_c/p0d_mitigation")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_summary = {}
    all_rows = []

    groups = {
        "CAMELYON16_UNI2": [args.c16_uni2_csv or (args.record_dir / "c16_uni2.csv")],
        "CAMELYON16_Virchow2": [args.record_dir / "c16_virchow2.csv"],
        "CAMELYON17_UNI2": [args.record_dir / f"c17_center{c}.csv" for c in range(5)],
    }
    for name, files in groups.items():
        if not all(f.exists() for f in files):
            print(f"Skipping {name} (missing files)")
            continue
        df = pd.concat([pd.read_csv(f, dtype={"slide_id": str, "patient": str}) for f in files], ignore_index=True)
        res, table = analyse_dataset(df, name)
        all_summary[name] = res
        table.insert(0, "cohort", name)
        all_rows.append(table)
        print(f"\n=== {name} ===")
        print(table[["contrast", "auroc_a", "d_auroc", "auroc_ci", "d_bacc", "bacc_ci", "d_sens", "sens_ci", "d_small", "small_ci"]].to_string(index=False))

    (args.out_dir / "summary.json").write_text(json.dumps(all_summary, indent=2) + "\n")
    if all_rows:
        pd.concat(all_rows, ignore_index=True).to_csv(args.out_dir / "mitigation_table.csv", index=False)


if __name__ == "__main__":
    main()
