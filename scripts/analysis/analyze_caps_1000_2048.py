#!/usr/bin/env python3
"""Review #3 Experiment 4: Real toolkit default inference caps — cap-1000 (Prov-GigaPath)
and cap-2048 (Patho-Bench) vs. full bag, cap-512, and cap-128 across C16 UNI2-h, C16 Virchow2,
and C17 LOCO, plus same-budget mitigation at 1000 and 2048 where evaluated.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))

from summarize_frontend_shift_unified import (  # noqa: E402
    _cell_matrices,
    bootstrap_weights,
    ci,
    cohort_rng,
    eval_metrics_from_avg,
    extract_scores,
)


def summarize_caps(df: pd.DataFrame, rng_name: str, variants: list[str]) -> dict:
    centers = sorted(df.center.unique())
    per_c = {v: [] for v in ["full"] + variants}
    ret_small = {v: [] for v in ["full"] + variants}

    for c in centers:
        g = df[df.center == c]
        slides = g.drop_duplicates("slide_id").set_index("slide_id").sort_index()
        weights = bootstrap_weights(slides.reset_index(), cohort_rng(rng_name, int(c)))
        label = slides.label.values
        small = (label == 1) & slides.stage.str.lower().isin(["micro", "itc"]).values
        for v in ["full"] + variants:
            scores, _ = extract_scores(g, slides.index, (v, False, "full"), "single_draw")
            comp, hit_pos = _cell_matrices(scores, label)
            per_c[v].append(eval_metrics_from_avg(comp, hit_pos, label, small, weights))
            sub = g[(g.variant == v) & (~g.control) & (g.train_arm == "full")]
            sm = sub[(sub.label == 1) & sub.stage.str.lower().isin(["micro", "itc"]) & (sub.reference_tumor_patches > 0)]
            ret_small[v].append(float((sm.selected_tumor_patches > 0).mean() * 100.0) if len(sm) else np.nan)

    ref = per_c["full"]
    out = {}
    for v in ["full"] + variants:
        cur = per_c[v]
        entry = {"small_tumor_retained_pct": float(np.nanmean(ret_small[v]))}
        for metric in ("auroc", "bacc", "sens", "spec", "small_sens"):
            v_abs = np.all([x[f"valid_{metric}"] for x in cur], axis=0)
            v_ref = np.all([x[f"valid_{metric}"] for x in ref], axis=0)
            entry[metric] = ci(np.mean([x[metric] for x in cur], axis=0), v_abs)
            entry[f"d_{metric}_vs_full"] = ci(
                np.mean([x[metric] - r[metric] for x, r in zip(cur, ref)], axis=0), v_abs & v_ref
            )
        out[v] = entry
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--caps-dir", type=Path, default=ROOT / "artifacts/results/review3/caps_1000_2048")
    parser.add_argument("--c16-uni2-p1", type=Path, default=ROOT / "artifacts/results/review3/c16_valloss/p1_c16_full.csv")
    parser.add_argument("--c16-v2-p1", type=Path, default=ROOT / "artifacts/results/frontend_shift_c/p0d_records/c16_virchow2.csv")
    parser.add_argument("--c17-p1-dir", type=Path, default=ROOT / "artifacts/results/frontend_shift_pilot/p1_records")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts/results/review3/caps_1000_2048")
    args = parser.parse_args()

    def load_merged(files: list[Path]) -> pd.DataFrame:
        dfs = [pd.read_csv(f, dtype={"slide_id": str, "patient": str}) for f in files if f.exists()]
        df = pd.concat(dfs, ignore_index=True)
        df["variant"] = df["variant"].replace({"cap512_random": "cap512", "cap128_random": "cap128"})
        return df.drop_duplicates(subset=["slide_id", "train_arm", "variant", "control", "draw", "seed"], keep="first")

    c16_u = load_merged([args.caps_dir / "p1_c16_uni2_caps1k2k.csv", args.c16_uni2_p1])
    c16_v = load_merged([args.caps_dir / "p1_c16_virchow2_caps1k2k.csv", args.c16_v2_p1])
    c17_files = [args.caps_dir / f"p1_c17_loco{c}_caps1k2k.csv" for c in range(5)] + [
        args.c17_p1_dir / f"c17_center{c}_trainfull.csv" for c in range(5)
    ]
    c17_u = load_merged(c17_files)

    payload = {
        "random_caps": {
            "CAMELYON16_UNI2": summarize_caps(c16_u, "CAMELYON16", ["cap2048", "cap1000", "cap512", "cap128"]),
            "CAMELYON16_Virchow2": summarize_caps(c16_v, "CAMELYON16_Virchow2", ["cap2048", "cap1000", "cap512", "cap128"]),
            "CAMELYON17_UNI2": summarize_caps(c17_u, "CAMELYON17", ["cap2048", "cap1000", "cap512", "cap128"]),
        },
        "mitigation_1k2k": {},
    }

    for cname, mfile, rname in [
        ("CAMELYON16_UNI2", args.caps_dir / "mit_c16_uni2_caps1k2k.csv", "CAMELYON16"),
        ("CAMELYON16_Virchow2", args.caps_dir / "mit_c16_virchow2_caps1k2k.csv", "CAMELYON16_Virchow2"),
    ]:
        if mfile.exists():
            mdf = pd.read_csv(mfile, dtype={"slide_id": str, "patient": str})
            vlist = [v for v in (
                "cap2048_random", "cap2048_stratified", "cap2048_kcenter", "cap2048_topk",
                "cap1000_random", "cap1000_stratified", "cap1000_kcenter", "cap1000_topk",
            ) if v in set(mdf.variant.unique())]
            payload["mitigation_1k2k"][cname] = summarize_caps(mdf, rname, vlist)

    lines = ["# Review #3 Exp 4: Real Toolkit Default Inference Caps (cap-1000 / cap-2048)", ""]
    for cname, res in payload["random_caps"].items():
        lines.append(f"## {cname} (random caps)")
        lines.append("| Variant | AUROC (Δ [95% CI]) | BAcc (Δ [95% CI]) | Sens (Δ) | Small-Sens (Δ) | Small-Lesion Retained |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for v, d in res.items():
            da = d["d_auroc_vs_full"]
            db = d["d_bacc_vs_full"]
            lines.append(
                f"| {v} | {d['auroc']['estimate']:.2f} ({da['estimate']:+.2f} [{da['ci_low']:.2f}, {da['ci_high']:.2f}]) | "
                f"{d['bacc']['estimate']:.2f} ({db['estimate']:+.2f} [{db['ci_low']:.2f}, {db['ci_high']:.2f}]) | "
                f"{d['sens']['estimate']:.2f} ({d['d_sens_vs_full']['estimate']:+.2f}) | "
                f"{d['small_sens']['estimate']:.2f} ({d['d_small_sens_vs_full']['estimate']:+.2f}) | "
                f"{d['small_tumor_retained_pct']:.1f}% |"
            )
        lines.append("")

    for cname, res in payload["mitigation_1k2k"].items():
        lines.append(f"## {cname} (same-budget mitigation at 2048 & 1000)")
        lines.append("| Variant | AUROC (Δ) | BAcc (Δ) | Sens (Δ) | Small-Sens (Δ) | Small-Lesion Retained |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for v, d in res.items():
            lines.append(
                f"| {v} | {d['auroc']['estimate']:.2f} ({d['d_auroc_vs_full']['estimate']:+.2f}) | "
                f"{d['bacc']['estimate']:.2f} ({d['d_bacc_vs_full']['estimate']:+.2f}) | "
                f"{d['sens']['estimate']:.2f} ({d['d_sens_vs_full']['estimate']:+.2f}) | "
                f"{d['small_sens']['estimate']:.2f} ({d['d_small_sens_vs_full']['estimate']:+.2f}) | "
                f"{d['small_tumor_retained_pct']:.1f}% |"
            )
        lines.append("")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    (args.out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
