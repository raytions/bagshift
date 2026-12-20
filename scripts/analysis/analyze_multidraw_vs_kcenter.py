#!/usr/bin/env python3
"""Review #3 Experiment 3: Head-to-head comparison of single-model 10-draw random cap
averaging vs. same-budget k-center vs. 5-seed ensemble vs. full bag across C16 UNI2-h,
C16 Virchow2, and C17 LOCO.

Reports BOTH ranking (AUROC) and operating-point metrics:
  - Fixed tau=0.5 (BAcc, Sens, Spec, Small-Sens)
  - Validation-recalibrated Youden & Spec>=95% (where validation predictions exist: C16 UNI2, C17 LOCO)
  - Measured isolated RTX 3090 + CPU end-to-end latency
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

from analyze_threshold_recalibration import (  # noqa: E402
    fit_spec_threshold,
    fit_youden_threshold,
    load_all_val,
    weighted_op_metrics,
)
from summarize_frontend_shift_unified import (  # noqa: E402
    _cell_matrices,
    bootstrap_weights,
    ci,
    cohort_rng,
    eval_metrics_from_avg,
    extract_scores,
)


def _eval_recal_for_mode(
    test_df: pd.DataFrame,
    val_df: pd.DataFrame,
    slides: pd.DataFrame,
    label: np.ndarray,
    small: np.ndarray,
    weights: np.ndarray,
    test_key: tuple[str, bool, str],
    val_variant: str,
    agg_mode: str,
    rule: str,
) -> dict[str, np.ndarray]:
    """Evaluate validation-recalibrated thresholds for single_draw or draw_ensemble."""
    variant, control, arm = test_key
    t_sub = test_df[(test_df.variant == variant) & (test_df.control == control) & (test_df.train_arm == arm)]
    v_sub = val_df[(val_df.variant == val_variant) & (val_df.train_arm == arm)]

    # Fit per-seed thresholds on validation split matching agg_mode
    taus: dict[int, float] = {}
    for seed, g in v_sub.groupby("seed"):
        if agg_mode == "draw_ensemble":
            # Average 10 validation draws per slide for each seed
            gv = g.groupby("slide_id", as_index=False).agg(probability=("probability", "mean"), label=("label", "first"))
            scores, labs = gv.probability.values, gv.label.values
        else:
            scores, labs = g.probability.values, g.label.values
        if rule == "youden":
            taus[int(seed)] = fit_youden_threshold(scores, labs)
        elif rule == "spec95":
            taus[int(seed)] = fit_spec_threshold(scores, labs, 0.95)
        else:
            raise ValueError(rule)

    if agg_mode == "draw_ensemble":
        piv = t_sub.groupby(["seed", "slide_id"], as_index=False)["probability"].mean().pivot(
            index="seed", columns="slide_id", values="probability"
        )[slides.index]
        hits = np.mean([(row.values >= taus[int(seed)]).astype(float) for seed, row in piv.iterrows()], axis=0)
    else:
        piv = t_sub.pivot(index=["seed", "draw"], columns="slide_id", values="probability")[slides.index]
        hits = np.mean([(row.values >= taus[int(seed)]).astype(float) for (seed, _), row in piv.iterrows()], axis=0)
    return weighted_op_metrics(hits, label, small, weights)


def analyse_cohort(
    name: str,
    df: pd.DataFrame,
    val_df: pd.DataFrame | None,
    rng_name: str,
) -> dict:
    # Compare methods against single-model full bag ("full", False, "full", "single_draw")
    methods = [
        ("full_single", ("full", False, "full"), "single_draw", "full"),
        ("cap512_random_1draw", ("cap512_random", False, "full"), "single_draw", "cap512"),
        ("cap512_random_10draw", ("cap512_random", False, "full"), "draw_ensemble", "cap512"),
        ("cap512_kcenter_1draw", ("cap512_kcenter", False, "full"), "single_draw", None),
        ("cap512_random_5seed_ens", ("cap512_random", False, "full"), "seed_ensemble", None),
        ("cap512_random_10draw_5seed", ("cap512_random", False, "full"), "draw_seed_ensemble", None),
        ("cap128_random_1draw", ("cap128_random", False, "full"), "single_draw", "cap128"),
        ("cap128_random_10draw", ("cap128_random", False, "full"), "draw_ensemble", "cap128"),
        ("cap128_kcenter_1draw", ("cap128_kcenter", False, "full"), "single_draw", None),
        ("cap128_random_5seed_ens", ("cap128_random", False, "full"), "seed_ensemble", None),
    ]

    centers = sorted(df.center.unique())
    per_c = {m[0]: [] for m in methods}
    recal_youden = {m[0]: [] for m in methods}
    recal_spec95 = {m[0]: [] for m in methods}

    for c in centers:
        g = df[df.center == c]
        slides = g.drop_duplicates("slide_id").set_index("slide_id").sort_index()
        weights = bootstrap_weights(slides.reset_index(), cohort_rng(rng_name, int(c)))
        label = slides.label.values
        small = (label == 1) & slides.stage.str.lower().isin(["micro", "itc"]).values
        vc = val_df[val_df.fold_center == c] if val_df is not None else None

        for mname, key, agg_mode, val_var in methods:
            scores, _ = extract_scores(g, slides.index, key, agg_mode)
            comp, hit_pos = _cell_matrices(scores, label)
            m = eval_metrics_from_avg(comp, hit_pos, label, small, weights)
            per_c[mname].append(m)

            if vc is not None and val_var is not None and agg_mode in ("single_draw", "draw_ensemble"):
                recal_youden[mname].append(
                    _eval_recal_for_mode(g, vc, slides, label, small, weights, key, val_var, agg_mode, "youden")
                )
                recal_spec95[mname].append(
                    _eval_recal_for_mode(g, vc, slides, label, small, weights, key, val_var, agg_mode, "spec95")
                )

    ref = per_c["full_single"]
    out = {}
    for mname, _, _, _ in methods:
        cur = per_c[mname]
        entry = {}
        for metric in ("auroc", "bacc", "sens", "spec", "small_sens"):
            v_abs = np.all([x[f"valid_{metric}"] for x in cur], axis=0)
            v_ref = np.all([x[f"valid_{metric}"] for x in ref], axis=0)
            arr_abs = np.mean([x[metric] for x in cur], axis=0)
            arr_diff = np.mean([x[metric] - r[metric] for x, r in zip(cur, ref)], axis=0)
            entry[metric] = ci(arr_abs, v_abs)
            entry[f"d_{metric}_vs_full"] = ci(arr_diff, v_abs & v_ref)

        # Paired vs 1-draw random at same budget
        if mname.startswith("cap512_") and mname != "cap512_random_1draw":
            base_rand = per_c["cap512_random_1draw"]
            for metric in ("auroc", "bacc", "sens", "small_sens"):
                v_ok = np.all([x[f"valid_{metric}"] & r[f"valid_{metric}"] for x, r in zip(cur, base_rand)], axis=0)
                diff = np.mean([x[metric] - r[metric] for x, r in zip(cur, base_rand)], axis=0)
                entry[f"d_{metric}_vs_rand"] = ci(diff, v_ok)
        if mname.startswith("cap128_") and mname != "cap128_random_1draw":
            base_rand = per_c["cap128_random_1draw"]
            for metric in ("auroc", "bacc", "sens", "small_sens"):
                v_ok = np.all([x[f"valid_{metric}"] & r[f"valid_{metric}"] for x, r in zip(cur, base_rand)], axis=0)
                diff = np.mean([x[metric] - r[metric] for x, r in zip(cur, base_rand)], axis=0)
                entry[f"d_{metric}_vs_rand"] = ci(diff, v_ok)

        # Paired 10-draw vs k-center at same budget
        if mname == "cap512_random_10draw":
            kc = per_c["cap512_kcenter_1draw"]
            for metric in ("auroc", "bacc", "sens", "small_sens"):
                v_ok = np.all([x[f"valid_{metric}"] & r[f"valid_{metric}"] for x, r in zip(cur, kc)], axis=0)
                diff = np.mean([x[metric] - r[metric] for x, r in zip(cur, kc)], axis=0)
                entry[f"d_{metric}_vs_kcenter"] = ci(diff, v_ok)
        if mname == "cap128_random_10draw":
            kc = per_c["cap128_kcenter_1draw"]
            for metric in ("auroc", "bacc", "sens", "small_sens"):
                v_ok = np.all([x[f"valid_{metric}"] & r[f"valid_{metric}"] for x, r in zip(cur, kc)], axis=0)
                diff = np.mean([x[metric] - r[metric] for x, r in zip(cur, kc)], axis=0)
                entry[f"d_{metric}_vs_kcenter"] = ci(diff, v_ok)

        # Recalibrated operating-point metrics
        if recal_youden[mname]:
            ry = recal_youden[mname]
            ry_ref = recal_youden["full_single"]
            entry["youden_recal"] = {}
            for metric in ("bacc", "sens", "spec", "small_sens"):
                v_ok = np.all([x[f"valid_{metric}"] & r[f"valid_{metric}"] for x, r in zip(ry, ry_ref)], axis=0)
                entry["youden_recal"][metric] = ci(np.mean([x[metric] for x in ry], axis=0), v_ok)
                entry["youden_recal"][f"d_{metric}_vs_full"] = ci(
                    np.mean([x[metric] - r[metric] for x, r in zip(ry, ry_ref)], axis=0), v_ok
                )
        if recal_spec95[mname]:
            rs = recal_spec95[mname]
            rs_ref = recal_spec95["full_single"]
            entry["spec95_recal"] = {}
            for metric in ("bacc", "sens", "spec", "small_sens"):
                v_ok = np.all([x[f"valid_{metric}"] & r[f"valid_{metric}"] for x, r in zip(rs, rs_ref)], axis=0)
                entry["spec95_recal"][metric] = ci(np.mean([x[metric] for x in rs], axis=0), v_ok)
                entry["spec95_recal"][f"d_{metric}_vs_full"] = ci(
                    np.mean([x[metric] - r[metric] for x, r in zip(rs, rs_ref)], axis=0), v_ok
                )
        out[mname] = entry
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--c16-uni2-mit-csv", type=Path, required=True)
    parser.add_argument("--c16-virchow2-mit-csv", type=Path, default=ROOT / "artifacts/results/frontend_shift_c/p0d_records/c16_virchow2.csv")
    parser.add_argument("--c17-mit-dir", type=Path, default=ROOT / "artifacts/results/frontend_shift_c/p0d_records")
    parser.add_argument("--override-val", nargs="*", type=Path, default=None)
    parser.add_argument("--timing-json", type=Path, default=ROOT / "artifacts/results/frontend_shift_c/p0d_records/timing_c16_uni2_vectorized.json")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts/results/review3/multidraw_vs_kcenter")
    args = parser.parse_args()

    val_df = load_all_val(ROOT / "artifacts/results/frontend_shift_c/p0b_val_records", args.override_val)
    timing = json.loads(args.timing_json.read_text()) if args.timing_json.exists() else {}

    cohorts = {
        "CAMELYON16_UNI2": (
            pd.read_csv(args.c16_uni2_mit_csv, dtype={"slide_id": str, "patient": str}),
            val_df[val_df.dataset == "CAMELYON16"],
            "CAMELYON16",
        ),
        "CAMELYON16_Virchow2": (
            pd.read_csv(args.c16_virchow2_mit_csv, dtype={"slide_id": str, "patient": str}),
            None,
            "CAMELYON16_Virchow2",
        ),
        "CAMELYON17_UNI2": (
            pd.concat(
                [pd.read_csv(args.c17_mit_dir / f"c17_center{c}.csv", dtype={"slide_id": str, "patient": str}) for c in range(5)],
                ignore_index=True,
            ),
            val_df[val_df.dataset == "CAMELYON17"],
            "CAMELYON17",
        ),
    }

    payload = {"timing_ms": timing, "cohorts": {}}
    lines = ["# Review #3 Exp 3: Single-Model 10-Draw Averaging vs. k-Center vs. 5-Seed Ensemble", ""]
    for cname, (df, vdf, rng_name) in cohorts.items():
        res = analyse_cohort(cname, df, vdf, rng_name)
        payload["cohorts"][cname] = res
        lines.append(f"## {cname}")
        lines.append("| Method | AUROC (Δ vs full) | τ=0.5 BAcc (Δ) | τ=0.5 Sens (Δ) | τ=0.5 Small (Δ) | Youden-recal BAcc (Δ) | Spec95-recal Sens (Δ) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for mname, d in res.items():
            y_str = f"{d['youden_recal']['bacc']['estimate']:.2f} ({d['youden_recal']['d_bacc_vs_full']['estimate']:+.2f})" if "youden_recal" in d else "--"
            s_str = f"{d['spec95_recal']['sens']['estimate']:.2f} ({d['spec95_recal']['d_sens_vs_full']['estimate']:+.2f})" if "spec95_recal" in d else "--"
            lines.append(
                f"| {mname} | {d['auroc']['estimate']:.2f} ({d['d_auroc_vs_full']['estimate']:+.2f}) | "
                f"{d['bacc']['estimate']:.2f} ({d['d_bacc_vs_full']['estimate']:+.2f}) | "
                f"{d['sens']['estimate']:.2f} ({d['d_sens_vs_full']['estimate']:+.2f}) | "
                f"{d['small_sens']['estimate']:.2f} ({d['d_small_sens_vs_full']['estimate']:+.2f}) | "
                f"{y_str} | {s_str} |"
            )
        lines.append("")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    (args.out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
