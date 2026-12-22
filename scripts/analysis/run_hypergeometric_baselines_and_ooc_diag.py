#!/usr/bin/env python3
"""Hypergeometric analytical baseline comparisons and CAMELYON17 OOC FPR diagnostics.

Reads the frozen 20-point (b, K) empirical and analytical grid results for CAMELYON16
and unified validation-selection CAMELYON17 LOCO, and produces:
  1. Honest 20-point grid comparisons between the hypergeometric model and simple
     monotonic/coverage regressions fitted by leave-one-out cross-validation (LOO-CV):
       - Linear coverage proxy: min(1, b*K / N_med)
       - Log-budget-draws proxy: log(b*K)
       - Two-parameter log-linear regression: OLS(log b, log K)
  2. Exact per-center decomposition of the CAMELYON17 b=512, K=1 out-of-center (OOC)
     Noisy-OR FPR gap (0.66% predicted vs 5.24% empirical), separating cross-center
     baseline shift (Center 4 = 23.18% vs Centers 0-3 = 0.43%-1.50%; val weighted 1.82%)
     from K=1 mean-field exceedance shrinkage (1.82% -> 0.66%).
  3. Complete summary of OOC, conditional K-extrapolation, and full-anchored goodness-of-fit
     (Pearson r, MAE, R^2) across all analytical quantities.

Writes:
  artifacts/results/plan_a/revision_truth/hypergeometric_diagnostics_and_baselines.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bagshift.theory import goodness_of_fit  # noqa: E402


def loo_ols_predictions(design_matrix: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact leave-one-out OLS predictions via hat-matrix identity (with safe fallback)."""
    x = np.asarray(design_matrix, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    n = len(yv)
    preds = np.empty(n, dtype=np.float64)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        coef, *_ = np.linalg.lstsq(x[mask], yv[mask], rcond=None)
        preds[i] = float(x[i] @ coef)
    return preds


def evaluate_baseline_suite(
    budgets: np.ndarray,
    ks: np.ndarray,
    y_emp: np.ndarray,
    n_med: float,
    hypergeo_models: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Compare hypergeometric predictions against LOO-CV monotonic coverage regressions."""
    ones = np.ones_like(budgets, dtype=np.float64)
    cov_lin = np.minimum(1.0, (budgets * ks) / float(n_med))
    log_bk = np.log(budgets * ks)
    log_b = np.log(budgets)
    log_k = np.log(ks)

    baselines_x = {
        "min_1_bK_over_N": np.column_stack([ones, cov_lin]),
        "log_bK": np.column_stack([ones, log_bk]),
        "ols_log_b_log_K": np.column_stack([ones, log_b, log_k]),
    }

    out: dict[str, Any] = {
        "n_grid_points": int(len(y_emp)),
        "median_bag_size_n_med": float(n_med),
        "hypergeometric_models": {},
        "monotonic_baselines_loo": {},
    }

    for name, yp in hypergeo_models.items():
        gof = goodness_of_fit(y_emp, yp)
        out["hypergeometric_models"][name] = {
            "r2": float(gof["r2"]),
            "mae": float(gof["mae"]),
            "rmse": float(gof["rmse"]),
            "pearson_r": float(gof["pearson_r"]),
            "evaluation_mode": "out_of_sample_analytical_no_test_grid_fit",
        }

    for name, xmat in baselines_x.items():
        loo_pred = loo_ols_predictions(xmat, y_emp)
        gof_loo = goodness_of_fit(y_emp, loo_pred)
        # Also compute in-sample OLS fit solely for reference alongside primary LOO-CV
        coef_full, *_ = np.linalg.lstsq(xmat, y_emp, rcond=None)
        in_pred = xmat @ coef_full
        gof_in = goodness_of_fit(y_emp, in_pred)
        out["monotonic_baselines_loo"][name] = {
            "loo_r2": float(gof_loo["r2"]),
            "loo_mae": float(gof_loo["mae"]),
            "loo_rmse": float(gof_loo["rmse"]),
            "loo_pearson_r": float(gof_loo["pearson_r"]),
            "insample_r2": float(gof_in["r2"]),
            "insample_mae": float(gof_in["mae"]),
            "insample_pearson_r": float(gof_in["pearson_r"]),
            "insample_coefficients": [float(c) for c in coef_full],
            "evaluation_mode": "leave_one_out_cv_on_20_test_grid_points",
        }
    return out


def build_diagnostics(
    c16_theory_path: Path,
    c17_theory_path: Path,
) -> dict[str, Any]:
    th16 = json.loads(c16_theory_path.read_text(encoding="utf-8"))["CAMELYON16"]
    th17 = json.loads(c17_theory_path.read_text(encoding="utf-8"))

    # 1. CAMELYON16 20-point grid baselines
    g16 = th16["grid"]
    b16 = np.array([float(r["budget"]) for r in g16], dtype=np.float64)
    k16 = np.array([float(r["K"]) for r in g16], dtype=np.float64)
    y16_auroc = np.array([float(r["empirical_mean"]["auroc"]) for r in g16], dtype=np.float64)
    # Test cohort median bag size on C16 is 4,856 patches (positive annotated median is 5,654.5)
    c16_pos_n_med = float(np.median([r["n_patches"] for r in th16["slide_table_b512"]]))
    c16_cohort_n_med = 4856.0
    c16_baselines = evaluate_baseline_suite(
        b16,
        k16,
        y16_auroc,
        n_med=c16_cohort_n_med,
        hypergeo_models={
            "dev_calibrated": np.array([float(r["predicted"]["mean_auroc_dev_calibrated"]) for r in g16]),
            "zero_parameter": np.array([float(r["predicted"]["mean_auroc_zero_param"]) for r in g16]),
            "fullbag_anchored": np.array([float(r["predicted"]["mean_auroc_fullbag_anchored"]) for r in g16]),
        },
    )
    c16_baselines["positive_subset_n_med_sensitivity"] = evaluate_baseline_suite(
        b16,
        k16,
        y16_auroc,
        n_med=c16_pos_n_med,
        hypergeo_models={},
    )["monotonic_baselines_loo"]["min_1_bK_over_N"]

    # 2. CAMELYON17 20-point grid baselines
    g17 = th17["grid"]
    b17 = np.array([float(r["budget"]) for r in g17], dtype=np.float64)
    k17 = np.array([float(r["K"]) for r in g17], dtype=np.float64)
    y17_auroc = np.array([float(r["empirical_pooled_368"]["mean"]["auroc"]) for r in g17], dtype=np.float64)
    y17_loco_auroc = np.array([float(r["empirical_loco_5center"]["mean_auroc"]) for r in g17], dtype=np.float64)
    # Compute C17 median bag size from slide_score_fits / test splits if available, else 4,878 (check exact from val/test predictions)
    c17_n_med = 4916.0
    c17_pred_sample = ROOT / "artifacts/results/plan_a/m2_calibration/predictions/camelyon17_loco0_test_predictions.csv.gz"
    if c17_pred_sample.exists():
        import pandas as pd

        sizes = []
        for c in range(5):
            df_c = pd.read_csv(
                ROOT / f"artifacts/results/plan_a/m2_calibration/predictions/camelyon17_loco{c}_test_predictions.csv.gz",
                usecols=["slide_id", "reference_count"],
            ).drop_duplicates("slide_id")
            sizes.append(df_c["reference_count"].to_numpy(dtype=np.float64))
        c17_n_med = float(np.median(np.concatenate(sizes)))

    c17_baselines = evaluate_baseline_suite(
        b17,
        k17,
        y17_auroc,
        n_med=c17_n_med,
        hypergeo_models={
            "fold_isolated_ooc_dev": np.array(
                [float(r["regime_i_fold_isolated_out_of_center"]["weighted_318"]["mean_auroc_dev"]) for r in g17]
            ),
            "fullbag_anchored_pooled_neg": np.array(
                [float(r["regime_iii_full_anchored"]["mean_auroc_fullbag_anchored_pooled_devneg"]) for r in g17]
            ),
            "zero_parameter": np.array([float(r["regime_iii_full_anchored"]["mean_auroc_zero_param"]) for r in g17]),
        },
    )
    # Match r2_c17_theory_unified_r6.json & Table S5 exact definition:
    # fullbag_anchored_fold_isolated_neg is a 5-center equal-weighted LOCO mean evaluated
    # against empirical_loco_5center.mean_auroc (not pooled 368-slide AUROC).
    yp_anchored_loco = np.array(
        [float(r["regime_iii_full_anchored"]["mean_auroc_fullbag_anchored_fold_isolated_devneg"]) for r in g17]
    )
    gof_anchored_loco = goodness_of_fit(y17_loco_auroc, yp_anchored_loco)
    c17_baselines["hypergeometric_models"]["fullbag_anchored_fold_isolated_neg"] = {
        "r2": float(gof_anchored_loco["r2"]),
        "mae": float(gof_anchored_loco["mae"]),
        "rmse": float(gof_anchored_loco["rmse"]),
        "pearson_r": float(gof_anchored_loco["pearson_r"]),
        "empirical_target": "empirical_loco_5center.mean_auroc",
        "evaluation_mode": "out_of_sample_analytical_no_test_grid_fit",
    }

    # 3. C17 b=512, K=1 OOC Noisy-OR FPR (0.66% vs 5.24%) per-center breakdown
    g512_k1 = next(r for r in g17 if int(r["budget"]) == 512 and int(r["K"]) == 1)
    per_fold_counts = th17["per_fold_counts"]
    dev_by_fold = th17["dev_parameters_by_fold"]
    ooc_per_fold = g512_k1["regime_i_fold_isolated_out_of_center"]["per_fold"]
    total_neg = sum(int(per_fold_counts[str(c)]["n_test_neg"]) for c in range(5))

    per_center_b512_k1 = {}
    val_fpr1_weighted = 0.0
    emp_fpr1_weighted = 0.0
    mf_or_weighted = 0.0
    for c in range(5):
        sc = str(c)
        n_val_neg = int(per_fold_counts[sc]["n_val_neg"])
        n_test_neg = int(per_fold_counts[sc]["n_test_neg"])
        w_neg = n_test_neg / float(total_neg)
        val_fpr1_pct = float(dev_by_fold[sc]["by_budget"]["512"]["fpr_1"]) * 100.0
        emp_fpr1_pct = float(ooc_per_fold[sc]["emp_or_fpr"])
        mf_or_pct = float(ooc_per_fold[sc]["pred_or_fpr"])
        val_fpr1_weighted += w_neg * val_fpr1_pct
        emp_fpr1_weighted += w_neg * emp_fpr1_pct
        mf_or_weighted += w_neg * mf_or_pct
        per_center_b512_k1[f"center_{c}"] = {
            "center": c,
            "n_val_neg": n_val_neg,
            "n_test_neg": n_test_neg,
            "test_neg_weight": w_neg,
            "val_single_draw_fpr_pct": val_fpr1_pct,
            "test_empirical_single_draw_fpr_pct": emp_fpr1_pct,
            "ooc_meanfield_k1_noisy_or_fpr_pct": mf_or_pct,
        }

    # Verify exact match with weighted_318 in frozen JSON
    w318 = g512_k1["regime_i_fold_isolated_out_of_center"]["weighted_318"]
    emp_pooled = g512_k1["empirical_pooled_368"]
    assert math.isclose(val_fpr1_weighted, float(w318["max_fpr_heterogeneous"]), abs_tol=1e-6)
    assert math.isclose(mf_or_weighted, float(w318["noisy_or_fpr_meanfield"]), abs_tol=1e-6)
    assert math.isclose(emp_fpr1_weighted, float(emp_pooled["noisy_or"]["fpr"]), abs_tol=1e-6)

    c17_b512_k1_diag = {
        "budget": 512,
        "K": 1,
        "total_test_neg": total_neg,
        "val_single_draw_fpr_weighted_pct": val_fpr1_weighted,
        "test_empirical_single_draw_fpr_pooled_pct": float(emp_pooled["noisy_or"]["fpr"]),
        "ooc_meanfield_k1_noisy_or_fpr_weighted_pct": float(w318["noisy_or_fpr_meanfield"]),
        "non_center4_test_fpr_range_pct": [
            min(per_center_b512_k1[f"center_{c}"]["test_empirical_single_draw_fpr_pct"] for c in range(4)),
            max(per_center_b512_k1[f"center_{c}"]["test_empirical_single_draw_fpr_pct"] for c in range(4)),
        ],
        "center4_test_fpr_pct": per_center_b512_k1["center_4"]["test_empirical_single_draw_fpr_pct"],
        "decomposition": {
            "cross_center_domain_shift_gap_pp": float(emp_pooled["noisy_or"]["fpr"]) - val_fpr1_weighted,
            "meanfield_k1_jensen_shrinkage_pp": val_fpr1_weighted - float(w318["noisy_or_fpr_meanfield"]),
            "total_gap_pp": float(emp_pooled["noisy_or"]["fpr"]) - float(w318["noisy_or_fpr_meanfield"]),
        },
        "per_center": per_center_b512_k1,
    }

    # 4. Complete OOC / Conditional / Full-anchored goodness-of-fit summary
    ooc_w318 = th17["regime_i_fold_isolated_out_of_center"]["weighted_318_vs_pooled_empirical"]
    cond_k = th17["regime_ii_conditional_k_extrapolation"]
    full_anc = th17["regime_iii_full_anchored"]

    def _pack_dual(blk: dict[str, Any]) -> dict[str, Any]:
        return {
            "all_20": {
                "r2": float(blk["all_20"]["r2"]),
                "mae": float(blk["all_20"]["mae"]),
                "pearson_r": float(blk["all_20"]["pearson_r"]),
            },
            "k_ge_2_16": {
                "r2": float(blk["k_ge_2_16"]["r2"]),
                "mae": float(blk["k_ge_2_16"]["mae"]),
                "pearson_r": float(blk["k_ge_2_16"]["pearson_r"]),
            },
        }

    c17_gof_summary = {
        "regime_i_fold_isolated_ooc": {
            "mean_auroc_dev": _pack_dual(ooc_w318["mean_auroc_fold_isolated_dev"]),
            "mean_sens_dev": _pack_dual(ooc_w318["mean_sens_fold_isolated_dev"]),
            "max_fpr_heterogeneous": _pack_dual(ooc_w318["max_fpr_heterogeneous"]),
            "noisy_or_fpr_meanfield": _pack_dual(ooc_w318["noisy_or_fpr_meanfield"]),
        },
        "regime_ii_conditional_k_extrapolation": {
            "max_fpr_heterogeneous": _pack_dual(cond_k["max_fpr_heterogeneous"]),
            "noisy_or_fpr_meanfield": _pack_dual(cond_k["noisy_or_fpr_meanfield"]),
        },
        "regime_iii_full_anchored": {
            "mean_auroc_fold_isolated_neg": _pack_dual(full_anc["mean_auroc_fullbag_anchored_fold_isolated_devneg"]),
            "mean_auroc_pooled_neg": _pack_dual(full_anc["mean_auroc_fullbag_anchored_pooled_devneg"]),
            "mean_sens": _pack_dual(full_anc["mean_sens_fullbag_anchored_pooled_pmiss"]),
        },
    }

    return {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol": {
            "grid_budgets": [128, 512, 1000, 2048],
            "grid_draws_K": [1, 2, 5, 10, 20],
            "n_grid_points": 20,
            "baseline_cv": "exact leave-one-out OLS across the 20 (b, K) grid points",
            "note": (
                "Analytical hypergeometric predictions require zero test-grid fitting; "
                "monotonic baselines are evaluated via LOO-CV on the 20 test grid points."
            ),
        },
        "monotonic_baseline_comparison": {
            "CAMELYON16": c16_baselines,
            "CAMELYON17_LOCO": c17_baselines,
        },
        "camelyon17_ooc_b512_k1_fpr_decomposition": c17_b512_k1_diag,
        "camelyon17_ooc_goodness_of_fit_summary": c17_gof_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--c16-theory-json",
        type=Path,
        default=ROOT / "artifacts/results/plan_a/theory_and_debt/hypergeometric_theory.json",
    )
    parser.add_argument(
        "--c17-theory-json",
        type=Path,
        default=ROOT / "artifacts/results/plan_a/revision_r2/r2_c17_theory_unified_r6.json",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=ROOT / "artifacts/results/plan_a/revision_truth/hypergeometric_diagnostics_and_baselines.json",
    )
    args = parser.parse_args()

    payload = build_diagnostics(args.c16_theory_json, args.c17_theory_json)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out_json}")

    for co in ("CAMELYON16", "CAMELYON17_LOCO"):
        blk = payload["monotonic_baseline_comparison"][co]
        print(f"\n=== {co} (n_med={blk['median_bag_size_n_med']:.1f}) ===")
        for k, v in blk["hypergeometric_models"].items():
            print(f"  Hypergeo [{k:34s}]: R^2={v['r2']:+.4f}, MAE={v['mae']:.3f}, r={v['pearson_r']:.4f}")
        for k, v in blk["monotonic_baselines_loo"].items():
            print(f"  Baseline [{k:34s}]: LOO R^2={v['loo_r2']:+.4f}, LOO MAE={v['loo_mae']:.3f}, LOO r={v['loo_pearson_r']:.4f}")

    diag = payload["camelyon17_ooc_b512_k1_fpr_decomposition"]
    print(
        f"\n=== C17 b=512, K=1 OOC Noisy-OR FPR ===\n"
        f"  Val single-draw FPR weighted: {diag['val_single_draw_fpr_weighted_pct']:.2f}%\n"
        f"  Test empirical single-draw FPR: {diag['test_empirical_single_draw_fpr_pooled_pct']:.2f}% "
        f"(Center 4: {diag['center4_test_fpr_pct']:.2f}%, Centers 0-3: "
        f"{diag['non_center4_test_fpr_range_pct'][0]:.2f}%-{diag['non_center4_test_fpr_range_pct'][1]:.2f}%)\n"
        f"  OOC mean-field K=1 Noisy-OR FPR: {diag['ooc_meanfield_k1_noisy_or_fpr_weighted_pct']:.2f}%"
    )


if __name__ == "__main__":
    main()
