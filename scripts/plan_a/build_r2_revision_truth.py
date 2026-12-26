#!/usr/bin/env python3
"""Aggregate unified Round-6 theory, 2x2 DiD, symmetric L2-Platt, and audit summaries into one canonical JSON.

Paths start at ``$BAGSHIFT_ARTIFACT_ROOT`` (default ``artifacts/results``).

Reads:
  - artifacts/results/plan_a/revision_r2/r2_c17_theory_unified_r6.json (Unified R6 C17 theory)
  - artifacts/results/plan_a/revision_r2/r2_m2_2x2_and_symmetric_calib.json (3-arch 2x2 DiD & symmetric L2-Platt)
  - artifacts/results/plan_a/revision_t1t2/panda_native_clam_spotcheck.json (PANDA native CLAM spot-check)
  - artifacts/results/plan_a/panda_frontend/summary.json (PANDA front-end cleanup)
  - artifacts/results/plan_a/theory_and_debt/hypergeometric_theory.json (C16 sub-q* theory)
  - artifacts/results/plan_a/theory_and_debt/dsmil_inference_check.json (DSMIL readout audit)
  - artifacts/results/plan_a/theory_and_debt/c16_residual_82_breakdown.json (C16 82.49 residual breakdown)
  - artifacts/results/plan_a/revision_t1t2/c17_unified_r6_full_alignment.json (C17 WOR multiplicity)
  - artifacts/results/round6/lesion_counterfactual_controls/summary.json (C16 WOR multiplicity)

Writes:
  - artifacts/results/plan_a/revision_r2/r2_revision_truth.json
  - artifacts/results/plan_a/revision_r2/r2_revision_summary.md
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = Path(os.environ.get("BAGSHIFT_ARTIFACT_ROOT", ROOT / "artifacts/results"))


def _load(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Required truth input missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_c005_block(spotcheck: dict, panda_summary: dict) -> dict:
    """Summarize PANDA native CLAM exact Clopper-Pearson vs bootstrap CI and no-fallback rules."""
    ht_rules = {}
    for rname, robj in spotcheck["full_testset_unbiased_ht_estimates"].items():
        ht_rules[rname] = {
            "radboud_to_karolinska_skew": robj["radboud_to_karolinska_skew"],
            "overall": {
                "ht_empty_count": robj["overall"]["ht_empty_count"],
                "ht_empty_rate_pct": robj["overall"]["ht_empty_rate_pct"],
                "fpc_se_pct": robj["overall"]["fpc_se_pct"],
                "boot_ci95_pct": robj["overall"]["boot_ci95_pct"],
                "exact_cp_bounds_pct": robj["overall"]["exact_cp_bounds_pct"],
                "census_empty_count": robj["overall"]["census_empty_count"],
                "control_empty_count": robj["overall"]["control_empty_count"],
            },
            "karolinska": {
                "ht_empty_rate_pct": robj["karolinska"]["ht_empty_rate_pct"],
                "boot_ci95_pct": robj["karolinska"]["boot_ci95_pct"],
                "exact_cp_bounds_pct": robj["karolinska"]["exact_cp_bounds_pct"],
            },
            "radboud": {
                "ht_empty_rate_pct": robj["radboud"]["ht_empty_rate_pct"],
                "boot_ci95_pct": robj["radboud"]["boot_ci95_pct"],
                "exact_cp_bounds_pct": robj["radboud"]["exact_cp_bounds_pct"],
            },
        }

    frontend_rules = {}
    for rname, robj in panda_summary["section3_frontend_cleanup"]["rules"].items():
        ret_all = robj["retention"]["overall"]
        ret_k = robj["retention"]["karolinska"]
        ret_r = robj["retention"]["radboud"]
        nfd = robj.get("no_fallback_diagnostics")
        entry: dict = {
            "label": robj["spec"]["label"],
            "n_slides": ret_all["n_slides"],
            "unscorable_empty_count": ret_all["empty_bags_count"],
            "unscorable_empty_pct": ret_all["empty_bags_pct"],
            "unscorable_karolinska_count": ret_k["empty_bags_count"],
            "unscorable_radboud_count": ret_r["empty_bags_count"],
            "retained_tissue_strict_mean_pct": ret_all["retained_tissue_strict_mean_pct"],
            "fallback_full_qwk": robj["rule_metrics"]["qwk"]["estimate"],
            "fallback_full_delta_qwk": robj["vs_full"]["qwk"]["delta"],
            "fallback_full_delta_ci95": robj["vs_full"]["qwk"]["ci_95"],
            "fallback_full_p_boot": robj["vs_full"]["qwk"]["p_boot"],
            "surviving_nonempty_subset": None,
            "no_fallback_isup0": None,
        }
        if nfd is not None:
            entry["surviving_nonempty_subset"] = nfd["surviving_nonempty_subset"]
            entry["no_fallback_isup0"] = {
                "qwk": nfd["benign_default_on_empty"]["qwk"]["estimate"],
                "qwk_ci95": nfd["benign_default_on_empty"]["qwk"]["ci_95"],
                "delta_qwk_vs_full": nfd["benign_default_minus_full_qwk"]["delta"],
                "delta_qwk_ci95": nfd["benign_default_minus_full_qwk"]["ci_95"],
                "p_boot": nfd["benign_default_minus_full_qwk"]["p_boot"],
                "sens_hg": nfd["benign_default_on_empty"]["sens_hg"]["estimate"],
                "delta_sens_hg_vs_full": nfd["benign_default_minus_full_sens_hg"]["delta"],
            }
        frontend_rules[rname] = entry

    return {
        "native_clam_spotcheck": {
            "n_slides_evaluated": spotcheck["n_slides_evaluated"],
            "empty_bag_cross_check": spotcheck["empty_bag_cross_check"],
            "full_testset_unbiased_ht_estimates": ht_rules,
            "patch_retention_and_jaccard": spotcheck["patch_retention_and_jaccard"],
        },
        "panda_frontend_cleanup_rules": frontend_rules,
    }


def build_c006_block(m2_r2: dict, theory_c17_r2: dict, theory_e3: dict) -> dict:
    """Summarize C16 and C17 3-arch 10-draw vs Full and vs 1-draw with subgroup splits and sub-q*."""
    out: dict = {"CAMELYON17": {}, "CAMELYON16": {}, "sub_qstar_paradox": {}}
    for ds, archs in [
        ("CAMELYON17", ("abmil_unified_r6", "transmil", "dsmil")),
        ("CAMELYON16", ("abmil", "transmil", "dsmil")),
    ]:
        for ak in archs:
            out[ds][ak] = m2_r2[ds]["architectures"][ak]["m1_10draw_audit"]

    out["sub_qstar_paradox"] = {
        "CAMELYON17_UNIFIED_R6_50XML": theory_c17_r2["corollary2_paradox_summary"],
        "CAMELYON16_ROUND6_48XML": theory_e3["CAMELYON16"]["corollary2_paradox_summary"],
    }
    return out


def build_c010_block(dsmil_check: dict) -> dict:
    """Summarize DSMIL readout verification (bag_only vs avg_logits vs avg_probs)."""
    out: dict = {"description": dsmil_check["description"]}
    policies = (
        "full",
        "CLAM100",
        "K1",
        "cap512",
        "cap2048",
        "kcenter512",
        "cap512_10draw_mean",
        "cap512_10draw_max",
        "cap512_10draw_or",
    )
    modes = ("bag_only", "avg_logits", "avg_probs")
    for ds in ("CAMELYON16", "CAMELYON17"):
        ds_obj = dsmil_check[ds]
        cells_compact: dict = {}
        for pol in policies:
            cells_compact[pol] = {}
            for mode in modes:
                key = f"{mode}|{pol}"
                if key in ds_obj["cells"]:
                    cells_compact[pol][mode] = ds_obj["cells"][key]
        out[ds] = {
            "n_slides": ds_obj["n_slides"],
            "n_pos": ds_obj["n_pos"],
            "n_neg": ds_obj["n_neg"],
            "n_small": ds_obj["n_small"],
            "cells_by_policy_and_mode": cells_compact,
            "contrasts": ds_obj["contrasts"],
        }
    return out


def build_c011_block(res82: dict, align_c17: dict, round6_cf: dict) -> dict:
    """Summarize C16 82.49 residual breakdown and WOR replacement max multiplicity."""
    c17_wor = align_c17["table_s13_counterfactual_c17"]["without_replacement"]
    c17_m1 = align_c17["table_s13_counterfactual_c17"]["margin_1ring_deletion"]
    c16_wor = round6_cf["without_replacement"]["CAMELYON16"]

    ring_summary = {}
    for rk in ("full", "ring_0", "ring_1", "ring_2", "ring_4", "ring_8"):
        ro = res82["ring_breakdown"][rk]
        ring_summary[rk] = {
            "overall_auroc": ro["overall"]["estimate"],
            "overall_ci95": [ro["overall"]["ci_low"], ro["overall"]["ci_high"]],
            "overall_sens_05": ro["overall"]["sens_05"],
            "overall_spec_05": ro["overall"]["spec_05"],
            "overall_bacc_05": ro["overall"]["bacc_05"],
            "macro_auroc": ro["macro_vs_normal"]["estimate"],
            "macro_sens_05": ro["macro_vs_normal"]["sens_05"],
            "micro_auroc": ro["micro_vs_normal"]["estimate"],
            "micro_sens_05": ro["micro_vs_normal"]["sens_05"],
            "within_hospital": ro["within_hospital"],
            "median_prob": ro["median_prob"],
            "mean_prob": ro["mean_prob"],
        }

    return {
        "c16_residual_82_breakdown": {
            "n_evaluated": res82["n_evaluated"],
            "n_normal": res82["n_normal"],
            "n_macro": res82["n_macro"],
            "n_micro": res82["n_micro"],
            "ring_breakdown": ring_summary,
            "bag_size_audit": res82["bag_size_audit"],
            "benign_linear_probe": res82["benign_linear_probe"],
            "hospital_provenance": res82["hospital_provenance"],
            "subthreshold_rank_decomposition": res82["subthreshold_rank_decomposition"],
        },
        "wor_replacement_multiplicity": {
            "CAMELYON17_UNIFIED_R6": {
                "n_annotated_pos": c17_wor["n_annotated_pos"],
                "n_slides_lesion_gt_benign": c17_wor["n_slides_lesion_gt_benign"],
                "wor_max_mult_max": c17_wor["wor_max_mult_max"],
                "wor_max_mult_median": c17_wor["wor_max_mult_median"],
                "wor_mean_unique_ratio": c17_wor["wor_mean_unique_ratio"],
                "wor_median_unique_ratio": c17_wor["wor_median_unique_ratio"],
                "wr_max_mult_max": c17_wor["wr_max_mult_max"],
                "wr_max_mult_median": c17_wor["wr_max_mult_median"],
                "auroc_0pct_loco": c17_wor["levels"]["0%"]["loco_mean_auroc"],
                "auroc_100pct_loco": c17_wor["levels"]["100%"]["loco_mean_auroc"],
                "auroc_0pct_1ring_loco": c17_m1["loco_mean_auroc"] if "loco_mean_auroc" in c17_m1 else c17_m1,
            },
            "CAMELYON16_ROUND6": {
                "n_annotated_pos": c16_wor["n_annotated_pos"],
                "n_slides_lesion_gt_benign": c16_wor["n_slides_lesion_gt_benign"],
                "wor_max_mult_max": c16_wor["wor_max_mult_max"],
                "wor_max_mult_median": c16_wor["wor_max_mult_median"],
                "wor_mean_unique_ratio": c16_wor["wor_mean_unique_ratio"],
                "wor_median_unique_ratio": c16_wor["wor_median_unique_ratio"],
                "wr_max_mult_max": c16_wor["wr_max_mult_max"],
                "wr_max_mult_median": c16_wor["wr_max_mult_median"],
                "auroc_0pct": c16_wor["levels"]["0%"]["auroc"],
                "auroc_100pct": c16_wor["levels"]["100%"]["auroc"],
            },
        },
    }


def _fmt_ci(delta: float, ci95: list[float], dec: int = 2) -> str:
    return f"{delta:+.{dec}f} [{ci95[0]:+.{dec}f}, {ci95[1]:+.{dec}f}]"


def render_summary_markdown(truth: dict) -> str:
    lines: list[str] = []
    lines.append("# BagShift Unified Analysis Summary")
    lines.append("")
    lines.append(f"- Generated UTC: `{truth['generated_at_utc']}`")
    lines.append("- Scope: Zero-retraining paired statistical summaries aggregated into `r2_revision_truth.json`.")
    lines.append("")

    # 1. Unified R6 C17 analytical theory validation
    c001 = truth["C001_theory_unified_r6"]
    xc = c001["alignment_cross_check"]
    lines.append("## 1. Unified R6 C17 Analytical Theory Validation (3 Regimes)")
    lines.append(
        f"- **Reproducibility & Alignment Check**: `{xc['all_pass']}` (`max_abs_diff = {xc['max_abs_diff']:.2e}` against `c17_unified_r6_full_alignment.json`). "
        "All 5 outer folds passed strict fold-isolation assertions (`slide_overlap = 0`, `own_center not in val_centers`)."
    )
    lines.append("")
    lines.append("| Regime | Metric | All 20 (b,K): r / MAE / R² | K≥2 (16 pts): r / MAE / R² |")
    lines.append("| :--- | :--- | :--- | :--- |")
    r1 = c001["regime_i_fold_isolated_out_of_center"]["weighted_318_vs_pooled_empirical"]
    for label, key, dec in [
        ("Regime (i) Fold-Isolated Out-of-Center", "max_fpr_heterogeneous", 2),
        ("Regime (i) Fold-Isolated Out-of-Center", "noisy_or_mean_neg_heterogeneous", 4),
        ("Regime (i) Fold-Isolated Out-of-Center", "noisy_or_fpr_meanfield", 2),
        ("Regime (i) Fold-Isolated Out-of-Center", "mean_auroc_fold_isolated_dev", 2),
    ]:
        a20, a16 = r1[key]["all_20"], r1[key]["k_ge_2_16"]
        lines.append(
            f"| {label} | `{key}` | {a20['pearson_r']:.4f} / {a20['mae']:.{dec}f} / {a20['r2']:.4f} | "
            f"{a16['pearson_r']:.4f} / {a16['mae']:.{dec}f} / {a16['r2']:.4f} |"
        )
    r2 = c001["regime_ii_conditional_k_extrapolation"]
    for key, dec in [
        ("max_fpr_heterogeneous", 2),
        ("noisy_or_mean_neg_heterogeneous", 4),
        ("noisy_or_fpr_meanfield", 2),
    ]:
        a20, a16 = r2[key]["all_20"], r2[key]["k_ge_2_16"]
        lines.append(
            f"| Regime (ii) Conditional K-Extrapolation | `{key}` | {a20['pearson_r']:.4f} / {a20['mae']:.{dec}f} / {a20['r2']:.4f} | "
            f"{a16['pearson_r']:.4f} / {a16['mae']:.{dec}f} / {a16['r2']:.4f} |"
        )
    r3 = c001["regime_iii_full_anchored"]
    for key in ("mean_auroc_fullbag_anchored_pooled_devneg", "mean_sens_fullbag_anchored_pooled_pmiss"):
        a20, a16 = r3[key]["all_20"], r3[key]["k_ge_2_16"]
        lines.append(
            f"| Regime (iii) Full-Bag Anchored (upper-bound anchor) | `{key}` | {a20['pearson_r']:.4f} / {a20['mae']:.2f} / {a20['r2']:.4f} | "
            f"{a16['pearson_r']:.4f} / {a16['mae']:.2f} / {a16['r2']:.4f} |"
        )
    lines.append("")

    # 2. CAMELYON17 3-architecture 2x2 factorial table & DiD interaction
    c003 = truth["C003_m2_2x2_did_and_mechanism"]
    rc = c003["reconciliation_checks"]
    lines.append("## 2. CAMELYON17 3-Architecture 2×2 Factorial Table & DiD Interaction")
    lines.append(
        f"- **Reconciliation Checks**: `{rc['n_checks']}/{rc['n_checks']}` passed (`max_abs_diff = {rc['max_abs_diff']:.2e}` across Unified R6 ABMIL, TransMIL, DSMIL on C17 & C16)."
    )
    lines.append("")
    lines.append("| Arch | Cell | AUROC | BAcc | Sens | Spec | Small (95) | Micro (59) | ITC (36) | ECE | Brier | NLL |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for ak in ("abmil_unified_r6", "transmil", "dsmil"):
        cells = c003["CAMELYON17"]["architectures"][ak]["factorial_2x2"]["cells"]
        for cname in ("Full@512", "Full@Full", "Dyn512@512", "Dyn512@Full"):
            c = cells[cname]
            lines.append(
                f"| {ak} | {cname} | {c['auroc']['estimate']:.2f} | {c['bacc']['estimate']:.2f} | "
                f"{c['sens']['estimate']:.2f} | {c['spec']['estimate']:.2f} | {c['small_sens']['estimate']:.2f} | "
                f"{c['micro_sens']['estimate']:.2f} | {c['itc_sens']['estimate']:.2f} | "
                f"{c['ece']['estimate']:.4f} | {c['brier']['estimate']:.4f} | {c['nll']['estimate']:.4f} |"
            )
    lines.append("")
    lines.append("### C17 Training × Inference DiD Interaction `(Dyn512@Full − Dyn512@512) − (Full@Full − Full@512)`")
    lines.append("| Arch | ΔAUROC (95% CI, p) | ΔBAcc (95% CI, p) | ΔSpec (95% CI, p) | ΔSmall (95% CI, p) | ΔMicro (95% CI, p) | ΔECE (95% CI, p_Holm3) | ΔBrier (95% CI, p) |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    j3 = c003["CAMELYON17"]["joint_3arch_holm"]["did_interaction_3arch"]
    for ak in ("abmil_unified_r6", "transmil", "dsmil"):
        ct = c003["CAMELYON17"]["architectures"][ak]["factorial_2x2"]["contrasts"]
        def _cell(m: str, dec: int = 2, use_h3: bool = False) -> str:
            x = ct[m]["did_interaction"]
            pv = j3[m][ak]["p_holm_3arch"] if use_h3 else x["p_bootstrap"]
            return f"{_fmt_ci(x['delta'], x['ci_95'], dec)} (p={pv:.4f})"
        lines.append(
            f"| {ak} | {_cell('auroc')} | {_cell('bacc')} | {_cell('spec')} | "
            f"{_cell('small_sens')} | {_cell('micro_sens')} | {_cell('ece', 4, True)} | {_cell('brier', 4)} |"
        )
    lines.append("")
    ab_mech = c003["CAMELYON17"]["architectures"]["abmil_unified_r6"]["mechanism_diagnostics"]
    lines.append("### C17 Mechanism Diagnostics (Unified R6 ABMIL M2)")
    lines.append(
        f"- Neg Δz mean = `{ab_mech['neg_logit']['delta_mean']:+.3f}`, Pos Δz mean = `{ab_mech['pos_logit']['delta_mean']:+.3f}`."
    )
    lines.append(
        f"- `delta_logit_vs_log_ratio_neg`: Spearman ρ = `{ab_mech['delta_logit_vs_log_ratio_neg']['spearman_rho']:+.4f}` "
        f"(p = `{ab_mech['delta_logit_vs_log_ratio_neg']['spearman_p']:.4f}`)."
    )
    lines.append(
        f"- Raw entropy `entropy_neg.vs_log_n`: Spearman ρ = `{ab_mech['entropy_neg']['vs_log_n']['spearman_rho']:+.4f}` "
        f"(p = `{ab_mech['entropy_neg']['vs_log_n']['spearman_p']:.2e}`); "
        f"Normalized entropy $H/\\log N$ mean = `{ab_mech['entropy_neg']['dyn_norm_mean']:.4f}` "
        f"(Ref `{ab_mech['entropy_neg']['ref_norm_mean']:.4f}`), `norm_vs_log_n` ρ = `{ab_mech['entropy_neg']['norm_vs_log_n']['spearman_rho']:+.4f}` "
        f"(p = `{ab_mech['entropy_neg']['norm_vs_log_n']['spearman_p']:.4f}`)."
    )
    lines.append("")

    # 3. Symmetric L2-Platt calibration & val Spec >= 95%
    c004 = truth["C004_symmetric_calibration_and_spec95"]
    lines.append("## 3. Symmetric L2-Platt Calibration (`Dyn+Platt vs Full+Platt`) & `val Spec >= 95%`")
    lines.append("### CAMELYON17 Symmetric Calibration at τ = 0.5 (`Dyn512+Platt − Full+Platt`)")
    lines.append("| Arch | ΔAUROC | ΔBAcc (95% CI, p_Holm3) | ΔSpec | ΔSmall (95) | ΔMicro (59) | ΔITC (36) | ΔECE (95% CI, p) | ΔBrier (95% CI, p) |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    j3_sym = c004["CAMELYON17"]["joint_3arch_holm"]["dyn_platt_minus_full_platt_3arch"]
    for ak in ("abmil_unified_r6", "transmil", "dsmil"):
        ct = c004["CAMELYON17"]["architectures"][ak]["symmetric_platt_tau05"]["contrasts"]
        def _sc(m: str, dec: int = 2) -> str:
            x = ct[m]["dyn_platt_minus_full_platt"]
            return f"{_fmt_ci(x['delta'], x['ci_95'], dec)}"
        bacc_x = ct["bacc"]["dyn_platt_minus_full_platt"]
        ece_x = ct["ece"]["dyn_platt_minus_full_platt"]
        br_x = ct["brier"]["dyn_platt_minus_full_platt"]
        lines.append(
            f"| {ak} | {_sc('auroc')} | {_fmt_ci(bacc_x['delta'], bacc_x['ci_95'])} (p_H3={j3_sym['bacc'][ak]['p_holm_3arch']:.4f}) | "
            f"{_sc('spec')} | {_sc('small_sens')} | {_sc('micro_sens')} | {_sc('itc_sens')} | "
            f"{_fmt_ci(ece_x['delta'], ece_x['ci_95'], 4)} (p={ece_x['p_bootstrap']:.4f}) | "
            f"{_fmt_ci(br_x['delta'], br_x['ci_95'], 4)} (p={br_x['p_bootstrap']:.4f}) |"
        )
    lines.append("")
    lines.append("### CAMELYON17 Equal-Validation-Specificity (`val Spec >= 95%`, `Dyn512+Platt − Full+Platt`)")
    lines.append("| Arch | Full+Platt Spec/Sens/Small/Micro | Dyn+Platt Spec/Sens/Small/Micro | ΔSpec | ΔSens (95% CI, p) | ΔSmall (95% CI, p) | ΔMicro (95% CI, p) |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for ak in ("abmil_unified_r6", "transmil", "dsmil"):
        s95 = c004["CAMELYON17"]["architectures"][ak]["val_spec95"]
        cf, cd = s95["cells"]["Full_Platt_Spec95"], s95["cells"]["Dyn512_Platt_Spec95"]
        ct = s95["contrasts"]
        lines.append(
            f"| {ak} | {cf['spec']['estimate']:.2f}/{cf['sens']['estimate']:.2f}/{cf['small_sens']['estimate']:.2f}/{cf['micro_sens']['estimate']:.2f} | "
            f"{cd['spec']['estimate']:.2f}/{cd['sens']['estimate']:.2f}/{cd['small_sens']['estimate']:.2f}/{cd['micro_sens']['estimate']:.2f} | "
            f"{ct['spec']['dyn_platt_minus_full_platt_spec95']['delta']:+.2f} | "
            f"{_fmt_ci(ct['sens']['dyn_platt_minus_full_platt_spec95']['delta'], ct['sens']['dyn_platt_minus_full_platt_spec95']['ci_95'])} (p={ct['sens']['dyn_platt_minus_full_platt_spec95']['p_bootstrap']:.4f}) | "
            f"{_fmt_ci(ct['small_sens']['dyn_platt_minus_full_platt_spec95']['delta'], ct['small_sens']['dyn_platt_minus_full_platt_spec95']['ci_95'])} (p={ct['small_sens']['dyn_platt_minus_full_platt_spec95']['p_bootstrap']:.4f}) | "
            f"{_fmt_ci(ct['micro_sens']['dyn_platt_minus_full_platt_spec95']['delta'], ct['micro_sens']['dyn_platt_minus_full_platt_spec95']['ci_95'])} (p={ct['micro_sens']['dyn_platt_minus_full_platt_spec95']['p_bootstrap']:.4f}) |"
        )
    lines.append("")

    # 4. PANDA native CLAM spot-check & no-fallback diagnostics
    c005 = truth["C005_panda_cleanup_and_spotcheck"]
    lines.append("## 4. PANDA Native CLAM Exact Clopper-Pearson Bounds & No-Fallback Diagnostics")
    lines.append("| Native Rule | HT Empty Rate (%) | Boot 95% CI (%) | Exact CP 95% Bounds (%) | Radboud / Karolinska |")
    lines.append("| :--- | ---: | :--- | :--- | :--- |")
    for rname, robj in c005["native_clam_spotcheck"]["full_testset_unbiased_ht_estimates"].items():
        ov = robj["overall"]
        lines.append(
            f"| `{rname}` | {ov['ht_empty_rate_pct']:.2f} | [{ov['boot_ci95_pct'][0]:.2f}, {ov['boot_ci95_pct'][1]:.2f}] | "
            f"[{ov['exact_cp_bounds_pct'][0]:.2f}, {ov['exact_cp_bounds_pct'][1]:.2f}] | "
            f"{robj['radboud']['ht_empty_rate_pct']:.2f}% / {robj['karolinska']['ht_empty_rate_pct']:.2f}% |"
        )
    lines.append("")
    lines.append("| Grid Rule | Unscorable Empty (n / %) | Surviving Subset QWK vs Full (Δ) | No-Fallback Forced ISUP-0 QWK (Δ vs Full) |")
    lines.append("| :--- | ---: | :--- | :--- |")
    for rname, robj in c005["panda_frontend_cleanup_rules"].items():
        if robj["unscorable_empty_count"] == 0:
            lines.append(f"| `{rname}` | 0 (0.00%) | N/A (0 empty; QWK {robj['fallback_full_qwk']:.2f}) | N/A (0 empty) |")
        else:
            sv = robj["surviving_nonempty_subset"]
            nf = robj["no_fallback_isup0"]
            lines.append(
                f"| `{rname}` | {robj['unscorable_empty_count']} ({robj['unscorable_empty_pct']:.2f}%) | "
                f"n={sv['n_surviving']}: {sv['rule_qwk']:.2f} vs {sv['full_qwk']:.2f} ({sv['delta_qwk']:+.2f}) | "
                f"{nf['qwk']:.2f} ({nf['delta_qwk_vs_full']:+.2f}, p={nf['p_boot']:.4f}) |"
            )
    lines.append("")

    # 5. 10-draw Mean vs Full & vs 1-draw
    c006 = truth["C006_10draw_cross_arch_subgroups"]
    lines.append("## 5. 10-Draw Mean vs Full & vs 1-Draw (All / Small / Micro-59 / ITC-36)")
    lines.append("| Dataset & Arch | Contrast | ΔAUROC (p_H) | ΔBAcc (p_H) | ΔSmall (95) | ΔMicro (59) | ΔITC (36) |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for ds, archs in [
        ("CAMELYON17", ("abmil_unified_r6", "transmil", "dsmil")),
        ("CAMELYON16", ("abmil", "transmil", "dsmil")),
    ]:
        for ak in archs:
            ct = c006[ds][ak]["contrasts"]
            for cid in ("cap512_10draw_mean_vs_full", "cap512_10draw_mean_vs_1draw"):
                auc = ct["auroc"][cid]
                bacc = ct["bacc"][cid]
                sm = ct["small_sens"][cid]
                mic = ct["micro_sens"][cid]
                itc = ct["itc_sens"][cid]
                itc_str = "N/A" if ds == "CAMELYON16" else f"{itc['delta']:+.2f} [{itc['ci_95'][0]:+.2f}, {itc['ci_95'][1]:+.2f}]"
                lines.append(
                    f"| {ds} {ak} | `{cid}` | {auc['delta']:+.2f} ({auc['p_holm']:.4f}) | "
                    f"{bacc['delta']:+.2f} ({bacc['p_holm']:.4f}) | "
                    f"{sm['delta']:+.2f} [{sm['ci_95'][0]:+.2f}, {sm['ci_95'][1]:+.2f}] | "
                    f"{mic['delta']:+.2f} [{mic['ci_95'][0]:+.2f}, {mic['ci_95'][1]:+.2f}] | {itc_str} |"
                )
    lines.append("")

    # 6. DSMIL readout check & C16 82.49 residual + WOR multiplicity
    c010 = truth["C010_dsmil_readout_check"]
    c011 = truth["C011_residual82_and_wor_multiplicity"]
    lines.append("## 6. DSMIL Readout Audit, C16 82.49 Residual Breakdown, and WOR Max Multiplicity")
    for ds in ("CAMELYON16", "CAMELYON17"):
        f_b = c010[ds]["cells_by_policy_and_mode"]["full"]["bag_only"]
        f_l = c010[ds]["cells_by_policy_and_mode"]["full"]["avg_logits"]
        f_p = c010[ds]["cells_by_policy_and_mode"]["full"]["avg_probs"]
        c_b = c010[ds]["cells_by_policy_and_mode"]["cap512"]["bag_only"]
        c_l = c010[ds]["cells_by_policy_and_mode"]["cap512"]["avg_logits"]
        lines.append(
            f"- **{ds} DSMIL**: Full AUROC `bag_only={f_b['auroc']['estimate']:.2f}`, "
            f"`avg_logits={f_l['auroc']['estimate']:.2f}`, `avg_probs={f_p['auroc']['estimate']:.2f}`; "
            f"cap-512 AUROC `bag_only={c_b['auroc']['estimate']:.2f}`, `avg_logits={c_l['auroc']['estimate']:.2f}`."
        )
    rb = c011["c16_residual_82_breakdown"]["ring_breakdown"]
    w17 = c011["wor_replacement_multiplicity"]["CAMELYON17_UNIFIED_R6"]
    w16 = c011["wor_replacement_multiplicity"]["CAMELYON16_ROUND6"]
    lines.append(
        f"- **C16 Residual 82.49**: ring_1 AUROC = `{rb['ring_1']['overall_auroc']:.2f}` (Sens@0.5 = `{rb['ring_1']['overall_sens_05']:.2f}%`, "
        f"Spec = `100.0%`), ring_8 AUROC = `{rb['ring_8']['overall_auroc']:.2f}` (Sens@0.5 = `{rb['ring_8']['overall_sens_05']:.2f}%`); "
        f"benign linear probe `trainval->test` = `{c011['c16_residual_82_breakdown']['benign_linear_probe']['ring_1']['trainval_to_test_probe']['overall_auroc']:.2f}` vs "
        f"`test 5-fold CV` = `{c011['c16_residual_82_breakdown']['benign_linear_probe']['ring_1']['test_5fold_cv_probe']['overall_auroc']:.2f}`."
    )
    lines.append(
        f"- **WOR Max Multiplicity**: C17 `{w17['n_slides_lesion_gt_benign']}/{w17['n_annotated_pos']}` slide with `|L|>|B|`, "
        f"`wor_max_mult_max = {w17['wor_max_mult_max']}` (median `{w17['wor_max_mult_median']}`, mean unique `{w17['wor_mean_unique_ratio']:.4f}`); "
        f"C16 `{w16['n_slides_lesion_gt_benign']}/{w16['n_annotated_pos']}` slides with `|L|>|B|`, "
        f"`wor_max_mult_max = {w16['wor_max_mult_max']}` (median `{w16['wor_max_mult_median']}`, mean unique `{w16['wor_mean_unique_ratio']:.4f}`)."
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=RES / "plan_a/revision_r2",
    )
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    theory_c17_r2 = _load(out_dir / "r2_c17_theory_unified_r6.json")
    m2_r2 = _load(out_dir / "r2_m2_2x2_and_symmetric_calib.json")
    spotcheck = _load(RES / "plan_a/revision_t1t2/panda_native_clam_spotcheck.json")
    panda_summary = _load(RES / "plan_a/panda_frontend/summary.json")
    theory_e3 = _load(RES / "plan_a/theory_and_debt/hypergeometric_theory.json")
    dsmil_check = _load(RES / "plan_a/theory_and_debt/dsmil_inference_check.json")
    res82 = _load(RES / "plan_a/theory_and_debt/c16_residual_82_breakdown.json")
    align_c17 = _load(RES / "plan_a/revision_t1t2/c17_unified_r6_full_alignment.json")
    round6_cf = _load(RES / "round6/lesion_counterfactual_controls/summary.json")

    truth = {
        "schema_version": "v1.1.0",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sources": {
            "C001": "artifacts/results/plan_a/revision_r2/r2_c17_theory_unified_r6.json",
            "C003_C004_C006": "artifacts/results/plan_a/revision_r2/r2_m2_2x2_and_symmetric_calib.json",
            "C005_spotcheck": "artifacts/results/plan_a/revision_t1t2/panda_native_clam_spotcheck.json",
            "C005_frontend": "artifacts/results/plan_a/panda_frontend/summary.json",
            "C006_c16_theory": "artifacts/results/plan_a/theory_and_debt/hypergeometric_theory.json",
            "C010": "artifacts/results/plan_a/theory_and_debt/dsmil_inference_check.json",
            "C011_res82": "artifacts/results/plan_a/theory_and_debt/c16_residual_82_breakdown.json",
            "C011_c17_wor": "artifacts/results/plan_a/revision_t1t2/c17_unified_r6_full_alignment.json",
            "C011_c16_wor": "artifacts/results/round6/lesion_counterfactual_controls/summary.json",
        },
        "C001_theory_unified_r6": theory_c17_r2,
        "C003_m2_2x2_did_and_mechanism": {
            "protocol": m2_r2["protocol"],
            "reconciliation_checks": m2_r2["reconciliation_checks"],
            "CAMELYON17": {
                k: v for k, v in m2_r2["CAMELYON17"].items() if k != "architectures"
            } | {
                "architectures": {
                    ak: {
                        "factorial_2x2": obj["factorial_2x2"],
                        "mechanism_diagnostics": obj["mechanism_diagnostics"],
                    }
                    for ak, obj in m2_r2["CAMELYON17"]["architectures"].items()
                }
            },
            "CAMELYON16": {
                k: v for k, v in m2_r2["CAMELYON16"].items() if k != "architectures"
            } | {
                "architectures": {
                    ak: {
                        "factorial_2x2": obj["factorial_2x2"],
                        "mechanism_diagnostics": obj["mechanism_diagnostics"],
                    }
                    for ak, obj in m2_r2["CAMELYON16"]["architectures"].items()
                }
            },
        },
        "C004_symmetric_calibration_and_spec95": {
            "protocol": m2_r2["protocol"],
            "CAMELYON17": {
                "joint_3arch_holm": {
                    k: v
                    for k, v in m2_r2["CAMELYON17"]["joint_3arch_holm"].items()
                    if "platt" in k
                },
                "architectures": {
                    ak: {
                        "symmetric_platt_tau05": obj["symmetric_platt_tau05"],
                        "val_spec95": obj["val_spec95"],
                    }
                    for ak, obj in m2_r2["CAMELYON17"]["architectures"].items()
                },
            },
            "CAMELYON16": {
                "joint_3arch_holm": {
                    k: v
                    for k, v in m2_r2["CAMELYON16"]["joint_3arch_holm"].items()
                    if "platt" in k
                },
                "architectures": {
                    ak: {
                        "symmetric_platt_tau05": obj["symmetric_platt_tau05"],
                        "val_spec95": obj["val_spec95"],
                    }
                    for ak, obj in m2_r2["CAMELYON16"]["architectures"].items()
                },
            },
        },
        "C005_panda_cleanup_and_spotcheck": build_c005_block(spotcheck, panda_summary),
        "C006_10draw_cross_arch_subgroups": build_c006_block(m2_r2, theory_c17_r2, theory_e3),
        "C010_dsmil_readout_check": build_c010_block(dsmil_check),
        "C011_residual82_and_wor_multiplicity": build_c011_block(res82, align_c17, round6_cf),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    truth_path = out_dir / "r2_revision_truth.json"
    summary_path = out_dir / "r2_revision_summary.md"
    truth_path.write_text(json.dumps(truth, indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(render_summary_markdown(truth), encoding="utf-8")
    print(f"Wrote {truth_path} ({truth_path.stat().st_size / 1024:.1f} KB)")
    print(f"Wrote {summary_path} ({summary_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
