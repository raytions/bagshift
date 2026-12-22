"""Regression checks for derived closure statistics, root LICENSE, and table consistency."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLOSURE_JSON = ROOT / "reproduce/results/plan_a/revision_truth/closure_derived_stats.json"
TABLES_DIR = ROOT / "reproduce/tables_ref"


def test_root_mit_license_present() -> None:
    lic = ROOT / "LICENSE"
    assert lic.is_file(), "Root LICENSE file must exist"
    text = lic.read_text(encoding="utf-8")
    assert "MIT License" in text
    assert "Permission is hereby granted, free of charge" in text
    for surname in ("Yuan", "Zhang", "Wang", "Hu", "Luo", "Yang"):
        assert surname in text


def test_closure_derived_stats_integrity() -> None:
    assert CLOSURE_JSON.is_file(), f"Missing {CLOSURE_JSON}"
    data = json.loads(CLOSURE_JSON.read_text(encoding="utf-8"))

    # 1. Equal-specificity 10-draw Max vs Mean: Max outperforms Mean on all 3 C17 archs,
    #    and matched_test_spec95 strictly satisfies Spec >= 95.00% identically for Mean & Max
    mm = data["mean_vs_max_equal_spec"]
    c16_ms = mm["CAMELYON16_UNI2_ABMIL"]["matched_test_spec95"]
    assert abs(c16_ms["mean"]["spec"]["estimate"] - 95.00) < 1e-4
    assert abs(c16_ms["max"]["spec"]["estimate"] - 95.00) < 1e-4
    assert abs(c16_ms["max_minus_mean"]["bacc"]["estimate"]) < 1e-4
    assert abs(mm["CAMELYON17_LOCO_ABMIL"]["val_spec95"]["mean"]["spec"]["estimate"] - 91.73) < 0.02
    for arch_key in ("CAMELYON17_LOCO_ABMIL", "CAMELYON17_LOCO_TRANSMIL", "CAMELYON17_LOCO_DSMIL"):
        d_bacc = mm[arch_key]["val_spec95"]["max_minus_mean"]["bacc"]
        assert d_bacc["estimate"] > 0.5 and d_bacc["ci_low"] > 0.0
        ms = mm[arch_key]["matched_test_spec95"]
        assert ms["mean"]["spec"]["estimate"] >= 95.0
        assert abs(ms["mean"]["spec"]["estimate"] - ms["max"]["spec"]["estimate"]) < 1e-6
        d_sens = ms["max_minus_mean"]["sens"]
        assert d_sens["estimate"] > 1.5 and d_sens["ci_low"] > 0.0

    # 2. C17 M2 per-center FPR: Unified ABMIL matches Table 4 (+1.82 dFPR, 92.63% Full Spec, 2/5 centers);
    #    DSMIL Center 4 dominates (~52.8%) and 4/5 centers rise
    pc = data["c17_m2_per_center"]["architectures"]
    ab_m = pc["abmil"]["mean_5centers"]
    assert abs(ab_m["Full@Full"]["spec"] - 92.63) < 0.02
    assert abs(ab_m["delta_fpr_m2_minus_full"] - 1.82) < 0.02
    assert ab_m["centers_with_higher_m2_fpr"] == 2
    dsmil_c4 = pc["dsmil"]["per_center"]["center_4"]["Dyn512@Full"]["fpr"]
    assert abs(dsmil_c4 - 52.79) < 0.2
    assert pc["dsmil"]["mean_5centers"]["centers_with_higher_m2_fpr"] == 4
    assert pc["transmil"]["mean_5centers"]["centers_with_higher_m2_fpr"] == 4

    # 3. C16 10-draw Mean fixed-threshold sensitivity harmonization (-11.43 vs -20.82)
    h = data["c16_10draw_sens_harmonization"]
    assert abs(h["initial_ep0_19"]["d_sens"]["estimate"] - (-11.43)) < 0.1
    assert abs(h["unified_ep5_19"]["d_sens"]["estimate"] - (-20.82)) < 0.1

    # 4. Within-model expansion negative logit shift is strictly smaller than cross-regime gap
    ld = data["c17_logit_decomposition"]
    for arch in ("abmil", "transmil", "dsmil"):
        neg = ld[arch]["neg"]
        assert abs(neg["within_model_dyn_expansion_drift"]) < abs(neg["cross_regime_full_bag_gap"])


def test_medima_tables_and_symbol_consistency() -> None:
    for i in range(1, 6):
        matches = list(TABLES_DIR.glob(f"t_main_{i}_*.tex"))
        assert matches, f"Missing main table {i}"
    for i in range(1, 20):
        matches = list(TABLES_DIR.glob(f"t_supp_{i:02d}_*.tex"))
        assert matches, f"Missing supplement table S{i}"

    t3 = (TABLES_DIR / "t_main_3_frontend_caps.tex").read_text(encoding="utf-8")
    assert "CLAM100 ($<$1.50" not in t3
    assert "keep $>$1.50" in t3

    t4 = (TABLES_DIR / "t_main_4_m2_calibration.tex").read_text(encoding="utf-8")
    assert r"az{+}\beta_0" in t4
    assert r"az{+}b" not in t4
