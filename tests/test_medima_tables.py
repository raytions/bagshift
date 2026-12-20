from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GEN_PATH = ROOT / "reproduce/generate_tables.py"
TABLES_DIR = ROOT / "reproduce/tables_ref"


def _load_generate_tables():
    spec = importlib.util.spec_from_file_location("medima_generate_tables", GEN_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _metric(est: float, lo: float, hi: float) -> dict[str, float]:
    return {"estimate": est, "ci_low": lo, "ci_high": hi}


def test_gen_caps_1000_2048_synthetic_schema_and_labels(tmp_path: Path) -> None:
    mod = _load_generate_tables()
    cohorts = ("CAMELYON16_UNI2", "CAMELYON16_Virchow2", "CAMELYON17_UNI2")
    caps_payload = {
        "random_caps": {
            co: {
                cap: {
                    "d_auroc_vs_full": _metric(-1.25, -2.50, -0.10),
                    "d_bacc_vs_full": _metric(-2.00, -3.50, -0.50),
                    "d_small_sens_vs_full": _metric(-8.00, -12.00, -4.00),
                }
                for cap in ("cap2048", "cap1000", "cap512", "cap128")
            }
            for co in cohorts
        },
        "mitigation_1k2k": {
            co: {
                k: {
                    "d_auroc_vs_full": _metric(0.00, -0.10, 0.10),
                    "d_bacc_vs_full": _metric(0.10, -0.20, 0.40),
                    "d_small_sens_vs_full": _metric(0.50, -0.50, 1.50),
                }
                for k in (
                    "cap2048_stratified",
                    "cap2048_kcenter",
                    "cap1000_stratified",
                    "cap1000_kcenter",
                )
            }
            for co in ("CAMELYON16_UNI2", "CAMELYON16_Virchow2")
        },
    }
    pb_payload = {
        co: {
            "contrasts": {
                "Matched: train 2048, infer 2048 - full": {
                    "auroc": _metric(-0.55, -1.20, -0.05),
                    "bacc": _metric(-1.10, -2.00, -0.20),
                    "small_sens": _metric(-3.40, -6.00, -1.00),
                },
                "M2: train 2048, infer full - full": {
                    "auroc": _metric(-0.15, -0.80, 0.40),
                    "bacc": _metric(-0.20, -1.10, 0.70),
                    "small_sens": _metric(-0.50, -2.50, 1.50),
                },
                "M3: train 2048, infer full - infer 2048": {
                    "auroc": _metric(0.40, 0.05, 0.90),
                    "bacc": _metric(0.90, 0.10, 1.80),
                    "small_sens": _metric(2.90, 0.50, 5.20),
                },
            }
        }
        for co in cohorts
    }

    caps_file = tmp_path / "caps.json"
    pb_file = tmp_path / "pb.json"
    out_file = tmp_path / "t_caps_1000_2048.tex"
    caps_file.write_text(json.dumps(caps_payload), encoding="utf-8")
    pb_file.write_text(json.dumps(pb_payload), encoding="utf-8")

    written = mod.gen_caps_1000_2048(caps_path=caps_file, pathobench_path=pb_file, out_path=out_file)
    assert written == out_file
    text = out_file.read_text(encoding="utf-8")

    assert "Random cap 2,048 (M1 stress test)" in text
    assert "Random cap 1,000 (Prov-GigaPath code default$^*$)" in text
    assert "Matched: train 2,048, infer 2,048 $-$ full" in text
    # Nominal CIs must NOT be bolded under Holm-only rule
    assert r"\mathbf{-0.55}" not in text
    assert "$-0.55$" in text

    data_rows = [
        line for line in text.splitlines()
        if line.strip() and not line.startswith("\\midrule") and not line.startswith("\\multicolumn")
    ]
    assert len(data_rows) == 11
    for row in data_rows:
        assert row.replace(r"\&", "").count("&") == 9


def test_plan_a_20_tables_zero_drift_and_column_counts(tmp_path: Path) -> None:
    expected_cols = {
        "t_main_1_positioning.tex": 5,
        "t_main_2_specimen_audit.tex": 8,
        "t_main_3_frontend_caps.tex": 11,
        "t_main_4_m2_calibration.tex": 9,
        "t_main_5_mitigation_boundary.tex": 7,
        "t_supp_01_repo_audit.tex": 4,
        "t_supp_02_black_edge.tex": 5,
        "t_supp_03_panda_biopsy_full.tex": 9,
        "t_supp_04_c16_native_and_9rules.tex": 10,
        "t_supp_05_hypergeometric_fit.tex": 7,
        "t_supp_06_c16_residual82.tex": 7,
        "t_supp_07_c17_itc_sensitivity.tex": 8,
        "t_supp_08_c17_unified_ckpt.tex": 9,
        "t_supp_09_m2_calib_full.tex": 9,
        "t_supp_10_dsmil_official.tex": 9,
        "t_supp_11_arch_frontend_and_xsel.tex": 9,
        "t_supp_12_pathobench_multidraw_recal.tex": 10,
        "t_supp_13_c16_stage_and_counterfactual.tex": 9,
        "t_supp_14_equal_stratified_and_union.tex": 7,
        "t_supp_15_timing_and_epochs.tex": 6,
        "t_supp_16_c16_harmonization.tex": 6,
    }
    if not (ROOT / "reproduce/results/plan_a/m2_calibration/summary.json").exists():
        pytest.skip("result artifacts not present")

    # Verify committed reference tables match fresh regeneration and exact column alignment
    expected_ref = {name: (TABLES_DIR / name).read_text(encoding="utf-8") for name in expected_cols}
    mod = _load_generate_tables()
    mod.OUT = tmp_path
    outputs = mod.generate_all()
    assert len(outputs) == 21

    for name, ncols in expected_cols.items():
        text = (tmp_path / name).read_text(encoding="utf-8")
        assert text == expected_ref[name], f"Table {name} drifted on regeneration!"
        data_rows = [
            line for line in text.splitlines()
            if line.strip()
            and not line.startswith(r"\midrule")
            and not line.startswith(r"\cmidrule")
            and not line.startswith(r"\addlinespace")
            and not line.startswith(r"\multicolumn")
            and r"\multicolumn" not in line
        ]
        assert len(data_rows) >= 6, f"Unexpectedly few rows in {name}"
        for row in data_rows:
            assert row.replace(r"\&", "").count("&") == ncols - 1, f"Column mismatch in {name}: {row}"


def test_plan_a_key_numbers_match_authoritative_jsons() -> None:
    if not (ROOT / "reproduce/results/plan_a/m2_calibration/summary.json").exists():
        pytest.skip("result artifacts not present")

    # 1. Table 2 PANDA CLAM100_pixel empty rate, no-fallback QWK, exact p0.csv C16 kept %, Native/Grid alignment & 126-slide HT
    t2 = (TABLES_DIR / "t_main_2_specimen_audit.tex").read_text(encoding="utf-8")
    assert "377 (39.5\\%; 157/220)" in t2
    assert "$-39.54$" in t2
    assert "20 (2.1\\%; 2/18)" in t2
    assert r"\mathbf{-6.49}" in t2  # C16 K1 Holm-significant
    assert " & 95.7 & " in t2 and " & 74.9 & " in t2
    assert "98.7 / 93.2" in t2 and "62.2 / 48.7" in t2
    assert "8.39\\%" in t2 and "60.02\\%" in t2 and "5.66$\\times$" in t2

    # 2. Table 3 Patho-Bench matched 2048 & 10-draw Mean (C17 Unified R6: 95.26 full, -2.20 PB2048, -14.67 10-draw Sens)
    t3 = (TABLES_DIR / "t_main_3_frontend_caps.tex").read_text(encoding="utf-8")
    assert "$-2.18$" in t3 and "$-2.33$" in t3 and "$-2.20$" in t3
    assert "$95.26$" in t3 and r"\mathbf{-14.67}" in t3
    assert "$-20.82$" in t3 and "$-37.78$" in t3

    # 3. Table 4 Cross-arch M2 collapse (C17 Unified R6 ABMIL + Round 6 TransMIL/DSMIL) & L2-Platt full-row bolding
    t4 = (TABLES_DIR / "t_main_4_m2_calibration.tex").read_text(encoding="utf-8")
    assert "$-1.82$" in t4 and r"\mathbf{+0.0429}" in t4  # C17 Unified R6 ABMIL M2
    assert r"\mathbf{-9.41}" in t4
    assert r"\mathbf{-12.34}" in t4
    assert r"\mathbf{92.88}" in t4 and r"\mathbf{0.0503}" in t4
    assert r"\mathbf{78.47}" in t4 and r"\mathbf{80.90}" in t4  # Small column bolded in L2-Platt rows
    assert "0.1405" in t4 and "0.1132" in t4 and r"\mathbf{92.12}" in t4

    # 4. Table 5 Equal-stratified failure, same-pool PANDA 74.60 (-18.08), untruncated CPTAC k-center (-1.50 / -4.78), UNI2-h encoding
    t5 = (TABLES_DIR / "t_main_5_mitigation_boundary.tex").read_text(encoding="utf-8")
    assert r"\mathbf{-7.69}" in t5
    assert r"\mathbf{-21.56}" in t5
    assert r"\mathbf{-1.39}" in t5
    assert "$92.67$" in t5 and "74.60 ($\\mathbf{-18.08}$)" in t5 and "75.15" not in t5
    assert "95.23 ($\\mathbf{-1.50}$); BAcc $\\mathbf{-4.78}$" in t5
    assert "CAMELYON17 LOCO (Unified R6, $n{=}500$)" in t5
    assert "Policy-matched train (C16 loc.) & AUROC &" in t5
    assert "0.95 / 5.67" in t5 and "47.3" in t5 and "3.46 / 31.68" in t5

    # 5. Table S1 HIPT 780fafa, Table S3 Panel A & D, Table S4 Panel A K1 Holm bold, Table S5 Unified R6 & Panel D
    ts1 = (TABLES_DIR / "t_supp_01_repo_audit.tex").read_text(encoding="utf-8")
    assert "780fafa" in ts1 and "[HEAD]" not in ts1 and "min\\_tissue\\_area\\_mm2=0.01" in ts1
    ts3 = (TABLES_DIR / "t_supp_03_panda_biopsy_full.tex").read_text(encoding="utf-8")
    assert r"Ref.\ ($\le$512) fixed \texttt{s1129} & 0 (0.0\%) & 88.2 & $94.11$ & $-0.02$" in ts3
    assert r"Ref.\ ($\le$512) per-seed & 0 (0.0\%) & 88.2 & $94.13$ & $0.00$" in ts3
    assert "8.39\\% [4.90, 14.98]" in ts3 and "0.10\\% [0.10, 3.63]" in ts3 and "92p:11 (1.15\\%)" in ts3
    ts4 = (TABLES_DIR / "t_supp_04_c16_native_and_9rules.tex").read_text(encoding="utf-8")
    assert r"Patch-grid 8-CC K1 & 48.7\% & 77.1\% & $\mathbf{-6.49}$" in ts4
    assert r"\mathbf{-7.47}" in ts4
    ts5 = (TABLES_DIR / "t_supp_05_hypergeometric_fit.tex").read_text(encoding="utf-8")
    assert "$-3.0097$" in ts5 and "$0.9045$" in ts5 and "$0.9989$" in ts5 and "$0.9064$" in ts5 and "$30.0\\%$" in ts5 and "$28.0\\%$" in ts5
    ts8 = (TABLES_DIR / "t_supp_08_c17_unified_ckpt.tex").read_text(encoding="utf-8")
    assert r"\mathbf{+0.0359}" in ts8 and r"\mathbf{+0.0372}" in ts8 and r"\mathbf{+0.0456}" in ts8
    assert r"\mathbf{-3.61}" in ts8 and r"\mathbf{-3.10}" in ts8 and r"\mathbf{+1.66}" in ts8
    assert "Full + L2-Platt" in t4 and r"\mathbf{-1.59}" in t4 and r"\mathbf{-2.79}" in t4 and "$-0.24$" in t4
    assert "dual\\_avg\\_logits" in t4 and "official\\_avg" not in t4
    ts10 = (TABLES_DIR / "t_supp_10_dsmil_official.tex").read_text(encoding="utf-8")
    assert "avg\\_probs" in ts10 and "dual\\_avg\\_logits" in ts10 and "$96.49$" in ts10

    # 6. Table S11 C17 xsel fixed on Round 6 weights & CPTAC Ref<=512 label
    ts11 = (TABLES_DIR / "t_supp_11_arch_frontend_and_xsel.tex").read_text(encoding="utf-8")
    assert "TransMIL (Round 6) & $95.42$" in ts11
    assert "DSMIL (Round 6) & $95.84$" in ts11
    assert r"PANDA QWK (Ref$\le$512, 4-arch)" in ts11
    assert r"CPTAC BAcc (Ref$\le$512, 4-arch)" in ts11
    assert "96.00" not in ts11

    # 7. Table S13 Panel A strictly x100 & C17 Unified R6 counterfactual + Table S14D MHIM/MIL-Dropout + Table S16
    ts13 = (TABLES_DIR / "t_supp_13_c16_stage_and_counterfactual.tex").read_text(encoding="utf-8")
    assert "$100.00\\pm0.00$" in ts13
    assert "$91.11\\pm2.03$" in ts13
    assert "[$75.03$, $89.06$]" in ts13
    assert "$53.83$" in ts13
    ts14 = (TABLES_DIR / "t_supp_14_equal_stratified_and_union.tex").read_text(encoding="utf-8")
    assert "MHIM-MIL" in ts14 and "MIL-Dropout" in ts14 and r"\mathbf{-19.26}" in ts14
    ts16 = (TABLES_DIR / "t_supp_16_c16_harmonization.tex").read_text(encoding="utf-8")
    assert "Flipped (early-ep underfit)" in ts16 and "$-19.08$" in ts16


def test_round6_validation_and_paired_results() -> None:
    folder = ROOT / "reproduce/results/round6"
    epochs = json.loads((folder / "epochs.json").read_text())
    assert len(epochs) == 14
    assert all(len(row) == 5 and all(5 <= i < 20 for i in row) for row in epochs.values())
    core = json.loads((folder / "core.json").read_text())["records"]
    for mode, key, policy in [("p0", "K1-full", "K1"), ("p1", "M2 train full: infer 512 - infer full", "cap512")]:
        results = json.loads((folder / f"{mode}_single_draw/summary.json").read_text())
        for cohort in ("16", "17"):
            row = core[f"c{cohort}_{policy}"]
            estimate = results[f"CAMELYON{cohort}"][key]["auroc"]
            assert [row[k] for k in ("delta", "lo", "hi")] == pytest.approx(
                [estimate[k] for k in ("estimate", "ci_low", "ci_high")]
            )
