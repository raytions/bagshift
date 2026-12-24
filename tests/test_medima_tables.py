from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GEN_PATH = ROOT / "reproduce/generate_tables.py"
TABLES_DIR = ROOT / "reproduce/tables_ref"
RESULTS_DIR = ROOT / "reproduce/results"

BANNED_CI = re.compile(
    "|".join(
        [
            "Round " + "6",
            "Round-" + "6",
            "Unified " + "R6",
            r"\blega" + r"cy\b",
            r"\bPlan " + r"A\b",
            r"\bTier " + r"B\b",
            r"\bStage " + r"1\b",
            "yuan2026" + "bagshift",
            r"2608\." + "15970",
            r"/home/[^/]+/",
            "/media/" + "NAS",
            "XT" + "Data",
            "yang" + "lab",
        ]
    ),
    re.IGNORECASE,
)
BANNED_CS = re.compile(r"\b(?:R2|R3|C0[01][0-9])\b")
SIGNED_ZERO = re.compile(r"[+-]0\.0+(?!\d)")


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
    assert r"\mathbf{-0.55}" not in text
    assert "$-0.55$" in text

    data_rows = [
        line for line in text.splitlines()
        if line.strip() and not line.startswith("\\midrule") and not line.startswith("\\multicolumn")
    ]
    assert len(data_rows) == 11
    for row in data_rows:
        assert row.replace(r"\&", "").count("&") == 9


def test_medima_23_tables_zero_drift_columns_and_hygiene(tmp_path: Path) -> None:
    expected_cols = {
        "t_main_1_positioning.tex": 5,
        "t_main_2_specimen_audit.tex": 8,
        "t_main_3_frontend_caps.tex": 11,
        "t_main_4_m2_calibration.tex": 8,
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
        "t_supp_17_hyperparameters.tex": 8,
        "t_supp_18_holm_families.tex": 6,
        "t_supp_19_c17_m2_per_center.tex": 9,
    }
    if not (RESULTS_DIR / "plan_a/revision_truth/hierarchical_m2_bootstrap.json").exists():
        pytest.skip("Revision truth artifacts not present")

    expected_ref = {name: (TABLES_DIR / name).read_text(encoding="utf-8") for name in expected_cols}
    note_names = [
        f"{Path(name).stem}_note.tex"
        for name in expected_cols
        if (TABLES_DIR / f"{Path(name).stem}_note.tex").exists()
    ]
    assert len(note_names) == 12
    expected_notes = {n: (TABLES_DIR / n).read_text(encoding="utf-8") for n in note_names}

    mod = _load_generate_tables()
    mod.OUT = tmp_path
    outputs = mod.generate_all()
    assert len(outputs) == 24

    for name, ncols in expected_cols.items():
        text = (tmp_path / name).read_text(encoding="utf-8")
        assert text == expected_ref[name], f"Table {name} drifted on regeneration!"
        assert not BANNED_CI.findall(text), f"Banned workflow/path term in {name}: {BANNED_CI.findall(text)}"
        assert not BANNED_CS.findall(text), f"Banned internal ID in {name}: {BANNED_CS.findall(text)}"
        assert not SIGNED_ZERO.findall(text), f"Signed zero in {name}: {SIGNED_ZERO.findall(text)}"
        assert r"\footnotesize" not in text, f"Unwrapped \\footnotesize footnote remained inside tabular in {name}"
        note_name = f"{Path(name).stem}_note.tex"
        note_path = tmp_path / note_name
        if note_name in expected_notes:
            assert note_path.exists(), f"Missing generated note {note_name}"
            ntext = note_path.read_text(encoding="utf-8")
            assert ntext == expected_notes[note_name], f"Note {note_name} drifted on regeneration!"
            assert not BANNED_CI.findall(ntext), f"Banned term in {note_name}: {BANNED_CI.findall(ntext)}"
            assert not BANNED_CS.findall(ntext), f"Banned internal ID in {note_name}: {BANNED_CS.findall(ntext)}"
            assert not SIGNED_ZERO.findall(ntext), f"Signed zero in {note_name}: {SIGNED_ZERO.findall(ntext)}"
        data_rows = [
            line for line in text.splitlines()
            if line.strip()
            and not line.startswith(r"\midrule")
            and not line.startswith(r"\cmidrule")
            and not line.startswith(r"\addlinespace")
            and r"\multicolumn" not in line
        ]
        assert len(data_rows) >= 6, f"Unexpectedly few rows in {name}"
        for row in data_rows:
            assert row.replace(r"\&", "").count("&") == ncols - 1, f"Column mismatch in {name}: {row}"


def test_medima_key_numbers_match_authoritative_jsons() -> None:
    if not (RESULTS_DIR / "plan_a/revision_truth/hierarchical_m2_bootstrap.json").exists():
        pytest.skip("Revision truth artifacts not present")

    def _read_with_note(fname: str) -> str:
        base = (TABLES_DIR / fname).read_text(encoding="utf-8")
        npath = TABLES_DIR / f"{Path(fname).stem}_note.tex"
        return base + ("\n" + npath.read_text(encoding="utf-8") if npath.exists() else "")

    # Table 1: zero self-preprint citation
    t1 = _read_with_note("t_main_1_positioning.tex")
    assert ("yuan2026" + "bagshift") not in t1 and ("2608." + "15970") not in t1

    # Table 2: reference banner, A025, low-empty floor, unmodified 20x CLAM default, hybrid CP bounds, 1.55 mm^2
    t2 = _read_with_note("t_main_2_specimen_audit.tex")
    assert "Full-bag ref." in t2
    assert "0.001--1.55\\,mm$^2$" in t2
    assert r"\texttt{A025}" in t2 and "0 (0.0\\%; 0/0)" in t2
    assert r"\texttt{A100} (20$\times$ \texttt{tcga.csv}" in t2 and "6 (0.6\\%; 0/6)" in t2
    assert "low-empty" in t2 and "Safe zone" not in t2
    assert "unmod.\\ 20$\\times$" in t2
    assert "hybrid Clopper--Pearson" in t2
    assert "377 (39.5\\%; 157/220)" in t2 and "$-39.54$" in t2
    assert r"\mathbf{-6.49}" in t2

    # Table 3: C16 M2 exploratory dagger unbolded + unadjusted section marker + val Spec>=95% denominator footnote
    t3 = _read_with_note("t_main_3_frontend_caps.tex")
    assert r"C16$^\dagger$" in t3
    assert r"$^\S$" in t3
    assert "Full @ val.\\ Spec$\\ge$95\\%" in t3
    m2_line = next(line for line in t3.splitlines() if r"C16$^\dagger$" in line)
    c16_cells = m2_line.split("&")[1:5]
    assert all(r"\mathbf{" not in cell for cell in c16_cells)

    # Table 4: 8 cols, 2-layer ECE DiD 3/3 bolded, Dyn+Platt vs Full+Platt BAcc unbolded, DSMIL TOST
    t4 = _read_with_note("t_main_4_m2_calibration.tex")
    assert r"\mathbf{+0.0359}" in t4 and r"\mathbf{+0.0372}" in t4 and r"\mathbf{+0.0456}" in t4
    assert r"\mathbf{-1.59}" not in t4 and r"\mathbf{-2.79}" not in t4
    assert "$-1.59$" in t4 and "$-2.79$" in t4 and "$-0.24$" in t4
    assert r"TOST $\pm1.28$ / $\pm3.23$" in t4
    assert "6/7" in t4 and "7/10" in t4 and "C16 M2" in t4
    # L2-Platt tallies quoted in the manuscript and the submission files
    mod = _load_generate_tables()
    assert mod.platt_improvement_counts() == {"bacc": 8, "nll": 7, "ece": 7, "brier": 8, "brier4": 7, "all4": 6}
    matched = mod.platt_improvement_counts(mod.MATCHED_SETTINGS)
    assert [matched[k] for k in ("nll", "brier", "ece", "bacc")] == [20, 20, 17, 16]

    # Table 5: Localized parenthesized Holm-bolded deltas + C16 policy-matched exploratory dagger unbolded
    t5 = _read_with_note("t_main_5_mitigation_boundary.tex")
    assert r"94.17 ($\mathbf{-2.56}$)" in t5
    assert r"73.24 ($\mathbf{-17.78}$)" in t5
    assert r"65.68 ($\mathbf{-16.62}$)" in t5
    assert r"Policy-matched train (C16 loc.)$^\dagger$" in t5
    assert r"Init.\ ($-1.12$) / Unif.\ ($-19.08$)" in t5
    assert r"\mathbf{-19.08}" not in t5
    assert r"\mathbf{-7.69}" in t5 and r"\mathbf{-1.39}" in t5

    # Table S1: physical formula & code inspection
    ts1 = _read_with_note("t_supp_01_repo_audit.tex")
    assert "1.55" in ts1 and "6.55" in ts1 and "code inspection" in ts1

    # Table S3: ultra-long 3 high-grade note, 57.2 / 88.1 kept%, 944/954 byte-identical note, hybrid CP
    ts3 = _read_with_note("t_supp_03_panda_biopsy_full.tex")
    assert "only 3 high-grade" in ts3
    assert "57.2 / 88.1" in ts3 and "944/954" in ts3
    assert "hybrid pooled-control Clopper--Pearson" in ts3

    # Table S5: identity rows removed, Panel E baselines + Center 4 23.18% drift
    ts5 = _read_with_note("t_supp_05_hypergeometric_fit.tex")
    assert "Noisy-OR mean neg." not in ts5
    assert "$-3.0097$" in ts5 and "$-2.6689$" in ts5 and "$0.9045$" in ts5
    assert "$0.7958$" in ts5 and "23.18\\%" in ts5 and "0.66\\%" in ts5

    # Table S8: Panel A includes Spec & BAcc p_Holm + Panel B 1L/2L DiD rows
    ts8 = _read_with_note("t_supp_08_c17_unified_ckpt.tex")
    assert r"\mathbf{-2.17}" in ts8 and r"\mathbf{-10.76}" in ts8
    assert "DiD (1-layer 95\\% CI)" in ts8 and "DiD (2-layer 95\\% CI)" in ts8 and "DiD seed SD (sign)" in ts8
    assert r"\mathbf{-3.10}" in ts8  # Overall Sens. DiD ABMIL Holm-significant

    # Table S9: Full Raw -> Full+Platt controls + logit-based TS AUROC invariance + 2L CIs + DSMIL TOST
    ts9 = _read_with_note("t_supp_09_m2_calib_full.tex")
    assert "Full Raw" in ts9 and "Full + L2-Platt" in ts9
    assert "$+0.0153$" in ts9 and "$+0.0040$" in ts9
    assert "$98.21$" not in ts9 and "$98.56$" not in ts9
    assert "Sens: $0.05$ / $0.19$" in ts9 and "0.022" in ts9
    assert r"\pm 1.28" in ts9 and r"\pm 3.23" in ts9

    # Table S16: clean academic naming + Patho-Bench UNI2-h inception note + C17 provenance footnote
    ts16 = _read_with_note("t_supp_16_c16_harmonization.tex")
    assert "C17 checkpoint provenance" in ts16 and "$-19.08$" in ts16
    assert "Unified from inception" in ts16
    assert "$-11.43$" in ts16 and "$-20.82$" in ts16

    # Table S17, S18 & S19: hyperparameters, honest Holm classification, and unified per-center M2
    ts17 = _read_with_note("t_supp_17_hyperparameters.tex")
    assert r"src/bagshift/\{panda/model.py, strong\_mil.py, instance\_masking.py\}" in ts17
    assert "1,536" in ts17 and "2,560" in ts17 and "0.99" in ts17 and "17, 101, 911, 2027, 3407" in ts17
    ts18 = _read_with_note("t_supp_18_holm_families.tex")
    assert "2-layer seed$\\times$cluster" in ts18 and "Exploratory" in ts18 and "Post-hoc" in ts18
    assert sum(line.count("&") > 0 for line in ts18.splitlines()) == 20  # main text and supplement cite 20 families
    ts19 = _read_with_note("t_supp_19_c17_m2_per_center.tex")
    assert "52.79" in ts19 and "21.72" in ts19 and "Center~4" in ts19
    assert "$+1.82$" in ts19 and "$+4.76$" not in ts19


def test_validation_and_paired_results() -> None:
    folder = RESULTS_DIR / "round6"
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


def test_spec95_sensitivity_midpoint_matches_published_results() -> None:
    mod = _load_generate_tables()
    sens = mod.spec95_rule_sensitivity()
    truth = mod.load_json(mod.CLOSURE_TRUTH)["mean_vs_max_equal_spec"]
    recal = mod.load_json(mod.UNIFIED_DIR / "recalibration/summary.json")["CAMELYON16"]["M2 infer cap512 vs full"]
    metrics = ("bacc", "sens", "spec", "small_sens")
    for cohort, key in (("CAMELYON16", "CAMELYON16_UNI2_ABMIL"), ("CAMELYON17", "CAMELYON17_LOCO_ABMIL")):
        published = truth[key]["val_spec95"]["mean"]
        assert sens[cohort]["midpoint"]["mean10"] == pytest.approx([published[m]["estimate"] for m in metrics])
    for rule, regime in (("midpoint", "spec95_recal"), ("tau05", "fixed_05")):
        assert sens["CAMELYON16"][rule]["draw_pooled"][0] == pytest.approx(recal[regime]["bacc_a"])
    assert sens["CAMELYON16"]["midpoint"]["full"] == pytest.approx([recal["spec95_recal"][f"{m}_b"] for m in metrics])
    assert sens["CAMELYON16"]["tau05"]["full"][0] == pytest.approx(recal["fixed_05"]["sens_b"])
