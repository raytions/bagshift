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


# Tables whose tabular (and so the column count) lives in main.tex / supplement.tex.
WRAPPED_COLS = {
    "t_main_1_positioning": 5,
    "t_main_2_specimen_audit": 8,
    "t_main_3_frontend_caps": 11,
    "t_main_4_m2_calibration": 8,
    "t_main_5_mitigation_boundary": 7,
    "t_supp_01_repo_audit": 4,
    "t_supp_02_black_edge": 5,
    "t_supp_06_c16_residual82": 7,
    "t_supp_07_c17_itc_sensitivity": 8,
    "t_supp_16_c16_harmonization": 6,
    "t_supp_19_c17_m2_per_center": 9,
}
# Tables written as full-width panels, each with its own tabular*.
PANEL_TABLES = (
    "t_supp_03_panda_biopsy_full",
    "t_supp_04_c16_native_and_9rules",
    "t_supp_05_hypergeometric_fit",
    "t_supp_05b_hits_and_baselines",
    "t_supp_08_c17_unified_ckpt",
    "t_supp_08b_c17_contrasts",
    "t_supp_09_m2_calib_full",
    "t_supp_09b_symmetric_and_24_settings",
    "t_supp_10_dsmil_official",
    "t_supp_11_arch_frontend_and_xsel",
    "t_supp_12_pathobench_multidraw_recal",
    "t_supp_12b_threshold_transfer",
    "t_supp_13_c16_stage_and_counterfactual",
    "t_supp_14_equal_stratified_and_union",
    "t_supp_15_timing_and_epochs",
    "t_supp_17_hyperparameters",
    "t_supp_18_holm_families",
)
PANEL_BEGIN = re.compile(r"\\begin\{tabular\*\}\{\\textwidth\}\{@\{\\extracolsep\{\\fill\}\}(.+)@\{\}\}$")
NOT_DATA = (r"\begin{tabular*}", r"\end{tabular*}", r"\toprule", r"\midrule", r"\bottomrule", r"\cmidrule", r"\addlinespace")


def _data_rows(text: str, ncols: int | None) -> list[tuple[int | None, str]]:
    """(expected columns, row) for every row without a spanning cell."""
    rows = []
    for line in text.splitlines():
        if begin := PANEL_BEGIN.match(line):
            ncols = sum(c in "lcr" for c in re.sub(r">\{[^}]*\}p\{[^}]*\}", "l", begin[1]))
        elif line.strip() and not line.startswith(NOT_DATA) and r"\multicolumn" not in line:
            rows.append((ncols, line))
    return rows


def test_medima_tables_zero_drift_columns_and_hygiene(tmp_path: Path) -> None:
    mod = _load_generate_tables()
    mod.OUT = tmp_path
    outputs = mod.generate_all()
    assert sorted(p.stem for p in outputs) == sorted((*WRAPPED_COLS, *PANEL_TABLES))
    expected = {p.name for p in TABLES_DIR.glob("t_*.tex")}
    assert len(expected) == 51
    assert {p.name for p in tmp_path.glob("*.tex")} == expected
    for name in sorted(expected):
        path = tmp_path / name
        assert path.read_bytes() == (TABLES_DIR / name).read_bytes(), f"{name} drifted on regeneration!"
        text = path.read_text(encoding="utf-8")
        assert not BANNED_CI.findall(text), f"Banned workflow/path term in {name}: {BANNED_CI.findall(text)}"
        assert not BANNED_CS.findall(text), f"Banned internal ID in {name}: {BANNED_CS.findall(text)}"
        assert not SIGNED_ZERO.findall(text), f"Signed zero in {name}: {SIGNED_ZERO.findall(text)}"
        if name.endswith("_note.tex"):
            continue
        assert r"\footnotesize" not in text, f"Unwrapped \\footnotesize footnote remained inside tabular in {path.name}"
        assert r"\tiny" not in text and all(float(x) >= 6 for x in re.findall(r"\\fontsize\{([\d.]+)\}", text)), f"Font below 6 pt in {path.name}"
        rows = _data_rows(text, WRAPPED_COLS.get(path.stem))
        assert len(rows) >= 6, f"Unexpectedly few rows in {path.name}"
        for ncols, row in rows:
            assert row.replace(r"\&", "").count("&") + 1 == ncols, f"Column mismatch in {path.name}: {row}"


def test_medima_key_numbers_match_authoritative_jsons() -> None:

    def _read(*stems: str) -> str:
        """Table bodies followed by their notes."""
        paths = [TABLES_DIR / f"{stem}{end}" for stem in stems for end in (".tex", "_note.tex")]
        return "\n".join(p.read_text(encoding="utf-8") for p in paths if p.exists())

    def _line(text: str, start: str) -> str:
        return next(line for line in text.splitlines() if line.startswith(start))

    # Table 1: zero self-preprint citation; the 2x2 varies training, inference keeps the predictor fixed
    t1 = _read("t_main_1_positioning")
    assert ("yuan2026" + "bagshift") not in t1 and ("2608." + "15970") not in t1
    assert r"Yes (inference);\\$2{\times}2$ for training" in t1

    # Table 2: reference banner, keep conditions, A100 (20x tcga.csv), unconverted 20x CLAM default
    t2 = _read("t_main_2_specimen_audit")
    assert "Full-bag ref." in t2
    assert "0.0003--6.55\\,mm$^2$" in t2 and "five independent code bases" in t2
    assert r"\texttt{A025}" in t2 and "0 (0.0\\%; 0/0)" in t2
    assert r"\texttt{A050} ($>$0.50\,mm$^2$) / \texttt{S32} (C16, $\ge$32p)" in t2
    assert r"\texttt{CLAM100\_pixel} ($>$6.55\,mm$^2$, $\ge$401p)" in t2
    assert "unconverted 20$\\times$ pixel threshold; not run on C16" in t2
    assert r"\texttt{A100} (20$\times$ \texttt{tcga.csv}" in t2 and "6 (0.6\\%; 0/6)" in t2
    assert "hybrid Clopper--Pearson" in t2 and "Safe zone" not in t2
    assert "377 (39.5\\%; 157/220)" in t2 and "$-39.54$" in t2
    assert r"\mathbf{-6.49}" in t2

    # Table 3: exploratory C16 M2 unbolded; C16 10-draw Mean bolded exactly where its seven-contrast Holm family is significant
    t3 = _read("t_main_3_frontend_caps")
    assert r"$^\S$" in t3 and "Full @ val.\\ Spec$\\ge$95\\%" in t3
    assert all(r"\mathbf{" not in cell for cell in _line(t3, r"M2 dyn-512 $\to$ full").split("&")[1:5])
    family = json.loads((RESULTS_DIR / "plan_a/revision_r2/r2_revision_truth.json").read_text())
    c006 = family["C006_10draw_cross_arch_subgroups"]["CAMELYON16"]["abmil"]
    mean10 = _line(t3, "M1 cap-512 (10-draw Mean")
    assert r"C16$^\dagger$" in mean10
    assert r"$\mathbf{-20.82}$" in mean10 and r"$\mathbf{-37.78}$" in mean10 and r"$\mathbf{-10.41}$" in mean10
    assert r"^\S" not in "".join(mean10.split("&")[1:5]) and "contrasts" in c006

    # Table 4: bold needs both tests, a circle marks bootstrap-only cells, Panel B lists all ten settings
    t4 = _read("t_main_4_m2_calibration")
    for did in ("+0.0359", "+0.0372", "+0.0456", "+0.0541", "+0.2338", "+0.3642"):
        assert rf"$\mathbf{{{did}}}$" in t4
    for raw in ("+0.0429", "+0.0595", "+0.0705", "-9.41", "-12.34"):
        assert rf"${raw}$$^\circ$" in t4 and rf"\mathbf{{{raw}}}" not in t4
    assert "$-1.59$" in t4 and "$-2.79$" in t4 and "$-0.24$" in t4
    assert r"TOST $\pm1.28$ / $\pm3.23$" in t4
    assert len(re.findall(r"& [0-4]/4 better \\", t4)) == 10 and t4.count("C16 M2") >= 3
    # L2-Platt tallies quoted in the manuscript and the submission files
    mod = _load_generate_tables()
    assert mod.platt_improvement_counts() == {"bacc": 8, "nll": 7, "ece": 7, "brier": 8, "brier4": 7, "all4": 6}
    matched = mod.platt_improvement_counts(mod.MATCHED_SETTINGS)
    assert [matched[k] for k in ("nll", "brier", "ece", "bacc")] == [20, 20, 17, 16]

    # Table 5: Localized parenthesized Holm-bolded deltas + C16 policy-matched exploratory dagger unbolded
    t5 = _read("t_main_5_mitigation_boundary")
    assert r"94.17 ($\mathbf{-2.56}$)" in t5
    assert r"73.24 ($\mathbf{-17.78}$)" in t5
    assert r"65.68 ($\mathbf{-16.62}$)" in t5
    assert r"Policy-matched train (C16 loc.)$^\dagger$" in t5
    assert r"Init.\ ($-1.12$) / Unif.\ ($-19.08$)" in t5
    assert r"\mathbf{-19.08}" not in t5
    assert r"\mathbf{-7.69}" in t5 and r"\mathbf{-1.39}" in t5

    # Table S1: physical formulas, slide-height-dependent TRIDENT rule, code inspection
    ts1 = _read("t_supp_01_repo_audit")
    assert "1.55" in ts1 and "6.55" in ts1 and "code inspection" in ts1
    assert "2,000" in ts1 and "H^2/4000" in ts1.replace(" ", "") and "0.004--0.43" in ts1

    # Table S3: keep conditions, ultra-long note, 57.2 / 88.1 kept%, 944/954 byte-identical note, hybrid CP
    ts3 = _read("t_supp_03_panda_biopsy_full")
    assert "only 3 high-grade" in ts3 and "57.2 / 88.1" in ts3 and "944/954" in ts3
    assert "hybrid pooled-control Clopper--Pearson" in ts3

    # Table S4 / S9 notes hold the values the main text cites
    assert "0.942" in _read("t_supp_04_c16_native_and_9rules")

    # Table S5: reduced-constant models, logit-link baselines, Center 4 drift
    ts5 = _read("t_supp_05_hypergeometric_fit", "t_supp_05b_hits_and_baselines")
    assert "Noisy-OR mean neg." not in ts5 and "conditional extrapolation" not in ts5.lower()
    for value in ("$-3.0097$", "$-2.6689$", "$0.9045$", "$0.7958$", "$0.9558$", "$0.9485$", "$0.8882$", "0.533", "23.18\\%", "0.66\\%"):
        assert value in ts5, value

    # Table S8: two independent runs, then M2-vs-full and DiD contrasts with seed-level tests and NLL
    ts8 = _read("t_supp_08_c17_unified_ckpt", "t_supp_08b_c17_contrasts")
    assert "two independent training runs" in ts8 and "at least 46 of its 50 checkpoints" in ts8
    assert r"\mathbf{-2.17}" in ts8 and r"\mathbf{-10.76}" in ts8
    assert "1-layer CI" in ts8 and "2-layer CI" in ts8 and "Seed SD (sign)" in ts8
    assert r"\mathbf{-3.10}" in ts8  # Overall Sens. DiD ABMIL significant in both tests
    assert sum(r" & NLL & " in line for line in ts8.splitlines()) >= 3

    # Table S9: C16 full-bag controls, logit-based AUROC, both tests in Panel C, all 24 fitted settings
    ts9 = _read("t_supp_09_m2_calib_full", "t_supp_09b_symmetric_and_24_settings")
    assert ts9.count("Full-bag training, Raw & ") == 6 and ts9.count("Full-bag training, L2-Platt & ") == 3
    assert "$98.21$" not in ts9 and "$98.56$" not in ts9
    assert "$-12.93$ / $-12.17$" in ts9 and r"\pm 1.28" in ts9 and r"\pm 3.23" in ts9
    assert "16/24 & 12/24 & 20/24 & 17/24 & 20/24" in ts9
    controls = json.loads((RESULTS_DIR / "plan_a/m2_calibration/summary.json").read_text())["calibration_benchmark"]["CAMELYON16"]
    assert all(f"{controls[f'{arch}__Ref_full_fullval']['methods']['raw'][m]:.4f}" in ts9 for arch in ("abmil", "transmil", "dsmil") for m in ("brier", "ece", "nll"))

    # Tables S10-S12: readout changes in BAcc/Spec, top-k specificity and ECE, absolute operating points
    ts10 = _read("t_supp_10_dsmil_official")
    assert "0/18" in ts10 and "$+1.13$" in ts10 and "$+2.10$" in ts10 and "7/9" in ts10
    ts11 = _read("t_supp_11_arch_frontend_and_xsel")
    assert "attention top-128" in ts11 and "highest attention" in ts11
    ts12 = _read("t_supp_12_pathobench_multidraw_recal", "t_supp_12b_threshold_transfer")
    assert r"91.73 / 85.90 / 83.78\%" in ts12 and "shift of the full-bag reference" in ts12

    # Table S13: masked subsets are named; Table S14: capped bags, Union-Rand. intervals, pre-registered family
    ts13 = _read("t_supp_13_c16_stage_and_counterfactual")
    assert "$n{=}128$" in ts13 and "$n{=}368$" in ts13 and "($95.26$, 500 slides)" in ts13
    ts14 = _read("t_supp_14_equal_stratified_and_union")
    assert "PANDA ABMIL (multi-view + CVaR + EMA, 5 seeds)" in ts14 and r"$\le$512 patches" in ts14
    prereg = json.loads((RESULTS_DIR / "confirmatory_frozen_alpha/confirmatory_holm_bootstrap.json").read_text())
    for c in prereg["panda"]["contrasts"] + prereg["camelyon16"]["contrasts"]:
        line = _line(ts14, f"{c['id']} & ")
        delta = f"{100 * c['delta']:+.2f}"
        assert (rf"$\mathbf{{{delta}}}$" if c["significant_holm_0.05"] else f"${delta}$") in line, c["id"]
        assert f"[${100 * c['ci_95'][0]:+.2f}$, ${100 * c['ci_95'][1]:+.2f}$]" in line, c["id"]

    # Table S15: every C16 and C17 training arm, floor/ceiling counts
    ts15 = _read("t_supp_15_timing_and_epochs")
    assert "36 of the 80 unified selections" in ts15 and "13 of 25 full-bag TransMIL" in ts15
    assert all(_line(ts15, arm) for arm in ("DSMIL dynamic 512 & 6", "TransMIL dynamic 512 & 7", "Static 128 & 8", "TransMIL full bag & unified"))

    # Table S16: Patho-Bench UNI2-h inception note + C17 provenance footnote
    ts16 = _read("t_supp_16_c16_harmonization")
    assert "C17 checkpoint provenance" in ts16 and "$-19.08$" in ts16
    assert "Unified from inception" in ts16
    assert "$-11.43$" in ts16 and "$-20.82$" in ts16

    # Tables S17-S19: hyperparameters and objectives, Holm registry, unified per-center M2
    ts17 = _read("t_supp_17_hyperparameters")
    assert "1,536" in ts17 and "2,560" in ts17 and "0.99" in ts17 and "17, 101, 911, 2027, 3407" in ts17
    assert r"L_{\text{full}} + \alpha\,\mathrm{mean}(L_{\text{keep}}, L_{\text{rand}}, L_{\text{win}})" in ts17
    assert r"\mathrm{CVaR}_{25\%} + 0.2\,L_{\text{EMA}}" in ts17
    ts18 = _read("t_supp_18_holm_families")
    families = [row.split(" & ") for _, row in _data_rows((TABLES_DIR / "t_supp_18_holm_families.tex").read_text(encoding="utf-8"), None)][1:]
    assert len(families) == 21  # main text and supplement cite 21 families
    status = [f[-1].removesuffix(r" \\") for f in families]
    assert status.count("Pre-registered") == 1 and "Locked-protocol replication" in families[status.index("Pre-registered")][1]
    assert sum(x.startswith("Exploratory") for x in status) == 14 and "14 are exploratory" in ts18
    ts19 = _read("t_supp_19_c17_m2_per_center")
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
