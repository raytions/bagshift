from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
HIER_SCRIPT = ROOT / "scripts/analysis/run_hierarchical_m2_calibration.py"
HYP_SCRIPT = ROOT / "scripts/analysis/run_hypergeometric_baselines_and_ooc_diag.py"
HIER_JSON = ROOT / "reproduce/results/plan_a/revision_truth/hierarchical_m2_bootstrap.json"
HYP_JSON = ROOT / "reproduce/results/plan_a/revision_truth/hypergeometric_diagnostics_and_baselines.json"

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
            "/home/" + "rcyuan",
            "/media/" + "NAS",
            "XT" + "Data",
            "yang" + "lab",
        ]
    ),
    re.IGNORECASE,
)
BANNED_CS = re.compile(r"\b(?:R2|R3|C0[01][0-9])\b")


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_hierarchical_bootstrap_widens_under_seed_heterogeneity() -> None:
    mod = _load_module("hier_m2", HIER_SCRIPT)
    rng = np.random.default_rng(123)
    n_boot = 2000
    # 5 seeds with large between-seed spread, small within-seed case-cluster noise
    seed_means = np.array([-3.0, -1.0, 0.0, 1.5, 2.5])
    mat_sb = np.zeros((5, n_boot + 1), dtype=np.float64)
    mat_sb[:, 0] = seed_means
    mat_sb[:, 1:] = seed_means[:, None] + rng.normal(0.0, 0.25, size=(5, n_boot))
    valid_b = np.ones(n_boot + 1, dtype=bool)
    seed_w = mod.generate_outer_seed_weights(5, n_boot, seed=4416)

    res = mod.summarize_hierarchical_vector(mat_sb, valid_b, seed_w, is_contrast=True)
    w1 = res["ci_95_1layer"][1] - res["ci_95_1layer"][0]
    w2 = res["ci_95_2layer"][1] - res["ci_95_2layer"][0]
    assert res["estimate"] == pytest.approx(0.0, abs=1e-12)
    assert w2 > 3.0 * w1
    assert res["sign_agreement"]["n_seeds"] == 5

    tost = mod.compute_tost_equivalence(mat_sb, valid_b, seed_w)
    m1 = tost["one_layer_case_cluster"]["min_claimable_equiv_bound_pp"]
    m2 = tost["two_layer_seed_x_case_cluster"]["min_claimable_equiv_bound_pp"]
    assert m2 > 3.0 * m1
    lo90, hi90 = tost["two_layer_seed_x_case_cluster"]["ci_90"]
    assert m2 == pytest.approx(max(abs(lo90), abs(hi90)), abs=1e-12)


def test_loo_ols_exact_linear_recovery() -> None:
    mod = _load_module("hyp_diag", HYP_SCRIPT)
    x = np.column_stack([np.ones(10), np.arange(10, dtype=np.float64)])
    y = 2.5 + 1.25 * np.arange(10, dtype=np.float64)
    preds = mod.loo_ols_predictions(x, y)
    assert np.allclose(preds, y, atol=1e-10)


def test_revision_truth_jsons_schema_and_clean_terminology() -> None:
    if not HIER_JSON.exists() or not HYP_JSON.exists():
        pytest.skip("Revision truth JSON files not present")

    hier_txt = HIER_JSON.read_text(encoding="utf-8")
    hyp_txt = HYP_JSON.read_text(encoding="utf-8")
    assert not BANNED_CI.findall(hier_txt) and not BANNED_CS.findall(hier_txt)
    assert not BANNED_CI.findall(hyp_txt) and not BANNED_CS.findall(hyp_txt)

    hier = json.loads(hier_txt)
    jh = hier["camelyon17_three_arch"]["joint_3arch_holm"]
    # ECE DiD 3/3 significant under 2-layer bootstrap
    for ak in ("abmil_unified", "transmil", "dsmil"):
        assert jh["did_interaction_3arch"]["ece"][ak]["sig_holm_2layer"] is True
        # Overall Sens. DiD present in 3-arch Holm family
        assert "sens" in jh["did_interaction_3arch"]
        # Symmetric Dyn+Platt - Full+Platt BAcc non-significant under 2-layer bootstrap
        assert jh["dyn_platt_minus_full_platt_tau05_3arch"]["bacc"][ak]["sig_holm_2layer"] is False

    # DSMIL TOST bounds
    tost = hier["camelyon17_three_arch"]["dsmil_bacc_tost"]
    assert tost["one_layer_case_cluster"]["min_claimable_equiv_bound_pp"] == pytest.approx(1.2847, abs=0.05)
    assert tost["two_layer_seed_x_case_cluster"]["min_claimable_equiv_bound_pp"] == pytest.approx(3.23, abs=0.10)

    # 7-config L2-Platt vs Raw tally
    tally = hier["l2_platt_vs_raw_audit"]["improvement_tally"]
    assert tally["ece"]["n_improved"] == 6 and tally["ece"]["n_total"] == 7
    assert tally["ece"]["not_improved_configs"] == ["c17_kcenter512_dsmil"]
    for m in ("brier", "nll", "bacc"):
        assert tally[m]["n_improved"] == 7 and tally[m]["n_total"] == 7

    hyp = json.loads(hyp_txt)
    diag = hyp["camelyon17_ooc_b512_k1_fpr_decomposition"]
    assert diag["val_single_draw_fpr_weighted_pct"] == pytest.approx(1.82, abs=0.02)
    assert diag["test_empirical_single_draw_fpr_pooled_pct"] == pytest.approx(5.24, abs=0.02)
    assert diag["ooc_meanfield_k1_noisy_or_fpr_weighted_pct"] == pytest.approx(0.66, abs=0.02)
    assert diag["center4_test_fpr_pct"] == pytest.approx(23.18, abs=0.02)
