"""Tests for Round-6 theory, 2x2 DiD, and symmetric L2-Platt analysis scripts."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fold_isolation_assertion() -> None:
    mod = _load_script("run_r2_c17_theory_unified_r6", "scripts/plan_a/run_r2_c17_theory_unified_r6.py")

    val_ok = pd.DataFrame({"slide_id": ["v1", "v2"], "center": [1, 2]})
    test_ok = pd.DataFrame({"slide_id": ["t1", "t2"], "center": [0, 0]})
    audit = mod.assert_fold_isolation(0, val_ok, test_ok)
    assert audit["slide_overlap"] == 0
    assert 0 not in audit["val_centers"]
    assert audit["test_centers"] == [0]

    # Slide overlap must fail
    val_leak_slide = pd.DataFrame({"slide_id": ["t1", "v2"], "center": [1, 2]})
    with pytest.raises(AssertionError, match="slide leakage"):
        mod.assert_fold_isolation(0, val_leak_slide, test_ok)

    # Own center in val must fail
    val_leak_center = pd.DataFrame({"slide_id": ["v1", "v2"], "center": [0, 2]})
    with pytest.raises(AssertionError, match="center leakage"):
        mod.assert_fold_isolation(0, val_leak_center, test_ok)

    # Wrong test center must fail
    test_bad_center = pd.DataFrame({"slide_id": ["t1", "t2"], "center": [0, 1]})
    with pytest.raises(AssertionError, match="test split centers mismatch"):
        mod.assert_fold_isolation(0, val_ok, test_bad_center)


def test_dual_gof_excludes_k1_identity() -> None:
    mod = _load_script("run_r2_c17_theory_unified_r6", "scripts/plan_a/run_r2_c17_theory_unified_r6.py")

    rows = [
        {"budget": 512, "K": 1, "yt": 5.0, "yp": 5.0},   # exact identity at K=1
        {"budget": 512, "K": 2, "yt": 7.0, "yp": 8.0},   # error +1
        {"budget": 512, "K": 5, "yt": 10.0, "yp": 11.0},  # error +1
        {"budget": 512, "K": 10, "yt": 12.0, "yp": 13.0}, # error +1
    ]
    res = mod.compute_dual_gof(rows, lambda r: r["yt"], lambda r: r["yp"])
    assert np.isclose(res["all_20"]["mae"], 0.75)
    assert np.isclose(res["k_ge_2_16"]["mae"], 1.0)


def test_2x2_did_exact_arithmetic() -> None:
    mod = _load_script("run_r2_m2_2x2_and_symmetric_calib", "scripts/plan_a/run_r2_m2_2x2_and_symmetric_calib.py")

    rng = np.random.default_rng(42)
    b_len = 201
    # Construct paired bootstrap vectors with known exact DiD = -3.0 on metric "bacc"
    noise = rng.normal(0.0, 0.2, size=b_len)
    noise[0] = 0.0
    v_f512 = 86.0 + noise
    v_ffull = 92.0 + noise  # full expansion = +6.0
    v_d512 = 85.0 + noise
    v_dfull = 88.0 + noise + rng.normal(0.0, 0.05, size=b_len)
    v_dfull[0] = 88.0  # dyn expansion = +3.0 => DiD = 3.0 - 6.0 = -3.0
    valid = np.ones(b_len, dtype=bool)

    cells_mvec = {
        "Full@512": {"bacc": v_f512, "valid_bacc": valid},
        "Full@Full": {"bacc": v_ffull, "valid_bacc": valid},
        "Dyn512@512": {"bacc": v_d512, "valid_bacc": valid},
        "Dyn512@Full": {"bacc": v_dfull, "valid_bacc": valid},
    }
    res = mod.evaluate_2x2_and_did(cells_mvec, metric_names=("bacc",))
    ct = res["contrasts"]["bacc"]
    assert np.isclose(ct["full_expansion"]["delta"], 6.0)
    assert np.isclose(ct["dyn512_expansion"]["delta"], 3.0)
    assert np.isclose(ct["cross_weight_full"]["delta"], -4.0)
    assert np.isclose(ct["did_interaction"]["delta"], -3.0)
    assert ct["did_interaction"]["ci_95"][0] < -3.0 < ct["did_interaction"]["ci_95"][1]
    assert ct["did_interaction"]["p_holm"] >= ct["did_interaction"]["p_bootstrap"]


def test_no_hardcoded_personal_paths_in_r2_scripts() -> None:
    import re

    forbidden_patterns = (r"/home/[a-zA-Z0-9._-]+", r"/Users/[a-zA-Z0-9._-]+", r"/media/" + "NAS")
    script_paths = [
        ROOT / "scripts/plan_a/run_r2_c17_theory_unified_r6.py",
        ROOT / "scripts/plan_a/run_r2_m2_2x2_and_symmetric_calib.py",
        ROOT / "scripts/plan_a/build_r2_revision_truth.py",
    ]
    for p in script_paths:
        text = p.read_text(encoding="utf-8")
        for pat in forbidden_patterns:
            assert re.search(pat, text) is None, f"Found forbidden path pattern {pat!r} in {p}"
