from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "confirmatory_holm_bootstrap.py"
SPEC = importlib.util.spec_from_file_location("confirmatory_holm_bootstrap", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_holm_matches_textbook_example():
    adjusted = MODULE.holm([0.01, 0.04, 0.03, 0.005])
    np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06, 0.02])


def test_analyse_paired_contrast_and_null():
    rng = np.random.default_rng(0)
    labels = np.repeat([0, 1], 40)
    good = labels + rng.normal(0, 0.3, size=(2, 3, 80))  # [S, D, n]
    noise = rng.normal(0, 1, size=(2, 3, 80))
    result = MODULE.analyse(
        {"good": good, "noise": noise, "good_copy": good.copy()}, labels, labels, "auroc",
        [{"id": "a", "a": "good", "b": "noise"}, {"id": "b", "a": "good_copy", "b": "good"}], iterations=500,
    )
    effect, null = result["contrasts"]
    assert effect["delta"] > 0.3 and effect["ci_95"][0] > 0 and effect["significant_holm_0.05"]
    assert null["delta"] == 0 and null["p_bootstrap"] == 1.0 and not null["significant_holm_0.05"]
