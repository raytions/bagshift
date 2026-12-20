from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "paired_stratified_bootstrap.py"
SPEC = importlib.util.spec_from_file_location("paired_bootstrap", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def records(predictions):
    labels = [0, 0, 1, 1, 0, 0, 1, 1]
    providers = ["karolinska"] * 4 + ["radboud"] * 4
    return [
        {"slide_id": str(i), "label": label, "prediction": prediction, "provider": provider}
        for i, (label, prediction, provider) in enumerate(zip(labels, predictions, providers))
    ]


def test_paired_bootstrap_detects_perfect_candidate():
    baseline = records([1, 1, 0, 0, 1, 1, 0, 0])
    candidate = records([0, 0, 1, 1, 0, 0, 1, 1])
    result = MODULE.paired_stratified_bootstrap(
        baseline, candidate, "balanced_accuracy", iterations=50, seed=1
    )
    assert result["observed_delta"] == pytest.approx(1.0)
    assert result["delta_ci_95"] == pytest.approx([1.0, 1.0])


def test_alignment_rejects_nonidentical_ids():
    baseline = records([0] * 8)
    candidate = records([0] * 8)
    candidate.pop()
    with pytest.raises(ValueError, match="identical slide IDs"):
        MODULE.align_records(baseline, candidate)
