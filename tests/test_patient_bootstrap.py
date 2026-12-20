from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "paired_patient_bootstrap.py"
SPEC = importlib.util.spec_from_file_location("patient_bootstrap", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def records(probabilities):
    labels = [0, 0, 1, 1]
    return [
        {"patient_id": str(i), "label": label, "probability": probability}
        for i, (label, probability) in enumerate(zip(labels, probabilities))
    ]


def test_patient_bootstrap_detects_improved_balanced_accuracy():
    baseline = records([0.9, 0.8, 0.2, 0.1])
    candidate = records([0.1, 0.2, 0.8, 0.9])
    result = MODULE.paired_patient_bootstrap(
        baseline, candidate, "balanced_accuracy", iterations=50, seed=1
    )
    assert result["observed_delta"] == pytest.approx(1.0)
    assert result["delta_ci_95"] == pytest.approx([1.0, 1.0])


def test_patient_alignment_rejects_nonidentical_ids():
    baseline = records([0.1] * 4)
    candidate = records([0.1] * 4)
    candidate.pop()
    with pytest.raises(ValueError, match="identical patient IDs"):
        MODULE.align_records(baseline, candidate)
