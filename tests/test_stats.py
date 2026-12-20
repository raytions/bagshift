from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from bagshift.stats import (
    brier_score,
    cell_matrices,
    centered_bootstrap_p,
    expected_calibration_error,
    format_significant,
    holm_bonferroni,
    is_holm_significant,
    paired_bootstrap_weights,
    paired_metric_bootstrap,
    weighted_metrics_from_matrices,
)


def test_centered_bootstrap_p_exact_and_monotonic():
    rng = np.random.default_rng(42)
    # Null centered around observed_delta = 0.0 -> large p-value
    null_boot = rng.normal(0.0, 1.0, size=2000)
    p_null = centered_bootstrap_p(null_boot, 0.0)
    assert p_null == pytest.approx(1.0)

    # Strong signal far from 0 -> hits continuity floor 1 / (B + 1)
    strong_boot = rng.normal(10.0, 0.5, size=999)
    p_strong = centered_bootstrap_p(strong_boot, 10.0)
    assert p_strong == pytest.approx(1.0 / 1000.0)

    # Monotonic decrease as |delta| increases with identical centered spread
    noise = rng.normal(0.0, 1.0, size=5000)
    p_small = centered_bootstrap_p(0.5 + noise, 0.5)
    p_med = centered_bootstrap_p(1.5 + noise, 1.5)
    p_big = centered_bootstrap_p(3.0 + noise, 3.0)
    assert p_small > p_med > p_big >= 1.0 / 5001.0

    # Sign symmetry
    assert centered_bootstrap_p(1.5 + noise, 1.5) == pytest.approx(
        centered_bootstrap_p(-1.5 - noise, -1.5)
    )


def test_holm_bonferroni_hand_calculated_and_order_preserving():
    raw = [0.04, 0.01, 0.03, 0.20]
    # Sorted: 0.01 (*4=0.04), 0.03 (*3=0.09), 0.04 (*2=0.08 -> max=0.09), 0.20 (*1=0.20)
    adj = holm_bonferroni(raw)
    assert np.allclose(adj, [0.09, 0.04, 0.09, 0.20])
    assert holm_bonferroni([]).size == 0

    with pytest.raises(ValueError):
        holm_bonferroni([-0.01, 0.5])
    with pytest.raises(ValueError):
        holm_bonferroni([0.1, 1.2])


def test_format_significant_strictly_uses_holm_threshold():
    assert is_holm_significant(0.049)
    assert not is_holm_significant(0.05)
    assert format_significant("-3.21", 0.012, style="markdown") == "**-3.21**"
    assert format_significant("-3.21", 0.060, style="markdown") == "-3.21"
    assert format_significant("-3.21", 0.012, style="latex") == r"\mathbf{-3.21}"
    assert format_significant("-3.21", 0.050, style="latex") == "-3.21"


def test_paired_bootstrap_weights_preserves_strata_and_patient_clusters():
    # Case-stratified (C16-style)
    c16 = pd.DataFrame({"slide_id": [f"s{i}" for i in range(20)], "label": [0] * 12 + [1] * 8})
    w16 = paired_bootstrap_weights(c16, n_boot=200, seed=7, stratify_col="label")
    assert w16.shape == (201, 20)
    assert np.all(w16[0] == 1.0)
    assert np.all(w16[1:, :12].sum(axis=1) == 12)
    assert np.all(w16[1:, 12:].sum(axis=1) == 8)

    # Patient-cluster within center (C17-style): 2 centers x 4 patients x 5 nodes = 40 slides
    rows = []
    for c in range(2):
        for p in range(4):
            for node in range(5):
                rows.append({
                    "slide_id": f"c{c}_p{p}_n{node}",
                    "center": c,
                    "patient": f"c{c}_p{p}",
                    "label": int((p + node) % 2 == 0),
                })
    c17 = pd.DataFrame(rows)
    w17 = paired_bootstrap_weights(
        c17, n_boot=100, seed=11, cluster_col="patient", center_col="center"
    )
    # Within every patient, all 5 nodes MUST receive identical bootstrap weights
    for _, grp in c17.groupby("patient"):
        idx = grp.index.to_numpy()
        assert np.all(w17[:, idx] == w17[:, idx[:1]])
    # Each center total slide weight stays 20 (= 4 patients x 5 nodes)
    for c in range(2):
        idx = c17.index[c17.center == c].to_numpy()
        assert np.all(w17[:, idx].sum(axis=1) == 20)


def test_paired_metric_bootstrap_exact_sklearn_agreement_and_loco():
    rng = np.random.default_rng(123)
    rows = []
    for c in range(2):
        for p in range(10):
            for node in range(2):
                lbl = int(p >= 5)
                rows.append({
                    "slide_id": f"c{c}_p{p}_n{node}",
                    "center": c,
                    "patient": f"c{c}_p{p}",
                    "label": lbl,
                    "stage": "micro" if (lbl == 1 and p >= 8) else ("macro" if lbl == 1 else "negative"),
                })
    slides = pd.DataFrame(rows)
    y = slides.label.to_numpy()
    # Strong arm A vs weak arm B, 2 cells each
    scores_a = np.clip(y[None, :] * 0.8 + rng.normal(0.1, 0.05, size=(2, len(y))), 0.01, 0.99)
    scores_b = np.clip(y[None, :] * 0.25 + rng.normal(0.35, 0.15, size=(2, len(y))), 0.01, 0.99)

    comp_a, hit_a = cell_matrices(scores_a, y)
    w0 = np.ones((1, len(y)))
    m_a = weighted_metrics_from_matrices(comp_a, hit_a, y, w0)
    expected_auc = 100.0 * np.mean([roc_auc_score(y, scores_a[k]) for k in range(2)])
    expected_bacc = 100.0 * np.mean([balanced_accuracy_score(y, scores_a[k] >= 0.5) for k in range(2)])
    assert m_a["auroc"][0] == pytest.approx(expected_auc, abs=1e-9)
    assert m_a["bacc"][0] == pytest.approx(expected_bacc, abs=1e-9)

    res = paired_metric_bootstrap(
        {"strong": scores_a, "weak": scores_b},
        slides,
        [{"id": "strong-weak", "a": "strong", "b": "weak"}],
        n_boot=500,
        seed=3407,
        cluster_col="patient",
        center_col="center",
        loco_mean=True,
    )
    row = res["contrasts"]["auroc"][0]
    assert row["delta"] > 0.0
    assert row["ci_95"][0] > 0.0
    assert row["significant_holm_0.05"]
    assert res["cells"]["strong"]["ece"] == pytest.approx(
        np.mean([
            expected_calibration_error(scores_a[:, slides.center == c], y[slides.center == c])
            for c in range(2)
        ])
    )
    assert res["cells"]["strong"]["brier"] == pytest.approx(
        np.mean([
            brier_score(scores_a[:, slides.center == c], y[slides.center == c])
            for c in range(2)
        ])
    )
