from __future__ import annotations

import numpy as np
import pytest

from bagshift.calibration import (
    bag_size_tertile_metrics,
    binary_nll,
    brier_score,
    expected_calibration_error,
    fit_calibrator,
    fit_spec_threshold,
    fit_youden_threshold,
    logit_to_prob,
    prob_to_logit,
)


def _synthetic_bag_shift_data(seed: int = 7, n: int = 400):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n)
    sizes = np.exp(rng.uniform(np.log(300.0), np.log(15000.0), size=n))
    # True calibrated logit plus systematic positive drift with log(bag_size / 512)
    true_z = rng.normal(loc=np.where(y == 1, 2.2, -2.2), scale=1.0)
    drifted_z = 1.4 * true_z + 0.6 + 0.75 * np.log(sizes / 512.0)
    return drifted_z, y, sizes


def test_prob_logit_roundtrip():
    p = np.array([1e-5, 0.2, 0.5, 0.8, 1.0 - 1e-5])
    z = prob_to_logit(p)
    np.testing.assert_allclose(logit_to_prob(z), p, atol=1e-6)


def test_bscal_recovers_bag_size_dependent_shift_better_than_ts_and_platt():
    z_val, y_val, n_val = _synthetic_bag_shift_data(seed=1, n=300)
    z_test, y_test, n_test = _synthetic_bag_shift_data(seed=2, n=600)

    c_raw = fit_calibrator(z_val, y_val, n_val, method="raw")
    c_ts = fit_calibrator(z_val, y_val, n_val, method="ts", l2=0.0)
    c_platt = fit_calibrator(z_val, y_val, n_val, method="platt", l2=1e-3)
    c_bscal = fit_calibrator(z_val, y_val, n_val, method="bscal_full", l2=1e-3)
    c_shift = fit_calibrator(z_val, y_val, n_val, method="bscal_shift", l2=1e-3)

    nll_raw = binary_nll(c_raw.transform_logits(z_test, n_test), y_test)
    nll_ts = binary_nll(c_ts.transform_logits(z_test, n_test), y_test)
    nll_platt = binary_nll(c_platt.transform_logits(z_test, n_test), y_test)
    nll_bscal = binary_nll(c_bscal.transform_logits(z_test, n_test), y_test)
    nll_shift = binary_nll(c_shift.transform_logits(z_test, n_test), y_test)

    assert c_bscal.c < -0.3  # compensates positive drift with log(N)
    assert c_shift.c < -0.3
    assert nll_bscal < nll_platt < nll_ts < nll_raw
    assert brier_score(c_bscal.predict_proba(z_test, n_test), y_test) < brier_score(
        c_platt.predict_proba(z_test, n_test), y_test
    )
    assert nll_shift < nll_ts


def test_ts_preserves_zero_boundary_and_platt_l2_prevents_divergence():
    # Linearly separable small validation set (mimicking C16 n=54)
    z = np.array([-4.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 4.0])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    sizes = np.array([400, 800, 1500, 5000, 500, 1200, 4000, 9000], dtype=float)

    c_ts = fit_calibrator(z, y, sizes, method="ts", l2=0.0)
    assert np.all(np.sign(c_ts.transform_logits(z, sizes)) == np.sign(z))
    assert 0.1 <= 1.0 / c_ts.a <= 10.0

    for method in ("platt", "bscal_full", "bscal_shift", "bscal_ts_shift"):
        cal = fit_calibrator(z, y, sizes, method=method, l2=1e-2)
        probs = cal.predict_proba(z, sizes)
        assert np.all(np.isfinite(probs))
        assert np.all((probs > 0.0) & (probs < 1.0))
        assert cal.a > 0.0


def test_cv_l2_selection_is_deterministic_and_finite():
    z, y, sizes = _synthetic_bag_shift_data(seed=42, n=80)
    c1 = fit_calibrator(z, y, sizes, method="bscal_full", l2="cv")
    c2 = fit_calibrator(z, y, sizes, method="bscal_full", l2="cv")
    assert c1 == c2
    assert c1.l2 in (1e-3, 1e-2, 1e-1, 1.0)


def test_bscal_ts_shift_with_explicit_n_ref():
    z, y, sizes = _synthetic_bag_shift_data(seed=11, n=150)
    cal = fit_calibrator(z, y, sizes, method="bscal_ts_shift", l2=1e-2, n_ref=512.0)
    assert cal.b == 0.0
    assert cal.n_ref == 512.0
    assert cal.c < 0.0


def test_thresholds_ece_and_tertiles():
    z, y, sizes = _synthetic_bag_shift_data(seed=99, n=120)
    p = logit_to_prob(z)
    tau_y = fit_youden_threshold(p, y)
    tau_s = fit_spec_threshold(p, y, target_spec=0.95)
    assert 0.0 <= tau_y <= 1.0
    assert 0.0 <= tau_s <= 1.0
    neg_spec = float((p[y == 0] < tau_s).mean())
    assert neg_spec >= 0.95 - 1e-9
    ece = expected_calibration_error(p, y, n_bins=10)
    assert 0.0 <= ece <= 1.0

    tertiles = bag_size_tertile_metrics(p, y, sizes)
    assert set(tertiles.keys()) == {"short", "medium", "long"}
    assert sum(tertiles[k]["n"] for k in tertiles) == len(y)


def test_missing_bag_sizes_raises_for_bscal():
    z = np.array([-1.0, 1.0])
    y = np.array([0, 1])
    with pytest.raises(ValueError):
        fit_calibrator(z, y, bag_sizes=None, method="bscal_full")
