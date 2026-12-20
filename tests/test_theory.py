from __future__ import annotations

import math

import numpy as np
import pytest

from bagshift.theory import (
    critical_hit_threshold,
    expected_k_draw_mean,
    goodness_of_fit,
    hypergeometric_hit_prob,
    k_draw_max_detection_prob,
    k_draw_mean_detection_prob,
    k_draw_mean_detection_prob_per_slide,
    k_draw_mean_variance,
    max_fpr_inflation,
    noisy_or_aggregate,
    noisy_or_mean_field,
    noisy_or_per_draw_threshold,
    predict_k_draw_mean_auroc,
    predict_k_draw_mean_auroc_anchored,
    predict_k_draw_mean_auroc_closed_form,
)


def test_hypergeometric_hit_prob_exact_combinatorial_identities():
    # Exact small-integer check: n=10, L=2, b=3 -> 1 - C(8,3)/C(10,3) = 1 - 56/120 = 64/120
    q = hypergeometric_hit_prob(10, 2, 3)
    assert float(q) == pytest.approx(1.0 - math.comb(8, 3) / math.comb(10, 3), abs=1e-12)

    # Edge cases
    assert float(hypergeometric_hit_prob(100, 0, 50)) == 0.0
    assert float(hypergeometric_hit_prob(100, 10, 0)) == 0.0
    assert float(hypergeometric_hit_prob(100, 10, 91)) == 1.0  # b > n - L
    assert float(hypergeometric_hit_prob(100, 10, 200)) == 1.0  # b > n

    # Large realistic WSI scale (no overflow)
    q_large = hypergeometric_hit_prob(np.array([20000, 20000]), np.array([10, 500]), 512)
    assert 0.0 < q_large[0] < q_large[1] <= 1.0
    # Approximate Poisson check for small L/n: 1 - exp(-512*10/20000) ~ 0.2259
    assert q_large[0] == pytest.approx(1.0 - math.exp(-512 * 10 / 20000), abs=0.01)


def test_corollary1_and_corollary2_sensitivity_paradox():
    p_hit, p_miss, tau = 0.95, 0.05, 0.50
    q_star = critical_hit_threshold(tau, p_hit, p_miss)
    assert q_star == pytest.approx(0.5)

    # Small lesion with q < q*(tau): Corollary 2 says K-draw mean sensitivity collapses below K=1!
    q_small = np.array([0.15])
    s1 = float(k_draw_mean_detection_prob(q_small, 1, p_hit, p_miss, tau)[0])
    s10 = float(k_draw_mean_detection_prob(q_small, 10, p_hit, p_miss, tau)[0])
    s20 = float(k_draw_mean_detection_prob(q_small, 20, p_hit, p_miss, tau)[0])
    assert s1 == pytest.approx(0.15)
    assert s20 < s10 < s1  # strictly worse as K increases!
    assert s20 < 0.005

    # Large lesion with q > q*(tau): K-draw mean sensitivity increases toward 1
    q_big = np.array([0.85])
    assert float(k_draw_mean_detection_prob(q_big, 20, p_hit, p_miss, tau)[0]) > float(
        k_draw_mean_detection_prob(q_big, 1, p_hit, p_miss, tau)[0]
    )

    # Corollary 1: variance shrinks as 1/K and closed-form AUROC rises monotonically with K
    v1 = float(k_draw_mean_variance(q_small, 1, p_hit, p_miss)[0])
    v10 = float(k_draw_mean_variance(q_small, 10, p_hit, p_miss)[0])
    assert v10 == pytest.approx(v1 / 10.0)
    assert float(expected_k_draw_mean(q_small, p_hit, p_miss)[0]) == pytest.approx(0.185)

    auc1 = predict_k_draw_mean_auroc_closed_form(q_small, 1)
    auc10 = predict_k_draw_mean_auroc_closed_form(q_small, 10)
    auc20 = predict_k_draw_mean_auroc_closed_form(q_small, 20)
    assert auc1 < auc10 < auc20 <= 1.0


def test_corollary3_max_and_noisy_or_fpr_inflation():
    # Single-draw FPR = 0.05 -> K=10 Max FPR = 1 - 0.95^10 ~ 0.4013
    fpr10 = float(max_fpr_inflation(0.05, 10))
    assert fpr10 == pytest.approx(1.0 - 0.95 ** 10, abs=1e-12)
    assert fpr10 > 0.40

    # Noisy-OR threshold: for K=10 and tau=0.5, any per-draw score > 0.06697 crosses 0.5!
    p_crit = noisy_or_per_draw_threshold(0.5, 10)
    assert p_crit == pytest.approx(1.0 - 0.5 ** 0.1)
    assert float(noisy_or_mean_field(p_crit, 10)) == pytest.approx(0.5)
    assert float(noisy_or_aggregate(np.full((3, 10), 0.10), axis=-1)[0]) == pytest.approx(1.0 - 0.9 ** 10)


def test_analytical_auroc_matches_monte_carlo():
    rng = np.random.default_rng(7)
    q_pos = np.array([0.05, 0.15, 0.35, 0.70, 0.95])
    p_hit, p_miss, k = 0.92, 0.06, 10
    neg_k = rng.beta(1.5, 25.0, size=400)  # realistic low negative scores
    pred_auc = predict_k_draw_mean_auroc(q_pos, k, p_hit, p_miss, neg_k)

    # Monte Carlo check (50,000 draws per slide)
    mc_hits = rng.binomial(k, q_pos[:, None], size=(len(q_pos), 20000))
    mc_pos = (mc_hits / k) * p_hit + (1.0 - mc_hits / k) * p_miss
    mc_auc = float(np.mean((mc_pos[:, :, None] > neg_k[None, None, :]) + 0.5 * (mc_pos[:, :, None] == neg_k[None, None, :])))
    assert pred_auc == pytest.approx(mc_auc, abs=0.005)

    # Max detection prob
    assert float(k_draw_max_detection_prob(0.2, 10, sens_hit=1.0, sens_miss=0.0)) == pytest.approx(1.0 - 0.8 ** 10)

    gof = goodness_of_fit([1.0, 2.0, 3.0], [1.1, 1.9, 3.0])
    assert gof["r2"] > 0.98
    assert gof["mae"] == pytest.approx(0.2 / 3.0)


def test_anchored_auroc_and_detection_prob_match_homogeneous_when_constant():
    rng = np.random.default_rng(19)
    q_pos = np.array([0.1, 0.4, 0.8])
    neg_k = rng.beta(1.2, 20.0, size=300)
    p_hit_const = np.full_like(q_pos, 0.90)
    auc_homog = predict_k_draw_mean_auroc(q_pos, 10, 0.90, 0.05, neg_k)
    auc_anch = predict_k_draw_mean_auroc_anchored(q_pos, p_hit_const, 10, 0.05, neg_k)
    assert auc_anch == pytest.approx(auc_homog, abs=1e-12)

    det_homog = k_draw_mean_detection_prob(q_pos, 10, 0.90, 0.05, tau=0.5)
    det_anch = k_draw_mean_detection_prob_per_slide(q_pos, p_hit_const, 10, 0.05, tau=0.5)
    assert np.allclose(det_anch, det_homog)

    # Slide with full-bag score below tau (e.g. missed ITC) always has 0 detection prob
    det_missed = k_draw_mean_detection_prob_per_slide(np.array([0.9]), np.array([0.2]), 10, 0.05, tau=0.5)
    assert det_missed[0] == 0.0

