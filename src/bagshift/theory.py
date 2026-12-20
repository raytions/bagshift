"""Analytical probability and operating-point theory for bag-level subsampling in MIL.

Models random without-replacement patch subsampling of size ``b`` from a slide
with ``n_i`` patches containing ``|L_i|`` tumor patches:
  1. Exact hypergeometric lesion-hit probability:
       q_i(b) = 1 - C(n_i - |L_i|, b) / C(n_i, b)
  2. Corollary 1 (Rank recovery under K-draw mean):
       Var(p_bar_i^(K)) = Var(p_i) / K -> 0; as long as q_i(b) > 0 and
       p_hit > p_miss >= p_neg, AUROC rises rapidly toward the full-bag ceiling.
  3. Corollary 2 (Fixed-threshold sensitivity paradox):
       For every positive slide with q_i(b) < q*(tau) = (tau - p_miss) / (p_hit - p_miss),
       single-draw sensitivity is q_i(b) > 0, whereas K-draw mean sensitivity
         P(p_bar_i^(K) >= tau) = P(Binomial(K, q_i(b)) >= ceil(K * q*(tau)))
       collapses toward 0 as K grows (strictly worse than K = 1).
  4. Corollary 3 (Max and Noisy-OR false-positive inflation):
       FPR_max(K) = 1 - (1 - FPR_1)^K
       Noisy-OR mean-field negative score: 1 - (1 - p_neg_mean)^K, crossing tau
       whenever per-draw negative scores exceed 1 - (1 - tau)^(1/K).
"""
from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np
from scipy.special import gammaln
from scipy.stats import binom


def hypergeometric_hit_prob(
    n_total: np.ndarray | int,
    n_lesion: np.ndarray | int,
    budget: np.ndarray | int,
) -> np.ndarray:
    """Exact probability of hitting >= 1 lesion patch in a without-replacement draw of size ``budget``.

    Returns an ndarray of float64 in [0, 1] broadcast over (n_total, n_lesion, budget).
    """
    n = np.asarray(n_total, dtype=np.int64)
    lesion = np.asarray(n_lesion, dtype=np.int64)
    b = np.asarray(budget, dtype=np.int64)
    n, lesion, b = np.broadcast_arrays(n, lesion, b)
    if np.any(n < 0) or np.any(lesion < 0) or np.any(b < 0) or np.any(lesion > n):
        raise ValueError("Require 0 <= n_lesion <= n_total and budget >= 0")

    b_eff = np.minimum(b, n)
    out = np.zeros(n.shape, dtype=np.float64)

    # Zero lesion or zero budget -> 0.0
    pos = (lesion > 0) & (b_eff > 0)
    # Guaranteed hit when b_eff > n - lesion (i.e. not enough benign patches to fill the draw)
    certain = pos & (b_eff > (n - lesion))
    out[certain] = 1.0

    interior = pos & (~certain)
    if np.any(interior):
        ni = n[interior].astype(np.float64)
        li = lesion[interior].astype(np.float64)
        bi = b_eff[interior].astype(np.float64)
        # log [ C(n - l, b) / C(n, b) ]
        log_miss = (
            gammaln(ni - li + 1.0)
            - gammaln(ni - li - bi + 1.0)
            - gammaln(ni + 1.0)
            + gammaln(ni - bi + 1.0)
        )
        miss = np.exp(np.clip(log_miss, -745.0, 0.0))
        out[interior] = np.clip(1.0 - miss, 0.0, 1.0)
    return out


def expected_k_draw_mean(q: np.ndarray | float, p_hit: float, p_miss: float) -> np.ndarray:
    """Expected K-draw mean score E[p_bar_i^(K)] = q * p_hit + (1 - q) * p_miss."""
    q_arr = np.asarray(q, dtype=np.float64)
    return q_arr * float(p_hit) + (1.0 - q_arr) * float(p_miss)


def k_draw_mean_variance(
    q: np.ndarray | float,
    k: int,
    p_hit: float,
    p_miss: float,
    var_hit: float = 0.0,
    var_miss: float = 0.0,
) -> np.ndarray:
    """Exact variance of K-draw mean score under the two-state mixture model."""
    if k < 1:
        raise ValueError("k must be >= 1")
    q_arr = np.asarray(q, dtype=np.float64)
    var_single = (
        q_arr * (1.0 - q_arr) * (float(p_hit) - float(p_miss)) ** 2
        + q_arr * float(var_hit)
        + (1.0 - q_arr) * float(var_miss)
    )
    return var_single / float(k)


def critical_hit_threshold(tau: float, p_hit: float, p_miss: float) -> float:
    """Critical hit probability q*(tau) = (tau - p_miss) / (p_hit - p_miss)."""
    denom = float(p_hit) - float(p_miss)
    if denom <= 0:
        raise ValueError("Require p_hit > p_miss")
    return float((float(tau) - float(p_miss)) / denom)


def k_draw_mean_detection_prob(
    q: np.ndarray | float,
    k: int,
    p_hit: float,
    p_miss: float,
    tau: float = 0.5,
) -> np.ndarray:
    """Closed-form probability P(p_bar_i^(K) >= tau) under the two-state Bernoulli hit model.

    If H ~ Binomial(K, q) counts draws hitting >= 1 lesion patch, then
      p_bar^(K) = (H / K) * p_hit + (1 - H / K) * p_miss >= tau
    iff H >= ceil(K * q*(tau)).
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    q_arr = np.asarray(q, dtype=np.float64)
    q_star = critical_hit_threshold(tau, p_hit, p_miss)
    if q_star <= 0.0:
        return np.ones_like(q_arr, dtype=np.float64)
    if q_star > 1.0:
        return np.zeros_like(q_arr, dtype=np.float64)
    h_min = int(math.ceil(k * q_star - 1e-12))
    h_min = max(0, min(k + 1, h_min))
    if h_min == 0:
        return np.ones_like(q_arr, dtype=np.float64)
    if h_min > k:
        return np.zeros_like(q_arr, dtype=np.float64)
    return np.asarray(binom.sf(h_min - 1, k, np.clip(q_arr, 0.0, 1.0)), dtype=np.float64)


def k_draw_max_detection_prob(
    q: np.ndarray | float,
    k: int,
    sens_hit: float = 1.0,
    sens_miss: float = 0.0,
) -> np.ndarray:
    """Exact detection probability for K-draw Max aggregation: 1 - (1 - p_det_1)^K."""
    if k < 1:
        raise ValueError("k must be >= 1")
    q_arr = np.asarray(q, dtype=np.float64)
    p1 = np.clip(q_arr * float(sens_hit) + (1.0 - q_arr) * float(sens_miss), 0.0, 1.0)
    return 1.0 - np.power(1.0 - p1, k)


def max_fpr_inflation(fpr_1: np.ndarray | float, k: int) -> np.ndarray:
    """Exact K-draw Max false-positive rate inflation: 1 - (1 - FPR_1)^K."""
    if k < 1:
        raise ValueError("k must be >= 1")
    f = np.clip(np.asarray(fpr_1, dtype=np.float64), 0.0, 1.0)
    return 1.0 - np.power(1.0 - f, k)


def noisy_or_aggregate(probs: np.ndarray, axis: int = -1) -> np.ndarray:
    """Noisy-OR aggregation: 1 - prod_d (1 - p_d)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    return 1.0 - np.prod(1.0 - p, axis=axis)


def noisy_or_mean_field(p_neg_mean: np.ndarray | float, k: int) -> np.ndarray:
    """Mean-field K-draw Noisy-OR negative score: 1 - (1 - p_neg_mean)^K."""
    if k < 1:
        raise ValueError("k must be >= 1")
    p = np.clip(np.asarray(p_neg_mean, dtype=np.float64), 0.0, 1.0)
    return 1.0 - np.power(1.0 - p, k)


def noisy_or_per_draw_threshold(tau: float, k: int) -> float:
    """Per-draw constant score p* above which K-draw Noisy-OR crosses tau: 1 - (1 - tau)^(1/K)."""
    if k < 1:
        raise ValueError("k must be >= 1")
    return float(1.0 - (1.0 - float(tau)) ** (1.0 / float(k)))


def predict_k_draw_mean_auroc_closed_form(q_pos: np.ndarray, k: int) -> float:
    """Zero-parameter closed-form AUROC bound when p_hit > p_miss == p_neg (point mass):

      AUROC_0(b, K) = mean_i [ 1 - 0.5 * (1 - q_i(b))^K ]
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    q = np.clip(np.asarray(q_pos, dtype=np.float64), 0.0, 1.0)
    return float(np.mean(1.0 - 0.5 * np.power(1.0 - q, k)))


def predict_k_draw_mean_auroc(
    q_pos: np.ndarray,
    k: int,
    p_hit: float,
    p_miss: float,
    neg_k_scores: np.ndarray,
    auroc_hit_ceiling: float | None = None,
    auroc_miss_baseline: float | None = None,
) -> float:
    """Analytical K-draw mean AUROC via exact Binomial hit-count convolution against negative scores.

    For each positive slide i, the K-draw mean score takes values
      s(h) = (h / K) * p_hit + (1 - h / K) * p_miss
    with probability P(H = h) = Binom(h; K, q_i(b)) for h = 0..K.
    Comparing s(h) against the K-draw negative score distribution ``neg_k_scores``
    yields an exact closed-form analytical AUROC prediction with zero Monte Carlo.

    If ``auroc_hit_ceiling`` or ``auroc_miss_baseline`` are supplied (estimated from
    development hits/misses), the h = 0 state uses ``auroc_miss_baseline`` (capturing
    any residual contextual signal on 0-hit draws) and h >= 1 states are capped at
    ``auroc_hit_ceiling``.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    q = np.clip(np.asarray(q_pos, dtype=np.float64), 0.0, 1.0)
    neg = np.asarray(neg_k_scores, dtype=np.float64).ravel()
    if neg.size == 0:
        raise ValueError("neg_k_scores must be non-empty")

    h_vals = np.arange(k + 1, dtype=np.float64)
    s_vals = (h_vals / float(k)) * float(p_hit) + (1.0 - h_vals / float(k)) * float(p_miss)
    # Exact win probability P(s(h) > neg) + 0.5 * P(s(h) == neg) for each h = 0..K
    win_h = np.array(
        [float(np.mean((s > neg) + 0.5 * (s == neg))) for s in s_vals],
        dtype=np.float64,
    )
    if auroc_miss_baseline is not None:
        win_h[0] = float(auroc_miss_baseline)
    if auroc_hit_ceiling is not None:
        win_h[1:] = np.minimum(win_h[1:], float(auroc_hit_ceiling))

    pmf = binom.pmf(h_vals[None, :], k, q[:, None])  # [N_pos, K+1]
    slide_auroc = pmf @ win_h
    return float(np.mean(slide_auroc))


def predict_k_draw_mean_auroc_anchored(
    q_pos: np.ndarray,
    p_hit_per_slide: np.ndarray,
    k: int,
    p_miss: float,
    neg_k_scores: np.ndarray,
) -> float:
    """Full-bag-anchored analytical K-draw mean AUROC (zero extra parameters).

    Uses each positive slide's own full-bag probability ``p_hit_per_slide[i]``
    as its hit-state score, cleanly separating subsampling loss from full-bag
    ceiling errors (e.g., ITC slides missed even on the full bag).
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    q = np.clip(np.asarray(q_pos, dtype=np.float64), 0.0, 1.0)
    p_hit = np.asarray(p_hit_per_slide, dtype=np.float64)
    neg = np.sort(np.asarray(neg_k_scores, dtype=np.float64).ravel())
    if q.shape != p_hit.shape or neg.size == 0:
        raise ValueError("q_pos and p_hit_per_slide must match and neg_k_scores must be non-empty")

    h_vals = np.arange(k + 1, dtype=np.float64)
    # s_mat[i, h] = (h / K) * p_hit[i] + (1 - h / K) * p_miss
    s_mat = (h_vals[None, :] / float(k)) * p_hit[:, None] + (1.0 - h_vals[None, :] / float(k)) * float(p_miss)
    # Exact win probabilities via binary search on sorted neg_k_scores
    left = np.searchsorted(neg, s_mat, side="left")
    right = np.searchsorted(neg, s_mat, side="right")
    win_mat = (left + 0.5 * (right - left)) / float(neg.size)
    pmf = binom.pmf(h_vals[None, :], k, q[:, None])
    return float(np.mean(np.sum(pmf * win_mat, axis=1)))


def k_draw_mean_detection_prob_per_slide(
    q_pos: np.ndarray,
    p_hit_per_slide: np.ndarray,
    k: int,
    p_miss: float,
    tau: float = 0.5,
) -> np.ndarray:
    """Slide-anchored closed-form K-draw mean detection probability P(p_bar_i^(K) >= tau)."""
    if k < 1:
        raise ValueError("k must be >= 1")
    q = np.clip(np.asarray(q_pos, dtype=np.float64), 0.0, 1.0)
    p_hit = np.asarray(p_hit_per_slide, dtype=np.float64)
    out = np.zeros_like(q, dtype=np.float64)
    for i in range(len(q)):
        if p_hit[i] <= float(p_miss):
            out[i] = 1.0 if p_hit[i] >= tau else 0.0
        else:
            out[i] = float(k_draw_mean_detection_prob(q[i], k, float(p_hit[i]), float(p_miss), tau=tau))
    return out


def goodness_of_fit(y_true: Sequence[float] | np.ndarray, y_pred: Sequence[float] | np.ndarray) -> dict[str, float]:
    """Compute R^2, MAE, RMSE, Pearson r, and max absolute error."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must have identical non-empty shapes")
    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    max_abs = float(np.max(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    if np.std(yt) > 0 and np.std(yp) > 0:
        r = float(np.corrcoef(yt, yp)[0, 1])
    else:
        r = float("nan")
    return {"r2": r2, "mae": mae, "rmse": rmse, "pearson_r": r, "max_abs_err": max_abs}
