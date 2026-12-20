"""Paired statistical, calibration, threshold-transfer, and risk metrics for BagShift auditing."""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Callable

import numpy as np


# ------------------------------------------------------------------ binary metrics
def binary_auroc(labels: np.ndarray, probs: np.ndarray) -> float:
    """Exact AUROC via Mann-Whitney rank statistic; returns NaN if only one class is present."""
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    pos = p[y == 1]
    neg = p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    comp = (pos[:, None] > neg[None, :]).astype(np.float64) + 0.5 * (
        pos[:, None] == neg[None, :]
    ).astype(np.float64)
    return float(comp.mean())


def binary_sens_spec(
    labels: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.5,
) -> tuple[float, float]:
    """Return ``(sensitivity, specificity)`` at ``threshold``."""
    y = np.asarray(labels, dtype=np.int64)
    pred = np.asarray(probs, dtype=np.float64) >= float(threshold)
    pos = y == 1
    neg = y == 0
    sens = float(pred[pos].mean()) if np.any(pos) else float("nan")
    spec = float((~pred[neg]).mean()) if np.any(neg) else float("nan")
    return sens, spec


def binary_bacc(labels: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> float:
    """Binary balanced accuracy at ``threshold``."""
    sens, spec = binary_sens_spec(labels, probs, threshold=threshold)
    if math.isnan(sens) or math.isnan(spec):
        return float("nan")
    return 0.5 * (sens + spec)


def binary_brier(labels: np.ndarray, probs: np.ndarray) -> float:
    """Binary Brier score (lower is better)."""
    y = np.asarray(labels, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def binary_ece(labels: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Equal-width Expected Calibration Error on ``[0, 1]`` (lower is better)."""
    y = np.asarray(labels, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    if len(y) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    n = float(len(y))
    for idx in range(int(n_bins)):
        lo, hi = edges[idx], edges[idx + 1]
        mask = (p >= lo) & (p <= hi if idx == n_bins - 1 else p < hi)
        if not np.any(mask):
            continue
        ece += (mask.sum() / n) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def fit_youden_threshold(probs: np.ndarray, labels: np.ndarray) -> float:
    """Midpoint threshold maximizing Youden's J (TPR - FPR); ties broken closest to 0.5."""
    scores = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    pos = scores[y == 1]
    neg = scores[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    uniq = np.unique(scores)
    if len(uniq) == 1:
        return float(uniq[0])
    mids = np.concatenate([[0.0], 0.5 * (uniq[:-1] + uniq[1:]), [1.0]])
    tpr = (pos[:, None] >= mids[None, :]).mean(axis=0)
    fpr = (neg[:, None] >= mids[None, :]).mean(axis=0)
    j = tpr - fpr
    cands = mids[np.isclose(j, j.max(), atol=1e-12)]
    return float(cands[np.argmin(np.abs(cands - 0.5))])


def fit_spec_threshold(
    probs: np.ndarray,
    labels: np.ndarray,
    target_spec: float = 0.95,
) -> float:
    """Lowest midpoint threshold achieving specificity >= ``target_spec`` on validation negatives."""
    scores = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    neg = np.sort(scores[y == 0])
    if len(neg) == 0:
        return 0.5
    n_neg = len(neg)
    max_fp = int(np.floor((1.0 - float(target_spec) + 1e-12) * n_neg))
    if max_fp <= 0:
        return float(min(1.0, neg[-1] + 1e-4))
    if max_fp >= n_neg:
        return 0.0
    lo = neg[n_neg - max_fp - 1]
    hi = neg[n_neg - max_fp]
    return float(0.5 * (lo + hi) if hi > lo else min(1.0, lo + 1e-4))


def compute_binary_metrics(
    labels: np.ndarray,
    probs: np.ndarray,
    *,
    threshold: float = 0.5,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute core binary discrimination, operating-point, and calibration metrics."""
    sens, spec = binary_sens_spec(labels, probs, threshold=threshold)
    bacc = 0.5 * (sens + spec) if not (math.isnan(sens) or math.isnan(spec)) else float("nan")
    return {
        "auroc": binary_auroc(labels, probs),
        "bacc": bacc,
        "sens": sens,
        "spec": spec,
        "brier": binary_brier(labels, probs),
        "ece": binary_ece(labels, probs, n_bins=n_bins),
    }


# ------------------------------------------------------------------ grading / ordinal metrics
def quadratic_weighted_kappa(
    labels: np.ndarray,
    preds: np.ndarray,
    num_classes: int | None = None,
) -> float:
    """Exact Cohen's quadratic weighted kappa (QWK)."""
    y_true = np.asarray(labels, dtype=np.int64)
    y_pred = np.asarray(preds, dtype=np.int64)
    if len(y_true) == 0:
        return float("nan")
    k = int(num_classes) if num_classes is not None else int(max(y_true.max(), y_pred.max()) + 1)
    if k < 2:
        return float("nan")
    conf = np.zeros((k, k), dtype=np.float64)
    np.add.at(conf, (y_true, y_pred), 1.0)
    n = conf.sum()
    if n <= 0:
        return float("nan")
    grid = np.arange(k, dtype=np.float64)
    weights = ((grid[:, None] - grid[None, :]) ** 2) / float((k - 1) ** 2)
    expected = np.outer(conf.sum(axis=1), conf.sum(axis=0)) / n
    denom = float((weights * expected).sum())
    if denom <= 0.0:
        return 1.0 if np.array_equal(y_true, y_pred) else 0.0
    return float(1.0 - (weights * conf).sum() / denom)


def multiclass_bacc(labels: np.ndarray, preds: np.ndarray) -> float:
    """Macro balanced accuracy across classes present in ``labels``."""
    y_true = np.asarray(labels, dtype=np.int64)
    y_pred = np.asarray(preds, dtype=np.int64)
    classes = np.unique(y_true)
    if len(classes) == 0:
        return float("nan")
    recalls = [float(np.mean(y_pred[y_true == cls] == cls)) for cls in classes]
    return float(np.mean(recalls))


def compute_grading_metrics(
    labels: np.ndarray,
    preds: np.ndarray,
    *,
    num_classes: int | None = None,
) -> dict[str, float]:
    """Compute ordinal grading metrics (QWK and macro balanced accuracy)."""
    return {
        "qwk": quadratic_weighted_kappa(labels, preds, num_classes=num_classes),
        "bacc": multiclass_bacc(labels, preds),
    }


# ------------------------------------------------------------------ paired bootstrap & Holm
def holm_bonferroni(p_values: list[float] | np.ndarray) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values preserving input order."""
    p = np.asarray(p_values, dtype=np.float64)
    if len(p) == 0:
        return []
    out = np.full_like(p, np.nan)
    valid_mask = ~np.isnan(p)
    valid_p = p[valid_mask]
    if len(valid_p) == 0:
        return [float(v) for v in out]
    order = np.argsort(valid_p, kind="stable")
    m = len(valid_p)
    adjusted = np.minimum(1.0, (m - np.arange(m, dtype=np.float64)) * valid_p[order])
    adjusted = np.maximum.accumulate(adjusted)
    restored = np.empty_like(valid_p)
    restored[order] = adjusted
    out[valid_mask] = restored
    return [float(v) for v in out]


def _group_indices(keys: np.ndarray | list) -> list[np.ndarray]:
    buckets: dict[object, list[int]] = defaultdict(list)
    for idx, key in enumerate(keys):
        buckets[key].append(idx)
    return [np.asarray(indices, dtype=np.int64) for indices in buckets.values()]


def _mean_cell_metric(
    labels: np.ndarray,
    scores_2d: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
) -> float:
    vals = [metric_fn(labels, scores_2d[c]) for c in range(scores_2d.shape[0])]
    arr = np.asarray(vals, dtype=np.float64)
    if np.all(np.isnan(arr)):
        return float("nan")
    return float(np.nanmean(arr))


def paired_bootstrap_contrast(
    labels: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    strata: np.ndarray | list | None = None,
    group_ids: np.ndarray | list | None = None,
    n_bootstrap: int = 2000,
    seed: int = 3407,
) -> dict[str, float | list[float] | int | str | None]:
    """Paired stratified or cluster bootstrap with centered-null two-sided p-value.

    Parameters
    ----------
    labels:
        Ground-truth labels of shape ``[N]``.
    scores_a, scores_b:
        Predictions of shape ``[N]`` or ``[C, N]`` (``C`` single-draw ``(seed, draw)`` cells).
        Returns paired contrast ``delta = M(a) - M(b)``.
    metric_fn:
        Callable ``(y, scores_1d) -> float``.
    strata:
        Optional stratification keys of length ``N`` (defaults to ``labels`` when ``group_ids`` is None).
    group_ids:
        Optional cluster/patient IDs of length ``N`` for cluster bootstrap (resamples whole groups).
    n_bootstrap:
        Number of bootstrap replicates.
    seed:
        Deterministic RNG seed.
    """
    y = np.asarray(labels)
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.ndim == 1:
        a = a[None, :]
    if b.ndim == 1:
        b = b[None, :]
    n = len(y)
    if a.shape[1] != n or b.shape[1] != n:
        raise ValueError("scores_a, scores_b, and labels must share the same slide count N")

    obs_a = _mean_cell_metric(y, a, metric_fn)
    obs_b = _mean_cell_metric(y, b, metric_fn)
    obs_delta = obs_a - obs_b if not (math.isnan(obs_a) or math.isnan(obs_b)) else float("nan")

    rng = np.random.default_rng(int(seed))
    boot_a = np.full(int(n_bootstrap), np.nan, dtype=np.float64)
    boot_b = np.full(int(n_bootstrap), np.nan, dtype=np.float64)

    if group_ids is not None:
        clusters = _group_indices(group_ids)
        n_clusters = len(clusters)
        resampling_unit = "cluster"
        n_units = n_clusters
        for i in range(int(n_bootstrap)):
            chosen = rng.integers(0, n_clusters, size=n_clusters)
            idx = np.concatenate([clusters[c] for c in chosen])
            boot_a[i] = _mean_cell_metric(y[idx], a[:, idx], metric_fn)
            boot_b[i] = _mean_cell_metric(y[idx], b[:, idx], metric_fn)
    else:
        keys = labels if strata is None else strata
        groups = _group_indices(keys)
        resampling_unit = "stratified_slide"
        n_units = len(groups)
        for i in range(int(n_bootstrap)):
            idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
            boot_a[i] = _mean_cell_metric(y[idx], a[:, idx], metric_fn)
            boot_b[i] = _mean_cell_metric(y[idx], b[:, idx], metric_fn)

    boot_delta = boot_a - boot_b
    valid = ~np.isnan(boot_delta)
    valid_delta = boot_delta[valid]
    valid_a = boot_a[~np.isnan(boot_a)]

    if len(valid_delta) == 0 or math.isnan(obs_delta):
        ci_delta = [float("nan"), float("nan")]
        p_value = float("nan")
    else:
        ci_delta = [float(v) for v in np.quantile(valid_delta, [0.025, 0.975])]
        if abs(obs_delta) <= 1e-15:
            p_value = 1.0
        else:
            centered = np.abs(valid_delta - obs_delta)
            tail = int(np.sum(centered >= abs(obs_delta) - 1e-12))
            p_value = float((1 + tail) / (1 + len(valid_delta)))

    ci_a = (
        [float(v) for v in np.quantile(valid_a, [0.025, 0.975])]
        if len(valid_a) > 0
        else [float("nan"), float("nan")]
    )
    return {
        "mean_a": float(obs_a),
        "mean_b": float(obs_b),
        "delta": float(obs_delta),
        "ci_95_a": ci_a,
        "ci_95_delta": ci_delta,
        "p_value": p_value,
        "n_bootstrap": int(n_bootstrap),
        "n_valid": int(len(valid_delta)),
        "resampling_unit": resampling_unit,
        "n_units": int(n_units),
    }


# ------------------------------------------------------------------ hypergeometric risk
def hypergeometric_miss_probability(n_total: int, n_lesion: int, budget: int) -> float:
    """Exact probability of selecting 0 of ``n_lesion`` positive patches in a uniform ``budget`` draw."""
    n = int(n_total)
    k = int(n_lesion)
    b = int(budget)
    if n < 1 or k < 0 or b < 0:
        raise ValueError("n_total must be >= 1 and n_lesion, budget >= 0")
    if k == 0:
        return 1.0
    if b >= n or b > n - k:
        return 0.0
    return float(math.comb(n - k, b) / math.comb(n, b))


def multidraw_miss_probability(n_total: int, n_lesion: int, budget: int, draws: int) -> float:
    """Probability of missing a lesion across all ``draws`` independent uniform draws."""
    if int(draws) < 1:
        raise ValueError("draws must be >= 1")
    return float(hypergeometric_miss_probability(n_total, n_lesion, budget) ** int(draws))
