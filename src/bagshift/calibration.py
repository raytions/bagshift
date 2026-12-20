"""Post-hoc bag-size-aware probability calibration for MIL slide classifiers.

All calibrators are fitted strictly on development validation splits (zero test
leakage) and applied at inference time without retraining the MIL model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
from scipy.optimize import minimize, minimize_scalar

CalibrationMethod = Literal[
    "raw",
    "ts",
    "platt",
    "bscal_full",
    "bscal_shift",
    "bscal_ts_shift",
]

EPS = 1e-7
_LOG_T_BOUNDS = (float(np.log(0.1)), float(np.log(10.0)))
_ALPHA_BOUNDS = (float(np.log(0.1)), float(np.log(10.0)))
_SHIFT_BOUNDS = (-10.0, 10.0)


def prob_to_logit(probs: np.ndarray | Sequence[float], eps: float = EPS) -> np.ndarray:
    """Convert binary probabilities to logits with safe boundary clipping."""
    arr = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return np.log(arr / (1.0 - arr))


def logit_to_prob(logits: np.ndarray | Sequence[float]) -> np.ndarray:
    """Numerically stable sigmoid."""
    z = np.clip(np.asarray(logits, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def binary_nll(logits: np.ndarray | Sequence[float], labels: np.ndarray | Sequence[int]) -> float:
    """Mean binary cross-entropy loss from logits."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    return float(np.mean(np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))))


def brier_score(probs: np.ndarray | Sequence[float], labels: np.ndarray | Sequence[int]) -> float:
    """Mean squared probability error."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(
    probs: np.ndarray | Sequence[float],
    labels: np.ndarray | Sequence[int],
    n_bins: int = 10,
) -> float:
    """Equal-width bin Expected Calibration Error (matching BagShift protocol)."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    n = len(p)
    if n == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        mask = (p >= edges[b]) & (p < edges[b + 1]) if b < n_bins - 1 else (p >= edges[b]) & (p <= edges[b + 1])
        if mask.any():
            ece += (float(mask.sum()) / n) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def fit_youden_threshold(scores: np.ndarray | Sequence[float], labels: np.ndarray | Sequence[int]) -> float:
    """Midpoint threshold maximizing Youden's J on validation data (ties -> closest to 0.5)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    uniq = np.unique(s)
    if len(uniq) == 1:
        return float(uniq[0])
    mids = np.concatenate([[0.0], 0.5 * (uniq[:-1] + uniq[1:]), [1.0]])
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    tpr = (pos[:, None] >= mids[None, :]).mean(axis=0)
    fpr = (neg[:, None] >= mids[None, :]).mean(axis=0)
    j = tpr - fpr
    cands = mids[np.isclose(j, j.max(), atol=1e-12)]
    return float(cands[np.argmin(np.abs(cands - 0.5))])


def fit_spec_threshold(
    scores: np.ndarray | Sequence[float],
    labels: np.ndarray | Sequence[int],
    target_spec: float = 0.95,
) -> float:
    """Lowest midpoint threshold achieving specificity >= target_spec on validation negatives."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    neg = np.sort(s[y == 0])
    if len(neg) == 0:
        return 0.5
    n_neg = len(neg)
    max_fp = int(np.floor((1.0 - target_spec + 1e-12) * n_neg))
    if max_fp == 0:
        return float(min(1.0, neg[-1] + 1e-4))
    lo = neg[n_neg - max_fp - 1]
    hi = neg[n_neg - max_fp]
    return float(0.5 * (lo + hi) if hi > lo else min(1.0, lo + 1e-4))


@dataclass(frozen=True)
class Calibrator:
    """Fitted post-hoc logit calibrator: z_cal = a * z + b + c * log(N / n_ref)."""

    method: CalibrationMethod
    a: float = 1.0
    b: float = 0.0
    c: float = 0.0
    n_ref: float = 1.0
    l2: float = 0.0
    val_nll: float = float("nan")

    def transform_logits(
        self,
        logits: np.ndarray | Sequence[float],
        bag_sizes: np.ndarray | Sequence[float] | None = None,
    ) -> np.ndarray:
        z = np.asarray(logits, dtype=np.float64)
        out = self.a * z + self.b
        if self.c != 0.0:
            if bag_sizes is None:
                raise ValueError(f"bag_sizes is required for method={self.method}")
            n = np.maximum(np.asarray(bag_sizes, dtype=np.float64), 1.0)
            out = out + self.c * np.log(n / self.n_ref)
        return out

    def predict_proba(
        self,
        logits: np.ndarray | Sequence[float],
        bag_sizes: np.ndarray | Sequence[float] | None = None,
    ) -> np.ndarray:
        return logit_to_prob(self.transform_logits(logits, bag_sizes))

    def to_dict(self) -> dict[str, float | str]:
        return {
            "method": self.method,
            "a": float(self.a),
            "b": float(self.b),
            "c": float(self.c),
            "n_ref": float(self.n_ref),
            "l2": float(self.l2),
            "val_nll": float(self.val_nll),
        }


def _log_size_ratio(bag_sizes: np.ndarray, n_ref: float) -> np.ndarray:
    return np.log(np.maximum(bag_sizes, 1.0) / max(float(n_ref), 1.0))


def _fit_fixed_l2(
    z: np.ndarray,
    y: np.ndarray,
    bag_sizes: np.ndarray | None,
    method: CalibrationMethod,
    l2: float,
    t_bounds: tuple[float, float],
    n_ref: float,
) -> Calibrator:
    if method == "raw":
        return Calibrator(method="raw", a=1.0, b=0.0, c=0.0, n_ref=n_ref, l2=0.0, val_nll=binary_nll(z, y))

    if method == "ts":
        log_bounds = (float(np.log(t_bounds[0])), float(np.log(t_bounds[1])))

        def obj_ts(log_t: float) -> float:
            t = float(np.exp(log_t))
            return binary_nll(z / t, y) + 0.5 * l2 * (log_t**2)

        res = minimize_scalar(obj_ts, bounds=log_bounds, method="bounded")
        t_opt = float(np.exp(res.x))
        a = 1.0 / t_opt
        return Calibrator(
            method="ts", a=a, b=0.0, c=0.0, n_ref=n_ref, l2=l2, val_nll=binary_nll(a * z, y)
        )

    n_samples = float(len(z))
    alpha_bounds = (float(np.log(1.0 / t_bounds[1])), float(np.log(1.0 / t_bounds[0])))

    if method == "platt":
        def obj_platt(params: np.ndarray) -> tuple[float, np.ndarray]:
            alpha, b = float(params[0]), float(params[1])
            a = float(np.exp(alpha))
            u = a * z + b
            p = logit_to_prob(u)
            loss = binary_nll(u, y) + 0.5 * l2 * (alpha * alpha + b * b)
            diff = (p - y) / n_samples
            g_alpha = float(np.dot(diff, a * z)) + l2 * alpha
            g_b = float(np.sum(diff)) + l2 * b
            return loss, np.array([g_alpha, g_b], dtype=np.float64)

        res = minimize(
            obj_platt,
            x0=np.zeros(2, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            bounds=[alpha_bounds, _SHIFT_BOUNDS],
        )
        a, b = float(np.exp(res.x[0])), float(res.x[1])
        return Calibrator(
            method="platt", a=a, b=b, c=0.0, n_ref=n_ref, l2=l2, val_nll=binary_nll(a * z + b, y)
        )

    if bag_sizes is None:
        raise ValueError(f"bag_sizes is required for method={method}")
    s = _log_size_ratio(bag_sizes, n_ref)

    if method == "bscal_full":
        def obj_full(params: np.ndarray) -> tuple[float, np.ndarray]:
            alpha, b, c = float(params[0]), float(params[1]), float(params[2])
            a = float(np.exp(alpha))
            u = a * z + b + c * s
            p = logit_to_prob(u)
            loss = binary_nll(u, y) + 0.5 * l2 * (alpha * alpha + b * b + c * c)
            diff = (p - y) / n_samples
            g_alpha = float(np.dot(diff, a * z)) + l2 * alpha
            g_b = float(np.sum(diff)) + l2 * b
            g_c = float(np.dot(diff, s)) + l2 * c
            return loss, np.array([g_alpha, g_b, g_c], dtype=np.float64)

        res = minimize(
            obj_full,
            x0=np.zeros(3, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            bounds=[alpha_bounds, _SHIFT_BOUNDS, _SHIFT_BOUNDS],
        )
        a, b, c = float(np.exp(res.x[0])), float(res.x[1]), float(res.x[2])
        return Calibrator(
            method="bscal_full",
            a=a,
            b=b,
            c=c,
            n_ref=n_ref,
            l2=l2,
            val_nll=binary_nll(a * z + b + c * s, y),
        )

    if method == "bscal_shift":
        def obj_shift(params: np.ndarray) -> tuple[float, np.ndarray]:
            b, c = float(params[0]), float(params[1])
            u = z + b + c * s
            p = logit_to_prob(u)
            loss = binary_nll(u, y) + 0.5 * l2 * (b * b + c * c)
            diff = (p - y) / n_samples
            g_b = float(np.sum(diff)) + l2 * b
            g_c = float(np.dot(diff, s)) + l2 * c
            return loss, np.array([g_b, g_c], dtype=np.float64)

        res = minimize(
            obj_shift,
            x0=np.zeros(2, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            bounds=[_SHIFT_BOUNDS, _SHIFT_BOUNDS],
        )
        b, c = float(res.x[0]), float(res.x[1])
        return Calibrator(
            method="bscal_shift",
            a=1.0,
            b=b,
            c=c,
            n_ref=n_ref,
            l2=l2,
            val_nll=binary_nll(z + b + c * s, y),
        )

    if method == "bscal_ts_shift":
        def obj_ts_shift(params: np.ndarray) -> tuple[float, np.ndarray]:
            alpha, c = float(params[0]), float(params[1])
            a = float(np.exp(alpha))
            u = a * z + c * s
            p = logit_to_prob(u)
            loss = binary_nll(u, y) + 0.5 * l2 * (alpha * alpha + c * c)
            diff = (p - y) / n_samples
            g_alpha = float(np.dot(diff, a * z)) + l2 * alpha
            g_c = float(np.dot(diff, s)) + l2 * c
            return loss, np.array([g_alpha, g_c], dtype=np.float64)

        res = minimize(
            obj_ts_shift,
            x0=np.zeros(2, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            bounds=[alpha_bounds, _SHIFT_BOUNDS],
        )
        a, c = float(np.exp(res.x[0])), float(res.x[1])
        return Calibrator(
            method="bscal_ts_shift",
            a=a,
            b=0.0,
            c=c,
            n_ref=n_ref,
            l2=l2,
            val_nll=binary_nll(a * z + c * s, y),
        )

    raise ValueError(f"Unknown calibration method: {method}")


def _stratified_folds(labels: np.ndarray, k: int) -> np.ndarray:
    """Deterministic stratified fold assignment preserving class balance."""
    fold_ids = np.zeros(len(labels), dtype=np.int64)
    for cls in (0, 1):
        idx = np.flatnonzero(labels == cls)
        for rank, i in enumerate(idx):
            fold_ids[i] = rank % k
    return fold_ids


def fit_calibrator(
    logits: np.ndarray | Sequence[float],
    labels: np.ndarray | Sequence[int],
    bag_sizes: np.ndarray | Sequence[float] | None = None,
    method: CalibrationMethod = "bscal_full",
    l2: float | Literal["cv"] = 1e-2,
    t_bounds: tuple[float, float] = (0.1, 10.0),
    n_ref: float | None = None,
    cv_grid: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0),
    cv_folds: int = 5,
) -> Calibrator:
    """Fit a post-hoc calibrator strictly on development validation data.

    Parameters
    ----------
    logits:
        Unnormalized binary logits (log-odds) on the development validation set.
    labels:
        Binary labels in {0, 1}.
    bag_sizes:
        Number of patches per bag (required for ``bscal_*`` methods).
    method:
        One of ``raw``, ``ts``, ``platt``, ``bscal_full``, ``bscal_shift``,
        ``bscal_ts_shift``.
    l2:
        Non-negative L2 penalty shrinking parameters toward the identity
        calibrator (a=1, b=0, c=0), or ``"cv"`` to select from ``cv_grid`` via
        stratified K-fold cross-validation on the validation split itself.
    n_ref:
        Reference bag size for ``log(N / n_ref)``. Defaults to median of
        ``bag_sizes`` on the validation set.
    """
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if z.ndim != 1 or len(z) != len(y) or len(z) == 0:
        raise ValueError("logits and labels must be non-empty 1-D arrays of equal length")
    sizes = None if bag_sizes is None else np.asarray(bag_sizes, dtype=np.float64)
    if sizes is not None and len(sizes) != len(z):
        raise ValueError("bag_sizes must match length of logits")

    ref_val = float(n_ref) if n_ref is not None else (float(np.median(sizes)) if sizes is not None else 1.0)
    ref_val = max(ref_val, 1.0)

    if method == "raw":
        return _fit_fixed_l2(z, y, sizes, "raw", 0.0, t_bounds, ref_val)

    if l2 == "cv":
        n_pos = int((y == 1).sum())
        n_neg = int((y == 0).sum())
        k = min(int(cv_folds), n_pos, n_neg)
        if k < 2:
            chosen_l2 = float(cv_grid[len(cv_grid) // 2])
        else:
            fold_ids = _stratified_folds(y.astype(np.int64), k)
            best_loss = float("inf")
            chosen_l2 = float(cv_grid[-1])
            # Evaluate from largest to smallest l2 so ties favor stronger regularization
            for cand in sorted((float(v) for v in cv_grid), reverse=True):
                oof_logits = np.empty_like(z)
                for fold in range(k):
                    tr = fold_ids != fold
                    va = ~tr
                    ref_tr = (
                        float(n_ref)
                        if n_ref is not None
                        else (float(np.median(sizes[tr])) if sizes is not None else 1.0)
                    )
                    cal = _fit_fixed_l2(
                        z[tr], y[tr], None if sizes is None else sizes[tr], method, cand, t_bounds, ref_tr
                    )
                    oof_logits[va] = cal.transform_logits(z[va], None if sizes is None else sizes[va])
                loss = binary_nll(oof_logits, y)
                if loss < best_loss - 1e-12:
                    best_loss = loss
                    chosen_l2 = cand
        return _fit_fixed_l2(z, y, sizes, method, chosen_l2, t_bounds, ref_val)

    l2_val = float(l2)
    if l2_val < 0.0:
        raise ValueError("l2 must be non-negative")
    return _fit_fixed_l2(z, y, sizes, method, l2_val, t_bounds, ref_val)


def bag_size_tertile_metrics(
    probs: np.ndarray | Sequence[float],
    labels: np.ndarray | Sequence[int],
    bag_sizes: np.ndarray | Sequence[float],
    n_bins: int = 10,
    edges: tuple[float, float] | None = None,
) -> dict[str, dict[str, float | int]]:
    """Compute calibration and operating-point metrics stratified by bag-size tertiles."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n = np.asarray(bag_sizes, dtype=np.float64)
    if edges is None:
        q1, q2 = np.quantile(n, [1.0 / 3.0, 2.0 / 3.0])
    else:
        q1, q2 = float(edges[0]), float(edges[1])

    masks = {
        "short": n <= q1,
        "medium": (n > q1) & (n <= q2),
        "long": n > q2,
    }
    out: dict[str, dict[str, float | int]] = {}
    for name, mask in masks.items():
        if not mask.any():
            out[name] = {"n": 0}
            continue
        pm, ym, nm = p[mask], y[mask], n[mask]
        neg = ym == 0
        pos = ym == 1
        fpr = float((pm[neg] >= 0.5).mean()) if neg.any() else float("nan")
        tpr = float((pm[pos] >= 0.5).mean()) if pos.any() else float("nan")
        bacc = 0.5 * ((1.0 - fpr) + tpr) if (neg.any() and pos.any()) else float("nan")
        out[name] = {
            "n": int(mask.sum()),
            "n_neg": int(neg.sum()),
            "n_pos": int(pos.sum()),
            "size_min": float(nm.min()),
            "size_median": float(np.median(nm)),
            "size_max": float(nm.max()),
            "nll": binary_nll(prob_to_logit(pm), ym),
            "brier": brier_score(pm, ym),
            "ece": expected_calibration_error(pm, ym, n_bins=n_bins),
            "fpr_05": float(100.0 * fpr) if np.isfinite(fpr) else float("nan"),
            "tpr_05": float(100.0 * tpr) if np.isfinite(tpr) else float("nan"),
            "bacc_05": float(100.0 * bacc) if np.isfinite(bacc) else float("nan"),
            "mean_p_neg": float(pm[neg].mean()) if neg.any() else float("nan"),
            "mean_p_pos": float(pm[pos].mean()) if pos.any() else float("nan"),
        }
    return out
