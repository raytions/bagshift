"""Authoritative paired bootstrap and Holm-Bonferroni statistics for BagShift.

Unifies all statistical testing across datasets and experiments under one rule:
  1. Two-sided centered-null bootstrap p-value:
       p = (1 + #{|delta*_b - delta_obs| >= |delta_obs|}) / (B_valid + 1)
  2. Paired resampling:
       - Case-level label/provider-stratified bootstrap (e.g. CAMELYON16, PANDA, CPTAC)
       - Within-center patient-cluster bootstrap (e.g. CAMELYON17 LOCO)
  3. Step-down Holm-Bonferroni familywise error control.
  4. Table bolding / significance marking ONLY when p_holm < alpha (default 0.05).
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

DEFAULT_BOOTSTRAP_ITERATIONS = 10_000
DEFAULT_BOOTSTRAP_SEED = 3407
SIGNIFICANCE_ALPHA = 0.05


def centered_bootstrap_p(boot_deltas: np.ndarray, observed_delta: float) -> float:
    """Two-sided centered-null bootstrap p-value.

    Tests H0: Delta = 0 by centering the bootstrap distribution at the observed
    estimate (delta*_b - delta_obs) and counting replicates at least as extreme
    as |delta_obs|, with the +1 / (B + 1) finite-sample continuity correction.
    """
    arr = np.asarray(boot_deltas, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError("boot_deltas contains no finite values")
    obs = abs(float(observed_delta))
    extreme = int(np.sum(np.abs(arr - float(observed_delta)) >= obs - 1e-15))
    return float((1 + extreme) / (arr.size + 1))


def holm_bonferroni(p_values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Step-down Holm-Bonferroni adjusted p-values in the original input order."""
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1:
        raise ValueError("p_values must be 1-dimensional")
    if p.size == 0:
        return np.array([], dtype=float)
    if np.any((p < 0.0) | (p > 1.0) | ~np.isfinite(p)):
        raise ValueError("p_values must be finite numbers in [0, 1]")
    order = np.argsort(p, kind="stable")
    m = len(p)
    scaled = (m - np.arange(m)) * p[order]
    adjusted = np.minimum(1.0, np.maximum.accumulate(scaled))
    out = np.empty_like(p)
    out[order] = adjusted
    return out


def is_holm_significant(p_holm: float, alpha: float = SIGNIFICANCE_ALPHA) -> bool:
    """Return True iff the Holm-adjusted p-value is strictly below alpha."""
    return bool(np.isfinite(p_holm) and float(p_holm) < float(alpha))


def format_significant(
    value_str: str,
    p_holm: float,
    alpha: float = SIGNIFICANCE_ALPHA,
    style: str = "markdown",
) -> str:
    """Bold a formatted table entry ONLY when p_holm < alpha."""
    if not is_holm_significant(p_holm, alpha=alpha):
        return value_str
    if style == "markdown":
        return f"**{value_str}**"
    if style == "latex":
        return f"\\mathbf{{{value_str}}}"
    raise ValueError(f"Unknown style: {style}")


def _group_indices(keys: Iterable) -> list[np.ndarray]:
    groups: dict = defaultdict(list)
    for idx, key in enumerate(keys):
        groups[key].append(idx)
    return [np.asarray(v, dtype=int) for v in groups.values()]


def paired_bootstrap_weights(
    slides: pd.DataFrame,
    n_boot: int = DEFAULT_BOOTSTRAP_ITERATIONS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    stratify_col: str | None = "label",
    cluster_col: str | None = None,
    center_col: str | None = None,
) -> np.ndarray:
    """Generate paired bootstrap weight matrix of shape [n_boot + 1, n_slides].

    Row 0 is all ones (point estimate). Rows 1..n_boot are paired resamples:
      - If ``center_col`` is set, resampling runs independently inside each center.
      - Inside each center (or globally), if ``cluster_col`` is set and has fewer
        unique clusters than slides, whole clusters are resampled with replacement.
      - Otherwise, slides are resampled with replacement inside ``stratify_col``
        strata (or unstratified if ``stratify_col`` is None).
    """
    n = len(slides)
    if n == 0:
        raise ValueError("slides must be non-empty")
    rng = np.random.default_rng(seed)
    weights = np.zeros((n_boot + 1, n), dtype=float)
    weights[0] = 1.0

    def _fill_block(block_indices: np.ndarray) -> None:
        sub = slides.iloc[block_indices]
        use_clusters = (
            cluster_col is not None
            and cluster_col in sub.columns
            and sub[cluster_col].nunique() < len(sub)
        )
        if use_clusters:
            codes, uniq = pd.factorize(sub[cluster_col].values)
            k = len(uniq)
            counts = rng.multinomial(k, np.full(k, 1.0 / k), size=n_boot)
            weights[1:, block_indices] = counts[:, codes]
        elif stratify_col is not None and stratify_col in sub.columns:
            for _, rel_idx in sorted(
                ((k, v) for k, v in defaultdict(list, {
                    val: np.flatnonzero(sub[stratify_col].values == val)
                    for val in pd.unique(sub[stratify_col].values)
                }).items()),
                key=lambda item: str(item[0]),
            ):
                m = len(rel_idx)
                abs_idx = block_indices[rel_idx]
                weights[1:, abs_idx] = rng.multinomial(m, np.full(m, 1.0 / m), size=n_boot)
        else:
            m = len(block_indices)
            weights[1:, block_indices] = rng.multinomial(m, np.full(m, 1.0 / m), size=n_boot)

    if center_col is not None and center_col in slides.columns and slides[center_col].nunique() > 1:
        for center in sorted(slides[center_col].unique()):
            _fill_block(np.flatnonzero(slides[center_col].values == center))
    else:
        _fill_block(np.arange(n))
    return weights


def cell_matrices(
    scores: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Return cell-averaged pairwise comparison matrix [P, Q] and hit vector [N].

    Accepts ``scores`` of shape ``[K, N]`` or ``[S, D, N]`` (flattened over all
    leading axes). Because weighted AUROC, sensitivity, specificity, and balanced
    accuracy are linear in ``comp`` and ``hit_pos`` for fixed slide weights,
    averaging across cells before applying weights yields the exact mean of
    per-cell metrics for every bootstrap replicate.
    """
    arr = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    if arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim > 2:
        arr = arr.reshape(-1, arr.shape[-1])
    if arr.shape[1] != y.shape[0]:
        raise ValueError(f"scores width {arr.shape[1]} != labels length {y.shape[0]}")
    pos = arr[:, y == 1]
    neg = arr[:, y == 0]
    comp = (
        (pos[:, :, None] > neg[:, None, :])
        + 0.5 * (pos[:, :, None] == neg[:, None, :])
    ).mean(axis=0)
    hit_pos = (arr >= threshold).astype(float).mean(axis=0)
    return comp, hit_pos


def weighted_metrics_from_matrices(
    comp: np.ndarray,
    hit_pos: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    small_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Evaluate AUROC, BAcc, Sens, Spec, and Small-Sens (in percent) over weights [B+1, N]."""
    y = np.asarray(labels, dtype=int)
    pos_mask = y == 1
    neg_mask = y == 0
    if small_mask is None:
        small = np.zeros_like(pos_mask, dtype=bool)
    else:
        small = np.asarray(small_mask, dtype=bool)

    wp = weights[:, pos_mask]
    wn = weights[:, neg_mask]
    ws = weights[:, small]

    sum_wp = wp.sum(axis=1)
    sum_wn = wn.sum(axis=1)
    sum_ws = ws.sum(axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        auroc = 100.0 * np.einsum("bp,pq,bq->b", wp, comp, wn) / (sum_wp * sum_wn)
        sens = 100.0 * (wp * hit_pos[pos_mask]).sum(axis=1) / sum_wp
        spec = 100.0 * (wn * (1.0 - hit_pos[neg_mask])).sum(axis=1) / sum_wn
        bacc = 0.5 * (sens + spec)
        small_sens = 100.0 * (ws * hit_pos[small]).sum(axis=1) / sum_ws

    return {
        "auroc": auroc,
        "bacc": bacc,
        "sens": sens,
        "spec": spec,
        "small_sens": small_sens,
        "valid_auroc": (sum_wp > 0) & (sum_wn > 0),
        "valid_bacc": (sum_wp > 0) & (sum_wn > 0),
        "valid_sens": sum_wp > 0,
        "valid_spec": sum_wn > 0,
        "valid_small_sens": sum_ws > 0,
    }


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Mean 10-bin ECE across cells [K, N] (or single vector [N])."""
    arr = np.asarray(probs, dtype=float)
    y = np.asarray(labels, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim > 2:
        arr = arr.reshape(-1, arr.shape[-1])
    bins = np.minimum(np.floor(np.clip(arr, 0.0, 1.0) * n_bins).astype(int), n_bins - 1)
    ece = sum(np.abs(((arr - y[None, :]) * (bins == i)).mean(axis=1)) for i in range(n_bins))
    return float(np.mean(ece))


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Mean Brier score across cells [K, N] (or single vector [N])."""
    arr = np.asarray(probs, dtype=float)
    y = np.asarray(labels, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim > 2:
        arr = arr.reshape(-1, arr.shape[-1])
    return float(np.mean((arr - y[None, :]) ** 2))


def summarize_bootstrap_vector(values: np.ndarray, valid: np.ndarray | None = None) -> dict:
    """Summarize row-0 point estimate and 95% percentile CI from bootstrap vector [B+1]."""
    arr = np.asarray(values, dtype=float)
    if valid is None:
        mask = np.isfinite(arr[1:])
    else:
        mask = np.asarray(valid[1:], dtype=bool) & np.isfinite(arr[1:])
    boot = arr[1:][mask]
    if boot.size == 0:
        return {"estimate": float(arr[0]), "ci_low": float("nan"), "ci_high": float("nan"), "n_boot": 0}
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "estimate": float(arr[0]),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_boot": int(boot.size),
    }


def paired_metric_bootstrap(
    cells: dict[str, np.ndarray],
    slides: pd.DataFrame,
    contrasts: Sequence[dict],
    metrics: Sequence[str] = ("auroc", "bacc", "sens", "spec", "small_sens"),
    n_boot: int = DEFAULT_BOOTSTRAP_ITERATIONS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    threshold: float = 0.5,
    stratify_col: str | None = "label",
    cluster_col: str | None = None,
    center_col: str | None = None,
    small_mask: np.ndarray | None = None,
    loco_mean: bool = False,
    alpha: float = SIGNIFICANCE_ALPHA,
) -> dict:
    """Run paired bootstrap across cells and Holm-corrected contrasts.

    Parameters
    ----------
    cells:
        Mapping ``name -> array`` of shape ``[K, N]`` or ``[S, D, N]`` aligned
        with ``slides``.
    slides:
        DataFrame with ``N`` rows (must include ``label``; optionally ``center``,
        ``patient``, ``stage``).
    contrasts:
        Sequence of dicts with keys ``id``, ``a``, ``b`` (and optional ``label``),
        computing ``cell[a] - cell[b]``.
    loco_mean:
        When True and ``center_col`` has >1 unique centers, computes per-center
        metrics on each bootstrap replicate and averages across centers.
    """
    slides_df = slides.reset_index(drop=True)
    y = slides_df["label"].to_numpy(dtype=int)
    if small_mask is None:
        if "stage" in slides_df.columns:
            small = (y == 1) & slides_df["stage"].astype(str).str.lower().isin(["micro", "itc"]).to_numpy()
        else:
            small = np.zeros(len(y), dtype=bool)
    else:
        small = np.asarray(small_mask, dtype=bool)

    weights = paired_bootstrap_weights(
        slides_df,
        n_boot=n_boot,
        seed=seed,
        stratify_col=stratify_col,
        cluster_col=cluster_col,
        center_col=center_col,
    )

    use_loco = bool(
        loco_mean and center_col is not None and center_col in slides_df.columns
        and slides_df[center_col].nunique() > 1
    )
    center_indices = (
        [np.flatnonzero(slides_df[center_col].values == c) for c in sorted(slides_df[center_col].unique())]
        if use_loco
        else None
    )

    evaluated: dict[str, dict[str, np.ndarray]] = {}
    calib: dict[str, dict[str, float]] = {}
    for name, raw_scores in cells.items():
        arr = np.asarray(raw_scores, dtype=float)
        if arr.ndim > 2:
            arr = arr.reshape(-1, arr.shape[-1])
        elif arr.ndim == 1:
            arr = arr[None, :]

        if use_loco and center_indices is not None:
            per_c = []
            c_ece, c_brier = [], []
            for idx in center_indices:
                c_comp, c_hit = cell_matrices(arr[:, idx], y[idx], threshold=threshold)
                per_c.append(
                    weighted_metrics_from_matrices(c_comp, c_hit, y[idx], weights[:, idx], small[idx])
                )
                c_ece.append(expected_calibration_error(arr[:, idx], y[idx]))
                c_brier.append(brier_score(arr[:, idx], y[idx]))
            merged: dict[str, np.ndarray] = {}
            for m in metrics:
                merged[m] = np.mean([d[m] for d in per_c], axis=0)
                merged[f"valid_{m}"] = np.all([d[f"valid_{m}"] for d in per_c], axis=0)
            evaluated[name] = merged
            calib[name] = {"ece": float(np.mean(c_ece)), "brier": float(np.mean(c_brier))}
        else:
            comp, hit = cell_matrices(arr, y, threshold=threshold)
            evaluated[name] = weighted_metrics_from_matrices(comp, hit, y, weights, small)
            calib[name] = {
                "ece": expected_calibration_error(arr, y),
                "brier": brier_score(arr, y),
            }

    cell_summary = {}
    for name, mdict in evaluated.items():
        cell_summary[name] = {
            **{m: summarize_bootstrap_vector(mdict[m], mdict[f"valid_{m}"]) for m in metrics},
            **calib[name],
        }

    contrast_results: dict[str, list[dict]] = {}
    for m in metrics:
        rows = []
        p_raw = []
        for c in contrasts:
            ma, mb = evaluated[c["a"]], evaluated[c["b"]]
            diff = ma[m] - mb[m]
            valid = ma[f"valid_{m}"] & mb[f"valid_{m}"]
            summary = summarize_bootstrap_vector(diff, valid)
            boot = diff[1:][valid[1:] & np.isfinite(diff[1:])]
            p_val = centered_bootstrap_p(boot, diff[0]) if boot.size > 0 else float("nan")
            p_raw.append(p_val)
            rows.append({
                "id": c["id"],
                "a": c["a"],
                "b": c["b"],
                "label": c.get("label", f"{c['a']} - {c['b']}"),
                "estimate_a": float(ma[m][0]),
                "estimate_b": float(mb[m][0]),
                "delta": summary["estimate"],
                "ci_95": [summary["ci_low"], summary["ci_high"]],
                "p_bootstrap": p_val,
                "n_boot": summary["n_boot"],
            })
        if rows and all(np.isfinite(p_raw)):
            adj = holm_bonferroni(p_raw)
        else:
            adj = np.full(len(rows), np.nan)
        for row, ph in zip(rows, adj):
            row["p_holm"] = float(ph)
            row["significant_holm_0.05"] = is_holm_significant(ph, alpha=alpha)
        contrast_results[m] = rows

    return {
        "n_slides": int(len(slides_df)),
        "n_pos": int((y == 1).sum()),
        "n_neg": int((y == 0).sum()),
        "n_small": int(small.sum()),
        "bootstrap": {
            "n_boot": int(n_boot),
            "seed": int(seed),
            "p_method": "centered_null_two_sided",
            "correction": "holm_bonferroni",
            "alpha": float(alpha),
            "loco_mean": use_loco,
            "cluster_col": cluster_col,
            "center_col": center_col,
            "stratify_col": stratify_col,
        },
        "cells": cell_summary,
        "contrasts": contrast_results,
    }
