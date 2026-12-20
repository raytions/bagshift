#!/usr/bin/env python3
"""BagShift PANDA Core-Needle Biopsy Front-End Cleanup,
Bag-Cap, Untruncated Baseline, and Equal-Allocation Spatial Stratified Audit.

Reads frozen checkpoints and precomputed UNI2-h features strictly read-only from the
shared pathology data store; writes all outputs into the current worktree under
``artifacts/results/plan_a/panda_frontend/``.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

WORKTREE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKTREE_ROOT / "src"))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    balanced_accuracy_score,
    cohen_kappa_score,
    roc_auc_score,
)

from bagshift.data import pad_bags  # noqa: E402
from bagshift.panda.data import (  # noqa: E402
    filter_components_by_size,
    patch_box_components,
    select_instances,
    select_largest_components,
)
from bagshift.panda.model import PandaMIL  # noqa: E402
from bagshift.policies import stable_seed  # noqa: E402

PATHOLOGY_ROOT = Path(os.environ.get("BAGSHIFT_WORKSPACE_ROOT", str(WORKTREE_ROOT.parents[1])))
MAIN_REPO = PATHOLOGY_ROOT / "projects/bagshift"
PANDA_FEAT_DIR = PATHOLOGY_ROOT / "datasets/PANDA/features_bagshift/features"
PANDA_CSV_DIR = PATHOLOGY_ROOT / "models/Prov-GigaPath/dataset_csv/PANDA"
C16_FEAT_DIR = PATHOLOGY_ROOT / "datasets/CAMELYON/CAMELYON16_features_bagshift/features"
C16_TEST_CSV = PATHOLOGY_ROOT / "datasets/CAMELYON/CAMELYON16_features_bagshift/splits/test.csv"
STORED_PANDA_DRAWS = MAIN_REPO / "artifacts/results/panda/objective_selector_draws"

SEEDS = (3407, 2027, 17, 101, 911)
SELECTOR_SEED = 2718
FIXED_REF_SEED = 1129
DRAWS = 10
BOOT_ITERATIONS = 10_000
BOOT_SEED = 3407

# Physical scale constants for PANDA 20x level-0 256x256 patches:
# Nominal 20x (0.50 um/px, matching CAMELYON16 20x patch size):
#   (256 * 0.50e-3 mm)^2 = 0.016384 mm^2 / patch.
# Radboud published PANDA MPP (0.48 um/px, Bulten et al. Nature Medicine 2022):
#   (256 * 0.48e-3 mm)^2 = 0.0150994944 mm^2 / patch.
# Karolinska published PANDA MPP: 0.45-0.50 um/px -> 0.013271-0.016384 mm^2 / patch.
PANDA_PATCH_PX = 256
MPP_NOMINAL = 0.50
MPP_RADBOUD = 0.48
MPP_KAROLINSKA_LOW = 0.45
PATCH_AREA_MM2_NOMINAL = (PANDA_PATCH_PX * MPP_NOMINAL * 1e-3) ** 2
PATCH_AREA_MM2_RADBOUD = (PANDA_PATCH_PX * MPP_RADBOUD * 1e-3) ** 2
PATCH_AREA_MM2_KAROLINSKA_LOW = (PANDA_PATCH_PX * MPP_KAROLINSKA_LOW * 1e-3) ** 2

# Front-end cleanup rules (min_size = minimum patches kept in a component):
# Strictly area > T => n > T / A_patch => n >= floor(T / A_patch) + 1.
# Unmodified CLAM create_patches_fp.py default on 20x level-0:
#   area_px2 > 100 * 512^2 = 26,214,400 px^2 => n > 400 => n >= 401 patches (~6.55 mm^2).
CLEANUP_RULES: list[dict[str, Any]] = [
    {"id": "S8", "kind": "min_size", "param": 8, "area_mm2_nom": 8 * PATCH_AREA_MM2_NOMINAL,
     "label": "Small-fragment drop (<8 patches, ~0.13 mm^2)", "category": "fragment_filter"},
    {"id": "A025", "kind": "min_size", "param": 16, "area_mm2_nom": 0.25,
     "label": "Area >0.25 mm^2 (>=16 patches; CLAM a_t=16 @40x)", "category": "area_sweep"},
    {"id": "A050", "kind": "min_size", "param": 31, "area_mm2_nom": 0.50,
     "label": "Area >0.50 mm^2 (>=31 patches)", "category": "area_sweep"},
    {"id": "S32", "kind": "min_size", "param": 32, "area_mm2_nom": 32 * PATCH_AREA_MM2_NOMINAL,
     "label": "Small-fragment drop (<32 patches, ~0.52 mm^2)", "category": "fragment_filter"},
    {"id": "A100", "kind": "min_size", "param": 62, "area_mm2_nom": 1.00,
     "label": "Area >1.00 mm^2 (>=62 patches)", "category": "area_sweep"},
    {"id": "CLAM100_phys", "kind": "min_size", "param": 92, "area_mm2_nom": 1.50,
     "label": "CLAM100 physical-area matched (>1.50 mm^2 @0.50 mpp, >=92 patches)", "category": "clam_default"},
    {"id": "CLAM100_phys_r48", "kind": "min_size", "param": 100, "area_mm2_nom": 100 * PATCH_AREA_MM2_NOMINAL,
     "label": "CLAM100 physical-area matched (>1.50 mm^2 @0.48 mpp, >=100 patches)", "category": "clam_default"},
    {"id": "A200", "kind": "min_size", "param": 123, "area_mm2_nom": 2.00,
     "label": "Area >2.00 mm^2 (>=123 patches)", "category": "area_sweep"},
    {"id": "CLAM100_pixel", "kind": "min_size", "param": 401, "area_mm2_nom": 401 * PATCH_AREA_MM2_NOMINAL,
     "label": "CLAM100 unmodified level-0 pixel default (a_t=100*512^2 on 20x, >=401 patches, ~6.55 mm^2)",
     "category": "clam_default"},
    {"id": "K3", "kind": "largest_k", "param": 3, "area_mm2_nom": None,
     "label": "Keep largest 3 8-CC components (K3)", "category": "largest_k"},
    {"id": "K2", "kind": "largest_k", "param": 2, "area_mm2_nom": None,
     "label": "Keep largest 2 8-CC components (K2)", "category": "largest_k"},
    {"id": "K1", "kind": "largest_k", "param": 1, "area_mm2_nom": None,
     "label": "Keep largest 1 8-CC component only (K1)", "category": "largest_k"},
]

STRATIFIED_POLICIES: dict[str, str] = {
    "dispersed": "random_budget",
    "spatial_stratified": "spatial_stratified",
    "spatial_equal_grid": "spatial_equal_grid",
    "component_equal_stratified": "component_equal_stratified",
    "feature_kcenter": "feature_kcenter",
}


# ---------------------------------------------------------------------------
# Statistics: Stratified Bootstrap, Centered Null p-value, Holm-Bonferroni
# ---------------------------------------------------------------------------
def holm_bonferroni(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Step-down Holm-Bonferroni adjusted p-values in original input order."""
    p = np.asarray(p_values, dtype=np.float64)
    if len(p) == 0:
        return p.copy()
    order = np.argsort(p, kind="stable")
    adjusted = np.minimum(1.0, (len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.maximum.accumulate(adjusted)
    return out


def centered_bootstrap_p(boot_delta: np.ndarray, obs_delta: float) -> float:
    """Two-sided centered-null bootstrap p-value with (1+count)/(B+1) correction.

    Under H0: Delta = 0, shift bootstrap replicates to Delta* - Delta_obs.
    """
    valid = boot_delta[np.isfinite(boot_delta)]
    if len(valid) == 0:
        return float("nan")
    centered = valid - obs_delta
    extreme = int(np.sum(np.abs(centered) >= abs(obs_delta) - 1e-12))
    return float((1 + extreme) / (len(valid) + 1))


def make_stratified_weights(
    strata_keys: list[Any],
    iterations: int = BOOT_ITERATIONS,
    seed: int = BOOT_SEED,
) -> np.ndarray:
    """Return [B+1, N] bootstrap weight matrix (row 0 = all ones for observed)."""
    n = len(strata_keys)
    w = np.zeros((iterations + 1, n), dtype=np.float64)
    w[0] = 1.0
    groups: dict[Any, list[int]] = defaultdict(list)
    for idx, key in enumerate(strata_keys):
        groups[key].append(idx)
    rng = np.random.default_rng(seed)
    for key in sorted(groups, key=str):
        idx = np.asarray(groups[key], dtype=np.int64)
        w[1:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), size=iterations)
    return w


def summarize_boot_dist(values: np.ndarray, seed_values: np.ndarray | None = None) -> dict[str, Any]:
    obs = float(values[0])
    boot = values[1:]
    valid = boot[np.isfinite(boot)]
    lo, hi = np.quantile(valid, [0.025, 0.975])
    out: dict[str, Any] = {
        "estimate": obs,
        "ci_95": [float(lo), float(hi)],
        "n_boot": int(len(valid)),
    }
    if seed_values is not None and len(seed_values) > 0:
        sv = np.asarray(seed_values, dtype=np.float64)
        out["seed_sd"] = float(sv.std(ddof=1)) if len(sv) > 1 else 0.0
        out["per_seed"] = [float(x) for x in sv]
    return out


def summarize_contrast(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    seed_a: np.ndarray | None = None,
    seed_b: np.ndarray | None = None,
) -> dict[str, Any]:
    diff = vals_a - vals_b
    obs = float(diff[0])
    boot = diff[1:]
    valid = boot[np.isfinite(boot)]
    lo, hi = np.quantile(valid, [0.025, 0.975])
    p_boot = centered_bootstrap_p(valid, obs)
    out: dict[str, Any] = {
        "delta": obs,
        "ci_95": [float(lo), float(hi)],
        "p_boot": p_boot,
        "n_boot": int(len(valid)),
    }
    if seed_a is not None and seed_b is not None:
        sd = np.asarray(seed_a, dtype=np.float64) - np.asarray(seed_b, dtype=np.float64)
        out["seed_delta_sd"] = float(sd.std(ddof=1)) if len(sd) > 1 else 0.0
        out["per_seed_delta"] = [float(x) for x in sd]
        out["seeds_same_sign"] = int(np.sum(np.sign(sd) == np.sign(obs))) if obs != 0 else 0
        out["n_seeds"] = int(len(sd))
    return out


def apply_holm_to_family(entries: list[dict[str, Any]], metric_key: str) -> None:
    """Attach p_holm and significant_holm_0.05 to each entry[metric_key]."""
    pvals = [e[metric_key]["p_boot"] for e in entries]
    adj = holm_bonferroni(pvals)
    for e, p_adj in zip(entries, adj.tolist()):
        e[metric_key]["p_holm"] = float(p_adj)
        e[metric_key]["significant_holm_0.05"] = bool(p_adj < 0.05)


# ---------------------------------------------------------------------------
# Vectorised PANDA (6-class ordinal) and CAMELYON16 (binary) metrics
# ---------------------------------------------------------------------------
def eval_panda_bootstrap(
    probs: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    n_ece_bins: int = 15,
    verify_sklearn: bool = False,
) -> dict[str, np.ndarray]:
    """Compute exact per-cell averaged PANDA metrics across all B+1 bootstrap weights.

    probs: [K, N, 6] (K = S*D evaluation cells)
    labels: [N] int in 0..5
    weights: [B+1, N] float64
    Returns dict[metric_name -> np.ndarray of shape [B+1]].
    """
    K, N, C = probs.shape
    assert C == 6
    y = labels.astype(np.float64)
    pred = probs.argmax(axis=-1).astype(np.float64)  # [K, N]
    egrade = (probs * np.arange(C, dtype=np.float64)[None, None, :]).sum(axis=-1)  # [K, N]
    y_hg = labels >= 3
    p_hg = probs[..., 3:].sum(axis=-1)  # [K, N]
    pred_hg = (pred >= 3).astype(np.float64)
    pred_hg_p05 = (p_hg >= 0.5).astype(np.float64)

    n_b = weights.sum(axis=1)  # [B+1]

    # 1. QWK (x100): exact weighted formula per cell, then mean over K
    ey = (weights @ y)[:, None] / n_b[:, None]
    ey2 = (weights @ (y ** 2))[:, None] / n_b[:, None]
    ep = (weights @ pred.T) / n_b[:, None]
    ep2 = (weights @ (pred ** 2).T) / n_b[:, None]
    obs_err = (weights @ ((pred - y[None, :]) ** 2).T) / n_b[:, None]
    denom = ey2 + ep2 - 2.0 * ey * ep
    with np.errstate(divide="ignore", invalid="ignore"):
        qwk_cells = np.where(denom > 0, 100.0 * (1.0 - obs_err / denom), np.nan)
    qwk = np.nanmean(qwk_cells, axis=1)

    # 2. Macro-AUROC (OvR, x100): linear in averaged pairwise comparison matrix
    auroc_classes = []
    for c in range(C):
        pos = labels == c
        neg = ~pos
        wp = weights[:, pos]
        wn = weights[:, neg]
        sp = probs[:, pos, c]  # [K, P]
        sn = probs[:, neg, c]  # [K, Q]
        comp = ((sp[:, :, None] > sn[:, None, :]) + 0.5 * (sp[:, :, None] == sn[:, None, :])).mean(axis=0)
        denom_c = wp.sum(1) * wn.sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            auc_c = np.where(denom_c > 0, 100.0 * ((wp @ comp) * wn).sum(axis=1) / denom_c, np.nan)
        auroc_classes.append(auc_c)
    macro_auroc = np.nanmean(np.stack(auroc_classes, axis=0), axis=0)

    # 3. Balanced accuracy (6-class macro recall, x100)
    rec_classes = []
    for c in range(C):
        mask_c = labels == c
        wc = weights[:, mask_c]
        hit_c = (pred[:, mask_c] == c).mean(axis=0)  # [N_c]
        denom_c = wc.sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            rec_c = np.where(denom_c > 0, 100.0 * (wc @ hit_c) / denom_c, np.nan)
        rec_classes.append(rec_c)
    bacc = np.nanmean(np.stack(rec_classes, axis=0), axis=0)

    # 4. ISUP >= 3 sensitivity, specificity, and binary AUROC (x100)
    wp_hg = weights[:, y_hg]
    wn_hg = weights[:, ~y_hg]
    sp_hg = p_hg[:, y_hg]
    sn_hg = p_hg[:, ~y_hg]
    comp_hg = ((sp_hg[:, :, None] > sn_hg[:, None, :]) + 0.5 * (sp_hg[:, :, None] == sn_hg[:, None, :])).mean(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        auroc_hg = 100.0 * ((wp_hg @ comp_hg) * wn_hg).sum(axis=1) / (wp_hg.sum(1) * wn_hg.sum(1))
        sens_hg = 100.0 * (wp_hg @ pred_hg[:, y_hg].mean(axis=0)) / wp_hg.sum(1)
        spec_hg = 100.0 * (wn_hg @ (1.0 - pred_hg[:, ~y_hg].mean(axis=0))) / wn_hg.sum(1)
        sens_hg_p05 = 100.0 * (wp_hg @ pred_hg_p05[:, y_hg].mean(axis=0)) / wp_hg.sum(1)
        spec_hg_p05 = 100.0 * (wn_hg @ (1.0 - pred_hg_p05[:, ~y_hg].mean(axis=0))) / wn_hg.sum(1)
        miss_hg = 100.0 - sens_hg

    # 5. Mean expected grade & mean argmax grade (for signed grade shift)
    mean_egrade = (weights @ egrade.mean(axis=0)) / n_b
    mean_pred_grade = (weights @ pred.mean(axis=0)) / n_b

    # 6. Multi-class Brier score and binary ISUP>=3 Brier score
    onehot = np.eye(C, dtype=np.float64)[labels]  # [N, 6]
    brier_slide = ((probs - onehot[None, :, :]) ** 2).sum(axis=-1).mean(axis=0)  # [N]
    brier = (weights @ brier_slide) / n_b
    brier_hg_slide = ((p_hg - y_hg.astype(np.float64)[None, :]) ** 2).mean(axis=0)
    brier_hg = (weights @ brier_hg_slide) / n_b

    # 7. Exact weighted top-label ECE (15 equal-width bins on max-prob), mean over K cells
    edges = np.linspace(0.0, 1.0, n_ece_bins + 1)
    ece_sum = np.zeros(weights.shape[0], dtype=np.float64)
    conf_all = probs.max(axis=-1)  # [K, N]
    acc_all = (pred == y[None, :]).astype(np.float64)  # [K, N]
    for k in range(K):
        bin_idx = np.clip(np.digitize(conf_all[k], edges[1:-1], right=True), 0, n_ece_bins - 1)
        err_mat = np.zeros((N, n_ece_bins), dtype=np.float64)
        err_mat[np.arange(N), bin_idx] = acc_all[k] - conf_all[k]
        ece_sum += np.abs(weights @ err_mat).sum(axis=1) / n_b
    ece = 100.0 * (ece_sum / K)  # percentage points (x100) matching analyze_fraction.py

    # 8. Mean top-1 confidence (x100) and NLL
    mean_conf = 100.0 * (weights @ conf_all.mean(axis=0)) / n_b
    p_true = np.clip(probs[:, np.arange(N), labels], 1e-12, 1.0)
    nll = (weights @ (-np.log(p_true)).mean(axis=0)) / n_b

    if verify_sklearn:
        sk_qwk = 100.0 * np.mean([cohen_kappa_score(labels, pred[k], weights="quadratic") for k in range(K)])
        sk_auc = 100.0 * np.mean([roc_auc_score(labels, probs[k], multi_class="ovr", average="macro") for k in range(K)])
        sk_bacc = 100.0 * np.mean([balanced_accuracy_score(labels, pred[k]) for k in range(K)])
        assert abs(qwk[0] - sk_qwk) < 1e-8, f"QWK mismatch: {qwk[0]} vs {sk_qwk}"
        assert abs(macro_auroc[0] - sk_auc) < 1e-8, f"Macro-AUROC mismatch: {macro_auroc[0]} vs {sk_auc}"
        assert abs(bacc[0] - sk_bacc) < 1e-8, f"BAcc mismatch: {bacc[0]} vs {sk_bacc}"

    return {
        "qwk": qwk,
        "macro_auroc": macro_auroc,
        "bacc": bacc,
        "sens_hg": sens_hg,
        "spec_hg": spec_hg,
        "miss_hg": miss_hg,
        "sens_hg_p05": sens_hg_p05,
        "spec_hg_p05": spec_hg_p05,
        "auroc_hg": auroc_hg,
        "mean_egrade": mean_egrade,
        "mean_pred_grade": mean_pred_grade,
        "brier": brier,
        "brier_hg": brier_hg,
        "ece": ece,
        "mean_conf": mean_conf,
        "nll": nll,
    }


def eval_panda_per_seed(probs_s_d: np.ndarray, labels: np.ndarray) -> dict[str, np.ndarray]:
    """probs_s_d: [S, D, N, 6] -> per-seed observed metrics (shape [S])."""
    S = probs_s_d.shape[0]
    w1 = np.ones((1, len(labels)), dtype=np.float64)
    per_seed = defaultdict(list)
    for s in range(S):
        m = eval_panda_bootstrap(probs_s_d[s], labels, w1)
        for k, v in m.items():
            per_seed[k].append(float(v[0]))
    return {k: np.asarray(v, dtype=np.float64) for k, v in per_seed.items()}


def eval_binary_bootstrap(
    scores: np.ndarray,
    labels: np.ndarray,
    small_mask: np.ndarray,
    weights: np.ndarray,
    n_ece_bins: int = 10,
) -> dict[str, np.ndarray]:
    """Exact vectorised binary metrics for CAMELYON16 across B+1 bootstrap weights.

    scores: [K, N] probability of class 1.
    """
    K, N = scores.shape
    pos = labels == 1
    neg = labels == 0
    wp, wn, ws = weights[:, pos], weights[:, neg], weights[:, small_mask]
    n_b = weights.sum(1)

    sp, sn = scores[:, pos], scores[:, neg]
    comp = ((sp[:, :, None] > sn[:, None, :]) + 0.5 * (sp[:, :, None] == sn[:, None, :])).mean(axis=0)
    hit = (scores >= 0.5).astype(np.float64).mean(axis=0)

    with np.errstate(divide="ignore", invalid="ignore"):
        auroc = 100.0 * ((wp @ comp) * wn).sum(axis=1) / (wp.sum(1) * wn.sum(1))
        sens = 100.0 * (wp @ hit[pos]) / wp.sum(1)
        spec = 100.0 * (wn @ (1.0 - hit[neg])) / wn.sum(1)
        bacc = 0.5 * (sens + spec)
        small_sens = 100.0 * (ws @ hit[small_mask]) / ws.sum(1)

    brier_slide = ((scores - labels[None, :]) ** 2).mean(axis=0)
    brier = (weights @ brier_slide) / n_b

    edges = np.linspace(0.0, 1.0, n_ece_bins + 1)
    ece_sum = np.zeros(weights.shape[0], dtype=np.float64)
    y_f = labels.astype(np.float64)
    for k in range(K):
        bin_idx = np.clip(np.digitize(scores[k], edges[1:-1], right=True), 0, n_ece_bins - 1)
        err_mat = np.zeros((N, n_ece_bins), dtype=np.float64)
        err_mat[np.arange(N), bin_idx] = y_f - scores[k]
        ece_sum += np.abs(weights @ err_mat).sum(axis=1) / n_b
    ece = 100.0 * (ece_sum / K)

    return {
        "auroc": auroc,
        "bacc": bacc,
        "sens": sens,
        "spec": spec,
        "small_sens": small_sens,
        "brier": brier,
        "ece": ece,
    }


def eval_binary_per_seed(
    scores_s_d: np.ndarray, labels: np.ndarray, small_mask: np.ndarray
) -> dict[str, np.ndarray]:
    S = scores_s_d.shape[0]
    w1 = np.ones((1, len(labels)), dtype=np.float64)
    per_seed = defaultdict(list)
    for s in range(S):
        m = eval_binary_bootstrap(scores_s_d[s], labels, small_mask, w1)
        for k, v in m.items():
            per_seed[k].append(float(v[0]))
    return {k: np.asarray(v, dtype=np.float64) for k, v in per_seed.items()}


# ---------------------------------------------------------------------------
# Data loading & inference helpers
# ---------------------------------------------------------------------------
def load_panda_slide_full(slide_id: str) -> dict[str, Any]:
    raw = (PANDA_FEAT_DIR / f"{slide_id}.h5").read_bytes()
    with h5py.File(io.BytesIO(raw), "r") as handle:
        features = torch.from_numpy(handle["features"][0]).float()
        coords = torch.from_numpy(handle["coords"][0]).long()
        attrs = dict(handle["coords"].attrs)
        keys = tuple(sorted(handle.keys()))
    ps = int(attrs.get("patch_size", PANDA_PATCH_PX))
    ld = attrs.get("level_dim", [0, 0])
    return {
        "slide_id": slide_id,
        "features": features,
        "coords": coords,
        "patch_size": ps,
        "patch_level": int(attrs.get("patch_level", 0)),
        "level_dim": [int(ld[0]), int(ld[1])],
        "has_tissue_fraction": "tissue_fraction" in keys,
        "keys": keys,
    }


def load_panda_slide_coords_only(slide_id: str) -> dict[str, Any]:
    raw = (PANDA_FEAT_DIR / f"{slide_id}.h5").read_bytes()
    with h5py.File(io.BytesIO(raw), "r") as handle:
        coords = torch.from_numpy(handle["coords"][0]).long()
        attrs = dict(handle["coords"].attrs)
        keys = tuple(sorted(handle.keys()))
    ps = int(attrs.get("patch_size", PANDA_PATCH_PX))
    ld = attrs.get("level_dim", [0, 0])
    return {
        "slide_id": slide_id,
        "coords": coords,
        "patch_size": ps,
        "patch_level": int(attrs.get("patch_level", 0)),
        "level_dim": [int(ld[0]), int(ld[1])],
        "has_tissue_fraction": "tissue_fraction" in keys,
        "keys": keys,
    }


def load_c16_slide_full(slide_id: str) -> dict[str, Any]:
    raw = (C16_FEAT_DIR / f"{slide_id}.h5").read_bytes()
    with h5py.File(io.BytesIO(raw), "r") as handle:
        features = torch.from_numpy(handle["features"][:]).float()
        coords = torch.from_numpy(handle["coords"][:]).long()
        tumor = torch.from_numpy(handle["tumor_fraction"][:]).float()
        annotated = bool(handle.attrs["annotation_available"])
        grid_step = int(handle.attrs["level0_span"])
        level0_mpp = float(handle.attrs["level0_mpp"])
    return {
        "slide_id": slide_id,
        "features": features,
        "coords": coords,
        "tumor": tumor,
        "annotated": annotated,
        "grid_step": grid_step,
        "level0_mpp": level0_mpp,
    }


def load_models(ckpt_pattern: str, seeds: tuple[int, ...], device: torch.device) -> dict[int, PandaMIL]:
    models: dict[int, PandaMIL] = {}
    for seed in seeds:
        path = MAIN_REPO / ckpt_pattern.format(seed=seed)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = PandaMIL(**ckpt["config"]["model"])
        model.load_state_dict(ckpt["model"])
        model.to(device).eval()
        models[seed] = model
    return models


@torch.inference_mode()
def infer_probs_batched(
    models: dict[int, PandaMIL],
    bags: list[torch.Tensor],
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    """Run all 5 models on list of N variable-length bags -> probs [S, N, C]."""
    seeds = list(models.keys())
    per_seed = {s: [] for s in seeds}
    for i in range(0, len(bags), batch_size):
        x, m = pad_bags(bags[i : i + batch_size])
        x = x.to(device, non_blocking=True)
        m = m.to(device, non_blocking=True)
        for s in seeds:
            logits = models[s].encode(x, m)[1]
            per_seed[s].append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.stack([np.concatenate(per_seed[s], axis=0) for s in seeds], axis=0)


def summarize_quantiles(arr: np.ndarray) -> dict[str, float]:
    a = np.asarray(arr, dtype=np.float64)
    q10, q25, q50, q75, q90, q95 = np.quantile(a, [0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
    return {
        "n": int(len(a)),
        "mean": float(a.mean()),
        "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
        "min": float(a.min()),
        "q10": float(q10),
        "q25": float(q25),
        "median": float(q50),
        "q75": float(q75),
        "q90": float(q90),
        "q95": float(q95),
        "max": float(a.max()),
    }


# ---------------------------------------------------------------------------
# Section 1: Geometry Audit (Test 954 + Val 954 + C16 129 comparison)
# ---------------------------------------------------------------------------
def compute_geometry_rows(
    frame: pd.DataFrame,
    slides: list[dict[str, Any]],
) -> pd.DataFrame:
    rows = []
    for row, slide in zip(frame.itertuples(index=False), slides):
        coords = slide["coords"]
        ps = slide["patch_size"]
        n = len(coords)
        cc_touch = patch_box_components(coords, patch_size=ps, same_phase=False)
        cc_phase = patch_box_components(coords, patch_size=ps, same_phase=True)
        sizes_touch = [len(g) for g in cc_touch]
        sizes_phase = [len(g) for g in cc_phase]
        xy = coords.numpy()
        mod_phases = len(set(zip((xy[:, 0] % ps).tolist(), (xy[:, 1] % ps).tolist())))
        area_nom = n * PATCH_AREA_MM2_NOMINAL
        mpp_prov = MPP_RADBOUD if row.data_provider == "radboud" else MPP_NOMINAL
        area_prov = n * ((ps * mpp_prov * 1e-3) ** 2)
        rows.append({
            "slide_id": row.slide_id,
            "data_provider": row.data_provider,
            "label": int(row.label),
            "n_patches": n,
            "area_mm2_nom": area_nom,
            "area_mm2_prov": area_prov,
            "n_cc": len(sizes_touch),
            "largest_cc_patches": sizes_touch[0],
            "largest_cc_area_mm2_nom": sizes_touch[0] * PATCH_AREA_MM2_NOMINAL,
            "largest_cc_frac": sizes_touch[0] / n,
            "second_cc_patches": sizes_touch[1] if len(sizes_touch) > 1 else 0,
            "smallest_cc_patches": sizes_touch[-1],
            "n_cc_phase": len(sizes_phase),
            "largest_cc_phase_patches": sizes_phase[0],
            "cc_touch_eq_phase": int(sizes_touch == sizes_phase),
            "n_mod256_phases": mod_phases,
            "level_dim_x": slide["level_dim"][0],
            "level_dim_y": slide["level_dim"][1],
            "cc_sizes": json.dumps(sizes_touch),
        })
    return pd.DataFrame(rows)


def summarize_geometry_split(gdf: pd.DataFrame) -> dict[str, Any]:
    def block(sub: pd.DataFrame) -> dict[str, Any]:
        all_cc = [sz for s in sub["cc_sizes"] for sz in json.loads(s)]
        return {
            "n_slides": int(len(sub)),
            "n_gt_512": int((sub["n_patches"] > 512).sum()),
            "n_le_512": int((sub["n_patches"] <= 512).sum()),
            "patches": summarize_quantiles(sub["n_patches"].to_numpy()),
            "area_mm2_nom": summarize_quantiles(sub["area_mm2_nom"].to_numpy()),
            "area_mm2_prov": summarize_quantiles(sub["area_mm2_prov"].to_numpy()),
            "n_components": summarize_quantiles(sub["n_cc"].to_numpy()),
            "multi_component_slides": int((sub["n_cc"] > 1).sum()),
            "multi_component_frac": float((sub["n_cc"] > 1).mean()),
            "largest_cc_patches": summarize_quantiles(sub["largest_cc_patches"].to_numpy()),
            "largest_cc_area_mm2_nom": summarize_quantiles(sub["largest_cc_area_mm2_nom"].to_numpy()),
            "largest_cc_frac": summarize_quantiles(sub["largest_cc_frac"].to_numpy()),
            "all_components_count": int(len(all_cc)),
            "all_components_patches": summarize_quantiles(np.asarray(all_cc, dtype=np.float64)),
            "all_components_area_mm2_nom": summarize_quantiles(
                np.asarray(all_cc, dtype=np.float64) * PATCH_AREA_MM2_NOMINAL
            ),
            "cc_touch_eq_phase_slides": int(sub["cc_touch_eq_phase"].sum()),
            "slides_with_gt1_mod256_phase": int((sub["n_mod256_phases"] > 1).sum()),
        }

    return {
        "overall": block(gdf),
        "by_provider": {prov: block(g) for prov, g in gdf.groupby("data_provider")},
        "by_isup": {str(g_id): block(g) for g_id, g in gdf.groupby("label")},
    }


# ---------------------------------------------------------------------------
# Main Audit Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=WORKTREE_ROOT / "artifacts/results/plan_a/panda_frontend",
    )
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--boot-iterations", type=int, default=BOOT_ITERATIONS)
    args = parser.parse_args()

    t0 = time.time()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[init] device={device}, cuda_visible={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)

    # -----------------------------------------------------------------------
    # 1. Load PANDA test (954) and val (954, coords-only) + geometry audit
    # -----------------------------------------------------------------------
    test_df = pd.read_csv(PANDA_CSV_DIR / "test_0.csv", dtype={"slide_id": str})
    val_df = pd.read_csv(PANDA_CSV_DIR / "val_0.csv", dtype={"slide_id": str})
    print(f"[load] loading {len(test_df)} PANDA test H5s + {len(val_df)} val H5s...", flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        test_slides = list(pool.map(load_panda_slide_full, test_df.slide_id.tolist()))
        val_slides = list(pool.map(load_panda_slide_coords_only, val_df.slide_id.tolist()))
    print(f"[load] PANDA loaded in {time.time() - t0:.1f}s", flush=True)

    # Load CAMELYON16 test (129) for physical-scale comparison + Section 4.2
    c16_df = pd.read_csv(C16_TEST_CSV, dtype={"slide_id": str})
    with ThreadPoolExecutor(min(args.workers, 16)) as pool:
        c16_slides = list(pool.map(load_c16_slide_full, c16_df.slide_id.tolist()))
    print(f"[load] CAMELYON16 ({len(c16_slides)} slides) loaded in {time.time() - t0:.1f}s", flush=True)

    geom_test_df = compute_geometry_rows(test_df, test_slides)
    geom_val_df = compute_geometry_rows(val_df, val_slides)
    geom_test_df.to_csv(out_dir / "per_slide_geometry_test.csv.gz", index=False)

    # CAMELYON16 resection geometry summary for direct contrast
    c16_geom_rows = []
    for row, sl in zip(c16_df.itertuples(index=False), c16_slides):
        n = len(sl["coords"])
        step = sl["grid_step"]
        mpp = sl["level0_mpp"]
        patch_area = (step * mpp * 1e-3) ** 2
        ccs = patch_box_components(sl["coords"], patch_size=step, same_phase=False)
        sizes = [len(g) for g in ccs]
        c16_geom_rows.append({
            "slide_id": row.slide_id, "label": int(row.label), "n_patches": n,
            "area_mm2": n * patch_area, "n_cc": len(sizes),
            "largest_cc_patches": sizes[0], "largest_cc_area_mm2": sizes[0] * patch_area,
            "largest_cc_frac": sizes[0] / n,
        })
    c16_geom_df = pd.DataFrame(c16_geom_rows)

    slide_geometry = {
        "data_integrity": {
            "panda_raw_tiff_available_on_nas": False,
            "native_clam_segmentTissue_runnable_on_panda": False,
            "panda_h5_has_tissue_fraction": bool(any(s["has_tissue_fraction"] for s in test_slides)),
            "panda_h5_keys": list(test_slides[0]["keys"]),
            "panda_patch_size_px": PANDA_PATCH_PX,
            "panda_patch_level": 0,
            "panda_downsample": [1.0, 1.0],
            "note": (
                "PANDA raw WSI TIFFs are not present on NAS and extracted H5s contain no "
                "tissue_fraction field (annot_label/annots are placeholder zeros). All cleanup "
                "rules are evaluated on the exact extracted 256x256 level-0 patch coordinates "
                "using Chebyshev box 8-connectivity to handle multi-contour CLAM grid phases."
            ),
        },
        "physical_scale_alignment": {
            "panda_nominal_mpp_um": MPP_NOMINAL,
            "panda_radboud_published_mpp_um": MPP_RADBOUD,
            "panda_karolinska_published_mpp_range_um": [MPP_KAROLINSKA_LOW, MPP_NOMINAL],
            "panda_patch_area_mm2_nominal_0p50": PATCH_AREA_MM2_NOMINAL,
            "panda_patch_area_mm2_radboud_0p48": PATCH_AREA_MM2_RADBOUD,
            "panda_patch_area_mm2_karolinska_0p45": PATCH_AREA_MM2_KAROLINSKA_LOW,
            "camelyon16_level0_mpp_um_median": float(np.median([s["level0_mpp"] for s in c16_slides])),
            "camelyon16_level0_span_px_median": float(np.median([s["grid_step"] for s in c16_slides])),
            "clam_default_a_t_level0_px2": 100 * (512 ** 2),
            "clam100_on_camelyon16_40x_mm2": float(100 * (512 ** 2) * (0.243094e-3 ** 2)),
            "clam100_physical_1p5mm2_patches_at_0p50": 92,
            "clam100_physical_1p5mm2_patches_at_0p48": 100,
            "clam100_unmodified_pixel_default_on_panda_20x_patches": 401,
            "clam100_unmodified_pixel_default_on_panda_20x_mm2_at_0p50": 401 * PATCH_AREA_MM2_NOMINAL,
            "clam_presets_reference": {
                "bwh_resection_a_t": 100,
                "tcga_a_t": 16,
                "bwh_biopsy_a_t": 1,
            },
        },
        "panda_test_954": summarize_geometry_split(geom_test_df),
        "panda_val_954": summarize_geometry_split(geom_val_df),
        "camelyon16_test_129_comparison": {
            "n_slides": int(len(c16_geom_df)),
            "patches": summarize_quantiles(c16_geom_df["n_patches"].to_numpy()),
            "area_mm2": summarize_quantiles(c16_geom_df["area_mm2"].to_numpy()),
            "n_components": summarize_quantiles(c16_geom_df["n_cc"].to_numpy()),
            "largest_cc_area_mm2": summarize_quantiles(c16_geom_df["largest_cc_area_mm2"].to_numpy()),
            "largest_cc_frac": summarize_quantiles(c16_geom_df["largest_cc_frac"].to_numpy()),
        },
    }
    (out_dir / "slide_geometry.json").write_text(json.dumps(slide_geometry, indent=2) + "\n")
    print(f"[geom] wrote slide_geometry.json (PANDA test median area="
          f"{slide_geometry['panda_test_954']['overall']['area_mm2_nom']['median']:.2f} mm^2 vs "
          f"C16 median={slide_geometry['camelyon16_test_129_comparison']['area_mm2']['median']:.2f} mm^2)",
          flush=True)

    # -----------------------------------------------------------------------
    # 2. Load 5-seed PANDA EMA ABMIL models & verify against stored ref512
    # -----------------------------------------------------------------------
    panda_models = load_models("artifacts/checkpoints/panda_objective_full_s{seed}/best.pt", SEEDS, device)
    labels = test_df["label"].to_numpy(dtype=np.int64)
    providers = test_df["data_provider"].to_numpy()
    sizes = np.array([len(s["features"]) for s in test_slides], dtype=np.int64)
    strata = [(p, int(y)) for p, y in zip(providers, labels)]
    boot_w = make_stratified_weights(strata, iterations=args.boot_iterations, seed=BOOT_SEED)
    print(f"[boot] constructed {boot_w.shape} stratified bootstrap weights (12 provider x ISUP strata)", flush=True)

    # 2a. Untruncated full bags
    full_bags = [s["features"] for s in test_slides]
    probs_full = infer_probs_batched(panda_models, full_bags, device)  # [S, N, 6]

    # 2b. Fixed unified Ref<=512 pool (same 512 indices shared across all 5 seeds)
    fixed_ref_bags_1129 = []
    fixed_ref_bags_3407 = []
    for s in test_slides:
        f = s["features"]
        if len(f) > 512:
            rng1 = random.Random(stable_seed(FIXED_REF_SEED, 0, s["slide_id"], "reference"))
            idx1 = torch.tensor(sorted(rng1.sample(range(len(f)), 512)), dtype=torch.long)
            fixed_ref_bags_1129.append(f[idx1])
            rng2 = random.Random(stable_seed(3407, 0, s["slide_id"], "reservoir"))
            idx2 = torch.tensor(sorted(rng2.sample(range(len(f)), 512)), dtype=torch.long)
            fixed_ref_bags_3407.append(f[idx2])
        else:
            fixed_ref_bags_1129.append(f)
            fixed_ref_bags_3407.append(f)
    probs_ref512_fixed = infer_probs_batched(panda_models, fixed_ref_bags_1129, device)
    probs_ref512_fixed_s3407 = infer_probs_batched(panda_models, fixed_ref_bags_3407, device)

    # 2c. Per-seed independent Ref<=512 pool (exact legacy PandaDataset behavior + verification)
    probs_ref512_per_seed_list = []
    stored_pred_mismatches = 0
    stored_prob_max_diff = 0.0
    stored_total = 0
    for s_idx, seed in enumerate(SEEDS):
        seed_bags = []
        for s in test_slides:
            f = s["features"]
            if len(f) > 512:
                rng = random.Random(stable_seed(seed, 0, s["slide_id"], "reservoir"))
                idx = torch.tensor(sorted(rng.sample(range(len(f)), 512)), dtype=torch.long)
                seed_bags.append(f[idx])
            else:
                seed_bags.append(f)
        p_seed = infer_probs_batched({seed: panda_models[seed]}, seed_bags, device)[0]  # [N, 6]
        probs_ref512_per_seed_list.append(p_seed)
        # Verify exact match with stored objective_selector_draws/full_s{seed}_d0.json
        stored_path = STORED_PANDA_DRAWS / f"full_s{seed}_d0.json"
        if stored_path.exists():
            stored = json.loads(stored_path.read_text())["policies"]["full"]["records"]
            by_sid = {r["slide_id"]: r for r in stored}
            old_pred = np.array([by_sid[sid]["prediction"] for sid in test_df.slide_id], dtype=np.int64)
            old_prob = np.array([by_sid[sid]["probabilities"] for sid in test_df.slide_id], dtype=np.float64)
            stored_pred_mismatches += int((p_seed.argmax(-1) != old_pred).sum())
            stored_prob_max_diff = max(stored_prob_max_diff, float(np.abs(p_seed - old_prob).max()))
            stored_total += len(test_df)
    probs_ref512_per_seed = np.stack(probs_ref512_per_seed_list, axis=0)
    print(f"[verify] stored ref512_per_seed check: {stored_pred_mismatches}/{stored_total} pred mismatches, "
          f"max prob diff={stored_prob_max_diff:.2e}", flush=True)
    assert stored_pred_mismatches == 0, f"Expected 0 mismatches vs stored predictions, got {stored_pred_mismatches}"

    # Evaluate Section 2 baselines
    m_full = eval_panda_bootstrap(probs_full, labels, boot_w, verify_sklearn=True)
    ms_full = eval_panda_per_seed(probs_full[:, None], labels)
    m_ref_fix = eval_panda_bootstrap(probs_ref512_fixed, labels, boot_w)
    ms_ref_fix = eval_panda_per_seed(probs_ref512_fixed[:, None], labels)
    m_ref_fix3407 = eval_panda_bootstrap(probs_ref512_fixed_s3407, labels, boot_w)
    ms_ref_fix3407 = eval_panda_per_seed(probs_ref512_fixed_s3407[:, None], labels)
    m_ref_pseed = eval_panda_bootstrap(probs_ref512_per_seed, labels, boot_w)
    ms_ref_pseed = eval_panda_per_seed(probs_ref512_per_seed[:, None], labels)

    # Length-shift & calibration drift audit: long bags (>512, n=510) vs short bags (<=512, n=444)
    long_mask = sizes > 512
    short_mask = ~long_mask
    strata_long = [(p, int(y)) for p, y in zip(providers[long_mask], labels[long_mask])]
    strata_short = [(p, int(y)) for p, y in zip(providers[short_mask], labels[short_mask])]
    w_long = make_stratified_weights(strata_long, iterations=args.boot_iterations, seed=BOOT_SEED)
    w_short = make_stratified_weights(strata_short, iterations=args.boot_iterations, seed=BOOT_SEED)

    m_full_long = eval_panda_bootstrap(probs_full[:, long_mask], labels[long_mask], w_long)
    ms_full_long = eval_panda_per_seed(probs_full[:, None, long_mask], labels[long_mask])
    m_ref_long = eval_panda_bootstrap(probs_ref512_fixed[:, long_mask], labels[long_mask], w_long)
    ms_ref_long = eval_panda_per_seed(probs_ref512_fixed[:, None, long_mask], labels[long_mask])

    m_full_short = eval_panda_bootstrap(probs_full[:, short_mask], labels[short_mask], w_short)
    ms_full_short = eval_panda_per_seed(probs_full[:, None, short_mask], labels[short_mask])
    m_ref_short = eval_panda_bootstrap(probs_ref512_fixed[:, short_mask], labels[short_mask], w_short)
    ms_ref_short = eval_panda_per_seed(probs_ref512_fixed[:, None, short_mask], labels[short_mask])

    # Verify short bags are strictly identical between full and ref512_fixed
    assert np.allclose(probs_full[:, short_mask], probs_ref512_fixed[:, short_mask], atol=1e-7)

    # Size-bin breakdown for length-shift diagnostics
    size_bins_info = {}
    for bname, mask in [
        ("le_512", sizes <= 512),
        ("513_to_768", (sizes > 512) & (sizes <= 768)),
        ("769_to_1024", (sizes > 768) & (sizes <= 1024)),
        ("gt_1024", sizes > 1024),
    ]:
        w1 = np.ones((1, int(mask.sum())), dtype=np.float64)
        mf_b = eval_panda_bootstrap(probs_full[:, mask], labels[mask], w1)
        mr_b = eval_panda_bootstrap(probs_ref512_fixed[:, mask], labels[mask], w1)
        size_bins_info[bname] = {
            "n_slides": int(mask.sum()),
            "median_patches": float(np.median(sizes[mask])),
            "full_untruncated": {k: float(v[0]) for k, v in mf_b.items()},
            "ref512_fixed": {k: float(v[0]) for k, v in mr_b.items()},
            "delta_full_minus_ref512": {k: float(mf_b[k][0] - mr_b[k][0]) for k in mf_b},
        }

    # Family F1 contrasts (pool & length-shift)
    KEY_METRICS = ("qwk", "macro_auroc", "bacc", "sens_hg", "spec_hg", "miss_hg", "sens_hg_p05",
                   "auroc_hg", "mean_egrade", "mean_pred_grade", "brier", "brier_hg", "ece", "mean_conf", "nll")
    PRIMARY_FAMILY_METRICS = ("qwk", "macro_auroc", "bacc", "sens_hg", "ece", "brier")

    f1_contrasts = [
        {"id": "full_minus_ref512_fixed",
         **{k: summarize_contrast(m_full[k], m_ref_fix[k], ms_full[k], ms_ref_fix[k]) for k in KEY_METRICS}},
        {"id": "ref512_fixed_minus_per_seed",
         **{k: summarize_contrast(m_ref_fix[k], m_ref_pseed[k], ms_ref_fix[k], ms_ref_pseed[k]) for k in KEY_METRICS}},
        {"id": "full_minus_ref512_per_seed",
         **{k: summarize_contrast(m_full[k], m_ref_pseed[k], ms_full[k], ms_ref_pseed[k]) for k in KEY_METRICS}},
        {"id": "long_gt512_full_minus_ref512_fixed",
         **{k: summarize_contrast(m_full_long[k], m_ref_long[k], ms_full_long[k], ms_ref_long[k]) for k in KEY_METRICS}},
    ]
    for mk in PRIMARY_FAMILY_METRICS:
        apply_holm_to_family(f1_contrasts, mk)

    baseline_audit = {
        "stored_verification": {
            "mismatches": stored_pred_mismatches,
            "total_predictions": stored_total,
            "max_abs_prob_diff": stored_prob_max_diff,
        },
        "arms": {
            "full_untruncated": {k: summarize_boot_dist(m_full[k], ms_full[k]) for k in KEY_METRICS},
            "ref512_fixed_s1129": {k: summarize_boot_dist(m_ref_fix[k], ms_ref_fix[k]) for k in KEY_METRICS},
            "ref512_fixed_s3407": {k: summarize_boot_dist(m_ref_fix3407[k], ms_ref_fix3407[k]) for k in KEY_METRICS},
            "ref512_per_seed": {k: summarize_boot_dist(m_ref_pseed[k], ms_ref_pseed[k]) for k in KEY_METRICS},
        },
        "length_strata": {
            "long_gt512": {
                "n_slides": int(long_mask.sum()),
                "karolinska": int(((providers == "karolinska") & long_mask).sum()),
                "radboud": int(((providers == "radboud") & long_mask).sum()),
                "full_untruncated": {k: summarize_boot_dist(m_full_long[k], ms_full_long[k]) for k in KEY_METRICS},
                "ref512_fixed": {k: summarize_boot_dist(m_ref_long[k], ms_ref_long[k]) for k in KEY_METRICS},
            },
            "short_le512": {
                "n_slides": int(short_mask.sum()),
                "karolinska": int(((providers == "karolinska") & short_mask).sum()),
                "radboud": int(((providers == "radboud") & short_mask).sum()),
                "full_untruncated": {k: summarize_boot_dist(m_full_short[k], ms_full_short[k]) for k in KEY_METRICS},
                "ref512_fixed": {k: summarize_boot_dist(m_ref_short[k], ms_ref_short[k]) for k in KEY_METRICS},
            },
            "size_bins": size_bins_info,
        },
        "family_F1_contrasts_holm": f1_contrasts,
    }
    print(f"[sec2] Untruncated Full QWK={m_full['qwk'][0]:.2f} (Macro-AUROC={m_full['macro_auroc'][0]:.2f}, "
          f"BAcc={m_full['bacc'][0]:.2f}, ISUP>=3 Sens={m_full['sens_hg'][0]:.2f}, ECE={m_full['ece'][0]:.2f}); "
          f"Ref512-Fixed QWK={m_ref_fix['qwk'][0]:.2f}; Ref512-PerSeed QWK={m_ref_pseed['qwk'][0]:.2f}", flush=True)

    # -----------------------------------------------------------------------
    # 3. PANDA Real Front-End Tissue Cleanup Audit (Untruncated Full + E_rand)
    # -----------------------------------------------------------------------
    cleanup_results: dict[str, Any] = {}
    f2a_vs_full: list[dict[str, Any]] = []
    f2b_vs_rand: list[dict[str, Any]] = []
    per_slide_pred_cols: dict[str, Any] = {
        "slide_id": test_df["slide_id"].tolist(),
        "data_provider": providers.tolist(),
        "label": labels.tolist(),
        "n_patches": sizes.tolist(),
        "full_pred_s3407": probs_full[0].argmax(-1).tolist(),
        "full_egrade_mean": (probs_full * np.arange(6)[None, None, :]).sum(-1).mean(0).tolist(),
        "full_p_hg_mean": probs_full[..., 3:].sum(-1).mean(0).tolist(),
    }

    benign_onehot = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    for rule in CLEANUP_RULES:
        rid = rule["id"]
        kind = rule["kind"]
        param = rule["param"]
        rule_bags = []
        kept_counts = np.zeros(len(test_slides), dtype=np.int64)
        kept_counts_strict = np.zeros(len(test_slides), dtype=np.int64)
        empty_flags = np.zeros(len(test_slides), dtype=bool)
        for i, sl in enumerate(test_slides):
            coords = sl["coords"]
            ps = sl["patch_size"]
            if kind == "min_size":
                idx, was_empty = filter_components_by_size(
                    coords, min_size=param, patch_size=ps, keep_largest_if_empty=True
                )
                empty_flags[i] = was_empty
                kept_counts[i] = len(idx)
                kept_counts_strict[i] = 0 if was_empty else len(idx)
            else:
                idx = select_largest_components(coords, max_components=param, patch_size=ps)
                kept_counts[i] = len(idx)
                kept_counts_strict[i] = len(idx)
            rule_bags.append(sl["features"][idx])

        # Fallback-to-largest-CC inference (primary, all 954 slides)
        probs_rule = infer_probs_batched(panda_models, rule_bags, device)  # [S, N, 6]

        # Exact-cardinality matched uniform random control (10 draws)
        rand_probs_draws = []
        for d in range(DRAWS):
            r_bags = []
            for i, sl in enumerate(test_slides):
                n = len(sl["features"])
                k = int(kept_counts[i])
                if k == n:
                    r_bags.append(sl["features"])
                else:
                    rng = random.Random(stable_seed(SELECTOR_SEED, d, sl["slide_id"], f"panda_fe_{rid}"))
                    idx = torch.tensor(sorted(rng.sample(range(n), k)), dtype=torch.long)
                    r_bags.append(sl["features"][idx])
            rand_probs_draws.append(infer_probs_batched(panda_models, r_bags, device))  # [S, N, 6]
        probs_rand_s_d = np.stack(rand_probs_draws, axis=1)  # [S, D, N, 6]
        probs_rand_flat = probs_rand_s_d.reshape(-1, len(test_slides), 6)  # [S*D, N, 6]

        m_rule = eval_panda_bootstrap(probs_rule, labels, boot_w)
        ms_rule = eval_panda_per_seed(probs_rule[:, None], labels)
        m_rand = eval_panda_bootstrap(probs_rand_flat, labels, boot_w)
        ms_rand = eval_panda_per_seed(probs_rand_s_d, labels)

        # Alternative empty-bag handling diagnostics (for rules with empty_flags > 0):
        # (a) benign default (ISUP 0) for empty bags; (b) surviving non-empty slides only
        no_fallback_diag = None
        if empty_flags.any():
            probs_benign = probs_rule.copy()
            probs_benign[:, empty_flags, :] = benign_onehot
            m_benign = eval_panda_bootstrap(probs_benign, labels, boot_w)
            ms_benign = eval_panda_per_seed(probs_benign[:, None], labels)
            surv = ~empty_flags
            surv_diag = None
            if surv.sum() >= 20 and len(np.unique(labels[surv])) == 6:
                w1_s = np.ones((1, int(surv.sum())), dtype=np.float64)
                m_surv_rule = eval_panda_bootstrap(probs_rule[:, surv], labels[surv], w1_s)
                m_surv_full = eval_panda_bootstrap(probs_full[:, surv], labels[surv], w1_s)
                surv_diag = {
                    "n_surviving": int(surv.sum()),
                    "rule_qwk": float(m_surv_rule["qwk"][0]),
                    "full_qwk": float(m_surv_full["qwk"][0]),
                    "delta_qwk": float(m_surv_rule["qwk"][0] - m_surv_full["qwk"][0]),
                    "rule_sens_hg": float(m_surv_rule["sens_hg"][0]),
                    "full_sens_hg": float(m_surv_full["sens_hg"][0]),
                }
            no_fallback_diag = {
                "benign_default_on_empty": {
                    k: summarize_boot_dist(m_benign[k], ms_benign[k])
                    for k in ("qwk", "bacc", "sens_hg", "spec_hg", "miss_hg", "mean_egrade", "ece", "brier")
                },
                "benign_default_minus_full_qwk": summarize_contrast(
                    m_benign["qwk"], m_full["qwk"], ms_benign["qwk"], ms_full["qwk"]
                ),
                "benign_default_minus_full_sens_hg": summarize_contrast(
                    m_benign["sens_hg"], m_full["sens_hg"], ms_benign["sens_hg"], ms_full["sens_hg"]
                ),
                "surviving_nonempty_subset": surv_diag,
            }

        ret_frac_fb = kept_counts / sizes
        ret_frac_strict = kept_counts_strict / sizes
        loss_ge50_strict = ret_frac_strict <= 0.50
        loss_ge50_fb = ret_frac_fb <= 0.50

        def retention_block(mask: np.ndarray) -> dict[str, Any]:
            n_m = int(mask.sum())
            return {
                "n_slides": n_m,
                "empty_bags_count": int(empty_flags[mask].sum()),
                "empty_bags_pct": float(100.0 * empty_flags[mask].mean()),
                "loss_ge50_strict_count": int(loss_ge50_strict[mask].sum()),
                "loss_ge50_strict_pct": float(100.0 * loss_ge50_strict[mask].mean()),
                "loss_ge50_fallback_count": int(loss_ge50_fb[mask].sum()),
                "loss_ge50_fallback_pct": float(100.0 * loss_ge50_fb[mask].mean()),
                "retained_tissue_strict_mean_pct": float(100.0 * ret_frac_strict[mask].mean()),
                "retained_tissue_strict_median_pct": float(100.0 * np.median(ret_frac_strict[mask])),
                "retained_tissue_fallback_mean_pct": float(100.0 * ret_frac_fb[mask].mean()),
                "retained_tissue_fallback_median_pct": float(100.0 * np.median(ret_frac_fb[mask])),
                "modified_slides_count": int((kept_counts_strict[mask] < sizes[mask]).sum()),
                "modified_slides_pct": float(100.0 * (kept_counts_strict[mask] < sizes[mask]).mean()),
            }

        c_vs_full = {
            "id": f"{rid}_minus_full", "rule": rid,
            **{k: summarize_contrast(m_rule[k], m_full[k], ms_rule[k], ms_full[k]) for k in KEY_METRICS},
        }
        c_vs_rand = {
            "id": f"{rid}_minus_matched_random", "rule": rid,
            **{k: summarize_contrast(m_rule[k], m_rand[k], ms_rule[k], ms_rand[k]) for k in KEY_METRICS},
        }
        f2a_vs_full.append(c_vs_full)
        f2b_vs_rand.append(c_vs_rand)

        cleanup_results[rid] = {
            "spec": rule,
            "retention": {
                "overall": retention_block(np.ones(len(test_slides), dtype=bool)),
                "karolinska": retention_block(providers == "karolinska"),
                "radboud": retention_block(providers == "radboud"),
                "by_isup": {str(g): retention_block(labels == g) for g in range(6)},
            },
            "rule_metrics": {k: summarize_boot_dist(m_rule[k], ms_rule[k]) for k in KEY_METRICS},
            "matched_random_metrics": {k: summarize_boot_dist(m_rand[k], ms_rand[k]) for k in KEY_METRICS},
            "vs_full": c_vs_full,
            "vs_matched_random": c_vs_rand,
            "no_fallback_diagnostics": no_fallback_diag,
        }
        per_slide_pred_cols[f"{rid}_kept_strict"] = kept_counts_strict.tolist()
        per_slide_pred_cols[f"{rid}_empty"] = empty_flags.astype(int).tolist()
        per_slide_pred_cols[f"{rid}_egrade_mean"] = (probs_rule * np.arange(6)[None, None, :]).sum(-1).mean(0).tolist()
        per_slide_pred_cols[f"{rid}_p_hg_mean"] = probs_rule[..., 3:].sum(-1).mean(0).tolist()

        print(f"[sec3] {rid:16s} | empty={int(empty_flags.sum()):3d}/954 "
              f"(K={int(empty_flags[providers=='karolinska'].sum()):3d}, R={int(empty_flags[providers=='radboud'].sum()):3d}) "
              f"| loss>=50%={int(loss_ge50_strict.sum()):3d} | ret_strict={100*ret_frac_strict.mean():5.1f}% "
              f"| QWK={m_rule['qwk'][0]:5.2f} (dFull={c_vs_full['qwk']['delta']:+6.2f}, dRand={c_vs_rand['qwk']['delta']:+6.2f}) "
              f"| HG-Sens={m_rule['sens_hg'][0]:5.2f} (dFull={c_vs_full['sens_hg']['delta']:+6.2f})",
              flush=True)

    for mk in ("qwk", "macro_auroc", "bacc", "sens_hg", "spec_hg", "mean_egrade", "ece", "brier"):
        apply_holm_to_family(f2a_vs_full, mk)
        apply_holm_to_family(f2b_vs_rand, mk)

    # -----------------------------------------------------------------------
    # 4a. PANDA Bag Caps (512, 256, 128) & 10-Draw Aggregation (Untruncated Full)
    # -----------------------------------------------------------------------
    cap_results: dict[str, Any] = {}
    f3_contrasts: list[dict[str, Any]] = []
    for cap in (512, 256, 128):
        draw_probs = []
        for d in range(DRAWS):
            bags_d = []
            for sl in test_slides:
                f = sl["features"]
                n = len(f)
                if n <= cap:
                    bags_d.append(f)
                else:
                    rng = random.Random(stable_seed(SELECTOR_SEED, d, sl["slide_id"], f"panda_cap{cap}"))
                    idx = torch.tensor(sorted(rng.sample(range(n), cap)), dtype=torch.long)
                    bags_d.append(f[idx])
            draw_probs.append(infer_probs_batched(panda_models, bags_d, device))
        p_sd = np.stack(draw_probs, axis=1)  # [S, D, N, 6]
        p_single_flat = p_sd.reshape(-1, len(test_slides), 6)  # [S*D, N, 6]
        p_10mean = p_sd.mean(axis=1)  # [S, N, 6]

        m_single = eval_panda_bootstrap(p_single_flat, labels, boot_w)
        ms_single = eval_panda_per_seed(p_sd, labels)
        m_10mean = eval_panda_bootstrap(p_10mean, labels, boot_w)
        ms_10mean = eval_panda_per_seed(p_10mean[:, None], labels)

        # Also check max-P(ISUP>=3) over 10 draws vs mean-P(ISUP>=3) for high-grade operating point
        p_hg_draws = p_sd[..., 3:].sum(axis=-1)  # [S, D, N]
        p_hg_max = p_hg_draws.max(axis=1)  # [S, N]
        p_hg_mean = p_hg_draws.mean(axis=1)  # [S, N]
        y_hg_int = (labels >= 3).astype(np.int64)
        m_hg_max = eval_binary_bootstrap(p_hg_max, y_hg_int, y_hg_int == 1, boot_w)
        m_hg_mean = eval_binary_bootstrap(p_hg_mean, y_hg_int, y_hg_int == 1, boot_w)

        # Diagnostic: high-grade slides missed by 10-draw mean that had >=1 high-grade draw
        full_hg_hit = (probs_full.argmax(-1) >= 3)  # [S, N]
        mean_hg_hit = (p_10mean.argmax(-1) >= 3)  # [S, N]
        draw_hg_hits = (p_sd.argmax(-1) >= 3).sum(axis=1)  # [S, N]
        lost_mask = (labels[None, :] >= 3) & full_hg_hit & (~mean_hg_hit)
        lost_hits = draw_hg_hits[lost_mask]

        c_single_full = {
            "id": f"cap{cap}_single_minus_full",
            **{k: summarize_contrast(m_single[k], m_full[k], ms_single[k], ms_full[k]) for k in KEY_METRICS},
        }
        c_mean_full = {
            "id": f"cap{cap}_10draw_mean_minus_full",
            **{k: summarize_contrast(m_10mean[k], m_full[k], ms_10mean[k], ms_full[k]) for k in KEY_METRICS},
        }
        c_mean_single = {
            "id": f"cap{cap}_10draw_mean_minus_single",
            **{k: summarize_contrast(m_10mean[k], m_single[k], ms_10mean[k], ms_single[k]) for k in KEY_METRICS},
        }
        f3_contrasts.extend([c_single_full, c_mean_full, c_mean_single])

        cap_results[f"cap{cap}"] = {
            "cap": cap,
            "slides_truncated": int((sizes > cap).sum()),
            "mean_retained_pct": float(100.0 * (np.minimum(sizes, cap) / sizes).mean()),
            "single_draw": {k: summarize_boot_dist(m_single[k], ms_single[k]) for k in KEY_METRICS},
            "ten_draw_prob_mean": {k: summarize_boot_dist(m_10mean[k], ms_10mean[k]) for k in KEY_METRICS},
            "vs_full_single": c_single_full,
            "vs_full_10draw_mean": c_mean_full,
            "ten_draw_mean_minus_single": c_mean_single,
            "high_grade_binary_aggregation": {
                "mean_p_hg": {k: summarize_boot_dist(m_hg_mean[k]) for k in ("auroc", "bacc", "sens", "spec", "brier", "ece")},
                "max_p_hg": {k: summarize_boot_dist(m_hg_max[k]) for k in ("auroc", "bacc", "sens", "spec", "brier", "ece")},
                "lost_hg_slide_seed_pairs": int(len(lost_hits)),
                "lost_hg_with_ge1_positive_draw": int((lost_hits > 0).sum()),
            },
        }
        print(f"[sec4a] cap{cap:3d} | single QWK={m_single['qwk'][0]:.2f} (dFull={c_single_full['qwk']['delta']:+.2f}, "
              f"HG-Sens={m_single['sens_hg'][0]:.2f}, ECE={m_single['ece'][0]:.2f}) "
              f"| 10-draw QWK={m_10mean['qwk'][0]:.2f} (dFull={c_mean_full['qwk']['delta']:+.2f}, "
              f"HG-Sens={m_10mean['sens_hg'][0]:.2f}, ECE={m_10mean['ece'][0]:.2f})", flush=True)

    for mk in ("qwk", "macro_auroc", "bacc", "sens_hg", "miss_hg", "ece", "brier"):
        apply_holm_to_family(f3_contrasts, mk)

    # -----------------------------------------------------------------------
    # 4b. Equal-Allocation Spatial Stratified Benchmark: PANDA (128) & C16 (128, 512)
    # -----------------------------------------------------------------------
    print("[sec4b] Running Equal-Allocation Stratified comparison on PANDA (budget=128)...", flush=True)
    panda_strat_probs: dict[str, np.ndarray] = {}
    panda_strat_cc_cov: dict[str, float] = {}
    for pname, sel_name in STRATIFIED_POLICIES.items():
        draw_list = []
        cc_cov_vals = []
        for d in range(DRAWS):
            bags_d = []
            for sl in test_slides:
                f = sl["features"]
                c = sl["coords"]
                k = min(128, len(f))
                seed_d = stable_seed(SELECTOR_SEED, d, sl["slide_id"], "a")
                src = f.to(device) if sel_name == "feature_kcenter" else f
                spec = {"name": sel_name, "budget": k, "patch_size": sl["patch_size"]}
                _, _, picked = select_instances(src, c, spec, seed_d, return_indices=True)
                picked_cpu = picked.cpu()
                assert len(picked_cpu) == k and picked_cpu.unique().numel() == k
                bags_d.append(f[picked_cpu])
                if d == 0:
                    groups = patch_box_components(c, patch_size=sl["patch_size"])
                    pset = set(picked_cpu.tolist())
                    covered = sum(1 for g in groups if any(idx in pset for idx in g))
                    cc_cov_vals.append(covered / len(groups))
            draw_list.append(infer_probs_batched(panda_models, bags_d, device))
        panda_strat_probs[pname] = np.stack(draw_list, axis=1)  # [S, D, N, 6]
        panda_strat_cc_cov[pname] = float(np.mean(cc_cov_vals))

    panda_strat_metrics = {}
    panda_strat_seed = {}
    for pname, p_sd in panda_strat_probs.items():
        panda_strat_metrics[pname] = eval_panda_bootstrap(p_sd.reshape(-1, len(test_slides), 6), labels, boot_w)
        panda_strat_seed[pname] = eval_panda_per_seed(p_sd, labels)

    f4a_vs_disp = []
    f4a_vs_full = []
    for pname in ("spatial_stratified", "spatial_equal_grid", "component_equal_stratified", "feature_kcenter"):
        c_d = {
            "id": f"panda128_{pname}_minus_dispersed", "policy": pname,
            **{k: summarize_contrast(
                panda_strat_metrics[pname][k], panda_strat_metrics["dispersed"][k],
                panda_strat_seed[pname][k], panda_strat_seed["dispersed"][k],
            ) for k in KEY_METRICS},
        }
        c_f = {
            "id": f"panda128_{pname}_minus_full", "policy": pname,
            **{k: summarize_contrast(
                panda_strat_metrics[pname][k], m_full[k],
                panda_strat_seed[pname][k], ms_full[k],
            ) for k in KEY_METRICS},
        }
        f4a_vs_disp.append(c_d)
        f4a_vs_full.append(c_f)
        print(f"[sec4b PANDA-128] {pname:26s} | cc_cov={100*panda_strat_cc_cov[pname]:5.1f}% "
              f"| QWK={panda_strat_metrics[pname]['qwk'][0]:.2f} "
              f"(vs disp={c_d['qwk']['delta']:+.2f}, p={c_d['qwk']['p_boot']:.4f}) "
              f"| HG-Sens={panda_strat_metrics[pname]['sens_hg'][0]:.2f} "
              f"(vs disp={c_d['sens_hg']['delta']:+.2f})", flush=True)

    for mk in ("qwk", "macro_auroc", "bacc", "sens_hg", "ece", "brier"):
        apply_holm_to_family(f4a_vs_disp, mk)
        apply_holm_to_family(f4a_vs_full, mk)

    # CAMELYON16 Round 6 (c16_valloss_reference_s*) at budgets 128 and 512
    print("[sec4b] Running Equal-Allocation Stratified comparison on CAMELYON16 Round 6 (b=128 & 512)...", flush=True)
    c16_models = load_models("artifacts/checkpoints/c16_valloss_reference_s{seed}/best.pt", SEEDS, device)
    c16_labels = c16_df["label"].to_numpy(dtype=np.int64)
    c16_small = (c16_labels == 1) & c16_df["stage"].fillna("").str.lower().isin(["micro", "itc"]).to_numpy()
    c16_macro = (c16_labels == 1) & c16_df["stage"].fillna("").str.lower().isin(["macro"]).to_numpy()
    c16_w = make_stratified_weights(c16_labels.tolist(), iterations=args.boot_iterations, seed=BOOT_SEED)

    c16_full_bags = [s["features"] for s in c16_slides]
    c16_full_p1 = infer_probs_batched(c16_models, c16_full_bags, device, batch_size=1)[..., 1]  # [S, N]
    m_c16_full = eval_binary_bootstrap(c16_full_p1, c16_labels, c16_small, c16_w)
    ms_c16_full = eval_binary_per_seed(c16_full_p1[:, None], c16_labels, c16_small)
    print(f"[sec4b C16-Full] AUROC={m_c16_full['auroc'][0]:.2f}, BAcc={m_c16_full['bacc'][0]:.2f}, "
          f"Sens={m_c16_full['sens'][0]:.2f}, Spec={m_c16_full['spec'][0]:.2f}, "
          f"MicroSens={m_c16_full['small_sens'][0]:.2f}", flush=True)

    C16_METRICS = ("auroc", "bacc", "sens", "spec", "small_sens", "brier", "ece")
    c16_budget_results: dict[str, Any] = {}
    for budget in (128, 512):
        pol_scores: dict[str, np.ndarray] = {}
        pol_lesion_ret: dict[str, dict[str, float]] = {}
        for pname, sel_name in STRATIFIED_POLICIES.items():
            draw_scores = []
            ret_all, ret_macro, ret_micro = [], [], []
            for d in range(DRAWS):
                bags_d = []
                for idx_sl, sl in enumerate(c16_slides):
                    f = sl["features"]
                    c = sl["coords"]
                    k = min(budget, len(f))
                    seed_d = stable_seed(SELECTOR_SEED, d, sl["slide_id"], "a")
                    src = f.to(device) if sel_name == "feature_kcenter" else f
                    spec = {"name": sel_name, "budget": k, "patch_size": sl["grid_step"]}
                    _, _, picked = select_instances(src, c, spec, seed_d, return_indices=True)
                    picked_cpu = picked.cpu()
                    assert len(picked_cpu) == k and picked_cpu.unique().numel() == k
                    bags_d.append(f[picked_cpu])
                    if sl["annotated"] and int((sl["tumor"] > 0).sum()) > 0:
                        hit = float((sl["tumor"][picked_cpu] > 0).any().item())
                        ret_all.append(hit)
                        if c16_macro[idx_sl]:
                            ret_macro.append(hit)
                        if c16_small[idx_sl]:
                            ret_micro.append(hit)
                draw_scores.append(infer_probs_batched(c16_models, bags_d, device, batch_size=32)[..., 1])
            pol_scores[pname] = np.stack(draw_scores, axis=1)  # [S, D, N]
            pol_lesion_ret[pname] = {
                "all_annotated_pos": float(100.0 * np.mean(ret_all)) if ret_all else float("nan"),
                "macro": float(100.0 * np.mean(ret_macro)) if ret_macro else float("nan"),
                "micro": float(100.0 * np.mean(ret_micro)) if ret_micro else float("nan"),
            }

        pol_m = {
            pname: eval_binary_bootstrap(sc.reshape(-1, len(c16_slides)), c16_labels, c16_small, c16_w)
            for pname, sc in pol_scores.items()
        }
        pol_ms = {
            pname: eval_binary_per_seed(sc, c16_labels, c16_small)
            for pname, sc in pol_scores.items()
        }

        contrasts_vs_disp = []
        contrasts_vs_full = []
        for pname in ("spatial_stratified", "spatial_equal_grid", "component_equal_stratified", "feature_kcenter"):
            cd = {
                "id": f"c16_b{budget}_{pname}_minus_dispersed", "policy": pname,
                **{k: summarize_contrast(pol_m[pname][k], pol_m["dispersed"][k], pol_ms[pname][k], pol_ms["dispersed"][k])
                   for k in C16_METRICS},
            }
            cf = {
                "id": f"c16_b{budget}_{pname}_minus_full", "policy": pname,
                **{k: summarize_contrast(pol_m[pname][k], m_c16_full[k], pol_ms[pname][k], ms_c16_full[k])
                   for k in C16_METRICS},
            }
            contrasts_vs_disp.append(cd)
            contrasts_vs_full.append(cf)
            print(f"[sec4b C16-{budget:3d}] {pname:26s} | AUROC={pol_m[pname]['auroc'][0]:5.2f} "
                  f"(vs disp={cd['auroc']['delta']:+6.2f}, p={cd['auroc']['p_boot']:.4f}) "
                  f"| MicroSens={pol_m[pname]['small_sens'][0]:5.2f} (vs disp={cd['small_sens']['delta']:+6.2f}) "
                  f"| MicroRet={pol_lesion_ret[pname]['micro']:5.1f}%", flush=True)

        for mk in ("auroc", "bacc", "sens", "spec", "small_sens", "ece", "brier"):
            apply_holm_to_family(contrasts_vs_disp, mk)
            apply_holm_to_family(contrasts_vs_full, mk)

        c16_budget_results[f"budget_{budget}"] = {
            "budget": budget,
            "policies": {
                pname: {
                    "metrics": {k: summarize_boot_dist(pol_m[pname][k], pol_ms[pname][k]) for k in C16_METRICS},
                    "lesion_retention_pct": pol_lesion_ret[pname],
                }
                for pname in STRATIFIED_POLICIES
            },
            "contrasts_vs_dispersed_holm": contrasts_vs_disp,
            "contrasts_vs_full_holm": contrasts_vs_full,
        }

    # -----------------------------------------------------------------------
    # 5. Save all JSON, CSV, and Markdown artifacts
    # -----------------------------------------------------------------------
    equal_strat_payload = {
        "protocol": {
            "seeds": list(SEEDS),
            "draws": DRAWS,
            "selector_seed": SELECTOR_SEED,
            "bootstrap_iterations": args.boot_iterations,
            "bootstrap_seed": BOOT_SEED,
            "p_value_method": "two_sided_centered_null_bootstrap",
            "multiple_testing": "holm_bonferroni_per_family",
        },
        "panda_untruncated_budget_128": {
            "full_untruncated": {k: summarize_boot_dist(m_full[k], ms_full[k]) for k in KEY_METRICS},
            "policies": {
                pname: {
                    "metrics": {k: summarize_boot_dist(panda_strat_metrics[pname][k], panda_strat_seed[pname][k])
                                for k in KEY_METRICS},
                    "mean_component_coverage_pct": 100.0 * panda_strat_cc_cov[pname],
                }
                for pname in STRATIFIED_POLICIES
            },
            "contrasts_vs_dispersed_holm": f4a_vs_disp,
            "contrasts_vs_full_holm": f4a_vs_full,
        },
        "camelyon16_round6": {
            "checkpoint_pattern": "artifacts/checkpoints/c16_valloss_reference_s{seed}/best.pt",
            "full_bag": {k: summarize_boot_dist(m_c16_full[k], ms_c16_full[k]) for k in C16_METRICS},
            **c16_budget_results,
        },
    }
    (out_dir / "equal_stratified_comparison.json").write_text(json.dumps(equal_strat_payload, indent=2) + "\n")

    summary_payload = {
        "protocol": {
            "dataset": "PANDA (test_0.csv, n=954; 497 Karolinska, 457 Radboud)",
            "checkpoints": "artifacts/checkpoints/panda_objective_full_s{seed}/best.pt (5-seed EMA ABMIL)",
            "seeds": list(SEEDS),
            "draws": DRAWS,
            "selector_seed": SELECTOR_SEED,
            "fixed_ref_seed": FIXED_REF_SEED,
            "bootstrap_iterations": args.boot_iterations,
            "bootstrap_seed": BOOT_SEED,
            "stratification": "data_provider x ISUP_label (12 strata)",
            "p_value_method": "two_sided_centered_null_bootstrap",
            "multiple_testing": "holm_bonferroni_per_family",
            "tissue_fraction_rules_T75_T90_T100": "unavailable (no tissue_fraction in PANDA H5 and no raw TIFFs on NAS)",
            "runtime_seconds": round(time.time() - t0, 1),
        },
        "section2_untruncated_and_pool_audit": baseline_audit,
        "section3_frontend_cleanup": {
            "rules": cleanup_results,
            "family_F2a_vs_full_holm": f2a_vs_full,
            "family_F2b_vs_matched_random_holm": f2b_vs_rand,
        },
        "section4a_bag_caps_and_10draw": {
            "caps": cap_results,
            "family_F3_holm": f3_contrasts,
        },
        "section4b_equal_stratified_ref": "equal_stratified_comparison.json",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2) + "\n")
    pd.DataFrame(per_slide_pred_cols).to_csv(out_dir / "per_slide_predictions.csv.gz", index=False)

    # Build flat rules_table.csv
    table_rows = []
    # Full baseline row
    table_rows.append({
        "group": "baseline", "id": "full_untruncated", "empty_bags": 0, "empty_pct": 0.0,
        "empty_karolinska": 0, "empty_radboud": 0, "loss_ge50_strict": 0, "ret_strict_pct": 100.0,
        "ret_fb_pct": 100.0,
        "qwk": m_full["qwk"][0], "qwk_d_full": 0.0, "qwk_p_boot": 1.0, "qwk_p_holm": 1.0,
        "qwk_d_rand": np.nan, "qwk_d_rand_p_holm": np.nan,
        "macro_auroc": m_full["macro_auroc"][0], "bacc": m_full["bacc"][0],
        "sens_hg": m_full["sens_hg"][0], "sens_hg_d_full": 0.0, "spec_hg": m_full["spec_hg"][0],
        "d_egrade": 0.0, "ece": m_full["ece"][0], "brier": m_full["brier"][0],
    })
    for arm_id, m_arm, cid in [
        ("ref512_fixed", m_ref_fix, "full_minus_ref512_fixed"),
        ("ref512_per_seed", m_ref_pseed, "full_minus_ref512_per_seed"),
    ]:
        table_rows.append({
            "group": "baseline", "id": arm_id, "empty_bags": 0, "empty_pct": 0.0,
            "empty_karolinska": 0, "empty_radboud": 0,
            "loss_ge50_strict": int((sizes > 1024).sum()),
            "ret_strict_pct": float(100.0 * (np.minimum(sizes, 512) / sizes).mean()),
            "ret_fb_pct": float(100.0 * (np.minimum(sizes, 512) / sizes).mean()),
            "qwk": m_arm["qwk"][0], "qwk_d_full": m_arm["qwk"][0] - m_full["qwk"][0],
            "qwk_p_boot": np.nan, "qwk_p_holm": np.nan, "qwk_d_rand": np.nan, "qwk_d_rand_p_holm": np.nan,
            "macro_auroc": m_arm["macro_auroc"][0], "bacc": m_arm["bacc"][0],
            "sens_hg": m_arm["sens_hg"][0], "sens_hg_d_full": m_arm["sens_hg"][0] - m_full["sens_hg"][0],
            "spec_hg": m_arm["spec_hg"][0], "d_egrade": m_arm["mean_egrade"][0] - m_full["mean_egrade"][0],
            "ece": m_arm["ece"][0], "brier": m_arm["brier"][0],
        })
    for rule in CLEANUP_RULES:
        rid = rule["id"]
        cr = cleanup_results[rid]
        ro, rk, rr = cr["retention"]["overall"], cr["retention"]["karolinska"], cr["retention"]["radboud"]
        vf, vr = cr["vs_full"], cr["vs_matched_random"]
        rm = cr["rule_metrics"]
        table_rows.append({
            "group": rule["category"], "id": rid,
            "empty_bags": ro["empty_bags_count"], "empty_pct": ro["empty_bags_pct"],
            "empty_karolinska": rk["empty_bags_count"], "empty_radboud": rr["empty_bags_count"],
            "loss_ge50_strict": ro["loss_ge50_strict_count"],
            "ret_strict_pct": ro["retained_tissue_strict_mean_pct"],
            "ret_fb_pct": ro["retained_tissue_fallback_mean_pct"],
            "qwk": rm["qwk"]["estimate"], "qwk_d_full": vf["qwk"]["delta"],
            "qwk_p_boot": vf["qwk"]["p_boot"], "qwk_p_holm": vf["qwk"]["p_holm"],
            "qwk_d_rand": vr["qwk"]["delta"], "qwk_d_rand_p_holm": vr["qwk"]["p_holm"],
            "macro_auroc": rm["macro_auroc"]["estimate"], "bacc": rm["bacc"]["estimate"],
            "sens_hg": rm["sens_hg"]["estimate"], "sens_hg_d_full": vf["sens_hg"]["delta"],
            "spec_hg": rm["spec_hg"]["estimate"], "d_egrade": vf["mean_egrade"]["delta"],
            "ece": rm["ece"]["estimate"], "brier": rm["brier"]["estimate"],
        })
    for cap in (512, 256, 128):
        cd = cap_results[f"cap{cap}"]
        for mode_label, mdict, vfull in [
            (f"cap{cap}_single", cd["single_draw"], cd["vs_full_single"]),
            (f"cap{cap}_10draw_mean", cd["ten_draw_prob_mean"], cd["vs_full_10draw_mean"]),
        ]:
            table_rows.append({
                "group": "bag_cap", "id": mode_label, "empty_bags": 0, "empty_pct": 0.0,
                "empty_karolinska": 0, "empty_radboud": 0,
                "loss_ge50_strict": int((sizes > 2 * cap).sum()),
                "ret_strict_pct": cd["mean_retained_pct"], "ret_fb_pct": cd["mean_retained_pct"],
                "qwk": mdict["qwk"]["estimate"], "qwk_d_full": vfull["qwk"]["delta"],
                "qwk_p_boot": vfull["qwk"]["p_boot"], "qwk_p_holm": vfull["qwk"]["p_holm"],
                "qwk_d_rand": np.nan, "qwk_d_rand_p_holm": np.nan,
                "macro_auroc": mdict["macro_auroc"]["estimate"], "bacc": mdict["bacc"]["estimate"],
                "sens_hg": mdict["sens_hg"]["estimate"], "sens_hg_d_full": vfull["sens_hg"]["delta"],
                "spec_hg": mdict["spec_hg"]["estimate"], "d_egrade": vfull["mean_egrade"]["delta"],
                "ece": mdict["ece"]["estimate"], "brier": mdict["brier"]["estimate"],
            })
    pd.DataFrame(table_rows).to_csv(out_dir / "rules_table.csv", index=False)

    # Concise auto-generated summary.md
    md_lines = [
        "# PANDA Core-Needle Biopsy Front-End Cleanup & Bag-Cap Audit",
        "",
        f"- Test cohort: n=954 (Karolinska 497, Radboud 457); 5-seed EMA ABMIL (`panda_objective_full_s*`); "
        f"stored Ref<=512 verification: {stored_pred_mismatches}/{stored_total} mismatches.",
        f"- Geometry: PANDA test median total tissue area = {slide_geometry['panda_test_954']['overall']['area_mm2_nom']['median']:.2f} mm^2 "
        f"(median {slide_geometry['panda_test_954']['overall']['patches']['median']:.0f} patches; "
        f"multi-CC={slide_geometry['panda_test_954']['overall']['multi_component_slides']}/954) vs "
        f"CAMELYON16 resection median = {slide_geometry['camelyon16_test_129_comparison']['area_mm2']['median']:.2f} mm^2.",
        "- Tissue-fraction rules (T75/T90/T100) and native CLAM `segmentTissue`: unavailable "
        "(no `tissue_fraction` in PANDA H5, no raw PANDA TIFFs in local feature cache).",
        "",
        "## Untruncated Full vs Ref<=512 Pool Audit",
        "| Arm | QWK | Macro-AUROC | BAcc | ISUP>=3 Sens | ISUP>=3 Spec | ECE | Brier |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_name, arm_d in baseline_audit["arms"].items():
        md_lines.append(
            f"| {arm_name} | {arm_d['qwk']['estimate']:.2f} | {arm_d['macro_auroc']['estimate']:.2f} | "
            f"{arm_d['bacc']['estimate']:.2f} | {arm_d['sens_hg']['estimate']:.2f} | "
            f"{arm_d['spec_hg']['estimate']:.2f} | {arm_d['ece']['estimate']:.2f} | {arm_d['brier']['estimate']:.4f} |"
        )
    md_lines += [
        "",
        "## Front-End Cleanup Rules (Fallback-to-Largest-CC on Empty; Strict Empty Count Shown)",
        "| Rule | Empty (K/R) | >=50% Loss | Strict Ret% | QWK | dQWK vs Full (p_holm) | dQWK vs Rand (p_holm) | HG-Sens (dFull) | dGrade | ECE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rule in CLEANUP_RULES:
        rid = rule["id"]
        cr = cleanup_results[rid]
        ro, rk, rr = cr["retention"]["overall"], cr["retention"]["karolinska"], cr["retention"]["radboud"]
        vf, vr = cr["vs_full"], cr["vs_matched_random"]
        rm = cr["rule_metrics"]
        md_lines.append(
            f"| {rid} | {ro['empty_bags_count']} ({rk['empty_bags_count']}/{rr['empty_bags_count']}) | "
            f"{ro['loss_ge50_strict_count']} | {ro['retained_tissue_strict_mean_pct']:.1f}% | "
            f"{rm['qwk']['estimate']:.2f} | {vf['qwk']['delta']:+.2f} ({vf['qwk']['p_holm']:.4f}) | "
            f"{vr['qwk']['delta']:+.2f} ({vr['qwk']['p_holm']:.4f}) | "
            f"{rm['sens_hg']['estimate']:.2f} ({vf['sens_hg']['delta']:+.2f}) | "
            f"{vf['mean_egrade']['delta']:+.3f} | {rm['ece']['estimate']:.2f} |"
        )
    (out_dir / "summary.md").write_text("\n".join(md_lines) + "\n")
    print(f"[done] All artifacts written to {out_dir} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
