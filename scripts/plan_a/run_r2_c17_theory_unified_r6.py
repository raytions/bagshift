#!/usr/bin/env python3
"""Unified Round-6 CAMELYON17 hypergeometric theory validation.

Reproduces and disambiguates Table S5 on the 25 Unified R6 C17 ABMIL reference
checkpoints (zero retraining; forward inference only) across:
  - 4 budgets b in {128, 512, 1000, 2048}
  - 5 draw counts K in {1, 2, 5, 10, 20} (20 independent WOR draws per slide/budget)
  - 5 LOCO folds x 5 seeds (3407, 2027, 17, 101, 911)

Explicitly separates three analytical regimes with strict leakage assertions:
  (i)  fold_isolated_out_of_center:
       For each outer fold c in {0..4}, estimates ALL parameters and negative
       score distributions strictly from fold c's own validation split (centers != c,
       zero slide overlap with center c test slides). Reports both 318-slide
       negative-weighted (and pooled-368) and 5-center equal-weight LOCO summaries,
       each over all 20 (b, K) grid points and the 16 K >= 2 grid points.
  (ii) conditional_k_extrapolation:
       Takes the target test cohort's K = 1 per-slide negative exceedance rates
       {r_j(b)} and mean probabilities {nu_bar_j(b)} as known single-draw inputs
       and predicts K-draw inflation across K in {2, 5, 10, 20}. Reports both
       all 20 grid points and the 16 strict extrapolation points (K >= 2, excluding
       the K = 1 identity point).
  (iii) full_anchored:
       Reproduces the full-bag-anchored Mean AUROC and Mean Sensitivity predictions
       (using each test positive slide's own full-bag probability as an upper-bound
       anchor, explicitly flagged in metadata).

Also cross-checks empirical test metrics against
``artifacts/results/plan_a/revision_t1t2/c17_unified_r6_full_alignment.json``
when present.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bagshift.panda.model import PandaMIL  # noqa: E402
from bagshift.policies import stable_seed  # noqa: E402
from bagshift.theory import (  # noqa: E402
    critical_hit_threshold,
    expected_k_draw_mean,
    goodness_of_fit,
    hypergeometric_hit_prob,
    k_draw_max_detection_prob,
    k_draw_mean_detection_prob,
    k_draw_mean_detection_prob_per_slide,
    max_fpr_inflation,
    noisy_or_aggregate,
    noisy_or_mean_field,
    noisy_or_per_draw_threshold,
    predict_k_draw_mean_auroc,
    predict_k_draw_mean_auroc_anchored,
    predict_k_draw_mean_auroc_closed_form,
)

SEEDS = (3407, 2027, 17, 101, 911)
BUDGETS = (128, 512, 1000, 2048)
K_VALUES = (1, 2, 5, 10, 20)
MAX_DRAWS = 20
SELECTOR_SEED = 2718
TAU = 0.5


def assert_fold_isolation(
    fold_center: int,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, int | list[int]]:
    """Verify strict slide-level and center-level isolation between fold val and test splits."""
    val_slides = set(val_df["slide_id"].astype(str))
    test_slides = set(test_df["slide_id"].astype(str))
    overlap = val_slides & test_slides
    if overlap:
        raise AssertionError(
            f"Fold {fold_center} val/test slide leakage detected: {len(overlap)} overlapping slides"
        )
    val_centers = sorted({int(c) for c in val_df["center"].unique()})
    test_centers = sorted({int(c) for c in test_df["center"].unique()})
    if int(fold_center) in val_centers:
        raise AssertionError(
            f"Fold {fold_center} center leakage detected: own center {fold_center} in val centers {val_centers}"
        )
    if test_centers != [int(fold_center)]:
        raise AssertionError(
            f"Fold {fold_center} test split centers mismatch: expected [{fold_center}], got {test_centers}"
        )
    return {
        "fold_center": int(fold_center),
        "n_val_slides": len(val_slides),
        "n_test_slides": len(test_slides),
        "val_centers": val_centers,
        "test_centers": test_centers,
        "slide_overlap": 0,
    }


def load_unified_r6_ref_models(
    ckpt_dir: Path,
    seeds: tuple[int, ...],
    device: torch.device,
) -> dict[int, dict[int, PandaMIL]]:
    """Load the 25 Unified R6 C17 ABMIL reference checkpoints (5 folds x 5 seeds)."""
    models_by_center: dict[int, dict[int, PandaMIL]] = {}
    for c in range(5):
        models_by_center[c] = {}
        for seed in seeds:
            ckpt_path = ckpt_dir / f"c17_unified_loco{c}_reference_s{seed}" / "best.pt"
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Missing Unified R6 checkpoint: {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model = PandaMIL(**ckpt["config"]["model"])
            model.load_state_dict(ckpt["model"])
            models_by_center[c][seed] = model.eval().to(device)
    return models_by_center


@torch.no_grad()
def predict_batch(model: PandaMIL, bags: list[torch.Tensor], device: torch.device) -> np.ndarray:
    """Fast batched forward for equal-length bags (list of [B_len, D] tensors on device)."""
    x = torch.stack(bags, dim=0)
    mask = torch.ones(x.shape[:2], dtype=torch.bool, device=device)
    _, logits, _ = model.encode(x, mask)
    return logits.softmax(dim=-1)[:, 1].float().cpu().numpy()


@torch.no_grad()
def predict_single_full(model: PandaMIL, x: torch.Tensor, device: torch.device) -> float:
    mask = torch.ones((1, len(x)), dtype=torch.bool, device=device)
    _, logits, _ = model.encode(x.unsqueeze(0), mask)
    return float(logits.softmax(dim=-1)[0, 1].item())


def score_slides_draws_and_full(
    frame: pd.DataFrame,
    feature_dir: Path,
    models_by_fold: dict[int, dict[int, PandaMIL]],
    fold_col: str,
    budgets: tuple[int, ...],
    n_draws: int,
    device: torch.device,
    keep_only_annotated_pos: bool = True,
    feature_cache: dict[str, tuple[torch.Tensor, torch.Tensor, bool]] | None = None,
) -> tuple[list[dict], dict[int, np.ndarray], dict[int, np.ndarray], np.ndarray]:
    """Score slides across all budgets (n_draws WOR draws) and full-bag reference.

    Returns:
      slides_meta: list of metadata dicts (length N)
      probs_by_b:  {b: ndarray [S, N, n_draws]}
      hits_by_b:   {b: ndarray [N, n_draws], bool}
      full_probs:  ndarray [S, N]
    """
    slides_meta: list[dict] = []
    probs_list: dict[int, list[np.ndarray]] = {b: [] for b in budgets}
    hits_list: dict[int, list[np.ndarray]] = {b: [] for b in budgets}
    full_list: list[np.ndarray] = []

    seed_order = list(SEEDS)
    for idx_row, row in enumerate(frame.itertuples(index=False)):
        sid = str(row.slide_id)
        label = int(row.label)
        fold_c = int(getattr(row, fold_col))
        true_center = int(getattr(row, "center", fold_c))
        stage = str(getattr(row, "stage", "negative")).lower()
        if stage in ("nan", "none", ""):
            stage = "negative" if label == 0 else "unknown"

        if feature_cache is not None and sid in feature_cache:
            feats, tumor, ann = feature_cache[sid]
        else:
            with h5py.File(io.BytesIO((feature_dir / f"{sid}.h5").read_bytes()), "r") as f:
                feats = torch.from_numpy(f["features"][:]).float()
                tumor = torch.from_numpy(f["tumor_fraction"][:]).float() > 0
                ann = bool(f.attrs.get("annotation_available", False))
            if feature_cache is not None:
                feature_cache[sid] = (feats, tumor, ann)

        n = int(len(feats))
        n_lesion = int(tumor.sum().item())
        if keep_only_annotated_pos and label == 1 and (not ann or n_lesion == 0):
            continue

        feats_gpu = feats.to(device)
        models = models_by_fold[fold_c]
        slides_meta.append(
            {
                "slide_id": sid,
                "label": label,
                "stage": stage,
                "center": true_center,
                "fold_center": fold_c,
                "patient": str(getattr(row, "patient", sid)),
                "n_patches": n,
                "n_lesion": n_lesion,
                "lesion_fraction": float(n_lesion / n),
            }
        )

        # Full-bag probabilities across seeds
        full_seed = np.array(
            [predict_single_full(models[seed], feats_gpu, device) for seed in seed_order],
            dtype=np.float64,
        )
        full_list.append(full_seed)

        for b in budgets:
            k_keep = min(b, n)
            bags = []
            hit_flags = np.zeros(n_draws, dtype=bool)
            for d in range(n_draws):
                rng = random.Random(stable_seed(SELECTOR_SEED, d, sid, f"e3_cap{b}"))
                picked = torch.tensor(sorted(rng.sample(range(n), k_keep)), dtype=torch.long)
                hit_flags[d] = bool(tumor[picked].any().item())
                bags.append(feats_gpu[picked.to(device)])
            hits_list[b].append(hit_flags)
            seed_probs = np.zeros((len(seed_order), n_draws), dtype=np.float64)
            for si, seed in enumerate(seed_order):
                seed_probs[si] = predict_batch(models[seed], bags, device)
            probs_list[b].append(seed_probs)

        if (idx_row + 1) % 100 == 0 or idx_row + 1 == len(frame):
            print(f"    scored {idx_row + 1}/{len(frame)} (kept {len(slides_meta)})", flush=True)

    probs_by_b = {b: np.stack(probs_list[b], axis=1) for b in budgets}
    hits_by_b = {b: np.stack(hits_list[b], axis=0) for b in budgets}
    full_probs = np.stack(full_list, axis=1)
    return slides_meta, probs_by_b, hits_by_b, full_probs


def estimate_dev_parameters(
    dev_meta: list[dict],
    dev_probs: dict[int, np.ndarray],
    dev_hits: dict[int, np.ndarray],
    tau: float = TAU,
) -> dict:
    """Estimate analytical parameters strictly from a validation split."""
    labels = np.array([m["label"] for m in dev_meta], dtype=int)
    pos_idx = np.flatnonzero(labels == 1)
    neg_idx = np.flatnonzero(labels == 0)

    params_by_b: dict[int, dict] = {}
    all_hit_scores, all_miss_scores, all_neg_scores = [], [], []
    for b in BUDGETS:
        p = dev_probs[b]  # [S, N, D]
        h = dev_hits[b]   # [N, D]
        p_pos = p[:, pos_idx, :]
        h_pos = np.broadcast_to(h[pos_idx, :][None, :, :], p_pos.shape)
        hit_scores = p_pos[h_pos]
        miss_scores = p_pos[~h_pos]
        neg_scores = p[:, neg_idx, :]  # [S, Q_dev, D]

        all_hit_scores.append(hit_scores)
        all_miss_scores.append(miss_scores)
        all_neg_scores.append(neg_scores.ravel())

        p_hit_b = float(hit_scores.mean()) if hit_scores.size else float("nan")
        p_miss_b = float(miss_scores.mean()) if miss_scores.size else float(neg_scores.mean())
        sens_hit_b = float((hit_scores >= tau).mean()) if hit_scores.size else float("nan")
        sens_miss_b = float((miss_scores >= tau).mean()) if miss_scores.size else float((neg_scores >= tau).mean())
        fpr1_b = float((neg_scores >= tau).mean())
        p_neg_mean_b = float(neg_scores.mean())
        if miss_scores.size > 0:
            neg_flat = neg_scores.ravel()
            miss_win = float(
                np.mean(
                    (miss_scores[:, None] > neg_flat[None, :])
                    + 0.5 * (miss_scores[:, None] == neg_flat[None, :])
                )
            )
        else:
            miss_win = 0.5
        params_by_b[b] = {
            "n_hit_draws": int(hit_scores.size),
            "n_miss_draws": int(miss_scores.size),
            "p_hit": p_hit_b,
            "p_miss": p_miss_b,
            "sens_hit": sens_hit_b,
            "sens_miss": sens_miss_b,
            "fpr_1": fpr1_b,
            "p_neg_mean": p_neg_mean_b,
            "auroc_miss_baseline": miss_win,
            "neg_scores_sample": neg_scores,  # [S, Q_dev, D], stripped before JSON
        }

    pooled_hit = np.concatenate(all_hit_scores)
    pooled_miss = np.concatenate(all_miss_scores)
    pooled_neg = np.concatenate(all_neg_scores)
    p_hit = float(pooled_hit.mean())
    p_miss = float(pooled_miss.mean()) if pooled_miss.size else float(pooled_neg.mean())
    sens_hit = float((pooled_hit >= tau).mean())
    sens_miss = float((pooled_miss >= tau).mean()) if pooled_miss.size else float((pooled_neg >= tau).mean())
    fpr_1 = float((pooled_neg >= tau).mean())
    p_neg_mean = float(pooled_neg.mean())
    if pooled_miss.size > 0:
        neg_sub = pooled_neg if pooled_neg.size <= 4000 else pooled_neg[:: max(1, pooled_neg.size // 4000)]
        miss_sub = pooled_miss if pooled_miss.size <= 4000 else pooled_miss[:: max(1, pooled_miss.size // 4000)]
        auroc_miss_base = float(
            np.mean(
                (miss_sub[:, None] > neg_sub[None, :])
                + 0.5 * (miss_sub[:, None] == neg_sub[None, :])
            )
        )
    else:
        auroc_miss_base = 0.5

    return {
        "n_dev_pos": int(len(pos_idx)),
        "n_dev_neg": int(len(neg_idx)),
        "pooled": {
            "p_hit": p_hit,
            "p_miss": p_miss,
            "q_star_tau05": critical_hit_threshold(tau, p_hit, p_miss),
            "sens_hit": sens_hit,
            "sens_miss": sens_miss,
            "fpr_1": fpr_1,
            "p_neg_mean": p_neg_mean,
            "auroc_miss_baseline": auroc_miss_base,
        },
        "by_budget": params_by_b,
    }


def _strip_dev_params(dev_params: dict) -> dict:
    return {
        "n_dev_pos": dev_params["n_dev_pos"],
        "n_dev_neg": dev_params["n_dev_neg"],
        "pooled": dev_params["pooled"],
        "by_budget": {
            str(b): {k: v for k, v in d.items() if k != "neg_scores_sample"}
            for b, d in dev_params["by_budget"].items()
        },
    }


def _eval_cells_subset(
    arr_snb: np.ndarray,
    labels: np.ndarray,
    small_in_pos: np.ndarray,
    sub_mask: np.ndarray | None = None,
    sup_mask: np.ndarray | None = None,
    tau: float = TAU,
) -> dict[str, float]:
    """Evaluate per-(seed, block) metrics and average across cells."""
    S, _, n_blocks = arr_snb.shape
    pos_mask = labels == 1
    neg_mask = labels == 0
    aurocs, sens_all, sens_small, sens_sub, sens_sup, fprs, p_negs = [], [], [], [], [], [], []
    for s in range(S):
        for blk in range(n_blocks):
            sc = arr_snb[s, :, blk]
            aurocs.append(100.0 * roc_auc_score(labels, sc))
            pos_sc = sc[pos_mask]
            neg_sc = sc[neg_mask]
            sens_all.append(100.0 * float((pos_sc >= tau).mean()))
            if small_in_pos.any():
                sens_small.append(100.0 * float((pos_sc[small_in_pos] >= tau).mean()))
            if sub_mask is not None and sub_mask.any():
                sens_sub.append(100.0 * float((pos_sc[sub_mask] >= tau).mean()))
            if sup_mask is not None and sup_mask.any():
                sens_sup.append(100.0 * float((pos_sc[sup_mask] >= tau).mean()))
            fprs.append(100.0 * float((neg_sc >= tau).mean()))
            p_negs.append(float(neg_sc.mean()))
    return {
        "auroc": float(np.mean(aurocs)),
        "sens": float(np.mean(sens_all)),
        "small_sens": float(np.mean(sens_small)) if sens_small else float("nan"),
        "sub_qstar_sens": float(np.mean(sens_sub)) if sens_sub else float("nan"),
        "sup_qstar_sens": float(np.mean(sens_sup)) if sens_sup else float("nan"),
        "fpr": float(np.mean(fprs)),
        "spec": float(100.0 - np.mean(fprs)),
        "mean_neg_prob": float(np.mean(p_negs)),
    }


def compute_dual_gof(
    grid_rows: list[dict],
    y_true_fn,
    y_pred_fn,
) -> dict[str, dict[str, float]]:
    """Compute goodness-of-fit on all 20 (b, K) points and 16 K >= 2 points."""
    yt_all = [float(y_true_fn(r)) for r in grid_rows]
    yp_all = [float(y_pred_fn(r)) for r in grid_rows]
    rows_k2 = [r for r in grid_rows if int(r["K"]) >= 2]
    yt_k2 = [float(y_true_fn(r)) for r in rows_k2]
    yp_k2 = [float(y_pred_fn(r)) for r in rows_k2]
    return {
        "all_20": goodness_of_fit(yt_all, yp_all),
        "k_ge_2_16": goodness_of_fit(yt_k2, yp_k2),
    }


def evaluate_unified_r6_c17_regimes(
    val_by_fold: dict[int, tuple[list[dict], dict[int, np.ndarray], dict[int, np.ndarray]]],
    test_by_fold: dict[int, tuple[list[dict], dict[int, np.ndarray], dict[int, np.ndarray], np.ndarray]],
) -> dict:
    """Compute all three regimes (fold-isolated, conditional K-extrapolation, full-anchored)."""
    # 1) Per-fold isolated dev parameters (STRICT: fold c val only, never merged!)
    dev_params_by_fold: dict[int, dict] = {}
    for c in range(5):
        v_meta, v_probs, v_hits = val_by_fold[c]
        dev_params_by_fold[c] = estimate_dev_parameters(v_meta, v_probs, v_hits)

    # Also compute legacy pooled-val dev_params strictly for exact cross-check against Table S5 alignment JSON
    pooled_val_meta = [m for c in range(5) for m in val_by_fold[c][0]]
    pooled_val_probs = {b: np.concatenate([val_by_fold[c][1][b] for c in range(5)], axis=1) for b in BUDGETS}
    pooled_val_hits = {b: np.concatenate([val_by_fold[c][2][b] for c in range(5)], axis=0) for b in BUDGETS}
    dev_params_pooled_legacy = estimate_dev_parameters(pooled_val_meta, pooled_val_probs, pooled_val_hits)

    # Assemble pooled test cohort (50 XML pos + 318 neg = 368 slides) in fold order
    pooled_test_meta = [m for c in range(5) for m in test_by_fold[c][0]]
    pooled_test_probs = {b: np.concatenate([test_by_fold[c][1][b] for c in range(5)], axis=1) for b in BUDGETS}
    pooled_test_hits = {b: np.concatenate([test_by_fold[c][2][b] for c in range(5)], axis=0) for b in BUDGETS}
    pooled_test_full = np.concatenate([test_by_fold[c][3] for c in range(5)], axis=1)  # [S, 368]

    labels_all = np.array([m["label"] for m in pooled_test_meta], dtype=int)
    stages_all = np.array([m["stage"] for m in pooled_test_meta])
    pos_mask_all = labels_all == 1
    neg_mask_all = labels_all == 0
    small_in_pos_all = np.isin(stages_all[pos_mask_all], ["micro", "itc"])
    n_pos_all = np.array([m["n_patches"] for m in pooled_test_meta if m["label"] == 1], dtype=np.int64)
    l_pos_all = np.array([m["n_lesion"] for m in pooled_test_meta if m["label"] == 1], dtype=np.int64)
    full_pos_mean_all = pooled_test_full[:, pos_mask_all].mean(axis=0)  # [50]

    # Precompute per-fold test metadata/arrays
    fold_test_info: dict[int, dict] = {}
    for c in range(5):
        t_meta, t_probs, t_hits, t_full = test_by_fold[c]
        y_c = np.array([m["label"] for m in t_meta], dtype=int)
        st_c = np.array([m["stage"] for m in t_meta])
        pm_c = y_c == 1
        nm_c = y_c == 0
        fold_test_info[c] = {
            "meta": t_meta,
            "probs": t_probs,
            "hits": t_hits,
            "full": t_full,
            "labels": y_c,
            "pos_mask": pm_c,
            "neg_mask": nm_c,
            "small_in_pos": np.isin(st_c[pm_c], ["micro", "itc"]),
            "n_pos_arr": np.array([m["n_patches"] for m in t_meta if m["label"] == 1], dtype=np.int64),
            "l_pos_arr": np.array([m["n_lesion"] for m in t_meta if m["label"] == 1], dtype=np.int64),
            "full_pos_mean": t_full[:, pm_c].mean(axis=0),
            "n_pos": int(pm_c.sum()),
            "n_neg": int(nm_c.sum()),
        }

    total_test_neg = sum(fold_test_info[c]["n_neg"] for c in range(5))
    total_test_pos = sum(fold_test_info[c]["n_pos"] for c in range(5))
    assert total_test_neg == int(neg_mask_all.sum()) == 318
    assert total_test_pos == int(pos_mask_all.sum()) == 50

    q_star_pooled = dev_params_pooled_legacy["pooled"]["q_star_tau05"]
    p_hit_pooled = dev_params_pooled_legacy["pooled"]["p_hit"]
    p_miss_pooled = dev_params_pooled_legacy["pooled"]["p_miss"]
    sens_hit_pooled = dev_params_pooled_legacy["pooled"]["sens_hit"]
    sens_miss_pooled = dev_params_pooled_legacy["pooled"]["sens_miss"]
    miss_win_pooled = dev_params_pooled_legacy["pooled"]["auroc_miss_baseline"]

    grid_rows: list[dict] = []
    paradox_rows: list[dict] = []
    slide_score_fits: list[dict] = []

    for b in BUDGETS:
        q_pos_all = hypergeometric_hit_prob(n_pos_all, l_pos_all, b)
        emp_hit_rate = pooled_test_hits[b][pos_mask_all].mean(axis=1)
        p_raw_all = pooled_test_probs[b]  # [S, 368, 20]
        S, N, D = p_raw_all.shape

        emp_pos_mean = p_raw_all[:, pos_mask_all, :].mean(axis=(0, 2))
        pred_pos_mean = expected_k_draw_mean(q_pos_all, p_hit_pooled, p_miss_pooled)
        slide_score_fits.append(
            {
                "budget": int(b),
                "mean_q": float(q_pos_all.mean()),
                "mean_empirical_hit_rate": float(emp_hit_rate.mean()),
                "hit_rate_fit": goodness_of_fit(emp_hit_rate, q_pos_all),
                "score_fit": goodness_of_fit(emp_pos_mean, pred_pos_mean),
                "n_subthreshold_slides": int((q_pos_all < q_star_pooled).sum()),
                "frac_subthreshold_slides": float((q_pos_all < q_star_pooled).mean()),
            }
        )

        # Conditional K-extrapolation inputs: target test K=1 per-slide negative stats
        test_neg_raw_all = p_raw_all[:, neg_mask_all, :]  # [S, 318, 20]
        emp_fpr1_test = float((test_neg_raw_all >= TAU).mean())
        emp_fpr1_per_slide = (test_neg_raw_all >= TAU).mean(axis=2)  # [S, 318]
        emp_pneg_mean_test = float(test_neg_raw_all.mean())
        emp_pneg_per_slide = test_neg_raw_all.mean(axis=2)  # [S, 318]

        # Fold-isolated val K=1 per-slide negative stats for each fold c
        val_neg_stats_by_fold: dict[int, dict] = {}
        for c in range(5):
            v_neg_raw = dev_params_by_fold[c]["by_budget"][b]["neg_scores_sample"]  # [S, Q_val_c, 20]
            val_neg_stats_by_fold[c] = {
                "raw": v_neg_raw,
                "r_per_slide": (v_neg_raw >= TAU).mean(axis=2),  # [S, Q_val_c]
                "nu_per_slide": v_neg_raw.mean(axis=2),          # [S, Q_val_c]
                "fpr1_homog": float((v_neg_raw >= TAU).mean()),
                "pneg_homog": float(v_neg_raw.mean()),
            }

        dev_neg_raw_pooled = dev_params_pooled_legacy["by_budget"][b]["neg_scores_sample"]
        sub_mask_all = q_pos_all < q_star_pooled
        sup_mask_all = ~sub_mask_all

        for k in K_VALUES:
            n_blocks = D // k
            # Pooled-368 empirical metrics (exact Table S5 denominator)
            blocks_all = p_raw_all[:, :, : n_blocks * k].reshape(S, N, n_blocks, k)
            emp_mean_all = _eval_cells_subset(
                blocks_all.mean(axis=-1), labels_all, small_in_pos_all, sub_mask_all, sup_mask_all
            )
            emp_max_all = _eval_cells_subset(
                blocks_all.max(axis=-1), labels_all, small_in_pos_all, sub_mask_all, sup_mask_all
            )
            emp_or_all = _eval_cells_subset(
                noisy_or_aggregate(blocks_all, axis=-1), labels_all, small_in_pos_all, sub_mask_all, sup_mask_all
            )

            # Per-fold empirical & fold-isolated out-of-center predictions
            fold_emp_mean, fold_emp_max, fold_emp_or = [], [], []
            fold_pred_max_fpr_het = []
            fold_pred_max_fpr_hom = []
            fold_pred_or_neg_het = []
            fold_pred_or_neg_hom = []
            fold_pred_or_fpr = []
            fold_pred_auroc_dev = []
            fold_pred_auroc_dev_raw = []
            fold_pred_auroc_anchored = []
            fold_pred_sens_dev = []
            fold_pred_sens_anchored = []
            neg_weights = []
            pos_weights = []
            p_crit = noisy_or_per_draw_threshold(TAU, k)

            for c in range(5):
                fi = fold_test_info[c]
                dp = dev_params_by_fold[c]["pooled"]
                vns = val_neg_stats_by_fold[c]
                neg_weights.append(fi["n_neg"] / float(total_test_neg))
                pos_weights.append(fi["n_pos"] / float(total_test_pos))

                # Per-fold empirical
                p_c = fi["probs"][b]  # [S, N_c, 20]
                bl_c = p_c[:, :, : n_blocks * k].reshape(S, p_c.shape[1], n_blocks, k)
                q_c = hypergeometric_hit_prob(fi["n_pos_arr"], fi["l_pos_arr"], b)
                sub_c = q_c < dp["q_star_tau05"]
                fold_emp_mean.append(
                    _eval_cells_subset(bl_c.mean(axis=-1), fi["labels"], fi["small_in_pos"], sub_c, ~sub_c)
                )
                fold_emp_max.append(
                    _eval_cells_subset(bl_c.max(axis=-1), fi["labels"], fi["small_in_pos"], sub_c, ~sub_c)
                )
                fold_emp_or.append(
                    _eval_cells_subset(
                        noisy_or_aggregate(bl_c, axis=-1), fi["labels"], fi["small_in_pos"], sub_c, ~sub_c
                    )
                )

                # Fold-isolated out-of-center predictions (STRICTLY from fold c's own val split)
                fold_pred_max_fpr_het.append(100.0 * float(max_fpr_inflation(vns["r_per_slide"], k).mean()))
                fold_pred_max_fpr_hom.append(100.0 * float(max_fpr_inflation(vns["fpr1_homog"], k)))
                fold_pred_or_neg_het.append(float(noisy_or_mean_field(vns["nu_per_slide"], k).mean()))
                fold_pred_or_neg_hom.append(float(noisy_or_mean_field(vns["pneg_homog"], k)))
                fold_pred_or_fpr.append(100.0 * float((vns["nu_per_slide"] >= p_crit).mean()))

                v_neg_k = vns["raw"][:, :, : n_blocks * k].reshape(S, -1, n_blocks, k).mean(axis=-1).ravel()
                fold_pred_auroc_dev.append(
                    100.0
                    * predict_k_draw_mean_auroc(
                        q_c,
                        k,
                        dp["p_hit"],
                        dp["p_miss"],
                        v_neg_k,
                        auroc_miss_baseline=dp["auroc_miss_baseline"],
                    )
                )
                fold_pred_auroc_dev_raw.append(
                    100.0 * predict_k_draw_mean_auroc(q_c, k, dp["p_hit"], dp["p_miss"], v_neg_k, None)
                )
                fold_pred_auroc_anchored.append(
                    100.0
                    * predict_k_draw_mean_auroc_anchored(
                        q_c, fi["full_pos_mean"], k, dp["p_miss"], v_neg_k
                    )
                )
                fold_pred_sens_dev.append(
                    100.0 * float(k_draw_mean_detection_prob(q_c, k, dp["p_hit"], dp["p_miss"], tau=TAU).mean())
                )
                fold_pred_sens_anchored.append(
                    100.0
                    * float(
                        k_draw_mean_detection_prob_per_slide(
                            q_c, fi["full_pos_mean"], k, dp["p_miss"], tau=TAU
                        ).mean()
                    )
                )

            w_neg = np.array(neg_weights, dtype=np.float64)
            w_pos = np.array(pos_weights, dtype=np.float64)

            emp_loco5 = {
                "mean_auroc": float(np.mean([d["auroc"] for d in fold_emp_mean])),
                "mean_sens": float(np.mean([d["sens"] for d in fold_emp_mean])),
                "max_fpr": float(np.mean([d["fpr"] for d in fold_emp_max])),
                "noisy_or_mean_neg": float(np.mean([d["mean_neg_prob"] for d in fold_emp_or])),
                "noisy_or_fpr": float(np.mean([d["fpr"] for d in fold_emp_or])),
            }

            # Regime (i): Fold-isolated out-of-center predictions
            fold_isolated_pred = {
                # 318-slide negative-count weighted (and 50-pos weighted = equal 10/50)
                "weighted_318": {
                    "max_fpr_heterogeneous": float(np.dot(w_neg, fold_pred_max_fpr_het)),
                    "max_fpr_homogeneous": float(np.dot(w_neg, fold_pred_max_fpr_hom)),
                    "noisy_or_mean_neg_heterogeneous": float(np.dot(w_neg, fold_pred_or_neg_het)),
                    "noisy_or_mean_neg_homogeneous": float(np.dot(w_neg, fold_pred_or_neg_hom)),
                    "noisy_or_fpr_meanfield": float(np.dot(w_neg, fold_pred_or_fpr)),
                    "mean_auroc_dev": float(np.dot(w_pos, fold_pred_auroc_dev)),
                    "mean_auroc_dev_unadjusted_miss": float(np.dot(w_pos, fold_pred_auroc_dev_raw)),
                    "mean_sens_dev": float(np.dot(w_pos, fold_pred_sens_dev)),
                },
                # 5-center equal-weight LOCO mean
                "loco_5center": {
                    "max_fpr_heterogeneous": float(np.mean(fold_pred_max_fpr_het)),
                    "max_fpr_homogeneous": float(np.mean(fold_pred_max_fpr_hom)),
                    "noisy_or_mean_neg_heterogeneous": float(np.mean(fold_pred_or_neg_het)),
                    "noisy_or_mean_neg_homogeneous": float(np.mean(fold_pred_or_neg_hom)),
                    "noisy_or_fpr_meanfield": float(np.mean(fold_pred_or_fpr)),
                    "mean_auroc_dev": float(np.mean(fold_pred_auroc_dev)),
                    "mean_auroc_dev_unadjusted_miss": float(np.mean(fold_pred_auroc_dev_raw)),
                    "mean_sens_dev": float(np.mean(fold_pred_sens_dev)),
                },
                "per_fold": {
                    str(c): {
                        "emp_mean_auroc": fold_emp_mean[c]["auroc"],
                        "pred_mean_auroc_dev": fold_pred_auroc_dev[c],
                        "emp_max_fpr": fold_emp_max[c]["fpr"],
                        "pred_max_fpr_het": fold_pred_max_fpr_het[c],
                        "emp_or_neg": fold_emp_or[c]["mean_neg_prob"],
                        "pred_or_neg_het": fold_pred_or_neg_het[c],
                        "emp_or_fpr": fold_emp_or[c]["fpr"],
                        "pred_or_fpr": fold_pred_or_fpr[c],
                    }
                    for c in range(5)
                },
            }

            # Regime (ii): Conditional K-extrapolation from target test K=1 negative stats
            cond_k_pred = {
                "max_fpr_heterogeneous_exact": 100.0 * float(max_fpr_inflation(emp_fpr1_per_slide, k).mean()),
                "max_fpr_homogeneous_bound": 100.0 * float(max_fpr_inflation(emp_fpr1_test, k)),
                "noisy_or_mean_neg_hetero": float(noisy_or_mean_field(emp_pneg_per_slide, k).mean()),
                "noisy_or_mean_neg_homog": float(noisy_or_mean_field(emp_pneg_mean_test, k)),
                "noisy_or_per_draw_crit_p": float(p_crit),
                "noisy_or_fpr_meanfield_threshold": 100.0 * float((emp_pneg_per_slide >= p_crit).mean()),
            }

            # Regime (iii): Full-bag-anchored (plus pooled-val alignment check)
            dev_neg_blocks_pooled = (
                dev_neg_raw_pooled[:, :, : n_blocks * k].reshape(S, -1, n_blocks, k).mean(axis=-1).ravel()
            )
            pred_auroc_zero_param = 100.0 * predict_k_draw_mean_auroc_closed_form(q_pos_all, k)
            pred_auroc_dev_pooled = 100.0 * predict_k_draw_mean_auroc(
                q_pos_all, k, p_hit_pooled, p_miss_pooled, dev_neg_blocks_pooled, auroc_miss_baseline=miss_win_pooled
            )
            pred_auroc_anchored_pooled = 100.0 * predict_k_draw_mean_auroc_anchored(
                q_pos_all, full_pos_mean_all, k, p_miss_pooled, dev_neg_blocks_pooled
            )
            det_probs_pooled = k_draw_mean_detection_prob(q_pos_all, k, p_hit_pooled, p_miss_pooled, tau=TAU)
            det_probs_anchored = k_draw_mean_detection_prob_per_slide(
                q_pos_all, full_pos_mean_all, k, p_miss_pooled, tau=TAU
            )
            full_anchored_pred = {
                "mean_auroc_fullbag_anchored_pooled_devneg": float(pred_auroc_anchored_pooled),
                "mean_auroc_fullbag_anchored_fold_isolated_devneg": float(np.mean(fold_pred_auroc_anchored)),
                "mean_sens_fullbag_anchored_pooled_pmiss": 100.0 * float(det_probs_anchored.mean()),
                "mean_sens_fullbag_anchored_fold_isolated_pmiss": float(np.mean(fold_pred_sens_anchored)),
                "mean_auroc_dev_pooled_legacy": float(pred_auroc_dev_pooled),
                "mean_auroc_zero_param": float(pred_auroc_zero_param),
                "mean_sens_dev_pooled_legacy": 100.0 * float(det_probs_pooled.mean()),
                "mean_sub_qstar_sens_dev_pooled": 100.0 * float(det_probs_pooled[sub_mask_all].mean())
                if sub_mask_all.any()
                else float("nan"),
                "max_sens_dev_pooled": 100.0
                * float(k_draw_max_detection_prob(q_pos_all, k, sens_hit_pooled, sens_miss_pooled).mean()),
            }

            grid_rows.append(
                {
                    "budget": int(b),
                    "K": int(k),
                    "empirical_pooled_368": {
                        "mean": emp_mean_all,
                        "max": emp_max_all,
                        "noisy_or": emp_or_all,
                    },
                    "empirical_loco_5center": emp_loco5,
                    "regime_i_fold_isolated_out_of_center": fold_isolated_pred,
                    "regime_ii_conditional_k_extrapolation": cond_k_pred,
                    "regime_iii_full_anchored": full_anchored_pred,
                }
            )

        # Corollary 2 paradox summary at budget b
        row_k1 = [r for r in grid_rows if r["budget"] == b and r["K"] == 1][0]
        row_k10 = [r for r in grid_rows if r["budget"] == b and r["K"] == 10][0]
        row_k20 = [r for r in grid_rows if r["budget"] == b and r["K"] == 20][0]
        paradox_rows.append(
            {
                "budget": int(b),
                "q_star": float(q_star_pooled),
                "n_subthreshold": int(sub_mask_all.sum()),
                "n_superthreshold": int(sup_mask_all.sum()),
                "sub_empirical_sens_K1": row_k1["empirical_pooled_368"]["mean"]["sub_qstar_sens"],
                "sub_empirical_sens_K10": row_k10["empirical_pooled_368"]["mean"]["sub_qstar_sens"],
                "sub_empirical_sens_K20": row_k20["empirical_pooled_368"]["mean"]["sub_qstar_sens"],
                "sub_predicted_sens_K1": row_k1["regime_iii_full_anchored"]["mean_sub_qstar_sens_dev_pooled"],
                "sub_predicted_sens_K10": row_k10["regime_iii_full_anchored"]["mean_sub_qstar_sens_dev_pooled"],
                "sub_predicted_sens_K20": row_k20["regime_iii_full_anchored"]["mean_sub_qstar_sens_dev_pooled"],
                "overall_auroc_K1": row_k1["empirical_pooled_368"]["mean"]["auroc"],
                "overall_auroc_K10": row_k10["empirical_pooled_368"]["mean"]["auroc"],
                "overall_auroc_K20": row_k20["empirical_pooled_368"]["mean"]["auroc"],
            }
        )

    # Goodness-of-fit summaries for all three regimes (both all_20 and k_ge_2_16)
    gof_regime_i = {
        "description": (
            "Strict fold-isolated out-of-center predictions: for each outer fold c in {0..4}, "
            "all parameters and negative score distributions are estimated solely from fold c's "
            "validation split (centers != c, zero slide overlap with center c test slides)."
        ),
        "weighted_318_vs_pooled_empirical": {
            "max_fpr_heterogeneous": compute_dual_gof(
                grid_rows,
                lambda r: r["empirical_pooled_368"]["max"]["fpr"],
                lambda r: r["regime_i_fold_isolated_out_of_center"]["weighted_318"]["max_fpr_heterogeneous"],
            ),
            "max_fpr_homogeneous": compute_dual_gof(
                grid_rows,
                lambda r: r["empirical_pooled_368"]["max"]["fpr"],
                lambda r: r["regime_i_fold_isolated_out_of_center"]["weighted_318"]["max_fpr_homogeneous"],
            ),
            "noisy_or_mean_neg_heterogeneous": compute_dual_gof(
                grid_rows,
                lambda r: r["empirical_pooled_368"]["noisy_or"]["mean_neg_prob"],
                lambda r: r["regime_i_fold_isolated_out_of_center"]["weighted_318"]["noisy_or_mean_neg_heterogeneous"],
            ),
            "noisy_or_fpr_meanfield": compute_dual_gof(
                grid_rows,
                lambda r: r["empirical_pooled_368"]["noisy_or"]["fpr"],
                lambda r: r["regime_i_fold_isolated_out_of_center"]["weighted_318"]["noisy_or_fpr_meanfield"],
            ),
            "mean_auroc_fold_isolated_dev": compute_dual_gof(
                grid_rows,
                lambda r: r["empirical_pooled_368"]["mean"]["auroc"],
                lambda r: r["regime_i_fold_isolated_out_of_center"]["weighted_318"]["mean_auroc_dev"],
            ),
            "mean_sens_fold_isolated_dev": compute_dual_gof(
                grid_rows,
                lambda r: r["empirical_pooled_368"]["mean"]["sens"],
                lambda r: r["regime_i_fold_isolated_out_of_center"]["weighted_318"]["mean_sens_dev"],
            ),
        },
        "loco_5center_vs_loco_5center_empirical": {
            "max_fpr_heterogeneous": compute_dual_gof(
                grid_rows,
                lambda r: r["empirical_loco_5center"]["max_fpr"],
                lambda r: r["regime_i_fold_isolated_out_of_center"]["loco_5center"]["max_fpr_heterogeneous"],
            ),
            "noisy_or_mean_neg_heterogeneous": compute_dual_gof(
                grid_rows,
                lambda r: r["empirical_loco_5center"]["noisy_or_mean_neg"],
                lambda r: r["regime_i_fold_isolated_out_of_center"]["loco_5center"]["noisy_or_mean_neg_heterogeneous"],
            ),
            "noisy_or_fpr_meanfield": compute_dual_gof(
                grid_rows,
                lambda r: r["empirical_loco_5center"]["noisy_or_fpr"],
                lambda r: r["regime_i_fold_isolated_out_of_center"]["loco_5center"]["noisy_or_fpr_meanfield"],
            ),
            "mean_auroc_fold_isolated_dev": compute_dual_gof(
                grid_rows,
                lambda r: r["empirical_loco_5center"]["mean_auroc"],
                lambda r: r["regime_i_fold_isolated_out_of_center"]["loco_5center"]["mean_auroc_dev"],
            ),
            "mean_sens_fold_isolated_dev": compute_dual_gof(
                grid_rows,
                lambda r: r["empirical_loco_5center"]["mean_sens"],
                lambda r: r["regime_i_fold_isolated_out_of_center"]["loco_5center"]["mean_sens_dev"],
            ),
        },
    }

    gof_regime_ii = {
        "description": (
            "Conditional K-extrapolation: uses target test cohort K=1 single-draw per-slide "
            "negative exceedance rates {r_j(b)} and mean probabilities {nu_bar_j(b)} as known "
            "inputs to extrapolate K-draw inflation across K in {2, 5, 10, 20}. Reports both "
            "all 20 grid points and the 16 strict extrapolation points (K >= 2, excluding K = 1 identity)."
        ),
        "max_fpr_heterogeneous": compute_dual_gof(
            grid_rows,
            lambda r: r["empirical_pooled_368"]["max"]["fpr"],
            lambda r: r["regime_ii_conditional_k_extrapolation"]["max_fpr_heterogeneous_exact"],
        ),
        "max_fpr_homogeneous_bound": compute_dual_gof(
            grid_rows,
            lambda r: r["empirical_pooled_368"]["max"]["fpr"],
            lambda r: r["regime_ii_conditional_k_extrapolation"]["max_fpr_homogeneous_bound"],
        ),
        "noisy_or_mean_neg_heterogeneous": compute_dual_gof(
            grid_rows,
            lambda r: r["empirical_pooled_368"]["noisy_or"]["mean_neg_prob"],
            lambda r: r["regime_ii_conditional_k_extrapolation"]["noisy_or_mean_neg_hetero"],
        ),
        "noisy_or_fpr_meanfield": compute_dual_gof(
            grid_rows,
            lambda r: r["empirical_pooled_368"]["noisy_or"]["fpr"],
            lambda r: r["regime_ii_conditional_k_extrapolation"]["noisy_or_fpr_meanfield_threshold"],
        ),
    }

    gof_regime_iii = {
        "description": (
            "Full-bag-anchored upper-bound ceiling diagnostic: uses each test positive slide's own "
            "full-bag predicted probability as its hit-state anchor to separate subsampling loss "
            "from full-bag model error (not an out-of-sample forecast)."
        ),
        "uses_test_positive_fullbag_anchor": True,
        "mean_auroc_fullbag_anchored_pooled_devneg": compute_dual_gof(
            grid_rows,
            lambda r: r["empirical_pooled_368"]["mean"]["auroc"],
            lambda r: r["regime_iii_full_anchored"]["mean_auroc_fullbag_anchored_pooled_devneg"],
        ),
        "mean_auroc_fullbag_anchored_fold_isolated_devneg": compute_dual_gof(
            grid_rows,
            lambda r: r["empirical_loco_5center"]["mean_auroc"],
            lambda r: r["regime_iii_full_anchored"]["mean_auroc_fullbag_anchored_fold_isolated_devneg"],
        ),
        "mean_sens_fullbag_anchored_pooled_pmiss": compute_dual_gof(
            grid_rows,
            lambda r: r["empirical_pooled_368"]["mean"]["sens"],
            lambda r: r["regime_iii_full_anchored"]["mean_sens_fullbag_anchored_pooled_pmiss"],
        ),
        "mean_sens_fullbag_anchored_fold_isolated_pmiss": compute_dual_gof(
            grid_rows,
            lambda r: r["empirical_loco_5center"]["mean_sens"],
            lambda r: r["regime_iii_full_anchored"]["mean_sens_fullbag_anchored_fold_isolated_pmiss"],
        ),
        "legacy_pooled_dev_reference": {
            "mean_auroc_dev_calibrated": compute_dual_gof(
                grid_rows,
                lambda r: r["empirical_pooled_368"]["mean"]["auroc"],
                lambda r: r["regime_iii_full_anchored"]["mean_auroc_dev_pooled_legacy"],
            ),
            "mean_auroc_zero_param": compute_dual_gof(
                grid_rows,
                lambda r: r["empirical_pooled_368"]["mean"]["auroc"],
                lambda r: r["regime_iii_full_anchored"]["mean_auroc_zero_param"],
            ),
            "mean_sens": compute_dual_gof(
                grid_rows,
                lambda r: r["empirical_pooled_368"]["mean"]["sens"],
                lambda r: r["regime_iii_full_anchored"]["mean_sens_dev_pooled_legacy"],
            ),
        },
    }

    return {
        "n_test_pos": int(total_test_pos),
        "n_test_neg": int(total_test_neg),
        "per_fold_counts": {
            str(c): {
                "n_val_pos": dev_params_by_fold[c]["n_dev_pos"],
                "n_val_neg": dev_params_by_fold[c]["n_dev_neg"],
                "n_test_pos": fold_test_info[c]["n_pos"],
                "n_test_neg": fold_test_info[c]["n_neg"],
            }
            for c in range(5)
        },
        "dev_parameters_by_fold": {str(c): _strip_dev_params(dev_params_by_fold[c]) for c in range(5)},
        "dev_parameters_pooled_legacy": _strip_dev_params(dev_params_pooled_legacy),
        "regime_i_fold_isolated_out_of_center": gof_regime_i,
        "regime_ii_conditional_k_extrapolation": gof_regime_ii,
        "regime_iii_full_anchored": gof_regime_iii,
        "corollary2_paradox_summary": paradox_rows,
        "slide_level_score_fits": slide_score_fits,
        "grid": grid_rows,
    }


def cross_check_against_alignment(res: dict, alignment_json: Path) -> dict:
    """Verify exact numerical consistency against c17_unified_r6_full_alignment.json."""
    if not alignment_json.exists():
        return {"checked": False, "reason": f"Alignment file not found: {alignment_json}"}
    ref = json.loads(alignment_json.read_text(encoding="utf-8"))["table_s5_hypergeometric_c17"]
    checks: dict[str, dict[str, float | bool]] = {}

    # Check key b=512 grid empirical values
    grid_by_bk = {(r["budget"], r["K"]): r for r in res["grid"]}
    for ref_row in ref.get("grid_b512", []):
        bk = (int(ref_row["budget"]), int(ref_row["K"]))
        cur = grid_by_bk[bk]
        for label, cur_v, ref_v in [
            (f"b{bk[0]}_K{bk[1]}_emp_max_fpr", cur["empirical_pooled_368"]["max"]["fpr"], ref_row["empirical_max"]["fpr"]),
            (f"b{bk[0]}_K{bk[1]}_emp_or_neg", cur["empirical_pooled_368"]["noisy_or"]["mean_neg_prob"], ref_row["empirical_noisy_or"]["mean_neg_prob"]),
            (f"b{bk[0]}_K{bk[1]}_emp_or_fpr", cur["empirical_pooled_368"]["noisy_or"]["fpr"], ref_row["empirical_noisy_or"]["fpr"]),
            (f"b{bk[0]}_K{bk[1]}_emp_mean_auroc", cur["empirical_pooled_368"]["mean"]["auroc"], ref_row["empirical_mean"]["auroc"]),
            (f"b{bk[0]}_K{bk[1]}_cond_max_fpr", cur["regime_ii_conditional_k_extrapolation"]["max_fpr_heterogeneous_exact"], ref_row["predicted"]["max_fpr_heterogeneous_exact"]),
        ]:
            diff = abs(float(cur_v) - float(ref_v))
            checks[label] = {"new": float(cur_v), "ref": float(ref_v), "abs_diff": diff, "pass": diff < 1e-4}

    # Check global GoF alignment for conditional K-extrapolation and full-anchored
    ref_gof = ref["goodness_of_fit"]
    for label, cur_v, ref_v in [
        ("cond_max_fpr_r2", res["regime_ii_conditional_k_extrapolation"]["max_fpr_heterogeneous"]["all_20"]["r2"], ref_gof["max_fpr_heterogeneous"]["r2"]),
        ("cond_or_neg_r2", res["regime_ii_conditional_k_extrapolation"]["noisy_or_mean_neg_heterogeneous"]["all_20"]["r2"], ref_gof["noisy_or_mean_neg_heterogeneous"]["r2"]),
        ("cond_or_fpr_r2", res["regime_ii_conditional_k_extrapolation"]["noisy_or_fpr_meanfield"]["all_20"]["r2"], ref_gof["noisy_or_fpr_meanfield"]["r2"]),
        ("full_anchored_auroc_r", res["regime_iii_full_anchored"]["mean_auroc_fullbag_anchored_pooled_devneg"]["all_20"]["pearson_r"], ref_gof["mean_auroc_fullbag_anchored"]["pearson_r"]),
        ("full_anchored_sens_r2", res["regime_iii_full_anchored"]["mean_sens_fullbag_anchored_pooled_pmiss"]["all_20"]["r2"], ref_gof["mean_sens_fullbag_anchored"]["r2"]),
    ]:
        diff = abs(float(cur_v) - float(ref_v))
        checks[label] = {"new": float(cur_v), "ref": float(ref_v), "abs_diff": diff, "pass": diff < 1e-4}

    max_diff = max(v["abs_diff"] for v in checks.values()) if checks else 0.0
    all_pass = all(v["pass"] for v in checks.values())
    return {"checked": True, "all_pass": bool(all_pass), "max_abs_diff": float(max_diff), "checks": checks}


def parse_args() -> argparse.Namespace:
    default_data_root = Path(os.environ.get("BAGSHIFT_DATA_ROOT", "./data"))
    default_c17_root = default_data_root / "CAMELYON17/features_bagshift"
    default_ckpt_dir = (
        Path(os.environ.get("BAGSHIFT_ARTIFACT_ROOT", str(ROOT / "artifacts")))
        / "plan_a/theory_and_debt/checkpoints"
    )
    results_root = Path(os.environ.get("BAGSHIFT_ARTIFACT_ROOT", ROOT / "artifacts/results"))
    default_out = results_root / "plan_a/revision_r2/r2_c17_theory_unified_r6.json"
    default_align = results_root / "plan_a/revision_t1t2/c17_unified_r6_full_alignment.json"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c17-root", type=Path, default=default_c17_root, help="Path to CAMELYON17 features_bagshift directory.")
    parser.add_argument("--ckpt-dir", type=Path, default=default_ckpt_dir, help="Directory containing c17_unified_loco{0..4}_reference_s{seed}/best.pt.")
    parser.add_argument("--out-json", type=Path, default=default_out, help="Output JSON path.")
    parser.add_argument("--alignment-json", type=Path, default=default_align, help="Optional reference alignment JSON for cross-check.")
    parser.add_argument("--device", type=str, default=None, help="Torch device (default: cuda if available else cpu).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    c17_root: Path = args.c17_root
    feat_dir = c17_root / "features"

    print(f"=== Unified Round-6 C17 Hypergeometric Theory Validation (device={device}) ===", flush=True)
    models_by_center = load_unified_r6_ref_models(args.ckpt_dir, SEEDS, device)

    feature_cache: dict[str, tuple[torch.Tensor, torch.Tensor, bool]] = {}
    isolation_audit: list[dict] = []
    val_by_fold: dict[int, tuple[list[dict], dict[int, np.ndarray], dict[int, np.ndarray]]] = {}
    test_by_fold: dict[int, tuple[list[dict], dict[int, np.ndarray], dict[int, np.ndarray], np.ndarray]] = {}

    for c in range(5):
        vdf = pd.read_csv(c17_root / f"splits/loco_center{c}/val.csv", dtype={"slide_id": str, "patient": str})
        tdf = pd.read_csv(c17_root / f"splits/loco_center{c}/test.csv", dtype={"slide_id": str, "patient": str})
        iso = assert_fold_isolation(c, vdf, tdf)
        isolation_audit.append(iso)

        vdf = vdf.copy()
        tdf = tdf.copy()
        vdf["fold_center"] = c
        tdf["fold_center"] = c

        print(f"  Fold {c}: scoring val ({len(vdf)} slides, centers={iso['val_centers']})...", flush=True)
        v_meta, v_probs, v_hits, _ = score_slides_draws_and_full(
            vdf, feat_dir, models_by_center, "fold_center", BUDGETS, MAX_DRAWS, device,
            keep_only_annotated_pos=True, feature_cache=feature_cache,
        )
        val_by_fold[c] = (v_meta, v_probs, v_hits)

        print(f"  Fold {c}: scoring test ({len(tdf)} slides, center={c})...", flush=True)
        t_meta, t_probs, t_hits, t_full = score_slides_draws_and_full(
            tdf, feat_dir, models_by_center, "fold_center", BUDGETS, MAX_DRAWS, device,
            keep_only_annotated_pos=True, feature_cache=feature_cache,
        )
        test_by_fold[c] = (t_meta, t_probs, t_hits, t_full)

    results = evaluate_unified_r6_c17_regimes(val_by_fold, test_by_fold)
    xcheck = cross_check_against_alignment(results, args.alignment_json)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol": {
            "cohort": "CAMELYON17_LOCO_UNIFIED_R6",
            "budgets": list(BUDGETS),
            "k_values": list(K_VALUES),
            "max_draws": MAX_DRAWS,
            "seeds": list(SEEDS),
            "selector_seed": SELECTOR_SEED,
            "tau": TAU,
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "fold_isolation_assertions": isolation_audit,
        "alignment_cross_check": xcheck,
        **results,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {args.out_json} in {time.time() - t0:.1f}s", flush=True)
    print(f"Alignment cross-check: checked={xcheck.get('checked')}, all_pass={xcheck.get('all_pass')}, max_abs_diff={xcheck.get('max_abs_diff')}", flush=True)

    print("\n--- Regime (i) Strict Fold-Isolated Out-of-Center (weighted_318 vs pooled empirical) ---")
    for name, d in results["regime_i_fold_isolated_out_of_center"]["weighted_318_vs_pooled_empirical"].items():
        a20, a16 = d["all_20"], d["k_ge_2_16"]
        print(f"  {name:34s} | all20: r={a20['pearson_r']:.4f} MAE={a20['mae']:.4f} R2={a20['r2']:.4f} | K>=2(16): r={a16['pearson_r']:.4f} MAE={a16['mae']:.4f} R2={a16['r2']:.4f}")

    print("\n--- Regime (ii) Conditional K-Extrapolation ---")
    for name in ("max_fpr_heterogeneous", "noisy_or_mean_neg_heterogeneous", "noisy_or_fpr_meanfield"):
        d = results["regime_ii_conditional_k_extrapolation"][name]
        a20, a16 = d["all_20"], d["k_ge_2_16"]
        print(f"  {name:34s} | all20: r={a20['pearson_r']:.4f} MAE={a20['mae']:.4f} R2={a20['r2']:.4f} | K>=2(16): r={a16['pearson_r']:.4f} MAE={a16['mae']:.4f} R2={a16['r2']:.4f}")

    print("\n--- Regime (iii) Full-Bag Anchored ---")
    for name in ("mean_auroc_fullbag_anchored_pooled_devneg", "mean_sens_fullbag_anchored_pooled_pmiss"):
        d = results["regime_iii_full_anchored"][name]
        a20, a16 = d["all_20"], d["k_ge_2_16"]
        print(f"  {name:44s} | all20: r={a20['pearson_r']:.4f} MAE={a20['mae']:.4f} R2={a20['r2']:.4f}")


if __name__ == "__main__":
    main()
