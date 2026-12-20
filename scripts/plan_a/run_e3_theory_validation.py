#!/usr/bin/env python3
"""E3: Analytical hypergeometric & operating-point theory validation on CAMELYON16 and CAMELYON17.

Evaluates 5-seed Round 6 reference ABMIL models across budgets b in {128, 512, 1000, 2048}
and draw counts K in {1, 2, 5, 10, 20} (20 independent without-replacement draws per slide/budget),
comparing exact analytical predictions from ``bagshift.theory`` (with parameters estimated strictly
on out-of-sample validation splits) against empirical MIL measurements:
  - Corollary 1: K-draw mean AUROC recovery
  - Corollary 2: Fixed-threshold sensitivity paradox for slides with q_i(b) < q*(tau)
  - Corollary 3: Max and Noisy-OR false-positive inflation (homogenous bound + per-slide model)
  - Slide-level expected score calibration E[p_bar_i] vs q_i(b) * p_hit + (1 - q_i(b)) * p_miss

Outputs: artifacts/results/plan_a/theory_and_debt/hypergeometric_theory.json
"""
from __future__ import annotations

import io
import json
import os
import random
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
MAIN_REPO = Path(os.environ.get("BAGSHIFT_REPO_ROOT", str(ROOT)))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/eval"))

from bagshift.panda.model import PandaMIL  # noqa: E402
from bagshift.policies import stable_seed  # noqa: E402
from bagshift.theory import (  # noqa: E402
    critical_hit_threshold,
    expected_k_draw_mean,
    goodness_of_fit,
    hypergeometric_hit_prob,
    k_draw_max_detection_prob,
    k_draw_mean_detection_prob,
    max_fpr_inflation,
    noisy_or_aggregate,
    noisy_or_mean_field,
    noisy_or_per_draw_threshold,
    predict_k_draw_mean_auroc,
    predict_k_draw_mean_auroc_closed_form,
)


def load_models(pattern: str, seeds: tuple[int, ...], device: torch.device):
    models = {}
    for seed in seeds:
        path = Path(pattern.format(seed=seed))
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = PandaMIL(**ckpt["config"]["model"])
        model.load_state_dict(ckpt["model"])
        models[seed] = model.eval().to(device)
    return models, {}

SEEDS = (3407, 2027, 17, 101, 911)
BUDGETS = (128, 512, 1000, 2048)
K_VALUES = (1, 2, 5, 10, 20)
MAX_DRAWS = 20
SELECTOR_SEED = 2718
TAU = 0.5


@torch.no_grad()
def predict_batch(model, bags: list[torch.Tensor], device: torch.device) -> np.ndarray:
    """Fast batched forward for equal-length bags (list of [B_len, D] tensors on device)."""
    x = torch.stack(bags, dim=0)
    mask = torch.ones(x.shape[:2], dtype=torch.bool, device=device)
    _, logits, _ = model.encode(x, mask)
    return logits.softmax(dim=-1)[:, 1].float().cpu().numpy()


def sample_draws_for_slides(
    frame: pd.DataFrame,
    feature_dir: Path,
    models_by_center: dict[int, dict],
    budgets: tuple[int, ...],
    n_draws: int,
    device: torch.device,
    keep_only_annotated_pos: bool = True,
) -> tuple[list[dict], dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Run forward inference for n_draws independent without-replacement draws per budget.

    Returns:
      slides_meta: list of dicts (length N)
      probs_by_b:  {b: ndarray of shape [S, N, n_draws]}
      hits_by_b:   {b: ndarray of shape [N, n_draws], bool (whether >=1 tumor patch was drawn)}
    """
    slides_meta = []
    probs_list = {b: [] for b in budgets}
    hits_list = {b: [] for b in budgets}

    seed_order = list(SEEDS)
    for idx_row, row in enumerate(frame.itertuples(index=False)):
        sid = str(row.slide_id)
        label = int(row.label)
        center = int(getattr(row, "center", -1))
        stage = str(getattr(row, "stage", "negative")).lower()
        if stage in ("nan", "none", ""):
            stage = "negative" if label == 0 else "unknown"

        with h5py.File(io.BytesIO((feature_dir / f"{sid}.h5").read_bytes()), "r") as f:
            feats = torch.from_numpy(f["features"][:]).float().to(device)
            tumor = torch.from_numpy(f["tumor_fraction"][:]).float() > 0
            ann = bool(f.attrs.get("annotation_available", False))

        n = int(len(feats))
        n_lesion = int(tumor.sum().item())
        if keep_only_annotated_pos and label == 1 and (not ann or n_lesion == 0):
            continue

        models = models_by_center[center]
        slides_meta.append({
            "slide_id": sid,
            "label": label,
            "stage": stage,
            "center": center,
            "patient": str(getattr(row, "patient", sid)),
            "n_patches": n,
            "n_lesion": n_lesion,
            "lesion_fraction": float(n_lesion / n),
        })

        for b in budgets:
            k_keep = min(b, n)
            bags = []
            hit_flags = np.zeros(n_draws, dtype=bool)
            for d in range(n_draws):
                rng = random.Random(stable_seed(SELECTOR_SEED, d, sid, f"e3_cap{b}"))
                picked = torch.tensor(sorted(rng.sample(range(n), k_keep)), dtype=torch.long)
                hit_flags[d] = bool(tumor[picked].any().item())
                bags.append(feats[picked.to(device)])
            hits_list[b].append(hit_flags)
            seed_probs = np.zeros((len(seed_order), n_draws), dtype=np.float64)
            for si, seed in enumerate(seed_order):
                seed_probs[si] = predict_batch(models[seed], bags, device)
            probs_list[b].append(seed_probs)

        if (idx_row + 1) % 50 == 0 or idx_row + 1 == len(frame):
            print(f"  scored {idx_row + 1}/{len(frame)} (kept {len(slides_meta)})", flush=True)

    probs_by_b = {
        b: np.stack(probs_list[b], axis=1)  # [S, N, n_draws]
        for b in budgets
    }
    hits_by_b = {
        b: np.stack(hits_list[b], axis=0)  # [N, n_draws]
        for b in budgets
    }
    return slides_meta, probs_by_b, hits_by_b


def estimate_dev_parameters(
    dev_meta: list[dict],
    dev_probs: dict[int, np.ndarray],
    dev_hits: dict[int, np.ndarray],
    tau: float = TAU,
) -> dict:
    """Estimate (p_hit, p_miss, sens_hit, sens_miss, fpr_1, p_neg_mean, neg_scores, auroc_miss_baseline)
    strictly on out-of-sample development slides across budgets.
    """
    labels = np.array([m["label"] for m in dev_meta], dtype=int)
    pos_idx = np.flatnonzero(labels == 1)
    neg_idx = np.flatnonzero(labels == 0)

    params_by_b = {}
    all_hit_scores, all_miss_scores, all_neg_scores = [], [], []
    for b in BUDGETS:
        p = dev_probs[b]  # [S, N, D]
        h = dev_hits[b]   # [N, D]
        p_pos = p[:, pos_idx, :]  # [S, P, D]
        h_pos = np.broadcast_to(h[pos_idx, :][None, :, :], p_pos.shape)
        hit_scores = p_pos[h_pos]
        miss_scores = p_pos[~h_pos]
        neg_scores = p[:, neg_idx, :]  # [S, Q, D]

        all_hit_scores.append(hit_scores)
        all_miss_scores.append(miss_scores)
        all_neg_scores.append(neg_scores.ravel())

        p_hit_b = float(hit_scores.mean()) if hit_scores.size else float("nan")
        p_miss_b = float(miss_scores.mean()) if miss_scores.size else float(neg_scores.mean())
        sens_hit_b = float((hit_scores >= tau).mean()) if hit_scores.size else float("nan")
        sens_miss_b = float((miss_scores >= tau).mean()) if miss_scores.size else float((neg_scores >= tau).mean())
        fpr1_b = float((neg_scores >= tau).mean())
        p_neg_mean_b = float(neg_scores.mean())
        # Miss baseline win rate against dev negatives (captures any contextual residual at 0 hits)
        if miss_scores.size > 0:
            neg_flat = neg_scores.ravel()
            miss_win = float(np.mean((miss_scores[:, None] > neg_flat[None, :]) + 0.5 * (miss_scores[:, None] == neg_flat[None, :])))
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
            "neg_scores_sample": neg_scores,  # kept in memory only, stripped before JSON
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
        # Subsample up to 4000 negative draws if huge to compute exact miss win rate quickly
        neg_sub = pooled_neg if pooled_neg.size <= 4000 else pooled_neg[:: max(1, pooled_neg.size // 4000)]
        miss_sub = pooled_miss if pooled_miss.size <= 4000 else pooled_miss[:: max(1, pooled_miss.size // 4000)]
        auroc_miss_base = float(np.mean((miss_sub[:, None] > neg_sub[None, :]) + 0.5 * (miss_sub[:, None] == neg_sub[None, :])))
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


def evaluate_cohort_theory(
    cohort_name: str,
    test_meta: list[dict],
    test_probs: dict[int, np.ndarray],
    test_hits: dict[int, np.ndarray],
    dev_params: dict,
) -> dict:
    """Compare analytical theory predictions against empirical MIL measurements across (b, K)."""
    labels = np.array([m["label"] for m in test_meta], dtype=int)
    stages = np.array([m["stage"] for m in test_meta])
    pos_mask = labels == 1
    neg_mask = labels == 0
    small_mask = pos_mask & np.isin(stages, ["micro", "itc"])

    n_pos = np.array([m["n_patches"] for m in test_meta if m["label"] == 1], dtype=np.int64)
    l_pos = np.array([m["n_lesion"] for m in test_meta if m["label"] == 1], dtype=np.int64)
    small_in_pos = np.isin(stages[pos_mask], ["micro", "itc"])

    p_hit_pool = dev_params["pooled"]["p_hit"]
    p_miss_pool = dev_params["pooled"]["p_miss"]
    q_star = dev_params["pooled"]["q_star_tau05"]
    sens_hit_pool = dev_params["pooled"]["sens_hit"]
    sens_miss_pool = dev_params["pooled"]["sens_miss"]
    miss_win_pool = dev_params["pooled"]["auroc_miss_baseline"]

    grid_rows = []
    paradox_rows = []
    slide_score_fits = []

    for b in BUDGETS:
        q_pos = hypergeometric_hit_prob(n_pos, l_pos, b)
        emp_hit_rate = test_hits[b][pos_mask].mean(axis=1)  # empirical hit fraction over 20 draws
        p_raw = test_probs[b]  # [S, N, 20]
        S, N, D = p_raw.shape

        # Slide-level expected score validation: E[p_bar_i] vs q_i(b)*p_hit + (1-q_i(b))*p_miss
        emp_pos_mean = p_raw[:, pos_mask, :].mean(axis=(0, 2))  # [P]
        pred_pos_mean = expected_k_draw_mean(q_pos, p_hit_pool, p_miss_pool)
        slide_gof = goodness_of_fit(emp_pos_mean, pred_pos_mean)
        hit_gof = goodness_of_fit(emp_hit_rate, q_pos)
        slide_score_fits.append({
            "budget": b,
            "mean_q": float(q_pos.mean()),
            "mean_empirical_hit_rate": float(emp_hit_rate.mean()),
            "hit_rate_fit": hit_gof,
            "score_fit": slide_gof,
            "n_subthreshold_slides": int((q_pos < q_star).sum()),
            "frac_subthreshold_slides": float((q_pos < q_star).mean()),
        })

        # Out-of-sample negative scores from dev split for AUROC convolution
        dev_neg_raw = dev_params["by_budget"][b]["neg_scores_sample"]  # [S, Q_dev, 20]

        # Test negative single-draw statistics for Corollary 3 verification
        test_neg_raw = p_raw[:, neg_mask, :]  # [S, Q_test, 20]
        emp_fpr1_test = float((test_neg_raw >= TAU).mean())
        emp_fpr1_per_slide = (test_neg_raw >= TAU).mean(axis=2)  # [S, Q_test]
        emp_pneg_mean_test = float(test_neg_raw.mean())
        emp_pneg_per_slide = test_neg_raw.mean(axis=2)  # [S, Q_test]

        sub_mask = q_pos < q_star
        sup_mask = ~sub_mask

        for k in K_VALUES:
            n_blocks = D // k
            # Non-overlapping blocks of size k: [S, N, n_blocks, k]
            blocks = p_raw[:, :, : n_blocks * k].reshape(S, N, n_blocks, k)
            agg_mean = blocks.mean(axis=-1)               # [S, N, n_blocks]
            agg_max = blocks.max(axis=-1)                 # [S, N, n_blocks]
            agg_or = noisy_or_aggregate(blocks, axis=-1)  # [S, N, n_blocks]

            # Empirical metrics averaged over (seed, block) cells
            def _eval_cells(arr_snb: np.ndarray) -> dict[str, float]:
                aurocs, sens_all, sens_small, sens_sub, sens_sup, fprs, p_negs = [], [], [], [], [], [], []
                for s in range(S):
                    for blk in range(n_blocks):
                        sc = arr_snb[s, :, blk]
                        aurocs.append(100.0 * roc_auc_score(labels, sc))
                        pos_sc = sc[pos_mask]
                        neg_sc = sc[neg_mask]
                        sens_all.append(100.0 * float((pos_sc >= TAU).mean()))
                        if small_in_pos.any():
                            sens_small.append(100.0 * float((pos_sc[small_in_pos] >= TAU).mean()))
                        if sub_mask.any():
                            sens_sub.append(100.0 * float((pos_sc[sub_mask] >= TAU).mean()))
                        if sup_mask.any():
                            sens_sup.append(100.0 * float((pos_sc[sup_mask] >= TAU).mean()))
                        fprs.append(100.0 * float((neg_sc >= TAU).mean()))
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

            emp_mean = _eval_cells(agg_mean)
            emp_max = _eval_cells(agg_max)
            emp_or = _eval_cells(agg_or)

            # Analytical predictions (strictly using out-of-sample dev parameters!)
            dev_neg_blocks = dev_neg_raw[:, :, : n_blocks * k].reshape(S, -1, n_blocks, k).mean(axis=-1).ravel()
            pred_auroc_zero_param = 100.0 * predict_k_draw_mean_auroc_closed_form(q_pos, k)
            pred_auroc_dev = 100.0 * predict_k_draw_mean_auroc(
                q_pos, k, p_hit_pool, p_miss_pool, dev_neg_blocks, auroc_miss_baseline=miss_win_pool
            )
            pred_auroc_dev_raw = 100.0 * predict_k_draw_mean_auroc(
                q_pos, k, p_hit_pool, p_miss_pool, dev_neg_blocks, auroc_miss_baseline=None
            )

            det_probs = k_draw_mean_detection_prob(q_pos, k, p_hit_pool, p_miss_pool, tau=TAU)
            pred_sens_mean = 100.0 * float(det_probs.mean())
            pred_small_sens_mean = 100.0 * float(det_probs[small_in_pos].mean()) if small_in_pos.any() else float("nan")
            pred_sub_sens_mean = 100.0 * float(det_probs[sub_mask].mean()) if sub_mask.any() else float("nan")
            pred_sup_sens_mean = 100.0 * float(det_probs[sup_mask].mean()) if sup_mask.any() else float("nan")

            # Max predictions
            pred_sens_max = 100.0 * float(k_draw_max_detection_prob(q_pos, k, sens_hit_pool, sens_miss_pool).mean())
            pred_fpr_max_homog = 100.0 * float(max_fpr_inflation(emp_fpr1_test, k))
            pred_fpr_max_hetero = 100.0 * float(max_fpr_inflation(emp_fpr1_per_slide, k).mean())
            pred_fpr_max_dev = 100.0 * float(max_fpr_inflation(dev_params["by_budget"][b]["fpr_1"], k))

            # Noisy-OR mean-field predictions
            pred_or_neg_mean_homog = float(noisy_or_mean_field(emp_pneg_mean_test, k))
            pred_or_neg_mean_hetero = float(noisy_or_mean_field(emp_pneg_per_slide, k).mean())
            pred_or_p_crit = noisy_or_per_draw_threshold(TAU, k)
            pred_or_fpr_from_pcrit = 100.0 * float((emp_pneg_per_slide >= pred_or_p_crit).mean())

            row_entry = {
                "budget": b,
                "K": k,
                "empirical_mean": emp_mean,
                "empirical_max": emp_max,
                "empirical_noisy_or": emp_or,
                "predicted": {
                    "mean_auroc_zero_param": pred_auroc_zero_param,
                    "mean_auroc_dev_calibrated": pred_auroc_dev,
                    "mean_auroc_dev_unadjusted_miss": pred_auroc_dev_raw,
                    "mean_sens": pred_sens_mean,
                    "mean_small_sens": pred_small_sens_mean,
                    "mean_sub_qstar_sens": pred_sub_sens_mean,
                    "mean_sup_qstar_sens": pred_sup_sens_mean,
                    "max_sens": pred_sens_max,
                    "max_fpr_homogeneous_bound": pred_fpr_max_homog,
                    "max_fpr_heterogeneous_exact": pred_fpr_max_hetero,
                    "max_fpr_dev_homog": pred_fpr_max_dev,
                    "noisy_or_mean_neg_homog": pred_or_neg_mean_homog,
                    "noisy_or_mean_neg_hetero": pred_or_neg_mean_hetero,
                    "noisy_or_per_draw_crit_p": pred_or_p_crit,
                    "noisy_or_fpr_meanfield_threshold": pred_or_fpr_from_pcrit,
                },
            }
            grid_rows.append(row_entry)

        # Record Corollary 2 paradox summary for this budget
        row_k1 = [r for r in grid_rows if r["budget"] == b and r["K"] == 1][0]
        row_k10 = [r for r in grid_rows if r["budget"] == b and r["K"] == 10][0]
        row_k20 = [r for r in grid_rows if r["budget"] == b and r["K"] == 20][0]
        paradox_rows.append({
            "budget": b,
            "q_star": q_star,
            "n_subthreshold": int(sub_mask.sum()),
            "n_superthreshold": int(sup_mask.sum()),
            "sub_empirical_sens_K1": row_k1["empirical_mean"]["sub_qstar_sens"],
            "sub_empirical_sens_K10": row_k10["empirical_mean"]["sub_qstar_sens"],
            "sub_empirical_sens_K20": row_k20["empirical_mean"]["sub_qstar_sens"],
            "sub_predicted_sens_K1": row_k1["predicted"]["mean_sub_qstar_sens"],
            "sub_predicted_sens_K10": row_k10["predicted"]["mean_sub_qstar_sens"],
            "sub_predicted_sens_K20": row_k20["predicted"]["mean_sub_qstar_sens"],
            "overall_auroc_K1": row_k1["empirical_mean"]["auroc"],
            "overall_auroc_K10": row_k10["empirical_mean"]["auroc"],
            "overall_auroc_K20": row_k20["empirical_mean"]["auroc"],
        })

    # Global goodness-of-fit across all 20 (b, K) grid points
    fit_summary = {
        "mean_auroc_dev_calibrated": goodness_of_fit(
            [r["empirical_mean"]["auroc"] for r in grid_rows],
            [r["predicted"]["mean_auroc_dev_calibrated"] for r in grid_rows],
        ),
        "mean_auroc_zero_param": goodness_of_fit(
            [r["empirical_mean"]["auroc"] for r in grid_rows],
            [r["predicted"]["mean_auroc_zero_param"] for r in grid_rows],
        ),
        "mean_sens": goodness_of_fit(
            [r["empirical_mean"]["sens"] for r in grid_rows],
            [r["predicted"]["mean_sens"] for r in grid_rows],
        ),
        "mean_small_sens": goodness_of_fit(
            [r["empirical_mean"]["small_sens"] for r in grid_rows],
            [r["predicted"]["mean_small_sens"] for r in grid_rows],
        ),
        "max_sens": goodness_of_fit(
            [r["empirical_max"]["sens"] for r in grid_rows],
            [r["predicted"]["max_sens"] for r in grid_rows],
        ),
        "max_fpr_heterogeneous": goodness_of_fit(
            [r["empirical_max"]["fpr"] for r in grid_rows],
            [r["predicted"]["max_fpr_heterogeneous_exact"] for r in grid_rows],
        ),
        "max_fpr_homogeneous_bound": goodness_of_fit(
            [r["empirical_max"]["fpr"] for r in grid_rows],
            [r["predicted"]["max_fpr_homogeneous_bound"] for r in grid_rows],
        ),
        "noisy_or_mean_neg_heterogeneous": goodness_of_fit(
            [r["empirical_noisy_or"]["mean_neg_prob"] for r in grid_rows],
            [r["predicted"]["noisy_or_mean_neg_hetero"] for r in grid_rows],
        ),
        "noisy_or_fpr_meanfield": goodness_of_fit(
            [r["empirical_noisy_or"]["fpr"] for r in grid_rows],
            [r["predicted"]["noisy_or_fpr_meanfield_threshold"] for r in grid_rows],
        ),
    }

    # Per-slide table for plotting (at b=512, K=1 vs K=10)
    q512 = hypergeometric_hit_prob(n_pos, l_pos, 512)
    p512_pos = test_probs[512][:, pos_mask, :]  # [S, P, 20]
    pos_meta = [m for m in test_meta if m["label"] == 1]
    slide_table_b512 = []
    for i, m in enumerate(pos_meta):
        b10 = p512_pos[:, i, :].reshape(len(SEEDS), 2, 10).mean(axis=-1)
        slide_table_b512.append({
            "slide_id": m["slide_id"],
            "stage": m["stage"],
            "center": m["center"],
            "n_patches": m["n_patches"],
            "n_lesion": m["n_lesion"],
            "q_512": float(q512[i]),
            "sub_qstar": bool(q512[i] < q_star),
            "emp_mean_prob_512": float(p512_pos[:, i, :].mean()),
            "pred_mean_prob_512": float(expected_k_draw_mean(q512[i], p_hit_pool, p_miss_pool)),
            "emp_sens_K1": float((p512_pos[:, i, :] >= TAU).mean()),
            "emp_sens_K10": float((b10 >= TAU).mean()),
            "pred_sens_K1": float(k_draw_mean_detection_prob(q512[i], 1, p_hit_pool, p_miss_pool, TAU)),
            "pred_sens_K10": float(k_draw_mean_detection_prob(q512[i], 10, p_hit_pool, p_miss_pool, TAU)),
        })

    # Clean dev_params for JSON serialization
    dev_clean = {
        "n_dev_pos": dev_params["n_dev_pos"],
        "n_dev_neg": dev_params["n_dev_neg"],
        "pooled": dev_params["pooled"],
        "by_budget": {
            str(b): {k: v for k, v in d.items() if k != "neg_scores_sample"}
            for b, d in dev_params["by_budget"].items()
        },
    }

    return {
        "cohort": cohort_name,
        "n_test_pos": int(pos_mask.sum()),
        "n_test_neg": int(neg_mask.sum()),
        "n_test_small": int(small_mask.sum()),
        "dev_parameters": dev_clean,
        "goodness_of_fit": fit_summary,
        "corollary2_paradox_summary": paradox_rows,
        "slide_level_score_fits": slide_score_fits,
        "grid": grid_rows,
        "slide_table_b512": slide_table_b512,
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ROOT / "artifacts/results/plan_a/theory_and_debt"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- 1. CAMELYON16 ----------------
    print("=== E3: CAMELYON16 (Round 6 c16_valloss_reference) ===", flush=True)
    c16_root = Path(os.environ.get("BAGSHIFT_DATA_ROOT", "./data")) / "CAMELYON/CAMELYON16_features_bagshift"
    c16_feat = c16_root / "features"
    c16_models, _ = load_models(
        str(MAIN_REPO / "artifacts/checkpoints/c16_valloss_reference_s{seed}/best.pt"), SEEDS, device
    )
    c16_val_df = pd.read_csv(c16_root / "splits/val.csv", dtype={"slide_id": str})
    c16_test_df = pd.read_csv(c16_root / "splits/test.csv", dtype={"slide_id": str})

    print("Scoring C16 dev (val) slides...", flush=True)
    c16_dev_meta, c16_dev_probs, c16_dev_hits = sample_draws_for_slides(
        c16_val_df, c16_feat, {-1: c16_models}, BUDGETS, MAX_DRAWS, device, keep_only_annotated_pos=True
    )
    c16_dev_params = estimate_dev_parameters(c16_dev_meta, c16_dev_probs, c16_dev_hits)

    print("Scoring C16 test slides...", flush=True)
    c16_test_meta, c16_test_probs, c16_test_hits = sample_draws_for_slides(
        c16_test_df, c16_feat, {-1: c16_models}, BUDGETS, MAX_DRAWS, device, keep_only_annotated_pos=True
    )
    c16_res = evaluate_cohort_theory("CAMELYON16", c16_test_meta, c16_test_probs, c16_test_hits, c16_dev_params)

    # ---------------- 2. CAMELYON17 LOCO ----------------
    print("=== E3: CAMELYON17 LOCO (5 centers x 5 seeds) ===", flush=True)
    c17_root = Path(os.environ.get("BAGSHIFT_DATA_ROOT", "./data")) / "CAMELYON17/features_bagshift"
    c17_feat = c17_root / "features"
    c17_models = {}
    for c in range(5):
        c17_models[c], _ = load_models(
            str(MAIN_REPO / f"artifacts/checkpoints/camelyon17_loco{c}_reference_s{{seed}}/best.pt"),
            SEEDS,
            device,
        )

    # Out-of-sample dev set for C17: union of the 5 LOCO validation splits scored by each fold's own models
    print("Scoring C17 LOCO dev (val) slides...", flush=True)
    c17_val_dfs = []
    for c in range(5):
        vdf = pd.read_csv(c17_root / f"splits/loco_center{c}/val.csv", dtype={"slide_id": str, "patient": str})
        # Tag fold index as center key for model dispatch
        vdf["center"] = c
        c17_val_dfs.append(vdf)
    c17_val_all = pd.concat(c17_val_dfs, ignore_index=True)
    c17_dev_meta, c17_dev_probs, c17_dev_hits = sample_draws_for_slides(
        c17_val_all, c17_feat, c17_models, BUDGETS, MAX_DRAWS, device, keep_only_annotated_pos=True
    )
    c17_dev_params = estimate_dev_parameters(c17_dev_meta, c17_dev_probs, c17_dev_hits)

    print("Scoring C17 LOCO test slides (50 XML pos + 318 neg)...", flush=True)
    c17_all_df = pd.read_csv(c17_root / "splits/all.csv", dtype={"slide_id": str, "patient": str})
    c17_test_meta, c17_test_probs, c17_test_hits = sample_draws_for_slides(
        c17_all_df, c17_feat, c17_models, BUDGETS, MAX_DRAWS, device, keep_only_annotated_pos=True
    )
    c17_res = evaluate_cohort_theory("CAMELYON17_LOCO", c17_test_meta, c17_test_probs, c17_test_hits, c17_dev_params)

    payload = {
        "protocol": {
            "budgets": list(BUDGETS),
            "k_values": list(K_VALUES),
            "max_draws": MAX_DRAWS,
            "seeds": list(SEEDS),
            "selector_seed": SELECTOR_SEED,
            "tau": TAU,
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "CAMELYON16": c16_res,
        "CAMELYON17_LOCO": c17_res,
    }
    out_path = out_dir / "hypergeometric_theory.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} in {time.time() - t0:.1f}s")

    for name in ("CAMELYON16", "CAMELYON17_LOCO"):
        r = payload[name]
        p = r["dev_parameters"]["pooled"]
        g = r["goodness_of_fit"]
        print(f"\n--- {name} (pos={r['n_test_pos']}, neg={r['n_test_neg']}) ---")
        print(f"Dev params: p_hit={p['p_hit']:.3f}, p_miss={p['p_miss']:.3f}, q*(0.5)={p['q_star_tau05']:.3f}, fpr_1={p['fpr_1']:.4f}")
        for k_name, m in g.items():
            print(f"  {k_name:32s}: R2={m['r2']:.4f}, MAE={m['mae']:.3f}, r={m['pearson_r']:.4f}")
        print("  Corollary 2 paradox (q_i < q*):")
        for row in r["corollary2_paradox_summary"]:
            print(
                f"    b={row['budget']:4d} (n_sub={row['n_subthreshold']:2d}): "
                f"emp K1={row['sub_empirical_sens_K1']:5.1f} -> K10={row['sub_empirical_sens_K10']:5.1f} -> K20={row['sub_empirical_sens_K20']:5.1f} | "
                f"pred K1={row['sub_predicted_sens_K1']:5.1f} -> K10={row['sub_predicted_sens_K10']:5.1f} -> K20={row['sub_predicted_sens_K20']:5.1f} | "
                f"AUROC K1={row['overall_auroc_K1']:.2f} -> K10={row['overall_auroc_K10']:.2f}"
            )


if __name__ == "__main__":
    main()
