#!/usr/bin/env python3
"""Three-architecture 2x2 factorial DiD and symmetric L2-Platt calibration.

Computes for all three MIL architectures (Unified R6 ABMIL, TransMIL, DSMIL bag_only)
on CAMELYON17 LOCO (and CAMELYON16 Round 6):
  - Full 2x2 factorial table (Full@512, Full@Full, Dyn512@512, Dyn512@Full)
    across AUROC, BAcc, Sens, Spec, Small (95), Micro-only (59), ITC (36), ECE (10-bin),
    Brier, NLL; plus 4 paired contrasts including the Training x Inference DiD interaction:
      (Dyn512@Full - Dyn512@512) - (Full@Full - Full@512)
    with B=10,000 paired patient-cluster bootstrap 95% CIs, two-sided centered-null
    p-values, and Holm-Bonferroni correction (via ``bagshift.stats``).
  - Mechanism diagnostics: class-conditional logit drift, log(N/N_train) correlations,
    raw attention entropy H(alpha) vs log(N), and normalized entropy H(alpha)/log(N) vs log(N).
  - Symmetric zero-leakage per-fold/per-seed val-only L2-Platt (l2=0.01)
    comparison (Dyn+Platt vs Full+Platt, Dyn+Platt vs Dyn Raw, Full+Platt vs Full Raw)
    and matched validation-specificity (val Spec >= 95%) sensitivity comparison for all
    three architectures on CAMELYON17 and CAMELYON16.

Zero model retraining: TransMIL and DSMIL (and C16 ABMIL) reuse existing prediction tables
under ``artifacts/results/plan_a/m2_calibration/predictions/``; Unified R6 C17 ABMIL runs
forward-only inference on the 50 existing Unified R6 checkpoints (25 reference + 25 dyn512).
"""
from __future__ import annotations

import argparse
import io
import json
import math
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
from scipy import stats as scipy_stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bagshift.calibration import (  # noqa: E402
    fit_calibrator,
    fit_spec_threshold,
    logit_to_prob,
)
from bagshift.panda.model import PandaMIL  # noqa: E402
from bagshift.policies import stable_seed  # noqa: E402
from bagshift.stats import (  # noqa: E402
    DEFAULT_BOOTSTRAP_ITERATIONS,
    DEFAULT_BOOTSTRAP_SEED,
    SIGNIFICANCE_ALPHA,
    cell_matrices,
    centered_bootstrap_p,
    holm_bonferroni,
    is_holm_significant,
    paired_bootstrap_weights,
    summarize_bootstrap_vector,
)
from bagshift.theory import noisy_or_aggregate  # noqa: E402

SEEDS = (17, 101, 911, 2027, 3407)
DRAWS = 10
SELECTOR_SEED = 2718
N_BOOT = DEFAULT_BOOTSTRAP_ITERATIONS
BOOT_SEED = DEFAULT_BOOTSTRAP_SEED

ALL_METRICS = (
    "auroc",
    "bacc",
    "sens",
    "spec",
    "small_sens",
    "micro_sens",
    "itc_sens",
    "small_sens_pooled",
    "micro_sens_pooled",
    "itc_sens_pooled",
    "ece",
    "brier",
    "nll",
)
SPEC95_METRICS = (
    "bacc",
    "sens",
    "spec",
    "small_sens",
    "micro_sens",
    "itc_sens",
    "small_sens_pooled",
    "micro_sens_pooled",
    "itc_sens_pooled",
)


def shannon_entropy(weights: torch.Tensor) -> float:
    w = weights.float().clamp_min(1e-12)
    return float(-(w * w.log()).sum().item())


def random_index(n: int, k: int, draw: int, sid: str, tag: str) -> torch.Tensor:
    rng = random.Random(stable_seed(SELECTOR_SEED, draw, sid, tag))
    return torch.tensor(sorted(rng.sample(range(n), k)), dtype=torch.long)


def weighted_ece_boot(
    probs_2d: np.ndarray, labels: np.ndarray, weights: np.ndarray, n_bins: int = 10
) -> np.ndarray:
    """Exact weighted 10-bin ECE averaged across K cells for every bootstrap replicate [B+1]."""
    k_cells, n = probs_2d.shape
    total_w = weights.sum(axis=1)
    y = labels.astype(np.float64)
    diff = probs_2d - y[None, :]
    bidx = np.clip((probs_2d * n_bins).astype(np.int64), 0, n_bins - 1)
    cols = np.zeros((n, k_cells * n_bins), dtype=np.float64)
    slide_idx = np.arange(n)
    for k in range(k_cells):
        cols[slide_idx, k * n_bins + bidx[k]] = diff[k]
    nz = np.any(cols != 0.0, axis=0)
    if not nz.any():
        return np.zeros(len(weights), dtype=np.float64)
    proj = np.abs(weights @ cols[:, nz]).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return proj / (total_w * k_cells)


def evaluate_center_metrics(
    probs_2d: np.ndarray,
    logits_2d: np.ndarray,
    labels: np.ndarray,
    small_mask: np.ndarray,
    micro_mask: np.ndarray,
    itc_mask: np.ndarray,
    weights: np.ndarray,
    threshold_per_cell: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute [B+1] bootstrap vectors for one center/cohort."""
    probs = np.asarray(probs_2d, dtype=np.float64)
    logits = np.asarray(logits_2d, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if probs.ndim == 1:
        probs = probs[None, :]
        logits = logits[None, :]

    comp, _ = cell_matrices(probs, y, threshold=0.5)
    if threshold_per_cell is None:
        hit_pos = (probs >= 0.5).astype(np.float64).mean(axis=0)
    else:
        thr = np.asarray(threshold_per_cell, dtype=np.float64)
        hit_pos = (probs >= thr[:, None]).astype(np.float64).mean(axis=0)

    pos_mask = y == 1
    neg_mask = y == 0
    wp = weights[:, pos_mask]
    wn = weights[:, neg_mask]
    ws = weights[:, small_mask]
    w_mic = weights[:, micro_mask]
    w_itc = weights[:, itc_mask]

    sum_wp = wp.sum(axis=1)
    sum_wn = wn.sum(axis=1)
    sum_ws = ws.sum(axis=1)
    sum_w_mic = w_mic.sum(axis=1)
    sum_w_itc = w_itc.sum(axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        auroc = 100.0 * np.einsum("bp,pq,bq->b", wp, comp, wn) / (sum_wp * sum_wn)
        sens = 100.0 * (wp * hit_pos[pos_mask]).sum(axis=1) / sum_wp
        spec = 100.0 * (wn * (1.0 - hit_pos[neg_mask])).sum(axis=1) / sum_wn
        bacc = 0.5 * (sens + spec)
        small_sens = 100.0 * (ws * hit_pos[small_mask]).sum(axis=1) / sum_ws
        micro_sens = 100.0 * (w_mic * hit_pos[micro_mask]).sum(axis=1) / sum_w_mic
        itc_sens = 100.0 * (w_itc * hit_pos[itc_mask]).sum(axis=1) / sum_w_itc

    yf = y.astype(np.float64)
    brier_slide = ((probs - yf[None, :]) ** 2).mean(axis=0)
    nll_slide = (
        np.maximum(logits, 0.0) - logits * yf[None, :] + np.log1p(np.exp(-np.abs(logits)))
    ).mean(axis=0)
    total_w = weights.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        brier = (weights @ brier_slide) / total_w
        nll = (weights @ nll_slide) / total_w
    ece = weighted_ece_boot(probs, y, weights, n_bins=10)

    return {
        "auroc": auroc,
        "bacc": bacc,
        "sens": sens,
        "spec": spec,
        "small_sens": small_sens,
        "micro_sens": micro_sens,
        "itc_sens": itc_sens,
        "ece": ece,
        "brier": brier,
        "nll": nll,
        "hit_pos": hit_pos,  # [N_c] for pooled subgroup calculations
        "valid_auroc": (sum_wp > 0) & (sum_wn > 0),
        "valid_bacc": (sum_wp > 0) & (sum_wn > 0),
        "valid_sens": sum_wp > 0,
        "valid_spec": sum_wn > 0,
        "valid_small_sens": sum_ws > 0,
        "valid_micro_sens": sum_w_mic > 0,
        "valid_itc_sens": sum_w_itc > 0,
        "valid_ece": total_w > 0,
        "valid_brier": total_w > 0,
        "valid_nll": total_w > 0,
    }


def merge_loco_and_pooled_metrics(
    per_center_metrics: list[dict[str, np.ndarray]],
    center_indices: list[np.ndarray],
    slides_df: pd.DataFrame,
    weights: np.ndarray,
    loco_mean: bool,
) -> dict[str, np.ndarray]:
    """Merge per-center bootstrap vectors into final cohort vectors (including pooled small/micro/itc)."""
    merged: dict[str, np.ndarray] = {}
    base_metrics = ("auroc", "bacc", "sens", "spec", "small_sens", "micro_sens", "itc_sens", "ece", "brier", "nll")
    if loco_mean and len(per_center_metrics) > 1:
        for m in base_metrics:
            merged[m] = np.mean([d[m] for d in per_center_metrics], axis=0)
            merged[f"valid_{m}"] = np.all([d[f"valid_{m}"] for d in per_center_metrics], axis=0)
    else:
        for m in base_metrics:
            merged[m] = per_center_metrics[0][m]
            merged[f"valid_{m}"] = per_center_metrics[0][f"valid_{m}"]

    # Pooled subgroup sensitivities across all slides using the exact same paired bootstrap weights
    n_total = len(slides_df)
    hit_all = np.zeros(n_total, dtype=np.float64)
    for idx_c, d_c in zip(center_indices, per_center_metrics):
        hit_all[idx_c] = d_c["hit_pos"]
    y_all = slides_df["label"].to_numpy(dtype=np.int64)
    st_all = slides_df["stage"].astype(str).str.lower().to_numpy()
    for name, mask in [
        ("small_sens_pooled", (y_all == 1) & np.isin(st_all, ["micro", "itc"])),
        ("micro_sens_pooled", (y_all == 1) & (st_all == "micro")),
        ("itc_sens_pooled", (y_all == 1) & (st_all == "itc")),
    ]:
        wm = weights[:, mask]
        sw = wm.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            merged[name] = 100.0 * (wm * hit_all[mask]).sum(axis=1) / sw
        merged[f"valid_{name}"] = sw > 0
    return merged


def summarize_cell(mvec: dict[str, np.ndarray], metric_names: tuple[str, ...]) -> dict[str, dict]:
    out = {}
    for m in metric_names:
        s = summarize_bootstrap_vector(mvec[m], mvec[f"valid_{m}"])
        out[m] = s
    return out


def compute_paired_contrast_entry(
    cid: str,
    label: str,
    diff: np.ndarray,
    valid: np.ndarray,
    est_a: float | None = None,
    est_b: float | None = None,
) -> dict:
    s = summarize_bootstrap_vector(diff, valid)
    boot = diff[1:][valid[1:] & np.isfinite(diff[1:])]
    p_val = centered_bootstrap_p(boot, float(diff[0])) if boot.size > 0 else float("nan")
    entry = {
        "id": cid,
        "label": label,
        "delta": s["estimate"],
        "ci_95": [s["ci_low"], s["ci_high"]],
        "p_bootstrap": p_val,
        "n_boot": s["n_boot"],
    }
    if est_a is not None:
        entry["estimate_a"] = float(est_a)
    if est_b is not None:
        entry["estimate_b"] = float(est_b)
    return entry


def apply_holm_to_rows(rows: list[dict], alpha: float = SIGNIFICANCE_ALPHA) -> None:
    p_vals = [float(r["p_bootstrap"]) for r in rows]
    if rows and all(np.isfinite(p_vals)):
        adj = holm_bonferroni(p_vals)
    else:
        adj = np.full(len(rows), np.nan)
    for r, ph in zip(rows, adj):
        r["p_holm"] = float(ph)
        r["significant_holm_0.05"] = is_holm_significant(float(ph), alpha=alpha)


def evaluate_2x2_and_did(
    cells_mvec: dict[str, dict[str, np.ndarray]],
    metric_names: tuple[str, ...] = ALL_METRICS,
) -> dict:
    """Summarize 2x2 factorial table and 4 paired contrasts including DiD interaction."""
    cell_summary = {
        cname: summarize_cell(cells_mvec[cname], metric_names)
        for cname in ("Full@512", "Full@Full", "Dyn512@512", "Dyn512@Full")
    }
    contrasts_by_metric: dict[str, dict[str, dict]] = {}
    for m in metric_names:
        v_f512 = cells_mvec["Full@512"][m]
        v_ffull = cells_mvec["Full@Full"][m]
        v_d512 = cells_mvec["Dyn512@512"][m]
        v_dfull = cells_mvec["Dyn512@Full"][m]

        ok_f512 = cells_mvec["Full@512"][f"valid_{m}"]
        ok_ffull = cells_mvec["Full@Full"][f"valid_{m}"]
        ok_d512 = cells_mvec["Dyn512@512"][f"valid_{m}"]
        ok_dfull = cells_mvec["Dyn512@Full"][f"valid_{m}"]

        rows = [
            compute_paired_contrast_entry(
                "full_expansion",
                "Full@Full - Full@512",
                v_ffull - v_f512,
                ok_ffull & ok_f512,
                est_a=float(v_ffull[0]),
                est_b=float(v_f512[0]),
            ),
            compute_paired_contrast_entry(
                "dyn512_expansion",
                "Dyn512@Full - Dyn512@512",
                v_dfull - v_d512,
                ok_dfull & ok_d512,
                est_a=float(v_dfull[0]),
                est_b=float(v_d512[0]),
            ),
            compute_paired_contrast_entry(
                "cross_weight_full",
                "Dyn512@Full - Full@Full",
                v_dfull - v_ffull,
                ok_dfull & ok_ffull,
                est_a=float(v_dfull[0]),
                est_b=float(v_ffull[0]),
            ),
            compute_paired_contrast_entry(
                "did_interaction",
                "(Dyn512@Full - Dyn512@512) - (Full@Full - Full@512)",
                (v_dfull - v_d512) - (v_ffull - v_f512),
                ok_dfull & ok_d512 & ok_ffull & ok_f512,
                est_a=float((v_dfull - v_d512)[0]),
                est_b=float((v_ffull - v_f512)[0]),
            ),
        ]
        apply_holm_to_rows(rows)
        contrasts_by_metric[m] = {r["id"]: r for r in rows}

    return {"cells": cell_summary, "contrasts": contrasts_by_metric}


@torch.inference_mode()
def score_c17_unified_r6_abmil(
    c17_root: Path,
    ckpt_dir: Path,
    device: torch.device,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run forward-only inference for the 50 Unified R6 C17 ABMIL checkpoints on val & test 2x2."""
    t0 = time.perf_counter()
    feat_dir = c17_root / "features"

    # Preload all 500 slides onto GPU fp16 once (~7.5 GB VRAM) for ~25s total inference
    all_df = pd.read_csv(c17_root / "splits/all.csv", dtype={"slide_id": str, "patient": str})
    gpu_feats: dict[str, torch.Tensor] = {}
    for sid in all_df["slide_id"].astype(str):
        with h5py.File(io.BytesIO((feat_dir / f"{sid}.h5").read_bytes()), "r") as f:
            gpu_feats[sid] = torch.from_numpy(f["features"][:]).to(dtype=torch.float16, device=device)
    print(f"  Preloaded {len(gpu_feats)} C17 slides to {device} in {time.perf_counter() - t0:.1f}s", flush=True)

    val_rows: list[dict] = []
    test_rows: list[dict] = []

    for c in range(5):
        models_by_arm: dict[str, dict[int, tuple[PandaMIL, int]]] = {"full": {}, "cap512_dyn": {}}
        for arm, pat in [
            ("full", f"c17_unified_loco{c}_reference_s{{seed}}/best.pt"),
            ("cap512_dyn", f"c17_unified_loco{c}_cap512_dyn_s{{seed}}/best.pt"),
        ]:
            for seed in SEEDS:
                p = ckpt_dir / pat.format(seed=seed)
                if not p.exists():
                    raise FileNotFoundError(f"Missing Unified R6 checkpoint: {p}")
                ck = torch.load(p, map_location="cpu", weights_only=False)
                m = PandaMIL(**ck["config"]["model"])
                m.load_state_dict(ck["model"])
                models_by_arm[arm][seed] = (m.eval().to(device), int(ck.get("epoch", -1)))

        for part, target_rows in (("val", val_rows), ("test", test_rows)):
            meta_df = pd.read_csv(
                c17_root / f"splits/loco_center{c}/{part}.csv",
                dtype={"slide_id": str, "patient": str, "stage": str},
            )
            for row in meta_df.itertuples(index=False):
                sid = str(row.slide_id)
                x_full = gpu_feats[sid].float().unsqueeze(0)  # [1, N, D]
                ref_n = int(x_full.size(1))
                keep = min(ref_n, 512)
                # Build 10 cap512 views matching plan_a_score_all.py exact seed/tag
                cap_views = [
                    x_full[:, random_index(ref_n, keep, d, sid, "infer_cap512").to(device)]
                    for d in range(DRAWS)
                ]
                cap_batch = torch.cat(cap_views, dim=0)  # [10, keep, D]
                mask_full = torch.ones((1, ref_n), device=device, dtype=torch.bool)
                mask_cap = torch.ones((DRAWS, keep), device=device, dtype=torch.bool)
                log_denom_full = math.log(max(ref_n, 2))
                log_denom_cap = math.log(max(keep, 2))

                base = {
                    "dataset": "CAMELYON17",
                    "split": part,
                    "fold_center": c,
                    "center": int(row.center),
                    "slide_id": sid,
                    "patient": str(row.patient),
                    "label": int(row.label),
                    "stage": str(getattr(row, "stage", "none")).lower(),
                    "reference_count": ref_n,
                    "arch": "abmil_unified_r6",
                }
                if base["stage"] in ("nan", "none", ""):
                    base["stage"] = "negative" if base["label"] == 0 else "unknown"

                for arm in ("full", "cap512_dyn"):
                    for seed, (model, epoch) in models_by_arm[arm].items():
                        # Full view
                        _, logits_f, attn_f = model.encode(x_full, mask_full)
                        logit_f = float((logits_f[0, 1] - logits_f[0, 0]).item())
                        prob_f = float(logits_f.softmax(-1)[0, 1].item())
                        hf = shannon_entropy(attn_f[0])
                        target_rows.append(
                            {
                                **base,
                                "train_arm": arm,
                                "eval_policy": "full",
                                "draw": -1,
                                "seed": seed,
                                "epoch": epoch,
                                "selected_count": ref_n,
                                "logit": logit_f,
                                "probability": prob_f,
                                "attn_entropy": hf,
                                "attn_entropy_norm": hf / log_denom_full,
                            }
                        )
                        # Batched 10-draw cap512 view
                        _, logits_c, attn_c = model.encode(cap_batch, mask_cap)
                        logits_diff = (logits_c[:, 1] - logits_c[:, 0]).cpu().numpy()
                        probs_c = logits_c.softmax(-1)[:, 1].cpu().numpy()
                        w_c = attn_c.float().clamp_min(1e-12)
                        h_c = (-(w_c * w_c.log()).sum(dim=-1)).cpu().numpy()
                        for d in range(DRAWS):
                            target_rows.append(
                                {
                                    **base,
                                    "train_arm": arm,
                                    "eval_policy": "cap512",
                                    "draw": d,
                                    "seed": seed,
                                    "epoch": epoch,
                                    "selected_count": keep,
                                    "logit": float(logits_diff[d]),
                                    "probability": float(probs_c[d]),
                                    "attn_entropy": float(h_c[d]),
                                    "attn_entropy_norm": float(h_c[d] / log_denom_cap),
                                }
                            )
        print(f"  Scored Unified R6 C17 ABMIL fold {c} ({time.perf_counter() - t0:.1f}s)", flush=True)

    return pd.DataFrame(val_rows), pd.DataFrame(test_rows)


def load_existing_m2_predictions(pred_dir: Path, dataset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    names = ["camelyon16"] if dataset == "CAMELYON16" else [f"camelyon17_loco{i}" for i in range(5)]
    val_parts, test_parts = [], []
    for name in names:
        vp = pred_dir / f"{name}_val_predictions.csv.gz"
        tp = pred_dir / f"{name}_test_predictions.csv.gz"
        if not vp.exists() or not tp.exists():
            raise FileNotFoundError(f"Missing existing prediction file: {vp} / {tp}")
        val_parts.append(pd.read_csv(vp, dtype={"slide_id": str, "patient": str, "stage": str}))
        test_parts.append(pd.read_csv(tp, dtype={"slide_id": str, "patient": str, "stage": str}))
    vdf = pd.concat(val_parts, ignore_index=True)
    tdf = pd.concat(test_parts, ignore_index=True)
    vdf["stage"] = vdf["stage"].fillna("negative").astype(str).str.lower()
    tdf["stage"] = tdf["stage"].fillna("negative").astype(str).str.lower()
    return vdf, tdf


def _corr_and_slope(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 4 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return {
            "n": int(len(x)),
            "spearman_rho": float("nan"),
            "spearman_p": float("nan"),
            "ols_slope": float("nan"),
            "ols_se": float("nan"),
        }
    rho, pval = scipy_stats.spearmanr(x, y)
    reg = scipy_stats.linregress(x, y)
    return {
        "n": int(len(x)),
        "spearman_rho": float(rho),
        "spearman_p": float(pval),
        "ols_slope": float(reg.slope),
        "ols_intercept": float(reg.intercept),
        "ols_se": float(reg.stderr),
        "ols_p": float(reg.pvalue),
    }


def compute_mechanism_diagnostics(test_df: pd.DataFrame, arch_name: str) -> dict:
    """Compute class-conditional logit drift, log-ratio correlations, raw & normalized entropy vs log(N)."""
    sub_ref = test_df[(test_df.train_arm == "full") & (test_df.eval_policy == "full")]
    sub_dyn = test_df[(test_df.train_arm == "cap512_dyn") & (test_df.eval_policy == "full")]

    ref_s = sub_ref.groupby(["slide_id", "label", "stage", "reference_count"], as_index=False).agg(
        ref_logit=("logit", "mean"),
        ref_prob=("probability", "mean"),
        ref_entropy=("attn_entropy", "mean"),
        ref_entropy_norm=("attn_entropy_norm", "mean"),
    )
    dyn_s = sub_dyn.groupby(["slide_id", "label", "stage", "reference_count"], as_index=False).agg(
        logit=("logit", "mean"),
        prob=("probability", "mean"),
        entropy=("attn_entropy", "mean"),
        entropy_norm=("attn_entropy_norm", "mean"),
    ).merge(
        ref_s[["slide_id", "ref_logit", "ref_prob", "ref_entropy", "ref_entropy_norm"]],
        on="slide_id",
        validate="one_to_one",
    )
    dyn_s["log_ratio"] = np.log(dyn_s["reference_count"].astype(np.float64) / 512.0)
    dyn_s["log_n"] = np.log(dyn_s["reference_count"].astype(np.float64))
    dyn_s["delta_logit"] = dyn_s["logit"] - dyn_s["ref_logit"]
    dyn_s["delta_prob"] = dyn_s["prob"] - dyn_s["ref_prob"]
    dyn_s["delta_entropy"] = dyn_s["entropy"] - dyn_s["ref_entropy"]
    dyn_s["delta_entropy_norm"] = dyn_s["entropy_norm"] - dyn_s["ref_entropy_norm"]

    neg = dyn_s[dyn_s.label == 0]
    pos = dyn_s[dyn_s.label == 1]
    small = pos[pos.stage.isin(["micro", "itc"])]
    return {
        "arch": arch_name,
        "n_slides": int(len(dyn_s)),
        "n_neg": int(len(neg)),
        "n_pos": int(len(pos)),
        "n_small": int(len(small)),
        "neg_logit": {
            "ref_mean": float(neg.ref_logit.mean()),
            "dyn_mean": float(neg.logit.mean()),
            "delta_mean": float(neg.delta_logit.mean()),
            "delta_median": float(neg.delta_logit.median()),
            "ref_prob_mean": float(neg.ref_prob.mean()),
            "dyn_prob_mean": float(neg.prob.mean()),
            "delta_prob_mean": float(neg.delta_prob.mean()),
        },
        "pos_logit": {
            "ref_mean": float(pos.ref_logit.mean()),
            "dyn_mean": float(pos.logit.mean()),
            "delta_mean": float(pos.delta_logit.mean()),
            "delta_median": float(pos.delta_logit.median()),
            "ref_prob_mean": float(pos.ref_prob.mean()),
            "dyn_prob_mean": float(pos.prob.mean()),
            "delta_prob_mean": float(pos.delta_prob.mean()),
        },
        "small_pos_logit": {
            "dyn_mean": float(small.logit.mean()) if len(small) else float("nan"),
            "delta_mean": float(small.delta_logit.mean()) if len(small) else float("nan"),
        },
        "logit_vs_log_ratio_neg": _corr_and_slope(neg.log_ratio.to_numpy(), neg.logit.to_numpy()),
        "logit_vs_log_ratio_pos": _corr_and_slope(pos.log_ratio.to_numpy(), pos.logit.to_numpy()),
        "delta_logit_vs_log_ratio_neg": _corr_and_slope(neg.log_ratio.to_numpy(), neg.delta_logit.to_numpy()),
        "delta_logit_vs_log_ratio_pos": _corr_and_slope(pos.log_ratio.to_numpy(), pos.delta_logit.to_numpy()),
        "entropy_neg": {
            "ref_mean": float(neg.ref_entropy.mean()),
            "dyn_mean": float(neg.entropy.mean()),
            "ref_norm_mean": float(neg.ref_entropy_norm.mean()),
            "dyn_norm_mean": float(neg.entropy_norm.mean()),
            "delta_mean": float(neg.delta_entropy.mean()),
            "delta_norm_mean": float(neg.delta_entropy_norm.mean()),
            "vs_log_n": _corr_and_slope(neg.log_n.to_numpy(), neg.entropy.to_numpy()),
            "norm_vs_log_n": _corr_and_slope(neg.log_n.to_numpy(), neg.entropy_norm.to_numpy()),
            "ref_norm_vs_log_n": _corr_and_slope(neg.log_n.to_numpy(), neg.ref_entropy_norm.to_numpy()),
            "delta_entropy_vs_delta_logit": _corr_and_slope(neg.delta_entropy.to_numpy(), neg.delta_logit.to_numpy()),
        },
        "entropy_pos": {
            "ref_mean": float(pos.ref_entropy.mean()),
            "dyn_mean": float(pos.entropy.mean()),
            "ref_norm_mean": float(pos.ref_entropy_norm.mean()),
            "dyn_norm_mean": float(pos.entropy_norm.mean()),
            "delta_mean": float(pos.delta_entropy.mean()),
            "delta_norm_mean": float(pos.delta_entropy_norm.mean()),
            "vs_log_n": _corr_and_slope(pos.log_n.to_numpy(), pos.entropy.to_numpy()),
            "norm_vs_log_n": _corr_and_slope(pos.log_n.to_numpy(), pos.entropy_norm.to_numpy()),
            "ref_norm_vs_log_n": _corr_and_slope(pos.log_n.to_numpy(), pos.ref_entropy_norm.to_numpy()),
            "delta_entropy_vs_delta_logit": _corr_and_slope(pos.delta_entropy.to_numpy(), pos.delta_logit.to_numpy()),
        },
    }


def analyze_dataset_arch(
    dataset: str,
    arch_label: str,
    val_arch: pd.DataFrame,
    test_arch: pd.DataFrame,
    slides_df: pd.DataFrame,
    weights: np.ndarray,
    centers: list[int],
    center_indices: list[np.ndarray],
    loco_mean: bool,
) -> dict:
    """Run 2x2 factorial DiD, mechanism diagnostics, and symmetric L2-Platt + Spec95 for one arch."""
    # Helper to extract [K, N_c] prob & logit matrices per center for (train_arm, eval_policy)
    def get_cell_mvec(train_arm: str, eval_policy: str) -> dict[str, np.ndarray]:
        sub = test_arch[(test_arch.train_arm == train_arm) & (test_arch.eval_policy == eval_policy)]
        per_c = []
        for c, idx_c in zip(centers, center_indices):
            s_c = slides_df.iloc[idx_c]
            s_ids = s_c["slide_id"].tolist()
            y_c = s_c["label"].to_numpy(dtype=np.int64)
            st_c = s_c["stage"].astype(str).str.lower().to_numpy()
            small_c = (y_c == 1) & np.isin(st_c, ["micro", "itc"])
            micro_c = (y_c == 1) & (st_c == "micro")
            itc_c = (y_c == 1) & (st_c == "itc")

            gc = sub[sub.fold_center == c]
            piv_p = gc.pivot(index=["seed", "draw"], columns="slide_id", values="probability")[s_ids]
            piv_l = gc.pivot(index=["seed", "draw"], columns="slide_id", values="logit")[s_ids]
            per_c.append(
                evaluate_center_metrics(
                    piv_p.to_numpy(dtype=np.float64),
                    piv_l.to_numpy(dtype=np.float64),
                    y_c,
                    small_c,
                    micro_c,
                    itc_c,
                    weights[:, idx_c],
                )
            )
        return merge_loco_and_pooled_metrics(per_c, center_indices, slides_df, weights, loco_mean)

    # 2x2 factorial cells and DiD interaction
    cells_2x2 = {
        "Full@512": get_cell_mvec("full", "cap512"),
        "Full@Full": get_cell_mvec("full", "full"),
        "Dyn512@512": get_cell_mvec("cap512_dyn", "cap512"),
        "Dyn512@Full": get_cell_mvec("cap512_dyn", "full"),
    }
    res_2x2 = evaluate_2x2_and_did(cells_2x2)

    # Symmetric per-fold/per-seed val-only L2-Platt (l2=0.01) and val Spec>=95%
    per_c_sym: dict[str, list[dict[str, np.ndarray]]] = {
        "Full_Raw": [],
        "Full_Platt": [],
        "Dyn512_Raw": [],
        "Dyn512_Platt": [],
        "Full_Raw_Spec95": [],
        "Full_Platt_Spec95": [],
        "Dyn512_Raw_Spec95": [],
        "Dyn512_Platt_Spec95": [],
    }
    platt_params: dict[str, list[dict]] = {"Full_Platt": [], "Dyn512_Platt": []}
    spec95_thresholds: dict[str, list[float]] = {
        "Full_Raw": [],
        "Full_Platt": [],
        "Dyn512_Raw": [],
        "Dyn512_Platt": [],
    }

    for c, idx_c in zip(centers, center_indices):
        s_c = slides_df.iloc[idx_c]
        s_ids = s_c["slide_id"].tolist()
        y_c = s_c["label"].to_numpy(dtype=np.int64)
        st_c = s_c["stage"].astype(str).str.lower().to_numpy()
        small_c = (y_c == 1) & np.isin(st_c, ["micro", "itc"])
        micro_c = (y_c == 1) & (st_c == "micro")
        itc_c = (y_c == 1) & (st_c == "itc")
        ref_sizes_c = s_c["reference_count"].to_numpy(dtype=np.float64)
        w_c = weights[:, idx_c]

        for arm, raw_key, platt_key in [
            ("full", "Full_Raw", "Full_Platt"),
            ("cap512_dyn", "Dyn512_Raw", "Dyn512_Platt"),
        ]:
            vc = val_arch[(val_arch.fold_center == c) & (val_arch.train_arm == arm) & (val_arch.eval_policy == "full")]
            tc = test_arch[(test_arch.fold_center == c) & (test_arch.train_arm == arm) & (test_arch.eval_policy == "full")]
            piv_p = tc.pivot(index="seed", columns="slide_id", values="probability")[s_ids].loc[list(SEEDS)]
            piv_l = tc.pivot(index="seed", columns="slide_id", values="logit")[s_ids].loc[list(SEEDS)]

            raw_p = piv_p.to_numpy(dtype=np.float64)
            raw_l = piv_l.to_numpy(dtype=np.float64)
            platt_l_rows, platt_p_rows = [], []
            tau_raw_s95, tau_platt_s95 = [], []

            for si, seed in enumerate(SEEDS):
                vs = vc[vc.seed == seed]
                v_logits = vs["logit"].to_numpy(dtype=np.float64)
                v_probs = vs["probability"].to_numpy(dtype=np.float64)
                v_labels = vs["label"].to_numpy(dtype=np.int64)
                v_sizes = vs["reference_count"].to_numpy(dtype=np.float64)

                cal = fit_calibrator(
                    logits=v_logits,
                    labels=v_labels,
                    bag_sizes=v_sizes,
                    method="platt",
                    l2=1e-2,
                )
                platt_params[platt_key].append({"fold_center": int(c), "seed": int(seed), **cal.to_dict()})

                # Transform test logits/probs
                z_test_cal = cal.transform_logits(raw_l[si], ref_sizes_c)
                p_test_cal = logit_to_prob(z_test_cal)
                platt_l_rows.append(z_test_cal)
                platt_p_rows.append(p_test_cal)

                # Val-only Spec >= 95% thresholds (raw and Platt-calibrated val probs)
                v_probs_cal = cal.predict_proba(v_logits, v_sizes)
                t_raw = fit_spec_threshold(v_probs, v_labels, target_spec=0.95)
                t_platt = fit_spec_threshold(v_probs_cal, v_labels, target_spec=0.95)
                tau_raw_s95.append(t_raw)
                tau_platt_s95.append(t_platt)
                spec95_thresholds[raw_key].append(t_raw)
                spec95_thresholds[platt_key].append(t_platt)

            platt_l = np.vstack(platt_l_rows)
            platt_p = np.vstack(platt_p_rows)

            per_c_sym[raw_key].append(evaluate_center_metrics(raw_p, raw_l, y_c, small_c, micro_c, itc_c, w_c))
            per_c_sym[platt_key].append(evaluate_center_metrics(platt_p, platt_l, y_c, small_c, micro_c, itc_c, w_c))
            per_c_sym[f"{raw_key}_Spec95"].append(
                evaluate_center_metrics(raw_p, raw_l, y_c, small_c, micro_c, itc_c, w_c, np.array(tau_raw_s95))
            )
            per_c_sym[f"{platt_key}_Spec95"].append(
                evaluate_center_metrics(platt_p, platt_l, y_c, small_c, micro_c, itc_c, w_c, np.array(tau_platt_s95))
            )

    sym_mvec = {
        k: merge_loco_and_pooled_metrics(v, center_indices, slides_df, weights, loco_mean)
        for k, v in per_c_sym.items()
    }

    # Summarize symmetric Platt calibration cells & contrasts at tau=0.5
    sym_cells = {
        k: summarize_cell(sym_mvec[k], ALL_METRICS)
        for k in ("Full_Raw", "Full_Platt", "Dyn512_Raw", "Dyn512_Platt")
    }
    sym_pairs = [
        ("dyn_platt_minus_full_platt", "Dyn512_Platt", "Full_Platt"),
        ("dyn_platt_minus_dyn_raw", "Dyn512_Platt", "Dyn512_Raw"),
        ("full_platt_minus_full_raw", "Full_Platt", "Full_Raw"),
        ("dyn_raw_minus_full_raw", "Dyn512_Raw", "Full_Raw"),
    ]
    sym_contrasts: dict[str, dict[str, dict]] = {}
    for m in ALL_METRICS:
        rows = []
        for cid, ca, cb in sym_pairs:
            va, vb = sym_mvec[ca][m], sym_mvec[cb][m]
            vld = sym_mvec[ca][f"valid_{m}"] & sym_mvec[cb][f"valid_{m}"]
            rows.append(
                compute_paired_contrast_entry(cid, f"{ca} - {cb}", va - vb, vld, est_a=float(va[0]), est_b=float(vb[0]))
            )
        apply_holm_to_rows(rows)
        sym_contrasts[m] = {r["id"]: r for r in rows}

    # Summarize val Spec>=95% cells & contrasts
    spec95_cells = {
        k: summarize_cell(sym_mvec[k], SPEC95_METRICS)
        for k in ("Full_Raw_Spec95", "Full_Platt_Spec95", "Dyn512_Raw_Spec95", "Dyn512_Platt_Spec95")
    }
    spec95_pairs = [
        ("dyn_platt_minus_full_platt_spec95", "Dyn512_Platt_Spec95", "Full_Platt_Spec95"),
        ("dyn_raw_minus_full_raw_spec95", "Dyn512_Raw_Spec95", "Full_Raw_Spec95"),
        ("dyn_platt_minus_dyn_raw_spec95", "Dyn512_Platt_Spec95", "Dyn512_Raw_Spec95"),
        ("full_platt_minus_full_raw_spec95", "Full_Platt_Spec95", "Full_Raw_Spec95"),
    ]
    spec95_contrasts: dict[str, dict[str, dict]] = {}
    for m in SPEC95_METRICS:
        rows = []
        for cid, ca, cb in spec95_pairs:
            va, vb = sym_mvec[ca][m], sym_mvec[cb][m]
            vld = sym_mvec[ca][f"valid_{m}"] & sym_mvec[cb][f"valid_{m}"]
            rows.append(
                compute_paired_contrast_entry(cid, f"{ca} - {cb}", va - vb, vld, est_a=float(va[0]), est_b=float(vb[0]))
            )
        apply_holm_to_rows(rows)
        spec95_contrasts[m] = {r["id"]: r for r in rows}

    mech = compute_mechanism_diagnostics(test_arch, arch_label)

    # 10-draw (Mean / Max / Noisy-OR) vs Full and vs 1-draw (Full-trained cap512)
    per_c_m1: dict[str, list[dict[str, np.ndarray]]] = {
        "Full": [],
        "Cap512_1draw": [],
        "Cap512_10draw_Mean": [],
        "Cap512_10draw_Max": [],
        "Cap512_10draw_NoisyOR": [],
    }
    sub_full_t = test_arch[(test_arch.train_arm == "full") & (test_arch.eval_policy == "full")]
    sub_cap_t = test_arch[(test_arch.train_arm == "full") & (test_arch.eval_policy == "cap512")]
    for c, idx_c in zip(centers, center_indices):
        s_c = slides_df.iloc[idx_c]
        s_ids = s_c["slide_id"].tolist()
        y_c = s_c["label"].to_numpy(dtype=np.int64)
        st_c = s_c["stage"].astype(str).str.lower().to_numpy()
        small_c = (y_c == 1) & np.isin(st_c, ["micro", "itc"])
        micro_c = (y_c == 1) & (st_c == "micro")
        itc_c = (y_c == 1) & (st_c == "itc")
        w_c = weights[:, idx_c]

        gf = sub_full_t[sub_full_t.fold_center == c]
        pf = gf.pivot(index="seed", columns="slide_id", values="probability")[s_ids].loc[list(SEEDS)].to_numpy(dtype=np.float64)
        lf = gf.pivot(index="seed", columns="slide_id", values="logit")[s_ids].loc[list(SEEDS)].to_numpy(dtype=np.float64)
        per_c_m1["Full"].append(evaluate_center_metrics(pf, lf, y_c, small_c, micro_c, itc_c, w_c))

        gc = sub_cap_t[sub_cap_t.fold_center == c]
        piv_cp = gc.pivot(index=["seed", "draw"], columns="slide_id", values="probability")[s_ids]
        piv_cl = gc.pivot(index=["seed", "draw"], columns="slide_id", values="logit")[s_ids]
        # Reshape to [S, D, N_c]
        s_count = len(SEEDS)
        d_count = DRAWS
        p_sdn = np.stack(
            [piv_cp.loc[s].to_numpy(dtype=np.float64) for s in SEEDS],
            axis=0,
        )  # [S, D, N_c]
        l_sdn = np.stack(
            [piv_cl.loc[s].to_numpy(dtype=np.float64) for s in SEEDS],
            axis=0,
        )
        assert p_sdn.shape == (s_count, d_count, len(s_ids))
        per_c_m1["Cap512_1draw"].append(
            evaluate_center_metrics(
                p_sdn.reshape(-1, len(s_ids)),
                l_sdn.reshape(-1, len(s_ids)),
                y_c,
                small_c,
                micro_c,
                itc_c,
                w_c,
            )
        )
        for tag, arr_sn in [
            ("Cap512_10draw_Mean", p_sdn.mean(axis=1)),
            ("Cap512_10draw_Max", p_sdn.max(axis=1)),
            ("Cap512_10draw_NoisyOR", noisy_or_aggregate(p_sdn, axis=1)),
        ]:
            clipped = np.clip(arr_sn, 1e-7, 1.0 - 1e-7)
            logit_sn = np.log(clipped / (1.0 - clipped))
            per_c_m1[tag].append(evaluate_center_metrics(arr_sn, logit_sn, y_c, small_c, micro_c, itc_c, w_c))

    m1_mvec = {
        k: merge_loco_and_pooled_metrics(v, center_indices, slides_df, weights, loco_mean)
        for k, v in per_c_m1.items()
    }
    m1_cells = {k: summarize_cell(m1_mvec[k], ALL_METRICS) for k in per_c_m1}
    m1_pairs = [
        ("cap512_1draw_vs_full", "Cap512_1draw", "Full"),
        ("cap512_10draw_mean_vs_full", "Cap512_10draw_Mean", "Full"),
        ("cap512_10draw_mean_vs_1draw", "Cap512_10draw_Mean", "Cap512_1draw"),
        ("cap512_10draw_max_vs_full", "Cap512_10draw_Max", "Full"),
        ("cap512_10draw_max_vs_1draw", "Cap512_10draw_Max", "Cap512_1draw"),
        ("cap512_10draw_or_vs_full", "Cap512_10draw_NoisyOR", "Full"),
        ("cap512_10draw_or_vs_1draw", "Cap512_10draw_NoisyOR", "Cap512_1draw"),
    ]
    m1_contrasts: dict[str, dict[str, dict]] = {}
    for m in ALL_METRICS:
        rows = []
        for cid, ca, cb in m1_pairs:
            va, vb = m1_mvec[ca][m], m1_mvec[cb][m]
            vld = m1_mvec[ca][f"valid_{m}"] & m1_mvec[cb][f"valid_{m}"]
            rows.append(
                compute_paired_contrast_entry(cid, f"{ca} - {cb}", va - vb, vld, est_a=float(va[0]), est_b=float(vb[0]))
            )
        apply_holm_to_rows(rows)
        m1_contrasts[m] = {r["id"]: r for r in rows}

    return {
        "dataset": dataset,
        "arch": arch_label,
        "factorial_2x2": res_2x2,
        "symmetric_platt_tau05": {
            "cells": sym_cells,
            "contrasts": sym_contrasts,
            "platt_param_medians": {
                k: {
                    "a_median": float(np.median([p["a"] for p in plist])),
                    "b_median": float(np.median([p["b"] for p in plist])),
                }
                for k, plist in platt_params.items()
            },
        },
        "val_spec95": {
            "cells": spec95_cells,
            "contrasts": spec95_contrasts,
            "threshold_medians": {k: float(np.median(v)) for k, v in spec95_thresholds.items()},
        },
        "m1_10draw_audit": {
            "cells": m1_cells,
            "contrasts": m1_contrasts,
        },
        "mechanism_diagnostics": mech,
    }


def add_joint_3arch_holm(dataset_block: dict, arch_order: tuple[str, ...]) -> dict:
    """Apply joint 3-architecture Holm correction for key cross-architecture contrasts."""
    joint: dict[str, dict] = {}
    for family_name, section, contrast_id, metrics in [
        ("did_interaction_3arch", "factorial_2x2", "did_interaction", ("auroc", "bacc", "spec", "small_sens", "micro_sens", "ece", "brier", "nll")),
        ("dyn_platt_minus_full_platt_3arch", "symmetric_platt_tau05", "dyn_platt_minus_full_platt", ("auroc", "bacc", "sens", "spec", "small_sens", "micro_sens", "itc_sens", "ece", "brier", "nll")),
        ("dyn_platt_minus_full_platt_spec95_3arch", "val_spec95", "dyn_platt_minus_full_platt_spec95", ("bacc", "sens", "spec", "small_sens", "micro_sens", "itc_sens")),
    ]:
        joint[family_name] = {}
        for m in metrics:
            items = []
            for a in arch_order:
                c = dataset_block[a][section]["contrasts"][m][contrast_id]
                items.append((a, float(c["p_bootstrap"])))
            p_vals = [p for _, p in items]
            if all(np.isfinite(p_vals)):
                adj = holm_bonferroni(p_vals)
            else:
                adj = np.full(len(p_vals), np.nan)
            joint[family_name][m] = {
                a: {
                    "p_bootstrap": p,
                    "p_holm_3arch": float(ph),
                    "significant_holm_3arch_0.05": is_holm_significant(float(ph)),
                }
                for (a, p), ph in zip(items, adj)
            }
    return joint


def run_reconciliation_checks(
    c17_results: dict,
    c16_results: dict,
    ckpt_cmp_json: Path,
    align_json: Path,
    m2_summary_json: Path,
) -> dict:
    """Strictly verify all point estimates against existing frozen truth artifacts (< 1e-4)."""
    checks: dict[str, dict[str, float | bool]] = {}

    def _add(name: str, new_val: float, ref_val: float, tol: float = 1e-4) -> None:
        diff = abs(float(new_val) - float(ref_val))
        checks[name] = {"new": float(new_val), "ref": float(ref_val), "abs_diff": diff, "pass": diff < tol}

    # 1. Unified R6 C17 ABMIL 2x2 vs c17_unified_checkpoint_comparison.json
    if ckpt_cmp_json.exists():
        cmp_d = json.loads(ckpt_cmp_json.read_text(encoding="utf-8"))["unified_r6"]["cells"]
        ab_2x2 = c17_results["abmil_unified_r6"]["factorial_2x2"]["cells"]
        for cell_new, cell_ref in [
            ("Full@Full", "ref_full"),
            ("Full@512", "ref_cap512"),
            ("Dyn512@512", "dyn512_infer_512"),
            ("Dyn512@Full", "dyn512_infer_full"),
        ]:
            for m in ("auroc", "bacc", "sens", "spec", "small_sens"):
                _add(f"c17_ur6_2x2_{cell_new}_{m}", ab_2x2[cell_new][m]["estimate"], cmp_d[cell_ref][m]["estimate"])
            for m in ("ece", "brier"):
                _add(f"c17_ur6_2x2_{cell_new}_{m}", ab_2x2[cell_new][m]["estimate"], cmp_d[cell_ref][m])

    # 2. Unified R6 C17 ABMIL Platt vs c17_unified_r6_full_alignment.json
    if align_json.exists():
        cb = json.loads(align_json.read_text(encoding="utf-8"))["table4_and_s9_and_fig4b"]["c17_abmil_calibration_benchmark"]
        ab_sym = c17_results["abmil_unified_r6"]["symmetric_platt_tau05"]["cells"]
        for cell_new, rk, mn in [
            ("Full_Raw", "abmil__Ref_full_fullval", "raw"),
            ("Full_Platt", "abmil__Ref_full_fullval", "platt"),
            ("Dyn512_Raw", "abmil__M2_dyn512_fullval", "raw"),
            ("Dyn512_Platt", "abmil__M2_dyn512_fullval", "platt"),
        ]:
            ref_m = cb[rk]["methods"][mn]
            for m in ("auroc", "bacc", "sens", "spec", "small_sens", "ece", "brier", "nll"):
                _add(f"c17_ur6_calib_{cell_new}_{m}", ab_sym[cell_new][m]["estimate"], ref_m[m])

    # 3. C17 TransMIL/DSMIL and C16 all 3 archs vs m2_calibration/summary.json
    if m2_summary_json.exists():
        m2_cb = json.loads(m2_summary_json.read_text(encoding="utf-8"))["calibration_benchmark"]
        for ds_name, res_ds, arch_list in [
            ("CAMELYON17", c17_results, ("transmil", "dsmil")),
            ("CAMELYON16", c16_results, ("abmil", "transmil", "dsmil")),
        ]:
            for ak in arch_list:
                sym = res_ds[ak]["symmetric_platt_tau05"]["cells"]
                for cell_new, rk, mn in [
                    ("Full_Raw", f"{ak}__Ref_full_fullval", "raw"),
                    ("Full_Platt", f"{ak}__Ref_full_fullval", "platt"),
                    ("Dyn512_Raw", f"{ak}__M2_dyn512_fullval", "raw"),
                    ("Dyn512_Platt", f"{ak}__M2_dyn512_fullval", "platt"),
                ]:
                    ref_m = m2_cb[ds_name][rk]["methods"][mn]
                    for m in ("auroc", "bacc", "sens", "spec", "small_sens", "ece", "brier", "nll"):
                        _add(f"{ds_name}_{ak}_{cell_new}_{m}", sym[cell_new][m]["estimate"], ref_m[m])

    max_diff = max(v["abs_diff"] for v in checks.values()) if checks else 0.0
    all_pass = all(v["pass"] for v in checks.values())
    failed = {k: v for k, v in checks.items() if not v["pass"]}
    return {
        "n_checks": len(checks),
        "all_pass": bool(all_pass),
        "max_abs_diff": float(max_diff),
        "failed": failed,
    }


def parse_args() -> argparse.Namespace:
    default_c17_root = Path(os.environ.get("BAGSHIFT_DATA_ROOT", "./data")) / "CAMELYON17/features_bagshift"
    default_ckpt_dir = (
        Path(os.environ.get("BAGSHIFT_ARTIFACT_ROOT", str(ROOT / "artifacts")))
        / "plan_a/theory_and_debt/checkpoints"
    )
    default_pred_dir = ROOT / "artifacts/results/plan_a/m2_calibration/predictions"
    default_out = ROOT / "artifacts/results/plan_a/revision_r2/r2_m2_2x2_and_symmetric_calib.json"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c17-root", type=Path, default=default_c17_root)
    parser.add_argument("--ckpt-dir", type=Path, default=default_ckpt_dir)
    parser.add_argument("--pred-dir", type=Path, default=default_pred_dir)
    parser.add_argument("--out-json", type=Path, default=default_out)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    print(f"=== Three-Architecture 2x2 DiD + Symmetric L2-Platt + Spec95 (device={device}, B={args.n_boot}) ===", flush=True)

    # 1. Score Unified R6 C17 ABMIL (50 checkpoints, forward-only)
    print("\n[1/4] Scoring Unified R6 C17 ABMIL 2x2 (val + test)...", flush=True)
    v_ur6, t_ur6 = score_c17_unified_r6_abmil(args.c17_root, args.ckpt_dir, device)

    # 2. Load existing TransMIL & DSMIL predictions on C17
    print("\n[2/4] Loading existing C17 TransMIL & DSMIL prediction tables...", flush=True)
    v_c17_all, t_c17_all = load_existing_m2_predictions(args.pred_dir, "CAMELYON17")

    # Canonical C17 slide table & paired patient-cluster bootstrap weights (via bagshift.stats)
    c17_slides = (
        t_ur6[(t_ur6.train_arm == "full") & (t_ur6.eval_policy == "full") & (t_ur6.seed == SEEDS[0])]
        .drop_duplicates("slide_id")
        .sort_values(["center", "slide_id"])
        .reset_index(drop=True)
    )
    c17_weights = paired_bootstrap_weights(
        c17_slides,
        n_boot=args.n_boot,
        seed=BOOT_SEED,
        stratify_col="label",
        cluster_col="patient",
        center_col="center",
    )
    c17_centers = [0, 1, 2, 3, 4]
    c17_center_idx = [np.flatnonzero(c17_slides["center"].to_numpy() == c) for c in c17_centers]

    print("\n[3/4] Running paired bootstrap (C17: Unified R6 ABMIL, TransMIL, DSMIL)...", flush=True)
    c17_results = {
        "abmil_unified_r6": analyze_dataset_arch(
            "CAMELYON17", "abmil_unified_r6", v_ur6, t_ur6, c17_slides, c17_weights, c17_centers, c17_center_idx, True
        ),
        "transmil": analyze_dataset_arch(
            "CAMELYON17",
            "transmil",
            v_c17_all[v_c17_all.arch == "transmil"],
            t_c17_all[t_c17_all.arch == "transmil"],
            c17_slides,
            c17_weights,
            c17_centers,
            c17_center_idx,
            True,
        ),
        "dsmil": analyze_dataset_arch(
            "CAMELYON17",
            "dsmil",
            v_c17_all[v_c17_all.arch == "dsmil"],
            t_c17_all[t_c17_all.arch == "dsmil"],
            c17_slides,
            c17_weights,
            c17_centers,
            c17_center_idx,
            True,
        ),
    }
    c17_joint_holm = add_joint_3arch_holm(c17_results, ("abmil_unified_r6", "transmil", "dsmil"))

    # 4. Also analyze CAMELYON16 (all 3 archs, already Round 6 on disk)
    print("\n[4/4] Running paired bootstrap (C16: ABMIL, TransMIL, DSMIL)...", flush=True)
    v_c16_all, t_c16_all = load_existing_m2_predictions(args.pred_dir, "CAMELYON16")
    c16_slides = (
        t_c16_all[
            (t_c16_all.arch == "abmil")
            & (t_c16_all.train_arm == "full")
            & (t_c16_all.eval_policy == "full")
            & (t_c16_all.seed == SEEDS[0])
        ]
        .drop_duplicates("slide_id")
        .sort_values("slide_id")
        .reset_index(drop=True)
    )
    c16_weights = paired_bootstrap_weights(
        c16_slides,
        n_boot=args.n_boot,
        seed=BOOT_SEED,
        stratify_col="label",
        cluster_col=None,
        center_col=None,
    )
    c16_centers = [-1]
    c16_center_idx = [np.arange(len(c16_slides))]
    c16_results = {
        ak: analyze_dataset_arch(
            "CAMELYON16",
            ak,
            v_c16_all[v_c16_all.arch == ak],
            t_c16_all[t_c16_all.arch == ak],
            c16_slides,
            c16_weights,
            c16_centers,
            c16_center_idx,
            False,
        )
        for ak in ("abmil", "transmil", "dsmil")
    }
    c16_joint_holm = add_joint_3arch_holm(c16_results, ("abmil", "transmil", "dsmil"))

    # Strict reconciliation against existing frozen truth artifacts
    reconcile = run_reconciliation_checks(
        c17_results,
        c16_results,
        ROOT / "artifacts/results/plan_a/theory_and_debt/c17_unified_checkpoint_comparison.json",
        ROOT / "artifacts/results/plan_a/revision_t1t2/c17_unified_r6_full_alignment.json",
        ROOT / "artifacts/results/plan_a/m2_calibration/summary.json",
    )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol": {
            "n_boot": int(args.n_boot),
            "boot_seed": int(BOOT_SEED),
            "p_method": "centered_null_two_sided",
            "correction": "holm_bonferroni",
            "platt_l2": 0.01,
            "val_spec_target": 0.95,
            "seeds": list(SEEDS),
            "draws_cap512": DRAWS,
            "selector_seed": SELECTOR_SEED,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        },
        "reconciliation_checks": reconcile,
        "CAMELYON17": {
            "n_slides": int(len(c17_slides)),
            "n_pos": int((c17_slides.label == 1).sum()),
            "n_neg": int((c17_slides.label == 0).sum()),
            "n_small": int(((c17_slides.label == 1) & c17_slides.stage.isin(["micro", "itc"])).sum()),
            "n_micro": int(((c17_slides.label == 1) & (c17_slides.stage == "micro")).sum()),
            "n_itc": int(((c17_slides.label == 1) & (c17_slides.stage == "itc")).sum()),
            "architectures": c17_results,
            "joint_3arch_holm": c17_joint_holm,
        },
        "CAMELYON16": {
            "n_slides": int(len(c16_slides)),
            "n_pos": int((c16_slides.label == 1).sum()),
            "n_neg": int((c16_slides.label == 0).sum()),
            "n_small": int(((c16_slides.label == 1) & c16_slides.stage.isin(["micro", "itc"])).sum()),
            "n_micro": int(((c16_slides.label == 1) & (c16_slides.stage == "micro")).sum()),
            "architectures": c16_results,
            "joint_3arch_holm": c16_joint_holm,
        },
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {args.out_json} in {time.perf_counter() - t0:.1f}s", flush=True)
    print(
        f"Reconciliation checks: {reconcile['n_checks']} checks, all_pass={reconcile['all_pass']}, "
        f"max_abs_diff={reconcile['max_abs_diff']:.2e}",
        flush=True,
    )
    if reconcile["failed"]:
        print("FAILED RECONCILIATION:", json.dumps(reconcile["failed"], indent=2), flush=True)

    # Print concise highlights for verification
    for arch in ("abmil_unified_r6", "transmil", "dsmil"):
        r = c17_results[arch]
        print(f"\n=== C17 {arch} ===")
        for cell in ("Full@512", "Full@Full", "Dyn512@512", "Dyn512@Full"):
            c = r["factorial_2x2"]["cells"][cell]
            print(
                f"  2x2 {cell:12s}: AUC={c['auroc']['estimate']:5.2f} BAcc={c['bacc']['estimate']:5.2f} "
                f"Spec={c['spec']['estimate']:5.2f} Small={c['small_sens']['estimate']:5.2f} "
                f"Micro={c['micro_sens']['estimate']:5.2f} ITC={c['itc_sens']['estimate']:5.2f} "
                f"ECE={c['ece']['estimate']:.4f} Brier={c['brier']['estimate']:.4f}"
            )
        did = r["factorial_2x2"]["contrasts"]
        print(
            f"  DiD: AUC={did['auroc']['did_interaction']['delta']:+.2f} (p={did['auroc']['did_interaction']['p_bootstrap']:.4f}), "
            f"BAcc={did['bacc']['did_interaction']['delta']:+.2f} (p={did['bacc']['did_interaction']['p_bootstrap']:.4f}), "
            f"Spec={did['spec']['did_interaction']['delta']:+.2f} (p={did['spec']['did_interaction']['p_bootstrap']:.4f}), "
            f"ECE={did['ece']['did_interaction']['delta']:+.4f} (p={did['ece']['did_interaction']['p_bootstrap']:.4f})"
        )
        sp = r["symmetric_platt_tau05"]["contrasts"]
        print(
            f"  Dyn+Platt - Full+Platt (tau=0.5): "
            f"BAcc={sp['bacc']['dyn_platt_minus_full_platt']['delta']:+.2f} {sp['bacc']['dyn_platt_minus_full_platt']['ci_95']} (p={sp['bacc']['dyn_platt_minus_full_platt']['p_bootstrap']:.4f}), "
            f"Spec={sp['spec']['dyn_platt_minus_full_platt']['delta']:+.2f}, "
            f"Small={sp['small_sens']['dyn_platt_minus_full_platt']['delta']:+.2f}, "
            f"Micro={sp['micro_sens']['dyn_platt_minus_full_platt']['delta']:+.2f}, "
            f"ECE={sp['ece']['dyn_platt_minus_full_platt']['delta']:+.4f}, "
            f"Brier={sp['brier']['dyn_platt_minus_full_platt']['delta']:+.4f}"
        )
        s95 = r["val_spec95"]["contrasts"]
        print(
            f"  Dyn+Platt - Full+Platt (Spec>=95%): "
            f"Spec={s95['spec']['dyn_platt_minus_full_platt_spec95']['delta']:+.2f}, "
            f"Sens={s95['sens']['dyn_platt_minus_full_platt_spec95']['delta']:+.2f}, "
            f"Small={s95['small_sens']['dyn_platt_minus_full_platt_spec95']['delta']:+.2f}, "
            f"Micro={s95['micro_sens']['dyn_platt_minus_full_platt_spec95']['delta']:+.2f} "
            f"(p={s95['micro_sens']['dyn_platt_minus_full_platt_spec95']['p_bootstrap']:.4f})"
        )


if __name__ == "__main__":
    main()
