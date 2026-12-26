#!/usr/bin/env python3
"""Two-layer hierarchical bootstrap (seed x patient-cluster) for M2 and L2-Platt calibration.

Computes exact per-seed and two-layer hierarchical cluster bootstrap inference (B=5,000,
fixed seed 3407; outer layer resamples the 5 training seeds with replacement, inner layer
resamples patient groups within each medical center with replacement) on CAMELYON17 5-center
LOCO across all three core MIL architectures (ABMIL under the unified validation-selection
rule, TransMIL, and DSMIL bag_only), plus the seven-configuration L2-Platt vs Raw audit and
formal TOST equivalence bounds for DSMIL balanced accuracy.

Zero model retraining:
  - TransMIL and DSMIL on CAMELYON17 and ABMIL on CAMELYON16 load existing slide-level
    prediction tables from ``--pred-dir``.
  - Unified validation-selection CAMELYON17 ABMIL runs forward-only inference on the 50
    existing checkpoints (25 full-bag reference + 25 dynamic-512) for full, 10-draw cap-512,
    and 10-draw feature k-center 512 views.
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
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bagshift.calibration import (  # noqa: E402
    fit_calibrator,
    fit_spec_threshold,
    logit_to_prob,
    prob_to_logit,
)
from bagshift.panda.data import select_instances  # noqa: E402
from bagshift.panda.model import PandaMIL  # noqa: E402
from bagshift.policies import stable_seed  # noqa: E402
from bagshift.stats import (  # noqa: E402
    SIGNIFICANCE_ALPHA,
    cell_matrices,
    centered_bootstrap_p,
    holm_bonferroni,
    is_holm_significant,
    paired_bootstrap_weights,
)

SEEDS = (17, 101, 911, 2027, 3407)
DRAWS = 10
SELECTOR_SEED = 2718
DEFAULT_N_BOOT = 5000
DEFAULT_BOOT_SEED = 3407

CORE_METRICS = (
    "auroc",
    "bacc",
    "sens",
    "spec",
    "small_sens",
    "micro_sens",
    "itc_sens",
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
)
CALIB_METRICS = (
    "auroc",
    "bacc",
    "sens",
    "spec",
    "small_sens",
    "ece",
    "brier",
    "nll",
)


def random_index(n: int, k: int, draw: int, sid: str, tag: str) -> torch.Tensor:
    rng = random.Random(stable_seed(SELECTOR_SEED, draw, sid, tag))
    return torch.tensor(sorted(rng.sample(range(n), k)), dtype=torch.long)


def weighted_ece_boot(
    probs_2d: np.ndarray, labels: np.ndarray, weights: np.ndarray, n_bins: int = 10
) -> np.ndarray:
    """Exact weighted 10-bin ECE averaged across K draw cells for each bootstrap replicate [B+1]."""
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


def evaluate_center_single_seed(
    probs_dn: np.ndarray,
    logits_dn: np.ndarray,
    labels: np.ndarray,
    small_mask: np.ndarray,
    micro_mask: np.ndarray,
    itc_mask: np.ndarray,
    weights: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, np.ndarray]:
    """Compute [B+1] bootstrap vectors for one seed (averaging across D draws if present)."""
    probs = np.asarray(probs_dn, dtype=np.float64)
    logits = np.asarray(logits_dn, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if probs.ndim == 1:
        probs = probs[None, :]
        logits = logits[None, :]

    comp, _ = cell_matrices(probs, y, threshold=threshold)
    hit_pos = (probs >= float(threshold)).astype(np.float64).mean(axis=0)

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


def evaluate_center_per_seed(
    probs_by_seed: list[np.ndarray],
    logits_by_seed: list[np.ndarray],
    labels: np.ndarray,
    small_mask: np.ndarray,
    micro_mask: np.ndarray,
    itc_mask: np.ndarray,
    weights: np.ndarray,
    thresholds: list[float] | None = None,
) -> dict[str, np.ndarray]:
    """Return per-seed [S, B+1] metric arrays and shared [B+1] validity masks for one center."""
    s_results = []
    for si in range(len(probs_by_seed)):
        thr = 0.5 if thresholds is None else float(thresholds[si])
        s_results.append(
            evaluate_center_single_seed(
                probs_by_seed[si],
                logits_by_seed[si],
                labels,
                small_mask,
                micro_mask,
                itc_mask,
                weights,
                threshold=thr,
            )
        )
    out: dict[str, np.ndarray] = {}
    for m in CORE_METRICS:
        out[m] = np.stack([d[m] for d in s_results], axis=0)  # [S, B+1]
        out[f"valid_{m}"] = s_results[0][f"valid_{m}"]       # [B+1]
    return out


def merge_loco_per_seed(
    per_center: list[dict[str, np.ndarray]],
    loco_mean: bool = True,
) -> dict[str, np.ndarray]:
    """Merge per-center [S, B+1] metric matrices into cohort [S, B+1] matrices."""
    merged: dict[str, np.ndarray] = {}
    if loco_mean and len(per_center) > 1:
        for m in CORE_METRICS:
            merged[m] = np.mean([d[m] for d in per_center], axis=0)
            merged[f"valid_{m}"] = np.all([d[f"valid_{m}"] for d in per_center], axis=0)
    else:
        for m in CORE_METRICS:
            merged[m] = per_center[0][m]
            merged[f"valid_{m}"] = per_center[0][f"valid_{m}"]
    return merged


def generate_outer_seed_weights(n_seeds: int, n_boot: int, seed: int) -> np.ndarray:
    """Generate outer-layer seed resampling weights of shape [n_boot, n_seeds], rows summing to 1."""
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n_seeds, np.full(n_seeds, 1.0 / n_seeds), size=n_boot)
    return counts.astype(np.float64) / float(n_seeds)


def sign_agreement_summary(values: np.ndarray) -> dict[str, Any]:
    """Count how many seeds share the sign of the 5-seed mean estimate."""
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    mean_val = float(np.mean(arr))
    if abs(mean_val) < 1e-12:
        n_pos = int(np.sum(arr > 1e-12))
        n_neg = int(np.sum(arr < -1e-12))
        n_same = max(n_pos, n_neg)
        direction = "tie"
    elif mean_val > 0.0:
        n_same = int(np.sum(arr > 0.0))
        direction = "positive"
    else:
        n_same = int(np.sum(arr < 0.0))
        direction = "negative"
    return {
        "n_same_sign": n_same,
        "n_seeds": n,
        "direction": direction,
        "label": f"{n_same}/{n}",
    }


def summarize_hierarchical_vector(
    mat_sb: np.ndarray,
    valid_b: np.ndarray,
    seed_weights: np.ndarray,
    seeds: tuple[int, ...] = SEEDS,
    is_contrast: bool = False,
) -> dict[str, Any]:
    """Summarize a [S, B+1] metric or contrast matrix under both 1-layer and 2-layer bootstraps."""
    arr = np.asarray(mat_sb, dtype=np.float64)
    vld = np.asarray(valid_b, dtype=bool)
    per_seed = arr[:, 0]
    estimate = float(np.mean(per_seed))
    seed_sd = float(np.std(per_seed, ddof=1)) if per_seed.size > 1 else 0.0

    # 1-layer: average across fixed seeds first, then quantify case-cluster uncertainty
    v1_boot = arr[:, 1:].mean(axis=0)
    mask1 = vld[1:] & np.isfinite(v1_boot)
    b1 = v1_boot[mask1]

    # 2-layer: apply paired outer seed weights [B, S] to inner case-cluster replicates [S, B]
    v2_boot = np.einsum("bs,sb->b", seed_weights, arr[:, 1:])
    mask2 = vld[1:] & np.isfinite(v2_boot)
    b2 = v2_boot[mask2]

    def _ci(vec: np.ndarray, qlo: float, qhi: float) -> list[float]:
        if vec.size == 0:
            return [float("nan"), float("nan")]
        lo, hi = np.quantile(vec, [qlo, qhi])
        return [float(lo), float(hi)]

    out: dict[str, Any] = {
        "estimate": estimate,
        "seed_sd": seed_sd,
        "per_seed_values": {str(sd): float(val) for sd, val in zip(seeds, per_seed)},
        "ci_95_1layer": _ci(b1, 0.025, 0.975),
        "ci_95_2layer": _ci(b2, 0.025, 0.975),
        "n_boot_1layer": int(b1.size),
        "n_boot_2layer": int(b2.size),
    }
    if is_contrast:
        out["sign_agreement"] = sign_agreement_summary(per_seed)
        out["ci_90_1layer"] = _ci(b1, 0.05, 0.95)
        out["ci_90_2layer"] = _ci(b2, 0.05, 0.95)
        out["p_1layer"] = centered_bootstrap_p(b1, estimate) if b1.size > 0 else float("nan")
        out["p_2layer"] = centered_bootstrap_p(b2, estimate) if b2.size > 0 else float("nan")
    return out


def compute_tost_equivalence(
    diff_sb: np.ndarray,
    valid_b: np.ndarray,
    seed_weights: np.ndarray,
    margins: tuple[float, ...] = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5),
    alpha: float = SIGNIFICANCE_ALPHA,
) -> dict[str, Any]:
    """Compute formal TOST (alpha=0.05, 90% CI) equivalence bounds under 1-layer and 2-layer bootstrap."""
    obs = float(diff_sb[:, 0].mean())
    vld = np.asarray(valid_b, dtype=bool)
    b1 = diff_sb[:, 1:].mean(axis=0)
    b1 = b1[vld[1:] & np.isfinite(b1)]
    b2 = np.einsum("bs,sb->b", seed_weights, diff_sb[:, 1:])
    b2 = b2[vld[1:] & np.isfinite(b2)]

    def _one_layer_tost(boot: np.ndarray) -> dict[str, Any]:
        lo90, hi90 = np.quantile(boot, [0.05, 0.95])
        lo95, hi95 = np.quantile(boot, [0.025, 0.975])
        min_equiv = float(max(abs(lo90), abs(hi90)))
        centered = boot - obs
        margin_checks = {}
        for m in margins:
            # H01: delta <= -m  -> reject if obs + centered >= obs_stat; one-sided upper tail under -m
            # Under H01 (true delta = -m), bootstrap distribution is (-m + centered); p_low = P(-m + centered >= obs)
            p_low = float((1 + np.sum((-m + centered) >= obs - 1e-15)) / (boot.size + 1))
            # Under H02 (true delta = +m), bootstrap distribution is (+m + centered); p_high = P(+m + centered <= obs)
            p_high = float((1 + np.sum((m + centered) <= obs + 1e-15)) / (boot.size + 1))
            p_tost = max(p_low, p_high)
            margin_checks[f"pm_{m:.1f}"] = {
                "margin_pp": float(m),
                "p_lower": p_low,
                "p_upper": p_high,
                "p_tost": p_tost,
                "equivalent_at_alpha_0.05": bool(p_tost < alpha and (lo90 > -m and hi90 < m)),
            }
        return {
            "estimate": obs,
            "ci_90": [float(lo90), float(hi90)],
            "ci_95": [float(lo95), float(hi95)],
            "min_claimable_equiv_bound_pp": min_equiv,
            "n_boot": int(boot.size),
            "margin_tests": margin_checks,
        }

    return {
        "alpha": float(alpha),
        "one_layer_case_cluster": _one_layer_tost(b1),
        "two_layer_seed_x_case_cluster": _one_layer_tost(b2),
    }


def apply_3arch_holm_dual(
    arch_entries: dict[str, dict[str, Any]],
    arch_order: tuple[str, ...],
    metrics: tuple[str, ...],
    alpha: float = SIGNIFICANCE_ALPHA,
) -> dict[str, dict[str, Any]]:
    """Apply 3-architecture Holm-Bonferroni correction separately to 1-layer and 2-layer p-values."""
    joint: dict[str, dict[str, Any]] = {}
    for m in metrics:
        p1 = [float(arch_entries[a][m]["p_1layer"]) for a in arch_order]
        p2 = [float(arch_entries[a][m]["p_2layer"]) for a in arch_order]
        adj1 = holm_bonferroni(p1) if all(np.isfinite(p1)) else np.full(len(p1), np.nan)
        adj2 = holm_bonferroni(p2) if all(np.isfinite(p2)) else np.full(len(p2), np.nan)
        joint[m] = {}
        for a, v1, h1, v2, h2 in zip(arch_order, p1, adj1, p2, adj2):
            arch_entries[a][m]["p_holm_1layer"] = float(h1)
            arch_entries[a][m]["significant_holm_1layer_0.05"] = is_holm_significant(float(h1), alpha)
            arch_entries[a][m]["p_holm_2layer"] = float(h2)
            arch_entries[a][m]["significant_holm_2layer_0.05"] = is_holm_significant(float(h2), alpha)
            joint[m][a] = {
                "estimate": arch_entries[a][m]["estimate"],
                "seed_sd": arch_entries[a][m]["seed_sd"],
                "sign_agreement": arch_entries[a][m]["sign_agreement"]["label"],
                "ci_95_1layer": arch_entries[a][m]["ci_95_1layer"],
                "p_1layer": v1,
                "p_holm_1layer": float(h1),
                "sig_holm_1layer": is_holm_significant(float(h1), alpha),
                "ci_95_2layer": arch_entries[a][m]["ci_95_2layer"],
                "p_2layer": v2,
                "p_holm_2layer": float(h2),
                "sig_holm_2layer": is_holm_significant(float(h2), alpha),
            }
    return joint


@torch.inference_mode()
def score_c17_unified_abmil(
    c17_root: Path,
    ckpt_dir: Path,
    device: torch.device,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Forward-only inference for the 50 unified validation-selection C17 ABMIL checkpoints.

    Scores full, 10-draw cap-512 (for both full and cap512_dyn training arms), and 10-draw
    feature k-center 512 (for full training arm) on validation and test splits.
    """
    t0 = time.perf_counter()
    feat_dir = c17_root / "features"
    all_df = pd.read_csv(c17_root / "splits/all.csv", dtype={"slide_id": str, "patient": str})
    gpu_feats: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for sid in all_df["slide_id"].astype(str):
        with h5py.File(io.BytesIO((feat_dir / f"{sid}.h5").read_bytes()), "r") as f:
            feats = torch.from_numpy(f["features"][:]).to(dtype=torch.float16, device=device)
            coords = torch.from_numpy(f["coords"][:]).long()
            gpu_feats[sid] = (feats, coords)
    print(f"  Preloaded {len(gpu_feats)} C17 slides to {device} in {time.perf_counter() - t0:.1f}s", flush=True)

    # Precompute k-center 512 indices once per slide (shared across folds where slide appears in val/test)
    kc_indices_cache: dict[str, list[torch.Tensor]] = {}
    t_kc = time.perf_counter()
    for sid, (feats_fp16, coords) in gpu_feats.items():
        n = int(feats_fp16.size(0))
        keep = min(n, 512)
        x_f = feats_fp16.float()
        kc_indices_cache[sid] = [
            select_instances(
                x_f,
                coords,
                {"name": "feature_kcenter", "budget": keep},
                stable_seed(SELECTOR_SEED, d, sid, "mit_kcenter512"),
                return_indices=True,
            )[2].to(device)
            for d in range(DRAWS)
        ]
    print(f"  Precomputed 10-draw k-center 512 indices for {len(kc_indices_cache)} slides in {time.perf_counter() - t_kc:.1f}s", flush=True)

    val_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []

    for c in range(5):
        models_by_arm: dict[str, dict[int, PandaMIL]] = {"full": {}, "cap512_dyn": {}}
        for arm, pat in [
            ("full", f"c17_unified_loco{c}_reference_s{{seed}}/best.pt"),
            ("cap512_dyn", f"c17_unified_loco{c}_cap512_dyn_s{{seed}}/best.pt"),
        ]:
            for seed in SEEDS:
                p = ckpt_dir / pat.format(seed=seed)
                if not p.exists():
                    raise FileNotFoundError(f"Missing unified validation-selection checkpoint: {p}")
                ck = torch.load(p, map_location="cpu", weights_only=False)
                m = PandaMIL(**ck["config"]["model"])
                m.load_state_dict(ck["model"])
                models_by_arm[arm][seed] = m.eval().to(device)

        for part, target_rows in (("val", val_rows), ("test", test_rows)):
            meta_df = pd.read_csv(
                c17_root / f"splits/loco_center{c}/{part}.csv",
                dtype={"slide_id": str, "patient": str, "stage": str},
            )
            for row in meta_df.itertuples(index=False):
                sid = str(row.slide_id)
                feats_fp16, _ = gpu_feats[sid]
                x_full = feats_fp16.float().unsqueeze(0)
                ref_n = int(x_full.size(1))
                keep = min(ref_n, 512)
                cap_batch = torch.cat(
                    [x_full[:, random_index(ref_n, keep, d, sid, "infer_cap512").to(device)] for d in range(DRAWS)],
                    dim=0,
                )
                kc_batch = torch.cat([x_full[:, idx_k] for idx_k in kc_indices_cache[sid]], dim=0)
                mask_full = torch.ones((1, ref_n), device=device, dtype=torch.bool)
                mask_cap = torch.ones((DRAWS, keep), device=device, dtype=torch.bool)

                stage = str(getattr(row, "stage", "none")).lower()
                if stage in ("nan", "none", ""):
                    stage = "negative" if int(row.label) == 0 else "unknown"
                base = {
                    "dataset": "CAMELYON17",
                    "split": part,
                    "fold_center": c,
                    "center": int(row.center),
                    "slide_id": sid,
                    "patient": str(row.patient),
                    "label": int(row.label),
                    "stage": stage,
                    "reference_count": ref_n,
                    "arch": "abmil_unified",
                }

                for arm in ("full", "cap512_dyn"):
                    for seed, model in models_by_arm[arm].items():
                        _, logits_f, _ = model.encode(x_full, mask_full)
                        target_rows.append(
                            {
                                **base,
                                "train_arm": arm,
                                "eval_policy": "full",
                                "draw": -1,
                                "seed": seed,
                                "logit": float((logits_f[0, 1] - logits_f[0, 0]).item()),
                                "probability": float(logits_f.softmax(-1)[0, 1].item()),
                            }
                        )
                        _, logits_c, _ = model.encode(cap_batch, mask_cap)
                        ld_c = (logits_c[:, 1] - logits_c[:, 0]).cpu().numpy()
                        pr_c = logits_c.softmax(-1)[:, 1].cpu().numpy()
                        for d in range(DRAWS):
                            target_rows.append(
                                {
                                    **base,
                                    "train_arm": arm,
                                    "eval_policy": "cap512",
                                    "draw": d,
                                    "seed": seed,
                                    "logit": float(ld_c[d]),
                                    "probability": float(pr_c[d]),
                                }
                            )
                        if arm == "full":
                            _, logits_k, _ = model.encode(kc_batch, mask_cap)
                            ld_k = (logits_k[:, 1] - logits_k[:, 0]).cpu().numpy()
                            pr_k = logits_k.softmax(-1)[:, 1].cpu().numpy()
                            for d in range(DRAWS):
                                target_rows.append(
                                    {
                                        **base,
                                        "train_arm": arm,
                                        "eval_policy": "kcenter512",
                                        "draw": d,
                                        "seed": seed,
                                        "logit": float(ld_k[d]),
                                        "probability": float(pr_k[d]),
                                    }
                                )
        print(f"  Scored unified C17 ABMIL fold {c} ({time.perf_counter() - t0:.1f}s)", flush=True)

    return pd.DataFrame(val_rows), pd.DataFrame(test_rows)


def load_existing_predictions(pred_dir: Path, dataset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    names = ["camelyon16"] if dataset == "CAMELYON16" else [f"camelyon17_loco{i}" for i in range(5)]
    v_parts, t_parts = [], []
    for name in names:
        vp = pred_dir / f"{name}_val_predictions.csv.gz"
        tp = pred_dir / f"{name}_test_predictions.csv.gz"
        if not vp.exists() or not tp.exists():
            raise FileNotFoundError(f"Missing prediction file: {vp} / {tp}")
        v_parts.append(pd.read_csv(vp, dtype={"slide_id": str, "patient": str, "stage": str}))
        t_parts.append(pd.read_csv(tp, dtype={"slide_id": str, "patient": str, "stage": str}))
    vdf = pd.concat(v_parts, ignore_index=True)
    tdf = pd.concat(t_parts, ignore_index=True)
    vdf["stage"] = vdf["stage"].fillna("negative").astype(str).str.lower()
    tdf["stage"] = tdf["stage"].fillna("negative").astype(str).str.lower()
    return vdf, tdf


def extract_per_seed_matrices(
    df: pd.DataFrame,
    slide_ids: list[str],
    seeds: tuple[int, ...] = SEEDS,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return lists of length S where element si has shape [D, N] (or [1, N])."""
    piv_p = df.pivot(index=["seed", "draw"], columns="slide_id", values="probability")[slide_ids]
    piv_l = df.pivot(index=["seed", "draw"], columns="slide_id", values="logit")[slide_ids]
    p_list, l_list = [], []
    for sd in seeds:
        p_arr = np.atleast_2d(piv_p.loc[sd].to_numpy(dtype=np.float64))
        l_arr = np.atleast_2d(piv_l.loc[sd].to_numpy(dtype=np.float64))
        p_list.append(p_arr)
        l_list.append(l_arr)
    return p_list, l_list


def evaluate_arch_c17(
    arch_label: str,
    val_arch: pd.DataFrame,
    test_arch: pd.DataFrame,
    slides_df: pd.DataFrame,
    weights: np.ndarray,
    seed_weights: np.ndarray,
    centers: list[int],
    center_indices: list[np.ndarray],
) -> dict[str, Any]:
    """Run 2x2 factorial DiD, M2 vs Full Raw, symmetric L2-Platt, and val Spec>=95% for one C17 arch."""
    def _cell_per_seed(train_arm: str, eval_policy: str) -> dict[str, np.ndarray]:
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
            p_list, l_list = extract_per_seed_matrices(sub[sub.fold_center == c], s_ids)
            per_c.append(
                evaluate_center_per_seed(p_list, l_list, y_c, small_c, micro_c, itc_c, weights[:, idx_c])
            )
        return merge_loco_per_seed(per_c, loco_mean=True)

    # 1. 2x2 Factorial cells
    c_f512 = _cell_per_seed("full", "cap512")
    c_ffull = _cell_per_seed("full", "full")
    c_d512 = _cell_per_seed("cap512_dyn", "cap512")
    c_dfull = _cell_per_seed("cap512_dyn", "full")

    factorial_cells = {
        cname: {
            m: summarize_hierarchical_vector(cdict[m], cdict[f"valid_{m}"], seed_weights, is_contrast=False)
            for m in CORE_METRICS
        }
        for cname, cdict in (
            ("Full@512", c_f512),
            ("Full@Full", c_ffull),
            ("Dyn512@512", c_d512),
            ("Dyn512@Full", c_dfull),
        )
    }

    did_contrasts = {}
    m2_raw_vs_full_raw = {}
    full_expansion = {}
    dyn_expansion = {}
    for m in CORE_METRICS:
        v_did = (c_dfull[m] - c_d512[m]) - (c_ffull[m] - c_f512[m])
        ok_did = c_dfull[f"valid_{m}"] & c_d512[f"valid_{m}"] & c_ffull[f"valid_{m}"] & c_f512[f"valid_{m}"]
        did_contrasts[m] = summarize_hierarchical_vector(v_did, ok_did, seed_weights, is_contrast=True)

        v_m2 = c_dfull[m] - c_ffull[m]
        ok_m2 = c_dfull[f"valid_{m}"] & c_ffull[f"valid_{m}"]
        m2_raw_vs_full_raw[m] = summarize_hierarchical_vector(v_m2, ok_m2, seed_weights, is_contrast=True)

        v_fe = c_ffull[m] - c_f512[m]
        ok_fe = c_ffull[f"valid_{m}"] & c_f512[f"valid_{m}"]
        full_expansion[m] = summarize_hierarchical_vector(v_fe, ok_fe, seed_weights, is_contrast=True)

        v_de = c_dfull[m] - c_d512[m]
        ok_de = c_dfull[f"valid_{m}"] & c_d512[f"valid_{m}"]
        dyn_expansion[m] = summarize_hierarchical_vector(v_de, ok_de, seed_weights, is_contrast=True)

    # 2. Symmetric zero-leakage L2-Platt (l2=1e-2) and val Spec>=95%
    per_c_sym: dict[str, list[dict[str, np.ndarray]]] = {
        k: []
        for k in (
            "Full_Raw",
            "Full_Platt",
            "Dyn512_Raw",
            "Dyn512_Platt",
            "Full_Platt_Spec95",
            "Dyn512_Platt_Spec95",
        )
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

        for arm, raw_k, platt_k in [
            ("full", "Full_Raw", "Full_Platt"),
            ("cap512_dyn", "Dyn512_Raw", "Dyn512_Platt"),
        ]:
            vc = val_arch[(val_arch.fold_center == c) & (val_arch.train_arm == arm) & (val_arch.eval_policy == "full")]
            tc = test_arch[(test_arch.fold_center == c) & (test_arch.train_arm == arm) & (test_arch.eval_policy == "full")]
            raw_p_list, raw_l_list = extract_per_seed_matrices(tc, s_ids)

            platt_p_list, platt_l_list = [], []
            tau_platt_s95 = []
            for si, sd in enumerate(SEEDS):
                vs = vc[vc.seed == sd]
                v_logits = vs["logit"].to_numpy(dtype=np.float64)
                v_labels = vs["label"].to_numpy(dtype=np.int64)
                v_sizes = vs["reference_count"].to_numpy(dtype=np.float64)

                cal = fit_calibrator(logits=v_logits, labels=v_labels, bag_sizes=v_sizes, method="platt", l2=1e-2)
                z_cal = cal.transform_logits(raw_l_list[si][0], ref_sizes_c)
                p_cal = logit_to_prob(z_cal)
                platt_l_list.append(z_cal[None, :])
                platt_p_list.append(p_cal[None, :])

                v_probs_cal = cal.predict_proba(v_logits, v_sizes)
                tau_platt_s95.append(fit_spec_threshold(v_probs_cal, v_labels, target_spec=0.95))

            per_c_sym[raw_k].append(
                evaluate_center_per_seed(raw_p_list, raw_l_list, y_c, small_c, micro_c, itc_c, w_c)
            )
            per_c_sym[platt_k].append(
                evaluate_center_per_seed(platt_p_list, platt_l_list, y_c, small_c, micro_c, itc_c, w_c)
            )
            per_c_sym[f"{platt_k}_Spec95"].append(
                evaluate_center_per_seed(
                    platt_p_list, platt_l_list, y_c, small_c, micro_c, itc_c, w_c, thresholds=tau_platt_s95
                )
            )

    sym_m = {k: merge_loco_per_seed(v, loco_mean=True) for k, v in per_c_sym.items()}

    sym_cells = {
        k: {
            m: summarize_hierarchical_vector(sym_m[k][m], sym_m[k][f"valid_{m}"], seed_weights, is_contrast=False)
            for m in CORE_METRICS
        }
        for k in ("Full_Raw", "Full_Platt", "Dyn512_Raw", "Dyn512_Platt")
    }
    dyn_platt_vs_full_platt = {
        m: summarize_hierarchical_vector(
            sym_m["Dyn512_Platt"][m] - sym_m["Full_Platt"][m],
            sym_m["Dyn512_Platt"][f"valid_{m}"] & sym_m["Full_Platt"][f"valid_{m}"],
            seed_weights,
            is_contrast=True,
        )
        for m in CORE_METRICS
    }
    dyn_platt_vs_dyn_raw = {
        m: summarize_hierarchical_vector(
            sym_m["Dyn512_Platt"][m] - sym_m["Dyn512_Raw"][m],
            sym_m["Dyn512_Platt"][f"valid_{m}"] & sym_m["Dyn512_Raw"][f"valid_{m}"],
            seed_weights,
            is_contrast=True,
        )
        for m in CORE_METRICS
    }
    full_platt_vs_full_raw = {
        m: summarize_hierarchical_vector(
            sym_m["Full_Platt"][m] - sym_m["Full_Raw"][m],
            sym_m["Full_Platt"][f"valid_{m}"] & sym_m["Full_Raw"][f"valid_{m}"],
            seed_weights,
            is_contrast=True,
        )
        for m in CORE_METRICS
    }

    spec95_cells = {
        k: {
            m: summarize_hierarchical_vector(sym_m[k][m], sym_m[k][f"valid_{m}"], seed_weights, is_contrast=False)
            for m in SPEC95_METRICS
        }
        for k in ("Full_Platt_Spec95", "Dyn512_Platt_Spec95")
    }
    spec95_contrast = {
        m: summarize_hierarchical_vector(
            sym_m["Dyn512_Platt_Spec95"][m] - sym_m["Full_Platt_Spec95"][m],
            sym_m["Dyn512_Platt_Spec95"][f"valid_{m}"] & sym_m["Full_Platt_Spec95"][f"valid_{m}"],
            seed_weights,
            is_contrast=True,
        )
        for m in SPEC95_METRICS
    }

    tost_bacc = None
    if arch_label == "dsmil":
        tost_bacc = compute_tost_equivalence(
            sym_m["Dyn512_Platt"]["bacc"] - sym_m["Full_Platt"]["bacc"],
            sym_m["Dyn512_Platt"]["valid_bacc"] & sym_m["Full_Platt"]["valid_bacc"],
            seed_weights,
        )

    return {
        "arch": arch_label,
        "factorial_2x2": {
            "cells": factorial_cells,
            "did_interaction": did_contrasts,
            "full_expansion": full_expansion,
            "dyn_expansion": dyn_expansion,
        },
        "m2_raw_vs_full_raw": m2_raw_vs_full_raw,
        "symmetric_calibration_tau05": {
            "cells": sym_cells,
            "dyn_platt_minus_full_platt": dyn_platt_vs_full_platt,
            "dyn_platt_minus_dyn_raw": dyn_platt_vs_dyn_raw,
            "full_platt_minus_full_raw": full_platt_vs_full_raw,
        },
        "symmetric_calibration_val_spec95": {
            "cells": spec95_cells,
            "dyn_platt_minus_full_platt": spec95_contrast,
        },
        "tost_bacc": tost_bacc,
    }


def evaluate_l2_platt_vs_raw_config(
    config_id: str,
    label: str,
    val_sub: pd.DataFrame,
    test_sub: pd.DataFrame,
    slides_df: pd.DataFrame,
    weights: np.ndarray,
    seed_weights: np.ndarray,
    centers: list[int],
    center_indices: list[np.ndarray],
    loco_mean: bool,
    is_10draw_mean: bool = False,
) -> dict[str, Any]:
    """Evaluate zero-leakage L2-Platt (l2=1e-2) vs Raw under 1-layer and 2-layer bootstrap."""
    if is_10draw_mean:
        gcols = [
            "dataset",
            "split",
            "fold_center",
            "center",
            "slide_id",
            "patient",
            "label",
            "stage",
            "reference_count",
            "arch",
            "train_arm",
            "seed",
        ]
        val_sub = val_sub.groupby(gcols, as_index=False, dropna=False).agg(probability=("probability", "mean"))
        val_sub["logit"] = prob_to_logit(val_sub["probability"].to_numpy(dtype=np.float64))
        val_sub["draw"] = -1

        test_sub = test_sub.groupby(gcols, as_index=False, dropna=False).agg(probability=("probability", "mean"))
        test_sub["logit"] = prob_to_logit(test_sub["probability"].to_numpy(dtype=np.float64))
        test_sub["draw"] = -1

    per_c_raw, per_c_platt = [], []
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

        vc = val_sub[val_sub.fold_center == c]
        tc = test_sub[test_sub.fold_center == c]
        raw_p_list, raw_l_list = extract_per_seed_matrices(tc, s_ids)

        platt_p_list, platt_l_list = [], []
        for si, sd in enumerate(SEEDS):
            vs = vc[vc.seed == sd]
            cal = fit_calibrator(
                logits=vs["logit"].to_numpy(dtype=np.float64),
                labels=vs["label"].to_numpy(dtype=np.int64),
                bag_sizes=vs["reference_count"].to_numpy(dtype=np.float64),
                method="platt",
                l2=1e-2,
            )
            # Transform each draw row for seed si
            l_rows, p_rows = [], []
            for d_idx in range(raw_l_list[si].shape[0]):
                zc = cal.transform_logits(raw_l_list[si][d_idx], ref_sizes_c)
                l_rows.append(zc)
                p_rows.append(logit_to_prob(zc))
            platt_l_list.append(np.vstack(l_rows))
            platt_p_list.append(np.vstack(p_rows))

        per_c_raw.append(evaluate_center_per_seed(raw_p_list, raw_l_list, y_c, small_c, micro_c, itc_c, w_c))
        per_c_platt.append(evaluate_center_per_seed(platt_p_list, platt_l_list, y_c, small_c, micro_c, itc_c, w_c))

    m_raw = merge_loco_per_seed(per_c_raw, loco_mean=loco_mean)
    m_platt = merge_loco_per_seed(per_c_platt, loco_mean=loco_mean)

    raw_sum = {
        m: summarize_hierarchical_vector(m_raw[m], m_raw[f"valid_{m}"], seed_weights, is_contrast=False)
        for m in CALIB_METRICS
    }
    platt_sum = {
        m: summarize_hierarchical_vector(m_platt[m], m_platt[f"valid_{m}"], seed_weights, is_contrast=False)
        for m in CALIB_METRICS
    }
    delta_sum = {
        m: summarize_hierarchical_vector(
            m_platt[m] - m_raw[m],
            m_platt[f"valid_{m}"] & m_raw[f"valid_{m}"],
            seed_weights,
            is_contrast=True,
        )
        for m in CALIB_METRICS
    }
    return {
        "config_id": config_id,
        "label": label,
        "raw": raw_sum,
        "platt": platt_sum,
        "platt_minus_raw": delta_sum,
        "improved": {
            "ece": bool(platt_sum["ece"]["estimate"] < raw_sum["ece"]["estimate"]),
            "brier": bool(platt_sum["brier"]["estimate"] < raw_sum["brier"]["estimate"]),
            "nll": bool(platt_sum["nll"]["estimate"] < raw_sum["nll"]["estimate"]),
            "bacc": bool(platt_sum["bacc"]["estimate"] > raw_sum["bacc"]["estimate"]),
        },
    }


def parse_args() -> argparse.Namespace:
    default_data_root = Path(os.environ.get("BAGSHIFT_DATA_ROOT", "./data"))
    default_artifact_root = Path(os.environ.get("BAGSHIFT_ARTIFACT_ROOT", str(ROOT / "artifacts")))
    results_root = Path(os.environ.get("BAGSHIFT_ARTIFACT_ROOT", ROOT / "artifacts/results"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c17-root", type=Path, default=default_data_root / "CAMELYON17/features_bagshift")
    parser.add_argument(
        "--ckpt-dir",
        type=Path,
        default=default_artifact_root / "plan_a/theory_and_debt/checkpoints",
    )
    parser.add_argument(
        "--pred-dir",
        type=Path,
        default=results_root / "plan_a/m2_calibration/predictions",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=results_root / "plan_a/revision_truth/hierarchical_m2_bootstrap.json",
    )
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    parser.add_argument("--boot-seed", type=int, default=DEFAULT_BOOT_SEED)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(
        f"=== Hierarchical Two-Layer Bootstrap (seed x case-cluster, B={args.n_boot}, seed={args.boot_seed}, device={device}) ===",
        flush=True,
    )

    # 1. Score unified validation-selection C17 ABMIL (50 checkpoints, forward-only)
    print("\n[1/4] Scoring unified validation-selection C17 ABMIL (full, cap512, kcenter512)...", flush=True)
    v_abmil, t_abmil = score_c17_unified_abmil(args.c17_root, args.ckpt_dir, device)

    # 2. Load existing TransMIL & DSMIL predictions on C17 and ABMIL on C16
    print("\n[2/4] Loading existing slide-level prediction tables...", flush=True)
    v_c17, t_c17 = load_existing_predictions(args.pred_dir, "CAMELYON17")
    v_c16, t_c16 = load_existing_predictions(args.pred_dir, "CAMELYON16")

    # Canonical C17 slide table & paired within-center patient-cluster bootstrap weights
    c17_slides = (
        t_abmil[(t_abmil.train_arm == "full") & (t_abmil.eval_policy == "full") & (t_abmil.seed == SEEDS[0])]
        .drop_duplicates("slide_id")
        .sort_values(["center", "slide_id"])
        .reset_index(drop=True)
    )
    c17_weights = paired_bootstrap_weights(
        c17_slides,
        n_boot=args.n_boot,
        seed=args.boot_seed,
        stratify_col="label",
        cluster_col="patient",
        center_col="center",
    )
    # Independent outer-layer seed resampling weights (derived deterministically from boot_seed + 1009)
    seed_weights = generate_outer_seed_weights(len(SEEDS), args.n_boot, args.boot_seed + 1009)
    c17_centers = [0, 1, 2, 3, 4]
    c17_center_idx = [np.flatnonzero(c17_slides["center"].to_numpy() == c) for c in c17_centers]

    # 3. Core three-architecture hierarchical bootstrap on C17 LOCO
    print("\n[3/4] Running hierarchical bootstrap for C17 ABMIL (unified), TransMIL, and DSMIL...", flush=True)
    arch_order = ("abmil_unified", "transmil", "dsmil")
    c17_arch_dfs = {
        "abmil_unified": (v_abmil, t_abmil),
        "transmil": (v_c17[v_c17.arch == "transmil"], t_c17[t_c17.arch == "transmil"]),
        "dsmil": (v_c17[v_c17.arch == "dsmil"], t_c17[t_c17.arch == "dsmil"]),
    }
    arch_results = {
        ak: evaluate_arch_c17(
            ak,
            c17_arch_dfs[ak][0],
            c17_arch_dfs[ak][1],
            c17_slides,
            c17_weights,
            seed_weights,
            c17_centers,
            c17_center_idx,
        )
        for ak in arch_order
    }

    # Joint 3-architecture Holm families (both 1-layer and 2-layer; explicitly includes Overall Sens. DiD)
    joint_holm = {
        "did_interaction_3arch": apply_3arch_holm_dual(
            {ak: arch_results[ak]["factorial_2x2"]["did_interaction"] for ak in arch_order},
            arch_order,
            CORE_METRICS,
        ),
        "m2_raw_vs_full_raw_3arch": apply_3arch_holm_dual(
            {ak: arch_results[ak]["m2_raw_vs_full_raw"] for ak in arch_order},
            arch_order,
            CORE_METRICS,
        ),
        "dyn_platt_minus_full_platt_tau05_3arch": apply_3arch_holm_dual(
            {ak: arch_results[ak]["symmetric_calibration_tau05"]["dyn_platt_minus_full_platt"] for ak in arch_order},
            arch_order,
            CORE_METRICS,
        ),
        "dyn_platt_minus_full_platt_val_spec95_3arch": apply_3arch_holm_dual(
            {ak: arch_results[ak]["symmetric_calibration_val_spec95"]["dyn_platt_minus_full_platt"] for ak in arch_order},
            arch_order,
            SPEC95_METRICS,
        ),
        "full_platt_minus_full_raw_3arch": apply_3arch_holm_dual(
            {ak: arch_results[ak]["symmetric_calibration_tau05"]["full_platt_minus_full_raw"] for ak in arch_order},
            arch_order,
            CORE_METRICS,
        ),
    }

    # 4. Seven-configuration L2-Platt vs Raw hierarchical audit (6 C17 + 1 C16)
    print("\n[4/4] Running 7-configuration L2-Platt vs Raw hierarchical audit...", flush=True)
    c16_slides = (
        t_c16[
            (t_c16.arch == "abmil")
            & (t_c16.train_arm == "full")
            & (t_c16.eval_policy == "full")
            & (t_c16.seed == SEEDS[0])
        ]
        .drop_duplicates("slide_id")
        .sort_values("slide_id")
        .reset_index(drop=True)
    )
    c16_weights = paired_bootstrap_weights(
        c16_slides,
        n_boot=args.n_boot,
        seed=args.boot_seed,
        stratify_col="label",
        cluster_col=None,
        center_col=None,
    )
    c16_centers = [-1]
    c16_center_idx = [np.arange(len(c16_slides))]

    seven_configs_spec = [
        ("c17_m2_abmil_unified", "C17 M2 ABMIL (unified val.-sel.)", v_abmil, t_abmil, "cap512_dyn", "full", "full", False, "C17"),
        ("c17_m2_transmil", "C17 M2 TransMIL", c17_arch_dfs["transmil"][0], c17_arch_dfs["transmil"][1], "cap512_dyn", "full", "full", False, "C17"),
        ("c17_m2_dsmil", "C17 M2 DSMIL (bag_only)", c17_arch_dfs["dsmil"][0], c17_arch_dfs["dsmil"][1], "cap512_dyn", "full", "full", False, "C17"),
        ("c17_kcenter512_abmil_unified", "C17 k-center 512 ABMIL (unified val.-sel.)", v_abmil, t_abmil, "full", "kcenter512", "kcenter512", False, "C17"),
        ("c17_kcenter512_transmil", "C17 k-center 512 TransMIL", c17_arch_dfs["transmil"][0], c17_arch_dfs["transmil"][1], "full", "kcenter512", "kcenter512", False, "C17"),
        ("c17_kcenter512_dsmil", "C17 k-center 512 DSMIL (bag_only)", c17_arch_dfs["dsmil"][0], c17_arch_dfs["dsmil"][1], "full", "kcenter512", "kcenter512", False, "C17"),
        (
            "c16_m1_10draw_abmil",
            "C16 M1 10-draw Mean ABMIL",
            v_c16[v_c16.arch == "abmil"],
            t_c16[t_c16.arch == "abmil"],
            "full",
            "cap512",
            "cap512",
            True,
            "C16",
        ),
    ]
    seven_configs: dict[str, Any] = {}
    for cid, lbl, vdf_i, tdf_i, arm, vpol, tpol, is_10d, ds_tag in seven_configs_spec:
        v_sub = vdf_i[(vdf_i.train_arm == arm) & (vdf_i.eval_policy == vpol)]
        t_sub = tdf_i[(tdf_i.train_arm == arm) & (tdf_i.eval_policy == tpol)]
        if ds_tag == "C17":
            seven_configs[cid] = evaluate_l2_platt_vs_raw_config(
                cid, lbl, v_sub, t_sub, c17_slides, c17_weights, seed_weights, c17_centers, c17_center_idx, True, is_10d
            )
        else:
            seven_configs[cid] = evaluate_l2_platt_vs_raw_config(
                cid, lbl, v_sub, t_sub, c16_slides, c16_weights, seed_weights, c16_centers, c16_center_idx, False, is_10d
            )

    tally = {
        m: {
            "n_improved": int(sum(1 for v in seven_configs.values() if v["improved"][m])),
            "n_total": len(seven_configs),
            "not_improved_configs": [k for k, v in seven_configs.items() if not v["improved"][m]],
        }
        for m in ("ece", "brier", "nll", "bacc")
    }

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol": {
            "design": "hierarchical_seed_case_bootstrap",
            "outer_layer": "5 training seeds resampled with replacement (paired across contrasts)",
            "inner_layer": "within-center patient-group cluster resampling on CAMELYON17; label-stratified slide resampling on CAMELYON16",
            "n_boot": int(args.n_boot),
            "inner_boot_seed": int(args.boot_seed),
            "outer_seed_boot_seed": int(args.boot_seed + 1009),
            "p_method": "centered_null_two_sided",
            "correction": "holm_bonferroni_3arch_family",
            "platt_l2": 0.01,
            "val_spec_target": 0.95,
            "training_seeds": list(SEEDS),
            "draws_cap512": DRAWS,
            "checkpoint_selection_rule": "unified validation-selection rule (epochs 5-19, rounded val AUROC -> min val loss -> earliest)",
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        },
        "camelyon17_three_arch": {
            "n_slides": int(len(c17_slides)),
            "n_pos": int((c17_slides.label == 1).sum()),
            "n_neg": int((c17_slides.label == 0).sum()),
            "n_small": int(((c17_slides.label == 1) & c17_slides.stage.isin(["micro", "itc"])).sum()),
            "n_micro": int(((c17_slides.label == 1) & (c17_slides.stage == "micro")).sum()),
            "n_itc": int(((c17_slides.label == 1) & (c17_slides.stage == "itc")).sum()),
            "architectures": arch_results,
            "joint_3arch_holm": joint_holm,
            "dsmil_bacc_tost": arch_results["dsmil"]["tost_bacc"],
        },
        "l2_platt_vs_raw_audit": {
            "seven_audited_configs": seven_configs,
            "improvement_tally": tally,
            "full_platt_vs_full_raw_c17": {
                ak: arch_results[ak]["symmetric_calibration_tau05"]["full_platt_minus_full_raw"]
                for ak in arch_order
            },
        },
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {args.out_json} in {time.perf_counter() - t0:.1f}s", flush=True)

    # Concise verification summary
    print("\n--- 2x2 DiD ECE & Overall Sens. (1L vs 2L Holm) ---")
    for ak in arch_order:
        ece_d = joint_holm["did_interaction_3arch"]["ece"][ak]
        sen_d = joint_holm["did_interaction_3arch"]["sens"][ak]
        spc_d = joint_holm["did_interaction_3arch"]["spec"][ak]
        print(
            f"  {ak:14s}: ECE={ece_d['estimate']:+.4f} (sign {ece_d['sign_agreement']}, pH1={ece_d['p_holm_1layer']:.4f}, pH2={ece_d['p_holm_2layer']:.4f}) | "
            f"Spec={spc_d['estimate']:+.2f} (pH2={spc_d['p_holm_2layer']:.4f}) | "
            f"Sens={sen_d['estimate']:+.2f} (sign {sen_d['sign_agreement']}, pH1={sen_d['p_holm_1layer']:.4f}, pH2={sen_d['p_holm_2layer']:.4f})"
        )
    print("\n--- Symmetric Dyn+Platt - Full+Platt BAcc (1L vs 2L Holm) ---")
    for ak in arch_order:
        ba = joint_holm["dyn_platt_minus_full_platt_tau05_3arch"]["bacc"][ak]
        print(
            f"  {ak:14s}: BAcc={ba['estimate']:+.2f} (sd={ba['seed_sd']:.2f}, sign {ba['sign_agreement']}, "
            f"CI1={ba['ci_95_1layer']}, pH1={ba['p_holm_1layer']:.4f} | CI2={ba['ci_95_2layer']}, pH2={ba['p_holm_2layer']:.4f})"
        )
    tost = arch_results["dsmil"]["tost_bacc"]
    print(
        f"\n--- DSMIL BAcc TOST ---\n"
        f"  1-layer 90% CI={tost['one_layer_case_cluster']['ci_90']}, min equiv=±{tost['one_layer_case_cluster']['min_claimable_equiv_bound_pp']:.2f} pp\n"
        f"  2-layer 90% CI={tost['two_layer_seed_x_case_cluster']['ci_90']}, min equiv=±{tost['two_layer_seed_x_case_cluster']['min_claimable_equiv_bound_pp']:.2f} pp"
    )
    print("\n--- 7-Config L2-Platt vs Raw Tally ---")
    for m, info in tally.items():
        print(f"  {m:6s}: {info['n_improved']}/{info['n_total']} improved (not improved: {info['not_improved_configs']})")


if __name__ == "__main__":
    main()
