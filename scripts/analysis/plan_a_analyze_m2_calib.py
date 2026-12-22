#!/usr/bin/env python3
"""Cross-architecture M2 audit, mechanism diagnostics, and BS-Cal evaluation.

Reads unified val & test prediction gzip tables produced by scripts/eval/plan_a_score_all.py
and outputs:
  - summary.json (cross-arch M2 audit + DSMIL dual readout + BS-Cal main comparisons + L2 ablation)
  - mechanism_diagnostics.json (class-conditional logit drift, log(N) correlations/slopes, attention entropy)
  - calibration_comparison.csv (flat comparison table across all datasets, archs, regimes, methods)
  - summary.md (human-readable tables and diagnostic summary)

All calibration models are fitted strictly on development validation splits (zero test leakage).
Bootstrap inference uses the exact BagShift Round 6 paired slide/patient-cluster protocol (B=10,000).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/analysis"))

from bagshift.calibration import (  # noqa: E402
    bag_size_tertile_metrics,
    fit_calibrator,
    fit_spec_threshold,
    fit_youden_threshold,
    logit_to_prob,
    prob_to_logit,
)
from summarize_frontend_shift_unified import (  # noqa: E402
    _cell_matrices,
    bootstrap_weights,
    cohort_rng,
    eval_metrics_from_avg,
)

MAIN_REPO = Path(os.environ.get("BAGSHIFT_REPO_ROOT", str(ROOT)))
SEEDS = [17, 101, 911, 2027, 3407]


def holm_adjust(items: list[dict], p_key: str = "p", out_key: str = "holm") -> None:
    if not items:
        return
    running = 0.0
    for i, item in enumerate(sorted(items, key=lambda r: float(r[p_key]))):
        running = max(running, (len(items) - i) * float(item[p_key]))
        item[out_key] = float(min(1.0, running))


def boot_summary(diff: np.ndarray, valid: np.ndarray | None = None) -> dict:
    if valid is None:
        valid = np.isfinite(diff)
    boot = diff[1:][valid[1:] & np.isfinite(diff[1:])]
    est = float(diff[0])
    if len(boot) == 0:
        return {"estimate": est, "ci_low": float("nan"), "ci_high": float("nan"), "p": 1.0, "n_boot": 0}
    lo, hi = np.quantile(boot, [0.025, 0.975])
    # Centered bootstrap null p-value matching medima_step3.py
    p = float((1 + np.sum(np.abs(boot - est) >= abs(est))) / (len(boot) + 1))
    return {
        "estimate": est,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p": p,
        "n_boot": int(len(boot)),
    }


def weighted_ece_boot(probs_2d: np.ndarray, labels: np.ndarray, weights: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Exact weighted 10-bin ECE averaged across K cells for every bootstrap replicate [B+1]."""
    k_cells, n = probs_2d.shape
    total_w = weights.sum(axis=1)  # [B+1]
    y = labels.astype(np.float64)
    diff = probs_2d - y[None, :]  # [K, N]
    bidx = np.clip((probs_2d * n_bins).astype(np.int64), 0, n_bins - 1)  # [K, N]
    # Build sparse-like [N, K * n_bins] matrix and do one BLAS matmul!
    cols = np.zeros((n, k_cells * n_bins), dtype=np.float64)
    slide_idx = np.arange(n)
    for k in range(k_cells):
        cols[slide_idx, k * n_bins + bidx[k]] = diff[k]
    # Drop all-zero columns to cut matmul width by ~2-3x
    nz = np.any(cols != 0.0, axis=0)
    if not nz.any():
        return np.zeros(len(weights), dtype=np.float64)
    proj = np.abs(weights @ cols[:, nz]).sum(axis=1)
    return proj / (total_w * k_cells)


def weighted_metric_vectors(
    probs_2d: np.ndarray,
    logits_2d: np.ndarray,
    labels: np.ndarray,
    small: np.ndarray,
    weights: np.ndarray,
    threshold_per_cell: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Return [B+1] bootstrap replicate vectors for AUROC, BAcc, Sens, Spec, Small, Brier, NLL, ECE."""
    comp, _ = _cell_matrices(logits_2d, labels, threshold=0.0)
    if threshold_per_cell is None:
        hit_pos = (probs_2d >= 0.5).astype(float).mean(axis=0)
    else:
        hit_pos = (probs_2d >= threshold_per_cell[:, None]).astype(float).mean(axis=0)

    out = eval_metrics_from_avg(comp, hit_pos, labels, small, weights)
    y = labels.astype(np.float64)
    brier_slide = ((probs_2d - y[None, :]) ** 2).mean(axis=0)
    nll_slide = (np.maximum(logits_2d, 0.0) - logits_2d * y[None, :] + np.log1p(np.exp(-np.abs(logits_2d)))).mean(axis=0)
    total_w = weights.sum(axis=1)
    out["brier"] = (weights @ brier_slide) / total_w
    out["nll"] = (weights @ nll_slide) / total_w
    out["ece"] = weighted_ece_boot(probs_2d, labels, weights, n_bins=10)
    out["valid_brier"] = total_w > 0
    out["valid_nll"] = total_w > 0
    out["valid_ece"] = total_w > 0
    return out


def load_predictions(pred_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    val_parts, test_parts = [], []
    for name in ["camelyon16"] + [f"camelyon17_loco{i}" for i in range(5)]:
        vp = pred_dir / f"{name}_val_predictions.csv.gz"
        tp = pred_dir / f"{name}_test_predictions.csv.gz"
        if not vp.exists() or not tp.exists():
            raise FileNotFoundError(f"Missing predictions for {name}: {vp} / {tp}")
        val_parts.append(pd.read_csv(vp, dtype={"slide_id": str, "patient": str, "stage": str}))
        test_parts.append(pd.read_csv(tp, dtype={"slide_id": str, "patient": str, "stage": str}))
    vdf = pd.concat(val_parts, ignore_index=True)
    tdf = pd.concat(test_parts, ignore_index=True)
    vdf["stage"] = vdf["stage"].fillna("none").astype(str)
    tdf["stage"] = tdf["stage"].fillna("none").astype(str)
    return vdf, tdf


def verify_against_round6(test_df: pd.DataFrame) -> dict[str, float]:
    """Verify full-trained re-scored probabilities match saved Round 6 / medima_arch CSVs."""
    checks = {}
    # 1) C16 TransMIL & DSMIL full
    for arch in ("transmil", "dsmil"):
        ref_path = MAIN_REPO / f"artifacts/results/medima_arch/camelyon16_{arch}.csv.gz"
        ref = pd.read_csv(ref_path, dtype={"slide_id": str})
        ref = ref[ref.policy == "full"][["slide_id", "seed", "probability"]].rename(columns={"probability": "ref_p"})
        cur = test_df[
            (test_df.dataset == "CAMELYON16")
            & (test_df.arch == arch)
            & (test_df.train_arm == "full")
            & (test_df.eval_policy == "full")
        ][["slide_id", "seed", "probability"]]
        m = cur.merge(ref, on=["slide_id", "seed"], validate="one_to_one")
        assert len(m) == 129 * 5, f"Row count mismatch for c16_{arch}: {len(m)}"
        checks[f"c16_{arch}_full_max_diff"] = float((m.probability - m.ref_p).abs().max())

    # 2) C17 TransMIL & DSMIL full (loco0)
    for arch in ("transmil", "dsmil"):
        ref_path = MAIN_REPO / f"artifacts/results/medima_arch/camelyon17_loco0_{arch}.csv.gz"
        ref = pd.read_csv(ref_path, dtype={"slide_id": str})
        ref = ref[ref.policy == "full"][["slide_id", "seed", "probability"]].rename(columns={"probability": "ref_p"})
        cur = test_df[
            (test_df.dataset == "CAMELYON17")
            & (test_df.fold_center == 0)
            & (test_df.arch == arch)
            & (test_df.train_arm == "full")
            & (test_df.eval_policy == "full")
        ][["slide_id", "seed", "probability"]]
        m = cur.merge(ref, on=["slide_id", "seed"], validate="one_to_one")
        assert len(m) == 100 * 5
        checks[f"c17_loco0_{arch}_full_max_diff"] = float((m.probability - m.ref_p).abs().max())

    # 3) C16 ABMIL full & cap512_dyn
    for arm, fn in [("full", "full.csv"), ("cap512_dyn", "cap512_dyn.csv")]:
        ref_path = MAIN_REPO / f"artifacts/results/round6/p1/{fn}"
        ref = pd.read_csv(ref_path, dtype={"slide_id": str})
        ref = ref[(ref.variant == "full") & (~ref.control)][["slide_id", "seed", "probability"]].rename(
            columns={"probability": "ref_p"}
        )
        cur = test_df[
            (test_df.dataset == "CAMELYON16")
            & (test_df.arch == "abmil")
            & (test_df.train_arm == arm)
            & (test_df.eval_policy == "full")
        ][["slide_id", "seed", "probability"]]
        m = cur.merge(ref, on=["slide_id", "seed"], validate="one_to_one")
        assert len(m) == 129 * 5
        checks[f"c16_abmil_{arm}_max_diff"] = float((m.probability - m.ref_p).abs().max())

    return checks


def extract_arch_slice(
    df: pd.DataFrame, arch_key: str, train_arm: str, eval_policy: str
) -> pd.DataFrame:
    """Extract slice for arch_key in {abmil, transmil, dsmil, dsmil_official}, setting active logit/prob."""
    if arch_key == "dsmil_official":
        sub = df[(df.arch == "dsmil") & (df.train_arm == train_arm) & (df.eval_policy == eval_policy)].copy()
        sub["active_logit"] = sub["official_avg_logit"].astype(np.float64)
        sub["active_prob"] = sub["official_avg_prob"].astype(np.float64)
    else:
        sub = df[(df.arch == arch_key) & (df.train_arm == train_arm) & (df.eval_policy == eval_policy)].copy()
        sub["active_logit"] = sub["logit"].astype(np.float64)
        sub["active_prob"] = sub["probability"].astype(np.float64)
    return sub


def aggregate_draws_mean(sub: pd.DataFrame) -> pd.DataFrame:
    """Average probabilities across 10 draws per (fold_center, seed, slide_id) for 10-draw mean."""
    gcols = ["dataset", "split", "fold_center", "center", "slide_id", "patient", "label", "stage",
             "reference_count", "arch", "train_arm", "seed"]
    agg = (
        sub.groupby(gcols, as_index=False, dropna=False)
        .agg(
            active_prob=("active_prob", "mean"),
            active_logit_mean=("active_logit", "mean"),
            selected_count=("selected_count", "mean"),
            attn_entropy=("attn_entropy", "mean"),
            attn_entropy_norm=("attn_entropy_norm", "mean"),
        )
    )
    agg["active_logit"] = prob_to_logit(agg["active_prob"].values)
    agg["eval_policy"] = sub["eval_policy"].iloc[0] + "_10draw"
    agg["draw"] = -1
    return agg


def build_center_bootstrap_cache(test_df: pd.DataFrame) -> dict[tuple[str, int], dict]:
    cache = {}
    base = test_df[(test_df.arch == "abmil") & (test_df.train_arm == "full") & (test_df.eval_policy == "full")]
    for ds in ("CAMELYON16", "CAMELYON17"):
        part = base[base.dataset == ds]
        for fc in sorted(part.fold_center.unique()):
            g = part[part.fold_center == fc]
            slides = g.drop_duplicates("slide_id").set_index("slide_id").sort_index()
            weights = bootstrap_weights(slides.reset_index(), cohort_rng(ds, int(fc)))
            label = slides.label.values.astype(np.int64)
            small = (label == 1) & slides.stage.str.lower().isin(["micro", "itc"]).values
            ref_sizes = slides.reference_count.values.astype(np.float64)
            cache[(ds, int(fc))] = {
                "slides": slides,
                "weights": weights,
                "label": label,
                "small": small,
                "ref_sizes": ref_sizes,
            }
    return cache


def run_m2_cross_arch_audit(
    val_df: pd.DataFrame, test_df: pd.DataFrame, boot_cache: dict
) -> dict:
    """Part 1: Cross-architecture M2 (dyn-512 -> full vs full -> full) + DSMIL dual readout."""
    audit = {}
    holm_targets = []

    for ds in ("CAMELYON16", "CAMELYON17"):
        centers = [-1] if ds == "CAMELYON16" else [0, 1, 2, 3, 4]
        audit[ds] = {}
        for arch_key in ("abmil", "transmil", "dsmil", "dsmil_official"):
            t_full = extract_arch_slice(test_df[test_df.dataset == ds], arch_key, "full", "full")
            t_dyn = extract_arch_slice(test_df[test_df.dataset == ds], arch_key, "cap512_dyn", "full")
            v_full = extract_arch_slice(val_df[val_df.dataset == ds], arch_key, "full", "full")
            v_dyn_full = extract_arch_slice(val_df[val_df.dataset == ds], arch_key, "cap512_dyn", "full")
            v_dyn_cap = extract_arch_slice(val_df[val_df.dataset == ds], arch_key, "cap512_dyn", "cap512")

            per_c_full, per_c_dyn = [], []
            per_c_youden_full, per_c_youden_dyn, per_c_youden_dyn_capval = [], [], []
            per_c_spec95_full, per_c_spec95_dyn, per_c_spec95_dyn_capval = [], [], []
            seed_auroc_deltas, seed_bacc_deltas = [], []
            pneg_full, ppos_full, pneg_dyn, ppos_dyn = [], [], [], []

            for c in centers:
                info = boot_cache[(ds, c)]
                idx = info["slides"].index
                w, y, small = info["weights"], info["label"], info["small"]

                tf = t_full[t_full.fold_center == c]
                td = t_dyn[t_dyn.fold_center == c]
                vf = v_full[v_full.fold_center == c]
                vdf = v_dyn_full[v_dyn_full.fold_center == c]
                vdc = v_dyn_cap[v_dyn_cap.fold_center == c]

                pf_piv = tf.pivot(index="seed", columns="slide_id", values="active_prob")[idx].loc[SEEDS]
                lf_piv = tf.pivot(index="seed", columns="slide_id", values="active_logit")[idx].loc[SEEDS]
                pd_piv = td.pivot(index="seed", columns="slide_id", values="active_prob")[idx].loc[SEEDS]
                ld_piv = td.pivot(index="seed", columns="slide_id", values="active_logit")[idx].loc[SEEDS]

                pf, lf = pf_piv.values, lf_piv.values
                pd_arr, ld_arr = pd_piv.values, ld_piv.values

                pneg_full.append(float(pf[:, y == 0].mean()))
                ppos_full.append(float(pf[:, y == 1].mean()))
                pneg_dyn.append(float(pd_arr[:, y == 0].mean()))
                ppos_dyn.append(float(pd_arr[:, y == 1].mean()))

                mf = weighted_metric_vectors(pf, lf, y, small, w)
                md = weighted_metric_vectors(pd_arr, ld_arr, y, small, w)
                per_c_full.append(mf)
                per_c_dyn.append(md)

                # Per-seed point deltas for seed SD
                s_auc, s_bacc = [], []
                for si in range(len(SEEDS)):
                    c_f, _ = _cell_matrices(lf[si : si + 1], y, threshold=0.0)
                    c_d, _ = _cell_matrices(ld_arr[si : si + 1], y, threshold=0.0)
                    h_f = (pf[si : si + 1] >= 0.5).astype(float).mean(axis=0)
                    h_d = (pd_arr[si : si + 1] >= 0.5).astype(float).mean(axis=0)
                    r_f = eval_metrics_from_avg(c_f, h_f, y, small, w[:1])
                    r_d = eval_metrics_from_avg(c_d, h_d, y, small, w[:1])
                    s_auc.append(float(r_d["auroc"][0] - r_f["auroc"][0]))
                    s_bacc.append(float(r_d["bacc"][0] - r_f["bacc"][0]))
                seed_auroc_deltas.append(s_auc)
                seed_bacc_deltas.append(s_bacc)

                # Zero-leakage validation thresholds per seed
                tau_yf, tau_yd, tau_ydc = [], [], []
                tau_sf, tau_sd, tau_sdc = [], [], []
                for s in SEEDS:
                    g_vf = vf[vf.seed == s]
                    g_vdf = vdf[vdf.seed == s]
                    g_vdc = vdc[vdc.seed == s]
                    tau_yf.append(fit_youden_threshold(g_vf.active_prob.values, g_vf.label.values))
                    tau_yd.append(fit_youden_threshold(g_vdf.active_prob.values, g_vdf.label.values))
                    tau_ydc.append(fit_youden_threshold(g_vdc.active_prob.values, g_vdc.label.values))
                    tau_sf.append(fit_spec_threshold(g_vf.active_prob.values, g_vf.label.values, 0.95))
                    tau_sd.append(fit_spec_threshold(g_vdf.active_prob.values, g_vdf.label.values, 0.95))
                    tau_sdc.append(fit_spec_threshold(g_vdc.active_prob.values, g_vdc.label.values, 0.95))

                per_c_youden_full.append(weighted_metric_vectors(pf, lf, y, small, w, np.array(tau_yf)))
                per_c_youden_dyn.append(weighted_metric_vectors(pd_arr, ld_arr, y, small, w, np.array(tau_yd)))
                per_c_youden_dyn_capval.append(weighted_metric_vectors(pd_arr, ld_arr, y, small, w, np.array(tau_ydc)))

                per_c_spec95_full.append(weighted_metric_vectors(pf, lf, y, small, w, np.array(tau_sf)))
                per_c_spec95_dyn.append(weighted_metric_vectors(pd_arr, ld_arr, y, small, w, np.array(tau_sd)))
                per_c_spec95_dyn_capval.append(weighted_metric_vectors(pd_arr, ld_arr, y, small, w, np.array(tau_sdc)))

            entry: dict = {
                "n_slides": int(sum(len(boot_cache[(ds, c)]["label"]) for c in centers)),
                "n_centers": len(centers),
                "n_seeds": len(SEEDS),
                "mean_p_neg_full": float(np.mean(pneg_full)),
                "mean_p_pos_full": float(np.mean(ppos_full)),
                "mean_p_neg_dyn512": float(np.mean(pneg_dyn)),
                "mean_p_pos_dyn512": float(np.mean(ppos_dyn)),
                "fixed_05": {},
                "val_youden_fullval": {},
                "val_youden_capval": {},
                "val_spec95_fullval": {},
                "val_spec95_capval": {},
            }

            for mname in ("auroc", "bacc", "sens", "spec", "small_sens", "brier", "ece", "nll"):
                val_f = np.mean([m[mname] for m in per_c_full], axis=0)
                val_d = np.mean([m[mname] for m in per_c_dyn], axis=0)
                valid = np.all([m[f"valid_{mname}"] for m in per_c_full] + [m[f"valid_{mname}"] for m in per_c_dyn], axis=0)
                st = boot_summary(val_d - val_f, valid)
                st["full"] = float(val_f[0])
                st["dyn512"] = float(val_d[0])
                entry["fixed_05"][mname] = st
                if arch_key in ("abmil", "transmil", "dsmil") and mname in ("auroc", "bacc", "spec", "brier", "ece"):
                    holm_targets.append(st)

            for tag, list_a, list_b in [
                ("val_youden_fullval", per_c_youden_dyn, per_c_youden_full),
                ("val_youden_capval", per_c_youden_dyn_capval, per_c_youden_full),
                ("val_spec95_fullval", per_c_spec95_dyn, per_c_spec95_full),
                ("val_spec95_capval", per_c_spec95_dyn_capval, per_c_spec95_full),
            ]:
                for mname in ("bacc", "sens", "spec", "small_sens"):
                    va = np.mean([m[mname] for m in list_a], axis=0)
                    vb = np.mean([m[mname] for m in list_b], axis=0)
                    valid = np.all([m[f"valid_{mname}"] for m in list_a] + [m[f"valid_{mname}"] for m in list_b], axis=0)
                    st = boot_summary(va - vb, valid)
                    st["full"] = float(vb[0])
                    st["dyn512"] = float(va[0])
                    entry[tag][mname] = st

            sa = np.mean(seed_auroc_deltas, axis=0)
            sb = np.mean(seed_bacc_deltas, axis=0)
            entry["seed_delta_auroc_mean"] = float(sa.mean())
            entry["seed_delta_auroc_sd"] = float(sa.std(ddof=1))
            entry["seed_delta_bacc_mean"] = float(sb.mean())
            entry["seed_delta_bacc_sd"] = float(sb.std(ddof=1))
            audit[ds][arch_key] = entry

    holm_adjust(holm_targets)

    # Also add direct DSMIL readout comparison (official_avg vs bag_only) across full, dyn512, cap512, kcenter512
    dsmil_audit = {}
    for ds in ("CAMELYON16", "CAMELYON17"):
        centers = [-1] if ds == "CAMELYON16" else [0, 1, 2, 3, 4]
        dsmil_audit[ds] = {}
        for arm, pol in [("full", "full"), ("cap512_dyn", "full"), ("full", "cap512"), ("full", "kcenter512")]:
            key = f"train_{arm}_eval_{pol}"
            t_bag = extract_arch_slice(test_df[test_df.dataset == ds], "dsmil", arm, pol)
            t_off = extract_arch_slice(test_df[test_df.dataset == ds], "dsmil_official", arm, pol)
            per_bag, per_off = [], []
            for c in centers:
                info = boot_cache[(ds, c)]
                idx, w, y, small = info["slides"].index, info["weights"], info["label"], info["small"]
                gb = t_bag[t_bag.fold_center == c]
                go = t_off[t_off.fold_center == c]
                pb = gb.pivot(index=["seed", "draw"], columns="slide_id", values="active_prob")[idx].values
                lb = gb.pivot(index=["seed", "draw"], columns="slide_id", values="active_logit")[idx].values
                po = go.pivot(index=["seed", "draw"], columns="slide_id", values="active_prob")[idx].values
                lo = go.pivot(index=["seed", "draw"], columns="slide_id", values="active_logit")[idx].values
                per_bag.append(weighted_metric_vectors(pb, lb, y, small, w))
                per_off.append(weighted_metric_vectors(po, lo, y, small, w))
            row = {}
            for mname in ("auroc", "bacc", "sens", "spec", "small_sens", "brier", "ece"):
                vb = np.mean([m[mname] for m in per_bag], axis=0)
                vo = np.mean([m[mname] for m in per_off], axis=0)
                valid = np.all([m[f"valid_{mname}"] for m in per_bag] + [m[f"valid_{mname}"] for m in per_off], axis=0)
                st = boot_summary(vo - vb, valid)
                st["bag_only"] = float(vb[0])
                st["official_avg"] = float(vo[0])
                row[mname] = st
            dsmil_audit[ds][key] = row

    return {"m2_cross_arch": audit, "dsmil_dual_readout": dsmil_audit}


def _corr_and_slope(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 4 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return {"n": int(len(x)), "spearman_rho": float("nan"), "spearman_p": float("nan"), "ols_slope": float("nan"), "ols_se": float("nan")}
    rho, pval = stats.spearmanr(x, y)
    reg = stats.linregress(x, y)
    return {
        "n": int(len(x)),
        "spearman_rho": float(rho),
        "spearman_p": float(pval),
        "ols_slope": float(reg.slope),
        "ols_intercept": float(reg.intercept),
        "ols_se": float(reg.stderr),
        "ols_p": float(reg.pvalue),
    }


def run_mechanism_diagnostics(test_df: pd.DataFrame) -> dict:
    """Part 2a: Logit drift, log(N/N_train) correlations & slopes, and attention entropy dynamics."""
    diag = {}
    train_ref_map = {
        "full": None,  # use median test N
        "cap512_dyn": 512.0,
        "cap2048_dyn": 2048.0,
        "cap512": 512.0,
        "cap128": 128.0,
    }
    arm_specs = [
        ("abmil", "full"),
        ("abmil", "cap512_dyn"),
        ("abmil", "cap2048_dyn"),
        ("abmil", "cap512"),
        ("abmil", "cap128"),
        ("transmil", "full"),
        ("transmil", "cap512_dyn"),
        ("dsmil", "full"),
        ("dsmil", "cap512_dyn"),
        ("dsmil_official", "full"),
        ("dsmil_official", "cap512_dyn"),
    ]

    for ds in ("CAMELYON16", "CAMELYON17"):
        ds_df = test_df[test_df.dataset == ds]
        diag[ds] = {}
        # Pre-aggregate per-slide mean across 5 seeds for reference full arm of each arch
        ref_slide_means = {}
        for ak in ("abmil", "transmil", "dsmil", "dsmil_official"):
            sub = extract_arch_slice(ds_df, ak, "full", "full")
            ref_slide_means[ak] = (
                sub.groupby(["slide_id", "label", "stage", "reference_count"], as_index=False)
                .agg(
                    ref_logit=("active_logit", "mean"),
                    ref_prob=("active_prob", "mean"),
                    ref_entropy=("attn_entropy", "mean"),
                    ref_entropy_norm=("attn_entropy_norm", "mean"),
                )
            )

        for ak, arm in arm_specs:
            sub = extract_arch_slice(ds_df, ak, arm, "full")
            if sub.empty:
                continue
            per_slide = (
                sub.groupby(["slide_id", "label", "stage", "reference_count"], as_index=False)
                .agg(
                    logit=("active_logit", "mean"),
                    prob=("active_prob", "mean"),
                    entropy=("attn_entropy", "mean"),
                    entropy_norm=("attn_entropy_norm", "mean"),
                )
                .merge(
                    ref_slide_means[ak][["slide_id", "ref_logit", "ref_prob", "ref_entropy", "ref_entropy_norm"]],
                    on="slide_id",
                    validate="one_to_one",
                )
            )
            n_train = train_ref_map[arm] or float(np.median(per_slide["reference_count"].values))
            log_ratio = np.log(per_slide["reference_count"].values.astype(np.float64) / n_train)
            log_n = np.log(per_slide["reference_count"].values.astype(np.float64))
            per_slide["log_ratio"] = log_ratio
            per_slide["log_n"] = log_n
            per_slide["delta_logit"] = per_slide["logit"] - per_slide["ref_logit"]
            per_slide["delta_prob"] = per_slide["prob"] - per_slide["ref_prob"]
            per_slide["delta_entropy"] = per_slide["entropy"] - per_slide["ref_entropy"]

            neg = per_slide[per_slide.label == 0]
            pos = per_slide[per_slide.label == 1]
            small = pos[pos.stage.str.lower().isin(["micro", "itc"])]

            diag[ds][f"{ak}__{arm}"] = {
                "arch": ak,
                "train_arm": arm,
                "n_train_ref": float(n_train),
                "n_slides": int(len(per_slide)),
                "n_neg": int(len(neg)),
                "n_pos": int(len(pos)),
                "n_small": int(len(small)),
                "bag_size_quantiles": {
                    "min": int(per_slide.reference_count.min()),
                    "q25": float(np.quantile(per_slide.reference_count, 0.25)),
                    "median": float(np.median(per_slide.reference_count)),
                    "q75": float(np.quantile(per_slide.reference_count, 0.75)),
                    "max": int(per_slide.reference_count.max()),
                },
                "neg_logit": {
                    "mean": float(neg.logit.mean()),
                    "median": float(neg.logit.median()),
                    "delta_mean": float(neg.delta_logit.mean()),
                    "delta_median": float(neg.delta_logit.median()),
                    "prob_mean": float(neg.prob.mean()),
                    "delta_prob_mean": float(neg.delta_prob.mean()),
                },
                "pos_logit": {
                    "mean": float(pos.logit.mean()),
                    "median": float(pos.logit.median()),
                    "delta_mean": float(pos.delta_logit.mean()),
                    "delta_median": float(pos.delta_logit.median()),
                    "prob_mean": float(pos.prob.mean()),
                    "delta_prob_mean": float(pos.delta_prob.mean()),
                },
                "small_pos_logit": {
                    "mean": float(small.logit.mean()) if len(small) else float("nan"),
                    "median": float(small.logit.median()) if len(small) else float("nan"),
                    "delta_mean": float(small.delta_logit.mean()) if len(small) else float("nan"),
                    "delta_median": float(small.delta_logit.median()) if len(small) else float("nan"),
                },
                "logit_vs_log_ratio_neg": _corr_and_slope(neg.log_ratio.values, neg.logit.values),
                "logit_vs_log_ratio_pos": _corr_and_slope(pos.log_ratio.values, pos.logit.values),
                "delta_logit_vs_log_ratio_neg": _corr_and_slope(neg.log_ratio.values, neg.delta_logit.values),
                "delta_logit_vs_log_ratio_pos": _corr_and_slope(pos.log_ratio.values, pos.delta_logit.values),
                "entropy_neg": {
                    "mean": float(neg.entropy.mean()),
                    "median": float(neg.entropy.median()),
                    "norm_mean": float(neg.entropy_norm.mean()),
                    "delta_mean": float(neg.delta_entropy.mean()),
                    "vs_log_n": _corr_and_slope(neg.log_n.values, neg.entropy.values),
                    "delta_entropy_vs_delta_logit": _corr_and_slope(neg.delta_entropy.values, neg.delta_logit.values),
                },
                "entropy_pos": {
                    "mean": float(pos.entropy.mean()),
                    "median": float(pos.entropy.median()),
                    "norm_mean": float(pos.entropy_norm.mean()),
                    "delta_mean": float(pos.delta_entropy.mean()),
                    "vs_log_n": _corr_and_slope(pos.log_n.values, pos.entropy.values),
                    "delta_entropy_vs_delta_logit": _corr_and_slope(pos.delta_entropy.values, pos.delta_logit.values),
                },
            }

        # Also diagnose k-center 512 and M1 cap512 on full-trained models
        for ak in ("abmil", "transmil", "dsmil"):
            for pol in ("cap512", "kcenter512"):
                sub = extract_arch_slice(ds_df, ak, "full", pol)
                per_slide = (
                    sub.groupby(["slide_id", "label", "stage", "reference_count"], as_index=False)
                    .agg(
                        logit=("active_logit", "mean"),
                        prob=("active_prob", "mean"),
                        entropy=("attn_entropy", "mean"),
                        entropy_norm=("attn_entropy_norm", "mean"),
                    )
                    .merge(
                        ref_slide_means[ak][["slide_id", "ref_logit", "ref_prob", "ref_entropy"]],
                        on="slide_id",
                        validate="one_to_one",
                    )
                )
                per_slide["log_ratio"] = np.log(per_slide["reference_count"].values.astype(np.float64) / 512.0)
                per_slide["delta_logit"] = per_slide["logit"] - per_slide["ref_logit"]
                neg = per_slide[per_slide.label == 0]
                pos = per_slide[per_slide.label == 1]
                diag[ds][f"{ak}__full_eval_{pol}"] = {
                    "arch": ak,
                    "train_arm": "full",
                    "eval_policy": pol,
                    "neg_logit": {
                        "mean": float(neg.logit.mean()),
                        "delta_mean": float(neg.delta_logit.mean()),
                        "prob_mean": float(neg.prob.mean()),
                    },
                    "pos_logit": {
                        "mean": float(pos.logit.mean()),
                        "delta_mean": float(pos.delta_logit.mean()),
                        "prob_mean": float(pos.prob.mean()),
                    },
                    "logit_vs_log_ratio_neg": _corr_and_slope(neg.log_ratio.values, neg.logit.values),
                    "logit_vs_log_ratio_pos": _corr_and_slope(pos.log_ratio.values, pos.logit.values),
                    "delta_logit_vs_log_ratio_neg": _corr_and_slope(neg.log_ratio.values, neg.delta_logit.values),
                    "delta_logit_vs_log_ratio_pos": _corr_and_slope(pos.log_ratio.values, pos.delta_logit.values),
                }
    return diag


def evaluate_calibration_regime(
    ds: str,
    centers: list[int],
    val_sub: pd.DataFrame,
    test_sub: pd.DataFrame,
    boot_cache: dict,
    methods: list[tuple[str, str, float | str, float | None]],
) -> dict:
    """Fit each calibrator strictly on val_sub per (center, seed) and evaluate on test_sub.

    methods: list of (label, method_name, l2, explicit_n_ref_or_None)
    """
    per_method_boot: dict[str, list[dict[str, np.ndarray]]] = {m[0]: [] for m in methods}
    per_method_params: dict[str, list[dict]] = {m[0]: [] for m in methods}
    per_method_slide_probs: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {m[0]: [] for m in methods}
    per_method_pneg: dict[str, list[float]] = {m[0]: [] for m in methods}
    per_method_ppos: dict[str, list[float]] = {m[0]: [] for m in methods}

    for c in centers:
        info = boot_cache[(ds, c)]
        idx = info["slides"].index
        w, y, small, ref_sizes = info["weights"], info["label"], info["small"], info["ref_sizes"]

        vc = val_sub[val_sub.fold_center == c]
        tc = test_sub[test_sub.fold_center == c]
        piv_l = tc.pivot(index=["seed", "draw"], columns="slide_id", values="active_logit")[idx]

        # Pre-fit calibrators per seed on validation split
        cals: dict[tuple[str, int], object] = {}
        for m_label, m_name, l2_val, explicit_nref in methods:
            for seed in SEEDS:
                vs = vc[vc.seed == seed]
                cal = fit_calibrator(
                    logits=vs.active_logit.values,
                    labels=vs.label.values,
                    bag_sizes=vs.reference_count.values,
                    method=m_name,  # type: ignore[arg-type]
                    l2=l2_val,  # type: ignore[arg-type]
                    n_ref=explicit_nref,
                )
                cals[(m_label, seed)] = cal
                per_method_params[m_label].append(cal.to_dict())

        # Transform test cells & evaluate
        for m_label, _, _, _ in methods:
            cal_logits_rows, cal_probs_rows = [], []
            for (seed, draw), row in piv_l.iterrows():
                cal = cals[(m_label, int(seed))]
                z_cal = cal.transform_logits(row.values, ref_sizes)
                p_cal = logit_to_prob(z_cal)
                cal_logits_rows.append(z_cal)
                cal_probs_rows.append(p_cal)
            l_mat = np.vstack(cal_logits_rows)
            p_mat = np.vstack(cal_probs_rows)
            per_method_boot[m_label].append(weighted_metric_vectors(p_mat, l_mat, y, small, w))
            per_method_pneg[m_label].append(float(p_mat[:, y == 0].mean()))
            per_method_ppos[m_label].append(float(p_mat[:, y == 1].mean()))
            # Store per-cell arrays for pooled tertile summary
            per_method_slide_probs[m_label].append((p_mat, y, ref_sizes))

    # Compute pooled tertile edges across all test slides in this dataset
    all_sizes = np.concatenate([boot_cache[(ds, c)]["ref_sizes"] for c in centers])
    q1, q2 = np.quantile(all_sizes, [1.0 / 3.0, 2.0 / 3.0])
    tertile_edges = (float(q1), float(q2))

    # Aggregate metrics per method
    method_out = {}
    mean_boot: dict[str, dict[str, np.ndarray]] = {}
    valid_boot: dict[str, dict[str, np.ndarray]] = {}
    for m_label, _, _, _ in methods:
        clist = per_method_boot[m_label]
        mean_boot[m_label] = {}
        valid_boot[m_label] = {}
        m_res: dict = {
            "mean_p_neg": float(np.mean(per_method_pneg[m_label])),
            "mean_p_pos": float(np.mean(per_method_ppos[m_label])),
        }
        for mname in ("auroc", "bacc", "sens", "spec", "small_sens", "brier", "ece", "nll"):
            arr = np.mean([cm[mname] for cm in clist], axis=0)
            vld = np.all([cm[f"valid_{mname}"] for cm in clist], axis=0)
            mean_boot[m_label][mname] = arr
            valid_boot[m_label][mname] = vld
            m_res[mname] = float(arr[0])

        # Parameter medians & IQRs
        params = per_method_params[m_label]
        m_res["params"] = {
            k: {
                "median": float(np.median([p[k] for p in params])),
                "q25": float(np.quantile([p[k] for p in params], 0.25)),
                "q75": float(np.quantile([p[k] for p in params], 0.75)),
            }
            for k in ("a", "b", "c", "l2")
        }

        # Tertile metrics averaged over cells, then across centers
        tertile_acc: dict[str, dict[str, list[float]]] = {t: {} for t in ("short", "medium", "long")}
        for p_mat, y_c, sz_c in per_method_slide_probs[m_label]:
            # Compute per-cell tertile metrics and average over cells for this center
            c_cells = [bag_size_tertile_metrics(p_mat[k], y_c, sz_c, edges=tertile_edges) for k in range(len(p_mat))]
            for t in ("short", "medium", "long"):
                if c_cells[0][t].get("n", 0) == 0:
                    continue
                for k_metric in ("nll", "brier", "ece", "fpr_05", "tpr_05", "bacc_05", "mean_p_neg", "mean_p_pos"):
                    vals = [cc[t][k_metric] for cc in c_cells if np.isfinite(cc[t][k_metric])]
                    if vals:
                        tertile_acc[t].setdefault(k_metric, []).append(float(np.mean(vals)))
        m_res["tertiles"] = {
            t: {k: float(np.mean(v)) for k, v in metrics.items()}
            for t, metrics in tertile_acc.items()
        }
        method_out[m_label] = m_res

    # Paired bootstrap contrasts between key methods
    contrasts = {}
    pairs = [
        ("bscal_full_vs_raw", "bscal_full", "raw"),
        ("bscal_full_vs_ts", "bscal_full", "ts"),
        ("bscal_full_vs_platt", "bscal_full", "platt"),
        ("bscal_shift_vs_raw", "bscal_shift", "raw"),
        ("bscal_shift_vs_ts", "bscal_shift", "ts"),
        ("bscal_shift_vs_platt", "bscal_shift", "platt"),
        ("platt_vs_raw", "platt", "raw"),
        ("platt_vs_ts", "platt", "ts"),
        ("ts_vs_raw", "ts", "raw"),
    ]
    available = set(mean_boot.keys())
    for cname, ma, mb in pairs:
        if ma not in available or mb not in available:
            continue
        c_out = {}
        for mname in ("nll", "brier", "ece", "bacc", "spec", "sens", "small_sens", "auroc"):
            diff = mean_boot[ma][mname] - mean_boot[mb][mname]
            vld = valid_boot[ma][mname] & valid_boot[mb][mname]
            c_out[mname] = boot_summary(diff, vld)
        contrasts[cname] = c_out

    return {
        "tertile_edges": list(tertile_edges),
        "methods": method_out,
        "contrasts": contrasts,
    }


def run_calibration_benchmark(
    val_df: pd.DataFrame, test_df: pd.DataFrame, boot_cache: dict
) -> tuple[dict, pd.DataFrame, dict]:
    """Part 2b: Full zero-leakage calibration benchmark + L2 regularization ablation."""
    primary_methods = [
        ("raw", "raw", 0.0, None),
        ("ts", "ts", 0.0, None),
        ("platt", "platt", 1e-2, None),
        ("bscal_full", "bscal_full", 1e-2, None),
        ("bscal_shift", "bscal_shift", 1e-2, None),
        ("bscal_ts_shift", "bscal_ts_shift", 1e-2, 512.0),
        ("bscal_full_cv", "bscal_full", "cv", None),
        ("platt_cv", "platt", "cv", None),
    ]

    # (regime_id, arch_key, train_arm, test_eval_policy, val_eval_policy, is_10draw_mean, n_ref_ts_shift)
    regimes = [
        # Primary M2 cross-architecture
        ("M2_dyn512_fullval", "abmil", "cap512_dyn", "full", "full", False, 512.0),
        ("M2_dyn512_fullval", "transmil", "cap512_dyn", "full", "full", False, 512.0),
        ("M2_dyn512_fullval", "dsmil", "cap512_dyn", "full", "full", False, 512.0),
        ("M2_dyn512_fullval", "dsmil_official", "cap512_dyn", "full", "full", False, 512.0),
        # Additional ABMIL training-truncation regimes + full control
        ("M2_dyn2048_fullval", "abmil", "cap2048_dyn", "full", "full", False, 2048.0),
        ("M2_static512_fullval", "abmil", "cap512", "full", "full", False, 512.0),
        ("M2_static128_fullval", "abmil", "cap128", "full", "full", False, 128.0),
        ("Ref_full_fullval", "abmil", "full", "full", "full", False, None),
        ("Ref_full_fullval", "transmil", "full", "full", "full", False, None),
        ("Ref_full_fullval", "dsmil", "full", "full", "full", False, None),
        # M1 random cap-512 (single draw and 10-draw mean) — both full-val and matched-val
        ("M1_cap512_fullval", "abmil", "full", "cap512", "full", False, 512.0),
        ("M1_cap512_matchedval", "abmil", "full", "cap512", "cap512", False, 512.0),
        ("M1_cap512_10draw_fullval", "abmil", "full", "cap512", "full", True, 512.0),
        ("M1_cap512_10draw_matchedval", "abmil", "full", "cap512", "cap512", True, 512.0),
        ("M1_cap512_matchedval", "transmil", "full", "cap512", "cap512", False, 512.0),
        ("M1_cap512_10draw_matchedval", "transmil", "full", "cap512", "cap512", True, 512.0),
        ("M1_cap512_matchedval", "dsmil", "full", "cap512", "cap512", False, 512.0),
        ("M1_cap512_10draw_matchedval", "dsmil", "full", "cap512", "cap512", True, 512.0),
        # k-center 512 — both full-val and matched-val
        ("KCenter512_fullval", "abmil", "full", "kcenter512", "full", False, 512.0),
        ("KCenter512_matchedval", "abmil", "full", "kcenter512", "kcenter512", False, 512.0),
        ("KCenter512_fullval", "transmil", "full", "kcenter512", "full", False, 512.0),
        ("KCenter512_matchedval", "transmil", "full", "kcenter512", "kcenter512", False, 512.0),
        ("KCenter512_fullval", "dsmil", "full", "kcenter512", "full", False, 512.0),
        ("KCenter512_matchedval", "dsmil", "full", "kcenter512", "kcenter512", False, 512.0),
    ]

    results = {}
    flat_rows = []
    holm_bscal_vs_ts = []
    holm_bscal_vs_platt = []

    for ds in ("CAMELYON16", "CAMELYON17"):
        centers = [-1] if ds == "CAMELYON16" else [0, 1, 2, 3, 4]
        v_ds = val_df[val_df.dataset == ds]
        t_ds = test_df[test_df.dataset == ds]
        results[ds] = {}

        for regime_id, ak, arm, t_pol, v_pol, is_10d, nref_ts in regimes:
            v_sub = extract_arch_slice(v_ds, ak, arm, v_pol)
            t_sub = extract_arch_slice(t_ds, ak, arm, t_pol)
            if is_10d:
                t_sub = aggregate_draws_mean(t_sub)
                if v_pol != "full":
                    v_sub = aggregate_draws_mean(v_sub)
            methods_here = [
                (ml, mn, l2v, nref_ts if mn == "bscal_ts_shift" else explicit_r)
                for ml, mn, l2v, explicit_r in primary_methods
            ]
            key = f"{ak}__{regime_id}"
            res = evaluate_calibration_regime(ds, centers, v_sub, t_sub, boot_cache, methods_here)
            results[ds][key] = res

            if regime_id == "M2_dyn512_fullval" and ak in ("abmil", "transmil", "dsmil"):
                for metric in ("brier", "ece", "nll", "bacc"):
                    holm_bscal_vs_ts.append(res["contrasts"]["bscal_full_vs_ts"][metric])
                    holm_bscal_vs_platt.append(res["contrasts"]["bscal_full_vs_platt"][metric])

            for m_label, m_res in res["methods"].items():
                t_s = m_res["tertiles"].get("short", {})
                t_m = m_res["tertiles"].get("medium", {})
                t_l = m_res["tertiles"].get("long", {})
                flat_rows.append(
                    {
                        "dataset": ds,
                        "arch": ak,
                        "regime": regime_id,
                        "train_arm": arm,
                        "eval_policy": t_pol + ("_10draw" if is_10d else ""),
                        "val_policy": v_pol + ("_10draw" if (is_10d and v_pol != "full") else ""),
                        "method": m_label,
                        "auroc": round(m_res["auroc"], 3),
                        "bacc": round(m_res["bacc"], 3),
                        "sens": round(m_res["sens"], 3),
                        "spec": round(m_res["spec"], 3),
                        "small_sens": round(m_res["small_sens"], 3),
                        "brier": round(m_res["brier"], 5),
                        "ece": round(m_res["ece"], 5),
                        "nll": round(m_res["nll"], 5),
                        "mean_p_neg": round(m_res["mean_p_neg"], 4),
                        "mean_p_pos": round(m_res["mean_p_pos"], 4),
                        "short_ece": round(t_s.get("ece", float("nan")), 5),
                        "med_ece": round(t_m.get("ece", float("nan")), 5),
                        "long_ece": round(t_l.get("ece", float("nan")), 5),
                        "short_fpr05": round(t_s.get("fpr_05", float("nan")), 2),
                        "med_fpr05": round(t_m.get("fpr_05", float("nan")), 2),
                        "long_fpr05": round(t_l.get("fpr_05", float("nan")), 2),
                        "param_a_med": round(m_res["params"]["a"]["median"], 4),
                        "param_b_med": round(m_res["params"]["b"]["median"], 4),
                        "param_c_med": round(m_res["params"]["c"]["median"], 4),
                    }
                )

    holm_adjust(holm_bscal_vs_ts)
    holm_adjust(holm_bscal_vs_platt)

    # Regularization L2 ablation on M2 dyn-512 across all 3 archs
    l2_ablation = {}
    l2_grid: list[tuple[str, float | str]] = [
        ("0", 0.0),
        ("1e-3", 1e-3),
        ("1e-2", 1e-2),
        ("1e-1", 1e-1),
        ("1.0", 1.0),
        ("cv", "cv"),
    ]
    for ds in ("CAMELYON16", "CAMELYON17"):
        centers = [-1] if ds == "CAMELYON16" else [0, 1, 2, 3, 4]
        v_ds = val_df[val_df.dataset == ds]
        t_ds = test_df[test_df.dataset == ds]
        l2_ablation[ds] = {}
        for ak in ("abmil", "transmil", "dsmil"):
            v_sub = extract_arch_slice(v_ds, ak, "cap512_dyn", "full")
            t_sub = extract_arch_slice(t_ds, ak, "cap512_dyn", "full")
            ab_methods = []
            for m_base in ("platt", "bscal_full", "bscal_shift"):
                for ltag, lval in l2_grid:
                    ab_methods.append((f"{m_base}_l2_{ltag}", m_base, lval, None))
            ab_res = evaluate_calibration_regime(ds, centers, v_sub, t_sub, boot_cache, ab_methods)
            l2_ablation[ds][ak] = {
                k: {
                    "brier": v["brier"],
                    "ece": v["ece"],
                    "nll": v["nll"],
                    "bacc": v["bacc"],
                    "spec": v["spec"],
                    "auroc": v["auroc"],
                    "params": v["params"],
                }
                for k, v in ab_res["methods"].items()
            }

    return results, pd.DataFrame(flat_rows), l2_ablation


def format_summary_md(
    checks: dict,
    m2_out: dict,
    diag: dict,
    cal_res: dict,
    l2_ablation: dict,
) -> str:
    lines = ["# BagShift: Cross-Architecture M2 Audit & Bag-Size-Aware Calibration", ""]
    lines.append("## 0. Round 6 Alignment Verification")
    for k, v in checks.items():
        lines.append(f"- `{k}`: max abs probability diff = `{v:.2e}`")
    lines.append("")

    lines.append("## 1. Cross-Architecture M2 Audit (`dyn-512 -> full` vs `full -> full`)")
    for ds in ("CAMELYON16", "CAMELYON17"):
        lines.append(f"### {ds}")
        lines.append("| Arch | ΔAUROC [95% CI] | ΔBAcc [95% CI] | ΔSens | ΔSpec | ΔSmall | Brier (full→dyn) | ECE (full→dyn) | Val-Youden ΔBAcc | Val-Spec95 ΔSens |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for ak in ("abmil", "transmil", "dsmil", "dsmil_official"):
            e = m2_out["m2_cross_arch"][ds][ak]
            f = e["fixed_05"]
            vy = e["val_youden_fullval"]["bacc"]
            vs = e["val_spec95_fullval"]["sens"]
            lines.append(
                f"| {ak} | {f['auroc']['estimate']:+.2f} [{f['auroc']['ci_low']:.2f}, {f['auroc']['ci_high']:.2f}] "
                f"| {f['bacc']['estimate']:+.2f} [{f['bacc']['ci_low']:.2f}, {f['bacc']['ci_high']:.2f}] "
                f"| {f['sens']['estimate']:+.2f} | {f['spec']['estimate']:+.2f} | {f['small_sens']['estimate']:+.2f} "
                f"| {f['brier']['full']:.4f}→{f['brier']['dyn512']:.4f} | {f['ece']['full']:.4f}→{f['ece']['dyn512']:.4f} "
                f"| {vy['estimate']:+.2f} | {vs['estimate']:+.2f} |"
            )
        lines.append("")

    lines.append("## 2. DSMIL Dual Readout Audit (`official_dsmil_avg` vs `bag_only`)")
    for ds in ("CAMELYON16", "CAMELYON17"):
        lines.append(f"### {ds}")
        lines.append("| Regime | AUROC (bag→off, Δ) | BAcc (bag→off, Δ) | Spec (bag→off) | Brier (bag→off) | ECE (bag→off) |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for rkey, row in m2_out["dsmil_dual_readout"][ds].items():
            lines.append(
                f"| {rkey} | {row['auroc']['bag_only']:.2f}→{row['auroc']['official_avg']:.2f} ({row['auroc']['estimate']:+.2f}) "
                f"| {row['bacc']['bag_only']:.2f}→{row['bacc']['official_avg']:.2f} ({row['bacc']['estimate']:+.2f}) "
                f"| {row['spec']['bag_only']:.2f}→{row['spec']['official_avg']:.2f} "
                f"| {row['brier']['bag_only']:.4f}→{row['brier']['official_avg']:.4f} "
                f"| {row['ece']['bag_only']:.4f}→{row['ece']['official_avg']:.4f} |"
            )
        lines.append("")

    lines.append("## 3. Mechanism Diagnostics (Logit Drift, Bag-Size Dependence, Attention Entropy)")
    for ds in ("CAMELYON16", "CAMELYON17"):
        lines.append(f"### {ds}")
        lines.append("| Arch / Arm | Neg Δz (mean/med) | Pos Δz (mean/med) | Neg ρ(Δz, log N) / slope | Pos ρ(Δz, log N) / slope | Neg H(α) (ρ vs log N) | Pos H(α) (ρ vs log N) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for key, d in diag[ds].items():
            if "eval_policy" in d:
                continue
            nl, pl = d["neg_logit"], d["pos_logit"]
            dn = d["delta_logit_vs_log_ratio_neg"]
            dp = d["delta_logit_vs_log_ratio_pos"]
            en = d["entropy_neg"]
            ep = d["entropy_pos"]
            lines.append(
                f"| {key} | {nl['delta_mean']:+.2f}/{nl['delta_median']:+.2f} | {pl['delta_mean']:+.2f}/{pl['delta_median']:+.2f} "
                f"| {dn['spearman_rho']:+.3f} / {dn['ols_slope']:+.3f} | {dp['spearman_rho']:+.3f} / {dp['ols_slope']:+.3f} "
                f"| {en['mean']:.2f} ({en['vs_log_n']['spearman_rho']:+.3f}) | {ep['mean']:.2f} ({ep['vs_log_n']['spearman_rho']:+.3f}) |"
            )
        lines.append("")

    lines.append("## 4. Zero-Leakage Calibration Comparison (M2 `dyn-512 -> full`, M1, and k-center 512)")
    focus_keys = [
        "abmil__M2_dyn512_fullval",
        "transmil__M2_dyn512_fullval",
        "dsmil__M2_dyn512_fullval",
        "dsmil_official__M2_dyn512_fullval",
        "abmil__M2_dyn2048_fullval",
        "abmil__M2_static512_fullval",
        "abmil__M2_static128_fullval",
        "abmil__M1_cap512_matchedval",
        "abmil__M1_cap512_10draw_matchedval",
        "abmil__KCenter512_fullval",
        "abmil__KCenter512_matchedval",
        "transmil__KCenter512_matchedval",
        "dsmil__KCenter512_matchedval",
    ]
    for ds in ("CAMELYON16", "CAMELYON17"):
        lines.append(f"### {ds}")
        lines.append("| Regime | Method | AUROC | BAcc | Spec | Small | Brier | ECE | NLL | Long-Bag ECE / FPR@0.5 | Params (a, b, c) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for fkey in focus_keys:
            if fkey not in cal_res[ds]:
                continue
            block = cal_res[ds][fkey]["methods"]
            for m_label in ("raw", "ts", "platt", "bscal_full", "bscal_shift", "bscal_ts_shift", "bscal_full_cv"):
                m = block[m_label]
                tl = m["tertiles"].get("long", {})
                pa, pb, pc = m["params"]["a"]["median"], m["params"]["b"]["median"], m["params"]["c"]["median"]
                lines.append(
                    f"| {fkey} | {m_label} | {m['auroc']:.2f} | {m['bacc']:.2f} | {m['spec']:.2f} | {m['small_sens']:.2f} "
                    f"| {m['brier']:.4f} | {m['ece']:.4f} | {m['nll']:.4f} "
                    f"| {tl.get('ece', float('nan')):.4f} / {tl.get('fpr_05', float('nan')):.1f}% "
                    f"| {pa:.2f}, {pb:+.2f}, {pc:+.2f} |"
                )
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pred-dir",
        type=Path,
        default=Path(os.environ.get("BAGSHIFT_ARTIFACT_ROOT", str(ROOT / "artifacts/results"))) / "plan_a/m2_calibration/predictions",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "artifacts/results/plan_a/m2_calibration",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading val & test predictions...", flush=True)
    val_df, test_df = load_predictions(args.pred_dir)
    print(f"Loaded val={len(val_df)} rows, test={len(test_df)} rows", flush=True)

    print("[2/5] Verifying alignment against Round 6 saved predictions...", flush=True)
    checks = verify_against_round6(test_df)
    print("Round 6 checks:", json.dumps(checks, indent=2), flush=True)
    for k, v in checks.items():
        assert v < 1e-4, f"Round 6 alignment mismatch for {k}: {v}"

    boot_cache = build_center_bootstrap_cache(test_df)

    print("[3/5] Running cross-architecture M2 audit + DSMIL dual readout...", flush=True)
    m2_out = run_m2_cross_arch_audit(val_df, test_df, boot_cache)

    print("[4/5] Running mechanism diagnostics...", flush=True)
    diag = run_mechanism_diagnostics(test_df)

    print("[5/5] Running zero-leakage calibration benchmark + L2 ablation...", flush=True)
    cal_res, cal_table, l2_ablation = run_calibration_benchmark(val_df, test_df, boot_cache)

    summary_payload = {
        "round6_alignment_checks": checks,
        **m2_out,
        "calibration_benchmark": cal_res,
        "l2_ablation": l2_ablation,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "mechanism_diagnostics.json").write_text(json.dumps(diag, indent=2) + "\n", encoding="utf-8")
    cal_table.to_csv(args.out_dir / "calibration_comparison.csv", index=False)
    md = format_summary_md(checks, m2_out, diag, cal_res, l2_ablation)
    (args.out_dir / "summary.md").write_text(md, encoding="utf-8")
    print(f"[DONE] Wrote outputs to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
