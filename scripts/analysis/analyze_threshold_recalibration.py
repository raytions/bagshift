#!/usr/bin/env python3
"""Plan C (P0-b): Strict development-validation threshold recalibration.

For each model seed (and each C17 LOCO fold), thresholds are fitted ONLY on the
development validation split (C16 n=54; C17 n=80 per fold) and evaluated on the
held-out test slides under the unified single-draw per-seed paired bootstrap
protocol (10,000 resamples, seed 3407).

Calibration rules:
  1. fixed_05:     tau = 0.50 (original development threshold)
  2. youden_ref:   tau fitted by maximizing Youden's J on validation FULL bags;
                   applied unchanged to both full and shifted test bags
  3. youden_var:   tau fitted by maximizing Youden's J on validation VARIANT bags
                   (recalibrated for the front-end shift) vs youden_ref on full
  4. spec95_var:   tau = lowest threshold with >=95% specificity on validation
                   VARIANT negatives vs spec95 on validation FULL negatives
  5. m3_valcap_vs_valfull: for cap-trained models deployed on full bags (M3),
                   compares threshold tuned on capped validation bags vs
                   recalibrated on full validation bags vs fixed 0.5.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from summarize_frontend_shift_unified import bootstrap_weights, ci, cohort_rng

ROOT = Path(__file__).resolve().parents[2]


def fit_youden_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    """Midpoint threshold maximizing TPR - FPR on validation data.
    Ties broken toward the threshold closest to 0.5."""
    uniq = np.unique(scores)
    if len(uniq) == 1:
        return float(uniq[0])
    mids = np.concatenate([[0.0], 0.5 * (uniq[:-1] + uniq[1:]), [1.0]])
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    tpr = (pos[:, None] >= mids[None, :]).mean(axis=0)
    fpr = (neg[:, None] >= mids[None, :]).mean(axis=0)
    j = tpr - fpr
    best_j = j.max()
    cands = mids[np.isclose(j, best_j, atol=1e-12)]
    return float(cands[np.argmin(np.abs(cands - 0.5))])


def fit_spec_threshold(scores: np.ndarray, labels: np.ndarray, target_spec: float = 0.95) -> float:
    """Lowest midpoint threshold achieving specificity >= target_spec on validation negatives."""
    neg = np.sort(scores[labels == 0])
    # To achieve specificity >= target_spec, at most floor((1 - target_spec) * n_neg) negatives may be >= tau.
    n_neg = len(neg)
    max_fp = int(np.floor((1.0 - target_spec + 1e-12) * n_neg))
    if max_fp == 0:
        # Must exceed all validation negatives (cap safely just above max negative, or midpoint with min pos above it)
        return float(min(1.0, neg[-1] + 1e-4))
    # Negatives with index >= n_neg - max_fp are allowed to be FP; tau must be strictly above neg[n_neg - max_fp - 1]
    lo = neg[n_neg - max_fp - 1]
    hi = neg[n_neg - max_fp]
    return float(0.5 * (lo + hi) if hi > lo else min(1.0, lo + 1e-4))


def eval_hits_with_per_seed_thresholds(
    records: pd.DataFrame,
    slide_index: pd.Index,
    key: tuple[str, bool, str],
    thresholds: dict[int, float],
) -> np.ndarray:
    """Return [N] average positive-call indicator across (seed, draw) cells using per-seed threshold."""
    variant, control, arm = key
    sub = records[(records.variant == variant) & (records.control == control) & (records.train_arm == arm)]
    piv = sub.pivot(index=["seed", "draw"], columns="slide_id", values="probability")[slide_index]
    hits = []
    for (seed, draw), row in piv.iterrows():
        tau = thresholds[int(seed)]
        hits.append((row.values >= tau).astype(float))
    return np.mean(hits, axis=0)


def weighted_op_metrics(hit_pos: np.ndarray, label: np.ndarray, small: np.ndarray,
                        weights: np.ndarray) -> dict[str, np.ndarray]:
    pos_mask = label == 1
    neg_mask = label == 0
    wp, wn, ws = weights[:, pos_mask], weights[:, neg_mask], weights[:, small]
    sp, sn, ss = wp.sum(1), wn.sum(1), ws.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sens = 100.0 * (wp * hit_pos[pos_mask]).sum(1) / sp
        spec = 100.0 * (wn * (1.0 - hit_pos[neg_mask])).sum(1) / sn
        bacc = 0.5 * (sens + spec)
        small_sens = 100.0 * (ws * hit_pos[small]).sum(1) / ss
    return {
        "bacc": bacc, "sens": sens, "spec": spec, "small_sens": small_sens,
        "valid_bacc": (sp > 0) & (sn > 0), "valid_sens": sp > 0,
        "valid_spec": sn > 0, "valid_small_sens": ss > 0,
    }


def load_all_test(record_dirs: list[Path], override_files: list[Path] | None = None) -> pd.DataFrame:
    dfs = []
    if override_files:
        for f in override_files:
            if f.exists():
                dfs.append(pd.read_csv(f, dtype={"slide_id": str, "patient": str}))
    for d in record_dirs:
        if d.exists():
            for f in sorted(d.glob("*.csv")):
                dfs.append(pd.read_csv(f, dtype={"slide_id": str, "patient": str}))
    df = pd.concat(dfs, ignore_index=True)
    df = df.drop_duplicates(subset=["slide_id", "train_arm", "variant", "control", "draw", "seed"], keep="first")
    df["dataset"] = np.where(df.center >= 0, "CAMELYON17", "CAMELYON16")
    return df


def load_all_val(val_dir: Path, override_files: list[Path] | None = None) -> pd.DataFrame:
    dfs = []
    if override_files:
        for f in override_files:
            if f.exists():
                dfs.append(pd.read_csv(f, dtype={"slide_id": str, "patient": str}))
    for f in sorted(val_dir.glob("*.csv")):
        dfs.append(pd.read_csv(f, dtype={"slide_id": str, "patient": str}))
    df = pd.concat(dfs, ignore_index=True)
    df = df.drop_duplicates(subset=["slide_id", "fold_center", "train_arm", "variant", "draw", "seed"], keep="first")
    df["dataset"] = np.where(df.fold_center >= 0, "CAMELYON17", "CAMELYON16")
    return df


def fit_thresholds_for_condition(val_sub: pd.DataFrame, rule: str) -> dict[int, float]:
    out = {}
    for seed, g in val_sub.groupby("seed"):
        if rule == "fixed_05":
            out[int(seed)] = 0.5
        elif rule == "youden":
            out[int(seed)] = fit_youden_threshold(g.probability.values, g.label.values)
        elif rule == "spec95":
            out[int(seed)] = fit_spec_threshold(g.probability.values, g.label.values, 0.95)
        else:
            raise ValueError(rule)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-dir", type=Path, default=ROOT / "artifacts/results/frontend_shift_c/p0b_val_records")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts/results/frontend_shift_c/p0b_recalibration")
    parser.add_argument("--extra-p1-dir", type=Path, default=ROOT / "artifacts/results/frontend_shift_c/p0c_test_records")
    parser.add_argument("--override-test", nargs="*", type=Path, default=None)
    parser.add_argument("--override-val", nargs="*", type=Path, default=None)
    args = parser.parse_args()

    base = ROOT / "artifacts/results/frontend_shift_pilot"
    test_df = load_all_test([base / "p0_records", base / "p0b_records", base / "p1_records", args.extra_p1_dir], args.override_test)
    val_df = load_all_val(args.val_dir, args.override_val)

    # Define contrasts: (name, test_key_a, val_key_a, test_key_b, val_key_b)
    # key = (variant, control, train_arm); val_key = (variant, train_arm)
    arms_avail = set(test_df.train_arm.unique()) & set(val_df.train_arm.unique())
    contrasts = [
        ("CLAM100 vs full", ("CLAM100", False, "full"), ("CLAM100", "full"), ("full", False, "full"), ("full", "full")),
        ("T90 vs full", ("T90", False, "full"), ("T90", "full"), ("full", False, "full"), ("full", "full")),
        ("K1 vs full", ("K1", False, "full"), ("K1", "full"), ("full", False, "full"), ("full", "full")),
        ("M2 infer cap512 vs full", ("cap512", False, "full"), ("cap512", "full"), ("full", False, "full"), ("full", "full")),
        ("M2 infer cap128 vs full", ("cap128", False, "full"), ("cap128", "full"), ("full", False, "full"), ("full", "full")),
    ]
    for arm, label, cap_v in [
        ("cap512", "M3 train512_static vs full", "cap512"),
        ("cap512_dyn", "M3 train512_dyn vs full", "cap512"),
        ("cap128", "M3 train128_static vs full", "cap128"),
    ]:
        if arm in arms_avail:
            # 1) Full-val recalibrated threshold on M3 vs full-val threshold on train-full
            contrasts.append((f"{label} (full-val tau)", ("full", False, arm), ("full", arm), ("full", False, "full"), ("full", "full")))
            # 2) Capped-val threshold (un-recalibrated deployment of cap-trained model!) vs full-val on train-full
            contrasts.append((f"{label} (cap-val tau)", ("full", False, arm), (cap_v, arm), ("full", False, "full"), ("full", "full")))

    # Calibration regimes:
    # - fixed_05: tau=0.5 for both A and B
    # - youden_unrecal: tau_youden(B) applied to BOTH A and B (same fixed recalibrated threshold)
    # - youden_recal: tau_youden(A) for A, tau_youden(B) for B
    # - spec95_unrecal: tau_spec95(B) applied to BOTH A and B
    # - spec95_recal: tau_spec95(A) for A, tau_spec95(B) for B
    regimes = [
        ("fixed_05", "fixed_05", False),
        ("youden_unrecal", "youden", False),
        ("youden_recal", "youden", True),
        ("spec95_unrecal", "spec95", False),
        ("spec95_recal", "spec95", True),
    ]

    summary = {}
    flat_rows = []

    for dataset in ("CAMELYON16", "CAMELYON17"):
        t_ds = test_df[test_df.dataset == dataset]
        v_ds = val_df[val_df.dataset == dataset]
        centers = sorted(t_ds.center.unique())
        # Precompute paired bootstrap weights per center
        center_meta = {}
        for c in centers:
            g = t_ds[t_ds.center == c]
            slides = g.drop_duplicates("slide_id").set_index("slide_id").sort_index()
            weights = bootstrap_weights(slides.reset_index(), cohort_rng(dataset, int(c)))
            label = slides.label.values
            small = (label == 1) & slides.stage.str.lower().isin(["micro", "itc"]).values
            center_meta[c] = (g, slides, weights, label, small)

        summary[dataset] = {}
        for cname, tka, vka, tkb, vkb in contrasts:
            summary[dataset][cname] = {}
            for rname, base_rule, recal_a in regimes:
                per_center_metrics = []
                taus_a_all, taus_b_all = [], []
                for c in centers:
                    g, slides, weights, label, small = center_meta[c]
                    vc = v_ds[v_ds.fold_center == c]
                    vb = vc[(vc.variant == vkb[0]) & (vc.train_arm == vkb[1])]
                    va = vc[(vc.variant == vka[0]) & (vc.train_arm == vka[1])]
                    tau_b = fit_thresholds_for_condition(vb, base_rule)
                    tau_a = fit_thresholds_for_condition(va, base_rule) if recal_a else tau_b
                    taus_a_all.extend(tau_a.values())
                    taus_b_all.extend(tau_b.values())

                    ha = eval_hits_with_per_seed_thresholds(g, slides.index, tka, tau_a)
                    hb = eval_hits_with_per_seed_thresholds(g, slides.index, tkb, tau_b)
                    ma = weighted_op_metrics(ha, label, small, weights)
                    mb = weighted_op_metrics(hb, label, small, weights)
                    per_center_metrics.append((ma, mb))

                res = {
                    "tau_a_median": float(np.median(taus_a_all)),
                    "tau_a_iqr": [float(np.percentile(taus_a_all, 25)), float(np.percentile(taus_a_all, 75))],
                    "tau_b_median": float(np.median(taus_b_all)),
                }
                for m in ("bacc", "sens", "spec", "small_sens"):
                    valid = np.all([ma[f"valid_{m}"] & mb[f"valid_{m}"] for ma, mb in per_center_metrics], axis=0)
                    diff = np.mean([ma[m] - mb[m] for ma, mb in per_center_metrics], axis=0)
                    res[m] = ci(diff, valid)
                    res[f"{m}_a"] = float(np.mean([ma[m][0] for ma, _ in per_center_metrics]))
                    res[f"{m}_b"] = float(np.mean([mb[m][0] for _, mb in per_center_metrics]))
                summary[dataset][cname][rname] = res
                flat_rows.append({
                    "dataset": dataset, "contrast": cname, "regime": rname,
                    "tau_a_med": round(res["tau_a_median"], 3),
                    "tau_b_med": round(res["tau_b_median"], 3),
                    "bacc_a": round(res["bacc_a"], 2), "bacc_b": round(res["bacc_b"], 2),
                    "d_bacc": round(res["bacc"]["estimate"], 2),
                    "bacc_ci": f"[{res['bacc']['ci_low']:.2f}, {res['bacc']['ci_high']:.2f}]",
                    "sens_a": round(res["sens_a"], 2), "sens_b": round(res["sens_b"], 2),
                    "d_sens": round(res["sens"]["estimate"], 2),
                    "sens_ci": f"[{res['sens']['ci_low']:.2f}, {res['sens']['ci_high']:.2f}]",
                    "spec_a": round(res["spec_a"], 2), "spec_b": round(res["spec_b"], 2),
                    "d_spec": round(res["spec"]["estimate"], 2),
                    "small_a": round(res["small_sens_a"], 2), "small_b": round(res["small_sens_b"], 2),
                    "d_small": round(res["small_sens"]["estimate"], 2),
                    "small_ci": f"[{res['small_sens']['ci_low']:.2f}, {res['small_sens']['ci_high']:.2f}]",
                })

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    df_out = pd.DataFrame(flat_rows)
    df_out.to_csv(args.out_dir / "recalibration_table.csv", index=False)
    print(args.out_dir / "recalibration_table.csv")


if __name__ == "__main__":
    main()
