#!/usr/bin/env python3
"""Compute derived closure statistics from existing saved predictions (zero retraining).

Reads and writes below ``$BAGSHIFT_ARTIFACT_ROOT`` (default ``artifacts/results``); README.md lists the inputs.
Outputs ``plan_a/revision_truth/closure_derived_stats.json`` covering:
  1. Equal-specificity 10-draw Mean vs. Max comparison (C16 UNI2-h & C17 LOCO 3 archs),
     evaluated under both zero-leakage validation Spec>=95% thresholding and matched
     test-specificity (>=95%) operating points with paired bootstrap 95% CIs.
  2. Per-center CAMELYON17 LOCO M2 (Full@Full vs. Dyn512@Full vs. Dyn512@512) FPR,
     specificity, sensitivity, BAcc, 10-bin ECE, and Brier across Centers 0-4.
  3. CAMELYON16 10-draw Mean fixed-threshold sensitivity and micrometastasis sensitivity
     under initial (ep. 0-19) vs. unified (ep. 5-19) checkpoint selection with 95% CIs.
  4. CAMELYON17 negative/positive logit shifts comparing cross-regime full-bag difference
     (Dyn512@Full - Full@Full) against within-model expansion drift (Dyn512@Full - Dyn512@512).
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))

from analyze_threshold_recalibration import fit_spec_threshold, weighted_op_metrics  # noqa: E402
from summarize_frontend_shift_unified import bootstrap_weights, ci, cohort_rng  # noqa: E402

RES = Path(os.environ.get("BAGSHIFT_ARTIFACT_ROOT", ROOT / "artifacts/results"))
OUT = RES / "plan_a/revision_truth/closure_derived_stats.json"


def _ece_10bin(probs: np.ndarray, labels: np.ndarray) -> float:
    edges = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    n = len(labels)
    for i in range(10):
        lo, hi = edges[i], edges[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == 9 else probs < hi)
        if np.any(mask):
            ece += (mask.sum() / n) * abs(float(labels[mask].mean()) - float(probs[mask].mean()))
    return float(ece)


def _eval_mode_val_spec95(
    test_sub: pd.DataFrame,
    val_sub: pd.DataFrame,
    slides: pd.DataFrame,
    y: np.ndarray,
    small: np.ndarray,
    weights: np.ndarray,
    agg: str,
) -> tuple[dict[str, np.ndarray], list[float]]:
    taus: dict[int, float] = {}
    for sd, g in val_sub.groupby("seed"):
        gv = g.groupby("slide_id", as_index=False).agg(probability=("probability", agg), label=("label", "first"))
        taus[int(sd)] = float(fit_spec_threshold(gv.probability.values, gv.label.values, 0.95))
    piv = test_sub.groupby(["seed", "slide_id"], as_index=False)["probability"].agg(agg).pivot(
        index="seed", columns="slide_id", values="probability"
    )[slides.index]
    hits = np.mean([(row.values >= taus[int(sd)]).astype(float) for sd, row in piv.iterrows()], axis=0)
    return weighted_op_metrics(hits, y, small, weights), list(taus.values())


def _eval_mode_matched_spec(
    test_sub: pd.DataFrame,
    slides: pd.DataFrame,
    y: np.ndarray,
    small: np.ndarray,
    weights: np.ndarray,
    agg: str,
    target_spec: float = 0.95,
) -> dict[str, np.ndarray]:
    piv = test_sub.groupby(["seed", "slide_id"], as_index=False)["probability"].agg(agg).pivot(
        index="seed", columns="slide_id", values="probability"
    )[slides.index]
    hits_list = []
    for _, row in piv.iterrows():
        s = row.values
        tau = float(fit_spec_threshold(s, y, target_spec))
        hits_list.append((s >= tau).astype(float))
    hits = np.mean(hits_list, axis=0)
    return weighted_op_metrics(hits, y, small, weights)


def _summarize_pair(mean_list: list[dict], max_list: list[dict]) -> dict:
    out: dict[str, dict] = {"mean": {}, "max": {}, "max_minus_mean": {}}
    for m in ("bacc", "sens", "spec", "small_sens"):
        v_mn = np.all([x[f"valid_{m}"] for x in mean_list], axis=0)
        v_mx = np.all([x[f"valid_{m}"] for x in max_list], axis=0)
        arr_mn = np.mean([x[m] for x in mean_list], axis=0)
        arr_mx = np.mean([x[m] for x in max_list], axis=0)
        out["mean"][m] = ci(arr_mn, v_mn)
        out["max"][m] = ci(arr_mx, v_mx)
        out["max_minus_mean"][m] = ci(arr_mx - arr_mn, v_mn & v_mx)
    return out


def compute_mean_vs_max_equal_spec() -> dict:
    result: dict = {}

    # 1. CAMELYON16 UNI2-h (unified round6)
    v16 = pd.read_csv(RES / "round6/val_full.csv", dtype={"slide_id": str, "patient": str})
    t16 = pd.read_csv(RES / "round6/mit/c16_uni2.csv", dtype={"slide_id": str, "patient": str})
    v16 = v16[(v16.train_arm == "full") & (v16.variant == "cap512")]
    t16 = t16[(t16.train_arm == "full") & ~t16.control & (t16.variant == "cap512_random")]
    slides16 = t16.drop_duplicates("slide_id").set_index("slide_id").sort_index()
    y16 = slides16.label.values
    small16 = (y16 == 1) & slides16.stage.str.lower().isin(["micro", "itc"]).values
    w16 = bootstrap_weights(slides16.reset_index(), cohort_rng("CAMELYON16_UNI2", -1))

    mn_v, taus_mn = _eval_mode_val_spec95(t16, v16, slides16, y16, small16, w16, "mean")
    mx_v, taus_mx = _eval_mode_val_spec95(t16, v16, slides16, y16, small16, w16, "max")
    mn_m = _eval_mode_matched_spec(t16, slides16, y16, small16, w16, "mean", 0.95)
    mx_m = _eval_mode_matched_spec(t16, slides16, y16, small16, w16, "max", 0.95)

    c16_res = {
        "source": "round6/mit/c16_uni2.csv + round6/val_full.csv (unified ep 5-19)",
        "val_spec95": _summarize_pair([mn_v], [mx_v]),
        "matched_test_spec95": _summarize_pair([mn_m], [mx_m]),
        "val_tau_median": {"mean": float(np.median(taus_mn)), "max": float(np.median(taus_mx))},
    }
    result["CAMELYON16_UNI2_ABMIL"] = c16_res

    # 2. CAMELYON17 LOCO (Unified ep 5-19 ABMIL, TransMIL, DSMIL)
    for arch in ("abmil", "transmil", "dsmil"):
        mn_v_c, mx_v_c, mn_m_c, mx_m_c = [], [], [], []
        taus_mn_all, taus_mx_all = [], []
        for fold in range(5):
            if arch == "abmil":
                vf = pd.read_csv(
                    RES / f"plan_a/m2_calibration/predictions/camelyon17_loco{fold}_unified_abmil_val_predictions.csv.gz",
                    dtype={"slide_id": str, "patient": str},
                )
                tf = pd.read_csv(
                    RES / f"plan_a/m2_calibration/predictions/camelyon17_loco{fold}_unified_abmil_test_predictions.csv.gz",
                    dtype={"slide_id": str, "patient": str},
                )
                vf = vf[(vf.train_arm == "full") & (vf.eval_policy == "cap512")]
                tf = tf[(tf.train_arm == "full") & (tf.eval_policy == "cap512")]
            else:
                vf = pd.read_csv(
                    RES / f"plan_a/m2_calibration/predictions/camelyon17_loco{fold}_val_predictions.csv.gz",
                    dtype={"slide_id": str, "patient": str},
                )
                tf = pd.read_csv(
                    RES / f"plan_a/m2_calibration/predictions/camelyon17_loco{fold}_test_predictions.csv.gz",
                    dtype={"slide_id": str, "patient": str},
                )
                vf = vf[(vf.arch == arch) & (vf.train_arm == "full") & (vf.eval_policy == "cap512")]
                tf = tf[(tf.arch == arch) & (tf.train_arm == "full") & (tf.eval_policy == "cap512")]
            sl = tf.drop_duplicates("slide_id").set_index("slide_id").sort_index()
            y = sl.label.values
            sm = (y == 1) & sl.stage.str.lower().isin(["micro", "itc"]).values
            w = bootstrap_weights(sl.reset_index(), cohort_rng("CAMELYON17_UNI2", fold))

            m_v, tm = _eval_mode_val_spec95(tf, vf, sl, y, sm, w, "mean")
            x_v, tx = _eval_mode_val_spec95(tf, vf, sl, y, sm, w, "max")
            mn_v_c.append(m_v)
            mx_v_c.append(x_v)
            taus_mn_all.extend(tm)
            taus_mx_all.extend(tx)
            mn_m_c.append(_eval_mode_matched_spec(tf, sl, y, sm, w, "mean", 0.95))
            mx_m_c.append(_eval_mode_matched_spec(tf, sl, y, sm, w, "max", 0.95))

        src = (
            "plan_a/m2_calibration/predictions/camelyon17_loco{0..4}_unified_abmil_{val,test}_predictions.csv.gz"
            if arch == "abmil"
            else "plan_a/m2_calibration/predictions/camelyon17_loco{0..4}_{val,test}_predictions.csv.gz"
        )
        result[f"CAMELYON17_LOCO_{arch.upper()}"] = {
            "source": src,
            "checkpoint_note": "unified ep 5-19 checkpoints",
            "val_spec95": _summarize_pair(mn_v_c, mx_v_c),
            "matched_test_spec95": _summarize_pair(mn_m_c, mx_m_c),
            "val_tau_median": {"mean": float(np.median(taus_mn_all)), "max": float(np.median(taus_mx_all))},
        }
    return result


def compute_c17_m2_per_center() -> dict:
    out: dict = {
        "source": "plan_a/m2_calibration/predictions/camelyon17_loco{0..4}_{unified_abmil_,}test_predictions.csv.gz",
        "architectures": {},
    }
    abmil_dfs = [
        pd.read_csv(
            RES / f"plan_a/m2_calibration/predictions/camelyon17_loco{fold}_unified_abmil_test_predictions.csv.gz",
            dtype={"slide_id": str, "patient": str},
        )
        for fold in range(5)
    ]
    fold_dfs = [
        pd.read_csv(
            RES / f"plan_a/m2_calibration/predictions/camelyon17_loco{fold}_test_predictions.csv.gz",
            dtype={"slide_id": str, "patient": str},
        )
        for fold in range(5)
    ]

    for arch in ("abmil", "transmil", "dsmil"):
        per_center = {}
        for fold in range(5):
            df = abmil_dfs[fold] if arch == "abmil" else fold_dfs[fold][fold_dfs[fold].arch == arch]
            n_neg = int(df[df.label == 0].slide_id.nunique())
            n_pos = int(df[df.label == 1].slide_id.nunique())
            c_rec: dict = {"center": fold, "n_neg": n_neg, "n_pos": n_pos}
            for cell_name, train_arm, eval_pol in (
                ("Full@Full", "full", "full"),
                ("Dyn512@Full", "cap512_dyn", "full"),
                ("Dyn512@512", "cap512_dyn", "cap512"),
            ):
                sub = df[(df.train_arm == train_arm) & (df.eval_policy == eval_pol)]
                # Average per (seed, draw) cell first (single-draw convention)
                fprs, specs, senss, baccs, eces, briers = [], [], [], [], [], []
                for (_, _), g in sub.groupby(["seed", "draw"]):
                    y = g.label.values.astype(int)
                    p = g.probability.values.astype(float)
                    pred = p >= 0.5
                    neg_m = y == 0
                    pos_m = y == 1
                    fpr = float(pred[neg_m].mean() * 100.0)
                    spec = 100.0 - fpr
                    sens = float(pred[pos_m].mean() * 100.0)
                    fprs.append(fpr)
                    specs.append(spec)
                    senss.append(sens)
                    baccs.append(0.5 * (sens + spec))
                    eces.append(_ece_10bin(p, y))
                    briers.append(float(np.mean((p - y) ** 2)))
                c_rec[cell_name] = {
                    "fpr": float(np.mean(fprs)),
                    "spec": float(np.mean(specs)),
                    "sens": float(np.mean(senss)),
                    "bacc": float(np.mean(baccs)),
                    "ece": float(np.mean(eces)),
                    "brier": float(np.mean(briers)),
                }
            c_rec["delta_fpr_m2_minus_full"] = c_rec["Dyn512@Full"]["fpr"] - c_rec["Full@Full"]["fpr"]
            c_rec["delta_ece_m2_minus_full"] = c_rec["Dyn512@Full"]["ece"] - c_rec["Full@Full"]["ece"]
            c_rec["delta_fpr_dyn_expansion"] = c_rec["Dyn512@Full"]["fpr"] - c_rec["Dyn512@512"]["fpr"]
            per_center[f"center_{fold}"] = c_rec

        mean_rec: dict = {}
        for cell_name in ("Full@Full", "Dyn512@Full", "Dyn512@512"):
            mean_rec[cell_name] = {
                m: float(np.mean([per_center[f"center_{c}"][cell_name][m] for c in range(5)]))
                for m in ("fpr", "spec", "sens", "bacc", "ece", "brier")
            }
        mean_rec["delta_fpr_m2_minus_full"] = mean_rec["Dyn512@Full"]["fpr"] - mean_rec["Full@Full"]["fpr"]
        mean_rec["delta_ece_m2_minus_full"] = mean_rec["Dyn512@Full"]["ece"] - mean_rec["Full@Full"]["ece"]
        mean_rec["delta_fpr_dyn_expansion"] = mean_rec["Dyn512@Full"]["fpr"] - mean_rec["Dyn512@512"]["fpr"]
        mean_rec["centers_with_higher_m2_fpr"] = int(
            sum(1 for c in range(5) if per_center[f"center_{c}"]["delta_fpr_m2_minus_full"] > 0)
        )

        out["architectures"][arch] = {
            "checkpoint_note": "unified ep 5-19 checkpoints",
            "per_center": per_center,
            "mean_5centers": mean_rec,
        }
    return out


def compute_c16_10draw_sens_harmonization() -> dict:
    # Initial rule (ep 0-19) from frontend_shift_pilot/p1_records/c16_trainfull.csv
    df_old = pd.read_csv(
        RES / "frontend_shift_pilot/p1_records/c16_trainfull.csv",
        dtype={"slide_id": str, "patient": str},
    )
    df_old = df_old[(df_old.train_arm == "full") & ~df_old.control & df_old.variant.isin(["full", "cap512"])]
    slides = df_old.drop_duplicates("slide_id").set_index("slide_id").sort_index()
    y = slides.label.values
    small = (y == 1) & slides.stage.str.lower().isin(["micro", "itc"]).values
    w = bootstrap_weights(slides.reset_index(), cohort_rng("CAMELYON16_UNI2", -1))

    piv_full = df_old[df_old.variant == "full"].pivot(index="seed", columns="slide_id", values="probability")[slides.index]
    piv_mean = (
        df_old[df_old.variant == "cap512"]
        .groupby(["seed", "slide_id"], as_index=False)["probability"]
        .mean()
        .pivot(index="seed", columns="slide_id", values="probability")[slides.index]
    )
    hits_full = (piv_full.to_numpy() >= 0.5).mean(axis=0)
    hits_mean = (piv_mean.to_numpy() >= 0.5).mean(axis=0)
    m_full = weighted_op_metrics(hits_full, y, small, w)
    m_mean = weighted_op_metrics(hits_mean, y, small, w)

    old_out = {}
    for m in ("sens", "small_sens", "bacc"):
        valid = m_full[f"valid_{m}"] & m_mean[f"valid_{m}"]
        old_out[f"full_{m}"] = ci(m_full[m], m_full[f"valid_{m}"])
        old_out[f"mean10_{m}"] = ci(m_mean[m], m_mean[f"valid_{m}"])
        old_out[f"d_{m}"] = ci(m_mean[m] - m_full[m], valid)

    # Unified rule (ep 5-19) directly from draw_aggregation_summary.json
    da = json.loads((RES / "draw_aggregation_summary.json").read_text())["CAMELYON16_UNI2"]
    new_out = {
        "full_sens": da["full"]["sens"],
        "mean10_sens": da["mean"]["sens"],
        "d_sens": da["mean"]["d_sens"],
        "full_small_sens": da["full"]["small_sens"],
        "mean10_small_sens": da["mean"]["small_sens"],
        "d_small_sens": da["mean"]["d_small_sens"],
        "full_bacc": da["full"]["bacc"],
        "mean10_bacc": da["mean"]["bacc"],
        "d_bacc": da["mean"]["d_bacc"],
    }
    return {
        "initial_ep0_19": old_out,
        "unified_ep5_19": new_out,
        "delta_unified_minus_initial": {
            "d_sens": new_out["d_sens"]["estimate"] - old_out["d_sens"]["estimate"],
            "d_small_sens": new_out["d_small_sens"]["estimate"] - old_out["d_small_sens"]["estimate"],
            "d_bacc": new_out["d_bacc"]["estimate"] - old_out["d_bacc"]["estimate"],
        },
    }


def compute_c17_logit_decomposition() -> dict:
    abmil_all = pd.concat(
        [
            pd.read_csv(
                RES / f"plan_a/m2_calibration/predictions/camelyon17_loco{fold}_unified_abmil_test_predictions.csv.gz",
                dtype={"slide_id": str, "patient": str},
            )
            for fold in range(5)
        ],
        ignore_index=True,
    )
    dfs = [
        pd.read_csv(
            RES / f"plan_a/m2_calibration/predictions/camelyon17_loco{fold}_test_predictions.csv.gz",
            dtype={"slide_id": str, "patient": str},
        )
        for fold in range(5)
    ]
    df_all = pd.concat(dfs, ignore_index=True)
    out = {}
    for arch in ("abmil", "transmil", "dsmil"):
        rec = {}
        arch_df = abmil_all if arch == "abmil" else df_all[df_all.arch == arch]
        for cls_name, lbl in (("neg", 0), ("pos", 1)):
            sub = arch_df[arch_df.label == lbl]
            g = sub.groupby(["train_arm", "eval_policy"])["logit"].mean()
            rec[cls_name] = {
                "full_at_full": float(g[("full", "full")]),
                "dyn512_at_512": float(g[("cap512_dyn", "cap512")]),
                "dyn512_at_full": float(g[("cap512_dyn", "full")]),
                "cross_regime_full_bag_gap": float(g[("cap512_dyn", "full")] - g[("full", "full")]),
                "within_model_dyn_expansion_drift": float(g[("cap512_dyn", "full")] - g[("cap512_dyn", "cap512")]),
            }
        rec["checkpoint_note"] = "unified ep 5-19 checkpoints"
        out[arch] = rec
    return out


def main() -> None:
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mean_vs_max_equal_spec": compute_mean_vs_max_equal_spec(),
        "c17_m2_per_center": compute_c17_m2_per_center(),
        "c16_10draw_sens_harmonization": compute_c16_10draw_sens_harmonization(),
        "c17_logit_decomposition": compute_c17_logit_decomposition(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT}")

    # Compact summary printout
    print("\n=== Mean vs Max (val Spec>=95% / matched test Spec>=95%) ===")
    for k, v in payload["mean_vs_max_equal_spec"].items():
        vs = v["val_spec95"]
        ms = v["matched_test_spec95"]
        print(
            f"  {k:24s} | val-S95 Max-Mean: dBAcc={vs['max_minus_mean']['bacc']['estimate']:+.2f} "
            f"[{vs['max_minus_mean']['bacc']['ci_low']:+.2f},{vs['max_minus_mean']['bacc']['ci_high']:+.2f}] "
            f"dSens={vs['max_minus_mean']['sens']['estimate']:+.2f} dSpec={vs['max_minus_mean']['spec']['estimate']:+.2f} "
            f"dSmall={vs['max_minus_mean']['small_sens']['estimate']:+.2f} | "
            f"matched-S95 dSens={ms['max_minus_mean']['sens']['estimate']:+.2f} "
            f"[{ms['max_minus_mean']['sens']['ci_low']:+.2f},{ms['max_minus_mean']['sens']['ci_high']:+.2f}]"
        )

    print("\n=== C17 M2 per-center FPR (Full@Full -> Dyn512@Full) ===")
    for arch, v in payload["c17_m2_per_center"]["architectures"].items():
        pc = v["per_center"]
        s = ", ".join(
            f"C{c}:{pc[f'center_{c}']['Full@Full']['fpr']:.1f}->{pc[f'center_{c}']['Dyn512@Full']['fpr']:.1f}"
            for c in range(5)
        )
        print(f"  {arch:8s}: {s} | mean ΔFPR={v['mean_5centers']['delta_fpr_m2_minus_full']:+.2f} ({v['mean_5centers']['centers_with_higher_m2_fpr']}/5)")

    print("\n=== C16 10-draw Mean Sens harmonization ===")
    h = payload["c16_10draw_sens_harmonization"]
    for m in ("d_sens", "d_small_sens", "d_bacc"):
        o, n = h["initial_ep0_19"][m], h["unified_ep5_19"][m]
        print(f"  {m:12s}: init={o['estimate']:+.2f} [{o['ci_low']:+.2f},{o['ci_high']:+.2f}] | unif={n['estimate']:+.2f} [{n['ci_low']:+.2f},{n['ci_high']:+.2f}]")


if __name__ == "__main__":
    main()
