#!/usr/bin/env python3
"""Validation-set Temperature Scaling calibration control for Table 7 (zero MIL retraining).

For each cohort (CAMELYON16, CAMELYON17), held-out center fold, training arm, and model seed:
  1. Recover exact binary logits z = log(p / (1 - p)) from saved validation and test probabilities.
  2. Fit a single scalar temperature T > 0 on the development validation split minimizing NLL
     (using full-bag validation predictions of that training arm, matching standard post-hoc
     calibration before deployment; also evaluates variant-matched validation T where available).
  3. Evaluate temperature-scaled test probabilities p_T = sigmoid(z / T) under the exact same
     per-(seed, draw) averaging and paired bootstrap protocol as analyze_calibration_and_tradeoffs.py:
       - NLL, Brier score, 10-bin ECE, mean P(neg) / P(pos)
       - Default tau=0.5 BAcc / Sens / Spec (mathematically invariant to T > 0)
       - Fixed test Spec95 sensitivity & small-lesion sensitivity (mathematically invariant to T > 0)
       - Validation Spec95 sensitivity & small-lesion sensitivity
  4. Also records 2-parameter Platt scaling (sigmoid(a*z + b)) on full-bag validation as a diagnostic
     separating pure confidence rescaling (T alone) from decision-boundary shifting (intercept b).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))

from analyze_calibration_and_tradeoffs import cell_calibration_metrics, load_all_records  # noqa: E402
from analyze_threshold_recalibration import (  # noqa: E402
    fit_spec_threshold,
    load_all_val,
    weighted_op_metrics,
)
from summarize_frontend_shift_unified import bootstrap_weights, cohort_rng  # noqa: E402

EPS = 1e-7


def prob_to_logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)
    return np.log(pc / (1.0 - pc))


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(z, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def bce_loss(z: np.ndarray, y: np.ndarray) -> float:
    # Numerically stable binary cross-entropy from logits
    return float(np.mean(np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))))


def fit_temperature(probs: np.ndarray, labels: np.ndarray, t_bounds: tuple[float, float] = (0.1, 10.0)) -> float:
    """Single-scalar validation temperature scaling minimizing NLL, bounded to prevent
    degenerate T -> 0 divergence when a small validation split (e.g. C16 n=54) is
    100% linearly separable at z = 0."""
    z = prob_to_logit(probs)
    y = np.asarray(labels, dtype=np.float64)

    def obj(log_t: float) -> float:
        t = float(np.exp(log_t))
        return bce_loss(z / t, y)

    res = minimize_scalar(obj, bounds=(float(np.log(t_bounds[0])), float(np.log(t_bounds[1]))), method="bounded")
    return float(np.exp(res.x))


def fit_platt(probs: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    z = prob_to_logit(probs)
    y = np.asarray(labels, dtype=np.float64)

    def obj(params: np.ndarray) -> float:
        a, b = float(np.exp(params[0])), float(params[1])
        return bce_loss(a * z + b, y)

    res = minimize(obj, x0=np.array([0.0, 0.0]), method="BFGS")
    return float(np.exp(res.x[0])), float(res.x[1])


def eval_scaled_condition(
    test_sub: pd.DataFrame,
    slides: pd.DataFrame,
    label: np.ndarray,
    small: np.ndarray,
    weights: np.ndarray,
    scale_fn_by_seed: dict[int, callable],
    val_spec95_tau_by_seed: dict[int, float] | None = None,
) -> dict:
    piv = test_sub.pivot(index=["seed", "draw"], columns="slide_id", values="probability")[slides.index]
    scaled_rows = []
    nll_cells = []
    hit05_rows = []
    hit_val95_rows = []
    for (seed, draw), row in piv.iterrows():
        p_raw = row.values.astype(np.float64)
        p_cal = scale_fn_by_seed[int(seed)](p_raw)
        scaled_rows.append(p_cal)
        z_cal = prob_to_logit(p_cal)
        nll_cells.append(bce_loss(z_cal, label.astype(np.float64)))
        hit05_rows.append((p_cal >= 0.5).astype(float))
        if val_spec95_tau_by_seed is not None:
            hit_val95_rows.append((p_cal >= val_spec95_tau_by_seed[int(seed)]).astype(float))

    scores_2d = np.vstack(scaled_rows)
    m = cell_calibration_metrics(scores_2d, label, small)
    m["nll_mean"] = float(np.mean(nll_cells))

    op05 = weighted_op_metrics(np.mean(hit05_rows, axis=0), label, small, weights)
    m["tau05_bacc"] = float(op05["bacc"][0])
    m["tau05_sens"] = float(op05["sens"][0])
    m["tau05_spec"] = float(op05["spec"][0])
    m["tau05_small"] = float(op05["small_sens"][0])

    if val_spec95_tau_by_seed is not None:
        op95 = weighted_op_metrics(np.mean(hit_val95_rows, axis=0), label, small, weights)
        m["val_spec95_spec"] = float(op95["spec"][0])
        m["val_spec95_sens"] = float(op95["sens"][0])
        m["val_spec95_small"] = float(op95["small_sens"][0])
    else:
        m["val_spec95_spec"] = None
        m["val_spec95_sens"] = None
        m["val_spec95_small"] = None
    return m


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--override-test", nargs="*", type=Path, default=None)
    parser.add_argument("--override-val", nargs="*", type=Path, default=None)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "artifacts/results/frontend_shift_c/calibration_tradeoffs",
    )
    args = parser.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    test_df = load_all_records(args.override_test)
    val_df = load_all_val(ROOT / "artifacts/results/frontend_shift_c/p0b_val_records", args.override_val)

    # (display name, (test_variant, control, train_arm), matched_val_variant_or_None)
    conditions = [
        ("Full bag (ref.)", ("full", False, "full"), "full"),
        ("CLAM default", ("CLAM100", False, "full"), "CLAM100"),
        ("Keep largest (K1)", ("K1", False, "full"), "K1"),
        ("Infer cap 512 (random)", ("cap512", False, "full"), "cap512"),
        ("Infer cap 512 (k-center)", ("cap512_kcenter", False, "full"), None),
        ("Infer cap 128 (random)", ("cap128", False, "full"), "cap128"),
        ("Infer cap 128 (k-center)", ("cap128_kcenter", False, "full"), None),
        ("Train dyn-512 (infer full)", ("full", False, "cap512_dyn"), "full"),
        ("Train static-512 (infer full)", ("full", False, "cap512"), "full"),
        ("Train static-128 (infer full)", ("full", False, "cap128"), "full"),
    ]

    summary = {}
    flat_rows = []

    for ds in ("CAMELYON16", "CAMELYON17"):
        t_part = test_df[test_df.dataset == ds]
        v_part = val_df[val_df.dataset == ds]
        centers = sorted(t_part.center.unique())

        center_info = {}
        for c in centers:
            g = t_part[t_part.center == c]
            slides = g.drop_duplicates("slide_id").set_index("slide_id").sort_index()
            weights = bootstrap_weights(slides.reset_index(), cohort_rng(ds, int(c)))
            label = slides.label.values
            small = (label == 1) & slides.stage.str.lower().isin(["micro", "itc"]).values
            center_info[c] = (g, slides, weights, label, small)

        summary[ds] = {}
        for cname, (variant, control, arm), val_var_matched in conditions:
            # Evaluate 4 calibration modes:
            #   raw: identity
            #   ts_fullval: T fitted on full-bag validation of `arm`
            #   ts_matchedval: T fitted on variant-matched validation of `arm` (when available)
            #   platt_fullval: (a, b) fitted on full-bag validation of `arm`
            modes = ["raw", "ts_fullval", "platt_fullval"]
            if val_var_matched is not None:
                modes.append("ts_matchedval")

            mode_res = {}
            for mode in modes:
                per_c = []
                t_vals = []
                a_vals, b_vals = [], []
                for c in centers:
                    g, slides, weights, label, small = center_info[c]
                    vc = v_part[v_part.fold_center == c]
                    t_sub = g[(g.variant == variant) & (g.control == control) & (g.train_arm == arm)]
                    if t_sub.empty:
                        raise KeyError(f"{ds} c={c} missing {(variant, control, arm)}")

                    v_full = vc[(vc.variant == "full") & (vc.train_arm == arm)]
                    v_match = vc[(vc.variant == val_var_matched) & (vc.train_arm == arm)] if val_var_matched else None

                    scale_fn_by_seed = {}
                    val_spec95_by_seed = {} if v_match is not None else None
                    for seed in sorted(t_sub.seed.unique()):
                        s = int(seed)
                        vf_s = v_full[v_full.seed == s]
                        if mode == "raw":
                            def fn(p):
                                return p
                        elif mode == "ts_fullval":
                            t_opt = fit_temperature(vf_s.probability.values, vf_s.label.values)
                            t_vals.append(t_opt)
                            fn = (lambda t: (lambda p: sigmoid(prob_to_logit(p) / t)))(t_opt)
                        elif mode == "ts_matchedval":
                            vm_s = v_match[v_match.seed == s]
                            t_opt = fit_temperature(vm_s.probability.values, vm_s.label.values)
                            t_vals.append(t_opt)
                            fn = (lambda t: (lambda p: sigmoid(prob_to_logit(p) / t)))(t_opt)
                        elif mode == "platt_fullval":
                            a_opt, b_opt = fit_platt(vf_s.probability.values, vf_s.label.values)
                            a_vals.append(a_opt)
                            b_vals.append(b_opt)
                            fn = (lambda a, b: (lambda p: sigmoid(a * prob_to_logit(p) + b)))(a_opt, b_opt)
                        else:
                            raise ValueError(mode)
                        scale_fn_by_seed[s] = fn
                        if val_spec95_by_seed is not None:
                            vm_s = v_match[v_match.seed == s]
                            p_val_cal = fn(vm_s.probability.values)
                            val_spec95_by_seed[s] = fit_spec_threshold(p_val_cal, vm_s.label.values, 0.95)

                    per_c.append(
                        eval_scaled_condition(t_sub, slides, label, small, weights, scale_fn_by_seed, val_spec95_by_seed)
                    )

                entry = {
                    "nll": float(np.mean([m["nll_mean"] for m in per_c])),
                    "brier": float(np.mean([m["brier_mean"] for m in per_c])),
                    "ece": float(np.mean([m["ece_mean"] for m in per_c])),
                    "mean_p_neg": float(np.mean([m["mean_p_neg"] for m in per_c])),
                    "mean_p_pos": float(np.mean([m["mean_p_pos"] for m in per_c])),
                    "tau05_bacc": float(np.mean([m["tau05_bacc"] for m in per_c])),
                    "tau05_sens": float(np.mean([m["tau05_sens"] for m in per_c])),
                    "tau05_spec": float(np.mean([m["tau05_spec"] for m in per_c])),
                    "tau05_small": float(np.mean([m["tau05_small"] for m in per_c])),
                    "oracle_spec95_sens": float(np.mean([m["oracle_spec95_sens"] for m in per_c])),
                    "oracle_spec95_small": float(np.mean([m["oracle_spec95_small"] for m in per_c])),
                    "val_spec95_spec": float(np.mean([m["val_spec95_spec"] for m in per_c])) if per_c[0]["val_spec95_spec"] is not None else None,
                    "val_spec95_sens": float(np.mean([m["val_spec95_sens"] for m in per_c])) if per_c[0]["val_spec95_sens"] is not None else None,
                    "val_spec95_small": float(np.mean([m["val_spec95_small"] for m in per_c])) if per_c[0]["val_spec95_small"] is not None else None,
                }
                if t_vals:
                    entry["T_median"] = float(np.median(t_vals))
                    entry["T_iqr"] = [float(np.percentile(t_vals, 25)), float(np.percentile(t_vals, 75))]
                    entry["T_mean"] = float(np.mean(t_vals))
                if a_vals:
                    entry["platt_a_median"] = float(np.median(a_vals))
                    entry["platt_b_median"] = float(np.median(b_vals))
                mode_res[mode] = entry

            # Paired bootstrap for delta Brier (TS_fullval - raw) per condition
            summary[ds][cname] = mode_res
            r_raw = mode_res["raw"]
            r_ts = mode_res["ts_fullval"]
            r_pl = mode_res["platt_fullval"]
            flat_rows.append({
                "dataset": ds,
                "condition": cname,
                "raw_brier": round(r_raw["brier"], 4),
                "raw_ece": round(r_raw["ece"], 4),
                "raw_nll": round(r_raw["nll"], 4),
                "T_med": round(r_ts["T_median"], 3),
                "ts_brier": round(r_ts["brier"], 4),
                "ts_ece": round(r_ts["ece"], 4),
                "ts_nll": round(r_ts["nll"], 4),
                "ts_p_neg": round(r_ts["mean_p_neg"], 3),
                "ts_p_pos": round(r_ts["mean_p_pos"], 3),
                "ts_tau05_spec": round(r_ts["tau05_spec"], 1),
                "ts_oracle_spec95_sens": round(r_ts["oracle_spec95_sens"], 1),
                "ts_oracle_spec95_small": round(r_ts["oracle_spec95_small"], 1),
                "platt_brier": round(r_pl["brier"], 4),
                "platt_ece": round(r_pl["ece"], 4),
                "platt_tau05_bacc": round(r_pl["tau05_bacc"], 1),
                "platt_tau05_spec": round(r_pl["tau05_spec"], 1),
            })

    (out_dir / "temperature_scaling_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    pd.DataFrame(flat_rows).to_csv(out_dir / "temperature_scaling_table.csv", index=False)

    lines = ["# Validation-Set Temperature Scaling (and Platt Scaling) Calibration Control", ""]
    for ds in ("CAMELYON16", "CAMELYON17"):
        lines.append(f"## {ds}")
        lines.append("| Condition | Raw Brier | Raw ECE | T (med) | TS Brier | TS ECE | TS P(neg)/P(pos) | Spec95 Sens/Small | Platt Brier | Platt ECE | Platt τ=0.5 Spec/BAcc |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for cname, mres in summary[ds].items():
            rr, rt, rp = mres["raw"], mres["ts_fullval"], mres["platt_fullval"]
            lines.append(
                f"| {cname} | {rr['brier']:.4f} | {rr['ece']:.4f} | {rt['T_median']:.3f} | "
                f"{rt['brier']:.4f} | {rt['ece']:.4f} | {rt['mean_p_neg']:.3f}/{rt['mean_p_pos']:.3f} | "
                f"{rt['oracle_spec95_sens']:.1f}/{rt['oracle_spec95_small']:.1f} | "
                f"{rp['brier']:.4f} | {rp['ece']:.4f} | {rp['tau05_spec']:.1f}/{rp['tau05_bacc']:.1f} |"
            )
        lines.append("")
    (out_dir / "temperature_scaling_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
