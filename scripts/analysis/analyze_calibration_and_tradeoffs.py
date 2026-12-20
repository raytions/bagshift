#!/usr/bin/env python3
"""Probability calibration (Brier score, 10-bin ECE, class-conditional mean probabilities)
vs. decision-threshold operating points (fixed test Spec=95% oracle vs. strict validation Spec>=95%)
computed strictly from saved per-case prediction probability CSVs (zero retraining/re-inference).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))

from summarize_frontend_shift_unified import B, bootstrap_weights, ci, cohort_rng  # noqa: E402


def cell_calibration_metrics(scores_2d: np.ndarray, label: np.ndarray, small: np.ndarray,
                             n_bins: int = 10) -> dict:
    """Compute per-(seed, draw) cell Brier, ECE, mean probs, and exact test Spec>=95% sensitivity."""
    k_cells, n = scores_2d.shape
    pos_mask = label == 1
    neg_mask = label == 0

    brier_per_slide = ((scores_2d - label[None, :]) ** 2).mean(axis=0)  # [N]
    brier_cells = ((scores_2d - label[None, :]) ** 2).mean(axis=1)  # [K]

    # 10-bin equal-width ECE per cell
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece_cells = np.zeros(k_cells)
    for k in range(k_cells):
        p = scores_2d[k]
        ece = 0.0
        for b in range(n_bins):
            if b < n_bins - 1:
                m = (p >= edges[b]) & (p < edges[b + 1])
            else:
                m = (p >= edges[b]) & (p <= edges[b + 1])
            if m.any():
                ece += (m.sum() / n) * abs(label[m].mean() - p[m].mean())
        ece_cells[k] = ece

    # Exact fixed test Spec >= 95% operating point per cell (oracle threshold on test negatives)
    n_neg = int(neg_mask.sum())
    max_fp = int(np.floor(0.05 * n_neg + 1e-12))
    sens_at_spec95 = np.zeros(k_cells)
    small_at_spec95 = np.zeros(k_cells)
    actual_spec_at_spec95 = np.zeros(k_cells)
    tau_spec95 = np.zeros(k_cells)
    hit_spec95_mat = np.zeros((k_cells, n))
    for k in range(k_cells):
        p = scores_2d[k]
        neg_sorted = np.sort(p[neg_mask])
        if max_fp == 0:
            tau = float(min(1.0, neg_sorted[-1] + 1e-7))
        else:
            lo = neg_sorted[n_neg - max_fp - 1]
            hi = neg_sorted[n_neg - max_fp]
            tau = float(0.5 * (lo + hi) if hi > lo else min(1.0, lo + 1e-7))
        tau_spec95[k] = tau
        hits = (p >= tau).astype(float)
        hit_spec95_mat[k] = hits
        sens_at_spec95[k] = 100.0 * hits[pos_mask].mean()
        small_at_spec95[k] = 100.0 * hits[small].mean() if small.any() else np.nan
        actual_spec_at_spec95[k] = 100.0 * (1.0 - hits[neg_mask]).mean()

    return {
        "brier_per_slide": brier_per_slide,
        "brier_mean": float(brier_cells.mean()),
        "ece_mean": float(ece_cells.mean()),
        "mean_p_neg": float(scores_2d[:, neg_mask].mean()),
        "mean_p_pos": float(scores_2d[:, pos_mask].mean()),
        "oracle_spec95_tau": float(np.median(tau_spec95)),
        "oracle_spec95_spec": float(actual_spec_at_spec95.mean()),
        "oracle_spec95_sens": float(sens_at_spec95.mean()),
        "oracle_spec95_small": float(small_at_spec95.mean()),
        "hit_spec95_avg": hit_spec95_mat.mean(axis=0),
    }


def load_all_records(override_files: list[Path] | None = None) -> pd.DataFrame:
    dirs = [
        ROOT / "artifacts/results/frontend_shift_pilot/p0_records",
        ROOT / "artifacts/results/frontend_shift_pilot/p0b_records",
        ROOT / "artifacts/results/frontend_shift_pilot/p1_records",
        ROOT / "artifacts/results/frontend_shift_c/p0c_test_records",
        ROOT / "artifacts/results/frontend_shift_c/p0d_records",
    ]
    dfs = []
    if override_files:
        for f in override_files:
            if f.exists():
                dfs.append(pd.read_csv(f, dtype={"slide_id": str, "patient": str}))
    for d in dirs:
        if not d.exists():
            continue
        for f in sorted(d.glob("*.csv")):
            if "timing" in f.name or "virchow2" in f.name:
                continue
            dfs.append(pd.read_csv(f, dtype={"slide_id": str, "patient": str}))
    df = pd.concat(dfs, ignore_index=True)
    df = df.drop_duplicates(subset=["slide_id", "train_arm", "variant", "control", "draw", "seed"], keep="first")
    df["dataset"] = np.where(df.center >= 0, "CAMELYON17", "CAMELYON16")
    return df


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--override-test", nargs="*", type=Path, default=None)
    parser.add_argument(
        "--recal-summary",
        type=Path,
        default=ROOT / "artifacts/results/frontend_shift_c/p0b_recalibration/summary.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "artifacts/results/frontend_shift_c/calibration_tradeoffs",
    )
    args = parser.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_all_records(args.override_test)
    recal = json.loads(args.recal_summary.read_text())

    conditions = [
        ("Full bag (ref.)", ("full", False, "full"), None),
        ("CLAM default", ("CLAM100", False, "full"), "CLAM100 vs full"),
        ("Keep largest (K1)", ("K1", False, "full"), "K1 vs full"),
        ("Infer cap 512 (random)", ("cap512", False, "full"), "M2 infer cap512 vs full"),
        ("Infer cap 512 (k-center)", ("cap512_kcenter", False, "full"), None),
        ("Infer cap 128 (random)", ("cap128", False, "full"), "M2 infer cap128 vs full"),
        ("Infer cap 128 (k-center)", ("cap128_kcenter", False, "full"), None),
        ("Train dyn-512 (infer full)", ("full", False, "cap512_dyn"), "M3 train512_dyn vs full (full-val tau)"),
        ("Train static-512 (infer full)", ("full", False, "cap512"), "M3 train512_static vs full (full-val tau)"),
        ("Train static-128 (infer full)", ("full", False, "cap128"), "M3 train128_static vs full (full-val tau)"),
    ]

    summary = {}
    flat_rows = []

    for ds in ("CAMELYON16", "CAMELYON17"):
        part = df[df.dataset == ds]
        centers = sorted(part.center.unique())
        center_info = {}
        for c in centers:
            g = part[part.center == c]
            slides = g.drop_duplicates("slide_id").set_index("slide_id").sort_index()
            weights = bootstrap_weights(slides.reset_index(), cohort_rng(ds, int(c)))
            label = slides.label.values
            small = (label == 1) & slides.stage.str.lower().isin(["micro", "itc"]).values
            center_info[c] = (g, slides, weights, label, small)

        summary[ds] = {}
        # Reference full-bag per center for paired Brier diff
        ref_brier_boot = {}
        ref_oracle_sens_boot = {}
        ref_oracle_small_boot = {}
        for c in centers:
            g, slides, weights, label, small = center_info[c]
            sub = g[(g.variant == "full") & (~g.control) & (g.train_arm == "full")]
            piv = sub.pivot(index=["seed", "draw"], columns="slide_id", values="probability")[slides.index].values
            m = cell_calibration_metrics(piv, label, small)
            ref_brier_boot[c] = (weights @ m["brier_per_slide"]) / weights.sum(1)
            wp, ws = weights[:, label == 1], weights[:, small]
            with np.errstate(divide="ignore", invalid="ignore"):
                ref_oracle_sens_boot[c] = 100.0 * (wp * m["hit_spec95_avg"][label == 1]).sum(1) / wp.sum(1)
                ref_oracle_small_boot[c] = 100.0 * (ws * m["hit_spec95_avg"][small]).sum(1) / ws.sum(1)

        for cname, (variant, control, arm), recal_key in conditions:
            per_c = []
            brier_diffs = []
            osens_diffs = []
            osmall_diffs = []
            valid_sens = []
            valid_small = []
            for c in centers:
                g, slides, weights, label, small = center_info[c]
                sub = g[(g.variant == variant) & (g.control == control) & (g.train_arm == arm)]
                if sub.empty:
                    raise KeyError(f"{ds} c={c} missing {(variant, control, arm)}")
                piv = sub.pivot(index=["seed", "draw"], columns="slide_id", values="probability")[slides.index].values
                m = cell_calibration_metrics(piv, label, small)
                per_c.append(m)
                b_boot = (weights @ m["brier_per_slide"]) / weights.sum(1)
                brier_diffs.append(b_boot - ref_brier_boot[c])
                wp, ws = weights[:, label == 1], weights[:, small]
                with np.errstate(divide="ignore", invalid="ignore"):
                    s_boot = 100.0 * (wp * m["hit_spec95_avg"][label == 1]).sum(1) / wp.sum(1)
                    sm_boot = 100.0 * (ws * m["hit_spec95_avg"][small]).sum(1) / ws.sum(1)
                osens_diffs.append(s_boot - ref_oracle_sens_boot[c])
                osmall_diffs.append(sm_boot - ref_oracle_small_boot[c])
                valid_sens.append(wp.sum(1) > 0)
                valid_small.append(ws.sum(1) > 0)

            d_brier = ci(np.mean(brier_diffs, axis=0), np.ones(B + 1, dtype=bool))
            d_osens = ci(np.mean(osens_diffs, axis=0), np.all(valid_sens, axis=0))
            d_osmall = ci(np.mean(osmall_diffs, axis=0), np.all(valid_small, axis=0))

            rec_spec95 = recal[ds][recal_key]["spec95_recal"] if (recal_key and recal_key in recal[ds]) else None

            entry = {
                "brier": float(np.mean([m["brier_mean"] for m in per_c])),
                "d_brier": d_brier,
                "ece": float(np.mean([m["ece_mean"] for m in per_c])),
                "mean_p_neg": float(np.mean([m["mean_p_neg"] for m in per_c])),
                "mean_p_pos": float(np.mean([m["mean_p_pos"] for m in per_c])),
                "oracle_spec95_tau": float(np.median([m["oracle_spec95_tau"] for m in per_c])),
                "oracle_spec95_spec": float(np.mean([m["oracle_spec95_spec"] for m in per_c])),
                "oracle_spec95_sens": float(np.mean([m["oracle_spec95_sens"] for m in per_c])),
                "oracle_spec95_small": float(np.mean([m["oracle_spec95_small"] for m in per_c])),
                "d_oracle_spec95_sens": d_osens,
                "d_oracle_spec95_small": d_osmall,
                "val_spec95_spec": rec_spec95["spec_a"] if rec_spec95 else None,
                "val_spec95_sens": rec_spec95["sens_a"] if rec_spec95 else None,
                "val_spec95_d_sens": rec_spec95["sens"]["estimate"] if rec_spec95 else None,
                "val_spec95_small": rec_spec95["small_sens_a"] if rec_spec95 else None,
                "val_spec95_d_small": rec_spec95["small_sens"]["estimate"] if rec_spec95 else None,
            }
            summary[ds][cname] = entry
            flat_rows.append({
                "dataset": ds, "condition": cname,
                "brier": round(entry["brier"], 4),
                "d_brier": round(d_brier["estimate"], 4),
                "ece": round(entry["ece"], 4),
                "mean_p_neg": round(entry["mean_p_neg"], 3),
                "mean_p_pos": round(entry["mean_p_pos"], 3),
                "oracle_spec95_sens": round(entry["oracle_spec95_sens"], 2),
                "oracle_spec95_d_sens": round(d_osens["estimate"], 2),
                "oracle_spec95_small": round(entry["oracle_spec95_small"], 2),
                "oracle_spec95_d_small": round(d_osmall["estimate"], 2),
                "val_spec95_spec": round(entry["val_spec95_spec"], 1) if entry["val_spec95_spec"] is not None else None,
                "val_spec95_d_sens": round(entry["val_spec95_d_sens"], 2) if entry["val_spec95_d_sens"] is not None else None,
                "val_spec95_d_small": round(entry["val_spec95_d_small"], 2) if entry["val_spec95_d_small"] is not None else None,
            })

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    pd.DataFrame(flat_rows).to_csv(out_dir / "calibration_table.csv", index=False)

    lines = ["# Probability Calibration (Brier, 10-bin ECE) vs. Fixed-Spec95 Operating Points", ""]
    for ds in ("CAMELYON16", "CAMELYON17"):
        lines.append(f"## {ds}")
        lines.append("| Condition | Brier (Δ) | ECE | P(neg) / P(pos) | Test Spec95 Sens (Δ) | Test Spec95 Small (Δ) | Val Spec95 Spec / ΔSens / ΔSmall |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for cname, e in summary[ds].items():
            vs = (
                f"{e['val_spec95_spec']:.1f}% / {e['val_spec95_d_sens']:+.2f} / {e['val_spec95_d_small']:+.2f}"
                if e["val_spec95_spec"] is not None else "—"
            )
            lines.append(
                f"| {cname} | {e['brier']:.4f} ({e['d_brier']['estimate']:+.4f}) | {e['ece']:.4f} | "
                f"{e['mean_p_neg']:.3f} / {e['mean_p_pos']:.3f} | "
                f"{e['oracle_spec95_sens']:.2f} ({e['d_oracle_spec95_sens']['estimate']:+.2f}) | "
                f"{e['oracle_spec95_small']:.2f} ({e['d_oracle_spec95_small']['estimate']:+.2f}) | {vs} |"
            )
        lines.append("")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
