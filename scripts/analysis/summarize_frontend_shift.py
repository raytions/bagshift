#!/usr/bin/env python3
"""Paired statistics for the front-end selection shift pilot (docs/47).

Reads per-slide x variant x draw x seed records written by evaluate_frontend_shift.py.
Slide score = probability averaged over seeds (and draws). Paired bootstrap with one shared
weight matrix: CAMELYON16 slides resampled within label; CAMELYON17 patients resampled within
each held-out center, estimate = mean over centers of the per-center difference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
B = 10_000


def weighted_auroc(score: np.ndarray, label: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """AUROC (x100) for each row of slide weights; ties count one half."""
    pos, neg = score[label == 1], score[label == 0]
    compare = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
    wp, wn = weights[:, label == 1], weights[:, label == 0]
    return 100 * np.einsum("bp,pn,bn->b", wp, compare, wn) / (wp.sum(1) * wn.sum(1))


def weighted_sens(score: np.ndarray, subset: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Sensitivity (x100) at 0.5 over the slides in `subset` (positives, or small-lesion positives)."""
    hit = (score >= 0.5).astype(float)
    return 100 * (weights[:, subset] * hit[subset]).sum(1) / weights[:, subset].sum(1)


def weighted_bacc(score: np.ndarray, label: np.ndarray, weights: np.ndarray) -> np.ndarray:
    hit = ((score >= 0.5) == (label == 1)).astype(float)
    sens = (weights[:, label == 1] * hit[label == 1]).sum(1) / weights[:, label == 1].sum(1)
    spec = (weights[:, label == 0] * hit[label == 0]).sum(1) / weights[:, label == 0].sum(1)
    return 50 * (sens + spec)


def bootstrap_weights(slides: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Row 0 = identity (point estimate); rows 1..B = resamples."""
    n = len(slides)
    weights = np.zeros((B + 1, n))
    weights[0] = 1
    if slides.patient.nunique() == n:  # CAMELYON16: stratify by label
        for label in (0, 1):
            idx = np.flatnonzero(slides.label.values == label)
            weights[1:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=B)
    else:  # CAMELYON17 center: resample patients
        codes, patients = pd.factorize(slides.patient)
        counts = rng.multinomial(len(patients), np.full(len(patients), 1 / len(patients)), size=B)
        weights[1:] = counts[:, codes]
    # A resample without one class has no AUROC; it is dropped (counted in the output).
    return weights


def slide_scores(records: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return records.groupby(keys + ["slide_id"]).probability.mean().unstack("slide_id")


def analyse_group(records: pd.DataFrame, contrasts: list[tuple[str, tuple, tuple]], rng) -> dict:
    """Per contrast name -> arrays (B+1) of AUROC and BAcc differences, plus per-seed deltas."""
    slides = records.drop_duplicates("slide_id").set_index("slide_id").sort_index()
    weights = bootstrap_weights(slides.reset_index(), rng)
    label = slides.label.values
    small = (label == 1) & slides.stage.str.lower().isin(["micro", "itc"]).values
    keys = ["variant", "control", "train_arm"]
    averaged = slide_scores(records, keys)[slides.index]
    per_seed = slide_scores(records, keys + ["seed"])[slides.index]
    valid = (weights[:, label == 1].sum(1) > 0) & (weights[:, label == 0].sum(1) > 0) & (weights[:, small].sum(1) > 0)
    out = {}
    for name, a, b in contrasts:
        sa, sb = averaged.loc[a].values, averaged.loc[b].values
        seeds = sorted(set(per_seed.loc[a].index) & set(per_seed.loc[b].index))
        out[name] = {
            "auroc": weighted_auroc(sa, label, weights) - weighted_auroc(sb, label, weights),
            "bacc": weighted_bacc(sa, label, weights) - weighted_bacc(sb, label, weights),
            "sens": weighted_sens(sa, label == 1, weights) - weighted_sens(sb, label == 1, weights),
            "small_sens": weighted_sens(sa, small, weights) - weighted_sens(sb, small, weights),
            "sens_a": weighted_sens(sa, label == 1, weights[:1])[0],
            "sens_b": weighted_sens(sb, label == 1, weights[:1])[0],
            "auroc_a": weighted_auroc(sa, label, weights[:1])[0],
            "auroc_b": weighted_auroc(sb, label, weights[:1])[0],
            "seed_auroc": np.array([
                weighted_auroc(per_seed.loc[a + (s,)].values, label, weights[:1])[0]
                - weighted_auroc(per_seed.loc[b + (s,)].values, label, weights[:1])[0] for s in seeds
            ]),
            "valid": valid,
        }
    return out


def ci(values: np.ndarray, valid: np.ndarray) -> dict:
    boot = values[1:][valid[1:]]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"estimate": float(values[0]), "ci_low": float(lo), "ci_high": float(hi), "n_boot": int(len(boot))}


def combine(per_group: dict[str, dict], name: str) -> dict:
    """C16: single group. C17: mean over centers (shared bootstrap index per center)."""
    groups = list(per_group.values())
    valid = np.all([g[name]["valid"] for g in groups], axis=0)
    result = {}
    for metric in ("auroc", "bacc", "sens", "small_sens"):
        result[metric] = ci(np.mean([g[name][metric] for g in groups], axis=0), valid)
    result["auroc_a"] = float(np.mean([g[name]["auroc_a"] for g in groups]))
    result["auroc_b"] = float(np.mean([g[name]["auroc_b"] for g in groups]))
    result["sens_a"] = float(np.mean([g[name]["sens_a"] for g in groups]))
    result["sens_b"] = float(np.mean([g[name]["sens_b"] for g in groups]))
    seed = np.mean([g[name]["seed_auroc"] for g in groups], axis=0)
    result["seed_auroc_mean"], result["seed_auroc_sd"] = float(seed.mean()), float(seed.std(ddof=1))
    result["seed_negative"] = f"{int((seed < 0).sum())}/{len(seed)}"
    if len(groups) > 1:
        centers = [g[name]["auroc"][0] for g in groups]
        result["center_auroc"] = [round(float(v), 2) for v in centers]
        result["center_negative"] = f"{sum(v < 0 for v in centers)}/{len(centers)}"
    return result


def stage_table(records: pd.DataFrame, variants: list[tuple[str, tuple]]) -> pd.DataFrame:
    """Lesion retention (annotated positives) and sensitivity at 0.5 (all positives) by stage."""
    first_seed = records[records.seed == records.seed.iloc[0]]
    rows = []
    for name, (variant, control, arm) in variants:
        part = first_seed[(first_seed.variant == variant) & (first_seed.control == control)
                          & (first_seed.train_arm == arm) & (first_seed.label == 1)]
        scored = records[(records.variant == variant) & (records.control == control)
                         & (records.train_arm == arm) & (records.label == 1)]
        prob = scored.groupby(["slide_id", "stage"]).probability.mean().reset_index()
        for stage, group in part.groupby("stage"):
            annotated = group[group.annotated & (group.reference_tumor_patches > 0)]
            rows.append({
                "condition": name, "stage": stage,
                "n_annotated": annotated.slide_id.nunique(),
                "lesion_retained": float((annotated.selected_tumor_patches > 0).mean()) if len(annotated) else np.nan,
                "tumor_patch_share": float((annotated.selected_tumor_patches / annotated.reference_tumor_patches).mean()) if len(annotated) else np.nan,
                "n_positive": int((prob.stage == stage).sum()),
                "sensitivity": float((prob[prob.stage == stage].probability >= 0.5).mean()),
                "kept_fraction_median": float((group.selected_count / group.reference_count).median()),
            })
    return pd.DataFrame(rows)


def run(mode: str, record_dir: Path, out_dir: Path) -> dict:
    rng = np.random.default_rng(3407)
    files = sorted(record_dir.glob("*.csv"))
    records = pd.concat([pd.read_csv(f, dtype={"slide_id": str, "patient": str}) for f in files])
    records["dataset"] = np.where(records.center >= 0, "CAMELYON17", "CAMELYON16")
    if mode == "p0":
        order = ["T75", "T90", "T100", "S8", "S32", "CLAM100", "K3", "K2", "K1"]
        variants = [v for v in order if v in set(records.variant)]
        contrasts = [(f"{v}-full", (v, False, "full"), ("full", False, "full")) for v in variants]
        contrasts += [(f"{v}-random", (v, False, "full"), (v, True, "full")) for v in variants]
        stage_conditions = [("full", ("full", False, "full"))]
        stage_conditions += [(f"{v}{'_random' if c else ''}", (v, c, "full")) for v in variants for c in (False, True)]
    else:
        contrasts = []
        for cap in ("cap512", "cap128"):
            n = cap[3:]
            contrasts += [
                (f"M1 train{n}: infer full - infer {n}", ("full", False, cap), (cap, False, cap)),
                (f"M2 train full: infer {n} - infer full", (cap, False, "full"), ("full", False, "full")),
                (f"M3 infer full: train {n} - train full", ("full", False, cap), ("full", False, "full")),
            ]
        stage_conditions = [(f"train {a} / infer {i}", (i, False, a))
                            for a in ("full", "cap512", "cap128") for i in ("full", "cap512", "cap128")]
    summary, tables = {}, []
    for dataset, part in records.groupby("dataset"):
        groups = {c: analyse_group(g, contrasts, rng) for c, g in part.groupby("center")}
        summary[dataset] = {name: combine(groups, name) for name, *_ in contrasts}
        table = stage_table(part, stage_conditions)
        table.insert(0, "dataset", dataset)
        tables.append(table)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    pd.concat(tables).to_csv(out_dir / "stage_retention_sensitivity.csv", index=False, float_format="%.4f")
    rows = []
    for dataset, items in summary.items():
        for name, r in items.items():
            rows.append({
                "dataset": dataset, "contrast": name,
                "auroc_a": round(r["auroc_a"], 2), "auroc_b": round(r["auroc_b"], 2),
                "d_auroc": round(r["auroc"]["estimate"], 2),
                "auroc_ci": f"[{r['auroc']['ci_low']:.2f}, {r['auroc']['ci_high']:.2f}]",
                "d_bacc": round(r["bacc"]["estimate"], 2),
                "d_sens": round(r["sens"]["estimate"], 2),
                "sens_ci": f"[{r['sens']['ci_low']:.2f}, {r['sens']['ci_high']:.2f}]",
                "d_small_sens": round(r["small_sens"]["estimate"], 2),
                "small_sens_ci": f"[{r['small_sens']['ci_low']:.2f}, {r['small_sens']['ci_high']:.2f}]",
                "bacc_ci": f"[{r['bacc']['ci_low']:.2f}, {r['bacc']['ci_high']:.2f}]",
                "seed_d_auroc": f"{r['seed_auroc_mean']:.2f}±{r['seed_auroc_sd']:.2f} ({r['seed_negative']} neg)",
                "centers": " ".join(map(str, r.get("center_auroc", []))),
            })
    pd.DataFrame(rows).to_csv(out_dir / "contrasts.csv", index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["p0", "p1"], required=True)
    parser.add_argument("--record-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    base = ROOT / "artifacts/results/frontend_shift_pilot"
    out = args.out_dir or base / {"p0": "p0_masks", "p1": "p1_bagcap"}[args.mode]
    run(args.mode, args.record_dir or base / f"{args.mode}_records", out)
    print(out / "contrasts.csv")


if __name__ == "__main__":
    main()
