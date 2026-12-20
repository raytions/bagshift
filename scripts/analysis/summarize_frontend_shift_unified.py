#!/usr/bin/env python3
"""Unified paired statistics for front-end selection shift (Plan C, P0-a).

Computes metrics per single (model seed, selector draw) evaluation cell first and
averages across draws and seeds—matching the BagShift selector protocol
(analyze_fraction.py / analyze_coverage_selectors.py). Also reports:
  - seed_ensemble: probability averaged across seeds per draw, metric per draw
  - draw_seed_ensemble: probability averaged across all seeds and draws (legacy 6488e29)

Because weighted AUROC, sensitivity, specificity, and balanced accuracy are linear
in the per-cell comparison matrix C_{pn} and hit vector h_i for fixed bootstrap
weights, averaging C_{pn} and h_i across (seed, draw) cells yields the exact mean
of per-cell metrics for every bootstrap replicate b = 0..B.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bagshift.policies import stable_seed

ROOT = Path(__file__).resolve().parents[2]
B = 10_000


def cohort_rng(dataset: str, center: int, base_seed: int = 3407) -> np.random.Generator:
    """Deterministic per-(dataset, center) RNG independent of execution order."""
    ds_norm = "CAMELYON17" if int(center) >= 0 or "17" in dataset else "CAMELYON16"
    return np.random.default_rng(stable_seed(base_seed, int(center), ds_norm, "paired_bootstrap"))


def bootstrap_weights(slides: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Row 0 = identity (point estimate); rows 1..B = paired resamples."""
    n = len(slides)
    weights = np.zeros((B + 1, n))
    weights[0] = 1.0
    if slides.patient.nunique() == n:  # CAMELYON16: stratify by label
        for label in (0, 1):
            idx = np.flatnonzero(slides.label.values == label)
            weights[1:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), size=B)
    else:  # CAMELYON17 center: resample patients
        codes, patients = pd.factorize(slides.patient)
        counts = rng.multinomial(len(patients), np.full(len(patients), 1.0 / len(patients)), size=B)
        weights[1:] = counts[:, codes]
    return weights


def _cell_matrices(scores_2d: np.ndarray, label: np.ndarray, threshold: float = 0.5):
    """Given scores of shape [K, N] (K cells, N slides), return averaged compare & hit."""
    pos = scores_2d[:, label == 1]  # [K, P]
    neg = scores_2d[:, label == 0]  # [K, Q]
    # Mean over K of pairwise comparison matrix [P, Q]
    comp = ((pos[:, :, None] > neg[:, None, :]) + 0.5 * (pos[:, :, None] == neg[:, None, :])).mean(axis=0)
    hit_pos = (scores_2d >= threshold).astype(float).mean(axis=0)  # [N], prob of calling positive
    return comp, hit_pos


def eval_metrics_from_avg(comp: np.ndarray, hit_pos: np.ndarray, label: np.ndarray,
                          small: np.ndarray, weights: np.ndarray) -> dict[str, np.ndarray]:
    pos_mask = label == 1
    neg_mask = label == 0
    wp = weights[:, pos_mask]
    wn = weights[:, neg_mask]
    ws = weights[:, small]

    sum_wp = wp.sum(1)
    sum_wn = wn.sum(1)
    sum_ws = ws.sum(1)

    with np.errstate(divide="ignore", invalid="ignore"):
        auroc = 100.0 * np.einsum("bp,pq,bq->b", wp, comp, wn) / (sum_wp * sum_wn)
        sens = 100.0 * (wp * hit_pos[pos_mask]).sum(1) / sum_wp
        spec = 100.0 * (wn * (1.0 - hit_pos[neg_mask])).sum(1) / sum_wn
        bacc = 0.5 * (sens + spec)
        small_sens = 100.0 * (ws * hit_pos[small]).sum(1) / sum_ws

    return {
        "auroc": auroc,
        "bacc": bacc,
        "sens": sens,
        "spec": spec,
        "small_sens": small_sens,
        "valid_auroc": (sum_wp > 0) & (sum_wn > 0),
        "valid_bacc": (sum_wp > 0) & (sum_wn > 0),
        "valid_sens": sum_wp > 0,
        "valid_spec": sum_wn > 0,
        "valid_small_sens": sum_ws > 0,
    }


def extract_scores(records: pd.DataFrame, slide_index: pd.Index, key: tuple[str, bool, str],
                   mode: str) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Return [K, N] score matrix for the chosen aggregation mode, plus per-seed [D, N]."""
    variant, control, arm = key
    sub = records[(records.variant == variant) & (records.control == control) & (records.train_arm == arm)]
    if sub.empty:
        raise KeyError(f"No records for {key}")
    piv = sub.pivot(index=["seed", "draw"], columns="slide_id", values="probability")[slide_index]
    seeds = sorted(piv.index.get_level_values("seed").unique())
    per_seed = {s: piv.loc[s].values for s in seeds}
    if mode == "single_draw":
        return piv.values, per_seed
    if mode == "seed_ensemble":
        by_draw = piv.groupby(level="draw").mean()
        return by_draw.values, per_seed
    if mode == "draw_ensemble":
        by_seed = piv.groupby(level="seed").mean()
        return by_seed.values, per_seed
    if mode == "draw_seed_ensemble":
        return piv.mean(axis=0).values[None, :], per_seed
    raise ValueError(f"Unknown mode: {mode}")


def analyse_group(records: pd.DataFrame, contrasts: list[tuple[str, tuple, tuple]],
                  rng: np.random.Generator, mode: str) -> dict:
    slides = records.drop_duplicates("slide_id").set_index("slide_id").sort_index()
    weights = bootstrap_weights(slides.reset_index(), rng)
    label = slides.label.values
    small = (label == 1) & slides.stage.str.lower().isin(["micro", "itc"]).values
    cache: dict[tuple, tuple[dict[str, np.ndarray], dict[int, np.ndarray]]] = {}

    def get_cond(k: tuple):
        if k not in cache:
            scores, per_seed = extract_scores(records, slides.index, k, mode)
            comp, hit_pos = _cell_matrices(scores, label)
            m = eval_metrics_from_avg(comp, hit_pos, label, small, weights)
            cache[k] = (m, per_seed)
        return cache[k]

    out = {}
    for name, ka, kb in contrasts:
        ma, psa = get_cond(ka)
        mb, psb = get_cond(kb)
        seeds = sorted(set(psa) & set(psb))
        seed_auroc = []
        seed_bacc = []
        for s in seeds:
            ca, ha = _cell_matrices(psa[s], label)
            cb, hb = _cell_matrices(psb[s], label)
            sa = eval_metrics_from_avg(ca, ha, label, small, weights[:1])
            sb = eval_metrics_from_avg(cb, hb, label, small, weights[:1])
            seed_auroc.append(float(sa["auroc"][0] - sb["auroc"][0]))
            seed_bacc.append(float(sa["bacc"][0] - sb["bacc"][0]))
        entry = {
            "seed_auroc": np.asarray(seed_auroc),
            "seed_bacc": np.asarray(seed_bacc),
        }
        for metric in ("auroc", "bacc", "sens", "spec", "small_sens"):
            entry[metric] = ma[metric] - mb[metric]
            entry[f"{metric}_a"] = float(ma[metric][0])
            entry[f"{metric}_b"] = float(mb[metric][0])
            entry[f"valid_{metric}"] = ma[f"valid_{metric}"] & mb[f"valid_{metric}"]
        out[name] = entry
    return out


def ci(values: np.ndarray, valid: np.ndarray) -> dict:
    boot = values[1:][valid[1:]]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "estimate": float(values[0]),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_boot": int(len(boot)),
    }


def combine(per_group: dict[str, dict], name: str) -> dict:
    groups = list(per_group.values())
    result = {}
    for metric in ("auroc", "bacc", "sens", "spec", "small_sens"):
        valid = np.all([g[name][f"valid_{metric}"] for g in groups], axis=0)
        vals = np.mean([g[name][metric] for g in groups], axis=0)
        result[metric] = ci(vals, valid)
        result[f"{metric}_a"] = float(np.mean([g[name][f"{metric}_a"] for g in groups]))
        result[f"{metric}_b"] = float(np.mean([g[name][f"{metric}_b"] for g in groups]))
    seed_a = np.mean([g[name]["seed_auroc"] for g in groups], axis=0)
    seed_b = np.mean([g[name]["seed_bacc"] for g in groups], axis=0)
    result["seed_auroc_mean"], result["seed_auroc_sd"] = float(seed_a.mean()), float(seed_a.std(ddof=1))
    result["seed_bacc_mean"], result["seed_bacc_sd"] = float(seed_b.mean()), float(seed_b.std(ddof=1))
    result["seed_negative"] = f"{int((seed_a < 0).sum())}/{len(seed_a)}"
    if len(groups) > 1:
        centers = [g[name]["auroc"][0] for g in groups]
        centers_bacc = [g[name]["bacc"][0] for g in groups]
        result["center_auroc"] = [round(float(v), 2) for v in centers]
        result["center_bacc"] = [round(float(v), 2) for v in centers_bacc]
        result["center_negative"] = f"{sum(v < 0 for v in centers)}/{len(centers)}"
    return result


def stage_table_single_draw(records: pd.DataFrame, variants: list[tuple[str, tuple]]) -> pd.DataFrame:
    """Single-draw per-seed lesion retention and sensitivity at 0.5 by stage."""
    first_seed = records[records.seed == records.seed.iloc[0]]
    rows = []
    for name, (variant, control, arm) in variants:
        part = first_seed[(first_seed.variant == variant) & (first_seed.control == control)
                          & (first_seed.train_arm == arm) & (first_seed.label == 1)]
        scored = records[(records.variant == variant) & (records.control == control)
                         & (records.train_arm == arm) & (records.label == 1)]
        # Per-cell sensitivity, averaged across (seed, draw)
        scored = scored.assign(hit=(scored.probability >= 0.5).astype(float))
        for stage, group in part.groupby("stage"):
            annotated = group[group.annotated & (group.reference_tumor_patches > 0)]
            st_scored = scored[scored.stage == stage]
            cell_sens = st_scored.groupby(["seed", "draw"]).hit.mean()
            ens_prob = st_scored.groupby("slide_id").probability.mean()
            rows.append({
                "condition": name, "stage": stage,
                "n_annotated": int(annotated.slide_id.nunique()),
                "lesion_retained": float((annotated.selected_tumor_patches > 0).mean()) if len(annotated) else np.nan,
                "tumor_patch_share": float((annotated.selected_tumor_patches / annotated.reference_tumor_patches).mean()) if len(annotated) else np.nan,
                "n_positive": int(st_scored.slide_id.nunique()),
                "sens_single_draw": float(cell_sens.mean()),
                "sens_single_draw_sd": float(cell_sens.std(ddof=1)) if len(cell_sens) > 1 else 0.0,
                "sens_ensemble": float((ens_prob >= 0.5).mean()),
                "kept_fraction_median": float((group.selected_count / group.reference_count).median()),
            })
    return pd.DataFrame(rows)


def run_suite(mode: str, record_dirs: list[Path], out_dir: Path, agg_mode: str) -> dict:
    np.random.default_rng(3407)
    dfs = []
    for d in record_dirs:
        files = [d] if d.is_file() else sorted(d.glob("*.csv"))
        for f in files:
            dfs.append(pd.read_csv(f, dtype={"slide_id": str, "patient": str}))
    records = pd.concat(dfs, ignore_index=True)
    # Drop duplicate full rows if combining override files with base record dirs
    records = records.drop_duplicates(subset=["slide_id", "train_arm", "variant", "control", "draw", "seed"], keep="first")
    records["dataset"] = np.where(records.center >= 0, "CAMELYON17", "CAMELYON16")

    if mode == "p0":
        order = ["T75", "T90", "T100", "S8", "S32", "CLAM100", "K3", "K2", "K1"]
        variants = [v for v in order if v in set(records.variant)]
        contrasts = [(f"{v}-full", (v, False, "full"), ("full", False, "full")) for v in variants]
        contrasts += [(f"{v}-random", (v, False, "full"), (v, True, "full")) for v in variants]
        stage_conditions = [("full", ("full", False, "full"))]
        stage_conditions += [(f"{v}{'_random' if c else ''}", (v, c, "full")) for v in variants for c in (False, True)]
    else:
        arms = sorted(records.train_arm.unique())
        contrasts = []
        for cap in ("cap512", "cap128", "cap512_dyn", "cap128_dyn"):
            if cap not in arms:
                continue
            infer_cap = "cap512" if "512" in cap else "cap128"
            tag = cap.replace("cap", "")
            contrasts += [
                (f"M1 train{tag}: infer full - infer {infer_cap[3:]}", ("full", False, cap), (infer_cap, False, cap)),
                (f"M3 infer full: train {tag} - train full", ("full", False, cap), ("full", False, "full")),
            ]
        for cap in ("cap512", "cap128"):
            n = cap[3:]
            contrasts.append((f"M2 train full: infer {n} - infer full", (cap, False, "full"), ("full", False, "full")))
        stage_conditions = [(f"train {a} / infer {i}", (i, False, a))
                            for a in arms for i in ("full", "cap512", "cap128")
                            if not records[(records.train_arm == a) & (records.variant == i) & (~records.control)].empty]

    summary, tables = {}, []
    for dataset, part in records.groupby("dataset"):
        groups = {
            c: analyse_group(g, contrasts, cohort_rng(dataset, int(c)), agg_mode)
            for c, g in part.groupby("center")
        }
        summary[dataset] = {name: combine(groups, name) for name, *_ in contrasts}
        table = stage_table_single_draw(part, stage_conditions)
        table.insert(0, "dataset", dataset)
        tables.append(table)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    pd.concat(tables, ignore_index=True).to_csv(out_dir / "stage_retention_sensitivity.csv", index=False, float_format="%.4f")

    rows = []
    for dataset, items in summary.items():
        for name, r in items.items():
            rows.append({
                "dataset": dataset, "contrast": name,
                "auroc_a": round(r["auroc_a"], 2), "auroc_b": round(r["auroc_b"], 2),
                "d_auroc": round(r["auroc"]["estimate"], 2),
                "auroc_ci": f"[{r['auroc']['ci_low']:.2f}, {r['auroc']['ci_high']:.2f}]",
                "d_bacc": round(r["bacc"]["estimate"], 2),
                "bacc_ci": f"[{r['bacc']['ci_low']:.2f}, {r['bacc']['ci_high']:.2f}]",
                "sens_a": round(r["sens_a"], 2), "sens_b": round(r["sens_b"], 2),
                "d_sens": round(r["sens"]["estimate"], 2),
                "sens_ci": f"[{r['sens']['ci_low']:.2f}, {r['sens']['ci_high']:.2f}]",
                "spec_a": round(r["spec_a"], 2), "spec_b": round(r["spec_b"], 2),
                "d_spec": round(r["spec"]["estimate"], 2),
                "spec_ci": f"[{r['spec']['ci_low']:.2f}, {r['spec']['ci_high']:.2f}]",
                "d_small_sens": round(r["small_sens"]["estimate"], 2),
                "small_sens_ci": f"[{r['small_sens']['ci_low']:.2f}, {r['small_sens']['ci_high']:.2f}]",
                "n_boot_auroc": r["auroc"]["n_boot"],
                "n_boot_small": r["small_sens"]["n_boot"],
                "seed_d_auroc": f"{r['seed_auroc_mean']:.2f}±{r['seed_auroc_sd']:.2f} ({r['seed_negative']} neg)",
                "centers": " ".join(map(str, r.get("center_auroc", []))),
            })
    pd.DataFrame(rows).to_csv(out_dir / "contrasts.csv", index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["p0", "p1"], required=True)
    parser.add_argument("--record-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--agg", choices=["single_draw", "seed_ensemble", "draw_ensemble", "draw_seed_ensemble"], default="single_draw")
    args = parser.parse_args()
    run_suite(args.mode, args.record_dirs, args.out_dir, args.agg)
    print(args.out_dir / "contrasts.csv")


if __name__ == "__main__":
    main()
