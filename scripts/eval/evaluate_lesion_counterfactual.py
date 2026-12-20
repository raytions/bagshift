#!/usr/bin/env python3
"""Lesion-controlled counterfactual experiment on CAMELYON16 (48 annotated positives + 80 negatives)
and CAMELYON17 LOCO (50 annotated positives + 318 negatives across 5 held-out centers).

Design (exact-cardinality, background-controlled):
  For each XML-annotated positive slide with lesion patches L = {j : tumor_fraction_j > 0}
  and non-lesion patches B = {j : tumor_fraction_j == 0}:
    1. For every lesion patch j in L, find its nearest same-slide non-lesion patch b*(j) in B
       by cosine similarity in frozen UNI2-h feature space.
    2. At lesion retention fraction r in {0.0, 0.10, 0.25, 0.50, 0.75, 1.00}:
       keep k = round(r * |L|) lesion patches uniformly without replacement (10 draws for
       intermediate fractions; deterministic for r in {0, 1}), and replace each omitted
       lesion patch j with its nearest same-slide non-lesion substitute b*(j).
       Total bag cardinality n_i and background tissue composition remain fixed.
    3. Score with the 5 frozen reference ABMIL checkpoints (per LOCO fold on C17).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/eval"))
sys.path.insert(0, str(ROOT / "scripts/analysis"))

from bagshift.policies import stable_seed  # noqa: E402
from evaluate_camelyon_components import load_models, predict  # noqa: E402
from summarize_frontend_shift_unified import B, bootstrap_weights, ci, _cell_matrices, eval_metrics_from_avg  # noqa: E402

RETENTION_LEVELS = (0.0, 0.10, 0.25, 0.50, 0.75, 1.0)


@torch.no_grad()
def nearest_benign_indices(features: torch.Tensor, lesion_idx: torch.Tensor, benign_idx: torch.Tensor,
                           device: torch.device) -> tuple[torch.Tensor, float]:
    """For each lesion patch, return index (into original slide) of nearest same-slide benign patch (cosine)."""
    unit = F.normalize(features.to(device).float(), dim=1)
    l_feat = unit[lesion_idx.to(device)]
    b_feat = unit[benign_idx.to(device)]
    best_b = []
    best_sims = []
    # Chunk to bound peak GPU memory on huge macrometastatic slides
    chunk = 1024
    for start in range(0, len(lesion_idx), chunk):
        sims = l_feat[start:start + chunk] @ b_feat.T
        max_sim, argmax = sims.max(dim=1)
        best_b.append(benign_idx[argmax.cpu()])
        best_sims.append(max_sim.cpu())
    return torch.cat(best_b, dim=0), float(torch.cat(best_sims, dim=0).mean())


def evaluate_cohort(
    frame: pd.DataFrame,
    feature_dir: Path,
    models_by_center: dict[int, dict],
    draws: int,
    selector_seed: int,
    device: torch.device,
) -> tuple[pd.DataFrame, list[dict]]:
    rows = []
    slide_meta = []
    for pos, row in frame.iterrows():
        sid = str(row.slide_id)
        center = int(row.get("center", -1))
        label = int(row.label)
        stage = str(row.get("stage", "unknown")).lower()
        models = models_by_center[center]

        with h5py.File(io.BytesIO((feature_dir / f"{sid}.h5").read_bytes()), "r") as handle:
            features = torch.from_numpy(handle["features"][:]).float()
            tumor = torch.from_numpy(handle["tumor_fraction"][:]).float()
            annotated = bool(handle.attrs["annotation_available"])

        n = len(features)
        lesion_idx = torch.nonzero(tumor > 0).flatten()
        benign_idx = torch.nonzero(tumor <= 0).flatten()

        # Skip unannotated positive slides (keep all negative slides + XML-annotated positive slides)
        if label == 1 and (not annotated or len(lesion_idx) == 0):
            continue
        if label == 1 and len(benign_idx) == 0:
            raise RuntimeError(f"{sid}: positive slide has zero benign patches")

        base = {
            "slide_id": sid, "label": label, "stage": stage, "center": center,
            "patient": str(row.get("patient", sid)), "n_patches": n,
            "n_lesion": int(len(lesion_idx)),
        }

        if label == 0:
            # Evaluate negative slides once on their unchanged full bag, tile across retention levels
            probs = {seed: predict(model, features, device) for seed, model in models.items()}
            for r in RETENTION_LEVELS:
                n_draws = 1 if r in (0.0, 1.0) else draws
                for d in range(n_draws):
                    for seed, prob in probs.items():
                        rows.append({
                            **base, "retention": r, "draw": d, "kept_lesion": 0,
                            "actual_retention": 0.0, "seed": seed, "probability": prob,
                        })
            continue

        # Positive annotated slide: precompute nearest same-slide benign substitutes
        sub_idx, mean_cos = nearest_benign_indices(features, lesion_idx, benign_idx, device)
        slide_meta.append({
            "slide_id": sid, "center": center, "stage": stage,
            "n_patches": n, "n_lesion": int(len(lesion_idx)),
            "lesion_share": float(len(lesion_idx) / n),
            "mean_substitute_cosine": mean_cos,
        })
        n_l = len(lesion_idx)
        base_idx = torch.arange(n, dtype=torch.long)

        for r in RETENTION_LEVELS:
            k = int(round(r * n_l))
            if r == 0.0:
                k = 0
            elif r == 1.0:
                k = n_l
            n_draws = 1 if r in (0.0, 1.0) else draws
            for d in range(n_draws):
                bag_idx = base_idx.clone()
                if k == 0:
                    bag_idx[lesion_idx] = sub_idx
                elif k < n_l:
                    rng = random.Random(stable_seed(selector_seed, d, sid, f"cf_r{int(round(r * 100))}"))
                    keep_pos = set(rng.sample(range(n_l), k))
                    drop_mask = torch.tensor([i not in keep_pos for i in range(n_l)], dtype=torch.bool)
                    bag_idx[lesion_idx[drop_mask]] = sub_idx[drop_mask]
                selected = features[bag_idx]
                for seed, model in models.items():
                    rows.append({
                        **base, "retention": r, "draw": d, "kept_lesion": k,
                        "actual_retention": float(k / n_l),
                        "seed": seed, "probability": predict(model, selected, device),
                    })

        if (pos + 1) % 25 == 0 or pos + 1 == len(frame):
            print(f"counterfactual progress: {pos + 1}/{len(frame)}", flush=True)

    return pd.DataFrame(rows), slide_meta


def summarize_dataset(df: pd.DataFrame, meta: list[dict], by_center: bool) -> dict:
    """Compute dose-recovery summary with paired bootstrap CIs (cluster by patient on C17)."""
    rng = np.random.default_rng(3407)
    levels_out = {}

    if not by_center:
        slides = df.drop_duplicates("slide_id").set_index("slide_id").sort_index()
        weights = bootstrap_weights(slides.reset_index(), rng)
        label = slides.label.values
        small = (label == 1) & slides.stage.isin(["micro", "itc"]).values
        pos_mask = label == 1
        macro_mask = (label == 1) & (slides.stage == "macro").values
        micro_mask = (label == 1) & (slides.stage == "micro").values

        full_sub = df[df.retention == 1.0].pivot(index=["seed", "draw"], columns="slide_id", values="probability")[slides.index].values
        comp_full, hit_full = _cell_matrices(full_sub, label)
        m_full = eval_metrics_from_avg(comp_full, hit_full, label, small, weights)

        for r in RETENTION_LEVELS:
            sub = df[df.retention == r]
            piv = sub.pivot(index=["seed", "draw"], columns="slide_id", values="probability")[slides.index].values
            comp, hit = _cell_matrices(piv, label)
            m = eval_metrics_from_avg(comp, hit, label, small, weights)
            mean_p_slide = piv.mean(axis=0)
            entry = {
                "auroc": ci(m["auroc"], m["valid_auroc"]),
                "d_auroc_vs_full": ci(m["auroc"] - m_full["auroc"], m["valid_auroc"] & m_full["valid_auroc"]),
                "bacc": ci(m["bacc"], m["valid_bacc"]),
                "sens": ci(m["sens"], m["valid_sens"]),
                "d_sens_vs_full": ci(m["sens"] - m_full["sens"], m["valid_sens"] & m_full["valid_sens"]),
                "spec": ci(m["spec"], m["valid_spec"]),
                "small_sens": ci(m["small_sens"], m["valid_small_sens"]),
                "d_small_vs_full": ci(m["small_sens"] - m_full["small_sens"], m["valid_small_sens"] & m_full["valid_small_sens"]),
                "mean_prob_pos": float(mean_p_slide[pos_mask].mean()),
                "mean_prob_neg": float(mean_p_slide[~pos_mask].mean()),
                "mean_prob_macro": float(mean_p_slide[macro_mask].mean()),
                "mean_prob_micro": float(mean_p_slide[micro_mask].mean()),
                "mean_actual_retention": float(sub[sub.label == 1].actual_retention.mean()),
                "frac_ge1_lesion": float((sub[sub.label == 1].kept_lesion > 0).mean()),
            }
            levels_out[f"{int(round(r * 100))}%"] = entry
    else:
        # Pooled over all 368 C17 slides with patient-group cluster bootstrap stratified by center
        slides = df.drop_duplicates("slide_id").set_index("slide_id").sort_index()
        # Resample 20 patient groups within each of the 5 centers independently (exact LOCO cluster structure)
        weights = np.zeros((B + 1, len(slides)))
        weights[0] = 1.0
        for c in sorted(slides.center.unique()):
            c_idx = np.flatnonzero(slides.center.values == c)
            codes, pats = pd.factorize(slides.patient.values[c_idx])
            counts = rng.multinomial(len(pats), np.full(len(pats), 1.0 / len(pats)), size=B)
            weights[1:, c_idx] = counts[:, codes]

        label = slides.label.values
        small = (label == 1) & slides.stage.isin(["micro", "itc"]).values
        pos_mask = label == 1
        macro_mask = (label == 1) & (slides.stage == "macro").values
        micro_mask = (label == 1) & (slides.stage == "micro").values
        itc_mask = (label == 1) & (slides.stage == "itc").values

        full_sub = df[df.retention == 1.0].pivot(index=["seed", "draw"], columns="slide_id", values="probability")[slides.index].values
        comp_full, hit_full = _cell_matrices(full_sub, label)
        m_full = eval_metrics_from_avg(comp_full, hit_full, label, small, weights)

        for r in RETENTION_LEVELS:
            sub = df[df.retention == r]
            piv = sub.pivot(index=["seed", "draw"], columns="slide_id", values="probability")[slides.index].values
            comp, hit = _cell_matrices(piv, label)
            m = eval_metrics_from_avg(comp, hit, label, small, weights)
            mean_p_slide = piv.mean(axis=0)
            entry = {
                "auroc": ci(m["auroc"], m["valid_auroc"]),
                "d_auroc_vs_full": ci(m["auroc"] - m_full["auroc"], m["valid_auroc"] & m_full["valid_auroc"]),
                "bacc": ci(m["bacc"], m["valid_bacc"]),
                "sens": ci(m["sens"], m["valid_sens"]),
                "d_sens_vs_full": ci(m["sens"] - m_full["sens"], m["valid_sens"] & m_full["valid_sens"]),
                "spec": ci(m["spec"], m["valid_spec"]),
                "small_sens": ci(m["small_sens"], m["valid_small_sens"]),
                "d_small_vs_full": ci(m["small_sens"] - m_full["small_sens"], m["valid_small_sens"] & m_full["valid_small_sens"]),
                "micro_sens": float(100.0 * hit[micro_mask].mean()),
                "itc_sens": float(100.0 * hit[itc_mask].mean()),
                "macro_sens": float(100.0 * hit[macro_mask].mean()),
                "mean_prob_pos": float(mean_p_slide[pos_mask].mean()),
                "mean_prob_neg": float(mean_p_slide[~pos_mask].mean()),
                "mean_prob_macro": float(mean_p_slide[macro_mask].mean()),
                "mean_prob_micro": float(mean_p_slide[micro_mask].mean()),
                "mean_prob_itc": float(mean_p_slide[itc_mask].mean()),
                "mean_actual_retention": float(sub[sub.label == 1].actual_retention.mean()),
                "frac_ge1_lesion": float((sub[sub.label == 1].kept_lesion > 0).mean()),
            }
            levels_out[f"{int(round(r * 100))}%"] = entry

    meta_df = pd.DataFrame(meta)
    return {
        "n_slides": int(df.slide_id.nunique()),
        "n_annotated_pos": int(len(meta_df)),
        "n_neg": int(df[df.label == 0].slide_id.nunique()),
        "stage_counts": meta_df.stage.value_counts().to_dict(),
        "mean_substitute_cosine": float(meta_df.mean_substitute_cosine.mean()),
        "median_lesion_share": float(meta_df.lesion_share.median()),
        "levels": levels_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[3407, 2027, 17, 101, 911])
    parser.add_argument("--draws", type=int, default=10)
    parser.add_argument("--selector-seed", type=int, default=2718)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "artifacts/results/frontend_shift_c/lesion_counterfactual",
    )
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. CAMELYON16
    c16_csv = ROOT.parents[1] / "datasets/CAMELYON/CAMELYON16_features_bagshift/splits/test.csv"
    c16_dir = ROOT.parents[1] / "datasets/CAMELYON/CAMELYON16_features_bagshift/features"
    c16_models, _ = load_models("artifacts/checkpoints/camelyon16_reference_s{seed}/best.pt", tuple(args.seeds), device)
    c16_frame = pd.read_csv(c16_csv, dtype={"slide_id": str})
    c16_df, c16_meta = evaluate_cohort(c16_frame, c16_dir, {-1: c16_models}, args.draws, args.selector_seed, device)
    c16_df.to_csv(args.out_dir / "c16_records.csv", index=False)
    c16_sum = summarize_dataset(c16_df, c16_meta, by_center=False)

    # 2. CAMELYON17 LOCO
    c17_csv = Path(os.environ.get("BAGSHIFT_DATA_ROOT", "./data")) / "CAMELYON17/features_bagshift/splits/all.csv"
    c17_dir = Path(os.environ.get("BAGSHIFT_DATA_ROOT", "./data")) / "CAMELYON17/features_bagshift/features"
    c17_models = {}
    for c in range(5):
        c17_models[c], _ = load_models(
            f"artifacts/checkpoints/camelyon17_loco{c}_reference_s{{seed}}/best.pt", tuple(args.seeds), device
        )
    c17_frame = pd.read_csv(c17_csv, dtype={"slide_id": str, "patient": str})
    c17_df, c17_meta = evaluate_cohort(c17_frame, c17_dir, c17_models, args.draws, args.selector_seed, device)
    c17_df.to_csv(args.out_dir / "c17_records.csv", index=False)
    c17_sum = summarize_dataset(c17_df, c17_meta, by_center=True)

    payload = {"CAMELYON16": c16_sum, "CAMELYON17": c17_sum}
    (args.out_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")

    lines = ["# Lesion-Controlled Counterfactual Dose-Recovery Results (Equal Bag Size, Same-Slide Nearest Benign Substitution)", ""]
    for ds_name, ds in payload.items():
        lines.append(
            f"## {ds_name} ({ds['n_annotated_pos']} annotated positives + {ds['n_neg']} negatives; "
            f"stages: {ds['stage_counts']}; mean nearest-benign cosine = {ds['mean_substitute_cosine']:.3f})"
        )
        lines.append("| Lesion retained | Mean P(pos) | Mean P(small) | AUROC [95% CI] | Sens (%) | Small Sens (%) | ΔAUROC vs 100% |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for lvl, r in ds["levels"].items():
            p_small = r["mean_prob_micro"] if ds_name == "CAMELYON16" else 0.5 * (r["mean_prob_micro"] + r["mean_prob_itc"])
            lines.append(
                f"| {lvl} | {r['mean_prob_pos']:.3f} | {p_small:.3f} | "
                f"{r['auroc']['estimate']:.2f} [{r['auroc']['ci_low']:.2f}, {r['auroc']['ci_high']:.2f}] | "
                f"{r['sens']['estimate']:.2f} | {r['small_sens']['estimate']:.2f} | "
                f"{r['d_auroc_vs_full']['estimate']:+.2f} |"
            )
        lines.append("")
    (args.out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
