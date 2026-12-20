#!/usr/bin/env python3
"""Without-replacement and zero-duplication controls for the lesion-controlled counterfactual
experiment on CAMELYON16 (48 annotated positives + 80 negatives) and CAMELYON17 LOCO
(50 annotated positives + 318 negatives across 5 held-out centers).

Addresses potential ABMIL softmax duplication bias from many-to-one with-replacement nearest-benign
substitution, and additionally computes the 5-center LOCO mean AUROC on CAMELYON17 alongside the
5-fold pooled AUROC on the 50-positive XML-annotated subset.

Modes evaluated on identical frozen reference ABMIL checkpoints (zero MIL retraining):
  1. without_replacement: exact-cardinality substitution via greedy maximum-cosine matching
     without reusing any benign patch until all |B| same-slide benign patches are exhausted
     (100% unique substitutes on 46/48 C16 and 49/50 C17 slides where |L| <= |B|; balanced
     round-robin on the 2 C16 and 1 C17 giant macrometastasis slides where |L| > |B|).
  2. deletion: pure lesion removal (omitted lesion patches are dropped with zero substitution
     and zero duplicate instances anywhere in the bag; bag size shrinks from |B|+|L| to |B|+k).
  3. Diagnostics for original with_replacement matching (unique substitute ratio & max multiplicity).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys
import time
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
from evaluate_lesion_counterfactual import RETENTION_LEVELS, nearest_benign_indices  # noqa: E402
from summarize_frontend_shift_unified import B, bootstrap_weights, ci, _cell_matrices, eval_metrics_from_avg  # noqa: E402


@torch.no_grad()
def nearest_benign_without_replacement(
    features: torch.Tensor,
    lesion_idx: torch.Tensor,
    benign_idx: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, float, float, int]:
    """Greedy maximum-cosine matching of lesion patches to same-slide benign patches without replacement.

    When |L| <= |B|, every lesion patch receives a distinct benign patch (multiplicity == 1).
    When |L| > |B| (giant macrometastasis slides), all |B| benign patches are exhausted evenly
    before any benign patch is reused in a subsequent round, capping max multiplicity at ceil(|L|/|B|).
    """
    unit = F.normalize(features.to(device).float(), dim=1)
    l_feat = unit[lesion_idx.to(device)]
    b_feat = unit[benign_idx.to(device)]
    n_l, n_b = len(lesion_idx), len(benign_idx)

    sims = l_feat @ b_feat.T  # [|L|, |B|]
    order = sims.max(dim=1).values.argsort(descending=True).tolist()

    assigned_b = torch.empty(n_l, dtype=torch.long, device=device)
    assigned_sim = torch.empty(n_l, dtype=torch.float32, device=device)
    avail = torch.ones(n_b, dtype=torch.bool, device=device)
    n_avail = n_b

    for idx_i in order:
        if n_avail == 0:
            avail.fill_(True)
            n_avail = n_b
        row = sims[idx_i].masked_fill(~avail, -1e9)
        best_sim, best_j = row.max(dim=0)
        assigned_b[idx_i] = best_j
        assigned_sim[idx_i] = best_sim
        avail[best_j] = False
        n_avail -= 1

    sub_idx = benign_idx[assigned_b.cpu()]
    counts = torch.bincount(assigned_b.cpu(), minlength=n_b)
    uniq_ratio = float((counts > 0).sum().item() / n_l)
    max_mult = int(counts.max().item())
    return sub_idx, float(assigned_sim.mean().item()), uniq_ratio, max_mult


def evaluate_cohort_controls(
    frame: pd.DataFrame,
    feature_dir: Path,
    models_by_center: dict[int, dict],
    draws: int,
    selector_seed: int,
    device: torch.device,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict]]:
    rows_wr = []
    rows_wor = []
    rows_del = []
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
            probs = {seed: predict(model, features, device) for seed, model in models.items()}
            for r in RETENTION_LEVELS:
                n_draws = 1 if r in (0.0, 1.0) else draws
                for d in range(n_draws):
                    for seed, prob in probs.items():
                        rec = {
                            **base, "retention": r, "draw": d, "kept_lesion": 0,
                            "actual_retention": 0.0, "seed": seed, "probability": prob,
                        }
                        rows_wr.append(rec)
                        rows_wor.append(rec)
                        rows_del.append(rec)
            continue

        # Compute with-replacement diagnostics + without-replacement substitutes
        wr_sub, wr_cos = nearest_benign_indices(features, lesion_idx, benign_idx, device)
        _, wr_counts = torch.unique(wr_sub, return_counts=True)
        wr_uniq_ratio = float(len(wr_counts) / len(lesion_idx))
        wr_max_mult = int(wr_counts.max().item())

        wor_sub, wor_cos, wor_uniq_ratio, wor_max_mult = nearest_benign_without_replacement(
            features, lesion_idx, benign_idx, device
        )

        slide_meta.append({
            "slide_id": sid, "center": center, "stage": stage,
            "n_patches": n, "n_lesion": int(len(lesion_idx)), "n_benign": int(len(benign_idx)),
            "lesion_gt_benign": bool(len(lesion_idx) > len(benign_idx)),
            "lesion_share": float(len(lesion_idx) / n),
            "wr_mean_cosine": wr_cos, "wr_unique_ratio": wr_uniq_ratio, "wr_max_mult": wr_max_mult,
            "wor_mean_cosine": wor_cos, "wor_unique_ratio": wor_uniq_ratio, "wor_max_mult": wor_max_mult,
        })

        features = features.to(device)
        n_l = len(lesion_idx)
        base_idx = torch.arange(n, dtype=torch.long)

        for r in RETENTION_LEVELS:
            k = 0 if r == 0.0 else (n_l if r == 1.0 else int(round(r * n_l)))
            n_draws = 1 if r in (0.0, 1.0) else draws
            for d in range(n_draws):
                bag_idx_wr = base_idx.clone()
                bag_idx_wor = base_idx.clone()
                if k == 0:
                    bag_idx_wr[lesion_idx] = wr_sub
                    bag_idx_wor[lesion_idx] = wor_sub
                    bag_idx_del = benign_idx
                elif k < n_l:
                    rng = random.Random(stable_seed(selector_seed, d, sid, f"cf_r{int(round(r * 100))}"))
                    keep_pos = sorted(rng.sample(range(n_l), k))
                    keep_set = set(keep_pos)
                    drop_mask = torch.tensor([i not in keep_set for i in range(n_l)], dtype=torch.bool)
                    bag_idx_wr[lesion_idx[drop_mask]] = wr_sub[drop_mask]
                    bag_idx_wor[lesion_idx[drop_mask]] = wor_sub[drop_mask]
                    kept_l = lesion_idx[torch.tensor(keep_pos, dtype=torch.long)]
                    bag_idx_del = torch.sort(torch.cat([benign_idx, kept_l]))[0]
                else:
                    bag_idx_del = base_idx

                sel_wr = features[bag_idx_wr]
                sel_wor = features[bag_idx_wor]
                sel_del = features[bag_idx_del]
                for seed, model in models.items():
                    p_wor = predict(model, sel_wor, device)
                    p_wr = p_wor if k == n_l else predict(model, sel_wr, device)
                    p_del = p_wor if k == n_l else predict(model, sel_del, device)
                    common = {
                        **base, "retention": r, "draw": d, "kept_lesion": k,
                        "actual_retention": float(k / n_l), "seed": seed,
                    }
                    rows_wr.append({**common, "probability": p_wr})
                    rows_wor.append({**common, "probability": p_wor})
                    rows_del.append({**common, "probability": p_del})

        if (pos + 1) % 25 == 0 or pos + 1 == len(frame):
            print(f"progress: {pos + 1}/{len(frame)}", flush=True)

    return pd.DataFrame(rows_wr), pd.DataFrame(rows_wor), pd.DataFrame(rows_del), slide_meta


def summarize_with_loco_mean(df: pd.DataFrame, meta: list[dict], by_center: bool) -> dict:
    """Same paired bootstrap summary as evaluate_lesion_counterfactual.py, PLUS 5-center LOCO mean
    metrics for CAMELYON17 so both pooled and per-center-averaged metrics are available."""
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
            levels_out[f"{int(round(r * 100))}%"] = {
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
    else:
        slides = df.drop_duplicates("slide_id").set_index("slide_id").sort_index()
        weights = np.zeros((B + 1, len(slides)))
        weights[0] = 1.0
        centers = sorted(slides.center.unique())
        center_slices = {}
        for c in centers:
            c_idx = np.flatnonzero(slides.center.values == c)
            codes, pats = pd.factorize(slides.patient.values[c_idx])
            counts = rng.multinomial(len(pats), np.full(len(pats), 1.0 / len(pats)), size=B)
            weights[1:, c_idx] = counts[:, codes]
            center_slices[c] = c_idx

        label = slides.label.values
        small = (label == 1) & slides.stage.isin(["micro", "itc"]).values
        pos_mask = label == 1
        macro_mask = (label == 1) & (slides.stage == "macro").values
        micro_mask = (label == 1) & (slides.stage == "micro").values
        itc_mask = (label == 1) & (slides.stage == "itc").values

        full_sub = df[df.retention == 1.0].pivot(index=["seed", "draw"], columns="slide_id", values="probability")[slides.index].values
        comp_full, hit_full = _cell_matrices(full_sub, label)
        m_full = eval_metrics_from_avg(comp_full, hit_full, label, small, weights)

        # Also precompute 5-center LOCO mean AUROC/Sens/Small-Sens bootstrap
        loco_full_auroc = []
        loco_full_valid = []
        loco_full_sens = []
        loco_full_valid_sens = []
        loco_full_small = []
        loco_full_valid_small = []
        for c in centers:
            ci_idx = center_slices[c]
            mc = eval_metrics_from_avg(
                *_cell_matrices(full_sub[:, ci_idx], label[ci_idx]),
                label[ci_idx], small[ci_idx], weights[:, ci_idx],
            )
            loco_full_auroc.append(mc["auroc"])
            loco_full_valid.append(mc["valid_auroc"])
            loco_full_sens.append(mc["sens"])
            loco_full_valid_sens.append(mc["valid_sens"])
            loco_full_small.append(mc["small_sens"])
            loco_full_valid_small.append(mc["valid_small_sens"])
        loco_full_mean = np.mean(loco_full_auroc, axis=0)
        loco_full_v = np.all(loco_full_valid, axis=0)
        loco_full_sens_mean = np.mean(loco_full_sens, axis=0)
        loco_full_sens_v = np.all(loco_full_valid_sens, axis=0)
        loco_full_small_mean = np.mean(loco_full_small, axis=0)
        loco_full_small_v = np.all(loco_full_valid_small, axis=0)

        for r in RETENTION_LEVELS:
            sub = df[df.retention == r]
            piv = sub.pivot(index=["seed", "draw"], columns="slide_id", values="probability")[slides.index].values
            comp, hit = _cell_matrices(piv, label)
            m = eval_metrics_from_avg(comp, hit, label, small, weights)
            mean_p_slide = piv.mean(axis=0)

            loco_auroc = []
            loco_valid = []
            loco_sens = []
            loco_valid_sens = []
            loco_small = []
            loco_valid_small = []
            for c in centers:
                ci_idx = center_slices[c]
                mc = eval_metrics_from_avg(
                    *_cell_matrices(piv[:, ci_idx], label[ci_idx]),
                    label[ci_idx], small[ci_idx], weights[:, ci_idx],
                )
                loco_auroc.append(mc["auroc"])
                loco_valid.append(mc["valid_auroc"])
                loco_sens.append(mc["sens"])
                loco_valid_sens.append(mc["valid_sens"])
                loco_small.append(mc["small_sens"])
                loco_valid_small.append(mc["valid_small_sens"])
            loco_mean = np.mean(loco_auroc, axis=0)
            loco_v = np.all(loco_valid, axis=0)
            loco_sens_mean = np.mean(loco_sens, axis=0)
            loco_sens_v = np.all(loco_valid_sens, axis=0)
            loco_small_mean = np.mean(loco_small, axis=0)
            loco_small_v = np.all(loco_valid_small, axis=0)

            levels_out[f"{int(round(r * 100))}%"] = {
                "auroc": ci(m["auroc"], m["valid_auroc"]),
                "d_auroc_vs_full": ci(m["auroc"] - m_full["auroc"], m["valid_auroc"] & m_full["valid_auroc"]),
                "loco_mean_auroc": ci(loco_mean, loco_v),
                "d_loco_mean_auroc_vs_full": ci(loco_mean - loco_full_mean, loco_v & loco_full_v),
                "loco_mean_sens": ci(loco_sens_mean, loco_sens_v),
                "d_loco_mean_sens_vs_full": ci(loco_sens_mean - loco_full_sens_mean, loco_sens_v & loco_full_sens_v),
                "loco_mean_small_sens": ci(loco_small_mean, loco_small_v),
                "d_loco_mean_small_sens_vs_full": ci(loco_small_mean - loco_full_small_mean, loco_small_v & loco_full_small_v),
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

    meta_df = pd.DataFrame(meta)
    return {
        "n_slides": int(df.slide_id.nunique()),
        "n_annotated_pos": int(len(meta_df)),
        "n_neg": int(df[df.label == 0].slide_id.nunique()),
        "stage_counts": meta_df.stage.value_counts().to_dict(),
        "n_slides_lesion_gt_benign": int(meta_df.lesion_gt_benign.sum()),
        "wr_mean_cosine": float(meta_df.wr_mean_cosine.mean()),
        "wr_mean_unique_ratio": float(meta_df.wr_unique_ratio.mean()),
        "wr_median_unique_ratio": float(meta_df.wr_unique_ratio.median()),
        "wr_max_mult_max": int(meta_df.wr_max_mult.max()),
        "wr_max_mult_median": float(meta_df.wr_max_mult.median()),
        "wor_mean_cosine": float(meta_df.wor_mean_cosine.mean()),
        "wor_mean_unique_ratio": float(meta_df.wor_unique_ratio.mean()),
        "wor_median_unique_ratio": float(meta_df.wor_unique_ratio.median()),
        "wor_max_mult_max": int(meta_df.wor_max_mult.max()),
        "wor_max_mult_median": float(meta_df.wor_max_mult.median()),
        "levels": levels_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[3407, 2027, 17, 101, 911])
    parser.add_argument("--draws", type=int, default=10)
    parser.add_argument("--selector-seed", type=int, default=2718)
    parser.add_argument(
        "--c16-checkpoint-pattern",
        type=str,
        default="artifacts/checkpoints/camelyon16_reference_s{seed}/best.pt",
    )
    parser.add_argument(
        "--c16-feature-dir",
        type=Path,
        default=ROOT.parents[1] / "datasets/CAMELYON/CAMELYON16_features_bagshift/features",
    )
    parser.add_argument(
        "--reuse-c17-dir",
        type=Path,
        default=None,
        help="Reuse precomputed C17 WOR/deletion/diagnostics CSVs from this directory.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "artifacts/results/frontend_shift_c/lesion_counterfactual_controls",
    )
    args = parser.parse_args()
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. CAMELYON16
    c16_csv = ROOT.parents[1] / "datasets/CAMELYON/CAMELYON16_features_bagshift/splits/test.csv"
    c16_models, _ = load_models(args.c16_checkpoint_pattern, tuple(args.seeds), device)
    c16_frame = pd.read_csv(c16_csv, dtype={"slide_id": str})
    c16_wr, c16_wor, c16_del, c16_meta = evaluate_cohort_controls(
        c16_frame, args.c16_feature_dir, {-1: c16_models}, args.draws, args.selector_seed, device
    )
    c16_wr.to_csv(args.out_dir / "c16_with_replacement_records.csv", index=False)
    c16_wor.to_csv(args.out_dir / "c16_without_replacement_records.csv", index=False)
    c16_del.to_csv(args.out_dir / "c16_deletion_records.csv", index=False)
    pd.DataFrame(c16_meta).to_csv(args.out_dir / "c16_slide_diagnostics.csv", index=False)

    # 2. CAMELYON17 LOCO
    if args.reuse_c17_dir is not None:
        c17_wor = pd.read_csv(args.reuse_c17_dir / "c17_without_replacement_records.csv", dtype={"slide_id": str, "patient": str})
        c17_del = pd.read_csv(args.reuse_c17_dir / "c17_deletion_records.csv", dtype={"slide_id": str, "patient": str})
        c17_meta = pd.read_csv(args.reuse_c17_dir / "c17_slide_diagnostics.csv", dtype={"slide_id": str}).to_dict(orient="records")
        orig_c17 = pd.read_csv(ROOT / "artifacts/results/frontend_shift_c/lesion_counterfactual/c17_records.csv", dtype={"slide_id": str, "patient": str})
    else:
        c17_csv = Path(os.environ.get("BAGSHIFT_DATA_ROOT", "./data")) / "CAMELYON17/features_bagshift/splits/all.csv"
        c17_dir = Path(os.environ.get("BAGSHIFT_DATA_ROOT", "./data")) / "CAMELYON17/features_bagshift/features"
        c17_models = {}
        for c in range(5):
            c17_models[c], _ = load_models(
                f"artifacts/checkpoints/camelyon17_loco{c}_reference_s{{seed}}/best.pt", tuple(args.seeds), device
            )
        c17_frame = pd.read_csv(c17_csv, dtype={"slide_id": str, "patient": str})
        orig_c17, c17_wor, c17_del, c17_meta = evaluate_cohort_controls(c17_frame, c17_dir, c17_models, args.draws, args.selector_seed, device)
        orig_c17.to_csv(args.out_dir / "c17_with_replacement_records.csv", index=False)
        c17_wor.to_csv(args.out_dir / "c17_without_replacement_records.csv", index=False)
        c17_del.to_csv(args.out_dir / "c17_deletion_records.csv", index=False)
        pd.DataFrame(c17_meta).to_csv(args.out_dir / "c17_slide_diagnostics.csv", index=False)

    payload = {
        "without_replacement": {
            "CAMELYON16": summarize_with_loco_mean(c16_wor, c16_meta, by_center=False),
            "CAMELYON17": summarize_with_loco_mean(c17_wor, c17_meta, by_center=True),
        },
        "deletion": {
            "CAMELYON16": summarize_with_loco_mean(c16_del, c16_meta, by_center=False),
            "CAMELYON17": summarize_with_loco_mean(c17_del, c17_meta, by_center=True),
        },
        "with_replacement": {
            "CAMELYON16": summarize_with_loco_mean(c16_wr, c16_meta, by_center=False),
            "CAMELYON17": summarize_with_loco_mean(orig_c17, c17_meta, by_center=True),
        },
    }
    (args.out_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")

    lines = [f"# Lesion-Controlled Counterfactual Controls (elapsed {time.time()-t0:.1f}s)", ""]
    for ds_name in ("CAMELYON16", "CAMELYON17"):
        d = payload["without_replacement"][ds_name]
        lines.append(
            f"## {ds_name} (n_pos={d['n_annotated_pos']}, n_neg={d['n_neg']}, |L|>|B| slides={d['n_slides_lesion_gt_benign']})"
        )
        lines.append(
            f"- With-replacement: mean cos={d['wr_mean_cosine']:.3f}, mean uniq ratio={d['wr_mean_unique_ratio']:.3f}, "
            f"median/max benign multiplicity={d['wr_max_mult_median']:.1f}/{d['wr_max_mult_max']}"
        )
        lines.append(
            f"- Without-replacement: mean cos={d['wor_mean_cosine']:.3f}, mean uniq ratio={d['wor_mean_unique_ratio']:.3f}, "
            f"median/max benign multiplicity={d['wor_max_mult_median']:.1f}/{d['wor_max_mult_max']}"
        )
        lines.append("| Retention | WR AUROC | WOR AUROC | Del AUROC | WOR Sens / Small | WR P(macro/micro/itc) | WOR P(macro/micro/itc) | Del P(macro/micro/itc) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for lvl in ("0%", "10%", "25%", "50%", "75%", "100%"):
            wr = payload["with_replacement"][ds_name]["levels"][lvl]
            wo = payload["without_replacement"][ds_name]["levels"][lvl]
            dl = payload["deletion"][ds_name]["levels"][lvl]
            if ds_name == "CAMELYON16":
                p_wr = f"{wr['mean_prob_macro']:.3f}/{wr['mean_prob_micro']:.3f}"
                p_wo = f"{wo['mean_prob_macro']:.3f}/{wo['mean_prob_micro']:.3f}"
                p_dl = f"{dl['mean_prob_macro']:.3f}/{dl['mean_prob_micro']:.3f}"
            else:
                p_wr = f"{wr['mean_prob_macro']:.3f}/{wr['mean_prob_micro']:.3f}/{wr['mean_prob_itc']:.3f}"
                p_wo = f"{wo['mean_prob_macro']:.3f}/{wo['mean_prob_micro']:.3f}/{wo['mean_prob_itc']:.3f}"
                p_dl = f"{dl['mean_prob_macro']:.3f}/{dl['mean_prob_micro']:.3f}/{dl['mean_prob_itc']:.3f}"
            lines.append(
                f"| {lvl} | {wr['auroc']['estimate']:.2f} | {wo['auroc']['estimate']:.2f} | {dl['auroc']['estimate']:.2f} | "
                f"{wo['sens']['estimate']:.1f}/{wo['small_sens']['estimate']:.1f} | {p_wr} | {p_wo} | {p_dl} |"
            )
        if ds_name == "CAMELYON17":
            lines.append("")
            lines.append("C17 5-center LOCO mean AUROC (WOR): " + ", ".join(
                f"{lvl}={payload['without_replacement']['CAMELYON17']['levels'][lvl]['loco_mean_auroc']['estimate']:.2f}"
                for lvl in ("0%", "10%", "25%", "50%", "75%", "100%")
            ))
            lines.append("C17 5-center LOCO mean AUROC (WR):  " + ", ".join(
                f"{lvl}={payload['with_replacement']['CAMELYON17']['levels'][lvl]['loco_mean_auroc']['estimate']:.2f}"
                for lvl in ("0%", "10%", "25%", "50%", "75%", "100%")
            ))
        lines.append("")

    (args.out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
