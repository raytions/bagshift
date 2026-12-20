#!/usr/bin/env python3
"""Compare native CLAM contour filtering (WholeSlideImage.segmentTissue on raw WSI .tif)
against BagShift's patch-grid 8-connected-component proxy (CLAM100 and K1) on all 129
CAMELYON16 official test slides, scored by the 5 frozen reference ABMIL checkpoints.

Official CLAM defaults (create_patches_fp.py):
  seg_level = best_level_for_downsample(64), sthresh = 8, mthresh = 7, close = 4,
  use_otsu = False, filter_params = {'a_t': 100, 'a_h': 16, 'max_n_holes': 8},
  ref_patch_size = 512, four-point Easy contour check (center_shift = 0.5) with hole exclusion.

Native K1 retains only the single contour with the largest net tissue area
(contourArea(cont) - sum(hole_areas)), mirroring CLAM's manual keep_ids=[largest_idx].
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
CLAM_DIR = ROOT.parents[1] / "models/HistGen/CLAM"
sys.path.insert(0, str(CLAM_DIR))
sys.path.insert(0, str(ROOT / "scripts/eval"))
sys.path.insert(0, str(ROOT / "scripts/analysis"))

from wsi_core.WholeSlideImage import WholeSlideImage  # noqa: E402
from wsi_core.util_classes import isInContourV3_Easy  # noqa: E402
from evaluate_camelyon_components import load_models, predict  # noqa: E402
from evaluate_frontend_shift import variant_index, random_index  # noqa: E402
from summarize_frontend_shift_unified import analyse_group, cohort_rng, combine  # noqa: E402


def native_clam_patch_masks(
    tif_path: Path,
    coords: np.ndarray,
    grid_step: int,
    a_t: int = 100,
    a_h: int = 16,
    max_n_holes: int = 8,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Run official CLAM segmentTissue on tif_path and classify H5 patches."""
    wsi = WholeSlideImage(str(tif_path))
    seg_level = wsi.wsi.get_best_level_for_downsample(64)
    wsi.segmentTissue(
        seg_level=seg_level,
        sthresh=8,
        sthresh_up=255,
        mthresh=7,
        close=4,
        use_otsu=False,
        filter_params={"a_t": a_t, "a_h": a_h, "max_n_holes": max_n_holes},
        ref_patch_size=512,
    )
    contours = wsi.contours_tissue
    holes_list = wsi.holes_tissue

    n = len(coords)
    if not contours:
        empty_meta = {"seg_level": int(seg_level), "n_contours": 0, "fallback_used": True}
        all_true = np.ones(n, dtype=bool)
        return all_true, all_true, empty_meta

    # Compute net area (foreground minus holes) at level-0 coordinates for ranking K1
    net_areas = []
    for cont, holes in zip(contours, holes_list):
        a = cv2.contourArea(cont) - sum(cv2.contourArea(h) for h in holes)
        net_areas.append(float(a))
    largest_idx = int(np.argmax(net_areas))

    # Vectorized bounding-box prefilter + CLAM's exact isInContourV3_Easy + isInHoles
    in_any = np.zeros(n, dtype=bool)
    in_k1 = np.zeros(n, dtype=bool)

    for c_idx, (cont, holes) in enumerate(zip(contours, holes_list)):
        x0, y0, cw, ch = cv2.boundingRect(cont)
        # Candidate patches whose bounding box overlaps contour bbox
        cand = np.flatnonzero(
            (coords[:, 0] + grid_step >= x0)
            & (coords[:, 0] <= x0 + cw)
            & (coords[:, 1] + grid_step >= y0)
            & (coords[:, 1] <= y0 + ch)
        )
        if len(cand) == 0:
            continue
        checker = isInContourV3_Easy(contour=cont, patch_size=grid_step, center_shift=0.5)
        kept = []
        for idx in cand:
            pt = (int(coords[idx, 0]), int(coords[idx, 1]))
            if WholeSlideImage.isInContours(checker, pt, holes=holes, patch_size=grid_step):
                kept.append(idx)
        if kept:
            in_any[kept] = True
            if c_idx == largest_idx:
                in_k1[kept] = True

    fallback_any = False
    fallback_k1 = False
    if not in_any.any():
        in_any[:] = True
        fallback_any = True
    if not in_k1.any():
        in_k1 = in_any.copy()
        fallback_k1 = True

    meta = {
        "seg_level": int(seg_level),
        "n_contours": int(len(contours)),
        "largest_net_area_px2": float(net_areas[largest_idx]),
        "total_net_area_px2": float(sum(net_areas)),
        "fallback_any": fallback_any,
        "fallback_k1": fallback_k1,
    }
    return in_any, in_k1, meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--test-csv",
        type=Path,
        default=ROOT.parents[1] / "datasets/CAMELYON/CAMELYON16_features_bagshift/splits/test.csv",
    )
    parser.add_argument(
        "--feature-dir",
        type=Path,
        default=ROOT.parents[1] / "datasets/CAMELYON/CAMELYON16_features_bagshift/features",
    )
    parser.add_argument(
        "--wsi-dir",
        type=Path,
        default=ROOT.parents[1] / "datasets/CAMELYON/CAMELYON16/testing/images",
    )
    parser.add_argument(
        "--checkpoint-pattern",
        default="artifacts/checkpoints/camelyon16_reference_s{seed}/best.pt",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[3407, 2027, 17, 101, 911])
    parser.add_argument("--draws", type=int, default=10)
    parser.add_argument("--selector-seed", type=int, default=2718)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "artifacts/results/frontend_shift_c/native_clam_c16",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, _ = load_models(args.checkpoint_pattern, tuple(args.seeds), device)
    frame = pd.read_csv(args.test_csv, dtype={"slide_id": str})

    rows = []
    cov_rows = []
    for pos, row in frame.iterrows():
        sid = str(row.slide_id)
        tif_path = args.wsi_dir / f"{sid}.tif"
        if not tif_path.exists():
            raise FileNotFoundError(tif_path)

        with h5py.File(io.BytesIO((args.feature_dir / f"{sid}.h5").read_bytes()), "r") as handle:
            features = torch.from_numpy(handle["features"][:]).float().to(device)
            coords = torch.from_numpy(handle["coords"][:]).long()
            tissue = torch.from_numpy(handle["tissue_fraction"][:]).float()
            tumor = torch.from_numpy(handle["tumor_fraction"][:]).float()
            annotated = bool(handle.attrs["annotation_available"])
            grid_step = int(handle.attrs["level0_span"])

        n = len(features)
        nat_c100_mask, nat_k1_mask, meta = native_clam_patch_masks(tif_path, coords.numpy(), grid_step)
        nat_c100_idx = torch.from_numpy(np.flatnonzero(nat_c100_mask)).long()
        nat_k1_idx = torch.from_numpy(np.flatnonzero(nat_k1_mask)).long()
        grid_c100_idx = variant_index("clam", 100, coords, tissue, grid_step)
        grid_k1_idx = variant_index("largest", 1, coords, tissue, grid_step)

        grid_c100_mask = np.zeros(n, dtype=bool)
        grid_c100_mask[grid_c100_idx.numpy()] = True
        grid_k1_mask = np.zeros(n, dtype=bool)
        grid_k1_mask[grid_k1_idx.numpy()] = True

        def jaccard(a: np.ndarray, b: np.ndarray) -> float:
            union = int((a | b).sum())
            return float((a & b).sum() / union) if union > 0 else 1.0

        n_tumor_ref = int((tumor > 0).sum())
        cov_rows.append({
            "slide_id": sid,
            "label": int(row.label),
            "stage": str(row.get("stage", "unknown")),
            "annotated": annotated,
            "n_ref": n,
            "n_tumor_ref": n_tumor_ref,
            "n_contours_native": meta["n_contours"],
            "nat_c100_frac": float(len(nat_c100_idx) / n),
            "grid_c100_frac": float(len(grid_c100_idx) / n),
            "c100_jaccard": jaccard(nat_c100_mask, grid_c100_mask),
            "nat_c100_tumor_retained": int((tumor[nat_c100_idx] > 0).sum() > 0) if n_tumor_ref > 0 else -1,
            "grid_c100_tumor_retained": int((tumor[grid_c100_idx] > 0).sum() > 0) if n_tumor_ref > 0 else -1,
            "nat_k1_frac": float(len(nat_k1_idx) / n),
            "grid_k1_frac": float(len(grid_k1_idx) / n),
            "k1_jaccard": jaccard(nat_k1_mask, grid_k1_mask),
            "nat_k1_tumor_retained": int((tumor[nat_k1_idx] > 0).sum() > 0) if n_tumor_ref > 0 else -1,
            "grid_k1_tumor_retained": int((tumor[grid_k1_idx] > 0).sum() > 0) if n_tumor_ref > 0 else -1,
            "fallback_any": meta["fallback_any"],
            "fallback_k1": meta["fallback_k1"],
        })

        bags = [
            ("full", False, -1, torch.arange(n)),
            ("native_CLAM100", False, -1, nat_c100_idx),
            ("grid_CLAM100", False, -1, grid_c100_idx),
            ("native_K1", False, -1, nat_k1_idx),
            ("grid_K1", False, -1, grid_k1_idx),
        ]
        for vname, vidx in [
            ("native_CLAM100", nat_c100_idx),
            ("grid_CLAM100", grid_c100_idx),
            ("native_K1", nat_k1_idx),
            ("grid_K1", grid_k1_idx),
        ]:
            for d in range(args.draws):
                bags.append((
                    vname, True, d,
                    random_index(n, len(vidx), args.selector_seed, d, sid, f"native_cmp_{vname}"),
                ))

        base = {
            "slide_id": sid, "label": int(row.label), "stage": str(row.get("stage", "unknown")),
            "center": -1, "patient": sid, "annotated": annotated,
            "reference_count": n, "reference_tumor_patches": n_tumor_ref, "train_arm": "full",
        }
        for variant, control, draw, index in bags:
            selected = features[index]
            extra = {
                "variant": variant, "control": control, "draw": draw,
                "selected_count": len(index), "selected_tumor_patches": int((tumor[index] > 0).sum()),
            }
            for seed, model in models.items():
                rows.append({**base, **extra, "seed": seed, "probability": predict(model, selected, device)})

        if (pos + 1) % 20 == 0 or pos + 1 == len(frame):
            print(f"native CLAM C16: {pos + 1}/{len(frame)} slides", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rec_df = pd.DataFrame(rows)
    cov_df = pd.DataFrame(cov_rows)
    rec_df.to_csv(args.out_dir / "slide_records.csv", index=False)
    cov_df.to_csv(args.out_dir / "coverage_comparison.csv", index=False)

    contrasts = [
        ("native_CLAM100 - full", ("native_CLAM100", False, "full"), ("full", False, "full")),
        ("grid_CLAM100 - full", ("grid_CLAM100", False, "full"), ("full", False, "full")),
        ("native_CLAM100 - grid_CLAM100", ("native_CLAM100", False, "full"), ("grid_CLAM100", False, "full")),
        ("native_CLAM100 - random", ("native_CLAM100", False, "full"), ("native_CLAM100", True, "full")),
        ("native_K1 - full", ("native_K1", False, "full"), ("full", False, "full")),
        ("grid_K1 - full", ("grid_K1", False, "full"), ("full", False, "full")),
        ("native_K1 - grid_K1", ("native_K1", False, "full"), ("grid_K1", False, "full")),
        ("native_K1 - random", ("native_K1", False, "full"), ("native_K1", True, "full")),
        ("grid_K1 - random", ("grid_K1", False, "full"), ("grid_K1", True, "full")),
    ]
    rng = cohort_rng("CAMELYON16", -1)
    grp = analyse_group(rec_df, contrasts, rng, mode="single_draw")
    summary_contrasts = {name: combine({"c16": grp}, name) for name, *_ in contrasts}

    ann = cov_df[cov_df.annotated & (cov_df.n_tumor_ref > 0)]
    ann_macro = ann[ann.stage.str.lower() == "macro"]
    ann_micro = ann[ann.stage.str.lower() == "micro"]
    coverage_summary = {
        "n_slides": int(len(cov_df)),
        "n_annotated_pos": int(len(ann)),
        "n_annotated_macro": int(len(ann_macro)),
        "n_annotated_micro": int(len(ann_micro)),
        "native_CLAM100_kept_frac_mean": float(cov_df.nat_c100_frac.mean()),
        "native_CLAM100_kept_frac_median": float(cov_df.nat_c100_frac.median()),
        "grid_CLAM100_kept_frac_mean": float(cov_df.grid_c100_frac.mean()),
        "grid_CLAM100_kept_frac_median": float(cov_df.grid_c100_frac.median()),
        "CLAM100_jaccard_mean": float(cov_df.c100_jaccard.mean()),
        "CLAM100_jaccard_median": float(cov_df.c100_jaccard.median()),
        "native_K1_kept_frac_mean": float(cov_df.nat_k1_frac.mean()),
        "native_K1_kept_frac_median": float(cov_df.nat_k1_frac.median()),
        "grid_K1_kept_frac_mean": float(cov_df.grid_k1_frac.mean()),
        "grid_K1_kept_frac_median": float(cov_df.grid_k1_frac.median()),
        "K1_jaccard_mean": float(cov_df.k1_jaccard.mean()),
        "K1_jaccard_median": float(cov_df.k1_jaccard.median()),
        "lesion_retention": {
            "native_CLAM100": {
                "all": float(ann.nat_c100_tumor_retained.mean()),
                "macro": float(ann_macro.nat_c100_tumor_retained.mean()),
                "micro": float(ann_micro.nat_c100_tumor_retained.mean()),
            },
            "grid_CLAM100": {
                "all": float(ann.grid_c100_tumor_retained.mean()),
                "macro": float(ann_macro.grid_c100_tumor_retained.mean()),
                "micro": float(ann_micro.grid_c100_tumor_retained.mean()),
            },
            "native_K1": {
                "all": float(ann.nat_k1_tumor_retained.mean()),
                "macro": float(ann_macro.nat_k1_tumor_retained.mean()),
                "micro": float(ann_micro.nat_k1_tumor_retained.mean()),
            },
            "grid_K1": {
                "all": float(ann.grid_k1_tumor_retained.mean()),
                "macro": float(ann_macro.grid_k1_tumor_retained.mean()),
                "micro": float(ann_micro.grid_k1_tumor_retained.mean()),
            },
        },
        "fallback_any_count": int(cov_df.fallback_any.sum()),
        "fallback_k1_count": int(cov_df.fallback_k1.sum()),
    }
    payload = {"coverage": coverage_summary, "contrasts": summary_contrasts}
    (args.out_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")

    lines = [
        "# Native CLAM vs Patch-Grid 8-CC Front-End Comparison (CAMELYON16, 129 test slides, 5 seeds)",
        "",
        "## Coverage & Annotated Lesion Retention",
        f"- CLAM100 kept patch fraction: native mean={coverage_summary['native_CLAM100_kept_frac_mean']*100:.1f}% "
        f"(median {coverage_summary['native_CLAM100_kept_frac_median']*100:.1f}%) vs grid mean="
        f"{coverage_summary['grid_CLAM100_kept_frac_mean']*100:.1f}% (median {coverage_summary['grid_CLAM100_kept_frac_median']*100:.1f}%); "
        f"Jaccard mean={coverage_summary['CLAM100_jaccard_mean']:.3f} (median {coverage_summary['CLAM100_jaccard_median']:.3f})",
        f"- K1 kept patch fraction: native mean={coverage_summary['native_K1_kept_frac_mean']*100:.1f}% "
        f"(median {coverage_summary['native_K1_kept_frac_median']*100:.1f}%) vs grid mean="
        f"{coverage_summary['grid_K1_kept_frac_mean']*100:.1f}% (median {coverage_summary['grid_K1_kept_frac_median']*100:.1f}%); "
        f"Jaccard mean={coverage_summary['K1_jaccard_mean']:.3f} (median {coverage_summary['K1_jaccard_median']:.3f})",
    ]
    for k, v in coverage_summary["lesion_retention"].items():
        lines.append(f"- Lesion retention `{k}`: all={v['all']*100:.1f}% | macro={v['macro']*100:.1f}% | micro={v['micro']*100:.1f}%")
    lines += [
        "",
        "## Paired Performance Contrasts (×100, 5 seeds, single-draw protocol, 10,000 paired bootstrap)",
        "| Contrast | ΔAUROC [95% CI] | ΔBAcc | ΔSens | ΔSmall (micro) | AUROC_a |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, r in summary_contrasts.items():
        lines.append(
            f"| {name} | {r['auroc']['estimate']:+.2f} [{r['auroc']['ci_low']:+.2f}, {r['auroc']['ci_high']:+.2f}] | "
            f"{r['bacc']['estimate']:+.2f} | {r['sens']['estimate']:+.2f} | {r['small_sens']['estimate']:+.2f} | {r['auroc_a']:.2f} |"
        )
    (args.out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
