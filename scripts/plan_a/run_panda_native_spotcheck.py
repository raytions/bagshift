#!/usr/bin/env python3
"""BagShift PANDA 126-slide native CLAM segmentTissue
spot-check, stratified sampling manifest builder, and cross-phase adjacency
sensitivity analysis.

Modes:
  --build-manifest      Deterministically select 126 PANDA test slides (all 26
                        CLAM100_phys_r48 grid-empty slides + 100 provider/ISUP/phase
                        stratified controls, seed=3407) and write
                        panda_spotcheck_slide_ids.json.
  --phase-sensitivity   Run cross-phase bridging sensitivity across all 954 PANDA
                        test H5 coordinate grids and write panda_phase_sensitivity.json.
  --tiff-dir DIR        Run official CLAM WholeSlideImage.segmentTissue on the 126
                        raw PANDA .tiff files in DIR and write
                        panda_native_clam_spotcheck.json.
  --self-test           Run an end-to-end synthetic pyramidal TIFF verification of
                        native CLAM segmentation, patch classification, and
                        Horvitz-Thompson estimation in a temporary directory.

Constraint note:
  Never place raw .tiff files inside the git repository. Store downloaded slides
  in external scratch storage (e.g. via the ``PANDA_TIFF_SCRATCH`` env var).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import h5py
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
PATHOLOGY_ROOT = ROOT.parents[1]
CLAM_DIR = PATHOLOGY_ROOT / "models/HistGen/CLAM"
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_GEOM_CSV = ROOT / "artifacts/results/plan_a/panda_frontend/per_slide_geometry_test.csv.gz"
DEFAULT_H5_DIR = PATHOLOGY_ROOT / "datasets/PANDA/features_bagshift/features"
DEFAULT_OUT_DIR = ROOT / "artifacts/results/plan_a/revision_t1t2"
EXTERNAL_TIFF_SCRATCH = os.environ.get("PANDA_TIFF_SCRATCH", "/tmp/panda_native_spotcheck")

PANDA_PATCH_PX = 256
REF_PATCH_SIZE = 512
MPP_NOMINAL = 0.50
MPP_RADBOUD = 0.48
MPP_KAROLINSKA_NOMINAL = 0.50
PATCH_AREA_MM2_NOM = (PANDA_PATCH_PX * MPP_NOMINAL * 1e-3) ** 2
PATCH_AREA_MM2_R48 = (PANDA_PATCH_PX * MPP_RADBOUD * 1e-3) ** 2

MANIFEST_SEED = 3407
BOOT_ITERATIONS = 10_000
BOOT_SEED = 3407

# Thresholds matching scripts/plan_a/panda_frontend_audit.py
GRID_THRESHOLDS: dict[str, int] = {
    "A050": 31,
    "A100": 62,
    "CLAM100_phys": 92,
    "CLAM100_phys_r48": 100,
    "A200": 123,
    "CLAM100_pixel": 401,
}


# ---------------------------------------------------------------------------
# Connected-component utilities (exact & generalized bridging radius)
# ---------------------------------------------------------------------------
def chebyshev_components(
    xy: np.ndarray,
    radius: int,
    same_phase: bool = False,
    patch_size: int = PANDA_PATCH_PX,
) -> list[list[int]]:
    """8-connected components where patches connect iff max(|dx|, |dy|) <= radius.

    At radius == patch_size (256), strictly matches bagshift.panda.data.patch_box_components.
    """
    n = len(xy)
    if n == 0:
        return []
    xy_i = np.asarray(xy, dtype=np.int64)
    cell = max(1, int(radius))
    buckets: dict[tuple[int, int], list[int]] = {}
    for idx, (x, y) in enumerate(xy_i.tolist()):
        buckets.setdefault((x // cell, y // cell), []).append(idx)

    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i, (x, y) in enumerate(xy_i.tolist()):
        bx, by = x // cell, y // cell
        px, py = x % patch_size, y % patch_size
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in buckets.get((bx + dx, by + dy), ()):
                    if j <= i:
                        continue
                    xj, yj = int(xy_i[j, 0]), int(xy_i[j, 1])
                    if abs(x - xj) <= radius and abs(y - yj) <= radius:
                        if not same_phase or (xj % patch_size == px and yj % patch_size == py):
                            union(i, j)

    groups_map: dict[int, list[int]] = {}
    for idx in range(n):
        groups_map.setdefault(find(idx), []).append(idx)
    groups = [sorted(members) for members in groups_map.values()]
    groups.sort(key=lambda g: (-len(g), g[0]))
    return groups


def phase_signature_components(
    xy: np.ndarray,
    patch_size: int = PANDA_PATCH_PX,
) -> list[list[int]]:
    """Group patches strictly by (x % patch_size, y % patch_size) phase signature.

    Because CLAM's create_patches_fp.py tiles each native contour starting from its
    bounding-box top-left corner (start_x, start_y), all patches from the same
    original CLAM contour share a unique (start_x % 256, start_y % 256) phase.
    """
    xy_i = np.asarray(xy, dtype=np.int64)
    groups_map: dict[tuple[int, int], list[int]] = {}
    for idx, (x, y) in enumerate(xy_i.tolist()):
        groups_map.setdefault((x % patch_size, y % patch_size), []).append(idx)
    groups = [sorted(members) for members in groups_map.values()]
    groups.sort(key=lambda g: (-len(g), g[0]))
    return groups


def min_intercomponent_gap_px(
    xy: np.ndarray,
    groups: list[list[int]],
    patch_size: int = PANDA_PATCH_PX,
) -> dict[str, float | None]:
    """Compute minimum edge-to-edge gap (Chebyshev and Euclidean, px) between any two components."""
    if len(groups) < 2:
        return {
            "min_origin_chebyshev_px": None,
            "min_edge_chebyshev_px": None,
            "min_edge_euclidean_px": None,
        }
    xy_f = np.asarray(xy, dtype=np.float64)
    best_orig_cheb = float("inf")
    best_edge_cheb = float("inf")
    best_edge_euc = float("inf")
    for a in range(len(groups)):
        pts_a = xy_f[groups[a]]
        for b in range(a + 1, len(groups)):
            pts_b = xy_f[groups[b]]
            dx = np.abs(pts_a[:, None, 0] - pts_b[None, :, 0])
            dy = np.abs(pts_a[:, None, 1] - pts_b[None, :, 1])
            orig_cheb = float(np.maximum(dx, dy).min())
            gx = np.maximum(0.0, dx - patch_size)
            gy = np.maximum(0.0, dy - patch_size)
            edge_cheb = float(np.maximum(gx, gy).min())
            edge_euc = float(np.hypot(gx, gy).min())
            if orig_cheb < best_orig_cheb:
                best_orig_cheb = orig_cheb
            if edge_cheb < best_edge_cheb:
                best_edge_cheb = edge_cheb
            if edge_euc < best_edge_euc:
                best_edge_euc = edge_euc
    return {
        "min_origin_chebyshev_px": best_orig_cheb,
        "min_edge_chebyshev_px": best_edge_cheb,
        "min_edge_euclidean_px": best_edge_euc,
    }


# ---------------------------------------------------------------------------
# Step 1: Stratified 126-slide manifest builder
# ---------------------------------------------------------------------------
def _hamilton_allocation(counts: dict[Any, int], total_target: int) -> dict[Any, int]:
    """Proportional allocation summing to total_target via largest remainders, >=1 per stratum."""
    total_pop = sum(counts.values())
    if total_target < len(counts):
        raise ValueError("total_target smaller than number of strata")
    exact = {k: v * total_target / total_pop for k, v in counts.items()}
    alloc = {k: max(1, min(counts[k], int(math.floor(val)))) for k, val in exact.items()}
    diff = total_target - sum(alloc.values())
    if diff > 0:
        order = sorted(
            counts.keys(),
            key=lambda k: (-(exact[k] - alloc[k]), str(k)),
        )
        for k in order:
            if diff == 0:
                break
            if alloc[k] < counts[k]:
                alloc[k] += 1
                diff -= 1
    elif diff < 0:
        order = sorted(
            counts.keys(),
            key=lambda k: ((exact[k] - alloc[k]), str(k)),
        )
        for k in order:
            if diff == 0:
                break
            if alloc[k] > 1:
                alloc[k] -= 1
                diff += 1
    assert sum(alloc.values()) == total_target
    return alloc


def build_spotcheck_manifest(
    geom_csv: Path = DEFAULT_GEOM_CSV,
    out_path: Path = DEFAULT_OUT_DIR / "panda_spotcheck_slide_ids.json",
    n_per_provider: int = 50,
    seed: int = MANIFEST_SEED,
) -> dict[str, Any]:
    df = pd.read_csv(geom_csv, dtype={"slide_id": str})
    df = df.sort_values("slide_id", kind="mergesort").reset_index(drop=True)
    df["is_multiphase"] = (df["n_mod256_phases"] > 1).astype(int)
    df["empty_CLAM100_phys"] = df["largest_cc_patches"] < GRID_THRESHOLDS["CLAM100_phys"]
    df["empty_CLAM100_phys_r48"] = df["largest_cc_patches"] < GRID_THRESHOLDS["CLAM100_phys_r48"]

    empty_df = df[df["empty_CLAM100_phys_r48"]].copy().reset_index(drop=True)
    nonempty_df = df[~df["empty_CLAM100_phys_r48"]].copy().reset_index(drop=True)

    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    strata_summary: dict[str, dict[str, Any]] = {}

    # Census stratum: all 26 CLAM100_phys_r48 empty slides (contains all 20 CLAM100_phys empty slides)
    for prov in ("karolinska", "radboud"):
        sub = empty_df[empty_df["data_provider"] == prov]
        key = f"empty_{prov}"
        strata_summary[key] = {
            "stratum_group": "empty_CLAM100_phys_r48",
            "data_provider": prov,
            "population_N": int(len(sub)),
            "sample_n": int(len(sub)),
            "ht_weight": 1.0,
        }
        for _, row in sub.iterrows():
            records.append({
                "slide_id": str(row["slide_id"]),
                "kaggle_file": f"train_images/{row['slide_id']}.tiff",
                "data_provider": prov,
                "label": int(row["label"]),
                "is_multiphase": int(row["is_multiphase"]),
                "n_patches": int(row["n_patches"]),
                "n_cc": int(row["n_cc"]),
                "largest_cc_patches": int(row["largest_cc_patches"]),
                "n_mod256_phases": int(row["n_mod256_phases"]),
                "empty_CLAM100_phys": bool(row["empty_CLAM100_phys"]),
                "empty_CLAM100_phys_r48": bool(row["empty_CLAM100_phys_r48"]),
                "stratum_group": "empty_CLAM100_phys_r48",
                "sub_stratum": key,
                "sub_stratum_N": int(len(sub)),
                "sub_stratum_n": int(len(sub)),
                "ht_weight": 1.0,
                "provider_ht_weight": 1.0,
            })

    # Stratified control pool: 50 Karolinska + 50 Radboud preserving (ISUP, is_multiphase)
    balance_check: dict[str, Any] = {}
    for prov in ("karolinska", "radboud"):
        prov_df = nonempty_df[nonempty_df["data_provider"] == prov].reset_index(drop=True)
        prov_N = len(prov_df)
        prov_weight = prov_N / n_per_provider
        cell_counts = {
            (int(lbl), int(mp)): int(len(g))
            for (lbl, mp), g in prov_df.groupby(["label", "is_multiphase"])
        }
        alloc = _hamilton_allocation(cell_counts, n_per_provider)
        sampled_rows = []
        for (lbl, mp) in sorted(cell_counts.keys()):
            cell_df = prov_df[
                (prov_df["label"] == lbl) & (prov_df["is_multiphase"] == mp)
            ].sort_values("slide_id", kind="mergesort")
            N_h = len(cell_df)
            n_h = alloc[(lbl, mp)]
            chosen_idx = np.sort(rng.choice(N_h, size=n_h, replace=False))
            sub_key = f"control_{prov}_isup{lbl}_mp{mp}"
            w_h = N_h / n_h
            strata_summary[sub_key] = {
                "stratum_group": "control_nonempty",
                "data_provider": prov,
                "label": lbl,
                "is_multiphase": mp,
                "population_N": int(N_h),
                "sample_n": int(n_h),
                "ht_weight": float(w_h),
            }
            for idx in chosen_idx:
                row = cell_df.iloc[int(idx)]
                rec = {
                    "slide_id": str(row["slide_id"]),
                    "kaggle_file": f"train_images/{row['slide_id']}.tiff",
                    "data_provider": prov,
                    "label": int(row["label"]),
                    "is_multiphase": int(row["is_multiphase"]),
                    "n_patches": int(row["n_patches"]),
                    "n_cc": int(row["n_cc"]),
                    "largest_cc_patches": int(row["largest_cc_patches"]),
                    "n_mod256_phases": int(row["n_mod256_phases"]),
                    "empty_CLAM100_phys": bool(row["empty_CLAM100_phys"]),
                    "empty_CLAM100_phys_r48": bool(row["empty_CLAM100_phys_r48"]),
                    "stratum_group": "control_nonempty",
                    "sub_stratum": sub_key,
                    "sub_stratum_N": int(N_h),
                    "sub_stratum_n": int(n_h),
                    "ht_weight": float(w_h),
                    "provider_ht_weight": float(prov_weight),
                }
                records.append(rec)
                sampled_rows.append(rec)

        s_df = pd.DataFrame(sampled_rows)
        balance_check[prov] = {
            "nonempty_population_N": int(prov_N),
            "sample_n": int(len(s_df)),
            "isup_pop_pct": {
                str(k): round(100.0 * float((prov_df["label"] == k).mean()), 2) for k in range(6)
            },
            "isup_sample_pct": {
                str(k): round(100.0 * float((s_df["label"] == k).mean()), 2) for k in range(6)
            },
            "multiphase_pop_pct": round(100.0 * float(prov_df["is_multiphase"].mean()), 2),
            "multiphase_sample_pct": round(100.0 * float(s_df["is_multiphase"].mean()), 2),
        }

    # Verify exact finite-population weight sum
    ht_sum = sum(r["ht_weight"] for r in records)
    assert abs(ht_sum - len(df)) < 1e-9, f"HT weight sum {ht_sum} != {len(df)}"
    assert len(records) == len(empty_df) + 2 * n_per_provider
    assert len({r["slide_id"] for r in records}) == len(records)

    download_cmd = (
        f"mkdir -p {EXTERNAL_TIFF_SCRATCH} && "
        "jq -r '.slide_ids[]' "
        f"{out_path} | "
        f"xargs -P 4 -I {{}} sh -c '"
        f"test -f {EXTERNAL_TIFF_SCRATCH}/{{}}.tiff || "
        f"kaggle competitions download -c prostate-cancer-grade-assessment "
        f"-f train_images/{{}}.tiff -p {EXTERNAL_TIFF_SCRATCH} && "
        f"if [ -f {EXTERNAL_TIFF_SCRATCH}/{{}}.tiff.zip ]; then "
        f"unzip -o -q {EXTERNAL_TIFF_SCRATCH}/{{}}.tiff.zip -d {EXTERNAL_TIFF_SCRATCH} && "
        f"rm -f {EXTERNAL_TIFF_SCRATCH}/{{}}.tiff.zip; fi'"
    )
    run_cmd = (
        f".venv312/bin/python scripts/plan_a/run_panda_native_spotcheck.py "
        f"--tiff-dir {EXTERNAL_TIFF_SCRATCH} "
        f"--slide-ids-json {out_path}"
    )

    payload = {
        "schema_version": "1.0",
        "dataset": "PANDA test_0.csv (n=954; 497 Karolinska, 457 Radboud)",
        "seed": seed,
        "design": {
            "total_selected": len(records),
            "empty_group_rule": "CLAM100_phys_r48 (largest_cc_patches < 100; superset of CLAM100_phys < 92)",
            "empty_group_n": int(len(empty_df)),
            "empty_CLAM100_phys_n": int(df["empty_CLAM100_phys"].sum()),
            "empty_by_provider": {
                "karolinska": int((empty_df["data_provider"] == "karolinska").sum()),
                "radboud": int((empty_df["data_provider"] == "radboud").sum()),
            },
            "control_pool_n": 2 * n_per_provider,
            "control_by_provider": {"karolinska": n_per_provider, "radboud": n_per_provider},
            "control_stratification": "proportional Hamilton allocation over (ISUP 0-5 x is_multiphase) within each provider",
            "ht_weight_sum": round(ht_sum, 6),
        },
        "balance_check": balance_check,
        "download_instructions": {
            "prerequisite": "Place valid Kaggle API token at ~/.kaggle/kaggle.json (chmod 600), accept PANDA competition rules on Kaggle, and install kaggle CLI (pip install kaggle).",
            "external_tiff_dir": EXTERNAL_TIFF_SCRATCH,
            "estimated_total_size_gb": "4.5-5.0",
            "one_liner_download": download_cmd,
            "one_liner_run_spotcheck": run_cmd,
        },
        "strata_summary": strata_summary,
        "slide_ids": [r["slide_id"] for r in records],
        "empty_slide_ids": [r["slide_id"] for r in records if r["stratum_group"] == "empty_CLAM100_phys_r48"],
        "control_slide_ids": [r["slide_id"] for r in records if r["stratum_group"] == "control_nonempty"],
        "slides": records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


# ---------------------------------------------------------------------------
# Step 4: Cross-phase bridging / adjacency sensitivity on all 954 H5 grids
# ---------------------------------------------------------------------------
def _summarize_partition(
    slide_rows: list[dict[str, Any]],
    comp_sizes_list: list[list[int]],
) -> dict[str, Any]:
    n = len(slide_rows)
    n_k = sum(1 for r in slide_rows if r["data_provider"] == "karolinska")
    n_r = sum(1 for r in slide_rows if r["data_provider"] == "radboud")

    n_cc = np.array([len(cs) for cs in comp_sizes_list], dtype=np.int64)
    largest = np.array([cs[0] if cs else 0 for cs in comp_sizes_list], dtype=np.int64)
    totals = np.array([r["n_patches"] for r in slide_rows], dtype=np.int64)
    is_radboud = np.array([r["data_provider"] == "radboud" for r in slide_rows], dtype=bool)
    is_karolinska = ~is_radboud

    rules_out: dict[str, Any] = {}
    for rule_name, thresh in GRID_THRESHOLDS.items():
        empty = largest < thresh
        kept_counts = np.array(
            [sum(c for c in cs if c >= thresh) for cs in comp_sizes_list], dtype=np.int64
        )
        ret_strict = kept_counts / totals
        loss_ge50 = ret_strict <= 0.5
        e_tot = int(empty.sum())
        e_k = int((empty & is_karolinska).sum())
        e_r = int((empty & is_radboud).sum())
        rate_k = e_k / n_k
        rate_r = e_r / n_r
        skew = (rate_r / rate_k) if rate_k > 0 else (float("inf") if rate_r > 0 else None)
        _, fisher_p = stats.fisher_exact([[e_r, n_r - e_r], [e_k, n_k - e_k]], alternative="two-sided")
        rules_out[rule_name] = {
            "threshold_patches": thresh,
            "empty_total": e_tot,
            "empty_pct": round(100.0 * e_tot / n, 4),
            "empty_karolinska": e_k,
            "empty_karolinska_pct": round(100.0 * rate_k, 4),
            "empty_radboud": e_r,
            "empty_radboud_pct": round(100.0 * rate_r, 4),
            "radboud_to_karolinska_skew": round(skew, 3) if (skew is not None and math.isfinite(skew)) else (
                "inf" if skew is not None else None
            ),
            "fisher_exact_p": float(fisher_p),
            "loss_ge50_strict_count": int(loss_ge50.sum()),
            "strict_retained_patch_pct_mean": round(100.0 * float(ret_strict.mean()), 4),
        }

    k1_frac = largest / totals
    return {
        "n_slides": n,
        "mean_n_cc": round(float(n_cc.mean()), 4),
        "median_n_cc": float(np.median(n_cc)),
        "max_n_cc": int(n_cc.max()),
        "multi_cc_count": int((n_cc > 1).sum()),
        "multi_cc_pct": round(100.0 * float((n_cc > 1).mean()), 4),
        "K1_retained_patch_pct_mean": round(100.0 * float(k1_frac.mean()), 4),
        "K1_loss_ge50_count": int((k1_frac <= 0.5).sum()),
        "rules": rules_out,
    }


def run_phase_sensitivity(
    geom_csv: Path = DEFAULT_GEOM_CSV,
    h5_dir: Path = DEFAULT_H5_DIR,
    out_path: Path = DEFAULT_OUT_DIR / "panda_phase_sensitivity.json",
) -> dict[str, Any]:
    t0 = time.time()
    df = pd.read_csv(geom_csv, dtype={"slide_id": str})
    df = df.sort_values("slide_id", kind="mergesort").reset_index(drop=True)
    slide_rows = df.to_dict(orient="records")

    modes = [
        ("same_phase_256", "Strict same-phase 8-CC (|dx|,|dy|<=256 AND identical mod-256 phase; zero cross-phase merge)"),
        ("phase_signature_only", "Pure (x%256, y%256) phase grouping (recovers original CLAM contour IDs even across intra-contour patch gaps)"),
        ("chebyshev_256", "Baseline 8-CC (|dx|,|dy|<=256 px; edge-to-edge gap <= 0 px, merges touching cross-phase tiles)"),
        ("chebyshev_320", "Relaxed bridging (|dx|,|dy|<=320 px; edge gap <= 64 px ~ 32 um, matches CLAM close=4 at 16x)"),
        ("chebyshev_384", "Relaxed bridging (|dx|,|dy|<=384 px; edge gap <= 128 px ~ 64 um, 0.5 patch width)"),
        ("chebyshev_512", "Relaxed bridging (|dx|,|dy|<=512 px; edge gap <= 256 px ~ 128 um, 1 full patch / CLAM close=4 at 64x)"),
        ("chebyshev_768", "Extreme bridging stress test (|dx|,|dy|<=768 px; edge gap <= 512 px ~ 256 um, 2 full patches)"),
        ("whole_slide_bound", "Mathematical lower bound (all patches merged into 1 component; empty iff total n_patches < threshold)"),
    ]
    comp_by_mode: dict[str, list[list[int]]] = {m[0]: [] for m in modes}
    empty26_details: list[dict[str, Any]] = []

    for row in slide_rows:
        sid = str(row["slide_id"])
        with h5py.File(h5_dir / f"{sid}.h5", "r") as handle:
            xy = handle["coords"][0].astype(np.int64, copy=False)

        g_same = chebyshev_components(xy, radius=256, same_phase=True)
        g_phase = phase_signature_components(xy, patch_size=256)
        g_256 = chebyshev_components(xy, radius=256, same_phase=False)
        g_320 = chebyshev_components(xy, radius=320, same_phase=False)
        g_384 = chebyshev_components(xy, radius=384, same_phase=False)
        g_512 = chebyshev_components(xy, radius=512, same_phase=False)
        g_768 = chebyshev_components(xy, radius=768, same_phase=False)

        comp_by_mode["same_phase_256"].append([len(g) for g in g_same])
        comp_by_mode["phase_signature_only"].append([len(g) for g in g_phase])
        comp_by_mode["chebyshev_256"].append([len(g) for g in g_256])
        comp_by_mode["chebyshev_320"].append([len(g) for g in g_320])
        comp_by_mode["chebyshev_384"].append([len(g) for g in g_384])
        comp_by_mode["chebyshev_512"].append([len(g) for g in g_512])
        comp_by_mode["chebyshev_768"].append([len(g) for g in g_768])
        comp_by_mode["whole_slide_bound"].append([len(xy)])

        if len(g_256[0]) < GRID_THRESHOLDS["CLAM100_phys_r48"]:
            gaps = min_intercomponent_gap_px(xy, g_256, patch_size=256)
            mpp = MPP_RADBOUD if row["data_provider"] == "radboud" else MPP_NOMINAL
            empty26_details.append({
                "slide_id": sid,
                "data_provider": row["data_provider"],
                "label": int(row["label"]),
                "n_patches": int(len(xy)),
                "n_mod256_phases": int(row["n_mod256_phases"]),
                "irreducible_lt_92": bool(len(xy) < 92),
                "irreducible_lt_100": bool(len(xy) < 100),
                "cc_sizes_256": [len(g) for g in g_256],
                "largest_by_mode": {
                    "same_phase_256": len(g_same[0]),
                    "phase_signature_only": len(g_phase[0]),
                    "chebyshev_256": len(g_256[0]),
                    "chebyshev_320": len(g_320[0]),
                    "chebyshev_384": len(g_384[0]),
                    "chebyshev_512": len(g_512[0]),
                    "chebyshev_768": len(g_768[0]),
                },
                "min_edge_chebyshev_gap_px": gaps["min_edge_chebyshev_px"],
                "min_edge_euclidean_gap_px": gaps["min_edge_euclidean_px"],
                "min_edge_euclidean_gap_um": (
                    round(gaps["min_edge_euclidean_px"] * mpp, 1)
                    if gaps["min_edge_euclidean_px"] is not None
                    else None
                ),
            })

    summary_by_mode = {}
    for mode_id, desc in modes:
        res = _summarize_partition(slide_rows, comp_by_mode[mode_id])
        res["description"] = desc
        summary_by_mode[mode_id] = res

    # Summarize gap distribution among the multi-component slides in the 26 empty bags
    multi_empty = [d for d in empty26_details if not d["irreducible_lt_100"]]
    multi_gaps_um = [d["min_edge_euclidean_gap_um"] for d in multi_empty if d["min_edge_euclidean_gap_um"] is not None]

    payload = {
        "schema_version": "1.0",
        "dataset": "PANDA test_0.csv (n=954; 497 Karolinska, 457 Radboud)",
        "runtime_seconds": round(time.time() - t0, 2),
        "modes": summary_by_mode,
        "empty_26_structural_decomposition": {
            "total_baseline_empty_CLAM100_phys_r48": len(empty26_details),
            "irreducible_total_patches_lt_92": sum(1 for d in empty26_details if d["irreducible_lt_92"]),
            "irreducible_total_patches_lt_100": sum(1 for d in empty26_details if d["irreducible_lt_100"]),
            "multi_core_total_ge_100_but_largest_lt_100": len(multi_empty),
            "multi_core_min_gap_um_quantiles": {
                "min": round(float(np.min(multi_gaps_um)), 1) if multi_gaps_um else None,
                "p25": round(float(np.quantile(multi_gaps_um, 0.25)), 1) if multi_gaps_um else None,
                "median": round(float(np.median(multi_gaps_um)), 1) if multi_gaps_um else None,
                "p75": round(float(np.quantile(multi_gaps_um, 0.75)), 1) if multi_gaps_um else None,
                "max": round(float(np.max(multi_gaps_um)), 1) if multi_gaps_um else None,
            },
            "slides": empty26_details,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


# ---------------------------------------------------------------------------
# Step 3: Native CLAM segmentTissue cross-validation on raw PANDA .tiff files
# ---------------------------------------------------------------------------
def _import_clam():
    if str(CLAM_DIR) not in sys.path:
        sys.path.insert(0, str(CLAM_DIR))
    from wsi_core.WholeSlideImage import WholeSlideImage  # type: ignore
    from wsi_core.util_classes import isInContourV3_Easy  # type: ignore
    return WholeSlideImage, isInContourV3_Easy


def extract_slide_mpp(wsi_obj: Any, tiff_path: Path, provider: str) -> tuple[float, float, str]:
    """Read real MPP from OpenSlide properties or TIFF resolution tags; fallback to provider nominal."""
    props = wsi_obj.wsi.properties
    mx = props.get("openslide.mpp-x")
    my = props.get("openslide.mpp-y")
    if mx is not None and my is not None:
        try:
            fx, fy = float(mx), float(my)
            if 0.05 < fx < 5.0 and 0.05 < fy < 5.0:
                return fx, fy, "openslide.mpp"
        except ValueError:
            pass

    xr = props.get("tiff.XResolution")
    yr = props.get("tiff.YResolution")
    unit = str(props.get("tiff.ResolutionUnit", "")).strip().lower()
    if xr is not None and yr is not None and unit:
        try:
            fx_r, fy_r = float(xr), float(yr)
            if fx_r > 0 and fy_r > 0:
                scale_um = {"centimeter": 1e4, "cm": 1e4, "inch": 25400.0, "millimeter": 1e3, "mm": 1e3}.get(unit)
                if scale_um is not None:
                    fx, fy = scale_um / fx_r, scale_um / fy_r
                    if 0.05 < fx < 5.0 and 0.05 < fy < 5.0:
                        return fx, fy, f"tiff.Resolution({unit})"
        except ValueError:
            pass

    # Fallback: inspect IFD0 TIFF resolution tags directly via PIL (covers generic TIFFs)
    try:
        from PIL import Image

        with Image.open(tiff_path) as im:
            tags = getattr(im, "tag_v2", None)
            if tags is not None:
                xr_t, yr_t, unit_t = tags.get(282), tags.get(283), tags.get(296)
                scale_um = {2: 25400.0, 3: 1e4}.get(int(unit_t) if unit_t is not None else -1)
                if xr_t and yr_t and scale_um is not None:
                    fx, fy = scale_um / float(xr_t), scale_um / float(yr_t)
                    if 0.05 < fx < 5.0 and 0.05 < fy < 5.0:
                        unit_lbl = "inch" if int(unit_t) == 2 else "centimeter"
                        return fx, fy, f"pil.tiff_tag({unit_lbl})"
    except Exception:
        pass

    nom = MPP_RADBOUD if provider == "radboud" else MPP_KAROLINSKA_NOMINAL
    return nom, nom, "provider_nominal_fallback"


def _run_clam_segment_single(
    wsi_obj: Any,
    coords: np.ndarray,
    patch_size: int,
    a_t: float,
    a_h: float = 16.0,
    max_n_holes: int = 8,
    sthresh: int = 8,
    mthresh: int = 7,
    close: int = 4,
    use_otsu: bool = False,
    k1_only: bool = False,
) -> dict[str, Any]:
    """Run official CLAM WholeSlideImage.segmentTissue and classify H5 patches (strict + fallback)."""
    WholeSlideImage, isInContourV3_Easy = _import_clam()
    seg_level = int(wsi_obj.wsi.get_best_level_for_downsample(64))
    wsi_obj.contours_tissue = []
    wsi_obj.holes_tissue = []
    try:
        wsi_obj.segmentTissue(
            seg_level=seg_level,
            sthresh=sthresh,
            sthresh_up=255,
            mthresh=mthresh,
            close=close,
            use_otsu=use_otsu,
            filter_params={"a_t": a_t, "a_h": a_h, "max_n_holes": max_n_holes},
            ref_patch_size=REF_PATCH_SIZE,
        )
        contours = list(wsi_obj.contours_tissue or [])
        holes_list = list(wsi_obj.holes_tissue or [])
    except (IndexError, ValueError, TypeError):
        # CLAM's segmentTissue fails on np.squeeze(hierarchy, axis=(0,)) when findContours returns None
        contours = []
        holes_list = []

    n = len(coords)
    if not contours:
        return {
            "seg_level": seg_level,
            "n_contours": 0,
            "total_net_area_px2": 0.0,
            "all_contours_net_area_px2": 0.0,
            "largest_net_area_px2": 0.0,
            "strict_mask": np.zeros(n, dtype=bool),
            "strict_empty": True,
            "contours_empty": True,
        }

    net_areas = [
        float(cv2.contourArea(cont) - sum(cv2.contourArea(h) for h in holes))
        for cont, holes in zip(contours, holes_list)
    ]
    all_area_px2 = float(sum(net_areas))
    largest_idx = int(np.argmax(net_areas))
    if k1_only:
        sel_pairs = [(contours[largest_idx], holes_list[largest_idx])]
        sel_area_px2 = net_areas[largest_idx]
    else:
        sel_pairs = list(zip(contours, holes_list))
        sel_area_px2 = all_area_px2

    mask = np.zeros(n, dtype=bool)
    for cont, holes in sel_pairs:
        x0, y0, cw, ch = cv2.boundingRect(cont)
        cand = np.flatnonzero(
            (coords[:, 0] + patch_size >= x0)
            & (coords[:, 0] <= x0 + cw)
            & (coords[:, 1] + patch_size >= y0)
            & (coords[:, 1] <= y0 + ch)
        )
        if len(cand) == 0:
            continue
        checker = isInContourV3_Easy(contour=cont, patch_size=patch_size, center_shift=0.5)
        for idx in cand:
            pt = (int(coords[idx, 0]), int(coords[idx, 1]))
            if WholeSlideImage.isInContours(checker, pt, holes=holes, patch_size=patch_size):
                mask[idx] = True

    return {
        "seg_level": seg_level,
        "n_contours": int(len(contours)),
        "total_net_area_px2": float(sel_area_px2),
        "all_contours_net_area_px2": all_area_px2,
        "largest_net_area_px2": float(net_areas[largest_idx]),
        "strict_mask": mask,
        "strict_empty": bool(not mask.any()),
        "contours_empty": False,
    }


def _jaccard(a: np.ndarray, b: np.ndarray) -> float:
    union = int((a | b).sum())
    return float((a & b).sum() / union) if union > 0 else 1.0


def horvitz_thompson_empty_estimate(
    per_slide: list[dict[str, Any]],
    flag_key: str,
    n_boot: int = BOOT_ITERATIONS,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Unbiased stratified Horvitz-Thompson full-cohort empty-bag estimate + 95% CI.

    Census strata (N_h == n_h, w_h == 1) have zero sampling variance.
    Control strata (N_h > n_h) are evaluated with exact FPC variance, stratified
    bootstrap 95% CI, and exact Clopper-Pearson upper bound when 0 control empties occur.
    """
    strata: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in per_slide:
        strata[rec["sub_stratum"]].append(rec)

    def _subset_estimate(provider_filter: str | None) -> dict[str, Any]:
        rel_strata = {
            k: v for k, v in strata.items()
            if provider_filter is None or v[0]["data_provider"] == provider_filter
        }
        N_tot = sum(v[0]["sub_stratum_N"] for v in rel_strata.values())
        est_count = 0.0
        var_count = 0.0
        census_empty = 0
        census_N = 0
        ctrl_empty = 0
        ctrl_n = 0
        ctrl_N = 0

        for recs in rel_strata.values():
            N_h = recs[0]["sub_stratum_N"]
            n_h = len(recs)
            y = np.array([1.0 if r[flag_key] else 0.0 for r in recs], dtype=np.float64)
            p_h = float(y.mean())
            est_count += N_h * p_h
            if N_h == n_h:
                census_empty += int(y.sum())
                census_N += N_h
            else:
                ctrl_empty += int(y.sum())
                ctrl_n += n_h
                ctrl_N += N_h
                if n_h > 1:
                    s2 = float(y.var(ddof=1))
                    var_count += (N_h ** 2) * (1.0 - n_h / N_h) * (s2 / n_h)

        # Stratified bootstrap (resampling non-census strata; census strata fixed)
        rng = np.random.default_rng(seed)
        boot_totals = np.full(n_boot, float(census_empty), dtype=np.float64)
        for recs in rel_strata.values():
            N_h = recs[0]["sub_stratum_N"]
            n_h = len(recs)
            if N_h == n_h:
                continue
            y = np.array([1.0 if r[flag_key] else 0.0 for r in recs], dtype=np.float64)
            k_pos = int(y.sum())
            if k_pos > 0:
                draws = rng.binomial(n_h, k_pos / n_h, size=n_boot)
                boot_totals += (N_h / n_h) * draws
        boot_rates = boot_totals / N_tot
        boot_lo, boot_hi = np.quantile(boot_rates, [0.025, 0.975])

        # Exact Clopper-Pearson 95% CI on pooled control rate (valid even when ctrl_empty == 0)
        if ctrl_n > 0:
            cp_lo_ctrl = float(stats.beta.ppf(0.025, ctrl_empty, ctrl_n - ctrl_empty + 1)) if ctrl_empty > 0 else 0.0
            cp_hi_ctrl = float(stats.beta.ppf(0.975, ctrl_empty + 1, ctrl_n - ctrl_empty)) if ctrl_empty < ctrl_n else 1.0
            exact_rate_lo = (census_empty + ctrl_N * cp_lo_ctrl) / N_tot
            exact_rate_hi = (census_empty + ctrl_N * cp_hi_ctrl) / N_tot
        else:
            exact_rate_lo = exact_rate_hi = census_empty / N_tot

        return {
            "population_N": int(N_tot),
            "census_empty_count": int(census_empty),
            "census_N": int(census_N),
            "control_empty_count": int(ctrl_empty),
            "control_sample_n": int(ctrl_n),
            "control_population_N": int(ctrl_N),
            "ht_empty_count": round(est_count, 3),
            "ht_empty_rate_pct": round(100.0 * est_count / N_tot, 4),
            "fpc_se_pct": round(100.0 * math.sqrt(var_count) / N_tot, 4),
            "boot_ci95_pct": [round(100.0 * float(boot_lo), 4), round(100.0 * float(boot_hi), 4)],
            "exact_cp_bounds_pct": [round(100.0 * exact_rate_lo, 4), round(100.0 * exact_rate_hi, 4)],
        }

    overall = _subset_estimate(None)
    kar = _subset_estimate("karolinska")
    rad = _subset_estimate("radboud")
    skew = (
        round(rad["ht_empty_rate_pct"] / kar["ht_empty_rate_pct"], 3)
        if kar["ht_empty_rate_pct"] > 0
        else ("inf" if rad["ht_empty_rate_pct"] > 0 else None)
    )
    return {
        "overall": overall,
        "karolinska": kar,
        "radboud": rad,
        "radboud_to_karolinska_skew": skew,
    }


def run_native_clam_spotcheck(
    tiff_dir: Path,
    slide_ids_json: Path = DEFAULT_OUT_DIR / "panda_spotcheck_slide_ids.json",
    h5_dir: Path = DEFAULT_H5_DIR,
    out_path: Path = DEFAULT_OUT_DIR / "panda_native_clam_spotcheck.json",
    sthresh: int = 8,
    use_otsu: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    WholeSlideImage, _ = _import_clam()
    manifest = json.loads(slide_ids_json.read_text())
    slides = manifest["slides"]

    missing = []
    tiff_map: dict[str, Path] = {}
    for rec in slides:
        sid = rec["slide_id"]
        cand_tiff = tiff_dir / f"{sid}.tiff"
        cand_tif = tiff_dir / f"{sid}.tif"
        if cand_tiff.exists():
            tiff_map[sid] = cand_tiff
        elif cand_tif.exists():
            tiff_map[sid] = cand_tif
        else:
            missing.append(sid)
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)}/{len(slides)} PANDA .tiff slides in {tiff_dir} "
            f"(first 5: {missing[:5]})"
        )

    per_slide: list[dict[str, Any]] = []
    for idx, rec in enumerate(slides):
        sid = rec["slide_id"]
        prov = rec["data_provider"]
        with h5py.File(h5_dir / f"{sid}.h5", "r") as handle:
            coords = handle["coords"][0].astype(np.int64, copy=False)
            patch_size = int(handle["coords"].attrs.get("patch_size", PANDA_PATCH_PX))
        n = len(coords)

        # Grid 8-CC baseline masks on the exact H5 coords
        g_cc = chebyshev_components(coords, radius=patch_size, same_phase=False, patch_size=patch_size)
        grid_masks: dict[str, np.ndarray] = {}
        for rname, thresh in (
            ("CLAM100_phys", GRID_THRESHOLDS["CLAM100_phys"]),
            ("CLAM100_phys_r48", GRID_THRESHOLDS["CLAM100_phys_r48"]),
            ("CLAM100_pixel", GRID_THRESHOLDS["CLAM100_pixel"]),
            ("A050", GRID_THRESHOLDS["A050"]),
        ):
            m = np.zeros(n, dtype=bool)
            for grp in g_cc:
                if len(grp) >= thresh:
                    m[grp] = True
            grid_masks[rname] = m
        m_k1 = np.zeros(n, dtype=bool)
        if g_cc:
            m_k1[g_cc[0]] = True
        grid_masks["K1"] = m_k1

        # Native CLAM segmentTissue on raw .tiff
        wsi = WholeSlideImage(str(tiff_map[sid]))
        mpp_x, mpp_y, mpp_source = extract_slide_mpp(wsi, tiff_map[sid], prov)
        px_area_mm2 = (mpp_x * 1e-3) * (mpp_y * 1e-3)
        a_t_150_real = 1.50 / (px_area_mm2 * (REF_PATCH_SIZE ** 2))
        a_t_050_real = 0.50 / (px_area_mm2 * (REF_PATCH_SIZE ** 2))

        nat_phys = _run_clam_segment_single(
            wsi, coords, patch_size, a_t=a_t_150_real, sthresh=sthresh, use_otsu=use_otsu
        )
        nat_pixel = _run_clam_segment_single(
            wsi, coords, patch_size, a_t=100.0, sthresh=sthresh, use_otsu=use_otsu
        )
        nat_a050 = _run_clam_segment_single(
            wsi, coords, patch_size, a_t=a_t_050_real, sthresh=sthresh, use_otsu=use_otsu
        )
        nat_k1 = _run_clam_segment_single(
            wsi, coords, patch_size, a_t=0.0, sthresh=sthresh, use_otsu=use_otsu, k1_only=True
        )
        wsi.wsi.close()

        grid_area_mm2 = n * (patch_size ** 2) * px_area_mm2
        row_out = {
            **rec,
            "mpp_x": round(mpp_x, 5),
            "mpp_y": round(mpp_y, 5),
            "mpp_source": mpp_source,
            "seg_level": nat_phys["seg_level"],
            "a_t_150_real": round(a_t_150_real, 4),
            "a_t_050_real": round(a_t_050_real, 4),
            "grid_area_mm2_real_mpp": round(grid_area_mm2, 4),
            "native_all_area_mm2": round(nat_k1["all_contours_net_area_px2"] * px_area_mm2, 4),
            "native_k1_area_mm2": round(nat_k1["largest_net_area_px2"] * px_area_mm2, 4),
            "native_phys_area_mm2": round(nat_phys["total_net_area_px2"] * px_area_mm2, 4),
            "native_a050_area_mm2": round(nat_a050["total_net_area_px2"] * px_area_mm2, 4),
            "native_phys_n_contours": nat_phys["n_contours"],
            "native_pixel_n_contours": nat_pixel["n_contours"],
            "native_a050_n_contours": nat_a050["n_contours"],
            "native_k1_n_contours_all": nat_k1["n_contours"],
            "native_phys_empty": bool(nat_phys["strict_empty"]),
            "native_pixel_empty": bool(nat_pixel["strict_empty"]),
            "native_a050_empty": bool(nat_a050["strict_empty"]),
            "native_k1_empty": bool(nat_k1["strict_empty"]),
            "grid_phys_empty": bool(not grid_masks["CLAM100_phys"].any()),
            "grid_phys_r48_empty": bool(not grid_masks["CLAM100_phys_r48"].any()),
            "grid_pixel_empty": bool(not grid_masks["CLAM100_pixel"].any()),
            "grid_a050_empty": bool(not grid_masks["A050"].any()),
            "native_phys_kept_frac": round(float(nat_phys["strict_mask"].mean()), 5),
            "grid_phys_kept_frac": round(float(grid_masks["CLAM100_phys"].mean()), 5),
            "grid_phys_r48_kept_frac": round(float(grid_masks["CLAM100_phys_r48"].mean()), 5),
            "native_pixel_kept_frac": round(float(nat_pixel["strict_mask"].mean()), 5),
            "grid_pixel_kept_frac": round(float(grid_masks["CLAM100_pixel"].mean()), 5),
            "native_a050_kept_frac": round(float(nat_a050["strict_mask"].mean()), 5),
            "grid_a050_kept_frac": round(float(grid_masks["A050"].mean()), 5),
            "native_k1_kept_frac": round(float(nat_k1["strict_mask"].mean()), 5),
            "grid_k1_kept_frac": round(float(grid_masks["K1"].mean()), 5),
            "jaccard_phys_vs_grid92": round(_jaccard(nat_phys["strict_mask"], grid_masks["CLAM100_phys"]), 5),
            "jaccard_phys_vs_grid100": round(_jaccard(nat_phys["strict_mask"], grid_masks["CLAM100_phys_r48"]), 5),
            "jaccard_pixel": round(_jaccard(nat_pixel["strict_mask"], grid_masks["CLAM100_pixel"]), 5),
            "jaccard_a050": round(_jaccard(nat_a050["strict_mask"], grid_masks["A050"]), 5),
            "jaccard_k1": round(_jaccard(nat_k1["strict_mask"], grid_masks["K1"]), 5),
        }
        per_slide.append(row_out)
        if (idx + 1) % 25 == 0 or (idx + 1) == len(slides):
            print(f"native CLAM PANDA spot-check: {idx + 1}/{len(slides)} slides", flush=True)

    ps_df = pd.DataFrame(per_slide)
    emp26 = ps_df[ps_df["stratum_group"] == "empty_CLAM100_phys_r48"]
    emp20 = ps_df[ps_df["grid_phys_empty"]]
    ctrl = ps_df[ps_df["stratum_group"] == "control_nonempty"]

    def _agreement(grid_col: str, nat_col: str) -> dict[str, Any]:
        g = ps_df[grid_col].to_numpy(dtype=bool)
        na = ps_df[nat_col].to_numpy(dtype=bool)
        tp = int((g & na).sum())
        fp = int((g & ~na).sum())
        fn = int((~g & na).sum())
        tn = int((~g & ~na).sum())
        return {
            "tp_both_empty": tp,
            "fp_grid_empty_native_nonempty": fp,
            "fn_grid_nonempty_native_empty": fn,
            "tn_both_nonempty": tn,
            "grid_empty_confirmed_rate": round(tp / (tp + fp), 4) if (tp + fp) > 0 else None,
            "grid_empty_false_positive_rate": round(fp / (tp + fp), 4) if (tp + fp) > 0 else None,
            "control_empty_count": int(ctrl[nat_col].sum()),
            "control_empty_karolinska": int(ctrl[ctrl["data_provider"] == "karolinska"][nat_col].sum()),
            "control_empty_radboud": int(ctrl[ctrl["data_provider"] == "radboud"][nat_col].sum()),
        }

    def _jacc_stats(col: str) -> dict[str, float]:
        v = ps_df[col].to_numpy(dtype=np.float64)
        return {
            "mean": round(float(v.mean()), 4),
            "median": round(float(np.median(v)), 4),
            "iqr_25": round(float(np.quantile(v, 0.25)), 4),
            "iqr_75": round(float(np.quantile(v, 0.75)), 4),
        }

    # Contour area vs grid area correlation on non-empty K1 / A050
    area_corr_k1 = stats.pearsonr(
        ps_df["native_k1_area_mm2"],
        ps_df["grid_area_mm2_real_mpp"] * ps_df["grid_k1_kept_frac"],
    )
    area_spearman_k1 = stats.spearmanr(
        ps_df["native_k1_area_mm2"],
        ps_df["grid_area_mm2_real_mpp"] * ps_df["grid_k1_kept_frac"],
    )

    payload = {
        "schema_version": "1.0",
        "runtime_seconds": round(time.time() - t0, 2),
        "n_slides_evaluated": len(per_slide),
        "clam_params": {
            "sthresh": sthresh,
            "mthresh": 7,
            "close": 4,
            "use_otsu": use_otsu,
            "a_h": 16,
            "max_n_holes": 8,
            "ref_patch_size": REF_PATCH_SIZE,
            "contour_fn": "isInContourV3_Easy(center_shift=0.5)",
        },
        "mpp_sources": ps_df["mpp_source"].value_counts().to_dict(),
        "empty_bag_cross_check": {
            "native_phys_vs_grid_CLAM100_phys_r48_26": _agreement("grid_phys_r48_empty", "native_phys_empty"),
            "native_phys_vs_grid_CLAM100_phys_20": _agreement("grid_phys_empty", "native_phys_empty"),
            "native_pixel_vs_grid_CLAM100_pixel": _agreement("grid_pixel_empty", "native_pixel_empty"),
            "native_a050_vs_grid_A050": _agreement("grid_a050_empty", "native_a050_empty"),
            "empty26_native_phys_empty_count": int(emp26["native_phys_empty"].sum()),
            "empty20_native_phys_empty_count": int(emp20["native_phys_empty"].sum()),
            "control100_native_phys_empty_count": int(ctrl["native_phys_empty"].sum()),
        },
        "full_testset_unbiased_ht_estimates": {
            "native_CLAM100_phys": horvitz_thompson_empty_estimate(per_slide, "native_phys_empty"),
            "native_CLAM100_pixel": horvitz_thompson_empty_estimate(per_slide, "native_pixel_empty"),
            "native_A050": horvitz_thompson_empty_estimate(per_slide, "native_a050_empty"),
        },
        "patch_retention_and_jaccard": {
            "CLAM100_phys_vs_grid92": {
                "native_kept_frac_mean": round(float(ps_df["native_phys_kept_frac"].mean()), 4),
                "grid_kept_frac_mean": round(float(ps_df["grid_phys_kept_frac"].mean()), 4),
                "jaccard": _jacc_stats("jaccard_phys_vs_grid92"),
            },
            "CLAM100_phys_vs_grid100": {
                "native_kept_frac_mean": round(float(ps_df["native_phys_kept_frac"].mean()), 4),
                "grid_kept_frac_mean": round(float(ps_df["grid_phys_r48_kept_frac"].mean()), 4),
                "jaccard": _jacc_stats("jaccard_phys_vs_grid100"),
            },
            "CLAM100_pixel": {
                "native_kept_frac_mean": round(float(ps_df["native_pixel_kept_frac"].mean()), 4),
                "grid_kept_frac_mean": round(float(ps_df["grid_pixel_kept_frac"].mean()), 4),
                "jaccard": _jacc_stats("jaccard_pixel"),
            },
            "A050": {
                "native_kept_frac_mean": round(float(ps_df["native_a050_kept_frac"].mean()), 4),
                "grid_kept_frac_mean": round(float(ps_df["grid_a050_kept_frac"].mean()), 4),
                "jaccard": _jacc_stats("jaccard_a050"),
            },
            "K1": {
                "native_kept_frac_mean": round(float(ps_df["native_k1_kept_frac"].mean()), 4),
                "grid_kept_frac_mean": round(float(ps_df["grid_k1_kept_frac"].mean()), 4),
                "jaccard": _jacc_stats("jaccard_k1"),
            },
            "k1_contour_vs_grid_area_pearson_r": round(float(area_corr_k1.statistic), 4)
            if math.isfinite(float(area_corr_k1.statistic)) else None,
            "k1_contour_vs_grid_area_spearman_rho": round(float(area_spearman_k1.statistic), 4)
            if math.isfinite(float(area_spearman_k1.statistic)) else None,
        },
        "per_slide": per_slide,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


# ---------------------------------------------------------------------------
# End-to-end synthetic self-test (verifies CLAM + OpenSlide + HT math)
# ---------------------------------------------------------------------------
def run_self_test() -> None:
    from PIL import Image

    with tempfile.TemporaryDirectory(prefix="panda_spotcheck_test_") as td:
        tmp = Path(td)
        tiff_dir = tmp / "tiffs"
        h5_dir = tmp / "h5"
        tiff_dir.mkdir()
        h5_dir.mkdir()

        # Synthetic 4096x4096 images (at 0.50 mpp: 1 patch = 256px = 0.016384 mm^2)
        # small_1: 1280x1280 tissue = 25 patches = 0.41 mm^2 (<0.50 and <1.50 mm^2 -> empty for phys & A050)
        # large_1: 3072x3072 tissue = 144 patches = 2.36 mm^2 (>1.50 mm^2, <6.55 mm^2 -> kept by phys, emptied by pixel!)
        specs = [
            ("syn_small_rad", "radboud", "empty_CLAM100_phys_r48", "empty_radboud", 1, 1, 1.0, [(512, 512, 1280, 1280)]),
            ("syn_large_kar", "karolinska", "control_nonempty", "control_karolinska_isup0_mp0", 10, 1, 10.0, [(512, 512, 3072, 3072)]),
            ("syn_large_rad", "radboud", "control_nonempty", "control_radboud_isup0_mp0", 10, 1, 10.0, [(512, 512, 3072, 3072)]),
        ]
        slides = []
        for sid, prov, grp, sub, N_h, n_h, w_h, boxes in specs:
            img = np.full((4096, 4096, 3), 245, dtype=np.uint8)
            coords = []
            for x0, y0, w, h in boxes:
                # Pink-purple H&E-like tissue (high HSV saturation)
                img[y0 : y0 + h, x0 : x0 + w] = np.array([180, 70, 160], dtype=np.uint8)
                for x in range(x0, x0 + w, 256):
                    for y in range(y0, y0 + h, 256):
                        coords.append([x, y])
            # Save TIFF with 20000 px/cm = 0.50 um/px resolution tag
            pil_img = Image.fromarray(img)
            pil_img.save(
                tiff_dir / f"{sid}.tiff",
                format="TIFF",
                tiffinfo={296: 3, 282: 20000.0, 283: 20000.0},
            )
            with h5py.File(h5_dir / f"{sid}.h5", "w") as hf:
                ds = hf.create_dataset("coords", data=np.asarray(coords, dtype=np.int64)[None, :, :])
                ds.attrs["patch_size"] = 256
            slides.append({
                "slide_id": sid,
                "kaggle_file": f"train_images/{sid}.tiff",
                "data_provider": prov,
                "label": 0,
                "is_multiphase": 0,
                "n_patches": len(coords),
                "n_cc": len(boxes),
                "largest_cc_patches": len(coords),
                "n_mod256_phases": 1,
                "empty_CLAM100_phys": len(coords) < 92,
                "empty_CLAM100_phys_r48": len(coords) < 100,
                "stratum_group": grp,
                "sub_stratum": sub,
                "sub_stratum_N": N_h,
                "sub_stratum_n": n_h,
                "ht_weight": w_h,
                "provider_ht_weight": w_h,
            })

        manifest_path = tmp / "manifest.json"
        manifest_path.write_text(json.dumps({"slides": slides}))
        out_path = tmp / "spotcheck.json"
        res = run_native_clam_spotcheck(
            tiff_dir=tiff_dir, slide_ids_json=manifest_path, h5_dir=h5_dir, out_path=out_path
        )
        by_id = {r["slide_id"]: r for r in res["per_slide"]}
        assert by_id["syn_small_rad"]["mpp_source"] in ("tiff.Resolution(centimeter)", "pil.tiff_tag(centimeter)")
        assert abs(by_id["syn_small_rad"]["mpp_x"] - 0.50) < 1e-4
        assert by_id["syn_small_rad"]["native_phys_empty"] is True
        assert by_id["syn_small_rad"]["native_a050_empty"] is True
        assert by_id["syn_large_kar"]["native_phys_empty"] is False
        assert by_id["syn_large_kar"]["native_pixel_empty"] is True  # 144p < 401p!
        assert by_id["syn_large_kar"]["jaccard_phys_vs_grid92"] > 0.95
        assert res["full_testset_unbiased_ht_estimates"]["native_CLAM100_phys"]["overall"]["ht_empty_count"] == 1.0
        assert res["full_testset_unbiased_ht_estimates"]["native_CLAM100_pixel"]["overall"]["ht_empty_count"] == 21.0
        print("SELF-TEST PASSED: native CLAM segmentTissue, MPP extraction, Jaccard, and HT estimator verified.")


def main() -> None:
    parser = argparse.ArgumentParser(description="PANDA 126-slide native CLAM spot-check & phase sensitivity")
    parser.add_argument("--build-manifest", action="store_true", help="Generate panda_spotcheck_slide_ids.json")
    parser.add_argument("--phase-sensitivity", action="store_true", help="Generate panda_phase_sensitivity.json")
    parser.add_argument("--tiff-dir", type=Path, default=None, help="Directory with 126 raw PANDA .tiff slides")
    parser.add_argument("--slide-ids-json", type=Path, default=DEFAULT_OUT_DIR / "panda_spotcheck_slide_ids.json")
    parser.add_argument("--geom-csv", type=Path, default=DEFAULT_GEOM_CSV)
    parser.add_argument("--h5-dir", type=Path, default=DEFAULT_H5_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--sthresh", type=int, default=8)
    parser.add_argument("--use-otsu", action="store_true")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic TIFF end-to-end self-test")
    args = parser.parse_args()

    if not any([args.build_manifest, args.phase_sensitivity, args.tiff_dir is not None, args.self_test]):
        parser.error("Specify at least one of --build-manifest, --phase-sensitivity, --tiff-dir, or --self-test")

    if args.self_test:
        run_self_test()
    if args.build_manifest:
        m = build_spotcheck_manifest(
            geom_csv=args.geom_csv,
            out_path=args.out_dir / "panda_spotcheck_slide_ids.json",
        )
        print(
            f"Built manifest: {m['design']['total_selected']} slides "
            f"({m['design']['empty_group_n']} empty + {m['design']['control_pool_n']} controls) "
            f"-> {args.out_dir / 'panda_spotcheck_slide_ids.json'}"
        )
    if args.phase_sensitivity:
        ps = run_phase_sensitivity(
            geom_csv=args.geom_csv,
            h5_dir=args.h5_dir,
            out_path=args.out_dir / "panda_phase_sensitivity.json",
        )
        print(f"Phase sensitivity completed in {ps['runtime_seconds']}s -> {args.out_dir / 'panda_phase_sensitivity.json'}")
    if args.tiff_dir is not None:
        res = run_native_clam_spotcheck(
            tiff_dir=args.tiff_dir,
            slide_ids_json=args.slide_ids_json,
            h5_dir=args.h5_dir,
            out_path=args.out_dir / "panda_native_clam_spotcheck.json",
            sthresh=args.sthresh,
            use_otsu=args.use_otsu,
        )
        print(
            f"Native CLAM spot-check completed on {res['n_slides_evaluated']} slides in {res['runtime_seconds']}s "
            f"-> {args.out_dir / 'panda_native_clam_spotcheck.json'}"
        )


if __name__ == "__main__":
    main()
