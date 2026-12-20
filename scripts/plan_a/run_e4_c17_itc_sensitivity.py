#!/usr/bin/env python3
"""E4 Debt 2: CAMELYON17 clinical AJCC sensitivity analysis excluding/reclassifying 36 ITC (pN0(i+)) slides.

Evaluates ALL existing C17 LOCO per-slide prediction records across:
  - ABMIL Reference (full), Matched (full & 128-budget), K1, CLAM100,
    cap-512 (1-draw, 10-draw mean / max / noisy-OR), cap-1000, cap-2048,
    Patho-Bench train-2048 (infer full & infer 2048), M2 dyn-512 (infer full & infer 512),
    k-center 512, stratified 512, topk 512
  - TransMIL (full, CLAM100, K1, cap-512 1-draw & 10-draw mean/max/OR, cap-2048, k-center 512)
  - DSMIL (full, CLAM100, K1, cap-512 1-draw & 10-draw mean/max/OR, cap-2048, k-center 512)

Computes 4 clinical cohorts using the unified ``bagshift.stats`` module (5-center LOCO mean
with within-center patient-cluster bootstrap 95% CI & centered-null Holm-Bonferroni p-values):
  1. Original (500 slides: 182 pos [87 Macro + 59 Micro + 36 ITC] vs 318 Normal)
  2. Regime A — Exclude 36 ITC (464 slides: 146 pos [87 Macro + 59 Micro] vs 318 Normal)
  3. Regime B — AJCC Clinical Positive (500 slides: 146 pos [87 Macro + 59 Micro] vs 354 neg [318 Normal + 36 ITC])
  4. Subgroup sensitivities: Macro-only (87), Micro-only (59), ITC-only (36), Normal specificity (318).

Outputs: artifacts/results/plan_a/theory_and_debt/c17_itc_sensitivity.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MAIN_REPO = Path(os.environ.get("BAGSHIFT_REPO_ROOT", str(ROOT)))
sys.path.insert(0, str(ROOT / "src"))

from bagshift.stats import paired_metric_bootstrap  # noqa: E402
from bagshift.theory import noisy_or_aggregate  # noqa: E402

SEEDS = (3407, 2027, 17, 101, 911)


def load_c17_slides_meta() -> pd.DataFrame:
    df = pd.read_csv(
        Path(os.environ.get("BAGSHIFT_DATA_ROOT", "./data")) / "CAMELYON17/features_bagshift/splits/all.csv",
        dtype={"slide_id": str, "patient": str},
    )
    df["stage"] = df["stage"].astype(str).str.lower()
    df["center"] = df["center"].astype(int)
    df["label"] = df["label"].astype(int)
    return df.sort_values("slide_id").reset_index(drop=True)


def pivot_cells(df: pd.DataFrame, slide_order: list[str]) -> np.ndarray:
    """Return [K, N] array of probabilities aligned to slide_order."""
    piv = df.pivot(index=["seed", "draw"], columns="slide_id", values="probability")[slide_order]
    assert not piv.isna().any().any(), "Missing slide predictions in pivot"
    return piv.to_numpy(dtype=float)


def aggregate_10draw(df: pd.DataFrame, slide_order: list[str]) -> dict[str, np.ndarray]:
    """Return dict with 1draw [50, N], mean10 [5, N], max10 [5, N], or10 [5, N]."""
    piv = df.pivot(index=["seed", "draw"], columns="slide_id", values="probability")[slide_order]
    assert not piv.isna().any().any()
    seeds = sorted(piv.index.get_level_values("seed").unique())
    arr_sdn = np.stack([piv.loc[s].to_numpy(dtype=float) for s in seeds], axis=0)  # [S, D, N]
    return {
        "1draw": arr_sdn.reshape(-1, arr_sdn.shape[-1]),
        "mean10": arr_sdn.mean(axis=1),
        "max10": arr_sdn.max(axis=1),
        "or10": noisy_or_aggregate(arr_sdn, axis=1),
    }


def load_matched_full_and_dispersed(slide_order: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Load C17 LOCO Matched ABMIL full & dispersed-128 probabilities from coverage records."""
    res_dir = MAIN_REPO / "artifacts/results/camelyon17_loco"
    pos_map = {sid: i for i, sid in enumerate(slide_order)}
    n = len(slide_order)
    full_mat = np.full((len(SEEDS), n), np.nan, dtype=float)
    disp_mat = np.full((len(SEEDS), 10, n), np.nan, dtype=float)
    for si, seed in enumerate(SEEDS):
        for c in range(5):
            path = res_dir / f"camelyon16_c17_center{c}_matched_s{seed}_coverage_records.json"
            payload = json.loads(path.read_text())["cohorts"]["test"]
            for s in payload["slides"]:
                idx = pos_map[s["slide_id"]]
                lg = s["full_logits"]
                full_mat[si, idx] = 1.0 / (1.0 + np.exp(lg[0] - lg[1]))
            for r in payload["records"]:
                if r["policy"] == "dispersed":
                    idx = pos_map[r["slide_id"]]
                    lg = r["logits"]
                    disp_mat[si, int(r["draw"]), idx] = 1.0 / (1.0 + np.exp(lg[0] - lg[1]))
    assert not np.isnan(full_mat).any(), "Missing matched full records"
    assert not np.isnan(disp_mat).any(), "Missing matched dispersed records"
    return full_mat, disp_mat.reshape(-1, n)


def collect_all_c17_cells(slides: pd.DataFrame) -> dict[str, np.ndarray]:
    slide_order = slides["slide_id"].tolist()
    cells: dict[str, np.ndarray] = {}

    # 1. P0 (full, K1) & P0b (CLAM100)
    p0 = pd.concat(
        [
            pd.read_csv(
                MAIN_REPO / f"artifacts/results/frontend_shift_pilot/p0_records/c17_center{c}.csv",
                dtype={"slide_id": str, "patient": str},
            )
            for c in range(5)
        ],
        ignore_index=True,
    )
    p0b = pd.concat(
        [
            pd.read_csv(
                MAIN_REPO / f"artifacts/results/frontend_shift_pilot/p0b_records/c17_center{c}.csv",
                dtype={"slide_id": str, "patient": str},
            )
            for c in range(5)
        ],
        ignore_index=True,
    )
    cells["abmil_ref_full"] = pivot_cells(p0[(p0.variant == "full") & (~p0.control)], slide_order)
    cells["abmil_ref_K1"] = pivot_cells(p0[(p0.variant == "K1") & (~p0.control)], slide_order)
    cells["abmil_ref_CLAM100"] = pivot_cells(p0b[(p0b.variant == "CLAM100") & (~p0b.control)], slide_order)

    # 2. Matched ABMIL
    matched_full, matched_disp128 = load_matched_full_and_dispersed(slide_order)
    cells["abmil_matched_full"] = matched_full
    cells["abmil_matched_cap128"] = matched_disp128

    # 3. P1 trainfull (cap512 1-draw & 10-draw mean/max/OR, cap128)
    p1_full = pd.concat(
        [
            pd.read_csv(
                MAIN_REPO / f"artifacts/results/frontend_shift_pilot/p1_records/c17_center{c}_trainfull.csv",
                dtype={"slide_id": str, "patient": str},
            )
            for c in range(5)
        ],
        ignore_index=True,
    )
    cap512_agg = aggregate_10draw(p1_full[(p1_full.variant == "cap512") & (~p1_full.control)], slide_order)
    cells["abmil_ref_cap512"] = cap512_agg["1draw"]
    cells["abmil_ref_cap512_10draw_mean"] = cap512_agg["mean10"]
    cells["abmil_ref_cap512_10draw_max"] = cap512_agg["max10"]
    cells["abmil_ref_cap512_10draw_or"] = cap512_agg["or10"]
    cells["abmil_ref_cap128"] = pivot_cells(p1_full[(p1_full.variant == "cap128") & (~p1_full.control)], slide_order)

    # 4. Caps 1000 & 2048
    caps = pd.concat(
        [
            pd.read_csv(
                MAIN_REPO / f"artifacts/results/round6/caps/p1_c17_loco{c}_caps1k2k.csv",
                dtype={"slide_id": str, "patient": str},
            )
            for c in range(5)
        ],
        ignore_index=True,
    )
    cells["abmil_ref_cap1000"] = pivot_cells(caps[(caps.variant == "cap1000") & (~caps.control)], slide_order)
    cells["abmil_ref_cap2048"] = pivot_cells(caps[(caps.variant == "cap2048") & (~caps.control)], slide_order)

    # 5. Patho-Bench train2048 (infer full & infer cap2048)
    pb = pd.concat(
        [
            pd.read_csv(
                MAIN_REPO / f"artifacts/results/round6/pb/p1_c17_loco{c}_train2048.csv",
                dtype={"slide_id": str, "patient": str},
            )
            for c in range(5)
        ],
        ignore_index=True,
    )
    cells["abmil_pb2048_infer_full"] = pivot_cells(pb[(pb.variant == "full") & (~pb.control)], slide_order)
    cells["abmil_pb2048_infer_2048"] = pivot_cells(pb[(pb.variant == "cap2048") & (~pb.control)], slide_order)

    # 6. M2 dyn-512 (infer full & infer cap512)
    dyn = pd.concat(
        [
            pd.read_csv(
                MAIN_REPO / f"artifacts/results/frontend_shift_c/p0c_test_records/c17_center{c}_traincap512_dyn.csv",
                dtype={"slide_id": str, "patient": str},
            )
            for c in range(5)
        ],
        ignore_index=True,
    )
    cells["abmil_dyn512_infer_full"] = pivot_cells(dyn[(dyn.variant == "full") & (~dyn.control)], slide_order)
    cells["abmil_dyn512_infer_512"] = pivot_cells(dyn[(dyn.variant == "cap512") & (~dyn.control)], slide_order)

    # 7. Mitigation k-center 512 & stratified 512
    mit = pd.concat(
        [
            pd.read_csv(
                MAIN_REPO / f"artifacts/results/frontend_shift_c/p0d_records/c17_center{c}.csv",
                dtype={"slide_id": str, "patient": str},
            )
            for c in range(5)
        ],
        ignore_index=True,
    )
    cells["abmil_ref_kcenter512"] = pivot_cells(mit[mit.variant == "cap512_kcenter"], slide_order)
    cells["abmil_ref_strat512"] = pivot_cells(mit[mit.variant == "cap512_stratified"], slide_order)

    # 8. TransMIL & DSMIL (Round 6 medima_arch)
    for arch in ("transmil", "dsmil"):
        adf = pd.concat(
            [
                pd.read_csv(
                    MAIN_REPO / f"artifacts/results/medima_arch/camelyon17_loco{c}_{arch}.csv.gz",
                    dtype={"slide_id": str, "patient": str},
                )
                for c in range(5)
            ],
            ignore_index=True,
        )
        cells[f"{arch}_full"] = pivot_cells(adf[adf.policy == "full"], slide_order)
        cells[f"{arch}_CLAM100"] = pivot_cells(adf[adf.policy == "CLAM100"], slide_order)
        cells[f"{arch}_K1"] = pivot_cells(adf[adf.policy == "K1"], slide_order)
        a512 = aggregate_10draw(adf[adf.policy == "512"], slide_order)
        cells[f"{arch}_cap512"] = a512["1draw"]
        cells[f"{arch}_cap512_10draw_mean"] = a512["mean10"]
        cells[f"{arch}_cap512_10draw_max"] = a512["max10"]
        cells[f"{arch}_cap512_10draw_or"] = a512["or10"]
        cells[f"{arch}_cap2048"] = pivot_cells(adf[adf.policy == "2048"], slide_order)
        cells[f"{arch}_kcenter512"] = pivot_cells(adf[adf.policy == "kcenter"], slide_order)

    return cells


def subgroup_stats(cells: dict[str, np.ndarray], slides: pd.DataFrame) -> dict:
    """Compute exact Macro (87), Micro (59), ITC (36) sensitivities and Normal (318) specificity."""
    stages = slides["stage"].to_numpy()
    out = {}
    for name, arr in cells.items():
        row = {}
        for st in ("macro", "micro", "itc", "negative"):
            m = stages == st
            sub = arr[:, m]
            if st == "negative":
                row["normal_spec"] = float(100.0 * (sub < 0.5).mean())
                row["normal_fpr"] = float(100.0 * (sub >= 0.5).mean())
                row["normal_mean_prob"] = float(sub.mean())
            else:
                row[f"{st}_sens"] = float(100.0 * (sub >= 0.5).mean())
                row[f"{st}_mean_prob"] = float(sub.mean())
        out[name] = row
    return out


def build_contrasts() -> list[dict]:
    items = [
        ("abmil_matched_full", "abmil_ref_full"),
        ("abmil_ref_CLAM100", "abmil_ref_full"),
        ("abmil_ref_K1", "abmil_ref_full"),
        ("abmil_ref_cap512", "abmil_ref_full"),
        ("abmil_ref_cap1000", "abmil_ref_full"),
        ("abmil_ref_cap2048", "abmil_ref_full"),
        ("abmil_ref_cap512_10draw_mean", "abmil_ref_full"),
        ("abmil_ref_cap512_10draw_max", "abmil_ref_full"),
        ("abmil_ref_cap512_10draw_or", "abmil_ref_full"),
        ("abmil_ref_cap512_10draw_mean", "abmil_ref_cap512"),
        ("abmil_pb2048_infer_full", "abmil_ref_full"),
        ("abmil_pb2048_infer_2048", "abmil_ref_full"),
        ("abmil_dyn512_infer_full", "abmil_ref_full"),
        ("abmil_dyn512_infer_512", "abmil_ref_full"),
        ("abmil_ref_kcenter512", "abmil_ref_full"),
        ("abmil_ref_strat512", "abmil_ref_full"),
        ("transmil_K1", "transmil_full"),
        ("transmil_CLAM100", "transmil_full"),
        ("transmil_cap512", "transmil_full"),
        ("transmil_cap2048", "transmil_full"),
        ("transmil_cap512_10draw_mean", "transmil_full"),
        ("transmil_cap512_10draw_max", "transmil_full"),
        ("transmil_cap512_10draw_or", "transmil_full"),
        ("transmil_kcenter512", "transmil_full"),
        ("dsmil_K1", "dsmil_full"),
        ("dsmil_CLAM100", "dsmil_full"),
        ("dsmil_cap512", "dsmil_full"),
        ("dsmil_cap2048", "dsmil_full"),
        ("dsmil_cap512_10draw_mean", "dsmil_full"),
        ("dsmil_cap512_10draw_max", "dsmil_full"),
        ("dsmil_cap512_10draw_or", "dsmil_full"),
        ("dsmil_kcenter512", "dsmil_full"),
    ]
    return [{"id": f"{a}_vs_{b}", "a": a, "b": b, "label": f"{a} - {b}"} for a, b in items]


def main() -> None:
    t0 = time.time()
    out_dir = ROOT / "artifacts/results/plan_a/theory_and_debt"
    out_dir.mkdir(parents=True, exist_ok=True)

    slides = load_c17_slides_meta()
    cells = collect_all_c17_cells(slides)
    contrasts = build_contrasts()

    # Regime 0: Original (Macro + Micro + ITC = 1 vs Normal = 0; N = 500)
    res_orig = paired_metric_bootstrap(
        cells, slides, contrasts,
        n_boot=10_000, seed=3407, cluster_col="patient", center_col="center",
        small_mask=(slides["stage"].isin(["micro", "itc"])).to_numpy(),
        loco_mean=True,
    )

    # Regime A: Exclude 36 ITC (Macro + Micro = 1 vs Normal = 0; N = 464)
    keep_a = (slides["stage"] != "itc").to_numpy()
    slides_a = slides.loc[keep_a].reset_index(drop=True)
    cells_a = {k: v[:, keep_a] for k, v in cells.items()}
    res_a = paired_metric_bootstrap(
        cells_a, slides_a, contrasts,
        n_boot=10_000, seed=3407, cluster_col="patient", center_col="center",
        small_mask=(slides_a["stage"] == "micro").to_numpy(),
        loco_mean=True,
    )

    # Regime B: AJCC Clinical Positive (Macro + Micro = 1 vs Normal + ITC = 0; N = 500)
    slides_b = slides.copy()
    slides_b["label"] = slides_b["stage"].isin(["macro", "micro"]).astype(int)
    res_b = paired_metric_bootstrap(
        cells, slides_b, contrasts,
        n_boot=10_000, seed=3407, cluster_col="patient", center_col="center",
        small_mask=(slides_b["stage"] == "micro").to_numpy(),
        loco_mean=True,
    )

    subgroups = subgroup_stats(cells, slides)

    payload = {
        "cohort_counts": {
            "total": int(len(slides)),
            "negative": int((slides.stage == "negative").sum()),
            "macro": int((slides.stage == "macro").sum()),
            "micro": int((slides.stage == "micro").sum()),
            "itc": int((slides.stage == "itc").sum()),
            "regime_a_n": int(len(slides_a)),
            "regime_b_pos": int(slides_b.label.sum()),
            "regime_b_neg": int((slides_b.label == 0).sum()),
        },
        "elapsed_seconds": round(time.time() - t0, 2),
        "original_all_500": res_orig,
        "regime_a_exclude_itc_464": res_a,
        "regime_b_ajcc_itc_as_neg_500": res_b,
        "subgroup_sensitivity": subgroups,
    }

    out_path = out_dir / "c17_itc_sensitivity.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} in {time.time() - t0:.1f}s\n")

    key_conds = [
        "abmil_ref_full", "abmil_matched_full", "abmil_ref_K1", "abmil_ref_CLAM100",
        "abmil_ref_cap512", "abmil_ref_cap2048", "abmil_pb2048_infer_full",
        "abmil_ref_cap512_10draw_mean", "abmil_ref_cap512_10draw_max", "abmil_ref_cap512_10draw_or",
        "abmil_dyn512_infer_full", "abmil_ref_kcenter512",
        "transmil_full", "transmil_K1", "transmil_cap512", "transmil_cap512_10draw_mean",
        "dsmil_full", "dsmil_K1", "dsmil_cap512", "dsmil_cap512_10draw_mean",
    ]
    print(f"{'Condition':30s} | {'Orig AUC':>8s} | {'RegA AUC':>8s} | {'RegB AUC':>8s} | {'Mac/Mic/ITC Sens':>18s} | {'NormSp':>6s}")
    print("-" * 92)
    for k in key_conds:
        o = res_orig["cells"][k]["auroc"]["estimate"]
        a = res_a["cells"][k]["auroc"]["estimate"]
        b = res_b["cells"][k]["auroc"]["estimate"]
        sg = subgroups[k]
        print(
            f"{k:30s} | {o:8.2f} | {a:8.2f} | {b:8.2f} | "
            f"{sg['macro_sens']:5.1f}/{sg['micro_sens']:5.1f}/{sg['itc_sens']:5.1f} | {sg['normal_spec']:6.2f}"
        )


if __name__ == "__main__":
    main()
