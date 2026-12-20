#!/usr/bin/env python3
"""E4 Debt 1: Deep pathology & shortcut breakdown of C16 0% + 1-ring residual AUROC (82.49).

Uses Round 6 C16 UNI2-h 5-seed ABMIL checkpoints (``c16_valloss_reference_s{seed}/best.pt``)
on the 128 XML-evaluated test slides (48 XML positives = 21 Macro + 27 Micro; 80 Normal;
also checks the 1 unannotated Macro slide separately for completeness).

Analyses:
  1. Ring-expansion margin ablation: full, 0% (no tumor), 0%+1-ring (~128 um),
     0%+2-ring (~256 um), 0%+4-ring (~512 um), 0%+8-ring (~1024 um) Chebyshev exclusion,
     stratified into:
       - Overall (48 pos vs 80 neg)
       - Macro vs Normal (21 vs 80)
       - Micro vs Normal (27 vs 80)
     reporting AUROC [95% CI], mean probability, sensitivity@0.5, remaining patch fraction.
  2. Confounder / shortcut tests:
       - Bag-size-only AUROC (total n_patches, log(n_patches), and benign patches remaining at each ring)
       - Benign-tissue mean UNI2-h linear probe (both 5-fold stratified CV on test benign bags
         AND trained on C16 train+val benign bags -> tested on C16 test benign bags) at each ring,
         overall + Macro vs Normal + Micro vs Normal
       - Hospital / scanner provenance via level0_mpp (~0.243 um/px Radboud UMC vs ~0.226 um/px
         UMC Utrecht): hospital x label contingency table in train/val/test, hospital-only AUROC,
         and WITHIN-HOSPITAL AUROC at every ring (Overall, Macro vs Normal, Micro vs Normal)!

Outputs: artifacts/results/plan_a/theory_and_debt/c16_residual_82_breakdown.json
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
MAIN_REPO = Path(os.environ.get("BAGSHIFT_REPO_ROOT", str(ROOT)))
sys.path.insert(0, str(ROOT / "src"))

from bagshift.panda.model import PandaMIL  # noqa: E402
from bagshift.stats import (  # noqa: E402
    cell_matrices,
    paired_bootstrap_weights,
    summarize_bootstrap_vector,
    weighted_metrics_from_matrices,
)

SEEDS = (3407, 2027, 17, 101, 911)
RINGS = (0, 1, 2, 4, 8)


def load_c16_models(device: torch.device) -> dict[int, PandaMIL]:
    models = {}
    for seed in SEEDS:
        path = MAIN_REPO / f"artifacts/checkpoints/c16_valloss_reference_s{seed}/best.pt"
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = PandaMIL(**ckpt["config"]["model"])
        model.load_state_dict(ckpt["model"])
        models[seed] = model.eval().to(device)
    return models


@torch.no_grad()
def score_bag(model: PandaMIL, x: torch.Tensor, device: torch.device) -> float:
    mask = torch.ones((1, len(x)), dtype=torch.bool, device=device)
    _, logits, _ = model.encode(x.unsqueeze(0), mask)
    return float(logits.softmax(dim=-1)[0, 1].item())


def classify_hospital(level0_mpp: float) -> str:
    """CAMELYON16 scanner MPP separates the two contributing hospitals cleanly:
    Radboud UMC (~0.243 um/px, 3DHistech Pannoramic 250 Flash II) vs
    UMC Utrecht (~0.226 um/px, Hamamatsu NanoZoomer-XR C12000-01).
    """
    return "radboud_0.243" if level0_mpp > 0.235 else "utrecht_0.226"


def bootstrap_auroc_ci(scores_sn: np.ndarray, labels: np.ndarray, n_boot: int = 10_000, seed: int = 3407) -> dict:
    slides = pd.DataFrame({"label": labels})
    w = paired_bootstrap_weights(slides, n_boot=n_boot, seed=seed, stratify_col="label")
    comp, hit = cell_matrices(scores_sn, labels)
    m = weighted_metrics_from_matrices(comp, hit, labels, w)
    out = summarize_bootstrap_vector(m["auroc"], m["valid_auroc"])
    out["sens_05"] = float(m["sens"][0])
    out["spec_05"] = float(m["spec"][0])
    out["bacc_05"] = float(m["bacc"][0])
    return out


def eval_linear_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    stages_test: np.ndarray,
) -> dict:
    # 1. Cross-split probe: fit on C16 train+val benign embeddings, predict on C16 test benign embeddings
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, random_state=3407))
    clf.fit(X_train, y_train)
    p_cross = clf.predict_proba(X_test)[:, 1]

    # 2. In-test 5-fold stratified CV probe
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=3407)
    p_cv = np.zeros(len(y_test), dtype=float)
    for tr, te in skf.split(X_test, y_test):
        clf_cv = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, random_state=3407))
        clf_cv.fit(X_test[tr], y_test[tr])
        p_cv[te] = clf_cv.predict_proba(X_test[te])[:, 1]

    def _subset_auroc(probs: np.ndarray) -> dict:
        macro_m = (y_test == 0) | (stages_test == "macro")
        micro_m = (y_test == 0) | (stages_test == "micro")
        return {
            "overall_auroc": float(100.0 * roc_auc_score(y_test, probs)),
            "macro_vs_normal_auroc": float(100.0 * roc_auc_score(y_test[macro_m], probs[macro_m])),
            "micro_vs_normal_auroc": float(100.0 * roc_auc_score(y_test[micro_m], probs[micro_m])),
            "mean_prob_normal": float(probs[y_test == 0].mean()),
            "mean_prob_macro": float(probs[stages_test == "macro"].mean()),
            "mean_prob_micro": float(probs[stages_test == "micro"].mean()),
        }

    return {
        "trainval_to_test_probe": _subset_auroc(p_cross),
        "test_5fold_cv_probe": _subset_auroc(p_cv),
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ROOT / "artifacts/results/plan_a/theory_and_debt"
    out_dir.mkdir(parents=True, exist_ok=True)

    c16_root = Path(os.environ.get("BAGSHIFT_DATA_ROOT", "./data")) / "CAMELYON/CAMELYON16_features_bagshift"
    feat_dir = c16_root / "features"
    models = load_c16_models(device)

    # 1. Load train + val metadata & benign mean UNI2-h embeddings (for cross-split linear probe + hospital audit)
    trainval_meta = []
    trainval_benign_emb = []
    for sp in ("train", "val"):
        df_sp = pd.read_csv(c16_root / f"splits/{sp}.csv", dtype={"slide_id": str})
        for row in df_sp.itertuples(index=False):
            with h5py.File(io.BytesIO((feat_dir / f"{row.slide_id}.h5").read_bytes()), "r") as f:
                feats = f["features"][:].astype(np.float32)
                tumor = f["tumor_fraction"][:] > 0
                mpp = float(f.attrs["level0_mpp"])
                step = int(f.attrs["level0_span"])
            benign = feats[~tumor] if (~tumor).any() else feats
            trainval_benign_emb.append(benign.mean(axis=0))
            trainval_meta.append({
                "split": sp,
                "slide_id": str(row.slide_id),
                "label": int(row.label),
                "stage": str(getattr(row, "stage", "negative")).lower(),
                "n_patches": int(len(feats)),
                "n_lesion": int(tumor.sum()),
                "level0_mpp": mpp,
                "level0_span": step,
                "hospital": classify_hospital(mpp),
            })
    tv_df = pd.DataFrame(trainval_meta)
    X_tv_benign = np.stack(trainval_benign_emb, axis=0)
    y_tv = tv_df["label"].to_numpy(dtype=int)

    # 2. Evaluate all 129 test slides (track 48 XML-annotated pos + 80 neg = 128 primary; also log the 1 unannotated pos)
    df_test = pd.read_csv(c16_root / "splits/test.csv", dtype={"slide_id": str})
    conditions = ["full"] + [f"ring_{r}" for r in RINGS]
    scores_by_cond = {c: [] for c in conditions}
    mean_emb_by_ring = {f"ring_{r}": [] for r in RINGS}
    kept_counts_by_ring = {f"ring_{r}": [] for r in RINGS}
    test_meta = []
    unannotated_pos = []

    for row in df_test.itertuples(index=False):
        sid = str(row.slide_id)
        label = int(row.label)
        stage_raw = str(getattr(row, "stage", "")).lower()
        stage = "negative" if label == 0 else stage_raw

        with h5py.File(io.BytesIO((feat_dir / f"{sid}.h5").read_bytes()), "r") as f:
            feats_np = f["features"][:].astype(np.float32)
            coords_np = f["coords"][:].astype(np.int64)
            tumor_np = f["tumor_fraction"][:] > 0
            ann = bool(f.attrs.get("annotation_available", False))
            mpp = float(f.attrs["level0_mpp"])
            step = int(f.attrs["level0_span"])

        n = len(feats_np)
        n_lesion = int(tumor_np.sum())
        hosp = classify_hospital(mpp)

        if label == 1 and (not ann or n_lesion == 0):
            unannotated_pos.append({
                "slide_id": sid, "stage": stage, "n_patches": n, "annotated": ann,
                "level0_mpp": mpp, "hospital": hosp,
            })
            continue

        feats_gpu = torch.from_numpy(feats_np).to(device)
        full_probs = [score_bag(models[s], feats_gpu, device) for s in SEEDS]
        scores_by_cond["full"].append(full_probs)

        if label == 0:
            benign_mean = feats_np.mean(axis=0)
            for r in RINGS:
                key = f"ring_{r}"
                scores_by_cond[key].append(full_probs)
                mean_emb_by_ring[key].append(benign_mean)
                kept_counts_by_ring[key].append(n)
        else:
            # Chebyshev distance in grid units to nearest annotated tumor patch
            tree = cKDTree(coords_np[tumor_np])
            cheb_dist = tree.query(coords_np, p=float("inf"))[0]
            for r in RINGS:
                key = f"ring_{r}"
                if r == 0:
                    keep_idx = np.flatnonzero(~tumor_np)
                else:
                    # Exact match to medima_reference.py: dist > r * step (with tiny float eps)
                    keep_idx = np.flatnonzero(cheb_dist > r * step + 1e-6)
                if len(keep_idx) == 0:
                    # Fallback if giant macro fills entire slide past 8-ring: keep farthest 1 patch
                    keep_idx = np.array([int(np.argmax(cheb_dist))], dtype=np.int64)
                kept_counts_by_ring[key].append(int(len(keep_idx)))
                mean_emb_by_ring[key].append(feats_np[keep_idx].mean(axis=0))
                sub_gpu = feats_gpu[torch.from_numpy(keep_idx).to(device)]
                probs_r = [score_bag(models[s], sub_gpu, device) for s in SEEDS]
                scores_by_cond[key].append(probs_r)

        test_meta.append({
            "slide_id": sid,
            "label": label,
            "stage": stage,
            "n_patches": n,
            "n_lesion": n_lesion,
            "lesion_fraction": float(n_lesion / n),
            "level0_mpp": mpp,
            "level0_span": step,
            "hospital": hosp,
        })

    meta_df = pd.DataFrame(test_meta)
    y_test = meta_df["label"].to_numpy(dtype=int)
    stages = meta_df["stage"].to_numpy()
    hospitals = meta_df["hospital"].to_numpy()
    macro_mask = (y_test == 0) | (stages == "macro")
    micro_mask = (y_test == 0) | (stages == "micro")

    # 3. Ring-by-ring stratified summary (Overall / Macro vs Normal / Micro vs Normal + Within-hospital)
    ring_breakdown = {}
    for cond in conditions:
        mat = np.asarray(scores_by_cond[cond], dtype=float).T  # [S, N]
        slide_mean = mat.mean(axis=0)
        entry = {
            "overall": bootstrap_auroc_ci(mat, y_test),
            "macro_vs_normal": bootstrap_auroc_ci(mat[:, macro_mask], y_test[macro_mask]),
            "micro_vs_normal": bootstrap_auroc_ci(mat[:, micro_mask], y_test[micro_mask]),
            "mean_prob": {
                "normal": float(slide_mean[y_test == 0].mean()),
                "all_pos": float(slide_mean[y_test == 1].mean()),
                "macro": float(slide_mean[stages == "macro"].mean()),
                "micro": float(slide_mean[stages == "micro"].mean()),
            },
            "median_prob": {
                "normal": float(np.median(slide_mean[y_test == 0])),
                "macro": float(np.median(slide_mean[stages == "macro"])),
                "micro": float(np.median(slide_mean[stages == "micro"])),
            },
            "sens_at_05": {
                "all_pos": float(100.0 * (mat[:, y_test == 1] >= 0.5).mean()),
                "macro": float(100.0 * (mat[:, stages == "macro"] >= 0.5).mean()),
                "micro": float(100.0 * (mat[:, stages == "micro"] >= 0.5).mean()),
                "normal_fpr": float(100.0 * (mat[:, y_test == 0] >= 0.5).mean()),
            },
            "within_hospital": {},
        }
        if cond != "full":
            kc = np.asarray(kept_counts_by_ring[cond], dtype=float)
            frac_kept = kc / meta_df["n_patches"].to_numpy(dtype=float)
            entry["remaining_patch_fraction"] = {
                "macro_mean": float(frac_kept[stages == "macro"].mean()),
                "macro_min": float(frac_kept[stages == "macro"].min()),
                "micro_mean": float(frac_kept[stages == "micro"].mean()),
                "micro_min": float(frac_kept[stages == "micro"].min()),
                "n_macro_empty_fallback": int((kc[stages == "macro"] <= 1).sum()),
            }
        # Within-hospital AUROC to isolate scanner/hospital shortcut from tissue biology
        for hosp in ("radboud_0.243", "utrecht_0.226"):
            hm = hospitals == hosp
            hm_macro = hm & macro_mask
            hm_micro = hm & micro_mask
            h_entry = {
                "n_normal": int((hm & (y_test == 0)).sum()),
                "n_macro": int((hm & (stages == "macro")).sum()),
                "n_micro": int((hm & (stages == "micro")).sum()),
            }
            if (hm & (y_test == 1)).any() and (hm & (y_test == 0)).any():
                h_entry["overall_auroc"] = float(100.0 * np.mean([roc_auc_score(y_test[hm], mat[s, hm]) for s in range(len(SEEDS))]))
            if (hm & (stages == "macro")).any() and (hm & (y_test == 0)).any():
                h_entry["macro_vs_normal_auroc"] = float(100.0 * np.mean([roc_auc_score(y_test[hm_macro], mat[s, hm_macro]) for s in range(len(SEEDS))]))
            if (hm & (stages == "micro")).any() and (hm & (y_test == 0)).any():
                h_entry["micro_vs_normal_auroc"] = float(100.0 * np.mean([roc_auc_score(y_test[hm_micro], mat[s, hm_micro]) for s in range(len(SEEDS))]))
            entry["within_hospital"][hosp] = h_entry
        ring_breakdown[cond] = entry

    # 4. Confounder 1: Bag size (patch count) shortcut
    n_arr = meta_df["n_patches"].to_numpy(dtype=float)
    bag_size_audit = {
        "total_patches": {
            "normal_median": float(np.median(n_arr[y_test == 0])),
            "macro_median": float(np.median(n_arr[stages == "macro"])),
            "micro_median": float(np.median(n_arr[stages == "micro"])),
            "overall_auroc": float(100.0 * roc_auc_score(y_test, n_arr)),
            "macro_vs_normal_auroc": float(100.0 * roc_auc_score(y_test[macro_mask], n_arr[macro_mask])),
            "micro_vs_normal_auroc": float(100.0 * roc_auc_score(y_test[micro_mask], n_arr[micro_mask])),
        },
        "remaining_patches_by_ring": {},
    }
    for r in RINGS:
        key = f"ring_{r}"
        kc = np.asarray(kept_counts_by_ring[key], dtype=float)
        bag_size_audit["remaining_patches_by_ring"][key] = {
            "overall_auroc": float(100.0 * roc_auc_score(y_test, kc)),
            "macro_vs_normal_auroc": float(100.0 * roc_auc_score(y_test[macro_mask], kc[macro_mask])),
            "micro_vs_normal_auroc": float(100.0 * roc_auc_score(y_test[micro_mask], kc[micro_mask])),
        }

    # 5. Confounder 2: Benign-tissue mean UNI2-h linear probe at each ring
    linear_probe_audit = {}
    for r in RINGS:
        key = f"ring_{r}"
        X_te = np.stack(mean_emb_by_ring[key], axis=0)
        linear_probe_audit[key] = eval_linear_probe(X_tv_benign, y_tv, X_te, y_test, stages)

    # 6. Confounder 3: Hospital / scanner provenance distribution across train / val / test
    hosp_dist = {}
    for sp, df_part in [("train", tv_df[tv_df.split == "train"]), ("val", tv_df[tv_df.split == "val"]), ("test", meta_df)]:
        ct = pd.crosstab(df_part["hospital"], df_part["stage"]).to_dict()
        pos_rate = {
            h: float(g["label"].mean())
            for h, g in df_part.groupby("hospital")
        }
        hosp_dist[sp] = {
            "counts_by_stage": {str(k): {str(hk): int(hv) for hk, hv in v.items()} for k, v in ct.items()},
            "pos_rate_by_hospital": pos_rate,
            "hospital_indicator_auroc": float(100.0 * roc_auc_score(df_part["label"], (df_part["hospital"] == "radboud_0.243").astype(float))),
        }

    # Also test hospital classifier on test benign embeddings (does UNI2-h encode hospital strongly?)
    y_hosp_tv = (tv_df["hospital"] == "radboud_0.243").astype(int).to_numpy()
    y_hosp_te = (meta_df["hospital"] == "radboud_0.243").astype(int).to_numpy()
    hosp_clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, random_state=3407))
    hosp_clf.fit(X_tv_benign, y_hosp_tv)
    p_hosp_te = hosp_clf.predict_proba(np.stack(mean_emb_by_ring["ring_1"], axis=0))[:, 1]
    hospital_separability_auroc = float(100.0 * roc_auc_score(y_hosp_te, p_hosp_te))

    # Also check correlation between ABMIL ring_1 probability and hospital indicator / bag_size / lesion_fraction
    p_ring1 = np.asarray(scores_by_cond["ring_1"], dtype=float).mean(axis=1)
    per_slide_records = []
    for i, m in enumerate(test_meta):
        per_slide_records.append({
            **m,
            "prob_full": float(np.mean(scores_by_cond["full"][i])),
            "prob_ring0": float(np.mean(scores_by_cond["ring_0"][i])),
            "prob_ring1": float(np.mean(scores_by_cond["ring_1"][i])),
            "prob_ring2": float(np.mean(scores_by_cond["ring_2"][i])),
            "prob_ring4": float(np.mean(scores_by_cond["ring_4"][i])),
            "prob_ring8": float(np.mean(scores_by_cond["ring_8"][i])),
            "kept_ring1": int(kept_counts_by_ring["ring_1"][i]),
            "kept_ring8": int(kept_counts_by_ring["ring_8"][i]),
        })

    payload = {
        "cohort": "CAMELYON16_test_xml_evaluated",
        "n_evaluated": len(meta_df),
        "n_normal": int((y_test == 0).sum()),
        "n_macro": int((stages == "macro").sum()),
        "n_micro": int((stages == "micro").sum()),
        "unannotated_positive_excluded": unannotated_pos,
        "elapsed_seconds": round(time.time() - t0, 2),
        "ring_breakdown": ring_breakdown,
        "bag_size_audit": bag_size_audit,
        "benign_linear_probe": linear_probe_audit,
        "hospital_provenance": {
            "splits": hosp_dist,
            "benign_embedding_hospital_probe_auroc": hospital_separability_auroc,
            "abmil_ring1_prob_by_hospital_and_stage": {
                f"{h}|{st}": {
                    "n": int(((hospitals == h) & (stages == st)).sum()),
                    "mean_prob_ring1": float(p_ring1[(hospitals == h) & (stages == st)].mean())
                    if ((hospitals == h) & (stages == st)).any() else None,
                }
                for h in ("radboud_0.243", "utrecht_0.226")
                for st in ("negative", "micro", "macro")
            },
        },
        "per_slide": per_slide_records,
    }

    out_path = out_dir / "c16_residual_82_breakdown.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} in {time.time() - t0:.1f}s\n")

    print("=== RING BREAKDOWN (AUROC [95% CI] | Mean Prob) ===")
    for cond in conditions:
        r = ring_breakdown[cond]
        wh_r = r["within_hospital"]["radboud_0.243"]
        wh_u = r["within_hospital"]["utrecht_0.226"]
        print(
            f"{cond:7s}: Overall={r['overall']['estimate']:5.2f} "
            f"| Macro={r['macro_vs_normal']['estimate']:5.2f} (p={r['mean_prob']['macro']:.3f}) "
            f"| Micro={r['micro_vs_normal']['estimate']:5.2f} (p={r['mean_prob']['micro']:.3f}) "
            f"| Norm(p={r['mean_prob']['normal']:.3f}) "
            f"| Radboud={wh_r.get('overall_auroc', float('nan')):5.2f} (Mac={wh_r.get('macro_vs_normal_auroc', float('nan')):5.2f}, Mic={wh_r.get('micro_vs_normal_auroc', float('nan')):5.2f}) "
            f"| Utrecht={wh_u.get('overall_auroc', float('nan')):5.2f} (Mac={wh_u.get('macro_vs_normal_auroc', float('nan')):5.2f}, Mic={wh_u.get('micro_vs_normal_auroc', float('nan')):5.2f})"
        )
    print("\n=== BAG SIZE & LINEAR PROBE & HOSPITAL ===")
    print("Bag size AUROC:", bag_size_audit["total_patches"])
    print("Linear probe ring_1:", linear_probe_audit["ring_1"])
    print("Linear probe ring_8:", linear_probe_audit["ring_8"])
    print("Hospital probe AUROC on benign ring_1:", hospital_separability_auroc)
    print("Hospital distribution test:", hosp_dist["test"])


if __name__ == "__main__":
    main()
