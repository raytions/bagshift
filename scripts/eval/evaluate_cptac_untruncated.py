#!/usr/bin/env python3
"""Zero-training inference on all 1,129 untruncated CPTAC NSCLC slides (median ~6,025 patches).

Compares on identical slides and frozen NSCLC ABMIL checkpoints:
  - untruncated_full: all original UNI2-h patches
  - ref512: exact cached Ref. (<=512) uniform pool (reference_seed=1129)
  - dispersed_128_full: 10 draws of uniform random 128 patches directly from untruncated full bag
  - localized_128_full: 10 draws of spatial_window 128 patches directly from untruncated full bag
  - dispersed_128_ref512 / localized_128_ref512: 10 draws from the Ref. (<=512) pool

Evaluates both the 5-seed policy-matched ABMIL checkpoints (nsclc_objective_matched_s*) and the
3-seed reference-only ABMIL checkpoints (nsclc_attention_ref512{,_s17,_s2027}) in one pass over
the raw H5 files. Supports sharding across multiple GPUs and paired patient-level bootstrap.
"""
from __future__ import annotations

import argparse
import io
import json
import random
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))

from bagshift.panda.data import select_instances  # noqa: E402
from bagshift.panda.model import PandaMIL  # noqa: E402
from bagshift.policies import stable_seed  # noqa: E402
from summarize_frontend_shift_unified import B, _cell_matrices, ci  # noqa: E402

MATCHED_5_SEEDS = [
    (3407, "artifacts/checkpoints/nsclc_objective_matched_s3407/best.pt"),
    (2027, "artifacts/checkpoints/nsclc_objective_matched_s2027/best.pt"),
    (17, "artifacts/checkpoints/nsclc_objective_matched_s17/best.pt"),
    (101, "artifacts/checkpoints/nsclc_objective_matched_s101/best.pt"),
    (911, "artifacts/checkpoints/nsclc_objective_matched_s911/best.pt"),
]
REF_3_SEEDS = [
    (3407, "artifacts/checkpoints/nsclc_attention_ref512/best.pt"),
    (17, "artifacts/checkpoints/nsclc_attention_ref512_s17/best.pt"),
    (2027, "artifacts/checkpoints/nsclc_attention_ref512_s2027/best.pt"),
]


def load_ckpt_group(specs: list[tuple[int, str]], device: torch.device) -> dict[int, PandaMIL]:
    models = {}
    for seed, rel in specs:
        ckpt = torch.load(ROOT / rel, map_location="cpu", weights_only=False)
        model = PandaMIL(**ckpt["config"]["model"])
        model.load_state_dict(ckpt["model"])
        model.eval().to(device)
        models[seed] = model
    return models


@torch.inference_mode()
def predict_prob(model: PandaMIL, features: torch.Tensor, device: torch.device) -> float:
    bag = features.unsqueeze(0).to(device, non_blocking=True)
    mask = torch.ones((1, len(features)), dtype=torch.bool, device=device)
    _, logits, _ = model.encode(bag, mask)
    return float(logits.softmax(-1)[0, 1].cpu())


def run_shard(args: argparse.Namespace) -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frame = pd.read_csv(args.external_csv, dtype={"slide_id": str, "patient_id": str})
    shard = frame.iloc[args.shard_idx :: args.num_shards].reset_index(drop=True)

    groups = {
        "matched_5seed": load_ckpt_group(MATCHED_5_SEEDS, device),
        "ref_3seed": load_ckpt_group(REF_3_SEEDS, device),
    }

    rows = []
    for pos, row in shard.iterrows():
        sid = str(row.slide_id)
        pid = str(row.patient_id)
        label = int(row.label)
        relpath = str(row.feature_relpath)
        h5_path = args.raw_feature_root / relpath

        with h5py.File(io.BytesIO(h5_path.read_bytes()), "r") as handle:
            feats_np = handle["features"][0]
            coords_np = handle["coords"][0]
        features = torch.from_numpy(feats_np).float()
        coords = torch.from_numpy(coords_np).long()
        n = len(features)

        # Exact Ref. (<=512) pool matching cache_reference.py
        if n > 512:
            rng_ref = random.Random(stable_seed(1129, 0, Path(relpath).stem, "reference"))
            ref_idx = torch.tensor(sorted(rng_ref.sample(range(n), 512)), dtype=torch.long)
        else:
            ref_idx = torch.arange(n, dtype=torch.long)
        ref_feats = features[ref_idx]
        ref_coords = coords[ref_idx]

        # Build all policy views
        views: list[tuple[str, int, torch.Tensor]] = [
            ("untruncated_full", -1, features),
            ("ref512", -1, ref_feats),
        ]
        for d in range(args.draws):
            d_seed = stable_seed(args.selector_seed, d, sid, "cptac_full_disp128")
            df_f, _ = select_instances(features, coords, {"name": "random_budget", "budget": 128}, d_seed)
            views.append(("dispersed_128_full", d, df_f))

            l_seed = stable_seed(args.selector_seed, d, sid, "cptac_full_loc128")
            lf_f, _ = select_instances(features, coords, {"name": "spatial_window", "budget": 128}, l_seed)
            views.append(("localized_128_full", d, lf_f))

            dr_seed = stable_seed(args.selector_seed, d, sid, "cptac_ref_disp128")
            dr_f, _ = select_instances(ref_feats, ref_coords, {"name": "random_budget", "budget": 128}, dr_seed)
            views.append(("dispersed_128_ref512", d, dr_f))

            lr_seed = stable_seed(args.selector_seed, d, sid, "cptac_ref_loc128")
            lr_f, _ = select_instances(ref_feats, ref_coords, {"name": "spatial_window", "budget": 128}, lr_seed)
            views.append(("localized_128_ref512", d, lr_f))

        for gname, models in groups.items():
            for vname, draw, vfeats in views:
                vlen = int(len(vfeats))
                for seed, model in models.items():
                    rows.append({
                        "model_group": gname,
                        "slide_id": sid,
                        "patient_id": pid,
                        "label": label,
                        "original_count": n,
                        "selected_count": vlen,
                        "variant": vname,
                        "draw": draw,
                        "seed": seed,
                        "probability": predict_prob(model, vfeats, device),
                    })

        if (pos + 1) % 40 == 0 or pos + 1 == len(shard):
            print(
                f"shard {args.shard_idx}/{args.num_shards}: {pos + 1}/{len(shard)} slides "
                f"({time.time() - t0:.1f}s)",
                flush=True,
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.out_dir / f"records_shard{args.shard_idx}.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"wrote {out_csv} ({len(rows)} rows)")


def summarize(args: argparse.Namespace) -> None:
    shards = sorted(args.out_dir.glob("records_shard*.csv"))
    if not shards:
        raise FileNotFoundError(f"No shard CSVs in {args.out_dir}")
    df = pd.concat([pd.read_csv(f, dtype={"slide_id": str, "patient_id": str}) for f in shards], ignore_index=True)

    # Slide-count stats
    slides_meta = df[df.model_group == "matched_5seed"].drop_duplicates("slide_id")
    n_slides = int(len(slides_meta))
    n_patients = int(slides_meta.patient_id.nunique())
    counts = slides_meta.original_count.values

    # Patient-level averaging inside each (model_group, variant, seed, draw) cell
    pat_df = (
        df.groupby(["model_group", "variant", "seed", "draw", "patient_id", "label"], as_index=False)["probability"]
        .mean()
    )

    variants = [
        "untruncated_full",
        "ref512",
        "dispersed_128_full",
        "localized_128_full",
        "dispersed_128_ref512",
        "localized_128_ref512",
    ]
    contrasts = [
        ("ref512 - untruncated_full", "ref512", "untruncated_full"),
        ("dispersed_128_full - untruncated_full", "dispersed_128_full", "untruncated_full"),
        ("localized_128_full - untruncated_full", "localized_128_full", "untruncated_full"),
        ("localized_128_full - dispersed_128_full", "localized_128_full", "dispersed_128_full"),
        ("localized_128_ref512 - dispersed_128_ref512", "localized_128_ref512", "dispersed_128_ref512"),
        ("localized_128_full - localized_128_ref512", "localized_128_full", "localized_128_ref512"),
    ]

    summary: dict = {
        "n_slides": n_slides,
        "n_patients": n_patients,
        "patch_count_median": float(np.median(counts)),
        "patch_count_mean": float(np.mean(counts)),
        "patch_count_max": int(np.max(counts)),
        "frac_gt_512": float(np.mean(counts > 512)),
        "groups": {},
    }

    for gname in ("ref_3seed", "matched_5seed"):
        g = pat_df[pat_df.model_group == gname]
        pats = g.drop_duplicates("patient_id").set_index("patient_id").sort_index()
        label = pats.label.values
        n_pat = len(pats)

        # Deterministic label-stratified patient bootstrap (B = 10,000)
        rng = np.random.default_rng(stable_seed(3407, 0, "CPTAC_untruncated", "patient_bootstrap"))
        weights = np.zeros((B + 1, n_pat))
        weights[0] = 1.0
        for lbl in (0, 1):
            idx = np.flatnonzero(label == lbl)
            weights[1:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), size=B)

        pos_mask = label == 1
        neg_mask = label == 0
        wp, wn = weights[:, pos_mask], weights[:, neg_mask]
        sp, sn = wp.sum(1), wn.sum(1)

        def eval_var(vname: str) -> dict[str, np.ndarray]:
            sub = g[g.variant == vname]
            piv = sub.pivot(index=["seed", "draw"], columns="patient_id", values="probability")[pats.index].values
            comp, hit_pos = _cell_matrices(piv, label, threshold=0.5)
            auroc = 100.0 * np.einsum("bp,pq,bq->b", wp, comp, wn) / (sp * sn)
            sens = 100.0 * (wp * hit_pos[pos_mask]).sum(1) / sp
            spec = 100.0 * (wn * (1.0 - hit_pos[neg_mask])).sum(1) / sn
            bacc = 0.5 * (sens + spec)
            return {"auroc": auroc, "bacc": bacc, "sens": sens, "spec": spec, "valid": (sp > 0) & (sn > 0)}

        abs_res = {}
        cache = {}
        for v in variants:
            m = eval_var(v)
            cache[v] = m
            abs_res[v] = {
                k: ci(m[k], m["valid"]) for k in ("auroc", "bacc", "sens", "spec")
            }

        con_res = {}
        for cname, va, vb in contrasts:
            ma, mb = cache[va], cache[vb]
            vld = ma["valid"] & mb["valid"]
            con_res[cname] = {
                k: ci(ma[k] - mb[k], vld) for k in ("auroc", "bacc", "sens", "spec")
            }
        summary["groups"][gname] = {"absolute": abs_res, "contrasts": con_res}

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = [
        f"# CPTAC Untruncated Full-Bag Verification ({n_slides} slides, {n_patients} patients; "
        f"median {summary['patch_count_median']:.0f}, mean {summary['patch_count_mean']:.1f}, max {summary['patch_count_max']} patches)",
        "",
    ]
    for gname in ("ref_3seed", "matched_5seed"):
        lines.append(f"## Model group: `{gname}`")
        lines.append("| Variant | AUROC [95% CI] | BAcc [95% CI] | Sens | Spec |")
        lines.append("|---|---:|---:|---:|---:|")
        for v in variants:
            r = summary["groups"][gname]["absolute"][v]
            lines.append(
                f"| {v} | {r['auroc']['estimate']:.2f} [{r['auroc']['ci_low']:.2f}, {r['auroc']['ci_high']:.2f}] | "
                f"{r['bacc']['estimate']:.2f} [{r['bacc']['ci_low']:.2f}, {r['bacc']['ci_high']:.2f}] | "
                f"{r['sens']['estimate']:.2f} | {r['spec']['estimate']:.2f} |"
            )
        lines.append("")
        lines.append("| Contrast | ΔAUROC [95% CI] | ΔBAcc [95% CI] |")
        lines.append("|---|---:|---:|")
        for cname, _, _ in contrasts:
            r = summary["groups"][gname]["contrasts"][cname]
            lines.append(
                f"| {cname} | {r['auroc']['estimate']:+.2f} [{r['auroc']['ci_low']:+.2f}, {r['auroc']['ci_high']:+.2f}] | "
                f"{r['bacc']['estimate']:+.2f} [{r['bacc']['ci_low']:+.2f}, {r['bacc']['ci_high']:+.2f}] |"
            )
        lines.append("")

    (args.out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["shard", "summarize"], required=True)
    parser.add_argument(
        "--external-csv",
        type=Path,
        default=ROOT.parents[1] / "datasets/NSCLC/features_bagshift/external.csv",
    )
    parser.add_argument(
        "--raw-feature-root",
        type=Path,
        default=ROOT.parents[1] / "datasets/NSCLC/features_bagshift",
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts/results/review3/cptac_untruncated")
    parser.add_argument("--draws", type=int, default=10)
    parser.add_argument("--selector-seed", type=int, default=2718)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()
    if args.mode == "shard":
        run_shard(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
