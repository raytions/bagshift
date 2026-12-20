#!/usr/bin/env python3
"""Plan C (P0-b): Score validation splits under front-end variants for strict
development-only threshold calibration (no test-set leakage).
"""
from __future__ import annotations

import argparse
import io
import random
import sys
from pathlib import Path

import h5py
import pandas as pd
import torch

from bagshift.policies import stable_seed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_camelyon_components import load_models, predict  # noqa: E402
from evaluate_frontend_shift import P0_VARIANTS, variant_index  # noqa: E402


def random_index(n: int, k: int, seed: int, draw: int, slide_id: str, tag: str) -> torch.Tensor:
    rng = random.Random(stable_seed(seed, draw, slide_id, tag))
    return torch.tensor(sorted(rng.sample(range(n), k)), dtype=torch.long)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-csv", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-pattern", required=True)
    parser.add_argument("--train-arm", required=True)
    parser.add_argument("--include-p0", action="store_true", help="also score CLAM100, T90, K2, K1")
    parser.add_argument("--seeds", nargs="+", type=int, default=[3407, 2027, 17, 101, 911])
    parser.add_argument("--draws", type=int, default=10)
    parser.add_argument("--selector-seed", type=int, default=2718)
    parser.add_argument("--center-id", type=int, default=-1, help="held-out fold center id (-1 for C16)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, _ = load_models(args.checkpoint_pattern, tuple(args.seeds), device)
    frame = pd.read_csv(args.val_csv, dtype={"slide_id": str})
    rows = []

    for position, row in frame.iterrows():
        sid = str(row.slide_id)
        with h5py.File(io.BytesIO((args.feature_dir / f"{sid}.h5").read_bytes()), "r") as handle:
            features = torch.from_numpy(handle["features"][:]).float()
            coords = torch.from_numpy(handle["coords"][:]).long()
            tissue = torch.from_numpy(handle["tissue_fraction"][:]).float()
            grid_step = int(handle.attrs["level0_span"])
        n = len(features)
        bags: list[tuple[str, int, torch.Tensor]] = [("full", -1, torch.arange(n))]
        if args.include_p0:
            for name in ("CLAM100", "T90", "K2", "K1"):
                kind, val = P0_VARIANTS[name]
                bags.append((name, -1, variant_index(kind, val, coords, tissue, grid_step)))
        for cap in (512, 128):
            for d in range(args.draws):
                bags.append((
                    f"cap{cap}", d,
                    random_index(n, min(cap, n), args.selector_seed, d, sid, f"infer_cap{cap}")
                ))
        base = {
            "slide_id": sid, "label": int(row.label), "stage": str(row.get("stage", "unknown")),
            "fold_center": args.center_id, "patient": str(row.get("patient", sid)),
            "reference_count": n, "train_arm": args.train_arm,
        }
        for variant, draw, index in bags:
            selected = features[index]
            for seed, model in models.items():
                rows.append({
                    **base, "variant": variant, "draw": draw,
                    "selected_count": len(index), "seed": seed,
                    "probability": predict(model, selected, device),
                })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"{args.output} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
