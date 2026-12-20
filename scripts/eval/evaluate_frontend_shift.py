#!/usr/bin/env python3
"""Front-end selection shift pilot (docs/47): score frozen CAMELYON checkpoints on
front-end variants of the same slide bag.

mode p0: tissue-fraction thresholds and connected-component cleanup, each with an
exact-cardinality uniform random control (10 draws).
mode p1: full bag and random inference caps (512, 128; 10 draws).
Writes one row per slide x variant x draw x model seed.
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path
import random
import sys

import h5py
import pandas as pd
import torch

from bagshift.camelyon.data import tissue_component_indices
from bagshift.policies import stable_seed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_camelyon_components import load_models, predict  # noqa: E402

# id -> (kind, parameter); fixed in docs/47 before any result (T100, K1 = aggressive).
P0_VARIANTS = {
    "T75": ("tissue", 0.75), "T90": ("tissue", 0.90), "T100": ("tissue", 1.0),
    "S8": ("small", 8), "S32": ("small", 32),
    "K3": ("largest", 3), "K2": ("largest", 2), "K1": ("largest", 1),
    "CLAM100": ("clam", 100),  # docs/47 addendum A1: CLAM default a_t=100
}
P1_CAPS = (512, 128)


def variant_index(kind, value, coords, tissue, grid_step) -> torch.Tensor:
    if kind == "tissue":
        index = torch.nonzero(tissue >= value - 1e-6).flatten()
        # A slide with no patch at the stricter threshold keeps its most tissue-dense patch.
        return index if len(index) else tissue.argmax().reshape(1)
    if kind == "small":
        return tissue_component_indices(coords, len(coords), grid_step=grid_step, min_size=value)
    if kind == "clam":
        # CLAM keeps a contour iff area > a_t * 512^2 level-0 px; n patches cover n * span^2.
        min_size = value * 512**2 // grid_step**2 + 1
        return tissue_component_indices(coords, len(coords), grid_step=grid_step, min_size=min_size)
    return tissue_component_indices(coords, value, grid_step=grid_step)


def random_index(n: int, k: int, seed: int, draw: int, slide_id: str, tag: str) -> torch.Tensor:
    rng = random.Random(stable_seed(seed, draw, slide_id, tag))
    return torch.tensor(sorted(rng.sample(range(n), k)), dtype=torch.long)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["p0", "p1"], required=True)
    parser.add_argument("--test-csv", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-pattern", required=True, help="relative to project root, {seed}")
    parser.add_argument("--seeds", nargs="+", type=int, default=[3407, 2027, 17, 101, 911])
    parser.add_argument("--draws", type=int, default=10)
    parser.add_argument("--selector-seed", type=int, default=2718)
    parser.add_argument("--train-arm", default="full")
    parser.add_argument("--variants", nargs="+", default=None, help="subset of P0 variants")
    parser.add_argument("--caps", nargs="+", type=int, default=list(P1_CAPS), help="bag caps for mode p1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, _ = load_models(args.checkpoint_pattern, tuple(args.seeds), device)
    frame = pd.read_csv(args.test_csv, dtype={"slide_id": str})
    rows = []
    for position, row in frame.iterrows():
        sid = str(row.slide_id)
        with h5py.File(io.BytesIO((args.feature_dir / f"{sid}.h5").read_bytes()), "r") as handle:
            features = torch.from_numpy(handle["features"][:]).float().to(device)
            coords = torch.from_numpy(handle["coords"][:]).long()
            tissue = torch.from_numpy(handle["tissue_fraction"][:]).float()
            tumor = torch.from_numpy(handle["tumor_fraction"][:]).float()
            annotated = bool(handle.attrs["annotation_available"])
            grid_step = int(handle.attrs["level0_span"])
        n = len(features)
        bags = [("full", False, -1, torch.arange(n))]
        if args.mode == "p0":
            for name, (kind, value) in P0_VARIANTS.items():
                if args.variants and name not in args.variants:
                    continue
                index = variant_index(kind, value, coords, tissue, grid_step)
                bags.append((name, False, -1, index))
                bags.extend(
                    (name, True, d, random_index(n, len(index), args.selector_seed, d, sid, f"frontend_{name}"))
                    for d in range(args.draws)
                )
        else:
            for cap in args.caps:
                bags.extend(
                    (f"cap{cap}", False, d,
                     random_index(n, min(cap, n), args.selector_seed, d, sid, f"infer_cap{cap}"))
                    for d in range(args.draws)
                )
        base = {
            "slide_id": sid, "label": int(row.label), "stage": str(row.get("stage", "unknown")),
            "center": int(row.get("center", -1)), "patient": str(row.get("patient", sid)),
            "annotated": annotated, "reference_count": n,
            "reference_tumor_patches": int((tumor > 0).sum()), "train_arm": args.train_arm,
        }
        for variant, control, draw, index in bags:
            selected = features[index]
            extra = {
                "variant": variant, "control": control, "draw": draw,
                "selected_count": len(index), "selected_tumor_patches": int((tumor[index] > 0).sum()),
            }
            for seed, model in models.items():
                rows.append({**base, **extra, "seed": seed, "probability": predict(model, selected, device)})
        if (position + 1) % 20 == 0 or position + 1 == len(frame):
            print(f"{args.output.name}: {position + 1}/{len(frame)} slides", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(args.output)


if __name__ == "__main__":
    main()
