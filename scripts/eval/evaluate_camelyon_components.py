#!/usr/bin/env python3
"""Evaluate a post-hoc tissue-component selector and exact-cardinality controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import h5py
import pandas as pd
import torch

from bagshift.camelyon.data import tissue_component_indices
from bagshift.panda.model import PandaMIL
from bagshift.policies import stable_seed


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEEDS = (3407, 2027, 17, 101, 911)
DEFAULT_COMPONENTS = (1, 2, 3, 5, 10)


def load_models(checkpoint_pattern: str, seeds: tuple[int, ...], device: torch.device):
    models = {}
    checkpoints = {}
    for seed in seeds:
        path = ROOT / checkpoint_pattern.format(seed=seed)
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model = PandaMIL(**checkpoint["config"]["model"])
        model.load_state_dict(checkpoint["model"])
        model.eval().to(device)
        models[seed] = model
        checkpoints[str(seed)] = str(path.relative_to(ROOT))
    return models, checkpoints


@torch.inference_mode()
def predict(model: PandaMIL, features: torch.Tensor, device: torch.device) -> float:
    bag = features.unsqueeze(0).to(device, non_blocking=True)
    mask = torch.ones((1, len(features)), dtype=torch.bool, device=device)
    _, logits, _ = model.encode(bag, mask)
    return float(logits.softmax(-1)[0, 1].cpu())


def record_rows(
    models,
    features,
    tumor_fraction,
    indices,
    row,
    policy,
    components,
    draw,
    device,
):
    selected = features[indices]
    selected_tumor = tumor_fraction[indices]
    for seed, model in models.items():
        yield {
            "seed": seed,
            "draw": draw,
            "policy": policy,
            "components": components,
            "slide_id": str(row.slide_id),
            "label": int(row.label),
            "stage": str(row.get("stage", "unknown")),
            "probability": predict(model, selected, device),
            "selected_count": int(len(indices)),
            "reference_count": int(len(features)),
            "selected_fraction": float(len(indices) / len(features)),
            "selected_tumor_patches": int((selected_tumor > 0).sum()),
            "reference_tumor_patches": int((tumor_fraction > 0).sum()),
            "selected_tumor_fraction_sum": float(selected_tumor.sum()),
            "reference_tumor_fraction_sum": float(tumor_fraction.sum()),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--test-csv", default=ROOT.parents[1] / "datasets/CAMELYON/CAMELYON16_features_bagshift/splits/test.csv", type=Path
    )
    parser.add_argument(
        "--feature-dir", default=ROOT.parents[1] / "datasets/CAMELYON/CAMELYON16_features_bagshift/features", type=Path
    )
    parser.add_argument(
        "--checkpoint-pattern",
        default="artifacts/checkpoints/camelyon16_reference_s{seed}/best.pt",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--components", nargs="+", type=int, default=DEFAULT_COMPONENTS)
    parser.add_argument("--draws", type=int, default=10)
    parser.add_argument("--selector-seed", type=int, default=2718)
    parser.add_argument(
        "--output-dir", default=ROOT / "artifacts/results/camelyon16/components", type=Path
    )
    args = parser.parse_args()

    seeds = tuple(args.seeds)
    component_counts = tuple(args.components)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, checkpoints = load_models(args.checkpoint_pattern, seeds, device)
    frame = pd.read_csv(args.test_csv, dtype={"slide_id": str})
    rows = []
    for position, row in frame.iterrows():
        feature_path = args.feature_dir / f"{row.slide_id}.h5"
        with h5py.File(feature_path, "r") as handle:
            features = torch.from_numpy(handle["features"][:]).float()
            coords = torch.from_numpy(handle["coords"][:]).long()
            tumor_fraction = torch.from_numpy(handle["tumor_fraction"][:]).float()
            grid_step = int(handle.attrs["level0_span"])

        full_index = torch.arange(len(features), dtype=torch.long)
        rows.extend(record_rows(
            models, features, tumor_fraction, full_index, row, "full", 0, -1, device
        ))
        for count in component_counts:
            component_index = tissue_component_indices(coords, count, grid_step=grid_step)
            rows.extend(record_rows(
                models, features, tumor_fraction, component_index, row,
                "tissue_components", count, -1, device,
            ))
            for draw in range(args.draws):
                rng = random.Random(stable_seed(
                    args.selector_seed, draw, str(row.slide_id), f"component_random_k{count}"
                ))
                random_index = torch.tensor(
                    sorted(rng.sample(range(len(features)), len(component_index))), dtype=torch.long
                )
                rows.extend(record_rows(
                    models, features, tumor_fraction, random_index, row,
                    "component_matched_random", count, draw, device,
                ))
        if (position + 1) % 10 == 0 or position + 1 == len(frame):
            print(f"evaluated {position + 1}/{len(frame)} slides", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = pd.DataFrame(rows)
    records.to_csv(args.output_dir / "slide_records.csv", index=False)
    manifest = {
        "status": "post_hoc_exploratory",
        "reason": (
            "The component family was selected after feasibility inspection of official-test "
            "lesion metadata; the complete K curve and all matched controls are reported."
        ),
        "selector": (
            "Retain patches in the K largest 8-connected components of the tissue-filtered "
            "extraction grid; ties use the lowest original patch index."
        ),
        "matched_control": "Uniformly sample the exact retained cardinality for each slide and K.",
        "component_counts": list(component_counts),
        "draws": args.draws,
        "selector_seed": args.selector_seed,
        "model_seeds": list(seeds),
        "checkpoints": checkpoints,
        "n_slides": int(len(frame)),
        "records": "slide_records.csv",
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(args.output_dir / "slide_records.csv")


if __name__ == "__main__":
    main()
