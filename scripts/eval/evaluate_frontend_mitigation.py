#!/usr/bin/env python3
"""Plan C (P0-d): Same-budget mitigation comparison against front-end bag caps (512 & 128)
and K1 boundary control, with per-slide wall-clock timing and GPU memory measurement.

Scores frozen reference Attention-MIL checkpoints on the same slides and budgets:
  - full (deployed reference)
  - cap{B}_random (exact same RNG as evaluate_frontend_shift.py P1 M2)
  - cap{B}_stratified (coordinates-only spatial_stratified)
  - cap{B}_kcenter (features-only greedy cosine k-center)
  - cap{B}_topk (model-dependent attention top-B from same-seed reference model)
  - K1 (keep largest tissue component) and K1_kcenter512 (boundary check: k-center after K1)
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
import pandas as pd
import torch

from bagshift.camelyon.data import tissue_component_indices
from bagshift.panda.data import select_instances
from bagshift.policies import stable_seed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_camelyon_components import load_models, predict  # noqa: E402


@torch.no_grad()
def attention_topk_indices(model, features: torch.Tensor, keep: int, device: torch.device) -> tuple[torch.Tensor, float]:
    t0 = time.perf_counter()
    x = features.unsqueeze(0).to(device)
    mask = torch.ones((1, len(features)), dtype=torch.bool, device=device)
    _, _, attn = model.encode(x, mask)
    idx = torch.sort(attn.reshape(-1).float().cpu(), descending=True, stable=True).indices[:keep]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return idx.sort().values, (time.perf_counter() - t0) * 1000.0


def random_index(n: int, k: int, seed: int, draw: int, slide_id: str, tag: str) -> torch.Tensor:
    rng = random.Random(stable_seed(seed, draw, slide_id, tag))
    return torch.tensor(sorted(rng.sample(range(n), k)), dtype=torch.long)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-csv", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-pattern", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[3407, 2027, 17, 101, 911])
    parser.add_argument("--budgets", nargs="+", type=int, default=[512, 128])
    parser.add_argument("--draws", type=int, default=10)
    parser.add_argument("--selector-seed", type=int, default=2718)
    parser.add_argument("--measure-timing", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timing-output", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, _ = load_models(args.checkpoint_pattern, tuple(args.seeds), device)
    frame = pd.read_csv(args.test_csv, dtype={"slide_id": str})
    rows = []
    timing_rows = []

    for position, row in frame.iterrows():
        sid = str(row.slide_id)
        with h5py.File(io.BytesIO((args.feature_dir / f"{sid}.h5").read_bytes()), "r") as handle:
            features = torch.from_numpy(handle["features"][:]).float()
            coords = torch.from_numpy(handle["coords"][:]).long()
            tumor = torch.from_numpy(handle["tumor_fraction"][:]).float()
            annotated = bool(handle.attrs["annotation_available"])
            grid_step = int(handle.attrs["level0_span"])
        n = len(features)
        gpu_features = features.to(device)

        base = {
            "slide_id": sid, "label": int(row.label), "stage": str(row.get("stage", "unknown")),
            "center": int(row.get("center", -1)), "patient": str(row.get("patient", sid)),
            "annotated": annotated, "reference_count": n,
            "reference_tumor_patches": int((tumor > 0).sum()), "train_arm": "full",
        }

        # Deterministic bags: full and K1
        k1_idx = tissue_component_indices(coords, 1, grid_step=grid_step)
        shared_bags: list[tuple[str, int, torch.Tensor]] = [
            ("full", -1, torch.arange(n)),
            ("K1", -1, k1_idx),
        ]

        # Timing accumulators for draw 0 on this slide (first seed for MIL)
        slide_timing: dict[str, float] = {"slide_id": sid, "n_patches": n}

        for budget in args.budgets:
            keep = min(budget, n)
            for d in range(args.draws):
                # 1. random (exact match to evaluate_frontend_shift.py P1 M2)
                t0 = time.perf_counter()
                r_idx = random_index(n, keep, args.selector_seed, d, sid, f"infer_cap{budget}")
                t_rand = (time.perf_counter() - t0) * 1000.0
                shared_bags.append((f"cap{budget}_random", d, r_idx))

                # 2. spatial_stratified (coordinates only)
                s_seed = stable_seed(args.selector_seed, d, sid, f"mit_strat{budget}")
                t0 = time.perf_counter()
                _, _, st_idx = select_instances(
                    features, coords, {"name": "spatial_stratified", "budget": keep}, s_seed, return_indices=True
                )
                t_strat = (time.perf_counter() - t0) * 1000.0
                shared_bags.append((f"cap{budget}_stratified", d, st_idx))

                # 3. feature_kcenter (GPU cosine farthest-point)
                k_seed = stable_seed(args.selector_seed, d, sid, f"mit_kcenter{budget}")
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                _, _, kc_idx = select_instances(
                    gpu_features, coords, {"name": "feature_kcenter", "budget": keep}, k_seed, return_indices=True
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t_kc = (time.perf_counter() - t0) * 1000.0
                shared_bags.append((f"cap{budget}_kcenter", d, kc_idx.cpu()))

                if args.measure_timing and d == 0:
                    slide_timing[f"select_ms_random_{budget}"] = t_rand
                    slide_timing[f"select_ms_stratified_{budget}"] = t_strat
                    slide_timing[f"select_ms_kcenter_{budget}"] = t_kc

        # Boundary control: kcenter 512 applied AFTER K1 already dropped other components
        k1_keep = min(512, len(k1_idx))
        k1_gpu = gpu_features[k1_idx]
        k1_coords = coords[k1_idx]
        for d in range(args.draws):
            k_seed = stable_seed(args.selector_seed, d, sid, "mit_K1_kcenter512")
            _, _, sub_idx = select_instances(
                k1_gpu, k1_coords, {"name": "feature_kcenter", "budget": k1_keep}, k_seed, return_indices=True
            )
            shared_bags.append(("K1_kcenter512", d, k1_idx[sub_idx.cpu()]))

        # Score all shared bags across all seeds
        first_seed = args.seeds[0]
        for variant, draw, index in shared_bags:
            selected = features[index]
            extra = {
                "variant": variant, "control": False, "draw": draw,
                "selected_count": len(index), "selected_tumor_patches": int((tumor[index] > 0).sum()),
            }
            for seed, model in models.items():
                if args.measure_timing and seed == first_seed and draw in (-1, 0) and variant in (
                    "full", "cap512_random", "cap128_random"
                ):
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    prob = predict(model, selected, device)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    slide_timing[f"mil_ms_{variant}"] = (time.perf_counter() - t0) * 1000.0
                else:
                    prob = predict(model, selected, device)
                rows.append({**base, **extra, "seed": seed, "probability": prob})

        # Model-dependent attention top-k for each budget and each seed
        for seed, model in models.items():
            # Compute full attention once per seed
            t0 = time.perf_counter()
            x = gpu_features.unsqueeze(0)
            mask = torch.ones((1, n), dtype=torch.bool, device=device)
            with torch.no_grad():
                _, _, attn = model.encode(x, mask)
            order = torch.sort(attn.reshape(-1).float().cpu(), descending=True, stable=True).indices
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_attn = (time.perf_counter() - t0) * 1000.0
            if args.measure_timing and seed == first_seed:
                slide_timing["select_ms_topk_attn"] = t_attn
            for budget in args.budgets:
                keep = min(budget, n)
                idx = order[:keep].sort().values
                prob = predict(model, features[idx], device)
                rows.append({
                    **base,
                    "variant": f"cap{budget}_topk", "control": False, "draw": -1,
                    "selected_count": len(idx), "selected_tumor_patches": int((tumor[idx] > 0).sum()),
                    "seed": seed, "probability": prob,
                })

        if args.measure_timing:
            if device.type == "cuda":
                slide_timing["peak_gpu_mb"] = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            timing_rows.append(slide_timing)

        if (position + 1) % 20 == 0 or position + 1 == len(frame):
            print(f"{args.output.name}: {position + 1}/{len(frame)} slides", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    if args.measure_timing and args.timing_output:
        args.timing_output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(timing_rows).to_csv(args.timing_output, index=False)
        summary = {k: {"median": float(pd.Series([r[k] for r in timing_rows]).median()),
                       "mean": float(pd.Series([r[k] for r in timing_rows]).mean()),
                       "p95": float(pd.Series([r[k] for r in timing_rows]).quantile(0.95))}
                   for k in timing_rows[0] if k != "slide_id"}
        args.timing_output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
