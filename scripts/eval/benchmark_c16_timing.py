#!/usr/bin/env python3
"""Clean single-slide latency and peak GPU memory benchmark on all 129 CAMELYON16 test slides.

Benchmarks each selector and ABMIL forward pass under explicitly declared hardware/implementation:
  - random_512 / random_128: CPU Python random.sample (coordinates/indices only, pre-encoding)
  - stratified_512 / stratified_128: CPU vectorized NumPy lexsort (coordinates only, pre-encoding)
  - kcenter_512 / kcenter_128: GPU PyTorch greedy cosine farthest-point (post-encoding features)
  - topk_attn: GPU PyTorch full-bag ABMIL attention pass + sort (post-encoding features)
  - mil_full / mil_cap512 / mil_cap128: GPU PyTorch gated ABMIL forward pass (post-encoding)

Run on an idle GPU/CPU node for reproducible wall-clock measurements.
"""
from __future__ import annotations

import io
import json
import random
import sys
import time
from pathlib import Path

import h5py
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/eval"))

from bagshift.panda.data import select_instances  # noqa: E402
from bagshift.policies import stable_seed  # noqa: E402
from evaluate_camelyon_components import load_models, predict  # noqa: E402


def random_index(n: int, k: int, seed: int, draw: int, slide_id: str, tag: str) -> torch.Tensor:
    rng = random.Random(stable_seed(seed, draw, slide_id, tag))
    return torch.tensor(sorted(rng.sample(range(n), k)), dtype=torch.long)


def main() -> None:
    test_csv = ROOT.parents[1] / "datasets/CAMELYON/CAMELYON16_features_bagshift/splits/test.csv"
    feature_dir = ROOT.parents[1] / "datasets/CAMELYON/CAMELYON16_features_bagshift/features"
    out_dir = ROOT / "artifacts/results/frontend_shift_c/p0d_records"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, _ = load_models("artifacts/checkpoints/camelyon16_reference_s{seed}/best.pt", (3407,), device)
    model = models[3407]
    frame = pd.read_csv(test_csv, dtype={"slide_id": str})

    # Preload all 129 test slides into RAM so NAS I/O never perturbs CPU/GPU timings
    slides_data: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    for _, row in frame.iterrows():
        sid = str(row.slide_id)
        with h5py.File(io.BytesIO((feature_dir / f"{sid}.h5").read_bytes()), "r") as handle:
            features = torch.from_numpy(handle["features"][:]).float()
            coords = torch.from_numpy(handle["coords"][:]).long()
        slides_data.append((sid, features, coords))

    # Thorough CPU + CUDA warmup across all operations and budgets
    _, wf, wc = slides_data[0]
    w_dummy = torch.empty((len(wf), 0), dtype=torch.float32)
    wf_gpu = wf.to(device)
    for _ in range(5):
        for b in (512, 128):
            k = min(b, len(wf))
            _ = random_index(len(wf), k, 2718, 0, "warmup", f"infer_cap{b}")
            _ = select_instances(w_dummy, wc, {"name": "spatial_stratified", "budget": k}, 1, return_indices=True)
            _ = select_instances(wf_gpu, wc, {"name": "feature_kcenter", "budget": k}, 1, return_indices=True)
            _ = predict(model, wf[:k], device)
        _ = predict(model, wf, device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    rows = []
    for sid, features, coords in slides_data:
        n = len(features)
        dummy_feats = torch.empty((n, 0), dtype=torch.float32)  # pure coordinate-only timing
        gpu_features = features.to(device)

        rec: dict[str, float | str | int] = {"slide_id": sid, "n_patches": n}
        # 1) CPU pre-encoding selectors (isolated from heavy GPU kernels)
        r_indices: dict[int, torch.Tensor] = {}
        for budget in (512, 128):
            keep = min(budget, n)
            t0 = time.perf_counter()
            r_idx = random_index(n, keep, 2718, 0, sid, f"infer_cap{budget}")
            rec[f"select_ms_random_{budget}_cpu"] = (time.perf_counter() - t0) * 1000.0
            r_indices[budget] = r_idx

            s_seed = stable_seed(2718, 0, sid, f"mit_strat{budget}")
            t0 = time.perf_counter()
            _, _, _ = select_instances(
                dummy_feats, coords, {"name": "spatial_stratified", "budget": keep}, s_seed, return_indices=True
            )
            rec[f"select_ms_stratified_{budget}_cpu_vec"] = (time.perf_counter() - t0) * 1000.0

        # 2) GPU post-encoding selectors and MIL forward passes
        for budget in (512, 128):
            keep = min(budget, n)
            k_seed = stable_seed(2718, 0, sid, f"mit_kcenter{budget}")
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _, _, _ = select_instances(
                gpu_features, coords, {"name": "feature_kcenter", "budget": keep}, k_seed, return_indices=True
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            rec[f"select_ms_kcenter_{budget}_gpu"] = (time.perf_counter() - t0) * 1000.0

            sub_f = features[r_indices[budget]]
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _ = predict(model, sub_f, device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            rec[f"mil_ms_cap{budget}_gpu"] = (time.perf_counter() - t0) * 1000.0

        # 3) Single-model 10-draw random cap-512 averaging (select + H2D + MIL x 10 draws)
        keep512 = min(512, n)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for d in range(10):
            d_idx = random_index(n, keep512, 2718, d, sid, "infer_cap512")
            _ = predict(model, features[d_idx], device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        rec["total_ms_random512_10draw_gpu"] = (time.perf_counter() - t0) * 1000.0

        # Full-bag ABMIL forward pass (CPU->GPU H2D + forward, matching evaluate_frontend_mitigation.py)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        _ = predict(model, features, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        rec["mil_ms_full_h2d_gpu"] = (time.perf_counter() - t0) * 1000.0

        # Full-bag ABMIL forward pass (GPU-resident features, pure compute)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            x = gpu_features.unsqueeze(0)
            mask = torch.ones((1, n), dtype=torch.bool, device=device)
            logits, _, _ = model.encode(x, mask)
            _ = torch.softmax(logits, dim=1)[0, 1].item()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        rec["mil_ms_full_gpu_resident"] = (time.perf_counter() - t0) * 1000.0

        # Attention top-k (full-bag attention pass + sort on GPU->CPU)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            x = gpu_features.unsqueeze(0)
            mask = torch.ones((1, n), dtype=torch.bool, device=device)
            _, _, attn = model.encode(x, mask)
            _ = torch.sort(attn.reshape(-1).float().cpu(), descending=True, stable=True).indices
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        rec["select_ms_topk_attn_gpu"] = (time.perf_counter() - t0) * 1000.0

        if device.type == "cuda":
            rec["peak_gpu_mb"] = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        rows.append(rec)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "timing_c16_uni2_vectorized.csv", index=False)
    summary = {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "n_slides": int(len(df)),
        "metrics": {
            col: {
                "median": float(df[col].median()),
                "mean": float(df[col].mean()),
                "p95": float(df[col].quantile(0.95)),
            }
            for col in df.columns if col != "slide_id"
        },
    }
    (out_dir / "timing_c16_uni2_vectorized.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
