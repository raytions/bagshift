#!/usr/bin/env python3
"""Front-end pilot P2 (docs/47): replay plain Otsu (no black-padding fallback) on the 6
CAMELYON17 center-0 scans where it keeps almost no tissue, and score both bags with the
fold-0 reference checkpoints. An empty plain-Otsu bag counts as a failed slide.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import h5py
import numpy as np
import openslide
import pandas as pd
import torch

from bagshift.camelyon.extract_features import build_uni2, choose_read_geometry, extract_slide, grid_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_camelyon_components import ROOT, load_models, predict  # noqa: E402

C17 = Path(os.environ.get("BAGSHIFT_DATA_ROOT", "./data")) / "CAMELYON17"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts/results/frontend_shift_pilot/p2_black_edge")
    args = parser.parse_args()
    base = C17 / "features_bagshift"
    survey = pd.read_csv(base / "mask_survey.csv")
    affected = survey[survey.n_otsu < 0.5 * survey.n_ignore_black].slide_id.tolist()
    meta = pd.read_csv(base / "splits/all.csv").set_index("slide_id")
    device = torch.device("cuda")
    feature_dir = args.out_dir / "plain_otsu_features"
    feature_dir.mkdir(parents=True, exist_ok=True)
    encoder = build_uni2(ROOT.parents[1] / "models/UNI2/pytorch_model.bin", device)
    rows = []
    for sid in affected:
        row = meta.loc[sid]
        out = feature_dir / f"{sid}.h5"
        slide = openslide.OpenSlide(row.wsi_path)
        _, _, span, _, _ = choose_read_geometry(slide, 0.5, 256)
        coords, tissue, _ = grid_coordinates(slide, span, 0.5, ignore_black=False)
        if coords and not out.exists():
            seed_file = feature_dir / f"{sid}.coords.h5"
            with h5py.File(seed_file, "w") as handle:
                handle["coords"] = np.asarray(coords, dtype=np.int64)
                handle["tissue_fraction"] = tissue
                handle["tumor_fraction"] = np.zeros(len(coords), dtype=np.float32)
                handle.attrs.update({"level0_span": span, "annotation_available": False, "tissue_mask": "otsu"})
            extract_slide(Path(row.wsi_path), out, C17 / "training/lesion_annotations.zip", encoder, device,
                          64, 256, 0.5, 0.5, "uni2", seed_file)
            seed_file.unlink()
        with h5py.File(base / f"features/{sid}.h5", "r") as handle:
            fallback = torch.from_numpy(handle["features"][:]).float()
            fallback_coords = {tuple(c) for c in handle["coords"][:].tolist()}
        plain = None
        if coords:
            with h5py.File(out, "r") as handle:
                plain = torch.from_numpy(handle["features"][:]).float()
        rows.append({
            "slide_id": sid, "label": int(row.label), "stage": row.stage,
            "plain_otsu_patches": len(coords), "fallback_patches": len(fallback),
            "plain_in_fallback": sum(tuple(c) in fallback_coords for c in coords),
            "plain": plain,
            "fallback": fallback,
        })
    del encoder
    models, _ = load_models("artifacts/checkpoints/camelyon17_loco0_reference_s{seed}/best.pt",
                            (3407, 2027, 17, 101, 911), device)
    for r in rows:
        fallback, plain = r.pop("fallback"), r.pop("plain")
        r["p_fallback"] = float(np.mean([predict(m, fallback, device) for m in models.values()]))
        r["p_plain"] = float(np.mean([predict(m, plain, device) for m in models.values()])) if plain is not None else None
        r["failed_plain"] = plain is None
        r["call_fallback"] = int(r["p_fallback"] >= 0.5)
        r["call_plain"] = None if plain is None else int(r["p_plain"] >= 0.5)
    frame = pd.DataFrame(rows)
    frame.to_csv(args.out_dir / "slides.csv", index=False)
    print(frame.to_string())
    (args.out_dir / "slides.json").write_text(json.dumps(rows, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
