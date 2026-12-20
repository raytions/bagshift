#!/usr/bin/env python3
"""Analyze Patho-Bench matched train+test cap-2048 experiment (P0-2b).

Evaluates ABMIL trained with per-epoch dynamic 2,048-patch resampling on:
  - Matched train-2048 + infer-2048 vs. full-trained + infer-full (actual Patho-Bench setting)
  - M2: train-2048 + infer-full vs. full-trained + infer-full
  - M3: train-2048 (infer-full minus infer-2048)
  - M1 stress test: full-trained + infer-2048 vs. full-trained + infer-full (for comparison)

Uses the exact unified single-draw paired bootstrap protocol and deterministic
cohort-keyed RNG seeds from summarize_frontend_shift_unified.py (patient-group
cluster bootstrap on CAMELYON17).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))

from summarize_frontend_shift_unified import (  # noqa: E402
    analyse_group,
    cohort_rng,
    combine,
)


def ece_10bin(probs: np.ndarray, labels: np.ndarray) -> float:
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    n = len(labels)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs < hi) if hi < 1.0 else (probs >= lo) & (probs <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(labels[mask].mean()) - float(probs[mask].mean()))
    return float(ece)


def calibration_single_draw(df: pd.DataFrame, key: tuple[str, bool, str]) -> dict[str, float]:
    variant, control, arm = key
    sub = df[(df.variant == variant) & (df.control == control) & (df.train_arm == arm)]
    briers, eces = [], []
    for (_, _, _), grp in sub.groupby(["center", "seed", "draw"]):
        p = grp["probability"].to_numpy(dtype=float)
        y = grp["label"].to_numpy(dtype=float)
        briers.append(float(np.mean((p - y) ** 2)))
        eces.append(ece_10bin(p, y))
    return {"brier": float(np.mean(briers)), "ece": float(np.mean(eces))}


def summarize_cohort(df: pd.DataFrame, rng_name: str) -> dict:
    contrasts = [
        ("Matched: train 2048, infer 2048 - full", ("cap2048", False, "cap2048_dyn"), ("full", False, "full")),
        ("M2: train 2048, infer full - full", ("full", False, "cap2048_dyn"), ("full", False, "full")),
        ("M3: train 2048, infer full - infer 2048", ("full", False, "cap2048_dyn"), ("cap2048", False, "cap2048_dyn")),
        ("M1 stress: train full, infer 2048 - full", ("cap2048", False, "full"), ("full", False, "full")),
    ]
    groups = {
        int(c): analyse_group(g, contrasts, cohort_rng(rng_name, int(c)), "single_draw")
        for c, g in df.groupby("center")
    }
    out = {
        "contrasts": {name: combine(groups, name) for name, *_ in contrasts},
        "calibration": {
            "full": calibration_single_draw(df, ("full", False, "full")),
            "matched_2048": calibration_single_draw(df, ("cap2048", False, "cap2048_dyn")),
            "m2_train2048_inferfull": calibration_single_draw(df, ("full", False, "cap2048_dyn")),
            "m1_trainfull_infer2048": calibration_single_draw(df, ("cap2048", False, "full")),
        },
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, default=ROOT / "artifacts/results/review3/pathobench_cap2048")
    parser.add_argument("--caps-dir", type=Path, default=ROOT / "artifacts/results/review3/caps_1000_2048")
    parser.add_argument("--c16-uni2-p1", type=Path, default=ROOT / "artifacts/results/review3/c16_valloss/p1_c16_full.csv")
    parser.add_argument("--c16-v2-p1", type=Path, default=ROOT / "artifacts/results/frontend_shift_c/p0d_records/c16_virchow2.csv")
    parser.add_argument("--c17-p1-dir", type=Path, default=ROOT / "artifacts/results/frontend_shift_pilot/p1_records")
    args = parser.parse_args()

    def load_merged(files: list[Path]) -> pd.DataFrame:
        dfs = [pd.read_csv(f, dtype={"slide_id": str, "patient": str}) for f in files if f.exists()]
        df = pd.concat(dfs, ignore_index=True)
        return df.drop_duplicates(subset=["slide_id", "train_arm", "variant", "control", "draw", "seed"], keep="first")

    c16_u = load_merged([
        args.dir / "p1_c16_uni2_train2048.csv",
        args.caps_dir / "p1_c16_uni2_caps1k2k.csv",
        args.c16_uni2_p1,
    ])
    c16_v = load_merged([
        args.dir / "p1_c16_virchow2_train2048.csv",
        args.caps_dir / "p1_c16_virchow2_caps1k2k.csv",
        args.c16_v2_p1,
    ])
    c17_u = load_merged(
        [args.dir / f"p1_c17_loco{c}_train2048.csv" for c in range(5)]
        + [args.caps_dir / f"p1_c17_loco{c}_caps1k2k.csv" for c in range(5)]
        + [args.c17_p1_dir / f"c17_center{c}_trainfull.csv" for c in range(5)]
    )

    payload = {
        "CAMELYON16_UNI2": summarize_cohort(c16_u, "CAMELYON16"),
        "CAMELYON16_Virchow2": summarize_cohort(c16_v, "CAMELYON16_Virchow2"),
        "CAMELYON17_UNI2": summarize_cohort(c17_u, "CAMELYON17"),
    }

    lines = ["# Patho-Bench Matched Train+Test Cap-2048 Experiment (P0-2b)", ""]
    for co, res in payload.items():
        lines.append(f"## {co}")
        lines.append("| Contrast | ΔAUROC [95% CI] | ΔBAcc | ΔSens | ΔSpec | ΔSmall |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for name, d in res["contrasts"].items():
            a = d["auroc"]
            lines.append(
                f"| {name} | {a['estimate']:+.2f} [{a['ci_low']:.2f}, {a['ci_high']:.2f}] | "
                f"{d['bacc']['estimate']:+.2f} | {d['sens']['estimate']:+.2f} | "
                f"{d['spec']['estimate']:+.2f} | {d['small_sens']['estimate']:+.2f} |"
            )
        cal = res["calibration"]
        lines.append("")
        lines.append("Calibration (raw single-draw Brier / 10-bin ECE):")
        for k, v in cal.items():
            lines.append(f"- `{k}`: Brier {v['brier']:.4f}, ECE {v['ece']:.4f}")
        lines.append("")

    args.dir.mkdir(parents=True, exist_ok=True)
    (args.dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (args.dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
