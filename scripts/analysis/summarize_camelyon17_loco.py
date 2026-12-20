#!/usr/bin/env python3
"""CAMELYON17 leave-one-center-out audit (protocol: docs/46).

Per held-out center: case-level paired bootstrap + Holm over 13 contrasts
(confirmatory_holm_bootstrap.run_coverage). Pooled: mean over centers of each
contrast with the number of centers sharing its sign.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("chb", ROOT / "scripts/analysis/confirmatory_holm_bootstrap.py")
chb = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(chb)

OUT = ROOT / "artifacts/results/camelyon17_loco"
SEEDS = (3407, 2027, 17, 101, 911)
CENTERS = range(5)


def main() -> None:
    per_center, text = {}, ["# CAMELYON17 leave-one-center-out: per-center tables\n"]
    for c in CENTERS:
        tags = [f"c17_center{c}_reference", f"c17_center{c}_matched"]
        result, md = chb.run_coverage(OUT, tags, SEEDS, [tags[::-1]], cluster_by_patient=True)
        per_center[c] = result
        text.append(f"## Held-out center {c}\n\n{md}")
    pooled = {}
    for metric in ("auroc", "balanced_accuracy"):
        cells, contrasts = {}, {}
        for c, result in per_center.items():
            for name, cell in result[metric]["cells"].items():
                cells.setdefault(name.replace(f"center{c}_", ""), []).append(cell["mean"])
            for row in result[metric]["contrasts"]:
                key = row["id"].replace(f"center{c}_", "")
                contrasts.setdefault(key, []).append((row["delta"], row["significant_holm_0.05"]))
        pooled[metric] = {
            "cells": {k: {"mean": float(np.mean(v)), "per_center": v} for k, v in cells.items()},
            "contrasts": {
                k: {"mean": float(np.mean([d for d, _ in v])), "per_center": [d for d, _ in v],
                    "centers_same_sign": int(sum(np.sign(d) == np.sign(np.mean([x for x, _ in v])) for d, _ in v)),
                    "centers_holm_significant": int(sum(s for _, s in v))}
                for k, v in contrasts.items()
            },
        }
    lines = ["# Pooled over held-out centers (mean of per-center values, ×100)\n"]
    for metric, block in pooled.items():
        lines += [f"## {metric}\n", "| cell | mean | per center 0..4 |", "|---|---:|---|"]
        lines += [f"| {k} | {100 * v['mean']:.2f} | " + ", ".join(f"{100 * x:.1f}" for x in v["per_center"]) + " |"
                  for k, v in block["cells"].items()]
        lines += ["", "| contrast | mean Δ | per center 0..4 | same sign | Holm-sig. centers |", "|---|---:|---|---:|---:|"]
        lines += [f"| {k} | {100 * v['mean']:+.2f} | " + ", ".join(f"{100 * x:+.1f}" for x in v["per_center"])
                  + f" | {v['centers_same_sign']}/5 | {v['centers_holm_significant']}/5 |" for k, v in block["contrasts"].items()]
        lines.append("")
    (OUT / "loco_holm_bootstrap.json").write_text(json.dumps({"per_center": per_center, "pooled": pooled}, indent=2))
    (OUT / "loco_per_center.md").write_text("\n".join(text))
    (OUT / "loco_pooled.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
