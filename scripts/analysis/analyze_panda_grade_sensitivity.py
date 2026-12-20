#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np


def keyed(records: list[dict]) -> dict[str, dict]:
    result = {str(row["slide_id"]): row for row in records}
    if len(result) != len(records):
        raise ValueError("duplicate slide_id")
    return result


def one_seed(path: Path, iterations: int) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    full = keyed(data["policies"]["full"]["records"])
    spatial = keyed(data["policies"]["spatial_window_128"]["records"])
    if full.keys() != spatial.keys():
        raise ValueError(f"policy records do not align in {path}")
    rows = []
    for slide_id in sorted(full):
        a, b = full[slide_id], spatial[slide_id]
        if a["label"] != b["label"] or a["provider"] != b["provider"]:
            raise ValueError(f"metadata mismatch for {slide_id}")
        label = int(a["label"])
        full_pred, spatial_pred = int(a["prediction"]), int(b["prediction"])
        rows.append({
            "label": label, "provider": a["provider"],
            "full_abs_error": abs(full_pred - label),
            "spatial_abs_error": abs(spatial_pred - label),
            "full_wrong": int(full_pred != label),
            "spatial_wrong": int(spatial_pred != label),
            "signed_prediction_shift": spatial_pred - full_pred,
        })
    match = re.search(r"_s(\d+)(?:_|$)", path.stem)
    if match is None:
        raise ValueError(f"cannot infer seed from {path.name}")
    rng = np.random.default_rng(int(match.group(1)))
    by_grade = {}
    for grade in range(6):
        group = [row for row in rows if row["label"] == grade]
        mae_delta = np.asarray(
            [row["spatial_abs_error"] - row["full_abs_error"] for row in group], dtype=float
        )
        error_delta = np.asarray(
            [row["spatial_wrong"] - row["full_wrong"] for row in group], dtype=float
        )
        boot_mae = np.empty(iterations)
        boot_error = np.empty(iterations)
        for index in range(iterations):
            sample = rng.integers(0, len(group), size=len(group))
            boot_mae[index] = mae_delta[sample].mean()
            boot_error[index] = error_delta[sample].mean()
        by_grade[str(grade)] = {
            "n": len(group),
            "full_mae": float(np.mean([row["full_abs_error"] for row in group])),
            "spatial_mae": float(np.mean([row["spatial_abs_error"] for row in group])),
            "delta_mae": float(mae_delta.mean()),
            "delta_mae_ci_95": np.quantile(boot_mae, [0.025, 0.975]).tolist(),
            "full_error_rate": float(np.mean([row["full_wrong"] for row in group])),
            "spatial_error_rate": float(np.mean([row["spatial_wrong"] for row in group])),
            "delta_error_rate": float(error_delta.mean()),
            "delta_error_rate_ci_95": np.quantile(boot_error, [0.025, 0.975]).tolist(),
            "mean_signed_prediction_shift": float(np.mean(
                [row["signed_prediction_shift"] for row in group]
            )),
        }
    return {"file": str(path), "n": len(rows), "by_grade": by_grade}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--files", nargs="+", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seeds = [one_seed(path, args.iterations) for path in args.files]
    aggregate = {}
    for grade in range(6):
        entries = [seed["by_grade"][str(grade)] for seed in seeds]
        aggregate[str(grade)] = {
            "n_per_seed": [entry["n"] for entry in entries],
            "mean_delta_mae": float(np.mean([entry["delta_mae"] for entry in entries])),
            "sample_sd_delta_mae": float(np.std(
                [entry["delta_mae"] for entry in entries], ddof=1
            )),
            "mean_delta_error_rate": float(np.mean(
                [entry["delta_error_rate"] for entry in entries]
            )),
            "sample_sd_delta_error_rate": float(np.std(
                [entry["delta_error_rate"] for entry in entries], ddof=1
            )),
            "mean_signed_prediction_shift": float(np.mean(
                [entry["mean_signed_prediction_shift"] for entry in entries]
            )),
        }
    result = {
        "definition": "paired spatial minus full per-slide grade error; positive is worse",
        "bootstrap": "within-grade slide bootstrap, reported separately by trained seed",
        "seeds": seeds,
        "three_seed_aggregate": aggregate,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
