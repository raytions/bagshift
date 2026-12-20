from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def build_splits(data_root: Path, output_dir: Path, seed: int = 3407) -> dict[str, int]:
    """Create a frozen stratified development split and retain the official test set."""
    records: list[dict[str, object]] = []
    for label_name, label in (("normal", 0), ("tumor", 1)):
        for path in sorted((data_root / "training" / label_name).glob("*.tif")):
            records.append({
                "slide_id": path.stem,
                "label": label,
                "stage": "none" if label == 0 else "tumor",
                "wsi_path": str(path.resolve()),
                "official_split": "training",
            })
    development = pd.DataFrame(records)
    train_index, val_index = train_test_split(
        development.index,
        test_size=0.20,
        random_state=seed,
        shuffle=True,
        stratify=development["label"],
    )
    train = development.loc[sorted(train_index)].reset_index(drop=True)
    val = development.loc[sorted(val_index)].reset_index(drop=True)

    reference = pd.read_csv(
        data_root / "testing" / "reference.csv",
        header=None,
        names=["slide_id", "diagnosis", "subtype", "stage"],
    )
    reference["slide_id"] = reference.slide_id.astype(str)
    reference["label"] = reference.diagnosis.str.lower().eq("tumor").astype(int)
    reference["wsi_path"] = reference.slide_id.map(
        lambda value: str((data_root / "testing" / "images" / f"{value}.tif").resolve())
    )
    reference["official_split"] = "testing"
    test = reference[["slide_id", "label", "stage", "wsi_path", "official_split"]].copy()
    exists = test.wsi_path.map(lambda value: Path(value).exists())
    if not exists.all():
        missing = test.loc[~exists, "wsi_path"].tolist()
        raise FileNotFoundError(f"Missing official test slides: {missing[:3]}")

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in (("train", train), ("val", val), ("test", test)):
        frame.to_csv(output_dir / f"{name}.csv", index=False)
    summary = {
        "seed": seed,
        "protocol": "stratified 80/20 split of official training set; official test untouched",
        "counts": {
            name: {"total": len(frame), "normal": int((frame.label == 0).sum()), "tumor": int((frame.label == 1).sum())}
            for name, frame in (("train", train), ("val", val), ("test", test))
        },
    }
    (output_dir / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return {name: len(frame) for name, frame in (("train", train), ("val", val), ("test", test))}


def build_camelyon17_folds(data_root: Path, output_dir: Path, seed: int = 3407) -> dict[str, dict[str, int]]:
    """Leave-one-center-out folds for the CAMELYON17 training set (500 slides, 5 centers).

    Slide label = any metastasis (itc/micro/macro). For each held-out center the
    other four centers are split 80/20 into train/val by patient (stratified by
    patient pN0 vs. node-positive), so no patient spans train and val.
    """
    stages = pd.read_csv(data_root / "stage_labels.csv")
    stages = stages[stages.patient.str.endswith(".tif")]
    records = []
    for row in stages.itertuples(index=False):
        slide_id = row.patient.removesuffix(".tif")
        matches = sorted(data_root.glob(f"center_*/{row.patient}"))
        if len(matches) != 1:
            raise FileNotFoundError(f"{row.patient}: found {len(matches)} files")
        records.append({
            "slide_id": slide_id, "label": int(row.stage != "negative"), "stage": row.stage,
            "wsi_path": str(matches[0].resolve()), "official_split": "training",
            "center": int(matches[0].parent.name.removeprefix("center_")), "patient": slide_id.rsplit("_node_", 1)[0],
        })
    slides = pd.DataFrame(records)
    if len(slides) != 500 or slides.center.nunique() != 5:
        raise ValueError(f"expected 500 slides in 5 centers, got {len(slides)} / {slides.center.nunique()}")
    output_dir.mkdir(parents=True, exist_ok=True)
    slides.to_csv(output_dir / "all.csv", index=False)
    counts = {}
    for center in sorted(slides.center.unique()):
        test = slides[slides.center == center]
        development = slides[slides.center != center]
        patients = development.groupby("patient").label.max()
        train_patients, val_patients = train_test_split(
            patients.index, test_size=0.20, random_state=seed, shuffle=True, stratify=patients.values,
        )
        fold = output_dir / f"loco_center{center}"
        fold.mkdir(exist_ok=True)
        frames = {
            "train": development[development.patient.isin(train_patients)],
            "val": development[development.patient.isin(val_patients)],
            "test": test,
        }
        for name, frame in frames.items():
            frame.reset_index(drop=True).to_csv(fold / f"{name}.csv", index=False)
        counts[f"center{center}"] = {
            name: {"total": len(f), "positive": int(f.label.sum())} for name, f in frames.items()
        }
    summary = {"seed": seed, "protocol": build_camelyon17_folds.__doc__, "counts": counts}
    (output_dir / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--camelyon17", action="store_true", help="build leave-one-center-out folds")
    args = parser.parse_args()
    builder = build_camelyon17_folds if args.camelyon17 else build_splits
    print(builder(args.data_root, args.output_dir, args.seed))


if __name__ == "__main__":
    main()
