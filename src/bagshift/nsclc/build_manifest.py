from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

from bagshift.config import load_yaml, resolve_path


COHORTS = {
    "tcga_luad": (0, "tcga"),
    "tcga_lusc": (1, "tcga"),
    "cptac_luad": (0, "cptac"),
    "cptac_lscc": (1, "cptac"),
}


def patient_id(slide_id: str, provider: str) -> str:
    if provider == "tcga":
        return slide_id[:12]
    if slide_id.startswith(("C3L-", "C3N-")):
        return "-".join(slide_id.split("-")[:2])
    return slide_id.split("_", 1)[0]


def assign_tcga_splits(frame: pd.DataFrame, seed: int) -> pd.Series:
    patient_frame = frame[["patient_id", "label"]].drop_duplicates()
    if patient_frame.patient_id.duplicated().any():
        raise ValueError("A TCGA patient appears in both histology classes")
    assignments: dict[str, str] = {}
    for label, group in patient_frame.groupby("label"):
        patients = sorted(group.patient_id.tolist())
        random.Random(seed + int(label)).shuffle(patients)
        n = len(patients)
        n_test = max(1, round(0.1 * n))
        n_val = max(1, round(0.1 * n))
        for item in patients[: n - n_val - n_test]:
            assignments[item] = "train"
        for item in patients[n - n_val - n_test : n - n_test]:
            assignments[item] = "val"
        for item in patients[n - n_test :]:
            assignments[item] = "test"
    return frame.patient_id.map(assignments)


def build(config_path: str | Path) -> Path:
    cfg = load_yaml(config_path)
    root = resolve_path(cfg["paths"]["raw_feature_root"])
    metadata = pd.read_csv(resolve_path(cfg["paths"]["cptac_metadata_csv"]), dtype={"Slide_ID": str})
    metadata = metadata.loc[
        metadata.Tumor.isin(["LUAD", "LSCC"])
        & metadata.Specimen_Type.eq("tumor_tissue")
        & metadata.Tumor_Segment_Acceptable.eq("Yes")
    ].copy()
    metadata = metadata.drop_duplicates("Slide_ID").set_index("Slide_ID")
    records = []
    for cohort, (label, provider) in COHORTS.items():
        directory = root / cohort
        if not directory.exists():
            raise FileNotFoundError(directory)
        for path in sorted(directory.glob("*.h5")):
            slide_id = path.stem
            if provider == "tcga":
                parts = slide_id.split("-")
                if len(parts) < 4 or not parts[3].startswith("01"):
                    continue
                case_id = patient_id(slide_id, provider)
                tumor_fraction = None
            else:
                if slide_id not in metadata.index:
                    continue
                row = metadata.loc[slide_id]
                expected_tumor = "LUAD" if label == 0 else "LSCC"
                if row.Tumor != expected_tumor:
                    raise ValueError(f"CPTAC cohort mismatch for {slide_id}: {row.Tumor}")
                case_id = str(row.Case_ID)
                tumor_fraction = row.Percent_Tumor_Nuclei
            records.append(
                {
                    "slide_id": slide_id,
                    "patient_id": case_id,
                    "label": label,
                    "provider": provider,
                    "cohort": cohort,
                    "percent_tumor_nuclei": tumor_fraction,
                    "feature_relpath": str(path.relative_to(root)),
                }
            )
    frame = pd.DataFrame(records)
    if frame.empty:
        raise ValueError("No NSCLC H5 files found")
    if frame.slide_id.duplicated().any():
        duplicates = frame.loc[frame.slide_id.duplicated(), "slide_id"].head().tolist()
        raise ValueError(f"Duplicate slide IDs: {duplicates}")
    tcga = frame.provider.eq("tcga")
    frame.loc[tcga, "split"] = assign_tcga_splits(frame.loc[tcga].copy(), int(cfg["seed"])).values
    frame.loc[~tcga, "split"] = "external"
    destination = resolve_path(cfg["paths"]["manifest_csv"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.sort_values(["provider", "label", "patient_id", "slide_id"]).to_csv(destination, index=False)
    for split in ("train", "val", "test", "external"):
        split_path = destination.with_name(f"{split}.csv")
        frame.loc[frame.split.eq(split)].sort_values(["label", "patient_id", "slide_id"]).to_csv(
            split_path, index=False
        )
    return destination


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/nsclc/nsclc_data.yaml")
    args = parser.parse_args()
    print(build(args.config))


if __name__ == "__main__":
    main()
