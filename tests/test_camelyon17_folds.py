from __future__ import annotations

import pandas as pd

from bagshift.camelyon.prepare import build_camelyon17_folds


def test_loco_folds_hold_out_center_and_group_patients(tmp_path):
    rows = []
    for patient in range(100):
        center = patient // 20
        (tmp_path / f"center_{center}").mkdir(exist_ok=True)
        rows.append({"patient": f"patient_{patient:03d}.zip", "stage": "pN0"})
        for node in range(5):
            name = f"patient_{patient:03d}_node_{node}.tif"
            (tmp_path / f"center_{center}" / name).touch()
            stage = "macro" if (patient % 3 == 0 and node == 0) else "negative"
            rows.append({"patient": name, "stage": stage})
    pd.DataFrame(rows).to_csv(tmp_path / "stage_labels.csv", index=False)
    counts = build_camelyon17_folds(tmp_path, tmp_path / "out")
    assert set(counts) == {f"center{c}" for c in range(5)}
    for center in range(5):
        fold = {n: pd.read_csv(tmp_path / "out" / f"loco_center{center}" / f"{n}.csv") for n in ("train", "val", "test")}
        assert set(fold["test"].center) == {center} and len(fold["test"]) == 100
        assert center not in set(fold["train"].center) | set(fold["val"].center)
        assert not set(fold["train"].patient) & set(fold["val"].patient)
        assert len(fold["train"]) + len(fold["val"]) == 400 and fold["val"].label.sum() > 0
