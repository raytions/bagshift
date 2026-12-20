import pandas as pd

from bagshift.nsclc.build_manifest import assign_tcga_splits, patient_id


def test_patient_id_parsing():
    assert patient_id("TCGA-73-4676-01Z-00-DX1.uuid", "tcga") == "TCGA-73-4676"
    assert patient_id("C3L-00001-21", "cptac") == "C3L-00001"
    assert patient_id("uuid_D1_D1", "cptac") == "uuid"


def test_tcga_split_is_patient_grouped_and_stratified():
    rows = []
    for label in (0, 1):
        for patient in range(20):
            for slide in range(2):
                rows.append({"patient_id": f"p{label}_{patient}", "label": label, "slide": slide})
    frame = pd.DataFrame(rows)
    frame["split"] = assign_tcga_splits(frame, 3407)
    assert set(frame.split) == {"train", "val", "test"}
    assert frame.groupby("patient_id").split.nunique().max() == 1
    assert frame.groupby("split").label.nunique().min() == 2
