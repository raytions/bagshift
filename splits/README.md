# Cohort Split Definitions (De-Identified Public IDs Only)

All split files contain only public slide/patient identifiers and clinical task labels from the original public repositories (zero protected health information, zero local filesystem paths).

| Cohort | Files | Train / Val / Test (External) | Notes |
|---|---|---|---|
| **CAMELYON16** | `camelyon16/{train,val,test}.csv` | 216 / 54 / 129 | Official test set (80 normal, 22 macro, 27 micro) |
| **CAMELYON17** | `camelyon17/all.csv`, `camelyon17/loco_center{0..4}/`, `camelyon17/loco_folds.json` | 500 slides (5 centers x 100) | 5-fold leave-one-center-out (80/20 patient-group train/val, seed 3407) |
| **PANDA** | `panda/{train_0,val_0,test_0}.csv` | 7,647 / 954 / 954 | Prov-GigaPath class- and provider-stratified ISUP 0-5 split |
| **TCGA->CPTAC NSCLC** | `nsclc/{train,val,test,external}.csv` | 842 / 101 / 99 (1,129 CPTAC) | Patient-grouped TCGA LUAD/LUSC + full external CPTAC transfer |
