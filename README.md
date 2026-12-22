# BagShift: Paired Front-End Auditing, Operating-Point Failure Mechanisms, and Calibration Principles for Whole-Slide MIL

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)

**BagShift** is an open-source paired auditing framework and command-line package (`bagshift-audit`) for measuring how whole-slide image (WSI) preprocessing, tissue cleanup, patch selection, and bag-size truncation alter ranking, probability calibration, and fixed operating-point sensitivity/specificity of **frozen** multiple-instance learning (MIL) models on **identical slides**.

By holding the raw slide, frozen patch embeddings, and trained MIL weights strictly fixed for inference-stage interventions—and using a $2\times 2$ training$\times$inference factorial design for training-cap comparisons—BagShift separates upstream data-admission failures from downstream model error.

---

## Repository Structure

```text
bagshift/
├── src/bagshift/       # Installable Python package & bagshift-audit CLI
├── configs/            # Experiment configs for 4 public WSI cohorts (${BAGSHIFT_DATA_ROOT})
├── splits/             # De-identified 0-PHI split CSVs (CAMELYON16, CAMELYON17, PANDA, TCGA->CPTAC)
├── scripts/            # Training, evaluation, hypergeometric theory, 2x2 DiD, and calibration pipelines
├── reproduce/          # Self-contained reproduction of all 24 tables (+12 table notes), 10 figures, and graphical abstract
├── tests/              # Automated unit, CLI, statistical, and zero-drift table regression tests (91 tests)
├── LICENSE             # MIT License
└── pyproject.toml      # Package metadata and CLI entry point (v1.1.0)
```

---

## Installation

Core installation (CPU-friendly; no OpenSlide/OpenCV required for auditing precomputed `.h5` or `.pt` bags):

```bash
pip install -e .
```

Optional extras:

```bash
pip install -e ".[wsi]"   # Raw WSI feature extraction (openslide-python, opencv, timm, torchvision)
pip install -e ".[plot]"  # Programmatic figure generation (matplotlib)
pip install -e ".[dev]"   # Test suite and linter (pytest, ruff)
```

Verify environment and path configuration:

```bash
bagshift-audit check-env
```

---

## 5-Minute Quickstart (Synthetic Data, CPU-Only)

Run a complete paired front-end audit—including automatic exact-cardinality uniform random controls ($E_{\mathrm{rand}}$), multi-draw aggregations, centered-null Holm-Bonferroni bootstrap tests, and calibration diagnostics—without downloading any WSI dataset:

```bash
python - <<'PY'
from pathlib import Path
import h5py, numpy as np, pandas as pd, torch
from bagshift.panda.model import PandaMIL

root = Path("/tmp/bagshift_quickstart")
feat_dir = root / "features"
feat_dir.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)

# 1. Create a lightweight frozen ABMIL checkpoint (2 classes, 16-d embeddings)
torch.manual_seed(7)
cfg = {"visual_dim": 16, "hidden_dim": 32, "embedding_dim": 16, "attention_dim": 16, "num_classes": 2, "dropout": 0.0}
model = PandaMIL(**cfg).eval()
torch.save({"model": model.state_dict(), "config": {"model": cfg, "seed": 7}}, root / "abmil.pt")

# 2. Generate 24 synthetic slides (val + test) with two disconnected tissue fragments
rows = []
for i in range(24):
    sid = f"slide_{i:03d}"
    label = i % 2
    split = "val" if i < 8 else "test"
    coords_a = np.stack(np.meshgrid(np.arange(8) * 256, np.arange(5) * 256), axis=-1).reshape(-1, 2)
    coords_b = np.stack(np.meshgrid(np.arange(20, 25) * 256, np.arange(2) * 256), axis=-1).reshape(-1, 2)
    coords = np.vstack([coords_a, coords_b]).astype(np.int64)
    feats = rng.normal(0, 0.3, size=(50, 16)).astype(np.float32)
    if label == 1:
        feats[40:, ::2] += 2.0   # focal lesion inside the smaller satellite component
        feats[40:, 1::2] -= 2.0
    tissue = np.full(50, 0.92, dtype=np.float32)
    tissue[40:] = 0.80
    with h5py.File(feat_dir / f"{sid}.h5", "w") as h5:
        h5.create_dataset("features", data=feats)
        h5.create_dataset("coords", data=coords)
        h5.create_dataset("tissue_fraction", data=tissue)
        h5.attrs["level0_span"] = 256
    rows.append({"slide_id": sid, "label": label, "split": split, "subgroup": "micro" if label else "normal"})

pd.DataFrame(rows).to_csv(root / "metadata.csv", index=False)
PY

bagshift-audit run \
  --features-dir /tmp/bagshift_quickstart/features \
  --metadata /tmp/bagshift_quickstart/metadata.csv \
  --checkpoint /tmp/bagshift_quickstart/abmil.pt \
  --policies full s8 k1 t90 cap_16 localized_16 stratified_16 kcenter_16 \
  --draws 5 \
  --bootstrap 500 \
  --out /tmp/bagshift_quickstart/report

bagshift-audit summarize \
  --predictions /tmp/bagshift_quickstart/report/predictions.csv \
  --reference full \
  --bootstrap 500 \
  --out /tmp/bagshift_quickstart/summary
```

Outputs include `predictions.csv`, machine-readable `audit_report.json`, and a human-readable `audit_report.md` with deployment checklist diagnostics. You can also supply any custom PyTorch/Python predictor via `--predictor my_module:predict_slide`, or audit external model outputs directly via `bagshift-audit summarize`.

---

## Supported Front-End & Bag-Selection Policies

| Category | CLI Policy Names | Description | Auto $E_{\mathrm{rand}}$ |
|---|---|---|---|
| Reference | `full` | All admitted patches | No |
| Tissue threshold | `t75`, `t90`, `t100` (or `t<pct>`) | Retain patches with `tissue_fraction >= pct/100` | Yes |
| Small-fragment pruning | `s8`, `s32` (or `s<N>`) | Drop 8-connected components with `< N` patches | Yes |
| CLAM area filter | `clam100` (or `clam<a_t>`) | Drop components below `a_t * 512^2` level-0 px | Yes |
| Largest-$K$ components | `k1`, `k2`, `k3` (or `k<K>`) | Retain only the $K$ largest connected components | Yes |
| Random inference cap | `cap_128`, `cap_512`, `cap_1000`, `cap_2048` | Uniform without-replacement draw of `min(B, N)` | Multi-draw (`mean`/`max`/`noisy_or`) |
| Spatial & coverage selectors | `dispersed_<B>`, `localized_<B>`, `stripe_<B>`, `stratified_<B>`, `kcenter_<B>` | Controlled geometry & coverage selectors | Multi-draw (`mean`/`max`/`noisy_or`) |

---

## Public WSI Cohorts & Split Definitions

All four cohorts analyzed in the manuscript are publicly available from their respective repositories. Exact de-identified split files (zero PHI, zero local paths) are provided under [`splits/`](splits/README.md):

| Cohort | Specimen Scale | Clinical Task | Splits (`splits/`) |
|---|---|---|---|
| **CAMELYON16** | Surgical resections (median 79.7 mm$^2$) | Breast lymph-node metastasis | `splits/camelyon16/{train,val,test}.csv` (216 / 54 / 129) |
| **CAMELYON17** | Surgical resections (5 medical centers) | 5-fold leave-one-center-out metastasis | `splits/camelyon17/all.csv`, `loco_center{0..4}/` (500 slides) |
| **PANDA** | Core-needle biopsies (median 8.8 mm$^2$) | 6-class prostate ISUP grading (0–5) | `splits/panda/{train_0,val_0,test_0}.csv` (7,647 / 954 / 954) |
| **TCGA→CPTAC NSCLC** | Lung resections | External LUAD vs. LUSC transfer | `splits/nsclc/{train,val,test,external}.csv` (842 / 101 / 99; 1,129 CPTAC) |

Configure your local dataset root before running full-cohort training or evaluation configs:

```bash
export BAGSHIFT_DATA_ROOT=/path/to/pathology_datasets
bagshift-audit check-env
```

---

## Reproducing All Manuscript Tables & Figures (Zero WSI Download Required)

Self-contained authoritative summary data (`reproduce/results/`, including `reproduce/results/plan_a/revision_truth/hierarchical_m2_bootstrap.json`, `reproduce/results/plan_a/revision_truth/hypergeometric_diagnostics_and_baselines.json`, and `reproduce/results/plan_a/revision_truth/closure_derived_stats.json`) and offline figure assets (`reproduce/figures/case_assets/`) are included so every table and figure in the manuscript and supplementary material can be regenerated directly from a fresh clone:

```bash
# Regenerate all 24 LaTeX tables (Tables 1-5 and Tables S1-S19, including Table S17 hyperparameters,
# Table S18 Holm-Bonferroni family ledger, and Table S19 per-center M2 breakdown) plus 12 companion
# *_note.tex files into reproduce/output/tables/
PYTHONPATH=src python reproduce/generate_tables.py

# Regenerate all 24 tables, 10 manuscript/supplement figures, and the graphical abstract (11 visuals total)
PYTHONPATH=src python reproduce/run_all.py
```

Individual figure scripts live in `reproduce/figures/` (`make_fig1_framework.py` through `make_fig6_coverage_latency.py`, `make_supp_figures.py`, and `make_graphical_abstract.py`). Reference LaTeX table bodies and companion footnotes (`reproduce/tables_ref/`) are verified for byte-level zero drift by the automated test suite.

### End-to-End Theory, $2\times 2$ DiD, Hierarchical Bootstrap, and Calibration Scripts

When full feature caches and trained checkpoints are configured under `${BAGSHIFT_DATA_ROOT}` and `${BAGSHIFT_ARTIFACT_ROOT}`, the core statistical pipelines can be re-executed directly:

```bash
# Two-layer seed x patient-cluster hierarchical bootstrap, 2x2 DiD, TOST equivalence, and L2-Platt calibration audit
PYTHONPATH=src python scripts/analysis/run_hierarchical_m2_calibration.py

# Out-of-center hypergeometric FPR decomposition and matched-complexity empirical baselines
PYTHONPATH=src python scripts/analysis/run_hypergeometric_baselines_and_ooc_diag.py

# Equal-specificity 10-draw Mean vs. Max, per-center CAMELYON17 M2 breakdown, and logit decomposition
PYTHONPATH=src python scripts/analysis/compute_closure_derived_stats.py

# CAMELYON17 hypergeometric theory validation (fold-isolated, conditional K>=2, full-anchored)
PYTHONPATH=src python scripts/plan_a/run_r2_c17_theory_unified_r6.py

# Three-architecture 2x2 factorial DiD interaction and symmetric zero-leakage L2-Platt / val Spec>=95% audit
PYTHONPATH=src python scripts/plan_a/run_r2_m2_2x2_and_symmetric_calib.py

# Aggregate canonical truth JSON from component summaries
PYTHONPATH=src python scripts/plan_a/build_r2_revision_truth.py
```

---

## Running Tests & Linter

```bash
PYTHONPATH=src pytest -q tests
ruff check .
```

---

## Citation

If you find BagShift or `bagshift-audit` useful in your research, please cite:

```bibtex
@misc{yuan2026bagshift,
  title        = {BagShift: Paired Front-End Auditing, Operating-Point Failure Mechanisms, and Calibration Principles for Whole-Slide Multiple-Instance Learning},
  author       = {Yuan, Ruicheng and Zhang, Zhenxuan and Wang, Anbang and Hu, Liwei and Luo, Jiawei and Yang, Guang},
  year         = {2026},
  howpublished = {GitHub repository},
  url          = {https://github.com/raytions/bagshift}
}
```

---

## License

This project is released under the [MIT License](LICENSE). Third-party notices are documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
