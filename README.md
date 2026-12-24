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
├── tests/              # Automated unit, CLI, statistical, and zero-drift table regression tests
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

Run a complete end-to-end paired audit in under a minute without downloading any WSI dataset:

```bash
python - <<'PY'
from pathlib import Path
import h5py, numpy as np, pandas as pd, torch
from bagshift.panda.model import PandaMIL

root = Path("/tmp/bagshift_quickstart")
feat_dir = root / "features"
feat_dir.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)

# Every slide has two disconnected tissue fragments: 40 patches, then a small one of 10 patches
def grid(xs, ys):
    return np.stack(np.meshgrid(xs * 256, ys * 256), axis=-1).reshape(-1, 2)

coords = np.vstack([grid(np.arange(8), np.arange(5)), grid(np.arange(20, 25), np.arange(2))])
tissue = np.array([0.92] * 40 + [0.80] * 10, dtype=np.float32)

def make_bag(label):
    feats = rng.normal(0, 1.0, size=(50, 16)).astype(np.float32)
    if label:
        feats[40:] += np.tile([1.0, -1.0], 8).astype(np.float32)  # the lesion sits only in the small fragment
    return feats

# 1. Train a toy ABMIL on full bags, then freeze it
torch.manual_seed(7)
cfg = {"visual_dim": 16, "hidden_dim": 32, "embedding_dim": 16, "attention_dim": 16, "num_classes": 2, "dropout": 0.0}
model = PandaMIL(**cfg)
y = torch.arange(64) % 2
x = torch.from_numpy(np.stack([make_bag(int(label)) for label in y]))
mask = torch.ones(x.shape[:2], dtype=torch.bool)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
for _ in range(60):
    optimizer.zero_grad()
    torch.nn.functional.cross_entropy(model.encode(x, mask)[1], y).backward()
    optimizer.step()
torch.save({"model": model.state_dict(), "config": {"model": cfg, "seed": 7}}, root / "abmil.pt")

# 2. Write 60 new synthetic slides (20 val + 40 test)
rows = []
for i in range(60):
    sid, label = f"slide_{i:03d}", i % 2
    with h5py.File(feat_dir / f"{sid}.h5", "w") as h5:
        h5.create_dataset("features", data=make_bag(label))
        h5.create_dataset("coords", data=coords)
        h5.create_dataset("tissue_fraction", data=tissue)
        h5.attrs["level0_span"] = 256  # level-0 pixels between neighbouring patches
    rows.append({"slide_id": sid, "label": label, "split": "val" if i < 20 else "test", "subgroup": "micro" if label else "normal"})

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

cat /tmp/bagshift_quickstart/report/audit_report.md
```

`k1` and `t90` delete the small lesion-bearing fragment, so their AUROC drops to about chance while `full` stays near 100; `s8` keeps both fragments and changes nothing.

The command produces:
- `predictions.csv` — per-slide, per-policy, per-draw predictions (including automatic exact-cardinality random controls for `s8`, `k1`, `t90`), with `strict_empty` and `fallback` columns
- `audit_report.json` — machine-readable paired deltas, 95% CIs, Holm-adjusted p-values, strict-empty bag counts and rates, $E_{\mathrm{rand}}$, multi-draw aggregations, calibration/threshold transfer, and hypergeometric miss risk
- `audit_report.md` — formatted summary tables and deployment audit checklist (its strict-empty line is also printed in the terminal)

You can also run from a YAML config (`bagshift-audit run --config audit.yaml`; relative paths, including those inside the YAML, resolve against the current directory) or supply any custom PyTorch/Python scoring function via `--predictor my_module:predict_slide`.

---

## Grid Step and Strictly Empty Bags

**Grid step.** The component rules (`clam<a_t>`, `s<N>`, `k<K>`) need the distance between neighbouring patches in level-0 pixels. For `.h5` bags the CLI reads it from the file attribute `level0_span` (BagShift), else from the `coords` attributes `patch_size_level0` (TRIDENT, no overlap) or `patch_size` × `downsample` (CLAM; `step_size` replaces `patch_size` when present). `.pt` dictionaries use the key `level0_span` or `grid_step`. The step is never guessed from the coordinates: without metadata the run stops with an error until you pass `--level0-span <pixels>` (YAML key `level0_span`). That option also overrides stored values, which overlapping CLAM tiles need because CLAM does not record their stride. Patches belong to one component when their boxes touch, so CLAM exports in which every contour has its own grid offset are handled.

**Strictly empty bags.** A cleanup rule can admit no patch at all; at 20×, `clam100` empties 377 of the 954 PANDA test biopsies. A strict pipeline would return no prediction for such a slide. The CLI scores a fallback bag instead (the largest component, or the highest-tissue patch for `t<pct>`), flags the slide in `predictions.csv`, and reports the count, rate, and fallback in the JSON, the Markdown, and the terminal. A run with any strictly empty bag shows `[WARN]`, and none of its checks is reported as `[PASS]`.

---

## Model-Agnostic Audit Directly from a Predictions CSV

If you already have predictions from any external WSI-MIL pipeline (CLAM, TransMIL, Prov-GigaPath, UNI, Virchow2, etc.), you do **not** need to modify your model code. Export a CSV with columns `slide_id, label, policy, probability` (plus optional `split, seed, draw, control, group_id, subgroup, selected_count, reference_count, strict_empty, fallback`) and run:

```bash
bagshift-audit summarize \
  --predictions path/to/predictions.csv \
  --reference full \
  --bootstrap 2000 \
  --out artifacts/audit_summary
```

Without a `strict_empty` column (or rows with `selected_count` 0), the report warns that strictly empty bags were not recorded.

For ordinal grading tasks (e.g., ISUP 0–5), provide an integer `prediction` column and pass `--task grading` (automatically inferred when `label` has >2 classes) to compute paired **QWK** and **macro balanced accuracy**.

---

## Supported Front-End & Bag-Selection Policies

| Category | CLI Policy Names | Description | Auto $E_{\mathrm{rand}}$ |
|---|---|---|---|
| Reference | `full` | All admitted patches | No |
| Tissue threshold | `t75`, `t90`, `t100` (or `t<pct>`) | Retain patches with `tissue_fraction >= pct/100` | Yes |
| Small-fragment pruning | `s8`, `s32` (or `s<N>`) | Drop 8-connected components with `< N` patches | Yes |
| CLAM area filter | `clam100` (or `clam<a_t>`) | Keep components larger than `a_t * 512^2` level-0 px (patch count × step²) | Yes |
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
