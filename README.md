# BagShift: Paired Front-End Auditing, Operating-Point Failure Mechanisms, and Calibration Principles for Whole-Slide MIL

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)

**BagShift v1.2.0** is an open-source paired auditing framework and command-line package (`bagshift-audit`) for measuring how whole-slide image (WSI) preprocessing, tissue cleanup, patch selection, and bag-size truncation alter ranking, probability calibration, and fixed operating-point sensitivity/specificity of **frozen** multiple-instance learning (MIL) models on **identical slides**.

By holding the raw slide, frozen patch embeddings, and trained MIL weights strictly fixed for inference-stage interventions—and using a $2\times 2$ training$\times$inference factorial design for training-cap comparisons—BagShift separates upstream data-admission failures from downstream model error.

---

`bagshift-audit` automatically pairs every deterministic cleanup rule with an **exact-cardinality uniform random control ($E_{\mathrm{rand}}$)**, counts the slides a rule leaves **strictly empty**, computes **unified single-draw paired metrics**, runs **centered-null stratified or cluster bootstrap tests with Holm-Bonferroni correction**, reports the paired change of **Sens@0.5 and Spec@0.5** for every rule and every multi-draw average, evaluates **validation-transferred operating thresholds** (Youden's $J$ and $\text{Spec} \ge 95\%$), and outputs both `audit_report.json` and a human-readable `audit_report.md` with a deployment checklist.

---

## Repository Structure

```text
bagshift/
├── src/bagshift/       # Installable Python package & bagshift-audit CLI
├── configs/            # Experiment configs for 4 public WSI cohorts (${BAGSHIFT_DATA_ROOT})
├── splits/             # De-identified 0-PHI split CSVs (CAMELYON16, CAMELYON17, PANDA, TCGA->CPTAC)
├── scripts/            # Training, evaluation, hypergeometric theory, 2x2 DiD, and calibration pipelines
├── reproduce/          # Self-contained reproduction of all 24 numbered tables (28 bodies and 23 notes), 10 figures, and graphical abstract
├── tests/              # Automated unit, CLI, statistical, and zero-drift table regression tests
├── LICENSE             # MIT License
└── pyproject.toml      # Package metadata and CLI entry point (v1.2.0)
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

`k1` and `t90` delete the small lesion-bearing fragment, so their AUROC drops to about chance while `full` stays near 100; `s8` keeps both fragments and changes nothing. The toy cohort has only 10 negative validation slides, so the threshold-transfer line is a `[WARN]`. The CLI takes 5 random draws by default; the paper uses `--draws 10`.

The command produces:
- `predictions.csv` — per-slide, per-policy, per-draw predictions (including automatic exact-cardinality random controls for `s8`, `k1`, `t90`), with `strict_empty`, `fallback`, and `empty_before_audit` columns
- `audit_report.json` — machine-readable paired deltas, 95% CIs, Holm-adjusted p-values, strict-empty bag counts and rates, $E_{\mathrm{rand}}$, multi-draw aggregations, calibration/threshold transfer, and hypergeometric miss risk
- `audit_report.md` — formatted summary tables and deployment audit checklist (the checklist and all warnings are also printed in the terminal)

You can also run from a YAML config (`bagshift-audit run --config audit.yaml`; relative paths, including those inside the YAML, resolve against the current directory) or supply any custom PyTorch/Python scoring function via `--predictor my_module:predict_slide`, where `my_module.py` may sit in the current directory. Checkpoints and predictor modules can execute code, so load only files you trust.

**Model output.** A model may return class probabilities, class logits, or a dictionary with the key `probs`, `probabilities`, or `logits`. If it returns a single number per slide, pass `--output-type prob` or `--output-type logit` (YAML key `output_type`); the run stops without it, because a logit between 0 and 1 looks like a probability.

**Metadata columns.** `slide_id` and `label` are required. `split` is optional: only `val` and `test` rows are used, the number and names of all other rows are printed, and a table without any `test` row stops the run. `group_id` holds the patient for the cluster bootstrap; without it, a `patient_id` or `patient` column is used. Slides with an empty `group_id` are resampled as their own patient and give a `[WARN]`. `subgroup` is optional.

### Reading the Checklist

| Line | `[WARN]` when |
|---|---|
| Strict-empty bags | A rule emptied a slide, a slide was empty before the audit, or the table does not record empty bags |
| Paired front-end degradation | The primary metric (AUROC or QWK) drops by more than 2 points with $p_{\mathrm{Holm}}<0.05$ |
| Operating point at tau=0.5 | Sens@0.5 or Spec@0.5 drops by more than 2 points for a rule or a multi-draw average (point estimate; the 95% CI is printed) |
| Probability calibration drift | ECE rises by more than 0.05 |
| Validation threshold transfer | There are fewer than 20 negative validation slides, or a Spec>=95% cut-off reaches less than 93% on the test slides |
| Small-lesion hypergeometric miss risk | A uniform cap misses a lesion of at most 10 patches with probability above 25% |

A `[PASS]` means that no change above these limits was detected. It does not establish equivalence: in a small cohort a large drop can be non-significant. The hypergeometric miss risk is computed only for uniform random draws (`cap_<B>`, `dispersed_<B>`, `keep_<pct>`); every other policy shows `n/a (not a uniform draw)`.

---

## Grid Step and Strictly Empty Bags

**Grid step.** The component rules (`clam<a_t>`, `s<N>`, `k<K>`) need the distance between neighbouring patches in level-0 pixels. For `.h5` bags the CLI reads it from the file attribute `level0_span` (BagShift), else from the `coords` attributes `patch_size_level0` (TRIDENT, no overlap) or `patch_size` × `downsample` (CLAM; `step_size` replaces `patch_size` when present). `.pt` dictionaries use the key `level0_span` or `grid_step`. The step is never guessed from the coordinates: without metadata the run stops with an error until you pass `--level0-span <pixels>` (YAML key `level0_span`). That option also overrides stored values, which overlapping CLAM tiles need because CLAM does not record their stride. Patches belong to one component when their boxes touch, so CLAM exports in which every contour has its own grid offset are handled.

**Strictly empty bags.** A cleanup rule can admit no patch at all; at 20×, `clam100` empties 377 of the 954 PANDA test biopsies. A strict pipeline would return no prediction for such a slide. The CLI scores a fallback bag instead (the largest component, or the highest-tissue patch for `t<pct>`), flags the slide in `predictions.csv`, and reports the count, rate, and fallback in the JSON, the Markdown, and the terminal. Fallback bags count as 0% retention. A run with any strictly empty bag shows `[WARN]`, and none of its checks is reported as `[PASS]`.

**Slides that are empty before the audit.** A slide without a feature file, or with zero patches in it, is not scored. The CLI counts it as `empty_before_audit`, shows `[WARN]`, and reports no `[PASS]`. The strict-empty count is a lower bound on the raw-slide rate: slides that upstream segmentation emptied must be counted separately from the segmentation log, or listed in the metadata CSV so that the CLI can count them. On PANDA, the 1.50 mm² rule empties 2.1% of the extracted patch grids but an estimated 8.4% of the raw slides.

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

Without a `strict_empty` column (or rows with `selected_count` 0), the report warns that strictly empty bags were not recorded. If a rule emptied a slide, keep the row with `strict_empty` set to true and the score that your pipeline assigns; a policy with missing slides stops the run.

Give every random draw and every training seed its own `draw` and `seed` value. Two rows with the same policy, control flag, seed, draw, and slide stop the run, because averaging them would report multi-draw scores as single-draw scores. `split`, `group_id`, `patient_id`, and `patient` work as in the metadata CSV above.

The audit compares front ends for one trained model, so it cannot see a defect that a training cap has already built into the model. To check for one, put the scores of a full-bag-trained model and of the capped model on the same slides in one table as two policies, and use the first as `--reference`.

For ordinal grading tasks (e.g., ISUP 0–5), provide an integer `prediction` column and pass `--task grading` (automatically inferred when `label` has >2 classes) to compute paired **QWK** and **macro balanced accuracy**.

---

## Supported Front-End & Bag-Selection Policies

| Category | CLI Policy Names | Description | Kept component area at 20× | Auto $E_{\mathrm{rand}}$ |
|---|---|---|---|---|
| Reference | `full` | All admitted patches | — | No |
| Tissue threshold | `t75`, `t90`, `t100` (or `t<pct>`) | Retain patches with `tissue_fraction >= pct/100` | — | Yes |
| Small-fragment pruning | `s8` | Drop 8-connected components with `< 8` patches | ≥ 0.13 mm² | Yes |
| | `s32` (or any `s<N>`) | Drop 8-connected components with `< 32` patches | ≥ 0.52 mm² | Yes |
| CLAM area filter | `clam23` | Keep components larger than `23 * 512^2` level-0 px (patch count × step²) | > 1.51 mm² | Yes |
| | `clam100` (or any `clam<a_t>`) | Keep components larger than `100 * 512^2` level-0 px | > 6.55 mm² | Yes |
| Largest-$K$ components | `k1`, `k2`, `k3` (or `k<K>`) | Retain only the $K$ largest connected components | — | Yes |
| Random inference cap | `cap_128`, `cap_512`, `cap_1000`, `cap_2048` | Uniform without-replacement draw of `min(B, N)` | — | Multi-draw (`mean`/`max`/`noisy_or`) |
| Spatial & coverage selectors | `dispersed_<B>`, `localized_<B>`, `stripe_<B>`, `stratified_<B>`, `kcenter_<B>` | Controlled geometry & coverage selectors | — | Multi-draw (`mean`/`max`/`noisy_or`) |

The areas assume 256 px patches at 0.5 µm/px (20×), where one patch covers 0.0164 mm². `s<N>` counts patches, so its area scales with the patch size. `clam<a_t>` counts level-0 pixels like CLAM's `a_t`, so its area changes with the scan resolution: the unconverted `clam100` keeps components above 6.55 mm² on a 20× scan, but above 1.64 mm² on a 40× scan at 0.25 µm/px. At 20×, `clam23` approximates the 1.50 mm² threshold of `CLAM100_phys`, and `clam100` corresponds to `CLAM100_pixel`. At this resolution, `s31` implements `A050` (>0.50 mm², at least 31 patches), while `s32` requires at least 32 patches (0.524288 mm²).

---

## Public WSI Cohorts & Split Definitions

All four cohorts analyzed in the manuscript are publicly available from their respective repositories. Exact de-identified split files (zero PHI, zero local paths) are provided under [`splits/`](splits/README.md):

| Cohort | Specimen Scale | Clinical Task | Splits (`splits/`) |
|---|---|---|---|
| **CAMELYON16** | Surgical resections (median 79.7 mm$^2$) | Breast lymph-node metastasis | `splits/camelyon16/{train,val,test}.csv` (216 / 54 / 129) |
| **CAMELYON17** | Surgical resections (5 medical centers) | 5-fold leave-one-center-out metastasis | `splits/camelyon17/all.csv`, `loco_center{0..4}/` (500 slides) |
| **PANDA** | Core-needle biopsies (median 8.7 mm$^2$) | 6-class prostate ISUP grading (0–5) | `splits/panda/{train_0,val_0,test_0}.csv` (7,647 / 954 / 954) |
| **TCGA→CPTAC NSCLC** | Lung resections | External LUAD vs. LUSC transfer | `splits/nsclc/{train,val,test,external}.csv` (842 / 101 / 99; 1,129 CPTAC) |

Configure your local dataset root before running full-cohort training or evaluation configs:

```bash
export BAGSHIFT_DATA_ROOT=/path/to/pathology_datasets
bagshift-audit check-env
```

`check-env` returns exit code 1 when `BAGSHIFT_DATA_ROOT` is set but does not exist.

`BAGSHIFT_ARTIFACT_ROOT` moves the result tables and trained checkpoints. The statistical pipelines below read and write `$BAGSHIFT_ARTIFACT_ROOT/plan_a/...` and `$BAGSHIFT_ARTIFACT_ROOT/round6/...`. When it is not set, result tables are under `artifacts/results` and checkpoints under `artifacts/plan_a/theory_and_debt/checkpoints`. The training configs of the strong MIL baselines write `checkpoints/` and `logs/` below it (default `artifacts/coverage_selectors_arch`).

---

## Reproducing All Manuscript Tables & Figures (Zero WSI Download Required)

Self-contained authoritative summary data (`reproduce/results/`, including `reproduce/results/plan_a/revision_truth/hierarchical_m2_bootstrap.json`, `reproduce/results/plan_a/revision_truth/hypergeometric_diagnostics_and_baselines.json`, and `reproduce/results/plan_a/revision_truth/closure_derived_stats.json`) and offline figure assets (`reproduce/figures/case_assets/`) are included so every table and figure in the manuscript and supplementary material can be regenerated directly from a fresh clone:

```bash
# Regenerate 24 numbered tables (1–5 and S1–S19) in reproduce/output/tables/.
# S5, S8, S9 and S12 each have a continuation, giving 28 bodies and 23 notes.
PYTHONPATH=src python reproduce/generate_tables.py

# Regenerate all 24 tables, 10 manuscript/supplement figures, and the graphical abstract (11 visuals total)
PYTHONPATH=src python reproduce/run_all.py
```

Individual figure scripts live in `reproduce/figures/` (`make_fig1_framework.py` through `make_fig6_coverage_latency.py`, `make_supp_figures.py`, and `make_graphical_abstract.py`). Reference LaTeX table bodies and companion footnotes (`reproduce/tables_ref/`) are verified for byte-level zero drift by the automated test suite.

### Statistical Pipelines

These scripts need extracted features, trained checkpoints, and per-slide prediction files that are not part of this repository. Run them in this order, because 4 and 7 read the output of 1, and 6 reads the outputs of 1 and 2:

```bash
export PYTHONPATH=src
python scripts/plan_a/run_r2_c17_theory_unified_r6.py                   # 1. CAMELYON17 hypergeometric theory
python scripts/plan_a/run_r2_m2_2x2_and_symmetric_calib.py              # 2. 2x2 DiD and symmetric L2-Platt
python scripts/analysis/run_hierarchical_m2_calibration.py              # 3. Two-layer bootstrap and TOST
python scripts/analysis/run_hypergeometric_baselines_and_ooc_diag.py    # 4. Baselines and out-of-center FPR
python scripts/analysis/compute_closure_derived_stats.py                # 5. Mean vs. Max, per-center M2, logit shifts
python scripts/plan_a/build_r2_revision_truth.py                        # 6. Collect the summaries
python scripts/analysis/compute_supplementary_diagnostics.py            # 7. Theory variants, epochs, threshold transfer
```

| Script | Needs (paths below `$BAGSHIFT_ARTIFACT_ROOT` unless noted) | Writes |
|---|---|---|
| 1 | CAMELYON17 features and splits: `$BAGSHIFT_DATA_ROOT/CAMELYON17/features_bagshift/{features,splits}/`; 25 full-bag checkpoints `plan_a/theory_and_debt/checkpoints/c17_unified_loco<c>_reference_s<seed>/best.pt` | `plan_a/revision_r2/r2_c17_theory_unified_r6.json` |
| 2 | As 1, plus 25 checkpoints `c17_unified_loco<c>_cap512_dyn_s<seed>/best.pt`; per-slide predictions `plan_a/m2_calibration/predictions/camelyon{16,17_loco<c>}_{val,test}_predictions.csv.gz`; `plan_a/theory_and_debt/c17_unified_checkpoint_comparison.json`, `plan_a/revision_t1t2/c17_unified_r6_full_alignment.json`, `plan_a/m2_calibration/summary.json` | `plan_a/revision_r2/r2_m2_2x2_and_symmetric_calib.json` |
| 3 | The features, the 50 checkpoints, and the per-slide predictions of 2 | `plan_a/revision_truth/hierarchical_m2_bootstrap.json` |
| 4 | Output of 1; `plan_a/theory_and_debt/hypergeometric_theory.json`; the CAMELYON17 test predictions of 2 (bag sizes) | `plan_a/revision_truth/hypergeometric_diagnostics_and_baselines.json` |
| 5 | Per-slide predictions `round6/val_full.csv`, `round6/mit/c16_uni2.csv`, `frontend_shift_pilot/p1_records/c16_trainfull.csv`, `plan_a/m2_calibration/predictions/camelyon17_loco<c>_{,unified_abmil_}{val,test}_predictions.csv.gz`; `draw_aggregation_summary.json` | `plan_a/revision_truth/closure_derived_stats.json` |
| 6 | Outputs of 1 and 2; `plan_a/panda_frontend/summary.json`; `plan_a/revision_t1t2/{panda_native_clam_spotcheck,c17_unified_r6_full_alignment}.json`; `plan_a/theory_and_debt/{hypergeometric_theory,dsmil_inference_check,c16_residual_82_breakdown}.json`; `round6/lesion_counterfactual_controls/summary.json` | `plan_a/revision_r2/{r2_revision_truth.json,r2_stage1_summary.md}` |
| 7 | Output of 1; `plan_a/theory_and_debt/{hypergeometric_theory,c17_unified_checkpoint_comparison}.json`; `round6/epochs.json`; per-slide predictions `plan_a/m2_calibration/predictions/camelyon{16,17_loco<c>,17_loco<c>_unified_abmil}_{val,test}_predictions.csv.gz`; training histories `artifacts/logs/<run>_s<seed>/history.jsonl` (`--logs`) | `plan_a/revision_truth/supplementary_diagnostics.json` |

Each script overwrites its output. To keep stored results, copy the inputs to a new directory and point `BAGSHIFT_ARTIFACT_ROOT` at it.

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
