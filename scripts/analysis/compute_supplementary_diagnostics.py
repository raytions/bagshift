#!/usr/bin/env python3
"""Derived diagnostics for Tables 4, S5, S8, S9, S12, and S15. No model is trained or evaluated.

Everything is computed from stored result files, per-slide predictions, and training histories:
  1. theory: AUROC predictions with and without the third development constant (the AUROC of positives
     that no draw hits), development-only recall and Max FPR, logit-link coverage baselines (leave-one-out),
     a split-draw check of the conditional Max FPR, and the share of the recall loss below q*.
  2. selected_epochs: epochs chosen by the unified rule (5-19) and the initial rule (0-19).
  3. c17_rule_only_change: epochs that the unified rule picks on the histories of the initial C17 ABMIL runs.
  4. c17_epoch_gap: dynamic-minus-full effects against the difference in selected epochs.
  5. c17_bag_length_vs_logit: correlation of negative-slide logits with log bag size.
  6. c16_m2_l2_platt: L2-Platt against raw outputs of the CAMELYON16 dynamic-512 models, with the two-layer
     bootstrap of run_hierarchical_m2_calibration.py (which covers the other seven settings of Table 4).
  7. threshold_transfer: full bag, single cap-512 draws, and their 10-draw Mean at a fixed 0.5 threshold and at the
     validation Spec>=95% cut-off, for ABMIL, TransMIL, and DSMIL.
  8. c17_equal_mass_ece: equal-mass 10-bin ECE of the C17 full-bag models, raw and after L2-Platt.
  9. c16_m2_ts_at_bound: C16 dynamic-512 models whose unregularized temperature ends at the search bound.

Reads (below $BAGSHIFT_ARTIFACT_ROOT, default artifacts/results):
  plan_a/theory_and_debt/{hypergeometric_theory,c17_unified_checkpoint_comparison}.json
  plan_a/revision_r2/r2_c17_theory_unified_r6.json
  plan_a/m2_calibration/predictions/camelyon{16,17_loco<c>,17_loco<c>_unified_abmil}_{val,test}_predictions.csv.gz
  round6/epochs.json
and the training histories <logs>/<run>_s<seed>/history.jsonl (--logs, default artifacts/logs).
Writes:
  plan_a/revision_truth/supplementary_diagnostics.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
RES = Path(os.environ.get("BAGSHIFT_ARTIFACT_ROOT", ROOT / "artifacts/results"))
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/analysis")]

import run_hierarchical_m2_calibration as hier  # noqa: E402
from analyze_threshold_recalibration import fit_spec_threshold, weighted_op_metrics  # noqa: E402
from run_hypergeometric_baselines_and_ooc_diag import loo_ols_predictions  # noqa: E402
from summarize_frontend_shift_unified import bootstrap_weights, ci, cohort_rng  # noqa: E402

from bagshift.calibration import fit_calibrator, logit_to_prob  # noqa: E402
from bagshift.stats import paired_bootstrap_weights  # noqa: E402
from bagshift.theory import goodness_of_fit  # noqa: E402

SEEDS = (3407, 2027, 17, 101, 911)
ARCHS = ("abmil", "transmil", "dsmil")
N_PERMUTATIONS = 10_000
TS_MAX_SCALE = 10.0  # a = 1/T at the lower temperature bound of fit_calibrator
# C16 arms with a separate initial-rule run; the other arms were trained under the unified rule only.
C16_INITIAL_RUNS = {
    "UNI2-h full": "camelyon16_reference",
    "Dynamic 512": "frontend_c16_cap512_dyn",
    "Matched": "camelyon16_matched",
    "MHIM": "camelyon16_mhim",
    "MIL-Dropout": "camelyon16_midropout",
    "Static 128": "frontend_c16_cap128",
    "Static 512": "frontend_c16_cap512",
    "Virchow2 full": "camelyon16_virchow2_reference",
    "Virchow2 matched": "camelyon16_virchow2_matched",
    "Virchow2 dynamic 2,048": "frontend_c16_virchow2_cap2048_dyn",
}
C17_INITIAL_RUNS = {
    "abmil_full": "camelyon17_loco{c}_reference",
    "abmil_cap512_dyn": "frontend_c17_loco{c}_cap512_dyn",
    "abmil_cap2048_dyn": "frontend_c17_loco{c}_cap2048_dyn",
    "abmil_matched": "camelyon17_loco{c}_matched",
}


def fit(y: Any, p: Any) -> dict[str, float]:
    gof = goodness_of_fit(np.asarray(y, dtype=float), np.asarray(p, dtype=float))
    return {k: float(gof[k]) for k in ("r2", "mae", "pearson_r")}


def fit_all_and_k_ge_2(grid: list[dict[str, Any]], y: list[float], p: list[float]) -> dict[str, Any]:
    keep = [i for i, r in enumerate(grid) if r["K"] >= 2]
    return {"all_20": fit(y, p), "k_ge_2_16": fit([y[i] for i in keep], [p[i] for i in keep])}


def logit_link_loo(grid: list[dict[str, Any]], y_pct: list[float]) -> dict[str, dict[str, float]]:
    """Leave-one-out coverage regressions fitted to logit(AUROC)."""
    b = np.array([r["budget"] for r in grid], dtype=float)
    k = np.array([r["K"] for r in grid], dtype=float)
    y = np.array(y_pct, dtype=float)
    z, one = np.log(y / (100.0 - y)), np.ones_like(b)
    designs = {
        "log_bK": np.column_stack([one, np.log(b * k)]),
        "ols_log_b_log_K": np.column_stack([one, np.log(b), np.log(k)]),
    }
    return {name: fit(y, 100.0 / (1.0 + np.exp(-loo_ols_predictions(x, z)))) for name, x in designs.items()}


def split_draw_max_fpr(preds: pd.DataFrame) -> dict[str, Any]:
    """Predict Max FPR on 5 of the 10 stored draws from the exceedance rates of the other 5."""
    neg = preds[(preds.eval_policy == "cap512") & (preds.train_arm == "full") & (preds.label == 0)]
    hit = neg.pivot_table(index=["seed", "slide_id"], columns="draw", values="probability").to_numpy() >= 0.5
    n = hit.shape[1]
    out: dict[str, Any] = {"n_slide_seed_pairs": len(hit), "n_draws": n, "n_splits": 0}
    splits = [(a, [i for i in range(n) if i not in a]) for a in combinations(range(n), n // 2)]
    out["n_splits"] = len(splits)
    for k in (2, 5):
        pred = [(1 - (1 - hit[:, a].mean(1)) ** k).mean() for a, _ in splits]
        obs = [np.mean([hit[:, s].any(1).mean() for s in combinations(b, k)]) for _, b in splits]
        same = (1 - (1 - hit.mean(1)) ** k).mean()
        out[f"K{k}"] = {
            "predicted_pct": 100.0 * float(np.mean(pred)),
            "observed_on_held_out_draws_pct": 100.0 * float(np.mean(obs)),
            "predicted_from_same_draws_pct": 100.0 * float(same),
        }
    return out


def recall_loss_below_qstar(th: dict[str, Any], preds: pd.DataFrame) -> dict[str, Any]:
    """Share of the 10-draw Mean recall loss at b=512 that falls on slides with q_i < q*."""
    q_star = th["dev_parameters"]["pooled"]["q_star_tau05"]
    slides = {t["slide_id"]: t for t in th["slide_table_b512"]}
    pos = preds[(preds.train_arm == "full") & (preds.label == 1)]

    def recall(policy: str) -> pd.Series:
        p = pos[pos.eval_policy == policy].groupby(["slide_id", "seed"]).probability.mean()
        return p.ge(0.5).groupby("slide_id").mean()

    full, stored = recall("full"), recall("cap512")
    ids = [s for s in slides if s in full.index]
    sub = np.array([slides[s]["q_512"] < q_star for s in ids])
    f = full[ids].to_numpy()
    out: dict[str, Any] = {"q_star": q_star, "n_slides": len(ids), "n_below": int(sub.sum())}
    grid = np.array([slides[s]["emp_sens_K10"] for s in ids])
    pred = np.array([slides[s]["pred_sens_K10"] for s in ids])
    for name, c in (("stored_10_draws", stored[ids].to_numpy()), ("theory_grid_draws", grid)):
        loss = f - c
        out[name] = {
            "loss_slides_below": float(loss[sub].sum()),
            "loss_slides_total": float(loss.sum()),
            "share_below_pct": 100.0 * float(loss[sub].sum() / loss.sum()),
            "recall_above_pct": 100.0 * float(c[~sub].mean()),
        }
    out["predicted_recall_above_pct"] = 100.0 * float(pred[~sub].mean())
    return out


def theory_block(c16_preds: pd.DataFrame, c17_preds: pd.DataFrame) -> dict[str, Any]:
    th = json.loads((RES / "plan_a/theory_and_debt/hypergeometric_theory.json").read_text(encoding="utf-8"))
    r6 = json.loads((RES / "plan_a/revision_r2/r2_c17_theory_unified_r6.json").read_text(encoding="utf-8"))
    g16, g17 = th["CAMELYON16"]["grid"], r6["grid"]
    y16 = [r["empirical_mean"]["auroc"] for r in g16]
    y17 = [r["empirical_pooled_368"]["mean"]["auroc"] for r in g17]
    ooc = [r["regime_i_fold_isolated_out_of_center"]["weighted_318"] for r in g17]
    max_fpr = [r["empirical_max"]["fpr"] for r in g16]
    max_fpr_dev = [r["predicted"]["max_fpr_dev_homog"] for r in g16]
    corner = next(i for i, r in enumerate(g16) if (r["budget"], r["K"]) == (512, 20))
    constants = ("p_hit", "p_miss", "q_star_tau05", "auroc_miss_baseline")
    abmil16 = c16_preds[c16_preds.arch == "abmil"]
    abmil17 = c17_preds[c17_preds.arch == "abmil"]
    return {
        "development_constants": {
            "CAMELYON16": {
                "n_dev_pos": th["CAMELYON16"]["dev_parameters"]["n_dev_pos"],
                **{k: th["CAMELYON16"]["dev_parameters"]["pooled"][k] for k in constants},
            },
            "CAMELYON17_by_fold": {
                c: {"n_dev_pos": v["n_dev_pos"], **{k: v["pooled"][k] for k in constants}}
                for c, v in r6["dev_parameters_by_fold"].items()
            },
            "CAMELYON17_pooled_q_star": th["CAMELYON17_LOCO"]["dev_parameters"]["pooled"]["q_star_tau05"],
        },
        "CAMELYON16": {
            "auroc_three_constants": fit(y16, [r["predicted"]["mean_auroc_dev_calibrated"] for r in g16]),
            "auroc_two_constants": fit(y16, [r["predicted"]["mean_auroc_dev_unadjusted_miss"] for r in g16]),
            "auroc_zero_parameter": fit(y16, [r["predicted"]["mean_auroc_zero_param"] for r in g16]),
            "sens_development_only": fit(
                [r["empirical_mean"]["sens"] for r in g16], [r["predicted"]["mean_sens"] for r in g16]
            ),
            "max_fpr_development_only": {
                **fit(max_fpr, max_fpr_dev),
                "b512_K20_predicted_pct": max_fpr_dev[corner],
                "b512_K20_observed_pct": max_fpr[corner],
            },
            "logit_link_loo": logit_link_loo(g16, y16),
            "split_draw_max_fpr_b512": split_draw_max_fpr(abmil16),
            "recall_loss_below_qstar_b512": recall_loss_below_qstar(th["CAMELYON16"], abmil16),
        },
        "CAMELYON17": {
            "auroc_three_constants": fit_all_and_k_ge_2(g17, y17, [o["mean_auroc_dev"] for o in ooc]),
            "auroc_two_constants": fit_all_and_k_ge_2(g17, y17, [o["mean_auroc_dev_unadjusted_miss"] for o in ooc]),
            "logit_link_loo": logit_link_loo(g17, y17),
            "split_draw_max_fpr_b512": split_draw_max_fpr(abmil17),
            "recall_loss_below_qstar_b512": recall_loss_below_qstar(th["CAMELYON17_LOCO"], abmil17),
        },
    }


def read_history(path: Path) -> dict[int, float]:
    """Validation AUROC per epoch; a resumed run repeats epochs and its last record counts."""
    rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())
    history = {r["epoch"]: r["val_ema"]["auroc"] for r in rows}
    if sorted(history) != list(range(20)):
        raise ValueError(f"{path}: expected epochs 0-19, found {sorted(history)}")
    return history


def initial_rule_epoch(history: dict[int, float]) -> int:
    return max(history, key=lambda e: (history[e], -e))


def epochs_block(logs: Path, c16_preds: pd.DataFrame, c17_preds: pd.DataFrame) -> tuple[dict[str, Any], dict[str, int]]:
    def initial(run: str) -> list[int]:
        return [initial_rule_epoch(read_history(logs / f"{run}_s{s}/history.jsonl")) for s in SEEDS]

    def stored(df: pd.DataFrame) -> dict[str, list[int]]:
        full = df[(df.eval_policy == "full") & df.train_arm.isin(["full", "cap512_dyn"])]
        by_seed = full.groupby(["arch", "train_arm", "seed"]).epoch.first()
        return {f"{a}_{t}": [int(by_seed[a, t, s]) for s in SEEDS] for a in ARCHS for t in ("full", "cap512_dyn")}

    unified16 = json.loads((RES / "round6/epochs.json").read_text(encoding="utf-8"))
    from_preds = stored(c16_preds)
    if (from_preds["abmil_full"], from_preds["transmil_full"]) != (unified16["UNI2-h full"], unified16["TransMIL"]):
        raise ValueError("round6/epochs.json and the C16 prediction files disagree")
    unified16 |= {f"{n} dynamic 512": from_preds[f"{a}_cap512_dyn"] for a, n in (("dsmil", "DSMIL"), ("transmil", "TransMIL"))}
    out: dict[str, Any] = {
        "seed_order": list(SEEDS),
        "CAMELYON16": {"unified_rule": unified16, "initial_rule": {n: initial(r) for n, r in C16_INITIAL_RUNS.items()}},
        "CAMELYON17_centers_by_seed": {
            "unified_rule": {c: stored(d) for c, d in c17_preds.groupby("fold_center")},
            "initial_rule": {c: {n: initial(r.format(c=c)) for n, r in C17_INITIAL_RUNS.items()} for c in range(5)},
        },
    }

    audit = json.loads((RES / "plan_a/theory_and_debt/c17_unified_checkpoint_comparison.json").read_text(encoding="utf-8"))
    counts = {"n_models": 0, "same_epoch": 0, "tied_with_same_epoch": 0, "different_epoch": 0}
    for arm, run in (("reference", "abmil_full"), ("dyn512", "abmil_cap512_dyn")):
        for m in audit["epoch_audit"][arm]["models"]:
            history = read_history(logs / f"{C17_INITIAL_RUNS[run].format(c=m['center'])}_s{m['seed']}/history.jsonl")
            if initial_rule_epoch(history) != m["old_epoch"]:
                raise ValueError(f"history and checkpoint disagree: {arm} center {m['center']} seed {m['seed']}")
            # These histories have no validation loss, so a tie in AUROC cannot be broken.
            late = {e: round(a, 8) for e, a in history.items() if e >= 5}
            best = [e for e, a in late.items() if a == max(late.values())]
            key = "same_epoch" if best == [m["old_epoch"]] else "tied_with_same_epoch" if m["old_epoch"] in best else "different_epoch"
            counts[key] += 1
            counts["n_models"] += 1
    return out, counts


def slide_metrics(d: pd.DataFrame) -> dict[str, float]:
    p, y = d.probability.to_numpy(), d.label.to_numpy()
    bins = np.clip(np.ceil(p * 10).astype(int) - 1, 0, 9)
    ece = sum(abs(p[bins == i].mean() - y[bins == i].mean()) * (bins == i).mean() for i in np.unique(bins))
    q = np.clip(p, 1e-7, 1 - 1e-7)
    return {
        "spec": 100.0 * float((p[y == 0] < 0.5).mean()),
        "ece": float(ece),
        "nll": float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean()),
    }


def epoch_gap_block(c17_preds: pd.DataFrame) -> dict[str, Any]:
    """Split the 25 center-seed pairs by whether the dynamic model was selected at a later epoch."""
    df = c17_preds[c17_preds.eval_policy.isin(["full", "cap512"]) & c17_preds.train_arm.isin(["full", "cap512_dyn"])]
    keys = ["arch", "fold_center", "seed", "train_arm", "eval_policy"]
    cells = pd.DataFrame(
        [
            {**dict(zip([*keys, "draw"], key, strict=True)), "epoch": d.epoch.iloc[0], **slide_metrics(d)}
            for key, d in df.groupby([*keys, "draw"])
        ]
    )
    wide = cells.groupby(keys)[["epoch", "spec", "ece", "nll"]].mean().unstack(["train_arm", "eval_policy"])
    rng = np.random.default_rng(3407)
    out: dict[str, Any] = {}
    for arch in ARCHS:
        w = wide.loc[arch]
        gap = (w["epoch", "cap512_dyn", "full"] - w["epoch", "full", "full"]).to_numpy()
        longer, center = gap > 0, w.index.get_level_values("fold_center").to_numpy()
        res: dict[str, Any] = {
            "median_epoch_full": float(w["epoch", "full", "full"].median()),
            "median_epoch_dynamic": float(w["epoch", "cap512_dyn", "full"].median()),
            "n_pairs_dynamic_longer": int(longer.sum()),
            "n_pairs_dynamic_not_longer": int((~longer).sum()),
        }
        for metric in ("spec", "ece", "nll"):
            effect = (w[metric, "cap512_dyn", "full"] - w[metric, "full", "full"]).to_numpy()
            did = effect - (w[metric, "cap512_dyn", "cap512"] - w[metric, "full", "cap512"]).to_numpy()
            observed = effect[longer].mean() - effect[~longer].mean()
            exceed = 0
            for _ in range(N_PERMUTATIONS):
                shuffled = longer.copy()
                for c in range(5):
                    shuffled[center == c] = rng.permutation(shuffled[center == c])
                exceed += abs(effect[shuffled].mean() - effect[~shuffled].mean()) >= abs(observed) - 1e-12
            line = stats.linregress(gap, did)
            half = stats.t.ppf(0.975, len(gap) - 2) * line.intercept_stderr
            res[metric] = {
                "effect_dynamic_longer": float(effect[longer].mean()),
                "effect_dynamic_not_longer": float(effect[~longer].mean()),
                "p_within_center_permutation": (exceed + 1) / (N_PERMUTATIONS + 1),
                "did_at_equal_epochs": float(line.intercept),
                "did_at_equal_epochs_ci_95": [float(line.intercept - half), float(line.intercept + half)],
            }
        out[arch] = res
    return out


def bag_length_block(c17_preds: pd.DataFrame) -> dict[str, Any]:
    """Spearman correlation between seed-mean negative logits of dynamic-512 models and log bag size."""
    df = c17_preds[(c17_preds.eval_policy == "full") & (c17_preds.train_arm == "cap512_dyn") & (c17_preds.label == 0)]
    out: dict[str, Any] = {}
    for arch in ARCHS:
        s = df[df.arch == arch].groupby(["fold_center", "slide_id"]).agg(z=("logit", "mean"), n=("reference_count", "first"))
        s["log_n"] = np.log(s.n)

        def corr(d: pd.DataFrame) -> dict[str, float]:
            r = stats.spearmanr(d.z, d.log_n)
            return {"rho": float(r.statistic), "p": float(r.pvalue), "n": len(d)}

        by_center = s.groupby("fold_center")
        out[arch] = {
            "pooled": corr(s),
            "within_center_demeaned": corr(s[["z", "log_n"]] - by_center[["z", "log_n"]].transform("mean")),
            "by_center": {str(c): corr(d) for c, d in by_center},
        }
    return out


def c16_m2_platt_block() -> dict[str, Any]:
    """Same slides, resampling weights, and calibrator as the CAMELYON16 setting in hierarchical_m2_bootstrap.json."""
    tables = hier.load_existing_predictions(RES / "plan_a/m2_calibration/predictions", "CAMELYON16")
    val, test = (d[(d.train_arm == "cap512_dyn") & (d.eval_policy == "full")] for d in tables)
    slides = test.drop_duplicates("slide_id").sort_values("slide_id").reset_index(drop=True)
    weights = paired_bootstrap_weights(slides, n_boot=hier.DEFAULT_N_BOOT, seed=hier.DEFAULT_BOOT_SEED, stratify_col="label")
    seed_weights = hier.generate_outer_seed_weights(len(hier.SEEDS), hier.DEFAULT_N_BOOT, hier.DEFAULT_BOOT_SEED + 1009)
    return {
        f"c16_m2_{arch}": hier.evaluate_l2_platt_vs_raw_config(
            f"c16_m2_{arch}", f"C16 M2 {arch}", val[val.arch == arch], test[test.arch == arch],
            slides, weights, seed_weights, [-1], [np.arange(len(slides))], loco_mean=False,
        )
        for arch in ARCHS
    }


def threshold_transfer_block() -> dict[str, Any]:
    """Operating points of the full-bag-trained models under both threshold rules, with paired bootstrap CIs.

    One cut-off per seed (and C17 fold), fitted on validation scores of the evaluated regime; single draws share the
    cut-off fitted on all ten validation draws. Slides and resampling weights match closure_derived_stats.json.
    """
    base = RES / "plan_a/m2_calibration/predictions"
    metrics = ("bacc", "sens", "spec", "small_sens")

    def read(stem: str) -> pd.DataFrame:
        d = pd.read_csv(base / f"{stem}_predictions.csv.gz", dtype={"slide_id": str, "patient": str})
        return d[(d.train_arm == "full") & d.eval_policy.isin(["full", "cap512"])]

    def diff(a: list[dict[str, np.ndarray]], b: list[dict[str, np.ndarray]] | None = None) -> dict[str, Any]:
        """Mean over centers of a (minus b), with 95% CI."""
        out = {}
        for m in metrics:
            values = np.mean([x[m] for x in a], axis=0) - (np.mean([x[m] for x in b], axis=0) if b else 0.0)
            out[m] = ci(values, np.all([x[f"valid_{m}"] for x in a + (b or [])], axis=0))
        return out

    result: dict[str, Any] = {}
    for cohort, centers in (("CAMELYON16", [-1]), ("CAMELYON17", list(range(5)))):
        parts: dict[tuple[str, str, str], list[dict[str, np.ndarray]]] = defaultdict(list)
        for c in centers:
            name = "camelyon16" if c < 0 else f"camelyon17_loco{c}"
            tables = [read(f"{name}_{split}") for split in ("val", "test")]
            if c >= 0:  # C17 ABMIL comes from the unified-rule files
                tables = [
                    pd.concat([d[d.arch != "abmil"], read(f"{name}_unified_abmil_{split}").assign(arch="abmil")])
                    for d, split in zip(tables, ("val", "test"))
                ]
            slides = tables[1].drop_duplicates("slide_id").set_index("slide_id").sort_index()
            y = slides.label.to_numpy()
            small = (y == 1) & slides.stage.str.lower().isin(["micro", "itc"]).to_numpy()
            weights = bootstrap_weights(slides.reset_index(), cohort_rng(cohort, c))
            for arch in ARCHS:
                for regime, policy in (("full", "full"), ("one_draw", "cap512"), ("mean10", "cap512")):
                    val, test = (d[(d.arch == arch) & (d.eval_policy == policy)] for d in tables)
                    if regime == "mean10":
                        val, test = (
                            d.groupby(["seed", "slide_id"], as_index=False).agg(probability=("probability", "mean"), label=("label", "first"))
                            for d in (val, test)
                        )
                    tau = {s: fit_spec_threshold(g.probability.to_numpy(), g.label.to_numpy(), 0.95) for s, g in val.groupby("seed")}
                    for rule, cut in (("tau05", 0.5), ("val_spec95", test.seed.map(tau))):
                        called = (test.probability >= cut).groupby(test.slide_id).mean()[slides.index]
                        parts[arch, regime, rule].append(weighted_op_metrics(called.to_numpy(float), y, small, weights))
        result[cohort] = {
            arch: {
                regime: {
                    **{rule: diff(parts[arch, regime, rule]) for rule in ("tau05", "val_spec95")},
                    "val_spec95_minus_tau05": diff(parts[arch, regime, "val_spec95"], parts[arch, regime, "tau05"]),
                    **({} if regime == "full" else {
                        f"minus_full_{rule}": diff(parts[arch, regime, rule], parts[arch, "full", rule]) for rule in ("tau05", "val_spec95")
                    }),
                }
                for regime in ("full", "one_draw", "mean10")
            }
            for arch in ARCHS
        }
    return result


def equal_mass_ece(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """ECE over bins that hold equal numbers of slides."""
    bins = np.array_split(np.argsort(p, kind="stable"), n_bins)
    return float(sum(len(i) * abs(p[i].mean() - y[i].mean()) for i in bins if len(i)) / len(p))


def calibrator_checks(c17_test: pd.DataFrame) -> dict[str, Any]:
    """Calibrators refitted on the stored validation predictions, one per seed (and C17 fold)."""
    c16_val, c17_val = load_predictions("val")
    keys = ["arch", "fold_center", "seed"]

    def on_full_bags(d: pd.DataFrame, train_arm: str) -> dict[tuple[str, int, int], pd.DataFrame]:
        return dict(iter(d[(d.train_arm == train_arm) & (d.eval_policy == "full")].groupby(keys)))

    val, test, dynamic = on_full_bags(c17_val, "full"), on_full_bags(c17_test, "full"), on_full_bags(c16_val, "cap512_dyn")
    ece: dict[str, Any] = {}
    at_bound: dict[str, Any] = {}
    for arch in ARCHS:
        pairs = []
        for key in (k for k in test if k[0] == arch):
            platt = fit_calibrator(val[key].logit, val[key].label, method="platt", l2=1e-2)
            y = test[key].label.to_numpy()
            pairs.append([equal_mass_ece(p, y) for p in (logit_to_prob(test[key].logit), platt.predict_proba(test[key].logit))])
        ece[arch] = {"n_models": len(pairs), **dict(zip(("raw", "l2_platt"), np.mean(pairs, axis=0).tolist(), strict=True))}
        scales = [fit_calibrator(d.logit, d.label, method="ts", l2=0.0).a for k, d in dynamic.items() if k[0] == arch]
        at_bound[arch] = {"n_models": len(scales), "n_at_bound": int(np.isclose(scales, TS_MAX_SCALE, rtol=1e-3).sum())}
    return {"c17_equal_mass_ece": ece, "c16_m2_ts_at_bound": at_bound}


def load_predictions(split: str = "test") -> tuple[pd.DataFrame, pd.DataFrame]:
    """C16 and C17 predictions of one split; C17 ABMIL comes from the unified-rule files."""
    base = RES / "plan_a/m2_calibration/predictions"
    cols = ["fold_center", "slide_id", "label", "reference_count", "arch", "train_arm", "eval_policy", "draw", "seed", "epoch", "logit", "probability"]
    c16 = pd.read_csv(base / f"camelyon16_{split}_predictions.csv.gz", usecols=cols)
    initial = pd.concat([pd.read_csv(base / f"camelyon17_loco{c}_{split}_predictions.csv.gz", usecols=cols) for c in range(5)])
    unified = pd.concat([pd.read_csv(base / f"camelyon17_loco{c}_unified_abmil_{split}_predictions.csv.gz", usecols=cols) for c in range(5)])
    c17 = pd.concat([initial[initial.arch != "abmil"], unified.assign(arch="abmil")], ignore_index=True)
    return c16, c17


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--logs", type=Path, default=ROOT / "artifacts/logs")
    parser.add_argument("--output", type=Path, default=RES / "plan_a/revision_truth/supplementary_diagnostics.json")
    args = parser.parse_args()
    c16, c17 = load_predictions()
    epochs, rule_only = epochs_block(args.logs, c16, c17)
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "theory": theory_block(c16, c17),
        "selected_epochs": epochs,
        "c17_rule_only_change": rule_only,
        "c17_epoch_gap": epoch_gap_block(c17),
        "c17_bag_length_vs_logit": bag_length_block(c17),
        "c16_m2_l2_platt": c16_m2_platt_block(),
        "threshold_transfer": threshold_transfer_block(),
        **calibrator_checks(c17),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
