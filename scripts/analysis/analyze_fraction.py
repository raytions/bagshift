#!/usr/bin/env python3
"""Task A (fraction-matched budgets) and Task B (confidence under selection).

Reads only artifacts/results/fraction/*_fraction_records.json and the
frozen checkpoints (classifier weights, read-only, for the logit-bound check).

Conventions
-----------
* Point estimates: metric per (model seed, selector draw); mean over draws
  within a seed; mean and sample SD across seeds.
* Paired localized - dispersed difference: mean over all seed x draw runs of
  metric(localized) - metric(dispersed).  95% CI: percentile bootstrap,
  10,000 resamples, RNG seed 3407, resampling evaluation units with the
  project's stratification (PANDA: slides within provider x label;
  CAMELYON16: slides within label; NSCLC: patients within label, patient
  probability = mean slide probability, as in the stored patient records).
  A resampled unit carries all of its seeds, draws and both selectors.
* Thresholded binary prediction is p(class 1) >= 0.5 (project convention).
* Confidence analysis is at slide level.  "uncertainty" scores are
  1 - max-prob and Shannon entropy; AUROC > 0.5 means the model is LESS
  confident on the events (disagreement with its own full-bag prediction, or
  error against ground truth).
* ECE: top-label, 15 equal-width bins on max-prob.
* Temperature scaling: one scalar T per model seed, fitted by minimising NLL
  on the validation split with full reference bags only.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "artifacts/results/fraction"
SEEDS = {
    "panda": (3407, 2027, 17),
    "nsclc": (3407, 2027, 17),
    "camelyon16": (3407, 2027, 17, 101, 911),
}
COHORTS = {
    "panda": ("test",),
    "nsclc": ("cptac_external", "tcga_internal"),
    "camelyon16": ("test",),
}
POLICIES = ("dispersed", "localized")
CONDITIONS = ("f0.01", "f0.02", "f0.05", "f0.1", "f0.25", "f0.5", "b128")
BOOT_ITERATIONS = 10_000
BOOT_SEED = 3407


def condition_key(record: dict) -> str:
    return "b128" if record["fraction"] is None else f"f{record['fraction']:g}"


# ----------------------------------------------------------------- loading
def load(dataset: str, cohort: str) -> dict:
    seeds = SEEDS[dataset]
    data: dict = {"seeds": list(seeds), "checkpoints": {}, "val": {}}
    logits = None
    for s_index, seed in enumerate(seeds):
        path = RESULTS / f"{dataset}_attention_s{seed}_fraction_records.json"
        payload = json.loads(path.read_text())
        data["checkpoints"][seed] = payload["checkpoint"]
        draws = payload["config"]["draws"]
        block = payload["cohorts"][cohort]
        slides = block["slides"]
        ids = [s["slide_id"] for s in slides]
        if s_index == 0:
            data["slides"] = slides
            data["ids"] = ids
            data["labels"] = np.asarray([s["label"] for s in slides])
            position = {slide_id: i for i, slide_id in enumerate(ids)}
            classes = len(slides[0]["full_logits"])
            logits = np.full(
                (len(seeds), len(POLICIES), len(CONDITIONS), draws, len(ids), classes), np.nan
            )
            data["full_logits"] = np.zeros((len(seeds), len(ids), classes))
            data["selected_count"] = np.zeros((len(CONDITIONS), len(ids)), dtype=int)
        elif ids != data["ids"]:
            raise ValueError("slide order differs between seeds")
        data["full_logits"][s_index] = [s["full_logits"] for s in slides]
        for record in block["records"]:
            c = CONDITIONS.index(condition_key(record))
            i = position[record["slide_id"]]
            logits[s_index, POLICIES.index(record["policy"]), c, record["draw"], i] = record["logits"]
            data["selected_count"][c, i] = record["selected_count"]
        val = payload["validation_full"]
        data["val"][seed] = (
            np.asarray([s["full_logits"] for s in val]), np.asarray([s["label"] for s in val])
        )
    if np.isnan(logits).any():
        raise ValueError("missing observations")
    data["logits"] = logits
    return data


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


# ----------------------------------------------------------------- metrics
def fast_qwk(labels: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    """Quadratic weighted kappa along the last axis (labels 0..K-1 all present)."""
    y = labels.astype(float)
    p = predictions.astype(float)
    observed = ((y - p) ** 2).mean(-1)
    expected = (y ** 2).mean(-1) + (p ** 2).mean(-1) - 2 * y.mean(-1) * p.mean(-1)
    return 1 - observed / expected


def fast_auroc(labels: np.ndarray, scores: np.ndarray) -> np.ndarray:
    ranks = rankdata(scores, axis=-1)
    positive = labels.astype(bool)
    n1 = positive.sum()
    n0 = len(labels) - n1
    return (ranks[..., positive].sum(-1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def fast_bacc(labels: np.ndarray, scores: np.ndarray) -> np.ndarray:
    prediction = scores >= 0.5
    positive = labels.astype(bool)
    return 0.5 * (prediction[..., positive].mean(-1) + (~prediction[..., ~positive]).mean(-1))


def ece(confidence: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    confidence = confidence.ravel()
    correct = correct.ravel().astype(float)
    edges = np.linspace(0, 1, bins + 1)
    index = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        members = index == b
        if members.any():
            total += members.mean() * abs(correct[members].mean() - confidence[members].mean())
    return float(total)


def safe_auroc(event: np.ndarray, score: np.ndarray) -> float:
    event = event.ravel()
    if event.all() or not event.any():
        return float("nan")
    return float(roc_auc_score(event, score.ravel()))


def entropy(p: np.ndarray) -> np.ndarray:
    return -(p * np.log(np.clip(p, 1e-12, None))).sum(-1)


def mean_sd(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(np.nanmean(values)),
        "sd_across_seeds": float(np.nanstd(values, ddof=1)) if len(values) > 1 else 0.0,
        "per_seed": [float(v) for v in values],
    }


def quantiles(values) -> dict:
    values = np.asarray(values, dtype=float)
    q25, q50, q75 = np.quantile(values, [0.25, 0.5, 0.75])
    return {
        "median": float(q50), "q25": float(q25), "q75": float(q75),
        "min": float(values.min()), "max": float(values.max()), "mean": float(values.mean()),
    }


# ------------------------------------------------------------------ Task A
def bag_statistics(data: dict) -> dict:
    reference = np.asarray([s["reference_count"] for s in data["slides"]])
    original = np.asarray([s["original_count"] for s in data["slides"]])
    return {
        "n_slides": int(len(reference)),
        "reference_count": quantiles(reference),
        "tissue_patches_before_reference_cap": quantiles(original),
        "ratio_128_over_reference": quantiles(128 / reference),
        "effective_ratio_min128_over_reference": quantiles(np.minimum(128, reference) / reference),
        "slides_with_reference_le_128": int((reference <= 128).sum()),
        "selected_count_by_condition": {
            condition: quantiles(data["selected_count"][c])
            for c, condition in enumerate(CONDITIONS)
        },
    }


def task_a(dataset: str, data: dict) -> dict:
    labels = data["labels"]
    S, P, C, D, n, _ = data["logits"].shape
    probabilities = softmax(data["logits"])
    full = softmax(data["full_logits"])
    binary = dataset != "panda"
    if binary:
        prediction = probabilities[..., 1] >= 0.5
        full_prediction = full[..., 1] >= 0.5
    else:
        prediction = probabilities.argmax(-1)
        full_prediction = full.argmax(-1)
    disagreement = prediction != full_prediction[:, None, None, None, :]

    # Evaluation units for metrics and for the bootstrap.
    if dataset == "nsclc":
        patients = [s["patient_id"] for s in data["slides"]]
        unique = sorted(set(patients))
        member = np.zeros((len(unique), n))
        for i, patient in enumerate(patients):
            member[unique.index(patient), i] = 1
        counts = member.sum(1)
        unit_labels = np.asarray([labels[member[u] > 0][0] for u in range(len(unique))])
        if any(len(set(labels[member[u] > 0])) != 1 for u in range(len(unique))):
            raise ValueError("conflicting patient labels")
        unit_score = probabilities[..., 1] @ member.T / counts
        unit_full_score = full[..., 1] @ member.T / counts
        unit_disagree = disagreement.astype(float) @ member.T
        unit_weight = counts
        strata_keys = [int(v) for v in unit_labels]
        unit_name = "patient"
    else:
        unit_labels = labels
        unit_score = probabilities[..., 1] if binary else prediction
        unit_full_score = full[..., 1] if binary else full_prediction
        unit_disagree = disagreement.astype(float)
        unit_weight = np.ones(n)
        if dataset == "panda":
            strata_keys = [(s["provider"], int(s["label"])) for s in data["slides"]]
        else:
            strata_keys = [int(v) for v in labels]
        unit_name = "slide"
    metrics = {"qwk": fast_qwk} if not binary else {"auroc": fast_auroc}
    if dataset == "camelyon16":
        metrics["balanced_accuracy"] = fast_bacc
    if dataset == "nsclc":
        metrics["balanced_accuracy"] = fast_bacc

    # Exact sklearn cross-check of the vectorised metrics on the observed data.
    check = 0.0
    for name, function in metrics.items():
        fast = function(unit_labels, unit_score)
        for s in range(S):
            for p in range(P):
                for c in (0, C - 1):
                    scores = unit_score[s, p, c, 0]
                    if name == "qwk":
                        exact = cohen_kappa_score(unit_labels, scores, weights="quadratic")
                    elif name == "auroc":
                        exact = roc_auc_score(unit_labels, scores)
                    else:
                        exact = balanced_accuracy_score(unit_labels, scores >= 0.5)
                    check = max(check, abs(exact - fast[s, p, c, 0]))
    if check > 1e-9:
        raise RuntimeError(f"fast metric disagrees with sklearn by {check}")

    def all_statistics(index: np.ndarray) -> dict[str, np.ndarray]:
        y = unit_labels[index]
        out = {}
        for name, function in metrics.items():
            out[name] = function(y, unit_score[..., index])          # [S,P,C,D]
            out[f"full_{name}"] = function(y, unit_full_score[..., index])  # [S]
        out["disagreement_rate"] = unit_disagree[..., index].sum(-1) / unit_weight[index].sum()
        return out

    observed = all_statistics(np.arange(len(unit_labels)))
    names = list(metrics) + ["disagreement_rate"]

    strata = defaultdict(list)
    for i, key in enumerate(strata_keys):
        strata[key].append(i)
    strata = [np.asarray(v) for v in strata.values()]
    rng = np.random.default_rng(BOOT_SEED)
    boot = {name: np.empty((BOOT_ITERATIONS, P, C)) for name in names}
    boot_full = {name: np.empty(BOOT_ITERATIONS) for name in metrics}
    for iteration in range(BOOT_ITERATIONS):
        index = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in strata])
        stats = all_statistics(index)
        for name in names:
            boot[name][iteration] = stats[name].mean(axis=(0, 3))
        for name in metrics:
            boot_full[name][iteration] = stats[f"full_{name}"].mean()

    def ci(samples: np.ndarray) -> list[float]:
        return [float(v) for v in np.quantile(samples, [0.025, 0.975])]

    result = {
        "unit": unit_name,
        "n_units": int(len(unit_labels)),
        "n_slides": int(n),
        "seeds": data["seeds"],
        "draws": int(D),
        "bootstrap": {
            "iterations": BOOT_ITERATIONS, "seed": BOOT_SEED, "strata": len(strata),
            "stratification": {
                "panda": "provider_x_label", "camelyon16": "label", "nsclc": "patient_label",
            }[dataset],
        },
        "full": {
            name: {**mean_sd(observed[f"full_{name}"]), "ci_95": ci(boot_full[name])}
            for name in metrics
        },
        "conditions": {},
    }
    for c, condition in enumerate(CONDITIONS):
        entry = {"selected_count": quantiles(data["selected_count"][c])}
        for name in names:
            per_policy = {}
            for p, policy in enumerate(POLICIES):
                per_policy[policy] = {
                    **mean_sd(observed[name][:, p, c].mean(-1)),
                    "ci_95": ci(boot[name][:, p, c]),
                    "mean_draw_sd": float(observed[name][:, p, c].std(-1, ddof=1).mean()),
                }
                if name in metrics:
                    drop = observed[f"full_{name}"][:, None] - observed[name][:, p, c]
                    per_policy[policy]["degradation_from_full"] = {
                        "mean": float(drop.mean()),
                        "ci_95": ci(boot_full[name] - boot[name][:, p, c]),
                    }
            difference = observed[name][:, 1, c] - observed[name][:, 0, c]   # [S, D]
            samples = boot[name][:, 1, c] - boot[name][:, 0, c]
            per_policy["localized_minus_dispersed"] = {
                "mean": float(difference.mean()),
                "ci_95": ci(samples),
                "per_seed": [float(v) for v in difference.mean(-1)],
                "sd_across_seeds": float(difference.mean(-1).std(ddof=1)),
                "bootstrap_probability_gt_0": float((samples > 0).mean()),
                "runs_positive": int((difference > 0).sum()),
                "runs_negative": int((difference < 0).sum()),
                "runs_total": int(difference.size),
            }
            entry[name] = per_policy
        result["conditions"][condition] = entry
    return result


# ------------------------------------------------------------------ Task B
def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> dict:
    def nll(log_t: float) -> float:
        p = softmax(logits, float(np.exp(log_t)))
        return float(-np.log(np.clip(p[np.arange(len(labels)), labels], 1e-300, None)).mean())

    best = minimize_scalar(nll, bounds=(-7.0, 5.0), method="bounded", options={"xatol": 1e-7})
    temperature = float(np.exp(best.x))
    before, after = softmax(logits), softmax(logits, temperature)
    return {
        "temperature": temperature,
        "at_search_bound": bool(abs(best.x + 7.0) < 1e-3 or abs(best.x - 5.0) < 1e-3),
        "n_val": int(len(labels)),
        "val_nll_before": nll(0.0),
        "val_nll_after": float(best.fun),
        "val_ece_before": ece(before.max(-1), before.argmax(-1) == labels),
        "val_ece_after": ece(after.max(-1), after.argmax(-1) == labels),
        "val_accuracy": float((before.argmax(-1) == labels).mean()),
    }


def confidence_block(prob: np.ndarray, disagree: np.ndarray | None, error: np.ndarray) -> dict:
    """prob: [S, D, n, K]; events: [S, D, n]."""
    S, D = prob.shape[:2]
    scores = {"maxprob": 1 - prob.max(-1), "entropy": entropy(prob)}
    out = {
        "ece": mean_sd([ece(prob[s].max(-1), ~error[s]) for s in range(S)]),
        "ece_pooled": ece(prob.max(-1), ~error),
        "mean_maxprob": float(prob.max(-1).mean()),
        "error_rate": float(error.mean()),
    }
    events = {"error": error}
    if disagree is not None:
        events["disagreement"] = disagree
        out["disagreement_rate"] = float(disagree.mean())
    for event_name, event in events.items():
        for score_name, score in scores.items():
            runs = np.asarray([
                safe_auroc(event[s, d], score[s, d]) for s in range(S) for d in range(D)
            ]).reshape(S, D)
            out[f"auroc_{score_name}_detects_{event_name}"] = {
                "pooled": safe_auroc(event, score),
                "per_run_mean": float(np.nanmean(runs)) if np.isfinite(runs).any() else float("nan"),
                "per_seed_pooled_draws": [safe_auroc(event[s], score[s]) for s in range(S)],
                "runs_defined": int(np.isfinite(runs).sum()),
                "runs_total": int(runs.size),
            }
    return out


def task_b(dataset: str, data: dict) -> dict:
    labels = data["labels"]
    S, P, C, D, n, K = data["logits"].shape
    temperatures = {seed: fit_temperature(*data["val"][seed]) for seed in data["seeds"]}
    t = np.asarray([temperatures[seed]["temperature"] for seed in data["seeds"]])
    result = {"temperature_scaling": temperatures, "full": {}, "conditions": {}, "probability_range": {}}
    full_prediction = softmax(data["full_logits"]).argmax(-1)       # unchanged by T
    for tag, temps in (("raw", np.ones(S)), ("temperature_scaled", t)):
        full = np.stack([softmax(data["full_logits"][s], temps[s]) for s in range(S)])
        result["full"][tag] = confidence_block(
            full[:, None], None, (full.argmax(-1) != labels)[:, None]
        )
        result["probability_range"][tag] = {"full": prob_range(full)}
        for c, condition in enumerate(CONDITIONS):
            for p, policy in enumerate(POLICIES):
                prob = np.stack([softmax(data["logits"][s, p, c], temps[s]) for s in range(S)])
                prediction = prob.argmax(-1)
                block = confidence_block(
                    prob, prediction != full_prediction[:, None, :], prediction != labels
                )
                result["conditions"].setdefault(condition, {}).setdefault(policy, {})[tag] = block
                if condition == "b128":
                    result["probability_range"][tag][f"{policy}_b128"] = prob_range(prob)
    return result


def prob_range(prob: np.ndarray) -> dict:
    top = prob.max(-1).ravel()
    out = {
        "maxprob_min": float(top.min()), "maxprob_median": float(np.median(top)),
        "maxprob_q99": float(np.quantile(top, 0.99)), "maxprob_max": float(top.max()),
    }
    if prob.shape[-1] == 2:
        p1 = prob[..., 1].ravel()
        out.update({
            "p1_min": float(p1.min()), "p1_q01": float(np.quantile(p1, 0.01)),
            "p1_q99": float(np.quantile(p1, 0.99)), "p1_max": float(p1.max()),
        })
    return out


def logit_bounds(dataset: str, data: dict) -> dict:
    """The classifier acts on an L2-normalised embedding, so logits are bounded."""
    import torch

    out = {}
    for seed, path in data["checkpoints"].items():
        state = torch.load(path, map_location="cpu", weights_only=False)["model"]
        w = state["classifier.weight"].double().numpy()
        b = state["classifier.bias"].double().numpy()
        entry = {"classifier_row_norms": [float(v) for v in np.linalg.norm(w, axis=1)]}
        if w.shape[0] == 2:
            norm = float(np.linalg.norm(w[1] - w[0]))
            bias = float(b[1] - b[0])
            entry.update({
                "margin_weight_norm": norm, "margin_bias": bias,
                "p1_lower_bound": float(1 / (1 + np.exp(norm - bias))),
                "p1_upper_bound": float(1 / (1 + np.exp(-norm - bias))),
            })
        out[str(seed)] = entry
    return out


# ---------------------------------------------------------------- markdown
def fmt(value: float, scale: float = 100, digits: int = 1) -> str:
    return "nan" if value != value else f"{scale * value:.{digits}f}"


def markdown(summary: dict) -> str:
    lines = ["# Fraction-matched selector evaluation (reference-only Attention-MIL)", ""]
    lines += ["## A1. Reference bag size and the share taken by a 128-patch budget", "",
              "| Dataset | slides | reference count median [IQR] (min-max) | tissue patches before cap, median [IQR] | 128/reference median [IQR] | slides with reference <= 128 |",
              "|---|---:|---:|---:|---:|---:|"]
    for key, block in summary["datasets"].items():
        s = block["bag_statistics"]
        rc, oc, ra = s["reference_count"], s["tissue_patches_before_reference_cap"], s["ratio_128_over_reference"]
        lines.append(
            f"| {key} | {s['n_slides']} | {rc['median']:.0f} [{rc['q25']:.0f}, {rc['q75']:.0f}] ({rc['min']:.0f}-{rc['max']:.0f}) "
            f"| {oc['median']:.0f} [{oc['q25']:.0f}, {oc['q75']:.0f}] "
            f"| {100 * ra['median']:.1f}% [{100 * ra['q25']:.1f}%, {100 * ra['q75']:.1f}%] | {s['slides_with_reference_le_128']} |"
        )
    lines.append("")
    for key, block in summary["datasets"].items():
        a = block["task_a"]
        metric_names = list(a["full"])
        lines += [f"## A2. {key}: metrics by matched fraction", "",
                  f"Unit: {a['unit']} (n={a['n_units']}; {a['n_slides']} slides); seeds {a['seeds']}; {a['draws']} draws/seed. "
                  f"Values x100: mean over seeds (SD across seeds). Differences: localized - dispersed, [95% bootstrap CI].", ""]
        for name in metric_names:
            f = a["full"][name]
            lines.append(f"Full reference bag {name}: {fmt(f['mean'], digits=2)} ({fmt(f['sd_across_seeds'], digits=2)})")
        lines.append("")
        for name in metric_names + ["disagreement_rate"]:
            lines += [f"**{name}**", "",
                      "| condition | median k | dispersed | localized | localized - dispersed [95% CI] | per-seed diff | runs loc<disp |",
                      "|---|---:|---:|---:|---:|---|---:|"]
            for condition, entry in a["conditions"].items():
                m = entry[name]
                d = m["localized_minus_dispersed"]
                lines.append(
                    f"| {condition} | {entry['selected_count']['median']:.0f} "
                    f"| {fmt(m['dispersed']['mean'], digits=2)} ({fmt(m['dispersed']['sd_across_seeds'], digits=2)}) "
                    f"| {fmt(m['localized']['mean'], digits=2)} ({fmt(m['localized']['sd_across_seeds'], digits=2)}) "
                    f"| {fmt(d['mean'], digits=2)} [{fmt(d['ci_95'][0], digits=2)}, {fmt(d['ci_95'][1], digits=2)}] "
                    f"| {', '.join(fmt(v, digits=2) for v in d['per_seed'])} | {d['runs_negative']}/{d['runs_total']} |"
                )
            lines.append("")
    lines += ["## B. Confidence under selection shift", "",
              "AUROC of an uncertainty score (1 - max-prob, or entropy) for detecting the event; pooled over seeds x draws / mean of per-run AUROCs. "
              "ECE x100 (mean over seeds). TS = temperature scaled (validation, full bags).", ""]
    for key, block in summary["datasets"].items():
        b = block["task_b"]
        ts = b["temperature_scaling"]
        lines += [f"### {key}", "",
                  "Temperatures: " + ", ".join(f"s{seed}: T={v['temperature']:.3f} (val NLL {v['val_nll_before']:.3f}->{v['val_nll_after']:.3f}, val ECE {100 * v['val_ece_before']:.1f}->{100 * v['val_ece_after']:.1f})" for seed, v in ts.items()), ""]
        for tag in ("raw", "temperature_scaled"):
            f = b["full"][tag]
            lines.append(
                f"Full bag, {tag}: ECE {fmt(f['ece']['mean'])}, error rate {fmt(f['error_rate'])}, "
                f"AUROC maxprob->error {f['auroc_maxprob_detects_error']['pooled']:.3f}, entropy->error {f['auroc_entropy_detects_error']['pooled']:.3f}, "
                f"max-prob range {b['probability_range'][tag]['full']['maxprob_min']:.3f}-{b['probability_range'][tag]['full']['maxprob_max']:.3f}"
            )
        lines += ["",
                  "| condition | policy | disagree % | error % | maxprob->disagree raw | maxprob->disagree TS | entropy->disagree raw | entropy->disagree TS | maxprob->error raw | maxprob->error TS | entropy->error raw | entropy->error TS | ECE raw | ECE TS |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for condition, per_policy in b["conditions"].items():
            for policy, tags in per_policy.items():
                def cell(event: str, score: str, tag: str) -> str:
                    v = tags[tag][f"auroc_{score}_detects_{event}"]
                    return f"{v['pooled']:.3f} / {v['per_run_mean']:.3f}"
                raw, scaled = tags["raw"], tags["temperature_scaled"]
                lines.append(
                    f"| {condition} | {policy} | {fmt(raw['disagreement_rate'])} | {fmt(raw['error_rate'])} "
                    f"| {cell('disagreement', 'maxprob', 'raw')} | {cell('disagreement', 'maxprob', 'temperature_scaled')} "
                    f"| {cell('disagreement', 'entropy', 'raw')} | {cell('disagreement', 'entropy', 'temperature_scaled')} "
                    f"| {cell('error', 'maxprob', 'raw')} | {cell('error', 'maxprob', 'temperature_scaled')} "
                    f"| {cell('error', 'entropy', 'raw')} | {cell('error', 'entropy', 'temperature_scaled')} "
                    f"| {fmt(raw['ece']['mean'])} | {fmt(scaled['ece']['mean'])} |"
                )
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=list(SEEDS))
    parser.add_argument("--output-stem", default="fraction_summary")
    args = parser.parse_args()
    summary = {
        "conditions": list(CONDITIONS), "policies": list(POLICIES),
        "seeds": {k: list(v) for k, v in SEEDS.items()}, "datasets": {},
    }
    for dataset in args.datasets:
        for cohort in COHORTS[dataset]:
            key = dataset if cohort == "test" else f"{dataset}:{cohort}"
            print("analysing", key, flush=True)
            data = load(dataset, cohort)
            summary["datasets"][key] = {
                "checkpoints": {str(k): v for k, v in data["checkpoints"].items()},
                "bag_statistics": bag_statistics(data),
                "task_a": task_a(dataset, data),
                "task_b": task_b(dataset, data),
                "classifier_logit_bounds": logit_bounds(dataset, data),
            }
    (RESULTS / f"{args.output_stem}.json").write_text(json.dumps(summary, indent=2) + "\n")
    (RESULTS / f"{args.output_stem}.md").write_text(markdown(summary))
    print(RESULTS / f"{args.output_stem}.md")


if __name__ == "__main__":
    main()
