"""End-to-end paired front-end audit runner, CSV/JSON summarizer, and environment checker."""

from __future__ import annotations

import importlib
import json
import math
import os
from pathlib import Path
import platform
import sys
from typing import Any, Callable

import h5py
import numpy as np
import pandas as pd
import torch
from torch import nn

from bagshift.audit.metrics import (
    binary_auroc,
    binary_sens_spec,
    compute_binary_metrics,
    compute_grading_metrics,
    fit_spec_threshold,
    fit_youden_threshold,
    holm_bonferroni,
    hypergeometric_miss_probability,
    multiclass_bacc,
    multidraw_miss_probability,
    paired_bootstrap_contrast,
    quadratic_weighted_kappa,
)
from bagshift.audit.policies import (
    DEFAULT_AUDIT_POLICIES,
    PolicySpec,
    aggregate_multidraw_probabilities,
    exact_cardinality_random_indices,
    parse_policy_spec,
    select_cleanup_indices,
    select_policy_indices,
)
from bagshift.config import expand_env_vars, load_yaml
from bagshift.panda.model import PandaMIL
from bagshift.strong_mil import build_strong_mil

MAX_DROP = 0.02  # a larger drop in the primary metric, Sens@0.5, or Spec@0.5 is a warning
MAX_ECE_RISE = 0.05
MIN_VAL_NEGATIVES = 20  # with fewer, a single false positive already breaks Spec >= 95%


# ------------------------------------------------------------------ data & model loaders
def _level0_step(handle: h5py.File) -> int | None:
    """Read the level-0 grid step from BagShift, TRIDENT, or CLAM metadata; None if none of them is complete."""
    span = handle.attrs.get("level0_span")
    if span is not None and int(span) > 0:
        return int(span)
    attrs = handle["coords"].attrs if "coords" in handle else {}
    if "patch_size_level0" in attrs:  # TRIDENT
        return None if attrs.get("overlap") else int(attrs["patch_size_level0"])
    # shortcut: upstream CLAM records no stride, so overlapping tiles need an explicit --level0-span.
    size = attrs.get("step_size", attrs.get("patch_size"))
    scales = {int(v) for v in np.ravel(attrs.get("downsample", []))}  # CLAM truncates level downsamples
    return int(size) * scales.pop() if size is not None and len(scales) == 1 else None


def load_slide_bag(feature_dir: Path, slide_id: str) -> dict[str, Any]:
    """Load frozen patch features and optional metadata from ``<slide_id>.h5`` or ``.pt``."""
    h5_path = feature_dir / f"{slide_id}.h5"
    pt_path = feature_dir / f"{slide_id}.pt"
    if h5_path.exists():
        with h5py.File(h5_path, "r") as handle:
            raw_feat = handle["features"][:]
            features = torch.from_numpy(raw_feat).float()
            if features.ndim == 3 and features.shape[0] == 1:
                features = features[0]
            if features.ndim != 2 and features.numel() > 0:
                raise ValueError(f"{h5_path}: expected 2D features, got shape {tuple(features.shape)}")

            coords = None
            if "coords" in handle:
                raw_coords = handle["coords"][:]
                coords = torch.from_numpy(raw_coords).long()
                if coords.ndim == 3 and coords.shape[0] == 1:
                    coords = coords[0]

            tissue_fraction = None
            if "tissue_fraction" in handle:
                tissue_fraction = torch.from_numpy(handle["tissue_fraction"][:]).float().reshape(-1)

            tumor_fraction = None
            if "tumor_fraction" in handle:
                tumor_fraction = torch.from_numpy(handle["tumor_fraction"][:]).float().reshape(-1)

            grid_step = _level0_step(handle)
        return {
            "features": features,
            "coords": coords,
            "tissue_fraction": tissue_fraction,
            "tumor_fraction": tumor_fraction,
            "grid_step": grid_step,
            "path": str(h5_path),
        }

    if pt_path.exists():
        payload = torch.load(pt_path, map_location="cpu", weights_only=False)
        if isinstance(payload, torch.Tensor):
            features = payload.float()
            coords = tissue_fraction = tumor_fraction = grid_step = None
        elif isinstance(payload, dict) and "features" in payload:
            features = torch.as_tensor(payload["features"], dtype=torch.float32)
            coords = (
                torch.as_tensor(payload["coords"], dtype=torch.long)
                if payload.get("coords") is not None
                else None
            )
            tissue_fraction = (
                torch.as_tensor(payload["tissue_fraction"], dtype=torch.float32).reshape(-1)
                if payload.get("tissue_fraction") is not None
                else None
            )
            tumor_fraction = (
                torch.as_tensor(payload["tumor_fraction"], dtype=torch.float32).reshape(-1)
                if payload.get("tumor_fraction") is not None
                else None
            )
            raw_step = payload.get("grid_step") or payload.get("level0_span")
            grid_step = int(raw_step) if raw_step is not None and int(raw_step) > 0 else None
        else:
            raise ValueError(f"{pt_path}: expected Tensor or dict with 'features'")
        if features.ndim == 3 and features.shape[0] == 1:
            features = features[0]
        if coords is not None and coords.ndim == 3 and coords.shape[0] == 1:
            coords = coords[0]
        return {
            "features": features,
            "coords": coords,
            "tissue_fraction": tissue_fraction,
            "tumor_fraction": tumor_fraction,
            "grid_step": grid_step,
            "path": str(pt_path),
        }

    raise FileNotFoundError(
        f"Feature file not found for slide {slide_id!r} in {feature_dir} (checked .h5 and .pt)"
    )


def _normalize_model_output(raw: Any, output_type: str | None = None) -> np.ndarray:
    """Convert a model output into 1-D class probabilities.

    ``output_type`` ("prob" or "logit") says what the model returns. A single number needs it, because a logit
    inside [0, 1] looks like a probability. The dict keys ``probs``, ``probabilities``, and ``logits`` override it.
    """
    if isinstance(raw, dict):
        for key, kind in (("probs", "prob"), ("probabilities", "prob"), ("logits", "logit")):
            if key in raw:
                raw, output_type = raw[key], kind
                break
        else:
            raise ValueError(f"Unsupported predictor dict keys: {sorted(raw.keys())}")
    tensor = torch.as_tensor(raw, dtype=torch.float32).detach().cpu()
    if tensor.ndim == 2 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim > 1:
        raise ValueError(f"Predictor must return scalar or 1D class vector, got shape {tuple(tensor.shape)}")
    if tensor.numel() == 1:
        if output_type is None:
            raise ValueError(
                "The model returns a single number per slide. Pass --output-type prob or --output-type logit "
                "(output_type= in Python): a logit between 0 and 1 cannot be told apart from a probability."
            )
        p = float(tensor.double().sigmoid() if output_type == "logit" else tensor)
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"--output-type prob, but the model returned {p:.4g}, which is outside [0, 1]")
        return np.asarray([1.0 - p, p], dtype=np.float64)
    sums_to_one = bool((tensor >= 0).all()) and abs(float(tensor.sum().item()) - 1.0) < 1e-4
    if output_type == "prob" and not sums_to_one:
        raise ValueError("--output-type prob, but the class probabilities are negative or do not sum to 1")
    if output_type != "logit" and sums_to_one:
        return tensor.numpy().astype(np.float64)
    return torch.softmax(tensor, dim=-1).numpy().astype(np.float64)


def _wrap_nn_module(
    model: nn.Module, device: torch.device, output_type: str | None = None
) -> Callable[[torch.Tensor], np.ndarray]:
    model = model.eval().to(device)

    @torch.inference_mode()
    def _predict(features: torch.Tensor) -> np.ndarray:
        bag = features.float().unsqueeze(0).to(device)
        mask = torch.ones((1, bag.shape[1]), dtype=torch.bool, device=device)
        if hasattr(model, "encode"):
            encoded = model.encode(bag, mask)
            logits = encoded[1] if isinstance(encoded, tuple) and len(encoded) >= 2 else encoded
            return _normalize_model_output({"logits": logits})
        if hasattr(model, "forward_bag"):
            return _normalize_model_output({"logits": model.forward_bag(bag, mask)["logits"]})
        try:
            output = model(bag, mask)
        except (TypeError, RuntimeError):  # TorchScript reports an extra argument as RuntimeError
            output = model(bag)
        return _normalize_model_output(output, output_type)

    return _predict


def load_predictor(
    *,
    checkpoint: str | Path | None = None,
    predictor_spec: str | Callable[[torch.Tensor], Any] | None = None,
    device: str = "cpu",
    output_type: str | None = None,
) -> Callable[[torch.Tensor], np.ndarray]:
    """Load a frozen MIL predictor from a checkpoint path or ``module:callable`` spec.

    ``output_type`` ("prob" or "logit") is required for models that return a single number per slide.
    """
    if output_type not in (None, "prob", "logit"):
        raise ValueError(f"output_type must be 'prob' or 'logit', got {output_type!r}")
    dev = torch.device(device)
    if predictor_spec is not None:
        if callable(predictor_spec):
            fn = predictor_spec
        else:
            if ":" not in str(predictor_spec):
                raise ValueError("predictor_spec must have the form 'module.path:callable_name'")
            mod_name, attr_name = str(predictor_spec).split(":", 1)
            if os.getcwd() not in sys.path:  # the installed bagshift-audit script does not search the current directory
                sys.path.insert(0, os.getcwd())
            module = importlib.import_module(mod_name)
            fn = getattr(module, attr_name)
        return lambda feats: _normalize_model_output(fn(feats), output_type)

    if checkpoint is None:
        raise ValueError("Either checkpoint or predictor_spec must be provided")
    ckpt_path = Path(checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    try:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except Exception:
        scripted = torch.jit.load(str(ckpt_path), map_location=dev)
        return _wrap_nn_module(scripted, dev, output_type)

    if isinstance(payload, nn.Module):
        return _wrap_nn_module(payload, dev, output_type)
    if isinstance(payload, dict) and "model" in payload:
        architecture = payload.get("architecture") or "attention"
        if architecture == "attention":
            cfg = payload.get("config", {}).get("model")
            if cfg is None:
                raise ValueError(f"{ckpt_path}: missing config.model for attention checkpoint")
            model: nn.Module = PandaMIL(**cfg)
        else:
            strong_cfg = payload.get("strong_model") or payload.get("config", {}).get("model")
            if strong_cfg is None:
                raise ValueError(f"{ckpt_path}: missing strong_model config for {architecture}")
            model = build_strong_mil(str(architecture), strong_cfg)
        model.load_state_dict(payload["model"])
        return _wrap_nn_module(model, dev)

    raise ValueError(
        f"Unsupported checkpoint format at {ckpt_path}. Pass a BagShift checkpoint, a saved "
        "torch.nn.Module / TorchScript file, or a custom --predictor 'module:callable'."
    )


# ------------------------------------------------------------------ statistical summarizer
def _infer_task(frame: pd.DataFrame, requested: str) -> str:
    if requested in {"binary", "grading"}:
        return requested
    unique = set(pd.to_numeric(frame["label"]).astype(int).unique().tolist())
    if unique.issubset({0, 1}) and "probability" in frame.columns:
        return "binary"
    return "grading"


def _use_patient_as_group(frame: pd.DataFrame) -> pd.DataFrame:
    """Read ``patient_id`` or ``patient`` as ``group_id`` when the table has no ``group_id`` column."""
    alias = next((c for c in ("group_id", "patient_id", "patient") if c in frame.columns), "group_id")
    return frame.rename(columns={alias: "group_id"})


def _keep_val_and_test(frame: pd.DataFrame, source: str, warnings_list: list[str]) -> pd.DataFrame:
    """Keep ``val`` and ``test`` rows, report what is dropped, and never evaluate on another split instead."""
    if "split" not in frame.columns:
        return frame.assign(split="test")
    frame = frame.assign(split=frame["split"].astype(str).str.strip().str.lower())
    counts = frame["split"].value_counts()
    if "test" not in counts:
        raise ValueError(
            f"{source} has no split='test' rows (found: {', '.join(counts.index)}). Label the slides to evaluate "
            "'test', or remove the split column to evaluate every row."
        )
    dropped = counts.drop(["val", "test"], errors="ignore")
    if len(dropped):
        names = ", ".join(f"{name} ({n})" for name, n in dropped.items())
        warnings_list.append(f"Dropped {dropped.sum()} rows whose split is neither 'val' nor 'test': {names}.")
    return frame[frame["split"].isin(["val", "test"])].reset_index(drop=True)


def _pivot_cells(
    sub: pd.DataFrame,
    slide_order: list[str],
    value_col: str,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Return ``[C, N]`` matrix indexed by sorted ``(seed, draw)`` cells."""
    piv = sub.pivot(index=["seed", "draw"], columns="slide_id", values=value_col)
    piv = piv.reindex(columns=slide_order).sort_index()
    missing = piv.columns[piv.isna().any()].tolist()
    if missing:
        raise ValueError(
            f"Policy {sub['policy'].iloc[0]!r} has no score for {len(missing)} of {len(slide_order)} slides in at least "
            f"one (seed, draw) cell (first: {missing[0]!r}). If the front end emptied these slides, keep one row per "
            "slide with strict_empty=True and the score that your pipeline assigns, so that the audit counts them."
        )
    cells = [(int(s), int(d)) for s, d in piv.index.tolist()]
    return piv.to_numpy(dtype=np.float64), cells


def _why_not_uniform(policy: str) -> str | None:
    """Say why the hypergeometric formula does not apply to ``policy``; None if it draws patches uniformly."""
    try:
        kind = parse_policy_spec(policy).kind
    except ValueError:
        return "unknown policy name"
    return None if kind in {"cap", "dispersed", "random_keep"} else "not a uniform draw"


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else round(val, 6)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def _fmt(val: float | None, pct: bool = False, signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "N/A"
    scaled = val * 100.0 if pct else val
    sign = "+" if signed and scaled > 0 else ""
    return f"{sign}{scaled:.2f}" if pct else f"{sign}{scaled:.4f}"


def _fmt_delta(row: dict[str, Any], key: str) -> str:
    lo, hi = row[f"{key}_ci_95"]
    return f"{_fmt(row[key], pct=True, signed=True)} [{_fmt(lo, pct=True)}, {_fmt(hi, pct=True)}]"


def _fmt_strict_empty(row: dict[str, Any], n_slides: int) -> str:
    n = row["strict_empty_bags"]
    if n is None:
        return "not recorded"
    return f"{n}/{n_slides} ({row['strict_empty_rate'] * 100:.1f}%)" if n else "0"


def _render_markdown_report(report: dict[str, Any]) -> str:
    meta = report["metadata"]
    task = meta["task"]
    primary = meta["primary_metric"]
    ref = meta["reference_policy"]
    lines: list[str] = [
        "# BagShift Paired Front-End Audit Report",
        "",
        "## Executive Summary",
        f"- **Task:** `{task}` (primary metric: `{primary}`, reference policy: `{ref}`)",
        f"- **Evaluation cohort:** {meta['n_test_slides']} slides"
        + (f" across {meta['n_groups']} groups (cluster bootstrap)" if meta["n_groups"] else " (label-stratified slide bootstrap)"),
        f"- **Validation split for threshold transfer:** {meta['n_val_slides']} slides ({meta['n_val_negatives']} negative)",
        f"- **Slides empty before the audit (not scored):** {len(meta['empty_before_audit'])}",
        f"- **Bootstrap replicates:** {meta['n_bootstrap']} (seed {meta['seed']}, centered-null two-sided p-value + Holm-Bonferroni)",
    ]
    if report.get("warnings"):
        lines.append(f"- **Warnings:** {len(report['warnings'])} (see details below)")
    lines.append("")

    # Primary contrasts table
    lines.append("## 1. Paired Policy Audit (Unified Single-Draw Estimand)")
    lines.append("")
    if task == "binary":
        lines.append(
            "| Policy | Retention | Strict-empty bags | AUROC (%) | ΔAUROC [95% CI] | p_holm | BAcc@0.5 (%) | Sens@0.5 (%) | ΔSens@0.5 [95% CI] | Spec@0.5 (%) | ΔSpec@0.5 [95% CI] | Brier | ECE |"
        )
        lines.append("|---|---:|---:|---:|---|---:|---:|---:|---|---:|---|---:|---:|")
        for row in report["policy_results"]:
            ci = row["delta_primary_ci_95"]
            ci_str = f"{_fmt(row['delta_primary'], pct=True, signed=True)} [{_fmt(ci[0], pct=True)}, {_fmt(ci[1], pct=True)}]"
            ret = f"{row['mean_retention'] * 100:.1f}%" if row.get("mean_retention") is not None else "—"
            lines.append(
                f"| `{row['policy']}` | {ret} | {_fmt_strict_empty(row, meta['n_test_slides'])} | {_fmt(row['metrics']['auroc'], pct=True)} | "
                f"{ci_str} | {_fmt(row['p_holm'])} | {_fmt(row['metrics']['bacc'], pct=True)} | "
                f"{_fmt(row['metrics']['sens'], pct=True)} | {_fmt_delta(row, 'delta_sens')} | "
                f"{_fmt(row['metrics']['spec'], pct=True)} | {_fmt_delta(row, 'delta_spec')} | "
                f"{_fmt(row['metrics']['brier'])} | {_fmt(row['metrics']['ece'])} |"
            )
    else:
        lines.append("| Policy | Retention | Strict-empty bags | QWK (%) | ΔQWK [95% CI] | p_holm | BAcc (%) |")
        lines.append("|---|---:|---:|---:|---|---:|---:|")
        for row in report["policy_results"]:
            ci = row["delta_primary_ci_95"]
            ci_str = f"{_fmt(row['delta_primary'], pct=True, signed=True)} [{_fmt(ci[0], pct=True)}, {_fmt(ci[1], pct=True)}]"
            ret = f"{row['mean_retention'] * 100:.1f}%" if row.get("mean_retention") is not None else "—"
            lines.append(
                f"| `{row['policy']}` | {ret} | {_fmt_strict_empty(row, meta['n_test_slides'])} | {_fmt(row['metrics']['qwk'], pct=True)} | "
                f"{ci_str} | {_fmt(row['p_holm'])} | {_fmt(row['metrics']['bacc'], pct=True)} |"
            )
    lines.append("")
    lines.append(
        "Strictly empty bags count as 0% retention and are scored on the fallback bag. The counts come from the "
        "extracted patch grid, so they are a lower bound on the raw-slide rate: slides that upstream segmentation "
        "emptied must be counted separately from the segmentation log."
    )
    lines.append("")

    # E_rand table
    if report["erand_results"]:
        lines.append("## 2. Exact-Cardinality Random Controls (E_rand = M(rule) − M(matched_random))")
        lines.append("")
        lines.append(
            "Negative E_rand isolates structured spatial lesion deletion beyond bag shrinkage alone."
        )
        lines.append("")
        lines.append("| Cleanup Rule | Mean Patches | Rule (%) | Matched Rand (%) | E_rand [95% CI] | p_holm | Diagnosis |")
        lines.append("|---|---:|---:|---:|---|---:|---|")
        for row in report["erand_results"]:
            ci = row["erand_ci_95"]
            ci_str = f"{_fmt(row['erand'], pct=True, signed=True)} [{_fmt(ci[0], pct=True)}, {_fmt(ci[1], pct=True)}]"
            cnt = f"{row['mean_selected_count']:.1f}" if row.get("mean_selected_count") is not None else "—"
            lines.append(
                f"| `{row['policy']}` | {cnt} | {_fmt(row['rule_metric'], pct=True)} | "
                f"{_fmt(row['random_metric'], pct=True)} | {ci_str} | {_fmt(row['p_holm'])} | "
                f"{row['diagnosis']} |"
            )
        lines.append("")

    # Multi-draw comparison
    if report["multidraw_results"]:
        lines.append("## 3. Multi-Draw Aggregation vs. Single-Draw Deployment")
        lines.append("")
        lines.append(
            "Multi-draw averaging can recover ranking (AUROC) while leaving single-draw or fixed-threshold operating sensitivity depressed."
        )
        lines.append("")
        lines.append("| Policy | Draws | Mode | AUROC (%) | ΔAUROC vs Ref | BAcc@0.5 (%) | Sens@0.5 (%) | ΔSens@0.5 [95% CI] | ΔSpec@0.5 [95% CI] | Brier | ECE |")
        lines.append("|---|---:|---|---:|---:|---:|---:|---|---|---:|---:|")
        for row in report["multidraw_results"]:
            lines.append(
                f"| `{row['policy']}` | {row['n_draws']} | `{row['mode']}` | "
                f"{_fmt(row['metrics']['auroc'], pct=True)} | "
                f"{_fmt(row['delta_auroc_vs_ref'], pct=True, signed=True)} | "
                f"{_fmt(row['metrics']['bacc'], pct=True)} | "
                f"{_fmt(row['metrics']['sens'], pct=True)} | "
                f"{_fmt_delta(row, 'delta_sens')} | {_fmt_delta(row, 'delta_spec')} | "
                f"{_fmt(row['metrics']['brier'])} | {_fmt(row['metrics']['ece'])} |"
            )
        lines.append("")

    # Threshold transfer
    if report["threshold_transfer"]:
        lines.append("## 4. Validation Threshold Transfer (Youden & Spec ≥ 95%)")
        lines.append("")
        lines.append("| Policy | Regime | Mean τ | Test BAcc (%) | Test Sens (%) | Test Spec (%) | ΔSens vs Ref |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for row in report["threshold_transfer"]:
            lines.append(
                f"| `{row['policy']}` | `{row['regime']}` | {_fmt(row['mean_threshold'])} | "
                f"{_fmt(row['bacc'], pct=True)} | {_fmt(row['sens'], pct=True)} | "
                f"{_fmt(row['spec'], pct=True)} | {_fmt(row['delta_sens_vs_ref'], pct=True, signed=True)} |"
            )
        lines.append("")

    # Subgroup breakdown
    if report["subgroup_results"]:
        lines.append("## 5. Subgroup Breakdown")
        lines.append("")
        lines.append("| Policy | Subgroup | N | Metric | Value (%) |")
        lines.append("|---|---|---:|---|---:|")
        for row in report["subgroup_results"]:
            lines.append(
                f"| `{row['policy']}` | `{row['subgroup']}` | {row['n']} | "
                f"`{row['metric_name']}` | {_fmt(row['value'], pct=True)} |"
            )
        lines.append("")

    # Hypergeometric miss-risk
    if report["hypergeometric_risk"]:
        lines.append("## 6. Small-Lesion Hypergeometric Miss-Risk Diagnostic")
        lines.append("")
        lines.append(
            f"Estimated using median reference bag size N={report['hypergeometric_risk'][0]['median_bag_size']}. "
            "The formula holds only for uniform random draws, so cleanup rules and spatial or feature selectors show "
            "n/a; read their lesion loss from Sens@0.5, E_rand, and the subgroup table:"
        )
        lines.append("")
        lines.append("| Policy | Median Budget b | Lesion Size k | 1-Draw Miss Prob (%) | Multi-Draw Miss Prob (%) | Risk |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for row in report["hypergeometric_risk"]:
            lines.append(
                f"| `{row['policy']}` | {row['budget']} | {row['lesion_patches'] or '—'} | "
                f"{_fmt(row['p_miss_single'], pct=True)} | "
                f"{_fmt(row['p_miss_multidraw'], pct=True)} | `{row['risk_level']}` |"
            )
        lines.append("")

    # Deployment checklist
    lines.append("## 7. Deployment Audit Checklist")
    lines.append("")
    lines.append(
        f"Limits: a drop above {MAX_DROP * 100:.0f} points in the primary metric (with p_holm < 0.05), in Sens@0.5, or "
        f"in Spec@0.5, and an ECE rise above {MAX_ECE_RISE:.2f}, are warnings. A pass means that no such change was "
        "detected; it does not establish equivalence."
    )
    lines.append("")
    for item in report["deployment_checklist"]:
        lines.append(f"- **[{item['status'].upper()}] {item['check']}:** {item['detail']}")
    lines.append("")

    if report.get("warnings"):
        lines.append("## Warnings")
        lines.append("")
        for warn in report["warnings"]:
            lines.append(f"- {warn}")
        lines.append("")

    return "\n".join(lines)


def _build_deployment_checklist(report: dict[str, Any]) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    # 0. Empty bags
    meta, primary = report["metadata"], report["metadata"]["primary_metric"].upper()
    n_test, n_val, upstream = meta["n_test_slides"], meta["n_val_slides"], meta["empty_before_audit"]
    emptied = [r for r in report["policy_results"] if r["strict_empty_bags"] or r["strict_empty_val_bags"]]
    found = []
    if emptied:
        rules = "; ".join(
            f"{r['policy']} {_fmt_strict_empty(r, n_test)}"
            + (f" plus {r['strict_empty_val_bags']}/{n_val} validation slides" if r["strict_empty_val_bags"] else "")
            + f", scored on {r['empty_bag_fallback'] or 'an unrecorded fallback'}"
            for r in emptied
        )
        found.append(f"No patch passes the rule on some slides: {rules}. A strict pipeline returns no prediction for them; every metric here uses the fallback bag instead.")
    elif any(r["strict_empty_bags"] is None for r in report["policy_results"]):
        found.append("Not recorded: the predictions table has no 'strict_empty' column, so silent empty-bag fallbacks cannot be ruled out.")
    if upstream:
        found.append(f"{len(upstream)} slides were empty before the audit (no patches or no feature file; first: {upstream[0]}). They are not scored, so every metric here leaves them out.")
    items.append({
        "check": "Strict-empty bags",
        "status": "warn" if found else "pass",
        "detail": " ".join(found) or "No audited rule emptied a bag.",
    })

    # 1. Significant degradation check
    dropped = [r for r in report["policy_results"] if r["significant_holm_0_05"] and r["delta_primary"] < 0]
    degraded = [r["policy"] for r in dropped if r["delta_primary"] < -MAX_DROP]
    if degraded:
        items.append({
            "check": "Paired front-end degradation",
            "status": "warn",
            "detail": f"Holm-significant (>2 pt) {primary} drop detected under: {', '.join(degraded)}. Verify deployed front-end matches training.",
        })
    elif dropped:
        items.append({
            "check": "Paired front-end degradation",
            "status": "pass",
            "detail": f"No significant {primary} drop above 2 points detected (does not establish equivalence). Smaller significant drops: "
            + ", ".join(f"{r['policy']} {_fmt(r['delta_primary'], pct=True)}" for r in dropped) + ".",
        })
    else:
        items.append({
            "check": "Paired front-end degradation",
            "status": "pass",
            "detail": f"No significant {primary} drop detected (does not establish equivalence).",
        })

    # 2. Structured deletion E_rand check
    structured = [r["policy"] for r in report["erand_results"] if r["diagnosis"] == "structured_deletion"]
    if structured:
        items.append({
            "check": "Upstream tissue-cleanup lesion deletion (E_rand)",
            "status": "fail",
            "detail": f"Structured spatial lesion deletion (negative Holm-significant E_rand) under: {', '.join(structured)}. Post-encoding resampling cannot recover discarded tissue.",
        })
    elif report["erand_results"]:
        items.append({
            "check": "Upstream tissue-cleanup lesion deletion (E_rand)",
            "status": "pass",
            "detail": "No cleanup rule showed significant excess structural degradation beyond exact-cardinality random controls.",
        })

    # 3. Operating point, calibration, and threshold transfer (binary)
    if meta["task"] == "binary":
        rows = [(r["policy"], r) for r in report["policy_results"]] + [
            (f"{r['policy']} {r['n_draws']}-draw {r['mode']}", r)
            for r in report["multidraw_results"] if r["mode"] != "single_draw"
        ]
        moved = [
            f"{name} ({', '.join(losses)})"
            for name, r in rows
            if (losses := [
                f"{label} {_fmt_delta(r, key)}"
                for label, key in (("Sens", "delta_sens"), ("Spec", "delta_spec"))
                if (r[key] or 0.0) < -MAX_DROP
            ])
        ]
        items.append({
            "check": "Operating point at tau=0.5",
            "status": "warn" if moved else "pass",
            "detail": f"Sens@0.5 or Spec@0.5 falls by more than 2 points under: {'; '.join(moved)}. AUROC and ECE can stay stable while this happens."
            if moved
            else "No policy or multi-draw average lowers Sens@0.5 or Spec@0.5 by more than 2 points (does not establish equivalence).",
        })

        ref_ece = report["policy_results"][0]["metrics"]["ece"]
        high_ece = [name for name, r in rows if r["metrics"]["ece"] - ref_ece > MAX_ECE_RISE]
        items.append({
            "check": "Probability calibration drift (ECE)",
            "status": "warn" if high_ece else "pass",
            "detail": f"ECE increased by >0.05 vs reference under: {', '.join(high_ece)}. Recalibrate probabilities or transfer validation thresholds before deployment."
            if high_ece
            else "No policy increased ECE by more than 0.05 relative to reference.",
        })

        transferred = [r for r in report["threshold_transfer"] if r["regime"] in ("spec95_ref_transfer", "spec95_recalibrated")]
        if not transferred:
            items.append({
                "check": "Validation threshold transfer",
                "status": "warn",
                "detail": "No validation predictions of the reference policy; only fixed tau=0.5 was evaluated. Supply split='val' rows to audit Youden and Spec>=95% transfer.",
            })
        else:
            low = min(transferred, key=lambda r: r["spec"])
            high = max(transferred, key=lambda r: r["spec"])
            detail = (
                f"Thresholds fitted on {n_val} validation slides ({meta['n_val_negatives']} negative). Realized test specificity of the "
                f"Spec>=95% cut-offs: {_fmt(low['spec'], pct=True)}% ({low['policy']}, {low['regime']}) to {_fmt(high['spec'], pct=True)}% ({high['policy']}, {high['regime']})."
            )
            few = meta["n_val_negatives"] < MIN_VAL_NEGATIVES
            if few:
                detail += f" Fewer than {MIN_VAL_NEGATIVES} validation negatives cannot fix a Spec>=95% cut-off."
            missed = low["spec"] < 0.95 - MAX_DROP
            if missed:
                detail += " The lowest value misses the 95% target by more than 2 points."
            items.append({
                "check": "Validation threshold transfer",
                "status": "warn" if few or missed else "pass",
                "detail": detail,
            })

    # 4. Hypergeometric miss risk
    high_risk = sorted({r["policy"] for r in report["hypergeometric_risk"] if r["risk_level"] == "high"})
    if high_risk:
        items.append({
            "check": "Small-lesion hypergeometric miss risk",
            "status": "warn",
            "detail": f"High single-draw miss probability (>25% for <=10-patch lesions) under capped budgets: {', '.join(high_risk)}. Remove the inference cap; multi-draw averaging restores ranking but not small-lesion recall.",
        })

    if emptied or upstream:
        reasons = [f"{', '.join(r['policy'] for r in emptied)} used fallback bags on strictly empty slides"] if emptied else []
        reasons += [f"{len(upstream)} slides were empty before the audit"] if upstream else []
        for item in items:
            if item["status"] == "pass":
                item["status"] = "warn"
                item["detail"] += f" Not a pass: {' and '.join(reasons)}."
    return items


def summarize_predictions(
    predictions: str | Path | pd.DataFrame,
    *,
    out_dir: str | Path,
    reference: str = "full",
    task: str = "auto",
    n_bootstrap: int = 2000,
    seed: int = 3407,
    draws_agg: tuple[str, ...] = ("mean", "max", "noisy_or"),
    warnings_list: list[str] | None = None,
) -> dict[str, Any]:
    """Run paired statistical, E_rand, multi-draw, and calibration audit on a predictions table."""
    warnings_list = list(warnings_list or [])
    if isinstance(predictions, pd.DataFrame):
        df = predictions.copy()
    else:
        pred_path = Path(predictions)
        if not pred_path.exists():
            raise FileNotFoundError(f"Predictions file not found: {pred_path}")
        if pred_path.suffix.lower() == ".json":
            raw = json.loads(pred_path.read_text(encoding="utf-8"))
            rows = raw["records"] if isinstance(raw, dict) and "records" in raw else raw
            df = pd.DataFrame(rows)
        else:
            df = pd.read_csv(pred_path, dtype={"slide_id": str})

    required = {"slide_id", "label", "policy"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"Predictions table missing required columns: {sorted(missing_cols)}")

    df["slide_id"] = df["slide_id"].astype(str)
    df["label"] = pd.to_numeric(df["label"]).astype(int)
    df["policy"] = df["policy"].astype(str)
    df["seed"] = pd.to_numeric(df["seed"]).astype(int) if "seed" in df.columns else 0
    df["draw"] = pd.to_numeric(df["draw"]).astype(int) if "draw" in df.columns else 0
    df = _keep_val_and_test(_use_patient_as_group(df), "The predictions table", warnings_list)

    if "control" in df.columns:
        df["control"] = df["control"].map(
            lambda v: str(v).strip().lower() in {"true", "1", "yes"} if isinstance(v, str) else bool(v)
        )
    else:
        erand_mask = df["policy"].str.endswith("__erand")
        df["control"] = erand_mask
        df.loc[erand_mask, "policy"] = df.loc[erand_mask, "policy"].str.removesuffix("__erand")

    key = ["policy", "control", "seed", "draw", "slide_id"]
    repeated = df[df.duplicated(key)]
    if len(repeated):
        first = ", ".join(f"{k}={v}" for k, v in repeated.iloc[0][key].items())
        raise ValueError(
            f"{len(repeated)} rows repeat the same (policy, control, seed, draw, slide_id) (first: {first}). "
            "Give every random draw and training seed its own 'draw' and 'seed' value: averaging them here would "
            "report multi-draw scores as single-draw scores."
        )

    truthy = {"true", "1", "1.0", "yes"}
    empty_before_audit: list[str] = []
    if "empty_before_audit" in df.columns:
        upstream = df["empty_before_audit"].astype(str).str.lower().isin(truthy)
        empty_before_audit = sorted(df.loc[upstream, "slide_id"].unique())
        df = df[~df["slide_id"].isin(empty_before_audit)].reset_index(drop=True)

    if "strict_empty" in df.columns:
        df["strict_empty"] = df["strict_empty"].astype(str).str.lower().isin(truthy)
    elif "selected_count" in df.columns and (df["selected_count"] == 0).any():
        df["strict_empty"] = df["selected_count"] == 0

    resolved_task = _infer_task(df, task)
    if resolved_task == "binary":
        if "probability" not in df.columns:
            raise ValueError("Binary audit requires a 'probability' column")
        df["probability"] = pd.to_numeric(df["probability"]).astype(float)
        value_col = "probability"
        primary_metric = "auroc"
        primary_fn = binary_auroc
    else:
        if "prediction" not in df.columns:
            raise ValueError("Grading audit requires a 'prediction' column")
        df["prediction"] = pd.to_numeric(df["prediction"]).astype(int)
        value_col = "prediction"
        primary_metric = "qwk"
        num_classes = int(max(df["label"].max(), df["prediction"].max()) + 1)

        def primary_fn(y: np.ndarray, p: np.ndarray) -> float:
            return quadratic_weighted_kappa(y, np.rint(p).astype(int), num_classes=num_classes)

    val_df, test_df = (df[df["split"] == name].copy() for name in ("val", "test"))

    non_ctrl_test = test_df[~test_df["control"]]
    if reference not in set(non_ctrl_test["policy"].unique()):
        raise ValueError(
            f"Reference policy {reference!r} not found in test predictions "
            f"(available: {sorted(non_ctrl_test['policy'].unique())})"
        )

    slides_meta = (
        non_ctrl_test[non_ctrl_test["policy"] == reference]
        .drop_duplicates("slide_id")
        .sort_values("slide_id")
    )
    slide_order = slides_meta["slide_id"].tolist()
    labels = slides_meta["label"].to_numpy(dtype=np.int64)
    group_ids = None
    if "group_id" in slides_meta.columns and slides_meta["group_id"].notna().any():
        groups, missing = slides_meta["group_id"], slides_meta["group_id"].isna()
        if groups.nunique() < groups.count():
            group_ids = groups.astype(str).where(~missing, "slide:" + slides_meta["slide_id"]).tolist()
        if missing.any():
            warnings_list.append(
                f"{missing.sum()} of {len(slides_meta)} test slides have no group_id (first: "
                f"{slides_meta.loc[missing, 'slide_id'].iloc[0]}); each is resampled as its own patient."
            )

    ref_scores, _ = _pivot_cells(
        non_ctrl_test[non_ctrl_test["policy"] == reference], slide_order, value_col
    )

    policies = [reference] + [
        p for p in dict.fromkeys(non_ctrl_test["policy"].tolist()) if p != reference
    ]

    def _empty_bag_stats(pol: str) -> dict[str, Any]:
        if "strict_empty" not in df.columns:
            return dict.fromkeys(
                ("strict_empty_bags", "strict_empty_rate", "strict_empty_val_bags", "empty_bag_fallback")
            )
        test_rows, val_rows = (
            part[(part["policy"] == pol) & ~part["control"] & part["strict_empty"]] for part in (test_df, val_df)
        )
        n_empty = int(test_rows["slide_id"].nunique())
        fallbacks = pd.concat([test_rows, val_rows])["fallback"].dropna() if "fallback" in df.columns else []
        return {
            "strict_empty_bags": n_empty,
            "strict_empty_rate": n_empty / len(slide_order),
            "strict_empty_val_bags": int(val_rows["slide_id"].nunique()),
            "empty_bag_fallback": ", ".join(sorted(set(fallbacks))) or None,
        }

    def _operating_point_deltas(scores: np.ndarray) -> dict[str, Any]:
        """Paired change of Sens@0.5 and Spec@0.5 vs the reference, with 95% CIs."""
        out: dict[str, Any] = {}
        for k, name in enumerate(("sens", "spec")):
            boot = paired_bootstrap_contrast(
                labels, scores, ref_scores, lambda y, p: binary_sens_spec(y, p)[k],
                group_ids=group_ids, n_bootstrap=n_bootstrap, seed=seed,
            )
            out[f"delta_{name}"], out[f"delta_{name}_ci_95"] = boot["delta"], boot["ci_95_delta"]
        return out

    policy_results: list[dict[str, Any]] = []
    contrast_pvals: list[float] = []
    contrast_indices: list[int] = []

    for idx, pol in enumerate(policies):
        sub = non_ctrl_test[non_ctrl_test["policy"] == pol]
        scores, cells = _pivot_cells(sub, slide_order, value_col)
        if resolved_task == "binary":
            per_cell = [compute_binary_metrics(labels, scores[c]) for c in range(scores.shape[0])]
        else:
            per_cell = [
                compute_grading_metrics(labels, np.rint(scores[c]).astype(int), num_classes=num_classes)
                for c in range(scores.shape[0])
            ]
        agg_metrics = {
            k: float(np.nanmean([m[k] for m in per_cell])) for k in per_cell[0]
        }

        mean_sel = float(sub["selected_count"].mean()) if "selected_count" in sub.columns else None
        mean_ref = float(sub["reference_count"].mean()) if "reference_count" in sub.columns else None
        mean_ret = None
        if {"selected_count", "reference_count"}.issubset(sub.columns):
            retention = sub["selected_count"] / sub["reference_count"].clip(lower=1)
            if "strict_empty" in sub.columns:  # the fallback bag is not retained tissue
                retention = retention.mask(sub["strict_empty"], 0.0)
            mean_ret = float(retention.mean())

        if pol == reference:
            boot = paired_bootstrap_contrast(
                labels, scores, scores, primary_fn,
                group_ids=group_ids, n_bootstrap=n_bootstrap, seed=seed,
            )
            entry = {
                "policy": pol,
                "n_cells": len(cells),
                "mean_selected_count": mean_sel,
                "mean_reference_count": mean_ref,
                "mean_retention": mean_ret,
                "metrics": agg_metrics,
                "primary_ci_95": boot["ci_95_a"],
                "delta_primary": 0.0,
                "delta_primary_ci_95": [0.0, 0.0],
                "p_value": 1.0,
                "p_holm": 1.0,
                "significant_holm_0_05": False,
            }
        else:
            boot = paired_bootstrap_contrast(
                labels, scores, ref_scores, primary_fn,
                group_ids=group_ids, n_bootstrap=n_bootstrap, seed=seed,
            )
            entry = {
                "policy": pol,
                "n_cells": len(cells),
                "mean_selected_count": mean_sel,
                "mean_reference_count": mean_ref,
                "mean_retention": mean_ret,
                "metrics": agg_metrics,
                "primary_ci_95": boot["ci_95_a"],
                "delta_primary": boot["delta"],
                "delta_primary_ci_95": boot["ci_95_delta"],
                "p_value": boot["p_value"],
                "p_holm": None,
                "significant_holm_0_05": False,
            }
            contrast_pvals.append(float(boot["p_value"]))
            contrast_indices.append(idx)
        if resolved_task == "binary":
            entry.update(_operating_point_deltas(scores))
        policy_results.append({**entry, **_empty_bag_stats(pol)})

    adjusted_primary = holm_bonferroni(contrast_pvals)
    for list_idx, p_adj in zip(contrast_indices, adjusted_primary):
        policy_results[list_idx]["p_holm"] = p_adj
        policy_results[list_idx]["significant_holm_0_05"] = bool(not math.isnan(p_adj) and p_adj < 0.05)

    # E_rand contrasts
    ctrl_test = test_df[test_df["control"]]
    erand_results: list[dict[str, Any]] = []
    erand_pvals: list[float] = []
    for pol in policies:
        ctrl_sub = ctrl_test[ctrl_test["policy"] == pol]
        if ctrl_sub.empty:
            continue
        rule_sub = non_ctrl_test[non_ctrl_test["policy"] == pol]
        rule_scores, _ = _pivot_cells(rule_sub, slide_order, value_col)
        ctrl_scores, _ = _pivot_cells(ctrl_sub, slide_order, value_col)
        boot = paired_bootstrap_contrast(
            labels, rule_scores, ctrl_scores, primary_fn,
            group_ids=group_ids, n_bootstrap=n_bootstrap, seed=seed,
        )
        mean_sel = float(rule_sub["selected_count"].mean()) if "selected_count" in rule_sub.columns else None
        erand_results.append({
            "policy": pol,
            "mean_selected_count": mean_sel,
            "rule_metric": boot["mean_a"],
            "random_metric": boot["mean_b"],
            "erand": boot["delta"],
            "erand_ci_95": boot["ci_95_delta"],
            "p_value": boot["p_value"],
            "p_holm": None,
            "significant_holm_0_05": False,
            "diagnosis": "cardinality_explained",
        })
        erand_pvals.append(float(boot["p_value"]))

    for row, p_adj in zip(erand_results, holm_bonferroni(erand_pvals)):
        row["p_holm"] = p_adj
        sig = bool(not math.isnan(p_adj) and p_adj < 0.05)
        row["significant_holm_0_05"] = sig
        if sig and (row["erand"] or 0.0) < 0.0:
            row["diagnosis"] = "structured_deletion"
        elif sig and (row["erand"] or 0.0) > 0.0:
            row["diagnosis"] = "structured_enrichment"

    # Multi-draw aggregations (binary, for policies with >1 draw per seed)
    multidraw_results: list[dict[str, Any]] = []
    if resolved_task == "binary":
        ref_auroc = float(np.nanmean([binary_auroc(labels, ref_scores[c]) for c in range(ref_scores.shape[0])]))
        for pol in policies:
            sub = non_ctrl_test[non_ctrl_test["policy"] == pol]
            n_draws = int(sub["draw"].nunique())
            if n_draws <= 1:
                continue
            # Single-draw reference row
            single_scores, _ = _pivot_cells(sub, slide_order, value_col)
            single_cells = [compute_binary_metrics(labels, single_scores[c]) for c in range(single_scores.shape[0])]
            single_agg = {k: float(np.nanmean([m[k] for m in single_cells])) for k in single_cells[0]}
            multidraw_results.append({
                "policy": pol,
                "n_draws": n_draws,
                "mode": "single_draw",
                "metrics": single_agg,
                "delta_auroc_vs_ref": single_agg["auroc"] - ref_auroc,
                **_operating_point_deltas(single_scores),
            })
            seeds = sorted(sub["seed"].unique().tolist())
            for agg_mode in draws_agg:
                per_seed_scores = np.stack([
                    aggregate_multidraw_probabilities(
                        _pivot_cells(sub[sub["seed"] == s], slide_order, value_col)[0], mode=agg_mode
                    )
                    for s in seeds
                ])
                per_seed_metrics = [compute_binary_metrics(labels, probs) for probs in per_seed_scores]
                agg = {k: float(np.nanmean([m[k] for m in per_seed_metrics])) for k in per_seed_metrics[0]}
                multidraw_results.append({
                    "policy": pol,
                    "n_draws": n_draws,
                    "mode": agg_mode,
                    "metrics": agg,
                    "delta_auroc_vs_ref": agg["auroc"] - ref_auroc,
                    **_operating_point_deltas(per_seed_scores),
                })

    # Validation threshold transfer (binary)
    threshold_transfer: list[dict[str, Any]] = []
    if resolved_task == "binary" and not val_df.empty:
        val_non_ctrl = val_df[~val_df["control"]]
        val_ref = val_non_ctrl[val_non_ctrl["policy"] == reference]
        if not val_ref.empty:
            ref_taus: dict[str, dict[int, float]] = {"youden": {}, "spec95": {}}
            for s, g in val_ref.groupby("seed"):
                ref_taus["youden"][int(s)] = fit_youden_threshold(g["probability"].to_numpy(), g["label"].to_numpy())
                ref_taus["spec95"][int(s)] = fit_spec_threshold(g["probability"].to_numpy(), g["label"].to_numpy(), 0.95)

            def _eval_with_taus(pol_name: str, taus_by_seed: dict[int, float]) -> dict[str, float]:
                sub = non_ctrl_test[non_ctrl_test["policy"] == pol_name]
                scores, cells = _pivot_cells(sub, slide_order, value_col)
                baccs, senss, specs = [], [], []
                for c, (s, _) in enumerate(cells):
                    tau = taus_by_seed.get(s, 0.5)
                    se, sp = binary_sens_spec(labels, scores[c], threshold=tau)
                    senss.append(se)
                    specs.append(sp)
                    baccs.append(0.5 * (se + sp))
                return {
                    "mean_threshold": float(np.mean(list(taus_by_seed.values()))),
                    "bacc": float(np.nanmean(baccs)),
                    "sens": float(np.nanmean(senss)),
                    "spec": float(np.nanmean(specs)),
                }

            ref_base_eval = {
                "fixed_05": _eval_with_taus(reference, {s: 0.5 for s in ref_taus["youden"]}),
                "youden": _eval_with_taus(reference, ref_taus["youden"]),
                "spec95": _eval_with_taus(reference, ref_taus["spec95"]),
            }
            for pol in policies:
                val_pol = val_non_ctrl[val_non_ctrl["policy"] == pol]
                pol_taus_youden = {}
                pol_taus_spec95 = {}
                for s, g in val_pol.groupby("seed"):
                    pol_taus_youden[int(s)] = fit_youden_threshold(g["probability"].to_numpy(), g["label"].to_numpy())
                    pol_taus_spec95[int(s)] = fit_spec_threshold(g["probability"].to_numpy(), g["label"].to_numpy(), 0.95)

                regimes: list[tuple[str, dict[int, float], str]] = [
                    ("fixed_05", {s: 0.5 for s in ref_taus["youden"]}, "fixed_05"),
                    ("youden_ref_transfer", ref_taus["youden"], "youden"),
                    ("spec95_ref_transfer", ref_taus["spec95"], "spec95"),
                ]
                if pol != reference and pol_taus_youden:
                    regimes.append(("youden_recalibrated", pol_taus_youden, "youden"))
                    regimes.append(("spec95_recalibrated", pol_taus_spec95, "spec95"))
                for regime_name, taus, base_key in regimes:
                    res = _eval_with_taus(pol, taus)
                    threshold_transfer.append({
                        "policy": pol,
                        "regime": regime_name,
                        **res,
                        "delta_sens_vs_ref": res["sens"] - ref_base_eval[base_key]["sens"],
                    })

    # Subgroup breakdown
    subgroup_results: list[dict[str, Any]] = []
    if "subgroup" in slides_meta.columns and slides_meta["subgroup"].notna().any():
        subgroups = [
            str(sg) for sg in slides_meta["subgroup"].dropna().unique().tolist() if str(sg).strip()
        ]
        if len(subgroups) > 0:
            sg_arr = slides_meta["subgroup"].fillna("").astype(str).to_numpy()
            for pol in policies:
                sub = non_ctrl_test[non_ctrl_test["policy"] == pol]
                scores, _ = _pivot_cells(sub, slide_order, value_col)
                for sg in subgroups:
                    mask = sg_arr == sg
                    if not np.any(mask):
                        continue
                    sub_y = labels[mask]
                    if resolved_task == "binary":
                        if np.all(sub_y == 1):
                            val = float(np.mean([binary_sens_spec(sub_y, scores[c, mask])[0] for c in range(scores.shape[0])]))
                            mname = "sensitivity@0.5"
                        elif np.all(sub_y == 0):
                            val = float(np.mean([binary_sens_spec(sub_y, scores[c, mask])[1] for c in range(scores.shape[0])]))
                            mname = "specificity@0.5"
                        else:
                            val = float(np.nanmean([binary_auroc(sub_y, scores[c, mask]) for c in range(scores.shape[0])]))
                            mname = "auroc"
                    else:
                        val = float(np.nanmean([
                            multiclass_bacc(sub_y, np.rint(scores[c, mask]).astype(int))
                            for c in range(scores.shape[0])
                        ]))
                        mname = "bacc"
                    subgroup_results.append({
                        "policy": pol,
                        "subgroup": sg,
                        "n": int(mask.sum()),
                        "metric_name": mname,
                        "value": val,
                    })

    # Hypergeometric miss-risk diagnostic
    hypergeometric_risk: list[dict[str, Any]] = []
    if {"selected_count", "reference_count"}.issubset(non_ctrl_test.columns):
        median_n = int(round(float(non_ctrl_test[non_ctrl_test["policy"] == reference]["reference_count"].median())))
        if median_n >= 10:
            for pol in policies:
                if pol == reference:
                    continue
                sub = non_ctrl_test[non_ctrl_test["policy"] == pol]
                med_b = int(round(float(sub["selected_count"].median())))
                n_draws = max(1, int(sub["draw"].nunique()))
                not_applicable = _why_not_uniform(pol)
                if not_applicable:
                    hypergeometric_risk.append({
                        "policy": pol,
                        "median_bag_size": median_n,
                        "budget": med_b,
                        "lesion_patches": None,
                        "n_draws": n_draws,
                        "p_miss_single": None,
                        "p_miss_multidraw": None,
                        "risk_level": f"n/a ({not_applicable})",
                    })
                    continue
                if med_b >= median_n:
                    continue
                for k in (5, 10, 25):
                    if k >= median_n:
                        continue
                    p1 = hypergeometric_miss_probability(median_n, k, med_b)
                    pd_val = multidraw_miss_probability(median_n, k, med_b, n_draws)
                    risk = "high" if (k <= 10 and p1 > 0.25) else ("moderate" if p1 > 0.05 else "low")
                    hypergeometric_risk.append({
                        "policy": pol,
                        "median_bag_size": median_n,
                        "budget": med_b,
                        "lesion_patches": k,
                        "n_draws": n_draws,
                        "p_miss_single": p1,
                        "p_miss_multidraw": pd_val,
                        "risk_level": risk,
                    })

    n_val_slides = int(val_df["slide_id"].nunique()) if not val_df.empty else 0
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "metadata": {
            "task": resolved_task,
            "primary_metric": primary_metric,
            "reference_policy": reference,
            "out_dir": str(out_path),
            "n_test_slides": len(slide_order),
            "n_val_slides": n_val_slides,
            "n_val_negatives": int(val_df.loc[val_df["label"] == 0, "slide_id"].nunique()),
            "empty_before_audit": empty_before_audit,
            "n_groups": len(set(group_ids)) if group_ids is not None else None,
            "n_bootstrap": int(n_bootstrap),
            "seed": int(seed),
            "policies": policies,
        },
        "policy_results": policy_results,
        "erand_results": erand_results,
        "multidraw_results": multidraw_results,
        "threshold_transfer": threshold_transfer,
        "subgroup_results": subgroup_results,
        "hypergeometric_risk": hypergeometric_risk,
        "warnings": warnings_list,
    }
    report["deployment_checklist"] = _build_deployment_checklist(report)
    clean_report = _clean_json(report)

    (out_path / "audit_report.json").write_text(
        json.dumps(clean_report, indent=2) + "\n", encoding="utf-8"
    )
    (out_path / "audit_report.md").write_text(
        _render_markdown_report(clean_report), encoding="utf-8"
    )
    return clean_report


# ------------------------------------------------------------------ end-to-end runner
def run_audit(
    *,
    features_dir: str | Path,
    metadata_csv: str | Path,
    out_dir: str | Path,
    checkpoint: str | Path | None = None,
    predictor_spec: str | Callable[[torch.Tensor], Any] | None = None,
    policies: list[str] | tuple[str, ...] | None = None,
    task: str = "auto",
    draws: int = 5,
    n_bootstrap: int = 2000,
    seed: int = 3407,
    device: str = "cpu",
    draws_agg: tuple[str, ...] = ("mean", "max", "noisy_or"),
    level0_span: int | None = None,
    output_type: str | None = None,
) -> dict[str, Any]:
    """Run paired front-end auditing over frozen WSI features and a frozen MIL predictor.

    ``level0_span`` overrides the level-0 grid step recorded in the feature files. ``output_type`` ("prob" or
    "logit") is required when the model returns a single number per slide. Slides without a feature file or with
    zero patches are not scored; the report counts them as empty before the audit.
    """
    feat_root = Path(expand_env_vars(str(features_dir)))
    if not feat_root.is_dir():
        raise FileNotFoundError(f"Feature directory not found: {feat_root}")
    meta_path = Path(expand_env_vars(str(metadata_csv)))
    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {meta_path}")

    meta = pd.read_csv(meta_path, dtype={"slide_id": str})
    for col in ("slide_id", "label"):
        if col not in meta.columns:
            raise ValueError(f"Metadata CSV missing required column: {col!r}")
    meta["slide_id"] = meta["slide_id"].astype(str)
    meta["label"] = pd.to_numeric(meta["label"]).astype(int)
    warnings_list: list[str] = []
    eval_meta = _keep_val_and_test(_use_patient_as_group(meta), f"Metadata CSV {meta_path}", warnings_list)
    if eval_meta["slide_id"].duplicated().any():
        first = eval_meta.loc[eval_meta["slide_id"].duplicated(), "slide_id"].iloc[0]
        raise ValueError(f"Metadata CSV {meta_path} lists slide {first!r} more than once")

    raw_policies = list(policies) if policies else list(DEFAULT_AUDIT_POLICIES)
    if "full" not in [p.lower() for p in raw_policies]:
        raw_policies = ["full", *raw_policies]
    specs: list[PolicySpec] = [parse_policy_spec(p) for p in raw_policies]

    predictor = load_predictor(
        checkpoint=checkpoint, predictor_spec=predictor_spec, device=device, output_type=output_type
    )
    skipped_policies: set[str] = set()
    empty_before_audit: dict[str, list[str]] = {"no feature file": [], "zero patches": []}
    rows: list[dict[str, Any]] = []

    for row in eval_meta.itertuples(index=False):
        sid = str(row.slide_id)
        try:
            bag = load_slide_bag(feat_root, sid)
        except FileNotFoundError:
            bag = None
        if bag is None or bag["features"].numel() == 0:
            empty_before_audit["no feature file" if bag is None else "zero patches"].append(sid)
            rows.append({
                "slide_id": sid, "label": int(row.label), "split": str(row.split), "seed": int(seed),
                "policy": "full", "control": False, "draw": 0, "selected_count": 0, "reference_count": 0,
                "strict_empty": False, "fallback": "none", "empty_before_audit": True,
            })
            continue
        features: torch.Tensor = bag["features"]
        coords: torch.Tensor | None = bag["coords"]
        tissue: torch.Tensor | None = bag["tissue_fraction"]
        grid_step: int | None = bag["grid_step"] if level0_span is None else int(level0_span)
        n_total = int(len(features))

        base_meta: dict[str, Any] = {
            "slide_id": sid,
            "label": int(row.label),
            "split": str(row.split),
            "seed": int(seed),
            "reference_count": n_total,
            "strict_empty": False,
            "fallback": "none",
            "empty_before_audit": False,
        }
        if hasattr(row, "group_id") and pd.notna(row.group_id):
            base_meta["group_id"] = str(row.group_id)
        if hasattr(row, "subgroup") and pd.notna(row.subgroup):
            base_meta["subgroup"] = str(row.subgroup)

        for spec in specs:
            if spec.name in skipped_policies:
                continue
            if spec.kind == "tissue_threshold" and tissue is None:
                skipped_policies.add(spec.name)
                warnings_list.append(
                    f"Skipped policy '{spec.name}': 'tissue_fraction' not present in {bag['path']}."
                )
                continue
            if spec.kind in {"clam", "small_component", "largest_k", "localized", "stripe", "stratified"} and coords is None:
                skipped_policies.add(spec.name)
                warnings_list.append(
                    f"Skipped policy '{spec.name}': 'coords' not present in {bag['path']}."
                )
                continue

            if spec.is_stochastic:
                for d in range(int(draws)):
                    idx = select_policy_indices(
                        features, coords, spec,
                        seed=seed, draw=d, slide_id=sid,
                        tissue_fraction=tissue, grid_step=grid_step,
                    )
                    probs = predictor(features[idx])
                    rows.append({
                        **base_meta,
                        "policy": spec.name,
                        "control": False,
                        "draw": d,
                        "selected_count": int(len(idx)),
                        "probability": float(probs[1]) if len(probs) == 2 else float(probs.max()),
                        "prediction": int(np.argmax(probs)),
                    })
            else:
                was_empty = False
                if spec.is_cleanup:
                    idx, was_empty = select_cleanup_indices(
                        n_total, coords, spec, slide_id=sid, tissue_fraction=tissue, grid_step=grid_step
                    )
                else:
                    idx = select_policy_indices(features, coords, spec, slide_id=sid)
                empty_info: dict[str, Any] = {}
                if was_empty:
                    fallback = "highest_tissue_patch" if spec.kind == "tissue_threshold" else "largest_component"
                    empty_info = {"strict_empty": True, "fallback": fallback}
                probs = predictor(features[idx])
                rows.append({
                    **base_meta,
                    **empty_info,
                    "policy": spec.name,
                    "control": False,
                    "draw": 0,
                    "selected_count": int(len(idx)),
                    "probability": float(probs[1]) if len(probs) == 2 else float(probs.max()),
                    "prediction": int(np.argmax(probs)),
                })
                if spec.is_cleanup:
                    for d in range(int(draws)):
                        r_idx = exact_cardinality_random_indices(
                            n_total,
                            len(idx),
                            seed=seed,
                            draw=d,
                            slide_id=sid,
                            policy_name=spec.name,
                        )
                        r_probs = predictor(features[r_idx])
                        rows.append({
                            **base_meta,
                            "policy": spec.name,
                            "control": True,
                            "draw": d,
                            "selected_count": int(len(r_idx)),
                            "probability": float(r_probs[1]) if len(r_probs) == 2 else float(r_probs.max()),
                            "prediction": int(np.argmax(r_probs)),
                        })

    for reason, slides in empty_before_audit.items():
        if slides:
            warnings_list.append(f"{len(slides)} slides have {reason} in {feat_root} (first: {slides[0]}) and are not scored.")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    pred_df = pd.DataFrame(rows)
    if "prediction" not in pred_df.columns:
        raise ValueError(f"No slide in {meta_path} has a feature bag with at least one patch in {feat_root}")
    pred_df["prediction"] = pred_df["prediction"].astype("Int64")  # slides empty before the audit have none
    pred_df.to_csv(out_path / "predictions.csv", index=False)

    return summarize_predictions(
        pred_df,
        out_dir=out_path,
        reference="full",
        task=task,
        n_bootstrap=n_bootstrap,
        seed=seed,
        draws_agg=draws_agg,
        warnings_list=warnings_list,
    )


def run_audit_from_config(config_path: str | Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load YAML audit config and apply optional CLI overrides."""
    # load_yaml anchors relative paths at the repository root, so a config in the caller's directory goes first.
    config_path = Path(config_path)
    cfg = load_yaml(config_path.resolve() if config_path.is_file() else config_path)
    merged = {**cfg, **{k: v for k, v in (overrides or {}).items() if v is not None}}
    return run_audit(
        features_dir=merged["features_dir"],
        metadata_csv=merged["metadata"],
        out_dir=merged["out"],
        checkpoint=merged.get("checkpoint"),
        predictor_spec=merged.get("predictor"),
        policies=merged.get("policies"),
        task=str(merged.get("task", "auto")),
        draws=int(merged.get("draws", 5)),
        n_bootstrap=int(merged.get("bootstrap", 2000)),
        seed=int(merged.get("seed", 3407)),
        device=str(merged.get("device", "cpu")),
        draws_agg=tuple(merged.get("draws_agg", ("mean", "max", "noisy_or"))),
        level0_span=merged.get("level0_span"),
        output_type=merged.get("output_type"),
    )


# ------------------------------------------------------------------ environment health check
def _probe_module(import_name: str) -> dict[str, Any]:
    try:
        mod = importlib.import_module(import_name)
        return {"installed": True, "version": str(getattr(mod, "__version__", "unknown"))}
    except Exception as exc:
        return {"installed": False, "error": str(exc)}


def check_environment(
    *,
    features_dir: str | Path | None = None,
    metadata_csv: str | Path | None = None,
) -> dict[str, Any]:
    """Inspect core/optional dependencies, environment variables, and optional dataset health."""
    core_pkgs = {
        "numpy": "numpy",
        "pandas": "pandas",
        "scipy": "scipy",
        "scikit-learn": "sklearn",
        "torch": "torch",
        "h5py": "h5py",
        "PyYAML": "yaml",
        "einops": "einops",
        "tqdm": "tqdm",
    }
    optional_groups = {
        "wsi": {"openslide-python": "openslide", "opencv-python": "cv2", "timm": "timm", "torchvision": "torchvision"},
        "plot": {"matplotlib": "matplotlib"},
        "dev": {"pytest": "pytest", "ruff": "ruff"},
    }

    core_status = {pkg: _probe_module(mod) for pkg, mod in core_pkgs.items()}
    optional_status = {
        group: {pkg: _probe_module(mod) for pkg, mod in mapping.items()}
        for group, mapping in optional_groups.items()
    }
    data_root = os.environ.get("BAGSHIFT_DATA_ROOT")
    paths_report: dict[str, Any] = {
        "BAGSHIFT_DATA_ROOT": {
            "value": data_root,
            "exists": bool(data_root and Path(data_root).exists()),
        }
    }

    data_ok = not data_root or Path(data_root).exists()
    if features_dir is not None:
        fdir = Path(expand_env_vars(str(features_dir)))
        h5_count = len(list(fdir.glob("*.h5"))) if fdir.exists() else 0
        pt_count = len(list(fdir.glob("*.pt"))) if fdir.exists() else 0
        paths_report["features_dir"] = {
            "path": str(fdir),
            "exists": fdir.exists(),
            "h5_files": h5_count,
            "pt_files": pt_count,
        }
        data_ok = data_ok and fdir.exists() and (h5_count + pt_count > 0)

    if metadata_csv is not None:
        mpath = Path(expand_env_vars(str(metadata_csv)))
        info: dict[str, Any] = {"path": str(mpath), "exists": mpath.exists()}
        if mpath.exists():
            frame = pd.read_csv(mpath, dtype={"slide_id": str})
            info["n_rows"] = int(len(frame))
            info["columns"] = list(frame.columns)
            info["has_required_columns"] = {"slide_id", "label"}.issubset(frame.columns)
            if features_dir is not None and info["has_required_columns"]:
                fdir = Path(expand_env_vars(str(features_dir)))
                missing = [
                    str(sid)
                    for sid in frame["slide_id"].astype(str)
                    if not (fdir / f"{sid}.h5").exists() and not (fdir / f"{sid}.pt").exists()
                ]
                info["missing_feature_files"] = len(missing)
                data_ok = data_ok and len(missing) == 0
            data_ok = data_ok and bool(info["has_required_columns"])
        else:
            data_ok = False
        paths_report["metadata_csv"] = info

    core_ok = all(item["installed"] for item in core_status.values())
    return {
        "ok": bool(core_ok and data_ok),
        "python": platform.python_version(),
        "executable": sys.executable,
        "core_dependencies": core_status,
        "optional_dependencies": optional_status,
        "paths": paths_report,
    }
