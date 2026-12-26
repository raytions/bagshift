"""End-to-end tests for bagshift.audit policies, metrics, runner, and CLI."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
import yaml

import bagshift
from bagshift.audit.cli import main as audit_cli_main
from bagshift.audit.metrics import (
    binary_auroc,
    binary_brier,
    binary_ece,
    fit_spec_threshold,
    fit_youden_threshold,
    holm_bonferroni,
    hypergeometric_miss_probability,
    multidraw_miss_probability,
    paired_bootstrap_contrast,
    quadratic_weighted_kappa,
)
from bagshift.audit.policies import (
    aggregate_multidraw_probabilities,
    exact_cardinality_random_indices,
    parse_policy_spec,
    select_cleanup_indices,
    select_policy_indices,
)
from bagshift.audit.runner import load_predictor, load_slide_bag
from bagshift.config import expand_env_vars, resolve_path
from bagshift.panda.model import PandaMIL


def _make_synthetic_audit_fixture(tmp_path: Path, *, use_pt: bool = False):
    """Build synthetic two-fragment slides where focal lesions live in the smaller fragment."""
    feat_dir = tmp_path / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)

    # Deterministic linear-ish ABMIL checkpoint whose positive class responds to high mean feature[0].
    torch.manual_seed(123)
    cfg = {
        "visual_dim": 8,
        "hidden_dim": 16,
        "embedding_dim": 8,
        "attention_dim": 8,
        "num_classes": 2,
        "dropout": 0.0,
    }
    model = PandaMIL(**cfg).eval()
    # Train quickly on 2 prototype bags using a directional signal that survives LayerNorm.
    lesion_vec = torch.tensor([3.0, -3.0, 3.0, -3.0, 3.0, -3.0, 3.0, -3.0], dtype=torch.float32)
    benign_vec = -lesion_vec * 0.25
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    pos_bag = benign_vec.view(1, 1, 8).repeat(1, 10, 1)
    pos_bag[:, -2:, :] = lesion_vec
    neg_bag = benign_vec.view(1, 1, 8).repeat(1, 10, 1)
    mask = torch.ones((1, 10), dtype=torch.bool)
    for _ in range(40):
        opt.zero_grad()
        _, logits_p, _ = model.encode(pos_bag, mask)
        _, logits_n, _ = model.encode(neg_bag, mask)
        loss = torch.nn.functional.cross_entropy(
            torch.cat([logits_p, logits_n], dim=0), torch.tensor([1, 0])
        )
        loss.backward()
        opt.step()
    model.eval()

    ckpt_path = tmp_path / "dummy_abmil.pt"
    torch.save({"model": model.state_dict(), "config": {"model": cfg, "seed": 123}}, ckpt_path)

    rng = np.random.default_rng(42)
    rows = []
    # Component A: 6x6 = 36 patches (grid step 256); Component B: 3x2 = 6 patches; Component C: 2x1 = 2 patches
    coords_a = np.stack(np.meshgrid(np.arange(6) * 256, np.arange(6) * 256), axis=-1).reshape(-1, 2)
    coords_b = np.stack(np.meshgrid(np.arange(15, 18) * 256, np.arange(2) * 256), axis=-1).reshape(-1, 2)
    coords_c = np.stack(np.meshgrid(np.arange(25, 27) * 256, np.arange(1) * 256), axis=-1).reshape(-1, 2)
    coords = np.vstack([coords_a, coords_b, coords_c]).astype(np.int64)  # 44 patches total

    for i in range(28):
        sid = f"slide_{i:03d}"
        label = i % 2
        split = "val" if i < 8 else "test"
        group_id = f"patient_{i // 2:02d}"
        subgroup = "micro" if label == 1 else "normal"
        feats = benign_vec.numpy()[None, :] + rng.normal(0.0, 0.15, size=(44, 8)).astype(np.float32)
        if label == 1:
            # Place lesion exclusively in Component B (indices 36..41), dropped by k1 and s8!
            feats[36:42] = lesion_vec.numpy()[None, :] + rng.normal(0.0, 0.15, size=(6, 8)).astype(np.float32)
        tissue = np.full(44, 0.95, dtype=np.float32)
        tissue[36:42] = 0.80
        tissue[42:] = 0.65

        if use_pt:
            torch.save(
                {
                    "features": torch.from_numpy(feats),
                    "coords": torch.from_numpy(coords),
                    "tissue_fraction": torch.from_numpy(tissue),
                    "level0_span": 256,
                },
                feat_dir / f"{sid}.pt",
            )
        else:
            with h5py.File(feat_dir / f"{sid}.h5", "w") as h5:
                h5.create_dataset("features", data=feats)
                h5.create_dataset("coords", data=coords)
                h5.create_dataset("tissue_fraction", data=tissue)
                h5.attrs["level0_span"] = 256

        rows.append({
            "slide_id": sid,
            "label": label,
            "split": split,
            "group_id": group_id,
            "subgroup": subgroup,
        })

    meta_path = tmp_path / "metadata.csv"
    pd.DataFrame(rows).to_csv(meta_path, index=False)
    return feat_dir, meta_path, ckpt_path


def test_policies_cleanup_selectors_and_erand():
    # Three 8-connected components of sizes 36, 6, 2 at step 256
    coords_a = np.stack(np.meshgrid(np.arange(6) * 256, np.arange(6) * 256), axis=-1).reshape(-1, 2)
    coords_b = np.stack(np.meshgrid(np.arange(15, 18) * 256, np.arange(2) * 256), axis=-1).reshape(-1, 2)
    coords_c = np.stack(np.meshgrid(np.arange(25, 27) * 256, np.arange(1) * 256), axis=-1).reshape(-1, 2)
    coords = torch.tensor(np.vstack([coords_a, coords_b, coords_c]), dtype=torch.long)
    features = torch.randn(44, 8)
    tissue = torch.cat([torch.full((36,), 0.95), torch.full((6,), 0.80), torch.full((2,), 0.60)])

    assert len(select_policy_indices(features, coords, "full")) == 44
    assert len(select_policy_indices(features, coords, "k1", grid_step=256)) == 36
    assert len(select_policy_indices(features, coords, "k2", grid_step=256)) == 42
    assert len(select_policy_indices(features, coords, "k3", grid_step=256)) == 44
    assert len(select_policy_indices(features, coords, "s8", grid_step=256)) == 36
    assert len(select_policy_indices(features, coords, "s32", grid_step=256)) == 36
    # CLAM100 with step 256 -> min_size = 401 -> falls back to largest component (36)
    assert len(select_policy_indices(features, coords, "clam100", grid_step=256)) == 36
    assert len(select_policy_indices(features, coords, "t75", tissue_fraction=tissue)) == 42
    assert len(select_policy_indices(features, coords, "t90", tissue_fraction=tissue)) == 36
    assert len(select_policy_indices(features, coords, "t100", tissue_fraction=tissue)) == 1

    for name in ("cap_12", "dispersed_12", "localized_12", "stripe_12", "stratified_12", "kcenter_12"):
        idx = select_policy_indices(features, coords, name, seed=7, draw=0, slide_id="s1")
        assert len(idx) == 12
        assert len(torch.unique(idx)) == 12

    # Exact-cardinality random control matches cardinality and is deterministic
    k1_idx = select_policy_indices(features, coords, "k1", grid_step=256)
    r1 = exact_cardinality_random_indices(44, len(k1_idx), seed=7, draw=0, slide_id="s1", policy_name="k1")
    r2 = exact_cardinality_random_indices(44, len(k1_idx), seed=7, draw=0, slide_id="s1", policy_name="k1")
    assert len(r1) == len(k1_idx) == 36
    assert torch.equal(r1, r2)
    assert parse_policy_spec("clam100").is_cleanup is True
    assert parse_policy_spec("cap_512").is_cap is True


def _grid(columns: int, rows: int, x: int = 0, y: int = 0, step: int = 256) -> np.ndarray:
    return np.stack(np.meshgrid(x + np.arange(columns) * step, y + np.arange(rows) * step), axis=-1).reshape(-1, 2)


def _write_clam_bag(path: Path, coords: np.ndarray, **coords_attrs) -> None:
    """Write a bag the way CLAM does: batched arrays, step metadata only on ``coords``."""
    with h5py.File(path, "w") as h5:
        h5["features"] = np.random.default_rng(0).normal(size=(1, len(coords), 8)).astype(np.float32)
        h5["coords"] = coords[None]
        h5["coords"].attrs.update(coords_attrs)


def test_strictly_empty_bag_warns_and_never_passes(tmp_path: Path, capsys):
    # 100 patches at step 256 cover less than 100 * 512^2 px, so clam100 admits nothing.
    kept, was_empty = select_cleanup_indices(100, torch.from_numpy(_grid(10, 10)), "clam100", grid_step=256)
    assert was_empty is True
    assert len(kept) == 100  # fallback bag: the largest component

    _, _, ckpt_path = _make_synthetic_audit_fixture(tmp_path)
    feat_dir = tmp_path / "clam"
    feat_dir.mkdir()
    for i in range(4):
        _write_clam_bag(feat_dir / f"b{i}.h5", _grid(10, 10), patch_size=256, downsample=(1.0, 1.0))
    meta_path = tmp_path / "clam.csv"
    pd.DataFrame({"slide_id": [f"b{i}" for i in range(4)], "label": [0, 1, 0, 1]}).to_csv(meta_path, index=False)
    out_dir = tmp_path / "strict"
    capsys.readouterr()
    assert audit_cli_main([
        "run", "--features-dir", str(feat_dir), "--metadata", str(meta_path), "--checkpoint", str(ckpt_path),
        "--policies", "clam100", "s8", "--draws", "1", "--bootstrap", "20", "--out", str(out_dir),
    ]) == 0

    report = json.loads((out_dir / "audit_report.json").read_text(encoding="utf-8"))
    rows = {r["policy"]: r for r in report["policy_results"]}
    assert (rows["clam100"]["strict_empty_bags"], rows["clam100"]["strict_empty_rate"]) == (4, 1.0)
    assert rows["clam100"]["empty_bag_fallback"] == "largest_component"
    assert (rows["s8"]["strict_empty_bags"], rows["s8"]["empty_bag_fallback"]) == (0, None)
    assert (rows["clam100"]["mean_retention"], rows["s8"]["mean_retention"]) == (0.0, 1.0)  # a fallback bag retains nothing
    preds = pd.read_csv(out_dir / "predictions.csv")
    flagged = preds[preds["strict_empty"]]
    assert set(flagged["policy"]) == {"clam100"} and not flagged["control"].any()
    assert set(flagged["fallback"]) == {"largest_component"} and len(flagged) == 4
    for text in (capsys.readouterr().out, (out_dir / "audit_report.md").read_text(encoding="utf-8")):
        assert "[WARN]" in text and "clam100 4/4 (100.0%)" in text
        assert "[PASS]" not in text

    # Summarizing the saved predictions keeps the counts; a table without the column is reported as such.
    assert audit_cli_main([
        "summarize", "--predictions", str(out_dir / "predictions.csv"), "--out", str(out_dir), "--bootstrap", "20",
    ]) == 0
    assert "clam100 4/4 (100.0%)" in capsys.readouterr().out
    preds.drop(columns=["strict_empty", "fallback"]).to_csv(tmp_path / "external.csv", index=False)
    assert audit_cli_main([
        "summarize", "--predictions", str(tmp_path / "external.csv"), "--out", str(out_dir), "--bootstrap", "20",
    ]) == 0
    assert "[WARN] Strict-empty bags: Not recorded" in capsys.readouterr().out


def test_components_span_contours_with_different_grid_phases():
    # CLAM starts a new grid at each contour's bounding box, so contours do not share a phase.
    coords = torch.from_numpy(np.vstack([_grid(10, 10), _grid(10, 10, x=37, y=5003)]))
    kept, was_empty = select_cleanup_indices(200, coords, "k1", grid_step=256)
    assert kept.tolist() == list(range(100)) and was_empty is False
    # Contours less than one patch apart are one component, whatever their phases (a shared grid would collide).
    touching = torch.from_numpy(np.vstack([_grid(10, 10), _grid(10, 10, x=37, y=2400)]))
    assert len(select_policy_indices(torch.zeros(200, 8), touching, "k1", grid_step=256)) == 200


def test_grid_step_comes_from_metadata_or_the_caller(tmp_path: Path):
    for name, attrs, expected in (
        ("clam", {"patch_size": 256, "downsample": (4.0, 4.0001)}, 1024),
        ("clam_stride", {"patch_size": 256, "step_size": 128, "downsample": (1.0, 1.0)}, 128),
        ("trident", {"patch_size": 256, "patch_size_level0": 512, "overlap": 0}, 512),
        ("trident_overlap", {"patch_size": 256, "patch_size_level0": 512, "overlap": 64}, None),
        ("no_downsample", {"patch_size": 256}, None),
        ("bare", {}, None),
    ):
        _write_clam_bag(tmp_path / f"{name}.h5", _grid(10, 10), **attrs)
        assert load_slide_bag(tmp_path, name)["grid_step"] == expected, name

    _, _, ckpt_path = _make_synthetic_audit_fixture(tmp_path / "toy")
    meta_path = tmp_path / "bare.csv"
    pd.DataFrame({"slide_id": ["bare", "no_downsample"], "label": [0, 1]}).to_csv(meta_path, index=False)
    command = [
        "run", "--features-dir", str(tmp_path), "--metadata", str(meta_path), "--checkpoint", str(ckpt_path),
        "--policies", "k1", "--draws", "1", "--bootstrap", "20", "--out", str(tmp_path / "out"),
    ]
    with pytest.raises(ValueError, match="needs the level-0 grid step"):
        audit_cli_main(command)
    assert audit_cli_main([*command, "--level0-span", "256"]) == 0


def test_multidraw_aggregations_and_metrics():
    draws = np.array([[0.2, 0.8], [0.5, 0.9], [0.1, 0.7]])
    np.testing.assert_allclose(aggregate_multidraw_probabilities(draws, "mean"), [0.8 / 3, 0.8])
    np.testing.assert_allclose(aggregate_multidraw_probabilities(draws, "max"), [0.5, 0.9])
    expected_noisy_or = [1.0 - (0.8 * 0.5 * 0.9), 1.0 - (0.2 * 0.1 * 0.3)]
    np.testing.assert_allclose(aggregate_multidraw_probabilities(draws, "noisy_or"), expected_noisy_or)

    # Exact Holm-Bonferroni check: p = [0.01, 0.04, 0.03, 0.005]
    # Sorted: 0.005 (*4=0.02), 0.01 (*3=0.03), 0.03 (*2=0.06), 0.04 (*1=0.04 -> cummax=0.06)
    adj = holm_bonferroni([0.01, 0.04, 0.03, 0.005])
    np.testing.assert_allclose(adj, [0.03, 0.06, 0.06, 0.02])

    # Binary metrics + thresholds
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    assert binary_auroc(y, p) == pytest.approx(1.0)
    assert binary_brier(y, p) < 0.1
    assert 0.0 <= binary_ece(y, p) <= 1.0
    assert fit_youden_threshold(p, y) == pytest.approx(0.5)
    assert fit_spec_threshold(p, y, target_spec=0.95) > 0.4

    # QWK perfect vs imperfect
    assert quadratic_weighted_kappa(np.array([0, 1, 2, 3]), np.array([0, 1, 2, 3])) == pytest.approx(1.0)
    assert quadratic_weighted_kappa(np.array([0, 1, 2, 3]), np.array([0, 1, 3, 2])) < 1.0

    # Hypergeometric miss probability exact formula
    assert hypergeometric_miss_probability(100, 10, 50) == pytest.approx(
        float(np.prod([(100 - 50 - i) / (100 - i) for i in range(10)]))
    )
    assert multidraw_miss_probability(100, 10, 50, 3) == pytest.approx(
        hypergeometric_miss_probability(100, 10, 50) ** 3
    )

    # Centered-null bootstrap contrast detects clear degradation
    degraded = np.array([0.45, 0.48, 0.52, 0.55, 0.42, 0.49, 0.51, 0.53])
    res = paired_bootstrap_contrast(y, degraded, p, binary_auroc, n_bootstrap=300, seed=7)
    assert res["delta"] < -0.2
    assert res["p_value"] < 0.05


def test_env_expansion_config(monkeypatch):
    monkeypatch.delenv("BAGSHIFT_DATA_ROOT", raising=False)
    assert expand_env_vars("${BAGSHIFT_DATA_ROOT:-data}/x") == "data/x"
    monkeypatch.setenv("BAGSHIFT_DATA_ROOT", "/tmp/custom_bagshift_data")
    assert expand_env_vars("${BAGSHIFT_DATA_ROOT:-data}/x") == "/tmp/custom_bagshift_data/x"
    assert resolve_path("${BAGSHIFT_DATA_ROOT:-data}/x") == Path("/tmp/custom_bagshift_data/x")


def test_cli_run_end_to_end_h5_and_erand(tmp_path: Path):
    feat_dir, meta_path, ckpt_path = _make_synthetic_audit_fixture(tmp_path, use_pt=False)
    out_dir = tmp_path / "audit_out"

    rc = audit_cli_main([
        "run",
        "--features-dir", str(feat_dir),
        "--metadata", str(meta_path),
        "--checkpoint", str(ckpt_path),
        "--policies", "full", "clam100", "s8", "k1", "k2", "t90", "cap_16", "localized_16", "stratified_16", "kcenter_16",
        "--draws", "4",
        "--bootstrap", "200",
        "--seed", "3407",
        "--out", str(out_dir),
    ])
    assert rc == 0

    report_json = out_dir / "audit_report.json"
    report_md = out_dir / "audit_report.md"
    preds_csv = out_dir / "predictions.csv"
    assert report_json.exists()
    assert report_md.exists()
    assert preds_csv.exists()

    report = json.loads(report_json.read_text(encoding="utf-8"))
    assert report["metadata"]["task"] == "binary"
    assert report["metadata"]["n_test_slides"] == 20
    assert report["metadata"]["n_val_slides"] == 8
    assert report["metadata"]["n_groups"] == 10  # cluster bootstrap detected from group_id

    # Verify exact-cardinality matching in predictions.csv for every cleanup rule
    preds = pd.read_csv(preds_csv)
    for rule in ("clam100", "s8", "k1", "k2", "t90"):
        rule_counts = preds[(preds["policy"] == rule) & (~preds["control"])].set_index("slide_id")["selected_count"]
        ctrl_df = preds[(preds["policy"] == rule) & (preds["control"])]
        assert not ctrl_df.empty
        for sid, grp in ctrl_df.groupby("slide_id"):
            assert (grp["selected_count"] == rule_counts.loc[sid]).all()

    # Verify k1 (drops the lesion component) has strongly negative E_rand
    erand_by_pol = {r["policy"]: r for r in report["erand_results"]}
    assert "k1" in erand_by_pol
    assert erand_by_pol["k1"]["erand"] < -0.2
    assert erand_by_pol["k1"]["p_holm"] is not None

    # The miss-risk formula covers uniform draws only: k1 and t90 delete every lesion patch here and must not read "low"
    risk = {}
    for r in report["hypergeometric_risk"]:
        risk.setdefault(r["policy"], set()).add(r["risk_level"])
    for rule in ("clam100", "s8", "k1", "k2", "t90", "localized_16", "stratified_16", "kcenter_16"):
        assert risk[rule] == {"n/a (not a uniform draw)"}
    assert risk["cap_16"] <= {"low", "moderate", "high"}
    assert re.search(r"\| `k1` \| 36 \| — \| N/A \| N/A \| `n/a \(not a uniform draw\)` \|", report_md.read_text(encoding="utf-8"))

    # Verify multi-draw aggregations present for cap_16
    cap_modes = {r["mode"] for r in report["multidraw_results"] if r["policy"] == "cap_16"}
    assert {"single_draw", "mean", "max", "noisy_or"}.issubset(cap_modes)

    # Verify threshold transfer (fixed_05 + Youden + Spec>=95%) present
    regimes = {r["regime"] for r in report["threshold_transfer"]}
    assert {"fixed_05", "youden_ref_transfer", "spec95_ref_transfer", "youden_recalibrated", "spec95_recalibrated"}.issubset(regimes)

    # Verify Markdown report has all major sections
    md_text = report_md.read_text(encoding="utf-8")
    assert "Paired Policy Audit" in md_text
    assert "Exact-Cardinality Random Controls" in md_text
    assert "Multi-Draw Aggregation" in md_text
    assert "Validation Threshold Transfer" in md_text
    assert "Deployment Audit Checklist" in md_text


def test_cli_run_from_config_and_pt_features(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    feat_dir, meta_path, ckpt_path = _make_synthetic_audit_fixture(tmp_path, use_pt=True)
    out_dir = tmp_path / "cfg_out"
    cfg_path = tmp_path / "audit.yaml"
    cfg_path.write_text(
        yaml.safe_dump({
            "features_dir": str(feat_dir),
            "metadata": str(meta_path),
            "checkpoint": str(ckpt_path),
            "out": str(out_dir),
            "policies": ["full", "k1", "cap_20"],
            "draws": 3,
            "bootstrap": 100,
        }),
        encoding="utf-8",
    )
    assert audit_cli_main(["run", "--config", str(cfg_path)]) == 0
    assert (out_dir / "audit_report.json").exists()

    # A relative config path resolves against the current directory, not only the repository root
    monkeypatch.chdir(tmp_path)
    assert audit_cli_main(["run", "--config", "audit.yaml", "--out", "rel_out"]) == 0
    assert (tmp_path / "rel_out" / "audit_report.json").exists()


def test_cli_summarize_binary_and_grading(tmp_path: Path):
    # 1. Binary CSV summarize (model-agnostic workflow)
    rows = []
    rng = np.random.default_rng(9)
    for i in range(30):
        y = i % 2
        split = "val" if i < 10 else "test"
        p_full = float(np.clip(0.85 if y == 1 else 0.15, 0, 1) + rng.normal(0, 0.05))
        p_full = float(np.clip(p_full, 0.01, 0.99))
        rows.append({
            "slide_id": f"s{i}", "label": y, "split": split, "policy": "full",
            "draw": 0, "control": False, "probability": p_full,
            "selected_count": 500, "reference_count": 500,
        })
        for d in range(3):
            p_cap = float(np.clip((0.55 if y == 1 else 0.20) + rng.normal(0, 0.12), 0.01, 0.99))
            rows.append({
                "slide_id": f"s{i}", "label": y, "split": split, "policy": "cap_64",
                "draw": d, "control": False, "probability": p_cap,
                "selected_count": 64, "reference_count": 500,
            })
    bin_csv = tmp_path / "binary_preds.csv"
    pd.DataFrame(rows).to_csv(bin_csv, index=False)
    bin_out = tmp_path / "bin_summary"
    assert audit_cli_main([
        "summarize", "--predictions", str(bin_csv), "--out", str(bin_out), "--bootstrap", "150"
    ]) == 0
    bin_report = json.loads((bin_out / "audit_report.json").read_text(encoding="utf-8"))
    assert bin_report["metadata"]["task"] == "binary"
    assert len(bin_report["hypergeometric_risk"]) > 0
    checks = {item["check"]: item["detail"] for item in bin_report["deployment_checklist"]}
    assert "multi-draw averaging restores ranking but not small-lesion recall" in checks["Small-lesion hypergeometric miss risk"]

    # 2. Grading JSON summarize (ISUP 0..5 QWK + BAcc)
    grade_rows = []
    for i in range(30):
        y = i % 6
        grade_rows.append({"slide_id": f"g{i}", "label": y, "policy": "full", "prediction": y})
        grade_rows.append({
            "slide_id": f"g{i}", "label": y, "policy": "localized_128",
            "prediction": max(0, y - 2) if y >= 2 else y,
        })
    grade_json = tmp_path / "grading_preds.json"
    grade_json.write_text(json.dumps({"records": grade_rows}), encoding="utf-8")
    grade_out = tmp_path / "grade_summary"
    assert audit_cli_main([
        "summarize", "--predictions", str(grade_json), "--out", str(grade_out), "--bootstrap", "150"
    ]) == 0
    grade_report = json.loads((grade_out / "audit_report.json").read_text(encoding="utf-8"))
    assert grade_report["metadata"]["task"] == "grading"
    assert grade_report["metadata"]["primary_metric"] == "qwk"
    loc_row = next(r for r in grade_report["policy_results"] if r["policy"] == "localized_128")
    assert loc_row["delta_primary"] < -0.1
    assert loc_row["significant_holm_0_05"] is True


def _toy_cohort(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, predictor: str) -> list[str]:
    """Ten 100-patch slides plus ``my_model.py`` in the current directory; returns the shared ``run`` arguments."""
    (tmp_path / "features").mkdir()
    for i in range(10):
        with h5py.File(tmp_path / "features" / f"s{i}.h5", "w") as h5:
            h5["features"] = np.full((100, 8), 0.9 if i % 2 else -0.1, dtype=np.float32)
            h5["coords"] = _grid(10, 10)
            h5.attrs["level0_span"] = 256
    (tmp_path / "my_model.py").write_text(f"def predict_slide(features):\n    return {predictor}\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p not in ("", str(tmp_path))])
    monkeypatch.delitem(sys.modules, "my_model", raising=False)
    return [
        "run", "--features-dir", "features", "--metadata", "meta.csv", "--predictor", "my_model:predict_slide",
        "--policies", "k1", "--draws", "1", "--bootstrap", "20", "--out", "out",
    ]


def _toy_metadata(**columns) -> pd.DataFrame:
    return pd.DataFrame({"slide_id": [f"s{i}" for i in range(10)], "label": [i % 2 for i in range(10)], **columns})


def test_slides_empty_before_the_audit_are_counted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    command = _toy_cohort(tmp_path, monkeypatch, "{'logits': features[:, 0].mean()}")
    with h5py.File("features/no_patches.h5", "w") as h5:
        h5["features"] = np.empty((0, 8), dtype=np.float32)
        h5["coords"] = np.empty((0, 2), dtype=np.int64)
    extra = pd.DataFrame({"slide_id": ["no_patches", "no_file"], "label": [1, 0]})
    pd.concat([_toy_metadata(), extra]).to_csv("meta.csv", index=False)

    assert audit_cli_main(command) == 0
    summarize = ["summarize", "--predictions", "out/predictions.csv", "--out", "again", "--bootstrap", "20"]
    outputs = [capsys.readouterr().out]
    assert "1 slides have no feature file" in outputs[0] and "1 slides have zero patches" in outputs[0]
    assert audit_cli_main(summarize) == 0  # the saved predictions keep the count
    outputs += [capsys.readouterr().out, Path("out/audit_report.md").read_text(encoding="utf-8")]
    for text in outputs:
        assert "[WARN]" in text and "2 slides were empty before the audit" in text
        assert "[PASS]" not in text
    assert "lower bound on the raw-slide rate" in outputs[-1]
    meta = json.loads(Path("again/audit_report.json").read_text(encoding="utf-8"))["metadata"]
    assert (meta["n_test_slides"], meta["empty_before_audit"]) == (10, ["no_file", "no_patches"])

    # A rule without a row for the slides it emptied stops with instructions instead of a bare "missing slides"
    preds = pd.read_csv("out/predictions.csv")
    preds[~((preds["policy"] == "k1") & (preds["slide_id"] == "s3"))].to_csv("out/predictions.csv", index=False)
    with pytest.raises(ValueError, match=r"'k1' has no score for 1 of 10 slides .*first: 's3'.*strict_empty=True"):
        audit_cli_main(summarize)


def test_checklist_warns_when_recall_collapses_at_perfect_auroc(tmp_path: Path):
    def checklist(n_val_negatives: int) -> dict[str, dict]:
        rows = []
        for i in range(60 + n_val_negatives):
            split, label = ("test", i % 2) if i < 40 else ("val", int(i < 60))
            base = {"slide_id": f"s{i}", "label": label, "split": split, "strict_empty": False}
            rows.append({**base, "policy": "full", "draw": 0, "probability": 0.55 if label else 0.45})
            rows.append({**base, "policy": "squeezed", "draw": 0, "probability": 0.49 if label else 0.05})
            for d in range(3):  # each draw hits the lesion of a third of the positives
                hit = label and i // 2 % 3 == d
                rows.append({**base, "policy": "cap_64", "draw": d, "probability": 0.95 if hit else 0.2 if label else 0.1})
        pd.DataFrame(rows).to_csv(tmp_path / "preds.csv", index=False)
        assert audit_cli_main([
            "summarize", "--predictions", str(tmp_path / "preds.csv"), "--out", str(tmp_path), "--bootstrap", "50",
        ]) == 0
        report = json.loads((tmp_path / "audit_report.json").read_text(encoding="utf-8"))
        squeezed = next(r for r in report["policy_results"] if r["policy"] == "squeezed")
        assert (squeezed["metrics"]["auroc"], squeezed["delta_sens"], squeezed["delta_sens_ci_95"]) == (1.0, -1.0, [-1.0, -1.0])
        return {item["check"]: item for item in report["deployment_checklist"]}

    items = checklist(n_val_negatives=20)
    assert items["Paired front-end degradation"]["detail"] == "No significant AUROC drop detected (does not establish equivalence)."
    assert [items[c]["status"] for c in ("Strict-empty bags", "Paired front-end degradation", "Validation threshold transfer")] == ["pass"] * 3
    operating = items["Operating point at tau=0.5"]
    assert operating["status"] == "warn"
    assert "squeezed (Sens -100.00 [-100.00, -100.00])" in operating["detail"]
    assert "cap_64 3-draw mean (Sens -100.00" in operating["detail"]
    assert "Realized test specificity of the Spec>=95% cut-offs: 100.00%" in items["Validation threshold transfer"]["detail"]

    for few in (19, 0):
        transfer = checklist(n_val_negatives=few)["Validation threshold transfer"]
        assert transfer["status"] == "warn" and f"({few} negative)" in transfer["detail"]


def test_single_number_models_need_an_output_type(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    command = _toy_cohort(tmp_path, monkeypatch, "float(features[:, 0].mean())")
    _toy_metadata().to_csv("meta.csv", index=False)
    with pytest.raises(ValueError, match="Pass --output-type prob or --output-type logit"):
        audit_cli_main(command)
    with pytest.raises(ValueError, match=r"--output-type prob, but the model returned -0.1"):
        audit_cli_main([*command, "--output-type", "prob"])
    assert audit_cli_main([*command, "--output-type", "logit"]) == 0
    preds = pd.read_csv("out/predictions.csv")
    expected = {0: 1 / (1 + np.exp(0.1)), 1: 1 / (1 + np.exp(-0.9))}  # 0.9 is a logit, not a probability
    np.testing.assert_allclose(preds["probability"], preds["label"].map(expected), atol=1e-6)

    bag = torch.zeros(3, 8)
    assert load_predictor(predictor_spec=lambda _: {"logits": 0.9}, output_type="prob")(bag)[1] == pytest.approx(expected[1])
    np.testing.assert_allclose(load_predictor(predictor_spec=lambda _: [0.3, 0.7])(bag), [0.3, 0.7], atol=1e-6)
    np.testing.assert_allclose(
        load_predictor(predictor_spec=lambda _: [0.3, 0.7], output_type="logit")(bag)[1], 1 / (1 + np.exp(-0.4)), atol=1e-6
    )

    class FeaturesOnly(torch.nn.Module):
        def forward(self, bag: torch.Tensor) -> torch.Tensor:
            return bag.mean(dim=1)[:, :2]

    torch.jit.script(FeaturesOnly()).save("features_only.pt")
    np.testing.assert_allclose(load_predictor(checkpoint="features_only.pt")(bag), [0.5, 0.5])


def test_wrong_cohorts_and_repeated_rows_are_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    command = _toy_cohort(tmp_path, monkeypatch, "{'logits': features[:, 0].mean()}")
    _toy_metadata(split=["val"] * 4 + ["external"] * 6).to_csv("meta.csv", index=False)
    with pytest.raises(ValueError, match=r"no split='test' rows \(found: external, val\)"):
        audit_cli_main(command)

    patients = ["a", "a", "b", "b", "c", "c", "d", "d", None, "e"]
    _toy_metadata(split=["test"] * 8 + ["test", "train"], patient_id=patients).to_csv("meta.csv", index=False)
    assert audit_cli_main(command) == 0
    out = capsys.readouterr().out
    assert "[WARN] Dropped 1 rows whose split is neither 'val' nor 'test': train (1)." in out
    assert "[WARN] 1 of 9 test slides have no group_id (first: s8)" in out
    assert json.loads(Path("out/audit_report.json").read_text(encoding="utf-8"))["metadata"]["n_groups"] == 5

    preds = pd.read_csv("out/predictions.csv")
    summarize = ["summarize", "--predictions", "preds.csv", "--out", "out", "--bootstrap", "20"]
    pd.concat([preds, preds.assign(draw=1)]).drop(columns="draw").to_csv("preds.csv", index=False)
    with pytest.raises(ValueError, match=r"repeat the same \(policy, control, seed, draw, slide_id\)"):
        audit_cli_main(summarize)
    preds.assign(split="val").to_csv("preds.csv", index=False)
    with pytest.raises(ValueError, match=r"no split='test' rows \(found: val\)"):
        audit_cli_main(summarize)


def test_versions_agree():
    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'^version = "(.+)"$', pyproject, re.MULTILINE).group(1) == bagshift.__version__


def test_cli_check_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    feat_dir, meta_path, _ = _make_synthetic_audit_fixture(tmp_path, use_pt=False)
    rc = audit_cli_main([
        "check-env", "--features-dir", str(feat_dir), "--metadata", str(meta_path), "--json"
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["paths"]["features_dir"]["h5_files"] == 28
    assert payload["paths"]["metadata_csv"]["missing_feature_files"] == 0

    monkeypatch.setenv("BAGSHIFT_DATA_ROOT", str(tmp_path / "missing"))
    assert audit_cli_main(["check-env"]) == 1
    assert "ISSUES DETECTED" in capsys.readouterr().out
