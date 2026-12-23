"""End-to-end tests for bagshift.audit policies, metrics, runner, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
import yaml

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
    select_policy_indices,
)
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


def test_cli_check_env(tmp_path: Path, capsys):
    feat_dir, meta_path, _ = _make_synthetic_audit_fixture(tmp_path, use_pt=False)
    rc = audit_cli_main([
        "check-env", "--features-dir", str(feat_dir), "--metadata", str(meta_path), "--json"
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["paths"]["features_dir"]["h5_files"] == 28
    assert payload["paths"]["metadata_csv"]["missing_feature_files"] == 0
