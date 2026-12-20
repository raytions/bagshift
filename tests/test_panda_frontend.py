from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, roc_auc_score

from bagshift.panda.data import (
    filter_components_by_size,
    patch_box_components,
    select_instances,
    select_largest_components,
)


def _load_audit_module():
    script = Path(__file__).resolve().parents[1] / "scripts/plan_a/panda_frontend_audit.py"
    spec = importlib.util.spec_from_file_location("panda_frontend_audit", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_patch_box_components_handles_multiphase_contours_and_diagonal_touch():
    # Contour A: 4 patches on phase (0, 0) forming a 2x2 block
    comp_a = torch.tensor([[0, 0], [256, 0], [0, 256], [256, 256]], dtype=torch.long)
    # Contour B: 2 patches far away on a different mod-256 phase (112, 64), diagonally adjacent
    comp_b = torch.tensor([[2112, 2064], [2368, 2320]], dtype=torch.long)
    # Contour C: 1 isolated patch
    comp_c = torch.tensor([[5000, 5000]], dtype=torch.long)
    coords = torch.cat([comp_c, comp_b, comp_a], dim=0)

    groups = patch_box_components(coords, patch_size=256, same_phase=False)
    assert [len(g) for g in groups] == [4, 2, 1]
    assert groups[0] == [3, 4, 5, 6]
    assert groups[1] == [1, 2]
    assert groups[2] == [0]

    # Touching contours with distinct phases merge under same_phase=False, stay separate under same_phase=True
    touching = torch.tensor([[0, 0], [256, 0], [512, 100]], dtype=torch.long)
    assert [len(g) for g in patch_box_components(touching, patch_size=256, same_phase=False)] == [3]
    assert [len(g) for g in patch_box_components(touching, patch_size=256, same_phase=True)] == [2, 1]


def test_filter_components_and_largest_k_empty_flag_and_fallback():
    comp_a = torch.tensor([[i * 256, 0] for i in range(10)], dtype=torch.long)
    comp_b = torch.tensor([[i * 256, 2000] for i in range(4)], dtype=torch.long)
    comp_c = torch.tensor([[i * 256, 4000] for i in range(2)], dtype=torch.long)
    coords = torch.cat([comp_a, comp_b, comp_c], dim=0)

    kept, empty = filter_components_by_size(coords, min_size=5, patch_size=256)
    assert not empty
    assert len(kept) == 10

    kept_fb, empty_fb = filter_components_by_size(coords, min_size=20, patch_size=256, keep_largest_if_empty=True)
    assert empty_fb
    assert len(kept_fb) == 10  # fallback retains largest component

    kept_strict, empty_strict = filter_components_by_size(
        coords, min_size=20, patch_size=256, keep_largest_if_empty=False
    )
    assert empty_strict
    assert len(kept_strict) == 0

    assert len(select_largest_components(coords, max_components=1, patch_size=256)) == 10
    assert len(select_largest_components(coords, max_components=2, patch_size=256)) == 14
    assert len(select_largest_components(coords, max_components=3, patch_size=256)) == 16


def test_equal_allocation_selectors_upweight_small_fragments_vs_proportional():
    # Large core: 20x20 = 400 patches; small core far away: 10 patches
    gx, gy = torch.meshgrid(torch.arange(20) * 256, torch.arange(20) * 256, indexing="ij")
    large = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)
    small = torch.tensor([[20_000 + i * 256, 20_000] for i in range(10)], dtype=torch.long)
    coords = torch.cat([large, small], dim=0)
    features = torch.randn(len(coords), 16)
    budget = 40

    # Component equal allocation must retain 100% (all 10) of the small core
    _, _, idx_comp = select_instances(
        features, coords, {"name": "component_equal_stratified", "budget": budget, "patch_size": 256},
        seed=42, return_indices=True,
    )
    assert len(idx_comp) == budget and idx_comp.unique().numel() == budget
    assert int((idx_comp >= 400).sum()) == 10

    # Spatial equal grid must retain strictly more small-core patches on average than proportional spatial_stratified
    eq_hits, prop_hits = [], []
    for s in range(30):
        _, _, i_eq = select_instances(
            features, coords, {"name": "spatial_equal_grid", "budget": budget}, seed=s, return_indices=True
        )
        _, _, i_pr = select_instances(
            features, coords, {"name": "spatial_stratified", "budget": budget}, seed=s, return_indices=True
        )
        assert len(i_eq) == budget and i_eq.unique().numel() == budget
        assert len(i_pr) == budget and i_pr.unique().numel() == budget
        eq_hits.append(int((i_eq >= 400).sum()))
        prop_hits.append(int((i_pr >= 400).sum()))
    assert np.mean(eq_hits) > np.mean(prop_hits) + 2.0


def test_audit_statistics_and_vectorised_metrics_match_sklearn():
    mod = _load_audit_module()
    # Holm-Bonferroni known step-down check
    adj = mod.holm_bonferroni([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02], atol=1e-12)

    # Centered null bootstrap p-value check
    rng = np.random.default_rng(7)
    null_boot = rng.normal(loc=0.0, scale=1.0, size=1000)
    assert mod.centered_bootstrap_p(null_boot, 0.0) == 1.0
    strong_boot = rng.normal(loc=10.0, scale=0.5, size=1000)
    assert mod.centered_bootstrap_p(strong_boot, 10.0) == 1.0 / 1001.0

    # Vectorised PANDA metrics vs sklearn + reference ECE loop
    n = 120
    labels = np.tile(np.arange(6), n // 6)
    logits = rng.normal(size=(3, n, 6))
    logits[:, np.arange(n), labels] += 1.2
    probs = np.exp(logits - logits.max(-1, keepdims=True))
    probs /= probs.sum(-1, keepdims=True)
    w = mod.make_stratified_weights(labels.tolist(), iterations=20, seed=123)
    res = mod.eval_panda_bootstrap(probs, labels, w, n_ece_bins=15, verify_sklearn=True)

    # Verify exact ECE against naive loop on observed row 0
    edges = np.linspace(0.0, 1.0, 16)
    ece_naive = []
    for k in range(3):
        conf = probs[k].max(-1)
        acc = (probs[k].argmax(-1) == labels).astype(float)
        b_idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, 14)
        total = 0.0
        for b in range(15):
            m = b_idx == b
            if m.any():
                total += m.mean() * abs(acc[m].mean() - conf[m].mean())
        ece_naive.append(100.0 * total)
    assert abs(res["ece"][0] - float(np.mean(ece_naive))) < 1e-10
    assert abs(res["qwk"][0] - 100.0 * np.mean([
        cohen_kappa_score(labels, probs[k].argmax(-1), weights="quadratic") for k in range(3)
    ])) < 1e-8
    assert abs(res["macro_auroc"][0] - 100.0 * np.mean([
        roc_auc_score(labels, probs[k], multi_class="ovr", average="macro") for k in range(3)
    ])) < 1e-8
    assert abs(res["bacc"][0] - 100.0 * np.mean([
        balanced_accuracy_score(labels, probs[k].argmax(-1)) for k in range(3)
    ])) < 1e-8
