import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from bagshift.config import load_yaml
from bagshift.strong_mil import build_strong_mil

ROOT = Path(__file__).resolve().parents[1]


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EVAL = _module("run_coverage_selector_eval", "scripts/eval/run_coverage_selector_eval.py")
ARCH = _module("analyze_coverage_selectors_arch", "scripts/analysis/analyze_coverage_selectors_arch.py")


def test_attention_topk_picks_highest_with_stable_ties():
    attention = torch.tensor([[0.1, 0.4, 0.2, 0.4, 0.05]])
    assert EVAL.attention_topk(attention, 3).tolist() == [1, 3, 2]
    assert EVAL.attention_topk(attention[..., None], 2).tolist() == [1, 3]


@pytest.mark.parametrize("architecture", ["clam_sb", "dsmil"])
def test_load_model_restores_strong_checkpoint(tmp_path, architecture):
    cfg = load_yaml(f"configs/camelyon16/camelyon16_{'clam' if architecture == 'clam_sb' else 'dsmil'}.yaml")
    model = build_strong_mil(architecture, cfg["strong_model"]).eval()
    path = tmp_path / "best.pt"
    torch.save({"model": model.state_dict(), "config": {"seed": 17}, "architecture": architecture,
                "strong_model": cfg["strong_model"]}, path)
    loaded, name = EVAL.load_model(path, 17)
    bag = torch.randn(1, 50, 1536)
    assert name == architecture
    assert torch.allclose(EVAL.full_attention(loaded, bag[0], "cpu"), EVAL.full_attention(model, bag[0], "cpu"))
    with pytest.raises(RuntimeError):
        EVAL.load_model(path, 3407)


@pytest.mark.parametrize("arch,name", [("clam", "clam_sb"), ("dsmil", "dsmil"), ("transmil", "transmil")])
def test_camelyon_strong_configs_follow_reference_protocol(arch, name):
    base = load_yaml("configs/camelyon16/camelyon16_base.yaml")
    for c in range(5):
        cfg = load_yaml(f"configs/camelyon17/camelyon17_loco{c}_{arch}.yaml")
        reference = load_yaml(f"configs/camelyon17/camelyon17_loco{c}_reference.yaml")
        assert cfg["paths"] == reference["paths"]
        assert cfg["benchmark"] == "camelyon" and cfg["architecture"] == name
        assert cfg["train"] == base["train"] and cfg["data"] == base["data"]
    model = build_strong_mil(name, cfg["strong_model"]).eval()
    _, logits, _ = model.encode(torch.randn(2, 30, 1536), torch.ones(2, 30, dtype=torch.bool))
    assert logits.shape == (2, 2)


def _write_records(directory, dataset, tag, seed, slides, draws=2):
    records = []
    rng = np.random.default_rng(seed)
    for s in slides:
        for policy in ("dispersed", "localized", "stratified", "kcenter"):
            for d in range(draws):
                records.append({"slide_id": s["slide_id"], "policy": policy, "draw": d, "logits": rng.normal(size=2).tolist()})
        records.append({"slide_id": s["slide_id"], "policy": "topk", "draw": 0, "logits": [0.0, float(s["label"])]})
    slides = [{**s, "full_logits": rng.normal(size=2).tolist()} for s in slides]
    payload = {"config": {"draws": draws}, "cohorts": {"cptac_external": {"slides": slides, "records": records}}}
    (directory / f"{dataset}_{tag}_s{seed}_coverage_records.json").write_text(json.dumps(payload))


def test_load_tag_tiles_topk_and_aggregates_patients(tmp_path):
    slides = [{"slide_id": f"s{i}", "label": (i // 2) % 2, "patient_id": f"p{i // 2}"} for i in range(8)]
    for seed in (1, 2):
        _write_records(tmp_path, "nsclc", "clam", seed, slides)
    cells, labels, strata, ids = ARCH.load_tag(tmp_path, "nsclc", "cptac_external", "clam", (1, 2))
    assert cells["topk"].shape == (2, 2, 4) and labels.tolist() == [0, 1, 0, 1]
    assert np.allclose(cells["topk"][:, 0], cells["topk"][:, 1])
    expected = 1 / (1 + np.exp(-labels.astype(float)))  # P(class 1) of logits [0, label]
    assert np.allclose(cells["topk"][0, 0], expected)
    assert "topk_self" not in cells and labels.tolist() == strata
