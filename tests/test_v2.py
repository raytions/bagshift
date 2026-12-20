from __future__ import annotations

import torch

from bagshift.nsclc.data import build_tss_environment_map, collate_nsclc
from bagshift.panda.model import PandaMIL
from bagshift.v2 import BagShiftV2Loss, ModelEMA, encode_policy_views


def test_v2_loss_backward_and_cvar_groups():
    model = PandaMIL(visual_dim=8, hidden_dim=12, embedding_dim=6, attention_dim=4, num_classes=2)
    batch = {
        "view_full": torch.randn(6, 8, 8),
        "mask_full": torch.ones(6, 8, dtype=torch.bool),
        "view_random": torch.randn(6, 5, 8),
        "mask_random": torch.ones(6, 5, dtype=torch.bool),
        "view_spatial": torch.randn(6, 4, 8),
        "mask_spatial": torch.ones(6, 4, dtype=torch.bool),
        "label": torch.tensor([0, 1, 0, 1, 0, 1]),
        "environment": torch.tensor([0, 0, 1, 1, 2, 2]),
    }
    output = encode_policy_views(model, batch, ["full", "random", "spatial"])
    criterion = BagShiftV2Loss(
        {"clean_weight": 1.0, "mean_policy_weight": 0.5, "cvar_weight": 0.5,
         "cvar_tail_fraction": 0.25, "ema_consistency_weight": 0.2,
         "ema_temperature": 1.0},
        torch.ones(2),
    )
    losses = criterion(output, output["full"]["logits"].detach(), batch, ["random", "spatial"])
    assert set(losses) == {
        "total", "clean", "mean_policy", "worst_policy", "student_consistency",
        "cvar", "ema_consistency", "mean_regret"
    }
    assert all(torch.isfinite(value) for value in losses.values())
    losses["total"].backward()
    assert model.classifier.weight.grad is not None


def test_v2_loss_supports_reference_only_control():
    model = PandaMIL(visual_dim=8, hidden_dim=12, embedding_dim=6, attention_dim=4, num_classes=2)
    batch = {
        "view_full": torch.randn(4, 8, 8),
        "mask_full": torch.ones(4, 8, dtype=torch.bool),
        "label": torch.tensor([0, 1, 0, 1]),
        "environment": torch.tensor([0, 0, 1, 1]),
    }
    output = encode_policy_views(model, batch, ["full"])
    criterion = BagShiftV2Loss({"clean_weight": 1.0}, torch.ones(2))
    losses = criterion(output, output["full"]["logits"].detach(), batch, [])
    assert losses["total"].item() == losses["clean"].item()
    assert losses["mean_policy"].item() == 0.0
    losses["total"].backward()
    assert model.classifier.weight.grad is not None


def test_ema_teacher_moves_toward_student():
    student = torch.nn.Linear(3, 2, bias=False)
    teacher = ModelEMA(student, decay=0.5)
    before = teacher.model.weight.detach().clone()
    with torch.no_grad():
        student.weight.add_(2.0)
    teacher.update(student)
    assert torch.allclose(teacher.model.weight, before + 1.0)
    assert not any(parameter.requires_grad for parameter in teacher.model.parameters())


def test_nsclc_policy_collate_and_tss_environments(tmp_path):
    csv_path = tmp_path / "train.csv"
    rows = ["slide_id,patient_id,label"]
    for tss_index, tss in enumerate(("05", "18", "22", "44", "50", "73")):
        for label in (0, 1):
            rows.append(f"TCGA-{tss}-{label}{tss_index:03d}-01Z,p{tss}_{label},{label}")
    csv_path.write_text("\n".join(rows), encoding="utf-8")
    first = build_tss_environment_map(csv_path, 3)
    second = build_tss_environment_map(csv_path, 3)
    assert first == second
    assert set(first) == {"05", "18", "22", "44", "50", "73"}
    assert set(first.values()) == {0, 1, 2}

    samples = []
    for index in range(2):
        samples.append({
            "view_a": torch.randn(3 + index, 8), "view_b": torch.randn(2, 8),
            "policy_views": {"full": torch.randn(4 + index, 8), "spatial": torch.randn(2, 8)},
            "label": index, "provider": 0, "count_bucket": 1,
            "slide_id": f"s{index}", "patient_id": f"p{index}", "environment": index,
        })
    batch = collate_nsclc(samples)
    assert batch["view_full"].shape == (2, 5, 8)
    assert batch["mask_spatial"].shape == (2, 2)
    assert batch["environment"].tolist() == [0, 1]
