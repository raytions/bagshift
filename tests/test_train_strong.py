from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from bagshift.train_strong import combine_policy_losses
from bagshift.strong_mil import StrongMILLoss


def test_combine_policy_losses_matches_bagshift_view_weighting():
    losses = {
        "full": {"total": torch.tensor(2.0), "per_sample_total": torch.tensor([1.0, 3.0])},
        "random": {"total": torch.tensor(4.0), "per_sample_total": torch.tensor([3.0, 5.0])},
        "budget": {"total": torch.tensor(6.0), "per_sample_total": torch.tensor([8.0, 4.0])},
        "spatial": {"total": torch.tensor(8.0), "per_sample_total": torch.tensor([7.0, 9.0])},
    }
    combined = combine_policy_losses(losses, clean_weight=1.0, mean_policy_weight=0.5)
    assert combined["clean"].item() == pytest.approx(2.0)
    assert combined["mean_policy"].item() == pytest.approx(6.0)
    assert combined["worst_policy"].item() == pytest.approx(8.5)
    assert combined["total"].item() == pytest.approx(5.0)


def test_combine_policy_losses_adds_per_case_worst_policy_weight():
    losses = {
        "full": {"total": torch.tensor(2.0), "per_sample_total": torch.tensor([1.0, 3.0])},
        "budget": {"total": torch.tensor(6.0), "per_sample_total": torch.tensor([8.0, 4.0])},
        "spatial": {"total": torch.tensor(8.0), "per_sample_total": torch.tensor([7.0, 9.0])},
    }
    combined = combine_policy_losses(
        losses, clean_weight=1.0, mean_policy_weight=0.0, worst_policy_weight=0.5
    )
    assert combined["worst_policy"].item() == pytest.approx(8.5)
    assert combined["total"].item() == pytest.approx(6.25)


def test_combine_policy_losses_requires_restricted_view():
    with pytest.raises(ValueError, match="at least one restricted"):
        combine_policy_losses(
            {"full": {"total": torch.tensor(1.0), "per_sample_total": torch.tensor([1.0])}},
            1.0, 0.5,
        )


def test_strong_loss_retains_weighted_mean_while_exposing_per_sample_values():
    weights = torch.tensor([1.0, 3.0])
    labels = torch.tensor([0, 1, 1])
    output = {
        "logits": torch.tensor([[2.0, 0.0], [0.5, 1.5], [1.0, 0.0]]),
        "max_instance_logits": torch.tensor([[1.0, 0.0], [0.0, 2.0], [0.5, 0.0]]),
    }
    criterion = StrongMILLoss("dsmil", {"bag_weight": 0.5}, weights)
    result = criterion(output, labels)
    expected = 0.5 * F.cross_entropy(output["logits"], labels, weights)
    expected += 0.5 * F.cross_entropy(output["max_instance_logits"], labels, weights)
    assert result["total"].item() == pytest.approx(expected.item())
    assert result["per_sample_total"].shape == labels.shape
    assert result["per_sample_total"].mean().item() == pytest.approx(expected.item())
