"""Shared bag padding utilities for variable-length whole-slide MIL bags."""
from __future__ import annotations

import torch


def pad_bags(bags: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad a list of variable-length instance bags into a dense batch and boolean mask."""
    if len(bags) == 1:
        bag = bags[0]
        return bag.unsqueeze(0), torch.ones((1, len(bag)), dtype=torch.bool, device=bag.device)
    max_count = max(len(x) for x in bags)
    dim = bags[0].shape[-1]
    output = bags[0].new_zeros((len(bags), max_count, dim))
    mask = torch.zeros((len(bags), max_count), dtype=torch.bool)
    for i, bag in enumerate(bags):
        output[i, : len(bag)] = bag
        mask[i, : len(bag)] = True
    return output, mask


def pad_groups(groups: list[torch.Tensor], max_count: int) -> torch.Tensor:
    """Right-pad per-instance group index tensors with -1."""
    output = torch.full((len(groups), max_count), -1, dtype=torch.long)
    for i, values in enumerate(groups):
        output[i, : len(values)] = values
    return output
