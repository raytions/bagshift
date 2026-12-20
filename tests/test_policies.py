import random

import torch

from bagshift.policies import (
    apply_group_policy,
    drop_top_group_attention,
    select_indices,
    stable_seed,
)


def test_policies_never_return_empty_bag():
    for count in range(1, 10):
        for spec in [
            {"name": "full"},
            {"name": "random_single"},
            {"name": "random_keep", "keep_fraction": 0.01},
            {"name": "random_single_or_keep", "min_keep": 0.1, "max_keep": 0.5},
        ]:
            assert select_indices(count, spec, random.Random(1))


def test_group_policy_keeps_all_tiles_from_selected_roi():
    bag = torch.arange(12).view(6, 2)
    groups = torch.tensor([0, 0, 1, 1, 1, 2])
    selected, selected_groups = apply_group_policy(bag, groups, {"name": "random_single"}, 3)
    assert len(torch.unique(selected_groups)) == 1
    chosen = selected_groups[0]
    assert torch.equal(selected, bag[groups == chosen])


def test_group_policy_seed_is_reproducible():
    bag = torch.arange(12).view(6, 2)
    groups = torch.tensor([0, 0, 1, 1, 1, 2])
    seed = stable_seed(7, 2, "H1_case", "a")
    spec = {"name": "random_keep", "keep_fraction": 0.4}
    left = apply_group_policy(bag, groups, spec, seed)
    right = apply_group_policy(bag, groups, spec, seed)
    assert torch.equal(left[0], right[0])


def test_group_attention_drop_removes_complete_roi():
    bag = torch.arange(12).view(6, 2)
    groups = torch.tensor([0, 0, 1, 1, 1, 2])
    attention = torch.tensor([0.05, 0.05, 0.2, 0.2, 0.2, 0.3])
    _, kept_groups = drop_top_group_attention(bag, groups, attention, 1 / 3)
    assert 1 not in kept_groups.tolist()
