import torch

from bagshift.panda.data import PandaDataset, select_instances
from bagshift.panda.model import PandaLoss, PandaMIL


def test_panda_policies_are_nonempty_and_reproducible():
    features = torch.randn(20, 8)
    coords = torch.stack([torch.arange(20), torch.arange(20)], dim=1)
    for spec in [
        {"name": "full"},
        {"name": "random_keep", "keep_fraction": 0.25},
        {"name": "random_budget", "budget": 4},
        {"name": "spatial_window", "budget": 5},
        {"name": "stripe_window", "budget": 5},
        {"name": "random_budget_union", "budget": 4, "draws": 3},
        {"name": "spatial_window_union", "budget": 5, "draws": 3},
    ]:
        left = select_instances(features, coords, spec, 7)
        right = select_instances(features, coords, spec, 7)
        assert len(left[0]) > 0
        assert torch.equal(left[0], right[0])


def test_stripe_window_spans_the_orthogonal_axis():
    grid = torch.cartesian_prod(torch.arange(6), torch.arange(6))
    features = torch.arange(len(grid)).float().unsqueeze(1)
    _, selected_coords = select_instances(
        features, grid, {"name": "stripe_window", "budget": 12, "axis": 0}, 11
    )
    assert selected_coords[:, 0].unique().numel() <= 2
    assert selected_coords[:, 1].unique().numel() == 6


def test_panda_model_loss_backward():
    model = PandaMIL(visual_dim=8, hidden_dim=12, embedding_dim=6, attention_dim=4)
    batch = {
        "view_a": torch.randn(4, 5, 8),
        "mask_a": torch.ones(4, 5, dtype=torch.bool),
        "view_b": torch.randn(4, 3, 8),
        "mask_b": torch.ones(4, 3, dtype=torch.bool),
        "label": torch.tensor([0, 1, 2, 3]),
        "provider": torch.tensor([0, 1, 0, 1]),
        "count_bucket": torch.tensor([0, 1, 2, 3]),
    }
    output = model(batch)
    criterion = PandaLoss(
        {"consistency_weight": 0.2, "worst_policy_weight": 0.5,
         "provider_adversary_weight": 0.0, "count_adversary_weight": 0.02},
        torch.ones(6),
    )
    losses = criterion(output, batch)
    assert all(torch.isfinite(value) for value in losses.values())
    losses["total"].backward()


def test_matched_union_reuses_exact_selector_draws():
    features = torch.randn(40, 8)
    coords = torch.stack([torch.arange(40), torch.arange(40) * 2], dim=1)
    dataset = object.__new__(PandaDataset)
    dataset.seed = 17
    dataset.epoch = 0
    selected = set()
    for draw in range(3):
        dataset.policy_draw = draw
        _, draw_coords = dataset._select_view(
            features, coords, {"name": "spatial_window", "budget": 8}, "slide", "b"
        )
        selected.update(map(tuple, draw_coords.tolist()))
    dataset.policy_draw = 0
    _, union_coords = dataset._select_view(
        features, coords,
        {"name": "matched_spatial_union", "budget": 8, "draws": 3},
        "slide", "b",
    )
    random_features, _ = dataset._select_view(
        features, coords,
        {"name": "cardinality_matched_random", "budget": 8, "draws": 3, "matched_view": "b"},
        "slide", "a",
    )
    assert set(map(tuple, union_coords.tolist())) == selected
    assert len(random_features) == len(union_coords)


def test_coverage_selectors_return_exact_unique_budget():
    grid = torch.cartesian_prod(torch.arange(30), torch.arange(10))
    features = torch.randn(len(grid), 8)
    for name in ("spatial_stratified", "feature_kcenter"):
        for budget in (1, 7, 128, 300, 999):
            _, _, index = select_instances(
                features, grid, {"name": name, "budget": budget}, 5, return_indices=True
            )
            assert len(index) == min(budget, len(grid))
            assert index.unique().numel() == len(index)
        left = select_instances(features, grid, {"name": name, "budget": 16}, 3)[0]
        assert torch.equal(left, select_instances(features, grid, {"name": name, "budget": 16}, 3)[0])


def test_spatial_stratified_covers_tissue_unlike_window():
    # Two separated tissue pieces: a 64-patch window stays in one, stratified spans both.
    grid = torch.cartesian_prod(torch.arange(16), torch.arange(16))
    coords = torch.cat([grid, grid + torch.tensor([100, 0])])
    features = torch.randn(len(coords), 4)
    for seed in range(5):
        _, picked = select_instances(features, coords, {"name": "spatial_stratified", "budget": 64}, seed)
        left = int((picked[:, 0] < 50).sum())
        assert 24 <= left <= 40
        _, window = select_instances(features, coords, {"name": "spatial_window", "budget": 64}, seed)
        assert (window[:, 0] < 50).all() or (window[:, 0] >= 50).all()


def test_feature_kcenter_hits_every_feature_cluster():
    centers = torch.eye(6) * 10
    features = torch.cat([centers[i] + 0.01 * torch.randn(50, 6) for i in range(6)])
    coords = torch.zeros(len(features), 2)
    _, _, index = select_instances(
        features, coords, {"name": "feature_kcenter", "budget": 6}, 1, return_indices=True
    )
    assert sorted((index // 50).tolist()) == list(range(6))


def test_vectorized_spatial_stratified_matches_reference_python():
    import math
    import random

    coords = torch.randint(0, 50000, (1000, 2))
    features = torch.zeros((1000, 2))
    for seed in (1, 42, 3407):
        for budget in (16, 128, 512):
            rng = random.Random(seed)
            count = len(coords)
            keep = min(count, budget)
            xy = coords.float()
            low = xy.min(dim=0).values
            span = float((xy.max(dim=0).values - low).max())
            side = span / math.ceil(math.sqrt(keep)) if span > 0 else 1.0
            offset = torch.tensor([rng.random(), rng.random()]) * side
            cell = torch.floor((xy - low + offset) / side).long()
            jitter = [rng.random() for _ in range(count)]
            order = sorted(range(count), key=lambda i: (int(cell[i, 0]), int(cell[i, 1]), jitter[i]))
            start = rng.random()
            ref = sorted(order[int((start + step) * count / keep)] for step in range(keep))

            _, _, got = select_instances(
                features, coords, {"name": "spatial_stratified", "budget": budget}, seed, return_indices=True
            )
            assert got.tolist() == ref

