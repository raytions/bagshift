import torch

from bagshift.camelyon.data import CamelyonDataset, tissue_component_indices


def test_tissue_components_use_eight_connectivity_and_rank_by_size():
    # Three grid components: a diagonal pair, a horizontal triple, and a singleton.
    coords = torch.tensor([
        [0, 0], [10, 10],
        [40, 0], [50, 0], [60, 0],
        [100, 100],
    ])
    assert tissue_component_indices(coords, 1).tolist() == [2, 3, 4]
    assert tissue_component_indices(coords, 2).tolist() == [0, 1, 2, 3, 4]
    assert tissue_component_indices(coords, 10).tolist() == list(range(6))


def test_tissue_components_min_size_drops_small_fragments_with_largest_fallback():
    coords = torch.tensor([[0, 0], [10, 10], [40, 0], [50, 0], [60, 0], [100, 100]])
    assert tissue_component_indices(coords, 10, min_size=2).tolist() == [0, 1, 2, 3, 4]
    assert tissue_component_indices(coords, 10, min_size=3).tolist() == [2, 3, 4]
    assert tissue_component_indices(coords, 10, min_size=99).tolist() == [2, 3, 4]


def test_tissue_component_ties_are_deterministic():
    coords = torch.tensor([[50, 0], [60, 0], [0, 0], [10, 0]])
    assert tissue_component_indices(coords, 1).tolist() == [0, 1]


def test_component_matched_random_has_exact_cardinality_and_varies_by_draw():
    dataset = object.__new__(CamelyonDataset)
    dataset.seed = 2718
    dataset.epoch = 0
    dataset.policy_draw = 0
    features = torch.arange(12, dtype=torch.float32).unsqueeze(1)
    coords = torch.tensor([
        [0, 0], [10, 0], [20, 0], [30, 0],
        [100, 0], [110, 0], [120, 0],
        [200, 0], [210, 0],
        [300, 0], [400, 0], [500, 0],
    ])
    component = dataset._select(
        features, coords, {"name": "tissue_components", "components": 2}, "slide", "a"
    )[2]
    random_zero = dataset._select(
        features, coords, {"name": "component_matched_random", "components": 2}, "slide", "a"
    )[2]
    dataset.policy_draw = 1
    random_one = dataset._select(
        features, coords, {"name": "component_matched_random", "components": 2}, "slide", "a"
    )[2]
    assert len(component) == len(random_zero) == len(random_one) == 7
    assert random_zero.tolist() != random_one.tolist()


def test_feature_mirror_used_only_when_size_matches(tmp_path):
    from bagshift.camelyon.data import _mirrored

    original, mirror = tmp_path / "nas", tmp_path / "shm"
    original.mkdir(), mirror.mkdir()
    (original / "a.h5").write_bytes(b"1234")
    (original / "b.h5").write_bytes(b"1234")
    (mirror / "a.h5").write_bytes(b"1234")
    (mirror / "b.h5").write_bytes(b"12")  # stale copy
    assert _mirrored(original / "a.h5", mirror) == mirror / "a.h5"
    assert _mirrored(original / "b.h5", mirror) == original / "b.h5"
    assert _mirrored(original / "c.h5", mirror) == original / "c.h5"
