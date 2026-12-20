from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from bagshift.data import pad_bags
from bagshift.policies import stable_seed


PROVIDER_TO_INDEX = {"karolinska": 0, "radboud": 1}


def patch_box_components(
    coords: torch.Tensor,
    patch_size: int = 256,
    same_phase: bool = False,
) -> list[list[int]]:
    """Return 8-connected components of square patches via Chebyshev box adjacency.

    Two patches are 8-adjacent when |x_i - x_j| <= patch_size and |y_i - y_j| <= patch_size.
    Using spatial hashing handles multi-contour CLAM exports where each contour has its own
    (x % patch_size, y % patch_size) grid phase. Components are sorted deterministically by
    (-size, min_index).
    """
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("coords must have shape [n, 2]")
    count = len(coords)
    if count < 1:
        raise ValueError("component extraction requires at least one patch")
    step = int(patch_size)
    if step < 1:
        raise ValueError("patch_size must be positive")

    xy = coords.detach().cpu().numpy().astype(np.int64, copy=False)
    buckets: dict[tuple[int, int], list[int]] = {}
    for idx, (x, y) in enumerate(xy.tolist()):
        buckets.setdefault((x // step, y // step), []).append(idx)

    parent = list(range(count))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i, (x, y) in enumerate(xy.tolist()):
        bx, by = x // step, y // step
        px, py = x % step, y % step
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in buckets.get((bx + dx, by + dy), ()):
                    if j <= i:
                        continue
                    xj, yj = int(xy[j, 0]), int(xy[j, 1])
                    if abs(x - xj) <= step and abs(y - yj) <= step:
                        if not same_phase or (xj % step == px and yj % step == py):
                            union(i, j)

    groups_map: dict[int, list[int]] = {}
    for idx in range(count):
        groups_map.setdefault(find(idx), []).append(idx)
    groups = [sorted(members) for members in groups_map.values()]
    groups.sort(key=lambda group: (-len(group), group[0]))
    return groups


def filter_components_by_size(
    coords: torch.Tensor,
    min_size: int,
    patch_size: int = 256,
    keep_largest_if_empty: bool = True,
    same_phase: bool = False,
) -> tuple[torch.Tensor, bool]:
    """Keep all 8-connected components with at least ``min_size`` patches.

    Returns ``(indices, was_empty)`` where ``was_empty`` is True iff no component satisfied
    ``len(group) >= min_size`` prior to fallback.
    """
    groups = patch_box_components(coords, patch_size=patch_size, same_phase=same_phase)
    kept = [group for group in groups if len(group) >= int(min_size)]
    was_empty = len(kept) == 0
    if was_empty:
        kept = groups[:1] if keep_largest_if_empty else []
    selected = sorted(idx for group in kept for idx in group)
    return torch.tensor(selected, dtype=torch.long), was_empty


def select_largest_components(
    coords: torch.Tensor,
    max_components: int,
    patch_size: int = 256,
    same_phase: bool = False,
) -> torch.Tensor:
    """Keep patches belonging to the ``max_components`` largest 8-connected components."""
    if max_components < 1:
        raise ValueError("max_components must be positive")
    groups = patch_box_components(coords, patch_size=patch_size, same_phase=same_phase)
    selected = sorted(idx for group in groups[: int(max_components)] for idx in group)
    return torch.tensor(selected, dtype=torch.long)


def _equal_allocation_waterfill(
    groups: list[list[int]],
    keep: int,
    rng: random.Random,
) -> list[int]:
    """Allocate ``keep`` samples equally across non-empty strata via water-filling."""
    total = sum(len(g) for g in groups)
    if keep >= total:
        return sorted(idx for g in groups for idx in g)
    quotas = [0] * len(groups)
    remaining = keep
    active = list(range(len(groups)))
    while remaining > 0 and active:
        share = remaining // len(active)
        if share == 0:
            chosen = rng.sample(active, remaining)
            for idx in chosen:
                quotas[idx] += 1
            remaining = 0
            break
        next_active = []
        for idx in active:
            cap = len(groups[idx]) - quotas[idx]
            add = min(share, cap)
            quotas[idx] += add
            remaining -= add
            if quotas[idx] < len(groups[idx]):
                next_active.append(idx)
        active = next_active
    selected: list[int] = []
    for group, q in zip(groups, quotas):
        if q > 0:
            selected.extend(rng.sample(group, q))
    return sorted(selected)


def select_instances(
    features: torch.Tensor,
    coords: torch.Tensor,
    spec: dict[str, Any],
    seed: int,
    return_indices: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    count = len(features)
    if count < 1:
        raise ValueError("PANDA slide has no patch features")
    rng = random.Random(seed)
    name = spec.get("name", "full")
    if name == "full":
        if return_indices:
            return features, coords, torch.arange(count, dtype=torch.long)
        return features, coords
    elif name == "random_keep":
        fraction = float(
            spec.get(
                "keep_fraction",
                rng.uniform(float(spec.get("min_keep", 0.25)), float(spec.get("max_keep", 1.0))),
            )
        )
        keep = max(1, min(count, math.ceil(count * fraction)))
        indices = sorted(rng.sample(range(count), keep))
    elif name == "random_budget":
        keep = max(1, min(count, int(spec["budget"])))
        indices = sorted(rng.sample(range(count), keep))
    elif name == "spatial_window":
        keep = max(1, min(count, int(spec["budget"])))
        center = coords[rng.randrange(count)].float()
        distance = ((coords.float() - center) ** 2).sum(dim=1)
        indices = torch.argsort(distance)[:keep].sort().values.tolist()
    elif name == "stripe_window":
        # A controlled proxy for strip-wise scan truncation.  Unlike a compact
        # 2-D neighbourhood, a stripe preserves coverage along one axis while
        # concentrating evidence along the other.
        keep = max(1, min(count, int(spec["budget"])))
        axis = int(spec.get("axis", rng.randrange(2)))
        if axis not in (0, 1):
            raise ValueError("stripe_window axis must be 0 or 1")
        center = coords[rng.randrange(count), axis].float()
        distance = (coords[:, axis].float() - center).abs()
        indices = torch.argsort(distance, stable=True)[:keep].sort().values.tolist()
    elif name == "spatial_stratified":
        # Coverage-aware, training-free: proportional allocation over a square
        # grid of ~budget cells laid on the tissue bounding box (random offset),
        # realised by systematic sampling over patches ordered by cell.
        keep = max(1, min(count, int(spec["budget"])))
        xy = coords.detach().cpu().numpy().astype(np.float64, copy=False)
        low = xy.min(axis=0)
        span = float((xy.max(axis=0) - low).max())
        side = span / math.ceil(math.sqrt(keep)) if span > 0.0 else 1.0
        offset = np.array([rng.random(), rng.random()], dtype=np.float64) * side
        cell = np.floor((xy - low + offset) / side).astype(np.int64)
        jitter = np.fromiter((rng.random() for _ in range(count)), dtype=np.float64, count=count)
        order = np.lexsort((jitter, cell[:, 1], cell[:, 0]))
        start = rng.random()
        pos = ((start + np.arange(keep, dtype=np.float64)) * (count / keep)).astype(np.int64)
        indices = np.sort(order[pos]).tolist()
    elif name == "spatial_equal_grid":
        # Equal-allocation spatial stratification: each non-empty grid cell receives
        # equal budget via water-filling, upweighting sparse/peripheral tissue regions.
        keep = max(1, min(count, int(spec["budget"])))
        xy = coords.detach().cpu().numpy().astype(np.float64, copy=False)
        low = xy.min(axis=0)
        span = float((xy.max(axis=0) - low).max())
        side = span / math.ceil(math.sqrt(keep)) if span > 0.0 else 1.0
        offset = np.array([rng.random(), rng.random()], dtype=np.float64) * side
        cell = np.floor((xy - low + offset) / side).astype(np.int64)
        cell_map: dict[tuple[int, int], list[int]] = {}
        for idx, (cx, cy) in enumerate(cell.tolist()):
            cell_map.setdefault((cx, cy), []).append(idx)
        groups = [cell_map[key] for key in sorted(cell_map)]
        indices = _equal_allocation_waterfill(groups, keep, rng)
    elif name == "component_equal_stratified":
        # Equal-allocation connected-component stratification: each 8-connected tissue
        # core/fragment receives equal quota via water-filling.
        keep = max(1, min(count, int(spec["budget"])))
        patch_size = int(spec.get("patch_size", 256))
        groups = patch_box_components(coords, patch_size=patch_size)
        indices = _equal_allocation_waterfill(groups, keep, rng)
    elif name == "feature_kcenter":
        # Coverage-aware, training-free: greedy k-center (farthest-point) in
        # cosine feature space from a random first patch.
        keep = max(1, min(count, int(spec["budget"])))
        unit = torch.nn.functional.normalize(features.float(), dim=1)
        chosen = [rng.randrange(count)]
        distance = 1.0 - unit @ unit[chosen[0]]
        distance[chosen[0]] = -1.0  # never re-pick, even with duplicate features
        for _ in range(keep - 1):
            chosen.append(int(torch.argmax(distance)))
            distance = torch.minimum(distance, 1.0 - unit @ unit[chosen[-1]])
            distance[chosen[-1]] = -1.0
        indices = sorted(chosen)
    elif name in {"random_budget_union", "spatial_window_union"}:
        keep = max(1, min(count, int(spec["budget"])))
        selected: set[int] = set()
        for _ in range(int(spec["draws"])):
            if name == "random_budget_union":
                selected.update(rng.sample(range(count), keep))
            else:
                center = coords[rng.randrange(count)].float()
                distance = ((coords.float() - center) ** 2).sum(dim=1)
                selected.update(torch.argsort(distance)[:keep].tolist())
        indices = sorted(selected)
    else:
        raise ValueError(f"Unknown PANDA policy: {name}")
    index = torch.as_tensor(indices, dtype=torch.long)
    selected = (features[index], coords[index])
    return (*selected, index) if return_indices else selected


class PandaDataset(Dataset):
    def __init__(
        self,
        csv_path: Path,
        feature_dir: Path,
        policy_a: dict[str, Any],
        policy_b: dict[str, Any] | None = None,
        max_instances: int = 512,
        seed: int = 3407,
        policy_views: dict[str, dict[str, Any]] | None = None,
        policy_draw: int | None = None,
    ):
        frame = pd.read_csv(csv_path, dtype={"slide_id": str})
        frame["feature_path"] = frame.slide_id.map(lambda value: feature_dir / f"{value}.h5")
        missing = ~frame.feature_path.map(Path.exists)
        if missing.any():
            raise FileNotFoundError(f"Missing {int(missing.sum())} PANDA feature files")
        self.frame = frame.reset_index(drop=True)
        self.policy_a = policy_a
        self.policy_b = policy_b or policy_a
        self.max_instances = max_instances
        self.seed = seed
        self.policy_views = policy_views
        self.policy_draw = policy_draw
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.frame)

    def _select_view(
        self,
        features: torch.Tensor,
        coords: torch.Tensor,
        spec: dict[str, Any],
        slide_id: str,
        view: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        name = spec.get("name", "full")
        if name in {"matched_budget_union", "matched_spatial_union"}:
            base_name = "random_budget" if name == "matched_budget_union" else "spatial_window"
            selected: set[int] = set()
            for draw in range(int(spec["draws"])):
                *_, index = select_instances(
                    features, coords, {"name": base_name, "budget": int(spec["budget"])},
                    stable_seed(self.seed, draw, slide_id, view), return_indices=True,
                )
                selected.update(int(value) for value in index.tolist())
            index = torch.as_tensor(sorted(selected), dtype=torch.long)
            return features[index], coords[index]
        if name == "cardinality_matched_random":
            matched_view = str(spec.get("matched_view", "b"))
            selected: set[int] = set()
            for draw in range(int(spec["draws"])):
                *_, index = select_instances(
                    features, coords,
                    {"name": "spatial_window", "budget": int(spec["budget"])},
                    stable_seed(self.seed, draw, slide_id, matched_view), return_indices=True,
                )
                selected.update(int(value) for value in index.tolist())
            keep = len(selected)
            rng = random.Random(stable_seed(self.seed, int(spec["draws"]), slide_id, "cardinality_match"))
            index = torch.as_tensor(sorted(rng.sample(range(len(features)), keep)), dtype=torch.long)
            return features[index], coords[index]
        policy_epoch = self.epoch if self.policy_draw is None else self.policy_draw
        return select_instances(
            features, coords, spec, stable_seed(self.seed, policy_epoch, slide_id, view)
        )

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index]
        with h5py.File(row.feature_path, "r") as handle:
            features = torch.from_numpy(handle["features"][0]).float()
            coords = torch.from_numpy(handle["coords"][0]).long()
        original_count = len(features)
        if original_count > self.max_instances:
            rng = random.Random(stable_seed(self.seed, self.epoch, row.slide_id, "reservoir"))
            selected = torch.tensor(sorted(rng.sample(range(original_count), self.max_instances)))
            features, coords = features[selected], coords[selected]
        view_a, coords_a = self._select_view(features, coords, self.policy_a, row.slide_id, "a")
        view_b, coords_b = self._select_view(features, coords, self.policy_b, row.slide_id, "b")
        sample = {
            "view_a": view_a,
            "coords_a": coords_a,
            "view_b": view_b,
            "coords_b": coords_b,
            "label": int(row.label),
            "provider": PROVIDER_TO_INDEX[row.data_provider],
            "count_bucket": min(7, max(0, int(math.log2(max(1, original_count))) - 5)),
            "slide_id": row.slide_id,
        }
        if self.policy_views is not None:
            sample["policy_views"] = {
                name: select_instances(
                    features,
                    coords,
                    spec,
                    stable_seed(self.seed, self.epoch, row.slide_id, name),
                )[0]
                for name, spec in self.policy_views.items()
            }
            sample["environment"] = PROVIDER_TO_INDEX[row.data_provider]
        return sample


def collate_panda(samples: list[dict[str, Any]]) -> dict[str, Any]:
    view_a, mask_a = pad_bags([sample["view_a"] for sample in samples])
    view_b, mask_b = pad_bags([sample["view_b"] for sample in samples])
    batch = {
        "view_a": view_a,
        "mask_a": mask_a,
        "view_b": view_b,
        "mask_b": mask_b,
        "label": torch.tensor([sample["label"] for sample in samples], dtype=torch.long),
        "provider": torch.tensor([sample["provider"] for sample in samples], dtype=torch.long),
        "count_bucket": torch.tensor([sample["count_bucket"] for sample in samples], dtype=torch.long),
        "slide_id": [sample["slide_id"] for sample in samples],
    }
    if "coords_a" in samples[0]:
        batch["coords_a"] = [sample["coords_a"] for sample in samples]
        batch["coords_b"] = [sample["coords_b"] for sample in samples]
    if "policy_views" in samples[0]:
        names = tuple(samples[0]["policy_views"])
        if any(tuple(sample["policy_views"]) != names for sample in samples):
            raise ValueError("Inconsistent policy views within a batch")
        for name in names:
            batch[f"view_{name}"], batch[f"mask_{name}"] = pad_bags(
                [sample["policy_views"][name] for sample in samples]
            )
        batch["environment"] = torch.tensor(
            [sample["environment"] for sample in samples], dtype=torch.long
        )
    return batch
