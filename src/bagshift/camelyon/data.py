from __future__ import annotations

import io
import math
import os
from pathlib import Path
import random
from typing import Any

import h5py
import pandas as pd
import torch
from torch.utils.data import Dataset

from bagshift.data import pad_bags
from bagshift.panda.data import select_instances
from bagshift.policies import stable_seed


def _minimum_positive_step(values: torch.Tensor) -> int:
    """Infer the regular extraction-grid step along one coordinate axis."""
    unique = torch.unique(values).sort().values
    if len(unique) < 2:
        return 1
    differences = unique[1:] - unique[:-1]
    positive = differences[differences > 0]
    if len(positive) == 0:
        return 1
    return int(positive.min().item())


def tissue_component_indices(
    coords: torch.Tensor,
    components: int,
    grid_step: int | tuple[int, int] | None = None,
    min_size: int = 1,
) -> torch.Tensor:
    """Return patches in the largest 8-connected coordinate components.

    ``min_size`` drops components with fewer patches (small-fragment cleanup); if that would
    leave nothing, the largest component is kept.

    CAMELYON16 features are extracted on a regular grid after tissue filtering.
    Missing grid sites therefore separate disconnected tissue fragments. Ties are
    resolved by the lowest original patch index to keep the policy deterministic.
    """
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("coords must have shape [n, 2]")
    if len(coords) < 1:
        raise ValueError("component selection requires at least one patch")
    if components < 1:
        raise ValueError("components must be positive")

    if grid_step is None:
        step_x = _minimum_positive_step(coords[:, 0])
        step_y = _minimum_positive_step(coords[:, 1])
    elif isinstance(grid_step, tuple):
        step_x, step_y = map(int, grid_step)
    else:
        step_x = step_y = int(grid_step)
    if step_x < 1 or step_y < 1:
        raise ValueError("grid_step must be positive")
    origin_x = int(coords[:, 0].min().item())
    origin_y = int(coords[:, 1].min().item())
    grid = [
        (
            (int(x) - origin_x) // step_x,
            (int(y) - origin_y) // step_y,
        )
        for x, y in coords.tolist()
    ]
    if len(set(grid)) != len(grid):
        raise ValueError("coordinate normalization produced duplicate grid sites")
    site_to_index = {site: index for index, site in enumerate(grid)}
    unseen = set(site_to_index)
    groups: list[list[int]] = []
    while unseen:
        start = min(unseen)
        unseen.remove(start)
        stack = [start]
        group: list[int] = []
        while stack:
            site = stack.pop()
            group.append(site_to_index[site])
            x, y = site
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    neighbour = (x + dx, y + dy)
                    if neighbour in unseen:
                        unseen.remove(neighbour)
                        stack.append(neighbour)
        groups.append(sorted(group))
    groups.sort(key=lambda group: (-len(group), group[0]))
    kept = [group for group in groups[:components] if len(group) >= int(min_size)] or groups[:1]
    selected = sorted(index for group in kept for index in group)
    return torch.tensor(selected, dtype=torch.long)


def _mirrored(path: Path, mirror: Path) -> Path:
    local = mirror / path.name
    return local if local.exists() and local.stat().st_size == path.stat().st_size else path


class CamelyonDataset(Dataset):
    def __init__(
        self,
        csv_path: Path,
        feature_dir: Path,
        policy_a: dict[str, Any],
        policy_b: dict[str, Any] | None = None,
        max_instances: int = 8192,
        seed: int = 3407,
        reference_seed: int = 1129,
        policy_views: dict[str, dict[str, Any]] | None = None,
        policy_draw: int | None = None,
        include_tumor_metadata: bool = False,
    ):
        frame = pd.read_csv(csv_path, dtype={"slide_id": str})
        frame["feature_path"] = frame.slide_id.map(lambda value: feature_dir / f"{value}.h5")
        missing = ~frame.feature_path.map(lambda value: Path(value).exists())
        if missing.any():
            raise FileNotFoundError(f"Missing {int(missing.sum())} CAMELYON16 feature files")
        # Optional local copy (e.g. /dev/shm) when the NAS is the bottleneck: a mirrored file is used
        # only if it has the same name and byte size as the original.
        mirror = os.environ.get("BAGSHIFT_FEATURE_MIRROR")
        if mirror:
            frame["feature_path"] = frame.feature_path.map(lambda value: _mirrored(Path(value), Path(mirror)))
        self.frame = frame.reset_index(drop=True)
        self.policy_a = policy_a
        self.policy_b = policy_b or policy_a
        self.max_instances = int(max_instances)
        self.seed = int(seed)
        self.reference_seed = int(reference_seed)
        self.policy_views = policy_views
        self.policy_draw = policy_draw
        self.include_tumor_metadata = include_tumor_metadata
        self.epoch = 0
        self._cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, bool | None, int | None]] | None = (
            {} if os.environ.get("BAGSHIFT_CACHE_MEMORY") == "1" else None
        )

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.frame)

    def _select(
        self,
        features: torch.Tensor,
        coords: torch.Tensor,
        spec: dict[str, Any],
        slide_id: str,
        view: str,
        grid_step: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        name = spec.get("name", "full")
        if name in {"tissue_components", "component_matched_random"}:
            component_index = tissue_component_indices(
                coords, int(spec["components"]), grid_step=grid_step
            )
            if name == "tissue_components":
                index = component_index
            else:
                draw = self.epoch if self.policy_draw is None else self.policy_draw
                rng = random.Random(stable_seed(self.seed, draw, slide_id, view))
                index = torch.tensor(
                    sorted(rng.sample(range(len(features)), len(component_index))),
                    dtype=torch.long,
                )
            return features[index], coords[index], index
        if name in {"matched_spatial_union", "matched_budget_union"}:
            base = "spatial_window" if name == "matched_spatial_union" else "random_budget"
            selected: set[int] = set()
            matched_view = str(spec.get("matched_view", "a"))
            for draw_index in range(int(spec["draws"])):
                *_, indices = select_instances(
                    features,
                    coords,
                    {"name": base, "budget": int(spec["budget"])},
                    stable_seed(self.seed, draw_index, slide_id, matched_view),
                    return_indices=True,
                )
                selected.update(int(value) for value in indices.tolist())
            index = torch.tensor(sorted(selected), dtype=torch.long)
            return features[index], coords[index], index
        if name == "cardinality_matched_random":
            selected: set[int] = set()
            matched_view = str(spec.get("matched_view", "a"))
            for draw_index in range(int(spec["draws"])):
                *_, indices = select_instances(
                    features,
                    coords,
                    {"name": "spatial_window", "budget": int(spec["budget"])},
                    stable_seed(self.seed, draw_index, slide_id, matched_view),
                    return_indices=True,
                )
                selected.update(int(value) for value in indices.tolist())
            rng = random.Random(stable_seed(self.seed, int(spec["draws"]), slide_id, "cardinality"))
            index = torch.tensor(sorted(rng.sample(range(len(features)), len(selected))), dtype=torch.long)
            return features[index], coords[index], index
        draw = self.epoch if self.policy_draw is None else self.policy_draw
        selected_features, selected_coords, selected_indices = select_instances(
            features,
            coords,
            spec,
            stable_seed(self.seed, draw, slide_id, view),
            return_indices=True,
        )
        return selected_features, selected_coords, selected_indices

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index]
        if self._cache is not None and index in self._cache:
            features, coords, tumor_fraction, annotation_available, grid_step = self._cache[index]
        else:
            # One sequential read: chunk-by-chunk h5py reads over NFS are ~100x slower for large bags.
            with h5py.File(io.BytesIO(Path(row.feature_path).read_bytes()), "r") as handle:
                features = torch.from_numpy(handle["features"][:]).float()
                coords = torch.from_numpy(handle["coords"][:]).long()
                tumor_fraction = (
                    torch.from_numpy(handle["tumor_fraction"][:]).float()
                    if self.include_tumor_metadata else None
                )
                annotation_available = (
                    bool(handle.attrs["annotation_available"])
                    if self.include_tumor_metadata else None
                )
                grid_step = int(handle.attrs.get("level0_span", 0)) or None
            if self._cache is not None:
                self._cache[index] = (features, coords, tumor_fraction, annotation_available, grid_step)
        original_count = len(features)
        if original_count > self.max_instances:
            generator = torch.Generator().manual_seed(
                stable_seed(self.reference_seed, 0, row.slide_id, "reference")
            )
            reference = torch.randperm(original_count, generator=generator)[: self.max_instances].sort().values
            features, coords = features[reference], coords[reference]
            if tumor_fraction is not None:
                tumor_fraction = tumor_fraction[reference]
        view_a, coords_a, indices_a = self._select(
            features, coords, self.policy_a, row.slide_id, "a", grid_step
        )
        view_b, coords_b, indices_b = self._select(
            features, coords, self.policy_b, row.slide_id, "b", grid_step
        )
        sample: dict[str, Any] = {
            "view_a": view_a,
            "coords_a": coords_a,
            "view_b": view_b,
            "coords_b": coords_b,
            "label": int(row.label),
            "environment": 0,
            "count_bucket": min(7, max(0, int(math.log2(max(1, original_count))) - 5)),
            "slide_id": str(row.slide_id),
            "stage": str(row.get("stage", "unknown")),
            "original_count": original_count,
            "reference_count": len(features),
        }
        if tumor_fraction is not None:
            sample.update({
                "tumor_a": tumor_fraction[indices_a],
                "tumor_b": tumor_fraction[indices_b],
                "reference_tumor": tumor_fraction,
                "annotation_available": annotation_available,
            })
        if self.policy_views is not None:
            sample["policy_views"] = {
                name: self._select(features, coords, spec, row.slide_id, name, grid_step)[0]
                for name, spec in self.policy_views.items()
            }
        return sample


def collate_camelyon(samples: list[dict[str, Any]]) -> dict[str, Any]:
    view_a, mask_a = pad_bags([sample["view_a"] for sample in samples])
    view_b, mask_b = pad_bags([sample["view_b"] for sample in samples])
    batch: dict[str, Any] = {
        "view_a": view_a,
        "mask_a": mask_a,
        "view_b": view_b,
        "mask_b": mask_b,
        "label": torch.tensor([sample["label"] for sample in samples], dtype=torch.long),
        "environment": torch.tensor([sample["environment"] for sample in samples], dtype=torch.long),
        "slide_id": [sample["slide_id"] for sample in samples],
        "stage": [sample["stage"] for sample in samples],
        "coords_a": [sample["coords_a"] for sample in samples],
        "original_count": [sample["original_count"] for sample in samples],
        "reference_count": [sample["reference_count"] for sample in samples],
    }
    if "tumor_a" in samples[0]:
        batch["tumor_a"] = [sample["tumor_a"] for sample in samples]
        batch["reference_tumor"] = [sample["reference_tumor"] for sample in samples]
        batch["annotation_available"] = [
            bool(sample["annotation_available"]) for sample in samples
        ]
    if "policy_views" in samples[0]:
        names = tuple(samples[0]["policy_views"])
        for name in names:
            batch[f"view_{name}"], batch[f"mask_{name}"] = pad_bags(
                [sample["policy_views"][name] for sample in samples]
            )
    return batch
