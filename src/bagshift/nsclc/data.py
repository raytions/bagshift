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
from bagshift.panda.data import select_instances
from bagshift.policies import stable_seed


PROVIDER_TO_INDEX = {"tcga": 0, "cptac": 1}


def tcga_tss(slide_id: str) -> str:
    parts = str(slide_id).split("-")
    return parts[1] if len(parts) >= 3 and parts[0] == "TCGA" else "unknown"


def build_tss_environment_map(csv_path: Path, num_environments: int = 4) -> dict[str, int]:
    """Greedily form balanced source-centre meta-environments from training data."""
    if num_environments < 1:
        raise ValueError("num_environments must be positive")
    frame = pd.read_csv(csv_path, dtype={"slide_id": str, "patient_id": str})
    frame["tss"] = frame.slide_id.map(tcga_tss)
    patients = frame[["patient_id", "label", "tss"]].drop_duplicates("patient_id")
    counts = patients.groupby(["tss", "label"]).size().unstack(fill_value=0)
    for label in (0, 1):
        if label not in counts:
            counts[label] = 0
    counts = counts[[0, 1]]
    k = min(num_environments, len(counts))
    target = counts.sum(axis=0).to_numpy(dtype=float) / k
    loads = [counts.iloc[0].to_numpy(dtype=float) * 0 for _ in range(k)]
    assignments: dict[str, int] = {}
    ordered = sorted(counts.index, key=lambda tss: (-int(counts.loc[tss].sum()), str(tss)))
    for tss in ordered:
        vector = counts.loc[tss].to_numpy(dtype=float)
        candidates = []
        for environment in range(k):
            proposed = np.stack(loads).copy()
            proposed[environment] += vector
            score = float((((proposed - target) / (target + 1.0)) ** 2).sum())
            candidates.append((score, float(loads[environment].sum()), environment))
        environment = min(candidates)[2]
        assignments[str(tss)] = environment
        loads[environment] += vector
    return assignments


class NSCLCDataset(Dataset):
    def __init__(
        self,
        csv_path: Path,
        feature_root: Path,
        policy_a: dict[str, Any],
        policy_b: dict[str, Any] | None = None,
        max_instances: int = 512,
        seed: int = 3407,
        policy_views: dict[str, dict[str, Any]] | None = None,
        environment_map: dict[str, int] | None = None,
        policy_draw: int | None = None,
    ):
        self.frame = pd.read_csv(csv_path, dtype={"slide_id": str, "patient_id": str})
        self.feature_root = feature_root
        self.policy_a = policy_a
        self.policy_b = policy_b or policy_a
        self.max_instances = max_instances
        self.seed = seed
        self.policy_views = policy_views
        self.environment_map = environment_map
        self.policy_draw = policy_draw
        self.epoch = 0
        missing = [
            value for value in self.frame.feature_relpath
            if not (feature_root / value).exists()
        ]
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} NSCLC feature files")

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
        with h5py.File(self.feature_root / row.feature_relpath, "r") as handle:
            stored_count = int(handle["features"].shape[1])
            original_count = int(handle.attrs.get("original_count", stored_count))
            if stored_count > self.max_instances:
                rng = random.Random(stable_seed(self.seed, self.epoch, row.slide_id, "reservoir"))
                selected = sorted(rng.sample(range(stored_count), self.max_instances))
                features = torch.from_numpy(handle["features"][0, selected, :]).float()
                coords = torch.from_numpy(handle["coords"][0, selected, :]).long()
            else:
                features = torch.from_numpy(handle["features"][0]).float()
                coords = torch.from_numpy(handle["coords"][0]).long()
        view_a, coords_a = self._select_view(features, coords, self.policy_a, row.slide_id, "a")
        view_b, coords_b = self._select_view(features, coords, self.policy_b, row.slide_id, "b")
        sample = {
            "view_a": view_a,
            "coords_a": coords_a,
            "view_b": view_b,
            "coords_b": coords_b,
            "label": int(row.label),
            "provider": PROVIDER_TO_INDEX[row.provider],
            "count_bucket": min(7, max(0, int(math.log2(max(1, original_count))) - 5)),
            "slide_id": row.slide_id,
            "patient_id": row.patient_id,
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
            tss = tcga_tss(row.slide_id)
            if self.environment_map is None:
                sample["environment"] = PROVIDER_TO_INDEX[row.provider]
            else:
                fallback_count = max(self.environment_map.values(), default=-1) + 1
                sample["environment"] = self.environment_map.get(
                    tss, stable_seed(0, 0, tss, "environment") % max(1, fallback_count)
                )
        return sample


def collate_nsclc(samples: list[dict[str, Any]]) -> dict[str, Any]:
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
        "patient_id": [sample["patient_id"] for sample in samples],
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
