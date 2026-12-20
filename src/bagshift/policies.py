from __future__ import annotations

import hashlib
import math
import random
from typing import Any

import torch


def stable_seed(seed: int, epoch: int, case_id: str, view: str) -> int:
    key = f"{seed}:{epoch}:{case_id}:{view}".encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")


def select_indices(count: int, spec: dict[str, Any], rng: random.Random) -> list[int]:
    if count < 1:
        raise ValueError("Bag policies require at least one instance")
    name = spec.get("name", "full")
    if name == "full":
        return list(range(count))
    if name == "random_single":
        return [rng.randrange(count)]
    if name in {"random_keep", "random_single_or_keep"}:
        if name == "random_single_or_keep" and rng.random() < float(spec.get("single_probability", 0.5)):
            return [rng.randrange(count)]
        if "keep_fraction" in spec:
            fraction = float(spec["keep_fraction"])
        else:
            fraction = rng.uniform(float(spec.get("min_keep", 0.5)), float(spec.get("max_keep", 1.0)))
        keep = max(1, min(count, int(math.ceil(count * fraction))))
        return sorted(rng.sample(range(count), keep))
    raise ValueError(f"Unknown sampling policy: {name}")


def apply_group_policy(
    bag: torch.Tensor, group_ids: torch.Tensor, spec: dict[str, Any], seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    groups = torch.unique(group_ids, sorted=True)
    selected_positions = select_indices(len(groups), spec, random.Random(seed))
    selected_groups = groups[torch.as_tensor(selected_positions, dtype=torch.long)]
    row_mask = (group_ids[:, None] == selected_groups[None, :]).any(dim=1)
    return bag[row_mask], group_ids[row_mask]


def drop_top_group_attention(
    bag: torch.Tensor, group_ids: torch.Tensor, attention: torch.Tensor, fraction: float
) -> tuple[torch.Tensor, torch.Tensor]:
    groups = torch.unique(group_ids, sorted=True)
    if len(groups) == 1:
        return bag, group_ids
    scores = torch.stack([attention[group_ids == group].sum() for group in groups])
    keep = max(1, len(groups) - int(math.ceil(len(groups) * fraction)))
    kept_groups = groups[torch.argsort(scores, descending=False)[:keep]]
    row_mask = (group_ids[:, None] == kept_groups[None, :]).any(dim=1)
    return bag[row_mask], group_ids[row_mask]
