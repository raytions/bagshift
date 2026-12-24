"""Paired front-end intervention and bag-construction policies for whole-slide MIL auditing."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
import re
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from bagshift.panda.data import filter_components_by_size, select_largest_components
from bagshift.policies import stable_seed


DEFAULT_AUDIT_POLICIES: tuple[str, ...] = (
    "full",
    "clam100",
    "s8",
    "s32",
    "k3",
    "k2",
    "k1",
    "t75",
    "t90",
    "t100",
    "cap_512",
    "cap_128",
    "dispersed_128",
    "localized_128",
    "stratified_128",
    "kcenter_128",
)


@dataclass(frozen=True)
class PolicySpec:
    """Normalized specification of a front-end or bag-selection policy."""

    name: str
    kind: str
    params: dict[str, Any] = field(default_factory=dict)
    is_cleanup: bool = False
    is_stochastic: bool = False
    is_cap: bool = False

    @property
    def budget(self) -> int | None:
        value = self.params.get("budget")
        return int(value) if value is not None else None


_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^full$"), "full"),
    (re.compile(r"^clam_?(\d+)$"), "clam"),
    (re.compile(r"^s_?(\d+)$"), "small_component"),
    (re.compile(r"^k_?(\d+)$"), "largest_k"),
    (re.compile(r"^t_?(\d+)$"), "tissue_threshold"),
    (re.compile(r"^cap_?(\d+)$"), "cap"),
    (re.compile(r"^(?:dispersed|random_budget)_?(\d+)$"), "dispersed"),
    (re.compile(r"^(?:localized|spatial_window)_?(\d+)$"), "localized"),
    (re.compile(r"^(?:stripe|stripe_window)_?(\d+)$"), "stripe"),
    (re.compile(r"^(?:stratified|spatial_stratified)_?(\d+)$"), "stratified"),
    (re.compile(r"^(?:kcenter|feature_kcenter)_?(\d+)$"), "kcenter"),
    (re.compile(r"^(?:keep|random_keep)_?(\d+)$"), "random_keep"),
)


def parse_policy_spec(spec: str | PolicySpec | dict[str, Any]) -> PolicySpec:
    """Parse a canonical policy name or dict into a ``PolicySpec``."""
    if isinstance(spec, PolicySpec):
        return spec
    if isinstance(spec, dict):
        if "name" in spec and len(spec) == 1:
            return parse_policy_spec(str(spec["name"]))
        kind = str(spec.get("kind") or spec.get("name") or "full").lower()
        name = str(spec.get("label") or spec.get("name") or kind)
        params = {k: v for k, v in spec.items() if k not in {"name", "kind", "label"}}
        return PolicySpec(
            name=name,
            kind=kind,
            params=params,
            is_cleanup=kind in {"clam", "small_component", "largest_k", "tissue_threshold"},
            is_stochastic=kind
            in {"cap", "dispersed", "localized", "stripe", "stratified", "kcenter", "random_keep"},
            is_cap=kind in {"cap", "dispersed"},
        )

    raw = str(spec).strip()
    lowered = raw.lower()
    for pattern, kind in _PATTERNS:
        match = pattern.match(lowered)
        if not match:
            continue
        if kind == "full":
            return PolicySpec(name="full", kind="full")
        val = int(match.group(1))
        if val < 1:
            raise ValueError(f"Policy parameter must be >= 1, got {raw!r}")
        if kind == "clam":
            return PolicySpec(name=lowered, kind="clam", params={"area_threshold": val}, is_cleanup=True)
        if kind == "small_component":
            return PolicySpec(name=lowered, kind="small_component", params={"min_size": val}, is_cleanup=True)
        if kind == "largest_k":
            return PolicySpec(name=lowered, kind="largest_k", params={"components": val}, is_cleanup=True)
        if kind == "tissue_threshold":
            if val > 100:
                raise ValueError(f"Tissue threshold percentage must be in [1, 100], got {raw!r}")
            return PolicySpec(
                name=lowered,
                kind="tissue_threshold",
                params={"threshold": val / 100.0},
                is_cleanup=True,
            )
        if kind == "cap":
            return PolicySpec(
                name=lowered, kind="cap", params={"budget": val}, is_stochastic=True, is_cap=True
            )
        if kind == "dispersed":
            return PolicySpec(
                name=lowered, kind="dispersed", params={"budget": val}, is_stochastic=True, is_cap=True
            )
        if kind in {"localized", "stripe", "stratified", "kcenter"}:
            return PolicySpec(
                name=lowered, kind=kind, params={"budget": val}, is_stochastic=True
            )
        if kind == "random_keep":
            if val > 100:
                raise ValueError(f"random_keep percentage must be in [1, 100], got {raw!r}")
            return PolicySpec(
                name=lowered,
                kind="random_keep",
                params={"keep_fraction": val / 100.0},
                is_stochastic=True,
            )
    raise ValueError(
        f"Unknown policy {raw!r}. Expected one of: full, clam<N>, s<N>, k<N>, t<pct>, "
        "cap_<B>, dispersed_<B>, localized_<B>, stripe_<B>, stratified_<B>, kcenter_<B>, keep_<pct>."
    )


def exact_cardinality_random_indices(
    n_total: int,
    target_count: int,
    *,
    seed: int,
    draw: int,
    slide_id: str,
    policy_name: str,
) -> torch.Tensor:
    """Draw ``target_count`` uniform without-replacement indices for matched E_rand controls."""
    if n_total < 1:
        raise ValueError("Bag must contain at least one patch")
    keep = max(1, min(int(n_total), int(target_count)))
    rng = random.Random(stable_seed(seed, draw, slide_id, f"erand:{policy_name}"))
    return torch.tensor(sorted(rng.sample(range(n_total), keep)), dtype=torch.long)


def _require_coords(coords: torch.Tensor | None, policy_name: str, n: int) -> torch.Tensor:
    if coords is None:
        raise ValueError(f"Policy {policy_name!r} requires patch coordinates [N, 2]")
    if coords.ndim != 2 or coords.shape != (n, 2):
        raise ValueError(
            f"Policy {policy_name!r} requires coords of shape ({n}, 2), got {tuple(coords.shape)}"
        )
    return coords


def _spatial_stratified_indices(coords: torch.Tensor, keep: int, rng: random.Random) -> list[int]:
    """Vectorized coordinate-grid spatial stratification without touching embeddings."""
    count = len(coords)
    xy = coords.detach().cpu().numpy().astype(np.float64, copy=False)
    low = xy.min(axis=0)
    span = float((xy.max(axis=0) - low).max())
    side = span / math.ceil(math.sqrt(keep)) if span > 0.0 else 1.0
    offset = np.array([rng.random(), rng.random()], dtype=np.float64) * side
    cell = np.floor((xy - low + offset) / side).astype(np.int64)
    jitter = np.fromiter((rng.random() for _ in range(count)), dtype=np.float64, count=count)
    order = np.lexsort((jitter, cell[:, 1], cell[:, 0]))
    start = rng.random()
    positions = ((start + np.arange(keep, dtype=np.float64)) * (count / keep)).astype(np.int64)
    return np.sort(order[positions]).tolist()


def _feature_kcenter_indices(features: torch.Tensor, keep: int, rng: random.Random) -> list[int]:
    """Greedy cosine farthest-point sampling from a random seed patch."""
    count = len(features)
    unit = F.normalize(features.float(), dim=1)
    first = rng.randrange(count)
    chosen = [first]
    distance = 1.0 - unit @ unit[first]
    distance[first] = -1.0
    for _ in range(keep - 1):
        nxt = int(torch.argmax(distance).item())
        chosen.append(nxt)
        distance = torch.minimum(distance, 1.0 - unit @ unit[nxt])
        distance[nxt] = -1.0
    return sorted(chosen)


def select_cleanup_indices(
    count: int,
    coords: torch.Tensor | None,
    spec: str | PolicySpec | dict[str, Any],
    *,
    slide_id: str = "slide",
    tissue_fraction: torch.Tensor | None = None,
    grid_step: int | None = None,
) -> tuple[torch.Tensor, bool]:
    """Apply a cleanup rule to a ``count``-patch bag and return ``(indices, was_empty)``.

    ``was_empty`` is True when the rule admits no patch, i.e. a strict pipeline would emit an empty bag.
    ``indices`` then holds the fallback bag: the largest component, or the highest-tissue patch for ``t<pct>``.
    ``grid_step`` is the level-0 distance between neighbouring patches; it is never inferred from ``coords``,
    because CLAM starts a new grid at every contour.
    """
    policy = parse_policy_spec(spec)
    if policy.kind == "tissue_threshold":
        if tissue_fraction is None:
            raise ValueError(
                f"Policy {policy.name!r} requires a 'tissue_fraction' array of shape ({count},)"
            )
        tf = tissue_fraction.reshape(-1).float()
        if len(tf) != count:
            raise ValueError(
                f"tissue_fraction length {len(tf)} does not match feature count {count}"
            )
        idx = torch.nonzero(tf >= float(policy.params["threshold"]) - 1e-6).flatten()
        was_empty = len(idx) == 0
        return (tf.argmax().reshape(1) if was_empty else idx).long(), was_empty

    xy = _require_coords(coords, policy.name, count)
    if grid_step is None:
        raise ValueError(
            f"Policy {policy.name!r} on slide {slide_id!r} needs the level-0 grid step in pixels, and the feature "
            "file does not record it. Store it as the 'level0_span' attribute, keep the 'patch_size' and "
            "'downsample' attributes that CLAM writes on 'coords', or pass --level0-span (grid_step= in Python)."
        )
    step = int(grid_step)
    if step < 1:
        raise ValueError(f"grid_step must be a positive number of level-0 pixels, got {grid_step}")
    if policy.kind == "largest_k":
        return select_largest_components(xy, int(policy.params["components"]), patch_size=step), False
    if policy.kind == "small_component":
        return filter_components_by_size(xy, int(policy.params["min_size"]), patch_size=step)
    if policy.kind == "clam":
        # CLAM keeps contours with area > a_t * 512^2 level-0 px; n patches cover n * step^2.
        min_size = int(policy.params["area_threshold"]) * 512**2 // step**2 + 1
        return filter_components_by_size(xy, min_size, patch_size=step)
    raise ValueError(f"Not a cleanup policy: {policy.name!r}")


def select_policy_indices(
    features: torch.Tensor,
    coords: torch.Tensor | None,
    spec: str | PolicySpec | dict[str, Any],
    *,
    seed: int = 3407,
    draw: int = 0,
    slide_id: str = "slide",
    tissue_fraction: torch.Tensor | None = None,
    grid_step: int | None = None,
) -> torch.Tensor:
    """Return sorted 1-D patch indices for one slide.

    A cleanup rule that admits nothing yields its fallback bag; use ``select_cleanup_indices`` to detect that.
    """
    policy = parse_policy_spec(spec)
    count = int(len(features))
    if count < 1:
        raise ValueError("Bag must contain at least one patch")

    kind = policy.kind
    if kind == "full":
        return torch.arange(count, dtype=torch.long)

    if policy.is_cleanup:
        return select_cleanup_indices(
            count, coords, policy, slide_id=slide_id, tissue_fraction=tissue_fraction, grid_step=grid_step
        )[0]

    rng = random.Random(stable_seed(seed, draw, slide_id, policy.name))

    if kind in {"cap", "dispersed"}:
        keep = max(1, min(count, int(policy.params["budget"])))
        return torch.tensor(sorted(rng.sample(range(count), keep)), dtype=torch.long)

    if kind == "random_keep":
        keep = max(1, min(count, int(math.ceil(count * float(policy.params["keep_fraction"])))))
        return torch.tensor(sorted(rng.sample(range(count), keep)), dtype=torch.long)

    if kind == "localized":
        xy = _require_coords(coords, policy.name, count)
        keep = max(1, min(count, int(policy.params["budget"])))
        center = xy[rng.randrange(count)].float()
        distance = ((xy.float() - center) ** 2).sum(dim=1)
        return torch.argsort(distance, stable=True)[:keep].sort().values.long()

    if kind == "stripe":
        xy = _require_coords(coords, policy.name, count)
        keep = max(1, min(count, int(policy.params["budget"])))
        axis = int(policy.params.get("axis", rng.randrange(2)))
        center = xy[rng.randrange(count), axis].float()
        distance = (xy[:, axis].float() - center).abs()
        return torch.argsort(distance, stable=True)[:keep].sort().values.long()

    if kind == "stratified":
        xy = _require_coords(coords, policy.name, count)
        keep = max(1, min(count, int(policy.params["budget"])))
        return torch.tensor(_spatial_stratified_indices(xy, keep, rng), dtype=torch.long)

    if kind == "kcenter":
        keep = max(1, min(count, int(policy.params["budget"])))
        return torch.tensor(_feature_kcenter_indices(features, keep, rng), dtype=torch.long)

    raise ValueError(f"Unsupported policy kind: {kind!r}")


def aggregate_multidraw_probabilities(
    probs_by_draw: np.ndarray,
    mode: str = "mean",
) -> np.ndarray:
    """Aggregate probabilities across draws along axis 0.

    Parameters
    ----------
    probs_by_draw:
        Array of shape ``[D, ...]`` containing probabilities across ``D`` stochastic draws.
    mode:
        One of ``"mean"``, ``"max"``, or ``"noisy_or"`` (binary positive probabilities in ``[0, 1]``).
    """
    arr = np.asarray(probs_by_draw, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[0] < 1:
        raise ValueError("probs_by_draw must have at least one draw on axis 0")
    if mode == "mean":
        return np.mean(arr, axis=0)
    if mode == "max":
        return np.max(arr, axis=0)
    if mode == "noisy_or":
        clipped = np.clip(arr, 0.0, 1.0)
        return 1.0 - np.prod(1.0 - clipped, axis=0)
    raise ValueError(f"Unknown multi-draw aggregation mode: {mode!r}")
