#!/usr/bin/env python3
"""Fraction-matched selector evaluation for frozen reference-only Attention-MIL.

Evaluation only: no training and no test-set selection.  Existing code is
reused without modification:

* Reference bags come from the project's own Dataset classes instantiated with
  the ``full`` policy (``PandaDataset`` / ``NSCLCDataset`` / ``CamelyonDataset``),
  using the same csv, feature directory, ``max_instances`` and seeds as the
  frozen evaluation configs.  The returned ``view_a`` / ``coords_a`` are exactly
  the reference bag that the stored ``full`` results were computed on.
* Selections are produced by the project's ``bagshift.panda.data.select_instances``
  with the unchanged ``random_budget`` (dispersed) and ``spatial_window``
  (localized) branches.  The only thing this wrapper adds is the per-slide
  count: ``budget = max(1, min(n_ref, ceil(f * n_ref)))`` (the same ceil rule
  the project uses for ``random_keep``), or ``budget = 128`` for the original
  protocol.
* The selector RNG seed is ``stable_seed(selector_seed, draw, slide_id, "a")``,
  identical to what the Dataset classes use for ``view_a`` when
  ``policy_draw=draw``.  ``selector_seed`` is the model seed for PANDA and
  NSCLC (their eval configs set ``seed`` per model) and the fixed 2718 for
  CAMELYON16.  Draw 0 at budget 128 therefore reproduces the stored
  single-draw PANDA/NSCLC records, and draws 0..9 reproduce the stored
  CAMELYON16 ``reference_s*_draw*.json`` files (see verify_against_stored.py).
* The model is built and loaded exactly as in the existing evaluate modules
  (``PandaMIL(**checkpoint["config"]["model"])`` + ``checkpoint["model"]``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

import h5py  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from bagshift.camelyon.data import CamelyonDataset  # noqa: E402
from bagshift.config import load_yaml, resolve_path, seed_everything  # noqa: E402
from bagshift.nsclc.data import NSCLCDataset  # noqa: E402
from bagshift.panda.data import PandaDataset, select_instances  # noqa: E402
from bagshift.panda.model import PandaMIL  # noqa: E402
from bagshift.policies import stable_seed  # noqa: E402

FRACTIONS = (0.01, 0.02, 0.05, 0.10, 0.25, 0.50)
BUDGET = 128
POLICIES = {"dispersed": "random_budget", "localized": "spatial_window"}
FULL = {"name": "full"}

SPECS = {
    "panda": {
        "eval_config": "configs/panda/panda_eval.yaml",
        "train_config": "configs/panda/panda_attention.yaml",
        "checkpoints": {
            3407: "artifacts/checkpoints/panda_attention/best.pt",
            2027: "artifacts/checkpoints/panda_attention_s2027/best.pt",
            17: "artifacts/checkpoints/panda_attention_s17/best.pt",
        },
    },
    "nsclc": {
        "eval_config": "configs/nsclc/nsclc_eval.yaml",
        "train_config": "configs/nsclc/nsclc_attention.yaml",
        "checkpoints": {
            3407: "artifacts/checkpoints/nsclc_attention_ref512/best.pt",
            2027: "artifacts/checkpoints/nsclc_attention_ref512_s2027/best.pt",
            17: "artifacts/checkpoints/nsclc_attention_ref512_s17/best.pt",
        },
    },
    "camelyon16": {
        "eval_config": "configs/camelyon16/camelyon16_eval.yaml",
        "train_config": "configs/camelyon16/camelyon16_base.yaml",
        "checkpoints": {
            seed: f"artifacts/checkpoints/camelyon16_reference_s{seed}/best.pt"
            for seed in (3407, 2027, 17, 101, 911)
        },
    },
}


def fraction_budget(count: int, fraction: float) -> int:
    return max(1, min(count, math.ceil(count * fraction)))


def first_item(samples):
    return samples[0]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def r(values) -> list[float]:
    return [float(f"{float(v):.9g}") for v in values]


def build_dataset(dataset: str, csv_path: Path, cfg: dict, seed: int):
    """Reference-bag loader: the project's Dataset with the ``full`` policy."""
    if dataset == "panda":
        return PandaDataset(
            csv_path, resolve_path(cfg["paths"]["feature_dir"]), FULL, FULL,
            int(cfg["data"]["max_instances"]), seed, policy_draw=None,
        )
    if dataset == "nsclc":
        return NSCLCDataset(
            csv_path, resolve_path(cfg["paths"]["feature_root"]), FULL, FULL,
            int(cfg["data"]["max_instances"]), seed, policy_draw=None,
        )
    return CamelyonDataset(
        csv_path, resolve_path(cfg["paths"]["feature_dir"]), FULL, FULL,
        int(cfg["data"]["max_instances"]), int(cfg["data"]["selector_seed"]),
        int(cfg["data"]["reference_seed"]), policy_draw=None,
        include_tumor_metadata=False,
    )


def stored_counts(dataset: str, ds, index: int) -> tuple[int, int]:
    """(patches stored in the cached h5, tissue patches before any reference cache)."""
    row = ds.frame.iloc[index]
    if dataset == "nsclc":
        path = ds.feature_root / row.feature_relpath
    else:
        path = row.feature_path
    with h5py.File(path, "r") as handle:
        shape = handle["features"].shape
        stored = int(shape[1] if len(shape) == 3 else shape[0])
        original = int(handle.attrs.get("original_count", stored))
    return stored, original


@torch.no_grad()
def forward(model, bags: torch.Tensor, device, chunk: int = 8) -> torch.Tensor:
    """bags: [B, k, D] with equal k, so the mask is all True (no padding)."""
    outputs = []
    for start in range(0, len(bags), chunk):
        part = bags[start:start + chunk].to(device)
        mask = torch.ones(part.shape[:2], dtype=torch.bool, device=device)
        _, logits, _ = model.encode(part, mask)
        outputs.append(logits.float().cpu())
    return torch.cat(outputs)


def meta_of(dataset: str, sample: dict, ds, index: int) -> dict:
    row = ds.frame.iloc[index]
    meta = {"slide_id": str(sample["slide_id"]), "label": int(sample["label"])}
    if dataset == "panda":
        meta["provider"] = str(row.data_provider)
    elif dataset == "nsclc":
        meta["patient_id"] = str(row.patient_id)
        meta["provider"] = str(row.provider)
    else:
        meta["stage"] = str(sample["stage"])
    return meta


def evaluate_split(
    dataset: str, model, ds, device, selector_seed: int, draws: int,
    workers: int, selectors: bool, limit: int | None,
) -> tuple[list[dict], list[dict]]:
    loader = DataLoader(
        ds, batch_size=1, shuffle=False, num_workers=workers, collate_fn=first_item,
    )
    slides, records = [], []
    for index, sample in enumerate(loader):
        if limit is not None and index >= limit:
            break
        features, coords = sample["view_a"], sample["coords_a"]
        count = len(features)
        stored, original = stored_counts(dataset, ds, index)
        full_logits = forward(model, features[None], device)[0]
        full_prob = full_logits.softmax(-1)
        meta = meta_of(dataset, sample, ds, index)
        slides.append({
            **meta,
            "reference_count": count,
            "stored_count": stored,
            "original_count": original,
            "full_logits": r(full_logits),
            "full_probabilities": r(full_prob),
        })
        if not selectors:
            continue
        conditions = [(f, None, fraction_budget(count, f)) for f in FRACTIONS]
        conditions.append((None, BUDGET, max(1, min(count, BUDGET))))
        cache: dict[tuple[str, int], torch.Tensor] = {}
        for fraction, budget, keep in conditions:
            for policy, selector in POLICIES.items():
                if (policy, keep) not in cache:
                    bags = []
                    for draw in range(draws):
                        selected, _ = select_instances(
                            features, coords, {"name": selector, "budget": keep},
                            stable_seed(selector_seed, draw, meta["slide_id"], "a"),
                        )
                        if len(selected) != keep:
                            raise RuntimeError("selector returned an unexpected count")
                        bags.append(selected)
                    cache[(policy, keep)] = forward(model, torch.stack(bags), device)
                logits = cache[(policy, keep)]
                probabilities = logits.softmax(-1)
                for draw in range(draws):
                    records.append({
                        "slide_id": meta["slide_id"],
                        "label": meta["label"],
                        "policy": policy,
                        "selector": selector,
                        "fraction": fraction,
                        "budget": budget,
                        "selected_count": keep,
                        "reference_count": count,
                        "draw": draw,
                        "logits": r(logits[draw]),
                        "probabilities": r(probabilities[draw]),
                        "full_probabilities": r(full_prob),
                    })
        if index % 100 == 0:
            print(f"  slide {index + 1}/{len(ds)} n_ref={count}", flush=True)
    return slides, records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(SPECS), required=True)
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--draws", type=int, default=10)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=None, help="smoke test only")
    parser.add_argument("--output-dir", default="artifacts/results/fraction")
    args = parser.parse_args()

    if os.environ.get("CUDA_VISIBLE_DEVICES") is None:
        raise SystemExit("Set CUDA_VISIBLE_DEVICES before running (GPU 2 for this study).")
    device = torch.device("cuda")
    spec = SPECS[args.dataset]
    cfg = load_yaml(spec["eval_config"])
    train_cfg = load_yaml(spec["train_config"])
    commit = subprocess.run(
        ["git", "-c", "safe.directory=*", "rev-parse", "HEAD"],
        cwd=ROOT, capture_output=True, text=True,
    ).stdout.strip()
    seeds = args.seeds or list(spec["checkpoints"])
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset == "nsclc":
        test_sets = {c["name"]: resolve_path(c["csv"]) for c in cfg["cohorts"]}
    else:
        test_sets = {"test": resolve_path(cfg["paths"]["test_csv"])}
    val_csv = resolve_path(train_cfg["paths"]["val_csv"])

    for seed in seeds:
        started = time.time()
        checkpoint_path = resolve_path(spec["checkpoints"][seed])
        if not checkpoint_path.exists():
            raise FileNotFoundError(checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint.get("architecture"):
            raise RuntimeError("expected a plain Attention-MIL checkpoint")
        if int(checkpoint["config"]["seed"]) != seed:
            raise RuntimeError("checkpoint seed does not match the requested seed")
        seed_everything(seed)
        model = PandaMIL(**checkpoint["config"]["model"])
        model.load_state_dict(checkpoint["model"])
        model.to(device).eval()
        # Same convention as the frozen eval configs.
        selector_seed = (
            int(cfg["data"]["selector_seed"]) if args.dataset == "camelyon16" else seed
        )
        payload = {
            "config": {
                "dataset": args.dataset,
                "eval_config": spec["eval_config"],
                "train_config": spec["train_config"],
                "max_instances": int(cfg["data"]["max_instances"]),
                "fractions": list(FRACTIONS),
                "fraction_rule": "budget = max(1, min(n_ref, ceil(f * n_ref)))",
                "original_budget": BUDGET,
                "policies": POLICIES,
                "draws": args.draws,
                "selector_seed": selector_seed,
                "selector_rng": "stable_seed(selector_seed, draw, slide_id, 'a')",
                "reference_seed": cfg["data"].get("reference_seed"),
                "test_csv": {k: str(v) for k, v in test_sets.items()},
                "val_csv": str(val_csv),
                "limit": args.limit,
                "git_commit": commit,
                "torch": torch.__version__,
            },
            "seed": seed,
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256(checkpoint_path),
            "checkpoint_epoch": checkpoint.get("epoch"),
            "checkpoint_model": checkpoint.get("checkpoint_model"),
            "cohorts": {},
        }
        print(f"[{args.dataset} s{seed}] validation (full bags only)", flush=True)
        val_ds = build_dataset(args.dataset, val_csv, cfg, seed)
        val_slides, _ = evaluate_split(
            args.dataset, model, val_ds, device, selector_seed, args.draws,
            args.workers, selectors=False, limit=args.limit,
        )
        payload["validation_full"] = val_slides
        for cohort, csv_path in test_sets.items():
            print(f"[{args.dataset} s{seed}] {cohort}", flush=True)
            ds = build_dataset(args.dataset, csv_path, cfg, seed)
            slides, records = evaluate_split(
                args.dataset, model, ds, device, selector_seed, args.draws,
                args.workers, selectors=True, limit=args.limit,
            )
            payload["cohorts"][cohort] = {"slides": slides, "records": records}
        payload["runtime_seconds"] = time.time() - started
        suffix = "_smoke" if args.limit is not None else ""
        destination = output_dir / f"{args.dataset}_attention_s{seed}_fraction_records{suffix}.json"
        destination.write_text(json.dumps(payload), encoding="utf-8")
        print(f"wrote {destination} ({payload['runtime_seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
