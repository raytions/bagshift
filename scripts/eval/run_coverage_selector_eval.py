#!/usr/bin/env python3
"""Coverage-aware selectors vs dispersed/localized at a 128-patch budget.

Same frozen reference-only Attention-MIL checkpoints, reference bags, seeds,
draws and selector RNG (``stable_seed(selector_seed, draw, slide_id, "a")``)
as ``scripts/eval/run_fraction_eval.py``, whose helpers are reused
unchanged.  Adds two training-free selectors from
``bagshift.panda.data.select_instances``: ``spatial_stratified`` and
``feature_kcenter``.  Dispersed/localized are recomputed so every policy is
paired on the same slides and draws (and checked against the stored b128
records).

Checkpoints of CLAM-SB/DSMIL/TransMIL (``bagshift.train_strong``) are loaded by
their stored architecture.  ``--topk`` adds deterministic attention top-128
selectors, stored as draw 0 only: ``topk`` ranks patches by the full-bag
attention of the same-seed reference-only gated-attention model
(``--reference-template``, default: the dataset's reference checkpoints), and
``topk_self`` by the evaluated model's own attention (CLAM-SB and DSMIL only;
TransMIL exposes no token attention and for gated attention it equals ``topk``).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/eval"))

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import run_fraction_eval as fe  # noqa: E402
from bagshift.config import load_yaml, resolve_path, seed_everything  # noqa: E402
from bagshift.panda.data import select_instances  # noqa: E402
from bagshift.panda.model import PandaMIL  # noqa: E402
from bagshift.policies import stable_seed  # noqa: E402
from bagshift.strong_mil import build_strong_mil  # noqa: E402

BUDGET = 128
POLICIES = {
    "dispersed": "random_budget",
    "localized": "spatial_window",
    "stratified": "spatial_stratified",
    "kcenter": "feature_kcenter",
}


SELF_ATTENTION = ("clam_sb", "dsmil")


def load_model(path: Path, seed: int):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if int(checkpoint["config"]["seed"]) != seed:
        raise RuntimeError(f"{path}: expected a checkpoint of seed {seed}")
    architecture = checkpoint.get("architecture") or "attention"
    if architecture == "attention":
        model = PandaMIL(**checkpoint["config"]["model"])
    else:
        model = build_strong_mil(architecture, checkpoint["strong_model"])
    model.load_state_dict(checkpoint["model"])
    return model.eval(), architecture


def attention_topk(attention: torch.Tensor, keep: int) -> torch.Tensor:
    """Indices of the ``keep`` highest-attention patches (ties broken by index, stable)."""
    return torch.sort(attention.reshape(-1).float().cpu(), descending=True, stable=True).indices[:keep]


@torch.no_grad()
def full_attention(model, features: torch.Tensor, device) -> torch.Tensor:
    mask = torch.ones((1, len(features)), dtype=torch.bool, device=device)
    return model.encode(features[None].to(device), mask)[2]


def evaluate_cohort(dataset, model, ds, device, selector_seed, draws, workers, limit,
                    reference=None, self_topk=False):
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=workers, collate_fn=fe.first_item)
    slides, records = [], []
    for index, sample in enumerate(loader):
        if limit is not None and index >= limit:
            break
        features, coords = sample["view_a"], sample["coords_a"]
        count = len(features)
        keep = max(1, min(count, BUDGET))
        meta = fe.meta_of(dataset, sample, ds, index)
        full_logits = fe.forward(model, features[None], device)[0]
        slides.append({**meta, "reference_count": count, "full_logits": fe.r(full_logits)})
        gpu_features = features.to(device)
        for policy, selector in POLICIES.items():
            bags = []
            for draw in range(draws):
                seed = stable_seed(selector_seed, draw, meta["slide_id"], "a")
                source = gpu_features if selector == "feature_kcenter" else features
                _, _, picked = select_instances(
                    source, coords, {"name": selector, "budget": keep}, seed, return_indices=True
                )
                if len(picked) != keep or picked.unique().numel() != keep:
                    raise RuntimeError(f"{selector} returned a bad selection")
                bags.append(features[picked.cpu()])
            logits = fe.forward(model, torch.stack(bags), device)
            for draw in range(draws):
                records.append({
                    "slide_id": meta["slide_id"], "label": meta["label"], "policy": policy,
                    "selector": selector, "fraction": None, "budget": BUDGET,
                    "selected_count": keep, "reference_count": count, "draw": draw,
                    "logits": fe.r(logits[draw]),
                })
        rankers = {"topk": reference} if reference is not None else {}
        if self_topk:
            rankers["topk_self"] = model
        for policy, ranker in rankers.items():
            picked = attention_topk(full_attention(ranker, features, device), keep)
            records.append({
                "slide_id": meta["slide_id"], "label": meta["label"], "policy": policy,
                "selector": f"attention_topk:{policy}", "fraction": None, "budget": BUDGET,
                "selected_count": keep, "reference_count": count, "draw": 0,
                "logits": fe.r(fe.forward(model, features[picked][None], device)[0]),
            })
        if index % 100 == 0:
            print(f"  slide {index + 1}/{len(ds)} n_ref={count}", flush=True)
    return slides, records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(fe.SPECS), required=True)
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--draws", type=int, default=10)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=None, help="smoke test only")
    parser.add_argument("--output-dir", default="artifacts/results/coverage_selectors")
    parser.add_argument("--eval-config", default=None, help="override the dataset's eval config (e.g. another encoder)")
    parser.add_argument("--tag", default="attention", help="arm name used in the output filename")
    parser.add_argument(
        "--checkpoint-template", default=None,
        help="e.g. artifacts/checkpoints/panda_objective_mhim_s{seed}/best.pt (requires --seeds)",
    )
    parser.add_argument("--topk", action="store_true", help="add attention top-128 selectors (topk, topk_self)")
    parser.add_argument(
        "--reference-template", default=None,
        help="gated-attention reference checkpoint ranking patches for topk (default: the dataset's reference checkpoints)",
    )
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") is None:
        raise SystemExit("Set CUDA_VISIBLE_DEVICES before running.")
    device = torch.device("cuda")
    spec = fe.SPECS[args.dataset]
    eval_config = args.eval_config or spec["eval_config"]
    cfg = load_yaml(eval_config)
    commit = subprocess.run(
        ["git", "-c", "safe.directory=*", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
    ).stdout.strip()
    if args.dataset == "nsclc":
        test_sets = {c["name"]: resolve_path(c["csv"]) for c in cfg["cohorts"]}
    else:
        test_sets = {"test": resolve_path(cfg["paths"]["test_csv"])}
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if (args.checkpoint_template or args.reference_template) and not args.seeds:
        raise SystemExit("--checkpoint-template/--reference-template require --seeds")
    for seed in args.seeds or list(spec["checkpoints"]):
        started = time.time()
        checkpoint_path = resolve_path(
            args.checkpoint_template.format(seed=seed) if args.checkpoint_template else spec["checkpoints"][seed]
        )
        seed_everything(seed)
        model, architecture = load_model(checkpoint_path, seed)
        model.to(device)
        reference, reference_path = None, None
        if args.topk:
            reference_path = resolve_path(
                args.reference_template.format(seed=seed) if args.reference_template else spec["checkpoints"][seed]
            )
            reference, reference_architecture = load_model(reference_path, seed)
            if reference_architecture != "attention":
                raise RuntimeError("--reference-template must name gated-attention checkpoints")
            reference.to(device)
        selector_seed = int(cfg["data"]["selector_seed"]) if args.dataset == "camelyon16" else seed
        payload = {
            "config": {
                "dataset": args.dataset, "eval_config": eval_config, "budget": BUDGET,
                "policies": POLICIES, "draws": args.draws, "selector_seed": selector_seed,
                "selector_rng": "stable_seed(selector_seed, draw, slide_id, 'a')",
                "limit": args.limit, "git_commit": commit, "tag": args.tag,
                "architecture": architecture, "topk": args.topk,
                "topk_reference": str(reference_path) if reference_path else None,
            },
            "seed": seed, "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": fe.sha256(checkpoint_path), "cohorts": {},
        }
        for cohort, csv_path in test_sets.items():
            print(f"[{args.dataset} s{seed}] {cohort}", flush=True)
            ds = fe.build_dataset(args.dataset, csv_path, cfg, seed)
            slides, records = evaluate_cohort(
                args.dataset, model, ds, device, selector_seed, args.draws, args.workers, args.limit,
                reference=reference, self_topk=args.topk and architecture in SELF_ATTENTION,
            )
            payload["cohorts"][cohort] = {"slides": slides, "records": records}
        payload["runtime_seconds"] = time.time() - started
        suffix = "_smoke" if args.limit is not None else ""
        destination = output_dir / f"{args.dataset}_{args.tag}_s{seed}_coverage_records{suffix}.json"
        destination.write_text(json.dumps(payload), encoding="utf-8")
        print(f"wrote {destination} ({payload['runtime_seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
