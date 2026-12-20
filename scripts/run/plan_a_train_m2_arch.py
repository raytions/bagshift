#!/usr/bin/env python3
"""Train cross-architecture M2 (dyn-512 -> full) TransMIL and DSMIL models.

Strictly mirrors scripts/run/medima_arch.py (Round 6 protocol):
  - Same configs, splits, class weights, StrongMILLoss, AdamW(lr=1e-4, wd=1e-4),
    grad_clip=5.0, AMP disabled for TransMIL, enabled for DSMIL.
  - 5 seeds: [3407, 2027, 17, 101, 911], 20 epochs.
  - Per-epoch dynamic random 512-patch sampling on training bags (exact match to
    CamelyonDataset random_budget=512 with stable_seed(seed, epoch, slide_id, "full")).
  - Full-bag validation every epoch.
  - Checkpoint selection (epochs 5..19): maximize round(val_auroc, 8), then
    minimize val total loss, ties broken by earliest epoch.
"""

from __future__ import annotations

import argparse
import os
import io
import random
import time
from pathlib import Path

import h5py
import pandas as pd
import torch

from bagshift.config import load_yaml, seed_everything
from bagshift.policies import stable_seed
from bagshift.strong_mil import StrongMILLoss, build_strong_mil
from bagshift.train_strong import class_weights, run_epoch

MAIN_REPO = Path(os.environ.get("BAGSHIFT_REPO_ROOT", str(Path(__file__).resolve().parents[2])))
DEFAULT_CKPT_DIR = Path(
    os.environ.get("BAGSHIFT_ARTIFACT_ROOT", str(MAIN_REPO / "artifacts")) + "/plan_a/m2_calibration/checkpoints"
)
DEFAULT_LOG_DIR = Path(
    os.environ.get("BAGSHIFT_ARTIFACT_ROOT", str(MAIN_REPO / "artifacts")) + "/plan_a/m2_calibration/train_logs"
)
SEEDS = [3407, 2027, 17, 101, 911]


def resolve_data_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (MAIN_REPO / path).resolve()


def load_bags(cfg: dict, split: str) -> list[dict]:
    csv_path = resolve_data_path(cfg["paths"][f"{split}_csv"])
    feat_dir = resolve_data_path(cfg["paths"]["feature_dir"])
    items = []
    for row in pd.read_csv(csv_path, dtype={"slide_id": str}).itertuples():
        h5_path = feat_dir / f"{row.slide_id}.h5"
        with h5py.File(io.BytesIO(h5_path.read_bytes()), "r") as f:
            x = torch.from_numpy(f["features"][:]).float().cuda()[None]
            assert x.size(1) <= int(cfg["data"]["max_instances"])
        items.append(
            dict(
                slide_id=str(row.slide_id),
                view_a=x,
                mask_a=torch.ones(x.shape[:2], device="cuda", dtype=torch.bool),
                label=torch.tensor([int(row.label)], device="cuda"),
            )
        )
    return items


def sample_dyn_epoch(
    train_data: list[dict], seed: int, epoch: int, budget: int
) -> list[dict]:
    sampled = []
    for item in train_data:
        x = item["view_a"]
        n = x.size(1)
        if n > budget:
            rng = random.Random(stable_seed(seed, epoch, item["slide_id"], "full"))
            idx = torch.tensor(sorted(rng.sample(range(n), budget)), device=x.device, dtype=torch.long)
            v = x[:, idx]
            m = torch.ones(v.shape[:2], device=x.device, dtype=torch.bool)
        else:
            v = x
            m = item["mask_a"]
        sampled.append(dict(view_a=v, mask_a=m, label=item["label"]))
    return sampled


def train_one(
    cfg: dict,
    train_data: list[dict],
    val_data: list[dict],
    seed: int,
    budget: int,
    ckpt_path: Path,
    log_path: Path,
    split_tag: str,
) -> None:
    t0 = time.perf_counter()
    seed_everything(seed)
    arch = cfg["architecture"]
    model = build_strong_mil(arch, cfg["strong_model"]).cuda()
    criterion = StrongMILLoss(
        arch,
        cfg["strong_loss"],
        class_weights(resolve_data_path(cfg["paths"]["train_csv"]), 2),
    ).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=arch != "transmil")
    best = None
    history = []
    val_batches = [dict(view_a=d["view_a"], mask_a=d["mask_a"], label=d["label"]) for d in val_data]

    for epoch in range(20):
        epoch_data = sample_dyn_epoch(train_data, seed, epoch, budget)
        order = torch.randperm(len(epoch_data))
        run_epoch(
            model,
            [epoch_data[i] for i in order],
            criterion,
            "camelyon",
            torch.device("cuda"),
            arch,
            opt,
            scaler,
            5.0,
        )
        with torch.no_grad():
            val = run_epoch(model, val_batches, criterion, "camelyon", torch.device("cuda"), arch)
        history.append(val)
        key = (round(val["auroc"], 8), -val["total"])
        if epoch >= 5 and (best is None or key > best):
            best = key
            torch.save(
                dict(
                    model=model.state_dict(),
                    epoch=epoch,
                    seed=seed,
                    val=val,
                    architecture=arch,
                    split=split_tag,
                    train_arm=f"cap{budget}_dyn",
                    train_budget=budget,
                ),
                ckpt_path,
            )
    pd.DataFrame(history).to_csv(log_path, index=True)
    dt = time.perf_counter() - t0
    print(
        f"[DONE] {ckpt_path.stem} best_auroc={best[0]:.4f} best_loss={-best[1]:.4f} time={dt:.1f}s",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", required=True, help="Split ids: 16 and/or 0 1 2 3 4")
    parser.add_argument("--archs", nargs="+", default=["transmil", "dsmil"])
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--budget", type=int, default=512)
    parser.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    args = parser.parse_args()

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)

    for split in args.splits:
        name = "camelyon16" if split == "16" else f"camelyon17_loco{split}"
        # Load bags once per split (identical across transmil and dsmil)
        cfg0 = load_yaml(MAIN_REPO / f"configs/{name[:10]}/{name}_{args.archs[0]}.yaml")
        print(f"[LOAD] {name} train & val bags to CUDA...", flush=True)
        train_data = load_bags(cfg0, "train")
        val_data = load_bags(cfg0, "val")
        print(f"[LOAD] {name}: train={len(train_data)} val={len(val_data)}", flush=True)
        for arch in args.archs:
            cfg = load_yaml(MAIN_REPO / f"configs/{name[:10]}/{name}_{arch}.yaml")
            for seed in args.seeds:
                stem = f"{name}_{arch}_dyn{args.budget}_{seed}"
                ckpt_path = args.ckpt_dir / f"{stem}.pt"
                log_path = args.log_dir / f"{stem}.csv"
                if ckpt_path.exists() and log_path.exists() and len(pd.read_csv(log_path)) == 20:
                    print(f"[SKIP] {stem} already complete", flush=True)
                    continue
                train_one(cfg, train_data, val_data, seed, args.budget, ckpt_path, log_path, split)
        del train_data, val_data
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
