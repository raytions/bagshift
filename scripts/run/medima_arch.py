"""One CUDA process per split. Run with PYTHONPATH=src:scripts/eval and split 16 or 0..4."""

import io
import sys
from pathlib import Path

import h5py
import pandas as pd
import torch

from bagshift.train_strong import (
    build_strong_mil,
    class_weights,
    load_yaml,
    resolve_path,
    run_epoch,
    seed_everything,
    StrongMILLoss,
)

ROOT = Path("artifacts/results/medima_arch")
SEEDS = [3407, 2027, 17, 101, 911]


def bags(cfg, split):
    for row in pd.read_csv(resolve_path(cfg["paths"][split + "_csv"])).itertuples():
        path = resolve_path(cfg["paths"]["feature_dir"]) / (row.slide_id + ".h5")
        with h5py.File(io.BytesIO(path.read_bytes())) as f:
            x = torch.from_numpy(f["features"][:]).float().cuda()[None]
            assert x.size(1) <= cfg["data"]["max_instances"]
            if split == "test":
                yield row, x, torch.from_numpy(f["coords"][:]).long(), int(f.attrs["level0_span"])
            else:
                yield dict(
                    view_a=x,
                    mask_a=torch.ones(x.shape[:2], device="cuda", dtype=torch.bool),
                    label=torch.tensor([row.label], device="cuda"),
                )


def train(cfg, train_data, val_data, seed, path):
    seed_everything(seed)
    arch = cfg["architecture"]
    model = build_strong_mil(arch, cfg["strong_model"]).cuda()
    criterion = StrongMILLoss(
        arch, cfg["strong_loss"], class_weights(resolve_path(cfg["paths"]["train_csv"]), 2)
    ).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=arch != "transmil")
    best = None
    history = []
    for epoch in range(20):
        run_epoch(
            model,
            [train_data[i] for i in torch.randperm(len(train_data))],
            criterion,
            "camelyon",
            torch.device("cuda"),
            arch,
            opt,
            scaler,
            5.0,
        )
        with torch.no_grad():
            val = run_epoch(model, val_data, criterion, "camelyon", torch.device("cuda"), arch)
        history.append(val)
        print(path, epoch, val, flush=True)
        key = round(val["auroc"], 8), -val["total"]
        if epoch >= 5 and (best is None or key > best):
            best = key
            torch.save(
                dict(model=model.state_dict(), epoch=epoch, seed=seed, val=val), path.with_suffix(".pt")
            )
    pd.DataFrame(history).to_csv(path.with_suffix(".csv"))


def main(split):
    ROOT.mkdir(parents=True, exist_ok=True)
    name = "camelyon16" if split == "16" else "camelyon17_loco" + split
    for arch in ["transmil", "dsmil"]:
        cfg = load_yaml(f"configs/{name[:10]}/{name}_{arch}.yaml")
        if arch == "transmil":
            train_data, val_data = [list(bags(cfg, part)) for part in ("train", "val")]
        for seed in SEEDS:
            path = ROOT / f"{name}_{arch}_{seed}"
            if not path.with_suffix(".csv").exists():
                train(cfg, train_data, val_data, seed, path)


if __name__ == "__main__":
    main(sys.argv[1])
