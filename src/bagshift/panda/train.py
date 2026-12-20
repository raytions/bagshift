from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score
from torch.utils.data import DataLoader

from bagshift.config import load_yaml, resolve_path, seed_everything
from bagshift.panda.data import PandaDataset, collate_panda
from bagshift.panda.model import PandaLoss, PandaMIL
from bagshift.runtime import move_batch


def make_dataset(cfg: dict, split: str, policy_a: dict, policy_b: dict) -> PandaDataset:
    return PandaDataset(
        resolve_path(cfg["paths"][f"{split}_csv"]),
        resolve_path(cfg["paths"]["feature_dir"]),
        policy_a,
        policy_b,
        int(cfg["data"]["max_instances"]),
        int(cfg["seed"]),
    )


def class_weights(csv_path: Path) -> torch.Tensor:
    counts = pd.read_csv(csv_path).label.value_counts().reindex(range(6), fill_value=1).sort_index()
    weights = torch.tensor((counts.sum() / counts).pow(0.5).values, dtype=torch.float32)
    return weights / weights.mean()


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, grad_clip=5.0):
    training = optimizer is not None
    model.train(training)
    totals, labels, predictions, seen = {}, [], [], 0
    for batch in loader:
        batch = move_batch(batch, device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=scaler is not None):
            output = model(batch, float(criterion.config.get("grl_scale", 1.0)))
            losses = criterion(output, batch)
        if training:
            scaler.scale(losses["total"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        batch_size = len(batch["label"])
        for key, value in losses.items():
            totals[key] = totals.get(key, 0.0) + float(value.detach()) * batch_size
        labels.extend(batch["label"].cpu().tolist())
        predictions.extend(output["logits_a"].argmax(-1).detach().cpu().tolist())
        seen += batch_size
    return {
        **{key: value / max(1, seen) for key, value in totals.items()},
        "accuracy": accuracy_score(labels, predictions),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "qwk": cohen_kappa_score(labels, predictions, weights="quadratic"),
    }


def train(config_path: str | Path) -> Path:
    cfg = load_yaml(config_path)
    seed_everything(int(cfg["seed"]))
    device = torch.device(cfg["train"]["device"])
    started_at = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    train_set = make_dataset(cfg, "train", cfg["policy"]["view_a"], cfg["policy"]["view_b"])
    val_set = make_dataset(cfg, "val", {"name": "full"}, {"name": "full"})
    train_loader = DataLoader(
        train_set, batch_size=int(cfg["train"]["batch_size"]), shuffle=True,
        num_workers=int(cfg["train"]["num_workers"]), collate_fn=collate_panda,
        pin_memory=True, persistent_workers=False,
    )
    val_loader = DataLoader(
        val_set, batch_size=int(cfg["train"]["batch_size"]), shuffle=False,
        num_workers=int(cfg["train"]["num_workers"]), collate_fn=collate_panda,
        pin_memory=True, persistent_workers=False,
    )
    model = PandaMIL(**cfg["model"]).to(device)
    criterion = PandaLoss(cfg["loss"], class_weights(resolve_path(cfg["paths"]["train_csv"]))).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(cfg["train"]["learning_rate"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    checkpoint_dir = resolve_path(cfg["output"]["checkpoint_dir"])
    log_dir = resolve_path(cfg["output"]["log_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    history_path = log_dir / "history.jsonl"
    history_path.unlink(missing_ok=True)
    best, best_path = float("-inf"), checkpoint_dir / "best.pt"
    for epoch in range(int(cfg["train"]["epochs"])):
        train_set.set_epoch(epoch)
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer, scaler)
        with torch.no_grad():
            val_metrics = run_epoch(model, val_loader, criterion, device)
        record = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        logging.info("epoch=%d train=%s val=%s", epoch, train_metrics, val_metrics)
        if val_metrics["qwk"] > best:
            best = val_metrics["qwk"]
            torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch, "val": val_metrics}, best_path)
    runtime = {
        "wall_seconds": time.perf_counter() - started_at,
        "epochs": int(cfg["train"]["epochs"]),
        "batch_size": int(cfg["train"]["batch_size"]),
        "student_views_per_step": 2,
        "teacher_views_per_step": 0,
        "device": str(device),
    }
    if device.type == "cuda":
        runtime.update({
            "peak_memory_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
            "peak_memory_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20,
        })
    (log_dir / "runtime.json").write_text(json.dumps(runtime, indent=2) + "\n", encoding="utf-8")
    return best_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/panda/panda_attention.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(train(args.config))


if __name__ == "__main__":
    main()
