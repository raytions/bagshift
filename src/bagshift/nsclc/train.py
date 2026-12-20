from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from bagshift.config import load_yaml, resolve_path, seed_everything
from bagshift.nsclc.data import NSCLCDataset, collate_nsclc
from bagshift.panda.model import PandaLoss, PandaMIL
from bagshift.runtime import move_batch


def make_dataset(cfg: dict, split: str, policy_a: dict, policy_b: dict) -> NSCLCDataset:
    return NSCLCDataset(
        resolve_path(cfg["paths"][f"{split}_csv"]),
        resolve_path(cfg["paths"]["feature_root"]),
        policy_a,
        policy_b,
        int(cfg["data"]["max_instances"]),
        int(cfg["seed"]),
    )


def class_weights(csv_path: Path) -> torch.Tensor:
    counts = pd.read_csv(csv_path).label.value_counts().reindex(range(2), fill_value=1).sort_index()
    weights = torch.tensor((counts.sum() / counts).pow(0.5).values, dtype=torch.float32)
    return weights / weights.mean()


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, grad_clip=5.0):
    training = optimizer is not None
    model.train(training)
    totals, labels, probabilities, predictions, seen = {}, [], [], [], 0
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
        probs = output["logits_a"].softmax(-1)[:, 1]
        labels.extend(batch["label"].cpu().tolist())
        probabilities.extend(probs.detach().cpu().tolist())
        predictions.extend(output["logits_a"].argmax(-1).detach().cpu().tolist())
        seen += batch_size
    return {
        **{key: value / max(1, seen) for key, value in totals.items()},
        "accuracy": accuracy_score(labels, predictions),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro"),
        "auroc": roc_auc_score(labels, probabilities),
    }


def train(config_path: str | Path) -> Path:
    cfg = load_yaml(config_path)
    seed_everything(int(cfg["seed"]))
    device = torch.device(cfg["train"]["device"])
    train_set = make_dataset(cfg, "train", cfg["policy"]["view_a"], cfg["policy"]["view_b"])
    val_set = make_dataset(cfg, "val", {"name": "full"}, {"name": "full"})
    loader_args = {
        "batch_size": int(cfg["train"]["batch_size"]),
        "num_workers": int(cfg["train"]["num_workers"]),
        "collate_fn": collate_nsclc,
        "pin_memory": True,
    }
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, **loader_args)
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
        if val_metrics["auroc"] > best:
            best = val_metrics["auroc"]
            torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch, "val": val_metrics}, best_path)
    return best_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/nsclc/nsclc_attention.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(train(args.config))


if __name__ == "__main__":
    main()
