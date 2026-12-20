from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, roc_auc_score
from torch.utils.data import DataLoader

from bagshift.camelyon.data import CamelyonDataset, collate_camelyon
from bagshift.config import load_yaml, resolve_path, seed_everything
from bagshift.panda.model import PandaMIL
from bagshift.runtime import move_batch
from bagshift.instance_masking import InstanceMasking, load_initial_weights
from bagshift.v2 import BagShiftV2Loss, ModelEMA, encode_policy_views


def metrics(labels: list[int], probabilities: list[float]) -> dict[str, float]:
    predictions = [int(value >= 0.5) for value in probabilities]
    return {
        "accuracy": accuracy_score(labels, predictions),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "auroc": roc_auc_score(labels, probabilities),
        "auprc": average_precision_score(labels, probabilities),
    }


def class_weights(csv_path: Path) -> torch.Tensor:
    counts = pd.read_csv(csv_path).label.value_counts().reindex([0, 1], fill_value=1).sort_index()
    weights = torch.tensor((counts.sum() / counts).pow(0.5).values, dtype=torch.float32)
    return weights / weights.mean()


def make_dataset(cfg: dict, split: str, policy_views: dict | None = None) -> CamelyonDataset:
    return CamelyonDataset(
        resolve_path(cfg["paths"][f"{split}_csv"]),
        resolve_path(cfg["paths"]["feature_dir"]),
        {"name": "full"},
        {"name": "full"},
        int(cfg["data"]["max_instances"]),
        int(cfg["seed"]),
        int(cfg["data"]["reference_seed"]),
        policy_views=policy_views,
    )


def run_train_epoch(model, teacher, loader, criterion, policy_names, device, optimizer, scaler, grad_clip, masking=None):
    model.train()
    teacher.model.eval()
    totals, labels, probabilities, seen = {}, [], [], 0
    skip = {"view_a", "mask_a", "view_b", "mask_b"}
    for batch in loader:
        batch = move_batch({k: v for k, v in batch.items() if k not in skip}, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            with torch.no_grad():
                teacher_embedding, teacher_logits, teacher_attention = teacher.model.encode(
                    batch["view_full"], batch["mask_full"]
                )
            if masking is not None:
                batch["mask_full"] = masking.mask(model, batch, teacher_attention)
            student = encode_policy_views(model, batch, ["full", *policy_names])
            losses = criterion(student, teacher_logits, batch, policy_names)
            if masking is not None:
                losses = masking.add_consistency(losses, student["full"]["embedding"], teacher_embedding)
        scaler.scale(losses["total"]).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        teacher.update(model)
        batch_size = len(batch["label"])
        for key, value in losses.items():
            totals[key] = totals.get(key, 0.0) + float(value.detach()) * batch_size
        labels.extend(batch["label"].cpu().tolist())
        probabilities.extend(student["full"]["logits"].softmax(-1)[:, 1].detach().cpu().tolist())
        seen += batch_size
    return {**{key: value / seen for key, value in totals.items()}, **metrics(labels, probabilities)}


@torch.no_grad()
def run_clean_epoch(model, loader, device):
    model.eval()
    labels, probabilities, total_loss, seen = [], [], 0.0, 0
    for batch in loader:
        batch = move_batch({"view_a": batch["view_a"], "mask_a": batch["mask_a"], "label": batch["label"]}, device)
        _, logits, _ = model.encode(batch["view_a"], batch["mask_a"])
        total_loss += float(F.cross_entropy(logits, batch["label"], reduction="sum").item())
        seen += len(batch["label"])
        labels.extend(batch["label"].cpu().tolist())
        probabilities.extend(logits.softmax(-1)[:, 1].cpu().tolist())
    return {"loss": total_loss / max(seen, 1), **metrics(labels, probabilities)}


def train(config_path: str | Path, seed_override: int | None = None, output_suffix: str | None = None) -> Path:
    cfg = load_yaml(config_path)
    if seed_override is not None:
        cfg["seed"] = int(seed_override)
    if output_suffix:
        cfg["output"]["checkpoint_dir"] += str(output_suffix)
        cfg["output"]["log_dir"] += str(output_suffix)
    seed_everything(int(cfg["seed"]))
    device = torch.device(cfg["train"]["device"])
    started = time.perf_counter()
    views = cfg["policy"]["views"]
    policy_names = [name for name in views if name != "full"]
    train_set = make_dataset(cfg, "train", views)
    val_set = make_dataset(cfg, "val")
    num_workers = 0 if os.environ.get("BAGSHIFT_CACHE_MEMORY") == "1" else int(cfg["train"]["num_workers"])
    loader_args = {
        "batch_size": int(cfg["train"]["batch_size"]),
        "num_workers": num_workers,
        "collate_fn": collate_camelyon,
        "pin_memory": device.type == "cuda" and num_workers > 0,
        "persistent_workers": False,
    }
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, **loader_args)
    model = PandaMIL(**cfg["model"]).to(device)
    teacher = ModelEMA(model, float(cfg["loss"].get("ema_decay", 0.99)))
    masking_cfg = cfg.get("instance_masking")
    masking = InstanceMasking({**masking_cfg, "seed": int(cfg["seed"])}) if masking_cfg else None
    if masking_cfg:
        load_initial_weights(model, teacher, masking_cfg, int(cfg["seed"]))
        masking.attach(model)
    criterion = BagShiftV2Loss(cfg["loss"], class_weights(resolve_path(cfg["paths"]["train_csv"]))).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["train"]["learning_rate"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    checkpoint_dir = resolve_path(cfg["output"]["checkpoint_dir"])
    log_dir = resolve_path(cfg["output"]["log_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    history_path = log_dir / "history.jsonl"
    history_path.unlink(missing_ok=True)
    selection_metric = str(cfg["train"].get("selection_metric", "auroc"))
    min_epoch = int(cfg["train"].get("min_epoch", 0))
    best_key: tuple[float, ...] | None = None
    best_path = checkpoint_dir / "best.pt"
    for epoch in range(int(cfg["train"]["epochs"])):
        train_set.set_epoch(epoch)
        train_metrics = run_train_epoch(
            model, teacher, train_loader, criterion, policy_names, device, optimizer, scaler,
            float(cfg["train"].get("grad_clip_norm", 5.0)), masking,
        )
        val_metrics = run_clean_epoch(teacher.model, val_loader, device)
        record = {"epoch": epoch, "train": train_metrics, "val_ema": val_metrics}
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        logging.info("epoch=%d train=%s val=%s", epoch, train_metrics, val_metrics)
        if selection_metric == "auroc":
            key: tuple[float, ...] = (val_metrics["auroc"],)
        elif selection_metric == "auroc_then_loss":
            key = (round(val_metrics["auroc"], 8), -val_metrics["loss"])
        elif selection_metric == "val_loss":
            key = (-val_metrics["loss"], val_metrics["auroc"])
        else:
            raise ValueError(f"Unknown selection_metric: {selection_metric}")
        eligible = epoch >= min_epoch
        if eligible and (best_key is None or key > best_key):
            best_key = key
            torch.save({
                "model": teacher.model.state_dict(),
                "student_model": model.state_dict(),
                "config": cfg,
                "epoch": epoch,
                "val": val_metrics,
                "policy_names": policy_names,
                "checkpoint_model": "ema_teacher",
                "selection_metric": selection_metric,
            }, best_path)
    runtime = {
        "wall_seconds": time.perf_counter() - started,
        "epochs": int(cfg["train"]["epochs"]),
        "batch_size": int(cfg["train"]["batch_size"]),
        "student_views_per_step": 1 + len(policy_names),
        "device": str(device),
    }
    (log_dir / "runtime.json").write_text(json.dumps(runtime, indent=2) + "\n")
    return best_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-suffix", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(train(args.config, args.seed, args.output_suffix))


if __name__ == "__main__":
    main()

