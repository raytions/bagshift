from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from bagshift.config import load_yaml, resolve_path, seed_everything
from bagshift.nsclc.data import (
    NSCLCDataset,
    build_tss_environment_map,
    collate_nsclc,
)
from bagshift.nsclc.train import class_weights
from bagshift.panda.model import PandaMIL
from bagshift.runtime import move_batch
from bagshift.v2 import BagShiftV2Loss, ModelEMA, encode_policy_views


def metrics(labels: list[int], probabilities: list[float]) -> dict[str, float]:
    predictions = [int(value >= 0.5) for value in probabilities]
    return {
        "accuracy": accuracy_score(labels, predictions),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro"),
        "auroc": roc_auc_score(labels, probabilities),
    }


def run_train_epoch(model, teacher, loader, criterion, policy_names, device, optimizer, scaler, grad_clip):
    model.train()
    teacher.model.eval()
    totals, labels, probabilities, seen = {}, [], [], 0
    amp_enabled = device.type == "cuda"
    for batch in loader:
        batch = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            student = encode_policy_views(model, batch, ["full", *policy_names])
            with torch.no_grad():
                _, teacher_logits, _ = teacher.model.encode(batch["view_full"], batch["mask_full"])
            losses = criterion(student, teacher_logits, batch, policy_names)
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
    labels, probabilities = [], []
    for batch in loader:
        batch = move_batch(batch, device)
        _, logits, _ = model.encode(batch["view_a"], batch["mask_a"])
        labels.extend(batch["label"].cpu().tolist())
        probabilities.extend(logits.softmax(-1)[:, 1].cpu().tolist())
    return metrics(labels, probabilities)


def train(
    config_path: str | Path,
    seed_override: int | None = None,
    output_suffix: str | None = None,
) -> Path:
    cfg = load_yaml(config_path)
    if seed_override is not None:
        cfg["seed"] = int(seed_override)
    if output_suffix:
        suffix = str(output_suffix)
        cfg["output"]["checkpoint_dir"] = str(cfg["output"]["checkpoint_dir"]) + suffix
        cfg["output"]["log_dir"] = str(cfg["output"]["log_dir"]) + suffix
    seed_everything(int(cfg["seed"]))
    device = torch.device(cfg["train"]["device"])
    started_at = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    views = cfg["policy"]["views"]
    if "full" not in views:
        raise ValueError("policy.views must contain full")
    policy_names = [name for name in views if name != "full"]
    train_csv = resolve_path(cfg["paths"]["train_csv"])
    environment_map = build_tss_environment_map(
        train_csv, int(cfg["environment"].get("num_groups", 4))
    )
    common = dict(
        feature_root=resolve_path(cfg["paths"]["feature_root"]),
        policy_a={"name": "full"}, policy_b={"name": "full"},
        max_instances=int(cfg["data"]["max_instances"]), seed=int(cfg["seed"]),
    )
    train_set = NSCLCDataset(
        train_csv, **common, policy_views=views, environment_map=environment_map
    )
    val_set = NSCLCDataset(resolve_path(cfg["paths"]["val_csv"]), **common)
    loader_args = dict(
        batch_size=int(cfg["train"]["batch_size"]),
        num_workers=int(cfg["train"]["num_workers"]), collate_fn=collate_nsclc,
        pin_memory=device.type == "cuda",
    )
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, **loader_args)
    model = PandaMIL(**cfg["model"]).to(device)
    teacher = ModelEMA(model, float(cfg["loss"].get("ema_decay", 0.99)))
    criterion = BagShiftV2Loss(cfg["loss"], class_weights(train_csv)).to(device)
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
        train_metrics = run_train_epoch(
            model, teacher, train_loader, criterion, policy_names, device, optimizer, scaler,
            float(cfg["train"].get("grad_clip_norm", 5.0)),
        )
        val_metrics = run_clean_epoch(teacher.model, val_loader, device)
        record = {"epoch": epoch, "train": train_metrics, "val_ema": val_metrics}
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        logging.info("epoch=%d train=%s val_ema=%s", epoch, train_metrics, val_metrics)
        if val_metrics["auroc"] > best:
            best = val_metrics["auroc"]
            torch.save(
                {"model": teacher.model.state_dict(), "student_model": model.state_dict(),
                 "config": cfg, "epoch": epoch, "val": val_metrics,
                 "policy_names": policy_names, "environment_map": environment_map,
                 "checkpoint_model": "ema_teacher"},
                best_path,
            )
    runtime = {
        "wall_seconds": time.perf_counter() - started_at,
        "epochs": int(cfg["train"]["epochs"]),
        "batch_size": int(cfg["train"]["batch_size"]),
        "student_views_per_step": 1 + len(policy_names),
        "teacher_views_per_step": 1,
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
    parser.add_argument("--config", default="configs/nsclc/nsclc_v2.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-suffix", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(train(args.config, seed_override=args.seed, output_suffix=args.output_suffix))


if __name__ == "__main__":
    main()
