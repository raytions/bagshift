from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from bagshift.camelyon.data import CamelyonDataset, collate_camelyon
from bagshift.config import load_yaml, resolve_path, seed_everything
from bagshift.nsclc.data import NSCLCDataset, collate_nsclc
from bagshift.panda.data import PandaDataset, collate_panda
from bagshift.runtime import move_batch
from bagshift.strong_mil import StrongMILLoss, build_strong_mil


def class_weights(csv_path: Path, num_classes: int) -> torch.Tensor:
    counts = pd.read_csv(csv_path).label.value_counts().reindex(range(num_classes), fill_value=1).sort_index()
    weights = torch.tensor((counts.sum() / counts).pow(0.5).values, dtype=torch.float32)
    return weights / weights.mean()


def make_dataset(cfg: dict, split: str):
    policy = {"name": "full"}
    policy_views = cfg.get("policy", {}).get("views") if split == "train" else None
    if cfg["benchmark"] == "panda":
        return PandaDataset(
            resolve_path(cfg["paths"][f"{split}_csv"]), resolve_path(cfg["paths"]["feature_dir"]),
            policy, policy, int(cfg["data"]["max_instances"]), int(cfg["seed"]),
            policy_views=policy_views,
        ), collate_panda
    if cfg["benchmark"] == "nsclc":
        return NSCLCDataset(
            resolve_path(cfg["paths"][f"{split}_csv"]), resolve_path(cfg["paths"]["feature_root"]),
            policy, policy, int(cfg["data"]["max_instances"]), int(cfg["seed"]),
            policy_views=policy_views,
        ), collate_nsclc
    if cfg["benchmark"] == "camelyon":
        # Same reference bags and seeds as bagshift.camelyon.train.make_dataset.
        return CamelyonDataset(
            resolve_path(cfg["paths"][f"{split}_csv"]), resolve_path(cfg["paths"]["feature_dir"]),
            policy, policy, int(cfg["data"]["max_instances"]), int(cfg["seed"]),
            int(cfg["data"]["reference_seed"]), policy_views=policy_views,
        ), collate_camelyon
    raise ValueError(f"Unknown benchmark: {cfg['benchmark']}")


def calculate_metrics(benchmark: str, labels: list[int], probabilities: list[list[float]]) -> dict:
    probability = torch.tensor(probabilities)
    predictions = probability.argmax(dim=1).tolist()
    result = {
        "accuracy": accuracy_score(labels, predictions),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro"),
    }
    if benchmark == "panda":
        result["qwk"] = cohen_kappa_score(labels, predictions, weights="quadratic")
    else:
        result["auroc"] = roc_auc_score(labels, probability[:, 1].tolist())
    return result


def combine_policy_losses(
    losses: dict[str, dict[str, torch.Tensor]], clean_weight: float,
    mean_policy_weight: float, worst_policy_weight: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Combine reference, average-policy, and per-case worst-policy supervision."""
    if "full" not in losses or len(losses) < 2:
        raise ValueError("Policy supervision requires full and at least one restricted view")
    policy_names = [name for name in losses if name != "full"]
    clean = losses["full"]["total"]
    mean_policy = torch.stack([losses[name]["total"] for name in policy_names]).mean()
    policy_per_sample = torch.stack(
        [losses[name]["per_sample_total"] for name in policy_names], dim=1
    )
    worst_policy = policy_per_sample.max(dim=1).values.mean()
    return {
        "total": (
            clean_weight * clean
            + mean_policy_weight * mean_policy
            + worst_policy_weight * worst_policy
        ),
        "clean": clean,
        "mean_policy": mean_policy,
        "worst_policy": worst_policy,
    }


def run_epoch(
    model, loader, criterion, benchmark, device, architecture, optimizer=None, scaler=None,
    grad_clip=5.0, policy_names: list[str] | None = None,
    clean_weight: float = 1.0, mean_policy_weight: float = 0.5,
    worst_policy_weight: float = 0.0,
):
    training = optimizer is not None
    model.train(training)
    totals, labels, probabilities, seen = {}, [], [], 0
    amp_enabled = training and device.type == "cuda" and architecture != "transmil"
    for batch in loader:
        batch = move_batch(batch, device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            if training and policy_names:
                outputs = {
                    name: model.forward_bag(
                        batch[f"view_{name}"], batch[f"mask_{name}"], batch["label"]
                    )
                    for name in ["full", *policy_names]
                }
                view_losses = {
                    name: criterion(output, batch["label"])
                    for name, output in outputs.items()
                }
                losses = combine_policy_losses(
                    view_losses, clean_weight, mean_policy_weight, worst_policy_weight
                )
                output = outputs["full"]
            else:
                output = model.forward_bag(batch["view_a"], batch["mask_a"], batch["label"])
                losses = criterion(output, batch["label"])
        if training:
            scaler.scale(losses["total"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        batch_size = len(batch["label"])
        for key, value in losses.items():
            if value.ndim != 0:
                continue
            totals[key] = totals.get(key, 0.0) + float(value.detach()) * batch_size
        labels.extend(batch["label"].cpu().tolist())
        probabilities.extend(output["logits"].softmax(-1).detach().cpu().tolist())
        seen += batch_size
    return {
        **{key: value / max(1, seen) for key, value in totals.items()},
        **calculate_metrics(benchmark, labels, probabilities),
    }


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
    architecture = cfg["architecture"]
    views = cfg.get("policy", {}).get("views")
    if views is not None and "full" not in views:
        raise ValueError("policy.views must contain full")
    policy_names = [name for name in views if name != "full"] if views else None
    supervision = cfg.get("policy_supervision", {})
    train_set, collate = make_dataset(cfg, "train")
    val_set, _ = make_dataset(cfg, "val")
    loader_args = dict(
        batch_size=int(cfg["train"]["batch_size"]),
        num_workers=int(cfg["train"]["num_workers"]), collate_fn=collate,
        pin_memory=device.type == "cuda", persistent_workers=False,
    )
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, **loader_args)
    model = build_strong_mil(architecture, cfg["strong_model"]).to(device)
    train_csv = resolve_path(cfg["paths"]["train_csv"])
    criterion = StrongMILLoss(
        architecture, cfg["strong_loss"], class_weights(train_csv, int(cfg["strong_model"]["num_classes"])),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(cfg["train"]["learning_rate"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and architecture != "transmil")
    checkpoint_dir = resolve_path(cfg["output"]["checkpoint_dir"])
    log_dir = resolve_path(cfg["output"]["log_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    history_path = log_dir / "history.jsonl"
    history_path.unlink(missing_ok=True)
    selection_metric = "qwk" if cfg["benchmark"] == "panda" else "auroc"
    best, best_path = float("-inf"), checkpoint_dir / "best.pt"
    for epoch in range(int(cfg["train"]["epochs"])):
        train_set.set_epoch(epoch)
        train_metrics = run_epoch(
            model, train_loader, criterion, cfg["benchmark"], device, architecture,
            optimizer, scaler, float(cfg["train"].get("grad_clip_norm", 5.0)),
            policy_names=policy_names,
            clean_weight=float(supervision.get("clean_weight", 1.0)),
            mean_policy_weight=float(supervision.get("mean_policy_weight", 0.5)),
            worst_policy_weight=float(supervision.get("worst_policy_weight", 0.0)),
        )
        with torch.no_grad():
            val_metrics = run_epoch(model, val_loader, criterion, cfg["benchmark"], device, architecture)
        record = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        logging.info("epoch=%d train=%s val=%s", epoch, train_metrics, val_metrics)
        if val_metrics[selection_metric] > best:
            best = val_metrics[selection_metric]
            torch.save(
                {"model": model.state_dict(), "config": cfg, "architecture": architecture,
                 "strong_model": cfg["strong_model"], "epoch": epoch, "val": val_metrics,
                 "policy_names": policy_names, "checkpoint_model": "student"},
                best_path,
            )
    runtime = {
        "wall_seconds": time.perf_counter() - started_at,
        "epochs": int(cfg["train"]["epochs"]),
        "batch_size": int(cfg["train"]["batch_size"]),
        "student_views_per_step": 1 + len(policy_names or []),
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
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-suffix", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(train(args.config, seed_override=args.seed, output_suffix=args.output_suffix))


if __name__ == "__main__":
    main()
