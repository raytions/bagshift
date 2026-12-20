from __future__ import annotations

import argparse
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, roc_auc_score
from torch.utils.data import DataLoader

from bagshift.camelyon.data import CamelyonDataset, collate_camelyon
from bagshift.config import load_yaml, resolve_path, seed_everything
from bagshift.panda.model import PandaMIL
from bagshift.runtime import move_batch, write_json


def binary_metrics(labels: list[int], probabilities: list[float]) -> dict[str, float]:
    predictions = [int(value >= 0.5) for value in probabilities]
    return {
        "accuracy": accuracy_score(labels, predictions),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "auroc": roc_auc_score(labels, probabilities),
        "auprc": average_precision_score(labels, probabilities),
    }


@torch.no_grad()
def evaluate_policy(model, loader, device, include_records: bool) -> dict:
    labels, probabilities, records = [], [], []
    model.eval()
    for batch in loader:
        cpu_labels = batch["label"].tolist()
        moved = move_batch(batch, device)
        _, logits, _ = model.encode(moved["view_a"], moved["mask_a"])
        positive = logits.softmax(-1)[:, 1].cpu().tolist()
        labels.extend(cpu_labels)
        probabilities.extend(positive)
        if include_records:
            for index, (label, probability) in enumerate(zip(cpu_labels, positive, strict=True)):
                selected_tumor = batch["tumor_a"][index].numpy()
                reference_tumor = batch["reference_tumor"][index].numpy()
                records.append({
                    "slide_id": batch["slide_id"][index],
                    "label": int(label),
                    "stage": batch["stage"][index],
                    "probability": float(probability),
                    "prediction": int(probability >= 0.5),
                    "annotation_available": bool(batch["annotation_available"][index]),
                    "selected_count": int(len(selected_tumor)),
                    "reference_count": int(len(reference_tumor)),
                    "original_count": int(batch["original_count"][index]),
                    "selected_tumor_patches": int((selected_tumor > 0).sum()),
                    "reference_tumor_patches": int((reference_tumor > 0).sum()),
                    "selected_tumor_fraction_sum": float(selected_tumor.sum()),
                    "reference_tumor_fraction_sum": float(reference_tumor.sum()),
                })
    result = {"n": len(labels), **binary_metrics(labels, probabilities)}
    if include_records:
        result["records"] = records
    return result


def evaluate(
    config_path: str | Path,
    checkpoint_path: str | Path,
    output: str | Path,
    include_records: bool = True,
    seed_override: int | None = None,
    policy_draw: int | None = None,
) -> Path:
    cfg = load_yaml(config_path)
    checkpoint = torch.load(resolve_path(checkpoint_path), map_location="cpu", weights_only=False)
    if seed_override is not None:
        cfg["seed"] = int(seed_override)
    seed_everything(int(cfg["seed"]))
    model = PandaMIL(**checkpoint["config"]["model"])
    model.load_state_dict(checkpoint["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    results = {
        "checkpoint": str(resolve_path(checkpoint_path)),
        "seed": int(cfg["seed"]),
        "selector_seed": int(cfg["data"]["selector_seed"]),
        "policy_draw": policy_draw,
        "policies": {},
    }
    for spec in cfg["policies"]:
        dataset = CamelyonDataset(
            resolve_path(cfg["paths"]["test_csv"]),
            resolve_path(cfg["paths"]["feature_dir"]),
            spec,
            spec,
            int(cfg["data"]["max_instances"]),
            int(cfg["data"]["selector_seed"]),
            int(cfg["data"]["reference_seed"]),
            policy_draw=policy_draw,
            include_tumor_metadata=True,
        )
        loader = DataLoader(
            dataset,
            batch_size=int(cfg["batch_size"]),
            shuffle=False,
            num_workers=int(cfg["num_workers"]),
            collate_fn=collate_camelyon,
            pin_memory=device.type == "cuda",
        )
        key = spec["name"]
        for field in ("keep_fraction", "budget", "draws", "components"):
            if field in spec:
                key += f"_{spec[field]}"
        results["policies"][key] = evaluate_policy(model, loader, device, include_records)
    destination = resolve_path(output)
    write_json(destination, results)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--policy-draw", type=int, default=None)
    parser.add_argument("--no-records", action="store_true")
    args = parser.parse_args()
    print(evaluate(
        args.config,
        args.checkpoint,
        args.output,
        include_records=not args.no_records,
        seed_override=args.seed,
        policy_draw=args.policy_draw,
    ))


if __name__ == "__main__":
    main()
