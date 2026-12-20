from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from bagshift.config import load_yaml, resolve_path, seed_everything
from bagshift.data import pad_bags
from bagshift.nsclc.data import NSCLCDataset, collate_nsclc
from bagshift.panda.model import PandaMIL
from bagshift.runtime import move_batch, write_json
from bagshift.strong_mil import build_strong_mil


def metrics(labels: list[int], probabilities: list[float]) -> dict:
    predictions = [int(value >= 0.5) for value in probabilities]
    return {
        "n": len(labels),
        "accuracy": accuracy_score(labels, predictions),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro"),
        "auroc": roc_auc_score(labels, probabilities),
    }


@torch.no_grad()
def evaluate_policy(
    model, loader, device, top_drop: float | None = None, include_records: bool = False
) -> dict:
    labels, probabilities, patients, slide_ids = [], [], [], []
    model.eval()
    for batch in loader:
        batch = move_batch(batch, device)
        _, logits, attention = model.encode(batch["view_a"], batch["mask_a"])
        if top_drop is not None:
            reduced = []
            for index in range(len(logits)):
                count = int(batch["mask_a"][index].sum())
                keep = max(1, count - math.ceil(count * top_drop))
                selected = torch.argsort(attention[index, :count])[:keep].sort().values
                reduced.append(batch["view_a"][index, selected])
            bags, masks = pad_bags(reduced)
            _, logits, _ = model.encode(bags.to(device), masks.to(device))
        labels.extend(batch["label"].cpu().tolist())
        probabilities.extend(logits.softmax(-1)[:, 1].cpu().tolist())
        patients.extend(batch["patient_id"])
        slide_ids.extend(batch["slide_id"])
    result = {"slide": metrics(labels, probabilities)}
    patient_rows = {}
    for label, probability, patient in zip(labels, probabilities, patients):
        row = patient_rows.setdefault(patient, {"labels": [], "probabilities": []})
        row["labels"].append(label)
        row["probabilities"].append(probability)
    patient_labels, patient_probabilities = [], []
    for patient, row in patient_rows.items():
        if len(set(row["labels"])) != 1:
            raise ValueError(f"Conflicting labels for patient {patient}")
        patient_labels.append(row["labels"][0])
        patient_probabilities.append(float(np.mean(row["probabilities"])))
    result["patient"] = metrics(patient_labels, patient_probabilities)
    if include_records:
        result["slide_records"] = [
            {
                "slide_id": str(slide_id), "patient_id": str(patient),
                "label": int(label), "probability": float(probability),
            }
            for slide_id, patient, label, probability in zip(
                slide_ids, patients, labels, probabilities, strict=True
            )
        ]
        result["patient_records"] = [
            {
                "patient_id": str(patient),
                "label": int(row["labels"][0]),
                "probability": float(np.mean(row["probabilities"])),
            }
            for patient, row in patient_rows.items()
        ]
    return result


def evaluate(
    config_path: str | Path, checkpoint_path: str | Path,
    output: str | Path | None = None, include_records: bool = False,
    seed_override: int | None = None,
    policy_draw_override: int | None = None,
) -> Path:
    cfg = load_yaml(config_path)
    if seed_override is not None:
        cfg["seed"] = int(seed_override)
    seed_everything(int(cfg["seed"]))
    checkpoint = torch.load(resolve_path(checkpoint_path), map_location="cpu", weights_only=False)
    architecture = checkpoint.get("architecture")
    model = (
        build_strong_mil(architecture, checkpoint["strong_model"])
        if architecture else PandaMIL(**checkpoint["config"]["model"])
    )
    model.load_state_dict(checkpoint["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    results = {"checkpoint": str(resolve_path(checkpoint_path)), "architecture": architecture or "attention", "cohorts": {}}
    for cohort in cfg["cohorts"]:
        cohort_results = {}
        for spec in cfg["policies"]:
            name = spec["name"]
            top_drop = float(spec["drop_fraction"]) if name == "top_attention_drop" else None
            dataset_spec = {"name": "full"} if top_drop is not None else spec
            dataset = NSCLCDataset(
                resolve_path(cohort["csv"]), resolve_path(cfg["paths"]["feature_root"]),
                dataset_spec, dataset_spec, int(cfg["data"]["max_instances"]), int(cfg["seed"]),
                policy_draw=policy_draw_override,
            )
            loader = DataLoader(
                dataset, batch_size=int(cfg["batch_size"]), shuffle=False,
                num_workers=int(cfg["num_workers"]), collate_fn=collate_nsclc, pin_memory=True,
            )
            key = name
            for field in ("keep_fraction", "budget", "drop_fraction"):
                if field in spec:
                    key += f"_{spec[field]}"
            cohort_results[key] = evaluate_policy(
                model, loader, device, top_drop, include_records=include_records
            )
        results["cohorts"][cohort["name"]] = cohort_results
    destination = resolve_path(output or cfg["output"])
    write_json(destination, results)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/nsclc/nsclc_eval.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--records", action="store_true", help="include slide and patient predictions")
    parser.add_argument("--seed", type=int, default=None, help="override selector seed")
    parser.add_argument(
        "--policy-draw", type=int, default=None,
        help="vary the selector draw while holding the reference-pool seed fixed",
    )
    args = parser.parse_args()
    print(evaluate(
        args.config,
        args.checkpoint,
        args.output,
        include_records=args.records,
        seed_override=args.seed,
        policy_draw_override=args.policy_draw,
    ))


if __name__ == "__main__":
    main()
