from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score
from torch.utils.data import DataLoader

from bagshift.config import load_yaml, resolve_path, seed_everything
from bagshift.data import pad_bags
from bagshift.panda.data import PandaDataset, collate_panda
from bagshift.panda.model import PandaMIL
from bagshift.runtime import move_batch, write_json
from bagshift.strong_mil import build_strong_mil


@torch.no_grad()
def evaluate_policy(
    model, loader, device, top_drop: float | None = None, include_records: bool = False
) -> dict:
    labels, predictions, probabilities, providers, slide_ids = [], [], [], [], []
    model.eval()
    for batch in loader:
        batch = move_batch(batch, device)
        embedding, logits, attention = model.encode(batch["view_a"], batch["mask_a"])
        if top_drop is not None:
            reduced = []
            for index in range(len(logits)):
                count = int(batch["mask_a"][index].sum())
                keep = max(1, count - math.ceil(count * top_drop))
                selected = torch.argsort(attention[index, :count])[:keep].sort().values
                reduced.append(batch["view_a"][index, selected])
            bags, masks = pad_bags(reduced)
            _, logits, _ = model.encode(bags.to(device), masks.to(device))
        batch_probabilities = logits.softmax(-1).cpu()
        labels.extend(batch["label"].cpu().tolist())
        predictions.extend(batch_probabilities.argmax(-1).tolist())
        probabilities.extend(batch_probabilities.tolist())
        providers.extend(batch["provider"].cpu().tolist())
        slide_ids.extend(batch["slide_id"])
    result = {
        "n": len(labels),
        "accuracy": accuracy_score(labels, predictions),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro"),
        "qwk": cohen_kappa_score(labels, predictions, weights="quadratic"),
    }
    for provider, name in [(0, "karolinska"), (1, "radboud")]:
        indices = [i for i, value in enumerate(providers) if value == provider]
        y_true = [labels[i] for i in indices]
        y_pred = [predictions[i] for i in indices]
        result[name] = {
            "n": len(indices),
            "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
            "qwk": cohen_kappa_score(y_true, y_pred, weights="quadratic"),
        }
    if include_records:
        provider_names = {0: "karolinska", 1: "radboud"}
        result["records"] = [
            {
                "slide_id": str(slide_id),
                "label": int(label),
                "prediction": int(prediction),
                "probabilities": probability,
                "provider": provider_names[int(provider)],
            }
            for slide_id, label, prediction, probability, provider in zip(
                slide_ids, labels, predictions, probabilities, providers, strict=True
            )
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
    results = {"checkpoint": str(resolve_path(checkpoint_path)), "architecture": architecture or "attention", "policies": {}}
    for spec in cfg["policies"]:
        name = spec["name"]
        top_drop = float(spec["drop_fraction"]) if name == "top_attention_drop" else None
        dataset_spec = {"name": "full"} if top_drop is not None else spec
        dataset = PandaDataset(
            resolve_path(cfg["paths"]["test_csv"]), resolve_path(cfg["paths"]["feature_dir"]),
            dataset_spec, dataset_spec, int(cfg["data"]["max_instances"]), int(cfg["seed"]),
            policy_draw=policy_draw_override,
        )
        loader = DataLoader(
            dataset, batch_size=int(cfg["batch_size"]), shuffle=False,
            num_workers=int(cfg["num_workers"]), collate_fn=collate_panda, pin_memory=True,
        )
        key = name
        for field in ("keep_fraction", "budget", "drop_fraction"):
            if field in spec:
                key += f"_{spec[field]}"
        results["policies"][key] = evaluate_policy(
            model, loader, device, top_drop, include_records=include_records
        )
    destination = resolve_path(output or cfg["output"])
    write_json(destination, results)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/panda/panda_eval.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--records", action="store_true", help="include per-slide predictions")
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
