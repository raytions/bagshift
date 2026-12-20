from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from torch.utils.data import DataLoader

from bagshift.camelyon.data import CamelyonDataset, collate_camelyon
from bagshift.config import load_yaml, resolve_path, seed_everything
from bagshift.panda.model import PandaMIL
from bagshift.runtime import move_batch, write_json


def metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    predictions = probabilities >= 0.5
    return {
        "auroc": float(roc_auc_score(labels, probabilities)),
        "auprc": float(average_precision_score(labels, probabilities)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
    }


@torch.no_grad()
def predict(model, loader, device) -> dict[str, dict]:
    output = {}
    model.eval()
    for batch in loader:
        moved = move_batch(batch, device)
        probability = model.encode(moved["view_a"], moved["mask_a"])[1].softmax(-1)[:, 1].cpu().numpy()
        for index, slide_id in enumerate(batch["slide_id"]):
            output[slide_id] = {
                "label": int(batch["label"][index]),
                "stage": batch["stage"][index],
                "probability": float(probability[index]),
                "coordinates": [tuple(map(int, row)) for row in batch["coords_a"][index].tolist()],
                "tumor": batch["tumor_a"][index].tolist(),
                "annotation_available": bool(batch["annotation_available"][index]),
                "reference_count": int(batch["reference_count"][index]),
            }
    return output


def loader_for(cfg: dict, spec: dict, draw: int | None) -> DataLoader:
    dataset = CamelyonDataset(
        resolve_path(cfg["paths"]["test_csv"]),
        resolve_path(cfg["paths"]["feature_dir"]),
        spec,
        spec,
        int(cfg["data"]["max_instances"]),
        int(cfg["data"]["selector_seed"]),
        int(cfg["data"]["reference_seed"]),
        policy_draw=draw,
        include_tumor_metadata=True,
    )
    return DataLoader(
        dataset,
        batch_size=int(cfg["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["num_workers"]),
        collate_fn=collate_camelyon,
        pin_memory=torch.cuda.is_available(),
    )


def records(
    ids: list[str],
    labels: np.ndarray,
    stages: list[str],
    probabilities: np.ndarray,
    selected: list[int],
    reference: list[int],
) -> list[dict]:
    return [
        {
            "slide_id": slide_id,
            "label": int(labels[index]),
            "stage": stages[index],
            "probability": float(probabilities[index]),
            "selected_count": int(selected[index]),
            "reference_count": int(reference[index]),
            "coverage_fraction": float(selected[index] / reference[index]),
        }
        for index, slide_id in enumerate(ids)
    ]


def run(config_path: Path, checkpoint_path: Path, draws: int, ks: list[int], output: Path) -> Path:
    cfg = load_yaml(config_path)
    seed_everything(int(cfg["seed"]))
    checkpoint = torch.load(resolve_path(checkpoint_path), map_location="cpu", weights_only=False)
    model = PandaMIL(**checkpoint["config"]["model"])
    model.load_state_dict(checkpoint["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    full = predict(model, loader_for(cfg, {"name": "full"}, 0), device)
    ids = sorted(full)
    labels = np.asarray([full[key]["label"] for key in ids])
    stages = [full[key]["stage"] for key in ids]
    full_probability = np.asarray([full[key]["probability"] for key in ids])
    reference_counts = [len(full[key]["coordinates"]) for key in ids]
    spatial_draws, coordinate_draws = [], []
    for draw in range(draws):
        result = predict(
            model,
            loader_for(cfg, {"name": "spatial_window", "budget": 128}, draw),
            device,
        )
        spatial_draws.append(np.asarray([result[key]["probability"] for key in ids]))
        coordinate_draws.append({key: set(result[key]["coordinates"]) for key in ids})
    output_data = {
        "seed": int(cfg["seed"]),
        "selector_seed": int(cfg["data"]["selector_seed"]),
        "draws": draws,
        "full": metrics(labels, full_probability),
        "prediction_average": {},
        "union_before_mil": {},
        "cardinality_matched_random": {},
    }
    for k in ks:
        averaged = np.stack(spatial_draws[:k]).mean(axis=0)
        selected_sets = {
            key: set().union(*(coordinate_draws[draw][key] for draw in range(k)))
            for key in ids
        }
        selected_counts = [len(selected_sets[key]) for key in ids]
        output_data["prediction_average"][str(k)] = {
            **metrics(labels, averaged),
            "mean_selected_count": float(np.mean(selected_counts)),
            "mean_coverage_fraction": float(np.mean(np.asarray(selected_counts) / np.asarray(reference_counts))),
            "records": records(ids, labels, stages, averaged, selected_counts, reference_counts),
        }
        union = predict(
            model,
            loader_for(cfg, {"name": "matched_spatial_union", "budget": 128, "draws": k}, 0),
            device,
        )
        for key in ids:
            if set(union[key]["coordinates"]) != selected_sets[key]:
                raise AssertionError(f"Spatial union mismatch for K={k}, slide={key}")
        union_probability = np.asarray([union[key]["probability"] for key in ids])
        output_data["union_before_mil"][str(k)] = {
            **metrics(labels, union_probability),
            "mean_selected_count": float(np.mean(selected_counts)),
            "mean_coverage_fraction": float(np.mean(np.asarray(selected_counts) / np.asarray(reference_counts))),
            "records": records(ids, labels, stages, union_probability, selected_counts, reference_counts),
        }
        control = predict(
            model,
            loader_for(cfg, {"name": "cardinality_matched_random", "budget": 128, "draws": k}, 0),
            device,
        )
        control_counts = [len(control[key]["coordinates"]) for key in ids]
        if control_counts != selected_counts:
            raise AssertionError(f"Cardinality control mismatch for K={k}")
        control_probability = np.asarray([control[key]["probability"] for key in ids])
        output_data["cardinality_matched_random"][str(k)] = {
            **metrics(labels, control_probability),
            "mean_selected_count": float(np.mean(control_counts)),
            "mean_coverage_fraction": float(np.mean(np.asarray(control_counts) / np.asarray(reference_counts))),
            "records": records(ids, labels, stages, control_probability, control_counts, reference_counts),
        }
    write_json(resolve_path(output), output_data)
    return resolve_path(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=20)
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 2, 5, 10, 20])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.config, args.checkpoint, args.draws, args.ks, args.output))


if __name__ == "__main__":
    main()
