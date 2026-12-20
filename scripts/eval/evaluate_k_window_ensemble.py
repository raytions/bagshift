#!/usr/bin/env python3
"""Evaluate probability averaging over repeated budget and spatial selectors."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, roc_auc_score
from torch.utils.data import DataLoader

from bagshift.config import load_yaml, resolve_path, seed_everything
from bagshift.nsclc.data import NSCLCDataset, collate_nsclc
from bagshift.panda.data import PandaDataset, collate_panda
from bagshift.panda.model import PandaMIL
from bagshift.runtime import move_batch, write_json
from bagshift.strong_mil import build_strong_mil


def load_model(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(resolve_path(checkpoint_path), map_location="cpu", weights_only=False)
    architecture = checkpoint.get("architecture")
    model = (
        build_strong_mil(architecture, checkpoint["strong_model"])
        if architecture else PandaMIL(**checkpoint["config"]["model"])
    )
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    return model, architecture or "attention"


def coordinate_keys(coords: torch.Tensor) -> set[tuple[int, ...]]:
    return {tuple(int(value) for value in row) for row in coords.tolist()}


@torch.no_grad()
def panda_draw(model, loader, device) -> tuple[dict, dict, dict, dict]:
    probabilities = {"budget": {}, "spatial": {}}
    coordinates = {"budget": {}, "spatial": {}}
    labels, providers = {}, {}
    for batch in loader:
        cpu_coords_a, cpu_coords_b = batch["coords_a"], batch["coords_b"]
        batch = move_batch(batch, device)
        logits_a = model.encode(batch["view_a"], batch["mask_a"])[1]
        logits_b = model.encode(batch["view_b"], batch["mask_b"])[1]
        for index, slide_id in enumerate(batch["slide_id"]):
            probabilities["budget"][slide_id] = logits_a[index].softmax(-1).cpu().numpy()
            probabilities["spatial"][slide_id] = logits_b[index].softmax(-1).cpu().numpy()
            coordinates["budget"][slide_id] = coordinate_keys(cpu_coords_a[index])
            coordinates["spatial"][slide_id] = coordinate_keys(cpu_coords_b[index])
            labels[slide_id] = int(batch["label"][index])
            providers[slide_id] = int(batch["provider"][index])
    return probabilities, coordinates, labels, providers


@torch.no_grad()
def nsclc_draw(model, loader, device) -> tuple[dict, dict, dict, dict]:
    slide_probabilities = {"budget": {}, "spatial": {}}
    coordinates = {"budget": {}, "spatial": {}}
    patient_slides: dict[str, list[str]] = defaultdict(list)
    labels = {}
    for batch in loader:
        cpu_coords_a, cpu_coords_b = batch["coords_a"], batch["coords_b"]
        batch = move_batch(batch, device)
        logits_a = model.encode(batch["view_a"], batch["mask_a"])[1]
        logits_b = model.encode(batch["view_b"], batch["mask_b"])[1]
        for index, slide_id in enumerate(batch["slide_id"]):
            patient_id = batch["patient_id"][index]
            slide_probabilities["budget"][slide_id] = float(logits_a[index].softmax(-1)[1])
            slide_probabilities["spatial"][slide_id] = float(logits_b[index].softmax(-1)[1])
            coordinates["budget"][slide_id] = coordinate_keys(cpu_coords_a[index])
            coordinates["spatial"][slide_id] = coordinate_keys(cpu_coords_b[index])
            patient_slides[patient_id].append(slide_id)
            labels[patient_id] = int(batch["label"][index])
    patient_probabilities = {policy: {} for policy in ("budget", "spatial")}
    for patient_id, slide_ids in patient_slides.items():
        for policy in patient_probabilities:
            patient_probabilities[policy][patient_id] = float(np.mean([
                slide_probabilities[policy][slide_id] for slide_id in slide_ids
            ]))
    return patient_probabilities, labels, patient_slides, coordinates


def panda_metrics(labels: list[int], probabilities: np.ndarray) -> dict:
    prediction = probabilities.argmax(axis=1)
    expected = probabilities @ np.arange(probabilities.shape[1])
    return {
        "qwk": float(cohen_kappa_score(labels, prediction, weights="quadratic")),
        "balanced_accuracy": float(balanced_accuracy_score(labels, prediction)),
        "mean_expected_grade": float(expected.mean()),
    }


def nsclc_metrics(labels: list[int], probabilities: np.ndarray) -> dict:
    prediction = (probabilities >= 0.5).astype(int)
    return {
        "auroc": float(roc_auc_score(labels, probabilities)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, prediction)),
        "mean_p_lscc": float(probabilities.mean()),
    }


def panda_result_records(
    slide_ids: list[str], labels: dict, providers: dict, probabilities: np.ndarray,
    full_probabilities: np.ndarray, selected_counts: list[int], full_counts: list[int],
) -> list[dict]:
    return [
        {
            "slide_id": slide_id, "label": int(labels[slide_id]),
            "provider": int(providers[slide_id]),
            "probabilities": probabilities[index].tolist(),
            "full_probabilities": full_probabilities[index].tolist(),
            "selected_count": int(selected_counts[index]),
            "full_count": int(full_counts[index]),
            "coverage_fraction": float(selected_counts[index] / full_counts[index]),
        }
        for index, slide_id in enumerate(slide_ids)
    ]


def patient_coverage(
    patient_ids: list[str], patient_slides: dict[str, list[str]], selected: dict, full: dict
) -> tuple[list[float], list[int], list[int]]:
    fractions, selected_counts, full_counts = [], [], []
    for patient_id in patient_ids:
        slides = patient_slides[patient_id]
        per_slide = [len(selected[slide_id]) / len(full[slide_id]) for slide_id in slides]
        fractions.append(float(np.mean(per_slide)))
        selected_counts.append(sum(len(selected[slide_id]) for slide_id in slides))
        full_counts.append(sum(len(full[slide_id]) for slide_id in slides))
    return fractions, selected_counts, full_counts


def run_panda(cfg: dict, model, device, draws: int, ks: list[int]) -> dict:
    all_probabilities = {policy: [] for policy in ("budget", "spatial")}
    coordinate_draws = {policy: [] for policy in ("budget", "spatial")}
    labels = providers = None
    full_dataset = PandaDataset(
        resolve_path(cfg["paths"]["test_csv"]), resolve_path(cfg["paths"]["feature_dir"]),
        {"name": "full"}, {"name": "full"}, int(cfg["data"]["max_instances"]),
        int(cfg["seed"]), policy_draw=0,
    )
    full_loader = DataLoader(
        full_dataset, batch_size=int(cfg["batch_size"]), shuffle=False,
        num_workers=int(cfg["num_workers"]), collate_fn=collate_panda, pin_memory=True,
    )
    full_by_policy, full_coordinates, labels, providers = panda_draw(model, full_loader, device)
    slide_ids = sorted(labels)
    full_probabilities = np.stack([full_by_policy["budget"][key] for key in slide_ids])
    full_counts = [len(full_coordinates["budget"][key]) for key in slide_ids]
    for draw in range(draws):
        dataset = PandaDataset(
            resolve_path(cfg["paths"]["test_csv"]), resolve_path(cfg["paths"]["feature_dir"]),
            {"name": "random_budget", "budget": 128},
            {"name": "spatial_window", "budget": 128},
            int(cfg["data"]["max_instances"]), int(cfg["seed"]), policy_draw=draw,
        )
        loader = DataLoader(
            dataset, batch_size=int(cfg["batch_size"]), shuffle=False,
            num_workers=int(cfg["num_workers"]), collate_fn=collate_panda, pin_memory=True,
        )
        probabilities, coordinates, labels, providers = panda_draw(model, loader, device)
        slide_ids = sorted(labels)
        for policy in all_probabilities:
            all_probabilities[policy].append(np.stack([probabilities[policy][key] for key in slide_ids]))
            coordinate_draws[policy].append(coordinates[policy])
    assert labels is not None and providers is not None
    slide_ids = sorted(labels)
    y = [labels[key] for key in slide_ids]
    full_metrics = panda_metrics(y, full_probabilities)
    result = {
        "n": len(y), "full": full_metrics, "ensemble": {}, "union": {},
        "cardinality_matched_random": {},
    }
    for k in ks:
        result["ensemble"][str(k)] = {}
        for policy in all_probabilities:
            draws_array = np.stack(all_probabilities[policy][:k])
            averaged = draws_array.mean(axis=0)
            expected_draws = draws_array @ np.arange(6)
            expected_shift = averaged @ np.arange(6) - full_probabilities @ np.arange(6)
            unions = []
            union_sets = {}
            for key in slide_ids:
                union: set[tuple[int, ...]] = set()
                for coordinate_map in coordinate_draws[policy][:k]:
                    union.update(coordinate_map[key])
                unions.append(len(union))
                union_sets[key] = union
            coverage = np.asarray([
                len(union_sets[key]) / len(full_coordinates["budget"][key]) for key in slide_ids
            ])
            policy_metrics = panda_metrics(y, averaged)
            result["ensemble"][str(k)][policy] = {
                **policy_metrics,
                "qwk_degradation_from_full": float(full_metrics["qwk"] - policy_metrics["qwk"]),
                "mean_expected_grade_shift": float(expected_shift.mean()),
                "mean_absolute_expected_grade_shift": float(np.abs(expected_shift).mean()),
                "expected_grade_shift_by_reference_grade": {
                    str(grade): float(expected_shift[np.asarray(y) == grade].mean())
                    for grade in range(6)
                },
                "mean_within_slide_expected_grade_sd": float(
                    expected_draws.std(axis=0, ddof=1).mean() if k > 1 else 0.0
                ),
                "mean_unique_selected_coordinates": float(np.mean(unions)),
                "mean_coverage_fraction": float(coverage.mean()),
                "records": panda_result_records(
                    slide_ids, labels, providers, averaged, full_probabilities, unions, full_counts
                ),
            }
        union_dataset = PandaDataset(
            resolve_path(cfg["paths"]["test_csv"]), resolve_path(cfg["paths"]["feature_dir"]),
            {"name": "matched_budget_union", "budget": 128, "draws": k},
            {"name": "matched_spatial_union", "budget": 128, "draws": k},
            int(cfg["data"]["max_instances"]), int(cfg["seed"]), policy_draw=0,
        )
        union_loader = DataLoader(
            union_dataset, batch_size=int(cfg["batch_size"]), shuffle=False,
            num_workers=int(cfg["num_workers"]), collate_fn=collate_panda, pin_memory=True,
        )
        union_probabilities, union_coordinates, _, _ = panda_draw(model, union_loader, device)
        result["union"][str(k)] = {}
        for policy in ("budget", "spatial"):
            expected_sets = {}
            for key in slide_ids:
                combined: set[tuple[int, ...]] = set()
                for coordinate_map in coordinate_draws[policy][:k]:
                    combined.update(coordinate_map[key])
                expected_sets[key] = combined
                if union_coordinates[policy][key] != combined:
                    raise AssertionError(f"matched union mismatch: {policy} K={k} {key}")
            averaged = np.stack([union_probabilities[policy][key] for key in slide_ids])
            expected_shift = averaged @ np.arange(6) - full_probabilities @ np.arange(6)
            policy_metrics = panda_metrics(y, averaged)
            selected_counts = [len(union_coordinates[policy][key]) for key in slide_ids]
            coverage = np.asarray([
                len(union_coordinates[policy][key]) / len(full_coordinates["budget"][key])
                for key in slide_ids
            ])
            result["union"][str(k)][policy] = {
                **policy_metrics,
                "qwk_degradation_from_full": float(full_metrics["qwk"] - policy_metrics["qwk"]),
                "mean_expected_grade_shift": float(expected_shift.mean()),
                "mean_selected_coordinates": float(np.mean(selected_counts)),
                "mean_coverage_fraction": float(coverage.mean()),
                "records": panda_result_records(
                    slide_ids, labels, providers, averaged, full_probabilities,
                    selected_counts, full_counts,
                ),
            }
        control_dataset = PandaDataset(
            resolve_path(cfg["paths"]["test_csv"]), resolve_path(cfg["paths"]["feature_dir"]),
            {"name": "cardinality_matched_random", "budget": 128, "draws": k, "matched_view": "b"},
            {"name": "full"}, int(cfg["data"]["max_instances"]), int(cfg["seed"]), policy_draw=0,
        )
        control_loader = DataLoader(
            control_dataset, batch_size=int(cfg["batch_size"]), shuffle=False,
            num_workers=int(cfg["num_workers"]), collate_fn=collate_panda, pin_memory=True,
        )
        control_probabilities, control_coordinates, _, _ = panda_draw(model, control_loader, device)
        averaged = np.stack([control_probabilities["budget"][key] for key in slide_ids])
        selected_counts = [len(control_coordinates["budget"][key]) for key in slide_ids]
        spatial_counts = [len(union_coordinates["spatial"][key]) for key in slide_ids]
        if selected_counts != spatial_counts:
            raise AssertionError(f"cardinality control mismatch at K={k}")
        policy_metrics = panda_metrics(y, averaged)
        result["cardinality_matched_random"][str(k)] = {
            **policy_metrics,
            "qwk_degradation_from_full": float(full_metrics["qwk"] - policy_metrics["qwk"]),
            "mean_selected_coordinates": float(np.mean(selected_counts)),
            "mean_coverage_fraction": float(np.mean([
                selected_counts[index] / full_counts[index] for index in range(len(slide_ids))
            ])),
            "records": panda_result_records(
                slide_ids, labels, providers, averaged, full_probabilities,
                selected_counts, full_counts,
            ),
        }
    return result


def run_nsclc(cfg: dict, model, device, draws: int, ks: list[int]) -> dict:
    cohort = next(item for item in cfg["cohorts"] if item["name"] == "cptac_external")
    all_probabilities = {policy: [] for policy in ("budget", "spatial")}
    coordinate_draws = {policy: [] for policy in ("budget", "spatial")}
    labels = patient_slides = None
    full_dataset = NSCLCDataset(
        resolve_path(cohort["csv"]), resolve_path(cfg["paths"]["feature_root"]),
        {"name": "full"}, {"name": "full"}, int(cfg["data"]["max_instances"]),
        int(cfg["seed"]), policy_draw=0,
    )
    full_loader = DataLoader(
        full_dataset, batch_size=int(cfg["batch_size"]), shuffle=False,
        num_workers=int(cfg["num_workers"]), collate_fn=collate_nsclc, pin_memory=True,
    )
    full_by_policy, labels, patient_slides, full_coordinates = nsclc_draw(model, full_loader, device)
    patient_ids = sorted(labels)
    full_probabilities = np.asarray([full_by_policy["budget"][key] for key in patient_ids])
    for draw in range(draws):
        dataset = NSCLCDataset(
            resolve_path(cohort["csv"]), resolve_path(cfg["paths"]["feature_root"]),
            {"name": "random_budget", "budget": 128},
            {"name": "spatial_window", "budget": 128},
            int(cfg["data"]["max_instances"]), int(cfg["seed"]), policy_draw=draw,
        )
        loader = DataLoader(
            dataset, batch_size=int(cfg["batch_size"]), shuffle=False,
            num_workers=int(cfg["num_workers"]), collate_fn=collate_nsclc, pin_memory=True,
        )
        probabilities, labels, patient_slides, coordinates = nsclc_draw(model, loader, device)
        patient_ids = sorted(labels)
        for policy in all_probabilities:
            all_probabilities[policy].append(np.asarray([
                probabilities[policy][key] for key in patient_ids
            ]))
            coordinate_draws[policy].append(coordinates[policy])
    assert labels is not None and patient_slides is not None
    patient_ids = sorted(labels)
    y = [labels[key] for key in patient_ids]
    full_metrics = nsclc_metrics(y, full_probabilities)
    result = {
        "n_patients": len(y), "full": full_metrics, "ensemble": {}, "union": {},
        "cardinality_matched_random": {},
    }
    for k in ks:
        result["ensemble"][str(k)] = {}
        for policy in all_probabilities:
            draws_array = np.stack(all_probabilities[policy][:k])
            averaged = draws_array.mean(axis=0)
            probability_shift = averaged - full_probabilities
            labels_array = np.asarray(y)
            margin_shift = (2 * labels_array - 1) * probability_shift
            policy_metrics = nsclc_metrics(y, averaged)
            selected_sets = {}
            for slide_id in full_coordinates["budget"]:
                combined: set[tuple[int, ...]] = set()
                for coordinate_map in coordinate_draws[policy][:k]:
                    combined.update(coordinate_map[slide_id])
                selected_sets[slide_id] = combined
            coverage, selected_counts, full_counts = patient_coverage(
                patient_ids, patient_slides, selected_sets, full_coordinates["budget"]
            )
            result["ensemble"][str(k)][policy] = {
                **policy_metrics,
                "auroc_degradation_from_full": float(
                    full_metrics["auroc"] - policy_metrics["auroc"]
                ),
                "balanced_accuracy_degradation_from_full": float(
                    full_metrics["balanced_accuracy"] - policy_metrics["balanced_accuracy"]
                ),
                "true_class_margin_shift_by_reference_class": {
                    "LUAD": float(margin_shift[labels_array == 0].mean()),
                    "LSCC": float(margin_shift[labels_array == 1].mean()),
                },
                "mean_within_patient_probability_sd": float(
                    draws_array.std(axis=0, ddof=1).mean() if k > 1 else 0.0
                ),
                "mean_coverage_fraction": float(np.mean(coverage)),
                "patient_records": [
                    {
                        "patient_id": patient_id, "label": int(labels[patient_id]),
                        "probability": float(averaged[index]),
                        "full_probability": float(full_probabilities[index]),
                        "selected_count": int(selected_counts[index]),
                        "full_count": int(full_counts[index]),
                        "coverage_fraction": float(coverage[index]),
                    }
                    for index, patient_id in enumerate(patient_ids)
                ],
            }
        union_dataset = NSCLCDataset(
            resolve_path(cohort["csv"]), resolve_path(cfg["paths"]["feature_root"]),
            {"name": "matched_budget_union", "budget": 128, "draws": k},
            {"name": "matched_spatial_union", "budget": 128, "draws": k},
            int(cfg["data"]["max_instances"]), int(cfg["seed"]), policy_draw=0,
        )
        union_loader = DataLoader(
            union_dataset, batch_size=int(cfg["batch_size"]), shuffle=False,
            num_workers=int(cfg["num_workers"]), collate_fn=collate_nsclc, pin_memory=True,
        )
        union_probabilities, _, _, union_coordinates = nsclc_draw(model, union_loader, device)
        result["union"][str(k)] = {}
        for policy in ("budget", "spatial"):
            for slide_id in full_coordinates["budget"]:
                combined: set[tuple[int, ...]] = set()
                for coordinate_map in coordinate_draws[policy][:k]:
                    combined.update(coordinate_map[slide_id])
                if union_coordinates[policy][slide_id] != combined:
                    raise AssertionError(f"matched union mismatch: {policy} K={k} {slide_id}")
            averaged = np.asarray([union_probabilities[policy][key] for key in patient_ids])
            probability_shift = averaged - full_probabilities
            margin_shift = (2 * labels_array - 1) * probability_shift
            policy_metrics = nsclc_metrics(y, averaged)
            coverage, selected_counts, full_counts = patient_coverage(
                patient_ids, patient_slides, union_coordinates[policy], full_coordinates["budget"]
            )
            result["union"][str(k)][policy] = {
                **policy_metrics,
                "auroc_degradation_from_full": float(full_metrics["auroc"] - policy_metrics["auroc"]),
                "balanced_accuracy_degradation_from_full": float(
                    full_metrics["balanced_accuracy"] - policy_metrics["balanced_accuracy"]
                ),
                "true_class_margin_shift_by_reference_class": {
                    "LUAD": float(margin_shift[labels_array == 0].mean()),
                    "LSCC": float(margin_shift[labels_array == 1].mean()),
                },
                "mean_coverage_fraction": float(np.mean(coverage)),
                "patient_records": [
                    {
                        "patient_id": patient_id, "label": int(labels[patient_id]),
                        "probability": float(averaged[index]),
                        "full_probability": float(full_probabilities[index]),
                        "selected_count": int(selected_counts[index]),
                        "full_count": int(full_counts[index]),
                        "coverage_fraction": float(coverage[index]),
                    }
                    for index, patient_id in enumerate(patient_ids)
                ],
            }
        control_dataset = NSCLCDataset(
            resolve_path(cohort["csv"]), resolve_path(cfg["paths"]["feature_root"]),
            {"name": "cardinality_matched_random", "budget": 128, "draws": k, "matched_view": "b"},
            {"name": "full"}, int(cfg["data"]["max_instances"]), int(cfg["seed"]), policy_draw=0,
        )
        control_loader = DataLoader(
            control_dataset, batch_size=int(cfg["batch_size"]), shuffle=False,
            num_workers=int(cfg["num_workers"]), collate_fn=collate_nsclc, pin_memory=True,
        )
        control_probabilities, _, _, control_coordinates = nsclc_draw(model, control_loader, device)
        averaged = np.asarray([control_probabilities["budget"][key] for key in patient_ids])
        coverage, selected_counts, full_counts = patient_coverage(
            patient_ids, patient_slides, control_coordinates["budget"], full_coordinates["budget"]
        )
        spatial_coverage, spatial_counts, _ = patient_coverage(
            patient_ids, patient_slides, union_coordinates["spatial"], full_coordinates["budget"]
        )
        if selected_counts != spatial_counts:
            raise AssertionError(f"cardinality control mismatch at K={k}")
        policy_metrics = nsclc_metrics(y, averaged)
        result["cardinality_matched_random"][str(k)] = {
            **policy_metrics,
            "auroc_degradation_from_full": float(full_metrics["auroc"] - policy_metrics["auroc"]),
            "balanced_accuracy_degradation_from_full": float(
                full_metrics["balanced_accuracy"] - policy_metrics["balanced_accuracy"]
            ),
            "mean_coverage_fraction": float(np.mean(coverage)),
            "patient_records": [
                {
                    "patient_id": patient_id, "label": int(labels[patient_id]),
                    "probability": float(averaged[index]),
                    "full_probability": float(full_probabilities[index]),
                    "selected_count": int(selected_counts[index]),
                    "full_count": int(full_counts[index]),
                    "coverage_fraction": float(coverage[index]),
                }
                for index, patient_id in enumerate(patient_ids)
            ],
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("panda", "nsclc"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=20)
    parser.add_argument("--ks", type=int, nargs="+", default=(1, 2, 5, 10, 20))
    args = parser.parse_args()
    if max(args.ks) > args.draws:
        raise ValueError("all K values must be <= draws")
    cfg = load_yaml(args.config)
    seed_everything(int(cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, architecture = load_model(args.checkpoint, device)
    result = {
        "task": args.task,
        "config": str(args.config),
        "checkpoint": str(args.checkpoint),
        "architecture": architecture,
        "seed": int(cfg["seed"]),
        "draws": args.draws,
        "ks": args.ks,
        "selector_pair": {
            "budget": {"name": "random_budget", "budget": 128},
            "spatial": {"name": "spatial_window", "budget": 128},
        },
        "reservoir_rule": "fixed per slide across selector draws; only selector seed changes",
        "aggregation": "average class probabilities over the first K selector draws",
        "union_control": "union the exact patches used by the first K probability-average draws, then run one MIL forward pass",
        "cardinality_control": "sample a random view with exactly the spatial-union patch count for each case",
        "results": run_panda(cfg, model, device, args.draws, args.ks)
        if args.task == "panda" else run_nsclc(cfg, model, device, args.draws, args.ks),
    }
    write_json(resolve_path(args.output), result)
    print(resolve_path(args.output))


if __name__ == "__main__":
    main()
