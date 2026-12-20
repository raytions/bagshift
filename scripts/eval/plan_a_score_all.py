#!/usr/bin/env python3
"""Score validation and test splits for ABMIL, TransMIL, and DSMIL across training arms.

Records exact unclipped binary logits, probabilities, DSMIL dual-stream readouts
(bag_only and official_dsmil_avg = 0.5*(bag_logit + max_instance_logit)),
attention entropy H(alpha) and normalized entropy, and bag sizes for both
development validation and held-out test splits.

Run one split per process (16 or 0..4) for fast parallel GPU execution.
"""

from __future__ import annotations

import argparse
import os
import io
import math
import random
import time
from pathlib import Path

import h5py
import pandas as pd
import torch
import torch.nn.functional as F
from einops import rearrange, reduce

from bagshift.config import load_yaml
from bagshift.panda.data import select_instances
from bagshift.panda.model import PandaMIL
from bagshift.policies import stable_seed
from bagshift.strong_mil import build_strong_mil

MAIN_REPO = Path(os.environ.get("BAGSHIFT_REPO_ROOT", str(Path(__file__).resolve().parents[2])))
DEFAULT_DYN_CKPT_DIR = (
    Path(os.environ.get("BAGSHIFT_ARTIFACT_ROOT", str(MAIN_REPO / "artifacts")))
    / "plan_a/m2_calibration/checkpoints"
)
DEFAULT_OUT_DIR = (
    Path(os.environ.get("BAGSHIFT_ARTIFACT_ROOT", str(MAIN_REPO / "artifacts/results")))
    / "plan_a/m2_calibration/predictions"
)
SEEDS = [3407, 2027, 17, 101, 911]
DRAWS = 10
SELECTOR_SEED = 2718


def resolve_data_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (MAIN_REPO / path).resolve()


def random_index(n: int, k: int, seed: int, draw: int, slide_id: str, tag: str) -> torch.Tensor:
    rng = random.Random(stable_seed(seed, draw, slide_id, tag))
    return torch.tensor(sorted(rng.sample(range(n), k)), dtype=torch.long)


def shannon_entropy(weights: torch.Tensor) -> float:
    w = weights.float().clamp_min(1e-12)
    return float(-(w * w.log()).sum().item())


def transmil_forward_with_entropy(
    model: torch.nn.Module, bag: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, float, float]:
    """Run TransMIL forward pass and extract layer-2 CLS-to-landmark attention entropy."""
    patches, side = model._square_tokens(bag, mask)
    patches = model.projector(patches)
    class_token = model.class_token.expand(len(patches), -1, -1)
    tokens = model.layer1(torch.cat([class_token, patches], dim=1))
    if model.position is not None:
        tokens = model.position(tokens, side)

    # Extract layer2 CLS-to-landmark attention weights (attention_1[:, :, 0, :])
    attn_mod = model.layer2.attention
    normed = model.layer2.norm(tokens)
    orig_count = normed.shape[1]
    landmarks = attn_mod.num_landmarks
    rem = orig_count % landmarks
    padded = F.pad(normed, (0, 0, 0, landmarks - rem), value=0) if rem else normed
    q, k, _ = attn_mod.to_qkv(padded).chunk(3, dim=-1)
    q = rearrange(q, "b n (h d) -> b h n d", h=attn_mod.heads) * attn_mod.scale
    k = rearrange(k, "b n (h d) -> b h n d", h=attn_mod.heads)
    group_size = math.ceil(orig_count / landmarks)
    k_lm = reduce(k, "... (n l) d -> ... n d", "sum", l=group_size) / group_size
    cls_sim = torch.einsum("bhd,bhld->bhl", q[:, :, 0, :], k_lm)
    cls_attn = cls_sim.softmax(dim=-1)  # [1, H, L]
    w = cls_attn.float().clamp_min(1e-12)
    h_val = float((-(w * w.log()).sum(dim=-1)).mean().item())
    h_norm = h_val / math.log(landmarks)

    tokens = model.layer2(tokens)
    representation = model.norm(tokens)[:, 0]
    logits = model.classifier(representation)
    return logits, h_val, h_norm


def load_abmil_models(split: str, train_arm: str, device: torch.device) -> dict[int, tuple[torch.nn.Module, int]]:
    ckpt_root = MAIN_REPO / "artifacts/checkpoints"
    if split == "16":
        patterns = {
            "full": "c16_valloss_reference_s{seed}/best.pt",
            "cap512_dyn": "c16_valloss_cap512_dyn_s{seed}/best.pt",
            "cap2048_dyn": "c16_valloss_cap2048_dyn_s{seed}/best.pt",
            "cap512": "round6_cap512_s{seed}/best.pt",
            "cap128": "round6_cap128_s{seed}/best.pt",
        }
    else:
        c = split
        patterns = {
            "full": f"camelyon17_loco{c}_reference_s{{seed}}/best.pt",
            "cap512_dyn": f"frontend_c17_loco{c}_cap512_dyn_s{{seed}}/best.pt",
            "cap2048_dyn": f"frontend_c17_loco{c}_cap2048_dyn_s{{seed}}/best.pt",
            "cap512": f"frontend_c17_loco{c}_cap512_s{{seed}}/best.pt",
            "cap128": f"frontend_c17_loco{c}_cap128_s{{seed}}/best.pt",
        }
    models = {}
    for seed in SEEDS:
        path = ckpt_root / patterns[train_arm].format(seed=seed)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = PandaMIL(**ckpt["config"]["model"])
        model.load_state_dict(ckpt["model"])
        models[seed] = (model.eval().to(device), int(ckpt.get("epoch", -1)))
    return models


def load_strong_models(
    split: str, arch: str, train_arm: str, dyn_ckpt_dir: Path, device: torch.device
) -> dict[int, tuple[torch.nn.Module, int]]:
    name = "camelyon16" if split == "16" else f"camelyon17_loco{split}"
    cfg = load_yaml(MAIN_REPO / f"configs/{name[:10]}/{name}_{arch}.yaml")
    models = {}
    for seed in SEEDS:
        if train_arm == "full":
            path = MAIN_REPO / f"artifacts/results/medima_arch/{name}_{arch}_{seed}.pt"
        elif train_arm == "cap512_dyn":
            path = dyn_ckpt_dir / f"{name}_{arch}_dyn512_{seed}.pt"
        else:
            raise ValueError(f"Unsupported train_arm={train_arm} for {arch}")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = build_strong_mil(arch, cfg["strong_model"])
        model.load_state_dict(ckpt["model"])
        models[seed] = (model.eval().to(device), int(ckpt.get("epoch", -1)))
    return models


def build_slide_views(
    x_gpu: torch.Tensor, coords: torch.Tensor, sid: str
) -> dict[tuple[str, int], torch.Tensor]:
    """Precompute shared view indices (full, 10x cap512, 10x kcenter512) once per slide."""
    n = x_gpu.size(1)
    views: dict[tuple[str, int], torch.Tensor] = {("full", -1): x_gpu}
    keep = min(n, 512)
    for d in range(DRAWS):
        idx_r = random_index(n, keep, SELECTOR_SEED, d, sid, "infer_cap512").to(x_gpu.device)
        views[("cap512", d)] = x_gpu[:, idx_r]
        idx_k = select_instances(
            x_gpu[0],
            coords,
            {"name": "feature_kcenter", "budget": keep},
            stable_seed(SELECTOR_SEED, d, sid, "mit_kcenter512"),
            return_indices=True,
        )[2].to(x_gpu.device)
        views[("kcenter512", d)] = x_gpu[:, idx_k]
    return views


@torch.inference_mode()
def score_split(split: str, dyn_ckpt_dir: Path, out_dir: Path) -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda")
    name = "camelyon16" if split == "16" else f"camelyon17_loco{split}"
    dataset = "CAMELYON16" if split == "16" else "CAMELYON17"
    fold_center = -1 if split == "16" else int(split)
    cfg = load_yaml(MAIN_REPO / f"configs/{name[:10]}/{name}_transmil.yaml")
    feat_dir = resolve_data_path(cfg["paths"]["feature_dir"])

    # Load all models for this split into GPU memory
    model_specs: list[tuple[str, str, list[str]]] = [
        ("abmil", "full", ["full", "cap512", "kcenter512"]),
        ("abmil", "cap512_dyn", ["full", "cap512"]),
        ("abmil", "cap2048_dyn", ["full"]),
        ("abmil", "cap512", ["full"]),
        ("abmil", "cap128", ["full"]),
        ("transmil", "full", ["full", "cap512", "kcenter512"]),
        ("transmil", "cap512_dyn", ["full", "cap512"]),
        ("dsmil", "full", ["full", "cap512", "kcenter512"]),
        ("dsmil", "cap512_dyn", ["full", "cap512"]),
    ]
    loaded: dict[tuple[str, str], dict[int, tuple[torch.nn.Module, int]]] = {}
    for arch, arm, _ in model_specs:
        if arch == "abmil":
            loaded[(arch, arm)] = load_abmil_models(split, arm, device)
        else:
            loaded[(arch, arm)] = load_strong_models(split, arch, arm, dyn_ckpt_dir, device)

    checked_transmil_exact = False

    for part in ("val", "test"):
        csv_path = resolve_data_path(cfg["paths"][f"{part}_csv"])
        meta_df = pd.read_csv(csv_path, dtype={"slide_id": str})
        rows = []
        for idx_row, row in enumerate(meta_df.itertuples()):
            sid = str(row.slide_id)
            h5_path = feat_dir / f"{sid}.h5"
            with h5py.File(io.BytesIO(h5_path.read_bytes()), "r") as f:
                x_gpu = torch.from_numpy(f["features"][:]).float().to(device)[None]
                coords = torch.from_numpy(f["coords"][:]).long()
            ref_n = int(x_gpu.size(1))
            views = build_slide_views(x_gpu, coords, sid)

            base_meta = {
                "dataset": dataset,
                "split": part,
                "fold_center": fold_center,
                "center": int(getattr(row, "center", -1)),
                "slide_id": sid,
                "patient": str(getattr(row, "patient", sid)),
                "label": int(row.label),
                "stage": str(getattr(row, "stage", "unknown")),
                "reference_count": ref_n,
            }

            for arch, arm, policies in model_specs:
                models = loaded[(arch, arm)]
                for pol in policies:
                    draw_list = [-1] if pol == "full" else list(range(DRAWS))
                    for d in draw_list:
                        v = views[(pol, d)]
                        sel_n = int(v.size(1))
                        mask = torch.ones((1, sel_n), device=device, dtype=torch.bool)
                        log_denom = math.log(max(sel_n, 2))
                        for seed, (model, epoch) in models.items():
                            if arch == "abmil":
                                _, logits, attn = model.encode(v, mask)
                                logit = float((logits[0, 1] - logits[0, 0]).item())
                                prob = float(logits.softmax(-1)[0, 1].item())
                                h_val = shannon_entropy(attn[0])
                                h_norm = h_val / log_denom
                                max_inst_logit = float("nan")
                                official_avg_logit = float("nan")
                                official_avg_prob = float("nan")
                            elif arch == "transmil":
                                logits, h_val, h_norm = transmil_forward_with_entropy(model, v, mask)
                                if not checked_transmil_exact:
                                    ref_logits = model.forward_bag(v, mask)["logits"]
                                    assert torch.allclose(logits, ref_logits, atol=1e-5), (
                                        f"TransMIL logit mismatch: {logits} vs {ref_logits}"
                                    )
                                    checked_transmil_exact = True
                                logit = float((logits[0, 1] - logits[0, 0]).item())
                                prob = float(logits.softmax(-1)[0, 1].item())
                                max_inst_logit = float("nan")
                                official_avg_logit = float("nan")
                                official_avg_prob = float("nan")
                            else:  # dsmil
                                out = model.forward_bag(v, mask)
                                logits = out["logits"]
                                max_l = out["max_instance_logits"]
                                logit = float((logits[0, 1] - logits[0, 0]).item())
                                prob = float(logits.softmax(-1)[0, 1].item())
                                max_inst_logit = float((max_l[0, 1] - max_l[0, 0]).item())
                                official_avg_logit = 0.5 * (logit + max_inst_logit)
                                official_avg_prob = float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, official_avg_logit)))))
                                h_val = shannon_entropy(out["attention"][0])
                                h_norm = h_val / log_denom

                            rows.append(
                                {
                                    **base_meta,
                                    "arch": arch,
                                    "train_arm": arm,
                                    "eval_policy": pol,
                                    "draw": d,
                                    "seed": seed,
                                    "epoch": epoch,
                                    "selected_count": sel_n,
                                    "logit": logit,
                                    "probability": prob,
                                    "max_inst_logit": max_inst_logit,
                                    "official_avg_logit": official_avg_logit,
                                    "official_avg_prob": official_avg_prob,
                                    "attn_entropy": h_val,
                                    "attn_entropy_norm": h_norm,
                                }
                            )
            if (idx_row + 1) % 25 == 0 or idx_row + 1 == len(meta_df):
                print(f"[{name} {part}] {idx_row + 1}/{len(meta_df)} slides", flush=True)

        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{name}_{part}_predictions.csv.gz"
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print(f"[SAVED] {out_path} ({len(rows)} rows)", flush=True)

    print(f"[DONE] {name} scored in {time.perf_counter() - t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", required=True)
    parser.add_argument("--dyn-ckpt-dir", type=Path, default=DEFAULT_DYN_CKPT_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    for split in args.splits:
        score_split(split, args.dyn_ckpt_dir, args.out_dir)


if __name__ == "__main__":
    main()
