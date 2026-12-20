#!/usr/bin/env python3
"""E4 Debt 3: Retrain C17 ABMIL Reference (25 models) & M2 dyn-512 (25 models) under the
unified Round 6 checkpoint selection rule (epochs 5-19, round(val_auroc, 8) -> min val_loss -> earliest),
save weights to ${BAGSHIFT_ARTIFACT_ROOT}, and compare all front-end audit & calibration metrics against old C17 ABMIL.

Preloads all 500 C17 native float16 feature bags once directly onto GPU (~7.5 GB VRAM on RTX 3090),
eliminating NFS and CPU pad_bags copying while preserving exact BagShiftV2Loss, ModelEMA, AdamW,
GradScaler, seed_everything, and per-epoch random_budget sampling.

Checkpoints saved to:
  ${BAGSHIFT_ARTIFACT_ROOT}/plan_a/theory_and_debt/checkpoints/
Outputs:
  artifacts/results/plan_a/theory_and_debt/c17_unified_checkpoint_comparison.json
"""
from __future__ import annotations

import io
import json
import os
import random
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
MAIN_REPO = Path(os.environ.get("BAGSHIFT_REPO_ROOT", str(ROOT)))
CKPT_OUT_ROOT = (
    Path(os.environ.get("BAGSHIFT_ARTIFACT_ROOT", str(ROOT / "artifacts")))
    / "plan_a/theory_and_debt/checkpoints"
)
C17_ROOT = Path(os.environ.get("BAGSHIFT_DATA_ROOT", "./data")) / "CAMELYON17/features_bagshift"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/eval"))

from bagshift.camelyon.data import tissue_component_indices  # noqa: E402
from bagshift.camelyon.train import class_weights, metrics as eval_split_metrics  # noqa: E402
from bagshift.config import load_yaml, seed_everything  # noqa: E402
from bagshift.panda.data import select_instances  # noqa: E402
from bagshift.panda.model import PandaMIL  # noqa: E402
from bagshift.policies import stable_seed  # noqa: E402
from bagshift.stats import paired_metric_bootstrap  # noqa: E402
from bagshift.theory import noisy_or_aggregate  # noqa: E402
from bagshift.v2 import BagShiftV2Loss, ModelEMA  # noqa: E402

SEEDS = (3407, 2027, 17, 101, 911)
SELECTOR_SEED = 2718
DRAWS = 10


def preload_all_c17_slides(device: torch.device) -> dict[str, tuple[torch.Tensor, torch.Tensor, int]]:
    """Load all 500 C17 slides into GPU float16 memory (~7.5 GB) once."""
    t0 = time.time()
    all_df = pd.read_csv(C17_ROOT / "splits/all.csv", dtype={"slide_id": str, "patient": str})
    cache: dict[str, tuple[torch.Tensor, torch.Tensor, int]] = {}
    feat_dir = C17_ROOT / "features"
    for idx, row in enumerate(all_df.itertuples(index=False)):
        sid = str(row.slide_id)
        with h5py.File(io.BytesIO((feat_dir / f"{sid}.h5").read_bytes()), "r") as f:
            feats_fp16 = torch.from_numpy(f["features"][:]).to(dtype=torch.float16, device=device)
            coords = torch.from_numpy(f["coords"][:]).long()
            step = int(f.attrs.get("level0_span", 0)) or 1
        cache[sid] = (feats_fp16, coords, step)
        if (idx + 1) % 100 == 0:
            vram_gb = torch.cuda.memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
            print(f"  preloaded {idx + 1}/{len(all_df)} C17 slides ({time.time() - t0:.1f}s, VRAM={vram_gb:.2f} GB)", flush=True)
    return cache


def train_one_model(
    cfg_path: Path,
    seed: int,
    out_dir: Path,
    gpu_cache: dict[str, tuple[torch.Tensor, torch.Tensor, int]],
    device: torch.device,
) -> dict:
    best_path = out_dir / "best.pt"
    hist_path = out_dir / "history.jsonl"
    if best_path.exists() and hist_path.exists():
        ck = torch.load(best_path, map_location="cpu", weights_only=False)
        return {
            "epoch": int(ck["epoch"]),
            "val": ck["val"],
            "resumed": True,
        }

    cfg = load_yaml(cfg_path)
    cfg["seed"] = int(seed)
    cfg["train"]["selection_metric"] = "auroc_then_loss"
    cfg["train"]["min_epoch"] = 5
    seed_everything(int(seed))

    views = cfg["policy"]["views"]
    full_spec = views["full"]
    budget_cap = int(full_spec["budget"]) if full_spec.get("name") == "random_budget" else None

    train_csv = Path(cfg["paths"]["train_csv"])
    val_csv = Path(cfg["paths"]["val_csv"])
    train_df = pd.read_csv(train_csv, dtype={"slide_id": str})
    val_df = pd.read_csv(val_csv, dtype={"slide_id": str})
    train_items = [(str(r.slide_id), int(r.label)) for r in train_df.itertuples(index=False)]
    val_items = [(str(r.slide_id), int(r.label)) for r in val_df.itertuples(index=False)]

    model = PandaMIL(**cfg["model"]).to(device)
    teacher = ModelEMA(model, float(cfg["loss"].get("ema_decay", 0.99)))
    criterion = BagShiftV2Loss(cfg["loss"], class_weights(train_csv)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["train"]["learning_rate"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    grad_clip = float(cfg["train"].get("grad_clip_norm", 5.0))
    epochs = int(cfg["train"]["epochs"])

    out_dir.mkdir(parents=True, exist_ok=True)
    hist_lines = []
    best_key: tuple[float, ...] | None = None
    best_epoch = -1
    best_val = None
    t0 = time.perf_counter()

    label_tensors = {0: torch.tensor([0], dtype=torch.long, device=device), 1: torch.tensor([1], dtype=torch.long, device=device)}
    env_zero = torch.tensor([0], dtype=torch.long, device=device)

    for epoch in range(epochs):
        model.train()
        teacher.model.eval()
        order = torch.randperm(len(train_items)).tolist()
        tr_loss_sum = 0.0
        tr_labels, tr_probs = [], []

        for idx in order:
            sid, lbl = train_items[idx]
            x_fp16 = gpu_cache[sid][0]
            if budget_cap is not None and len(x_fp16) > budget_cap:
                rng = random.Random(stable_seed(seed, epoch, sid, "full"))
                picked = torch.tensor(sorted(rng.sample(range(len(x_fp16)), budget_cap)), dtype=torch.long, device=device)
                x_in = x_fp16[picked].unsqueeze(0)
            else:
                x_in = x_fp16.unsqueeze(0)
            mask = torch.ones((1, x_in.shape[1]), dtype=torch.bool, device=device)
            y_t = label_tensors[lbl]

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                with torch.no_grad():
                    _, teacher_logits, _ = teacher.model.encode(x_in, mask)
                emb, logits, attn = model.encode(x_in, mask)
                student = {"full": {"embedding": emb, "logits": logits, "attention": attn}}
                losses = criterion(student, teacher_logits, {"label": y_t, "environment": env_zero}, [])
            scaler.scale(losses["total"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            teacher.update(model)

            tr_loss_sum += float(losses["total"].detach())
            tr_labels.append(lbl)
            tr_probs.append(float(logits.softmax(-1)[0, 1].detach()))

        tr_m = {"total": tr_loss_sum / len(train_items), **eval_split_metrics(tr_labels, tr_probs)}

        # Clean full-bag validation on EMA teacher
        teacher.model.eval()
        val_loss_sum = 0.0
        val_labels, val_probs = [], []
        with torch.no_grad():
            for sid, lbl in val_items:
                x_in = gpu_cache[sid][0].float().unsqueeze(0)
                mask = torch.ones((1, x_in.shape[1]), dtype=torch.bool, device=device)
                _, logits, _ = teacher.model.encode(x_in, mask)
                val_loss_sum += float(F.cross_entropy(logits, label_tensors[lbl], reduction="sum").item())
                val_labels.append(lbl)
                val_probs.append(float(logits.softmax(-1)[0, 1].item()))
        va_m = {"loss": val_loss_sum / max(len(val_items), 1), **eval_split_metrics(val_labels, val_probs)}

        hist_lines.append(json.dumps({"epoch": epoch, "train": tr_m, "val_ema": va_m}))
        key = (round(va_m["auroc"], 8), -va_m["loss"])
        if epoch >= 5 and (best_key is None or key > best_key):
            best_key = key
            best_epoch = epoch
            best_val = va_m
            torch.save(
                {
                    "model": teacher.model.state_dict(),
                    "student_model": model.state_dict(),
                    "config": cfg,
                    "epoch": epoch,
                    "val": va_m,
                    "policy_names": [],
                    "checkpoint_model": "ema_teacher",
                    "selection_metric": "auroc_then_loss",
                    "min_epoch": 5,
                },
                best_path,
            )

    wall = round(time.perf_counter() - t0, 2)
    hist_path.write_text("\n".join(hist_lines) + "\n", encoding="utf-8")
    (out_dir / "runtime.json").write_text(
        json.dumps({"wall_seconds": wall, "epoch": best_epoch}, indent=2) + "\n",
        encoding="utf-8",
    )
    return {"epoch": best_epoch, "val": best_val, "resumed": False, "wall_seconds": wall}


@torch.no_grad()
def predict_prob(model: PandaMIL, x: torch.Tensor, device: torch.device) -> float:
    mask = torch.ones((1, len(x)), dtype=torch.bool, device=device)
    _, logits, _ = model.encode(x.float().unsqueeze(0), mask)
    return float(logits.softmax(dim=-1)[0, 1].item())


def load_model_dict(ckpt_paths: dict[int, Path], device: torch.device) -> dict[int, PandaMIL]:
    out = {}
    for seed, p in ckpt_paths.items():
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = PandaMIL(**ck["config"]["model"])
        m.load_state_dict(ck["model"])
        out[seed] = m.eval().to(device)
    return out


def random_idx(n: int, k: int, draw: int, sid: str, tag: str) -> torch.Tensor:
    rng = random.Random(stable_seed(SELECTOR_SEED, draw, sid, tag))
    return torch.tensor(sorted(rng.sample(range(n), k)), dtype=torch.long)


def evaluate_models_on_c17(
    slides: pd.DataFrame,
    gpu_cache: dict[str, tuple[torch.Tensor, torch.Tensor, int]],
    ref_models_by_c: dict[int, dict[int, PandaMIL]],
    dyn_models_by_c: dict[int, dict[int, PandaMIL]],
    device: torch.device,
    label_tag: str,
) -> dict[str, np.ndarray]:
    """Evaluate Reference & dyn-512 checkpoints across all core front-end conditions."""
    n_slides = len(slides)
    S = len(SEEDS)
    res_single = {
        "ref_full": np.zeros((S, n_slides), dtype=float),
        "ref_CLAM100": np.zeros((S, n_slides), dtype=float),
        "ref_K1": np.zeros((S, n_slides), dtype=float),
        "dyn512_infer_full": np.zeros((S, n_slides), dtype=float),
    }
    res_draws = {
        "ref_cap512": np.zeros((S, DRAWS, n_slides), dtype=float),
        "ref_cap2048": np.zeros((S, DRAWS, n_slides), dtype=float),
        "ref_kcenter512": np.zeros((S, DRAWS, n_slides), dtype=float),
        "dyn512_infer_512": np.zeros((S, DRAWS, n_slides), dtype=float),
    }

    t0 = time.time()
    for i, row in enumerate(slides.itertuples(index=False)):
        sid = str(row.slide_id)
        c = int(row.center)
        feats_gpu, coords, step = gpu_cache[sid]
        n = len(feats_gpu)
        ref_ms = ref_models_by_c[c]
        dyn_ms = dyn_models_by_c[c]

        clam_min = 100 * 512**2 // step**2 + 1
        clam_idx = tissue_component_indices(coords, n, grid_step=step, min_size=clam_min)
        k1_idx = tissue_component_indices(coords, 1, grid_step=step)
        x_clam = feats_gpu[clam_idx.to(device)]
        x_k1 = feats_gpu[k1_idx.to(device)]

        for si, seed in enumerate(SEEDS):
            res_single["ref_full"][si, i] = predict_prob(ref_ms[seed], feats_gpu, device)
            res_single["ref_CLAM100"][si, i] = predict_prob(ref_ms[seed], x_clam, device)
            res_single["ref_K1"][si, i] = predict_prob(ref_ms[seed], x_k1, device)
            res_single["dyn512_infer_full"][si, i] = predict_prob(dyn_ms[seed], feats_gpu, device)

        keep512 = min(512, n)
        keep2048 = min(2048, n)
        feats_f32 = feats_gpu.float()
        for d in range(DRAWS):
            idx512 = random_idx(n, keep512, d, sid, "infer_cap512").to(device)
            idx2048 = random_idx(n, keep2048, d, sid, "infer_cap2048").to(device)
            kc_seed = stable_seed(SELECTOR_SEED, d, sid, "mit_kcenter512")
            _, _, kc_idx = select_instances(
                feats_f32, coords, {"name": "feature_kcenter", "budget": keep512}, kc_seed, return_indices=True
            )
            x512 = feats_gpu[idx512]
            x2048 = feats_gpu[idx2048]
            xkc = feats_gpu[kc_idx]
            for si, seed in enumerate(SEEDS):
                res_draws["ref_cap512"][si, d, i] = predict_prob(ref_ms[seed], x512, device)
                res_draws["ref_cap2048"][si, d, i] = predict_prob(ref_ms[seed], x2048, device)
                res_draws["ref_kcenter512"][si, d, i] = predict_prob(ref_ms[seed], xkc, device)
                res_draws["dyn512_infer_512"][si, d, i] = predict_prob(dyn_ms[seed], x512, device)

        if (i + 1) % 100 == 0 or i + 1 == n_slides:
            print(f"  [{label_tag}] evaluated {i + 1}/{n_slides} ({time.time() - t0:.1f}s)", flush=True)

    cells: dict[str, np.ndarray] = {**res_single}
    for key, arr in res_draws.items():
        cells[key] = arr.reshape(-1, n_slides)
    cap512 = res_draws["ref_cap512"]
    cells["ref_cap512_10draw_mean"] = cap512.mean(axis=1)
    cells["ref_cap512_10draw_max"] = cap512.max(axis=1)
    cells["ref_cap512_10draw_or"] = noisy_or_aggregate(cap512, axis=1)
    return cells


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ROOT / "artifacts/results/plan_a/theory_and_debt"
    out_dir.mkdir(parents=True, exist_ok=True)
    CKPT_OUT_ROOT.mkdir(parents=True, exist_ok=True)

    print("=== Preloading all 500 C17 slides into GPU float16 memory ===", flush=True)
    gpu_cache = preload_all_c17_slides(device)

    epoch_audit = {"reference": [], "dyn512": []}
    new_ref_paths: dict[int, dict[int, Path]] = {c: {} for c in range(5)}
    new_dyn_paths: dict[int, dict[int, Path]] = {c: {} for c in range(5)}
    old_ref_paths: dict[int, dict[int, Path]] = {c: {} for c in range(5)}
    old_dyn_paths: dict[int, dict[int, Path]] = {c: {} for c in range(5)}

    for arm, cfg_pat, old_pat, new_pat, new_store, old_store in [
        (
            "reference",
            "configs/camelyon17/camelyon17_loco{c}_reference.yaml",
            "artifacts/checkpoints/camelyon17_loco{c}_reference_s{seed}/best.pt",
            "c17_unified_loco{c}_reference_s{seed}",
            new_ref_paths,
            old_ref_paths,
        ),
        (
            "dyn512",
            "configs/frontend_shift/camelyon17_loco{c}_cap512_dyn.yaml",
            "artifacts/checkpoints/frontend_c17_loco{c}_cap512_dyn_s{seed}/best.pt",
            "c17_unified_loco{c}_cap512_dyn_s{seed}",
            new_dyn_paths,
            old_dyn_paths,
        ),
    ]:
        print(f"\n=== Training/Loading 25 unified C17 ABMIL ({arm}) models ===", flush=True)
        for c in range(5):
            cfg_path = ROOT / cfg_pat.format(c=c)
            for seed in SEEDS:
                old_p = MAIN_REPO / old_pat.format(c=c, seed=seed)
                old_ck = torch.load(old_p, map_location="cpu", weights_only=False)
                old_ep = int(old_ck.get("epoch", -1))
                old_store[c][seed] = old_p

                dest = CKPT_OUT_ROOT / new_pat.format(c=c, seed=seed)
                info = train_one_model(cfg_path, seed, dest, gpu_cache, device)
                new_store[c][seed] = dest / "best.pt"
                epoch_audit[arm].append({
                    "center": c,
                    "seed": seed,
                    "old_epoch": old_ep,
                    "new_epoch": info["epoch"],
                    "epoch_changed": bool(old_ep != info["epoch"]),
                    "new_val_auroc": float(info["val"]["auroc"]),
                    "new_val_loss": float(info["val"]["loss"]),
                    "resumed": info["resumed"],
                })
                print(
                    f"  {arm:9s} c{c} s{seed}: old_ep={old_ep:2d} -> new_ep={info['epoch']:2d} "
                    f"(val_auc={info['val']['auroc']:.4f}, val_loss={info['val']['loss']:.4f}, "
                    f"wall={info.get('wall_seconds', 0):.1f}s)",
                    flush=True,
                )

    slides = pd.read_csv(C17_ROOT / "splits/all.csv", dtype={"slide_id": str, "patient": str})
    slides["stage"] = slides["stage"].astype(str).str.lower()
    slides["center"] = slides["center"].astype(int)
    slides["label"] = slides["label"].astype(int)
    slides = slides.sort_values("slide_id").reset_index(drop=True)

    print("\n=== Evaluating NEW Unified C17 checkpoints ===", flush=True)
    new_ref_models = {c: load_model_dict(new_ref_paths[c], device) for c in range(5)}
    new_dyn_models = {c: load_model_dict(new_dyn_paths[c], device) for c in range(5)}
    new_cells = evaluate_models_on_c17(slides, gpu_cache, new_ref_models, new_dyn_models, device, "unified_r6")

    print("\n=== Evaluating OLD Legacy C17 checkpoints ===", flush=True)
    old_ref_models = {c: load_model_dict(old_ref_paths[c], device) for c in range(5)}
    old_dyn_models = {c: load_model_dict(old_dyn_paths[c], device) for c in range(5)}
    old_cells = evaluate_models_on_c17(slides, gpu_cache, old_ref_models, old_dyn_models, device, "legacy")

    internal_pairs = [
        ("ref_CLAM100", "ref_full"),
        ("ref_K1", "ref_full"),
        ("ref_cap512", "ref_full"),
        ("ref_cap2048", "ref_full"),
        ("ref_cap512_10draw_mean", "ref_full"),
        ("ref_cap512_10draw_max", "ref_full"),
        ("ref_cap512_10draw_or", "ref_full"),
        ("ref_cap512_10draw_mean", "ref_cap512"),
        ("ref_kcenter512", "ref_full"),
        ("dyn512_infer_full", "ref_full"),
        ("dyn512_infer_512", "ref_full"),
        ("dyn512_infer_full", "dyn512_infer_512"),
    ]
    internal_contrasts = [{"id": f"{a}_vs_{b}", "a": a, "b": b} for a, b in internal_pairs]

    res_new = paired_metric_bootstrap(
        new_cells, slides, internal_contrasts,
        n_boot=10_000, seed=3407, cluster_col="patient", center_col="center", loco_mean=True,
    )
    res_old = paired_metric_bootstrap(
        old_cells, slides, internal_contrasts,
        n_boot=10_000, seed=3407, cluster_col="patient", center_col="center", loco_mean=True,
    )

    merged_cells = {f"new|{k}": v for k, v in new_cells.items()}
    merged_cells.update({f"old|{k}": v for k, v in old_cells.items()})
    direct_contrasts = [
        {"id": f"new_minus_old|{k}", "a": f"new|{k}", "b": f"old|{k}"}
        for k in new_cells.keys()
    ]
    res_direct = paired_metric_bootstrap(
        merged_cells, slides, direct_contrasts,
        n_boot=10_000, seed=3407, cluster_col="patient", center_col="center", loco_mean=True,
    )

    payload = {
        "rule_unified": "epochs 5..19, max (round(val_auroc, 8), -val_loss), earliest on ties",
        "rule_legacy": "epochs 0..19, max (val_auroc), earliest on ties (no val_loss tie-break)",
        "checkpoint_dir": str(CKPT_OUT_ROOT),
        "elapsed_seconds": round(time.time() - t0, 2),
        "epoch_audit": {
            arm: {
                "n_models": len(rows),
                "n_changed_epoch": int(sum(r["epoch_changed"] for r in rows)),
                "n_old_lt5": int(sum(r["old_epoch"] < 5 for r in rows)),
                "models": rows,
            }
            for arm, rows in epoch_audit.items()
        },
        "unified_r6": res_new,
        "legacy": res_old,
        "direct_new_minus_old": res_direct["contrasts"],
    }

    out_path = out_dir / "c17_unified_checkpoint_comparison.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path} in {time.time() - t0:.1f}s\n")

    print(f"{'Condition':25s} | {'Old AUC':>7s} | {'New AUC':>7s} | {'Diff':>6s} | {'Old Sens':>8s} | {'New Sens':>8s} | {'Old ECE':>7s} | {'New ECE':>7s}")
    print("-" * 96)
    for k in new_cells.keys():
        o = res_old["cells"][k]
        n_c = res_new["cells"][k]
        print(
            f"{k:25s} | {o['auroc']['estimate']:7.2f} | {n_c['auroc']['estimate']:7.2f} | "
            f"{n_c['auroc']['estimate'] - o['auroc']['estimate']:+6.2f} | "
            f"{o['sens']['estimate']:8.2f} | {n_c['sens']['estimate']:8.2f} | "
            f"{o['ece']:7.4f} | {n_c['ece']:7.4f}"
        )


if __name__ == "__main__":
    main()
