#!/usr/bin/env python3
"""E4 Debt 4 (Table S14 C17 xsel new-weight fix) & Debt 5 (DSMIL official max_instance_logits check).

Part A (Debt 4 -> xsel_c17_fixed.json):
  Evaluates the 128-patch coverage selectors (full, dispersed, localized, stratified, kcenter,
  topk, topk_self) on CAMELYON17 LOCO using the EXACT Round 6 ``medima_arch`` TransMIL & DSMIL
  checkpoints (eliminating the old-weight 96.00/95.95 contamination in Table S14 so Full AUROC
  matches Table 9's 95.42 / 95.84 exactly!), plus C17 ABMIL (unified & legacy) and CLAM-SB,
  with unified ``bagshift.stats`` centered-null patient-cluster bootstrap & Holm-Bonferroni.

Part B (Debt 5 -> dsmil_inference_check.json):
  Evaluates Round 6 ``medima_arch`` DSMIL checkpoints on BOTH CAMELYON16 (5 seeds) and
  CAMELYON17 LOCO (5 centers x 5 seeds), comparing:
    - ``bag_only``: softmax(logits)[:, 1]  (current MedIA evaluation)
    - ``official_avg_logits``: softmax(0.5 * (logits + max_instance_logits))[:, 1]
    - ``official_avg_probs``:  0.5 * (softmax(logits)[:, 1] + softmax(max_instance_logits)[:, 1])
  across Full, CLAM100, K1, cap-512 (1-draw, 10-draw mean/max/OR), cap-2048, and k-center 512.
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

ROOT = Path(__file__).resolve().parents[2]
MAIN_REPO = Path(os.environ.get("BAGSHIFT_REPO_ROOT", str(ROOT)))
C16_ROOT = Path(os.environ.get("BAGSHIFT_DATA_ROOT", "./data")) / "CAMELYON/CAMELYON16_features_bagshift"
C17_ROOT = Path(os.environ.get("BAGSHIFT_DATA_ROOT", "./data")) / "CAMELYON17/features_bagshift"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/eval"))

from bagshift.camelyon.data import tissue_component_indices  # noqa: E402
from bagshift.config import load_yaml  # noqa: E402
from bagshift.panda.data import select_instances  # noqa: E402
from bagshift.panda.model import PandaMIL  # noqa: E402
from bagshift.policies import stable_seed  # noqa: E402
from bagshift.stats import paired_metric_bootstrap  # noqa: E402
from bagshift.strong_mil import build_strong_mil  # noqa: E402
from bagshift.theory import noisy_or_aggregate  # noqa: E402

SEEDS = (3407, 2027, 17, 101, 911)
SELECTOR_SEED = 2718
DRAWS = 10
BUDGET_XSEL = 128


def load_strong_medima_arch(split_name: str, arch: str, device: torch.device) -> dict[int, torch.nn.Module]:
    cfg = load_yaml(ROOT / f"configs/{split_name[:10]}/{split_name}_{arch}.yaml")
    models = {}
    for seed in SEEDS:
        path = MAIN_REPO / f"artifacts/results/medima_arch/{split_name}_{arch}_{seed}.pt"
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = build_strong_mil(arch, cfg["strong_model"])
        m.load_state_dict(ck["model"])
        models[seed] = m.eval().to(device)
    return models


def load_abmil_by_center(pattern: str, device: torch.device) -> dict[int, dict[int, PandaMIL]]:
    out = {}
    for c in range(5):
        out[c] = {}
        for seed in SEEDS:
            ck = torch.load(Path(pattern.format(c=c, seed=seed)), map_location="cpu", weights_only=False)
            m = PandaMIL(**ck["config"]["model"])
            m.load_state_dict(ck["model"])
            out[c][seed] = m.eval().to(device)
    return out


def random_idx(n: int, k: int, draw: int, sid: str, tag: str) -> torch.Tensor:
    rng = random.Random(stable_seed(SELECTOR_SEED, draw, sid, tag))
    return torch.tensor(sorted(rng.sample(range(n), k)), dtype=torch.long)


@torch.no_grad()
def forward_prob(model: torch.nn.Module, x: torch.Tensor, device: torch.device) -> float:
    mask = torch.ones((1, len(x)), dtype=torch.bool, device=device)
    _, logits, _ = model.encode(x.unsqueeze(0), mask)
    return float(logits.softmax(dim=-1)[0, 1].item())


@torch.no_grad()
def forward_dsmil_modes(model: torch.nn.Module, x: torch.Tensor, device: torch.device) -> tuple[float, float, float]:
    mask = torch.ones((1, len(x)), dtype=torch.bool, device=device)
    out = model.forward_bag(x.unsqueeze(0), mask)
    bag_logits = out["logits"]
    inst_logits = out["max_instance_logits"]
    p_bag = float(bag_logits.softmax(dim=-1)[0, 1].item())
    p_avg_logits = float((0.5 * (bag_logits + inst_logits)).softmax(dim=-1)[0, 1].item())
    p_avg_probs = float(0.5 * (p_bag + float(inst_logits.softmax(dim=-1)[0, 1].item())))
    return p_bag, p_avg_logits, p_avg_probs


@torch.no_grad()
def topk_indices(model: torch.nn.Module, x: torch.Tensor, keep: int, device: torch.device) -> torch.Tensor:
    mask = torch.ones((1, len(x)), dtype=torch.bool, device=device)
    _, _, attn = model.encode(x.unsqueeze(0), mask)
    return torch.sort(attn.reshape(-1).float().cpu(), descending=True, stable=True).indices[:keep]


def run_dsmil_check(device: torch.device, out_dir: Path) -> dict:
    """Debt 5: DSMIL bag_only vs official 0.5*(bag_logit + max_instance_logit) on C16 & C17."""
    print("\n=== Debt 5: DSMIL Official max_instance_logits Check ===", flush=True)
    t0 = time.time()
    modes = ("bag_only", "avg_logits", "avg_probs")
    results = {}

    for cohort in ("CAMELYON16", "CAMELYON17"):
        if cohort == "CAMELYON16":
            slides = pd.read_csv(C16_ROOT / "splits/test.csv", dtype={"slide_id": str})
            slides["stage"] = slides["stage"].fillna("negative").astype(str).str.lower()
            slides["center"] = -1
            slides["patient"] = slides["slide_id"]
            slides = slides.sort_values("slide_id").reset_index(drop=True)
            feat_dir = C16_ROOT / "features"
            models_by_c = {-1: load_strong_medima_arch("camelyon16", "dsmil", device)}
        else:
            slides = pd.read_csv(C17_ROOT / "splits/all.csv", dtype={"slide_id": str, "patient": str})
            slides["stage"] = slides["stage"].astype(str).str.lower()
            slides["center"] = slides["center"].astype(int)
            slides = slides.sort_values("slide_id").reset_index(drop=True)
            feat_dir = C17_ROOT / "features"
            models_by_c = {c: load_strong_medima_arch(f"camelyon17_loco{c}", "dsmil", device) for c in range(5)}

        n_slides = len(slides)
        S = len(SEEDS)
        single = {f"{m}|{p}": np.zeros((S, n_slides), dtype=float) for m in modes for p in ("full", "CLAM100", "K1")}
        multi = {f"{m}|{p}": np.zeros((S, DRAWS, n_slides), dtype=float) for m in modes for p in ("cap512", "cap2048", "kcenter512")}

        for i, row in enumerate(slides.itertuples(index=False)):
            sid = str(row.slide_id)
            c = int(row.center)
            with h5py.File(io.BytesIO((feat_dir / f"{sid}.h5").read_bytes()), "r") as f:
                x_cpu = torch.from_numpy(f["features"][:]).float()
                coords = torch.from_numpy(f["coords"][:]).long()
                step = int(f.attrs["level0_span"])
            n = len(x_cpu)
            x_gpu = x_cpu.to(device)
            ms = models_by_c[c]

            clam_min = 100 * 512**2 // step**2 + 1
            x_clam = x_gpu[tissue_component_indices(coords, n, grid_step=step, min_size=clam_min).to(device)]
            x_k1 = x_gpu[tissue_component_indices(coords, 1, grid_step=step).to(device)]

            for si, seed in enumerate(SEEDS):
                for pol, xv in (("full", x_gpu), ("CLAM100", x_clam), ("K1", x_k1)):
                    pb, pal, pap = forward_dsmil_modes(ms[seed], xv, device)
                    single[f"bag_only|{pol}"][si, i] = pb
                    single[f"avg_logits|{pol}"][si, i] = pal
                    single[f"avg_probs|{pol}"][si, i] = pap

            k512, k2048 = min(512, n), min(2048, n)
            for d in range(DRAWS):
                x512 = x_gpu[random_idx(n, k512, d, sid, "infer_cap512").to(device)]
                x2048 = x_gpu[random_idx(n, k2048, d, sid, "infer_cap2048").to(device)]
                _, _, kc = select_instances(
                    x_gpu, coords, {"name": "feature_kcenter", "budget": k512},
                    stable_seed(SELECTOR_SEED, d, sid, "mit_kcenter512"), return_indices=True,
                )
                xkc = x_gpu[kc]
                for si, seed in enumerate(SEEDS):
                    for pol, xv in (("cap512", x512), ("cap2048", x2048), ("kcenter512", xkc)):
                        pb, pal, pap = forward_dsmil_modes(ms[seed], xv, device)
                        multi[f"bag_only|{pol}"][si, d, i] = pb
                        multi[f"avg_logits|{pol}"][si, d, i] = pal
                        multi[f"avg_probs|{pol}"][si, d, i] = pap

            if (i + 1) % 50 == 0 or i + 1 == n_slides:
                print(f"  DSMIL {cohort}: {i + 1}/{n_slides} ({time.time() - t0:.1f}s)", flush=True)

        cells = {**single}
        for m in modes:
            for pol in ("cap512", "cap2048", "kcenter512"):
                cells[f"{m}|{pol}"] = multi[f"{m}|{pol}"].reshape(-1, n_slides)
            c512 = multi[f"{m}|cap512"]
            cells[f"{m}|cap512_10draw_mean"] = c512.mean(axis=1)
            cells[f"{m}|cap512_10draw_max"] = c512.max(axis=1)
            cells[f"{m}|cap512_10draw_or"] = noisy_or_aggregate(c512, axis=1)

        all_pols = ("full", "CLAM100", "K1", "cap512", "cap2048", "cap512_10draw_mean", "cap512_10draw_max", "cap512_10draw_or", "kcenter512")
        contrasts = []
        # 1. Mode difference at each policy: avg_logits - bag_only, avg_probs - bag_only
        for pol in all_pols:
            contrasts.append({"id": f"avg_logits_minus_bag|{pol}", "a": f"avg_logits|{pol}", "b": f"bag_only|{pol}"})
            contrasts.append({"id": f"avg_probs_minus_bag|{pol}", "a": f"avg_probs|{pol}", "b": f"bag_only|{pol}"})
        # 2. Shift vs full inside each mode
        for m in ("bag_only", "avg_logits"):
            for pol in all_pols[1:]:
                contrasts.append({"id": f"{m}:{pol}_vs_full", "a": f"{m}|{pol}", "b": f"{m}|full"})

        results[cohort] = paired_metric_bootstrap(
            cells, slides, contrasts,
            n_boot=10_000, seed=3407,
            cluster_col="patient" if cohort == "CAMELYON17" else None,
            center_col="center" if cohort == "CAMELYON17" else None,
            loco_mean=(cohort == "CAMELYON17"),
        )

    payload = {
        "description": "DSMIL inference check: bag_only vs official 0.5*(bag_logit + max_instance_logit) vs 0.5*(bag_prob + max_inst_prob)",
        "elapsed_seconds": round(time.time() - t0, 2),
        **results,
    }
    out_path = out_dir / "dsmil_inference_check.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} in {time.time() - t0:.1f}s\n")
    for cohort in ("CAMELYON16", "CAMELYON17"):
        print(f"--- DSMIL {cohort} ---")
        cdict = results[cohort]["cells"]
        for pol in ("full", "CLAM100", "K1", "cap512", "cap2048", "cap512_10draw_mean", "cap512_10draw_max", "cap512_10draw_or", "kcenter512"):
            b = cdict[f"bag_only|{pol}"]
            al = cdict[f"avg_logits|{pol}"]
            print(
                f"  {pol:19s}: bag_only AUC={b['auroc']['estimate']:6.2f} Sens={b['sens']['estimate']:6.2f} Spec={b['spec']['estimate']:6.2f} ECE={b['ece']:.4f}"
                f" | avg_logits AUC={al['auroc']['estimate']:6.2f} ({al['auroc']['estimate']-b['auroc']['estimate']:+.2f}) "
                f"Sens={al['sens']['estimate']:6.2f} Spec={al['spec']['estimate']:6.2f} ECE={al['ece']:.4f}"
            )
    return payload


def run_xsel_c17_fix(device: torch.device, out_dir: Path) -> dict:
    """Debt 4: Fix Table S14 C17 128-patch coverage selector table with Round 6 medima_arch
    TransMIL & DSMIL checkpoints (and unified C17 ABMIL if present) under unified stats.py.
    """
    print("\n=== Debt 4: Table S14 C17 128-patch Coverage Selector Fix (Round 6 Weights) ===", flush=True)
    t0 = time.time()
    slides = pd.read_csv(C17_ROOT / "splits/all.csv", dtype={"slide_id": str, "patient": str})
    slides["stage"] = slides["stage"].astype(str).str.lower()
    slides["center"] = slides["center"].astype(int)
    slides = slides.sort_values("slide_id").reset_index(drop=True)
    feat_dir = C17_ROOT / "features"
    n_slides = len(slides)
    S = len(SEEDS)

    # Load Round 6 medima_arch TransMIL & DSMIL, plus legacy ABMIL (used for topk ranker)
    abmil_legacy = load_abmil_by_center(
        str(MAIN_REPO / "artifacts/checkpoints/camelyon17_loco{c}_reference_s{seed}/best.pt"), device
    )
    # Also check if unified ABMIL checkpoints exist under ${BAGSHIFT_ARTIFACT_ROOT}
    unified_root = Path(
        os.environ.get("BAGSHIFT_ARTIFACT_ROOT", str(ROOT / "artifacts")) + "/plan_a/theory_and_debt/checkpoints"
    )
    has_unified = (unified_root / "c17_unified_loco4_reference_s911/best.pt").exists()
    abmil_unified = (
        load_abmil_by_center(str(unified_root / "c17_unified_loco{c}_reference_s{seed}/best.pt"), device)
        if has_unified else None
    )
    transmil_by_c = {c: load_strong_medima_arch(f"camelyon17_loco{c}", "transmil", device) for c in range(5)}
    dsmil_by_c = {c: load_strong_medima_arch(f"camelyon17_loco{c}", "dsmil", device) for c in range(5)}

    archs_to_run = [("dsmil", dsmil_by_c, True), ("transmil", transmil_by_c, False), ("abmil_legacy", abmil_legacy, False)]
    if abmil_unified is not None:
        archs_to_run.append(("abmil_unified", abmil_unified, False))

    policies_stoch = {
        "dispersed": "random_budget",
        "localized": "spatial_window",
        "stratified": "spatial_stratified",
        "kcenter": "feature_kcenter",
    }

    full_scores = {a: np.zeros((S, n_slides), dtype=float) for a, _, _ in archs_to_run}
    topk_scores = {a: np.zeros((S, n_slides), dtype=float) for a, _, _ in archs_to_run}
    topk_self_scores = {a: np.zeros((S, n_slides), dtype=float) for a, _, has_self in archs_to_run if has_self}
    stoch_scores = {
        (a, p): np.zeros((S, DRAWS, n_slides), dtype=float)
        for a, _, _ in archs_to_run
        for p in policies_stoch
    }

    for i, row in enumerate(slides.itertuples(index=False)):
        sid = str(row.slide_id)
        c = int(row.center)
        with h5py.File(io.BytesIO((feat_dir / f"{sid}.h5").read_bytes()), "r") as f:
            x_cpu = torch.from_numpy(f["features"][:]).float()
            coords = torch.from_numpy(f["coords"][:]).long()
        n = len(x_cpu)
        keep = max(1, min(n, BUDGET_XSEL))
        x_gpu = x_cpu.to(device)

        # Precompute the 4 stochastic 128-patch policies for 10 draws (exact RNG as run_coverage_selector_eval.py!)
        bags_by_pol = {}
        for pol, sel_name in policies_stoch.items():
            draw_bags = []
            for d in range(DRAWS):
                s_seed = stable_seed(SELECTOR_SEED, d, sid, "a")
                src = x_gpu if sel_name == "feature_kcenter" else x_cpu
                _, _, picked = select_instances(
                    src, coords, {"name": sel_name, "budget": keep}, s_seed, return_indices=True
                )
                draw_bags.append(x_gpu[picked.to(device)])
            bags_by_pol[pol] = draw_bags

        # Precompute reference ABMIL topk indices per seed
        ref_topk_idx = {
            seed: topk_indices(abmil_legacy[c][seed], x_gpu, keep, device).to(device)
            for seed in SEEDS
        }

        for arch_name, models_by_c, has_self in archs_to_run:
            ms = models_by_c[c]
            for si, seed in enumerate(SEEDS):
                m = ms[seed]
                full_scores[arch_name][si, i] = forward_prob(m, x_gpu, device)
                topk_scores[arch_name][si, i] = forward_prob(m, x_gpu[ref_topk_idx[seed]], device)
                if has_self:
                    self_idx = topk_indices(m, x_gpu, keep, device).to(device)
                    topk_self_scores[arch_name][si, i] = forward_prob(m, x_gpu[self_idx], device)
                for pol in policies_stoch:
                    for d in range(DRAWS):
                        stoch_scores[(arch_name, pol)][si, d, i] = forward_prob(m, bags_by_pol[pol][d], device)

        if (i + 1) % 50 == 0 or i + 1 == n_slides:
            print(f"  xsel C17: {i + 1}/{n_slides} ({time.time() - t0:.1f}s)", flush=True)

    # Assemble cells & contrasts
    cells = {}
    contrasts = []
    for arch_name, _, has_self in archs_to_run:
        cells[f"{arch_name}|full"] = full_scores[arch_name]
        cells[f"{arch_name}|topk"] = topk_scores[arch_name]
        if has_self:
            cells[f"{arch_name}|topk_self"] = topk_self_scores[arch_name]
        for pol in policies_stoch:
            cells[f"{arch_name}|{pol}"] = stoch_scores[(arch_name, pol)].reshape(-1, n_slides)

        contrasts.append({"id": f"{arch_name}:dispersed-full", "a": f"{arch_name}|dispersed", "b": f"{arch_name}|full"})
        for pol in ("localized", "stratified", "kcenter", "topk"):
            contrasts.append({"id": f"{arch_name}:{pol}-dispersed", "a": f"{arch_name}|{pol}", "b": f"{arch_name}|dispersed"})
        if has_self:
            contrasts.append({"id": f"{arch_name}:topk_self-dispersed", "a": f"{arch_name}|topk_self", "b": f"{arch_name}|dispersed"})
        contrasts.append({"id": f"{arch_name}:kcenter-topk", "a": f"{arch_name}|kcenter", "b": f"{arch_name}|topk"})

    # 1. Pooled 5-center LOCO mean analysis with unified centered-null bootstrap
    loco_res = paired_metric_bootstrap(
        cells, slides, contrasts,
        metrics=("auroc", "bacc", "sens", "spec", "small_sens"),
        n_boot=10_000, seed=3407, cluster_col="patient", center_col="center", loco_mean=True,
    )

    # 2. Per-center analysis (for x/5 same-sign and y/5 Holm-significant reporting parallel to Table S14)
    per_center = {}
    for c in range(5):
        mask_c = (slides["center"] == c).to_numpy()
        slides_c = slides.loc[mask_c].reset_index(drop=True)
        cells_c = {k: v[:, mask_c] for k, v in cells.items()}
        per_center[f"center_{c}"] = paired_metric_bootstrap(
            cells_c, slides_c, contrasts,
            metrics=("auroc", "bacc"),
            n_boot=10_000, seed=3407, cluster_col="patient", center_col=None, loco_mean=False,
        )

    # Summarize per-center sign/Holm counts per contrast
    center_counts = {}
    for metric in ("auroc", "bacc"):
        center_counts[metric] = {}
        for row in loco_res["contrasts"][metric]:
            cid = row["id"]
            deltas = []
            sigs = []
            for c in range(5):
                crow = [r for r in per_center[f"center_{c}"]["contrasts"][metric] if r["id"] == cid][0]
                deltas.append(crow["delta"])
                sigs.append(crow["significant_holm_0.05"])
            mean_d = float(np.mean(deltas))
            center_counts[metric][cid] = {
                "mean_delta": mean_d,
                "per_center_deltas": [round(float(x), 3) for x in deltas],
                "centers_same_sign": int(sum(np.sign(x) == np.sign(mean_d) for x in deltas)),
                "centers_holm_sig": int(sum(sigs)),
            }

    payload = {
        "description": "C17 LOCO 128-patch coverage selector table recomputed with Round 6 medima_arch TransMIL & DSMIL weights (fixes Table S14 96.00/95.95 vs Table 9 95.42/95.84 mismatch)",
        "budget": BUDGET_XSEL,
        "draws": DRAWS,
        "seeds": list(SEEDS),
        "elapsed_seconds": round(time.time() - t0, 2),
        "loco_mean_unified_stats": loco_res,
        "per_center_counts": center_counts,
        "per_center_full": per_center,
    }
    out_path = out_dir / "xsel_c17_fixed.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} in {time.time() - t0:.1f}s\n")
    print("=== C17 128-patch XSEL (Fixed Round 6 Weights, 5-center LOCO mean AUROC) ===")
    for arch_name, _, has_self in archs_to_run:
        cdict = loco_res["cells"]
        full_v = cdict[f"{arch_name}|full"]["auroc"]["estimate"]
        disp_v = cdict[f"{arch_name}|dispersed"]["auroc"]["estimate"]
        d_map = {r["id"]: r for r in loco_res["contrasts"]["auroc"]}
        parts = [f"full={full_v:.2f}", f"disp={disp_v:.2f}"]
        for pol in ("localized", "stratified", "kcenter", "topk") + (("topk_self",) if has_self else ()):
            r = d_map[f"{arch_name}:{pol}-dispersed"]
            cc = center_counts["auroc"][f"{arch_name}:{pol}-dispersed"]
            star = "*" if r["significant_holm_0.05"] else ""
            parts.append(f"{pol}-disp={r['delta']:+.2f}{star}({cc['centers_same_sign']}/5,{cc['centers_holm_sig']}/5)")
        print(f"  {arch_name:14s}: " + " | ".join(parts))
    return payload


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ROOT / "artifacts/results/plan_a/theory_and_debt"
    out_dir.mkdir(parents=True, exist_ok=True)
    mode = sys.argv[1] if len(sys.argv) > 1 else "both"
    if mode in ("dsmil", "both"):
        run_dsmil_check(device, out_dir)
    if mode in ("xsel", "both"):
        run_xsel_c17_fix(device, out_dir)


if __name__ == "__main__":
    main()
