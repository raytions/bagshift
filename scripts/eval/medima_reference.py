"""Re-score C16 geometry and paired lesion controls using the primary checkpoints."""

import io
import math
import sys
from pathlib import Path

import h5py
import pandas as pd
import torch
from scipy.spatial import cKDTree

from evaluate_camelyon_components import load_models, predict
from run_coverage_selector_eval import POLICIES, attention_topk, full_attention, select_instances, stable_seed
from bagshift.config import load_yaml, resolve_path

OUT = Path("artifacts/results/medima_reference")
SEEDS = (3407, 2027, 17, 101, 911)


@torch.no_grad()
def evaluate(split):
    name = "camelyon16" if split == "16" else "camelyon17_loco" + split
    cfg = load_yaml(f"configs/{name[:10]}/{name}_transmil.yaml")["paths"]
    ck = "c16_valloss" if split == "16" else name
    models, _ = load_models(
        "artifacts/checkpoints/" + ck + "_reference_s{seed}/best.pt", SEEDS, torch.device("cuda")
    )
    rows = []
    for row in pd.read_csv(resolve_path(cfg["test_csv"])).itertuples():
        sid = row.slide_id
        if split != "16" and not row.label:
            continue
        with h5py.File(io.BytesIO((resolve_path(cfg["feature_dir"]) / (sid + ".h5")).read_bytes())) as f:
            x = torch.from_numpy(f["features"][:]).float().cuda()
            c = torch.from_numpy(f["coords"][:]).long()
            t = torch.from_numpy(f["tumor_fraction"][:]) > 0
            ann, step = bool(f.attrs["annotation_available"]), int(f.attrs["level0_span"])
        print(sid, flush=True)

        def score(policy, idx, draw=0, only=None):
            for seed, model in models.items():
                if only and seed != only:
                    continue
                p = predict(model, x[idx], torch.device("cuda"))
                rows.append(
                    dict(
                        slide_id=sid,
                        label=row.label,
                        stage=row.stage,
                        seed=seed,
                        draw=draw,
                        policy=policy,
                        probability=p,
                        prediction=int(p >= 0.5),
                        arm="reference",
                        annotation_available=ann,
                        retains_any_annotated_tumor=bool(t[idx].any()),
                        count=len(idx),
                    )
                )

        if row.label and ann and t.any():
            benign = torch.where(~t)[0]
            far = torch.where(torch.tensor(cKDTree(c[t]).query(c, p=float("inf"))[0]) > step)[0]
            assert len(far)
            score("margin", far)
            for d in range(10):
                g = torch.Generator().manual_seed(stable_seed(2718, d, sid, "margin"))
                score("sham", benign[torch.randperm(len(benign), generator=g)[: len(far)]], d)
                score(
                    "random",
                    torch.cat((benign, benign[torch.randint(len(benign), (int(t.sum()),), generator=g)])),
                    d,
                )
        if split != "16":
            continue
        score("full", torch.arange(len(x)))
        for seed, model in models.items():
            score("topk", attention_topk(full_attention(model, x, "cuda"), min(128, len(x))), only=seed)
        for frac in [0, 0.01, 0.05, 0.1, 0.25, 0.5]:
            k = math.ceil(len(x) * frac) if frac else min(128, len(x))
            for policy, selector in POLICIES.items():
                if frac and policy not in ("localized", "dispersed"):
                    continue
                for d in range(10):
                    idx = select_instances(
                        x, c, dict(name=selector, budget=k), stable_seed(2718, d, sid, "a"), True
                    )[2]
                    score(policy + (str(frac) if frac else ""), idx.cpu(), d)
    pd.DataFrame(rows).to_csv(OUT / (split + ".csv.gz"), index=False)


@torch.no_grad()
def union():
    """Compare the deduplicated first five localized views with averaging their predictions."""
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    cfg = load_yaml("configs/camelyon16/camelyon16_eval.yaml")["paths"]
    models, _ = load_models(
        "artifacts/checkpoints/c16_valloss_reference_s{seed}/best.pt", SEEDS, torch.device("cuda")
    )
    geo = pd.read_csv(OUT / "16.csv.gz")
    frame = geo[(geo.policy == "localized") & (geo.draw < 5)].groupby(["seed", "slide_id"]).probability.mean()
    rows = []
    for row in pd.read_csv(resolve_path(cfg["test_csv"])).itertuples():
        sid = row.slide_id
        with h5py.File(io.BytesIO((resolve_path(cfg["feature_dir"]) / (sid + ".h5")).read_bytes())) as f:
            x = torch.from_numpy(f["features"][:]).float()
            c = torch.from_numpy(f["coords"][:]).long()
        index = torch.cat(
            [
                select_instances(
                    x, c, dict(name="spatial_window", budget=128), stable_seed(2718, d, sid, "a"), True
                )[2]
                for d in range(5)
            ]
        ).unique()
        for seed, model in models.items():
            rows.append(
                dict(
                    seed=seed,
                    slide_id=sid,
                    label=row.label,
                    average=frame.loc[seed, sid],
                    union=predict(model, x[index], torch.device("cuda")),
                )
            )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "union.csv", index=False)
    for metric in (roc_auc_score, balanced_accuracy_score):
        values = []
        for _, group in result.groupby("seed"):

            def score(x):
                return metric(group.label, x if metric == roc_auc_score else x >= 0.5)

            values.append(100 * (score(group.union) - score(group.average)))
        print(metric.__name__, pd.Series(values).mean(), pd.Series(values).std())


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for split in sys.argv[1:]:
        if split == "union":
            union()
        else:
            evaluate(split)
