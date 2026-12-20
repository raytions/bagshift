"""Re-score each held-out fold. Set PYTHONPATH=src:scripts/run and supply split(s)."""

import sys
import time

import pandas as pd
import torch

from bagshift.panda.data import select_instances
from evaluate_frontend_shift import P0_VARIANTS, random_index, stable_seed, variant_index
from medima_arch import ROOT, SEEDS, bags, build_strong_mil, load_yaml


def views(x, coords, step, sid):
    n = x.size(1)
    yield "full", 0, x, 0.0
    for variant in ["CLAM100", "K1"]:
        start = time.perf_counter()
        idx = variant_index(*P0_VARIANTS[variant], coords, None, step)
        view = x[:, idx.cuda()]
        torch.cuda.synchronize()
        yield variant, 0, view, 1000 * (time.perf_counter() - start)
    for d in range(10):
        for cap in [512, 1000, 2048]:
            start = time.perf_counter()
            idx = random_index(n, min(n, cap), 2718, d, sid, f"infer_cap{cap}")
            view = x[:, idx.cuda()]
            torch.cuda.synchronize()
            yield str(cap), d, view, 1000 * (time.perf_counter() - start)
        start = time.perf_counter()
        idx = select_instances(
            x[0],
            coords,
            dict(name="feature_kcenter", budget=min(n, 512)),
            stable_seed(2718, d, sid, "mit_kcenter512"),
            True,
        )[2]
        view = x[:, idx.cuda()]
        torch.cuda.synchronize()
        yield "kcenter", d, view, 1000 * (time.perf_counter() - start)


@torch.inference_mode()
def evaluate(split, arch):
    name = "camelyon16" if split == "16" else "camelyon17_loco" + split
    cfg = load_yaml(f"configs/{name[:10]}/{name}_{arch}.yaml")
    models = {}
    for seed in SEEDS:
        path = ROOT / f"{name}_{arch}_{seed}"
        assert path.with_suffix(".csv").exists(), path
        checkpoint = torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=False)
        model = build_strong_mil(arch, cfg["strong_model"])
        model.load_state_dict(checkpoint["model"])
        models[seed] = model.eval().cuda(), checkpoint["epoch"]
    rows = []
    for i, (row, x, coords, step) in enumerate(bags(cfg, "test")):
        if i % 10 == 0:
            print(name, arch, i, flush=True)
        for policy, d, v, sel in views(x, coords, step, row.slide_id):
            mask = torch.ones(v.shape[:2], device="cuda", dtype=torch.bool)
            if i == 0 and d == 0:
                for _ in range(5):
                    model.forward_bag(v, mask)
                torch.cuda.synchronize()
            for seed, (model, epoch) in models.items():
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                p = model.forward_bag(v, mask)["logits"].softmax(-1)[0, 1]
                end.record()
                end.synchronize()
                rows.append(
                    dict(
                        slide_id=row.slide_id,
                        patient=getattr(row, "patient", row.slide_id),
                        center=getattr(row, "center", -1),
                        stage=row.stage,
                        label=row.label,
                        policy=policy,
                        draw=d,
                        seed=seed,
                        epoch=epoch,
                        probability=p.item(),
                        size=v.size(1),
                        select_ms=sel,
                        forward_ms=start.elapsed_time(end),
                        peak_mib=(torch.cuda.max_memory_allocated() - base) / 2**20,
                        gpu=torch.cuda.get_device_name(),
                    )
                )
    frame = pd.DataFrame(rows)
    assert len(frame) == 43 * 5 * (129 if split == "16" else 100)
    frame.to_csv(ROOT / f"{name}_{arch}.csv.gz", index=False)


if __name__ == "__main__":
    for split in sys.argv[2:]:
        evaluate(split, sys.argv[1])
