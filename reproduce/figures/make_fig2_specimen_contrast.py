"""Figure 2: Specimen-scale contrast — Resection (CAMELYON16) vs. Core-Needle Biopsy (PANDA).

Panel a: Single CAMELYON16 micrometastatic slide (test_110, 18 tumor patches) under 4 real front ends
         with Round 6 5-seed ABMIL probabilities (US spelling: 'tumor').
Panel b: Area-threshold cleanup sweep (0.25 -> 6.55 mm^2) + K1 contrasting Resection (C16: 0% empty,
         +0.03 AUROC; run at 0.50 and 1.50 mm^2 and under K1 only) vs. Needle Biopsy (PANDA: 2.1% -> 39.5% empty with ~10x Radboud/Karolinska disparity,
         no-fallback QWK collapse -2.58 -> -39.54 and K1 -2.26).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style_medima as S  # noqa: E402

sys.path[:0] = [str(S.ROOT / "src"), str(S.ROOT / "scripts/eval")]
from evaluate_frontend_shift import random_index, variant_index  # noqa: E402

S.configure()


def main() -> None:
    # --- Load Panel a real slide (test_110) ---
    slide = "test_110"
    npz = np.load(HERE / "case_assets/test_110_case.npz")
    coords = torch.from_numpy(npz["coords"]).long()
    tissue = torch.from_numpy(npz["tissue_fraction"]).float()
    tumor = npz["tumor_mask"].astype(bool)
    step = int(npz["level0_span"])
    n = len(coords)

    # Slide probabilities for test_110 (ground truth from hit_multiplicity_and_test110.json)
    sr = pd.read_csv(S.R6 / "native_clam_c16/slide_records.csv.gz")
    sr = sr[(sr["slide_id"] == slide) & (~sr["control"].astype(bool))]
    p_full = float(sr[sr["variant"] == "full"]["probability"].mean())
    p_clam = float(sr[sr["variant"] == "grid_CLAM100"]["probability"].mean())
    p_k1 = float(sr[sr["variant"] == "grid_K1"]["probability"].mean())

    t110 = S.load_json(S.PA / "revision_t1t2/hit_multiplicity_and_test110.json")["test_110_fig2a_ground_truth"]
    p_cap512_draw0 = float(t110["cap512_draw0_exact_prob"])
    p_cap512_10d = float(t110["cap512_10draw_mean_prob"])

    pn = S.load_json(S.PA / "revision_t1t2/panda_native_clam_spotcheck.json")["full_testset_unbiased_ht_estimates"]
    nat_phys_pct = pn["native_CLAM100_phys"]["overall"]["ht_empty_rate_pct"]
    nat_phys_skew = pn["native_CLAM100_phys"]["radboud_to_karolinska_skew"]
    nat_pix_pct = pn["native_CLAM100_pixel"]["overall"]["ht_empty_rate_pct"]

    views = [
        ("Full bag\n(deployed)", torch.arange(n), p_full, None),
        ("CLAM100\n(>1.50 mm²)", variant_index("clam", 100, coords, tissue, step), p_clam, None),
        ("Keep largest\n(K1, manual)", variant_index("largest", 1, coords, tissue, step), p_k1, None),
        ("Inference cap\n512 (random, draw 0)", random_index(n, 512, 2718, 0, slide, "infer_cap512"), p_cap512_draw0, p_cap512_10d),
    ]

    # --- Load Panel b data (PANDA biopsy vs C16 resection) ---
    pf = S.load_json(S.PA / "panda_frontend/summary.json")
    rules = pf["section3_frontend_cleanup"]["rules"]
    sweep_keys = ["A025", "A050", "A100", "CLAM100_phys", "CLAM100_pixel", "K1"]
    sweep_lbls = ["0.25", "0.50", "1.00", "1.50\n(phys)", "6.55\n(20×)", "K1"]

    empty_k = [rules[k]["retention"]["karolinska"]["empty_bags_pct"] for k in sweep_keys]
    empty_r = [rules[k]["retention"]["radboud"]["empty_bags_pct"] for k in sweep_keys]
    empty_all = [rules[k]["retention"]["overall"]["empty_bags_pct"] for k in sweep_keys]

    dqwk_fb = [rules[k]["vs_full"]["qwk"]["delta"] for k in sweep_keys]
    dqwk_nofb = [
        rules[k]["no_fallback_diagnostics"]["benign_default_minus_full_qwk"]["delta"]
        if rules[k].get("no_fallback_diagnostics") else np.nan
        for k in sweep_keys
    ]

    # C16 resection comparison values at comparable points
    p0_c16 = S.load_json(S.R6 / "p0_single_draw/summary.json")["CAMELYON16"]
    c16_d = {
        "S32": p0_c16["S32-full"]["auroc"]["estimate"],
        "CLAM100": p0_c16["CLAM100-full"]["auroc"]["estimate"],
        "K1": p0_c16["K1-full"]["auroc"]["estimate"],
    }

    # --- Compose 2-column layout (Panel a left 48%, Panel b right 52% stacked b1+b2) ---
    fig = plt.figure(figsize=(S.MEDIMA_DOUBLE, 3.72))

    # Panel a: 2x2 grid of real slide maps on left half (vertically aligned with Panel b top!)
    xy = coords.numpy() / 1000.0
    x_positions = [0.015, 0.245]
    y_positions = [0.565, 0.095]
    pw, ph = 0.215, 0.285
    for idx, (title, keep_idx, prob, prob_10d) in enumerate(views):
        col = idx % 2
        row = idx // 2
        ax = fig.add_axes([x_positions[col], y_positions[row], pw, ph])
        keep = np.zeros(n, dtype=bool)
        keep[keep_idx.numpy()] = True
        ax.scatter(xy[~keep, 0], xy[~keep, 1], s=0.35, c="#DCDCDC", lw=0, rasterized=True)
        ax.scatter(xy[keep, 0], xy[keep, 1], s=0.35, c="#7B848C", lw=0, rasterized=True)
        lost = (~keep) & tumor
        if lost.any():
            ax.scatter(xy[lost, 0], xy[lost, 1], s=3.2, c="#F3B2D4", ec=S.RED, lw=0.25, zorder=4)
        ax.scatter(xy[keep & tumor, 0], xy[keep & tumor, 1], s=3.2, c=S.LESION, lw=0, zorder=5)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.axis("off")
        ax.set_title(title, fontsize=7.3, pad=1.5, fontweight="bold" if idx == 0 else "normal")
        n_tum = int(tumor[keep].sum())
        missed = prob < 0.5
        if prob_10d is not None:
            txt = f"{len(keep_idx):,} patches | {n_tum}/18 tumor\ndraw 0: $\\hat{{y}}={prob:.2f}$ (10-draw: {prob_10d:.2f})"
        else:
            txt = f"{len(keep_idx):,} patches | {n_tum}/18 tumor\n$\\hat{{y}} = {prob:.2f}$" + (" (missed)" if missed else "")
        ax.text(0.5, -0.02, txt, transform=ax.transAxes, ha="center", va="top",
                fontsize=7.1 if prob_10d is not None else 7.2, fontweight="bold" if missed else "normal",
                color=S.RED if missed else S.CHARCOAL, linespacing=1.15)
        if idx == 0:
            S.panel_label(ax, "a", "C16 micrometastasis (test_110)", x_pt=-4, y_pt=25)

    # Panel b top: Empty-bag rate by center (Karolinska vs Radboud)
    ax_b1 = fig.add_axes([0.56, 0.57, 0.425, 0.34])
    S.add_grid(ax_b1, axis="y")
    xs = np.arange(len(sweep_keys))
    bw = 0.34
    ax_b1.bar(xs - bw / 2, empty_k, width=bw, color=S.BLUE, label="PANDA Karolinska (n=497)", zorder=2)
    ax_b1.bar(xs + bw / 2, empty_r, width=bw, color=S.RED, label="PANDA Radboud (n=457)", zorder=2)
    ax_b1.axhline(0, color=S.CHARCOAL, lw=0.7)
    ax_b1.axvline(4.5, color=S.MUTED, lw=0.6, ls=":", zorder=1)
    for i, val in enumerate(empty_all):
        if i == 4:
            y_top = max(empty_k[i], empty_r[i])
            ax_b1.text(i - 0.16, y_top + 1.8, f"{val:.1f}%\n(nat. {nat_pix_pct:.0f}%)", ha="center", va="bottom",
                       fontsize=7.0, fontweight="bold", color=S.CHARCOAL, linespacing=1.05)
    ax_b1.annotate(
        f"Both centers: {empty_all[3]:.1f}% grid (nat. {nat_phys_pct:.1f}%)\n"
        f"Radboud/Karolinska: {empty_r[3] / empty_k[3]:.1f}× / {nat_phys_skew:.1f}×",
        xy=(3, empty_r[3]), xytext=(1.45, 24.5),
        fontsize=7.0, color=S.CHARCOAL, ha="center", linespacing=1.1,
        arrowprops=dict(arrowstyle="->", color=S.CHARCOAL, lw=0.8, shrinkA=0, shrinkB=1.5),
    )
    ax_b1.set_ylim(0, 64)
    ax_b1.set_yticks([0, 20, 40, 60])
    ax_b1.set_xticks(xs)
    ax_b1.set_xticklabels([])
    ax_b1.set_ylabel("Empty bags (%)")
    ax_b1.legend(loc="upper left", fontsize=7.1, handlelength=1.2)
    geometry = S.load_json(S.PA / "panda_frontend/slide_geometry.json")
    c16_mm2 = geometry["camelyon16_test_129_comparison"]["area_mm2"]["median"]
    panda_mm2 = geometry["panda_test_954"]["overall"]["area_mm2_nom"]["median"]
    S.panel_label(ax_b1, "b", f"Resection ({c16_mm2:.1f} mm²) vs. biopsy ({panda_mm2:.1f} mm²)", x_pt=-16, y_pt=9)

    # Panel b bottom: Performance delta (PANDA fallback, PANDA no-fallback, C16 resection)
    ax_b2 = fig.add_axes([0.56, 0.14, 0.425, 0.36])
    S.add_grid(ax_b2, axis="y")
    ax_b2.axhline(0, color=S.MUTED, lw=0.65, ls="--", zorder=1)
    ax_b2.axvline(4.5, color=S.MUTED, lw=0.6, ls=":", zorder=1)
    ax_b2.plot(xs, dqwk_fb, color=S.CHARCOAL, marker="o", ms=4.3, lw=1.25, label="PANDA ΔQWK (with fallback)", zorder=3)
    valid_nofb = [i for i, v in enumerate(dqwk_nofb) if not np.isnan(v)]
    ax_b2.plot(valid_nofb, [dqwk_nofb[i] for i in valid_nofb], color=S.CHARCOAL, marker="s", ms=4.3,
               lw=1.25, ls="--", label="PANDA ΔQWK (forced ISUP-0)", zorder=3)
    # C16 was run at 0.50 and 1.50 mm² and under K1 only, so no line crosses the 6.55 mm² position.
    c16_y = [c16_d["S32"], c16_d["CLAM100"], c16_d["K1"]]
    ax_b2.plot([1, 3], c16_y[:2], color=S.GREEN, marker="D", ms=4.3, lw=1.15, ls=":", label="C16 ΔAUROC (resection)", zorder=3)
    ax_b2.plot([5], c16_y[2:], color=S.GREEN, marker="D", ms=4.3, ls="none", zorder=3)

    for x, y, ha, va, val, color in (
        (2.85, dqwk_nofb[3] - 4.2, "right", "top", f"{dqwk_nofb[3]:.1f}", S.CHARCOAL),
        (3.8, dqwk_nofb[4], "right", "center", f"{dqwk_nofb[4]:.1f}", S.CHARCOAL),
        (5, c16_y[2] - 3.6, "center", "top", f"{c16_y[2]:.1f}", S.GREEN),
        (3, c16_y[1] + 2.2, "center", "bottom", f"{c16_y[1]:+.2f}", S.GREEN),
    ):
        ax_b2.text(x, y, val.replace("-", "−"), ha=ha, va=va, fontsize=7.2, color=color, fontweight="bold")

    ax_b2.set_ylim(-46, 8)
    ax_b2.set_yticks([0, -10, -20, -30, -40])
    ax_b2.set_xticks(xs)
    ax_b2.set_xticklabels(sweep_lbls, fontsize=7.2)
    ax_b2.set_xlabel("Cleanup threshold (mm²) / rule")
    ax_b2.set_ylabel("Δ vs. full (×100)")
    ax_b2.legend(loc="lower left", fontsize=7.0, handlelength=1.8)
    for ax in (ax_b1, ax_b2):
        ax.set_xlim(-0.6, 5.6)

    S.save_figure(fig, "fig2_specimen_contrast")
    print("Saved fig2_specimen_contrast.{pdf,png}")


if __name__ == "__main__":
    main()
