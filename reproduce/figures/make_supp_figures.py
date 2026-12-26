"""Generate all 4 streamlined MedIA Supplement Figures (unified Okabe-Ito style, >= 6.5 pt).

Outputs (PDF + 300 dpi PNG in reproduce/output/figures/):
  - figS1_fraction_curves.{pdf,png}: Fraction curves across PANDA, CPTAC (near ceiling), CAMELYON16;
    fractions of a reference bag capped at 512 patches in Panels a-b (3 seeds) and of the full bag in Panel c.
  - figS2_selectors_slide.{pdf,png}: Four 128-patch selectors on CAMELYON16 test_065 with high-contrast
    missed-tumor outlines (bright amber/yellow dashed vs solid black kept) and explicit legend bar.
  - figS3_c17_centers.{pdf,png}: Compact 2x5 CAMELYON17 LOCO per-center AUROC & BAcc (no 70% blank page).
  - figS4_union_before_mil.{pdf,png}: Clean 2-panel PANDA aggregation-order & union coverage curves.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style_medima as S  # noqa: E402

# Shared read-only case loader for test_065 (figS2)
import case_loader as C  # noqa: E402

S.configure()


def make_figS1() -> None:
    frac = S.load_json(S.RESULTS / "fraction/fraction_summary.json")["datasets"]
    geo = S.load_json(S.R6 / "geometry.json")
    fractions = ["0.01", "0.05", "0.1", "0.25", "0.5"]

    fig, axes = plt.subplots(1, 3, figsize=(S.MEDIMA_DOUBLE, 2.38))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.22, top=0.77, wspace=0.33)

    specs = [
        ("a", "panda", "qwk", "PANDA", "QWK (×100)", (32, 102), [40, 60, 80, 100]),
        ("b", "nsclc:cptac_external", "auroc", "CPTAC (near ceiling)", "AUROC (×100)", (88.5, 99.2), [90, 93, 96, 99]),
        ("c", "camelyon16", "auroc", "CAMELYON16", "AUROC (×100)", (56, 102), [60, 70, 80, 90, 100]),
    ]
    for ax, (letter, ds, metric, title, ylab, ylim, yticks) in zip(axes, specs):
        S.add_grid(ax, axis="y")
        task = frac[ds]["task_a"]
        is_c16 = ds == "camelyon16"
        full_v = geo["full"]["auc"] if is_c16 else 100.0 * task["full"][metric]["mean"]
        ax.axhline(full_v, color=S.MUTED, lw=0.95, ls="-." if is_c16 else "--",
                   label={"a": "a, b: reference (≤512 patches)", "c": "c: full bag"}.get(letter))

        for pol, scale, col, mk, lbl in (
            ("dispersed", 0.94, S.BLUE, "o", "Dispersed"),
            ("localized", 1.06, S.RED, "s", "Localized"),
        ):
            xs = [float(f) * 100.0 * scale for f in fractions]
            means = []
            for x, f in zip(xs, fractions):
                if is_c16:
                    row = geo[pol + f]
                    m, (lo, hi) = row["auc"], row["auc_ci"]
                else:
                    row = task["conditions"]["f" + f][metric][pol]
                    m, (lo, hi) = 100.0 * row["mean"], [100.0 * v for v in row["ci_95"]]
                means.append(m)
                ax.vlines(x, lo, hi, color=col, lw=S.ELW)
            ax.plot(xs, means, color=col, marker=mk, ms=4.1, lw=1.25, label=lbl if letter == "a" else None)

        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 25, 50])
        ax.set_xticklabels(["1", "5", "10", "25", "50"])
        ax.minorticks_off()
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_ylabel(ylab)
        S.panel_label(ax, letter, title, x_pt=-14, y_pt=5)

    handles, labels = (x + y for x, y in zip(axes[0].get_legend_handles_labels(), axes[2].get_legend_handles_labels()))
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=7.4,
               bbox_to_anchor=(0.53, 0.99), handletextpad=0.35, columnspacing=1.5)
    fig.supxlabel("Sampled fraction of bag (%)", fontsize=7.9, y=0.04)
    S.save_figure(fig, "figS1_fraction_curves")
    print("Saved figS1_fraction_curves.{pdf,png}")


def make_figS2() -> None:
    pols = [
        ("dispersed", "Dispersed-128", S.BLUE),
        ("localized", "Localized-128", S.RED),
        ("stratified", "Stratified-128", S.GREEN),
        ("kcenter", "k-center-128", S.PURPLE),
    ]
    n_t = int(C.TUMOR.sum())

    W = S.MEDIMA_DOUBLE
    gap = 0.08
    iw = (W - 0.08 - 3 * gap) / 4.0
    ih = iw * C.ASPECT
    H = ih + 0.62

    fig = plt.figure(figsize=(W, H))
    bg = fig.add_axes([0, 0, 1, 1], zorder=-1)
    bg.set_xlim(0, W)
    bg.set_ylim(0, H)
    bg.axis("off")

    lesion = np.asarray(C.Image.open(C.CASE / "test_065_lesion_layer.png"), float)[..., 3:] / 255.0
    base = C.grey(C.THUMB, lift=0.22) * (1 - lesion) + np.asarray(C.to_rgb(S.LESION)) * lesion
    zoom = C.with_lesion(C.ZOOM, "test_065_zoom_lesion_layer.png")
    crop, box = C.zoom_crop(zoom, 105)
    x0, x1, y0, y1 = C.EXTENT
    zx, zy, zs = box

    y_img = 0.36
    for k, (letter, (p, plbl, col)) in enumerate(zip("abcd", pols)):
        x = 0.04 + k * (iw + gap)
        ax = fig.add_axes([x / W, y_img / H, iw / W, ih / H])
        ax.imshow(base, interpolation="lanczos")
        for idx in C.SEL[p]:
            ax.add_patch(Rectangle(tuple(C.TXY[idx]), C.SPAN, C.SPAN, fc=col, ec="white", lw=0.15, zorder=3))
        ax.add_patch(Rectangle((zx, zy), zs, zs, fill=False, ec=S.CHARCOAL, lw=0.7, zorder=4))
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
        ax.axis("off")

        # Corner lesion zoom inset with HIGH-CONTRAST missed-tumor outlines (bright gold #FFD700 dashed)
        s_in = 0.58
        z = fig.add_axes([(x + iw - s_in) / W, y_img / H, s_in / W, s_in / H])
        z.imshow(crop, extent=(zx, zx + zs, zy + zs, zy), interpolation="lanczos")
        for idx in C.SEL[p]:
            tx, ty = C.TXY[idx]
            if zx <= tx <= zx + zs and zy <= ty <= zy + zs and not C.TUMOR[idx]:
                z.add_patch(Rectangle((tx, ty), C.SPAN, C.SPAN, fill=False, ec=col, lw=0.85, zorder=3))
        kept = set(C.SEL[p][C.TUMOR[C.SEL[p]]].tolist())
        for idx in np.flatnonzero(C.TUMOR):
            tx, ty = C.TXY[idx]
            if idx in kept:
                z.add_patch(Rectangle((tx, ty), C.SPAN, C.SPAN, fill=False, ec="#000000", lw=1.45, zorder=5))
            else:
                z.add_patch(Rectangle((tx, ty), C.SPAN, C.SPAN, fill=False, ec="#FFE135", lw=1.15,
                                      ls=(0, (2.2, 1.2)), zorder=4))
        z.set_xlim(zx, zx + zs)
        z.set_ylim(zy + zs, zy)
        z.set_xticks([])
        z.set_yticks([])
        for sp in z.spines.values():
            sp.set_visible(True)
            sp.set_color(S.CHARCOAL)
            sp.set_linewidth(0.7)

        bg.text(x, y_img + ih + 0.04, letter, fontsize=9.0, fontweight="bold", va="bottom", color=S.CHARCOAL)
        bg.text(x + 0.16, y_img + ih + 0.04, plbl, fontsize=7.8, fontweight="normal", va="bottom", color=col)
        bg.text(x, y_img - 0.05, f"Tumor patches kept: {len(kept)}/{n_t}", va="top", fontsize=7.4, color=S.CHARCOAL)

    # Clear bottom key explaining inset outlines (pure black, >= 7.4 pt)
    bg.text(0.04, 0.04,
            "Inset key (C16 test_065): solid black = kept tumor patch; dashed yellow = missed tumor patch; colored box = other selected patch.",
            fontsize=7.3, color=S.CHARCOAL, va="bottom")
    S.save_figure(fig, "figS2_selectors_slide")
    print("Saved figS2_selectors_slide.{pdf,png}")


def make_figS3() -> None:
    """Compact 2x5 CAMELYON17 LOCO per-center AUROC & BAcc (n=100 test slides/center, 5 seeds)."""
    per = S.load_json(S.RESULTS / "camelyon17_loco/loco_holm_bootstrap.json")["per_center"]
    policies = ["full", "dispersed", "localized", "stratified", "kcenter"]
    short = ["Full", "Disp.", "Loc.", "Strat.", "k-ctr"]
    metrics = [("auroc", "AUROC (×100)"), ("balanced_accuracy", "BAcc (×100)")]

    fig, axes = plt.subplots(2, 5, figsize=(S.MEDIMA_DOUBLE, 2.75), sharey="row", sharex=True)
    fig.subplots_adjust(left=0.085, right=0.992, bottom=0.17, top=0.83, wspace=0.12, hspace=0.34)
    for r, (metric, ylab) in enumerate(metrics):
        for c in range(5):
            ax = axes[r, c]
            S.add_grid(ax, axis="y")
            cells = per[str(c)][metric]["cells"]
            for j, p in enumerate(policies):
                st = S.POLICY[p]
                for arm, dx, filled in (("reference", -0.17, True), ("matched", 0.17, False)):
                    cl = cells[f"c17_center{c}_{arm}|{p}"]
                    m, lo, hi = 100.0 * cl["mean"], 100.0 * cl["ci_95"][0], 100.0 * cl["ci_95"][1]
                    ax.plot([j + dx] * 2, [lo, hi], color=st["color"], lw=S.ELW)
                    ax.plot(j + dx, m, marker=st["marker"], color=st["color"],
                            mfc=st["color"] if filled else "white", mew=0.85, ms=4.0, ls="none")
            if r == 0:
                ax.set_title(f"Center {c}", fontsize=7.8, pad=4)
            if c == 0:
                ax.set_ylabel(ylab, fontsize=7.8)
                S.panel_label(ax, "ab"[r], x_pt=-24, y_pt=5)
            ax.set_xticks(range(5))
            ax.set_xticklabels(short, rotation=32, ha="right", rotation_mode="anchor", fontsize=7.2, color=S.CHARCOAL)
    axes[0, 0].set_ylim(42, 103)
    axes[1, 0].set_ylim(42, 103)
    axes[0, 0].set_yticks([50, 75, 100])
    axes[1, 0].set_yticks([50, 75, 100])

    handles = [
        Line2D([], [], marker="o", color=S.CHARCOAL, ls="none", ms=4.2, label="Reference-only training"),
        Line2D([], [], marker="o", color=S.CHARCOAL, mfc="white", mew=0.85, ls="none", ms=4.2, label="Policy-matched training (α = 1)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=7.4, bbox_to_anchor=(0.54, 0.995))
    S.save_figure(fig, "figS3_c17_centers")
    print("Saved figS3_c17_centers.{pdf,png}")


def make_figS4() -> None:
    """Clean 2-panel PANDA aggregation-order & union coverage figure (attention_v2: multi-view + CVaR + EMA training).

    The reference is the bag capped at 512 patches; error bars are +/- 1 SD over 5 seeds.
    """
    group = S.load_json(S.RESULTS / "union_before_mil/union_before_mil_summary.json")["groups"]["attention_v2"]
    ks = [1, 2, 5, 10, 20]

    def signed_delta(strategy: str):
        vals = np.array([
            (np.array(group["metrics"][str(k)][strategy]["qwk"]["values"])
             - np.array(group["metrics"][str(k)]["full"]["qwk"]["values"])) * 100.0
            for k in ks
        ])
        return vals.mean(1), vals.std(1, ddof=1)

    cov_payload = S.load_json(S.RESULTS / "union_before_mil/union_coverage_summary.json")
    cov = np.asarray(cov_payload["per_seed_mean_coverage_fraction"], dtype=float) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(S.MEDIMA_DOUBLE, 2.38), gridspec_kw={"width_ratios": [1.55, 1.0]})
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.20, top=0.86, wspace=0.26)
    S.add_grid(ax1, axis="y")
    S.add_grid(ax2, axis="y")

    series = [
        ("ensemble_spatial", "Localized, pred. avg.", S.RED, "s", "-"),
        ("union_spatial", "Localized, patch union", S.SKY, "X", "-"),
        ("ensemble_budget", "Dispersed, pred. avg.", S.BLUE, "o", "-"),
        ("cardinality_random", "Random (union size)", S.MUTED, "*", ":"),
    ]
    for key, label, col, mk, ls in series:
        m, sd = signed_delta(key)
        ax1.errorbar(ks, m, yerr=sd, color=col, marker=mk, ms={"*": 7.0, "X": 5.2}.get(mk, 4.2), lw=1.25, elinewidth=S.ELW,
                     mec="white", mew=0.4, label=label, ls=ls)
    ax1.axhline(0, color=S.MUTED, lw=0.65)
    ax1.set_ylim(-17.5, 1.8)
    ax1.set_yticks([-15, -10, -5, 0])
    ax1.set_xscale("log")
    ax1.set_xticks(ks)
    ax1.set_xticklabels([str(k) for k in ks])
    ax1.minorticks_off()
    ax1.set_xlabel("Number of views K")
    ax1.set_ylabel("ΔQWK vs. ≤512 ref. (×100)")
    ax1.legend(loc="lower right", ncol=2, fontsize=7.0, columnspacing=0.75, handlelength=1.25)
    S.panel_label(ax1, "a", "PANDA ABMIL (multi-view/CVaR/EMA): union vs. average", x_pt=-14, y_pt=5)

    ax2.errorbar(ks, cov.mean(0), yerr=cov.std(0, ddof=1), color=S.SKY, marker="X", ms=5.2,
                 lw=1.25, elinewidth=S.ELW, mec="white", mew=0.4)
    ax2.set_xscale("log")
    ax2.set_xticks(ks)
    ax2.set_xticklabels([str(k) for k in ks])
    ax2.minorticks_off()
    ax2.set_ylim(0, 106)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_xlabel("Number of views K")
    ax2.set_ylabel("Coverage of ≤512 ref. (%)")
    S.panel_label(ax2, "b", "Localized union coverage", x_pt=-14, y_pt=5)

    S.save_figure(fig, "figS4_union_before_mil")
    print("Saved figS4_union_before_mil.{pdf,png}")


def main() -> None:
    make_figS1()
    make_figS2()
    make_figS3()
    make_figS4()


if __name__ == "__main__":
    main()
