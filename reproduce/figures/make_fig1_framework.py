"""Figure 1: BagShift MedIA overview pipeline (4-step paired front-end audit & mitigation).

Upgrades make_overview_pipeline.py to Okabe-Ito palette, >= 6.5 pt printed typography,
and zero undefined acronyms (explicitly spells out largest-component deletion instead of 'K1').
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style_medima as S  # noqa: E402

import case_loader as C  # noqa: E402

S.configure()

PANEL_BG = S.ZEBRA
ACCENT_BG = "#FDF3E2"
CLI_BG = "#E8F5F0"


def rbox(ax, x, y, w, h, text="", fc="white", ec=S.CHARCOAL, lw=0.65, size=7.4, weight="normal",
         color=S.CHARCOAL, r=0.05, ls="-", z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
                color=color, fontweight=weight, zorder=z + 1, linespacing=1.18)


def arr(ax, x0, y0, x1, y1, color=S.CHARCOAL, lw=0.85, ls="-", z=4):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8.0,
                                 color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0, zorder=z))


def stage_header(bg, x, y_bot, w, h, num: int, title: str):
    rbox(bg, x, y_bot, w, h, fc=PANEL_BG, ec=S.CHARCOAL, lw=0.55, r=0.06, z=0)
    yc = y_bot + h - 0.155
    bg.add_patch(Circle((x + 0.145, yc), 0.085, fc=S.CHARCOAL, ec="none", zorder=4))
    bg.text(x + 0.145, yc - 0.004, str(num), ha="center", va="center", fontsize=7.4,
            color="white", fontweight="bold", zorder=5)
    bg.text(x + 0.27, yc, title, ha="left", va="center", fontsize=7.9, fontweight="bold", color=S.CHARCOAL)


def img_ax(fig, x, y, w, h, img=None):
    W, H = fig.get_size_inches()
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    if img is not None:
        ax.imshow(img, interpolation="lanczos")
    ax.axis("off")
    return ax


def draw_slide_policy(ax, policy_key: str, color: str, base_img, scale: float = 1.6):
    ax.imshow(base_img, interpolation="lanczos")
    for idx in C.SEL[policy_key]:
        px, py = C.TXY[idx]
        s = C.SPAN * scale
        ax.add_patch(Rectangle((px, py), s, s, fc=color, ec="none", alpha=0.92))
    x0, x1, y0, y1 = C.EXTENT
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.axis("off")


def main() -> None:
    W, H = S.MEDIMA_DOUBLE, 3.18
    fig = plt.figure(figsize=(W, H))
    bg = fig.add_axes([0, 0, 1, 1], zorder=-1)
    bg.set_xlim(0, W)
    bg.set_ylim(0, H)
    bg.axis("off")

    BOT, TOP = 0.78, 3.13
    SH = TOP - BOT
    # 4 balanced columns summing inside 6.472 in with clean arrow gaps
    cols = [
        (0.02, 1.40),
        (1.57, 1.88),
        (3.60, 1.24),
        (4.99, 1.46),
    ]
    heads = [
        "Frozen slide & bag",
        "Front-end rules",
        "MIL predictor",
        "Paired audit",
    ]
    for i, ((x, w), hd) in enumerate(zip(cols, heads), 1):
        stage_header(bg, x, BOT, w, SH, i, hd)
    for (x, w), (nx, _) in zip(cols[:-1], cols[1:]):
        arr(bg, x + w + 0.01, BOT + SH * 0.48, nx - 0.01, BOT + SH * 0.48, lw=0.95)

    # --- Column 1: Frozen Slide & Embeddings ---
    x, w = cols[0]
    tw = w - 0.18
    th = tw * C.ASPECT
    ax_s = img_ax(fig, x + 0.09, TOP - 0.36 - th, tw, th, C.THUMB)
    x0, x1, y0, y1 = C.EXTENT
    ax_s.set_xlim(x0, x1)
    ax_s.set_ylim(y1, y0)
    crop, (zx, zy, zs) = C.zoom_crop(C.ZOOM, 72)
    ax_s.add_patch(Rectangle((zx, zy), zs, zs, fill=False, ec=S.CHARCOAL, lw=0.8))

    g = img_ax(fig, x + 0.08, BOT + 0.16, 0.45, 0.45, crop)
    for t in np.linspace(0, crop.shape[0], 7):
        g.axhline(t, color="white", lw=0.45)
        g.axvline(t, color="white", lw=0.45)
    bg.text(x + 0.58, BOT + 0.385, "Frozen encoder\nUNI2-h / Virchow2\nfull bag $B_i$",
            ha="left", va="center", fontsize=7.0, color=S.CHARCOAL, linespacing=1.18)

    # --- Column 2: Front-end & Bag-Construction Rules ---
    x, w = cols[1]
    base = C.grey(C.THUMB, lift=0.42)
    mw = 0.54
    mh = mw * C.ASPECT
    items = [
        ("largest_only", "Tissue cleanup", S.CHARCOAL, "Fragment filter /\nlargest component", 1.0),
        ("dispersed", "Bag cap & draws", S.BLUE, "Cap 512/2048 or\nK-draw pooling", 1.7),
        ("localized", "Train cap / spatial", S.RED, "Dyn-512 train cap\nor localized crop", 1.7),
    ]
    for k, (pk, title, col, sub, sc) in enumerate(items):
        yy = TOP - 0.40 - mh - k * 0.64
        draw_slide_policy(img_ax(fig, x + 0.07, yy, mw, mh), pk, col, base, scale=sc)
        mid = yy + mh / 2
        bg.text(x + 0.66, mid + 0.14, title, ha="left", va="center", fontsize=7.4, fontweight="normal", color=col)
        bg.text(x + 0.66, mid - 0.11, sub, ha="left", va="center", fontsize=7.0, color=S.CHARCOAL, linespacing=1.14)

    # --- Column 3: Frozen MIL Predictor ---
    x, w = cols[2]
    rbox(bg, x + 0.08, BOT + 0.42, w - 0.16, 1.50, fc="white", ec=S.CHARCOAL, lw=0.7, r=0.05)
    for cx in np.linspace(x + 0.17, x + 0.41, 4):
        for j in range(5):
            bg.add_patch(Rectangle((cx, BOT + 1.38 + j * 0.078), 0.05, 0.062,
                                   fc=S.BLUE if j % 2 == 0 else "#9EC5E0", ec="none", zorder=3))
    rbox(bg, x + 0.57, BOT + 1.38, 0.51, 0.40, "MIL\npool", fc=PANEL_BG, ec=S.CHARCOAL, lw=0.65, size=7.3, weight="normal", z=3)
    arr(bg, x + 0.48, BOT + 1.58, x + 0.56, BOT + 1.58, lw=0.75)
    bg.text(x + w / 2, BOT + 1.07, "Fixed $f_\\theta$ (infer.)\nor 2×2 (train×infer)", ha="center", va="center",
            fontsize=7.0, fontweight="normal", color=S.CHARCOAL, linespacing=1.18)
    bg.text(x + w / 2, BOT + 0.63, "ABMIL / TransMIL\nDSMIL", ha="center", va="center", fontsize=7.0,
            color=S.MUTED, linespacing=1.18)

    # --- Column 4: Paired Audit & Principled Mitigation (background pills, no gray dividers) ---
    x, w = cols[3]
    rbox(bg, x + 0.07, TOP - 0.74, w - 0.14, 0.41, "$\\Delta_M(\\pi) = M(\\pi) - M(\\pi_0)$\nPaired on identical slides",
         fc=ACCENT_BG, ec=S.CHARCOAL, lw=0.65, size=7.2, weight="normal")
    metrics_rows = [
        ("Ranking:", "AUROC, QWK", "white"),
        ("Fixed $\\tau$:", "BAcc, Sens, Spec,\nsmall-lesion Sens", "white"),
        ("Calib.:", "Brier, ECE, NLL", "white"),
        ("Recal.:", "L2-Platt", CLI_BG),
    ]
    for k, (h_lbl, s_lbl, rfc) in enumerate(metrics_rows):
        yy = TOP - 1.15 - k * 0.36
        rbox(bg, x + 0.06, yy, w - 0.12, 0.30, fc=rfc, ec=S.CHARCOAL if k == 3 else "none", lw=0.55, r=0.04, z=1)
        bg.text(x + 0.10, yy + 0.15, h_lbl, ha="left", va="center", fontsize=6.8,
                fontweight="bold" if k == 3 else "normal",
                color=S.GREEN if k == 3 else S.CHARCOAL, zorder=3)
        bg.text(x + 0.54, yy + 0.15, s_lbl, ha="left", va="center", fontsize=6.7, color=S.CHARCOAL, zorder=3, linespacing=1.05)

    # --- Bottom Intervention & Audit Band (arrows accurately target true workflow stage!) ---
    bg.text(0.03, 0.36, "Deployment\ncontrols", ha="left", va="center", fontsize=7.5, fontweight="bold", color=S.CHARCOAL)
    cards = [
        ("Area threshold\nper specimen type", 0.90, 1.28, 1.85),        # -> Col 2 (Front-end rules)
        ("Full-bag inference\n(5.7 ms ABMIL)", 2.28, 1.32, 3.05),  # -> Col 2 (Bag caps)
        ("L2-Platt calib.\n(val-fitted, $az+\\beta_0$)", 3.70, 1.32, 5.20),  # -> Col 4 (Paired audit)
        ("bagshift-audit CLI\n(paired audit)", 5.12, 1.33, 5.88),   # -> Col 4 (Paired audit)
    ]
    for idx, (txt, bx, bw, tx) in enumerate(cards):
        rbox(bg, bx, 0.06, bw, 0.54, txt, fc=CLI_BG, ec=S.CHARCOAL, lw=0.6, size=7.2)
        if idx == 2:
            # Clean angled connector from L2-Platt card top-right into Col 4 bottom-left (Paired audit)
            arr(bg, bx + bw * 0.85, 0.61, tx, BOT - 0.01, color=S.CHARCOAL, lw=0.75, ls=(0, (3, 2)))
        else:
            ax_x = min(max(tx, bx + 0.15), bx + bw - 0.15)
            arr(bg, ax_x, 0.61, tx, BOT - 0.01, color=S.CHARCOAL, lw=0.75, ls=(0, (3, 2)))

    S.save_figure(fig, "fig1_framework")
    print("Saved fig1_framework.{pdf,png}")


if __name__ == "__main__":
    main()
