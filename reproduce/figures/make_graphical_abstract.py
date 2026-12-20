"""Graphical Abstract for Medical Image Analysis: 3-panel clinical story.

Output: 10 x 4 in (2.5:1), 300 dpi, 3000 x 1200 px, as pdf, png, and LZW-compressed tif.
Reads directly from reproduce/results/{round6,plan_a} and bundled test_065 case assets.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style_medima as S  # noqa: E402
import case_loader as C  # noqa: E402

S.configure()


def rbox(ax, x, y, w, h, fc="white", ec=S.LIGHT, lw=1.0, r=0.10, z=0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z))


def main() -> None:
    pf = S.load_json(S.PA / "panda_frontend/summary.json")["section3_frontend_cleanup"]["rules"]
    pn = S.load_json(S.PA / "revision_t1t2/panda_native_clam_spotcheck.json")["full_testset_unbiased_ht_estimates"]
    da = S.load_json(S.RESULTS / "draw_aggregation_summary.json")["CAMELYON16_UNI2"]["mean"]
    c17_u = S.load_json(S.PA / "revision_t1t2/c17_unified_r6_full_alignment.json")["table4_and_s9_and_fig4b"]
    r2_c4 = S.load_json(S.PA / "revision_r2/r2_revision_truth.json")["C004_symmetric_calibration_and_spec95"]["CAMELYON17"]
    m2_all = S.load_json(S.PA / "m2_calibration/summary.json")
    m2 = c17_u["m2_cross_arch_with_joint_holm"]["CAMELYON17"]
    cb_dsmil = m2_all["calibration_benchmark"]["CAMELYON17"]["dsmil__M2_dyn512_fullval"]["methods"]
    tm = S.load_json(S.RESULTS / "frontend_shift_c/p0d_records/timing_c16_uni2_vectorized.json")["metrics"]

    emp_phys = pf["CLAM100_phys"]["retention"]["overall"]["empty_bags_pct"]
    emp_pix = pf["CLAM100_pixel"]["retention"]["overall"]["empty_bags_pct"]
    nat_phys = pn["native_CLAM100_phys"]["overall"]["ht_empty_rate_pct"]
    nat_pix = pn["native_CLAM100_pixel"]["overall"]["ht_empty_rate_pct"]
    d_auroc_10 = da["d_auroc"]["estimate"]
    d_sens_10 = da["d_sens"]["estimate"]
    d_mic_10 = da["d_small_sens"]["estimate"]
    d_spec_dsmil = m2["dsmil"]["fixed_05"]["spec"]["estimate"]
    d_spec_trans = m2["transmil"]["fixed_05"]["spec"]["estimate"]

    dsmil_raw_ece = float(cb_dsmil["raw"]["ece"])
    dsmil_ts_ece = float(cb_dsmil["ts"]["ece"])
    dsmil_pl_ece = float(cb_dsmil["platt"]["ece"])
    dsmil_raw_br = float(cb_dsmil["raw"]["brier"])
    dsmil_pl_br = float(cb_dsmil["platt"]["brier"])
    dsmil_pl_bacc = float(cb_dsmil["platt"]["bacc"])
    dsmil_fp_bacc = float(r2_c4["architectures"]["dsmil"]["symmetric_platt_tau05"]["cells"]["Full_Platt"]["bacc"]["estimate"])

    t_full = tm["mil_ms_full_h2d_gpu"]["median"]
    t_kc = tm["select_ms_kcenter_512_gpu"]["median"]

    W, H = 10.0, 4.0
    fig = plt.figure(figsize=(W, H))
    bg = fig.add_axes([0, 0, 1, 1], zorder=-1)
    bg.set_xlim(0, W)
    bg.set_ylim(0, H)
    bg.axis("off")

    # Top Banner
    bg.text(0.24, 3.74, "BagShift: Auditing Front-End Bag Construction & Calibration Shift in Whole-Slide MIL",
            fontsize=14.4, fontweight="bold", color=S.CHARCOAL, va="center")
    bg.text(0.24, 3.43, "Identical slides & frozen embeddings: paired inference audits and 2×2 training×inference calibration analysis",
            fontsize=9.8, color=S.MUTED, va="center")

    # 3 Clean Academic Panels (crisp thin black borders, light background blocks)
    rbox(bg, 0.20, 0.16, 2.98, 3.06, fc=S.ZEBRA, ec=S.CHARCOAL, lw=0.8, r=0.06)
    rbox(bg, 3.38, 0.16, 3.32, 3.06, fc=S.ZEBRA, ec=S.CHARCOAL, lw=0.8, r=0.06)
    rbox(bg, 6.90, 0.16, 2.90, 3.06, fc="#ECF7F2", ec=S.CHARCOAL, lw=0.8, r=0.06)

    # Sharp pure-black arrows between panels
    for x0, x1 in ((3.19, 3.37), (6.71, 6.89)):
        bg.add_patch(FancyArrowPatch((x0, 1.70), (x1, 1.70), arrowstyle="-|>",
                                     mutation_scale=12, color=S.CHARCOAL, lw=1.2, zorder=5))

    # ==================== PANEL 1: Specimen Scale ====================
    bg.text(0.32, 3.02, "1. Resection Defaults Fail Biopsies",
            fontsize=10.5, fontweight="bold", color=S.BLUE, va="center")

    lesion = np.asarray(C.Image.open(C.CASE / "test_065_lesion_layer.png"), float)[..., 3:] / 255.0
    slide_img = C.THUMB * (1 - 0.85 * lesion) + np.asarray(C.to_rgb(S.LESION)) * (0.85 * lesion)
    sw = 1.44
    sh = sw * C.ASPECT
    ax_im = fig.add_axes([0.32 / W, 1.80 / H, sw / W, sh / H])
    ax_im.imshow(slide_img, interpolation="lanczos")
    x0, x1, y0, y1 = C.EXTENT
    ax_im.set_xlim(x0, x1)
    ax_im.set_ylim(y1, y0)
    ax_im.axis("off")
    bg.text(1.86, 2.58, "Resection (79.7 mm²)\nCLAM100: 0% empty\n+0.01 AUROC",
            fontsize=8.4, color=S.CHARCOAL, va="top", ha="left", linespacing=1.28)

    # Paired horizontal bars: grid vs native CLAM empty rates so 8.4% native is directly visible
    ax_p1 = fig.add_axes([0.128, 0.135, 0.174, 0.275])
    ax_p1.set_facecolor(S.ZEBRA)
    S.add_grid(ax_p1, axis="x")
    y1_pos = np.array([2.0, 1.0, 0.0])
    v1_grid = [0.0, emp_phys, emp_pix]
    v1_nat = [0.0, nat_phys, nat_pix]
    h = 0.34
    ax_p1.barh(y1_pos + h / 2, v1_grid, height=h, color=S.BLUE, label="Grid", zorder=2)
    ax_p1.barh(y1_pos - h / 2, v1_nat, height=h, color=S.RED, label="Native", zorder=2)
    ax_p1.set_yticks(y1_pos)
    ax_p1.set_yticklabels(["C16", "PANDA\nphys.", "PANDA\n20× px"], fontsize=8.4)
    ax_p1.set_xlim(0, 86)
    ax_p1.set_xticks([0, 30, 60])
    ax_p1.tick_params(axis="x", labelsize=8.4)
    ax_p1.set_xlabel("Empty bags (%)", fontsize=8.6, labelpad=1.5)
    ax_p1.text(1.5, 2.0, "0.0%", va="center", ha="left", fontsize=8.4, color=S.GREEN)
    ax_p1.text(nat_phys + 1.8, 1.0, f"{emp_phys:.1f}% / {nat_phys:.1f}%", va="center", ha="left", fontsize=8.3, color=S.CHARCOAL)
    ax_p1.text(nat_pix + 1.8, 0.0, f"{emp_pix:.0f}% / {nat_pix:.0f}%", va="center", ha="left", fontsize=8.3, fontweight="bold", color=S.RED)
    ax_p1.legend(loc="upper right", fontsize=8.0, handlelength=1.0, handletextpad=0.3, labelspacing=0.15)
    S.despine_forest(ax_p1)

    # ==================== PANEL 2: AUROC Hides Collapse ====================
    bg.text(3.54, 3.02, "2. AUROC Hides Operating-Point Collapse",
            fontsize=10.8, fontweight="bold", color=S.RED, va="center")

    ax_p2 = fig.add_axes([0.478, 0.135, 0.175, 0.56])
    ax_p2.set_facecolor(S.ZEBRA)
    S.add_grid(ax_p2, axis="x")
    items2 = [
        ("10-draw ΔAUROC", d_auroc_10, S.BLUE),
        ("10-draw ΔSens", d_sens_10, S.RED),
        ("10-draw ΔMicro", d_mic_10, S.RED),
        ("M2 TransMIL ΔSpec", d_spec_trans, S.PURPLE),
        ("M2 DSMIL ΔSpec", d_spec_dsmil, S.PURPLE),
    ]
    y2 = np.arange(len(items2))[::-1]
    vals2 = [it[1] for it in items2]
    cols2 = [it[2] for it in items2]
    ax_p2.axvline(0, color=S.CHARCOAL, lw=0.9)
    ax_p2.barh(y2, vals2, height=0.58, color=cols2, zorder=2)
    ax_p2.plot(vals2[0], y2[0], marker="o", color=S.BLUE, ms=6.2, zorder=4)
    for yp, vv, cc in zip(y2, vals2, cols2):
        txt = (f"{vv:+.2f}" if abs(vv) < 1 else f"{vv:.1f}").replace("-", "\u2212")
        if vv < -16:
            ax_p2.text(vv + 1.4, yp, txt, ha="left", va="center", fontsize=8.8, fontweight="bold", color="white")
        else:
            ax_p2.text(vv - 1.5, yp, txt, ha="right", va="center", fontsize=8.8, color=cc)

    ax_p2.set_yticks(y2)
    ax_p2.set_yticklabels([it[0] for it in items2], fontsize=8.8)
    ax_p2.set_xlim(-43, 3)
    ax_p2.set_xticks([-40, -20, 0])
    ax_p2.tick_params(axis="x", labelsize=8.4)
    ax_p2.set_xlabel("Change vs. full bag (×100)", fontsize=8.6, labelpad=2)
    S.despine_forest(ax_p2)

    # ==================== PANEL 3: L2-Platt Rescue & CLI ====================
    bg.text(7.06, 3.02, "3. Principled Rescue & Audit CLI",
            fontsize=10.8, fontweight="bold", color=S.GREEN, va="center")

    ax_p3 = fig.add_axes([0.752, 0.44, 0.212, 0.26])
    ax_p3.set_facecolor("#ECF7F2")
    S.add_grid(ax_p3, axis="y")
    m_lbls = ["Raw", "TS", "L2-Platt"]
    m_vals = [dsmil_raw_ece, dsmil_ts_ece, dsmil_pl_ece]
    m_cols = [S.MUTED, S.RED, S.GREEN]
    xb = np.arange(3)
    ax_p3.bar(xb, m_vals, width=0.55, color=m_cols, zorder=2)
    for xi, vv, cc in zip(xb, m_vals, m_cols):
        ax_p3.text(xi, vv + 0.008, f"{vv:.4f}", ha="center", va="bottom", fontsize=8.3,
                   fontweight="bold" if xi == 2 else "normal", color=cc)
    ax_p3.set_xticks(xb)
    ax_p3.set_xticklabels(m_lbls, fontsize=8.8)
    ax_p3.set_ylim(0, 0.23)
    ax_p3.set_yticks([0.0, 0.1, 0.2])
    ax_p3.tick_params(axis="y", labelsize=8.4)
    ax_p3.set_ylabel("C17 DSMIL ECE", fontsize=8.4)

    # Readable >= 8.8 pt bullets for ScienceDirect thumbnail clarity
    bg.text(7.04, 1.38, f"L2-Platt: Brier {dsmil_raw_br:.3f} to {dsmil_pl_br:.3f}",
            fontsize=8.8, color=S.CHARCOAL, va="center")
    bg.text(7.04, 1.09, f"BAcc {dsmil_pl_bacc:.1f}% (Full+Platt {dsmil_fp_bacc:.1f}%)",
            fontsize=8.8, color=S.GREEN, fontweight="bold", va="center")
    bg.text(7.04, 0.79, f"Full ABMIL {t_full:.2f} ms vs. k-ctr {t_kc:.1f} ms",
            fontsize=8.6, color=S.CHARCOAL, va="center")
    rbox(bg, 7.03, 0.26, 2.64, 0.36, fc="white", ec=S.CHARCOAL, lw=0.75, r=0.05, z=2)
    bg.text(8.35, 0.44, "$ bagshift-audit run -c audit.yaml",
            fontsize=8.4, family="monospace", color=S.CHARCOAL, ha="center", va="center", zorder=3)

    out_dir = S.FIG_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"graphical_abstract.{ext}", dpi=300)
    plt.close(fig)
    with Image.open(out_dir / "graphical_abstract.png") as im:
        im.convert("RGB").save(out_dir / "graphical_abstract.tif", compression="tiff_lzw", dpi=(300, 300))
        assert im.size == (3000, 1200), f"Expected 3000x1200, got {im.size}"
    print(f"Saved graphical_abstract.{{pdf,png,tif}} (3000x1200, 300 dpi) in {out_dir}")


if __name__ == "__main__":
    main()
