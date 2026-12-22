"""Figure 4: Cross-architecture M2 (dyn-512 -> full) calibration gap, logit decomposition & calibration.

Panel a: C17 LOCO M2 delta across ABMIL (Unified), TransMIL, DSMIL (bag_only & dual_avg_logits):
         AUROC stays flat/positive (+1.00) while Specificity drops (-1.8 to -13.6).
Panel b: Full-bag cross-regime logit gap (Dyn512@Full - Full@Full; top) versus smaller
         within-model expansion logit shift (Dyn512@Full - Dyn512@512; bottom) across
         Unified ABMIL, TransMIL, and DSMIL (loaded from closure_derived_stats.json).
Panel c: Validation-fitted calibration (Raw / TS / L2-Platt / BS-Cal) on C17 M2 (3 archs)
         and k-center 512 (2 archs): TS worsens ECE while L2-Platt improves drifted regimes.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style_medima as S  # noqa: E402

S.configure()


def main() -> None:
    m2 = S.load_json(S.PA / "m2_calibration/summary.json")
    c17_u = S.load_json(S.PA / "revision_t1t2/c17_unified_r6_full_alignment.json")["table4_and_s9_and_fig4b"]
    logit_dec = S.load_json(S.PA / "revision_truth/closure_derived_stats.json")["c17_logit_decomposition"]
    m2_cross = c17_u["m2_cross_arch_with_joint_holm"]
    cb = m2["calibration_benchmark"]
    cb_c17_abmil = c17_u["c17_abmil_calibration_benchmark"]

    fig = plt.figure(figsize=(S.MEDIMA_DOUBLE, 2.88))

    # --- Panel a: Cross-arch M2 collapse on C17 LOCO ---
    ax_a = fig.add_axes([0.072, 0.17, 0.265, 0.72])
    S.add_grid(ax_a, axis="y")
    archs = ["abmil", "transmil", "dsmil", "dsmil_official"]
    albls = ["ABMIL", "TransMIL", "DSMIL\n(bag)", "DSMIL\n(dual)"]
    x = np.arange(len(archs))
    bw = 0.25

    d_auc = [m2_cross["CAMELYON17"][a]["fixed_05"]["auroc"]["estimate"] for a in archs]
    d_bacc = [m2_cross["CAMELYON17"][a]["fixed_05"]["bacc"]["estimate"] for a in archs]
    d_spec = [m2_cross["CAMELYON17"][a]["fixed_05"]["spec"]["estimate"] for a in archs]

    ax_a.axhline(0, color=S.CHARCOAL, lw=0.7, zorder=2)
    ax_a.bar(x - bw, d_auc, width=bw, color=S.BLUE, label="ΔAUROC", zorder=2)
    ax_a.bar(x, d_bacc, width=bw, color=S.AMBER, label="ΔBAcc", zorder=2)
    ax_a.bar(x + bw, d_spec, width=bw, color=S.RED, label="ΔSpec.", zorder=2)

    for i in range(len(archs)):
        auc_txt = f"{d_auc[i]:+.1f}".replace("-", "\u2212")
        spec_txt = f"{d_spec[i]:.1f}".replace("-", "\u2212")
        # Place near-zero negative ΔAUROC labels cleanly above the zero axis to avoid touching ΔBAcc bar
        y_auc = max(d_auc[i], 0.0) + 0.35
        ax_a.text(x[i] - bw, y_auc, auc_txt, ha="center", va="bottom",
                  fontsize=7.0, color=S.BLUE, fontweight="bold")
        ax_a.text(x[i] + bw, d_spec[i] - 0.45, spec_txt, ha="center", va="top",
                  fontsize=7.0, color=S.RED, fontweight="bold")

    ax_a.set_ylim(-17.2, 3.8)
    ax_a.set_yticks([0, -4, -8, -12, -16])
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(albls, fontsize=7.2)
    ax_a.set_ylabel("M2 dyn-512 − full (×100)")
    ax_a.legend(loc="lower left", fontsize=7.0, handlelength=1.1, labelspacing=0.16)
    S.panel_label(ax_a, "a", "C17 LOCO M2 (Dyn−Full)", x_pt=-14, y_pt=5)

    # --- Panel b (split top: cross-regime gap Dyn@Full - Full@Full; bottom: within-model expansion Dyn@Full - Dyn@512) ---
    ax_b1 = fig.add_axes([0.415, 0.57, 0.232, 0.32])
    S.add_grid(ax_b1, axis="y")
    a3 = ["abmil", "transmil", "dsmil"]
    a3_lbls = ["ABMIL", "TransMIL", "DSMIL"]
    neg_dz = [logit_dec[a]["neg"]["cross_regime_full_bag_gap"] for a in a3]
    pos_dz = [logit_dec[a]["pos"]["cross_regime_full_bag_gap"] for a in a3]
    x3 = np.arange(3)
    w3 = 0.33
    ax_b1.axhline(0, color=S.CHARCOAL, lw=0.65)
    ax_b1.bar(x3 - w3 / 2, neg_dz, width=w3, color=S.RED, label="Neg. Δz", zorder=2)
    ax_b1.bar(x3 + w3 / 2, pos_dz, width=w3, color=S.BLUE, label="Pos. Δz", zorder=2)
    for i in range(3):
        ax_b1.text(x3[i] - w3 / 2, neg_dz[i] + 0.22, f"+{neg_dz[i]:.2f}", ha="center", va="bottom",
                   fontsize=6.8, color=S.RED, fontweight="bold")
    ax_b1.set_ylim(-2.6, 7.1)
    ax_b1.set_yticks([-2, 0, 2, 4, 6])
    ax_b1.set_xticks(x3)
    ax_b1.set_xticklabels(a3_lbls, fontsize=7.0)
    ax_b1.set_ylabel("Cross-regime Δz")
    ax_b1.legend(loc="upper left", fontsize=6.6, handlelength=1.0, labelspacing=0.14)
    S.panel_label(ax_b1, "b", "Cross-regime vs. expansion Δz", x_pt=-14, y_pt=5)

    ax_b2 = fig.add_axes([0.415, 0.17, 0.232, 0.30])
    S.add_grid(ax_b2, axis="y")
    neg_exp = [logit_dec[a]["neg"]["within_model_dyn_expansion_drift"] for a in a3]
    pos_exp = [logit_dec[a]["pos"]["within_model_dyn_expansion_drift"] for a in a3]
    ax_b2.axhline(0, color=S.CHARCOAL, lw=0.65)
    ax_b2.bar(x3 - w3 / 2, neg_exp, width=w3, color=S.RED, zorder=2)
    ax_b2.bar(x3 + w3 / 2, pos_exp, width=w3, color=S.BLUE, zorder=2)
    for i in range(3):
        ax_b2.text(x3[i] - w3 / 2 - 0.05, neg_exp[i] + 0.14, f"+{neg_exp[i]:.2f}", ha="center", va="bottom",
                   fontsize=6.5, color=S.RED, fontweight="bold")
        ax_b2.text(x3[i] + w3 / 2 + 0.03, pos_exp[i] + 0.14, f"+{pos_exp[i]:.2f}", ha="center", va="bottom",
                   fontsize=6.5, color=S.BLUE)
    ax_b2.set_ylim(-0.35, 3.45)
    ax_b2.set_yticks([0, 1, 2, 3])
    ax_b2.set_xticks(x3)
    ax_b2.set_xticklabels(a3_lbls, fontsize=7.0)
    ax_b2.set_xlabel("Dyn@Full − Dyn@512 (within-model)")
    ax_b2.set_ylabel("Expansion Δz")

    # --- Panel c: Zero-leakage calibration rescue (ALL data points 100% unobstructed!) ---
    ax_c = fig.add_axes([0.728, 0.17, 0.262, 0.72])
    S.add_grid(ax_c, axis="x")
    groups = [
        ("abmil", "M2_dyn512_fullval", "M2\nABMIL"),
        ("transmil", "M2_dyn512_fullval", "M2\nTransMIL"),
        ("dsmil", "M2_dyn512_fullval", "M2\nDSMIL"),
        ("abmil", "KCenter512_matchedval", "k-ctr\nABMIL"),
        ("dsmil", "KCenter512_matchedval", "k-ctr\nDSMIL"),
    ]
    methods = [
        ("raw", "Raw", S.LIGHT, "o"),
        ("ts", "TS", S.AMBER, "s"),
        ("platt", "L2-Platt", S.GREEN, "D"),
        ("bscal_full", "BS-Cal", S.BLUE, "^"),
    ]
    yg = np.arange(len(groups))[::-1]
    for yi in yg:
        if yi % 2 == 0:
            ax_c.axhspan(yi - 0.45, yi + 0.45, color=S.ZEBRA, lw=0, zorder=0)

    offsets = {"raw": 0.18, "ts": 0.06, "platt": -0.06, "bscal_full": -0.18}
    for row_i, (arch, reg, _) in enumerate(groups):
        y0 = yg[row_i]
        m_dict = cb_c17_abmil[f"{arch}__{reg}"]["methods"] if arch == "abmil" else cb["CAMELYON17"][f"{arch}__{reg}"]["methods"]
        raw_v = float(m_dict["raw"]["ece"])
        platt_v = float(m_dict["platt"]["ece"])
        ax_c.plot([platt_v, raw_v], [y0, y0], color=S.LIGHT, lw=1.1, zorder=1)
        for mk, mlbl, col, mkr in methods:
            val = float(m_dict[mk]["ece"])
            ax_c.plot(val, y0 + offsets[mk], marker=mkr, color=S.CHARCOAL if mk == "raw" else col,
                      mfc=col if mk != "raw" else "white", ms=4.5, ls="none",
                      label=mlbl if row_i == 0 else None, zorder=3)
    full_dsmil_ece = m2["m2_cross_arch"]["CAMELYON17"]["dsmil"]["fixed_05"]["ece"]["full"]
    ax_c.axvline(full_dsmil_ece, color=S.MUTED, ls=":", lw=0.85)
    ax_c.text(full_dsmil_ece + 0.002, 4.46, "Full ref.", fontsize=6.9, color=S.MUTED, va="top", ha="left")

    # Place M2 DSMIL L2-Platt callout in open whitespace on Row 1 (right of x=0.104)
    # with a thin green pointer to M2 DSMIL's L2-Platt diamond (0.0724, 1.94), leaving Raw (0.1405, 2.18) clear.
    dsmil_platt_ece = float(cb["CAMELYON17"]["dsmil__M2_dyn512_fullval"]["methods"]["platt"]["ece"])
    ax_c.annotate(
        "M2 DSMIL L2-Platt:\nBrier 0.0503\nBAcc 92.88%",
        xy=(dsmil_platt_ece + 0.004, 1.90), xytext=(0.116, 1.05),
        fontsize=6.5, fontweight="normal", color=S.GREEN, ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="#E8F5F0", ec=S.GREEN, lw=0.55),
        arrowprops=dict(arrowstyle="->", color=S.GREEN, lw=0.75, connectionstyle="arc3,rad=-0.18", shrinkA=1, shrinkB=2),
        zorder=4,
    )
    ax_c.text(0.193, 4.38, "BS-Cal: c>0\nvia N–y prior", fontsize=6.8, style="italic",
              color=S.MUTED, ha="right", va="top", linespacing=1.15)

    ax_c.set_yticks(yg)
    ax_c.set_yticklabels([g[2] for g in groups], fontsize=7.2)
    ax_c.set_ylim(-0.55, len(groups) - 0.45)
    ax_c.set_xlim(0.055, 0.196)
    ax_c.set_xticks([0.06, 0.10, 0.14, 0.18])
    ax_c.set_xlabel("Test ECE (0–1, lower better)")
    S.despine_forest(ax_c)
    ax_c.legend(loc="lower right", fontsize=6.8, ncol=2, handletextpad=0.2, columnspacing=0.5,
                bbox_to_anchor=(1.02, -0.02))
    S.panel_label(ax_c, "c", "Validation-fitted calibration", x_pt=-14, y_pt=5)

    S.save_figure(fig, "fig4_m2_calibration_rescue")
    print("Saved fig4_m2_calibration_rescue.{pdf,png}")


if __name__ == "__main__":
    main()
