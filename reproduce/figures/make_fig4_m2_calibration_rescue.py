"""Figure 4: Cross-architecture M2 (dyn-512 -> full) calibration gap, logit decomposition & calibration.

Panel a: C17 LOCO M2 delta across ABMIL (Unified), TransMIL, DSMIL (bag_only & dual_avg_logits):
         AUROC stays flat/positive (+1.00) while Specificity drops (-1.8 to -13.6).
         Labels follow Table 4A: bold if both tests pass Holm, a circle if only the two-layer bootstrap does.
Panel b: Full-bag cross-regime logit gap (Dyn512@Full - Full@Full; top) versus smaller
         within-model expansion logit shift (Dyn512@Full - Dyn512@512; bottom) across
         Unified ABMIL, TransMIL, and DSMIL (loaded from closure_derived_stats.json), on one vertical scale.
Panel c: Validation-fitted calibration (Raw / TS / L2-Platt / BS-Cal) on C17 M2 (3 archs)
         and k-center 512 (2 archs): TS worsens ECE while L2-Platt improves drifted regimes.
         Vertical ticks: uncalibrated full-bag ECE of the same architecture.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style_medima as S  # noqa: E402

sys.path.insert(0, str(S.ROOT / "src"))
from bagshift.stats import holm_bonferroni  # noqa: E402

S.configure()


def two_test_marks(metric: str) -> dict[str, tuple[str, str]]:
    """Font weight and suffix of the M2 Raw vs. full-bag labels (three-architecture Holm family of Table 4A)."""
    hier = S.load_json(S.PA / "revision_truth/hierarchical_m2_bootstrap.json")["camelyon17_three_arch"]["architectures"]
    cells = {a.removesuffix("_unified"): b["m2_raw_vs_full_raw"][metric] for a, b in hier.items()}
    p_seed = holm_bonferroni([stats.ttest_1samp(list(c["per_seed_values"].values()), 0.0).pvalue for c in cells.values()])
    marks = {}
    for (arch, c), p in zip(cells.items(), p_seed):
        boot = c["p_holm_2layer"] < 0.05
        marks[arch] = ("bold" if boot and p < 0.05 else "normal", "°" if boot and p >= 0.05 else "")
    return marks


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

    marks = {m: two_test_marks(m) for m in ("auroc", "spec")}
    for i, arch in enumerate(archs):
        (auc_weight, auc_mark), (spec_weight, spec_mark) = (marks[m].get(arch, ("normal", "")) for m in ("auroc", "spec"))
        auc_txt = f"{d_auc[i]:+.1f}".replace("-", "\u2212") + auc_mark
        spec_txt = f"{d_spec[i]:.1f}".replace("-", "\u2212") + spec_mark
        # Place near-zero negative ΔAUROC labels cleanly above the zero axis to avoid touching ΔBAcc bar
        y_auc = max(d_auc[i], 0.0) + 0.35
        ax_a.text(x[i] - bw, y_auc, auc_txt, ha="center", va="bottom",
                  fontsize=7.0, color=S.BLUE, fontweight=auc_weight)
        ax_a.text(x[i] + bw, d_spec[i] - 0.45, spec_txt, ha="center", va="top",
                  fontsize=7.0, color=S.RED, fontweight=spec_weight)

    ax_a.set_ylim(-17.2, 3.8)
    ax_a.set_yticks([0, -4, -8, -12, -16])
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(albls, fontsize=7.2)
    ax_a.set_ylabel("M2 dyn-512 − full (×100)")
    ax_a.legend(loc="lower left", fontsize=7.0, handlelength=1.1, labelspacing=0.16)
    S.panel_label(ax_a, "a", "C17 LOCO M2 (Dyn−Full)", x_pt=-14, y_pt=5)

    # --- Panel b (split top: cross-regime gap Dyn@Full - Full@Full; bottom: within-model expansion Dyn@Full - Dyn@512) ---
    # Equal heights and limits: the two halves share one vertical scale.
    ax_b1 = fig.add_axes([0.415, 0.58, 0.232, 0.31])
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
                   fontsize=6.8, color=S.RED)
    ax_b1.set_xticks(x3)
    ax_b1.set_xticklabels(a3_lbls, fontsize=7.0)
    ax_b1.set_ylabel("Cross-regime Δz")
    S.panel_label(ax_b1, "b", "Cross-regime vs. expansion Δz", x_pt=-14, y_pt=5)

    ax_b2 = fig.add_axes([0.415, 0.17, 0.232, 0.31])
    S.add_grid(ax_b2, axis="y")
    neg_exp = [logit_dec[a]["neg"]["within_model_dyn_expansion_drift"] for a in a3]
    pos_exp = [logit_dec[a]["pos"]["within_model_dyn_expansion_drift"] for a in a3]
    ax_b2.axhline(0, color=S.CHARCOAL, lw=0.65)
    ax_b2.bar(x3 - w3 / 2, neg_exp, width=w3, color=S.RED, label="Neg. Δz", zorder=2)
    ax_b2.bar(x3 + w3 / 2, pos_exp, width=w3, color=S.BLUE, label="Pos. Δz", zorder=2)
    for i in range(3):
        # Two labels do not fit side by side above the bars, so the negative-slide values sit below the axis.
        ax_b2.text(x3[i] - w3 / 2, -0.3, f"+{neg_exp[i]:.2f}", ha="center", va="top", fontsize=6.8, color=S.RED)
        ax_b2.text(x3[i] + w3 / 2, pos_exp[i] + 0.22, f"+{pos_exp[i]:.2f}", ha="center", va="bottom",
                   fontsize=6.8, color=S.BLUE)
    for ax in (ax_b1, ax_b2):
        ax.set_xlim(-0.62, 2.6)
        ax.set_ylim(-2.6, 7.1)
        ax.set_yticks([-2, 0, 2, 4, 6])
    ax_b2.legend(loc="upper left", fontsize=6.8, handlelength=1.0, labelspacing=0.14)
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
        full_ece = float(m2_cross["CAMELYON17"][arch]["fixed_05"]["ece"]["full"])
        ax_c.plot([full_ece, full_ece], [y0 - 0.38, y0 + 0.38], color=S.CHARCOAL, lw=1.1, zorder=2)
    ax_c.plot([], [], marker="|", ms=8, mew=1.1, color=S.CHARCOAL, ls="none", label="Full bag")

    # Place M2 DSMIL L2-Platt callout in open whitespace on Row 1 (right of x=0.104)
    # with a thin green pointer to M2 DSMIL's L2-Platt diamond (0.0724, 1.94), leaving Raw (0.1405, 2.18) clear.
    dsmil_platt = cb["CAMELYON17"]["dsmil__M2_dyn512_fullval"]["methods"]["platt"]
    ax_c.annotate(
        f"M2 DSMIL L2-Platt:\nBrier {dsmil_platt['brier']:.4f}\nBAcc {dsmil_platt['bacc']:.2f}%",
        xy=(dsmil_platt["ece"] + 0.004, 1.90), xytext=(0.116, 1.05),
        fontsize=6.5, fontweight="normal", color=S.CHARCOAL, ha="left", va="center",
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
