"""Figure 3: Hypergeometric theory of multi-draw operating-point collapse & WOR counterfactual.

Panel a: Corollary 1 & 2 empirical vs. analytical curves across K=1..20 (b=128 & b=512):
         top sub-axis = C16 AUROC recovery (r=0.994), bottom sub-axis = sub-threshold
         sensitivity collapse to 0% (C16 12.9%->0%, C17 10.3%->0%).
Panel b: Corollary 3 empirical vs. analytical FPR avalanche on C17 LOCO (b=512):
         Max FPR (R^2=0.933) and Noisy-OR FPR (3.6%->20.5%->44.1% vs 2.6%->21.3%->44.0%, R^2=0.998).
Panel c: Equal-cardinality WOR lesion counterfactual curve (C16 & C17 LOCO) with zero label
         collisions and callout of C16 0%+1-ring floor (38/48 slides <0.1 yet AUROC 80.62).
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
    th = S.load_json(S.PA / "theory_and_debt/hypergeometric_theory.json")
    c17_u = S.load_json(S.PA / "revision_t1t2/c17_unified_r6_full_alignment.json")
    c17_s5 = c17_u["table_s5_hypergeometric_c17"]
    cf16 = S.load_json(S.R6 / "lesion_counterfactual_controls/summary.json")["without_replacement"]["CAMELYON16"]
    cf17 = c17_u["table_s13_counterfactual_c17"]["without_replacement"]
    r82 = S.load_json(S.PA / "theory_and_debt/c16_residual_82_breakdown.json")

    ks = np.array([1, 2, 5, 10, 20], dtype=float)

    def get_c16_series(budget: int):
        rows = [g for g in th["CAMELYON16"]["grid"] if g["budget"] == budget]
        rows.sort(key=lambda r: r["K"])
        return rows

    c16_128 = get_c16_series(128)
    c16_512 = get_c16_series(512)
    c17_128 = sorted(c17_s5["grid_b128"], key=lambda r: r["K"])
    c17_512 = sorted(c17_s5["grid_b512"], key=lambda r: r["K"])

    fig = plt.figure(figsize=(S.MEDIMA_DOUBLE, 2.75))

    # --- Panel a (left column, split vertically into a-top AUROC and a-bottom sub-threshold Sens) ---
    ax_a1 = fig.add_axes([0.075, 0.56, 0.245, 0.34])
    ax_a2 = fig.add_axes([0.075, 0.16, 0.245, 0.34], sharex=ax_a1)

    for rows, col, mk, lbl in (
        (c16_512, S.BLUE, "o", "C16 b=512"),
        (c16_128, S.RED, "s", "C16 b=128"),
    ):
        emp = [r["empirical_mean"]["auroc"] for r in rows]
        pred = [r["predicted"]["mean_auroc_dev_calibrated"] for r in rows]
        ax_a1.plot(ks, emp, color=col, marker=mk, ms=3.8, lw=1.2, label=lbl)
        ax_a1.plot(ks, pred, color=col, ls="--", lw=0.95, alpha=0.85)
    ax_a1.plot([], [], color=S.MUTED, ls="--", lw=0.95, label="Theory")
    ax_a1.set_xscale("log")
    ax_a1.set_xticks(ks)
    ax_a1.set_xticklabels([])
    ax_a1.minorticks_off()
    ax_a1.set_ylim(85, 101.5)
    ax_a1.set_yticks([86, 92, 98])
    ax_a1.set_ylabel("AUROC (×100)")
    ax_a1.legend(loc="lower right", fontsize=6.5, handlelength=1.2, labelspacing=0.18)
    ax_a1.text(1.05, 99.6, "r = 0.990", fontsize=6.5, color=S.CHARCOAL, ha="left", va="top")
    S.panel_label(ax_a1, "a", "Mean AUROC vs. sub-q* Sens.", x_pt=-16, y_pt=5)

    for rows, col, mk, lbl in (
        (c16_128, S.RED, "s", "C16 b=128 (n=14)"),
        (c17_128, S.PURPLE, "^", "C17 b=128 (n=26)"),
    ):
        emp_sub = [r["empirical_mean"]["sub_qstar_sens"] for r in rows]
        ax_a2.plot(ks, emp_sub, color=col, marker=mk, ms=3.8, lw=1.2, label=lbl)
    ax_a2.set_xscale("log")
    ax_a2.set_xticks(ks)
    ax_a2.set_xticklabels([str(int(k)) for k in ks])
    ax_a2.minorticks_off()
    ax_a2.set_ylim(-1.8, 17.5)
    ax_a2.set_yticks([0, 5, 10, 15])
    ax_a2.set_xlabel("Number of draws K")
    ax_a2.set_ylabel("Sub-q* Sens. (%)")
    ax_a2.legend(loc="upper right", fontsize=6.5, handlelength=1.1, labelspacing=0.18)
    ax_a2.annotate("0.0%", xy=(20, 0), xytext=(12, 4.2), fontsize=6.5, fontweight="bold", color=S.RED,
                   arrowprops=dict(arrowstyle="->", color=S.RED, lw=0.7))

    # --- Panel b: Corollary 3 C17 LOCO b=512 Max & Noisy-OR FPR avalanche ---
    ax_b = fig.add_axes([0.415, 0.16, 0.245, 0.74])
    emp_nor = [r["empirical_noisy_or"]["fpr"] for r in c17_512]
    pred_nor = [r["predicted"]["noisy_or_fpr_meanfield_threshold"] for r in c17_512]
    emp_max = [r["empirical_max"]["fpr"] for r in c17_512]
    pred_max = [r["predicted"]["max_fpr_heterogeneous_exact"] for r in c17_512]

    ax_b.plot(ks, emp_nor, color=S.RED, marker="s", ms=4.0, lw=1.25, label="Noisy-OR emp.")
    ax_b.plot(ks, pred_nor, color=S.RED, ls="--", lw=1.0, alpha=0.85, label="Noisy-OR theory")
    ax_b.plot(ks, emp_max, color=S.BLUE, marker="o", ms=4.0, lw=1.25, label="Max emp.")
    ax_b.plot(ks, pred_max, color=S.BLUE, ls="--", lw=1.0, alpha=0.85, label="Max theory")

    r2_nor = c17_s5["goodness_of_fit"]["noisy_or_fpr_meanfield"]["r2"]
    r2_max = c17_s5["goodness_of_fit"]["max_fpr_heterogeneous"]["r2"]
    ax_b.text(19.5, emp_nor[-1] + 2.0, f"{emp_nor[-1]:.1f}%", ha="right", va="bottom", fontsize=6.6, fontweight="bold", color=S.RED)
    ax_b.text(19.5, emp_max[-1] + 2.0, f"{emp_max[-1]:.1f}%", ha="right", va="bottom", fontsize=6.6, fontweight="bold", color=S.BLUE)
    ax_b.text(1.05, 38.0, f"R² = {r2_nor:.3f}\n(Noisy-OR)", fontsize=6.5, color=S.RED, ha="left", va="top")
    ax_b.text(1.05, 24.5, f"R² = {r2_max:.3f}\n(Max)", fontsize=6.5, color=S.BLUE, ha="left", va="top")

    ax_b.set_xscale("log")
    ax_b.set_xticks(ks)
    ax_b.set_xticklabels([str(int(k)) for k in ks])
    ax_b.minorticks_off()
    ax_b.set_ylim(-1, 65)
    ax_b.set_xlabel("Number of draws K (C17, b=512)")
    ax_b.set_ylabel("False positive rate (%)")
    ax_b.legend(loc="upper left", fontsize=6.5, handlelength=1.25, labelspacing=0.2)
    S.panel_label(ax_b, "b", "Corollary 2: FPR avalanche", x_pt=-16, y_pt=5)

    # --- Panel c: Equal-cardinality WOR counterfactual (zero label collision!) ---
    ax_c = fig.add_axes([0.745, 0.16, 0.245, 0.74])
    levels = ["0%", "10%", "25%", "50%", "75%", "100%"]
    x_cf = np.array([0, 10, 25, 50, 75, 100], dtype=float)
    c16_l, c17_l = cf16["levels"], cf17["levels"]

    for co_d, akey, col, mk, lbl in (
        (c16_l, "auroc", S.BLUE, "o", "C16 AUROC"),
        (c17_l, "loco_mean_auroc", S.RED, "s", "C17 LOCO AUROC"),
    ):
        y = np.array([co_d[lvl][akey]["estimate"] for lvl in levels])
        lo = np.array([co_d[lvl][akey]["ci_low"] for lvl in levels])
        hi = np.array([co_d[lvl][akey]["ci_high"] for lvl in levels])
        ax_c.fill_between(x_cf, lo, hi, color=col, alpha=0.14, lw=0)
        ax_c.plot(x_cf, y, color=col, marker=mk, ms=3.8, lw=1.2, label=lbl)

    # Also plot C16 micro sensitivity dashed to show operating-point drop directly
    y_mic = np.array([c16_l[lvl]["small_sens"]["estimate"] for lvl in levels])
    ax_c.plot(x_cf, y_mic, color=S.GREEN, marker="^", ms=3.5, lw=1.05, ls=":", label="C16 Micro-Sens.")

    ax_c.axhline(50, color=S.MUTED, ls=":", lw=0.6)
    # Clean non-colliding direct annotations
    ax_c.annotate("85.9", xy=(0, c16_l["0%"]["auroc"]["estimate"]), xytext=(6, -3),
                  textcoords="offset points", fontsize=6.5, fontweight="bold", color=S.BLUE)
    ax_c.annotate("56.7", xy=(0, c17_l["0%"]["loco_mean_auroc"]["estimate"]), xytext=(19, 36),
                  textcoords="data", fontsize=6.5, fontweight="bold", color=S.RED, ha="left", va="center",
                  arrowprops=dict(arrowstyle="->", color=S.RED, lw=0.7, shrinkA=1, shrinkB=3))
    # Highlight 0%+1-ring floor insight cleanly in upper-middle open space
    sub_auc = r82["subthreshold_rank_decomposition"]["subthreshold_lt_01_only"]["auroc"]
    ax_c.text(52, 33, f"C16 0%+1-ring:\n38/48 pos. $\\hat{{y}}<0.1$\nyet AUROC {sub_auc:.1f}",
              fontsize=6.5, color=S.CHARCOAL, ha="left", va="center",
              bbox=dict(boxstyle="round,pad=0.25", fc=S.ZEBRA, ec=S.LIGHT, lw=0.6))

    ax_c.set_xlim(-5, 106)
    ax_c.set_ylim(5, 104)
    ax_c.set_xticks([0, 25, 50, 75, 100])
    ax_c.set_xlabel("Retained tumor patches (%)")
    ax_c.set_ylabel("Score (×100)")
    ax_c.legend(loc="lower right", fontsize=6.5, handlelength=1.25, labelspacing=0.18,
                bbox_to_anchor=(1.0, 0.0))
    S.panel_label(ax_c, "c", "WOR lesion counterfactual", x_pt=-16, y_pt=5)

    S.save_figure(fig, "fig3_hypergeometric_paradox")
    print("Saved fig3_hypergeometric_paradox.{pdf,png}")


if __name__ == "__main__":
    main()
