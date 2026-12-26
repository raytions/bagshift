"""Figure 6: Controlled spatial coverage, equal-stratified failure & RTX 3090 latency paradox.

Panel a: Unified-style forest plot (matching Fig. 5 zebra stripes & typography) across 4 cohorts
         (PANDA untruncated, C16 UNI2-h, C16 Virchow2, C17 LOCO, CPTAC untruncated) comparing
         Localized collapse, Pre-encoding component equal-stratified failure (-7.69 AUROC / -21.56 Micro-Sens),
         and Post-encoding k-center tradeoffs (+8.68 C16, +12.70 C17 vs -1.39 PANDA QWK, -4.78 CPTAC BAcc).
Panel b: RTX 3090 vectorized per-slide latency horizontal bar chart contrasting Full-bag MIL
         (ABMIL 0.95/5.67 ms, DSMIL 1.29 ms, TransMIL 8.30 ms) against 10-draw (15.9 ms) and
         feature k-center 512 (47.3 ms, 8.3x slower than full ABMIL).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style_medima as S  # noqa: E402

S.configure()


def main() -> None:
    eq = S.load_json(S.PA / "panda_frontend/equal_stratified_comparison.json")
    t5 = S.load_json(S.PA / "revision_t1t2/table5_pool_unification.json")
    cu = t5["cptac_untruncated"]["groups"]["ref_3seed"]
    enc = S.load_json(S.R6 / "encoders.json")["auroc"]
    xsel_c17 = S.load_json(S.PA / "theory_and_debt/xsel_c17_fixed.json")["loco_mean_unified_stats"]
    tm = S.load_json(S.RESULTS / "frontend_shift_c/p0d_records/timing_c16_uni2_vectorized.json")["metrics"]
    ma = S.load_json(S.RESULTS / "medima_arch/summary.json")

    def eq_c(lst, pol, metric):
        r = next(x for x in lst if x["policy"] == pol)[metric]
        return r["delta"], r["ci_95"][0], r["ci_95"][1], r["significant_holm_0.05"]

    enc_m = {r["id"]: r for r in enc["contrasts"]}
    c17_m = {r["id"]: r for r in xsel_c17["contrasts"]["auroc"]}

    # Rows for Panel a: (label, list of (policy_key, delta, lo, hi, sig_holm))
    def enc_pt(cid):
        r = enc_m[cid]
        return r["delta"] * 100, r["ci_95"][0] * 100, r["ci_95"][1] * 100, r["significant_holm_0.05"]

    p_c = t5["panda_untruncated_same_pool"]["contrasts_vs_dispersed_holm5"]
    cp_loc = cu["contrasts"]["localized_128_full - dispersed_128_full"]["bacc"]
    cp_kc = cu["contrasts"]["kcenter_128_full - dispersed_128_full"]["bacc"]
    c17_loc = c17_m["abmil_unified:localized-dispersed"]
    c17_st = c17_m["abmil_unified:stratified-dispersed"]
    c17_kc = c17_m["abmil_unified:kcenter-dispersed"]

    rows = [
        ("PANDA (QWK)\nuntruncated", [
            ("localized", *eq_c(p_c, "localized", "qwk")),
            ("stratified", *eq_c(p_c, "spatial_stratified", "qwk")),
            ("equal_comp", *eq_c(p_c, "component_equal_stratified", "qwk")),
            ("kcenter", *eq_c(p_c, "feature_kcenter", "qwk")),
        ]),
        ("C16 UNI2-h\n(AUROC, b=128)", [
            ("localized", *enc_pt("uni2_reference:localized-disp")),
            ("stratified", *eq_c(eq["camelyon16_round6"]["budget_128"]["contrasts_vs_dispersed_holm"], "spatial_stratified", "auroc")),
            ("equal_comp", *eq_c(eq["camelyon16_round6"]["budget_128"]["contrasts_vs_dispersed_holm"], "component_equal_stratified", "auroc")),
            ("kcenter", *eq_c(eq["camelyon16_round6"]["budget_128"]["contrasts_vs_dispersed_holm"], "feature_kcenter", "auroc")),
        ]),
        ("C16 Virchow2\n(AUROC, b=128)", [
            ("localized", *enc_pt("virchow2_reference:localized-disp")),
            ("stratified", *enc_pt("virchow2_reference:stratified-disp")),
            ("kcenter", *enc_pt("virchow2_reference:kcenter-disp")),
        ]),
        ("C17 LOCO\n(AUROC, b=128)", [
            ("localized", c17_loc["delta"], c17_loc["ci_95"][0], c17_loc["ci_95"][1], c17_loc["significant_holm_0.05"]),
            ("stratified", c17_st["delta"], c17_st["ci_95"][0], c17_st["ci_95"][1], c17_st["significant_holm_0.05"]),
            ("kcenter", c17_kc["delta"], c17_kc["ci_95"][0], c17_kc["ci_95"][1], c17_kc["significant_holm_0.05"]),
        ]),
        ("CPTAC untrunc.\n(BAcc)", [
            ("localized", cp_loc["estimate"], cp_loc["ci_low"], cp_loc["ci_high"], cp_loc["sig_holm_vs_disp2"]),
            ("kcenter", cp_kc["estimate"], cp_kc["ci_low"], cp_kc["ci_high"], cp_kc["sig_holm_vs_disp2"]),
        ]),
    ]

    fig = plt.figure(figsize=(S.MEDIMA_DOUBLE, 3.12))
    ax_a = fig.add_axes([0.165, 0.23, 0.405, 0.67])
    S.add_grid(ax_a, axis="x")

    n_rows = len(rows)
    ys = list(range(n_rows))[::-1]
    offsets = {"localized": 0.27, "stratified": 0.09, "equal_comp": -0.09, "kcenter": -0.27}
    labels_pol = {
        "localized": ("Localized", S.RED, "s"),
        "stratified": ("Spatial strat.", S.GREEN, "^"),
        "equal_comp": ("Comp. eq.-strat.", S.AMBER, "P"),
        "kcenter": ("Feature k-center", S.PURPLE, "v"),
    }

    for y, (_, pts) in zip(ys, rows):
        if y % 2 == 0:
            ax_a.axhspan(y - 0.48, y + 0.48, color=S.ZEBRA, lw=0, zorder=0)
        for pkey, d, lo, hi, sig in pts:
            _, col, mk = labels_pol[pkey]
            yy = y + offsets[pkey]
            ax_a.errorbar(
                d, yy, xerr=[[d - lo], [hi - d]],
                fmt=mk, color=col, ms=4.4, lw=S.ELW, capsize=0,
                mfc=col if sig else "white", zorder=3,
            )

    def tag(row: int, pkey: str, color: str, dx: float = 0.0, dy: float = -0.14, ha: str = "center", va: str = "top") -> None:
        d = next(pt[1] for pt in rows[row][1] if pt[0] == pkey)
        ax_a.text(d + dx, ys[row] + offsets[pkey] + dy, f"{d:+.2f}".replace("-", "−"), fontsize=7.0,
                  fontweight="bold", color=color, ha=ha, va=va)

    tag(0, "kcenter", S.PURPLE, dx=-1.8, dy=0.07, ha="right", va="center")
    tag(1, "equal_comp", "#9A6000")  # darker amber: 7 pt text needs more contrast than the marker
    tag(1, "kcenter", S.PURPLE)
    tag(3, "kcenter", S.PURPLE)
    tag(4, "kcenter", S.PURPLE, dx=-2.4, dy=0.0, ha="right", va="center")

    ax_a.axvline(0, color=S.MUTED, lw=0.7, ls="--", zorder=1)
    ax_a.set_yticks(ys)
    ax_a.set_yticklabels([r[0] for r in rows], fontsize=7.2)
    ax_a.set_ylim(-0.55, n_rows - 0.45)
    ax_a.set_xlim(-27, 21)
    ax_a.set_xticks([-20, -10, 0, 10, 20])
    ax_a.set_xlabel("Selector − dispersed-128 (points, ×100)")
    S.despine_forest(ax_a)
    S.panel_label(ax_a, "a", "Spatial coverage & equal-stratified failure", x_pt=-22, y_pt=5)

    # Include explicit filled/open Holm significance legend items, centered under Panel a
    handles = [
        Line2D([], [], marker=mk, color=col, ls="", ms=4.4, label=lbl)
        for _, (lbl, col, mk) in labels_pol.items()
    ] + [
        Line2D([], [], marker="o", color=S.CHARCOAL, mfc=S.CHARCOAL, ls="", ms=4.3, label=r"Filled: $p_{\mathrm{Holm}}<0.05$"),
        Line2D([], [], marker="o", color=S.CHARCOAL, mfc="white", ls="", ms=4.3, label="Open: n.s."),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7.0,
               handletextpad=0.25, columnspacing=0.9, bbox_to_anchor=(0.35, 0.002))

    # --- Panel b: RTX 3090 latency paradox horizontal bars ---
    ax_b = fig.add_axes([0.762, 0.23, 0.228, 0.67])
    S.add_grid(ax_b, axis="x")
    # Same colours as Panel a: k-center purple, random (dispersed) draws blue; full bags dark gray.
    bars = [
        ("Full ABMIL (GPU)", tm["mil_ms_full_gpu_resident"]["median"], S.MUTED),
        ("Full DSMIL (GPU)", ma["c16_dsmil"]["full"]["ms"], S.MUTED),
        ("Full ABMIL (H2D+GPU)", tm["mil_ms_full_h2d_gpu"]["median"], S.MUTED),
        ("Full TransMIL (GPU)", ma["c16_transmil"]["full"]["ms"], S.MUTED),
        ("k-center 128 (GPU)", tm["select_ms_kcenter_128_gpu"]["median"], S.PURPLE),
        ("10-draw cap-512", tm["total_ms_random512_10draw_gpu"]["median"], S.BLUE),
        ("k-center 512 (GPU)", tm["select_ms_kcenter_512_gpu"]["median"], S.PURPLE),
    ]
    yb = np.arange(len(bars))[::-1]
    vals = [b[1] for b in bars]
    cols = [b[2] for b in bars]
    ax_b.barh(yb, vals, height=0.62, color=cols, edgecolor="none", zorder=2)

    ratio = vals[-1] / tm["mil_ms_full_h2d_gpu"]["median"]
    for y, v in zip(yb, vals):
        lbl = f"{v:.2f} ms" if v < 10 else (f"{v:.1f} ms ({ratio:.1f}×)" if v > 40 else f"{v:.1f} ms")
        ax_b.text(v + 1.1, y, lbl, ha="left", va="center", fontsize=7.0,
                  fontweight="bold" if v > 40 or v == tm["mil_ms_full_h2d_gpu"]["median"] else "normal",
                  color=S.PURPLE if v > 40 else S.CHARCOAL)

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([b[0] for b in bars], fontsize=7.2)
    ax_b.set_xlim(0, 76)
    ax_b.set_xticks([0, 20, 40, 60])
    ax_b.set_xlabel("Post-enc. median latency (ms)")
    S.despine_forest(ax_b)
    S.panel_label(ax_b, "b", "Post-encoding RTX 3090 latency", x_pt=-32, y_pt=5)

    S.save_figure(fig, "fig6_coverage_latency")
    print("Saved fig6_coverage_latency.{pdf,png}")


if __name__ == "__main__":
    main()
