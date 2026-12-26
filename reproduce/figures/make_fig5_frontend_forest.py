"""Figure 5: Unified 4-column forest plot of real front-end rules, Patho-Bench 2048, 10-draw & L2-Platt.

100% source-aligned row-for-row with Table 3 & Table 4 (eliminates legacy Table 5 vs. Fig. 6 mismatch):
  - CLAM100 (keep >1.50 mm^2)
  - Keep largest (K1; manual)
  - Patho-Bench matched 2,048 (default)
  - M1 cap-512 (1 draw, tau=0.5)
  - M1 cap-512 (10-draw Mean, tau=0.5)
  - 10-draw Mean + Spec>=95% val. tau
  - M1 cap-512 (10-draw Max, tau=0.5)
  - M1 cap-512 (k-center, 1 draw)
  - M2 dyn-512 -> full (Raw, tau=0.5)
  - M2 dyn-512 -> full + L2-Platt

Rank-invariant rows explicitly labeled 'n/a (rank-invariant)' in Panel a.
Intervals are one-layer paired bootstrap 95% CIs, except in the C17 M2 row (two-layer seed x patient-cluster,
as in Table 4 Panel A).
Single centered fig.supxlabel("Change vs. full bag (points, ×100)").
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style_medima as S  # noqa: E402

S.configure()


def main() -> None:
    p0 = S.load_json(S.R6 / "p0_single_draw/summary.json")
    p1 = S.load_json(S.R6 / "p1_single_draw/summary.json")
    pb = S.load_json(S.R6 / "pb/summary.json")
    mdk = S.load_json(S.R6 / "multidraw_vs_kcenter/summary.json")["cohorts"]
    da = S.load_json(S.RESULTS / "draw_aggregation_summary.json")
    m2_all = S.load_json(S.PA / "m2_calibration/summary.json")
    m2 = m2_all["m2_cross_arch"]
    cb = m2_all["calibration_benchmark"]
    c17_u = S.load_json(S.PA / "revision_t1t2/c17_unified_r6_full_alignment.json")
    t3_c17 = c17_u["table3_c17_unified_r6"]
    hier = S.load_json(S.PA / "revision_truth/hierarchical_m2_bootstrap.json")["camelyon17_three_arch"]["architectures"]
    cb_c17 = c17_u["table4_and_s9_and_fig4b"]["c17_abmil_calibration_benchmark"]

    # Reference full baselines for computing Platt delta vs full
    full_ref = {
        "CAMELYON16": mdk["CAMELYON16_UNI2"]["full_single"],
        "CAMELYON17": t3_c17["full_ref_absolute"],
    }

    def _pt(est: float, lo: float | None = None, hi: float | None = None) -> dict:
        return {"estimate": est, "ci_low": est if lo is None else lo, "ci_high": est if hi is None else hi}

    def _c17_d(row_key: str, metric: str) -> dict:
        mkey = {"auroc": "d_auroc", "bacc": "d_bacc", "sens": "d_sens", "small_sens": "d_small"}[metric]
        d = t3_c17[row_key][mkey]
        return {"estimate": d["delta"], "ci_low": d["ci_95"][0], "ci_high": d["ci_95"][1]}

    def fetch(row_id: str, co: str, metric: str) -> dict | None:
        if co == "CAMELYON17":
            c17_map = {
                "CLAM100": "grid_CLAM100",
                "K1": "K1",
                "PB2048": "pathobench_2048_matched",
                "CAP512": "m1_cap512_1draw",
                "DRAW10_MEAN": "m1_cap512_10draw_mean",
                "DRAW10_MAX": "m1_cap512_10draw_max",
                "KCENTER512": "m1_cap512_kcenter",
            }
            if row_id in c17_map:
                return _c17_d(c17_map[row_id], metric)
            if row_id == "DRAW10_SPEC95":
                if metric == "auroc":
                    return None
                return t3_c17["m1_cap512_10draw_mean_val_spec95"][metric]
            if row_id == "M2_RAW":
                d = hier["abmil_unified"]["m2_raw_vs_full_raw"][metric]
                return _pt(d["estimate"], *d["ci_95_2layer"])
            if row_id == "M2_PLATT":
                if metric == "auroc":
                    return None
                pl = cb_c17["abmil__M2_dyn512_fullval"]["methods"]["platt"]
                est = float(pl[metric]) - full_ref["CAMELYON17"][metric]["estimate"]
                return _pt(est)
            raise ValueError(row_id)
        co_uni = f"{co}_UNI2"
        if row_id == "CLAM100":
            return p0[co]["CLAM100-full"][metric]
        if row_id == "K1":
            return p0[co]["K1-full"][metric]
        if row_id == "PB2048":
            return pb[co_uni]["contrasts"]["Matched: train 2048, infer 2048 - full"][metric]
        if row_id == "CAP512":
            return p1[co]["M2 train full: infer 512 - infer full"][metric]
        if row_id == "DRAW10_MEAN":
            return da[co_uni]["mean"][f"d_{metric}"]
        if row_id == "DRAW10_SPEC95":
            if metric == "auroc":
                return None
            return mdk[co_uni]["cap512_random_10draw"]["spec95_recal"][f"d_{metric}_vs_full"]
        if row_id == "DRAW10_MAX":
            return da[co_uni]["max"][f"d_{metric}"]
        if row_id == "KCENTER512":
            return mdk[co_uni]["cap512_kcenter_1draw"][f"d_{metric}_vs_full"]
        if row_id == "M2_RAW":
            return m2[co]["abmil"]["fixed_05"][metric]
        if row_id == "M2_PLATT":
            if metric == "auroc":
                return None
            pl = cb[co]["abmil__M2_dyn512_fullval"]["methods"]["platt"]
            est = float(pl[metric]) - full_ref[co][metric]["estimate"]
            return _pt(est)
        raise ValueError(row_id)

    rows = [
        ("CLAM100", "CLAM100 (>1.50 mm²)"),
        ("K1", "Keep largest (K1; manual)"),
        ("PB2048", "Patho-Bench matched 2,048"),
        ("CAP512", "M1 cap-512 (1 draw, τ=0.5)"),
        ("DRAW10_MEAN", "10-draw Mean (τ=0.5)"),
        ("DRAW10_SPEC95", "10-draw + Spec≥95% val. τ"),
        ("DRAW10_MAX", "10-draw Max (τ=0.5)"),
        ("KCENTER512", "k-center 512 (1 draw)"),
        ("M2_RAW", "M2 dyn-512 → full (Raw)"),
        ("M2_PLATT", "M2 dyn-512 + L2-Platt"),
    ]
    n_rows = len(rows)
    ys = list(range(n_rows))[::-1]
    sep_ys = [n_rows - 1 - idx - 0.5 for idx in (1, 7)]

    panels = [
        ("auroc", "Δ AUROC", (-15, 5), (-15, -10, -5, 0)),
        ("bacc", "Δ Balanced acc.", (-20, 5), (-15, -10, -5, 0)),
        ("sens", "Δ Sensitivity", (-40, 10), (-30, -20, -10, 0)),
        ("small_sens", "Δ Micro/ITC sens.", (-60, 10), (-45, -30, -15, 0)),
    ]
    cohorts = [
        ("CAMELYON16", "C16 UNI2-h", S.BLUE, "o", 0.16),
        ("CAMELYON17", "C17 LOCO", S.RED, "s", -0.16),
    ]

    fig, axes = plt.subplots(
        1, 4, figsize=(S.MEDIMA_DOUBLE, 3.12), sharey=True,
        gridspec_kw=dict(wspace=0.14, left=0.245, right=0.988, bottom=0.20, top=0.90),
    )

    for p_idx, (ax, (metric, title, xlim, xticks)) in enumerate(zip(axes, panels)):
        S.add_grid(ax, axis="x")
        for y, (rid, _) in zip(ys, rows):
            if y % 2 == 0:
                ax.axhspan(y - 0.5, y + 0.5, color=S.ZEBRA, lw=0, zorder=0)
            none_cnt = 0
            for co, _, col, mk, dy in cohorts:
                r = fetch(rid, co, metric)
                if r is None:
                    none_cnt += 1
                    continue
                est, lo, hi = r["estimate"], r["ci_low"], r["ci_high"]
                if not xlim[0] <= lo <= hi <= xlim[1]:
                    raise ValueError(f"{rid} {co} {metric}: interval [{lo:.2f}, {hi:.2f}] leaves the axis {xlim}")
                if lo == hi:
                    # No-CI point estimate uses distinct diamond marker (never confused with significant CI)
                    ax.plot(
                        est, y + dy, marker="D", color=col, mfc=col, mec=S.CHARCOAL,
                        mew=0.55, ms=4.0, ls="none", zorder=4,
                    )
                else:
                    filled = lo > 0 or hi < 0
                    ax.errorbar(
                        est, y + dy, xerr=[[est - lo], [hi - est]],
                        fmt=mk, color=col, ms=4.2, lw=S.ELW, capsize=0,
                        mfc=col if filled else "white", zorder=3,
                    )
            if none_cnt == 2 and p_idx == 0:
                ax.text(-5.8, y, "n/a (rank-invariant)", ha="center", va="center",
                        fontsize=6.9, color=S.MUTED, style="italic", zorder=4,
                        bbox=dict(facecolor="white", edgecolor="none", pad=1.0))

        ax.axvline(0, color=S.MUTED, lw=0.7, ls="--", zorder=1)
        for sy in sep_ys:
            ax.axhline(sy, color=S.LIGHT, lw=0.65, zorder=1)
        ax.set_xlim(xlim)
        ax.set_xticks(xticks)
        S.despine_forest(ax)
        S.panel_label(ax, "abcd"[p_idx], title, x_pt=-2, y_pt=5)

    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([lbl for _, lbl in rows], fontsize=7.3)
    axes[0].set_ylim(-0.6, n_rows - 0.4)

    fig.supxlabel("Change vs. full bag (points, ×100)", fontsize=7.9, y=0.082, x=0.615)
    handles = [
        Line2D([], [], marker="o", color=S.BLUE, ls="", ms=4.3, label="C16 UNI2-h"),
        Line2D([], [], marker="s", color=S.RED, ls="", ms=4.3, label="C17 LOCO"),
        Line2D([], [], marker="o", color=S.CHARCOAL, mfc="white", ls="", ms=4.3, label="Open: 95% CI incl. 0"),
        Line2D([], [], marker="D", color=S.MUTED, mfc=S.MUTED, mec=S.CHARCOAL, mew=0.55, ls="", ms=4.1, label="Diamond: point est. (no CI)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=7.1,
               handletextpad=0.25, columnspacing=0.95, bbox_to_anchor=(0.56, 0.002))

    S.save_figure(fig, "fig5_frontend_forest")
    print("Saved fig5_frontend_forest.{pdf,png}")


if __name__ == "__main__":
    main()
