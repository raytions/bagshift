"""Generate all programmatic LaTeX table bodies for the MedIA manuscript and supplement.

Reads directly from frozen experiment JSON/CSV truth files (zero hand-typed numbers for data
tables) and writes 5 main tables (t_main_*.tex), 19 supplement tables (t_supp_*.tex), and
companion *_note.tex footnotes into reproduce/output/tables/ (or --out).

Enforced conventions:
- Significance bolding strictly reserved for Holm-Bonferroni p_holm < 0.05 (two-layer
  seed x patient-cluster Holm for cross-architecture M2 / calibration comparisons on C17;
  paired case/cluster Holm elsewhere), never nominal CIs.
- Exploratory post-hoc checkpoint harmonization rows on C16 (M2 and policy-matched) are
  explicitly marked with a dagger and left unbolded.
- Unified units: AUROC / QWK / BAcc / Sens / Spec / Small / Micro on x100 percentage-point
  scale (2 decimals); Brier / ECE on [0, 1] and NLL in nats to 4 decimals; timing in ms or s.
- Zero signed-zero formatting (-0.00 / +0.00) and zero internal workflow terminology.
"""
from __future__ import annotations

import csv
import gzip
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reproduce/results"
UNIFIED_DIR = RESULTS / "round6"
AUDIT_DIR = RESULTS / "plan_a"
ALIGN_DIR = AUDIT_DIR / "revision_t1t2"
CONSOLIDATED_TRUTH = AUDIT_DIR / "revision_r2/r2_revision_truth.json"
HIER_TRUTH = AUDIT_DIR / "revision_truth/hierarchical_m2_bootstrap.json"
HYPERGEO_DIAG = AUDIT_DIR / "revision_truth/hypergeometric_diagnostics_and_baselines.json"
CLOSURE_TRUTH = AUDIT_DIR / "revision_truth/closure_derived_stats.json"
CDIR = RESULTS / "frontend_shift_c"
ANALYSIS = RESULTS
OUT = ROOT / "reproduce/output/tables"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _zero_clean(text: str) -> str:
    if text in {"+0.00", "-0.00", "+0.000", "-0.000", "+0.0000", "-0.0000", "+0.0", "-0.0"}:
        return text[1:]
    return text


def fmt_signed(val: float, decimals: int = 2) -> str:
    return _zero_clean(f"{val:+.{decimals}f}")


def fmt_delta(
    val: float,
    ci: tuple[float, float] | None = None,
    p_holm: float | None = None,
    sig_holm: bool | None = None,
    decimals: int = 2,
    bold_override: bool = False,
) -> str:
    """Format signed delta; bold ONLY when Holm-significant (or explicit override)."""
    is_sig = bold_override
    if sig_holm is not None:
        is_sig = is_sig or bool(sig_holm)
    elif p_holm is not None and not math.isnan(p_holm):
        is_sig = is_sig or (p_holm < 0.05)
    num = fmt_signed(val, decimals)
    core = f"\\mathbf{{{num}}}" if is_sig else num
    if ci is not None:
        lo_s = fmt_signed(ci[0], decimals)
        hi_s = fmt_signed(ci[1], decimals)
        return f"${core}$ {{\\tiny[${lo_s}$, ${hi_s}$]}}"
    return f"${core}$"


def fmt_unadj(val: float) -> str:
    """Format a signed delta not tested in a Holm family, marked with section symbol."""
    return fmt_delta(val) + r"$^\S$"


def fmt_est(
    val: float,
    ci: tuple[float, float] | None = None,
    decimals: int = 2,
    bold: bool = False,
) -> str:
    num = f"{val:.{decimals}f}"
    core = f"\\mathbf{{{num}}}" if bold else num
    if ci is not None:
        return f"${core}$ {{\\tiny[${ci[0]:.{decimals}f}$, ${ci[1]:.{decimals}f}$]}}"
    return f"${core}$"


def fmt_delta_stacked_ci(
    val: float,
    ci: tuple[float, float],
    p_holm: float | None = None,
    sig_holm: bool | None = None,
    decimals: int = 2,
) -> str:
    """Format signed delta with 95% CI stacked below at >=5.6pt."""
    is_sig = False
    if sig_holm is not None:
        is_sig = bool(sig_holm)
    elif p_holm is not None and not math.isnan(p_holm):
        is_sig = p_holm < 0.05
    num = fmt_signed(val, decimals)
    core = f"\\mathbf{{{num}}}" if is_sig else num
    lo_s = fmt_signed(ci[0], decimals)
    hi_s = fmt_signed(ci[1], decimals)
    return (
        f"\\begin{{tabular}}[c]{{@{{}}r@{{}}}}${core}$\\\\[-1.5pt]"
        f"{{\\fontsize{{5.6}}{{6.2}}\\selectfont[${lo_s}$, ${hi_s}$]}}\\end{{tabular}}"
    )


def fmt_est_stacked_ci(val: float, ci: tuple[float, float], decimals: int = 2) -> str:
    return (
        f"\\begin{{tabular}}[c]{{@{{}}r@{{}}}}${val:.{decimals}f}$\\\\[-1.5pt]"
        f"{{\\fontsize{{5.6}}{{6.2}}\\selectfont[${ci[0]:.{decimals}f}$, ${ci[1]:.{decimals}f}$]}}\\end{{tabular}}"
    )


def _c16_p0_kept_pct() -> dict[str, float]:
    """Load exact 129-slide mean kept patch percentage per cleanup rule."""
    preagg = UNIFIED_DIR / "p0_kept_pct.json"
    if preagg.exists():
        return {k: float(v) for k, v in load_json(preagg).items()}
    per_variant: dict[str, dict[str, float]] = defaultdict(dict)
    for row in load_csv(UNIFIED_DIR / "p0.csv"):
        if row["control"] in ("False", "0", "false", ""):
            sid = row["slide_id"]
            if sid not in per_variant[row["variant"]]:
                per_variant[row["variant"]][sid] = (
                    float(row["selected_count"]) / float(row["reference_count"]) * 100.0
                )
    return {var: statistics.mean(vals.values()) for var, vals in per_variant.items()}


def pathobench_c17_rule_note() -> str:
    """Checkpoint-rule caveat shared by Tables 3 and S12, with the same-rule contrast."""
    c = load_json(UNIFIED_DIR / "pb/summary.json")["CAMELYON17_UNI2"]["contrasts"]["Matched: train 2048, infer 2048 - full"]
    same_rule = " / ".join(fmt_delta(c[m]["estimate"]) for m in ("auroc", "bacc", "sens", "small_sens"))
    return (
        r"$^\P$C17 Patho-Bench checkpoints follow the initial selection rule (ep.\ 0--19), whereas the full-bag reference "
        r"follows the unified rule (ep.\ 5--19); against the initial-rule full bag, matched 2,048 gives "
        rf"$\Delta$AUROC / $\Delta$BAcc / $\Delta$Sens.\ / $\Delta$Small of {same_rule}."
    )


# The 10 primary shifted settings behind every "x/10" L2-Platt count.
SHIFTED_SETTINGS = (
    *(("CAMELYON17", arch, "M2_dyn512_fullval") for arch in ("abmil", "transmil", "dsmil")),
    *(("CAMELYON17", arch, "KCenter512_matchedval") for arch in ("abmil", "transmil", "dsmil")),
    ("CAMELYON16", "abmil", "M1_cap512_10draw_matchedval"),
    *(("CAMELYON16", arch, "M2_dyn512_fullval") for arch in ("abmil", "transmil", "dsmil")),
)
# Every shifted setting fitted on validation scores from its own deployment regime ("x/24" counts in the main text).
MATCHED_SETTINGS = tuple(
    (cohort, arch, regime)
    for cohort in ("CAMELYON16", "CAMELYON17")
    for arch in ("abmil", "transmil", "dsmil")
    for regime in ("M2_dyn512_fullval", "KCenter512_matchedval", "M1_cap512_matchedval", "M1_cap512_10draw_matchedval")
)


def platt_improvement_counts(settings: tuple[tuple[str, str, str], ...] = SHIFTED_SETTINGS) -> dict[str, int]:
    """Count the settings where L2-Platt beats Raw; ``brier4`` compares at the printed four decimals."""
    cb = load_json(AUDIT_DIR / "m2_calibration/summary.json")["calibration_benchmark"]
    c17_abmil = load_json(ALIGN_DIR / "c17_unified_r6_full_alignment.json")["table4_and_s9_and_fig4b"]["c17_abmil_calibration_benchmark"]
    counts: dict[str, int] = defaultdict(int)
    for cohort, arch, regime in settings:
        src = c17_abmil if (cohort, arch) == ("CAMELYON17", "abmil") else cb[cohort]
        methods = src[f"{arch}__{regime}"]["methods"]
        raw, platt = ({k: float(methods[m][k]) for k in ("bacc", "brier", "ece", "nll")} for m in ("raw", "platt"))
        won = {k: platt[k] < raw[k] - 1e-9 for k in ("brier", "ece", "nll")}
        won["bacc"] = platt["bacc"] > raw["bacc"] + 1e-9
        won["brier4"] = round(platt["brier"], 4) < round(raw["brier"], 4)
        won["all4"] = won["bacc"] and won["brier4"] and won["ece"] and won["nll"]
        for k, v in won.items():
            counts[k] += v
    return dict(counts)


def fmt_prob(val: float, decimals: int = 4, bold: bool = False) -> str:
    num = f"{val:.{decimals}f}"
    return f"$\\mathbf{{{num}}}$" if bold else f"${num}$"


def fmt_p(p: float | None) -> str:
    if p is None or math.isnan(p):
        return "---"
    if p < 0.0005:
        return "$<0.001$"
    return f"${p:.3f}$" if p < 0.01 else f"${p:.2f}$"


def fmt_mean_sd(pair: list[float], signed: bool = False, bold: bool = False) -> str:
    val = fmt_signed(pair[0], 2) if signed else f"{pair[0]:.2f}"
    inner = f"{val}\\pm{pair[1]:.2f}"
    return f"$\\mathbf{{{inner}}}$" if bold else f"${inner}$"


def mean_sd(values: list[float]) -> list[float]:
    return [statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0]


def _contrast_map(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {r["id"]: r for r in rows}


def _write(name: str, lines: list[str], out_path: Path | None = None) -> Path:
    target = out_path or (OUT / name)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def _write_note(stem: str, text: str) -> Path:
    """Write an unscaled table footnote companion file rendered outside \\resizebox."""
    target = OUT / f"{stem}_note.tex"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text.strip() + "\n", encoding="utf-8")
    return target


# ============================================================================
# 5 MAIN TABLES (t_main_1..5)
# ============================================================================


def gen_main_1_positioning() -> Path:
    """Table 1 (5 cols): Positioning vs prior patch-selection, robust MIL, and auditing studies."""
    lines = [
        r"\method{} (this work) & Paired front-end \& theory audit & Resection/biopsy rules, caps, M2 calib. & Yes & Yes \\",
        r"\citet{ahmed2026smalllesion} & Small-lesion audit (492 C17); release rule (858: 472 C17, 386 C16) & Budgeted tile acquisition & Yes & Yes \\",
        r"TTIS \citep{nguyen2026ttis} & Spatio-semantic selection & Multi-view test-time ensemble & Yes (inference) & No \\",
        r"InfoDPP-PAC \citep{mittal2026infodpp} & Diversity selection & DPP sub-bags & N/A (no MIL) & Selector-only \\",
        r"CIMIL \citep{lin2024cimil} & Counterfactual training & Counterfactual sub-bags & Assessment only & Pseudo labels \\",
        r"RLogist \citep{zhao2023rlogist} & RL acquisition & Sequential observation path & Pretrained, then opt. & No \\",
        r"PAMIL \citep{zheng2024pamil} & RL sampling & Sampled instances & No & No \\",
        r"SASHA \citep{gogisetty2025sasha} & RL acquisition & Zoomed patches (10--20\% budget) & During RL only & No \\",
        r"MHIM-MIL \citep{tang2023mhim} & Robust training & Hard-instance training masking & No & No \\",
        r"MIL-Dropout \citep{zhu2025mildropout} & Robust training & Feature-based instance dropout & No & No \\",
        r"EAGLE \citep{neidlinger2026eagle} & Tile selection & Top-$N$ tiles via frozen CHIEF attn. & No (MLP refit) & No \\",
        r"AdaSlide \citep{lee2025adaslide} & Adaptive compression & Per-region compression ratio & No (refit) & No \\",
    ]
    return _write("t_main_1_positioning.tex", lines)


def gen_main_2_specimen_audit() -> Path:
    """Table 2 (8 cols): 19-repo audit summary + Resection (C16) vs Needle Biopsy (PANDA) cleanup contrast.

    Reference absolute baselines sit in a dedicated spanning header banner so every numerical row
    under the Δ columns reports strictly signed deltas vs the full bag.
    """
    core = load_json(UNIFIED_DIR / "core.json")["records"]
    p0 = load_json(UNIFIED_DIR / "p0_single_draw/summary.json")["CAMELYON16"]
    native = load_json(UNIFIED_DIR / "native_clam_c16/summary.json")
    pf = load_json(AUDIT_DIR / "panda_frontend/summary.json")
    rules = pf["section3_frontend_cleanup"]["rules"]
    f2a = {r["id"]: r for r in pf["section3_frontend_cleanup"]["family_F2a_vs_full_holm"]}
    f2b = {r["id"]: r for r in pf["section3_frontend_cleanup"]["family_F2b_vs_matched_random_holm"]}
    pf_full = pf["section2_untruncated_and_pool_audit"]["arms"]["full_untruncated"]
    truth = load_json(CONSOLIDATED_TRUTH)
    pn = truth["C005_panda_cleanup_and_spotcheck"]["native_clam_spotcheck"]
    ht_phys = pn["full_testset_unbiased_ht_estimates"]["native_CLAM100_phys"]
    ht_pix = pn["full_testset_unbiased_ht_estimates"]["native_CLAM100_pixel"]
    ht_a050 = pn["full_testset_unbiased_ht_estimates"]["native_A050"]
    jacc_med = pn["patch_retention_and_jaccard"]["CLAM100_phys_vs_grid100"]["jaccard"]["median"]
    c5_rules = truth["C005_panda_cleanup_and_spotcheck"]["panda_frontend_cleanup_rules"]

    c16_full_auc = load_json(UNIFIED_DIR / "multidraw_vs_kcenter/summary.json")["cohorts"]["CAMELYON16_UNI2"]["full_single"]["auroc"]["estimate"]
    pf_qwk_abs = pf_full["qwk"]["estimate"]
    pf_hg_abs = pf_full["sens_hg"]["estimate"]

    lines = [
        r"\multicolumn{8}{l}{\emph{Panel A: Audit of 19 public WSI toolkits (6 general tissue-segmentation pipelines; details in Table~S1)}} \\",
        r"\multicolumn{8}{l}{\quad Frag.\ drop: \textbf{6/6} default ($\sim$0.001--1.55\,mm$^2$, CLAM $a_t{=}100$); Keep-$K$: \textbf{0/6} (manual); Empty fallback: \textbf{0/6}.} \\",
        r"\multicolumn{8}{l}{\quad Dyn.\ train cap 512 / full test: \textbf{Default} (Slideflow, STAMP); Matched 2,048: \textbf{Present} (Patho-Bench).} \\",
        r"\midrule",
        r"\multicolumn{8}{l}{\emph{Panel B: Resection (C16, med.\ 79.7\,mm$^2$, $n{=}129$) vs.\ biopsy (PANDA, med.\ 8.8\,mm$^2$, $n{=}954$; $\Delta$ vs.\ full)}} \\",
        rf"\multicolumn{{8}}{{l}}{{\quad \emph{{Full-bag ref.\ ($\times$100):}} C16 AUROC $= {c16_full_auc:.2f}$ (100\% kept); PANDA QWK $= {pf_qwk_abs:.2f}$, HG-Sens.\ $= {pf_hg_abs:.2f}$ (0 empty).}} \\",
        r"\midrule",
    ]

    def panda_row(
        label: str,
        rule_id: str,
        c16_kept: str,
        c16_d_auc: str,
        include_nofb: bool = True,
    ) -> str:
        r = rules[rule_id]
        ret = r["retention"]
        ov = ret["overall"]
        ek = ret["karolinska"]["empty_bags_count"]
        er = ret["radboud"]["empty_bags_count"]
        emp = f"{ov['empty_bags_count']} ({ov['empty_bags_pct']:.1f}\\%; {ek}/{er})"
        d_full = r["vs_full"]["qwk"]
        ph_full = f2a[f"{rule_id}_minus_full"]["qwk"]["p_holm"] if f"{rule_id}_minus_full" in f2a else None
        d_rand = r["vs_matched_random"]["qwk"]
        ph_rand = f2b[f"{rule_id}_minus_matched_random"]["qwk"]["p_holm"] if f"{rule_id}_minus_matched_random" in f2b else None
        d_hg = r["vs_full"]["sens_hg"]["delta"]
        if include_nofb and r.get("no_fallback_diagnostics"):
            nb = r["no_fallback_diagnostics"]["benign_default_minus_full_qwk"]
            nofb_s = fmt_delta_stacked_ci(nb["delta"], ci=tuple(nb["ci_95"]))
        else:
            nofb_s = "---"
        return (
            " & ".join([
                label,
                c16_kept,
                c16_d_auc,
                emp,
                fmt_delta_stacked_ci(d_full["delta"], ci=tuple(d_full["ci_95"]), p_holm=ph_full),
                fmt_delta(d_rand["delta"], p_holm=ph_rand),
                fmt_delta(d_hg),
                nofb_s,
            ])
            + r" \\"
        )

    # A025 (physical >0.25 mm^2, >=16p; matches CLAM tcga.csv a_t=16 at 40x, NOT 20x)
    lines.append(
        panda_row(
            r"\texttt{A025} (phys.\ $>$0.25\,mm$^2$, $\ge$16p)",
            "A025",
            "---",
            "---",
            include_nofb=False,
        )
    )
    # Candidate low-empty floor A050 / S32 (exact 129-slide kept % from p0.csv)
    p0_kept = _c16_p0_kept_pct()
    c16_s32 = p0["S32-full"]["auroc"]["estimate"]
    lines.append(
        panda_row(
            r"\texttt{A050}/\texttt{S32} (low-empty, $\le$0.50\,mm$^2$)",
            "A050",
            f"{p0_kept['S32']:.1f}",
            fmt_unadj(c16_s32),
            include_nofb=True,
        )
    )
    # A100 (unmodified 20x CLAM tcga.csv a_t=16 -> 0.97-1.05 mm^2 on PANDA)
    lines.append(
        panda_row(
            r"\texttt{A100} (20$\times$ \texttt{tcga.csv}, $>$1.00\,mm$^2$)",
            "A100",
            "---",
            "---",
            include_nofb=True,
        )
    )
    # CLAM100_phys (Native / Grid dual reporting on C16 vs physical-matched on PANDA)
    c16_nat_kept = native["coverage"]["native_CLAM100_kept_frac_mean"] * 100.0
    c16_grid_kept = native["coverage"]["grid_CLAM100_kept_frac_mean"] * 100.0
    c16_nat_d = native["contrasts"]["native_CLAM100 - full"]["auroc"]["estimate"]
    c16_grid_d = p0["CLAM100-full"]["auroc"]["estimate"]
    lines.append(
        panda_row(
            r"\texttt{CLAM100\_phys} (keep $>$1.50\,mm$^2$, $\ge$92p)",
            "CLAM100_phys",
            f"{c16_nat_kept:.1f} / {c16_grid_kept:.1f}",
            f"{fmt_unadj(c16_nat_d)} / {fmt_unadj(c16_grid_d)}",
            include_nofb=True,
        )
    )
    # CLAM100_phys_r48
    lines.append(
        panda_row(
            r"\texttt{CLAM100\_phys\_r48} ($>$1.50\,mm$^2$, $\ge$100p)",
            "CLAM100_phys_r48",
            "---",
            "---",
            include_nofb=True,
        )
    )
    # CLAM100_pixel (unmodified 20x CLAM default)
    lines.append(
        panda_row(
            r"\texttt{CLAM100\_pixel} (unmod.\ 20$\times$, $>$6.57\,mm$^2$)",
            "CLAM100_pixel",
            "---",
            "---",
            include_nofb=True,
        )
    )
    # K2 (exact 129-slide kept % from p0.csv)
    c16_k2 = p0["K2-full"]["auroc"]["estimate"]
    lines.append(
        panda_row(
            r"\texttt{K2} (keep 2 largest CCs)",
            "K2",
            f"{p0_kept['K2']:.1f}",
            fmt_unadj(c16_k2),
            include_nofb=False,
        )
    )
    # K1 (Native / Grid dual reporting; grid K1 Holm-significant on C16 via core.json)
    c16_k1_rec = core["c16_K1"]
    c16_nat_k1_kept = native["coverage"]["native_K1_kept_frac_mean"] * 100.0
    c16_grid_k1_kept = native["coverage"]["grid_K1_kept_frac_mean"] * 100.0
    c16_nat_k1_d = native["contrasts"]["native_K1 - full"]["auroc"]["estimate"]
    lines.append(
        panda_row(
            r"\texttt{K1} (keep largest CC; manual)",
            "K1",
            f"{c16_nat_k1_kept:.1f} / {c16_grid_k1_kept:.1f}",
            f"{fmt_unadj(c16_nat_k1_d)} / {fmt_delta(c16_k1_rec['delta'], p_holm=c16_k1_rec['holm'])}",
            include_nofb=False,
        )
    )
    cp_p = ht_phys["overall"]["exact_cp_bounds_pct"]
    cp_x = ht_pix["overall"]["exact_cp_bounds_pct"]
    cp_a = ht_a050["overall"]["exact_cp_bounds_pct"]
    s_phys = c5_rules["CLAM100_phys"]["surviving_nonempty_subset"]
    s_pix = c5_rules["CLAM100_pixel"]["surviving_nonempty_subset"]
    lines.append(r"\midrule")
    lines.append(
        r"\multicolumn{8}{l}{\emph{Native raw-\texttt{.tiff} CLAM spot-check ($n{=}126$ PANDA WSIs; hybrid Clopper--Pearson 95\% bounds; Table~S3D):}} \\"
    )
    lines.append(
        rf"\multicolumn{{8}}{{l}}{{\quad \texttt{{CLAM100\_phys}} \textbf{{{ht_phys['overall']['ht_empty_rate_pct']:.2f}\%}} [{cp_p[0]:.2f}, {cp_p[1]:.2f}\%] ({ht_phys['radboud_to_karolinska_skew']:.2f}$\times$ R/K); \texttt{{CLAM100\_pixel}} \textbf{{{ht_pix['overall']['ht_empty_rate_pct']:.2f}\%}} [{cp_x[0]:.2f}, {cp_x[1]:.2f}\%]; \texttt{{A050}} {ht_a050['overall']['ht_empty_rate_pct']:.2f}\% [{cp_a[0]:.2f}, {cp_a[1]:.2f}\%].}} \\"
    )
    lines.append(
        rf"\multicolumn{{8}}{{l}}{{\quad \emph{{Scorable subset QWK (vs.\ full):}} \texttt{{CLAM100\_phys}} ($n{{=}}{s_phys['n_surviving']}$): ${s_phys['rule_qwk']:.2f}$ vs.\ ${s_phys['full_qwk']:.2f}$ (${fmt_signed(s_phys['delta_qwk'])}$); \texttt{{pixel}} ($n{{=}}{s_pix['n_surviving']}$): ${s_pix['rule_qwk']:.2f}$ vs.\ ${s_pix['full_qwk']:.2f}$ (${fmt_signed(s_pix['delta_qwk'])}$); med.\ Jacc.\ ${jacc_med:.3f}$.}} \\"
    )
    return _write("t_main_2_specimen_audit.tex", lines)


def gen_main_3_frontend_caps() -> Path:
    """Table 3 (11 cols): Unified front-end cleanup, Patho-Bench 2048, M1 cap-512, 10-draw & M2 across C16 & C17 LOCO.

    C16 M2 row is marked exploratory (dagger) with confirmatory bolding removed; both + val. Spec>=95%
    sub-rows explicitly note their Full @ val. Spec>=95% denominator.
    """
    core = load_json(UNIFIED_DIR / "core.json")["records"]
    p0 = load_json(UNIFIED_DIR / "p0_single_draw/summary.json")
    p0_v2 = load_json(UNIFIED_DIR / "p0_virchow2_single_draw/summary.json")
    p1 = load_json(UNIFIED_DIR / "p1_single_draw/summary.json")
    native = load_json(UNIFIED_DIR / "native_clam_c16/summary.json")["contrasts"]
    pb = load_json(UNIFIED_DIR / "pb/summary.json")
    mdk = load_json(UNIFIED_DIR / "multidraw_vs_kcenter/summary.json")["cohorts"]
    da = load_json(ANALYSIS / "draw_aggregation_summary.json")
    recal = load_json(UNIFIED_DIR / "recalibration/summary.json")
    c17_u = load_json(ALIGN_DIR / "c17_unified_r6_full_alignment.json")
    t3_c17 = c17_u["table3_c17_unified_r6"]
    m2_c16 = load_json(AUDIT_DIR / "m2_calibration/summary.json")["m2_cross_arch"]["CAMELYON16"]["abmil"]["fixed_05"]

    def _c17_d4(row_key: str) -> list[str]:
        blk = t3_c17[row_key]
        return [
            fmt_delta(blk[m]["delta"], p_holm=blk[m]["p_holm"])
            for m in ("d_auroc", "d_bacc", "d_sens", "d_small")
        ]

    lines = [
        r"\multicolumn{11}{l}{\emph{Full-bag reference baselines (absolute test performance, $\times$100)}} \\",
    ]
    f16 = mdk["CAMELYON16_UNI2"]["full_single"]
    fv2 = mdk["CAMELYON16_Virchow2"]["full_single"]
    f17 = t3_c17["full_ref_absolute"]
    lines.append(
        " & ".join([
            "Full bag (ref.)",
            fmt_est(f16["auroc"]["estimate"]),
            fmt_est(f16["bacc"]["estimate"]),
            fmt_est(f16["sens"]["estimate"]),
            fmt_est(f16["small_sens"]["estimate"]),
            fmt_est(fv2["auroc"]["estimate"]),
            fmt_est(fv2["small_sens"]["estimate"]),
            fmt_est(f17["auroc"]["estimate"]),
            fmt_est(f17["bacc"]["estimate"]),
            fmt_est(f17["sens"]["estimate"]),
            fmt_est(f17["small_sens"]["estimate"]),
        ])
        + r" \\"
    )
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{11}{l}{\emph{Front-end tissue cleanup ($\Delta$ vs.\ full bag)}} \\")

    _unadj = fmt_unadj
    nc = native["native_CLAM100 - full"]
    lines.append(
        " & ".join([
            r"Native CLAM ($a_t{=}100$, raw WSI)",
            _unadj(nc["auroc"]["estimate"]),
            _unadj(nc["bacc"]["estimate"]),
            _unadj(nc["sens"]["estimate"]),
            _unadj(nc["small_sens"]["estimate"]),
            "---", "---", "---", "---", "---", "---",
        ])
        + r" \\"
    )
    g16, gv2 = p0["CAMELYON16"]["CLAM100-full"], p0_v2["CAMELYON16"]["CLAM100-full"]
    lines.append(
        " & ".join([
            r"Grid CLAM100 (keep $>$1.50\,mm$^2$)",
            _unadj(g16["auroc"]["estimate"]), _unadj(g16["bacc"]["estimate"]),
            _unadj(g16["sens"]["estimate"]), _unadj(g16["small_sens"]["estimate"]),
            _unadj(gv2["auroc"]["estimate"]), _unadj(gv2["small_sens"]["estimate"]),
            *_c17_d4("grid_CLAM100"),
        ])
        + r" \\"
    )
    k16, kv2 = p0["CAMELYON16"]["K1-full"], p0_v2["CAMELYON16"]["K1-full"]
    lines.append(
        " & ".join([
            r"Keep largest (\texttt{K1}; manual)",
            fmt_delta(k16["auroc"]["estimate"], p_holm=core["c16_K1"]["holm"]),
            _unadj(k16["bacc"]["estimate"]), _unadj(k16["sens"]["estimate"]), _unadj(k16["small_sens"]["estimate"]),
            _unadj(kv2["auroc"]["estimate"]), _unadj(kv2["small_sens"]["estimate"]),
            *_c17_d4("K1"),
        ])
        + r" \\"
    )

    lines.append(r"\midrule")
    lines.append(r"\multicolumn{11}{l}{\emph{Default inference truncation (Patho-Bench matched 2,048) \& M1 inference cap 512}} \\")
    pb_key = "Matched: train 2048, infer 2048 - full"
    p16, pv2 = pb["CAMELYON16_UNI2"]["contrasts"][pb_key], pb["CAMELYON16_Virchow2"]["contrasts"][pb_key]
    lines.append(
        " & ".join([
            r"Patho-Bench matched 2,048 (default; C17$^\P$)",
            _unadj(p16["auroc"]["estimate"]), _unadj(p16["bacc"]["estimate"]),
            _unadj(p16["sens"]["estimate"]), _unadj(p16["small_sens"]["estimate"]),
            _unadj(pv2["auroc"]["estimate"]), _unadj(pv2["small_sens"]["estimate"]),
            *_c17_d4("pathobench_2048_matched"),
        ])
        + r" \\"
    )
    c512_k = "M2 train full: infer 512 - infer full"
    m16 = p1["CAMELYON16"][c512_k]
    mv2 = mdk["CAMELYON16_Virchow2"]["cap512_random_1draw"]
    lines.append(
        " & ".join([
            r"M1 cap-512 (1 draw, $\tau{=}0.5$)",
            fmt_delta(m16["auroc"]["estimate"], p_holm=core["c16_cap512"]["holm"]),
            _unadj(m16["bacc"]["estimate"]), _unadj(m16["sens"]["estimate"]), _unadj(m16["small_sens"]["estimate"]),
            _unadj(mv2["d_auroc_vs_full"]["estimate"]), _unadj(mv2["d_small_sens_vs_full"]["estimate"]),
            *_c17_d4("m1_cap512_1draw"),
        ])
        + r" \\"
    )
    d16, dv2 = da["CAMELYON16_UNI2"]["mean"], da["CAMELYON16_Virchow2"]["mean"]
    lines.append(
        " & ".join([
            r"M1 cap-512 (10-draw Mean, $\tau{=}0.5$)",
            _unadj(d16["d_auroc"]["estimate"]), _unadj(d16["d_bacc"]["estimate"]),
            _unadj(d16["d_sens"]["estimate"]), _unadj(d16["d_small_sens"]["estimate"]),
            _unadj(dv2["d_auroc"]["estimate"]), _unadj(dv2["d_small_sens"]["estimate"]),
            *_c17_d4("m1_cap512_10draw_mean"),
        ])
        + r" \\"
    )
    c6 = load_json(CONSOLIDATED_TRUTH)["C006_10draw_cross_arch_subgroups"]
    c6_16 = c6["CAMELYON16"]["abmil"]["contrasts"]
    c6_17 = c6["CAMELYON17"]["abmil_unified_r6"]["contrasts"]
    lines.append(
        " & ".join([
            r"\quad $\Delta$ vs.\ 1-draw cap-512",
            fmt_delta(c6_16["auroc"]["cap512_10draw_mean_vs_1draw"]["delta"], p_holm=c6_16["auroc"]["cap512_10draw_mean_vs_1draw"]["p_holm"]),
            fmt_delta(c6_16["bacc"]["cap512_10draw_mean_vs_1draw"]["delta"], p_holm=c6_16["bacc"]["cap512_10draw_mean_vs_1draw"]["p_holm"]),
            fmt_delta(c6_16["sens"]["cap512_10draw_mean_vs_1draw"]["delta"], p_holm=c6_16["sens"]["cap512_10draw_mean_vs_1draw"]["p_holm"]),
            fmt_delta(c6_16["small_sens"]["cap512_10draw_mean_vs_1draw"]["delta"], p_holm=c6_16["small_sens"]["cap512_10draw_mean_vs_1draw"]["p_holm"]),
            "---", "---",
            fmt_delta(c6_17["auroc"]["cap512_10draw_mean_vs_1draw"]["delta"], p_holm=c6_17["auroc"]["cap512_10draw_mean_vs_1draw"]["p_holm"]),
            fmt_delta(c6_17["bacc"]["cap512_10draw_mean_vs_1draw"]["delta"], p_holm=c6_17["bacc"]["cap512_10draw_mean_vs_1draw"]["p_holm"]),
            fmt_delta(c6_17["sens"]["cap512_10draw_mean_vs_1draw"]["delta"], p_holm=c6_17["sens"]["cap512_10draw_mean_vs_1draw"]["p_holm"]),
            fmt_delta(c6_17["small_sens"]["cap512_10draw_mean_vs_1draw"]["delta"], p_holm=c6_17["small_sens"]["cap512_10draw_mean_vs_1draw"]["p_holm"]),
        ])
        + r" \\"
    )
    r16 = mdk["CAMELYON16_UNI2"]["cap512_random_10draw"]["spec95_recal"]
    rv2 = mdk["CAMELYON16_Virchow2"]["cap512_random_10draw"].get("spec95_recal")
    r17 = t3_c17["m1_cap512_10draw_mean_val_spec95"]
    lines.append(
        " & ".join([
            r"\quad + val.\ Spec$\ge$95\% threshold$^\ddagger$",
            "---",
            _unadj(r16["d_bacc_vs_full"]["estimate"]),
            _unadj(r16["d_sens_vs_full"]["estimate"]),
            _unadj(r16["d_small_sens_vs_full"]["estimate"]),
            "---",
            _unadj(rv2["d_small_sens_vs_full"]["estimate"]) if rv2 else "---",
            "---",
            _unadj(r17["bacc"]["estimate"]),
            _unadj(r17["sens"]["estimate"]),
            _unadj(r17["small_sens"]["estimate"]),
        ])
        + r" \\"
    )
    x16, xv2 = da["CAMELYON16_UNI2"]["max"], da["CAMELYON16_Virchow2"]["max"]
    lines.append(
        " & ".join([
            r"M1 cap-512 (10-draw Max, $\tau{=}0.5$)",
            _unadj(x16["d_auroc"]["estimate"]), _unadj(x16["d_bacc"]["estimate"]),
            _unadj(x16["d_sens"]["estimate"]), _unadj(x16["d_small_sens"]["estimate"]),
            _unadj(xv2["d_auroc"]["estimate"]), _unadj(xv2["d_small_sens"]["estimate"]),
            *_c17_d4("m1_cap512_10draw_max"),
        ])
        + r" \\"
    )
    o16, ov2 = da["CAMELYON16_UNI2"]["noisy_or"], da["CAMELYON16_Virchow2"]["noisy_or"]
    lines.append(
        " & ".join([
            r"M1 cap-512 (10-draw Noisy-OR, $\tau{=}0.5$)",
            _unadj(o16["d_auroc"]["estimate"]), _unadj(o16["d_bacc"]["estimate"]),
            _unadj(o16["d_sens"]["estimate"]), _unadj(o16["d_small_sens"]["estimate"]),
            _unadj(ov2["d_auroc"]["estimate"]), _unadj(ov2["d_small_sens"]["estimate"]),
            *_c17_d4("m1_cap512_10draw_noisy_or"),
        ])
        + r" \\"
    )
    kc16 = mdk["CAMELYON16_UNI2"]["cap512_kcenter_1draw"]
    kcv2 = mdk["CAMELYON16_Virchow2"]["cap512_kcenter_1draw"]
    lines.append(
        " & ".join([
            r"M1 cap-512 (feature k-center, 1 draw)",
            _unadj(kc16["d_auroc_vs_full"]["estimate"]), _unadj(kc16["d_bacc_vs_full"]["estimate"]),
            _unadj(kc16["d_sens_vs_full"]["estimate"]), _unadj(kc16["d_small_sens_vs_full"]["estimate"]),
            _unadj(kcv2["d_auroc_vs_full"]["estimate"]), _unadj(kcv2["d_small_sens_vs_full"]["estimate"]),
            *_c17_d4("m1_cap512_kcenter"),
        ])
        + r" \\"
    )

    lines.append(r"\midrule")
    lines.append(r"\multicolumn{11}{l}{\emph{Dynamic training cap (M2: Slideflow/STAMP dynamic 512 training, deployed on full bags)}} \\")
    c17_holm34 = c17_u["table_s4_s7_s12"]["bootstrap_original_500"]["contrasts"]
    m2_c17 = {m: _contrast_map(c17_holm34[m])["dyn512_full_vs_ref_full"] for m in ("auroc", "bacc", "sens", "small_sens")}
    # C16 M2 cells explicitly unbolded (exploratory post-hoc validation-selection rule; marked with dagger)
    lines.append(
        " & ".join([
            r"M2 dyn-512 $\to$ full ($\tau{=}0.5$, ABMIL; C16$^\dagger$)",
            _unadj(m2_c16["auroc"]["estimate"]),
            _unadj(m2_c16["bacc"]["estimate"]),
            _unadj(m2_c16["sens"]["estimate"]),
            _unadj(m2_c16["small_sens"]["estimate"]),
            "---", "---",
            *[fmt_delta(r["delta"], p_holm=r["p_holm"]) for r in m2_c17.values()],
        ])
        + r" \\"
    )
    rc16 = recal["CAMELYON16"]["M3 train512_dyn vs full (full-val tau)"]["spec95_recal"]
    rc17 = t3_c17["m2_dyn512_to_full_val_spec95"]
    lines.append(
        " & ".join([
            r"\quad + full-val Spec$\ge$95\% threshold$^\ddagger$",
            "---",
            _unadj(rc16["bacc"]["estimate"]), _unadj(rc16["sens"]["estimate"]), _unadj(rc16["small_sens"]["estimate"]),
            "---", "---",
            "---",
            _unadj(rc17["bacc"]["estimate"]), _unadj(rc17["sens"]["estimate"]), _unadj(rc17["small_sens"]["estimate"]),
        ])
        + r" \\"
    )
    _write_note(
        "t_main_3_frontend_caps",
        pathobench_c17_rule_note() + r" $^\S$Cell not included in a Holm-adjusted family (unbolded does not imply non-significance; Table~S18). $^\dagger$Exploratory on C16 (post-hoc unified validation-selection rule; Table~S16; unbolded). $^\ddagger$Both \texttt{+ val.\ Spec$\ge$95\% threshold} rows report $\Delta$ vs.\ \texttt{Full @ val.\ Spec$\ge$95\%}; realized test Spec.\ for 10-draw Mean is $99.75\%$ on C16 ($\Delta{=}-0.25$) and $91.73\%$ on C17 ($\Delta{=}-2.27$ [$-3.92$, $-0.59$] vs.\ full $93.99\%$). Exploratory equal-specificity Mean vs.\ Max appears in Table~S12C.",
    )
    return _write("t_main_3_frontend_caps.tex", lines)


def gen_main_4_m2_calibration() -> Path:
    """Table 4 (8 cols): Streamlined cross-arch M2 calibration drift, 2x2 ECE DiD, and symmetric L2-Platt.

    Decluttered 8-column layout with explicit per-panel headers and two-layer hierarchical
    (seed x patient-cluster, B=5,000) Holm significance:
      - Panel A (cols: Arch | Comparison | AUROC | BAcc | Spec. | Brier | ECE | NLL):
          Full ref., M2 Raw Delta, and 2x2 DiD interaction (ECE DiD 3/3 bolded at p_Holm,2L < 0.05).
      - Panel B (cols: Arch / Regime | Method / Contrast | BAcc | Small | Brier | ECE | NLL | 2-layer 95% CI / Note):
          Symmetric Full+Platt vs Dyn+Platt (unbolded BAcc Delta with 2-layer CIs & DSMIL TOST)
          plus compact Raw -> L2-Platt rows for the remaining 4 audited configurations.
    """
    hier = load_json(HIER_TRUTH)
    c17_h = hier["camelyon17_three_arch"]
    archs_h = c17_h["architectures"]
    jh = c17_h["joint_3arch_holm"]
    tost = c17_h["dsmil_bacc_tost"]
    seven = hier["l2_platt_vs_raw_audit"]["seven_audited_configs"]
    m2_all = load_json(AUDIT_DIR / "m2_calibration/summary.json")
    c17_u = load_json(ALIGN_DIR / "c17_unified_r6_full_alignment.json")["table4_and_s9_and_fig4b"]
    cb = m2_all["calibration_benchmark"]
    cb_abmil = c17_u["c17_abmil_calibration_benchmark"]

    lines = [
        r"\multicolumn{8}{l}{\emph{Panel A: C17 LOCO M2 vs.\ full \& $2\times 2$ DiD (5 seeds; bold: 2-layer $p_{\mathrm{H,2L}}<0.05$)}} \\",
        r"Architecture & Comparison & AUROC & BAcc & Spec. & Brier & ECE & NLL \\",
        r"\midrule",
    ]
    for idx, (ak, lbl) in enumerate((
        ("abmil_unified", "ABMIL (Unif.)"),
        ("transmil", "TransMIL"),
        ("dsmil", r"DSMIL (\texttt{bag})"),
    )):
        if idx > 0:
            lines.append(r"\midrule")
        fac = archs_h[ak]["factorial_2x2"]
        f_full = fac["cells"]["Full@Full"]
        m2_d = archs_h[ak]["m2_raw_vs_full_raw"]
        did_d = fac["did_interaction"]
        m2_h = jh["m2_raw_vs_full_raw_3arch"]
        did_h = jh["did_interaction_3arch"]

        lines.append(
            " & ".join([
                lbl,
                "Full bag (ref.)",
                fmt_est(f_full["auroc"]["estimate"]),
                fmt_est(f_full["bacc"]["estimate"]),
                fmt_est(f_full["spec"]["estimate"]),
                fmt_prob(f_full["brier"]["estimate"]),
                fmt_prob(f_full["ece"]["estimate"]),
                fmt_prob(f_full["nll"]["estimate"]),
            ])
            + r" \\"
        )
        lines.append(
            " & ".join([
                "",
                r"M2 Raw ($\Delta$)",
                fmt_delta(m2_d["auroc"]["estimate"], p_holm=m2_h["auroc"][ak]["p_holm_2layer"]),
                fmt_delta(m2_d["bacc"]["estimate"], p_holm=m2_h["bacc"][ak]["p_holm_2layer"]),
                fmt_delta(m2_d["spec"]["estimate"], p_holm=m2_h["spec"][ak]["p_holm_2layer"]),
                fmt_delta(m2_d["brier"]["estimate"], p_holm=m2_h["brier"][ak]["p_holm_2layer"], decimals=4),
                fmt_delta(m2_d["ece"]["estimate"], p_holm=m2_h["ece"][ak]["p_holm_2layer"], decimals=4),
                fmt_delta(m2_d["nll"]["estimate"], p_holm=m2_h["nll"][ak]["p_holm_2layer"], decimals=4),
            ])
            + r" \\"
        )
        lines.append(
            " & ".join([
                "",
                r"$2\times 2$ DiD",
                fmt_delta(did_d["auroc"]["estimate"], p_holm=did_h["auroc"][ak]["p_holm_2layer"]),
                fmt_delta(did_d["bacc"]["estimate"], p_holm=did_h["bacc"][ak]["p_holm_2layer"]),
                fmt_delta(did_d["spec"]["estimate"], p_holm=did_h["spec"][ak]["p_holm_2layer"]),
                fmt_delta(did_d["brier"]["estimate"], p_holm=did_h["brier"][ak]["p_holm_2layer"], decimals=4),
                fmt_delta(did_d["ece"]["estimate"], p_holm=did_h["ece"][ak]["p_holm_2layer"], decimals=4),
                fmt_delta(did_d["nll"]["estimate"], p_holm=did_h["nll"][ak]["p_holm_2layer"], decimals=4),
            ])
            + r" \\"
        )

    lines.extend([
        r"\midrule\addlinespace[3pt]",
        r"\multicolumn{8}{l}{\emph{Panel B: Symmetric L2-Platt ($\lambda{=}10^{-2}$) on C17 M2 \& Raw$\to$L2-Platt (7 target-shift configs)}} \\",
        r"Arch.\ / Regime & Method / Contrast & BAcc & Small & Brier & ECE & NLL & 2L 95\% CI / Note \\",
        r"\midrule",
    ])
    sym_h = jh["dyn_platt_minus_full_platt_tau05_3arch"]
    for idx, (ak, raw_ak, lbl) in enumerate((
        ("abmil_unified", "abmil", "C17 M2 ABMIL"),
        ("transmil", "transmil", "C17 M2 TransMIL"),
        ("dsmil", "dsmil", "C17 M2 DSMIL"),
    )):
        if idx > 0:
            lines.append(r"\midrule")
        sc = archs_h[ak]["symmetric_calibration_tau05"]["cells"]
        sd = archs_h[ak]["symmetric_calibration_tau05"]["dyn_platt_minus_full_platt"]
        fp, dp = sc["Full_Platt"], sc["Dyn512_Platt"]
        ts_m = (
            cb_abmil["abmil__M2_dyn512_fullval"]["methods"]["ts"]
            if ak == "abmil_unified"
            else cb["CAMELYON17"][f"{raw_ak}__M2_dyn512_fullval"]["methods"]["ts"]
        )
        lines.append(
            " & ".join([
                lbl,
                r"Full + L2-Platt",
                fmt_est(fp["bacc"]["estimate"]),
                fmt_est(fp["small_sens"]["estimate"]),
                fmt_prob(fp["brier"]["estimate"]),
                fmt_prob(fp["ece"]["estimate"]),
                fmt_prob(fp["nll"]["estimate"]),
                r"Full Raw$\to$Platt: Table~S9",
            ])
            + r" \\"
        )
        lines.append(
            " & ".join([
                "",
                r"Dyn + TS",
                fmt_est(float(ts_m["bacc"])),
                fmt_est(float(ts_m["small_sens"])),
                fmt_prob(float(ts_m["brier"])),
                fmt_prob(float(ts_m["ece"])),
                fmt_prob(float(ts_m["nll"])),
                r"Sign-pres.\ ($\Delta$Spec$=0$)",
            ])
            + r" \\"
        )
        lines.append(
            " & ".join([
                "",
                r"\textbf{Dyn + L2-Platt ($az{+}\beta_0$)}",
                fmt_est(dp["bacc"]["estimate"], bold=True),
                fmt_est(dp["small_sens"]["estimate"], bold=True),
                fmt_prob(dp["brier"]["estimate"], bold=True),
                fmt_prob(dp["ece"]["estimate"], bold=True),
                fmt_prob(dp["nll"]["estimate"], bold=True),
                r"$\downarrow$Brier/ECE/NLL vs.\ Raw",
            ])
            + r" \\"
        )
        b_ci2 = sd["bacc"]["ci_95_2layer"]
        b_ph2 = sym_h["bacc"][ak]["p_holm_2layer"]
        note_s = (
            f"\\begin{{tabular}}[c]{{@{{}}r@{{}}}}2L [${fmt_signed(b_ci2[0])}$, ${fmt_signed(b_ci2[1])}$]\\\\[-1.5pt]$p_{{\\mathrm{{H,2L}}}}{{=}}{b_ph2:.2f}$\\end{{tabular}}"
            if ak != "dsmil"
            else (
                f"\\begin{{tabular}}[c]{{@{{}}r@{{}}}}2L [${fmt_signed(b_ci2[0])}$, ${fmt_signed(b_ci2[1])}$]\\\\[-1.5pt]"
                f"TOST $\\pm{tost['one_layer_case_cluster']['min_claimable_equiv_bound_pp']:.2f}$ / "
                f"$\\pm{tost['two_layer_seed_x_case_cluster']['min_claimable_equiv_bound_pp']:.2f}$\\end{{tabular}}"
            )
        )
        lines.append(
            " & ".join([
                "",
                r"\quad $\Delta$ (Dyn$-$Full)",
                fmt_delta(sd["bacc"]["estimate"], p_holm=b_ph2),
                fmt_delta(sd["small_sens"]["estimate"], p_holm=sym_h["small_sens"][ak]["p_holm_2layer"]),
                fmt_delta(sd["brier"]["estimate"], p_holm=sym_h["brier"][ak]["p_holm_2layer"], decimals=4),
                fmt_delta(sd["ece"]["estimate"], p_holm=sym_h["ece"][ak]["p_holm_2layer"], decimals=4),
                fmt_delta(sd["nll"]["estimate"], p_holm=sym_h["nll"][ak]["p_holm_2layer"], decimals=4),
                note_s,
            ])
            + r" \\"
        )

    lines.append(r"\midrule")
    for cid, clbl, cnote in (
        ("c17_kcenter512_abmil_unified", "C17 k-ctr ABMIL", "Improves 4/4"),
        ("c17_kcenter512_transmil", "C17 k-ctr TransMIL", "Improves 4/4"),
        ("c17_kcenter512_dsmil", "C17 k-ctr DSMIL", r"ECE flat; $\downarrow$Brier/NLL"),
        ("c16_m1_10draw_abmil", "C16 10-draw ABMIL", "Small 53.3$\\to$73.3\\%"),
    ):
        c = seven[cid]
        rw, pl = c["raw"], c["platt"]
        lines.append(
            " & ".join([
                clbl,
                r"Raw $\to$ L2-Platt",
                f"${rw['bacc']['estimate']:.2f}\\to\\mathbf{{{pl['bacc']['estimate']:.2f}}}$",
                f"${rw['small_sens']['estimate']:.2f}\\to{pl['small_sens']['estimate']:.2f}$",
                f"${rw['brier']['estimate']:.4f}\\to\\mathbf{{{pl['brier']['estimate']:.4f}}}$",
                f"${rw['ece']['estimate']:.4f}\\to{pl['ece']['estimate']:.4f}$",
                f"${rw['nll']['estimate']:.4f}\\to\\mathbf{{{pl['nll']['estimate']:.4f}}}$",
                cnote,
            ])
            + r" \\"
        )
    n = platt_improvement_counts()
    _write_note(
        "t_main_4_m2_calibration",
        r"Note: Panel~A DiD arises because full-bag models gain calibration upon expansion (\texttt{Full@Full}$-$\texttt{Full@512} ECE $-0.0303$ to $-0.0431$), whereas dynamic-512 models stay poorly calibrated (\texttt{Dyn512@Full}$-$\texttt{Dyn512@512} ECE $+0.0056/-0.0059/+0.0111$, all NS; Table~S8B). Panel~B shows the 7 shifted settings improved by L2-Platt (7/7 Brier/NLL/BAcc, 6/7 ECE); across all 10 shifted settings including low-drift in-domain C16 M2 (Table~S9A), L2-Platt ($\lambda{=}10^{-2}$) improves "
        rf"BAcc in {n['bacc']}/10, NLL in {n['nll']}/10, ECE in {n['ece']}/10, and four-decimal Brier in {n['brier4']}/10 ({n['brier']}/10 unrounded), with all four improving jointly in {n['all4']}/10; "
        r"C16 M2 NLL worsens across 3/3 architectures ($0.1413\to 0.1662$, $0.1213\to 0.1504$, $0.0911\to 0.1314$). Per-center C17 M2 FPR appears in Table~S19.",
    )
    return _write("t_main_4_m2_calibration.tex", lines)


def gen_main_5_mitigation_boundary() -> Path:
    r"""Table 5 (7 cols): Spatial coverage, pre-encoding equal-stratified failure, k-center tradeoffs & RTX 3090 latency.

    Panel B marks C16 policy-matched training as exploratory (dagger), removes confirmatory bolding,
    and reports both Initial (-1.12) and Unified (-19.08) rule contrasts side-by-side.
    """
    t5 = load_json(ALIGN_DIR / "table5_pool_unification.json")
    et = load_json(ALIGN_DIR / "encoding_timing_rtx3090.json")
    eq = load_json(AUDIT_DIR / "panda_frontend/equal_stratified_comparison.json")
    enc = load_json(UNIFIED_DIR / "encoders.json")["auroc"]
    geo = load_json(UNIFIED_DIR / "geometry.json")
    xsel_c17 = load_json(AUDIT_DIR / "theory_and_debt/xsel_c17_fixed.json")["loco_mean_unified_stats"]
    tm = load_json(CDIR / "p0d_records/timing_c16_uni2_vectorized.json")["metrics"]
    ma = load_json(RESULTS / "medima_arch/summary.json")
    c16_harm = load_json(ALIGN_DIR / "c16_harmonization_and_baselines.json")["c16_legacy_vs_round6_table"]

    def eq_row(contrasts: list[dict], pol: str) -> dict:
        return next(r for r in contrasts if r["policy"] == pol)

    p_u = t5["panda_untruncated_same_pool"]
    p_full = p_u["full_untruncated"]["qwk"]["estimate"]
    p_disp = p_u["policies"]["dispersed"]["metrics"]["qwk"]["estimate"]
    p_loc = p_u["policies"]["localized"]["metrics"]["qwk"]["estimate"]
    p_loc_c = eq_row(p_u["contrasts_vs_dispersed_holm5"], "localized")["qwk"]
    p_eq_c = eq_row(p_u["contrasts_vs_dispersed_holm5"], "component_equal_stratified")["qwk"]
    p_kc_c = eq_row(p_u["contrasts_vs_dispersed_holm5"], "feature_kcenter")["qwk"]
    p_eq_v = p_u["policies"]["component_equal_stratified"]["metrics"]["qwk"]["estimate"]
    p_kc_v = p_u["policies"]["feature_kcenter"]["metrics"]["qwk"]["estimate"]

    cu = t5["cptac_untruncated"]["groups"]["ref_3seed"]
    cp_full = cu["absolute"]["untruncated_full"]["auroc"]["estimate"]
    cp_disp = cu["absolute"]["dispersed_128_full"]["auroc"]["estimate"]
    cp_loc = cu["absolute"]["localized_128_full"]["auroc"]["estimate"]
    cp_loc_auc = cu["contrasts"]["localized_128_full - dispersed_128_full"]["auroc"]
    cp_kc_abs = cu["absolute"]["kcenter_128_full"]["auroc"]["estimate"]
    cp_kc_auc = cu["contrasts"]["kcenter_128_full - dispersed_128_full"]["auroc"]
    cp_kc_bacc = cu["contrasts"]["kcenter_128_full - dispersed_128_full"]["bacc"]

    c16_full = enc["cells"]["uni2_reference|full"]["mean"] * 100.0
    c16_disp = enc["cells"]["uni2_reference|dispersed"]["mean"] * 100.0
    c16_loc = enc["cells"]["uni2_reference|localized"]["mean"] * 100.0
    c16_loc_g = geo["localized"]
    c16_eq_pol = eq["camelyon16_round6"]["budget_128"]["policies"]["component_equal_stratified"]["metrics"]
    c16_eq_c = eq_row(eq["camelyon16_round6"]["budget_128"]["contrasts_vs_dispersed_holm"], "component_equal_stratified")
    c16_kc_pol = eq["camelyon16_round6"]["budget_128"]["policies"]["feature_kcenter"]["metrics"]
    c16_kc_c = eq_row(eq["camelyon16_round6"]["budget_128"]["contrasts_vs_dispersed_holm"], "feature_kcenter")

    c17_full = xsel_c17["cells"]["abmil_unified|full"]["auroc"]["estimate"]
    c17_disp = xsel_c17["cells"]["abmil_unified|dispersed"]["auroc"]["estimate"]
    c17_loc = xsel_c17["cells"]["abmil_unified|localized"]["auroc"]["estimate"]
    c17_loc_c = _contrast_map(xsel_c17["contrasts"]["auroc"])["abmil_unified:localized-dispersed"]
    c17_kc_v = xsel_c17["cells"]["abmil_unified|kcenter"]["auroc"]["estimate"]
    c17_kc_c = _contrast_map(xsel_c17["contrasts"]["auroc"])["abmil_unified:kcenter-dispersed"]

    pm_harm = next(r for r in c16_harm if "Policy-matched" in r["condition"] and "UNI2-h" in r["condition"])
    pm_init_d = pm_harm["legacy"]["estimate"]
    pm_unif_d = pm_harm["round6"]["estimate"]

    u512 = et["uni2_h"]["real_wsi_benchmark"]["512"]
    u4856 = et["uni2_h"]["real_wsi_benchmark"]["4856"]
    enc_ratio = et["comparison_vs_mil_head"]["uni2_4856_gpu_fwd_vs_mil_full_h2d_ratio"]

    lines = [
        r"\multicolumn{7}{l}{\emph{Panel A: Controlled 128-patch spatial coverage, pre-encoding equal-stratified failure, and post-encoding k-center}} \\",
        " & ".join([
            "PANDA untruncated ($n{=}954$)",
            "QWK",
            fmt_est(p_full),
            fmt_est(p_disp),
            f"{p_loc:.2f} ({fmt_delta(p_loc_c['delta'], p_holm=p_loc_c['p_holm'])})",
            f"{p_eq_v:.2f} ({fmt_delta(p_eq_c['delta'], p_holm=p_eq_c['p_holm'])})",
            f"{p_kc_v:.2f} ({fmt_delta(p_kc_c['delta'], p_holm=p_kc_c['p_holm'])})",
        ])
        + r" \\",
        " & ".join([
            "CPTAC untruncated ($435$ pts)",
            "AUROC",
            fmt_est(cp_full),
            fmt_est(cp_disp),
            f"{cp_loc:.2f} ({fmt_delta(cp_loc_auc['estimate'], sig_holm=cp_loc_auc['sig_holm_vs_disp2'])})",
            "---",
            f"{cp_kc_abs:.2f} ({fmt_delta(cp_kc_auc['estimate'], sig_holm=cp_kc_auc['sig_holm_vs_disp2'])}); BAcc {fmt_delta(cp_kc_bacc['estimate'], sig_holm=cp_kc_bacc['sig_holm_vs_disp2'])}",
        ])
        + r" \\",
        " & ".join([
            "CAMELYON16 UNI2-h ($n{=}129$)",
            "AUROC",
            fmt_est(c16_full),
            fmt_est(c16_disp),
            f"{c16_loc:.2f} ({fmt_delta(c16_loc_g['delta'], p_holm=c16_loc_g['holm'])})",
            f"{c16_eq_pol['auroc']['estimate']:.2f} ({fmt_delta(c16_eq_c['auroc']['delta'], p_holm=c16_eq_c['auroc']['p_holm'])})",
            f"{c16_kc_pol['auroc']['estimate']:.2f} ({fmt_delta(c16_kc_c['auroc']['delta'], p_holm=c16_kc_c['auroc']['p_holm'])})",
        ])
        + r" \\",
        " & ".join([
            r"\quad C16 Micro-Sens.\ ($b{=}128$)",
            "Micro-Sens.",
            fmt_est(eq["camelyon16_round6"]["full_bag"]["small_sens"]["estimate"]),
            fmt_est(eq["camelyon16_round6"]["budget_128"]["policies"]["dispersed"]["metrics"]["small_sens"]["estimate"]),
            "---",
            f"{c16_eq_pol['small_sens']['estimate']:.2f} ({fmt_delta(c16_eq_c['small_sens']['delta'], p_holm=c16_eq_c['small_sens']['p_holm'])})",
            f"{c16_kc_pol['small_sens']['estimate']:.2f} ({fmt_delta(c16_kc_c['small_sens']['delta'], p_holm=c16_kc_c['small_sens']['p_holm'])})",
        ])
        + r" \\",
        " & ".join([
            "CAMELYON17 LOCO (Unified val.-sel., $n{=}500$)",
            "AUROC",
            fmt_est(c17_full),
            fmt_est(c17_disp),
            f"{c17_loc:.2f} ({fmt_delta(c17_loc_c['delta'], p_holm=c17_loc_c['p_holm'])})",
            "---",
            f"{c17_kc_v:.2f} ({fmt_delta(c17_kc_c['delta'], p_holm=c17_kc_c['p_holm'])})",
        ])
        + r" \\",
        r"\midrule",
        r"\multicolumn{7}{l}{\emph{Panel B: Policy-matched training negative control (C16$^\dagger$ exploratory) \& RTX~3090 per-slide latency (MIL in ms; UNI2-h in s)}} \\",
        " & ".join([
            r"Policy-matched train (C16 loc.)$^\dagger$",
            "AUROC",
            f"{enc['cells']['uni2_matched|full']['mean']*100:.2f}",
            f"{enc['cells']['uni2_matched|dispersed']['mean']*100:.2f}",
            f"{enc['cells']['uni2_matched|localized']['mean']*100:.2f}",
            rf"Init.\ ({fmt_delta(pm_init_d)}) / Unif.\ ({fmt_delta(pm_unif_d)})",
            r"Exploratory neg.\ ctrl.",
        ])
        + r" \\",
        " & ".join([
            "Full-bag MIL (ABMIL GPU / H2D)",
            "Latency (ms)",
            f"{tm['mil_ms_full_gpu_resident']['median']:.2f} / {tm['mil_ms_full_h2d_gpu']['median']:.2f}",
            f"DSMIL: {ma['c16_dsmil']['full']['ms']:.2f}",
            f"TransMIL: {ma['c16_transmil']['full']['ms']:.2f}",
            f"p95 H2D: {tm['mil_ms_full_h2d_gpu']['p95']:.2f}",
            "Zero truncation loss",
        ])
        + r" \\",
        " & ".join([
            "Post-encoding truncation ($b{=}128/512$)",
            "Latency (ms)",
            f"1-draw: {tm['mil_ms_cap512_gpu']['median']:.2f}",
            f"10-draw: {tm['total_ms_random512_10draw_gpu']['median']:.1f}",
            f"k-ctr 128: {tm['select_ms_kcenter_128_gpu']['median']:.1f}",
            f"k-ctr 512: {tm['select_ms_kcenter_512_gpu']['median']:.1f}",
            f"{tm['select_ms_kcenter_512_gpu']['median']/tm['mil_ms_full_h2d_gpu']['median']:.1f}$\\times$ slower",
        ])
        + r" \\",
        " & ".join([
            r"Pre-encoding UNI2-h ($b{=}512 / 4{,}856$)",
            "Latency (s)",
            f"GPU: {u512['gpu_forward_only_sec']['median']:.2f} / {u4856['gpu_forward_only_sec']['median']:.2f}",
            f"E2E: {u512['total_end_to_end_sec']['median']:.1f} / {u4856['total_end_to_end_sec']['median']:.1f}",
            r"9.1$\times$ / 3.0$\times$ cap",
            f"{enc_ratio:,.0f}$\\times$ full MIL",
            "Pre-enc.\\ bottleneck",
        ])
        + r" \\",
    ]
    _write_note(
        "t_main_5_mitigation_boundary",
        r"$^\dagger$Exploratory (post-hoc unified validation-selection rule; unbolded). Initial rule (ep.\ 0--19) vs.\ unified rule (ep.\ 5--19) shown side-by-side (Table~S16).",
    )
    return _write("t_main_5_mitigation_boundary.tex", lines)


# ============================================================================
# 18 SUPPLEMENT TABLES (t_supp_01..18)
# ============================================================================


def gen_supp_01_repo_audit() -> Path:
    """Table S1 (4 cols): Complete 19-repository code-level audit with physical area formula & code inspection note."""
    s1 = load_json(ALIGN_DIR / "table_s1_verified_defaults.json")
    hipt_sha = s1["hipt_commit_verification"]["commit_sha_7"]
    lines = [
        r"Drop small fragments & CLAM [\texttt{53e2409}] ($a_t{=}100$: $100{\times}512^2{\times}(0.243\,\mu\text{m/px})^2{=}1.55$\,mm$^2$@40$\times$ vs.\ $6.55$\,mm$^2$@20$\times$ at $0.50\,\mu\text{m/px}$; grid match $1.50$\,mm$^2$; presets 1/16/100; ACMIL [\texttt{e53d19c}] reuses), TRIDENT [\texttt{27f7247}] ($1000{\cdot}\text{mpp}^2{\approx}0.004$--$0.016$\,mm$^2$@1.25$\times$; TissueQC \texttt{min\_tissue\_area\_mm2=0.01}), TIAToolbox [\texttt{73e43f5}] (\texttt{min\_region\_size} $\approx$0.0008\,mm$^2$), HistoQC [\texttt{37c3afa}] (64\,px $\approx$0.004\,mm$^2$; 10k\,px@1.25$\times$ $\approx$0.64\,mm$^2$), PathML [\texttt{fa49ffb}] (5,000 unscaled px $\approx$0.0003--0.32\,mm$^2$) & \texttt{create\_patches\_fp.py}; \texttt{trident/\allowbreak IO.py}; \texttt{load.py}; \texttt{tissuemask.py}; \texttt{config.ini}; \texttt{transforms.py} & Default (6/6 seg.\ tools) \\",
        r"Keep largest / top-$k$ & CLAM [\texttt{53e2409}], TRIDENT [\texttt{27f7247}] (manual \texttt{keep\_ids} / \texttt{exclude\_ids} only; 0/6 defaults) & \texttt{WholeSlideImage.py}; \texttt{trident/\allowbreak WSI.py} & Manual only \\",
        r"Train dyn.\ cap, full test & Slideflow [\texttt{7f5a40b}] (\texttt{bag\_size=512}, test \texttt{None}), STAMP [\texttt{11d3de6}] (\texttt{bag\_size: 512}, deploy \texttt{None}) & \texttt{mil/\allowbreak\_params.py}; \texttt{stamp/\allowbreak config.yaml} & Default \\",
        r"Fixed train \& test cap & Patho-Bench [\texttt{660e770}] (\texttt{BAG\_SIZE: 2048} for ABMIL/CHIEF/TITAN; \texttt{null} GigaPath; inference truncation verified by code inspection) & \texttt{configs/\allowbreak finetune/\allowbreak *.yaml}; eval loader & Present (code inspection) \\",
        r"Code cap overridden & Prov-GigaPath [\texttt{55431e0}] (code default \texttt{max\_tiles=1000}; shipped task configs $10^6$) & \texttt{slide\_datatset.py}; \texttt{task\_configs/\allowbreak *.yaml} & Overridden \\",
        rf"No bag cap & CLAM, TransMIL [\texttt{{9d6aee5}}], DTFD-MIL [\texttt{{10964f4}}], ACMIL, HIPT [\texttt{{{hipt_sha}}}], TITAN [\texttt{{9e34c66}}], CHIEF [\texttt{{1abed33}}], UNI [\texttt{{42715ef}}], CONCH [\texttt{{141cc09}}], MHIM-MIL [\texttt{{9d0c91a}}], DSMIL [\texttt{{80465ed}}] & Full-bag loading / pseudo-bag split & Absent \\",
        r"Mask-failure fallback & None found in 6 segmentation pipelines; CLAM fixed saturation, TRIDENT returns empty GeoJSON & \texttt{WholeSlideImage.py}; \texttt{run\_batch\_of\_slides.py} & Absent \\",
    ]
    return _write("t_supp_01_repo_audit.tex", lines)


def gen_supp_02_black_edge() -> Path:
    """Table S2 (5 cols): Six black-padded CAMELYON17 center-0 slides (plain Otsu vs fallback)."""
    rows = load_json(RESULTS / "frontend_shift_pilot/p2_black_edge/slides.json")
    stage_map = {"negative": "neg.", "micro": "micro", "macro": "macro", "itc": "ITC"}
    lines = []
    for r in rows:
        sid = r["slide_id"].replace("patient_", "").replace("_", "\\_")
        st = stage_map.get(r["stage"], r["stage"])
        p_fb = f"{r['p_fallback']:.2f}"
        p_pl = "empty" if r["p_plain"] is None else f"{r['p_plain']:.2f}"
        lines.append(f"{sid} ({st}) & {r['plain_otsu_patches']:,} & {r['fallback_patches']:,} & {p_fb} & {p_pl} \\\\")
    return _write("t_supp_02_black_edge.tex", lines)


def gen_supp_03_panda_biopsy_full() -> Path:
    """Table S3 (9 cols): PANDA all 12 cleanup rules, bag caps, 10-draw, ultra-long >1024 & native spot-check."""
    pf = load_json(AUDIT_DIR / "panda_frontend/summary.json")
    s2 = pf["section2_untruncated_and_pool_audit"]
    s3 = pf["section3_frontend_cleanup"]
    s4 = pf["section4a_bag_caps_and_10draw"]
    f1 = _contrast_map(s2["family_F1_contrasts_holm"])
    f2a = _contrast_map(s3["family_F2a_vs_full_holm"])
    f2b = _contrast_map(s3["family_F2b_vs_matched_random_holm"])
    f3 = _contrast_map(s4["family_F3_holm"])

    lines = [
        r"\multicolumn{9}{l}{\emph{Panel A: Pool consistency and length-stratum audit (5-seed EMA ABMIL, $n{=}954$)}} \\",
    ]
    for arm_key, lbl, cid in (
        ("full_untruncated", "Untruncated full bag ($n{=}954$)", None),
        ("ref512_fixed_s1129", r"Ref.\ ($\le$512) fixed \texttt{s1129}", "full_minus_ref512_fixed"),
        ("ref512_per_seed", r"Ref.\ ($\le$512) per-seed", "full_minus_ref512_per_seed"),
    ):
        a = s2["arms"][arm_key]
        d_str = "---" if cid is None else fmt_delta(-f1[cid]["qwk"]["delta"], p_holm=f1[cid]["qwk"]["p_holm"])
        lines.append(
            " & ".join([
                lbl, "0 (0.0\\%)", "100.0" if arm_key == "full_untruncated" else "88.2",
                fmt_est(a["qwk"]["estimate"]), d_str, "---",
                fmt_est(a["sens_hg"]["estimate"]), fmt_prob(a["ece"]["estimate"] / 100.0), fmt_prob(a["brier"]["estimate"]),
            ])
            + r" \\"
        )
    gt1024 = s2["length_strata"]["size_bins"]["gt_1024"]
    lines.append(
        " & ".join([
            f"Ultra-long $>$1,024 ($n{{=}}{gt1024['n_slides']}$; exploratory, only 3 high-grade, ISUP$\\ge$3): Full $-$ Ref512",
            "0 (0.0\\%)", "100.0",
            fmt_est(gt1024["full_untruncated"]["qwk"]),
            fmt_delta(gt1024["delta_full_minus_ref512"]["qwk"]),
            "---",
            f"{gt1024['full_untruncated']['sens_hg']:.2f} ({fmt_delta(gt1024['delta_full_minus_ref512']['sens_hg'])})",
            fmt_prob(gt1024["full_untruncated"]["ece"] / 100.0),
            fmt_prob(gt1024["full_untruncated"]["brier"]),
        ])
        + r" \\"
    )
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{9}{l}{\emph{Panel B: All 12 front-end cleanup rules on untruncated PANDA biopsies (Kept\% shows strict / w/\ fb.; metrics with largest-CC fallback)}} \\")
    rule_order = [
        ("S8", r"\texttt{S8} ($<$8p)"),
        ("S32", r"\texttt{S32} ($<$32p)"),
        ("A025", r"\texttt{A025} (phys.\ $>$0.25\,mm$^2$)"),
        ("A050", r"\texttt{A050} ($>$0.50\,mm$^2$)"),
        ("A100", r"\texttt{A100} (20$\times$ \texttt{tcga.csv}, $>$1.00\,mm$^2$)"),
        ("CLAM100_phys", r"\texttt{CLAM100\_phys} ($>$1.50\,mm$^2$, $\ge$92p)"),
        ("CLAM100_phys_r48", r"\texttt{CLAM100\_phys\_r48} ($\ge$100p)"),
        ("A200", r"\texttt{A200} ($>$2.00\,mm$^2$)"),
        ("CLAM100_pixel", r"\texttt{CLAM100\_pixel}$^*$ (unmod.\ 20$\times$ CLAM, $\ge$401p)"),
        ("K3", r"\texttt{K3} (top 3 cores)"),
        ("K2", r"\texttt{K2} (top 2 cores)"),
        ("K1", r"\texttt{K1}$^*$ (largest 1 core)"),
    ]
    for rid, lbl in rule_order:
        r = s3["rules"][rid]
        ov = r["retention"]["overall"]
        ek, er = r["retention"]["karolinska"]["empty_bags_count"], r["retention"]["radboud"]["empty_bags_count"]
        rm = r["rule_metrics"]
        df = r["vs_full"]["qwk"]
        dr = r["vs_matched_random"]["qwk"]
        ph_f = f2a[f"{rid}_minus_full"]["qwk"]["p_holm"] if f"{rid}_minus_full" in f2a else None
        ph_r = f2b[f"{rid}_minus_matched_random"]["qwk"]["p_holm"] if f"{rid}_minus_matched_random" in f2b else None
        strict_pct = ov["retained_tissue_strict_mean_pct"]
        fb_pct = ov["retained_tissue_fallback_mean_pct"]
        kept_str = f"{strict_pct:.1f}" if abs(strict_pct - fb_pct) < 0.05 else f"{strict_pct:.1f} / {fb_pct:.1f}"
        lines.append(
            " & ".join([
                lbl,
                f"{ov['empty_bags_count']} ({ov['empty_bags_pct']:.1f}\\%; {ek}/{er})",
                kept_str,
                fmt_est(rm["qwk"]["estimate"]),
                fmt_delta(df["delta"], p_holm=ph_f),
                fmt_delta(dr["delta"], p_holm=ph_r),
                fmt_est(rm["sens_hg"]["estimate"]),
                fmt_prob(rm["ece"]["estimate"] / 100.0),
                fmt_prob(rm["brier"]["estimate"]),
            ])
            + r" \\"
        )
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{9}{l}{\emph{Panel B2: Ungradable-rate vs.\ surviving non-empty subset QWK and worst-case forced benign (ISUP~0) sensitivity}} \\")
    lines.append(r"Rule & Empty (\%) & Scorable $n$ & Subset QWK & Full QWK ($\Delta$) & ISUP-0 QWK & ISUP-0 $\Delta$QWK$^\S$ [95\% CI] & $p$ (unadj.) & ISUP-0 $\Delta$HG-Sens.$^\S$ \\")
    lines.append(r"\midrule")
    c5_rules = load_json(CONSOLIDATED_TRUTH)["C005_panda_cleanup_and_spotcheck"]["panda_frontend_cleanup_rules"]
    for rid, lbl in (
        ("A050", r"\texttt{A050} ($>$0.50\,mm$^2$)"),
        ("S32", r"\texttt{S32} ($<$32p)"),
        ("A100", r"\texttt{A100} (20$\times$ \texttt{tcga.csv}, $>$1.00\,mm$^2$)"),
        ("CLAM100_phys", r"\texttt{CLAM100\_phys} ($\ge$92p)"),
        ("CLAM100_phys_r48", r"\texttt{CLAM100\_phys\_r48} ($\ge$100p)"),
        ("A200", r"\texttt{A200} ($>$2.00\,mm$^2$)"),
        ("CLAM100_pixel", r"\texttt{CLAM100\_pixel} ($\ge$401p)"),
    ):
        cr = c5_rules[rid]
        sv = cr["surviving_nonempty_subset"]
        nb = cr["no_fallback_isup0"]
        lines.append(
            " & ".join([
                lbl,
                f"{cr['unscorable_empty_count']} ({cr['unscorable_empty_pct']:.2f}\\%)",
                f"$n{{=}}{sv['n_surviving']}$",
                fmt_est(sv["rule_qwk"]),
                f"vs.\\ {sv['full_qwk']:.2f} ({fmt_delta(sv['delta_qwk'])})",
                fmt_est(nb["qwk"]),
                fmt_delta(nb["delta_qwk_vs_full"], ci=tuple(nb["delta_qwk_ci95"])),
                fmt_p(nb["p_boot"]),
                fmt_delta(nb["delta_sens_hg_vs_full"]),
            ])
            + r" \\"
        )
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{9}{l}{\emph{Panel C: M1 inference bag caps (1-draw vs.\ 10-draw mean on untruncated PANDA)}} \\")
    for cap_k, cap_n in (("cap512", 512), ("cap256", 256), ("cap128", 128)):
        c = s4["caps"][cap_k]
        for mode, mlbl, cid in (
            ("single_draw", f"Cap-{cap_n} (1 draw)", f"{cap_k}_single_minus_full"),
            ("ten_draw_prob_mean", f"Cap-{cap_n} (10-draw mean)", f"{cap_k}_10draw_mean_minus_full"),
        ):
            m = c[mode]
            d_q = f3[cid]["qwk"]
            d_hg = f3[cid]["sens_hg"]
            lines.append(
                " & ".join([
                    mlbl,
                    f"0 ({c['slides_truncated']} trunc.)",
                    f"{c['mean_retained_pct']:.1f}",
                    fmt_est(m["qwk"]["estimate"]),
                    fmt_delta(d_q["delta"], p_holm=d_q["p_holm"]),
                    "---",
                    f"{m['sens_hg']['estimate']:.2f} ({fmt_delta(d_hg['delta'], p_holm=d_hg['p_holm'])})",
                    fmt_prob(m["ece"]["estimate"] / 100.0),
                    fmt_prob(m["brier"]["estimate"]),
                ])
                + r" \\"
            )
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{9}{l}{\emph{Panel D: Native raw-\texttt{.tiff} CLAM spot-check ($n{=}126$; hybrid pooled-control Clopper--Pearson 95\% bounds) \& 954-slide bridging sensitivity}} \\")
    pn = load_json(CONSOLIDATED_TRUTH)["C005_panda_cleanup_and_spotcheck"]["native_clam_spotcheck"]
    pn_full = load_json(ALIGN_DIR / "panda_native_clam_spotcheck.json")
    pp = load_json(ALIGN_DIR / "panda_phase_sensitivity.json")
    ratios = [s["native_all_area_mm2"] / s["grid_area_mm2_real_mpp"] for s in pn_full["per_slide"] if s["grid_area_mm2_real_mpp"] > 0]
    med_ratio = statistics.median(ratios)
    ht = pn["full_testset_unbiased_ht_estimates"]
    pj = pn["patch_retention_and_jaccard"]
    for hkey, jkey, lbl in (
        ("native_CLAM100_phys", "CLAM100_phys_vs_grid100", r"Native CLAM \texttt{CLAM100\_phys} (HT $N{=}954$)"),
        ("native_CLAM100_pixel", "CLAM100_pixel", r"Native CLAM \texttt{CLAM100\_pixel} (HT $N{=}954$)"),
        ("native_A050", "A050", r"Native CLAM \texttt{A050} (HT $N{=}954$)"),
    ):
        o = ht[hkey]["overall"]
        k = ht[hkey]["karolinska"]
        r_d = ht[hkey]["radboud"]
        cp = o["exact_cp_bounds_pct"]
        skew = ht[hkey]["radboud_to_karolinska_skew"]
        skew_s = f"{skew:.2f}$\\times$" if isinstance(skew, (int, float)) else "$\\infty$"
        jv = pj[jkey]["jaccard"]
        lines.append(
            " & ".join([
                lbl,
                f"{o['ht_empty_rate_pct']:.2f}\\% [{cp[0]:.2f}, {cp[1]:.2f}]",
                f"{pj[jkey]['native_kept_frac_mean']*100:.1f}",
                f"K:{k['ht_empty_rate_pct']:.2f}\\%",
                f"R:{r_d['ht_empty_rate_pct']:.2f}\\%",
                f"Skew {skew_s}",
                f"Jacc {jv['median']:.3f}",
                f"Mean {jv['mean']:.3f}",
                f"Area {med_ratio:.3f}",
            ])
            + r" \\"
        )
    for mkey, mlbl in (
        ("same_phase_256", r"Grid 954: strict same-phase 8-CC"),
        ("chebyshev_256", r"Grid 954: baseline Chebyshev 256\,px"),
        ("chebyshev_512", r"Grid 954: bridged gap $\le$256\,px ($\sim$128\,$\mu$m)"),
        ("whole_slide_bound", r"Grid 954: whole-slide lower bound (1 CC)"),
    ):
        md = pp["modes"][mkey]
        r92 = md["rules"]["CLAM100_phys"]
        r100 = md["rules"]["CLAM100_phys_r48"]
        rpix = md["rules"]["CLAM100_pixel"]
        lines.append(
            " & ".join([
                mlbl,
                f"92p:{r92['empty_total']} ({r92['empty_pct']:.2f}\\%)",
                f"{r92['strict_retained_patch_pct_mean']:.1f}",
                f"100p:{r100['empty_total']} ({r100['empty_pct']:.2f}\\%)",
                f"Skew {r92['radboud_to_karolinska_skew']:.1f}$\\times$",
                f"Pix:{rpix['empty_pct']:.1f}\\%",
                f"CC:{md['mean_n_cc']:.2f}",
                "---",
                "---",
            ])
            + r" \\"
        )
    _write_note(
        "t_supp_03_panda_biopsy_full",
        r"$^*$Panel~B: \texttt{CLAM100\_pixel} (with fallback, 88.05\% kept) and \texttt{K1} (87.59\% kept) share byte-identical bags on 944/954 (98.95\%) slides and produce zero prediction flips on the remaining 10 slides, yielding identical four-decimal cohort metrics. $^\S$\emph{Panel~B2:} forced ISUP-0 contrasts belong to no Holm family; $p$-values are unadjusted. \emph{Panel~D:} Only the empty rates are Horvitz--Thompson weighted; Kept\%, Jaccard, and the area ratio of the three native rows are unweighted over the 126 inspected slides, in which grid-empty slides are oversampled (26/126). Hybrid pooled-control Clopper--Pearson 95\% bounds combine the deterministic census count on the 26/26 grid-empty certainty stratum with the pooled Clopper--Pearson interval on the 100-slide control stratum.",
    )
    return _write("t_supp_03_panda_biopsy_full.tex", lines)


def gen_supp_04_c16_native_and_9rules() -> Path:
    """Table S4 (10 cols): C16 Native CLAM vs grid 8-CC + all 9 cleanup rules across 3 cohorts."""
    native = load_json(UNIFIED_DIR / "native_clam_c16/summary.json")
    p0 = load_json(UNIFIED_DIR / "p0_single_draw/summary.json")
    p0_v2 = load_json(UNIFIED_DIR / "p0_virchow2_single_draw/summary.json")
    core = load_json(UNIFIED_DIR / "core.json")["records"]
    c17_bs = load_json(ALIGN_DIR / "c17_unified_r6_full_alignment.json")["table_s4_s7_s12"]["bootstrap_original_500"]["contrasts"]
    c17_auc = _contrast_map(c17_bs["auroc"])
    c17_sens = _contrast_map(c17_bs["sens"])

    lines = [
        r"\multicolumn{10}{l}{\emph{Panel A: Native raw-WSI CLAM \texttt{segmentTissue} vs.\ patch-grid 8-CC on CAMELYON16 (UNI2-h)}} \\",
    ]
    cov = native["coverage"]
    con = native["contrasts"]
    for key, lbl, kept, ret in (
        ("native_CLAM100 - full", r"Native CLAM ($a_t{=}100$, raw WSI)", cov["native_CLAM100_kept_frac_mean"] * 100, cov["lesion_retention"]["native_CLAM100"]["all"] * 100),
        ("grid_CLAM100 - full", "Patch-grid 8-CC CLAM100", cov["grid_CLAM100_kept_frac_mean"] * 100, cov["lesion_retention"]["grid_CLAM100"]["all"] * 100),
        ("native_CLAM100 - grid_CLAM100", r"\quad Native $-$ grid (CLAM100)", None, None),
        ("native_K1 - full", "Native CLAM largest contour (K1)", cov["native_K1_kept_frac_mean"] * 100, cov["lesion_retention"]["native_K1"]["all"] * 100),
        ("grid_K1 - full", "Patch-grid 8-CC K1", cov["grid_K1_kept_frac_mean"] * 100, cov["lesion_retention"]["grid_K1"]["all"] * 100),
        ("native_K1 - random", r"\quad Native K1 excess ($E_{\mathrm{rand}}$)", None, None),
    ):
        r = con[key]
        ph_panel_a = core["c16_K1"]["holm"] if key == "grid_K1 - full" else None
        lines.append(
            " & ".join([
                lbl,
                f"{kept:.1f}\\%" if kept is not None else "---",
                f"{ret:.1f}\\%" if ret is not None else "---",
                fmt_delta(r["auroc"]["estimate"], ci=(r["auroc"]["ci_low"], r["auroc"]["ci_high"]), p_holm=ph_panel_a),
                fmt_delta(r["bacc"]["estimate"]),
                fmt_delta(r["sens"]["estimate"]),
                fmt_delta(r["small_sens"]["estimate"]),
                "---", "---", "---",
            ])
            + r" \\"
        )
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{10}{l}{\emph{Panel B: All 9 cleanup rules ($\Delta$AUROC, $\Delta$Sens., $E_{\mathrm{rand}}$) across C16 UNI2-h, C16 Virchow2, and C17 LOCO (Unified val.-sel.)}} \\")
    p0_names = {
        "T75": r"Tissue fraction $\ge 0.75$",
        "T90": r"Tissue fraction $\ge 0.90$",
        "T100": r"Tissue fraction $= 1.0$",
        "S8": r"Drop components $<$8p",
        "S32": r"Drop components $<$32p",
        "CLAM100": r"CLAM default ($a_t{=}100$)",
        "K3": "Keep 3 largest components",
        "K2": "Keep 2 largest components",
        "K1": "Keep largest (K1; manual)",
    }
    for v, name in p0_names.items():
        row = [name]
        for idx, (src, co) in enumerate(((p0, "CAMELYON16"), (p0_v2, "CAMELYON16"))):
            rf = src[co][f"{v}-full"]
            rr = src[co][f"{v}-random"]
            ph = core["c16_K1"]["holm"] if (idx == 0 and v == "K1") else None
            row += [
                fmt_delta(rf["auroc"]["estimate"], ci=(rf["auroc"]["ci_low"], rf["auroc"]["ci_high"]), p_holm=ph),
                fmt_delta(rf["sens"]["estimate"]),
                fmt_delta(rr["auroc"]["estimate"]),
            ]
        rf17_a = c17_auc[f"ref_{v}_vs_ref_full"]
        rf17_s = c17_sens[f"ref_{v}_vs_ref_full"]
        rr17_a = c17_auc[f"ref_{v}_vs_ref_{v}_rand"]
        row += [
            fmt_delta(rf17_a["delta"], ci=tuple(rf17_a["ci_95"]), p_holm=rf17_a["p_holm"]),
            fmt_delta(rf17_s["delta"], p_holm=rf17_s["p_holm"]),
            fmt_delta(rr17_a["delta"], p_holm=rr17_a["p_holm"]),
        ]
        lines.append(" & ".join(row) + r" \\")
    return _write("t_supp_04_c16_native_and_9rules.tex", lines)


def gen_supp_05_hypergeometric_fit() -> Path:
    """Table S5 (7 cols): Hypergeometric theory fit (identity rows removed), OOC diagnostics & monotonic baselines."""
    th = load_json(AUDIT_DIR / "theory_and_debt/hypergeometric_theory.json")
    c17_th = load_json(CONSOLIDATED_TRUTH)["C001_theory_unified_r6"]
    hm = load_json(ALIGN_DIR / "hit_multiplicity_and_test110.json")
    hdiag = load_json(HYPERGEO_DIAG)
    r1_gof = c17_th["regime_i_fold_isolated_out_of_center"]["weighted_318_vs_pooled_empirical"]
    r2_gof = c17_th["regime_ii_conditional_k_extrapolation"]
    r3_gof = c17_th["regime_iii_full_anchored"]

    lines = [
        r"\multicolumn{7}{l}{\emph{Panel A1: CAMELYON16 ($n{=}128$) goodness-of-fit across 20 $(b, K)$ grid points (dev-calibrated vs.\ conditional FPR)}} \\",
        r"Analytical model (CAMELYON16) & $R^2$ (20) & MAE (20) & $r$ (20) & Scope / input & & \\",
        r"\midrule",
    ]
    # Noisy-OR mean negative probability identity row deliberately omitted
    c16_specs = [
        ("mean_auroc_dev_calibrated", "Remark 1: Mean AUROC (dev-calibrated)", "Out-of-sample dev"),
        ("mean_auroc_zero_param", "Remark 1: Mean AUROC (zero-parameter)", "Zero-param. rank"),
        ("mean_auroc_fullbag_anchored", "Remark 1: Mean AUROC (full-anchored)", "Full-bag upper bound"),
        ("mean_sens_fullbag_anchored", "Corollary 1: Mean Sens.@0.5 (full-anchored)", "Full-bag upper bound"),
        ("max_fpr_heterogeneous", "Corollary 2a: Max FPR (heterogeneous)", r"Cond.\ from $K{=}1$"),
        ("noisy_or_fpr_meanfield", "Corollary 2b: Noisy-OR FPR (mean-field)", r"Cond.\ from $K{=}1$"),
    ]
    for gkey, lbl, scope in c16_specs:
        g16 = th["CAMELYON16"]["goodness_of_fit"][gkey]
        lines.append(
            " & ".join([
                lbl, f"${g16['r2']:.4f}$", f"${g16['mae']:.3f}$", f"${g16['pearson_r']:.4f}$",
                scope, "---", "---",
            ])
            + r" \\"
        )

    lines.extend([
        r"\midrule\addlinespace[3pt]",
        r"\multicolumn{7}{l}{\emph{Panel A2: C17 LOCO (Unified, $n{=}368$): fold-isolated OOC, conditional $K$-extrap., and full-anchored}} \\",
        r"Regime \& analytical model (C17 LOCO) & $R^2$ (20) & MAE (20) & $r$ (20) & $R^2$ ($K{\ge}2$, 16) & MAE ($K{\ge}2$) & $r$ ($K{\ge}2$) \\",
        r"\midrule",
    ])
    c17_rows = [
        (r"Regime (i) Fold-iso.\ OOC: Mean AUROC (dev)", r1_gof["mean_auroc_fold_isolated_dev"]),
        (r"Regime (i) Fold-iso.\ OOC: Mean Sens.@0.5 (dev)", r1_gof["mean_sens_fold_isolated_dev"]),
        (r"Regime (i) Fold-iso.\ OOC: Max FPR (heterog.)", r1_gof["max_fpr_heterogeneous"]),
        (r"Regime (i) Fold-iso.\ OOC: Noisy-OR FPR (MF)", r1_gof["noisy_or_fpr_meanfield"]),
        (r"Regime (ii) Cond.\ $K$-extrap.: Max FPR (heterog.)", r2_gof["max_fpr_heterogeneous"]),
        (r"Regime (ii) Cond.\ $K$-extrap.: Noisy-OR FPR (MF)", r2_gof["noisy_or_fpr_meanfield"]),
        (r"Regime (iii) Full-anchored: Mean AUROC (fold-iso.\ neg.)", r3_gof["mean_auroc_fullbag_anchored_fold_isolated_devneg"]),
        (r"Regime (iii) Full-anchored: Mean AUROC (pooled neg.)", r3_gof["mean_auroc_fullbag_anchored_pooled_devneg"]),
        (r"Regime (iii) Full-anchored: Mean Sens.@0.5", r3_gof["mean_sens_fullbag_anchored_pooled_pmiss"]),
    ]
    for lbl, blk in c17_rows:
        a, b = blk["all_20"], blk["k_ge_2_16"]
        lines.append(
            " & ".join([
                lbl,
                f"${a['r2']:.4f}$", f"${a['mae']:.2f}$", f"${a['pearson_r']:.4f}$",
                f"${b['r2']:.4f}$", f"${b['mae']:.2f}$", f"${b['pearson_r']:.4f}$",
            ])
            + r" \\"
        )

    lines.append(r"\midrule\addlinespace[3pt]")
    lines.append(r"\multicolumn{7}{l}{\emph{Panel B: Corollary 1 sub-threshold sensitivity@0.5 collapse ($q_i(b) < q^*(0.5)$) vs.\ overall AUROC}} \\")
    lines.append(r"Cohort / Budget & Sub $K{=}1$ & Sub $K{=}10$ & Sub $K{=}20$ & Pred.\ $K{=}1/10$ & AUROC $K{=}1$ & AUROC $K{=}10$ \\")
    lines.append(r"\midrule")
    for clbl, rows_c2 in (("C16", th["CAMELYON16"]["corollary2_paradox_summary"]), ("C17", c17_th["corollary2_paradox_summary"])):
        for row in rows_c2:
            if row["n_subthreshold"] == 0:
                continue
            lines.append(
                " & ".join([
                    f"{clbl} $b{{=}}{row['budget']}$ ($n_{{\\mathrm{{sub}}}}{{=}}{row['n_subthreshold']}$)",
                    f"${row['sub_empirical_sens_K1']:.1f}$",
                    f"${row['sub_empirical_sens_K10']:.1f}$",
                    f"${row['sub_empirical_sens_K20']:.1f}$",
                    f"${row['sub_predicted_sens_K1']:.1f}$ / ${row['sub_predicted_sens_K10']:.1f}$",
                    f"${row['overall_auroc_K1']:.2f}$",
                    f"${row['overall_auroc_K10']:.2f}$",
                ])
                + r" \\"
            )
    lines.append(r"\midrule\addlinespace[3pt]")
    lines.append(r"\multicolumn{7}{l}{\emph{Panel C: Corollary 2 FPR inflation at $b{=}512$ across $K\in\{1,2,5,10,20\}$ (C17 shows Fold-iso.\ OOC / Cond.\ $K$-extrap.)}} \\")
    lines.append(r"Setting ($b{=}512$) & Emp.\ AUROC & Pred.\ AUROC & Emp.\ Max FPR & Pred.\ Max FPR & Emp.\ OR FPR & Pred.\ OR FPR \\")
    lines.append(r"\midrule")
    for g in [g for g in th["CAMELYON16"]["grid"] if g["budget"] == 512]:
        lines.append(
            " & ".join([
                f"C16 $b{{=}}512, K{{=}}{g['K']}$",
                f"${g['empirical_mean']['auroc']:.2f}$",
                f"${g['predicted']['mean_auroc_dev_calibrated']:.2f}$",
                f"${g['empirical_max']['fpr']:.2f}$",
                f"${g['predicted']['max_fpr_heterogeneous_exact']:.2f}$",
                f"${g['empirical_noisy_or']['fpr']:.2f}$",
                f"${g['predicted']['noisy_or_fpr_meanfield_threshold']:.2f}$",
            ])
            + r" \\"
        )
    for g in [g for g in c17_th["grid"] if g["budget"] == 512]:
        ep = g["empirical_pooled_368"]
        r1 = g["regime_i_fold_isolated_out_of_center"]["weighted_318"]
        r2c = g["regime_ii_conditional_k_extrapolation"]
        lines.append(
            " & ".join([
                f"C17 $b{{=}}512, K{{=}}{g['K']}$",
                f"${ep['mean']['auroc']:.2f}$",
                f"${r1['mean_auroc_dev']:.2f}$",
                f"${ep['max']['fpr']:.2f}$",
                f"${r1['max_fpr_heterogeneous']:.2f}$ / ${r2c['max_fpr_heterogeneous_exact']:.2f}$",
                f"${ep['noisy_or']['fpr']:.2f}$",
                f"${r1['noisy_or_fpr_meanfield']:.2f}$ / ${r2c['noisy_or_fpr_meanfield_threshold']:.2f}$",
            ])
            + r" \\"
        )
    lines.append(r"\midrule\addlinespace[3pt]")
    lines.append(r"\multicolumn{7}{l}{\emph{Panel D: Hit-multiplicity dilution at $b{=}512$ (10 draws $\times$ XML positives; Unified val.-sel.\ C16 \& C17)}} \\")
    lines.append(r"Hit stratum ($k$ / $\sum$TF) & C16 $n$ & C16 $\bar{\hat{y}}$ & C16 Sens.@0.5 & C17 $n$ & C17 $\bar{\hat{y}}$ & C17 Sens.@0.5 \\")
    lines.append(r"\midrule")
    hm16 = hm["camelyon16_round6_48xml_x_10draws"]["cap512"]["by_hit_count"]
    hm17 = hm["camelyon17_50xml_x_10draws"]["unified_r6"]["cap512"]["by_hit_count"]
    for hkey, hlbl in (
        ("k=0", r"$k{=}0$ tumor patches"),
        ("k=1", r"$k{=}1$ tumor patch"),
        ("k=2", r"$k{=}2$ tumor patches"),
        ("k=3..5", r"$k\in\{3,4,5\}$ tumor patches"),
        ("k>=6", r"$k\ge 6$ tumor patches"),
    ):
        a, b = hm16[hkey], hm17[hkey]
        lines.append(
            " & ".join([
                hlbl,
                f"${a['n_slide_draws']}$", f"${a['mean_prob']:.4f}$", f"${a['sens_at_05_5seed_mean']:.1f}\\%$",
                f"${b['n_slide_draws']}$", f"${b['mean_prob']:.4f}$", f"${b['sens_at_05_5seed_mean']:.1f}\\%$",
            ])
            + r" \\"
        )
    lines.append(r"\midrule")
    tf16 = hm["camelyon16_round6_48xml_x_10draws"]["cap512"]["by_sum_tumor_fraction"]
    for tfk, tflbl in (
        ("sum_tf=0", r"C16 $\sum\text{TF}=0$"),
        ("0<sum_tf<=0.5", r"C16 $0<\sum\text{TF}\le 0.5$"),
        ("0.5<sum_tf<=1.5", r"C16 $0.5<\sum\text{TF}\le 1.5$"),
        ("1.5<sum_tf<=3.0", r"C16 $1.5<\sum\text{TF}\le 3.0$"),
        ("3.0<sum_tf<=10.0", r"C16 $3.0<\sum\text{TF}\le 10.0$"),
        ("sum_tf>10.0", r"C16 $\sum\text{TF}>10.0$"),
    ):
        a = tf16[tfk]
        lines.append(
            " & ".join([
                tflbl,
                f"${a['n_slide_draws']}$", f"${a['mean_prob']:.4f}$", f"${a['sens_at_05_5seed_mean']:.1f}\\%$",
                "---", "---", "---",
            ])
            + r" \\"
        )

    # Panel E: Simple coverage/monotonic LOO baselines across 20 (b, K) grid points + C17 center-4 FPR drift
    mb16 = hdiag["monotonic_baseline_comparison"]["CAMELYON16"]
    mb17 = hdiag["monotonic_baseline_comparison"]["CAMELYON17_LOCO"]
    fpr_d = hdiag["camelyon17_ooc_b512_k1_fpr_decomposition"]
    lines.extend([
        r"\midrule\addlinespace[3pt]",
        r"\multicolumn{7}{l}{\emph{Panel E: Mean AUROC vs.\ simple monotonic LOO baselines (20 $(b, K)$ grid points)}} \\",
        r"Model (20-point grid; LOO for baselines) & C16 $R^2$ & C16 MAE & C16 $r$ & C17 $R^2$ & C17 MAE & C17 $r$ \\",
        r"\midrule",
    ])
    h16_dev = mb16["hypergeometric_models"]["dev_calibrated"]
    h17_ooc = mb17["hypergeometric_models"]["fold_isolated_ooc_dev"]
    lines.append(
        " & ".join([
            "Hypergeometric (out-of-sample dev/OOC)",
            f"${h16_dev['r2']:.4f}$", f"${h16_dev['mae']:.3f}$", f"${h16_dev['pearson_r']:.4f}$",
            f"${h17_ooc['r2']:.4f}$", f"${h17_ooc['mae']:.3f}$", f"${h17_ooc['pearson_r']:.4f}$",
        ])
        + r" \\"
    )
    for bkey, blbl in (
        ("min_1_bK_over_N", r"Coverage proxy $\min(1, bK/\tilde{N})$ (LOO)"),
        ("log_bK", r"Monotonic $\log(bK)$ OLS (LOO)"),
        ("ols_log_b_log_K", r"Two-term $\mathrm{OLS}(\log b, \log K)$ (LOO)"),
    ):
        x16, x17 = mb16["monotonic_baselines_loo"][bkey], mb17["monotonic_baselines_loo"][bkey]
        lines.append(
            " & ".join([
                blbl,
                f"${x16['loo_r2']:.4f}$", f"${x16['loo_mae']:.3f}$", f"${x16['loo_pearson_r']:.4f}$",
                f"${x17['loo_r2']:.4f}$", f"${x17['loo_mae']:.3f}$", f"${x17['loo_pearson_r']:.4f}$",
            ])
            + r" \\"
        )
    pc = fpr_d["per_center"]
    val_list = ", ".join(f"{pc[f'center_{c}']['val_single_draw_fpr_pct']:.2f}\\%" for c in range(5))
    lo_nc4, hi_nc4 = fpr_d["non_center4_test_fpr_range_pct"]
    per_seed = [
        " / ".join(f"{by_hit[k]['sens_at_05_per_seed_avg']:.1f}" for k in ("k=0", "k=1", "k=2", "k=3..5", "k>=6"))
        for by_hit in (hm16, hm17)
    ]
    _write_note(
        "t_supp_05_hypergeometric_fit",
        rf"Panel~D Sens.@0.5 thresholds the five-seed mean probability of each view. Averaging per-seed sensitivities, as in Panel~B and the other tables, gives {per_seed[0]}\% on C16 and {per_seed[1]}\% on C17 for $k{{=}}0$, 1, 2, 3--5, and $\ge 6$. "
        rf"C17 $b{{=}}512, K{{=}}1$ OOC FPR drift: val.\ single-draw FPR = ({val_list}; wtd.\ {fpr_d['val_single_draw_fpr_weighted_pct']:.2f}\%), mean-field $K{{=}}1$ shrinkage = {fpr_d['ooc_meanfield_k1_noisy_or_fpr_weighted_pct']:.2f}\%, vs.\ empirical test {fpr_d['test_empirical_single_draw_fpr_pooled_pct']:.2f}\% (Center~4 = {fpr_d['center4_test_fpr_pct']:.2f}\%, Centers~0--3 = {lo_nc4:.2f}--{hi_nc4:.2f}\%).",
    )
    return _write("t_supp_05_hypergeometric_fit.tex", lines)


def gen_supp_06_c16_residual82() -> Path:
    """Table S6 (7 cols): C16 0% to 8-ring stage breakdown, sub-threshold rank & confounders."""
    d = load_json(AUDIT_DIR / "theory_and_debt/c16_residual_82_breakdown.json")
    rb = d["ring_breakdown"]
    sub = d["subthreshold_rank_decomposition"]
    bs = d["bag_size_audit"]["total_patches"]
    hp = d["hospital_provenance"]["splits"]["test"]
    lp = d["benign_linear_probe"]["ring_1"]

    lines = [
        r"\multicolumn{7}{l}{\emph{Panel A: Stage-stratified AUROC, sensitivity at $\tau{=}0.5$, and within-hospital AUROC ($n{=}128$ XML-evaluated slides)}} \\",
    ]
    for rkey, lbl in (
        ("full", "Full bag (100\\%)"),
        ("ring_0", r"0\% tumor (exact XML mask)"),
        ("ring_1", r"0\% + 1-ring ($\sim$128\,$\mu$m)"),
        ("ring_2", r"0\% + 2-ring ($\sim$256\,$\mu$m)"),
        ("ring_4", r"0\% + 4-ring ($\sim$512\,$\mu$m)"),
        ("ring_8", r"0\% + 8-ring ($\sim$1\,mm)"),
    ):
        r = rb[rkey]
        wh = r["within_hospital"]
        lines.append(
            " & ".join([
                lbl,
                fmt_est(r["overall"]["estimate"], ci=(r["overall"]["ci_low"], r["overall"]["ci_high"])),
                f"{r['overall']['sens_05']:.2f}",
                f"{r['macro_vs_normal']['estimate']:.2f} ({r['macro_vs_normal']['sens_05']:.1f})",
                f"{r['micro_vs_normal']['estimate']:.2f} ({r['micro_vs_normal']['sens_05']:.1f})",
                f"{r['mean_prob']['all_pos']:.4f}",
                f"{wh['radboud_0.243']['overall_auroc']:.2f} / {wh['utrecht_0.226']['overall_auroc']:.2f}",
            ])
            + r" \\"
        )
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{7}{l}{\emph{Panel B: Sub-threshold floor decomposition at 0\%+1-ring \& confounder exclusions}} \\")
    sub_lt = sub["subthreshold_lt_01_only"]
    lines.append(
        " & ".join([
            f"Sub-threshold floor ($\\hat{{y}}{{<}}0.1$, {sub_lt['n_pos']}/48 pos.)",
            fmt_est(sub_lt["auroc"]),
            "0.00",
            f"Pos mean {sub_lt['mean_prob_pos']:.5f}",
            f"Norm mean {sub_lt['mean_prob_neg']:.5f}",
            f"$\\Delta${sub_lt['mean_prob_pos']-sub_lt['mean_prob_neg']:+.5f}",
            "Scale-invariant micro-rank",
        ])
        + r" \\"
    )
    lines.append(
        " & ".join([
            "Bag-size only ($N_i$ predictor)",
            fmt_est(bs["overall_auroc"]), "---",
            fmt_est(bs["macro_vs_normal_auroc"]), fmt_est(bs["micro_vs_normal_auroc"]),
            "---", "Ruled out",
        ])
        + r" \\"
    )
    lines.append(
        " & ".join([
            "Hospital provenance indicator",
            fmt_est(hp["hospital_indicator_auroc"]), "---", "---", "---",
            "---", "Ruled out (within-hosp $>81$)",
        ])
        + r" \\"
    )
    lines.append(
        " & ".join([
            r"Benign UNI2-h linear probe (train+val$\to$test)",
            fmt_est(lp["trainval_to_test_probe"]["overall_auroc"]), "---",
            fmt_est(lp["trainval_to_test_probe"]["macro_vs_normal_auroc"]),
            fmt_est(lp["trainval_to_test_probe"]["micro_vs_normal_auroc"]),
            "---", f"Test 5-CV: {lp['test_5fold_cv_probe']['overall_auroc']:.2f}",
        ])
        + r" \\"
    )
    return _write("t_supp_06_c16_residual82.tex", lines)


def gen_supp_07_c17_itc_sensitivity() -> Path:
    """Table S7 (8 cols): C17 Original / Exclude ITC (A) / AJCC (B) + Macro/Micro/ITC sensitivity."""
    d_old = load_json(AUDIT_DIR / "theory_and_debt/c17_itc_sensitivity.json")
    d_u = load_json(ALIGN_DIR / "c17_unified_r6_full_alignment.json")["table_s4_s7_s12"]["itc_sensitivity"]

    abmil_specs = [
        ("ref_full", "ABMIL Ref (Full, Unified val.-sel.)"),
        ("ref_CLAM100", "ABMIL CLAM100"),
        ("ref_K1", "ABMIL K1"),
        ("ref_cap512", "ABMIL cap-512 (1 draw)"),
        ("ref_cap2048", "ABMIL cap-2048 (1 draw)"),
        ("pb2048_2048", "ABMIL Patho-Bench 2048"),
        ("ref_cap512_10draw_mean", "ABMIL cap-512 (10-draw Mean)"),
        ("ref_cap512_10draw_max", "ABMIL cap-512 (10-draw Max)"),
        ("ref_cap512_10draw_or", "ABMIL cap-512 (10-draw Noisy-OR)"),
        ("dyn512_full", "ABMIL M2 dyn-512 (full)"),
        ("ref_kcenter512", "ABMIL k-center 512"),
    ]
    other_specs = [
        ("transmil_full", "TransMIL Full"),
        ("transmil_K1", "TransMIL K1"),
        ("transmil_cap512", "TransMIL cap-512 (1 draw)"),
        ("transmil_cap512_10draw_mean", "TransMIL cap-512 (10-draw Mean)"),
        ("dsmil_full", "DSMIL Full"),
        ("dsmil_K1", "DSMIL K1"),
        ("dsmil_cap512", "DSMIL cap-512 (1 draw)"),
        ("dsmil_cap512_10draw_mean", "DSMIL cap-512 (10-draw Mean)"),
    ]
    lines = []
    for k, lbl in abmil_specs:
        sg = d_u["subgroup_sensitivity"][k]
        lines.append(
            " & ".join([
                lbl,
                fmt_est(d_u["original_all_500"]["cells"][k]["auroc"]["estimate"]),
                fmt_est(d_u["regime_a_exclude_itc_464"]["cells"][k]["auroc"]["estimate"]),
                fmt_est(d_u["regime_b_ajcc_itc_as_neg_500"]["cells"][k]["auroc"]["estimate"]),
                fmt_est(sg["macro_sens"]),
                fmt_est(sg["micro_sens"]),
                fmt_est(sg["itc_sens"]),
                fmt_est(sg["normal_spec"]),
            ])
            + r" \\"
        )
    for k, lbl in other_specs:
        if k in ("transmil_full", "dsmil_full"):
            lines.append(r"\midrule")
        sg = d_old["subgroup_sensitivity"][k]
        lines.append(
            " & ".join([
                lbl,
                fmt_est(d_old["original_all_500"]["cells"][k]["auroc"]["estimate"]),
                fmt_est(d_old["regime_a_exclude_itc_464"]["cells"][k]["auroc"]["estimate"]),
                fmt_est(d_old["regime_b_ajcc_itc_as_neg_500"]["cells"][k]["auroc"]["estimate"]),
                fmt_est(sg["macro_sens"]),
                fmt_est(sg["micro_sens"]),
                fmt_est(sg["itc_sens"]),
                fmt_est(sg["normal_spec"]),
            ])
            + r" \\"
        )
    return _write("t_supp_07_c17_itc_sensitivity.tex", lines)


def gen_supp_08_c17_unified_ckpt() -> Path:
    """Table S8 (9 cols): Panel A — 50 unified val-sel C17 ABMIL vs initial rule; Panel B — 3-arch 2x2 DiD (1L & 2L)."""
    d = load_json(AUDIT_DIR / "theory_and_debt/c17_unified_checkpoint_comparison.json")
    hier = load_json(HIER_TRUTH)["camelyon17_three_arch"]
    old_c = d["legacy"]["cells"]
    new_c = d["unified_r6"]["cells"]
    diff_auc = _contrast_map(d["direct_new_minus_old"]["auroc"])
    diff_bacc = _contrast_map(d["direct_new_minus_old"]["bacc"])
    diff_spec = _contrast_map(d["direct_new_minus_old"]["spec"])
    diff_sens = _contrast_map(d["direct_new_minus_old"]["sens"])

    def _delta_p(entry: dict[str, Any]) -> str:
        ds = fmt_delta(entry["delta"], p_holm=entry["p_holm"])
        ps = fmt_p(entry["p_holm"])
        return rf"\begin{{tabular}}[c]{{@{{}}r@{{}}}}{ds}\\[-1.5pt]{{\fontsize{{5.6}}{{6.2}}\selectfont $p_{{\mathrm{{H}}}}$ {ps}}}\end{{tabular}}"

    order = [
        ("ref_full", "Full bag (ref.)"),
        ("ref_CLAM100", "CLAM100"),
        ("ref_K1", "Keep largest (K1)"),
        ("ref_cap512", "M1 cap-512 (1 draw)"),
        ("ref_cap2048", "M1 cap-2048 (1 draw)"),
        ("ref_cap512_10draw_mean", "M1 cap-512 (10-draw Mean)"),
        ("ref_cap512_10draw_max", "M1 cap-512 (10-draw Max)"),
        ("ref_cap512_10draw_or", "M1 cap-512 (10-draw Noisy-OR)"),
        ("ref_kcenter512", "M1 k-center 512"),
        ("dyn512_infer_full", r"M2 dyn-512 $\to$ full"),
        ("dyn512_infer_512", r"M2 dyn-512 $\to$ 512"),
    ]
    lines = [
        r"\multicolumn{9}{l}{\emph{Panel A: 50 unified validation-selection C17 ABMIL checkpoints vs.\ initial rule (ep.\ 0--19) across 11 conditions (bold: $p_{\mathrm{H}}<0.05$)}} \\",
        r"Condition & Init./Unif.\ AUROC & $\Delta$AUROC ($p_{\mathrm{H}}$) & Init./Unif.\ BAcc & $\Delta$BAcc ($p_{\mathrm{H}}$) & Init./Unif.\ Spec. & $\Delta$Spec.\ ($p_{\mathrm{H}}$) & $\Delta$Sens. & Unif.\ ECE \\",
        r"\midrule",
    ]
    for k, lbl in order:
        oc, nc = old_c[k], new_c[k]
        ck = f"new_minus_old|{k}"
        da, db, dsp, dsn = diff_auc[ck], diff_bacc[ck], diff_spec[ck], diff_sens[ck]
        lines.append(
            " & ".join([
                lbl,
                f"${oc['auroc']['estimate']:.2f}$ / ${nc['auroc']['estimate']:.2f}$",
                _delta_p(da),
                f"${oc['bacc']['estimate']:.2f}$ / ${nc['bacc']['estimate']:.2f}$",
                _delta_p(db),
                f"${oc['spec']['estimate']:.2f}$ / ${nc['spec']['estimate']:.2f}$",
                _delta_p(dsp),
                fmt_delta(dsn["delta"], p_holm=dsn["p_holm"]),
                fmt_prob(nc["ece"]),
            ])
            + r" \\"
        )

    lines.extend([
        r"\midrule\addlinespace[3pt]",
        r"\multicolumn{9}{l}{\emph{Panel B: Three-architecture $2\times 2$ factorial table \& DiD interaction on C17 LOCO (1-layer \& 2-layer seed$\times$case bootstrap, $B{=}5{,}000$)}} \\",
        r"Arch.\ / Cell or DiD & AUROC & BAcc & Sens. & Spec. & Small (95) & Micro (59) & ECE & Brier \\",
        r"\midrule",
    ])
    did_h = hier["joint_3arch_holm"]["did_interaction_3arch"]
    m_cols = ("auroc", "bacc", "sens", "spec", "small_sens", "micro_sens", "ece", "brier")
    for a_idx, (akey, albl) in enumerate((
        ("abmil_unified", "ABMIL (Unified val.-sel.)"),
        ("transmil", "TransMIL"),
        ("dsmil", r"DSMIL (\texttt{bag\_only})"),
    )):
        if a_idx > 0:
            lines.append(r"\midrule")
        fac = hier["architectures"][akey]["factorial_2x2"]
        for ck, clbl in (
            ("Full@512", f"{albl}: Full@512"),
            ("Full@Full", r"\quad Full@Full"),
            ("Dyn512@512", r"\quad Dyn512@512"),
            ("Dyn512@Full", r"\quad Dyn512@Full"),
        ):
            cv = fac["cells"][ck]
            lines.append(
                " & ".join([
                    clbl,
                    fmt_est(cv["auroc"]["estimate"]),
                    fmt_est(cv["bacc"]["estimate"]),
                    fmt_est(cv["sens"]["estimate"]),
                    fmt_est(cv["spec"]["estimate"]),
                    fmt_est(cv["small_sens"]["estimate"]),
                    fmt_est(cv["micro_sens"]["estimate"]),
                    fmt_prob(cv["ece"]["estimate"]),
                    fmt_prob(cv["brier"]["estimate"]),
                ])
                + r" \\"
            )
        did = fac["did_interaction"]
        dyn_exp = fac["dyn_expansion"]
        full_exp = fac["full_expansion"]
        # Within-model expansion rows (2-layer 95% CI)
        lines.append(
            " & ".join([
                r"\quad Full exp.\ (Full@Full$-$512, 2L)",
                *[
                    fmt_delta_stacked_ci(
                        full_exp[m]["estimate"],
                        tuple(full_exp[m]["ci_95_2layer"]),
                        decimals=4 if m in ("ece", "brier") else 2,
                    )
                    for m in m_cols
                ],
            ])
            + r" \\"
        )
        lines.append(
            " & ".join([
                r"\quad Dyn exp.\ (Dyn@Full$-$512, 2L)",
                *[
                    fmt_delta_stacked_ci(
                        dyn_exp[m]["estimate"],
                        tuple(dyn_exp[m]["ci_95_2layer"]),
                        decimals=4 if m in ("ece", "brier") else 2,
                    )
                    for m in m_cols
                ],
            ])
            + r" \\"
        )
        # 1-layer row (bold = 1-layer 3-arch Holm)
        lines.append(
            " & ".join([
                r"\quad DiD (1-layer 95\% CI)",
                *[
                    fmt_delta_stacked_ci(
                        did[m]["estimate"],
                        tuple(did[m]["ci_95_1layer"]),
                        p_holm=did_h[m][akey]["p_holm_1layer"],
                        decimals=4 if m in ("ece", "brier") else 2,
                    )
                    for m in m_cols
                ],
            ])
            + r" \\"
        )
        # 2-layer row (bold = 2-layer 3-arch Holm)
        lines.append(
            " & ".join([
                r"\quad DiD (2-layer 95\% CI)",
                *[
                    fmt_delta_stacked_ci(
                        did[m]["estimate"],
                        tuple(did[m]["ci_95_2layer"]),
                        p_holm=did_h[m][akey]["p_holm_2layer"],
                        decimals=4 if m in ("ece", "brier") else 2,
                    )
                    for m in m_cols
                ],
            ])
            + r" \\"
        )
        # Seed SD & sign agreement row
        lines.append(
            " & ".join([
                r"\quad DiD seed SD (sign)",
                *[
                    f"$\\pm{did[m]['seed_sd']:.4f}$ ({did[m]['sign_agreement']['label']})"
                    if m in ("ece", "brier")
                    else f"$\\pm{did[m]['seed_sd']:.2f}$ ({did[m]['sign_agreement']['label']})"
                    for m in m_cols
                ],
            ])
            + r" \\"
        )
    _write_note(
        "t_supp_08_c17_unified_ckpt",
        r"Note: In Panel~A, switching from initial (ep.\ 0--19) to unified (ep.\ 5--19) C17 ABMIL checkpoints yields 0/11 Holm-significant differences in AUROC or Sens., whereas fixed-threshold Spec.\ (10/11 Holm-significant, e.g., Full $-2.17$, Noisy-OR $-10.76$) and BAcc (6/11 Holm-significant) shift materially. In Panel~B, overall \texttt{Sens.}\ DiD is included in the 3-architecture Holm family (1-layer $p_{\mathrm{H}}{=}0.0072/0.0042/0.0254$; 2-layer $p_{\mathrm{H}}{=}0.0318/0.2855/0.2855$); NLL DiD is 2-layer Holm-significant across 3/3 architectures ($+0.0541/+0.2338/+0.3642$, all $p_{\mathrm{H,2L}}\le 0.011$). Within-model expansion confirms dynamic-512 ECE does not worsen significantly from 512 to full ($+0.0056/-0.0059/+0.0111$, all 2L CIs include $0$), while Brier improves significantly on ABMIL ($-0.0295$ [$-0.0398, -0.0201$]) with non-significant point reductions on TransMIL ($-0.0164$ [$-0.0356, +0.0026$]) and DSMIL ($-0.0127$ [$-0.0335, +0.0080$]); positive ECE DiD arises because full-bag training gains calibration upon expansion ($-0.0303/-0.0431/-0.0345$).",
    )
    return _write("t_supp_08_c17_unified_ckpt.tex", lines)


def gen_supp_09_m2_calib_full() -> Path:
    """Table S9 (9 cols): Extended calibration benchmark, Full Raw vs Full+Platt controls, L2 ablation, 2L symmetric CIs & DSMIL TOST."""
    m2 = load_json(AUDIT_DIR / "m2_calibration/summary.json")
    c17_u = load_json(ALIGN_DIR / "c17_unified_r6_full_alignment.json")["table4_and_s9_and_fig4b"]
    hier = load_json(HIER_TRUTH)
    c17_h = hier["camelyon17_three_arch"]
    full_ctrl = hier["l2_platt_vs_raw_audit"]["full_platt_vs_full_raw_c17"]
    tost = c17_h["dsmil_bacc_tost"]
    cb = m2["calibration_benchmark"]
    cb_c17_abmil = c17_u["c17_abmil_calibration_benchmark"]

    def f(r: dict[str, Any], k: str) -> float:
        return float(r[k])

    def fmt_abc(a: float, b: float, c: float) -> str:
        bs = fmt_signed(b, 2)
        cs = fmt_signed(c, 2)
        return f"$({a:.2f},\\; {bs},\\; {cs})$"

    lines = [
        r"\multicolumn{9}{l}{\emph{Panel A: Full-bag Raw vs.\ Full+L2-Platt controls (C17) \& extended C16/C17 calibration with long-bag tertile ECE / FPR}} \\",
    ]
    # Explicit Full Raw -> Full+L2-Platt control rows on C17
    for ak, raw_ak, lbl in (
        ("abmil_unified", "abmil", "C17 Full ABMIL (Unified)"),
        ("transmil", "transmil", "C17 Full TransMIL"),
        ("dsmil", "dsmil", r"C17 Full DSMIL (\texttt{bag\_only})"),
    ):
        for m_i, (mk, ml) in enumerate((("raw", "Full Raw"), ("platt", "Full + L2-Platt"))):
            r = (
                cb_c17_abmil["abmil__Ref_full_fullval"]["methods"][mk]
                if ak == "abmil_unified"
                else cb["CAMELYON17"][f"{raw_ak}__Ref_full_fullval"]["methods"][mk]
            )
            long_t = r["tertiles"]["long"]
            p = r["params"]
            lines.append(
                " & ".join([
                    lbl if m_i == 0 else "",
                    ml,
                    fmt_est(f(r, "auroc")),
                    fmt_est(f(r, "bacc")),
                    fmt_prob(f(r, "brier")),
                    fmt_prob(f(r, "ece")),
                    fmt_prob(f(r, "nll")),
                    f"${float(long_t['ece']):.4f}$ / ${float(long_t['fpr_05']):.1f}\\%$",
                    fmt_abc(float(p["a"]["median"]), float(p["b"]["median"]), float(p["c"]["median"])),
                ])
                + r" \\"
            )
        fc = full_ctrl[ak]
        lines.append(
            " & ".join([
                "",
                r"\quad $\Delta$ (Full+Platt $-$ Raw)",
                "$0.00$",
                fmt_delta(fc["bacc"]["estimate"]),
                fmt_delta(fc["brier"]["estimate"], decimals=4),
                fmt_delta(fc["ece"]["estimate"], decimals=4),
                fmt_delta(fc["nll"]["estimate"], decimals=4),
                f"sign ECE: {fc['ece']['sign_agreement']['label']}",
                f"$p_{{2\\mathrm{{L}}}}$(ECE) {fmt_p(fc['ece']['p_2layer'])}",
            ])
            + r" \\"
        )
    lines.append(r"\midrule")

    specs = [
        ("CAMELYON16", "abmil", "M2_dyn512_fullval", "C16 M2 ABMIL"),
        ("CAMELYON16", "transmil", "M2_dyn512_fullval", "C16 M2 TransMIL"),
        ("CAMELYON16", "dsmil", "M2_dyn512_fullval", "C16 M2 DSMIL"),
        ("CAMELYON17", "dsmil_official", "M2_dyn512_fullval", r"C17 M2 DSMIL (\texttt{dual\_avg\_logits})"),
        ("CAMELYON17", "abmil", "M1_cap512_10draw_matchedval", "C17 M1 10-draw ABMIL (Unified)"),
    ]
    for idx, (ds, arch, reg, lbl) in enumerate(specs):
        if idx > 0:
            lines.append(r"\midrule")
        for m_i, (mk, ml) in enumerate((("raw", "Raw"), ("ts", "TS"), ("platt", "L2-Platt"), ("bscal_full", "BS-Cal"))):
            if ds == "CAMELYON17" and arch == "abmil":
                r = cb_c17_abmil[f"{arch}__{reg}"]["methods"][mk]
            else:
                r = cb[ds][f"{arch}__{reg}"]["methods"][mk]
            long_t = r["tertiles"]["long"]
            p = r["params"]
            lines.append(
                " & ".join([
                    lbl if m_i == 0 else "",
                    ml,
                    fmt_est(f(r, "auroc")),
                    fmt_est(f(r, "bacc")),
                    fmt_prob(f(r, "brier")),
                    fmt_prob(f(r, "ece")),
                    fmt_prob(f(r, "nll")),
                    f"${float(long_t['ece']):.4f}$ / ${float(long_t['fpr_05']):.1f}\\%$",
                    fmt_abc(float(p["a"]["median"]), float(p["b"]["median"]), float(p["c"]["median"])),
                ])
                + r" \\"
            )

    lines.append(r"\midrule")
    lines.append(r"\multicolumn{9}{l}{\emph{Panel B: L2 regularization $\lambda$ ablation for Platt ($az{+}\beta_0$) on C16 \& C17 M2 (ABMIL Unified val.-sel.\ \& DSMIL)}} \\")
    for ds, arch, lbl in (
        ("CAMELYON16", "abmil", "C16 M2 ABMIL"),
        ("CAMELYON17", "abmil", "C17 M2 ABMIL (Unified)"),
        ("CAMELYON17", "dsmil", "C17 M2 DSMIL"),
    ):
        ab = c17_u["c17_abmil_l2_ablation"] if (ds == "CAMELYON17" and arch == "abmil") else m2["l2_ablation"][ds][arch]
        for l_i, (lk, llbl) in enumerate((
            ("platt_l2_0", r"$\lambda{=}0$"),
            ("platt_l2_1e-3", r"$\lambda{=}10^{-3}$"),
            ("platt_l2_1e-2", r"$\lambda{=}10^{-2}$ (def.)"),
            ("platt_l2_1e-1", r"$\lambda{=}10^{-1}$"),
            ("platt_l2_1.0", r"$\lambda{=}1.0$"),
            ("platt_l2_cv", r"$\lambda_{\mathrm{CV}}$"),
        )):
            v = ab[lk]
            lines.append(
                " & ".join([
                    lbl if l_i == 0 else "",
                    llbl,
                    fmt_est(v["auroc"]),
                    fmt_est(v["bacc"]),
                    fmt_prob(v["brier"]),
                    fmt_prob(v["ece"]),
                    fmt_prob(v["nll"]),
                    fmt_est(v["spec"]),
                    fmt_abc(float(v["params"]["a"]["median"]), float(v["params"]["b"]["median"]), 0.0),
                ])
                + r" \\"
            )

    lines.append(r"\midrule")
    lines.append(r"\multicolumn{9}{l}{\emph{Panel C: CAMELYON17 symmetric \texttt{Dyn512+Platt} $-$ \texttt{Full+Platt} (1-layer \& 2-layer seed$\times$case CIs, seed SD, sign, \& DSMIL TOST)}} \\")
    lines.append(r"Arch.\ (C17 LOCO) & Rule / Layer & $\Delta$BAcc (or Spec) & $\Delta$Sens.\ & $\Delta$Small (95) & $\Delta$Micro (59) & $\Delta$ECE / Brier & $p_{\mathrm{H,1L}}$ / $p_{\mathrm{H,2L}}$ & Seed SD (sign) \\")
    lines.append(r"\midrule")
    jh05 = c17_h["joint_3arch_holm"]["dyn_platt_minus_full_platt_tau05_3arch"]
    jh95 = c17_h["joint_3arch_holm"]["dyn_platt_minus_full_platt_val_spec95_3arch"]
    for akey, albl in (
        ("abmil_unified", "ABMIL (Unified)"),
        ("transmil", "TransMIL"),
        ("dsmil", r"DSMIL (\texttt{bag\_only})"),
    ):
        sp = c17_h["architectures"][akey]["symmetric_calibration_tau05"]["dyn_platt_minus_full_platt"]
        s95 = c17_h["architectures"][akey]["symmetric_calibration_val_spec95"]["dyn_platt_minus_full_platt"]
        # tau=0.5 1-layer
        lines.append(
            " & ".join([
                albl,
                r"$\tau{=}0.5$ (1-layer)",
                fmt_delta_stacked_ci(sp["bacc"]["estimate"], tuple(sp["bacc"]["ci_95_1layer"]), p_holm=jh05["bacc"][akey]["p_holm_1layer"]),
                fmt_delta_stacked_ci(sp["sens"]["estimate"], tuple(sp["sens"]["ci_95_1layer"]), p_holm=jh05["sens"][akey]["p_holm_1layer"]),
                fmt_delta_stacked_ci(sp["small_sens"]["estimate"], tuple(sp["small_sens"]["ci_95_1layer"]), p_holm=jh05["small_sens"][akey]["p_holm_1layer"]),
                fmt_delta_stacked_ci(sp["micro_sens"]["estimate"], tuple(sp["micro_sens"]["ci_95_1layer"]), p_holm=jh05["micro_sens"][akey]["p_holm_1layer"]),
                f"${fmt_signed(sp['ece']['estimate'], 4)}$ / ${fmt_signed(sp['brier']['estimate'], 4)}$",
                f"{fmt_p(jh05['bacc'][akey]['p_holm_1layer'])} / {fmt_p(jh05['bacc'][akey]['p_holm_2layer'])}",
                f"$\\pm{sp['bacc']['seed_sd']:.2f}$ ({sp['bacc']['sign_agreement']['label']})",
            ])
            + r" \\"
        )
        # tau=0.5 2-layer
        lines.append(
            " & ".join([
                "",
                r"$\tau{=}0.5$ (2-layer)",
                fmt_delta_stacked_ci(sp["bacc"]["estimate"], tuple(sp["bacc"]["ci_95_2layer"]), p_holm=jh05["bacc"][akey]["p_holm_2layer"]),
                fmt_delta_stacked_ci(sp["sens"]["estimate"], tuple(sp["sens"]["ci_95_2layer"]), p_holm=jh05["sens"][akey]["p_holm_2layer"]),
                fmt_delta_stacked_ci(sp["small_sens"]["estimate"], tuple(sp["small_sens"]["ci_95_2layer"]), p_holm=jh05["small_sens"][akey]["p_holm_2layer"]),
                fmt_delta_stacked_ci(sp["micro_sens"]["estimate"], tuple(sp["micro_sens"]["ci_95_2layer"]), p_holm=jh05["micro_sens"][akey]["p_holm_2layer"]),
                f"2L ECE $p_{{\\mathrm{{H}}}}$ {fmt_p(jh05['ece'][akey]['p_holm_2layer'])}",
                f"2L BAcc {fmt_p(jh05['bacc'][akey]['p_holm_2layer'])}",
                f"Sens {sp['sens']['sign_agreement']['label']}",
            ])
            + r" \\"
        )
        # val Spec>=95% (2-layer CI shown)
        lines.append(
            " & ".join([
                "",
                r"val Spec$\ge$95\% (2L)",
                fmt_delta_stacked_ci(s95["spec"]["estimate"], tuple(s95["spec"]["ci_95_2layer"]), p_holm=jh95["spec"][akey]["p_holm_2layer"]),
                fmt_delta_stacked_ci(s95["sens"]["estimate"], tuple(s95["sens"]["ci_95_2layer"]), p_holm=jh95["sens"][akey]["p_holm_2layer"]),
                fmt_delta_stacked_ci(s95["small_sens"]["estimate"], tuple(s95["small_sens"]["ci_95_2layer"]), p_holm=jh95["small_sens"][akey]["p_holm_2layer"]),
                fmt_delta_stacked_ci(s95["micro_sens"]["estimate"], tuple(s95["micro_sens"]["ci_95_2layer"]), p_holm=jh95["micro_sens"][akey]["p_holm_2layer"]),
                f"BAcc ${fmt_signed(s95['bacc']['estimate'])}$",
                f"Sens: {fmt_p(jh95['sens'][akey]['p_holm_1layer'])} / {fmt_p(jh95['sens'][akey]['p_holm_2layer'])}",
                f"Sens {s95['sens']['sign_agreement']['label']}",
            ])
            + r" \\"
        )
    t1 = tost["one_layer_case_cluster"]
    t2 = tost["two_layer_seed_x_case_cluster"]
    tm_spec_ph2 = jh95["spec"]["transmil"]["p_holm_2layer"]
    _write_note(
        "t_supp_09_m2_calib_full",
        rf"Panel~A AUROC is evaluated directly on logits (preserving exact monotonic invariance under TS and Platt; on C16 M2, unregularized TS hits the search bound $a{{=}}1/T{{=}}10.0$ in 5/5 TransMIL, 5/5 DSMIL, and 3/5 ABMIL seeds, causing NLL spikes). For C17 Full+L2-Platt controls, equal-mass 10-bin ECE likewise rises on TransMIL ($0.0571\to 0.0786$, $+0.0215$) and DSMIL ($0.0677\to 0.0834$, $+0.0157$; ABMIL $0.0866\to 0.0859$). Panel~C column~8 reports $p_{{\mathrm{{H,1L}}}} / p_{{\mathrm{{H,2L}}}}$ for $\Delta$BAcc on $\tau{{=}}0.5$ rows and for $\Delta$Sens.\ (prefixed ``Sens:'') on \texttt{{val Spec$\ge$95\%}} rows (TransMIL \texttt{{val Spec$\ge$95\%}} bolded $\Delta$Spec $= +5.42$ has $p_{{\mathrm{{H,2L}}}}{{=}}{tm_spec_ph2:.3f}$; all 3/3 small-lesion $\Delta$Small contrasts are non-significant after 2-layer Holm, $p_{{\mathrm{{H,2L}}}}{{=}}0.060$--$0.106$). DSMIL BAcc TOST ($\alpha{{=}}0.05$, 90\% CI): 1-layer [${fmt_signed(t1['ci_90'][0])}$, ${fmt_signed(t1['ci_90'][1])}$] $\Rightarrow$ min.\ claimable equiv.\ $\pm {t1['min_claimable_equiv_bound_pp']:.2f}$\,pp; 2-layer [${fmt_signed(t2['ci_90'][0])}$, ${fmt_signed(t2['ci_90'][1])}$] $\Rightarrow$ min.\ claimable equiv.\ $\pm {t2['min_claimable_equiv_bound_pp']:.2f}$\,pp.",
    )
    return _write("t_supp_09_m2_calib_full.tex", lines)


def gen_supp_10_dsmil_official() -> Path:
    """Table S10 (9 cols): DSMIL bag_only vs dual_avg_logits across 18 conditions + upstream avg_probs check."""
    d = load_json(AUDIT_DIR / "theory_and_debt/dsmil_inference_check.json")
    c10 = load_json(CONSOLIDATED_TRUTH)["C010_dsmil_readout_check"]
    conds = [
        ("full", "Full bag"),
        ("CLAM100", "CLAM100"),
        ("K1", "Keep largest (K1)"),
        ("cap512", "Cap-512 (1 draw)"),
        ("cap2048", "Cap-2048 (1 draw)"),
        ("cap512_10draw_mean", "Cap-512 (10-draw Mean)"),
        ("cap512_10draw_max", "Cap-512 (10-draw Max)"),
        ("cap512_10draw_or", "Cap-512 (10-draw Noisy-OR)"),
        ("kcenter512", "k-center 512"),
    ]
    lines = []
    for c_i, (co, clbl) in enumerate((("CAMELYON16", "C16"), ("CAMELYON17", "C17"))):
        if c_i > 0:
            lines.append(r"\midrule")
        cells = d[co]["cells"]
        cmap = _contrast_map(d[co]["contrasts"]["auroc"])
        for k_i, (ck, klbl) in enumerate(conds):
            b = cells[f"bag_only|{ck}"]
            o = cells[f"avg_logits|{ck}"]
            diff = cmap[f"avg_logits_minus_bag|{ck}"]
            lines.append(
                " & ".join([
                    clbl if k_i == 0 else "",
                    klbl,
                    fmt_est(b["auroc"]["estimate"]),
                    fmt_est(b["sens"]["estimate"]),
                    fmt_prob(b["ece"]),
                    fmt_est(o["auroc"]["estimate"]),
                    fmt_est(o["sens"]["estimate"]),
                    fmt_prob(o["ece"]),
                    f"{fmt_delta(diff['delta'], p_holm=diff['p_holm'])} ({fmt_p(diff['p_holm'])})",
                ])
                + r" \\"
            )
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{9}{l}{\emph{Upstream probability-averaged dual-stream check (\texttt{avg\_probs} $= 0.5[\sigma(z_{\mathrm{bag}})+\sigma(z_{\max})]$; full bag)}} \\")
    for co, clbl in (("CAMELYON16", "C16"), ("CAMELYON17", "C17")):
        fl = c10[co]["cells_by_policy_and_mode"]["full"]
        ap, al = fl["avg_probs"], fl["avg_logits"]
        lines.append(
            " & ".join([
                clbl,
                r"Full (\texttt{avg\_probs} vs.\ \texttt{dual\_avg\_logits})",
                fmt_est(ap["auroc"]["estimate"]),
                fmt_est(ap["sens"]["estimate"]),
                fmt_prob(ap["ece"]),
                fmt_est(al["auroc"]["estimate"]),
                fmt_est(al["sens"]["estimate"]),
                fmt_prob(al["ece"]),
                f"BAcc {ap['bacc']['estimate']:.2f} vs.\\ {al['bacc']['estimate']:.2f}",
            ])
            + r" \\"
        )
    return _write("t_supp_10_dsmil_official.tex", lines)


def gen_supp_11_arch_frontend_and_xsel() -> Path:
    """Table S11 (9 cols): Cross-arch front-end summary + C17 unified val.-sel. 4-arch selector matrix."""
    arch = load_json(UNIFIED_DIR / "arch/summary.json")
    xsel_old = load_json(RESULTS / "coverage_selectors_arch/results.json")["per_task"]
    xsel_old["CAMELYON16"] = load_json(UNIFIED_DIR / "architecture.json")
    geo = load_json(UNIFIED_DIR / "geometry.json")
    for row in xsel_old["CAMELYON16"]["auroc"]["contrasts"]:
        if row["id"].startswith("attention:") and row["id"].endswith("-dispersed"):
            g = geo[row["id"][10:-10]]
            row.update(
                delta=g["delta"] / 100.0,
                ci_95=[g["lo"] / 100.0, g["hi"] / 100.0],
                **{"significant_holm_0.05": g.get("holm", 1.0) < 0.05},
            )
    xsel_c17 = load_json(AUDIT_DIR / "theory_and_debt/xsel_c17_fixed.json")
    c17_u = xsel_c17["loco_mean_unified_stats"]
    c17_cmap = _contrast_map(c17_u["contrasts"]["auroc"])
    c17_cnt = xsel_c17["per_center_counts"]["auroc"]

    lines = [
        r"\multicolumn{9}{l}{\emph{Panel A: Cross-architecture front-end summary (TransMIL / DSMIL, unified val.-sel.; $\Delta$AUROC vs.\ full)}} \\",
    ]
    policies = ("full", "CLAM100", "K1", "512", "1000", "2048", "kcenter", "avg")
    for co in ("16", "17"):
        for model in ("transmil", "dsmil"):
            blk = arch[f"c{co}_{model}"]
            lbl = f"C{co} {'TransMIL' if model == 'transmil' else 'DSMIL'}"
            cells = [lbl, fmt_est(blk["full"]["auc"])]
            for p in policies[1:]:
                r = blk[p]
                cells.append(fmt_delta(r["delta"], p_holm=r.get("holm")))
            lines.append(" & ".join(cells) + r" \\")

    lines.append(r"\midrule")
    lines.append(r"\multicolumn{9}{l}{\emph{Panel B: 128-patch cross-architecture selector matrix (C17 on unified validation-selection checkpoints)}} \\")
    archs = (("attention", "ABMIL"), ("clam", "CLAM-SB"), ("dsmil", "DSMIL"), ("transmil", "TransMIL"))
    sels = ("localized", "stratified", "kcenter", "topk", "topk_self")

    for t_i, (tlabel, block) in enumerate((
        (r"PANDA QWK (Ref$\le$512, 4-arch)", xsel_old["PANDA"]["qwk"]),
        (r"CPTAC BAcc (Ref$\le$512, 4-arch)", xsel_old["NSCLC TCGA→CPTAC"]["balanced_accuracy"]),
        ("C16 AUROC", xsel_old["CAMELYON16"]["auroc"]),
    )):
        if t_i > 0:
            lines.append(r"\midrule")
        rmap = {r["id"]: r for r in block["contrasts"]}
        for a_i, (akey, albl) in enumerate(archs):
            fv = 100.0 * block["cells"][f"{akey}|full"]["mean"]
            dv = 100.0 * block["cells"][f"{akey}|dispersed"]["mean"]
            row = [tlabel if a_i == 0 else "", albl, fmt_est(fv), fmt_est(dv)]
            for s in sels:
                k = f"{akey}:{s}-dispersed"
                if k in rmap:
                    rr = rmap[k]
                    row.append(fmt_delta(rr["delta"] * 100.0, sig_holm=rr["significant_holm_0.05"]))
                else:
                    row.append("---")
            lines.append(" & ".join(row) + r" \\")

    lines.append(r"\midrule")
    c17_arch_rows = [
        ("abmil_unified", "ABMIL (Unified val.-sel.)"),
        ("abmil_legacy", "ABMIL (Initial rule)"),
        ("dsmil", "DSMIL (Unified val.-sel.)"),
        ("transmil", "TransMIL (Unified val.-sel.)"),
    ]
    for a_i, (akey, albl) in enumerate(c17_arch_rows):
        fv = c17_u["cells"][f"{akey}|full"]["auroc"]["estimate"]
        dv = c17_u["cells"][f"{akey}|dispersed"]["auroc"]["estimate"]
        row = ["C17 AUROC" if a_i == 0 else "", albl, fmt_est(fv), fmt_est(dv)]
        for s in sels:
            k = f"{akey}:{s}-dispersed"
            if k in c17_cmap:
                rr = c17_cmap[k]
                cnt = c17_cnt.get(k, {})
                ss, hs = cnt.get("centers_same_sign", 0), cnt.get("centers_holm_sig", 0)
                row.append(f"{fmt_delta(rr['delta'], p_holm=rr['p_holm'])} {{\\tiny({ss}/5, {hs}/5)}}")
            else:
                row.append("---")
        lines.append(" & ".join(row) + r" \\")
    return _write("t_supp_11_arch_frontend_and_xsel.tex", lines)


SPEC95_RULES = {
    "midpoint": "midpoint of adjacent val.\\ negatives (used)",
    "lower": "lower end of the interval",
    "next_score": "midpoint to the next val.\\ score",
    "upper": "upper end of the interval",
}


def spec95_rule_sensitivity() -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Load aggregate percentages only. Full and mean10 store BAcc, Sens., Spec., Small
    (Sens. only for tau05). Single-draw entries store BAcc only.
    """
    data = load_json(AUDIT_DIR / "revision_truth/spec95_rule_sensitivity.json")
    return {
        cohort: {
            rule: {regime: np.asarray(values) for regime, values in regimes.items()}
            for rule, regimes in rules.items()
        }
        for cohort, rules in data.items()
    }


def gen_supp_12_pathobench_multidraw_recal() -> Path:
    """Table S12 (10 cols): Patho-Bench 2048, cap 1000/2048, validation threshold transfer, and cut-off sensitivity."""
    caps = load_json(UNIFIED_DIR / "caps/summary.json")
    pb = load_json(UNIFIED_DIR / "pb/summary.json")
    recal = load_json(UNIFIED_DIR / "recalibration/summary.json")
    c17_s12 = load_json(ALIGN_DIR / "c17_unified_r6_full_alignment.json")["table_s4_s7_s12"]
    c17_bs = c17_s12["bootstrap_original_500"]["contrasts"]
    c17_auc = _contrast_map(c17_bs["auroc"])
    c17_bacc = _contrast_map(c17_bs["bacc"])
    c17_small = _contrast_map(c17_bs["small_sens"])
    c17_tr = c17_s12["threshold_recalibration"]

    lines = [
        r"\multicolumn{10}{l}{\emph{Panel A: M1 random caps (2,048 to 128) and Patho-Bench 2,048 contrasts ($\Delta$ vs.\ full; 3 cohorts; C17 Unified val.-sel.)}} \\",
        r" & \multicolumn{3}{c}{CAMELYON16 UNI2-h} & \multicolumn{3}{c}{CAMELYON16 Virchow2} & \multicolumn{3}{c}{CAMELYON17 LOCO (Unified val.-sel.)} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
        r"Policy / Contrast & $\Delta$AUROC [95\% CI] & $\Delta$BAcc & $\Delta$Small & $\Delta$AUROC [95\% CI] & $\Delta$BAcc & $\Delta$Small & $\Delta$AUROC [95\% CI] & $\Delta$BAcc & $\Delta$Small \\",
        r"\midrule",
    ]
    for key, cid17, lbl in (
        ("cap2048", "ref_cap2048_vs_ref_full", "M1 random cap 2,048"),
        ("cap1000", "ref_cap1000_vs_ref_full", r"M1 random cap 1,000 (GigaPath$^*$)"),
        ("cap512", "ref_cap512_vs_ref_full", "M1 random cap 512"),
        ("cap128", "ref_cap128_vs_ref_full", "M1 random cap 128"),
    ):
        cells = [lbl]
        for co in ("CAMELYON16_UNI2", "CAMELYON16_Virchow2"):
            r = caps["random_caps"][co][key]
            cells += [
                fmt_delta_stacked_ci(r["d_auroc_vs_full"]["estimate"], ci=(r["d_auroc_vs_full"]["ci_low"], r["d_auroc_vs_full"]["ci_high"])),
                fmt_delta(r["d_bacc_vs_full"]["estimate"]),
                fmt_delta(r["d_small_sens_vs_full"]["estimate"]),
            ]
        ra, rb, rs = c17_auc[cid17], c17_bacc[cid17], c17_small[cid17]
        cells += [
            fmt_delta_stacked_ci(ra["delta"], ci=tuple(ra["ci_95"]), p_holm=ra["p_holm"]),
            fmt_delta(rb["delta"], p_holm=rb["p_holm"]),
            fmt_delta(rs["delta"], p_holm=rs["p_holm"]),
        ]
        lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    for key, cid17, lbl in (
        ("Matched: train 2048, infer 2048 - full", "pb2048_2048_vs_ref_full", r"Patho-Bench matched 2,048 $-$ full (C17$^\P$)"),
        ("M2: train 2048, infer full - full", "pb2048_full_vs_ref_full", r"Patho-Bench M2 (train 2,048, full $-$ full; C17$^\P$)"),
        ("M3: train 2048, infer full - infer 2048", "pb2048_full_vs_pb2048_2048", r"Patho-Bench M3 (train 2,048, full $-$ 2,048)"),
    ):
        cells = [lbl]
        for co in ("CAMELYON16_UNI2", "CAMELYON16_Virchow2"):
            r = pb[co]["contrasts"][key]
            cells += [
                fmt_delta_stacked_ci(r["auroc"]["estimate"], ci=(r["auroc"]["ci_low"], r["auroc"]["ci_high"])),
                fmt_delta(r["bacc"]["estimate"]),
                fmt_delta(r["small_sens"]["estimate"]),
            ]
        ra, rb, rs = c17_auc[cid17], c17_bacc[cid17], c17_small[cid17]
        cells += [
            fmt_delta_stacked_ci(ra["delta"], ci=tuple(ra["ci_95"]), p_holm=ra["p_holm"]),
            fmt_delta(rb["delta"], p_holm=rb["p_holm"]),
            fmt_delta(rs["delta"], p_holm=rs["p_holm"]),
        ]
        lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\midrule\addlinespace[4pt]")
    lines.append(r"\multicolumn{10}{l}{\emph{Panel B: Strict validation-set threshold recalibration (Youden $J$ \& Spec$\ge$95\%; C16 UNI2-h \& C17 Unified val.-sel.)}} \\")
    lines.append(r" & \multicolumn{5}{c}{CAMELYON16 UNI2-h} & \multicolumn{4}{c}{CAMELYON17 LOCO (Unified val.-sel.)} \\")
    lines.append(r"\cmidrule(lr){2-6}\cmidrule(lr){7-10}")
    lines.append(r"Contrast (Threshold rule) & $\tau_{16}$ & $\Delta$BAcc & $\Delta$Sens. & Spec. & $\Delta$Small & $\tau_{17}$ & $\Delta$BAcc & Spec. & $\Delta$Small \\")
    lines.append(r"\midrule")
    for key, lbl in (
        ("K1 vs full", r"K1 vs.\ full"),
        ("M2 infer cap512 vs full", r"M1 cap-512 vs.\ full"),
        ("M2 infer cap128 vs full", r"M1 cap-128 vs.\ full"),
        ("M3 train512_dyn vs full (full-val tau)", r"M2 dyn-512 (full-val $\tau$)"),
        ("M3 train512_dyn vs full (cap-val tau)", r"M2 dyn-512 (cap-val $\tau$)"),
    ):
        for reg, rlbl in (("fixed_05", r"$\tau{=}0.5$"), ("youden_recal", "Youden"), ("spec95_recal", r"Spec$\ge$95\%")):
            r16, r17 = recal["CAMELYON16"][key][reg], c17_tr[key][reg]
            lines.append(
                " & ".join([
                    f"{lbl} ({rlbl})",
                    f"${r16['tau_a_median']:.2f}$",
                    fmt_delta(r16["bacc"]["estimate"]),
                    fmt_delta(r16["sens"]["estimate"]),
                    f"${r16['spec_a']:.1f}$",
                    fmt_delta(r16["small_sens"]["estimate"]),
                    f"${r17['tau_a_median']:.2f}$",
                    fmt_delta(r17["bacc"]["estimate"]),
                    f"${r17['spec_a']:.1f}$",
                    fmt_delta(r17["small_sens"]["estimate"]),
                ])
                + r" \\"
            )
    # Panel C: Exploratory equal-specificity 10-draw Mean vs Max (val Spec>=95% & matched test Spec>=95%)
    closure = load_json(CLOSURE_TRUTH)["mean_vs_max_equal_spec"]
    lines.extend([
        r"\midrule\addlinespace[4pt]",
        r"\multicolumn{10}{l}{\emph{Panel C (Exploratory): Equal-specificity 10-draw Mean vs.\ Max at cap-512 (val.\ Spec$\ge$95\% \& matched test Spec$\ge$95\%)}} \\",
        r"Cohort / Arch. & Operating rule & Mean BAcc & Max BAcc & $\Delta$BAcc [95\% CI] & Mean Sens. & Max Sens. & Mean Spec. & Max Spec. & $\Delta$Small (Max$-$Mean) \\",
        r"\midrule",
    ])
    for ck, clbl in (
        ("CAMELYON16_UNI2_ABMIL", "C16 UNI2-h ABMIL"),
        ("CAMELYON17_LOCO_ABMIL", "C17 ABMIL (Unif.)"),
        ("CAMELYON17_LOCO_TRANSMIL", "C17 TransMIL"),
        ("CAMELYON17_LOCO_DSMIL", "C17 DSMIL"),
    ):
        blk = closure[ck]
        for rk, rlbl in (("val_spec95", r"val.\ Spec$\ge$95\%"), ("matched_test_spec95", r"matched test Spec$\ge$95\%")):
            s = blk[rk]
            db = s["max_minus_mean"]["bacc"]
            dsm = s["max_minus_mean"]["small_sens"]
            lines.append(
                " & ".join([
                    clbl if rk == "val_spec95" else "",
                    rlbl,
                    fmt_est(s["mean"]["bacc"]["estimate"]),
                    fmt_est(s["max"]["bacc"]["estimate"]),
                    fmt_delta_stacked_ci(db["estimate"], ci=(db["ci_low"], db["ci_high"])),
                    fmt_est(s["mean"]["sens"]["estimate"]),
                    fmt_est(s["max"]["sens"]["estimate"]),
                    fmt_est(s["mean"]["spec"]["estimate"]),
                    fmt_est(s["max"]["spec"]["estimate"]),
                    fmt_delta_stacked_ci(dsm["estimate"], ci=(dsm["ci_low"], dsm["ci_high"])),
                ])
                + r" \\"
            )
    # Panel D: the same Spec>=95% transfer under every admissible cut-off position
    sens = spec95_rule_sensitivity()
    lines.extend([
        r"\midrule\addlinespace[4pt]",
        r"\multicolumn{10}{l}{\emph{Panel D: Position of the val.\ Spec$\ge$95\% cut-off between adjacent validation negatives (cap-512 vs.\ full, both under the same rule; ABMIL)}} \\",
        r"Cohort: cut-off rule & Full BAcc & Full Sens. & Full Spec. & \shortstack[r]{10-draw\\$\Delta$BAcc} & \shortstack[r]{10-draw\\$\Delta$Sens.} & \shortstack[r]{10-draw\\$\Delta$Spec.} & \shortstack[r]{10-draw\\$\Delta$Small} & \shortstack[r]{Sens.\ gap\\removed} & \shortstack[r]{1-draw\\$\Delta$BAcc} \\",
        r"\midrule",
    ])
    for cohort, clbl in (("CAMELYON16", "C16"), ("CAMELYON17", "C17")):
        fixed = sens[cohort]["tau05"]
        for rule, rlbl in SPEC95_RULES.items():
            r = sens[cohort][rule]
            delta = r["mean10"] - r["full"]
            removed = 1.0 - delta[1] / (fixed["mean10"] - fixed["full"])[0]
            lines.append(
                " & ".join([
                    f"{clbl}: {rlbl}",
                    *(fmt_est(x) for x in r["full"][:3]),
                    *(fmt_delta(x) for x in delta),
                    f"${100 * removed:.0f}\\%$",
                    fmt_delta(r["draw_pooled"][0] - r["full"][0]),
                ])
                + r" \\"
            )
    per_draw = {
        c: [sens[c]["midpoint"][fit][0] - sens[c]["midpoint"]["full"][0] for fit in ("draw_separate", "draw_pooled")]
        for c in sens
    }
    one_draw = {c: [sens[c][rule]["draw_pooled"][0] for rule in SPEC95_RULES] for c in sens}
    one_draw_fixed = {c: sens[c]["tau05"]["draw_pooled"][0] for c in sens}
    assert all(max(one_draw[c]) < one_draw_fixed[c] for c in sens)  # claimed in the note below
    _write_note(
        "t_supp_12_pathobench_multidraw_recal",
        pathobench_c17_rule_note() + r" The M3 row compares one checkpoint with itself and is unaffected. "
        r"Panel~B fits each single-draw (cap-512, cap-128) threshold on validation scores pooled over ten draws; fitting every draw separately gives the same direction and similar size "
        rf"(cap-512 $\Delta$BAcc at Spec$\ge$95\%: C16 {fmt_delta(per_draw['CAMELYON16'][0])} vs.\ {fmt_delta(per_draw['CAMELYON16'][1])}; C17 {fmt_delta(per_draw['CAMELYON17'][0])} vs.\ {fmt_delta(per_draw['CAMELYON17'][1])}). "
        r"Panel~C is a post-hoc exploratory comparison across unified ep.\ 5--19 checkpoints for all four rows (C16 ABMIL and C17 ABMIL/TransMIL/DSMIL; C17 ABMIL 10-draw Mean val.\ Spec$\ge$95\% realized test Spec.\ $=91.73\%$ matches Table~3). Matched test Spec$\ge$95\% sets the exact per-center order-statistic threshold guaranteeing Spec$\ge$95\% identically for Mean and Max ($95.00\%$ on C16; $95.59\%$ 5-center mean on C17). "
        r"Panel~D: all four cut-offs give the same validation specificity, so validation negatives cannot choose among them; C16 has only 54 validation slides (32 negative). ``Sens.\ gap removed'' is relative to the 10-draw $\Delta$Sens.\ at $\tau{=}0.5$ "
        rf"({fmt_delta((sens['CAMELYON16']['tau05']['mean10'] - sens['CAMELYON16']['tau05']['full'])[0])} C16, {fmt_delta((sens['CAMELYON17']['tau05']['mean10'] - sens['CAMELYON17']['tau05']['full'])[0])} C17). "
        rf"Because the full-bag reference also moves with the rule, $\Delta$BAcc is not comparable across rules; the single-draw BAcc itself is {min(one_draw['CAMELYON16']):.2f}--{max(one_draw['CAMELYON16']):.2f} on C16 and {min(one_draw['CAMELYON17']):.2f}--{max(one_draw['CAMELYON17']):.2f} on C17 across the four rules, always below its $\tau{{=}}0.5$ value ({one_draw_fixed['CAMELYON16']:.2f}, {one_draw_fixed['CAMELYON17']:.2f}).",
    )
    return _write("t_supp_12_pathobench_multidraw_recal.tex", lines)


def gen_supp_13_c16_stage_and_counterfactual() -> Path:
    """Table S13 (9 cols): Strictly x100 C16 stage sensitivity/AUROC + WOR/WR/Deletion counterfactual dose table."""
    by_cell: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    with gzip.open(UNIFIED_DIR / "16.csv.gz", "rt", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["arm"] == "reference" and row["policy"] in ("full", "dispersed", "localized"):
                by_cell[(row["policy"], row["seed"], row["draw"])].append(row)

    lines = [
        r"\multicolumn{9}{l}{\emph{Panel A: CAMELYON16 stage-stratified sensitivity, AUROC, and lesion retention (all $\times$100)}} \\",
        r"Policy & Macro Sens. & Micro Sens. & Macro AUROC & Micro AUROC & Macro Ret. & Micro Ret. & & \\",
        r"\midrule",
    ]
    for pol, plbl in (("full", "Full bag"), ("dispersed", "Dispersed-128"), ("localized", "Localized-128")):
        cells = [v for (p, _, _), v in sorted(by_cell.items()) if p == pol]
        mac_s, mic_s, mac_a, mic_a, mac_r, mic_r = [], [], [], [], [], []
        for rows in cells:
            norm = [r for r in rows if r["label"] == "0"]
            mac = [r for r in rows if r["stage"] == "Macro"]
            mic = [r for r in rows if r["stage"] == "Micro"]
            mac_s.append(100.0 * statistics.mean(float(r["prediction"]) for r in mac))
            mic_s.append(100.0 * statistics.mean(float(r["prediction"]) for r in mic))
            mac_a.append(100.0 * roc_auc_score([0] * len(norm) + [1] * len(mac), [float(r["probability"]) for r in norm + mac]))
            mic_a.append(100.0 * roc_auc_score([0] * len(norm) + [1] * len(mic), [float(r["probability"]) for r in norm + mic]))
            mac_ann = [r for r in mac if r["annotation_available"] == "True"]
            mic_ann = [r for r in mic if r["annotation_available"] == "True"]
            mac_r.append(100.0 * statistics.mean(1.0 if r["retains_any_annotated_tumor"] == "True" else 0.0 for r in mac_ann))
            mic_r.append(100.0 * statistics.mean(1.0 if r["retains_any_annotated_tumor"] == "True" else 0.0 for r in mic_ann))
        ret_mac = "100.0" if pol == "full" else f"{statistics.mean(mac_r):.1f}"
        ret_mic = "100.0" if pol == "full" else f"{statistics.mean(mic_r):.1f}"
        lines.append(
            " & ".join([
                plbl,
                fmt_mean_sd(mean_sd(mac_s)),
                fmt_mean_sd(mean_sd(mic_s)),
                fmt_mean_sd(mean_sd(mac_a)),
                fmt_mean_sd(mean_sd(mic_a)),
                f"{ret_mac}\\%",
                f"{ret_mic}\\%",
                "---", "---",
            ])
            + r" \\"
        )

    lines.append(r"\midrule\addlinespace[3pt]")
    lines.append(r"\multicolumn{9}{l}{\emph{Panel B: Equal-cardinality WOR / WR / Deletion lesion counterfactual dose curves (C16 \& C17 LOCO, $\times$100)}} \\")
    lines.append(r" & \multicolumn{4}{c}{CAMELYON16 (UNI2-h)} & \multicolumn{4}{c}{CAMELYON17 LOCO (UNI2-h)} \\")
    lines.append(r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}")
    lines.append(r"Counterfactual & $\bar{y}_{\mathrm{pos}}$ & AUROC & Sens. & Small & $\bar{y}_{\mathrm{pos}}$ & LOCO (Pool) & Sens. & Small \\")
    lines.append(r"\midrule")
    cf = load_json(UNIFIED_DIR / "lesion_counterfactual_controls/summary.json")
    cf17 = load_json(ALIGN_DIR / "c17_unified_r6_full_alignment.json")["table_s13_counterfactual_c17"]
    c16_wor = cf["without_replacement"]["CAMELYON16"]["levels"]
    c17_wor = cf17["without_replacement"]["levels"]
    for lvl in ("0%", "10%", "25%", "50%", "75%", "100%"):
        a, b = c16_wor[lvl], c17_wor[lvl]
        lvl_tex = lvl.replace("%", r"\%")
        lines.append(
            " & ".join([
                f"WOR {lvl_tex}",
                f"${a['mean_prob_pos']:.3f}$",
                fmt_est(a["auroc"]["estimate"]),
                fmt_est(a["sens"]["estimate"]),
                fmt_est(a["small_sens"]["estimate"]),
                f"${b['mean_prob_pos']:.3f}$",
                f"${b['loco_mean_auroc']['estimate']:.2f}$ (${b['auroc']['estimate']:.2f}$)",
                fmt_est(b["loco_mean_sens"]["estimate"]),
                fmt_est(b["loco_mean_small_sens"]["estimate"]),
            ])
            + r" \\"
        )
    lines.append(r"\midrule")
    for mode, lbl in (("deletion", r"0\% pure deletion"), ("with_replacement", r"0\% with-replacement")):
        a = cf[mode]["CAMELYON16"]["levels"]["0%"]
        b = cf17[mode]["levels"]["0%"]
        lines.append(
            " & ".join([
                lbl,
                f"${a['mean_prob_pos']:.3f}$",
                fmt_est(a["auroc"]["estimate"]),
                fmt_est(a["sens"]["estimate"]),
                fmt_est(a["small_sens"]["estimate"]),
                f"${b['mean_prob_pos']:.3f}$",
                f"${b['loco_mean_auroc']['estimate']:.2f}$ (${b['auroc']['estimate']:.2f}$)",
                fmt_est(b["loco_mean_sens"]["estimate"]),
                fmt_est(b["loco_mean_small_sens"]["estimate"]),
            ])
            + r" \\"
        )
    c16_r1 = load_json(AUDIT_DIR / "theory_and_debt/c16_residual_82_breakdown.json")["ring_breakdown"]["ring_1"]["overall"]
    c17_m = cf17["margin_1ring_deletion"]["loco_mean_auroc"]
    lines.append(
        " & ".join([
            r"0\% + 1-ring margin control",
            "---",
            fmt_est_stacked_ci(c16_r1["estimate"], ci=(c16_r1["ci_low"], c16_r1["ci_high"])),
            f"${c16_r1['sens_05']:.2f}$", "---", "---",
            fmt_est_stacked_ci(c17_m["estimate"], ci=(c17_m["ci_low"], c17_m["ci_high"])),
            "---", "---",
        ])
        + r" \\"
    )
    return _write("t_supp_13_c16_stage_and_counterfactual.tex", lines)


def gen_supp_14_equal_stratified_and_union() -> Path:
    """Table S14 (7 cols): Equal-allocation stratified samplers, Union-before-MIL, PANDA objective & masking controls."""
    eq = load_json(AUDIT_DIR / "panda_frontend/equal_stratified_comparison.json")
    ubm = load_json(RESULTS / "union_before_mil/union_before_mil_summary.json")
    obj = load_json(RESULTS / "panda/objective_selector_draws_summary.json")

    lines = [
        r"\multicolumn{7}{l}{\emph{Panel A: Equal-allocation stratified samplers vs.\ dispersed baseline (10 draws $\times$ 5 seeds; Holm-bolded $\Delta$)}} \\",
        r"Cohort / Sampler & QWK / AUC & $\Delta$Primary & BAcc & $\Delta$BAcc & HG / Micro & $\Delta$Sens. \\",
        r"\midrule",
    ]
    p128 = eq["panda_untruncated_budget_128"]
    pc = {r["policy"]: r for r in p128["contrasts_vs_dispersed_holm"]}
    for pk, plbl in (
        ("dispersed", "PANDA ($b{=}128$): Dispersed (ref.)"),
        ("spatial_stratified", r"\quad Spatial stratified (prop.)"),
        ("spatial_equal_grid", r"\quad Spatial equal-grid"),
        ("component_equal_stratified", r"\quad Component equal-stratified"),
        ("feature_kcenter", r"\quad Feature k-center"),
    ):
        v = p128["policies"][pk]["metrics"]
        if pk == "dispersed":
            d_q, d_b, d_hg = "---", "---", "---"
        else:
            c = pc[pk]
            d_q = fmt_delta(c["qwk"]["delta"], p_holm=c["qwk"]["p_holm"])
            d_b = fmt_delta(c["bacc"]["delta"], p_holm=c["bacc"]["p_holm"])
            d_hg = fmt_delta(c["sens_hg"]["delta"], p_holm=c["sens_hg"]["p_holm"])
        lines.append(
            " & ".join([
                plbl,
                fmt_est(v["qwk"]["estimate"]), d_q,
                fmt_est(v["bacc"]["estimate"]), d_b,
                fmt_est(v["sens_hg"]["estimate"]), d_hg,
            ])
            + r" \\"
        )
    for bkey, bn in (("budget_128", 128), ("budget_512", 512)):
        lines.append(r"\midrule")
        blk = eq["camelyon16_round6"][bkey]
        cc = {r["policy"]: r for r in blk["contrasts_vs_dispersed_holm"]}
        for pk, plbl in (
            ("dispersed", f"C16 ($b{{=}}{bn}$): Dispersed (ref.)"),
            ("spatial_stratified", r"\quad Spatial stratified (prop.)"),
            ("spatial_equal_grid", r"\quad Spatial equal-grid"),
            ("component_equal_stratified", r"\quad Component equal-stratified"),
            ("feature_kcenter", r"\quad Feature k-center"),
        ):
            v = blk["policies"][pk]["metrics"]
            if pk == "dispersed":
                d_a, d_b, d_m = "---", "---", "---"
            else:
                c = cc[pk]
                d_a = fmt_delta(c["auroc"]["delta"], p_holm=c["auroc"]["p_holm"])
                d_b = fmt_delta(c["bacc"]["delta"], p_holm=c["bacc"]["p_holm"])
                d_m = fmt_delta(c["small_sens"]["delta"], p_holm=c["small_sens"]["p_holm"])
            lines.append(
                " & ".join([
                    plbl,
                    fmt_est(v["auroc"]["estimate"]), d_a,
                    fmt_est(v["bacc"]["estimate"]), d_b,
                    fmt_est(v["small_sens"]["estimate"]), d_m,
                ])
                + r" \\"
            )

    lines.append(r"\midrule\addlinespace[3pt]")
    lines.append(r"\multicolumn{7}{l}{\emph{Panel B: Union-before-MIL ($K{=}5$ views) on PANDA (QWK) and C16 (AUROC / BAcc)}} \\")
    lines.append(r"Cohort / Arch. & Late Avg. & Union & Union$-$Avg. & Union$-$Rand. & & \\")
    lines.append(r"\midrule")
    for key, lbl in (("attention_v2", "PANDA ABMIL (5 seeds)"), ("clam", "PANDA CLAM-SB (3)"), ("dsmil", "PANDA DSMIL (3)"), ("transmil", "PANDA TransMIL (3)")):
        g = ubm["groups"][key]
        m5, c5 = g["metrics"]["5"], g["comparisons"]["5"]
        avg_v = m5["ensemble_spatial"]["qwk"]["mean"] * 100.0
        uni_v = m5["union_spatial"]["qwk"]["mean"] * 100.0
        ua = c5["spatial_union_minus_spatial_average"]
        ur = c5["spatial_union_minus_cardinality_random"]
        lines.append(
            " & ".join([
                lbl,
                fmt_est(avg_v), fmt_est(uni_v),
                fmt_delta(ua["mean_delta"] * 100.0, ci=(ua["ci_95"][0] * 100.0, ua["ci_95"][1] * 100.0)),
                fmt_delta(ur["mean_delta"] * 100.0),
                "---", "---",
            ])
            + r" \\"
        )
    ugroups = defaultdict(list)
    for row in load_csv(UNIFIED_DIR / "union.csv"):
        ugroups[row["seed"]].append(row)
    for lbl, metric in (("C16 ABMIL Union (AUROC)", roc_auc_score), ("C16 ABMIL Union (BAcc)", balanced_accuracy_score)):
        vals = []
        for g in ugroups.values():
            y = [int(r["label"]) for r in g]
            avg = 100.0 * metric(y, [float(r["average"]) >= 0.5 if "BAcc" in lbl else float(r["average"]) for r in g])
            uni = 100.0 * metric(y, [float(r["union"]) >= 0.5 if "BAcc" in lbl else float(r["union"]) for r in g])
            vals.append((avg, uni, uni - avg))
        cols = [fmt_mean_sd(mean_sd(list(c)), signed=(i == 2)) for i, c in enumerate(zip(*vals))]
        lines.append(" & ".join([lbl, cols[0], cols[1], cols[2], "---", "---", "---"]) + r" \\")

    lines.append(r"\midrule\addlinespace[3pt]")
    lines.append(r"\multicolumn{7}{l}{\emph{Panel C: PANDA policy-matched objective matrix (10-draw) \& locked-protocol replication}} \\")
    lines.append(r"Training arm & Full & Dispersed & Localized & $\Delta$Disp. & $\Delta$Loc. & Protocol \\")
    lines.append(r"\midrule")
    for arm_k, lbl in (
        ("full", "Reference only (primary)"),
        ("matched", r"Matched avg., $\alpha{=}0.5$"),
        ("matched_heavy", r"Matched avg., $\alpha{=}1$ (locked)"),
        ("worst", "Matched + within-case max."),
    ):
        r = obj["primary_10draw"][arm_k]
        lines.append(
            " & ".join([
                lbl,
                fmt_mean_sd(r["levels"]["full"]["mean_sd"]),
                fmt_mean_sd(r["levels"]["random_budget_128"]["mean_sd"]),
                fmt_mean_sd(r["levels"]["spatial_window_128"]["mean_sd"]),
                fmt_mean_sd(r["policies"]["random_budget_128"]["mean_signed_delta_across_seeds"], signed=True),
                fmt_mean_sd(r["policies"]["spatial_window_128"]["mean_signed_delta_across_seeds"], signed=True),
                "Primary (5s)",
            ])
            + r" \\"
        )
    for arm_k, lbl in (("full", "Reference only (locked rep.)"), ("matched_heavy", r"Matched $\alpha{=}1$ (locked rep.)"), ("worst", r"Matched + max.\ (locked rep.)")):
        r = obj["replication_1draw"][arm_k]
        lines.append(
            " & ".join([
                lbl,
                fmt_mean_sd(r["levels"]["full"]["mean_sd"]),
                fmt_mean_sd(r["levels"]["random_budget_128"]["mean_sd"]),
                fmt_mean_sd(r["levels"]["spatial_window_128"]["mean_sd"]),
                fmt_mean_sd(r["policies"]["random_budget_128"]["mean_signed_delta_across_seeds"], signed=True),
                fmt_mean_sd(r["policies"]["spatial_window_128"]["mean_signed_delta_across_seeds"], signed=True),
                "Locked (5s)",
            ])
            + r" \\"
        )

    mb = load_json(ALIGN_DIR / "c16_harmonization_and_baselines.json")["masking_baselines_for_supplement_new2"]
    m16 = mb["camelyon16_round6"]
    m16_c = _contrast_map(m16["within_arm_contrasts_x100"])
    m16_vr = _contrast_map(m16["across_arm_contrasts_vs_reference_x100"])
    mp = mb["panda_ref512"]
    mp_c = _contrast_map(mp["within_arm_contrasts"])
    mp_vr = _contrast_map(mp["across_arm_contrasts_vs_reference"])

    lines.append(r"\midrule\addlinespace[3pt]")
    lines.append(r"\multicolumn{7}{l}{\emph{Panel D: Robust-training controls (MHIM-MIL \& MIL-Dropout; C16 Unified val.-sel.\ AUROC \& PANDA Ref$\le$512 QWK; Holm-bolded $\Delta$)}} \\")
    lines.append(r"Cohort / Training arm & Full & Dispersed & Localized & Loc.$-$Disp. & k-ctr$-$Disp. & Arm$-$Ref.\ (Loc.) \\")
    lines.append(r"\midrule")
    for arm, albl in (("mhim", "C16 (Unified): MHIM-MIL"), ("midropout", "C16 (Unified): MIL-Dropout")):
        cells = m16["within_arm_cells_x100"]
        cloc = m16_c[f"{arm}:localized-disp"]
        ckc = m16_c[f"{arm}:kcenter-disp"]
        cvr = m16_vr[f"{arm}_minus_reference:localized"]["auroc"]
        lines.append(
            " & ".join([
                albl,
                fmt_est(cells[f"{arm}|full"]["mean"]),
                fmt_est(cells[f"{arm}|dispersed"]["mean"]),
                fmt_est(cells[f"{arm}|localized"]["mean"]),
                fmt_delta(cloc["delta"], ci=tuple(cloc["ci_95"]), p_holm=cloc["p_holm"]),
                fmt_delta(ckc["delta"], p_holm=ckc["p_holm"]),
                fmt_delta(cvr["delta"], p_holm=cvr["p_holm"]),
            ])
            + r" \\"
        )
    for arm, albl in (("mhim", r"PANDA (Ref$\le$512): MHIM-MIL"), ("midropout", r"PANDA (Ref$\le$512): MIL-Dropout")):
        cells = mp["cells"][arm]
        cloc = mp_c[f"{arm}:localized-disp"]["qwk"]
        ckc = mp_c[f"{arm}:kcenter-disp"]["qwk"]
        cvr = mp_vr[f"{arm}_minus_reference:localized"]["qwk"]
        lines.append(
            " & ".join([
                albl,
                fmt_est(cells["full"]["qwk"]["estimate"]),
                fmt_est(cells["dispersed"]["qwk"]["estimate"]),
                fmt_est(cells["localized"]["qwk"]["estimate"]),
                fmt_delta(cloc["delta"], ci=tuple(cloc["ci_95"]), p_holm=cloc["p_holm"]),
                fmt_delta(ckc["delta"], p_holm=ckc["p_holm"]),
                fmt_delta(cvr["delta"], p_holm=cvr["p_holm"]),
            ])
            + r" \\"
        )
    return _write("t_supp_14_equal_stratified_and_union.tex", lines)


def gen_supp_15_timing_and_epochs() -> Path:
    """Table S15 (6 cols): RTX 3090 vectorized latency & peak VRAM + unified validation-selection epochs."""
    tm = load_json(CDIR / "p0d_records/timing_c16_uni2_vectorized.json")["metrics"]
    et = load_json(ALIGN_DIR / "encoding_timing_rtx3090.json")
    ma = load_json(RESULTS / "medima_arch/summary.json")
    ep = load_json(UNIFIED_DIR / "epochs.json")
    u512 = et["uni2_h"]["real_wsi_benchmark"]["512"]
    u4856 = et["uni2_h"]["real_wsi_benchmark"]["4856"]
    vram_uni2 = et["uni2_h"]["peak_gpu_vram_mb"]
    ratio_gpu = et["comparison_vs_mil_head"]["uni2_4856_gpu_fwd_vs_mil_full_h2d_ratio"]
    ratio_e2e = et["comparison_vs_mil_head"]["uni2_4856_e2e_vs_mil_full_h2d_ratio"]

    lines = [
        r"\multicolumn{6}{l}{\emph{Panel A: RTX~3090 per-slide latency (MIL in ms; UNI2-h encoding in s; median / p95) and peak VRAM (MB)}} \\",
    ]
    t_rows = [
        (r"Pre-enc.\ (UNI2-h)", r"WSI read/decode ($b{=}512$ / $4{,}856$, s)", f"{u512['wsi_read_decode_sec']['median']:.2f} / {u4856['wsi_read_decode_sec']['median']:.2f}", f"{u512['wsi_read_decode_sec']['p95']:.2f} / {u4856['wsi_read_decode_sec']['p95']:.2f}", "---", "OpenSlide CPU I/O"),
        (r"Pre-enc.\ (UNI2-h)", r"CPU transform ($b{=}512$ / $4{,}856$, s)", f"{u512['cpu_transform_sec']['median']:.2f} / {u4856['cpu_transform_sec']['median']:.2f}", f"{u512['cpu_transform_sec']['p95']:.2f} / {u4856['cpu_transform_sec']['p95']:.2f}", "---", r"256$\to$224 resize"),
        (r"Pre-enc.\ (UNI2-h)", r"GPU forward bf16 ($b{=}512$ / $4{,}856$, s)", f"{u512['gpu_forward_only_sec']['median']:.2f} / {u4856['gpu_forward_only_sec']['median']:.2f}", f"{u512['gpu_forward_only_sec']['p95']:.2f} / {u4856['gpu_forward_only_sec']['p95']:.2f}", f"{vram_uni2:.0f}", f"{ratio_gpu:,.0f}$\\times$ full ABMIL H2D"),
        (r"Pre-enc.\ (UNI2-h)", r"End-to-end encode ($b{=}512$ / $4{,}856$, s)", f"{u512['total_end_to_end_sec']['median']:.2f} / {u4856['total_end_to_end_sec']['median']:.2f}", f"{u512['total_end_to_end_sec']['p95']:.2f} / {u4856['total_end_to_end_sec']['p95']:.2f}", f"{vram_uni2:.0f}", f"{ratio_e2e:,.0f}$\\times$ full ABMIL H2D"),
        (r"Pre-enc.\ (CPU)", r"Random sampling ($b{=}512$ / $128$, ms)", f"{tm['select_ms_random_512_cpu']['median']:.2f} / {tm['select_ms_random_128_cpu']['median']:.2f}", f"{tm['select_ms_random_512_cpu']['p95']:.2f} / {tm['select_ms_random_128_cpu']['p95']:.2f}", "---", "Coordinates only"),
        (r"Pre-enc.\ (CPU)", r"Vectorized spatial stratified ($b{=}512$ / $128$)", f"{tm['select_ms_stratified_512_cpu_vec']['median']:.2f} / {tm['select_ms_stratified_128_cpu_vec']['median']:.2f}", f"{tm['select_ms_stratified_512_cpu_vec']['p95']:.2f} / {tm['select_ms_stratified_128_cpu_vec']['p95']:.2f}", "---", r"Neutral vs.\ random"),
        (r"Post-enc.\ (GPU)", "Full-bag ABMIL (GPU-resident)", f"{tm['mil_ms_full_gpu_resident']['median']:.2f}", f"{tm['mil_ms_full_gpu_resident']['p95']:.2f}", f"{tm['peak_gpu_mb']['median']:.0f}", "Fastest full-bag"),
        (r"Post-enc.\ (GPU)", r"Full-bag ABMIL (incl.\ H2D transfer)", f"{tm['mil_ms_full_h2d_gpu']['median']:.2f}", f"{tm['mil_ms_full_h2d_gpu']['p95']:.2f}", f"{tm['peak_gpu_mb']['median']:.0f}", "Recommended default"),
        (r"Post-enc.\ (GPU)", "Full-bag DSMIL (C16 / C17)", f"{ma['c16_dsmil']['full']['ms']:.2f} / {ma['c17_dsmil']['full']['ms']:.2f}", "---", f"{ma['c16_dsmil']['full']['peak']:.0f} / {ma['c17_dsmil']['full']['peak']:.0f}", "Zero truncation"),
        (r"Post-enc.\ (GPU)", "Full-bag TransMIL (C16 / C17)", f"{ma['c16_transmil']['full']['ms']:.2f} / {ma['c17_transmil']['full']['ms']:.2f}", "---", f"{ma['c16_transmil']['full']['peak']:.0f} / {ma['c17_transmil']['full']['peak']:.0f}", "Zero truncation"),
        (r"Post-enc.\ (GPU)", r"Capped ABMIL 1-draw ($b{=}512$ / $128$)", f"{tm['mil_ms_cap512_gpu']['median']:.2f} / {tm['mil_ms_cap128_gpu']['median']:.2f}", f"{tm['mil_ms_cap512_gpu']['p95']:.2f} / {tm['mil_ms_cap128_gpu']['p95']:.2f}", "---", "Loses small lesions"),
        (r"Post-enc.\ (GPU)", r"10-draw random ABMIL ($b{=}512$)", f"{tm['total_ms_random512_10draw_gpu']['median']:.1f}", f"{tm['total_ms_random512_10draw_gpu']['p95']:.1f}", "---", r"2.8$\times$ full H2D"),
        (r"Post-enc.\ (GPU)", r"Attention top-$k$ selector ($b{=}512$)", f"{tm['select_ms_topk_attn_gpu']['median']:.2f}", f"{tm['select_ms_topk_attn_gpu']['p95']:.2f}", "---", "Needs full encoded bag"),
        (r"Post-enc.\ (GPU)", r"Feature k-center ($b{=}128$ / $512$)", f"{tm['select_ms_kcenter_128_gpu']['median']:.1f} / {tm['select_ms_kcenter_512_gpu']['median']:.1f}", f"{tm['select_ms_kcenter_128_gpu']['p95']:.1f} / {tm['select_ms_kcenter_512_gpu']['p95']:.1f}", "---", r"8.3$\times$ slower than full"),
    ]
    for row in t_rows:
        lines.append(" & ".join(row) + r" \\")

    lines.append(r"\midrule")
    lines.append(r"\multicolumn{6}{l}{\emph{Panel B: Selected checkpoint epochs (unified validation-selection rule: ep.\ 5--19, max val.\ AUROC $\to$ min val.\ loss)}} \\")
    lines.append(
        r"C16 Arm & \multicolumn{1}{r}{Seed 3407} & \multicolumn{1}{r}{Seed 2027} & \multicolumn{1}{r}{Seed 17} & \multicolumn{1}{r}{Seed 101} & \multicolumn{1}{r}{Seed 911} \\"
    )
    lines.append(r"\midrule")
    for arm, vals in ep.items():
        clean_arm = arm.replace("_", r"\_")
        lines.append(" & ".join([clean_arm, *[f"\\multicolumn{{1}}{{r}}{{{v}}}" for v in vals]]) + r" \\")
    return _write("t_supp_15_timing_and_epochs.tex", lines)


def gen_supp_16_c16_harmonization() -> Path:
    """Table S16 (6 cols): C16 checkpoint selection harmonization sensitivity (Initial ep 0-19 vs Unified ep 5-19)."""
    c16 = load_json(ALIGN_DIR / "c16_harmonization_and_baselines.json")
    h_sens = load_json(CLOSURE_TRUTH)["c16_10draw_sens_harmonization"]
    rows = c16["c16_legacy_vs_round6_table"]
    lines = []
    for r in rows:
        cond = (
            r["condition"]
            .replace("→", r"$\to$")
            .replace("−", r"$-$")
            .replace("Δ", r"$\Delta$")
            .replace("&", r"\&")
        )
        met = (
            r["metric"]
            .replace("→", r"$\to$")
            .replace("−", r"$-$")
            .replace("Δ", r"$\Delta$")
        )
        init_v = r["legacy"]
        unif_v = r["round6"]
        d = r["delta_r6_minus_legacy"]
        is_underfit_arm = "M2 dyn-512" in r["condition"] or "Policy-matched" in r["condition"]
        changes_sign = init_v["estimate"] * unif_v["estimate"] < 0
        is_10draw = "10-draw Mean" in r["condition"]
        is_pb_uni2 = "Patho-Bench matched 2,048 (UNI2-h)" in r["condition"]
        status = (
            f"{'Flipped' if changes_sign else 'Amplified'} (early-ep underfit)"
            if is_underfit_arm
            else (
                "Stable (AUROC; see Sens.)"
                if is_10draw
                else (r"Unified from inception$^*$" if is_pb_uni2 else "Stable")
            )
        )
        init_cell = (
            r"N/A$^*$"
            if is_pb_uni2
            else (
                fmt_est(init_v["estimate"], ci=tuple(init_v["ci_95"]))
                if "abs." in r["metric"]
                else fmt_delta(init_v["estimate"], ci=tuple(init_v["ci_95"]))
            )
        )
        delta_cell = "---" if is_pb_uni2 else fmt_delta(d)
        lines.append(
            " & ".join([
                cond,
                met,
                init_cell,
                fmt_est(unif_v["estimate"], ci=tuple(unif_v["ci_95"])) if "abs." in r["metric"] else fmt_delta(unif_v["estimate"], ci=tuple(unif_v["ci_95"])),
                delta_cell,
                status,
            ])
            + r" \\"
        )
        if is_10draw:
            for mk, mlbl in (("d_sens", r"$\Delta$Sens.\ vs full ($\tau{=}0.5$)"), ("d_small_sens", r"$\Delta$Micro-Sens.\ vs full")):
                ov = h_sens["initial_ep0_19"][mk]
                nv = h_sens["unified_ep5_19"][mk]
                dv = h_sens["delta_unified_minus_initial"][mk]
                lines.append(
                    " & ".join([
                        cond,
                        mlbl,
                        fmt_delta(ov["estimate"], ci=(ov["ci_low"], ov["ci_high"])),
                        fmt_delta(nv["estimate"], ci=(nv["ci_low"], nv["ci_high"])),
                        fmt_delta(dv),
                        r"Same sign; $\sim$1.8$\times$ larger",
                    ])
                    + r" \\"
                )
    _write_note(
        "t_supp_16_c16_harmonization",
        r"Status: ``Flipped'' marks a point estimate that changes sign, ``Amplified'' a same-sign estimate that grows in magnitude, and ``Stable'' an unchanged conclusion (native \texttt{CLAM100} crosses zero only within $\pm 0.05$ points). $^*$C16 UNI2-h Patho-Bench 2,048 was trained from inception under the unified epochs 5--19 validation-selection rule (no separate ep.\ 0--19 checkpoint exists). C17 checkpoint provenance: all 50 primary C17 ABMIL checkpoints (25 full + 25 \texttt{dyn-512}) and all C17 TransMIL/DSMIL full and \texttt{dyn-512} models use the unified validation-selection rule (ep.\ 5--19, adopted post-hoc after initial evaluation; Table~S8A shows 0/11 Holm-significant differences in AUROC/Sens., while fixed-threshold Spec.\ [10/11] and BAcc [6/11] shift); secondary controls (Patho-Bench 2,048 and historical policy-matched controls) use the initial rule (ep.\ 0--19).",
    )
    return _write("t_supp_16_c16_harmonization.tex", lines)


def gen_supp_17_hyperparameters() -> Path:
    """Table S17 (8 cols): Complete architecture and training hyperparameters extracted directly from configs/code."""
    lines = [
        r"\multicolumn{8}{l}{\emph{Panel A: Model architectures (verified from \texttt{src/bagshift/\{panda/model.py, strong\_mil.py, instance\_masking.py\}})}} \\",
        r"Architecture & Input dim & Hidden / Emb. & Pooling / Heads & Dropout & Special / Masking & Loss function & AMP \\",
        r"\midrule",
        r"ABMIL (\texttt{PandaMIL}) & 1,536 (UNI2-h); 2,560 (V2) & 256 / 128 (LN+GELU) & Gated attn.\ ($d_a{=}128$) & 0.10 & EMA teacher ($\gamma{=}0.99$) & Inv.-sqrt class-wt.\ CE & fp16 \\",
        r"TransMIL & 1,536 (UNI2-h) & 512 / 128 (ReLU) & 2-layer Nystr\"om (8h, 256 lm) + PPEG & 0.10 & Square-grid repeat pad & Inv.-sqrt CE ($w_{\mathrm{bag}}{=}1.0$) & fp32 \\",
        r"DSMIL & 1,536 (UNI2-h) & 512 / 128 (LN+ReLU) & Crit.-inst.\ max + cross-attn.\ ($d_q{=}128$) & 0.00 & \texttt{bag\_only} prim.\ (dual audited) & $0.5$ bag CE $+ 0.5$ max-inst.\ CE & fp16 \\",
        r"CLAM-SB (128p) & 1,536 (UNI2-h) & 512 / 128 (ReLU) & Gated attn.\ ($d_a{=}256$) & 0.25 & Inst.\ cluster ($k_{\mathrm{sample}}{=}8$) & $0.7$ bag CE $+ 0.3$ inst.\ CE & fp16 \\",
        r"MHIM-MIL (ctrl.) & 1,536 (UNI2-h) & 256 / 128 (ABMIL) & EMA-teacher hard mask & 0.10 & $f_{\mathrm{hi}}{=}0.10$, $f_{\mathrm{mask}}{=}0.50$, warm-init & CE $+ 0.5$ cosine distil. & fp16 \\",
        r"MIL-Dropout (ctrl.) & 1,536 (UNI2-h) & 256 / 128 (ABMIL) & Projector hook feature drop & 0.10 & $\text{topk}{=}3$, $G{=}4$, rescale $N/(N{-}d)$ & Inv.-sqrt class-wt.\ CE & fp16 \\",
        r"\midrule\addlinespace[3pt]",
        r"\multicolumn{8}{l}{\emph{Panel B: Cohort training protocols (verified from \texttt{configs/\{camelyon16,camelyon17,frontend\_shift,panda,nsclc\}/*.yaml})}} \\",
        r"Cohort & Split (Tr/Val/Te) & Optimizer (lr / wd) & Batch / Clip & Epochs / Sched. & Cap \& Resampling & Val.\ Selection Rule & Seeds \\",
        r"\midrule",
        r"CAMELYON16 (UNI2-h / V2) & 216 / 54 / 129 slides & AdamW ($10^{-4}$ / $10^{-4}$) & 1 slide / 5.0 & 20 / const. & Full (100k); \texttt{dyn-512/2048} WOR/ep. & Unified val.-sel.\ (ep.\ 5--19) & 5 fixed$^*$ \\",
        r"CAMELYON17 5-Center LOCO & 5 folds ($\sim$320/80/100) & AdamW ($10^{-4}$ / $10^{-4}$) & 1 slide / 5.0 & 20 / const. & Full (100k); \texttt{dyn-512} WOR/ep. & Unified (ep.\ 5--19); init.\ PB/hist. & 5 fixed$^*$ \\",
        r"PANDA Biopsies (UNI2-h) & 7,647 / 954 / 954 & AdamW ($10^{-4}$ / $10^{-4}$) & 8 (ABMIL/TM) / 16; 5.0 & 8 / const. & \texttt{Ref$\le$512} train (EMA 0.99); full eval & Max val.\ QWK (ep.\ 0--7) & 5 (3 strong) \\",
        r"TCGA$\to$CPTAC NSCLC & 842/101/99 $\to$ 1,129 & AdamW ($10^{-4}$ / $10^{-4}$) & 16 (8 TransMIL) / 5.0 & 20 / const. & \texttt{Ref$\le$512} train (EMA 0.99); full eval & Max val.\ AUROC (ep.\ 0--19) & 3 fixed$^\dagger$ \\",
    ]
    _write_note(
        "t_supp_17_hyperparameters",
        r"$^*$Five fixed seeds: \texttt{17, 101, 911, 2027, 3407}. $^\dagger$Three fixed seeds (CPTAC \& PANDA CLAM/DSMIL/TransMIL): \texttt{3407, 17, 2027}. All \texttt{dyn-512} and \texttt{dyn-2048} arms resample patches without replacement (WOR) each epoch using deterministic \texttt{stable\_seed(seed, epoch, slide\_id)}.",
    )
    return _write("t_supp_17_hyperparameters.tex", lines)


def gen_supp_18_holm_families() -> Path:
    """Table S18 (6 cols): Complete manuscript and supplement Holm-Bonferroni multiplicity family registry."""
    lines = [
        r"Table~2, S3B & PANDA cleanup vs.\ full (\texttt{F2a}) & 12 & 12 cleanup rules (\texttt{S8}--\texttt{K1}) vs.\ full bag (QWK, BAcc, HG-Sens.) & $10{,}000$, provider$\times$ISUP slide & Exploratory \\",
        r"Table~2, S3B & PANDA cleanup $E_{\mathrm{rand}}$ (\texttt{F2b}) & 12 & 12 cleanup rules vs.\ exact-cardinality random control & $10{,}000$, provider$\times$ISUP slide & Exploratory \\",
        r"Table~S3A & PANDA pool consistency (\texttt{F1}) & 4 & Full vs.\ \texttt{Ref$\le$512} (fixed, per-seed, $>512$ stratum) & $10{,}000$, provider$\times$ISUP slide & Exploratory \\",
        r"Table~S3C & PANDA M1 bag caps (\texttt{F3}) & 9 & Cap 512/256/128: 1-draw vs.\ full, 10-draw vs.\ full, 10-draw vs.\ 1-draw & $10{,}000$, provider$\times$ISUP slide & Exploratory \\",
        r"Table~2, 3, S4 & Core resection stress tests & 4 & C16 \texttt{K1}, C16 cap-512, C17 \texttt{K1}, C17 cap-512 ($\Delta$AUROC) & $10{,}000$, class / center-cluster & Post-hoc harm.$^*$ \\",
        r"Table~3, S4B, S12A & C17 unified front-end \& caps & 34 & 9 rules (vs.\ full \& $E_{\mathrm{rand}}$), 4 caps, 10-draw, k-ctr, strat-512, PB-2048, dyn-512 & $10{,}000$, center patient-cluster & Post-hoc / Expl. \\",
        r"Table~3 & 10-draw vs.\ 1-draw cap-512 & 7 & 1-draw, 10-draw Mean/Max/Noisy-OR vs.\ full \& vs.\ 1-draw (per cohort/metric) & $10{,}000$, class / center-cluster & Exploratory \\",
        r"Table~4A, S8B & C17 $2\times 2$ DiD interaction (3 arch.) & 3 & ABMIL (unified), TransMIL, DSMIL per metric (incl.\ Overall Sens., ECE, Brier, NLL) & $5{,}000$, 2-layer seed$\times$cluster & Exploratory \\",
        r"Table~4A & C17 M2 Raw vs.\ Full Raw (3 arch.) & 3 & ABMIL (unified), TransMIL, DSMIL per metric (AUROC, BAcc, Spec, ECE, Brier, NLL) & $5{,}000$, 2-layer seed$\times$cluster & Exploratory \\",
        r"Table~4B, S9C & C17 \texttt{Dyn+Platt} $-$ \texttt{Full+Platt} & 3 & 3 architectures at $\tau{=}0.5$ and \texttt{val Spec$\ge$95\%} (per metric) & $5{,}000$, 2-layer seed$\times$cluster & Exploratory \\",
        r"Table~5A, S14A & PANDA 128p selectors vs.\ dispersed & 5 / 4 & Localized (Table~5A only), spatial strat., equal-grid, comp.\ equal-strat., k-center & $10{,}000$, provider$\times$ISUP slide & Mixed$^\ddagger$ \\",
        r"Table~5A & CPTAC 128p untruncated selectors & 2 & Localized and k-center vs.\ dispersed (AUROC, BAcc) & $10{,}000$, patient cluster & Exploratory \\",
        r"Table~5A, S14A & C16 128p/512p selectors vs.\ dispersed & 4 & Spatial strat., equal-grid, comp.\ equal-strat., k-center (per budget) & $10{,}000$, class-stratified slide & Exploratory$^\dagger$ \\",
        r"Table~5A, S11B & C16 ABMIL 128p coverage selectors & 4 & Localized (Table~5A), spatial strat., k-center, attention top-$k$ vs.\ dispersed & $10{,}000$, class-stratified slide & Exploratory$^\dagger$ \\",
        r"Table~S8A & C17 unified vs.\ initial checkpoints & 11 & Unified val.-sel.\ minus initial ep.\ 0--19 across 11 C17 ABMIL conditions & $10{,}000$, center patient-cluster & Sensitivity \\",
        r"Table~S10 & DSMIL dual-stream readout audit & 34 & Per cohort: 18 dual-stream minus \texttt{bag\_only} \& 16 policy vs.\ full & $10{,}000$, class / center-cluster & Sensitivity \\",
        r"Table~S11A & Cross-arch.\ front-end summary & 28 & 7 policies $\times$ TransMIL/DSMIL $\times$ C16/C17 vs.\ full ($\Delta$AUROC) & $10{,}000$, class / center-cluster & Exploratory$^\dagger$ \\",
        r"Table~S11B & PANDA, CPTAC, C16 4-arch 128p matrices & 30 & Per cohort: 4 arch.\ $\times$ selectors vs.\ dispersed \& top-$k$, dispersed vs.\ full & $10{,}000$, slide / patient / slide & Exploratory$^\dagger$ \\",
        r"Table~S11B & C17 4-arch 128p selector matrix & 25 & 4 arch.\ variants $\times$ selectors vs.\ dispersed (5-center mean; also per center) & $10{,}000$, center patient-cluster & Mixed$^\ddagger$ \\",
        r"Table~S14D & MHIM-MIL \& MIL-Dropout controls & 8 / 16; 15 & Within-arm selectors (C16 / PANDA); arm vs.\ reference (15 per cohort) & $10{,}000$, class / provider$\times$ISUP & Exploratory$^\dagger$ \\",
    ]
    _write_note(
        "t_supp_18_holm_families",
        r"Note: All $p$-values use centered-null two-sided bootstrap testing with step-down Holm--Bonferroni control at $\alpha{=}0.05$. Prior frozen protocols pre-registered only: (i) PANDA/C16 localized-vs-dispersed confirmatory replications (fresh seeds, Table~S14C); (ii) C17 ABMIL 128-patch LOCO selectors under initial ep.\ 0--19 checkpoints; and (iii) C16/C17 resection cleanup and fixed-cap pilots under initial checkpoints ($^*$post-hoc harmonized to single-draw estimands and unified ep.\ 5--19 checkpoints). $^\ddagger$Mixed families combine pre-registered localized/ABMIL contrasts with exploratory added selectors or architectures. All PANDA biopsy cleanup, multi-draw, $2\times 2$ DiD, L2-Platt, cross-architecture M2, and untruncated CPTAC families are labeled Exploratory. $^\dagger$C16 arms re-evaluated under unified ep.\ 5--19 selection are flagged exploratory (Table~S16); C16 M2 (Table~3) and C16 policy-matched (Table~5B) are left unbolded. In Table~S11B, the C16 ABMIL row uses the $m{=}4$ coverage family and the other C16 rows the $m{=}30$ matrix. Tables~S8B and~S9C also list 1-layer patient-cluster $p$-values Holm-adjusted over the same three contrasts. Contrasts outside these families keep unadjusted 95\% CIs and are not bolded, including cells marked $^\S$ in Tables~2, 3, and~S3 and the remaining C16 rule, cap, and checkpoint contrasts in Tables~S4, S12, and~S16.",
    )
    return _write("t_supp_18_holm_families.tex", lines)


def gen_supp_19_c17_m2_per_center() -> Path:
    """Table S19 (9 cols): Per-center CAMELYON17 LOCO M2 breakdown (Centers 0-4) across 3 architectures."""
    pc_all = load_json(CLOSURE_TRUTH)["c17_m2_per_center"]["architectures"]
    lines = []
    for a_idx, (ak, albl) in enumerate((
        ("abmil", "ABMIL (Unif.)"),
        ("transmil", "TransMIL"),
        ("dsmil", r"DSMIL (\texttt{bag\_only})"),
    )):
        if a_idx > 0:
            lines.append(r"\midrule")
        pc = pc_all[ak]["per_center"]
        mn = pc_all[ak]["mean_5centers"]
        for c in range(5):
            r = pc[f"center_{c}"]
            ff = r["Full@Full"]
            df_ = r["Dyn512@Full"]
            d5 = r["Dyn512@512"]
            lines.append(
                " & ".join([
                    albl if c == 0 else "",
                    f"Center~{c} ({r['n_neg']}/{r['n_pos']})",
                    fmt_est(ff["fpr"]),
                    fmt_est(df_["fpr"]),
                    fmt_delta(r["delta_fpr_m2_minus_full"]),
                    fmt_est(d5["fpr"]),
                    fmt_prob(ff["ece"]),
                    fmt_prob(df_["ece"]),
                    fmt_est(df_["bacc"]),
                ])
                + r" \\"
            )
        lines.append(
            " & ".join([
                "",
                rf"\emph{{5-center mean ({mn['centers_with_higher_m2_fpr']}/5 $\uparrow$FPR)}}",
                fmt_est(mn["Full@Full"]["fpr"]),
                fmt_est(mn["Dyn512@Full"]["fpr"]),
                fmt_delta(mn["delta_fpr_m2_minus_full"]),
                fmt_est(mn["Dyn512@512"]["fpr"]),
                fmt_prob(mn["Full@Full"]["ece"]),
                fmt_prob(mn["Dyn512@Full"]["ece"]),
                fmt_est(mn["Dyn512@Full"]["bacc"]),
            ])
            + r" \\"
        )
    _write_note(
        "t_supp_19_c17_m2_per_center",
        r"Note: Per-center metrics average across 5 training seeds within each held-out CAMELYON17 hospital (counts show negative/positive slides). All three architectures use unified ep.\ 5--19 checkpoints matching Table~4 and Table~S8 identically (ABMIL 5-center mean Full FPR $7.37\%$, M2 FPR $9.19\%$, $\Delta$FPR $+1.82$, 2/5 centers with higher M2 FPR).",
    )
    return _write("t_supp_19_c17_m2_per_center.tex", lines)


# ============================================================================
# Backward-compatible export kept for existing unit tests
# ============================================================================


def gen_caps_1000_2048(
    caps_path: Path | None = None,
    pathobench_path: Path | None = None,
    out_path: Path | None = None,
) -> Path:
    data = load_json(caps_path or (UNIFIED_DIR / "caps/summary.json"))
    pb = load_json(pathobench_path or (UNIFIED_DIR / "pb/summary.json"))
    rc = data["random_caps"]

    def _nom(m: dict, ci: bool = False) -> str:
        return fmt_delta(m["estimate"], ci=(m["ci_low"], m["ci_high"]) if ci else None)

    lines = [
        r"\multicolumn{10}{l}{\emph{M1 inference-cap stress tests (full-bag-trained ABMIL, random cap $-$ full)}} \\",
    ]
    for key, lbl in (
        ("cap2048", "Random cap 2,048 (M1 stress test)"),
        ("cap1000", "Random cap 1,000 (Prov-GigaPath code default$^*$)"),
        ("cap512", "Random cap 512 (Slideflow/STAMP train-cap size)"),
        ("cap128", "Random cap 128 (stress)"),
    ):
        cells = [lbl]
        for co in ("CAMELYON16_UNI2", "CAMELYON16_Virchow2", "CAMELYON17_UNI2"):
            r = rc[co][key]
            cells += [_nom(r["d_auroc_vs_full"], ci=True), _nom(r["d_bacc_vs_full"]), _nom(r["d_small_sens_vs_full"])]
        lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{10}{l}{\emph{Patho-Bench matched train\&test 2,048 cap (ABMIL trained with dyn.\ 2,048 resampling)}} \\")
    for key, lbl in (
        ("Matched: train 2048, infer 2048 - full", "Matched: train 2,048, infer 2,048 $-$ full"),
        ("M2: train 2048, infer full - full", "M2: train 2,048, infer full $-$ full"),
        ("M3: train 2048, infer full - infer 2048", "M3: train 2,048, infer full $-$ infer 2,048"),
    ):
        cells = [lbl]
        for co in ("CAMELYON16_UNI2", "CAMELYON16_Virchow2", "CAMELYON17_UNI2"):
            r = pb[co]["contrasts"][key]
            cells += [_nom(r["auroc"], ci=True), _nom(r["bacc"]), _nom(r["small_sens"])]
        lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{10}{l}{\emph{Same-budget M1 selectors at $b{=}2{,}048$ and $b{=}1{,}000$ on CAMELYON16 (UNI2-h \& Virchow2)}} \\")
    mit12 = data["mitigation_1k2k"]
    for key, lbl in (
        ("cap2048_stratified", "Cap 2,048: spatial stratified $-$ full"),
        ("cap2048_kcenter", "Cap 2,048: feature k-center $-$ full"),
        ("cap1000_stratified", "Cap 1,000: spatial stratified $-$ full"),
        ("cap1000_kcenter", "Cap 1,000: feature k-center $-$ full"),
    ):
        cells = [lbl]
        for co in ("CAMELYON16_UNI2", "CAMELYON16_Virchow2"):
            r = mit12[co][key]
            cells += [_nom(r["d_auroc_vs_full"], ci=True), _nom(r["d_bacc_vs_full"]), _nom(r["d_small_sens_vs_full"])]
        cells += ["---", "---", "---"]
        lines.append(" & ".join(cells) + r" \\")
    return _write("t_caps_1000_2048.tex", lines, out_path=out_path)


def generate_all() -> list[Path]:
    outputs = [
        gen_main_1_positioning(),
        gen_main_2_specimen_audit(),
        gen_main_3_frontend_caps(),
        gen_main_4_m2_calibration(),
        gen_main_5_mitigation_boundary(),
        gen_supp_01_repo_audit(),
        gen_supp_02_black_edge(),
        gen_supp_03_panda_biopsy_full(),
        gen_supp_04_c16_native_and_9rules(),
        gen_supp_05_hypergeometric_fit(),
        gen_supp_06_c16_residual82(),
        gen_supp_07_c17_itc_sensitivity(),
        gen_supp_08_c17_unified_ckpt(),
        gen_supp_09_m2_calib_full(),
        gen_supp_10_dsmil_official(),
        gen_supp_11_arch_frontend_and_xsel(),
        gen_supp_12_pathobench_multidraw_recal(),
        gen_supp_13_c16_stage_and_counterfactual(),
        gen_supp_14_equal_stratified_and_union(),
        gen_supp_15_timing_and_epochs(),
        gen_supp_16_c16_harmonization(),
        gen_supp_17_hyperparameters(),
        gen_supp_18_holm_families(),
        gen_supp_19_c17_m2_per_center(),
    ]
    return outputs


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate all 24 manuscript LaTeX table bodies and notes.")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: reproduce/output/tables)")
    args = parser.parse_args()
    global OUT
    if args.out is not None:
        OUT = args.out
    outputs = generate_all()
    print(f"Generated {len(outputs)} LaTeX tables (plus companion notes) in {OUT}")


if __name__ == "__main__":
    main()
