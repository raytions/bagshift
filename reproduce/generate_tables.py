"""Generate all programmatic LaTeX table bodies for the MedIA manuscript and supplement.

Reads directly from frozen experiment JSON/CSV truth files (zero hand-typed numbers for data
tables) and writes 5 main tables (t_main_*.tex), 19 supplement tables (t_supp_*.tex), and
companion *_note.tex footnotes into reproduce/output/tables/ (or --out).

Enforced conventions:
- Significance bolding strictly reserved for Holm-Bonferroni p_holm < 0.05 (paired case/cluster
  bootstrap), never nominal CIs or emphasis. Cross-architecture M2 / calibration comparisons on C17
  need p_holm < 0.05 in both the two-layer seed x patient-cluster bootstrap and the seed-level paired
  t-test (df = 4); a circle marks cells that pass only the bootstrap.
- Rows that depend on the post-hoc checkpoint-selection rule on C16 carry a dagger; the exploratory
  M2 and policy-matched rows are left unbolded.
- Unified units: AUROC / QWK / BAcc / Sens / Spec / Small / Micro on x100 percentage-point
  scale (2 decimals); Brier / ECE on [0, 1] and NLL in nats to 4 decimals; timing in ms or s.
- Zero signed-zero formatting (-0.00 / +0.00) and zero internal workflow terminology.
"""
from __future__ import annotations

import csv
import gzip
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from bagshift.stats import holm_bonferroni
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reproduce/results"
UNIFIED_DIR = RESULTS / "round6"
AUDIT_DIR = RESULTS / "plan_a"
ALIGN_DIR = AUDIT_DIR / "revision_t1t2"
CONSOLIDATED_TRUTH = AUDIT_DIR / "revision_r2/r2_revision_truth.json"
HIER_TRUTH = AUDIT_DIR / "revision_truth/hierarchical_m2_bootstrap.json"
HYPERGEO_DIAG = AUDIT_DIR / "revision_truth/hypergeometric_diagnostics_and_baselines.json"
CLOSURE_TRUTH = AUDIT_DIR / "revision_truth/closure_derived_stats.json"
SUPP_DIAG = AUDIT_DIR / "revision_truth/supplementary_diagnostics.json"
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


# 6.1 TeX pt, the smallest size inside table bodies: at least 6 PDF points even where microtype narrows it.
CI_FONT = r"\fontsize{6.1}{7}\selectfont "


def stack_cells(top: str, *lower: str, align: str = "r") -> str:
    """Cell of several lines; every line after the first is in the interval font."""
    return f"\\begin{{tabular}}[c]{{@{{}}{align}@{{}}}}{top}" + "".join(f"\\\\[-1.5pt]{{{CI_FONT}{x}}}" for x in lower) + r"\end{tabular}"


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
        return f"${core}$ {{{CI_FONT}[${lo_s}$, ${hi_s}$]}}"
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
        return f"${core}$ {{{CI_FONT}[${ci[0]:.{decimals}f}$, ${ci[1]:.{decimals}f}$]}}"
    return f"${core}$"


def fmt_delta_stacked_ci(
    val: float,
    ci: tuple[float, float],
    p_holm: float | None = None,
    sig_holm: bool | None = None,
    decimals: int = 2,
) -> str:
    """Format signed delta with its 95% CI stacked below."""
    is_sig = False
    if sig_holm is not None:
        is_sig = bool(sig_holm)
    elif p_holm is not None and not math.isnan(p_holm):
        is_sig = p_holm < 0.05
    num = fmt_signed(val, decimals)
    core = f"\\mathbf{{{num}}}" if is_sig else num
    return stack_cells(f"${core}$", f"[${fmt_signed(ci[0], decimals)}$, ${fmt_signed(ci[1], decimals)}$]")


def fmt_est_stacked_ci(val: float, ci: tuple[float, float], decimals: int = 2) -> str:
    return stack_cells(f"${val:.{decimals}f}$", f"[${ci[0]:.{decimals}f}$, ${ci[1]:.{decimals}f}$]")


def seed_t_holm(blocks: dict[str, dict[str, Any]]) -> dict[str, float]:
    """Paired t-test over the five training seeds (df = 4), Holm-adjusted over the given architectures."""
    p = [stats.ttest_1samp(list(b["per_seed_values"].values()), 0.0).pvalue for b in blocks.values()]
    return dict(zip(blocks, map(float, holm_bonferroni(p))))


def fmt_delta_two_tests(val: float, p_boot: float, p_seed: float, decimals: int = 2, ci: list[float] | None = None) -> str:
    """Bold when the two-layer bootstrap and the seed-level t-test both pass Holm; a circle when only the bootstrap does."""
    num = fmt_signed(val, decimals)
    core = f"$\\mathbf{{{num}}}$" if p_boot < 0.05 and p_seed < 0.05 else f"${num}$"
    if p_boot < 0.05 <= p_seed:
        core += r"$^\circ$"
    return core if ci is None else stack_cells(core, f"[${fmt_signed(ci[0], decimals)}$, ${fmt_signed(ci[1], decimals)}$]")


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


def platt_wins(raw: dict[str, float], platt: dict[str, float]) -> dict[str, bool]:
    """Metrics on which L2-Platt beats Raw; ``brier4`` compares at the printed four decimals."""
    won = {k: platt[k] < raw[k] - 1e-9 for k in ("brier", "ece", "nll")}
    won["bacc"] = platt["bacc"] > raw["bacc"] + 1e-9
    won["brier4"] = round(platt["brier"], 4) < round(raw["brier"], 4)
    won["all4"] = won["bacc"] and won["brier4"] and won["ece"] and won["nll"]
    return won


def platt_settings(settings: tuple[tuple[str, str, str], ...]) -> list[tuple[dict[str, float], dict[str, float]]]:
    """(raw, L2-Platt) metrics of each setting; C17 ABMIL uses the unified checkpoints."""
    cb = load_json(AUDIT_DIR / "m2_calibration/summary.json")["calibration_benchmark"]
    c17_abmil = load_json(ALIGN_DIR / "c17_unified_r6_full_alignment.json")["table4_and_s9_and_fig4b"]["c17_abmil_calibration_benchmark"]
    out = []
    for cohort, arch, regime in settings:
        src = c17_abmil if (cohort, arch) == ("CAMELYON17", "abmil") else cb[cohort]
        methods = src[f"{arch}__{regime}"]["methods"]
        out.append(tuple({k: float(methods[m][k]) for k in ("bacc", "small_sens", "brier", "ece", "nll")} for m in ("raw", "platt")))
    return out


def platt_improvement_counts(settings: tuple[tuple[str, str, str], ...] = SHIFTED_SETTINGS) -> dict[str, int]:
    """Count the settings where L2-Platt beats Raw."""
    counts: dict[str, int] = defaultdict(int)
    for raw, platt in platt_settings(settings):
        for k, v in platt_wins(raw, platt).items():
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
    return f"${p:.3f}$" if p < 0.1 else f"${p:.2f}$"


def fmt_mean_sd(pair: list[float], signed: bool = False, bold: bool = False) -> str:
    val = fmt_signed(pair[0], 2) if signed else f"{pair[0]:.2f}"
    inner = f"{val}\\pm{pair[1]:.2f}"
    return f"$\\mathbf{{{inner}}}$" if bold else f"${inner}$"


def mean_sd(values: list[float]) -> list[float]:
    return [statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0]


def _contrast_map(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {r["id"]: r for r in rows}


def row(*cells: str) -> str:
    return " & ".join(cells) + r" \\"


def panel(title: str, spec: str, header: str | list[str], rows: list[str], last: bool = False) -> list[str]:
    """One full-width panel with its own columns, so that wide tables keep the \\scriptsize body font.

    The title sits in a zero-width box: a wide spanning cell would stretch the last column.
    ``P{width}`` in the spec is a wrapping, ragged-right text column.
    """
    n = sum(c in "lcr" for c in re.sub(r"P\{.*?\}", "l", spec))
    if "P{" in spec:  # multi-line rows need a gap to stay apart
        rows = [x for r in rows for x in (r, r"\addlinespace[2pt]")][:-1]
    spec = re.sub(r"P(\{.*?\})", r">{\\raggedright\\arraybackslash}p\1", spec)
    return [
        rf"\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}{spec}@{{}}}}",
        r"\toprule",
        rf"\multicolumn{{{n}}}{{@{{}}l@{{}}}}{{\makebox[0pt][l]{{\parbox[t]{{\textwidth}}{{\raggedright\emph{{{title}}}}}}}}} \\",
        *([header] if isinstance(header, str) else header),
        r"\midrule",
        *rows,
        *([r"\bottomrule"] if last else []),
        r"\end{tabular*}\par\vspace{3pt}",
    ]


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
        r"\method{} (this work) & Paired front-end \& theory audit & Resection/biopsy rules, caps, M2 calib. & \begin{tabular}[c]{@{}l@{}}Yes (inference);\\$2{\times}2$ for training\end{tabular} & Yes \\",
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
    geometry = load_json(AUDIT_DIR / "panda_frontend/slide_geometry.json")
    c16_mm2 = geometry["camelyon16_test_129_comparison"]["area_mm2"]["median"]
    panda_mm2 = geometry["panda_test_954"]["overall"]["area_mm2_nom"]["median"]

    lines = [
        r"\multicolumn{8}{l}{\emph{Panel A: Audit of 19 public WSI toolkits (6 general tissue-segmentation pipelines; details in Table~S1)}} \\",
        r"\multicolumn{8}{l}{\quad Frag.\ drop: 6/6 default ($\sim$0.0003--6.55\,mm$^2$; five independent code bases, ACMIL reuses CLAM); Keep-$K$: 0/6 (manual); Empty fallback: 0/6.} \\",
        r"\multicolumn{8}{l}{\quad Dyn.\ train cap 512 / full test: default (Slideflow, STAMP); Matched 2,048: present (Patho-Bench).} \\",
        r"\midrule",
        rf"\multicolumn{{8}}{{l}}{{\emph{{Panel B: Resection (C16, med.\ {c16_mm2:.1f}\,mm$^2$, $n{{=}}129$) vs.\ biopsy (PANDA, med.\ {panda_mm2:.1f}\,mm$^2$, $n{{=}}954$; $\Delta$ vs.\ full)}}}} \\",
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
    # A050 on PANDA and S32 on C16: the same physical floor on the two patch grids (kept % from p0.csv)
    p0_kept = _c16_p0_kept_pct()
    c16_s32 = p0["S32-full"]["auroc"]["estimate"]
    lines.append(
        panda_row(
            r"\texttt{A050} ($>$0.50\,mm$^2$) / \texttt{S32} (C16, $\ge$32p)",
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
    # CLAM100_pixel (20x CLAM default without unit conversion; never run on the C16 resections)
    lines.append(
        panda_row(
            stack_cells(
                r"\texttt{CLAM100\_pixel} ($>$6.55\,mm$^2$, $\ge$401p)",
                r"unconverted 20$\times$ pixel threshold; not run on C16",
                align="l",
            ),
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
        rf"\multicolumn{{8}}{{l}}{{\quad \texttt{{CLAM100\_phys}} {ht_phys['overall']['ht_empty_rate_pct']:.2f}\% [{cp_p[0]:.2f}, {cp_p[1]:.2f}\%] ({ht_phys['radboud_to_karolinska_skew']:.2f}$\times$ R/K); \texttt{{CLAM100\_pixel}} {ht_pix['overall']['ht_empty_rate_pct']:.2f}\% [{cp_x[0]:.2f}, {cp_x[1]:.2f}\%]; \texttt{{A050}} {ht_a050['overall']['ht_empty_rate_pct']:.2f}\% [{cp_a[0]:.2f}, {cp_a[1]:.2f}\%].}} \\"
    )
    lines.append(
        rf"\multicolumn{{8}}{{l}}{{\quad \emph{{Scorable subset QWK (vs.\ full):}} \texttt{{CLAM100\_phys}} ($n{{=}}{s_phys['n_surviving']}$): ${s_phys['rule_qwk']:.2f}$ vs.\ ${s_phys['full_qwk']:.2f}$ (${fmt_signed(s_phys['delta_qwk'])}$); \texttt{{pixel}} ($n{{=}}{s_pix['n_surviving']}$): ${s_pix['rule_qwk']:.2f}$ vs.\ ${s_pix['full_qwk']:.2f}$ (${fmt_signed(s_pix['delta_qwk'])}$); med.\ Jacc.\ ${jacc_med:.3f}$.}} \\"
    )
    return _write("t_main_2_specimen_audit.tex", lines)


def gen_main_3_frontend_caps() -> Path:
    """Table 3 (11 cols): Unified front-end cleanup, Patho-Bench 2048, M1 cap-512, 10-draw & M2 across C16 & C17 LOCO.

    The C16 M2 row is exploratory (dagger, unbolded); the C16 10-draw Mean row also carries the dagger because its
    size depends on the checkpoint rule. Both + val. Spec>=95% sub-rows note their Full @ val. Spec>=95% denominator.
    """
    core = load_json(UNIFIED_DIR / "core.json")["records"]
    p0 = load_json(UNIFIED_DIR / "p0_single_draw/summary.json")
    p0_v2 = load_json(UNIFIED_DIR / "p0_virchow2_single_draw/summary.json")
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
    c6 = load_json(CONSOLIDATED_TRUTH)["C006_10draw_cross_arch_subgroups"]
    c6_16 = c6["CAMELYON16"]["abmil"]["contrasts"]
    c6_17 = c6["CAMELYON17"]["abmil_unified_r6"]["contrasts"]

    def _c6_cells(contrasts: dict[str, Any], key: str) -> list[str]:
        """AUROC / BAcc / Sens / Small cells from the seven-contrast 10-draw vs. 1-draw family (Table S18)."""
        return [fmt_delta(contrasts[m][key]["delta"], p_holm=contrasts[m][key]["p_holm"]) for m in ("auroc", "bacc", "sens", "small_sens")]

    mv2 = mdk["CAMELYON16_Virchow2"]["cap512_random_1draw"]
    lines.append(
        " & ".join([
            r"M1 cap-512 (1 draw, $\tau{=}0.5$)",
            *_c6_cells(c6_16, "cap512_1draw_vs_full"),
            _unadj(mv2["d_auroc_vs_full"]["estimate"]), _unadj(mv2["d_small_sens_vs_full"]["estimate"]),
            *_c17_d4("m1_cap512_1draw"),
        ])
        + r" \\"
    )
    dv2 = da["CAMELYON16_Virchow2"]["mean"]
    lines.append(
        " & ".join([
            r"M1 cap-512 (10-draw Mean, $\tau{=}0.5$; C16$^\dagger$)",
            *_c6_cells(c6_16, "cap512_10draw_mean_vs_full"),
            _unadj(dv2["d_auroc"]["estimate"]), _unadj(dv2["d_small_sens"]["estimate"]),
            *_c17_d4("m1_cap512_10draw_mean"),
        ])
        + r" \\"
    )
    lines.append(
        " & ".join([
            r"\quad $\Delta$ vs.\ 1-draw cap-512",
            *_c6_cells(c6_16, "cap512_10draw_mean_vs_1draw"),
            "---", "---",
            *_c6_cells(c6_17, "cap512_10draw_mean_vs_1draw"),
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
    xv2 = da["CAMELYON16_Virchow2"]["max"]
    lines.append(
        " & ".join([
            r"M1 cap-512 (10-draw Max, $\tau{=}0.5$)",
            *_c6_cells(c6_16, "cap512_10draw_max_vs_full"),
            _unadj(xv2["d_auroc"]["estimate"]), _unadj(xv2["d_small_sens"]["estimate"]),
            *_c17_d4("m1_cap512_10draw_max"),
        ])
        + r" \\"
    )
    ov2 = da["CAMELYON16_Virchow2"]["noisy_or"]
    lines.append(
        " & ".join([
            r"M1 cap-512 (10-draw Noisy-OR, $\tau{=}0.5$)",
            *_c6_cells(c6_16, "cap512_10draw_or_vs_full"),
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
    harm = load_json(CLOSURE_TRUTH)["c16_10draw_sens_harmonization"]
    sens_by_rule = [fmt_delta(harm[k]["d_sens"]["estimate"]) for k in ("initial_ep0_19", "unified_ep5_19")]
    s16, d16, d17 = r16["spec"]["estimate"], r16["d_spec_vs_full"]["estimate"], r17["spec"]
    _write_note(
        "t_main_3_frontend_caps",
        pathobench_c17_rule_note()
        + rf" $^\dagger$On C16 the size of this effect depends on the checkpoint rule, which was unified after test inspection (Table~S16): the 10-draw Mean $\Delta$Sens.\ is {sens_by_rule[0]} under the initial rule and {sens_by_rule[1]} under the unified rule shown here, and the M2 row is exploratory and left unbolded."
        + r" C16 cells of the four M1 cap-512 random-draw rows and both $\Delta$ vs.\ 1-draw blocks use the seven-contrast 10-draw vs.\ 1-draw families, and C17 cells vs.\ full bag the 34-contrast C17 LOCO family (Table~S18)."
        + r" $^\S$Cell not included in a Holm-adjusted family (unbolded does not imply non-significance; Table~S18). $^\ddagger$Both \texttt{+ val.\ Spec$\ge$95\% threshold} rows report $\Delta$ vs.\ \texttt{Full @ val.\ Spec$\ge$95\%}; "
        + rf"realized test Spec.\ for 10-draw Mean is ${s16:.2f}\%$ on C16 ($\Delta{{=}}{d16:.2f}$) and ${r17['spec_a']:.2f}\%$ on C17 ($\Delta{{=}}{d17['estimate']:.2f}$ [${d17['ci_low']:.2f}$, ${d17['ci_high']:.2f}$] vs.\ full ${r17['spec_b']:.2f}\%$). Exploratory equal-specificity Mean vs.\ Max appears in Table~S12C.",
    )
    return _write("t_main_3_frontend_caps.tex", lines)


def gen_main_4_m2_calibration() -> Path:
    """Table 4 (8 cols): cross-architecture M2 calibration drift, 2x2 DiD, and L2-Platt in ten of the 24 fitted shifted settings.

      - Panel A (cols: Arch | Comparison | AUROC | BAcc | Spec. | Brier | ECE | NLL):
          Full ref., M2 Raw Delta, and 2x2 DiD interaction. Bold needs Holm p < 0.05 in both the two-layer
          bootstrap and the seed-level paired t-test; a circle marks bootstrap-only cells.
      - Panel B (cols: Arch / Regime | Method / Contrast | BAcc | Small | Brier | ECE | NLL | Note):
          C17 M2 blocks (Full+Platt, Dyn+TS, Dyn Raw -> L2-Platt, Dyn - Full) and Raw -> L2-Platt rows for the
          other seven settings, including the three C16 M2 settings. Brackets: two-layer 95% CI of the change.
    """
    hier = load_json(HIER_TRUTH)
    c17_h = hier["camelyon17_three_arch"]
    archs_h = c17_h["architectures"]
    jh = c17_h["joint_3arch_holm"]
    tost = c17_h["dsmil_bacc_tost"]
    configs = hier["l2_platt_vs_raw_audit"]["seven_audited_configs"] | load_json(SUPP_DIAG)["c16_m2_l2_platt"]
    cb = load_json(AUDIT_DIR / "m2_calibration/summary.json")["calibration_benchmark"]
    cb_abmil = load_json(ALIGN_DIR / "c17_unified_r6_full_alignment.json")["table4_and_s9_and_fig4b"]["c17_abmil_calibration_benchmark"]
    arch_rows = (("abmil_unified", "abmil", "ABMIL"), ("transmil", "transmil", "TransMIL"), ("dsmil", "dsmil", "DSMIL"))
    stream = {"abmil_unified": " (Unif.)", "dsmil": r" (\texttt{bag})"}

    def tested(get: Any, family: str, metrics: tuple[tuple[str, int], ...], ak: str) -> list[str]:
        """Signed deltas of one architecture under the two-test bolding rule."""
        out = []
        for m, dec in metrics:
            blocks = {k: get(archs_h[k])[m] for k in archs_h}
            out.append(fmt_delta_two_tests(blocks[ak]["estimate"], jh[family][m][ak]["p_holm_2layer"], seed_t_holm(blocks)[ak], dec))
        return out

    lines = [
        r"\multicolumn{8}{l}{\emph{Panel A: C17 LOCO M2 vs.\ full \& $2\times 2$ DiD (5 seeds; bold: $p_{\mathrm{Holm}}<0.05$ in both tests; $^\circ$two-layer bootstrap only)}} \\",
        r"Architecture & Comparison & AUROC & BAcc & Spec. & Brier & ECE & NLL \\",
        r"\midrule",
    ]
    cols_a = (("auroc", 2), ("bacc", 2), ("spec", 2), ("brier", 4), ("ece", 4), ("nll", 4))
    for idx, (ak, _, lbl) in enumerate(arch_rows):
        if idx > 0:
            lines.append(r"\midrule")
        f_full = archs_h[ak]["factorial_2x2"]["cells"]["Full@Full"]
        lines.append(" & ".join([lbl + stream.get(ak, ""), "Full bag (ref.)", *(fmt_prob(f_full[m]["estimate"], d) for m, d in cols_a)]) + r" \\")
        lines.append(" & ".join(["", r"M2 Raw ($\Delta$)", *tested(lambda x: x["m2_raw_vs_full_raw"], "m2_raw_vs_full_raw_3arch", cols_a, ak)]) + r" \\")
        lines.append(" & ".join(["", r"$2\times 2$ DiD", *tested(lambda x: x["factorial_2x2"]["did_interaction"], "did_interaction_3arch", cols_a, ak)]) + r" \\")

    cols_b = (("bacc", 2), ("small_sens", 2), ("brier", 4), ("ece", 4), ("nll", 4))

    def raw_to_platt(label: str, method: str, cid: str) -> str:
        c = configs[cid]
        raw, platt = ({m: float(c[k][m]["estimate"]) for m, _ in cols_b} for k in ("raw", "platt"))
        won = platt_wins(raw, platt)
        cells = []
        for m, d in cols_b:
            ci = c["platt_minus_raw"][m]["ci_95_2layer"]
            cells.append(stack_cells(f"${raw[m]:.{d}f}\\to{platt[m]:.{d}f}$", f"[${fmt_signed(ci[0], d)}$, ${fmt_signed(ci[1], d)}$]"))
        return " & ".join([label, method, *cells, f"{sum(won[k] for k in ('bacc', 'brier4', 'ece', 'nll'))}/4 better"]) + r" \\"

    lines.extend([
        r"\midrule\addlinespace[3pt]",
        r"\multicolumn{8}{l}{\emph{Panel B: Validation-fitted L2-Platt ($az{+}\beta_0$, $\lambda{=}10^{-2}$) in ten of the 24 fitted shifted settings (brackets: two-layer 95\% CI of the change)}} \\",
        r"Arch.\ / Regime & Method / Contrast & BAcc & Small & Brier & ECE & NLL & Note \\",
        r"\midrule",
    ])
    for idx, (ak, raw_ak, lbl) in enumerate(arch_rows):
        if idx > 0:
            lines.append(r"\midrule")
        fp = archs_h[ak]["symmetric_calibration_tau05"]["cells"]["Full_Platt"]
        ts_m = (cb_abmil if raw_ak == "abmil" else cb["CAMELYON17"])[f"{raw_ak}__M2_dyn512_fullval"]["methods"]["ts"]
        lines.append(" & ".join([f"C17 M2 {lbl}", "Full + L2-Platt", *(fmt_prob(fp[m]["estimate"], d) for m, d in cols_b), r"Full Raw$\to$Platt: Table~S9"]) + r" \\")
        lines.append(" & ".join(["", "Dyn + TS", *(fmt_prob(float(ts_m[m]), d) for m, d in cols_b), r"Sign-pres.\ ($\Delta$Spec$=0$)"]) + r" \\")
        lines.append(raw_to_platt("", r"Dyn Raw$\to$L2-Platt", f"c17_m2_{ak}"))
        b_ci2 = archs_h[ak]["symmetric_calibration_tau05"]["dyn_platt_minus_full_platt"]["bacc"]["ci_95_2layer"]
        note = (
            f"$p_{{\\mathrm{{H,2L}}}}{{=}}{jh['dyn_platt_minus_full_platt_tau05_3arch']['bacc'][ak]['p_holm_2layer']:.2f}$"
            if ak != "dsmil"
            else (
                f"TOST $\\pm{tost['one_layer_case_cluster']['min_claimable_equiv_bound_pp']:.2f}$ / "
                f"$\\pm{tost['two_layer_seed_x_case_cluster']['min_claimable_equiv_bound_pp']:.2f}$"
            )
        )
        lines.append(
            " & ".join([
                "",
                r"\quad $\Delta$ (Dyn$-$Full, both Platt)",
                *tested(lambda x: x["symmetric_calibration_tau05"]["dyn_platt_minus_full_platt"], "dyn_platt_minus_full_platt_tau05_3arch", cols_b, ak),
                stack_cells(f"BAcc [${fmt_signed(b_ci2[0])}$, ${fmt_signed(b_ci2[1])}$]", note),
            ])
            + r" \\"
        )
    lines.append(r"\midrule")
    for cid, clbl in (
        ("c17_kcenter512_abmil_unified", "C17 k-ctr ABMIL"),
        ("c17_kcenter512_transmil", "C17 k-ctr TransMIL"),
        ("c17_kcenter512_dsmil", "C17 k-ctr DSMIL"),
        ("c16_m1_10draw_abmil", "C16 10-draw ABMIL"),
        ("c16_m2_abmil", "C16 M2 ABMIL"),
        ("c16_m2_transmil", "C16 M2 TransMIL"),
        ("c16_m2_dsmil", "C16 M2 DSMIL"),
    ):
        lines.append(raw_to_platt(clbl, r"Raw$\to$L2-Platt", cid))

    n, n24 = platt_improvement_counts(), platt_improvement_counts(MATCHED_SETTINGS)

    def expansion(kind: str) -> str:
        return " / ".join(fmt_delta(archs_h[ak]["factorial_2x2"][kind]["ece"]["estimate"], decimals=4) for ak, _, _ in arch_rows)

    def seed_p(m: str) -> str:
        p = seed_t_holm({ak: archs_h[ak]["m2_raw_vs_full_raw"][m] for ak, _, _ in arch_rows}).values()
        return f"${min(p):.3f}$--${max(p):.3f}$"

    small_drops = sum(configs[c]["platt"]["small_sens"]["estimate"] < configs[c]["raw"]["small_sens"]["estimate"] - 1e-9 for c in configs)
    c16_nll = {lbl: configs[f"c16_m2_{raw_ak}"]["platt_minus_raw"]["nll"] for _, raw_ak, lbl in arch_rows}
    nll_worse = sum(v["estimate"] > 0 for v in c16_nll.values())
    nll_excl = [lbl for lbl, v in c16_nll.items() if v["ci_95_2layer"][0] > 0]
    _write_note(
        "t_main_4_m2_calibration",
        r"Note: Panel~A compares two tests, each Holm-adjusted over the three architectures: the two-layer (seed $\times$ patient-cluster) bootstrap and the seed-level paired $t$-test (df${=}4$). "
        rf"The bootstrap is optimistic with five seeds; at seed level the M2 Raw changes give $p_{{\mathrm{{Holm}}}}$ of {seed_p('ece')} (ECE) and {seed_p('spec')} (Spec.), so only the ECE and NLL interactions hold in all three architectures under both tests (Table~S8B). "
        rf"The DiD arises because full-bag models gain calibration upon expansion (\texttt{{Full@Full}}$-$\texttt{{Full@512}} ECE {expansion('full_expansion')}), whereas dynamic-512 models do not (\texttt{{Dyn512@Full}}$-$\texttt{{Dyn512@512}} {expansion('dyn_expansion')}, all NS). "
        rf"Panel~B: ``better'' counts BAcc, four-decimal Brier, ECE, and NLL; small-lesion sensitivity, not counted, falls in {small_drops}/10 settings. L2-Platt improves BAcc in {n['bacc']}/10, NLL in {n['nll']}/10, ECE in {n['ece']}/10, and four-decimal Brier in {n['brier4']}/10 settings ({n['brier']}/10 unrounded), and all four jointly in {n['all4']}/10. "
        rf"Over all 24 fitted settings (Table~S9D) it improves BAcc in {n24['bacc']}, NLL in {n24['nll']}, Brier in {n24['brier']}, and ECE in {n24['ece']}. "
        rf"C16 M2 NLL worsens in {nll_worse}/3 architectures (interval above zero for {' and '.join(nll_excl)} only). Per-center C17 M2 FPR appears in Table~S19.",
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
            " / ".join(f"{u4856[k]['median'] / u512[k]['median']:.1f}$\\times$" for k in ("gpu_forward_only_sec", "total_end_to_end_sec")) + " cap",
            f"{enc_ratio:,.0f}$\\times$ full MIL",
            "Pre-enc.\\ bottleneck",
        ])
        + r" \\",
    ]
    _write_note(
        "t_main_5_mitigation_boundary",
        r"$^\dagger$Exploratory (post-hoc unified validation-selection rule; unbolded). Initial rule (ep.\ 0--19) vs.\ unified rule (ep.\ 5--19) shown side-by-side (Table~S16). CPTAC: 3 seeds; all other rows: 5 seeds.",
    )
    return _write("t_main_5_mitigation_boundary.tex", lines)


# ============================================================================
# 19 SUPPLEMENT TABLES (t_supp_01..19)
# ============================================================================


def gen_supp_01_repo_audit() -> Path:
    """Table S1 (4 cols): Complete 19-repository code-level audit with physical area formula & code inspection note."""
    s1 = load_json(ALIGN_DIR / "table_s1_verified_defaults.json")
    hipt_sha = s1["hipt_commit_verification"]["commit_sha_7"]
    lines = [
        r"Drop small fragments & CLAM [\texttt{53e2409}] ($a_t{=}100$: $100{\times}512^2{\times}(0.243\,\mu\text{m/px})^2{=}1.55$\,mm$^2$@40$\times$ vs.\ $6.55$\,mm$^2$@20$\times$ at $0.50\,\mu\text{m/px}$; grid match $1.50$\,mm$^2$; presets 1/16/100; ACMIL [\texttt{e53d19c}] reuses), TRIDENT [\texttt{27f7247}] (1,000\,px on a mask rescaled to 2,000\,px height, $\approx H^2/4000$\,mm$^2$: 0.004--0.43\,mm$^2$ for slide heights $H$ of 4--40\,mm; TissueQC \texttt{min\_tissue\_area\_mm2=0.01}), TIAToolbox [\texttt{73e43f5}] (\texttt{min\_region\_size} $\approx$0.0008\,mm$^2$), HistoQC [\texttt{37c3afa}] (64\,px $\approx$0.004\,mm$^2$; 10k\,px@1.25$\times$ $\approx$0.64\,mm$^2$), PathML [\texttt{fa49ffb}] (5,000 unscaled px $\approx$0.0003--0.32\,mm$^2$) & \texttt{create\_patches\_fp.py}; \texttt{trident/\allowbreak IO.py}; \texttt{load.py}; \texttt{tissuemask.py}; \texttt{config.ini}; \texttt{transforms.py} & Default (6/6 seg.\ tools; five code bases) \\",
        r"Keep largest / top-$k$ & CLAM [\texttt{53e2409}], TRIDENT [\texttt{27f7247}] (manual \texttt{keep\_ids} / \texttt{exclude\_ids} only; 0/6 defaults) & \texttt{WholeSlideImage.py}; \texttt{trident/\allowbreak WSI.py} & Manual only \\",
        r"Train dyn.\ cap, full test & Slideflow [\texttt{7f5a40b}] (\texttt{bag\_size=512}, test \texttt{None}), STAMP [\texttt{11d3de6}] (\texttt{bag\_size: 512}, deploy \texttt{None}) & \texttt{mil/\allowbreak\_params.py}; \texttt{stamp/\allowbreak config.yaml} & Default \\",
        r"Fixed train \& test cap & Patho-Bench [\texttt{660e770}] (\texttt{BAG\_SIZE: 2048} for ABMIL/CHIEF/TITAN; \texttt{null} GigaPath; inference truncation verified by code inspection) & \texttt{configs/\allowbreak finetune/\allowbreak *.yaml}; eval loader & Present (code inspection) \\",
        r"Code cap overridden & Prov-GigaPath [\texttt{55431e0}] (code default \texttt{max\_tiles=1000}; shipped task configs $10^6$) & \texttt{slide\_datatset.py}; \texttt{task\_configs/\allowbreak *.yaml} & Overridden \\",
        rf"No bag cap & CLAM, TransMIL [\texttt{{9d6aee5}}], DTFD-MIL [\texttt{{10964f4}}], ACMIL, HIPT [\texttt{{{hipt_sha}}}], TITAN [\texttt{{9e34c66}}], CHIEF [\texttt{{1abed33}}], UNI [\texttt{{42715ef}}], CONCH [\texttt{{141cc09}}], MHIM-MIL [\texttt{{9d0c91a}}], DSMIL [\texttt{{80465ed}}] & Full-bag loading / pseudo-bag split & Absent \\",
        r"Mask-failure fallback & None found in 6 segmentation pipelines; CLAM fixed saturation, TRIDENT returns empty GeoJSON & \texttt{WholeSlideImage.py}; \texttt{run\_batch\_of\_slides.py} & Absent \\",
    ]
    _write_note(
        "t_supp_01_repo_audit",
        r"The six tissue-segmentation pipelines rest on five independent code bases, because ACMIL reuses the CLAM contour filter. TRIDENT compares contour areas on a mask rescaled to 2,000\,px height, so its threshold grows with the slide height $H$ and does not depend on the pixel size. The defaults of the six pipelines span $\sim$0.0003\,mm$^2$ (PathML) to 6.55\,mm$^2$ (CLAM at 20$\times$).",
    )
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
    """Table S3 (six full-width panels): PANDA pool audit, all 12 cleanup rules, ungradable bags, bag caps, native spot-check."""
    pf = load_json(AUDIT_DIR / "panda_frontend/summary.json")
    s2 = pf["section2_untruncated_and_pool_audit"]
    s3 = pf["section3_frontend_cleanup"]
    s4 = pf["section4a_bag_caps_and_10draw"]
    f1 = _contrast_map(s2["family_F1_contrasts_holm"])
    f2a = _contrast_map(s3["family_F2a_vs_full_holm"])
    f2b = _contrast_map(s3["family_F2b_vs_matched_random_holm"])
    f3 = _contrast_map(s4["family_F3_holm"])
    tail = r"HG-Sens. & ECE & Brier \\"

    rows_a = []
    for arm_key, lbl, cid in (
        ("full_untruncated", "Untruncated full bag ($n{=}954$)", None),
        ("ref512_fixed_s1129", r"Ref.\ ($\le$512) fixed \texttt{s1129}", "full_minus_ref512_fixed"),
        ("ref512_per_seed", r"Ref.\ ($\le$512) per-seed", "full_minus_ref512_per_seed"),
    ):
        a = s2["arms"][arm_key]
        rows_a.append(row(
            lbl,
            "100.0" if cid is None else f"{s4['caps']['cap512']['mean_retained_pct']:.1f}",
            fmt_est(a["qwk"]["estimate"]),
            "---" if cid is None else fmt_delta(f1[cid]["qwk"]["delta"], p_holm=f1[cid]["qwk"]["p_holm"]),
            fmt_est(a["sens_hg"]["estimate"]), fmt_prob(a["ece"]["estimate"] / 100.0), fmt_prob(a["brier"]["estimate"]),
        ))
    gt1024 = s2["length_strata"]["size_bins"]["gt_1024"]
    rows_a.append(row(
        f"Ultra-long $>$1,024, full bag ($n{{=}}{gt1024['n_slides']}$; exploratory, only 3 high-grade, ISUP$\\ge$3)",
        "100.0",
        fmt_est(gt1024["full_untruncated"]["qwk"]),
        fmt_delta(gt1024["delta_full_minus_ref512"]["qwk"]),
        f"{gt1024['full_untruncated']['sens_hg']:.2f} ({fmt_delta(gt1024['delta_full_minus_ref512']['sens_hg'])})",
        fmt_prob(gt1024["full_untruncated"]["ece"] / 100.0),
        fmt_prob(gt1024["full_untruncated"]["brier"]),
    ))
    lines = panel(
        r"Panel A: Pool consistency and length-stratum audit (5-seed EMA ABMIL, $n{=}954$; no empty bag in any arm; $\Delta$ is full bag minus the $\le$512 reference)",
        "lrrrrrr", r"Arm & Kept (\%) & QWK & $\Delta$QWK & " + tail, rows_a,
    )

    names = {
        "S8": r"\texttt{S8} ($\ge$8p)",
        "S32": r"\texttt{S32} ($\ge$32p)",
        "A025": r"\texttt{A025} ($>$0.25\,mm$^2$)",
        "A050": r"\texttt{A050} ($>$0.50\,mm$^2$)",
        "A100": r"\texttt{A100} (20$\times$ \texttt{tcga.csv}, $>$1.00\,mm$^2$)",
        "CLAM100_phys": r"\texttt{CLAM100\_phys} ($>$1.50\,mm$^2$, $\ge$92p)",
        "CLAM100_phys_r48": r"\texttt{CLAM100\_phys\_r48} ($\ge$100p)",
        "A200": r"\texttt{A200} ($>$2.00\,mm$^2$)",
        "CLAM100_pixel": r"\texttt{CLAM100\_pixel}$^*$ ($>$6.55\,mm$^2$, $\ge$401p)",
        "K3": r"\texttt{K3} (3 largest components)",
        "K2": r"\texttt{K2} (2 largest components)",
        "K1": r"\texttt{K1}$^\dagger$ (largest component)",
    }
    rows_b = []
    for rid, lbl in names.items():
        r = s3["rules"][rid]
        ov = r["retention"]["overall"]
        ek, er = r["retention"]["karolinska"]["empty_bags_count"], r["retention"]["radboud"]["empty_bags_count"]
        rm = r["rule_metrics"]
        ph_f = f2a[f"{rid}_minus_full"]["qwk"]["p_holm"] if f"{rid}_minus_full" in f2a else None
        ph_r = f2b[f"{rid}_minus_matched_random"]["qwk"]["p_holm"] if f"{rid}_minus_matched_random" in f2b else None
        strict_pct = ov["retained_tissue_strict_mean_pct"]
        fb_pct = ov["retained_tissue_fallback_mean_pct"]
        rows_b.append(row(
            lbl,
            f"{ov['empty_bags_count']} ({ov['empty_bags_pct']:.1f}\\%; {ek}/{er})",
            f"{strict_pct:.1f}" if abs(strict_pct - fb_pct) < 0.05 else f"{strict_pct:.1f} / {fb_pct:.1f}",
            fmt_est(rm["qwk"]["estimate"]),
            fmt_delta(r["vs_full"]["qwk"]["delta"], p_holm=ph_f),
            fmt_delta(r["vs_matched_random"]["qwk"]["delta"], p_holm=ph_r),
            fmt_est(rm["sens_hg"]["estimate"]), fmt_prob(rm["ece"]["estimate"] / 100.0), fmt_prob(rm["brier"]["estimate"]),
        ))
    lines += panel(
        r"Panel B: All 12 front-end cleanup rules on untruncated PANDA biopsies (labels state the keep condition; metrics with largest-component fallback)",
        "lcrrrrrrr", r"Rule & Empty (\%; K/R) & Kept (\%), strict / w/\ fb. & QWK & $\Delta$QWK & $E_{\mathrm{rand}}$ & " + tail, rows_b,
    )

    c5 = load_json(CONSOLIDATED_TRUTH)["C005_panda_cleanup_and_spotcheck"]
    rows_b2 = []
    for rid in ("A050", "S32", "A100", "CLAM100_phys", "CLAM100_phys_r48", "A200", "CLAM100_pixel"):
        cr = c5["panda_frontend_cleanup_rules"][rid]
        sv, nb = cr["surviving_nonempty_subset"], cr["no_fallback_isup0"]
        rows_b2.append(row(
            names[rid],
            f"{cr['unscorable_empty_count']} ({cr['unscorable_empty_pct']:.2f}\\%)",
            f"{sv['n_surviving']}",
            fmt_est(sv["rule_qwk"]), f"{sv['full_qwk']:.2f} ({fmt_delta(sv['delta_qwk'])})",
            fmt_est(nb["qwk"]), fmt_delta(nb["delta_qwk_vs_full"], ci=tuple(nb["delta_qwk_ci95"])),
            fmt_p(nb["p_boot"]), fmt_delta(nb["delta_sens_hg_vs_full"]),
        ))
    lines += panel(
        r"Panel B2: Surviving non-empty subset and worst-case sensitivity with empty bags forced to benign (ISUP~0)",
        "lrrrrrrrr",
        [
            r" & & \multicolumn{3}{c}{Scorable subset} & \multicolumn{4}{c}{Forced ISUP-0, all 954 slides$^\S$} \\",
            r"\cmidrule(lr){3-5}\cmidrule(lr){6-9}",
            r"Rule & Empty (\%) & $n$ & QWK & Full-bag QWK ($\Delta$) & QWK & $\Delta$QWK [95\% CI] & $p$ (unadj.) & $\Delta$HG-Sens. \\",
        ],
        rows_b2,
    )

    rows_c = []
    for cap_k, cap_n in (("cap512", 512), ("cap256", 256), ("cap128", 128)):
        c = s4["caps"][cap_k]
        for mode, mlbl, cid in (
            ("single_draw", f"Cap-{cap_n} (1 draw)", f"{cap_k}_single_minus_full"),
            ("ten_draw_prob_mean", f"Cap-{cap_n} (10-draw mean)", f"{cap_k}_10draw_mean_minus_full"),
        ):
            m = c[mode]
            d_q, d_hg = f3[cid]["qwk"], f3[cid]["sens_hg"]
            rows_c.append(row(
                mlbl, f"{c['slides_truncated']}", f"{c['mean_retained_pct']:.1f}",
                fmt_est(m["qwk"]["estimate"]), fmt_delta(d_q["delta"], p_holm=d_q["p_holm"]),
                f"{m['sens_hg']['estimate']:.2f} ({fmt_delta(d_hg['delta'], p_holm=d_hg['p_holm'])})",
                fmt_prob(m["ece"]["estimate"] / 100.0), fmt_prob(m["brier"]["estimate"]),
            ))
    lines += panel(
        r"Panel C: M1 inference bag caps (1 draw vs.\ 10-draw mean on untruncated PANDA; no empty bags)",
        "lrrrrrrr", r"Cap & Truncated slides & Kept (\%) & QWK & $\Delta$QWK & HG-Sens.\ ($\Delta$) & ECE & Brier \\", rows_c,
    )

    pn = c5["native_clam_spotcheck"]
    pn_full = load_json(ALIGN_DIR / "panda_native_clam_spotcheck.json")
    pp = load_json(ALIGN_DIR / "panda_phase_sensitivity.json")
    ratios = [x["native_all_area_mm2"] / x["grid_area_mm2_real_mpp"] for x in pn_full["per_slide"] if x["grid_area_mm2_real_mpp"] > 0]
    ht = pn["full_testset_unbiased_ht_estimates"]
    pj = pn["patch_retention_and_jaccard"]
    rows_d = []
    for hkey, jkey, lbl in (
        ("native_CLAM100_phys", "CLAM100_phys_vs_grid100", r"\texttt{CLAM100\_phys} ($>$1.50\,mm$^2$)"),
        ("native_CLAM100_pixel", "CLAM100_pixel", r"\texttt{CLAM100\_pixel} ($>$6.55\,mm$^2$)"),
        ("native_A050", "A050", r"\texttt{A050} ($>$0.50\,mm$^2$)"),
    ):
        o, k, r_d = (ht[hkey][x] for x in ("overall", "karolinska", "radboud"))
        cp = o["exact_cp_bounds_pct"]
        skew = ht[hkey]["radboud_to_karolinska_skew"]
        jv = pj[jkey]["jaccard"]
        rows_d.append(row(
            lbl,
            f"{o['ht_empty_rate_pct']:.2f} [{cp[0]:.2f}, {cp[1]:.2f}]",
            f"{k['ht_empty_rate_pct']:.2f}", f"{r_d['ht_empty_rate_pct']:.2f}",
            f"{skew:.2f}$\\times$" if isinstance(skew, (int, float)) else "$\\infty$",
            f"{pj[jkey]['native_kept_frac_mean']*100:.1f}",
            f"{jv['median']:.3f}", f"{jv['mean']:.3f}",
        ))
    lines += panel(
        rf"Panel D: Native raw-\texttt{{.tiff}} CLAM spot-check ($n{{=}}126$; hybrid pooled-control Clopper--Pearson 95\% bounds; median native-to-grid tissue area ratio {statistics.median(ratios):.3f})",
        "lrrrrrrr",
        r"Native filter & Empty rate, HT estimate for $N{=}954$ (\%) & Karolinska (\%) & Radboud (\%) & R/K skew & Kept (\%) & Median Jaccard & Mean Jaccard \\",
        rows_d,
    )
    rows_g = []
    for mkey, mlbl in (
        ("same_phase_256", "Strict same-phase 8-CC"),
        ("chebyshev_256", r"Baseline Chebyshev 256\,px"),
        ("chebyshev_512", r"Bridged gap $\le$256\,px ($\sim$128\,$\mu$m)"),
        ("whole_slide_bound", "Whole-slide lower bound (1 component)"),
    ):
        md = pp["modes"][mkey]
        r92, r100, rpix = (md["rules"][x] for x in ("CLAM100_phys", "CLAM100_phys_r48", "CLAM100_pixel"))
        rows_g.append(row(
            mlbl,
            f"{r92['empty_total']} ({r92['empty_pct']:.2f}\\%)", f"{r92['radboud_to_karolinska_skew']:.1f}$\\times$",
            f"{r92['strict_retained_patch_pct_mean']:.1f}",
            f"{r100['empty_total']} ({r100['empty_pct']:.2f}\\%)", f"{rpix['empty_pct']:.1f}\\%", f"{md['mean_n_cc']:.2f}",
        ))
    lines += panel(
        r"Panel D (continued): Sensitivity of the grid result to component bridging (954 slides)",
        "lrrrrrr",
        r"Component rule & \texttt{CLAM100\_phys} empty & R/K skew & Kept (\%) & \texttt{CLAM100\_phys\_r48} empty & \texttt{CLAM100\_pixel} empty & Components per slide \\",
        rows_g,
        last=True,
    )
    pixel, k1 = s3["rules"]["CLAM100_pixel"], s3["rules"]["K1"]
    kept_pixel, kept_k1 = (r["retention"]["overall"]["retained_tissue_fallback_mean_pct"] for r in (pixel, k1))
    with gzip.open(AUDIT_DIR / "panda_frontend/per_slide_geometry_test.csv.gz", "rt", encoding="utf-8") as handle:
        cc_sizes = [json.loads(r["cc_sizes"]) for r in csv.DictReader(handle)]
    # With fallback, the two rules differ only where two or more components pass the size filter.
    n_same = sum(sum(n >= pixel["spec"]["param"] for n in sizes) <= 1 for sizes in cc_sizes)
    assert pixel["rule_metrics"]["qwk"]["per_seed"] == k1["rule_metrics"]["qwk"]["per_seed"]  # no flips, as stated below
    census = pn_full["empty_bag_cross_check"]["native_phys_vs_grid_CLAM100_phys_r48_26"]
    n_confirmed = census["tp_both_empty"]
    n_grid_empty = n_confirmed + census["fp_grid_empty_native_nonempty"]
    _write_note(
        "t_supp_03_panda_biopsy_full",
        r"$^*$\texttt{CLAM100\_pixel} applies the CLAM pixel default for 20$\times$ without converting it to the scan resolution (6.55\,mm$^2$); it was not measured on resection specimens. "
        rf"$^\dagger$With fallback, \texttt{{CLAM100\_pixel}} ({kept_pixel:.2f}\% kept) and \texttt{{K1}} ({kept_k1:.2f}\% kept) share byte-identical bags on {n_same}/{len(cc_sizes)} ({100 * n_same / len(cc_sizes):.2f}\%) slides and produce zero prediction flips on the remaining {len(cc_sizes) - n_same} slides, yielding identical four-decimal cohort metrics. "
        rf"$^\S$Forced ISUP-0 contrasts belong to no Holm family; $p$-values are unadjusted. \emph{{Panel~D:}} Only the empty rates are Horvitz--Thompson (HT) weighted; Kept\%, Jaccard, and the area ratio are unweighted over the {pn_full['n_slides_evaluated']} inspected slides, in which grid-empty slides are oversampled ({n_grid_empty}/{pn_full['n_slides_evaluated']}). "
        rf"The bounds combine the deterministic census count on the {n_confirmed}/{n_grid_empty} grid-empty certainty stratum with the pooled Clopper--Pearson interval on the 100-slide control stratum.",
    )
    return _write("t_supp_03_panda_biopsy_full.tex", lines)


def gen_supp_04_c16_native_and_9rules() -> Path:
    """Table S4 (two full-width panels): C16 native CLAM vs grid 8-CC, and all 9 cleanup rules across 3 cohorts."""
    native = load_json(UNIFIED_DIR / "native_clam_c16/summary.json")
    p0 = load_json(UNIFIED_DIR / "p0_single_draw/summary.json")
    p0_v2 = load_json(UNIFIED_DIR / "p0_virchow2_single_draw/summary.json")
    core = load_json(UNIFIED_DIR / "core.json")["records"]
    c17_bs = load_json(ALIGN_DIR / "c17_unified_r6_full_alignment.json")["table_s4_s7_s12"]["bootstrap_original_500"]["contrasts"]
    c17_auc = _contrast_map(c17_bs["auroc"])
    c17_sens = _contrast_map(c17_bs["sens"])

    rows_a = []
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
        rows_a.append(row(
            lbl,
            f"{kept:.1f}" if kept is not None else "---",
            f"{ret:.1f}" if ret is not None else "---",
            fmt_delta(r["auroc"]["estimate"], ci=(r["auroc"]["ci_low"], r["auroc"]["ci_high"]), p_holm=ph_panel_a),
            fmt_delta(r["bacc"]["estimate"]),
            fmt_delta(r["sens"]["estimate"]),
            fmt_delta(r["small_sens"]["estimate"]),
        ))
    lines = panel(
        r"Panel A: Native raw-WSI CLAM \texttt{segmentTissue} vs.\ patch-grid 8-CC on CAMELYON16 (UNI2-h)",
        "lrrrrrr", r"Filter & Kept patches (\%) & Positive slides that keep tumor (\%) & $\Delta$AUROC [95\% CI] & $\Delta$BAcc & $\Delta$Sens. & $\Delta$Small \\", rows_a,
    )
    rows_b = []
    p0_names = {
        "T75": r"Tissue fraction $\ge 0.75$",
        "T90": r"Tissue fraction $\ge 0.90$",
        "T100": r"Tissue fraction $= 1.0$",
        "S8": r"\texttt{S8} (components $\ge$8p)",
        "S32": r"\texttt{S32} (components $\ge$32p)",
        "CLAM100": r"CLAM default ($a_t{=}100$, $>$1.50\,mm$^2$)",
        "K3": "Keep 3 largest components",
        "K2": "Keep 2 largest components",
        "K1": "Keep largest (K1; manual)",
    }
    for v, name in p0_names.items():
        cells = [name]
        for idx, (src, co) in enumerate(((p0, "CAMELYON16"), (p0_v2, "CAMELYON16"))):
            rf = src[co][f"{v}-full"]
            rr = src[co][f"{v}-random"]
            ph = core["c16_K1"]["holm"] if (idx == 0 and v == "K1") else None
            cells += [
                fmt_delta(rf["auroc"]["estimate"], ci=(rf["auroc"]["ci_low"], rf["auroc"]["ci_high"]), p_holm=ph),
                fmt_delta(rf["sens"]["estimate"]),
                fmt_delta(rr["auroc"]["estimate"]),
            ]
        rf17_a = c17_auc[f"ref_{v}_vs_ref_full"]
        rf17_s = c17_sens[f"ref_{v}_vs_ref_full"]
        rr17_a = c17_auc[f"ref_{v}_vs_ref_{v}_rand"]
        cells += [
            fmt_delta(rf17_a["delta"], ci=tuple(rf17_a["ci_95"]), p_holm=rf17_a["p_holm"]),
            fmt_delta(rf17_s["delta"], p_holm=rf17_s["p_holm"]),
            fmt_delta(rr17_a["delta"], p_holm=rr17_a["p_holm"]),
        ]
        rows_b.append(row(*cells))
    lines += panel(
        r"Panel B: All 9 cleanup rules vs.\ full bag across C16 UNI2-h, C16 Virchow2, and C17 LOCO (unified validation-selection)",
        "lrrrrrrrrr",
        [
            r" & \multicolumn{3}{c}{C16 UNI2-h} & \multicolumn{3}{c}{C16 Virchow2} & \multicolumn{3}{c}{C17 LOCO UNI2-h} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
            r"Rule (keep condition) & $\Delta$AUROC [95\% CI] & $\Delta$Sens. & $E_{\mathrm{rand}}$ & $\Delta$AUROC [95\% CI] & $\Delta$Sens. & $E_{\mathrm{rand}}$ & $\Delta$AUROC [95\% CI] & $\Delta$Sens. & $E_{\mathrm{rand}}$ \\",
        ],
        rows_b,
        last=True,
    )
    _write_note(
        "t_supp_04_c16_native_and_9rules",
        rf"Native and patch-grid \texttt{{CLAM100}} keep nearly the same patches on CAMELYON16 (mean per-slide patch Jaccard ${cov['CLAM100_jaccard_mean']:.3f}$, $n{{=}}{cov['n_slides']}$). The native filter uses the CLAM default for 40$\times$ slides ($a_t{{=}}100$, 1.55\,mm$^2$); the unconverted 20$\times$ pixel threshold (6.55\,mm$^2$) was not run on these resections.",
    )
    return _write("t_supp_04_c16_native_and_9rules.tex", lines)


def _gof(blk: dict[str, float], mae_decimals: int = 3) -> list[str]:
    return [f"${blk['r2']:.4f}$", f"${blk['mae']:.{mae_decimals}f}$", f"${blk['pearson_r']:.4f}$"]


def gen_supp_05_hypergeometric_fit() -> Path:
    """Table S5, first part (Panels A1, A2, B, C): goodness of fit, sub-threshold recall, and multi-draw FPR."""
    th = load_json(AUDIT_DIR / "theory_and_debt/hypergeometric_theory.json")
    c17_th = load_json(CONSOLIDATED_TRUTH)["C001_theory_unified_r6"]
    diag = load_json(SUPP_DIAG)["theory"]
    d16, d17, const = diag["CAMELYON16"], diag["CAMELYON17"], diag["development_constants"]
    r1_gof = c17_th["regime_i_fold_isolated_out_of_center"]["weighted_318_vs_pooled_empirical"]
    r2_gof = c17_th["regime_ii_conditional_k_extrapolation"]
    r3_gof = c17_th["regime_iii_full_anchored"]
    g16 = th["CAMELYON16"]["goodness_of_fit"]
    dev, full_bag, same_draws = "Development set only", "Full-bag scores of the test slides", "Test negatives, same 20 draws"

    # The mean negative probability of Noisy-OR is an identity and has no row.
    lines = panel(
        r"Panel A1: CAMELYON16 ($n{=}128$) goodness of fit across 20 $(b, K)$ grid points",
        "lrrrl",
        r"Analytical model & $R^2$ & MAE & $r$ & Inputs \\",
        [
            row(r"Remark 1: Mean AUROC, zero-parameter", *_gof(g16["mean_auroc_zero_param"]), "Hit probabilities only"),
            row(r"Remark 1: Mean AUROC, two constants ($\mu_{\mathrm{hit}}$, $\mu_{\mathrm{miss}}$)", *_gof(d16["auroc_two_constants"]), dev),
            row(r"Remark 1: Mean AUROC, dev-calibrated (adds the zero-hit AUROC$^*$)", *_gof(g16["mean_auroc_dev_calibrated"]), dev),
            row(r"Remark 1: Mean AUROC, full-anchored", *_gof(g16["mean_auroc_fullbag_anchored"]), full_bag),
            row(r"Corollary 1: Mean Sens.@0.5, two constants", *_gof(d16["sens_development_only"]), dev),
            row(r"Corollary 1: Mean Sens.@0.5, full-anchored", *_gof(g16["mean_sens_fullbag_anchored"]), full_bag),
            row(r"Corollary 2: Max FPR, development negatives$^\dagger$", f"${d16['max_fpr_development_only']['r2']:.0f}$", *_gof(d16["max_fpr_development_only"])[1:], dev),
            row(r"Corollary 2: Max FPR (heterogeneous)", *_gof(g16["max_fpr_heterogeneous"]), same_draws),
            row(r"Corollary 2: Noisy-OR FPR (mean-field)", *_gof(g16["noisy_or_fpr_meanfield"]), same_draws),
        ],
    )
    rows_a2 = [
        row(lbl, *_gof(blk["all_20"], 2), *_gof(blk["k_ge_2_16"], 2))
        for lbl, blk in (
            (r"(i) Fold-isolated OOC: Mean AUROC, two constants", d17["auroc_two_constants"]),
            (r"(i) Fold-isolated OOC: Mean AUROC, dev-calibrated (adds the zero-hit AUROC$^*$)", r1_gof["mean_auroc_fold_isolated_dev"]),
            (r"(i) Fold-isolated OOC: Mean Sens.@0.5", r1_gof["mean_sens_fold_isolated_dev"]),
            (r"(i) Fold-isolated OOC: Max FPR (heterogeneous)", r1_gof["max_fpr_heterogeneous"]),
            (r"(i) Fold-isolated OOC: Noisy-OR FPR (mean-field)", r1_gof["noisy_or_fpr_meanfield"]),
            (r"(ii) Aggregation check, same 20 draws$^\ddagger$: Max FPR (heterogeneous)", r2_gof["max_fpr_heterogeneous"]),
            (r"(ii) Aggregation check, same 20 draws$^\ddagger$: Noisy-OR FPR (mean-field)", r2_gof["noisy_or_fpr_meanfield"]),
            (r"(iii) Full-anchored: Mean AUROC (fold-isolated negatives)", r3_gof["mean_auroc_fullbag_anchored_fold_isolated_devneg"]),
            (r"(iii) Full-anchored: Mean AUROC (pooled negatives)", r3_gof["mean_auroc_fullbag_anchored_pooled_devneg"]),
            (r"(iii) Full-anchored: Mean Sens.@0.5", r3_gof["mean_sens_fullbag_anchored_pooled_pmiss"]),
        )
    ]
    lines += panel(
        r"Panel A2: C17 LOCO (unified, $n{=}368$): (i) fold-isolated out-of-center (OOC) prediction, (ii) conditional aggregation check on the same 20 draws, and (iii) full-bag-anchored decomposition",
        "lrrrrrr",
        [
            r" & \multicolumn{3}{c}{All 20 grid points} & \multicolumn{3}{c}{16 points with $K{\ge}2$} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
            r"Regime and analytical model & $R^2$ & MAE & $r$ & $R^2$ & MAE & $r$ \\",
        ],
        rows_a2,
    )

    paradox = {"C16": th["CAMELYON16"]["corollary2_paradox_summary"], "C17": c17_th["corollary2_paradox_summary"]}
    rows_b = [
        row(
            f"{co} $b{{=}}{r['budget']}$", f"{r['n_subthreshold']}",
            f"${r['sub_empirical_sens_K1']:.1f}$", f"${r['sub_empirical_sens_K10']:.1f}$", f"${r['sub_empirical_sens_K20']:.1f}$",
            f"${r['sub_predicted_sens_K1']:.1f}$ / ${r['sub_predicted_sens_K10']:.1f}$",
            f"${r['overall_auroc_K1']:.2f}$", f"${r['overall_auroc_K10']:.2f}$",
        )
        for co, summary in paradox.items() for r in summary if r["n_subthreshold"] > 0
    ]
    lines += panel(
        r"Panel B: Corollary 1, sensitivity@0.5 on sub-threshold slides ($q_i(b) < q^*(0.5)$) vs.\ overall AUROC, by cap $b$",
        "lrrrrrrr",
        [
            r" & & \multicolumn{4}{c}{Sens.@0.5 on sub-threshold slides (\%)} & \multicolumn{2}{c}{Overall AUROC} \\",
            r"\cmidrule(lr){3-6}\cmidrule(lr){7-8}",
            r"Cohort and cap & Slides & $K{=}1$ & $K{=}10$ & $K{=}20$ & Predicted, $K{=}1$ / 10 & $K{=}1$ & $K{=}10$ \\",
        ],
        rows_b,
    )

    rows_c = []
    for g in (g for g in th["CAMELYON16"]["grid"] if g["budget"] == 512):
        rows_c.append(row(
            f"C16 $K{{=}}{g['K']}$",
            f"${g['empirical_mean']['auroc']:.2f}$", f"${g['predicted']['mean_auroc_dev_calibrated']:.2f}$",
            f"${g['empirical_max']['fpr']:.2f}$", "---", f"${g['predicted']['max_fpr_heterogeneous_exact']:.2f}$",
            f"${g['empirical_noisy_or']['fpr']:.2f}$", "---", f"${g['predicted']['noisy_or_fpr_meanfield_threshold']:.2f}$",
        ))
    for g in (g for g in c17_th["grid"] if g["budget"] == 512):
        ep = g["empirical_pooled_368"]
        ooc = g["regime_i_fold_isolated_out_of_center"]["weighted_318"]
        same = g["regime_ii_conditional_k_extrapolation"]
        rows_c.append(row(
            f"C17 $K{{=}}{g['K']}$",
            f"${ep['mean']['auroc']:.2f}$", f"${ooc['mean_auroc_dev']:.2f}$",
            f"${ep['max']['fpr']:.2f}$", f"${ooc['max_fpr_heterogeneous']:.2f}$", f"${same['max_fpr_heterogeneous_exact']:.2f}$",
            f"${ep['noisy_or']['fpr']:.2f}$", f"${ooc['noisy_or_fpr_meanfield']:.2f}$", f"${same['noisy_or_fpr_meanfield_threshold']:.2f}$",
        ))
    lines += panel(
        r"Panel C: Corollary 2, FPR inflation at $b{=}512$ (\%; predictions from fold-isolated development data or from test negatives in the same 20 draws$^\ddagger$)",
        "lrrrrrrrr",
        [
            r" & \multicolumn{2}{c}{Mean AUROC} & \multicolumn{3}{c}{Max FPR} & \multicolumn{3}{c}{Noisy-OR FPR} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
            r"Setting ($b{=}512$) & Observed & Dev.\ pred. & Observed & OOC pred. & Same-draw pred. & Observed & OOC pred. & Same-draw pred. \\",
        ],
        rows_c,
        last=True,
    )

    c16_k, folds = const["CAMELYON16"], [const["CAMELYON17_by_fold"][str(i)] for i in range(5)]

    def by_fold(key: str, d: int) -> str:
        return " / ".join(f"{f[key]:.{d}f}" for f in folds)

    def drop(co: str, budget: int) -> str:
        r = next(r for r in paradox[co] if r["budget"] == budget)
        return f"${r['sub_empirical_sens_K1']:.1f}\\to{r['sub_empirical_sens_K20']:.1f}$"

    def loss(co_diag: dict[str, Any]) -> str:
        r = co_diag["recall_loss_below_qstar_b512"]
        x = r["stored_10_draws"]
        return f"{x['share_below_pct']:.0f}\\% ({x['loss_slides_below']:.1f} of {x['loss_slides_total']:.1f} slides)"

    def above(co_diag: dict[str, Any]) -> str:
        r = co_diag["recall_loss_below_qstar_b512"]
        return f"{r['predicted_recall_above_pct']:.1f}\\% predicted vs.\\ {r['stored_10_draws']['recall_above_pct']:.1f}\\% observed"

    def split(co_diag: dict[str, Any], k: str) -> str:
        r = co_diag["split_draw_max_fpr_b512"][k]
        return f"{r['predicted_pct']:.2f}\\% vs.\\ {r['observed_on_held_out_draws_pct']:.2f}\\%"

    fpr_dev = d16["max_fpr_development_only"]
    _write_note(
        "t_supp_05_hypergeometric_fit",
        rf"Development constants pool the positive validation slides over 4 caps, 5 seeds, and 20 draws. C16 ({c16_k['n_dev_pos']} slides): $\mu_{{\mathrm{{hit}}}}{{=}}{c16_k['p_hit']:.3f}$, $\mu_{{\mathrm{{miss}}}}{{=}}{c16_k['p_miss']:.3f}$, $q^*(0.5){{=}}{c16_k['q_star_tau05']:.3f}$. "
        rf"C17 folds 0--4 ({by_fold('n_dev_pos', 0)} slides): $\mu_{{\mathrm{{hit}}}}$ {by_fold('p_hit', 3)}; $\mu_{{\mathrm{{miss}}}}$ {by_fold('p_miss', 3)}; $q^*$ {by_fold('q_star_tau05', 3)} (Panel~B uses the pooled $q^*{{=}}{const['CAMELYON17_pooled_q_star']:.3f}$). "
        rf"$^*$Third constant: the development AUROC of positive slides that no draw hits ({c16_k['auroc_miss_baseline']:.3f} on C16; {by_fold('auroc_miss_baseline', 3)} on C17), used in place of $\mu_{{\mathrm{{miss}}}}$ when ranking them. "
        rf"$^\dagger$On average {fpr_dev['mae']:.1f} points too high ({fpr_dev['b512_K20_predicted_pct']:.2f}\% predicted vs.\ {fpr_dev['b512_K20_observed_pct']:.2f}\% observed at $b{{=}}512$, $K{{=}}20$). "
        rf"$^\ddagger$Per-slide exceedance rates are estimated on the 20 draws they are tested on, so this is not an extrapolation. Estimated on 5 of the 10 stored draws and tested on the other 5, Max FPR at $b{{=}}512$ is {split(d17, 'K2')} observed at $K{{=}}2$ and {split(d17, 'K5')} at $K{{=}}5$ on C17 (C16: {split(d16, 'K2')} and {split(d16, 'K5')}). "
        rf"\emph{{Panel~B:}} from $K{{=}}1$ to 20, sub-threshold sensitivity falls {drop('C16', 128)} (C16) and {drop('C17', 128)} (C17) at $b{{=}}128$, and {drop('C16', 512)} and {drop('C17', 512)} at $b{{=}}512$. "
        rf"At $b{{=}}512$ the sub-threshold slides carry {loss(d16)} of the 10-draw recall loss on C16 and {loss(d17)} on C17; above $q^*$, recall is {above(d16)} on C16 and {above(d17)} on C17.",
    )
    return _write("t_supp_05_hypergeometric_fit.tex", lines)


def gen_supp_05b_hits_and_baselines() -> Path:
    """Table S5, second part (Panels D, E): hit multiplicity and monotonic coverage baselines."""
    hm = load_json(ALIGN_DIR / "hit_multiplicity_and_test110.json")
    hdiag = load_json(HYPERGEO_DIAG)
    diag = load_json(SUPP_DIAG)["theory"]
    hm16 = hm["camelyon16_round6_48xml_x_10draws"]["cap512"]
    hm17 = hm["camelyon17_50xml_x_10draws"]["unified_r6"]["cap512"]["by_hit_count"]

    def cell(a: dict[str, Any]) -> list[str]:
        return [f"${a['n_slide_draws']}$", f"${a['mean_prob']:.4f}$", f"${a['sens_at_05_5seed_mean']:.1f}\\%$"]

    strata = (
        ("k=0", r"$k{=}0$ tumor patches"),
        ("k=1", r"$k{=}1$ tumor patch"),
        ("k=2", r"$k{=}2$ tumor patches"),
        ("k=3..5", r"$k\in\{3,4,5\}$ tumor patches"),
        ("k>=6", r"$k\ge 6$ tumor patches"),
    )
    rows_d = [row(lbl, *cell(hm16["by_hit_count"][k]), *cell(hm17[k])) for k, lbl in strata]
    rows_d.append(r"\midrule")
    rows_d += [
        row(lbl, *cell(hm16["by_sum_tumor_fraction"][k]), "---", "---", "---")
        for k, lbl in (
            ("sum_tf=0", r"$\sum\text{TF}=0$"),
            ("0<sum_tf<=0.5", r"$0<\sum\text{TF}\le 0.5$"),
            ("0.5<sum_tf<=1.5", r"$0.5<\sum\text{TF}\le 1.5$"),
            ("1.5<sum_tf<=3.0", r"$1.5<\sum\text{TF}\le 3.0$"),
            ("3.0<sum_tf<=10.0", r"$3.0<\sum\text{TF}\le 10.0$"),
            ("sum_tf>10.0", r"$\sum\text{TF}>10.0$"),
        )
    ]
    lines = panel(
        r"Panel D: Hit-multiplicity dilution at $b{=}512$ (10 draws $\times$ XML-annotated positives; unified validation-selection)",
        "lrrrrrr",
        [
            r" & \multicolumn{3}{c}{C16} & \multicolumn{3}{c}{C17} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
            r"Retained tumor patches $k$, or summed tumor fraction & Views & $\bar{\hat{y}}$ & Sens.@0.5 & Views & $\bar{\hat{y}}$ & Sens.@0.5 \\",
        ],
        rows_d,
    )

    mb16 = hdiag["monotonic_baseline_comparison"]["CAMELYON16"]
    mb17 = hdiag["monotonic_baseline_comparison"]["CAMELYON17_LOCO"]
    rows_e = [
        row(
            "Hypergeometric, dev-calibrated (no test AUROC used)",
            *_gof(mb16["hypergeometric_models"]["dev_calibrated"]), *_gof(mb17["hypergeometric_models"]["fold_isolated_ooc_dev"]),
        )
    ]
    for key, lbl in (
        ("min_1_bK_over_N", r"Coverage proxy $\min(1, bK/\tilde{N})$, linear"),
        ("log_bK", r"$\log(bK)$, linear"),
        ("ols_log_b_log_K", r"$\log b + \log K$, linear"),
    ):
        loo = [{k: m["monotonic_baselines_loo"][key][f"loo_{k}"] for k in ("r2", "mae", "pearson_r")} for m in (mb16, mb17)]
        rows_e.append(row(lbl, *_gof(loo[0]), *_gof(loo[1])))
    for key, lbl in (("log_bK", r"$\log(bK)$, logit link"), ("ols_log_b_log_K", r"$\log b + \log K$, logit link")):
        rows_e.append(row(lbl, *_gof(diag["CAMELYON16"]["logit_link_loo"][key]), *_gof(diag["CAMELYON17"]["logit_link_loo"][key])))
    lines += panel(
        r"Panel E: Mean AUROC vs.\ monotonic coverage regressions (20 $(b, K)$ grid points; regressions are scored leave-one-out on the test AUROCs)",
        "lrrrrrr",
        [
            r" & \multicolumn{3}{c}{C16} & \multicolumn{3}{c}{C17} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
            r"Model & $R^2$ & MAE & $r$ & $R^2$ & MAE & $r$ \\",
        ],
        rows_e,
        last=True,
    )
    fpr_d = hdiag["camelyon17_ooc_b512_k1_fpr_decomposition"]
    val_list = ", ".join(f"{fpr_d['per_center'][f'center_{c}']['val_single_draw_fpr_pct']:.2f}\\%" for c in range(5))
    lo_nc4, hi_nc4 = fpr_d["non_center4_test_fpr_range_pct"]
    per_seed = [" / ".join(f"{h[k]['sens_at_05_per_seed_avg']:.1f}" for k, _ in strata) for h in (hm16["by_hit_count"], hm17)]
    _write_note(
        "t_supp_05b_hits_and_baselines",
        rf"\emph{{Panel~D}} thresholds the five-seed mean probability of each view. Averaging per-seed sensitivities, as in Panel~B and the other tables, gives {per_seed[0]}\% on C16 and {per_seed[1]}\% on C17 for $k{{=}}0$, 1, 2, 3--5, and $\ge 6$. "
        r"\emph{Panel~E:} the logit-link rows regress logit(AUROC), which saturates as AUROC does. Each regression uses the other 19 test AUROCs, whereas the hypergeometric model uses tumor masks but no test AUROC. "
        rf"C17 $b{{=}}512, K{{=}}1$ OOC FPR drift: val.\ single-draw FPR = ({val_list}; wtd.\ {fpr_d['val_single_draw_fpr_weighted_pct']:.2f}\%), mean-field $K{{=}}1$ shrinkage = {fpr_d['ooc_meanfield_k1_noisy_or_fpr_weighted_pct']:.2f}\%, vs.\ empirical test {fpr_d['test_empirical_single_draw_fpr_pooled_pct']:.2f}\% (Center~4 = {fpr_d['center4_test_fpr_pct']:.2f}\%, Centers~0--3 = {lo_nc4:.2f}--{hi_nc4:.2f}\%).",
    )
    return _write("t_supp_05b_hits_and_baselines.tex", lines)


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


C17_ARCHS = (("abmil_unified", "ABMIL (unified)"), ("transmil", "TransMIL"), ("dsmil", r"DSMIL (\texttt{bag\_only})"))
C17_METRICS = (
    ("auroc", "AUROC"), ("bacc", "BAcc"), ("sens", "Sens."), ("spec", "Spec."), ("small_sens", "Small (95)"),
    ("micro_sens", "Micro (59)"), ("ece", "ECE"), ("brier", "Brier"), ("nll", "NLL"),
)


def _dec(metric: str) -> int:
    return 4 if metric in ("ece", "brier", "nll") else 2


def gen_supp_08_c17_unified_ckpt() -> Path:
    """Table S8, first part: Panel A, two independent C17 ABMIL training runs; Panel B, the 2x2 cells of three architectures."""
    d = load_json(AUDIT_DIR / "theory_and_debt/c17_unified_checkpoint_comparison.json")
    archs = load_json(HIER_TRUTH)["camelyon17_three_arch"]["architectures"]
    first, second = d["legacy"]["cells"], d["unified_r6"]["cells"]
    diff = {m: _contrast_map(d["direct_new_minus_old"][m]) for m in ("auroc", "bacc", "spec", "sens")}

    def change(m: str, key: str) -> str:
        e = diff[m][f"new_minus_old|{key}"]
        return f"{fmt_delta(e['delta'], p_holm=e['p_holm'])} {{{CI_FONT}({fmt_p(e['p_holm'])})}}"

    rows_a = [
        row(
            lbl,
            f"${first[k]['auroc']['estimate']:.2f}$ / ${second[k]['auroc']['estimate']:.2f}$", change("auroc", k),
            f"${first[k]['bacc']['estimate']:.2f}$ / ${second[k]['bacc']['estimate']:.2f}$", change("bacc", k),
            f"${first[k]['spec']['estimate']:.2f}$ / ${second[k]['spec']['estimate']:.2f}$", change("spec", k),
            change("sens", k), fmt_prob(second[k]["ece"]),
        )
        for k, lbl in (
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
        )
    ]
    lines = panel(
        r"Panel A: C17 ABMIL, two independent training runs with the same nominal seeds (first run: initial rule, ep.\ 0--19; second run: unified rule, ep.\ 5--19; $\Delta$ is second minus first, $p_{\mathrm{H}}$ in parentheses)",
        "lrrrrrrrr",
        [
            r" & \multicolumn{2}{c}{AUROC} & \multicolumn{2}{c}{BAcc} & \multicolumn{2}{c}{Spec.} & Sens. & ECE \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-8}\cmidrule(lr){9-9}",
            r"Condition & First / second & $\Delta$ & First / second & $\Delta$ & First / second & $\Delta$ & $\Delta$ & Second \\",
        ],
        rows_a,
    )
    rows_b = []
    for i, (ak, albl) in enumerate(C17_ARCHS):
        if i:
            rows_b.append(r"\midrule")
        for j, cell in enumerate(("Full@512", "Full@Full", "Dyn512@512", "Dyn512@Full")):
            cv = archs[ak]["factorial_2x2"]["cells"][cell]
            rows_b.append(row(albl if j == 0 else "", rf"\texttt{{{cell}}}", *(fmt_prob(cv[m]["estimate"], _dec(m)) for m, _ in C17_METRICS)))
    lines += panel(
        r"Panel B: $2\times 2$ training$\times$inference cells on C17 LOCO (\texttt{training@inference}; contrasts follow in the continued table)",
        "llrrrrrrrrr",
        row("Architecture", "Cell", *(lbl for _, lbl in C17_METRICS)),
        rows_b,
        last=True,
    )
    rule = load_json(SUPP_DIAG)["c17_rule_only_change"]
    shift = {m: [fmt_delta(c["dyn512_infer_full"][m]["estimate"] - c["ref_full"][m]["estimate"]) for c in (first, second)] for m in ("auroc", "bacc", "spec")}
    shift["ece"] = [fmt_delta(c["dyn512_infer_full"]["ece"] - c["ref_full"]["ece"], decimals=4) for c in (first, second)]
    n_sig = {m: sum(e["p_holm"] < 0.05 for e in diff[m].values()) for m in diff}
    _write_note(
        "t_supp_08_c17_unified_ckpt",
        rf"Note: Panel~A does not isolate the selection rule. Applying the unified rule to the training histories of the first run leaves at least {rule['same_epoch']} of its {rule['n_models']} checkpoints unchanged ({rule['tied_with_same_epoch']} more tie and cannot be resolved, {rule['different_epoch']} differ), so the shifts mostly reflect retraining. "
        rf"Holm-significant changes: AUROC {n_sig['auroc']}/11, Sens.\ {n_sig['sens']}/11, Spec.\ {n_sig['spec']}/11, BAcc {n_sig['bacc']}/11. "
        rf"M2 minus full bag in the first / second run: $\Delta$AUROC {' / '.join(shift['auroc'])}, $\Delta$BAcc {' / '.join(shift['bacc'])}, $\Delta$Spec.\ {' / '.join(shift['spec'])}, $\Delta$ECE {' / '.join(shift['ece'])}; the ECE cost of dynamic training repeats, whereas its fixed-threshold cost varies with retraining. All other C17 ABMIL results use the second run.",
    )
    return _write("t_supp_08_c17_unified_ckpt.tex", lines)


def gen_supp_08b_c17_contrasts() -> Path:
    """Table S8, second part: Panel B contrasts (expansion, M2 Raw, DiD) with two-layer CIs, seed SD, sign, and both tests."""
    hier = load_json(HIER_TRUTH)["camelyon17_three_arch"]
    archs, jh = hier["architectures"], hier["joint_3arch_holm"]

    def pm(blk: dict[str, Any], d: int) -> str:
        return stack_cells(f"$\\pm{blk['seed_sd']:.{d}f}$", f"({blk['sign_agreement']['label']})")

    def tested(blocks: dict[str, dict[str, Any]], fam: dict[str, Any], ak: str, d: int) -> tuple[str, str]:
        """(two-layer CI cell, stacked bootstrap / t-test Holm p) for one architecture."""
        p_boot, p_seed = fam[ak]["p_holm_2layer"], seed_t_holm(blocks)[ak]
        blk = blocks[ak]
        return fmt_delta_two_tests(blk["estimate"], p_boot, p_seed, d, ci=blk["ci_95_2layer"]), stack_cells(fmt_p(p_boot), fmt_p(p_seed))

    rows = []
    for i, (ak, albl) in enumerate(C17_ARCHS):
        if i:
            rows.append(r"\midrule")
        for j, (m, mlbl) in enumerate(C17_METRICS):
            d = _dec(m)
            fac = archs[ak]["factorial_2x2"]
            exp = [fmt_delta_stacked_ci(fac[k][m]["estimate"], fac[k][m]["ci_95_2layer"], decimals=d) for k in ("full_expansion", "dyn_expansion")]
            raw = {k: archs[k]["m2_raw_vs_full_raw"][m] for k, _ in C17_ARCHS}
            did = {k: archs[k]["factorial_2x2"]["did_interaction"][m] for k, _ in C17_ARCHS}
            raw_cell, raw_p = tested(raw, jh["m2_raw_vs_full_raw_3arch"][m], ak, d)
            did_cell, did_p = tested(did, jh["did_interaction_3arch"][m], ak, d)
            ci1 = did[ak]["ci_95_1layer"]
            rows.append(row(
                albl if j == 0 else "", mlbl, *exp, raw_cell, pm(raw[ak], d), raw_p,
                did_cell, f"{{{CI_FONT}[${fmt_signed(ci1[0], d)}$, ${fmt_signed(ci1[1], d)}$]}}", pm(did[ak], d), did_p,
            ))
    lines = panel(
        r"Panel B (continued): within-model bag expansion, M2 Raw vs.\ full bag, and $2\times 2$ DiD (two-layer 95\% CIs in brackets below each estimate; $B{=}5{,}000$)",
        "llrrrrrrrrr",
        [
            r" & & \multicolumn{2}{c}{Expansion, full $-$ 512} & \multicolumn{3}{c}{M2 Raw (\texttt{Dyn512@Full} $-$ \texttt{Full@Full})} & \multicolumn{4}{c}{$2\times 2$ DiD (\texttt{Dyn} $-$ \texttt{Full} expansion)} \\",
            r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(lr){8-11}",
            r"Architecture & Metric & \texttt{Full} & \texttt{Dyn512} & $\Delta$ [2-layer CI] & Seed SD (sign) & $p_{\mathrm{H}}$ & DiD [2-layer CI] & 1-layer CI & Seed SD (sign) & $p_{\mathrm{H}}$ \\",
        ],
        rows,
        last=True,
    )
    p1 = " / ".join(f"{jh['did_interaction_3arch']['sens'][ak]['p_holm_1layer']:.3f}" for ak, _ in C17_ARCHS)
    _write_note(
        "t_supp_08b_c17_contrasts",
        rf"$p_{{\mathrm{{H}}}}$ cells give the Holm-adjusted $p$ of the two-layer (seed $\times$ patient-cluster) bootstrap above that of the seed-level paired $t$-test (df${{=}}4$), each over the three architectures. Bold: both below 0.05; $^\circ$only the bootstrap, which is optimistic with five seeds. ``Sign'' counts the seeds that share the sign of the mean. Brackets are not multiplicity-adjusted; the 1-layer CI fixes the five seeds and resamples patients only (1-layer $p_{{\mathrm{{H}}}}$ of the Sens.\ DiD: {p1}). For ECE, Brier, and NLL, positive values mean worse calibration.",
    )
    return _write("t_supp_08b_c17_contrasts.tex", lines)


def gen_supp_09_m2_calib_full() -> Path:
    """Table S9, first part: Panel A, raw and fitted calibration on both cohorts; Panel B, Platt lambda ablation."""
    m2 = load_json(AUDIT_DIR / "m2_calibration/summary.json")
    c17_u = load_json(ALIGN_DIR / "c17_unified_r6_full_alignment.json")["table4_and_s9_and_fig4b"]
    full_ctrl = load_json(HIER_TRUTH)["l2_platt_vs_raw_audit"]["full_platt_vs_full_raw_c17"]
    mech = load_json(CONSOLIDATED_TRUTH)["C003_m2_2x2_did_and_mechanism"]["CAMELYON16"]["architectures"]
    cb = m2["calibration_benchmark"]

    def abc(p: dict[str, dict[str, float]], keys: str = "abc") -> str:
        a, *rest = (float(p[k]["median"]) for k in keys)
        return "$(" + ",\\; ".join([f"{a:.2f}", *map(fmt_signed, rest)]) + ")$"

    def methods(ds: str, arch: str, regime: str) -> dict[str, dict[str, Any]]:
        src = c17_u["c17_abmil_calibration_benchmark"] if (ds, arch) == ("CAMELYON17", "abmil") else cb[ds]
        return src[f"{arch}__{regime}"]["methods"]

    def metric_row(group: str, method: str, r: dict[str, Any]) -> str:
        long_t = r["tertiles"]["long"]
        return row(
            group, method, fmt_est(r["auroc"]), fmt_est(r["bacc"]), fmt_prob(r["brier"]), fmt_prob(r["ece"]), fmt_prob(r["nll"]),
            fmt_prob(long_t["ece"]), fmt_est(long_t["fpr_05"], decimals=1), abc(r["params"]),
        )

    fitted = (("raw", "Raw"), ("ts", "TS"), ("platt", "L2-Platt"), ("bscal_full", "BS-Cal"))
    rows_a: list[str] = []
    for arch, lbl in (("abmil", "ABMIL"), ("transmil", "TransMIL"), ("dsmil", "DSMIL")):
        rows_a.append(metric_row(f"C16 {lbl}", "Full-bag training, Raw", methods("CAMELYON16", arch, "Ref_full_fullval")["raw"]))
        rows_a += [metric_row("", f"M2, {ml}", methods("CAMELYON16", arch, "M2_dyn512_fullval")[mk]) for mk, ml in fitted]
        rows_a.append(r"\midrule")
    for ak, arch, lbl in (("abmil_unified", "abmil", "ABMIL"), ("transmil", "transmil", "TransMIL"), ("dsmil", "dsmil", "DSMIL")):
        full = methods("CAMELYON17", arch, "Ref_full_fullval")
        rows_a.append(metric_row(f"C17 {lbl}", "Full-bag training, Raw", full["raw"]))
        rows_a.append(metric_row("", "Full-bag training, L2-Platt", full["platt"]))
        fc = full_ctrl[ak]
        rows_a.append(row(
            "", r"\quad $\Delta$ (L2-Platt $-$ Raw)", "$0.00$", fmt_delta(fc["bacc"]["estimate"]),
            *(fmt_delta(fc[m]["estimate"], decimals=4) for m in ("brier", "ece", "nll")),
            rf"\multicolumn{{3}}{{r}}{{ECE: sign {fc['ece']['sign_agreement']['label']}, two-layer $p$ {fmt_p(fc['ece']['p_2layer'])}}}",
        ))
        rows_a.append(r"\midrule")
    for arch, regime, lbl in (
        ("dsmil_official", "M2_dyn512_fullval", r"C17 DSMIL (\texttt{dual})"),
        ("abmil", "M1_cap512_10draw_matchedval", "C17 ABMIL"),
    ):
        prefix = "M2" if regime.startswith("M2") else "10-draw cap-512"
        r = methods("CAMELYON17", arch, regime)
        rows_a += [metric_row(lbl if i == 0 else "", f"{prefix}, {ml}", r[mk]) for i, (mk, ml) in enumerate(fitted)]
        rows_a.append(r"\midrule")
    lines = panel(
        r"Panel A: Raw and validation-fitted calibration (C16: full-bag training vs.\ M2; C17: full-bag controls, M2 DSMIL dual stream, and 10-draw ABMIL; C17 M2 with \texttt{bag\_only} is in Table~4)",
        "llrrrrrrrr",
        [
            r" & & & & & & & \multicolumn{2}{c}{Long-bag tertile} & \\",
            r"\cmidrule(lr){8-9}",
            row("Cohort / Arch.", "Training / Inference, Method", "AUROC", "BAcc", "Brier", "ECE", "NLL", "ECE", "FPR", r"Median $(a,\beta_0,c)$"),
        ],
        rows_a[:-1],
    )
    rows_b: list[str] = []
    for ds, arch, lbl in (("CAMELYON16", "abmil", "C16 M2 ABMIL"), ("CAMELYON17", "abmil", "C17 M2 ABMIL"), ("CAMELYON17", "dsmil", "C17 M2 DSMIL")):
        ab = c17_u["c17_abmil_l2_ablation"] if (ds, arch) == ("CAMELYON17", "abmil") else m2["l2_ablation"][ds][arch]
        for i, (lk, llbl) in enumerate((
            ("platt_l2_0", "$0$"), ("platt_l2_1e-3", "$10^{-3}$"), ("platt_l2_1e-2", "$10^{-2}$ (default)"),
            ("platt_l2_1e-1", "$10^{-1}$"), ("platt_l2_1.0", "$1.0$"), ("platt_l2_cv", r"$\lambda_{\mathrm{CV}}$"),
        )):
            v = ab[lk]
            rows_b.append(row(
                lbl if i == 0 else "", llbl, *(fmt_est(v[m]) for m in ("auroc", "bacc", "spec")),
                *(fmt_prob(v[m]) for m in ("brier", "ece", "nll")), abc(v["params"], "ab"),
            ))
        rows_b.append(r"\midrule")
    lines += panel(
        r"Panel B: $\lambda$ ablation for L2-Platt ($az{+}\beta_0$) on M2",
        "llrrrrrrr",
        row("Model", r"$\lambda$", "AUROC", "BAcc", "Spec.", "Brier", "ECE", "NLL", r"Median $(a,\beta_0)$"),
        rows_b[:-1],
        last=True,
    )
    neg = {k: " / ".join(f"${mech[a]['mechanism_diagnostics']['neg_logit'][k]:.2f}$" for a in ("abmil", "transmil", "dsmil")) for k in ("ref_mean", "dyn_mean")}
    diag = load_json(SUPP_DIAG)
    hits = {a: f"{v['n_at_bound']}/{v['n_models']}" for a, v in diag["c16_m2_ts_at_bound"].items()}
    mass = {a: (v["raw"], v["l2_platt"]) for a, v in diag["c17_equal_mass_ece"].items()}

    def mass_change(arch: str) -> str:
        return rf"${mass[arch][0]:.4f}\to {mass[arch][1]:.4f}$"

    assert all(mass[a][1] > mass[a][0] for a in ("transmil", "dsmil"))  # "rises" in the note below
    _write_note(
        "t_supp_09_m2_calib_full",
        rf"AUROC is computed on logits, so TS and Platt leave it unchanged. On C16 M2, unregularized TS hits the search bound $a{{=}}1/T{{=}}10.0$ in {hits['transmil']} TransMIL, {hits['dsmil']} DSMIL, and {hits['abmil']} ABMIL seeds, which causes the NLL spikes. "
        rf"Mean C16 negative-slide logits on full bags (ABMIL / TransMIL / DSMIL): {neg['ref_mean']} after full-bag training and {neg['dyn_mean']} after dynamic-512 training. "
        r"On C16, dynamic training raises raw NLL for ABMIL but lowers it for TransMIL and DSMIL. "
        rf"For the C17 full-bag controls, equal-mass 10-bin ECE likewise rises under L2-Platt on TransMIL ({mass_change('transmil')}, ${mass['transmil'][1] - mass['transmil'][0]:+.4f}$) and DSMIL ({mass_change('dsmil')}, ${mass['dsmil'][1] - mass['dsmil'][0]:+.4f}$; ABMIL {mass_change('abmil')}).",
    )
    return _write("t_supp_09_m2_calib_full.tex", lines)


def gen_supp_09b_symmetric_and_24_settings() -> Path:
    """Table S9, second part: Panel C, Dyn+Platt minus Full+Platt; Panel D, Raw -> L2-Platt in all 24 fitted settings."""
    c17_h = load_json(HIER_TRUTH)["camelyon17_three_arch"]
    archs, jh, tost = c17_h["architectures"], c17_h["joint_3arch_holm"], c17_h["dsmil_bacc_tost"]
    metrics = (("bacc", 2), ("sens", 2), ("spec", 2), ("small_sens", 2), ("micro_sens", 2), ("ece", 4), ("brier", 4), ("nll", 4))
    rules = (
        (r"$\tau{=}0.5$", "symmetric_calibration_tau05", "dyn_platt_minus_full_platt_tau05_3arch"),
        (r"val Spec$\ge$95\%", "symmetric_calibration_val_spec95", "dyn_platt_minus_full_platt_val_spec95_3arch"),
    )

    def cell(ak: str, part: str, fam: str, m: str, d: int) -> str:
        """Estimate, two-layer CI, and bootstrap / t-test Holm p, one above the other."""
        if m not in jh[fam]:
            return "---"
        blocks = {k: archs[k][part]["dyn_platt_minus_full_platt"][m] for k, _ in C17_ARCHS}
        p_boot, p_seed, blk = jh[fam][m][ak]["p_holm_2layer"], seed_t_holm(blocks)[ak], blocks[ak]
        top = fmt_delta_two_tests(blk["estimate"], p_boot, p_seed, d)
        lo, hi = (fmt_signed(v, d) for v in blk["ci_95_2layer"])
        return stack_cells(top, f"[${lo}$, ${hi}$]", f"{fmt_p(p_boot)} / {fmt_p(p_seed)}")

    rows_c: list[str] = []
    for ak, albl in C17_ARCHS:
        for i, (rlbl, part, fam) in enumerate(rules):
            rows_c.append(row(albl if i == 0 else "", rlbl, *(cell(ak, part, fam, m, d) for m, d in metrics)))
        rows_c.append(r"\midrule")
    lines = panel(
        r"Panel C: C17 symmetric comparison, \texttt{Dyn512+Platt} $-$ \texttt{Full+Platt} (below each estimate: two-layer 95\% CI; $p_{\mathrm{H}}$ of the two-layer bootstrap / seed-level paired $t$-test)",
        "llrrrrrrrr",
        row("Architecture", "Operating point", r"$\Delta$BAcc", r"$\Delta$Sens.", r"$\Delta$Spec.", r"$\Delta$Small (95)", r"$\Delta$Micro (59)", r"$\Delta$ECE", r"$\Delta$Brier", r"$\Delta$NLL"),
        rows_c[:-1],
    )

    regimes = {
        "M2_dyn512_fullval": "M2 (dynamic-512 training)",
        "KCenter512_matchedval": "$k$-center 512",
        "M1_cap512_matchedval": "Cap-512, 1 draw",
        "M1_cap512_10draw_matchedval": "Cap-512, 10-draw Mean",
    }
    cols = (("bacc", 2), ("small_sens", 2), ("brier", 4), ("ece", 4), ("nll", 4))
    settings, n_small, rows_d, prev = platt_settings(MATCHED_SETTINGS), 0, [], None
    for (cohort, arch, regime), (raw, platt) in zip(MATCHED_SETTINGS, settings):
        won = platt_wins(raw, platt)
        n_small += platt["small_sens"] < raw["small_sens"] - 1e-9
        head = f"C{cohort[-2:]} {dict(abmil='ABMIL', transmil='TransMIL', dsmil='DSMIL')[arch]}"
        if prev and prev[:3] != head[:3]:
            rows_d.append(r"\midrule")
        core = r"$^\ast$" if (cohort, arch, regime) in SHIFTED_SETTINGS else ""
        rows_d.append(row(
            head if head != prev else "", regimes[regime] + core, *(f"${raw[m]:.{d}f}\\to{platt[m]:.{d}f}$" for m, d in cols),
            f"{sum(won[k] for k in ('bacc', 'brier4', 'ece', 'nll'))}/4",
        ))
        prev = head
    n = platt_improvement_counts(MATCHED_SETTINGS)
    c16_mild = [x for k, x in zip(MATCHED_SETTINGS, settings) if k[0] == "CAMELYON16" and not k[2].startswith("M1")]
    rows_d += [r"\midrule", row(
        r"\multicolumn{2}{@{}l}{Settings improved by L2-Platt (Brier unrounded)}", f"{n['bacc']}/24",
        f"{sum(p['small_sens'] > r['small_sens'] + 1e-9 for r, p in settings)}/24", f"{n['brier']}/24", f"{n['ece']}/24", f"{n['nll']}/24", "",
    )]
    lines += panel(
        r"Panel D: Raw$\to$L2-Platt ($\lambda{=}10^{-2}$) in all 24 shifted settings fitted on validation scores of their own deployment regime ($^\ast$the ten settings of Table~4B)",
        "llrrrrrr",
        row("Cohort / Arch.", "Deployment regime", "BAcc", "Small", "Brier", "ECE", "NLL", "Better"),
        rows_d,
        last=True,
    )
    t1, t2 = tost["one_layer_case_cluster"], tost["two_layer_seed_x_case_cluster"]
    p1 = [fmt_p(jh["dyn_platt_minus_full_platt_tau05_3arch"]["bacc"][ak]["p_holm_1layer"]) for ak, _ in C17_ARCHS]
    sd = [f"$\\pm{archs[ak]['symmetric_calibration_tau05']['dyn_platt_minus_full_platt']['bacc']['seed_sd']:.2f}$" for ak, _ in C17_ARCHS]
    _write_note(
        "t_supp_09b_symmetric_and_24_settings",
        rf"Panel~C uses the bolding rule of Table~4A: bold if both tests pass Holm over the three architectures (no cell does), $^\circ$if only the bootstrap does. With the five seeds held fixed (1-layer patient bootstrap), $\Delta$BAcc at $\tau{{=}}0.5$ has $p_{{\mathrm{{H}}}}$ of {' / '.join(p1)}; its seed SD is {' / '.join(sd)}. "
        rf"DSMIL BAcc TOST ($\alpha{{=}}0.05$, 90\% CI): 1-layer [${fmt_signed(t1['ci_90'][0])}$, ${fmt_signed(t1['ci_90'][1])}$], smallest claimable equivalence margin $\pm {t1['min_claimable_equiv_bound_pp']:.2f}$\,pp; 2-layer [${fmt_signed(t2['ci_90'][0])}$, ${fmt_signed(t2['ci_90'][1])}$], $\pm {t2['min_claimable_equiv_bound_pp']:.2f}$\,pp. "
        rf"Panel~D: ``Better'' counts BAcc, four-decimal Brier, ECE, and NLL. Small-lesion sensitivity falls in {n_small}/24 settings. In the six C16 M2 and C16 $k$-center settings, L2-Platt raises ECE in {sum(b['ece'] > a['ece'] for a, b in c16_mild)} and NLL in {sum(b['nll'] > a['nll'] for a, b in c16_mild)}.",
    )
    return _write("t_supp_09b_symmetric_and_24_settings.tex", lines)


def gen_supp_10_dsmil_official() -> Path:
    """Table S10: DSMIL bag_only vs dual_avg_logits in 18 conditions (AUROC, BAcc, Spec., Sens., ECE) and the avg_probs check."""
    d = load_json(AUDIT_DIR / "theory_and_debt/dsmil_inference_check.json")
    c10 = load_json(CONSOLIDATED_TRUTH)["C010_dsmil_readout_check"]
    conds = (
        ("full", "Full bag"),
        ("CLAM100", "CLAM100"),
        ("K1", "Keep largest (K1)"),
        ("cap512", "Cap-512 (1 draw)"),
        ("cap2048", "Cap-2048 (1 draw)"),
        ("cap512_10draw_mean", "Cap-512 (10-draw Mean)"),
        ("cap512_10draw_max", "Cap-512 (10-draw Max)"),
        ("cap512_10draw_or", "Cap-512 (10-draw Noisy-OR)"),
        ("kcenter512", "$k$-center 512"),
    )
    tested = ("auroc", "bacc", "spec")
    diff = {co: {m: _contrast_map(d[co]["contrasts"][m]) for m in tested} for co in ("CAMELYON16", "CAMELYON17")}

    def pair(a: dict[str, Any], b: dict[str, Any], m: str) -> str:
        if m == "ece":
            return f"{fmt_prob(a[m])} / {fmt_prob(b[m])}"
        return f"{fmt_est(a[m]['estimate'])} / {fmt_est(b[m]['estimate'])}"

    def change(e: dict[str, Any]) -> str:
        return f"{fmt_delta(e['delta'], p_holm=e['p_holm'])} {{{CI_FONT}({fmt_p(e['p_holm'])})}}"

    rows_a: list[str] = []
    for co, clbl in (("CAMELYON16", "C16"), ("CAMELYON17", "C17")):
        cells = d[co]["cells"]
        for i, (ck, klbl) in enumerate(conds):
            bag, dual = cells[f"bag_only|{ck}"], cells[f"avg_logits|{ck}"]
            rows_a.append(row(
                clbl if i == 0 else "", klbl,
                *(c for m in tested for c in (pair(bag, dual, m), change(diff[co][m][f"avg_logits_minus_bag|{ck}"]))),
                pair(bag, dual, "sens"), pair(bag, dual, "ece"),
            ))
        rows_a.append(r"\midrule")
    lines = panel(
        r"Panel A: \texttt{bag\_only} / \texttt{dual\_avg\_logits} in each cell; $\Delta$ is dual minus bag, with $p_{\mathrm{Holm}}$ in parentheses",
        "llrrrrrrrr",
        [
            r" & & \multicolumn{2}{c}{AUROC} & \multicolumn{2}{c}{BAcc} & \multicolumn{2}{c}{Spec.} & Sens. & ECE \\",
            r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-9}\cmidrule(lr){10-10}",
            r"Cohort & Condition & Bag / dual & $\Delta$ & Bag / dual & $\Delta$ & Bag / dual & $\Delta$ & Bag / dual & Bag / dual \\",
        ],
        rows_a[:-1],
    )
    rows_b = []
    for co, clbl in (("CAMELYON16", "C16"), ("CAMELYON17", "C17")):
        fl = c10[co]["cells_by_policy_and_mode"]["full"]
        rows_b.append(row(clbl, "Full bag", *(pair(fl["avg_probs"], fl["avg_logits"], m) for m in (*tested, "sens", "ece"))))
    lines += panel(
        r"Panel B: upstream probability-averaged readout, \texttt{avg\_probs} $= 0.5[\sigma(z_{\mathrm{bag}})+\sigma(z_{\max})]$ / \texttt{dual\_avg\_logits}",
        "llrrrrr",
        row("Cohort", "Condition", "AUROC", "BAcc", "Spec.", "Sens.", "ECE"),
        rows_b,
        last=True,
    )

    def dual(co: str, m: str) -> list[dict[str, Any]]:
        return [diff[co][m][f"avg_logits_minus_bag|{k}"] for k, _ in conds]

    def plain(e: dict[str, Any]) -> str:
        return f"${fmt_signed(e['delta'])}$ [${fmt_signed(e['ci_95'][0])}$, ${fmt_signed(e['ci_95'][1])}$]"

    n_sig = {(co, m): sum(e["p_holm"] < 0.05 for e in dual(co, m)) for co in diff for m in tested}
    auroc17 = dual("CAMELYON17", "auroc")
    full17 = {m: diff["CAMELYON17"][m]["avg_logits_minus_bag|full"] for m in ("bacc", "spec")}
    _write_note(
        "t_supp_10_dsmil_official",
        rf"The two readouts are not interchangeable at a fixed threshold. No AUROC difference is Holm-significant ({n_sig['CAMELYON16', 'auroc'] + n_sig['CAMELYON17', 'auroc']}/18; largest ${fmt_signed(max(e['delta'] for e in auroc17))}$), but on C17 the dual readout differs significantly from \texttt{{bag\_only}} in BAcc in {n_sig['CAMELYON17', 'bacc']}/9 and in specificity in {n_sig['CAMELYON17', 'spec']}/9 conditions (C16: {n_sig['CAMELYON16', 'bacc']}/9 and {n_sig['CAMELYON16', 'spec']}/9). "
        rf"On C17 full bags the changes are {plain(full17['bacc'])} (BAcc) and {plain(full17['spec'])} (specificity). All other tables use \texttt{{bag\_only}}. "
        rf"Holm correction covers the {len(d['CAMELYON17']['contrasts']['auroc'])} contrasts per cohort and metric in this file, including those against \texttt{{avg\_probs}} (Table~S18).",
    )
    return _write("t_supp_10_dsmil_official.tex", lines)


def gen_supp_11_arch_frontend_and_xsel() -> Path:
    """Table S11: Panel A, cross-architecture front ends; Panel B, 128-patch selector matrix; Panel C, C17 top-128 at tau = 0.5."""
    arch = load_json(UNIFIED_DIR / "arch/summary.json")
    xsel_old = load_json(RESULTS / "coverage_selectors_arch/results.json")["per_task"]
    xsel_old["CAMELYON16"] = load_json(UNIFIED_DIR / "architecture.json")
    geo = load_json(UNIFIED_DIR / "geometry.json")
    for r in xsel_old["CAMELYON16"]["auroc"]["contrasts"]:
        if r["id"].startswith("attention:") and r["id"].endswith("-dispersed"):
            g = geo[r["id"][10:-10]]
            r.update(
                delta=g["delta"] / 100.0,
                ci_95=[g["lo"] / 100.0, g["hi"] / 100.0],
                **{"significant_holm_0.05": g.get("holm", 1.0) < 0.05},
            )
    xsel_c17 = load_json(AUDIT_DIR / "theory_and_debt/xsel_c17_fixed.json")
    c17_u = xsel_c17["loco_mean_unified_stats"]
    c17_cmap = _contrast_map(c17_u["contrasts"]["auroc"])
    c17_cnt = xsel_c17["per_center_counts"]["auroc"]

    rows_a = []
    for co in ("16", "17"):
        for model, mlbl in (("transmil", "TransMIL"), ("dsmil", "DSMIL")):
            blk = arch[f"c{co}_{model}"]
            rows_a.append(row(f"C{co}", mlbl, fmt_est(blk["full"]["auc"]), *(
                fmt_delta(blk[p]["delta"], p_holm=blk[p].get("holm")) for p in ("CLAM100", "K1", "512", "1000", "2048", "kcenter", "avg")
            )))
    lines = panel(
        r"Panel A: front-end policies (AUROC, $\Delta$ vs.\ full bag; unified validation selection)",
        "llrrrrrrrr",
        row("Cohort", "Architecture", "Full bag", "CLAM100", "K1", "Cap-512", "Cap-1,000", "Cap-2,048", "$k$-center 512", "Cap-512, 10-draw"),
        rows_a,
    )

    archs = (("attention", "ABMIL"), ("clam", "CLAM-SB"), ("dsmil", "DSMIL"), ("transmil", "TransMIL"))
    sels = ("localized", "stratified", "kcenter", "topk", "topk_self")
    rows_b: list[str] = []
    for tlabel, block in (
        (r"PANDA QWK (Ref$\le$512)", xsel_old["PANDA"]["qwk"]),
        (r"CPTAC BAcc (Ref$\le$512)", xsel_old["NSCLC TCGA→CPTAC"]["balanced_accuracy"]),
        ("C16 AUROC", xsel_old["CAMELYON16"]["auroc"]),
    ):
        rmap = _contrast_map(block["contrasts"])
        for i, (akey, albl) in enumerate(archs):
            deltas = (rmap.get(f"{akey}:{sel}-dispersed") for sel in sels)
            rows_b.append(row(
                tlabel if i == 0 else "", albl, *(fmt_est(100.0 * block["cells"][f"{akey}|{k}"]["mean"]) for k in ("full", "dispersed")),
                *(fmt_delta(e["delta"] * 100.0, sig_holm=e["significant_holm_0.05"]) if e else "---" for e in deltas),
            ))
        rows_b.append(r"\midrule")
    for i, (akey, albl) in enumerate((
        ("abmil_unified", "ABMIL"), ("abmil_legacy", "ABMIL (initial rule)"), ("dsmil", "DSMIL"), ("transmil", "TransMIL"),
    )):
        cells = ["C17 AUROC" if i == 0 else "", albl, *(fmt_est(c17_u["cells"][f"{akey}|{k}"]["auroc"]["estimate"]) for k in ("full", "dispersed"))]
        for sel in sels:
            k = f"{akey}:{sel}-dispersed"
            if k in c17_cmap:
                cnt = c17_cnt.get(k, {})
                counts = f"({cnt.get('centers_same_sign', 0)}/5, {cnt.get('centers_holm_sig', 0)}/5)"
                cells.append(f"{fmt_delta(c17_cmap[k]['delta'], p_holm=c17_cmap[k]['p_holm'])} {{{CI_FONT}{counts}}}")
            else:
                cells.append("---")
        rows_b.append(row(*cells))
    lines += panel(
        r"Panel B: 128-patch selectors ($\Delta$ vs.\ 128 dispersed patches; C17 parentheses: centers with the same sign, centers with Holm significance)",
        "llrrrrrrr",
        row("Task and metric", "Architecture", "Full / Ref.", "Dispersed", "Localized", "Stratified", "$k$-center", "Top-$k$", "Top-$k$ (self)"),
        rows_b,
    )

    cols = (("auroc", 2), ("bacc", 2), ("sens", 2), ("spec", 2), ("ece", 4), ("brier", 4))

    def value(key: str, m: str) -> float:
        v = c17_u["cells"][key][m]
        return float(v["estimate"] if isinstance(v, dict) else v)

    rows_c = [
        row(albl, slbl, *(f"${value(f'{akey}|full', m):.{dec}f}\\to{value(f'{akey}|{sel}', m):.{dec}f}$" for m, dec in cols))
        for akey, albl, sel, slbl in (
            ("abmil_unified", "ABMIL", "topk", "Top-$k$"),
            ("transmil", "TransMIL", "topk", "Top-$k$"),
            ("dsmil", "DSMIL", "topk", "Top-$k$"),
            ("dsmil", "", "topk_self", "Top-$k$ (self)"),
        )
    ]
    lines += panel(
        r"Panel C: C17, full bag $\to$ attention top-128 of the same models ($\tau{=}0.5$; descriptive, not tested against the full bag)",
        "llrrrrrr",
        row("Architecture", "Selector", "AUROC", "BAcc", "Sens.", "Spec.", "ECE", "Brier"),
        rows_c,
        last=True,
    )
    three = ("abmil_unified", "transmil", "dsmil")
    gain = [value(f"{a}|topk", "auroc") - value(f"{a}|full", "auroc") for a in three]
    loss = [value(f"{a}|full", "spec") - value(f"{a}|topk", "spec") for a in three]
    ece = [value(f"{a}|topk", "ece") for a in three]
    _write_note(
        "t_supp_11_arch_frontend_and_xsel",
        r"Top-$k$ keeps the 128 patches with the highest attention over the whole encoded bag, ranked by the gated-attention reference ABMIL of the same seed (C17: initial-rule checkpoints); ``self'' ranks by the evaluated model's own attention (CLAM-SB and DSMIL only). Both encode every patch first and so save no encoding time. "
        rf"On C17, reference-ranked top-128 raises AUROC by {min(gain):.1f}--{max(gain):.1f} points over the full bag, but lowers specificity by {min(loss):.1f}--{max(loss):.1f} points and raises ECE to {min(ece):.2f}--{max(ece):.2f}.",
    )
    return _write("t_supp_11_arch_frontend_and_xsel.tex", lines)


SPEC95_RULES = {
    "midpoint": "Midpoint of negatives (used)",
    "lower": "Lower end of interval",
    "next_score": "Midpoint to next score",
    "upper": "Upper end of interval",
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
    """Table S12, first part: Panel A, random caps and Patho-Bench 2,048; Panel B, validation-set threshold transfer."""
    caps = load_json(UNIFIED_DIR / "caps/summary.json")
    pb = load_json(UNIFIED_DIR / "pb/summary.json")
    recal = load_json(UNIFIED_DIR / "recalibration/summary.json")
    c17_s12 = load_json(ALIGN_DIR / "c17_unified_r6_full_alignment.json")["table_s4_s7_s12"]
    c17_maps = [_contrast_map(c17_s12["bootstrap_original_500"]["contrasts"][m]) for m in ("auroc", "bacc", "small_sens")]
    c17_tr = c17_s12["threshold_recalibration"]

    def cohort_cells(auroc: dict[str, Any], bacc: dict[str, Any], small: dict[str, Any]) -> list[str]:
        return [
            fmt_delta_stacked_ci(auroc["estimate"], ci=(auroc["ci_low"], auroc["ci_high"])),
            fmt_delta(bacc["estimate"]), fmt_delta(small["estimate"]),
        ]

    def c17_cells(cid: str) -> list[str]:
        a, b, sm = (m[cid] for m in c17_maps)
        return [
            fmt_delta_stacked_ci(a["delta"], ci=tuple(a["ci_95"]), p_holm=a["p_holm"]),
            fmt_delta(b["delta"], p_holm=b["p_holm"]), fmt_delta(sm["delta"], p_holm=sm["p_holm"]),
        ]

    c16 = ("CAMELYON16_UNI2", "CAMELYON16_Virchow2")
    rows_a = []
    for key, lbl in (
        ("cap2048", "M1 random cap 2,048"), ("cap1000", r"M1 random cap 1,000 (GigaPath$^*$)"),
        ("cap512", "M1 random cap 512"), ("cap128", "M1 random cap 128"),
    ):
        blocks = [caps["random_caps"][co][key] for co in c16]
        rows_a.append(row(
            lbl, *(c for r in blocks for c in cohort_cells(*(r[f"d_{m}_vs_full"] for m in ("auroc", "bacc", "small_sens")))),
            *c17_cells(f"ref_{key}_vs_ref_full"),
        ))
    rows_a.append(r"\midrule")
    for key, cid17, lbl in (
        ("Matched: train 2048, infer 2048 - full", "pb2048_2048_vs_ref_full", r"Patho-Bench matched 2,048 $-$ full$^\P$"),
        ("M2: train 2048, infer full - full", "pb2048_full_vs_ref_full", r"Patho-Bench M2, full $-$ full$^\P$"),
        ("M3: train 2048, infer full - infer 2048", "pb2048_full_vs_pb2048_2048", r"Patho-Bench M3, full $-$ 2,048"),
    ):
        blocks = [pb[co]["contrasts"][key] for co in c16]
        rows_a.append(row(lbl, *(c for r in blocks for c in cohort_cells(r["auroc"], r["bacc"], r["small_sens"])), *c17_cells(cid17)))
    lines = panel(
        r"Panel A: M1 random caps (2,048 to 128) and Patho-Bench 2,048-patch training ($\Delta$ vs.\ full bag unless stated; 95\% CI below $\Delta$AUROC)",
        "lrrrrrrrrr",
        [
            r" & \multicolumn{3}{c}{CAMELYON16 UNI2-h} & \multicolumn{3}{c}{CAMELYON16 Virchow2} & \multicolumn{3}{c}{CAMELYON17 LOCO} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
            row("Policy / Contrast", *([r"$\Delta$AUROC", r"$\Delta$BAcc", r"$\Delta$Small"] * 3)),
        ],
        rows_a,
    )

    rules = (("fixed_05", r"$\tau{=}0.5$"), ("youden_recal", "Youden"), ("spec95_recal", r"Spec$\ge$95\%"))
    any_contrast = "K1 vs full"  # every contrast stores the same full-bag reference
    rows_b = [
        row("Full bag (ref.)" if i == 0 else "", rlbl, *(c for src in (recal["CAMELYON16"], c17_tr) for c in (
            f"${src[any_contrast][reg]['tau_b_median']:.2f}$", fmt_est(src[any_contrast][reg]["bacc_b"]), "---", "---",
            f"${src[any_contrast][reg]['spec_b']:.1f}$", "---",
        )))
        for i, (reg, rlbl) in enumerate(rules)
    ]
    for key, lbl in (
        ("K1 vs full", "Keep largest (K1)"),
        ("M2 infer cap512 vs full", "M1 cap-512, 1 draw"),
        ("M2 infer cap128 vs full", "M1 cap-128, 1 draw"),
        ("M3 train512_dyn vs full (full-val tau)", r"M2 dyn-512 (full-val $\tau$)"),
        ("M3 train512_dyn vs full (cap-val tau)", r"M2 dyn-512 (cap-val $\tau$)"),
    ):
        rows_b.append(r"\midrule")
        for i, (reg, rlbl) in enumerate(rules):
            cells = []
            for src in (recal["CAMELYON16"], c17_tr):
                r = src[key][reg]
                assert abs(r["bacc_b"] - src[any_contrast][reg]["bacc_b"]) < 1e-9
                cells += [
                    f"${r['tau_a_median']:.2f}$", fmt_est(r["bacc_a"]), *(fmt_delta(r[m]["estimate"]) for m in ("bacc", "sens")),
                    f"${r['spec_a']:.1f}$", fmt_delta(r["small_sens"]["estimate"]),
                ]
            rows_b.append(row(lbl if i == 0 else "", rlbl, *cells))
    lines += panel(
        r"Panel B: ABMIL with thresholds re-fitted on validation slides (absolute BAcc and Spec.; $\Delta$ vs.\ full bag under the same rule)",
        "llrrrrrrrrrrrr",
        [
            r" & & \multicolumn{6}{c}{CAMELYON16 UNI2-h} & \multicolumn{6}{c}{CAMELYON17 LOCO} \\",
            r"\cmidrule(lr){3-8}\cmidrule(lr){9-14}",
            row("Policy", "Threshold rule", *(["Median $\\tau$", "BAcc", r"$\Delta$BAcc", r"$\Delta$Sens.", "Spec.", r"$\Delta$Small"] * 2)),
        ],
        rows_b,
        last=True,
    )
    sens = spec95_rule_sensitivity()
    per_draw = {
        c: [fmt_delta((sens[c]["midpoint"][fit] - sens[c]["midpoint"]["full"])[0]) for fit in ("draw_separate", "draw_pooled")]
        for c in sens
    }
    _write_note(
        "t_supp_12_pathobench_multidraw_recal",
        pathobench_c17_rule_note() + r" The M3 row compares one checkpoint with itself and is unaffected. "
        r"$\Delta$BAcc across threshold rules also reflects the shift of the full-bag reference, so Panel~B gives absolute BAcc values. "
        r"It fits each single-draw (cap-512, cap-128) threshold on validation scores pooled over ten draws; fitting every draw separately gives the same direction and similar size "
        rf"(cap-512 $\Delta$BAcc at Spec$\ge$95\%: C16 {per_draw['CAMELYON16'][0]} vs.\ {per_draw['CAMELYON16'][1]}; C17 {per_draw['CAMELYON17'][0]} vs.\ {per_draw['CAMELYON17'][1]}).",
    )
    return _write("t_supp_12_pathobench_multidraw_recal.tex", lines)


def gen_supp_12b_threshold_transfer() -> Path:
    """Table S12, second part: Panel C, Mean vs Max at equal specificity; Panel D, cut-off position; Panel E, three architectures."""
    closure = load_json(CLOSURE_TRUTH)["mean_vs_max_equal_spec"]
    rows_c = []
    for ck, clbl in (
        ("CAMELYON16_UNI2_ABMIL", "C16 ABMIL"), ("CAMELYON17_LOCO_ABMIL", "C17 ABMIL"),
        ("CAMELYON17_LOCO_TRANSMIL", "C17 TransMIL"), ("CAMELYON17_LOCO_DSMIL", "C17 DSMIL"),
    ):
        for rk, rlbl in (("val_spec95", r"val.\ Spec$\ge$95\%"), ("matched_test_spec95", r"matched test Spec$\ge$95\%")):
            r = closure[ck][rk]
            db, dsm = (r["max_minus_mean"][m] for m in ("bacc", "small_sens"))
            rows_c.append(row(
                clbl if rk == "val_spec95" else "", rlbl,
                *(fmt_est(r[agg][m]["estimate"]) for m in ("bacc", "sens", "spec") for agg in ("mean", "max")),
                fmt_delta_stacked_ci(db["estimate"], ci=(db["ci_low"], db["ci_high"])),
                fmt_delta_stacked_ci(dsm["estimate"], ci=(dsm["ci_low"], dsm["ci_high"])),
            ))
    lines = panel(
        r"Panel C (exploratory): 10-draw Mean vs.\ Max of cap-512 at equal specificity ($\Delta$ is Max minus Mean, 95\% CI below)",
        "llrrrrrrrr",
        [
            r" & & \multicolumn{2}{c}{BAcc} & \multicolumn{2}{c}{Sens.} & \multicolumn{2}{c}{Spec.} & \multicolumn{2}{c}{Max $-$ Mean} \\",
            r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
            row("Cohort / Arch.", "Operating rule", *(["Mean", "Max"] * 3), r"$\Delta$BAcc", r"$\Delta$Small"),
        ],
        rows_c,
    )

    sens = spec95_rule_sensitivity()
    rows_d = []
    for cohort, clbl in (("CAMELYON16", "C16"), ("CAMELYON17", "C17")):
        fixed = sens[cohort]["tau05"]
        for i, (rule, rlbl) in enumerate(SPEC95_RULES.items()):
            r = sens[cohort][rule]
            delta = r["mean10"] - r["full"]
            removed = 1.0 - delta[1] / (fixed["mean10"] - fixed["full"])[0]
            rows_d.append(row(
                clbl if i == 0 else "", rlbl, *(fmt_est(x) for x in r["full"][:3]), fmt_est(r["mean10"][0]), *(fmt_delta(x) for x in delta),
                f"${100 * removed:.0f}\\%$", fmt_est(r["draw_pooled"][0]), fmt_delta((r["draw_pooled"] - r["full"])[0]),
            ))
        if cohort == "CAMELYON16":
            rows_d.append(r"\midrule")
    lines += panel(
        r"Panel D: where the val.\ Spec$\ge$95\% cut-off falls between adjacent validation negatives (ABMIL; $\Delta$ vs.\ full bag under the same rule)",
        "llrrrrrrrrrrr",
        [
            r" & & \multicolumn{3}{c}{Full bag} & \multicolumn{6}{c}{Cap-512, 10-draw Mean} & \multicolumn{2}{c}{Cap-512, 1 draw} \\",
            r"\cmidrule(lr){3-5}\cmidrule(lr){6-11}\cmidrule(lr){12-13}",
            row(
                "Cohort", "Cut-off", "BAcc", "Sens.", "Spec.",
                "BAcc", r"$\Delta$BAcc", r"$\Delta$Sens.", r"$\Delta$Spec.", r"$\Delta$Small", "Gap removed", "BAcc", r"$\Delta$BAcc",
            ),
        ],
        rows_d,
    )

    transfer = load_json(SUPP_DIAG)["threshold_transfer"]
    metrics = ("bacc", "sens", "spec", "small_sens")
    rows_e = []
    for cohort in ("CAMELYON16", "CAMELYON17"):
        for ak, albl in (("abmil", "ABMIL"), ("transmil", "TransMIL"), ("dsmil", "DSMIL")):
            for regime, rlbl in (("full", "Full bag"), ("one_draw", "Cap-512, 1 draw"), ("mean10", "Cap-512, 10-draw Mean")):
                r = transfer[cohort][ak][regime]
                change = r["val_spec95_minus_tau05"]["bacc"]
                rows_e.append(row(
                    f"C{cohort[-2:]} {albl}" if regime == "full" else "", rlbl,
                    *(fmt_est(r[rule][m]["estimate"]) for rule in ("tau05", "val_spec95") for m in metrics),
                    fmt_delta(change["estimate"], ci=(change["ci_low"], change["ci_high"])),
                ))
        if cohort == "CAMELYON16":
            rows_e.append(r"\midrule")
    lines += panel(
        r"Panel E: absolute operating points of three architectures at $\tau{=}0.5$ and after re-fitting $\tau$ on validation slides (val.\ Spec$\ge$95\%, midpoint rule)",
        "llrrrrrrrrr",
        [
            r" & & \multicolumn{4}{c}{$\tau{=}0.5$} & \multicolumn{4}{c}{val.\ Spec$\ge$95\%} & Change of \\",
            r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
            row("Cohort / Arch.", "Inference", *(["BAcc", "Sens.", "Spec.", "Small"] * 2), r"BAcc [95\% CI]"),
        ],
        rows_e,
        last=True,
    )
    one_draw = {c: [sens[c][rule]["draw_pooled"][0] for rule in SPEC95_RULES] for c in sens}
    one_draw_fixed = {c: sens[c]["tau05"]["draw_pooled"][0] for c in sens}
    assert all(max(one_draw[c]) < one_draw_fixed[c] for c in sens)  # claimed in the note below
    c17_spec = [transfer["CAMELYON17"][ak]["mean10"]["val_spec95"]["spec"]["estimate"] for ak in ("abmil", "transmil", "dsmil")]
    gaps = {c: (sens[c]["tau05"]["mean10"] - sens[c]["tau05"]["full"])[0] for c in sens}
    matched = [closure[c]["matched_test_spec95"]["mean"]["spec"]["estimate"] for c in ("CAMELYON16_UNI2_ABMIL", "CAMELYON17_LOCO_ABMIL")]
    _write_note(
        "t_supp_12b_threshold_transfer",
        rf"All models follow the unified rule (ep.\ 5--19). Panel~C: matched test Spec$\ge$95\% sets the per-center order-statistic threshold that gives Mean and Max the same specificity (C16 ${matched[0]:.2f}\%$; C17 ${matched[1]:.2f}\%$, 5-center mean). "
        r"Panel~D: all four cut-offs give the same validation specificity, so validation negatives cannot choose among them; C16 has only 54 validation slides (32 negative). "
        rf"``Gap removed'' is relative to the 10-draw $\Delta$Sens.\ at $\tau{{=}}0.5$ ({fmt_delta(gaps['CAMELYON16'])} C16, {fmt_delta(gaps['CAMELYON17'])} C17). "
        r"$\Delta$BAcc across rules also reflects the shift of the full-bag reference; absolute BAcc values are given here. "
        rf"ABMIL single-draw BAcc is {min(one_draw['CAMELYON16']):.2f}--{max(one_draw['CAMELYON16']):.2f} (C16) and {min(one_draw['CAMELYON17']):.2f}--{max(one_draw['CAMELYON17']):.2f} (C17) under the four cut-offs, always below its $\tau{{=}}0.5$ value ({one_draw_fixed['CAMELYON16']:.2f}, {one_draw_fixed['CAMELYON17']:.2f}). "
        rf"Panel~E: on C17 the re-fitted threshold misses its 95\% target for the 10-draw Mean in every architecture (realized specificity {' / '.join(f'{v:.2f}' for v in c17_spec)}\% for ABMIL / TransMIL / DSMIL), and BAcc rises clearly only for ABMIL.",
    )
    return _write("t_supp_12b_threshold_transfer.tex", lines)


def gen_supp_13_c16_stage_and_counterfactual() -> Path:
    """Table S13: C16 stage-stratified sensitivity / AUROC / lesion retention and lesion counterfactual dose curves."""
    by_cell: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    with gzip.open(UNIFIED_DIR / "16.csv.gz", "rt", encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            if r["arm"] == "reference" and r["policy"] in ("full", "dispersed", "localized"):
                by_cell[(r["policy"], r["seed"], r["draw"])].append(r)

    rows_a, n_cells = [], {}
    for pol, plbl in (("full", "Full bag"), ("dispersed", "Dispersed-128"), ("localized", "Localized-128")):
        cells = [v for (p, _, _), v in sorted(by_cell.items()) if p == pol]
        n_cells[pol] = len(cells)
        stats_by_stage: dict[tuple[str, str], list[float]] = defaultdict(list)
        for cell in cells:
            norm = [r for r in cell if r["label"] == "0"]
            for stage in ("Macro", "Micro"):
                pos = [r for r in cell if r["stage"] == stage]
                annotated = [r for r in pos if r["annotation_available"] == "True"]
                stats_by_stage["sens", stage].append(100.0 * statistics.mean(float(r["prediction"]) for r in pos))
                stats_by_stage["auroc", stage].append(100.0 * roc_auc_score([0] * len(norm) + [1] * len(pos), [float(r["probability"]) for r in norm + pos]))
                stats_by_stage["kept", stage].append(100.0 * statistics.mean(float(r["retains_any_annotated_tumor"] == "True") for r in annotated))
        rows_a.append(row(
            plbl,
            *(fmt_mean_sd(mean_sd(stats_by_stage[m, stage])) for m in ("sens", "auroc") for stage in ("Macro", "Micro")),
            *("100.0\\%" if pol == "full" else f"{statistics.mean(stats_by_stage['kept', stage]):.1f}\\%" for stage in ("Macro", "Micro")),
        ))
    assert n_cells == {"full": 5, "dispersed": 50, "localized": 50}, n_cells  # stated in the note below
    lines = panel(
        r"Panel A: CAMELYON16 stage-stratified sensitivity, AUROC, and lesion retention (all $\times$100)",
        "lrrrrrr",
        row("Policy", "Macro Sens.", "Micro Sens.", "Macro AUROC", "Micro AUROC", "Macro retained", "Micro retained"),
        rows_a,
    )

    cf = load_json(UNIFIED_DIR / "lesion_counterfactual_controls/summary.json")
    cf17 = load_json(ALIGN_DIR / "c17_unified_r6_full_alignment.json")["table_s13_counterfactual_c17"]

    def cells_of(mode: str, lvl: str) -> list[str]:
        x, y = cf[mode]["CAMELYON16"]["levels"][lvl], cf17[mode]["levels"][lvl]
        return [
            f"${x['mean_prob_pos']:.3f}$", *(fmt_est(x[m]["estimate"]) for m in ("auroc", "sens", "small_sens")),
            f"${y['mean_prob_pos']:.3f}$", f"${y['loco_mean_auroc']['estimate']:.2f}$ (${y['auroc']['estimate']:.2f}$)",
            *(fmt_est(y[m]["estimate"]) for m in ("loco_mean_sens", "loco_mean_small_sens")),
        ]

    levels = ("0%", "10%", "25%", "50%", "75%", "100%")
    rows_b = [row("WOR " + lvl.replace("%", r"\%") + (" (unmodified)" if lvl == "100%" else ""), *cells_of("without_replacement", lvl)) for lvl in levels]
    rows_b += [
        r"\midrule",
        row(r"0\% pure deletion", *cells_of("deletion", "0%")),
        row(r"0\% with-replacement", *cells_of("with_replacement", "0%")),
    ]
    c16_r1 = load_json(AUDIT_DIR / "theory_and_debt/c16_residual_82_breakdown.json")["ring_breakdown"]["ring_1"]["overall"]
    c17_m = cf17["margin_1ring_deletion"]["loco_mean_auroc"]
    rows_b.append(row(
        r"0\% + 1-ring margin control", "---",
        fmt_est_stacked_ci(c16_r1["estimate"], ci=(c16_r1["ci_low"], c16_r1["ci_high"])), f"${c16_r1['sens_05']:.2f}$", "---", "---",
        fmt_est_stacked_ci(c17_m["estimate"], ci=(c17_m["ci_low"], c17_m["ci_high"])), "---", "---",
    ))
    n16, n17 = cf["without_replacement"]["CAMELYON16"], cf17["without_replacement"]
    lines += panel(
        r"Panel B: equal-cardinality WOR / WR / deletion lesion counterfactual dose curves ($\times$100), slides with lesion masks only",
        "lrrrrrrrr",
        [
            rf" & \multicolumn{{4}}{{c}}{{CAMELYON16 (UNI2-h; $n{{=}}{n16['n_slides']}$)}} & \multicolumn{{4}}{{c}}{{CAMELYON17 LOCO (UNI2-h; $n{{=}}{n17['n_slides']}$)}} \\",
            r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
            row("Counterfactual", *(r"$\bar{y}_{\mathrm{pos}}$", "AUROC", "Sens.", "Small"), r"$\bar{y}_{\mathrm{pos}}$", "LOCO (Pool)", "Sens.", "Small"),
        ],
        rows_b,
        last=True,
    )
    full_c17 = load_json(AUDIT_DIR / "theory_and_debt/xsel_c17_fixed.json")["loco_mean_unified_stats"]["cells"]["abmil_unified|full"]["auroc"]["estimate"]
    _write_note(
        "t_supp_13_c16_stage_and_counterfactual",
        r"Panel~A: $\pm$ is the SD over five seeds for the full bag and over 50 seed-by-draw cells for the two 128-patch policies; ``retained'' is the share of annotated slides that keep at least one lesion patch. "
        rf"Panel~B: all negative slides but only the positive slides with a lesion mask ({n16['n_annotated_pos']} positive and {n16['n_neg']} negative on C16, {n17['n_annotated_pos']} and {n17['n_neg']} on C17). "
        rf"The C17 AUROC of unmodified bags (${n17['levels']['100%']['loco_mean_auroc']['estimate']:.2f}$) is therefore not the full-cohort value of Table~4 (${full_c17:.2f}$, 500 slides). "
        r"$\bar{y}_{\mathrm{pos}}$ is the mean predicted probability on positive slides, and values in brackets are 95\% bootstrap CIs.",
    )
    return _write("t_supp_13_c16_stage_and_counterfactual.tex", lines)


def gen_supp_14_equal_stratified_and_union() -> Path:
    """Table S14: equal-allocation samplers, union-before-MIL, training objectives with the pre-registered replication, masking controls."""
    eq = load_json(AUDIT_DIR / "panda_frontend/equal_stratified_comparison.json")
    ubm = load_json(RESULTS / "union_before_mil/union_before_mil_summary.json")
    obj = load_json(RESULTS / "panda/objective_selector_draws_summary.json")
    prereg = load_json(RESULTS / "confirmatory_frozen_alpha/confirmatory_holm_bootstrap.json")

    samplers = (
        ("dispersed", "Dispersed (ref.)"), ("spatial_stratified", "Spatial stratified (prop.)"), ("spatial_equal_grid", "Spatial equal-grid"),
        ("component_equal_stratified", "Component equal-stratified"), ("feature_kcenter", "Feature k-center"),
    )
    rows_a = []
    for blk, clbl, metrics in (
        (eq["panda_untruncated_budget_128"], "PANDA ($b{=}128$)", ("qwk", "bacc", "sens_hg")),
        (eq["camelyon16_round6"]["budget_128"], "C16 ($b{=}128$)", ("auroc", "bacc", "small_sens")),
        (eq["camelyon16_round6"]["budget_512"], "C16 ($b{=}512$)", ("auroc", "bacc", "small_sens")),
    ):
        if rows_a:
            rows_a.append(r"\midrule")
        contrasts = {r["policy"]: r for r in blk["contrasts_vs_dispersed_holm"]}
        for pk, plbl in samplers:
            cells = []
            for m in metrics:
                c = contrasts.get(pk, {}).get(m)
                cells += [fmt_est(blk["policies"][pk]["metrics"][m]["estimate"]), "---" if c is None else fmt_delta(c["delta"], p_holm=c["p_holm"])]
            rows_a.append(row(clbl if pk == "dispersed" else "", plbl, *cells))
    lines = panel(
        r"Panel A: equal-allocation stratified samplers vs.\ dispersed sampling (uncapped bags; 10 draws $\times$ 5 seeds)",
        "llrrrrrr",
        row("Cohort", "Sampler", "QWK / AUROC", r"$\Delta$", "BAcc", r"$\Delta$BAcc", "HG / Micro Sens.", r"$\Delta$Sens."),
        rows_a,
    )

    rows_b = []
    for key, lbl in (
        ("attention_v2", "PANDA ABMIL (multi-view + CVaR + EMA, 5 seeds)"), ("clam", "PANDA CLAM-SB (3 seeds)"),
        ("dsmil", "PANDA DSMIL (3 seeds)"), ("transmil", "PANDA TransMIL (3 seeds)"),
    ):
        g = ubm["groups"][key]
        m5, c5 = g["metrics"]["5"], g["comparisons"]["5"]
        deltas = [c5[f"spatial_union_minus_{other}"] for other in ("spatial_average", "cardinality_random")]
        assert deltas[1]["ci_95"][1] < 0  # stated in the note below
        rows_b.append(row(
            lbl, r"$\le$512 patches", *(fmt_est(100.0 * m5[k]["qwk"]["mean"]) for k in ("ensemble_spatial", "union_spatial")),
            *(fmt_delta(100.0 * d["mean_delta"], ci=tuple(100.0 * x for x in d["ci_95"])) for d in deltas),
        ))
    by_seed = defaultdict(list)
    for r in load_csv(UNIFIED_DIR / "union.csv"):
        by_seed[r["seed"]].append(r)
    for lbl, metric, cut in (("C16 ABMIL (AUROC, 5 seeds)", roc_auc_score, float), ("C16 ABMIL (BAcc, 5 seeds)", balanced_accuracy_score, lambda x: float(x) >= 0.5)):
        vals = []
        for g in by_seed.values():
            y = [int(r["label"]) for r in g]
            avg, uni = (100.0 * metric(y, [cut(r[k]) for r in g]) for k in ("average", "union"))
            vals.append((avg, uni, uni - avg))
        rows_b.append(row(lbl, "uncapped", *(fmt_mean_sd(mean_sd(list(c)), signed=(i == 2)) for i, c in enumerate(zip(*vals))), "---"))
    lines += panel(
        r"Panel B: union-before-MIL ($K{=}5$ localized 128-patch views; PANDA QWK, C16 AUROC / BAcc)",
        "llrrrr",
        row("Cohort / Architecture", "Reference bag", "Late avg.", "Union", r"Union $-$ Avg.\ [95\% CI]", r"Union $-$ Rand.\ [95\% CI]"),
        rows_b,
    )

    rows_c = []
    for block, blbl, arms in (
        ("primary_10draw", "primary, 10", (
            ("full", "Reference only"), ("matched", r"Matched avg., $\alpha{=}0.5$"),
            ("matched_heavy", r"Matched avg., $\alpha{=}1$ (locked)"), ("worst", "Matched + within-case max."),
        )),
        ("replication_1draw", "fresh, 1", (
            ("full", "Reference only"), ("matched_heavy", r"Matched avg., $\alpha{=}1$ (locked)"), ("worst", "Matched + within-case max."),
        )),
    ):
        if rows_c:
            rows_c.append(r"\midrule")
        for arm, lbl in arms:
            r = obj[block][arm]
            rows_c.append(row(
                lbl, blbl, *(fmt_mean_sd(r["levels"][k]["mean_sd"]) for k in ("full", "random_budget_128", "spatial_window_128")),
                *(fmt_mean_sd(r["policies"][k]["mean_signed_delta_across_seeds"], signed=True) for k in ("random_budget_128", "spatial_window_128")),
            ))
    lines += panel(
        r"Panel C1: PANDA policy-matched training objectives (QWK, mean $\pm$ SD over five seeds; all bags capped at $\le$512 patches)",
        "llrrrrr",
        row("Training arm", "Seeds, draws", r"Reference ($\le$512)", "Dispersed", "Localized", r"$\Delta$Disp.", r"$\Delta$Loc."),
        rows_c,
    )

    wording = {
        "P1": ("Reference only: localized $-$ dispersed", "$<0$"), "P2": (r"Localized: matched $\alpha{=}1$ $-$ reference only", "$>0$"),
        "P3": (r"Matched $\alpha{=}1$: localized $-$ dispersed", "$<0$"), "P4": (r"Localized: within-case max.\ $-$ matched $\alpha{=}1$", r"none ($\approx 0$)"),
        "P5": (r"Reference bag: matched $\alpha{=}1$ $-$ reference only", "none"), "C1": ("Reference only: localized $-$ dispersed", "$<0$"),
        "C2": (r"Localized: matched $\alpha{=}1$ $-$ reference only", "none"), "C3": (r"Matched $\alpha{=}1$: localized $-$ dispersed", "$<0$"),
    }
    rows_p = []
    for cohort, clbl in (("panda", r"PANDA (QWK, $\le$512)"), ("camelyon16", "C16 (AUROC, uncapped)")):
        blk = prereg[cohort]
        for c in blk["contrasts"]:
            text, expected = wording[c["id"]]
            rows_p.append(row(
                c["id"], clbl if c["id"] in ("P1", "C1") else "", text, *(fmt_est(100.0 * blk["cells"][c[k]]["mean"]) for k in ("a", "b")),
                fmt_delta(100.0 * c["delta"], ci=tuple(100.0 * x for x in c["ci_95"]), p_holm=c["p_holm"]), fmt_p(c["p_holm"]),
                f"{c['seeds_same_sign']}/{c['n_seeds']}", expected,
            ))
    assert len(rows_p) == prereg["holm_family_size"] == 8
    lines += panel(
        rf"Panel C2: pre-registered replication on five fresh seeds ({', '.join(map(str, prereg['seeds']))}); one Holm family, $m{{=}}8$",
        "lllrrrrrl",
        row("", "Cohort", "Contrast ($a - b$)", "$a$", "$b$", r"$\Delta$ [95\% CI]", r"$p_{\mathrm{Holm}}$", "Same sign", "Expected"),
        rows_p,
    )

    mb = load_json(ALIGN_DIR / "c16_harmonization_and_baselines.json")["masking_baselines_for_supplement_new2"]
    m16, mp = mb["camelyon16_round6"], mb["panda_ref512"]
    c16_within, c16_across = _contrast_map(m16["within_arm_contrasts_x100"]), _contrast_map(m16["across_arm_contrasts_vs_reference_x100"])
    p_within, p_across = _contrast_map(mp["within_arm_contrasts"]), _contrast_map(mp["across_arm_contrasts_vs_reference"])
    rows_d = []
    for lbl, bag, level, within, across in (
        ("C16 (AUROC)", "uncapped", lambda arm, k: m16["within_arm_cells_x100"][f"{arm}|{k}"]["mean"], c16_within.__getitem__, lambda k: c16_across[k]["auroc"]),
        ("PANDA (QWK)", r"$\le$512 patches", lambda arm, k: mp["cells"][arm][k]["qwk"]["estimate"], lambda k: p_within[k]["qwk"], lambda k: p_across[k]["qwk"]),
    ):
        for arm, albl in (("mhim", "MHIM-MIL"), ("midropout", "MIL-Dropout")):
            loc, kc, ref = within(f"{arm}:localized-disp"), within(f"{arm}:kcenter-disp"), across(f"{arm}_minus_reference:localized")
            rows_d.append(row(
                f"{lbl}: {albl}", bag, *(fmt_est(level(arm, k)) for k in ("full", "dispersed", "localized")),
                fmt_delta(loc["delta"], ci=tuple(loc["ci_95"]), p_holm=loc["p_holm"]), fmt_delta(kc["delta"], p_holm=kc["p_holm"]), fmt_delta(ref["delta"], p_holm=ref["p_holm"]),
            ))
    lines += panel(
        r"Panel D: robust-training controls MHIM-MIL and MIL-Dropout (C16: unified checkpoints)",
        "llrrrrrr",
        row("Cohort / Training arm", "Reference bag", "Reference", "Dispersed", "Localized", r"Loc.\ $-$ Disp.\ [95\% CI]", r"k-center $-$ Disp.", r"Arm $-$ Ref.\ (Loc.)"),
        rows_d,
        last=True,
    )

    localized_table5 = load_json(ALIGN_DIR / "table5_pool_unification.json")["panda_untruncated_same_pool"]["policies"]["localized"]["metrics"]["qwk"]["estimate"]
    p4 = next(c for c in prereg["panda"]["contrasts"] if c["id"] == "P4")
    assert p4["significant_holm_0.05"] and p4["delta"] > 0
    _write_note(
        "t_supp_14_equal_stratified_and_union",
        r"Brackets are 95\% case-bootstrap CIs, $\pm$ is the SD over seeds, and bold marks $p_{\mathrm{Holm}}<0.05$; Panel~B belongs to no Holm family. "
        rf"PANDA bags in Panels~B--D are capped at 512 patches before any view is drawn, so these values are not comparable with Table~5 (localized QWK ${obj['primary_10draw']['full']['levels']['spatial_window_128']['mean_sd'][0]:.2f}$ here, ${localized_table5:.2f}$ on uncapped bags there). "
        r"Panel~B: the first row uses the multi-view objective of Table~S17C; the other PANDA rows were trained on reference bags only. ``Rand.'' is the same number of patches drawn at random; the union of localized views stays below it in all four PANDA architectures. "
        r"Panel~C: objectives and $\alpha$ are defined in Table~S17C. Contrasts, seeds, and analysis of Panel~C2 were fixed in a dated internal protocol before training (one draw on PANDA, ten on C16; C16 checkpoints follow the initial rule, ep.\ 0--19). "
        rf"P4 carried no claim and an expected value near zero, but it is positive (${100 * p4['delta']:+.2f}$, $p_{{\mathrm{{Holm}}}}={p4['p_holm']:.3f}$), contrary to that expectation.",
    )
    return _write("t_supp_14_equal_stratified_and_union.tex", lines)


def gen_supp_15_timing_and_epochs() -> Path:
    """Table S15: RTX 3090 latency and peak VRAM (Panel A); selected checkpoint epochs on C16 (Panel B) and C17 (Panel C)."""
    tm = load_json(CDIR / "p0d_records/timing_c16_uni2_vectorized.json")["metrics"]
    et = load_json(ALIGN_DIR / "encoding_timing_rtx3090.json")
    ma = load_json(RESULTS / "medima_arch/summary.json")
    u512 = et["uni2_h"]["real_wsi_benchmark"]["512"]
    u4856 = et["uni2_h"]["real_wsi_benchmark"]["4856"]
    vram_uni2 = et["uni2_h"]["peak_gpu_vram_mb"]
    ratio_gpu = et["comparison_vs_mil_head"]["uni2_4856_gpu_fwd_vs_mil_full_h2d_ratio"]
    ratio_e2e = et["comparison_vs_mil_head"]["uni2_4856_e2e_vs_mil_full_h2d_ratio"]
    full_h2d = tm["mil_ms_full_h2d_gpu"]["median"]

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
        (r"Post-enc.\ (GPU)", r"10-draw random ABMIL ($b{=}512$)", f"{tm['total_ms_random512_10draw_gpu']['median']:.1f}", f"{tm['total_ms_random512_10draw_gpu']['p95']:.1f}", "---", f"{tm['total_ms_random512_10draw_gpu']['median'] / full_h2d:.1f}$\\times$ full H2D"),
        (r"Post-enc.\ (GPU)", r"Attention top-$k$ selector ($b{=}512$)", f"{tm['select_ms_topk_attn_gpu']['median']:.2f}", f"{tm['select_ms_topk_attn_gpu']['p95']:.2f}", "---", "Needs full encoded bag"),
        (r"Post-enc.\ (GPU)", r"Feature k-center ($b{=}128$ / $512$)", f"{tm['select_ms_kcenter_128_gpu']['median']:.1f} / {tm['select_ms_kcenter_512_gpu']['median']:.1f}", f"{tm['select_ms_kcenter_128_gpu']['p95']:.1f} / {tm['select_ms_kcenter_512_gpu']['p95']:.1f}", "---", f"{tm['select_ms_kcenter_512_gpu']['median'] / full_h2d:.1f}$\\times$ slower than full"),
    ]
    lines = panel(
        r"Panel A: RTX~3090 per-slide latency (UNI2-h encoding in s, all other rows in ms) and peak VRAM",
        "llrrrl",
        row("Stage", "Operation", "Median", "p95", "VRAM (MB)", "Note"),
        [row(*cells) for cells in t_rows],
    )

    diag = load_json(SUPP_DIAG)
    ep = diag["selected_epochs"]
    seeds = [f"Seed {x}" for x in ep["seed_order"]]
    unified, initial = ep["CAMELYON16"]["unified_rule"], ep["CAMELYON16"]["initial_rule"]
    lines += panel(
        r"Panel B: selected checkpoint epoch on CAMELYON16 under the unified rule (in parentheses: initial rule, where available)",
        "lrrrrrr",
        row("Training arm", *seeds, "Median"),
        [
            row(
                arm,
                *(f"{u} ({i})" for u, i in zip(epochs, initial[arm])) if arm in initial else map(str, epochs),
                f"{statistics.median(epochs):.0f}" + (f" ({statistics.median(initial[arm]):.0f})" if arm in initial else ""),
            )
            for arm, epochs in unified.items()
        ],
    )

    arms = {
        "abmil_full": "ABMIL full bag", "abmil_cap512_dyn": "ABMIL dynamic 512", "transmil_full": "TransMIL full bag", "transmil_cap512_dyn": "TransMIL dynamic 512",
        "dsmil_full": "DSMIL full bag", "dsmil_cap512_dyn": "DSMIL dynamic 512", "abmil_cap2048_dyn": "ABMIL dynamic 2,048", "abmil_matched": "ABMIL policy-matched",
    }
    rows_c, median = [], {}
    for rule, rlbl in (("unified_rule", "unified"), ("initial_rule", "initial")):
        by_center = ep["CAMELYON17_centers_by_seed"][rule]
        if rows_c:
            rows_c.append(r"\midrule")
        for arm in (a for a in arms if a in by_center["0"]):
            grid = [[by_center[str(c)][arm][k] for c in range(5)] for k in range(5)]
            median[rule, arm] = statistics.median(sum(grid, []))
            rows_c.append(row(arms[arm], rlbl, *(", ".join(map(str, g)) for g in grid), f"{median[rule, arm]:.0f}"))
    lines += panel(
        r"Panel C: selected checkpoint epoch on CAMELYON17; each cell lists the five leave-one-center-out models (test Centers 0, 1, 2, 3, 4)",
        "llrrrrrr",
        row("Training arm", "Rule", *seeds, "Median"),
        rows_c,
        last=True,
    )

    flat = sum(unified.values(), [])
    gap = diag["c17_epoch_gap"]
    floor = sum(x == 5 for c in range(5) for x in ep["CAMELYON17_centers_by_seed"]["unified_rule"][str(c)]["transmil_full"])
    later = {a: f"{median['unified_rule', a + '_cap512_dyn']:.0f} vs.\\ {median['unified_rule', a + '_full']:.0f}" for a in ("abmil", "transmil", "dsmil")}
    at_equal = {m: " / ".join(f"${gap[a][m]['did_at_equal_epochs']:+.3f}$" for a in ("abmil", "transmil", "dsmil")) for m in ("ece", "nll")}
    assert all(gap[a][m]["did_at_equal_epochs_ci_95"][0] > 0 for a in gap for m in ("ece", "nll"))
    tm_spec = gap["transmil"]["spec"]
    _write_note(
        "t_supp_15_timing_and_epochs",
        r"Epochs count from 0 to 19. Unified rule: ep.\ 5--19, highest validation AUROC, then lowest validation loss. Initial rule: ep.\ 0--19, highest validation AUROC, earliest epoch. "
        r"Dynamic 512 / 2,048: a new random subset of each training bag in every epoch; Static 128 / 512: training and validation bags capped once to a fixed random subset (seed 1129) that every epoch reuses. "
        rf"On C16, {flat.count(19)} of the {len(flat)} unified selections stop at the last epoch. "
        rf"On C17 the dynamic-512 models were selected later than the full-bag models for TransMIL (median epoch {later['transmil']}) and DSMIL ({later['dsmil']}) but not for ABMIL ({later['abmil']}); {floor} of 25 full-bag TransMIL models stop at the floor (ep.\ 5). "
        rf"In a post-hoc analysis, TransMIL specificity changed by ${tm_spec['effect_dynamic_not_longer']:+.1f}$ points in the {gap['transmil']['n_pairs_dynamic_not_longer']} center--seed pairs whose dynamic model was not trained longer and by ${tm_spec['effect_dynamic_longer']:+.1f}$ in the other {gap['transmil']['n_pairs_dynamic_longer']} "
        rf"(within-center permutation $p={tm_spec['p_within_center_permutation']:.3f}$), so the specificity loss cannot be separated from training length. The calibration interaction remains at equal epochs (ABMIL / TransMIL / DSMIL DiD: ECE {at_equal['ece']}; NLL {at_equal['nll']}; all 95\% CIs exclude 0).",
    )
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
                        rf"Same sign; $\sim${nv['estimate'] / ov['estimate']:.1f}$\times$ larger",
                    ])
                    + r" \\"
                )
    _write_note(
        "t_supp_16_c16_harmonization",
        r"Status: ``Flipped'' marks a point estimate that changes sign, ``Amplified'' a same-sign estimate that grows in magnitude, and ``Stable'' an unchanged conclusion (native \texttt{CLAM100} crosses zero only within $\pm 0.05$ points). $^*$C16 UNI2-h Patho-Bench 2,048 was trained from inception under the unified epochs 5--19 validation-selection rule (no separate ep.\ 0--19 checkpoint exists). C17 checkpoint provenance: all 50 primary C17 ABMIL checkpoints (25 full + 25 \texttt{dyn-512}) and all C17 TransMIL/DSMIL full and \texttt{dyn-512} models use the unified validation-selection rule (ep.\ 5--19, adopted post-hoc after initial evaluation); secondary controls (Patho-Bench 2,048 and historical policy-matched controls) use the initial rule (ep.\ 0--19). Table~S8A compares the unified C17 ABMIL checkpoints with an earlier, separately trained initial-rule run, so its Spec.\ and BAcc shifts mostly reflect retraining rather than the rule.",
    )
    return _write("t_supp_16_c16_harmonization.tex", lines)


def gen_supp_17_hyperparameters() -> Path:
    """Table S17: architectures (Panel A), cohort protocols (Panel B), and training objectives (Panel C), transcribed from configs/code."""
    lines = panel(
        r"Panel A: model architectures (from \texttt{panda/model.py}, \texttt{strong\_mil.py}, and \texttt{instance\_masking.py} in \texttt{src/bagshift/})",
        "P{48pt}P{48pt}P{54pt}P{92pt}P{27pt}P{78pt}P{64pt}l",
        row("Architecture", "Input dim.", "Hidden / Emb.", "Pooling / Heads", "Dropout", "Special / Masking", "Loss function", "AMP"),
        [
            row(r"ABMIL (\texttt{PandaMIL})", "1,536 (UNI2-h); 2,560 (Virchow2)", "256 / 128 (LN+GELU)", r"Gated attention ($d_a{=}128$)", "0.10", r"EMA teacher ($\gamma{=}0.99$)", r"Inv.-sqrt class-weighted CE", "fp16"),
            row("TransMIL", "1,536 (UNI2-h)", "512 / 128 (ReLU)", r"2-layer Nystr\"om attention (8 heads, 256 landmarks) + PPEG", "0.10", "Square-grid repeat padding", r"Inv.-sqrt class-weighted CE ($w_{\mathrm{bag}}{=}1.0$)", "fp32"),
            row("DSMIL", "1,536 (UNI2-h)", "512 / 128 (LN+ReLU)", r"Critical-instance max + cross-attention ($d_q{=}128$)", "0.00", r"\texttt{bag\_only} primary (dual stream audited)", r"$0.5$ bag CE $+$ $0.5$ max-instance CE", "fp16"),
            row("CLAM-SB (128p)", "1,536 (UNI2-h)", "512 / 128 (ReLU)", r"Gated attention ($d_a{=}256$)", "0.25", r"Instance clustering ($k_{\mathrm{sample}}{=}8$)", r"$0.7$ bag CE $+$ $0.3$ instance CE", "fp16"),
            row("MHIM-MIL (control)", "1,536 (UNI2-h)", "256 / 128 (ABMIL)", "EMA-teacher hard masking", "0.10", r"$f_{\mathrm{hi}}{=}0.10$, $f_{\mathrm{mask}}{=}0.50$, warm start", r"CE $+$ $0.5$ cosine distillation", "fp16"),
            row("MIL-Dropout (control)", "1,536 (UNI2-h)", "256 / 128 (ABMIL)", "Projector-hook feature dropout", "0.10", r"$\text{top-}k{=}3$, $G{=}4$, rescale $N/(N{-}d)$", r"Inv.-sqrt class-weighted CE", "fp16"),
        ],
    )
    lines += panel(
        r"Panel B: cohort training protocols (from the YAML files in \texttt{configs/})",
        "P{56pt}P{62pt}P{44pt}P{58pt}P{38pt}P{80pt}P{56pt}l",
        row("Cohort", "Split (train / val / test)", "AdamW lr / wd", "Batch / Grad.\\ clip", "Epochs", "Cap and resampling", "Validation selection", "Seeds"),
        [
            row("CAMELYON16 (UNI2-h / Virchow2)", "216 / 54 / 129 slides", "$10^{-4}$ / $10^{-4}$", "1 slide / 5.0", "20, const.\\ lr", r"Full (100k); \texttt{dyn-512/2048} WOR per epoch", r"Unified (ep.\ 5--19)", "5$^*$"),
            row("CAMELYON17 5-center LOCO", r"5 folds ($\sim$320 / 80 / 100)", "$10^{-4}$ / $10^{-4}$", "1 slide / 5.0", "20, const.\\ lr", r"Full (100k); \texttt{dyn-512} WOR per epoch", r"Unified (ep.\ 5--19); initial for Patho-Bench and matched arms", "5$^*$"),
            row("PANDA biopsies (UNI2-h)", "7,647 / 954 / 954", "$10^{-4}$ / $10^{-4}$", "8 (ABMIL, TransMIL) or 16 / 5.0", "8, const.\\ lr", r"\texttt{Ref$\le$512} training (EMA 0.99); full-bag evaluation", r"Max val.\ QWK (ep.\ 0--7)", r"5$^*$; 3$^\dagger$"),
            row(r"TCGA$\to$CPTAC NSCLC", r"842 / 101 / 99 $\to$ 1,129", "$10^{-4}$ / $10^{-4}$", "16 (8 TransMIL) / 5.0", "20, const.\\ lr", r"\texttt{Ref$\le$512} training (EMA 0.99); full-bag evaluation", r"Max val.\ AUROC (ep.\ 0--19)", r"3$^\dagger$"),
        ],
    )
    views = r"\mathrm{mean}(L_{\text{keep}}, L_{\text{rand}}, L_{\text{win}})"
    lines += panel(
        r"Panel C: training objectives ($L_{\text{full}}$ is the class-weighted loss on the reference bag; the other terms use restricted views of the same slide)",
        "P{94pt}P{152pt}P{204pt}",
        row("Training arm (used in)", "Loss", "Definition"),
        [
            row("Reference only (default)", r"$L_{\text{full}}$", r"Reference bag: at most 512 patches on PANDA and CPTAC, uncapped on C16 and C17."),
            row(r"Policy-matched (Tables~5B, S14C, S15, S16; Fig.~S3)", rf"$L_{{\text{{full}}}} + \alpha\,{views}$", r"$L_{\text{keep}}$: random 50--100\% of the patches; $L_{\text{rand}}$: 128 random patches; $L_{\text{win}}$: one localized 128-patch window. $\alpha{=}1$ was chosen on PANDA validation slides from $\{0.25, 0.5, 1, 1.5, 2\}$ after the test curve over $\alpha$ had been seen, then kept for C16 and C17."),
            row(r"Matched + within-case max.\ (Table~S14C)", rf"$L_{{\text{{full}}}} + 0.5\,{views} + 0.5\,\max(L_{{\text{{keep}}}}, L_{{\text{{rand}}}}, L_{{\text{{win}}}})$", "The maximum is taken per slide over the same three views."),
            row(r"Multi-view + CVaR + EMA (PANDA ABMIL in Table~S14B, Fig.~S4)", rf"$L_{{\text{{full}}}} + 0.5\,{views} + 0.5\,\mathrm{{CVaR}}_{{25\%}} + 0.2\,L_{{\text{{EMA}}}}$", r"CVaR: mean of the largest 25\% of the provider-by-view excess losses over the full bag; $L_{\text{EMA}}$: KL divergence of the restricted views from the full-bag prediction of an EMA teacher (decay 0.99)."),
            row(r"Dynamic cap $b$ (\texttt{dyn-512}, \texttt{dyn-2048}; M2)", r"$L_{\text{full}}$ on at most $b$ random patches", r"New random subset in every epoch; checkpoints are selected on full validation bags."),
        ],
        last=True,
    )
    _write_note(
        "t_supp_17_hyperparameters",
        r"$^*$Five fixed seeds: \texttt{17, 101, 911, 2027, 3407}. $^\dagger$Three fixed seeds (CPTAC \& PANDA CLAM/DSMIL/TransMIL): \texttt{3407, 17, 2027}. All \texttt{dyn-512} and \texttt{dyn-2048} arms resample patches without replacement (WOR) each epoch using deterministic \texttt{stable\_seed(seed, epoch, slide\_id)}. "
        r"Features: the C16 (399 slides) and C17 (500 slides) bags were extracted in-house with the released UNI2-h weights (256-pixel patches at 0.5\,$\mu$m/pixel, Otsu threshold on saturation, patches with at least 50\% tissue); Virchow2 re-encodes the same C16 patches. "
        r"PANDA, TCGA, and CPTAC use the pre-extracted \texttt{MahmoodLab/UNI2-h-features} release, segmented upstream with TRIDENT (TCGA), CLAM (CPTAC), or an undocumented rule (PANDA), so a full bag there means all patches of that release.",
    )
    return _write("t_supp_17_hyperparameters.tex", lines)


def gen_supp_18_holm_families() -> Path:
    """Table S18: registry of every Holm-Bonferroni family in the manuscript and supplement."""
    biopsy, resection = r"$10{,}000$; provider$\times$ISUP slide", r"$10{,}000$; class-stratified slide or center patient-cluster"
    c16, c17 = r"$10{,}000$; class-stratified slide", r"$10{,}000$; center patient-cluster"
    two_layer = r"$5{,}000$; seed$\times$patient-cluster; plus seed-level $t$-test"
    families = [
        ("Tables 2, S3B", r"PANDA cleanup vs.\ full bag", "12", r"12 cleanup rules (\texttt{S8} to \texttt{K1}) vs.\ full bag (QWK, BAcc, HG-Sens.)", biopsy, "Exploratory"),
        ("Tables 2, S3B", r"PANDA cleanup vs.\ random removal ($E_{\mathrm{rand}}$)", "12", r"12 cleanup rules vs.\ removing the same number of patches at random", biopsy, "Exploratory"),
        ("Table S3A", "PANDA pool consistency", "4", r"Full bag vs.\ \texttt{Ref$\le$512} (fixed, per-seed, and $>$512 stratum)", biopsy, "Exploratory"),
        ("Table S3C", "PANDA M1 bag caps", "9", r"Caps 512, 256, and 128: 1 draw vs.\ full, 10-draw mean vs.\ full, and 10-draw mean vs.\ 1 draw", biopsy, "Exploratory"),
        ("Tables 2, 3, S4", "Core resection stress tests", "4", r"C16 \texttt{K1}, C16 cap-512, C17 \texttt{K1}, C17 cap-512 ($\Delta$AUROC)", resection, "Post-hoc$^*$"),
        ("Tables 3, S4B, S12A", "C17 unified front end and caps", "34", r"9 cleanup rules vs.\ full bag and vs.\ random removal (18); 4 random caps; 10-draw Mean, Max, and Noisy-OR vs.\ full bag; Mean vs.\ 1 draw; k-center-512; stratified-512; 3 Patho-Bench 2,048 and 3 dynamic-512 contrasts", c17, "Post-hoc and exploratory"),
        ("Table 3", r"10-draw vs.\ 1-draw cap-512", "7", r"1 draw and 10-draw Mean, Max, and Noisy-OR vs.\ full bag (4); the three aggregates vs.\ 1 draw (3); per cohort and metric. Table~3 uses all seven on C16 and the three vs.\ 1 draw on C17 (C17 vs.\ full bag: $m{=}34$ family)", resection, "Exploratory"),
        ("Tables 4A, S8B", r"C17 $2\times 2$ DiD interaction", "3", "ABMIL, TransMIL, DSMIL (each of the nine metrics in Table~S8B)", two_layer, "Exploratory"),
        ("Tables 4A, S8B", r"C17 M2 Raw vs.\ full-bag Raw", "3", "ABMIL, TransMIL, DSMIL (same nine metrics)", two_layer, "Exploratory"),
        ("Tables 4B, S9C", r"C17 \texttt{Dyn+Platt} $-$ \texttt{Full+Platt}", "3", r"ABMIL, TransMIL, DSMIL at $\tau{=}0.5$ and at val.\ Spec$\ge$95\%", two_layer, "Exploratory"),
        ("Tables 5A, S14A", r"PANDA 128-patch selectors vs.\ dispersed", "5 / 4", r"Localized (Table~5A only), spatial stratified, equal-grid, component equal-stratified, k-center", biopsy, r"Mixed$^\ddagger$"),
        ("Table 5A", "CPTAC 128-patch selectors, uncapped", "2", r"Localized and k-center vs.\ dispersed (AUROC, BAcc)", r"$10{,}000$; patient cluster", "Exploratory"),
        ("Tables 5A, S14A", r"C16 128- and 512-patch selectors vs.\ dispersed", "4", "Spatial stratified, equal-grid, component equal-stratified, k-center (per budget)", c16, r"Exploratory$^\dagger$"),
        ("Tables 5A, S11B", "C16 ABMIL 128-patch coverage selectors", "4", r"Localized (Table~5A), spatial stratified, k-center, attention top-$k$ vs.\ dispersed", c16, r"Exploratory$^\dagger$"),
        ("Table S8A", "C17 ABMIL, second vs.\\ first training run", "11", r"Unified-rule run minus separately trained initial-rule run in 11 C17 conditions (per metric)", c17, "Sensitivity"),
        ("Table S10", "DSMIL dual-stream readouts", "34", r"Per cohort and metric: 18 dual-stream minus \texttt{bag\_only} and 16 policy vs.\ full-bag contrasts", resection, "Sensitivity"),
        ("Table S11A", "Cross-architecture front-end summary", "28", r"7 policies $\times$ TransMIL, DSMIL $\times$ C16, C17 vs.\ full bag ($\Delta$AUROC)", resection, r"Exploratory$^\dagger$"),
        ("Table S11B", "PANDA, CPTAC, and C16 four-architecture 128-patch matrices", "30", r"Per cohort: 4 architectures $\times$ selectors vs.\ dispersed and top-$k$, and dispersed vs.\ full bag", r"$10{,}000$; slide, patient, or slide", r"Exploratory$^\dagger$"),
        ("Table S11B", "C17 four-model 128-patch selector matrix", "25", r"DSMIL, TransMIL, and two ABMIL checkpoint sets $\times$ selectors vs.\ dispersed (5-center mean; also per center)", c17, r"Mixed$^\ddagger$"),
        ("Table S14D", "MHIM-MIL and MIL-Dropout controls", "8 / 16; 15", r"Selectors within each arm (C16 / PANDA); each arm vs.\ reference (15 per cohort)", r"$10{,}000$; class or provider$\times$ISUP slide", r"Exploratory$^\dagger$"),
        ("Table S14C", "Locked-protocol replication (seeds 6101--6505)", "8", "P1--P5 on PANDA (QWK) and C1--C3 on C16 (AUROC), one joint family", r"$10{,}000$; class or provider$\times$ISUP slide", "Pre-registered"),
    ]
    kinds = [status.split("$")[0].split()[0] for *_, status in families]
    counts = {k: kinds.count(k) for k in ("Exploratory", "Post-hoc", "Mixed", "Sensitivity", "Pre-registered")}
    assert sum(counts.values()) == len(families)
    lines = panel(
        rf"All {len(families)} Holm--Bonferroni families; each is formed separately for every metric",
        "P{52pt}P{92pt}P{24pt}P{154pt}P{66pt}P{46pt}",
        row("Table(s)", "Family / Scope", "$m$", "Included contrasts / Metrics", "Bootstrap ($B$; unit)", "Status"),
        [row(*f) for f in families],
        last=True,
    )
    _write_note(
        "t_supp_18_holm_families",
        r"All $p$-values come from two-sided centered-null bootstrap tests with step-down Holm--Bonferroni adjustment at $\alpha{=}0.05$; in the three seed$\times$patient-cluster families, bold also requires the seed-level paired $t$-test (df${=}4$) to pass Holm. Metrics are not adjusted for one another. "
        rf"Of the {len(families)} families, {counts['Exploratory']} are exploratory, {counts['Post-hoc']} post-hoc, {counts['Mixed']} mixed, {counts['Sensitivity']} sensitivity checks, and {counts['Pre-registered']} pre-registered: the eight-contrast replication of Table~S14C, whose contrasts, seeds, and analysis were fixed in a dated internal protocol before training. "
        r"$^*$The cleanup and fixed-cap pilots were pre-registered under initial checkpoints and later harmonized to single-draw estimands and unified ep.\ 5--19 checkpoints. $^\ddagger$Mixed families combine pre-registered contrasts (localized vs.\ dispersed sampling; C17 ABMIL selectors under initial ep.\ 0--19 checkpoints) with selectors or architectures added later. "
        r"$^\dagger$C16 arms re-evaluated under unified ep.\ 5--19 selection count as exploratory (Table~S16); C16 M2 (Table~3) and C16 policy-matched training (Table~5B) are left unbolded. In Table~S11B, the C16 ABMIL row uses the $m{=}4$ coverage family and the other C16 rows the $m{=}30$ matrix. "
        r"One-layer patient-bootstrap $p$-values quoted in the notes of Tables~S8 and~S9 are Holm-adjusted over the same three architectures. Contrasts outside these families keep unadjusted 95\% CIs and are not bolded, including cells marked $^\S$ in Tables~2, 3, and~S3, the Raw$\to$L2-Platt changes of Table~4B, and the remaining C16 rule, cap, threshold, and checkpoint contrasts in Tables~S4, S12, and~S16.",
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
    ab = pc_all["abmil"]["mean_5centers"]
    _write_note(
        "t_supp_19_c17_m2_per_center",
        rf"Note: Per-center metrics average across 5 training seeds within each held-out CAMELYON17 hospital (counts show negative/positive slides). All three architectures use unified ep.\ 5--19 checkpoints matching Table~4 and Table~S8 identically (ABMIL 5-center mean Full FPR ${ab['Full@Full']['fpr']:.2f}\%$, M2 FPR ${ab['Dyn512@Full']['fpr']:.2f}\%$, $\Delta$FPR {fmt_delta(ab['delta_fpr_m2_minus_full'])}, {ab['centers_with_higher_m2_fpr']}/5 centers with higher M2 FPR).",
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
        gen_supp_05b_hits_and_baselines(),
        gen_supp_06_c16_residual82(),
        gen_supp_07_c17_itc_sensitivity(),
        gen_supp_08_c17_unified_ckpt(),
        gen_supp_08b_c17_contrasts(),
        gen_supp_09_m2_calib_full(),
        gen_supp_09b_symmetric_and_24_settings(),
        gen_supp_10_dsmil_official(),
        gen_supp_11_arch_frontend_and_xsel(),
        gen_supp_12_pathobench_multidraw_recal(),
        gen_supp_12b_threshold_transfer(),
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
