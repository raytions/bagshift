from __future__ import annotations

import json
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "artifacts/results/panda/objective_selector_draws"
CONF_INPUT = ROOT / "artifacts/results/confirmatory_frozen_alpha/panda"
XARCH_JSON = ROOT / "artifacts/results/panda/xarch_objective/summary.json"
OBJ_MATRIX_JSON = ROOT / "artifacts/results/panda/objective_matrix_summary.json"
OUTPUT_JSON = ROOT / "artifacts/results/panda/objective_selector_draws_summary.json"
OUTPUT_MD = ROOT / "artifacts/results/panda/objective_selector_draws_summary.md"
TEX_OBJ = ROOT / "reproduce/output/tables/t_panda_objective_10draw.tex"
TEX_XARCH = ROOT / "reproduce/output/tables/t_panda_xarch_alpha05.tex"

VARIANTS = (
    ("Baseline", "full", "Reference only"),
    ("Deletion", "random", "Random deletion only"),
    ("Exposure", "spatial", "Localized-policy only"),
    ("Weight", "matched", "Matched avg., $\\alpha=0.5$"),
    ("Weight", "matched_heavy", "Matched avg., $\\alpha=1$"),
    ("Weight", "alpha200", "Matched avg., $\\alpha=2$"),
    ("Consistency", "kl", "Matched + reference KL"),
    ("Reduction", "minimax", "Sampled within-case max."),
    ("Reduction", "worst", "Matched + within-case max."),
)
CONF_VARIANTS = (
    ("Baseline", "full", "Reference only"),
    ("Weight", "matched_heavy", "Matched avg., $\\alpha=1$"),
    ("Reduction", "worst", "Matched + within-case max."),
)
SEEDS = (3407, 2027, 17, 101, 911)
CONF_SEEDS = (6101, 6202, 6303, 6404, 6505)
POLICIES = ("random_budget_128", "spatial_window_128", "stripe_window_128")


def mean_sd(values: list[float]) -> list[float]:
    return [statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0]


def fmt_md(pair: list[float], signed: bool = False) -> str:
    if signed:
        return f"{pair[0]:+.2f}±{pair[1]:.2f}"
    return f"{pair[0]:.2f}±{pair[1]:.2f}"


def fmt_tex(pair: list[float], signed: bool = False, bold: bool = False) -> str:
    val = f"{pair[0]:+.2f}" if signed else f"{pair[0]:.2f}"
    inner = f"{val}\\pm{pair[1]:.2f}"
    return f"$\\mathbf{{{inner}}}$" if bold else f"${inner}$"


def summarize_variant(paths_by_seed: dict[int, list[Path]]) -> dict[str, object]:
    row: dict[str, object] = {"seeds": [], "draws_per_seed": 0, "levels": {}, "policies": {}}
    per_level: dict[str, list[float]] = {"full": [], **{p: [] for p in POLICIES}}
    per_policy = {
        p: {"seed_mean_signed_delta": [], "seed_draw_sd": [], "seed_worst_signed_delta": []}
        for p in POLICIES
    }
    for seed, paths in paths_by_seed.items():
        if not paths:
            continue
        row["seeds"].append(seed)
        row["draws_per_seed"] = len(paths)
        runs = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
        available = set(runs[0]["policies"].keys())
        for key in ("full", *POLICIES):
            if key in available:
                per_level[key].append(statistics.mean([100.0 * run["policies"][key]["qwk"] for run in runs]))
        for policy in POLICIES:
            if policy not in available:
                continue
            # Signed convention: M(p) - M(p_0) (negative = degradation)
            signed_deltas = [
                100.0 * (run["policies"][policy]["qwk"] - run["policies"]["full"]["qwk"])
                for run in runs
            ]
            per_policy[policy]["seed_mean_signed_delta"].append(statistics.mean(signed_deltas))
            per_policy[policy]["seed_draw_sd"].append(
                statistics.stdev(signed_deltas) if len(signed_deltas) > 1 else 0.0
            )
            per_policy[policy]["seed_worst_signed_delta"].append(min(signed_deltas))

    for key, vals in per_level.items():
        if vals:
            row["levels"][key] = {"per_seed": vals, "mean_sd": mean_sd(vals)}
    for policy, values in per_policy.items():
        if values["seed_mean_signed_delta"]:
            row["policies"][policy] = {
                **values,
                "mean_signed_delta_across_seeds": mean_sd(values["seed_mean_signed_delta"]),
                "mean_selector_sd": statistics.mean(values["seed_draw_sd"]),
                "worst_draw_signed_delta_across_seeds": mean_sd(values["seed_worst_signed_delta"]),
            }
    return row


def write_xarch_tex() -> None:
    """Programmatically emit PANDA four-architecture alpha=0.5 table (1 draw/seed, signed deltas)."""
    if not XARCH_JSON.exists() or not OBJ_MATRIX_JSON.exists():
        return
    xarch = json.loads(XARCH_JSON.read_text(encoding="utf-8"))
    obj = json.loads(OBJ_MATRIX_JSON.read_text(encoding="utf-8"))

    # ABMIL 1-draw from objective_matrix_summary.json (matched alpha=0.5 & worst; already x100)
    abmil_rows = {}
    for arm in ("matched", "worst"):
        a = obj[arm]
        ref_vals = list(a["full"]["qwk"])
        disp_vals = list(a["random_budget_128"]["qwk"])
        loc_vals = list(a["spatial_window_128"]["qwk"])
        d_disp = [d - r for r, d in zip(ref_vals, disp_vals)]
        d_loc = [loc - r for r, loc in zip(ref_vals, loc_vals)]
        abmil_rows[arm] = {
            "ref": mean_sd(ref_vals),
            "disp": mean_sd(disp_vals),
            "loc": mean_sd(loc_vals),
            "d_disp": mean_sd(d_disp),
            "d_loc": mean_sd(d_loc),
        }

    tex_lines = []
    for arch_label, arch_key in (("ABMIL", "abmil"), ("CLAM-SB", "clam"), ("DSMIL", "dsmil"), ("TransMIL", "transmil")):
        for arm_key, arm_label in (("matched", "Matched avg."), ("worst", "Matched + max.")):
            if arch_key == "abmil":
                r = abmil_rows[arm_key]
            else:
                o = xarch[arch_key]["objectives"][arm_key]
                r = {
                    "ref": [100.0 * o["full"]["mean"], 100.0 * o["full"]["sd"]],
                    "disp": [100.0 * o["random_budget_128"]["mean"], 100.0 * o["random_budget_128"]["sd"]],
                    "loc": [100.0 * o["spatial_window_128"]["mean"], 100.0 * o["spatial_window_128"]["sd"]],
                    "d_disp": [-100.0 * o["budget_degradation"]["mean"], 100.0 * o["budget_degradation"]["sd"]],
                    "d_loc": [-100.0 * o["spatial_degradation"]["mean"], 100.0 * o["spatial_degradation"]["sd"]],
                }
            name_col = arch_label if arm_key == "matched" else ""
            tex_lines.append(
                " & ".join([
                    name_col,
                    arm_label,
                    fmt_tex(r["ref"]),
                    fmt_tex(r["disp"]),
                    fmt_tex(r["loc"]),
                    fmt_tex(r["d_disp"], signed=True),
                    fmt_tex(r["d_loc"], signed=True),
                ])
                + " \\\\"
            )
    TEX_XARCH.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")


def main() -> None:
    summary: dict[str, dict] = {"primary_10draw": {}, "replication_1draw": {}}

    for _, variant, _ in VARIANTS:
        paths_by_seed = {
            seed: sorted(INPUT.glob(f"{variant}_s{seed}_d*.json"))
            for seed in SEEDS
        }
        summary["primary_10draw"][variant] = summarize_variant(paths_by_seed)

    for _, variant, _ in CONF_VARIANTS:
        paths_by_seed = {
            seed: [CONF_INPUT / f"{variant}_s{seed}.json"]
            for seed in CONF_SEEDS
            if (CONF_INPUT / f"{variant}_s{seed}.json").exists()
        }
        summary["replication_1draw"][variant] = summarize_variant(paths_by_seed)

    # Markdown summary (signed deltas: M(p) - M(p_0))
    lines = [
        "# PANDA Objective Matrix Summary (Unified 10-Draw Primary Protocol + Locked-Protocol 1-Draw Replication)",
        "",
        "Signed convention: Δ(p) = M(p) − M(p_0) (negative = degradation). QWK ×100, mean ± seed SD.",
        "",
        "| Training control | Seeds×draws | Ref. (≤512) | Dispersed-128 | Localized-128 | Δ Dispersed | Δ Localized | Spatial draw SD | Δ Stripe |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    tex_lines = []
    for family, variant, label in VARIANTS:
        row = summary["primary_10draw"][variant]
        if not row["seeds"]:
            continue
        ref = row["levels"]["full"]["mean_sd"]
        disp = row["levels"]["random_budget_128"]["mean_sd"]
        loc = row["levels"]["spatial_window_128"]["mean_sd"]
        d_disp = row["policies"]["random_budget_128"]["mean_signed_delta_across_seeds"]
        d_loc = row["policies"]["spatial_window_128"]["mean_signed_delta_across_seeds"]
        d_stripe = row["policies"]["stripe_window_128"]["mean_signed_delta_across_seeds"]
        sp_sd = row["policies"]["spatial_window_128"]["mean_selector_sd"]
        lines.append(
            "| "
            + " | ".join([
                label.replace("$\\alpha=", "α=").replace("$", ""),
                f"{len(row['seeds'])}×{row['draws_per_seed']}",
                fmt_md(ref),
                fmt_md(disp),
                fmt_md(loc),
                fmt_md(d_disp, signed=True),
                fmt_md(d_loc, signed=True),
                f"{sp_sd:.2f}",
                fmt_md(d_stripe, signed=True),
            ])
            + " |"
        )
        is_hl = variant == "matched_heavy"
        lbl_tex = f"\\textbf{{{label}}}$^\\dagger$" if is_hl else label
        tex_lines.append(
            " & ".join([
                family,
                lbl_tex,
                fmt_tex(ref, bold=is_hl),
                fmt_tex(disp, bold=is_hl),
                fmt_tex(loc, bold=is_hl),
                fmt_tex(d_disp, signed=True, bold=is_hl),
                fmt_tex(d_loc, signed=True, bold=is_hl),
            ])
            + " \\\\"
        )

    tex_lines.append("\\midrule")
    tex_lines.append(
        "\\multicolumn{7}{l}{\\emph{Locked-protocol replication (frozen $\\alpha=1$; new seeds 6101--6505, 1 draw/seed per locked protocol)}} \\\\"
    )
    lines.append("")
    lines.append("### Locked-protocol replication (frozen α=1; seeds 6101–6505, 1 draw/seed)")
    lines.append("| Training control | Seeds×draws | Ref. (≤512) | Dispersed-128 | Localized-128 | Δ Dispersed | Δ Localized |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for family, variant, label in CONF_VARIANTS:
        row = summary["replication_1draw"][variant]
        if not row["seeds"]:
            continue
        ref = row["levels"]["full"]["mean_sd"]
        disp = row["levels"]["random_budget_128"]["mean_sd"]
        loc = row["levels"]["spatial_window_128"]["mean_sd"]
        d_disp = row["policies"]["random_budget_128"]["mean_signed_delta_across_seeds"]
        d_loc = row["policies"]["spatial_window_128"]["mean_signed_delta_across_seeds"]
        lines.append(
            "| "
            + " | ".join([
                label.replace("$\\alpha=", "α=").replace("$", ""),
                f"{len(row['seeds'])}×{row['draws_per_seed']}",
                fmt_md(ref),
                fmt_md(disp),
                fmt_md(loc),
                fmt_md(d_disp, signed=True),
                fmt_md(d_loc, signed=True),
            ])
            + " |"
        )
        tex_lines.append(
            " & ".join([
                family,
                label,
                fmt_tex(ref),
                fmt_tex(disp),
                fmt_tex(loc),
                fmt_tex(d_disp, signed=True),
                fmt_tex(d_loc, signed=True),
            ])
            + " \\\\"
        )

    OUTPUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    OUTPUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    TEX_OBJ.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    write_xarch_tex()
    print(OUTPUT_MD)


if __name__ == "__main__":
    main()
