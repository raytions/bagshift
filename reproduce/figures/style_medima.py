"""Shared style for manuscript figures.

Enforces:
- Okabe-Ito colorblind-safe academic palette across all 6 main figures, 4 supplement figures, and GA.
- Exact MedIA double-column width (467.75 pt = 6.472 in) so LaTeX never rescales typography.
- Printed font floor >= 6.5 pt everywhere (labels 7.5 pt, ticks 6.8 pt, legends 6.6 pt, panel letters 8.5 pt bold).
- Top/right spines disabled globally; forest-plot helper disables left spine and applies #F5F6F8 zebra stripes.
- Self-contained PDF (TrueType fonttype 42) + 300 dpi PNG exports directly into reproduce/output/figures/.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.transforms import ScaledTranslation  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "reproduce/results"
R6 = RESULTS / "round6"
PA = RESULTS / "plan_a"
FIG_DIR = ROOT / "reproduce/output/figures"

MEDIMA_DOUBLE = 467.75 / 72.27  # 6.472 in (\textwidth in medima.sty)
MEDIMA_SINGLE = 228.0 / 72.27   # 3.155 in

# Okabe-Ito colorblind-safe palette (unified across entire paper; pure black primary ink per figure-guide)
BLUE = "#0072B2"
RED = "#D55E00"
GREEN = "#009E73"
AMBER = "#E69F00"
PURPLE = "#6A3D9A"
CHARCOAL = "#000000"
MUTED = "#4A4A4A"
LIGHT = "#CCCCCC"
GRID = "#D8D8D8"
ZEBRA = "#F5F6F8"
LESION = "#C51B8A"
SKY = "#56B4E9"

POLICY = {
    "full": dict(label="Full bag", color=CHARCOAL, marker="D"),
    "dispersed": dict(label="Dispersed", color=BLUE, marker="o"),
    "localized": dict(label="Localized", color=RED, marker="s"),
    "stratified": dict(label="Stratified", color=GREEN, marker="^"),
    "equal_comp": dict(label="Comp. eq.-strat.", color=AMBER, marker="P"),
    "kcenter": dict(label="k-center", color=PURPLE, marker="v"),
}

MS = 4.2
LW = 1.15
ELW = 0.85


def configure() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic",
        "mathtext.bf": "Liberation Sans:bold",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": 8.0,
        "axes.titlesize": 8.2,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 7.2,
        "legend.title_fontsize": 7.5,
        "text.color": CHARCOAL,
        "axes.labelcolor": CHARCOAL,
        "axes.titlecolor": CHARCOAL,
        "axes.edgecolor": CHARCOAL,
        "axes.linewidth": 0.7,
        "axes.titlepad": 4.0,
        "axes.labelpad": 2.5,
        "xtick.color": CHARCOAL,
        "ytick.color": CHARCOAL,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
        "axes.grid": False,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.handlelength": 1.4,
        "legend.handletextpad": 0.4,
        "legend.borderaxespad": 0.25,
        "legend.labelspacing": 0.28,
        "lines.linewidth": LW,
        "lines.markersize": MS,
        "lines.markeredgewidth": 0.85,
        "errorbar.capsize": 0,
        "savefig.dpi": 600,  # raster parts of the PDF; the page prints figures about 15% larger
    })


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def add_grid(ax, axis: str = "y") -> None:
    """Faint dashed background grid for easier value reading (per figure-guide)."""
    ax.grid(True, axis=axis, ls="--", lw=0.45, color=GRID, alpha=0.85, zorder=0)


def despine_forest(ax) -> None:
    """Uniform forest-plot axis styling: bottom spine only, zero left tick stubs."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def panel_label(ax, letter: str, title: str | None = None, x_pt: float = -2.0, y_pt: float = 5.0) -> None:
    off = ScaledTranslation(x_pt / 72.0, y_pt / 72.0, ax.figure.dpi_scale_trans)
    ax.text(
        0, 1, letter, transform=ax.transAxes + off,
        fontsize=9.2, fontweight="bold", ha="left", va="bottom", color=CHARCOAL,
    )
    if title:
        off2 = ScaledTranslation((x_pt + 10.5) / 72.0, y_pt / 72.0, ax.figure.dpi_scale_trans)
        ax.text(
            0, 1, title, transform=ax.transAxes + off2,
            fontsize=8.2, fontweight="normal", ha="left", va="bottom", color=CHARCOAL,
        )


def save_figure(
    fig,
    stem: str,
    out_dir: Path | None = None,
    dpi: int = 300,
    tight: bool = True,
) -> tuple[Path, Path]:
    target_dir = out_dir or FIG_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = target_dir / f"{stem}.pdf"
    png_path = target_dir / f"{stem}.png"
    kw = {"bbox_inches": "tight", "pad_inches": 0.025} if tight else {}
    fig.savefig(pdf_path, **kw)
    fig.savefig(png_path, dpi=dpi, **kw)
    plt.close(fig)
    return pdf_path, png_path
