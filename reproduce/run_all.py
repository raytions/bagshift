"""One-command reproduction of all 24 numbered tables (28 bodies and 23 notes), 10 manuscript/supplement figures, and graphical abstract."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPRO = ROOT / "reproduce"
FIG_SCRIPTS = [
    "make_fig1_framework.py",
    "make_fig2_specimen_contrast.py",
    "make_fig3_hypergeometric_paradox.py",
    "make_fig4_m2_calibration_rescue.py",
    "make_fig5_frontend_forest.py",
    "make_fig6_coverage_latency.py",
    "make_supp_figures.py",
    "make_graphical_abstract.py",
]


def main() -> None:
    subprocess.run([sys.executable, str(REPRO / "generate_tables.py")], check=True, cwd=str(ROOT))
    for script in FIG_SCRIPTS:
        subprocess.run([sys.executable, str(REPRO / "figures" / script)], check=True, cwd=str(ROOT))
    print(f"All 24 tables (28 bodies and 23 notes) and 11 figures generated under {REPRO / 'output'}")


if __name__ == "__main__":
    main()
