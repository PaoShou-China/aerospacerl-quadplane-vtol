"""Compatibility entrypoint delegating to ``aggregate_v2.py`` and
``generate_paper_figures.py`` (v2 pipeline).

Retained so existing calls to ``python experiments/analysis/plot_results.py``
generate the exact unified v2 macros, tables, and Fig. 3--7 PDFs.
"""

import argparse
import subprocess
import sys
from pathlib import Path

_DIR = Path(__file__).resolve().parent
_EXP = _DIR.parent


def main():
    ap = argparse.ArgumentParser(description="Run v2 table aggregation and figure generation.")
    ap.add_argument("--results-dir", type=Path, default=_EXP / "results_v2")
    ap.add_argument("--tab-dir", type=Path, default=_EXP.parent / "manuscript" / "tables")
    ap.add_argument("--fig-dir", type=Path, default=_EXP.parent / "manuscript" / "images" / "figures")
    ap.add_argument("--pending", action="store_true")
    args = ap.parse_args()

    agg_cmd = [
        sys.executable, str(_DIR / "aggregate_v2.py"),
        "--results-dir", str(args.results_dir),
        "--tab-dir", str(args.tab_dir),
    ]
    fig_cmd = [
        sys.executable, str(_DIR / "generate_paper_figures.py"),
        "--results-dir", str(args.results_dir),
        "--fig-dir", str(args.fig_dir),
    ]
    if args.pending:
        agg_cmd.append("--pending")
        fig_cmd.append("--placeholder")

    subprocess.check_call(agg_cmd)
    subprocess.check_call(fig_cmd)


if __name__ == "__main__":
    main()
