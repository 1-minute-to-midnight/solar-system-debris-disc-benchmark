"""Recreate the five V5 manuscript PDFs from the derived FITS maps and fit outputs."""
import argparse
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PLOTS = (
    "make_kuiper_belt_figure.py",
    "recalculate_surface_density_profiles.py",
    "make_paper_figure.py",
    "make_multi_planet_figure.py",
    "make_four_planet_comparison.py",
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination directory for the five PDFs")
    parser.add_argument("--run", type=Path, default=HERE.parent / "results/cut-2048")
    args = parser.parse_args()
    for script in PLOTS:
        subprocess.run([sys.executable, HERE / "plotting" / script, args.run, args.output], check=True)
