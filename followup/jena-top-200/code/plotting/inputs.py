"""Shared inputs and output directory passed to each manuscript figure script."""
import argparse
import json
from pathlib import Path

import matplotlib
from astropy.io import fits

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("run", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
RUN = args.run
EDGES = json.loads((RUN / "surface_density_edges.json").read_text())
PRED = json.loads((RUN / "planet_predictions.json").read_text())["beams"]


def image(beam):
    return fits.getdata(RUN / "images" / f"alma_sim_{beam}au.fits.gz")


def save(fig, stem, **options):
    args.output.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output / (stem + ".pdf"), dpi=300, **options)
