#!/usr/bin/env python3
"""Regenerate the two-panel N=4 Shannon-chain comparison."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from inputs import EDGES, PRED, save

REAL_A = np.array([5.20, 9.60, 19.20, 30.07])
REAL_M_EARTH = np.array([317.8, 95.0, 14.6, 17.10])
REAL_M_JUP = REAL_M_EARTH / 317.8
NAMES = ("Jupiter", "Saturn", "Uranus", "Neptune")
M_STAR = 1.0
M_STAR_ERR = 0.01
A_IN = 4.0


def chain(r_out, r_up, r_down):
    ratio = (r_out / A_IN) ** (1.0 / 3.0)
    spacing = (ratio - 1.0) / (ratio + 1.0)
    mass = (spacing / (0.13 * M_STAR ** (-1.0 / 3.0))) ** 3
    radii = np.geomspace(A_IN, r_out, 4)

    def values(edge, stellar_mass):
        local_ratio = (edge / A_IN) ** (1.0 / 3.0)
        local_spacing = (local_ratio - 1.0) / (local_ratio + 1.0)
        local_mass = (local_spacing / (0.13 * stellar_mass ** (-1.0 / 3.0))) ** 3
        return np.r_[np.geomspace(A_IN, edge, 4), local_mass]

    nominal = np.r_[radii, mass]
    deltas = np.array([
        values(r_out + r_up, M_STAR) - nominal,
        values(r_out - r_down, M_STAR) - nominal,
        values(r_out, M_STAR + M_STAR_ERR) - nominal,
        values(r_out, M_STAR - M_STAR_ERR) - nominal,
    ])
    upper = np.sqrt(np.sum(np.maximum(deltas, 0.0) ** 2, axis=0))
    lower = np.sqrt(np.sum(np.maximum(-deltas, 0.0) ** 2, axis=0))
    return radii, mass, lower[:4], upper[:4], lower[4], upper[4]


plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 11})
fig, axes = plt.subplots(2, 1, figsize=(8.2, 8.0), sharex=True, sharey=True,
                         gridspec_kw={"hspace": 0.08})

for axis, beam, colour, title in zip(
    axes,
    ("2", "5"),
    ("#7b3294", "#1b7837"),
    ("2 au beam", "5 au beam"),
):
    edge = EDGES[beam]
    radii, mass_earth, xlow, xhigh, mlow, mhigh = chain(
        edge["inner"], edge["inner_up"], edge["inner_down"]
    )
    np.testing.assert_allclose(mass_earth,PRED[beam]["four_planet_chain"]["spacing_implied_mass_mearth"])
    mass_jup = mass_earth / 317.8
    axis.axvspan(0, A_IN, color="#b22222", alpha=0.18)
    axis.axvspan(edge["inner"], edge["outer"], color="0.5", alpha=0.28)
    axis.text(A_IN / 2, 0.11, "Asteroid Belt", ha="center", va="center",
              rotation=90, color="#9b2226", weight="bold")
    axis.text((edge["inner"] + edge["outer"]) / 2, 0.11, "Kuiper Belt",
              ha="center", va="center", rotation=90, color="0.35", weight="bold")
    axis.errorbar(
        radii,
        np.full(4, mass_jup),
        xerr=np.vstack((xlow, xhigh)),
        yerr=np.vstack((np.full(4, mlow / 317.8), np.full(4, mhigh / 317.8))),
        fmt="o-", color=colour, lw=2, ms=6, capsize=3,
        label=r"Shannon chain ($N=4$)", zorder=3,
    )
    axis.plot(REAL_A, REAL_M_JUP, "*", color="#ffd000", mec="black", mew=0.8,
              ms=18, label="Solar System giants", zorder=4)
    ratios = REAL_M_EARTH / mass_earth
    offsets = ((24, 12), (0, 12), (0, -24), (0, 12))
    for name, x_value, y_value, ratio_value, offset in zip(
        NAMES, REAL_A, REAL_M_JUP, ratios, offsets
    ):
        axis.annotate(
            f"{name} ({ratio_value:.1f}×)",
            (x_value, y_value), xytext=offset, textcoords="offset points",
            ha="center", va="bottom" if offset[1] > 0 else "top", fontsize=9,
            weight="bold",
        )
    axis.text(0.03, 0.94, title, transform=axis.transAxes, va="top", weight="bold",
              bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "0.6"})
    axis.set_yscale("log")
    axis.set_xlim(0, 51)
    axis.set_ylim(1e-2, 5)
    axis.set_ylabel(r"Planet mass [$M_{\rm Jup}$]")
    axis.grid(alpha=0.15)

axes[-1].set_xlabel("Semimajor axis [au]")
axes[0].legend(loc="upper right", fontsize=8)
save(fig,"four_giants",bbox_inches="tight")
