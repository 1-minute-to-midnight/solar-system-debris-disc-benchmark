#!/usr/bin/env python3
"""Regenerate the Shannon-chain summary with publication-facing labels."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from inputs import EDGES, save

M_STAR = 1.0
A_IN = 4.0
A_OUT = EDGES["2"]["inner"]
R_OUT = EDGES["2"]["outer"]
T_STAR = 4570.0


def mass_for_count(number):
    ratio = (A_OUT / A_IN) ** (1.0 / (number - 1.0))
    x = (ratio - 1.0) / (ratio + 1.0)
    return (x / (0.13 * M_STAR ** (-1.0 / 3.0))) ** 3


numbers = np.arange(2, 26)
masses_earth = np.array([mass_for_count(n) for n in numbers])
masses_jup = masses_earth / 317.8
minimum_earth = 4.0 / T_STAR * A_OUT ** 1.5 * M_STAR ** 0.5
minimum_jup = minimum_earth / 317.8
first_too_light = numbers[np.flatnonzero(masses_earth < minimum_earth)[0]]

colours = {2: "#d62728", 4: "#ff7f0e", 7: "#1b9e77", 10: "#377eb8", 15: "#984ea3"}
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 10})
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 7.2), gridspec_kw={"hspace": 0.30})

ax1.axvspan(0.0, A_IN, color="#d98c3a", alpha=0.16)
ax1.axvspan(A_OUT, R_OUT, color="#8da0cb", alpha=0.18)
ax1.axhspan(1e-6, minimum_jup, color="#d95f5f", alpha=0.10)
ax1.axhline(minimum_jup, color="#b22222", lw=1)
ax1.text(5.2, minimum_jup * 0.42,
         f"Minimum mass required to clear ({minimum_earth:.2f} $M_\\oplus$)",
         color="#9c2222", fontsize=8, style="italic")

for number, colour in colours.items():
    mass = mass_for_count(number) / 317.8
    radii = np.geomspace(A_IN, A_OUT, number)
    can_clear = mass >= minimum_jup
    ax1.plot(radii, np.full(number, mass), "o-", color=colour,
             lw=1.5 if can_clear else 1.0, ms=4.5, alpha=0.95 if can_clear else 0.55)
    ax1.text(A_OUT + 0.5, mass, rf"$N={number}$", color=colour, va="center", fontsize=8)

ax1.text(A_IN / 2.0, 0.012, "Asteroid Belt", color="#994c00", ha="center", va="center", rotation=90, fontsize=8)
ax1.text((A_OUT + R_OUT)/2, 0.012, "Kuiper Belt", color="#4c5c92", ha="center", va="center", rotation=90, fontsize=8)
ax1.set(xlim=(0, 48), ylim=(5e-5, 2), yscale="log",
        xlabel="Semimajor axis (au)", ylabel=r"Planet mass ($M_{\rm Jup}$)")
ax1.text(0.02, 0.96, "(a)", transform=ax1.transAxes, va="top", weight="bold")
ax1.grid(alpha=0.18)

ax2.axhspan(1e-6, minimum_jup, color="#d95f5f", alpha=0.10)
ax2.axhspan(minimum_jup, 10, color="#66a061", alpha=0.08)
ax2.axhline(minimum_jup, color="#b22222", lw=1)
ax2.semilogy(numbers, masses_jup, "-", color="0.55", lw=1)
for number, mass in zip(numbers, masses_jup):
    colour = colours.get(number, "0.55")
    ax2.plot(number, mass, "o", color=colour, ms=5 if number in colours else 3.5)
ax2.axvline(first_too_light - 0.5, color="#b22222", ls="--", lw=1)
ax2.annotate(rf"$N_{{\rm crit}}={first_too_light}$", xy=(first_too_light - 0.5, minimum_jup),
             xytext=(19, minimum_jup * 9), ha="center", color="#9c2222",
             arrowprops={"arrowstyle": "->", "color": "#9c2222"})
ax2.text(2.0, minimum_jup * 2.5, "Planets can clear gap", color="#397739", style="italic")
ax2.text(3.2, minimum_jup * 0.35, "Planets too light to clear gap", color="#9c2222", style="italic")
ax2.set(xlim=(0, 26), ylim=(5e-5, 2), yscale="log",
        xlabel="Number of planets $N$", ylabel=r"Minimum mass per planet ($M_{\rm Jup}$)")
ax2.text(0.02, 0.96, "(b)", transform=ax2.transAxes, va="top", weight="bold")
ax2.grid(alpha=0.18)

save(fig,"multi_planet_chains",bbox_inches="tight")
