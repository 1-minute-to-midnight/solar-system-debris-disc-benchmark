"""V4 map layout with the adopted beam-convolved V5 arrays."""
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from inputs import image, save


def draw(maps, beams, labels, stem):
    plt.rcParams.update({"font.family": "serif", "font.size": 11})
    fig, axes = plt.subplots(1, len(beams), figsize=(3.3 * len(beams), 3.45), sharex=True, sharey=True)

    last = None
    for label, ax, fwhm, image in zip(labels, axes, beams, maps):
        extent = image.shape[0] * 0.2 / 2
        last = ax.imshow(
            image,
            origin="lower",
            extent=(-extent, extent, -extent, extent),
            cmap="inferno",
            vmin=0,
            vmax=1,
            interpolation="nearest",
        )
        ax.add_patch(Circle((-55, -54), fwhm / 2, facecolor="white", edgecolor="none"))
        ax.plot([35, 55], [-57, -57], color="white", lw=2.5)
        ax.text(45, -53, "20 au", color="white", ha="center", va="bottom", fontsize=9)
        ax.text(-59, 55, label, color="white", weight="bold", fontsize=12)
        ax.set_xlim(-65, 65)
        ax.set_ylim(-65, 65)
        ax.set_aspect("equal")
        ax.set_xticks((-50, 0, 50))
        ax.set_yticks((-50, 0, 50))
        ax.tick_params(direction="in", color="white", labelcolor="black", length=3)

    axes[0].set_ylabel("Projected distance (au)")
    for ax in axes:
        ax.set_xlabel("Projected distance (au)")

    fig.subplots_adjust(left=0.055, right=0.91, bottom=0.15, top=0.88, wspace=0.035)
    colourbar_axis = fig.add_axes((0.925, 0.18, 0.012, 0.66))
    colourbar = fig.colorbar(last, cax=colourbar_axis)
    colourbar.set_label("Relative surface brightness")
    colourbar.set_ticks((0, 0.5, 1))
    save(fig,stem)


beams = (2,5,10,20)
draw([image(b) for b in beams], beams, [f"({l})  {b} au" for l,b in zip("abcd",beams)], "synthetic_images")
