"""V4 radial-profile plotting function, using the fitted V5 profiles."""
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from skimage.restoration import richardson_lucy
from inputs import EDGES, RUN, save
from solar_system_debris_disc.profiles import gaussian_psf


def display_profile(beam, fitted_bins):
    # Extend the measured annuli for display using the original deconvolution.
    data, header = fits.getdata(RUN / "images" / f"alma_sim_{beam:.0f}au.fits.gz", header=True)
    pixel = header["PIXSCALE"]
    deconvolved = richardson_lucy(np.maximum(data.astype(float), 0),
                                  gaussian_psf(beam/pixel), num_iter=15, clip=True)
    y, x = np.indices(data.shape)
    radius = np.hypot(x-data.shape[1]//2, y-data.shape[0]//2)*pixel
    centres = np.arange(25.5,59,1)
    density = np.array([deconvolved[(radius>=r-.5)&(radius<r+.5)].mean()*np.sqrt(r)
                        for r in centres])
    fitted = centres>=30
    density /= density[fitted].max()
    np.testing.assert_array_equal(centres[fitted], fitted_bins["radius"])
    np.testing.assert_allclose(density[fitted], fitted_bins["density"], atol=1e-10)
    return centres, density


def make_figure():
    truth_centres, truth = np.loadtxt(RUN/"catalogue_surface_density.csv", delimiter=",", skiprows=1).T
    truth /= truth[(truth_centres >= 30) & (truth_centres < 60)].max()
    colours = {2.0: "#d62728", 5.0: "#1f77b4"}
    fig, axes = plt.subplots(2, 1, figsize=(12, 14), sharex=True)
    for axis, beam in zip(axes, (2.0, 5.0)):
        result = np.load(RUN / f"profile_{beam:.0f}au.npz")
        colour = colours[beam]
        radius, density = display_profile(beam, result)
        smooth = result["smooth_radius"]
        fitted = result["fitted"]
        edges = EDGES[str(int(beam))]
        axis.plot(truth_centres, truth, "k--", lw=1, alpha=0.5, label="Catalogue surface density")
        axis.plot(radius, density, "-o", color=colour, ms=5, lw=1.5, alpha=0.75,
                  label="Recovered surface density", zorder=5)
        for index, offset in enumerate(np.linspace(-beam / 2, beam / 2, 30)):
            label = "Recovered profile shifted by up to half a beam width" if index == 0 else None
            axis.plot(radius + offset, density, color=colour, alpha=0.06, lw=8,
                      label=label, zorder=1)
        axis.plot(smooth, fitted, color=colour, lw=2.5,
                  label=f"Best fit: {edges['best_model']}")
        axis.axvspan(edges["inner"] - edges["inner_down"],
                    edges["inner"] + edges["inner_up"], color="0.5", alpha=0.22)
        axis.axvspan(edges["outer"] - edges["outer_down"],
                    edges["outer"] + edges["outer_up"], color="0.5", alpha=0.22)
        axis.axvline(edges["inner"], color="0.3", ls="--", lw=1.2)
        axis.axvline(edges["outer"], color="0.3", ls="--", lw=1.2)
        axis.text(0.03, 0.95, f"Beam = {beam:.0f} au", transform=axis.transAxes,
                  va="top", fontsize=16, weight="bold",
                  bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "0.5"})
        axis.set_xlim(25, 60)
        axis.set_ylim(-0.02, 1.12)
        axis.set_ylabel("Normalised surface density", fontsize=18)
        axis.grid(ls=":", alpha=0.2)
        axis.legend(loc="upper right", fontsize=12)
    axes[-1].set_xlabel("Projected radius (au)", fontsize=18)
    fig.tight_layout()
    save(fig,"radial_surface_density",bbox_inches="tight")


make_figure()
