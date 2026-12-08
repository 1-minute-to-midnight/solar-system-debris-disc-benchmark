"""Build Jena beam maps from a supplied catalogue, or refit saved beam maps."""
import argparse
import json
from pathlib import Path

import numpy as np
from astropy.io import fits

from solar_system_debris_disc import profiles, results
from solar_system_debris_disc.inference import all_model_intersections, prediction
from jena_pipeline import BEAMS, PIXEL_AU, REFERENCE_MJD, convolve, make_raw_image, read_catalogue


def make_maps(catalogue, output, exclude, samples, two_random):
    cols, _ = read_catalogue(catalogue)
    if exclude < 0 or exclude >= len(cols["a"]):
        raise ValueError("The exclusion count must leave at least one object")
    if samples < 1 or (two_random and samples != 2):
        raise ValueError("Use a positive sample count, or two samples for the random control")
    if two_random:
        # Assign phases before the cut so a surviving object keeps the same random draws.
        phases = np.zeros((len(cols["a"]), 2))
        rng = np.random.default_rng(123)
        for kind in ("clas", "scat", "det"):
            mask = cols["type"] == kind
            phases[mask] = rng.uniform(0, 2*np.pi, (mask.sum(), 2))
        cols["_fixed_random_phases"] = phases
    ranked = np.argsort(-cols["N_deb"], kind="stable")
    keep = np.ones(len(ranked), dtype=bool)
    keep[ranked[:exclude]] = False
    retained = {key: values[keep] for key, values in cols.items()}
    raw, _, radial, _ = make_raw_image(retained, samples=samples, integration=not two_random)
    image_dir = output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(output / "catalogue_surface_density.csv", radial, delimiter=",",
               header="radius_au,weighted_surface_density", comments="")
    for beam in BEAMS:
        image = convolve(raw, beam)
        header = fits.Header()
        for key, value in {
            "NOCUTS": exclude == 0, "NCUT": exclude, "NSOURCE": int(keep.sum()),
            "NSMEAR": samples, "BEAMFWHM": beam, "PIXSCALE": PIXEL_AU,
            "REFMJD": REFERENCE_MJD, "WEIGHT": "N_deb", "TEMPRAD": "projected",
            "SMEAR": "fixed random" if two_random else "midpoint",
        }.items():
            header[key] = value
        fits.writeto(image_dir / f"alma_sim_{beam}au.fits.gz", image / image.max(),
                     header, overwrite=True)


def estimate_edges(fit, radii):
    """Keep nominal crossings when the selected profile has no usable covariance errors."""
    try:
        return dict(profiles.edge_uncertainties(fit, radii), uncertainty_valid=True)
    except (ValueError, IndexError, RuntimeError) as error:
        curve = fit.eval(r=radii)
        try:
            inner, outer, _ = profiles.half_max_edges(radii, curve)
        except (IndexError, ValueError):
            inner = outer = None
        return dict(inner=inner, outer=outer, half_max=float(curve.max()/2),
                    inner_up=None, inner_down=None, outer_up=None, outer_down=None,
                    uncertainty_valid=False, uncertainty_failure=str(error), valid_draws=None)


def planet_predictions(edge):
    if edge["inner"] is None or edge["outer"] is None:
        return {"status": "No pair of half-maximum edges in the unchanged 30-60 au fit interval",
                "uncertainty_valid": False}
    valid = edge["uncertainty_valid"]
    row = {"uncertainty_valid": valid}
    for model, field in [("median", "median"), ("pearce", "pearce_wyatt")]:
        if valid:
            values, up, down = results.propagated_prediction(edge, model=model)
        else:
            values = prediction(edge["inner"], edge["outer"], model=model)
            up = down = [None]*3
        summary = {}
        for i, (value_key, prefix) in enumerate([
            ("semimajor_axis_au", "semimajor_axis"), ("mass_mearth", "mass"),
            ("stirring_eccentricity", "stirring_eccentricity"),
        ]):
            summary[value_key] = values[i]
            summary[prefix+"_up"] = up[i]
            summary[prefix+"_down"] = down[i]
        row[field] = summary
    row["all_clearance_models"] = {
        name: {"semimajor_axis_au": orbit, "mass_mearth": mass}
        for name, (orbit, mass) in all_model_intersections(edge["inner"]).items()
    }
    # Use the nominal solution even when the uncertainty calculation failed.
    chain = results.four_planet_chain({k: 0. if v is None else v for k,v in edge.items()})
    if not valid:
        for key in chain:
            if key.endswith(("_up", "_down")):
                chain[key] = None
    row["four_planet_chain"] = chain
    return row


def refit(images, output):
    output.mkdir(parents=True, exist_ok=True)
    edges, planets = {}, {}
    for beam in BEAMS:
        fit = profiles.recover_and_fit((images / f"alma_sim_{beam}au.fits.gz").resolve(),
                                       estimate_edges=estimate_edges)
        edges[str(beam)] = dict(best_model=fit["best_name"], **fit["edges"],
                                ranking_bic=fit["ranking_bic"], ranking_aic=fit["ranking_aic"])
        planets[str(beam)] = planet_predictions(fit["edges"])
        radii = fit["smooth_radius"]
        np.savez(output / f"profile_{beam}au.npz", radius=fit["radial_centres"],
                 density=fit["surface_density"], smooth_radius=radii,
                 fitted=fit["best_fit"].eval(r=radii))
        print(f'{beam} au: {fit["best_name"]}', flush=True)
    for filename, data in [("surface_density_edges", edges), ("planet_predictions", {"beams": planets})]:
        (output / (filename+".json")).write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    maps = commands.add_parser("maps", help="Build derived images from the supplied orbital catalogue")
    maps.add_argument("catalogue", type=Path)
    maps.add_argument("output", type=Path)
    maps.add_argument("--exclude", type=int, default=200)
    maps.add_argument("--samples", type=int, default=2048)
    maps.add_argument("--two-random", action="store_true", help="Use the original random sampling with --samples 2")
    fit = commands.add_parser("fit", help="Recover profiles and infer planets from the five compressed FITS maps")
    fit.add_argument("images", type=Path)
    fit.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "maps":
        make_maps(args.catalogue, args.output, args.exclude, args.samples, args.two_random)
    else:
        refit(args.images, args.output)
