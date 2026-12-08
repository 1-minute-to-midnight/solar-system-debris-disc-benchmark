# Jena catalogue follow-up

This supplement compares the original JPL benchmark with synthetic images made from the
debiased trans-Neptunian object catalogue supplied by Tobias Morgner (University of Jena).
It records the effect of weighting by the catalogue's debiasing factor, `N_deb`, and of
excluding the 200 entries with the largest factors. The cut was ranked by weight and was
independent of projected location. The full run uses 6,375 catalogue entries. The cut leaves
6,175 entries carrying 0.01433% of the summed debiasing weight in the full catalogue.

The original sampling uses two points per non-resonant orbit. The dense runs use 2,048 or
4,096 uniform mean-anomaly midpoints per non-resonant orbit, while resonant objects retain
their positions at the reference epoch in all runs. Each object's debiasing weight is
distributed over its samples. The images use linear peak normalisation per panel. We
recover radial profiles and compare the two half-maximum crossings of the selected fit,
starting the radial bins at 30 au. The JSON files record all five beam sizes and any
unavailable edge pairs or fit uncertainties.

## V5 manuscript figures and data

The adopted population excludes the 200 highest weights and uses 2,048 positions per
non-resonant orbit. The five PDFs are the figures included in V5.

1. [Synthetic Kuiper Belt images](figures/v5/synthetic_images.pdf)
2. [Recovered radial surface-density profiles](figures/v5/radial_surface_density.pdf)
3. [Single-planet clearing constraints](figures/v5/single_planet_prediction.pdf)
4. [Equal-mass planet chains](figures/v5/multi_planet_chains.pdf)
5. [Four-planet comparison with the Solar System giants](figures/v5/four_giants.pdf)

The [adopted run](results/cut-2048/) contains the numerical edges and planet
predictions. Its [compressed FITS maps](results/cut-2048/images/) cover all five
beams on a 0.2 au pixel grid, each normalised to its own peak. The
`profile_*au.npz` files contain the fitted annulus centres and normalised density
(`radius`, `density`) and the fitted curve (`smooth_radius`, `fitted`).
Radii are in au. The profiles use annuli centred at 30.5–58.5 au. Figure 2 shows
additional points inward to 25 au for display. The unconvolved, debiasing-weighted
catalogue profile is in [catalogue_surface_density.csv](results/cut-2048/catalogue_surface_density.csv).

In the 2 au result, the minimum mass to clear the gap within the Solar System's
age is 0.146 Earth masses per planet. Four planets spanning the gap at a spacing
of 20 mutual Hill radii require 15.7 Earth masses each.

## Reproduce the V5 analysis

From the repository root, install the pinned dependencies with `uv sync --extra test`.
The published FITS maps and profiles are sufficient to re-create all five manuscript
figures and independently repeat the profile fits and planet calculations:

```bash
v5=followup/jena-top-200
uv run python "$v5/code/make_figures.py" build/jena-v5/figures
uv run python "$v5/code/analyse.py" fit "$v5/results/cut-2048/images" build/jena-v5/refit
```

To reproduce the beam maps starting from the orbits, supply the Morgner CSV that
includes mean anomaly and epoch. Keep that input outside the checkout. The following
commands use the default exclusion of the 200 highest weights and 2,048 equal-time
samples per non-resonant orbit:

```bash
run=build/jena-v5/from-orbits
uv run python "$v5/code/analyse.py" maps /path/to/tnos_debiased_classified_masses.csv "$run"
uv run python "$v5/code/analyse.py" fit "$run/images" "$run"
uv run python "$v5/code/make_figures.py" build/jena-v5/from-orbits-figures --run "$run"
```

To reproduce the comparison rows below, use `maps --exclude 0` for the full
population, `--samples 4096` for the denser integration or `--samples 2 --two-random`
for the original sampling. Use a separate output directory per run. The fit uses the
existing benchmark profile and inference library. It preserves nominal crossings if
the covariance estimate fails and records missing crossings explicitly at low resolution.

## Comparison runs

| Catalogue | Positions per non-resonant orbit | Beam (au) | Inner edge (au) | Outer edge (au) | Width (au) | Pearce orbit (au) | Pearce mass (Earth masses) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original JPL | 2 | 2 | 37.06 | 47.12 | 10.06 | 32.59 | 20.56 |
| Original JPL | 2 | 5 | 36.93 | 47.29 | 10.36 | 32.48 | 20.51 |
| Jena full catalogue | 2,048 | 2 | 44.28 | 45.55 | 1.28 | 38.74 | 23.37 |
| Jena full catalogue | 2,048 | 5 | 43.53 | 46.23 | 2.70 | 38.11 | 23.09 |
| Jena top-200 cut | 2 | 2 | 30.49 | 46.86 | 16.37 | 26.96 | 17.86 |
| Jena top-200 cut | 2 | 5 | 30.45 | 47.42 | 16.97 | 26.93 | 17.84 |
| Jena top-200 cut | 2,048 | 2 | 30.35 | 47.41 | 17.06 | 26.85 | 17.80 |
| Jena top-200 cut | 2,048 | 5 | 30.69 | 47.68 | 17.00 | 27.13 | 17.94 |
| Jena top-200 cut | 4,096 | 2 | 30.36 | 47.41 | 17.06 | 26.85 | 17.80 |
| Jena top-200 cut | 4,096 | 5 | 30.69 | 47.68 | 17.00 | 27.13 | 17.94 |

For comparison, Neptune's semimajor axis is 30.07 au and its mass is 17.10 Earth masses.
At 2 au, dense sampling smooths much of the fine structure in the cut image and changes
the inferred orbit by about 0.11 au relative to the equivalent two-position run.
The broader fitted belt relative to the JPL benchmark is mostly due to its smaller inner
half-maximum radius. A separate check extending the fit down to 25 au gives inner edges
of 30.95 au and 30.88 au at 2 and 5 au, respectively, for the dense cut. At both beam
sizes the cut improves the mass estimate relative to JPL and slightly worsens the
orbital estimate. The table reports nominal estimates for the stated selection and model.
The cut is one tested selection of the supplied parent-body catalogue.

- [Radial-profile comparison with the original JPL run](figures/original_vs_tobias_radial_profiles.png)
- [2 au image and radial-profile comparison for two and 2,048 positions per orbit](figures/sampling_comparison_2au.png)
- [Machine-readable edges and predictions](results/)

This supplement contains derived figures and fit outputs. The orbital catalogue was
provided by Tobias Morgner and is separate from these repository outputs. Recreating
the Jena images from orbital records requires access to that catalogue. The root
reproduction command runs the archived JPL benchmark.
