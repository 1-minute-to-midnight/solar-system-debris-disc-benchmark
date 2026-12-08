"""Jena catalogue ingestion and no-cut, debiasing-weighted orbit images.

The supplied catalogue is authoritative for population, classification and
weights. No orbital elements, weights or class labels are repaired or filtered.
"""
from __future__ import annotations

import csv
import hashlib
import io
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from astropy.time import Time
from scipy.ndimage import gaussian_filter

REFERENCE_MJD = 61104.614583333336
PIXEL_AU = 0.2
HALF_FIELD_AU = 120.0
BEAMS = (2, 3, 5, 10, 20)
MASS_COLUMN_TO_MEARTH = 1e-3  # Catalogue header: m in 0.001 Earth masses.


def object_weights(cols, weighting='debiasing'):
    """Return each body's total weight before orbit sampling and temperature."""
    if weighting == 'debiasing':
        weights = cols['N_deb']
    elif weighting == 'mass-debiased':
        mass = cols['m']
        if not np.isfinite(mass).all() or np.any(mass <= 0):
            raise ValueError('Mass weighting requires positive finite supplied masses')
        weights = mass * MASS_COLUMN_TO_MEARTH * cols['N_deb']
    else:
        raise ValueError(f'Unknown weighting: {weighting}')
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError('Object weights must be positive and finite')
    return weights


def weight_audit(cols, weighting):
    weights = object_weights(cols, weighting)
    order = np.argsort(-weights, kind='stable')
    return {
        'scheme': weighting,
        'formula': 'm * N_deb' if weighting == 'mass-debiased' else 'N_deb',
        'weight_unit': 'Earth masses' if weighting == 'mass-debiased' else 'represented objects',
        'catalogue_mass_unit': '0.001 Earth masses',
        'sum_weights': float(weights.sum()),
        'weight_effective_number': float(weights.sum()**2 / np.square(weights).sum()),
        'top_three_weight_fraction': float(weights[order[:3]].sum()/weights.sum()),
        'top_weights': [dict(designation=str(cols['Designation'][i]),
                             type=str(cols['type'][i]), N_deb=float(cols['N_deb'][i]),
                             mass_mearth=float(cols['m'][i]*MASS_COLUMN_TO_MEARTH),
                             weight=float(weights[i]), fraction=float(weights[i]/weights.sum()))
                       for i in order[:20]],
    }


def read_catalogue(path: Path) -> tuple[dict, dict]:
    raw = path.read_bytes()
    text = raw.decode('utf-8-sig')
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith('type,Designation,'))
    rows = list(csv.DictReader(io.StringIO('\n'.join(lines[start:]))))
    if not rows or len({row['Designation'] for row in rows}) != len(rows):
        raise ValueError('Catalogue is empty or has duplicate object designations')
    cols = {}
    for key in rows[0]:
        if key in ('Designation', 'type', 'res', 'epoch'):
            cols[key] = np.array([row[key].strip() for row in rows])
        else:
            cols[key] = np.array([float(row[key]) for row in rows])
            if not np.isfinite(cols[key]).all():
                raise ValueError(f'Non-finite {key}; do not silently discard objects')
    for condition, name in [(cols['a'] > 0, 'a > 0'),
                            ((cols['e'] >= 0) & (cols['e'] < 1), '0 <= e < 1'),
                            (cols['N_deb'] > 0, 'N_deb > 0'),
                            ((cols['inc'] >= 0) & (cols['inc'] <= 180), 'inclination')]:
        if not condition.all():
            raise ValueError(f'Invalid {name}; no cuts permitted')
    if not set(cols['type']) <= {'res', 'clas', 'scat', 'det'}:
        raise ValueError('Unknown supplied classification')
    dates = [datetime.strptime(value, '%Y%m%d') for value in cols['epoch']]
    cols['epoch_mjd'] = Time(dates, scale='utc').mjd
    # Same two-body phase propagation and year convention as the original code.
    cols['M_reference'] = (np.deg2rad(cols['mean_anomaly']) +
                          2*np.pi / cols['a']**1.5 *
                          (REFERENCE_MJD-cols['epoch_mjd'])/365.25) % (2*np.pi)
    weights = cols['N_deb']
    order = np.argsort(weights)[::-1]
    audit = {
        'source_sha256': hashlib.sha256(raw).hexdigest(),
        'rows': len(rows), 'rows_dropped': 0,
        'types': dict(Counter(cols['type'])),
        'epochs': dict(Counter(cols['epoch'])),
        'reference_mjd': REFERENCE_MJD,
        'epoch_interpretation': 'Calendar YYYYMMDD at midnight; UTC assumed as in prior pipeline. Source does not specify time scale.',
        'sum_N_deb': float(weights.sum()),
        'weight_effective_number': float(weights.sum()**2 / np.square(weights).sum()),
        'top_three_weight_fraction': float(weights[order[:3]].sum()/weights.sum()),
        'top_weights': [dict(designation=str(cols['Designation'][i]),
                             type=str(cols['type'][i]), a_au=float(cols['a'][i]),
                             N_deb=float(weights[i]), fraction=float(weights[i]/weights.sum()))
                        for i in order[:10]],
        'resonant_without_resonance_label': cols['Designation'][
            (cols['type'] == 'res') & (cols['res'] == '')].tolist(),
    }
    return cols, audit


def eccentric_anomaly(mean_anomaly, eccentricity):
    """Vector Newton solution with a bisection fallback near e=1."""
    m, e = np.broadcast_arrays(np.asarray(mean_anomaly), np.asarray(eccentricity))
    m = m % (2*np.pi)
    E = np.where(e < .8, m, np.pi).copy()
    for _ in range(50):
        step = (E-e*np.sin(E)-m)/(1-e*np.cos(E))
        E -= np.clip(step, -1.0, 1.0)
        if np.max(np.abs(E-e*np.sin(E)-m)) < 2e-13:
            break
    bad = np.abs(E-e*np.sin(E)-m) > 2e-12
    if np.any(bad):
        lo = np.zeros(np.count_nonzero(bad)); hi = np.full_like(lo, 2*np.pi)
        for _ in range(52):
            mid = (lo+hi)/2
            below = mid-e[bad]*np.sin(mid) < m[bad]
            lo = np.where(below, mid, lo); hi = np.where(below, hi, mid)
        E[bad] = (lo+hi)/2
    if np.max(np.abs(E-e*np.sin(E)-m)) > 3e-12:
        raise RuntimeError('Kepler solver failed')
    return E


def coordinates(a, e, inc, node, peri, M):
    E = eccentric_anomaly(M, e)
    xp = a*(np.cos(E)-e)
    yp = a*np.sqrt(1-e*e)*np.sin(E)
    ci, si = np.cos(inc), np.sin(inc)
    cn, sn = np.cos(node), np.sin(node)
    cw, sw = np.cos(peri), np.sin(peri)
    x = (cn*cw-sn*sw*ci)*xp + (-cn*sw-sn*cw*ci)*yp
    y = (sn*cw+cn*sw*ci)*xp + (-sn*sw+cn*cw*ci)*yp
    z = sw*si*xp+cw*si*yp
    return x, y, z


def neptune_position():
    """Same JPL approximate-elements coefficients used in the original analysis."""
    t = (REFERENCE_MJD-51544.5)/36525.0
    a = 30.06992276 + .00026291*t
    e = .00859048 + .00005105*t
    inc = np.deg2rad(1.77004347+.00035372*t)
    L = (-55.12002969+218.45945325*t) % 360
    varpi = (44.96476227-.32241464*t) % 360
    node = (131.78422574-.00508664*t) % 360
    x,y,z = coordinates(np.array([a]),np.array([e]),inc,np.deg2rad(node),
                        np.deg2rad(varpi-node),np.array([np.deg2rad(L-varpi)]))
    return {'mean_longitude_deg': float(L),
            'image_position_angle_deg': float(np.rad2deg(np.arctan2(y[0],x[0])) % 360),
            'x_au':float(x[0]),'y_au':float(y[0]),'z_au':float(z[0])}


def make_raw_image(cols, samples=2, seed=123, integration=False,
                   temperature_radius='projected', half_field=HALF_FIELD_AU,
                   weighting='debiasing'):
    """Retain every object. Render a finite padded field, recording outside flux.

    Two random phases reproduce the prior sampling recipe. For the convergence
    control, midpoint quadrature densely samples uniform mean anomaly instead.
    Every object's samples sum to its selected weight; resonant objects retain M.
    """
    body_weights = object_weights(cols, weighting)
    rng = np.random.default_rng(seed)
    half_pixels = int(round(half_field/PIXEL_AU))
    side = 2*half_pixels+1
    bin_edges = (np.arange(side+1)-half_pixels-.5)*PIXEL_AU
    raw = np.zeros((side,side))
    number_map = np.zeros_like(raw)
    radial_bins = np.arange(0., 200.1, .1)
    radial_counts = np.zeros(len(radial_bins)-1)
    flux_all = 0.; sum_weights = 0.; all_samples = 0
    by_type = {}
    for kind in ['res','clas','scat','det']:
        indices = np.flatnonzero(cols['type']==kind)
        count = 1 if kind=='res' else samples
        group_flux = 0.
        for start in range(0,len(indices),64):
            ids = indices[start:start+64]
            shape = (len(ids),count)
            if kind=='res':
                M = cols['M_reference'][ids,None]
            elif integration:
                M = np.broadcast_to((np.arange(count)+.5)*2*np.pi/count,shape)
            elif '_fixed_random_phases' in cols:
                M = cols['_fixed_random_phases'][ids]
                if M.shape != shape:
                    raise ValueError('Fixed phase array does not match sample count')
            else:
                M = rng.uniform(0,2*np.pi,size=shape)
            a,e = [cols[k][ids,None] for k in ['a','e']]
            inc,node,peri = [np.deg2rad(cols[k][ids,None]) for k in ['inc','node','peri']]
            x,y,z = coordinates(a,e,inc,node,peri,M)
            R = np.hypot(x,y)
            r = R if temperature_radius=='projected' else np.sqrt(x*x+y*y+z*z)
            if np.any(r<=0):
                raise ValueError('Zero radius: temperature weight undefined')
            weights = np.broadcast_to(body_weights[ids,None]/count,shape)
            flux = weights*r**-.5
            raw += np.histogram2d(y.ravel(),x.ravel(),bins=(bin_edges,bin_edges),weights=flux.ravel())[0]
            number_map += np.histogram2d(y.ravel(),x.ravel(),bins=(bin_edges,bin_edges),weights=weights.ravel())[0]
            radial_counts += np.histogram(R,bins=radial_bins,weights=weights)[0]
            sum_weights += weights.sum(); all_samples += weights.size
            flux_all += flux.sum(); group_flux += flux.sum()
        by_type[kind] = float(group_flux)
    if not np.isclose(sum_weights,body_weights.sum(),rtol=2e-13,atol=0):
        raise AssertionError('Object weight not conserved across orbit samples')
    centres = (radial_bins[1:]+radial_bins[:-1])/2
    density = radial_counts/(np.pi*np.diff(radial_bins**2))
    diagnostics = {'samples_per_nonresonant':samples,'integration':integration,
                   'seed':seed if not integration else None,'rendered_samples':all_samples,
                   'sum_sample_weights':float(sum_weights),'flux_all_positions':float(flux_all),
                   'flux_in_padded_field':float(raw.sum()),
                   'flux_fraction_outside_field':float(1-raw.sum()/flux_all),
                   'flux_by_type':by_type,'temperature_radius':temperature_radius,
                   'pixel_au':PIXEL_AU,'half_field_au':half_field,
                   'population_cuts':None,'weight_cap':None,
                   'mass_weighting':weighting == 'mass-debiased',
                   'weighting':weighting,
                   'weight_unit':'Earth masses' if weighting == 'mass-debiased' else 'represented objects'}
    return raw, number_map, np.column_stack((centres,density)),diagnostics


def convolve(raw,beam):
    sigma = beam/2.355/PIXEL_AU
    # Separable form of the same +/-ceil(3 sigma) Gaussian PSF.
    return gaussian_filter(raw,sigma=sigma,radius=int(np.ceil(3*sigma)),mode='constant')
