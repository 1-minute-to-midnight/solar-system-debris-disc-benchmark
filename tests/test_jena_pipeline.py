from pathlib import Path
import sys
import numpy as np
import pytest
from scipy.signal import fftconvolve

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / 'followup/jena-top-200/code'))
from jena_pipeline import (eccentric_anomaly,coordinates,
                           make_raw_image,convolve,PIXEL_AU,object_weights)
from solar_system_debris_disc.profiles import gaussian_psf


def test_kepler_equation_and_geometric_radius():
    e=np.array([0.,.1,.9,.9954])[:,None]
    M=np.linspace(0,2*np.pi,101)[None,:]
    E=eccentric_anomaly(M,e)
    np.testing.assert_allclose(E-e*np.sin(E),np.broadcast_to(M%(2*np.pi),E.shape),atol=3e-12)
    x,y,z=coordinates(45.,e,.7,1.1,.2,M)
    np.testing.assert_allclose(np.sqrt(x*x+y*y+z*z),45*(1-e*np.cos(E)),atol=1e-12)


def toy_catalogue(kind='res',weight=3.):
    return {'type':np.array([kind]),'a':np.array([10.]),'e':np.array([0.]),
            'inc':np.array([0.]),'node':np.array([0.]),'peri':np.array([0.]),
            'M_reference':np.array([np.pi/2]),'N_deb':np.array([weight])}


def test_resonant_position_does_not_change_with_smearing_or_seed():
    c=toy_catalogue()
    a=make_raw_image(c,samples=2,seed=12,half_field=15)
    b=make_raw_image(c,samples=256,seed=74,integration=True,half_field=15)
    np.testing.assert_array_equal(a[0],b[0])
    np.testing.assert_allclose(a[0].sum(),3/np.sqrt(10))
    # Circular body at M=pi/2 must appear on positive y, not negative x.
    iy,ix=np.unravel_index(a[0].argmax(),a[0].shape)
    assert ix==75 and iy==125


def test_debiasing_linearity_and_clone_weight_conservation():
    c=toy_catalogue('clas',2.)
    a=make_raw_image(c,samples=512,integration=True,half_field=15)
    c['N_deb']*=3
    b=make_raw_image(c,samples=512,integration=True,half_field=15)
    np.testing.assert_allclose(b[0],3*a[0],atol=1e-14)
    np.testing.assert_allclose(a[1].sum(),2,atol=1e-13)
    assert np.count_nonzero(a[1])>300


def test_separable_beam_matches_original_kernel():
    image=np.zeros((101,101));image[50,50]=1
    expected=fftconvolve(image,gaussian_psf(2/PIXEL_AU),mode='same')
    np.testing.assert_allclose(convolve(image,2),expected,atol=1e-16)
    np.testing.assert_allclose(convolve(image,2).sum(),1,atol=1e-14)


def test_exclusion_keeps_surviving_random_phases():
    c=toy_catalogue('clas',2.)
    c={k:np.repeat(v,3) for k,v in c.items()}
    c['a']=np.array([8.,10.,12.])
    c['_fixed_random_phases']=np.random.default_rng(123).uniform(0,2*np.pi,(3,2))
    full=make_raw_image(c,samples=2,half_field=15)[0]
    keep=np.array([True,False,True])
    cut=make_raw_image({k:v[keep] for k,v in c.items()},samples=2,half_field=15)[0]
    removed=make_raw_image({k:v[~keep] for k,v in c.items()},samples=2,half_field=15)[0]
    np.testing.assert_allclose(full,cut+removed,atol=1e-15)


@pytest.mark.parametrize('integration,samples', [(False,2),(True,128)])
def test_mass_times_debiasing_for_every_class_and_conserved_orbit_weight(integration,samples):
    c={k:np.repeat(v,4) for k,v in toy_catalogue().items()}
    c['type']=np.array(['res','clas','scat','det'])
    c['a']=np.array([8.,10.,12.,14.])
    c['m']=np.array([1.,2.,5.,9.])  # Supplied unit: 0.001 Earth masses.
    c['N_deb']=np.array([2.,3.,7.,11.])
    if not integration:
        c['_fixed_random_phases']=np.array([[0.,0.],[.1,.2],[.3,.4],[.5,.6]])
    actual=make_raw_image(c,samples=samples,integration=integration,
                          half_field=15,weighting='mass-debiased')
    expected=[np.zeros_like(a) for a in actual[:3]]
    expected[2][:,0]=actual[2][:,0]
    for i in range(4):
        single={k:v[i:i+1] for k,v in c.items()}
        unweighted=make_raw_image(single,samples=samples,integration=integration,half_field=15)
        mass=c['m'][i]*.001
        expected[0]+=unweighted[0]*mass
        expected[1]+=unweighted[1]*mass
        expected[2][:,1]+=unweighted[2][:,1]*mass
    for observed,wanted in zip(actual[:3],expected):
        np.testing.assert_allclose(observed,wanted,rtol=3e-13,atol=1e-16)
    total=np.sum(c['m']*.001*c['N_deb'])
    np.testing.assert_allclose(actual[1].sum(),total,rtol=2e-13)
    np.testing.assert_allclose(actual[3]['sum_sample_weights'],total,rtol=2e-13)
    assert actual[3]['mass_weighting'] is True
    # The source catalogue is not rewritten or pre-multiplied in place.
    np.testing.assert_array_equal(c['N_deb'],[2.,3.,7.,11.])


def test_mass_weighting_rejects_invalid_mass_and_unknown_scheme():
    c=toy_catalogue();c['m']=np.array([0.])
    with pytest.raises(ValueError,match='positive finite'):
        object_weights(c,'mass-debiased')
    with pytest.raises(ValueError,match='Unknown weighting'):
        object_weights(c,'invalid')
