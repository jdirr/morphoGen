"""The compressive strength of plies by kinking (laminates.kinking): Ramberg & Osgood's law
(its 0.7 secant, its inverse, its fit), Budiansky & Fleck's peak against a brute-force
maximum and Budiansky's elastic-plastic limit, the paths of one angle, the laws of angles
(numbers, measured angles, a fibre orientation, the laws of orientations, a normal law),
the strength of one angle equal to its peak, its fall with the spread and the softening of
the fibres; IM7/8552 of NASA's characterization in the catalog, its curves and its law."""

from __future__ import annotations

import math

import numpy as np
import pytest

from morphogen.laminates import catalog
from morphogen.laminates.kinking import (
    ShearLaw,
    im7_8552_shear_curves,
    kink_curve,
    kinking_strength,
    misalignment_weights,
    peak,
)
from morphogen.orientations import Mixture, VonMisesFisher

LAW = ShearLaw(G=3330.0, tau_y=37.962, n=4.02)
PLY = {"E1": 132994.0, "E2": 5815.7, "nu12": 0.32}
PSI = 6894.757293168


def test_ramberg_osgood():
    assert LAW.tau_y / LAW.gamma(LAW.tau_y) == pytest.approx(0.7 * LAW.G)  # the 0.7 secant
    tau = np.array([-60.0, -1.0, 0.0, 5.0, 37.962, 120.0])
    np.testing.assert_allclose(LAW.tau(LAW.gamma(tau)), tau, atol=1e-9)
    np.testing.assert_allclose(LAW.gamma(-tau), -LAW.gamma(tau))
    h = 1e-6
    np.testing.assert_allclose(LAW.compliance(30.0), (LAW.gamma(30.0 + h) - LAW.gamma(30.0 - h))
                               / (2 * h), rtol=1e-7)  # fmt: skip
    assert ShearLaw.from_config(LAW.to_config()) == LAW
    for bad in ({"G": -1.0, "tau_y": 1.0, "n": 3.0}, {"G": 1.0, "tau_y": 1.0, "n": 1.0}):
        with pytest.raises(ValueError):
            ShearLaw(**bad)
    with pytest.raises(ValueError, match="unknown keys"):
        ShearLaw.from_config({"G": 1.0, "tau_y": 1.0, "n": 3.0, "K": 2.0})


def test_the_fit_of_a_shear_law():
    tau = np.linspace(0.0, 90.0, 60)
    law = ShearLaw(G=4500.0, tau_y=70.0, n=5.5)
    fitted = ShearLaw.fit(law.gamma(tau), tau)
    assert (fitted.G, fitted.tau_y, fitted.n) == pytest.approx((4500.0, 70.0, 5.5), rel=1e-6)
    given = ShearLaw.fit(law.gamma(tau), tau, G=4500.0)
    assert (given.tau_y, given.n) == pytest.approx((70.0, 5.5), rel=1e-6)
    with pytest.raises(ValueError, match="three points"):
        ShearLaw.fit([0.0, 0.01], [0.0, 40.0])


@pytest.mark.parametrize("angle", [0.3, 1.0, 2.0, 5.0])
def test_budiansky_and_fleck_against_the_largest_stress(angle):
    tau = np.linspace(1e-6, 400.0, 2_000_001)
    phi = math.radians(angle)
    brute = (tau / (phi + LAW.gamma(tau))).max()
    sigma, t = peak(LAW, angle)
    assert sigma == pytest.approx(brute, rel=1e-9)
    n, gy = LAW.n, LAW.gamma_y  # the formula as Budiansky & Fleck write it
    closed = LAW.G / (
        1.0 + n * (3.0 / 7.0) ** (1.0 / n) * (phi / ((n - 1.0) * gy)) ** ((n - 1.0) / n)
    )
    assert sigma == pytest.approx(closed, rel=1e-12)
    assert t / (phi + LAW.gamma(t)) == pytest.approx(sigma)
    assert peak(LAW, -angle) == peak(LAW, angle) and peak(LAW, 0.0) == (LAW.G, 0.0)


def test_the_elastic_plastic_limit():
    """As n grows the law becomes elastic, perfectly plastic at tau_y: Budiansky's
    G / (1 + phi / gamma_y), and Argon's tau_y / phi for a rigid matrix."""
    phi = math.radians(2.0)
    errors = []
    for n in (50.0, 500.0, 5000.0):
        law = ShearLaw(G=3330.0, tau_y=37.962, n=n)
        errors.append(abs(peak(law, 2.0)[0] / (law.G / (1.0 + phi / law.gamma_y)) - 1.0))
    assert errors[0] > errors[1] > errors[2] and errors[2] < 2e-3
    rigid = ShearLaw(G=1e12, tau_y=37.962, n=5000.0)
    assert peak(rigid, 2.0)[0] == pytest.approx(37.962 / phi, rel=5e-3)


def test_the_paths_of_one_angle():
    strain, stress = kink_curve(PLY, LAW, 1.0)
    assert strain[0] == stress[0] == 0.0
    assert stress.max() == pytest.approx(peak(LAW, 1.0)[0], rel=1e-6)
    # the strain at the peak: the ply turned by phi + gamma
    k = int(np.argmax(stress))
    tau = np.linspace(0.0, 4.0 * LAW.tau_y, 4001)[k]
    psi = math.radians(1.0) + LAW.gamma(tau)
    shear = (LAW.gamma(tau) / tau - 2 * PLY["nu12"] / PLY["E1"]) * psi**2
    expected = stress[k] * (1 / PLY["E1"] + psi**4 / PLY["E2"] + shear)
    assert strain[k] == pytest.approx(expected)
    straight, s0 = kink_curve(PLY, LAW, 0.0)
    i = int(np.argmax(s0))
    assert s0[i] == pytest.approx(LAW.G) and straight[i] == pytest.approx(LAW.G / PLY["E1"])
    # the fibres softening in compression: sigma = E1 e (1 - a e), at most E1 / 4a
    soft, ss = kink_curve(PLY, LAW, 0.0, softening=12.0)
    j = int(np.argmin(np.abs(ss[:400] - 1000.0)))  # on the straight loading
    e = soft[j]
    assert PLY["E1"] * e * (1.0 - 12.0 * e) == pytest.approx(ss[j], rel=1e-9)


def test_the_laws_of_angles():
    angles, w = misalignment_weights(1.23)
    assert w.sum() == 1.0 and angles[np.argmax(w)] == pytest.approx(1.2)
    angles, w = misalignment_weights({"type": "normal", "mean": 0.0, "sd": 1.0})
    assert w.sum() == pytest.approx(1.0, abs=1e-6) and angles[1] - angles[0] == pytest.approx(0.1)
    assert w[0] == pytest.approx(math.erf(0.05 / math.sqrt(2.0)), rel=1e-9)
    measured = np.random.default_rng(0).normal(0.0, 1.0, 200_000)
    _, wm = misalignment_weights(measured, max_angle=angles[-1])
    np.testing.assert_allclose(wm, w, atol=2e-3)
    vmf = VonMisesFisher(kappa=2000.0)
    a, wv = misalignment_weights(vmf)
    u = vmf.sample(np.random.default_rng(1), 400_000)
    t = np.degrees(np.arccos(np.clip(u[:, 2], -1.0, 1.0)))
    _, wd = misalignment_weights(t, max_angle=a[-1])
    np.testing.assert_allclose(wv, wd, atol=3e-3)
    mix = Mixture(laws=(vmf, VonMisesFisher(kappa=500.0)), weights=(0.5, 0.5))
    _, wx = misalignment_weights(mix, max_angle=12.0)  # a million draws
    assert wx.sum() == pytest.approx(1.0, abs=1e-4)
    with pytest.raises(ValueError, match="lies beyond"):
        misalignment_weights({"type": "normal", "mean": 0.0, "sd": 2.0}, max_angle=3.0)
    with pytest.raises(ValueError, match="normal"):
        misalignment_weights({"type": "weibull"})


def test_the_strength_of_one_angle_is_its_peak():
    for a in (0.5, 2.0):
        r = kinking_strength(PLY, LAW, a, max_strain=0.02, strain_steps=20000)
        assert r.strength == pytest.approx(peak(LAW, a)[0], rel=2e-6)
        assert r.mean_angle_strength == pytest.approx(peak(LAW, a)[0], rel=1e-3)


def test_the_strength_falls_with_the_spread_and_the_softening():
    strengths = [kinking_strength(PLY, LAW, {"type": "normal", "sd": s}).strength
                 for s in (0.5, 1.0, 2.0)]  # fmt: skip
    assert strengths[0] > strengths[1] > strengths[2]
    soft = kinking_strength(PLY, LAW, {"type": "normal", "sd": 1.0}, softening=12.0)
    assert soft.strength < strengths[1]
    r = kinking_strength(PLY, LAW, {"type": "normal", "sd": 1.0})
    assert r.stress.max() == r.strength and r.strains[np.argmax(r.stress)] == r.strain
    assert r.weights.sum() == pytest.approx(1.0, abs=1e-6)


def test_a_measured_orientation_gives_a_strength():
    import morphogen as mg
    from morphogen.analysis import fibre_orientation

    domain = mg.Domain(size=(16.0, 16.0, 32.0), periodic=True)
    micro = mg.models.LongFibers(volume_fraction=0.55, radius=2.0, misalignment=2.0,
                                 waviness_length=16.0).generate(domain, seed=2)  # fmt: skip
    image = micro.voxelize((32, 32, 64), supersampling=2)
    o = fibre_orientation(image, mask=image.data > 0.5, noise_scale=0.5, integration_scale=1.0)
    by_orientation = kinking_strength(PLY, LAW, o)
    by_angles = kinking_strength(PLY, LAW, o.angles())
    assert by_orientation.strength == by_angles.strength
    assert peak(LAW, 6.0)[0] < by_orientation.strength < LAW.G


def test_im7_8552_of_the_catalog():
    ply = catalog("im7_8552")
    assert ply.E1 == pytest.approx(23_105_148 * PSI) and ply.nu12 == 0.3235
    assert ply.Xc is None and ply.S == pytest.approx(14_492 * PSI)
    curves = im7_8552_shear_curves()
    assert set(curves) == {"IM7S12-1", "IM7S12-3", "IM7S12-4"}
    # the largest stresses read from the figure, those of the report's Table 18
    for name, psi in (("IM7S12-1", 15_089), ("IM7S12-3", 14_202), ("IM7S12-4", 14_184)):
        assert curves[name][1].max() == pytest.approx(psi * PSI, rel=2e-3)
    gamma = curves["IM7S12-1"][0]
    mean = np.mean([c[1] for c in curves.values()], axis=0)
    law = ply.extra["shear_law"]
    fitted = ShearLaw.fit(gamma, mean, G=law.G)
    assert (fitted.tau_y, fitted.n) == pytest.approx((law.tau_y, law.n), rel=1e-5)
    r = kinking_strength(ply, None, {"type": "normal", "sd": 1.0})
    assert r.ply(ply).Xc == r.strength
    with pytest.raises(ValueError, match="shear law"):
        kinking_strength(catalog("as4_3501_6"), None, 1.0)
