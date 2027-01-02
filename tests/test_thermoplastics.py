"""The law of thermoplastic polymers of :mod:`morphogen.homogenization.thermoplastics` against
closed forms (the yield stresses in tension, in compression and in shear, the transverse
plastic strain, Perzyna's steady flow, the Maxwell relaxation and its shift with the
temperature, the scaled springs, Mullins' softening), the balance of energy of a heated
cycle, consistent tangents by differences, the curves that the authors of the law computed
with their own finite element code for a polyamide 12 (Wu et al. 2023; the runs published
with it, CC BY 4.0) and for a polypropylene and a polyurethane (Jinaga et al. 2025;
https://doi.org/10.5281/zenodo.15370425, CC BY 4.0), and their experiments; a printed
polylactide against its tests (Luo et al. 2022; Slavkovic et al. 2024)."""

import itertools
import math
import re
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import simpson

from morphogen.homogenization import homogenize
from morphogen.homogenization.identification import (
    Reference,
    get_parameter,
    identify_references,
    set_parameter,
)
from morphogen.homogenization.laws import analytic_model
from morphogen.homogenization.materials import VOID, Material
from morphogen.homogenization.nonlinear import simulate_point
from morphogen.homogenization.thermoplastics import POLYMERS, Thermoplastic
from morphogen.image import VoxelImage

E, NU = 1000.0, 0.3


def ramp(end, duration, n=100):
    """A strain that grows linearly, and its times."""
    return np.linspace(0.0, end, n + 1), np.linspace(0.0, duration, n + 1)


def ideal(**options):
    """An elastic, perfectly plastic polymer: 40 in compression, 25 in tension."""
    return Thermoplastic(E, NU, compression=[40.0], tension=[25.0], **options)


# -- plasticity ----------------------------------------------------------------------------


@pytest.mark.parametrize("exponent", [1.0, 1.7, 2.0, 3.5])
def test_the_yield_stresses_are_those_given_whatever_the_exponent(exponent):
    law = ideal(exponent=exponent, plastic_poisson=0.4)
    for end, expected in ((0.2, 25.0), (-0.2, -40.0)):
        out = law.uniaxial(*ramp(end, 1.0), finite=False)
        np.testing.assert_allclose(out.stress[-50:], expected, rtol=1e-8)
        # the transverse strain: elastic, and the plastic Poisson's ratio of the flow
        plastic = end - expected / E
        np.testing.assert_allclose(out.plastic_strain[-1], abs(plastic), rtol=1e-8)
        np.testing.assert_allclose(
            out.transverse[-1], -NU * expected / E - 0.4 * plastic, rtol=1e-7
        )
    # simple shear: no mean stress, a2 q^n = a0
    m = 25.0 / 40.0
    q = 40.0 * ((m**exponent + m) / (m + 1.0)) ** (1.0 / exponent)
    model = analytic_model(Material(thermoplastic=ideal(exponent=exponent, beta=0.0)), finite=False)
    e = np.zeros((1, 6))
    e[0, 5] = 0.3
    s = model.step(e, np.zeros((1, 6)), np.zeros((1, model.n_state)), 1.0)[0]
    np.testing.assert_allclose(abs(s[0, 5]) * math.sqrt(3.0), q, rtol=1e-9)
    np.testing.assert_allclose(s[0, :5], 0.0, atol=1e-8)


def test_the_steady_flow_is_perzyna_s():
    """At a constant rate the whole strain rate is plastic: ``lambda = rate / (sigma (2 +
    2 beta / 9))`` and ``F = (eta lambda)^r``."""
    n, r, eta = 2.3, 0.4, 5000.0
    law = ideal(exponent=n, beta=0.5, viscosity=eta, rate_exponent=r)
    m = 25.0 / 40.0
    a2, a1, a0 = 40.0**-n, 3.0 * (m**n - 1) / ((m + 1) * 40.0), (m**n + m) / (m + 1)
    for rate in (1e-3, 1.0, -1e-2):
        out = law.uniaxial(*ramp(math.copysign(0.6, rate), 0.6 / abs(rate), 200), finite=False)
        s = out.stress[-1]
        flow = rate / (s * (2.0 + 2.0 * 0.5 / 9.0))
        excess = a2 * abs(s) ** n - a1 * s / 3.0 - a0
        assert excess == pytest.approx((eta * flow) ** r, rel=1e-6)
        assert abs(s) > (25.0 if rate > 0 else 40.0)


def test_hardening_kinematic_hardening_and_temperature():
    """The two yield stresses harden on their own; the backstress is ``k H e_vp``; both
    follow their functions of the temperature."""
    hot = {"temperature": 330.0, "reference": 300.0}
    soft = {"compression": 0.01, "tension": 0.02, "kinematic": 0.005}
    law = Thermoplastic(E, NU, compression=[40.0, 30.0, 10.0, 20.0], tension=[25.0, 5.0, 8.0, 40.0],
                        exponent=2.0, plastic_poisson=0.35, softening=soft, **hot)  # fmt: skip
    p = 0.15
    fc, ft = math.exp(-0.01 * 30.0), math.exp(-0.02 * 30.0)
    sc = fc * (40.0 + 30.0 * p + 10.0 * (1 - math.exp(-20.0 * p)))
    st = ft * (25.0 + 5.0 * p + 8.0 * (1 - math.exp(-40.0 * p)))
    np.testing.assert_allclose(law.yield_stresses(p), (sc, st), rtol=1e-12)
    for sign, yield_ in ((1.0, 0), (-1.0, 1)):
        out = law.uniaxial(*ramp(sign * 0.3, 1.0), finite=False)
        expected = [law.yield_stresses(x)[1 - yield_] for x in out.plastic_strain[50:]]
        np.testing.assert_allclose(sign * out.stress[50:], expected, rtol=1e-8)
    # a backstress along the plastic strain, with its transverse part: phi = sigma - k H e_vp
    beta, h = 0.0, 60.0
    law = Thermoplastic(E, NU, compression=[30.0], tension=[30.0], beta=beta, exponent=2.0,
                        kinematic=[h], softening=soft, **hot)  # fmt: skip
    out = law.uniaxial(*ramp(0.3, 1.0), finite=False)
    k, fb = 1.0 / math.sqrt(1.5), math.exp(-0.005 * 30.0)
    # beta = 0: the flow is deviatoric and the two yield stresses soften to fc 30 and ft 30
    sc, st = 30.0 * fc, 30.0 * ft
    m, g = st / sc, out.plastic_strain[-1]
    s = out.stress[-1]
    q = s - 1.5 * k * fb * h * g
    a1, a0 = 3.0 * (m * m - 1.0) / ((m + 1.0) * sc), (m * m + m) / (m + 1.0)
    assert (q / sc) ** 2 - a1 * s / 3.0 == pytest.approx(a0, rel=1e-8)


# -- viscoelasticity -----------------------------------------------------------------------

BRANCHES = [[400.0, 0.5], [300.0, 20.0], [150.0, 1000.0]]


def test_maxwell_relaxation_and_its_shift_with_the_temperature():
    wlf = [30.0, 50.0]
    law = Thermoplastic(E, NU, branches=BRANCHES, wlf=wlf, reference=293.15)
    e = 1e-3
    for temperature in (293.15, 303.15, 283.15):
        a = math.exp(-30.0 * (temperature - 293.15) / (50.0 + temperature - 293.15))
        rate, t = e / 2.0, np.linspace(0.0, 2.0, 41)
        warm = Thermoplastic(**{**law.to_config(), "temperature": temperature})
        out = warm.uniaxial(rate * t, t, finite=False)
        # a constant rate: E_inf e + sum E tau (1 - exp(-t / tau)) rate
        expected = E * rate * t + sum(
            m * a * tau * rate * -np.expm1(-t / (a * tau)) for m, tau in BRANCHES
        )
        np.testing.assert_allclose(out.stress, expected, rtol=1e-9, atol=1e-13)
        np.testing.assert_allclose(out.transverse, -NU * rate * t, rtol=1e-8, atol=1e-15)
        k, g = law.relaxation(t, temperature)
        young = E + sum(m * np.exp(-t / (a * tau)) for m, tau in BRANCHES)
        np.testing.assert_allclose(9 * k * g / (3 * k + g), young, rtol=1e-12)


def test_the_times_of_a_glass():
    """Arrhenius' law below the reference temperature, that of Williams, Landel and Ferry above:
    the compiled law against the closed form of the relaxation, and a glass that the second law
    alone freezes ``C2`` below the reference."""
    wlf, b, ref = [40.0, 50.0], 2e4, 330.0
    spring = {"young": 1.0, "poisson": 0.3, "branches": [[1000.0, 1.0]], "reference": ref}
    both = {**spring, "wlf": wlf, "arrhenius": b}
    law = Thermoplastic(**both)
    np.testing.assert_allclose(
        np.log(law.shift([300.0, 330.0, 340.0])), [b * (1 / 300 - 1 / ref), 0.0, -400 / 60]
    )
    np.testing.assert_allclose(
        np.log(Thermoplastic(**spring, arrhenius=b).shift([300.0, 340.0])),
        [b * (1 / 300 - 1 / ref), b * (1 / 340 - 1 / ref)],
    )
    frozen = Thermoplastic(**spring, wlf=wlf)
    assert np.isinf(frozen.shift([270.0, 280.0])).all() and frozen.shift(281.0) > 1e200
    for parameters, kelvin in itertools.product(
        (both, {**spring, "arrhenius": b}, {**spring, "wlf": wlf}), (270.0, 325.0, 335.0)
    ):
        law = Thermoplastic(**parameters, temperature=kelvin)
        t = np.append(0.0, np.geomspace(1e-9, 0.5, 200))  # a jump of the strain, held
        e = np.full(t.size, 1e-3)
        e[0] = 0.0
        out = law.uniaxial(e, t, finite=False).stress[-1] / 1e-3
        k, g = law.relaxation(0.5)
        np.testing.assert_allclose(out, 9 * k * g / (3 * k + g), rtol=1e-7)


def test_the_bulk_and_the_shear_relax_on_their_own():
    """Without plasticity, the generalized Maxwell model of ``viscoelasticity``, another
    implementation: the same moduli, the same stresses along a path of six strains."""
    shear, bulk = [[200.0, 1.0], [100.0, 50.0]], [[500.0, 3.0], [0.0, 1.0]]
    law = Thermoplastic(E, NU, shear=shear, bulk=bulk)
    k, g = law.initial_moduli()
    other = Material.from_config({
        "bulk": k, "shear": g,
        "viscoelasticity": {"shear": [[m / g, t] for m, t in shear], "bulk": [[500.0 / k, 3.0]]},
    })  # fmt: skip
    mine = Material(thermoplastic=law)
    assert mine.young == pytest.approx(other.young, rel=1e-12)
    path = {"times": [0, 2, 10, 60], "increments": 8,
            "strain": {"11": [0, 0.01, -0.004, 0.0], "12": [0, 0.004, 0.02, 0.01]}}  # fmt: skip
    for kinematics in ("small", "finite"):
        a, b = (simulate_point(m, path, kinematics=kinematics) for m in (mine, other))
        np.testing.assert_allclose(a.stress, b.stress, rtol=1e-8, atol=1e-10 * abs(b.stress).max())


def test_scaled_springs():
    """One spring with other coefficients in tension and in compression, stretched at once:
    the stress of the closed form, on both sides of zero."""
    tension, compression = [900.0, 1.4, 0.3, 0.5, 40.0], [2000.0, 0.8, 0.1, 1.0, 0.0]
    law = Thermoplastic(E, NU, sharpness=1e4, scaling={
        "tension": tension, "compression": compression, "ratio": 1.7})  # fmt: skip
    k, g = E / (3 * (1 - 2 * NU)), E / (2 * (1 + NU))
    model = analytic_model(Material(thermoplastic=law), finite=False)
    e = np.array([[0.03, -0.004, 0.002, 0.01, 0.02, -0.006], [-0.03, 0.004, 0.002, 0, 0.01, 0.02]])
    s = model.step(e, 0 * e, np.zeros((2, model.n_state)), 0.0)[0]
    tr = e[:, :3].sum(axis=1)
    dev = e * [1, 1, 1, 0.5, 0.5, 0.5] - tr[:, None] / 3 * [1, 1, 1, 0, 0, 0]
    norm = np.sum(dev**2 * [1, 1, 1, 2, 2, 2], axis=1)

    def scale(x2):
        a = [1 / np.sqrt(c[0] * x2 + c[1]) + c[2] * (c[3] + np.tanh(c[4] * x2))
             for c in (tension, compression)]  # fmt: skip
        return np.where(tr > 0, a[0], 1.7 * a[1])

    expected = (2 * g * scale(norm))[:, None] * dev
    expected[:, :3] += (k * scale(tr**2) * tr)[:, None]
    np.testing.assert_allclose(s, expected, rtol=1e-10)
    # the linear problems see the mean of the two sides
    a, b = 1 / math.sqrt(1.4) + 0.15, 1.7 * (1 / math.sqrt(0.8) + 0.1)
    assert law.initial_moduli() == pytest.approx((k * (a + b) / 2, g * (a + b) / 2))


# -- softening and heat --------------------------------------------------------------------


def test_mullins_softening():
    """A spring loaded, unloaded and loaded again: the first loading as without softening,
    ``1 - z (1 - (e / e_max)^2)`` times it on the way back and up to the largest strain."""
    z, e = 0.7, np.concatenate([np.linspace(0, 0.02, 21), np.linspace(0.02, 0, 21)[1:],
                                np.linspace(0, 0.03, 31)[1:]])  # fmt: skip
    t = np.arange(e.size, dtype=float)
    out = Thermoplastic(E, NU, mullins=z).uniaxial(e, t, finite=False)
    zeta = np.where(t < 20, 1.0, 1.0 - z * (1.0 - np.minimum(e / 0.02, 1.0) ** 2))
    np.testing.assert_allclose(out.stress, zeta * E * e, rtol=1e-9, atol=1e-12)
    # the work of the first cycle, z / 2 of the energy at its top, is heat
    warm = Thermoplastic(E, NU, mullins=z, heat_capacity=1.0)
    out = warm.uniaxial(e[:41], t[:41], finite=False)
    assert out.heating[-1] == pytest.approx(0.5 * z * 0.5 * E * 0.02**2, rel=1e-9)
    work = sum(simpson(out.stress[i:i + 21], x=e[i:i + 21]) for i in (0, 20))  # cubics  # fmt: skip
    assert work == pytest.approx(out.heating[-1], rel=1e-9)


def test_the_work_that_is_not_stored_is_heat():
    """The balance of energy of a stretched, compressed and relaxed polymer with everything on:
    the work of the stress, the energy of the springs and of the hardenings, the heat."""
    spec = {"young": E, "poisson": NU, "branches": BRANCHES,
            "compression": [20.0, 50.0, 10.0, 30.0], "tension": [14.0, 40.0], "exponent": 2.0,
            "plastic_poisson": 0.4, "viscosity": 2000.0, "rate_exponent": 0.3,
            "kinematic": [40.0, 100.0], "heat_capacity": 1e3}  # fmt: skip
    law = Thermoplastic(**spec)
    model = law.law_of()
    k, g = E / (3 * (1 - 2 * NU)), E / (2 * (1 + NU))
    errors = []
    for n in (200, 400):
        corners = [np.zeros(6), [0.06, -0.02, -0.02, 0.02, 0, 0.03], [-0.05, 0.03, 0.01, 0, 0, 0]]
        path = np.concatenate([np.linspace(a, b, n, endpoint=False)
                               for a, b in itertools.pairwise(corners)]
                              + [np.tile(corners[-1], (20, 1))])  # fmt: skip
        h, s0, work = np.zeros((1, model.n_state)), np.zeros(6), 0.0
        for a, b in itertools.pairwise(path):
            s, _, h = model.step(b[None], a[None], h, 30.0 / n)
            work += 0.5 * (s0 + s[0]) @ (b - a)
            s0 = s[0]
        half = np.array([1, 1, 1, 0.5, 0.5, 0.5])
        plastic = model.plastic_strain(h)[0]
        strains = [path[-1] * half - plastic]
        strains += list(h[0, 11:].reshape(-1, 6) * [1, 1, 1, *[1 / math.sqrt(2)] * 3])
        stored = 0.0
        for x, m in zip(strains, [E, *[m for m, _ in BRANCHES]], strict=True):
            tr = x[:3].sum()
            d = x - tr / 3 * np.array([1, 1, 1, 0, 0, 0])
            stored += m / E * (0.5 * k * tr**2 + g * np.sum(d**2 * [1, 1, 1, 2, 2, 2]))
        p = h[0, 6]
        norm = np.sum(plastic**2 * [1, 1, 1, 2, 2, 2])
        stored += 0.5 * (40.0 + 100.0 * p) / math.sqrt(1 + 2 * 0.4**2) * norm
        stored += 25.0 * p**2 + 10.0 * (p - (1 - math.exp(-30.0 * p)) / 30.0)
        errors.append(abs(work - stored - 1e3 * model.heating(h)[0]) / work)
        assert p > 0.05
    assert errors[1] < 0.01 and errors[1] < 0.6 * errors[0]  # it vanishes with the step
    # without the dashpots' part, as in the paper: less heat
    dry = Thermoplastic(**spec, viscous_heat=False).uniaxial(*ramp(0.1, 10.0))
    assert dry.heating[-1] < law.uniaxial(*ramp(0.1, 10.0)).heating[-1]


# -- tangents ------------------------------------------------------------------------------


@pytest.mark.parametrize("name", [*POLYMERS, "inviscid"])
def test_consistent_tangents(name):
    """The tangents against central differences along random paths of six strains."""
    if name == "inviscid":
        law = {"polymer": "pa12_vertical", "viscosity": 0.0, "kinematic": [100.0, 50.0]}
    else:
        law = {"polymer": name}
    model = Thermoplastic.from_config(law).law_of(1e-4)
    rng = np.random.default_rng(1)
    size = 0.6 if name == "polyurethane" else 0.06
    n = 25  # as many paths at once
    way = rng.normal(size=(n, 6))
    way /= np.linalg.norm(way, axis=1)[:, None]
    e0, h = np.zeros((n, 6)), np.zeros((n, model.n_state))
    for level in (0.4, 1.0, 0.6, 0.9):
        e1 = size * (level * way + 0.1 * rng.normal(size=(n, 6)))
        s, tangent, h1 = model.step(e1, e0, h, 5.0)
        assert np.isfinite(s).all()
        d = 1e-6 * size
        for j in range(6):
            de = d * np.eye(6)[j]
            up, down = (model.step(e1 + x, e0, h, 5.0)[0] for x in (de, -de))
            worst = np.abs(tangent[:, :, j] - (up - down) / (2 * d)).max()
            assert worst < 1e-5 * np.abs(tangent).max()
        e0, h = e1, h1
    assert model.scalar(h).max() > 0.001


# -- the runs of the authors ---------------------------------------------------------------

#: The parameters of the tutorial of the polyamide 12: vertical and horizontal specimens, the
#: springs of tension and of compression
PA12 = {
    "V": ({"young": 1220.0, "branches": [[380.0, 0.01], [150.0, 0.3], [573.0, 20.0]]},
          {"compression": [33.0, 0.0, 12.0, 215.0], "tension": [14.85, 115.0, 15.0, 500.0],
           "exponent": 3.0, "beta": 0.64, "viscosity": 7500.0, "rate_exponent": 0.22}),
    "H": ({"young": 1000.0, "branches": [[550.0, 0.01], [150.0, 0.2], [570.0, 14.0]]},
          {"compression": [33.0, 0.0, 17.0, 200.0], "tension": [3.3, 100.0, 14.0, 100.0],
           "exponent": 3.5, "beta": 1.38, "viscosity": 1000.4, "rate_exponent": 0.2}),
}  # fmt: skip
SQUEEZED = {"young": 1010.0, "branches": [[350.0, 0.01], [100.0, 0.1], [100.0, 10.0],
                                          [65.0, 100.0], [100.0, 1000.0], [30.0, 1e4]]}  # fmt: skip
#: Their runs: direction, final strain, duration (s), steps, and nominal stresses (MPa) after
#: some of the steps
PA12_RUNS = [
    ("V", 0.14, 200.0, 200, {11: 12.6601, 51: 37.5382, 101: 40.1012, 200: 41.9556}),
    ("V", 0.0994, 1.42, 1420, {72: 9.89388, 356: 40.6732, 711: 49.6369, 1420: 49.9525}),
    ("H", 0.0308, 4.4, 150, {8: 2.73682, 38: 12.1606, 76: 21.4212, 150: 30.846}),
    ("V", -0.556, 200.0, 100, {6: -42.7674, 26: -63.086, 51: -73.7067, 100: -111.874}),
    ("V", -0.6, 0.06, 600, {31: -54.8996, 151: -90.7075, 301: -107.332, 600: -164.703}),
    ("H", -0.6394, 2.3, 230, {12: -46.9391, 58: -75.7962, 116: -92.6759, 230: -159.489}),
]


@pytest.mark.parametrize("run", PA12_RUNS)
def test_the_published_runs_of_the_polyamide(run):
    """The same equations and the same rule of integration in another code: the same digits."""
    direction, end, duration, n, points = run
    springs, plastic = PA12[direction]
    law = Thermoplastic(**(springs if end > 0 else SQUEEZED), **plastic, poisson=0.4,
                        convolution="midpoint")  # fmt: skip
    out = law.uniaxial(*ramp(end, duration, n))
    np.testing.assert_allclose(out.stress[list(points)], list(points.values()), rtol=5e-6)


def test_the_published_relaxation_of_the_polyamide():
    """Compressed by 30.2 % in 108.6 s and held for half an hour, in steps of 0.1 s."""
    t = np.arange(19001) * 0.1
    law = Thermoplastic(**SQUEEZED, **PA12["V"][1], poisson=0.4, convolution="midpoint")
    out = law.uniaxial(-0.00278 * np.minimum(t, 108.6), t)
    points = {50: -18.224267, 1000: -73.222612, 10000: -63.404203, 17990: -62.090333}
    np.testing.assert_allclose(out.stress[list(points)], list(points.values()), rtol=2e-6)


#: Runs with self-heating of the later code (of the first version, isothermal, for the two
#: faster tensions of polypropylene): polymer, temperature (C), rate (1/s), strains, nominal
#: stresses (MPa) and plastic strains at the last two
THERMAL_RUNS = [
    ("polypropylene", 23.0, 0.01, (0.0025, 0.0125, 0.025, 0.05),
     (4.5195, 14.8622, 20.2609, 23.1934), (0.00075, 0.00985)),
    ("polypropylene", 70.0, 0.01, (0.01, 0.05, 0.1, 0.2),
     (5.1113, 12.0613, 12.6694, 11.852), (0.00843, 0.02245)),
    ("polypropylene", -10.0, 0.01, (0.0025, 0.0125, 0.025, 0.05),
     (9.4572, 24.8731, 30.3146, 32.7009), (0.00245, 0.01441)),
    ("polypropylene", 23.0, 5.0, (0.0025, 0.0125, 0.025, 0.05),
     (5.1954, 16.5506, 22.3419, 26.4526), (0.0, 8e-5)),
    ("polypropylene", 23.0, -0.01, (0.0175, 0.0875, 0.175, 0.35),
     (28.2283, 49.3892, 62.4281, 82.238), (0.04206, 0.21215)),
    ("polypropylene", 70.0, -0.01, (0.0175, 0.0875, 0.175, 0.35),
     (12.1992, 20.0225, 22.3261, 28.0091), (3e-5, 8e-5)),
    ("polypropylene", -10.0, -0.01, (0.0175, 0.0875, 0.175, 0.35),
     (61.7884, 85.8721, 94.5256, 113.2699), (0.13234, 0.30946)),
    ("polyurethane", 23.0, 7.37e-4, (0.0925, 0.4625, 0.925, 1.85),
     (3.8824, 6.3525, 7.8753, 8.7588), (0.12358, 0.30373)),
    ("polyurethane", 23.0, 7.37e-2, (0.0925, 0.4625, 0.925, 1.85),
     (4.5232, 7.1555, 8.6221, 9.3814), (0.14295, 0.32981)),
    ("polyurethane", 23.0, -2.78e-3, (0.0325, 0.1625, 0.325, 0.65),
     (2.3587, 6.4328, 10.4135, 32.0374), (0.03856, 0.1272)),
    ("polyurethane", 23.0, -2.78e-1, (0.0325, 0.1625, 0.325, 0.65),
     (2.762, 7.4593, 12.0414, 36.8052), (0.04458, 0.13717)),
]  # fmt: skip


@pytest.mark.parametrize("run", THERMAL_RUNS)
def test_the_published_runs_of_the_polypropylene_and_of_the_polyurethane(run):
    """Within 0.5 % once the relaxation times are 4/3 times those published: all the runs of
    that code, at any rate and temperature, relax as if the reduced time of a step were three
    quarters of it. With the published times, within 5 %: the difference that this makes."""
    name, celsius, rate, at, stress, plastic = run
    law = Thermoplastic.from_config({
        "polymer": name, "temperature": 273.15 + celsius, "viscous_heat": False,
        "convolution": "midpoint"}).to_config()  # fmt: skip
    if name == "polypropylene":  # their viscosity stays that of 20 C
        law["softening"].pop("viscosity")
        law["mullins"] = {23.0: 0.5, 70.0: 0.95, -10.0: 0.6}[celsius]
        if rate == 5.0:
            law.pop("heat_capacity")
    elif rate > 0:
        law["compression"] = [4.5, 4.0, 4.0, 4.0]
    alpha = 1.5e-4 if name == "polyurethane" else 0.0
    end = math.copysign(at[-1], rate)
    for factor, tolerance in ((4 / 3, 0.005), (1.0, 0.05)):
        spec = {**law, "branches": [[m, factor * t] for m, t in law["branches"]]}
        out = Thermoplastic(**spec).uniaxial(*ramp(end, end / rate), expansion=alpha)
        i = [round(100 * e / at[-1]) for e in at]
        np.testing.assert_allclose(np.abs(out.stress[i]), stress, rtol=tolerance)
        if factor > 1:
            np.testing.assert_allclose(out.plastic_strain[i[2:]], plastic, rtol=0.02, atol=1e-4)


#: Mean nominal stresses (MPa) of the tension tests of the same polypropylene, three
#: specimens at each temperature, and of the vertical polyamide 12, three at each rate
POLYPROPYLENE = {23.0: {0.01: 13.0, 0.02: 19.3, 0.03: 21.8}, 70.0: {0.01: 4.5, 0.02: 7.4,
                 0.05: 10.9}, -10.0: {0.01: 21.7, 0.02: 28.6}}  # fmt: skip
POLYAMIDE = {7.37e-4: {0.01: 16.4, 0.02: 29.0, 0.04: 38.3, 0.08: 42.4},
             7.37e-3: {0.01: 17.6, 0.02: 32.0, 0.04: 43.5, 0.08: 46.1}}  # fmt: skip


def test_the_published_materials_against_the_experiments():
    for celsius, points in POLYPROPYLENE.items():
        law = Thermoplastic.from_config({"polymer": "polypropylene",
                                         "temperature": 273.15 + celsius})  # fmt: skip
        out = law.uniaxial(*ramp(0.05, 5.0))
        model = np.interp(list(points), out.strain, out.stress)
        np.testing.assert_allclose(model, list(points.values()), rtol=0.12)
    law = Thermoplastic.from_config("pa12_vertical")
    for rate, points in POLYAMIDE.items():
        out = law.uniaxial(*ramp(0.08, 0.08 / rate, 200))
        model = np.interp(list(points), out.strain, out.stress)
        np.testing.assert_allclose(model, list(points.values()), rtol=0.10)


#: Printed polylactide. Luo et al. (2022), tension: at a temperature (C) and a strain rate (1/s),
#: the Young's modulus, the strength (MPa) and the strain at it
PLA_TENSION = {
    (25, 1.67e-4): (2990, 39.2, 0.0177), (25, 6.67e-3): (3190, 50.0, 0.0208),
    (35, 1.67e-4): (2940, 33.0, 0.0157), (35, 6.67e-3): (3030, 39.5, 0.0173),
    (45, 1.67e-4): (2530, 25.4, 0.0144), (45, 6.67e-3): (2860, 34.9, 0.0167),
}  # fmt: skip
#: The strengths at 25 C at high rates, and two that the identification did not see: 0 C
PLA_FAST = {5.0: 68.9, 25.0: 73.8, 100.0: 81.5, 200.0: 86.5, 300.0: 89.3}
PLA_COLD = {1.67e-4: (51.6, 0.0191), 6.67e-3: (62.0, 0.0257)}
#: Slavkovic et al. (2024), yields in compression told in the text, to 10 MPa or so
PLA_COMPRESSION = {(25, 1e-4): 80, (25, 1e-3): 90, (25, 1e-2): 100, (25, 1e-1): 110,
                   (50, 1e-4): 41, (50, 1e-3): 58, (50, 1e-2): 60, (50, 1e-1): 80}  # fmt: skip


def test_printed_polylactide_from_the_glass_to_the_rubber():
    def polylactide(celsius):
        return Thermoplastic.from_config({"polymer": "polylactide",
                                          "temperature": 273.15 + celsius})  # fmt: skip

    def bar(celsius, rate, end, at):
        out = polylactide(celsius).uniaxial(*ramp(end, abs(end) / rate))
        true = out.stress * (1.0 + out.strain) if end < 0 else out.stress
        return np.interp(np.abs(at), np.abs(out.strain), np.abs(true))

    for (celsius, rate), (young, strength, strain) in PLA_TENSION.items():
        low, high, top = bar(celsius, rate, strain, [5e-4, 2.5e-3, strain])
        assert (high - low) / 2e-3 == pytest.approx(young, rel=0.05)
        assert top == pytest.approx(strength, rel=0.03)
    for rate, strength in PLA_FAST.items():
        assert bar(25, rate, 0.027, 0.027) == pytest.approx(strength, rel=0.10)
    for (celsius, rate), stress in PLA_COMPRESSION.items():
        assert bar(celsius, rate, -0.08, 0.08) == pytest.approx(stress, rel=0.10)
    for rate, (strength, strain) in PLA_COLD.items():
        assert strength < bar(0, rate, strain, strain) < 1.18 * strength
    # the transition at 1 Hz (Slavkovic et al.: from 57 to 73 C, 1.2 MPa above, the peak of the
    # loss factor at 65 C), and the fragility of the glass, which no test of the fit measures:
    # 155 +- 20 by dielectric relaxation (Delpouve et al. 2014)
    law = polylactide(25)
    _, g, _, times = law.springs()
    celsius = np.arange(25, 91)
    x = 2 * np.pi * law.shift(273.15 + celsius)[:, None] * times[None, 1:]
    storage = g[0] + (g[1:] * x**2 / (1 + x**2)).sum(1)
    loss = (g[1:] * x / (1 + x**2)).sum(1)
    at = dict(zip(celsius.tolist(), storage, strict=True))
    assert 1000 < at[57] < at[25] < 1250 and at[65] < 50 and at[73] == pytest.approx(1.2, rel=0.05)
    assert abs(celsius[np.argmax(loss / storage)] - 65) <= 2
    fragility = law.wlf[0] / math.log(10) * law.reference / law.wlf[1]
    assert fragility == pytest.approx(155, abs=20)
    # a glass at 25 C that yields, a rubber at 70 C that does not
    k, shear = law.relaxation(1.0)
    assert (3 * k - 2 * shear) / (2 * (3 * k + shear)) == pytest.approx(0.327, abs=0.01)
    warm = polylactide(70).uniaxial(*ramp(-0.1, 100.0))
    assert warm.plastic_strain[-1] == 0.0 and -0.6 < warm.stress[-1] < -0.3


# -- in the solvers ------------------------------------------------------------------------


def test_a_bar_at_a_material_point_is_the_uniaxial_test():
    """The point simulator, with its own balance of the free components, and the compiled
    bar: the same curves, in small and in finite strains, with a change of temperature."""
    law = {"polymer": "polypropylene", "viscous_heat": False}
    material = Material(thermoplastic=law, expansion=1e-4)
    path = {"times": [0, 4, 8], "increments": 20, "strain": {"11": [0, 0.04, 0.01]},
            "temperature": [0, 15, 5]}  # fmt: skip
    t = np.linspace(0, 8, 41)
    strain, change = np.interp(t, [0, 4, 8], [0, 0.04, 0.01]), np.interp(t, [0, 4, 8], [0, 15, 5])
    for kinematics in ("small", "finite"):
        out = simulate_point(material, path, kinematics=kinematics)
        bar = material.thermoplastic.uniaxial(
            strain, t, finite=kinematics == "finite", temperature=296.15 + change, expansion=1e-4
        )
        tolerance = 1e-7 if kinematics == "small" else 2e-3  # the split of the expansion
        np.testing.assert_allclose(np.asarray(out.stress)[:, 0], bar.stress, rtol=tolerance,
                                   atol=tolerance * np.abs(bar.stress).max())  # fmt: skip
        np.testing.assert_allclose(np.asarray(out.strain)[:, 1], bar.transverse,
                                   atol=tolerance * 0.04)  # fmt: skip


def test_a_porous_polymer_by_the_fft_solver():
    """A foam of polyamide: a homogeneous image is the point, and a pore softens the cell
    more than its share of the volume, in small and in finite strains."""
    polymer = Material(thermoplastic="pa12_vertical")
    path = {"times": [0, 10], "increments": 4, "strain": {"33": [0, -0.06]}}
    x = np.indices((12, 12, 12)) + 0.5
    pore = (np.sum((x - 6) ** 2, axis=0) < 4.5**2).astype(np.uint8)
    for kinematics in ("small", "finite"):
        point = simulate_point(polymer, path, kinematics=kinematics).stress[:, 2]
        curves = []
        for phases in (np.zeros((4, 4, 4), dtype=np.uint8), pore):
            image = VoxelImage(phases, 1.0, periodic=True)
            out = homogenize(image, {0: polymer, 1: VOID}, properties=[], paths={"push": path},
                             nonlinear={"kinematics": kinematics})["push.periodic"]  # fmt: skip
            curves.append(np.asarray(out.stress)[:, 2])
        np.testing.assert_allclose(curves[0], point, rtol=1e-6)
        solid = 1.0 - pore.mean()
        assert 0.4 * solid * point[-1] > curves[1][-1] > solid * point[-1]


def test_configurations_and_errors():
    for name in POLYMERS:
        law = Thermoplastic.from_config(name)
        assert Thermoplastic.from_config(law.to_config()) == law
        material = Material(thermoplastic=name)
        again = Material.from_config(material.to_config())
        assert again == material and material.nonlinear and material.analytic
    law = Thermoplastic.from_config({"polymer": "pa12_vertical", "plastic_poisson": 0.4})
    assert law.beta == pytest.approx(9 * 0.2 / 2.8)
    good = {"young": 1.0, "poisson": 0.3}
    for bad, words in [
        ({"polymer": "wood"}, "polymer"), ({**good, "colour": 1}, "unknown keys"),
        ({**good, "poisson": 0.5}, "poisson"), ({**good, "compression": [1.0]}, "tension"),
        ({**good, "branches": [[1, 0]]}, "relaxation times"),
        ({**good, "branches": [[1, 1]], "shear": [[1, 1]]}, "branches, or"),
        ({**good, "shear": [[1, 1]]}, "as many"), ({**good, "exponent": 0.5}, "exponent"),
        ({**good, "scaling": [{}, {}]}, "scaling"), ({**good, "mullins": 1.0}, "mullins"),
        ({**good, "scaling": {"tension": [1.0, 0.0]}}, "a2"),
        ({**good, "softening": {"young": 1}}, "softening"), ("wood", "polymer"), (3, "name"),
        ({**good, "convolution": "euler"}, "convolution"), ({**good, "wlf": [1]}, "wlf"),
        ({**good, "arrhenius": -1.0}, "arrhenius"),
    ]:  # fmt: skip
        with pytest.raises(ValueError, match=words):
            Thermoplastic.from_config(bad)
    with pytest.raises(ValueError, match="leave young"):
        Material(young=1.0, poisson=0.3, thermoplastic="pa12_vertical")
    with pytest.raises(ValueError, match="one behaviour"):
        Material(thermoplastic="pa12_vertical", plasticity={"yield": 10.0})
    for strain, times in (([0, 1], [0, 0, 1]), ([0.1, 1], [0, 1]), ([0, -1.5], [0, 1])):
        with pytest.raises(ValueError, match="uniaxial"):
            Thermoplastic.from_config("pa12_vertical").uniaxial(strain, times)


def test_identification():
    """The parameters by their names, and a viscosity and a yield stress found again."""
    config = {"thermoplastic": "polyurethane"}
    set_parameter(config, "tension2", 9.0)
    set_parameter(config, "tau3", 7.0)
    set_parameter(config, "kinematic1", 30.0)
    law = Material.from_config(config).thermoplastic
    assert law.tension[2] == 9.0 and law.branches[2][1] == 7.0 and law.kinematic == (20.0, 30.0)
    assert get_parameter(config, "viscosity") == 1000.0
    glass = {"thermoplastic": "polylactide"}
    set_parameter(glass, "arrhenius", 2e4)
    assert Material.from_config(glass).thermoplastic.arrhenius == 2e4
    with pytest.raises(ValueError, match="compression0"):
        get_parameter(config, "G1")
    true = {"young": 900.0, "poisson": 0.35, "branches": [[300.0, 5.0]],
            "compression": [40.0, 20.0], "tension": [25.0, 20.0],
            "viscosity": 3000.0, "rate_exponent": 0.3}  # fmt: skip
    references = []
    for rate in (1e-3, 1e-1):
        path = {"times": [0, 0.08 / rate], "increments": 16, "strain": {"11": [0, 0.08]}}
        out = simulate_point(Material(thermoplastic=true), path)
        references.append(Reference(path, out.times, out.stress, [0]))
    start = {"thermoplastic": {**true, "viscosity": 800.0, "tension": [15.0, 20.0]}}
    fit = identify_references(start, references, ["viscosity", "tension0"])
    assert fit.values["viscosity"] == pytest.approx(3000.0, rel=1e-5)
    assert fit.values["tension0"] == pytest.approx(25.0, rel=1e-5)
    assert fit.error < 1e-6


def test_snippets_of_the_guide():
    """The section on thermoplastic polymers of docs/behaviours.md: its snippets run, the
    warmer polypropylene heats a little and stays under the strength of its cold tests."""
    page = Path(__file__).resolve().parents[1] / "docs" / "behaviours.md"
    if not page.is_file():  # an installed package without its sources
        pytest.skip("the documentation is not here")
    section = page.read_text(encoding="utf-8").split("## Thermoplastic polymers\n")[1]
    section = section.split("\n## ")[0]
    blocks = re.findall(r"^```python\n(.*?)^```$", section, flags=re.M | re.S)
    assert blocks
    space = {}
    for block in blocks:
        exec(compile(block, "behaviours.md", "exec"), space)
    assert 5.0 < space["test"].stress[-1] < 15.0 and 0.0 < space["test"].heating[-1] < 5.0
    assert space["pressed"].stress[-1] == pytest.approx(-0.2, abs=0.05)
    assert space["mine"].thermoplastic is not None
