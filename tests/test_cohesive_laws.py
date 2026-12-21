"""The laws of Xu & Needleman (1993, and its modification by van den Bosch, Schreurs & Geers
2006) and the trapezoid of Tvergaard & Hutchinson (1992): their curves and works of
separation in pure modes against their closed forms, the tractions of Xu & Needleman's
law as the gradient of its potential, the vanishing couplings of the modified law, the
secants of unloading and reloading, a bar whose interface snaps back under the control
of the dissipation (each law dissipating its work of separation), and the laws by name."""

import math

import numpy as np
import pytest

from morphogen.fracture import (
    CohesiveProblem,
    DissipationControl,
    Trapezoidal,
    XuNeedleman,
    interface_law,
    traction,
)
from morphogen.homogenization.materials import Material

STEEL = Material(young=1000.0, poisson=0.3)


def _work(law, direction, reach, n=200001):
    """The work of the traction along a monotonic separation in ``direction`` (normal,
    shear, shear) up to ``reach``."""
    direction = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    s = np.linspace(0.0, reach, n)
    t = np.array([traction(law, x * direction)[0] @ direction for x in s])
    return float(np.trapezoid(t, s))


def _potential(law, dn, dt):
    """Xu & Needleman's potential (original variant)."""
    a, b = law.openings
    phin = law.energy
    q = (law.shear_energy or phin) / phin
    r = law.r
    x = dn / a
    g = math.exp(-(dt * dt) / (b * b))
    return phin + phin * math.exp(-x) * (
        (1 - r + x) * (1 - q) / (r - 1) - (q + (r - q) / (r - 1) * x) * g
    )


def test_xu_needleman_in_pure_modes():
    """Mode I: ``σmax (Δ/δn) e^(1 − Δ/δn)``, its peak at δn, its work φn; mode II: its peak
    τmax at δt/√2, its work φt."""
    law = XuNeedleman(5.0, 0.01, shear_strength=3.0, shear_energy=0.02)
    dn, dt = law.openings
    assert dn == pytest.approx(0.01 / (math.e * 5.0))
    assert dt == pytest.approx(0.02 / (math.sqrt(math.e / 2) * 3.0))
    for x in (0.3, 1.0, 2.5, 6.0):
        assert traction(law, [x * dn, 0, 0])[0][0] == pytest.approx(5.0 * x * math.exp(1 - x))
    assert traction(law, [0, dt / math.sqrt(2), 0])[0][1] == pytest.approx(3.0, rel=1e-9)
    assert _work(law, [1, 0, 0], 40 * dn) == pytest.approx(0.01, rel=1e-6)
    assert _work(law, [0, 1, 0], 8 * dt) == pytest.approx(0.02, rel=1e-6)


@pytest.mark.parametrize("q, r", [(1.0, 0.0), (0.5, 0.0), (2.0, 0.3)])
def test_xu_needleman_tractions_derive_from_the_potential(q, r):
    """Along a monotonic separation from a sound point, the tractions are the gradient of
    the potential, in mixed modes and for ``q`` and ``r`` other than 1 and 0."""
    law = XuNeedleman(5.0, 0.01, shear_energy=q * 0.01, r=r)
    dn, dt = law.openings
    h = 1e-7 * dn
    for a, b in ((0.4, 0.3), (1.2, 0.8), (2.0, -0.5)):
        sep = np.array([a * dn, b * dt, 0.0])
        t = traction(law, sep)[0]
        gn = (_potential(law, sep[0] + h, sep[1]) - _potential(law, sep[0] - h, sep[1])) / (2 * h)
        gt = (_potential(law, sep[0], sep[1] + h) - _potential(law, sep[0], sep[1] - h)) / (2 * h)
        assert t[0] == pytest.approx(gn, rel=1e-5, abs=1e-6)
        assert t[1] == pytest.approx(gt, rel=1e-5, abs=1e-6)


def test_modified_xu_needleman():
    """van den Bosch et al.: the curve of mode I is Xu & Needleman's, mode II has the work
    φt; a large shear leaves no normal traction and a large opening no shear one, which the
    original law (``q = 1/2``) does not do."""
    law = XuNeedleman(5.0, 0.01, shear_energy=0.005, variant="modified")
    dn, dt = law.openings
    for x in (0.5, 1.0, 3.0):
        assert traction(law, [x * dn, 0, 0])[0][0] == pytest.approx(5.0 * x * math.exp(1 - x))
    assert _work(law, [0, 1, 0], 8 * dt) == pytest.approx(0.005, rel=1e-6)
    assert abs(traction(law, [dn, 4 * dt, 0])[0][0]) < 1e-6 * 5.0
    assert abs(traction(law, [30 * dn, 0.7 * dt, 0])[0][1]) < 1e-9
    original = XuNeedleman(5.0, 0.01, shear_energy=0.005)
    quirk = traction(original, [dn, 4 * dt, 0])[0][0]  # (1 - q) σmax under a full shear
    assert quirk == pytest.approx(0.5 * 5.0, rel=1e-6)
    with pytest.raises(ValueError):
        XuNeedleman(5.0, 0.01, variant="other")
    with pytest.raises(ValueError):
        XuNeedleman(5.0, 0.01, r=1.0)


def test_trapezoid_of_tvergaard_and_hutchinson():
    """The trapezoid: linear to σ̂ at λ1 δnc, held to λ2 δnc, nothing at δnc; the work
    ``½ σ̂ δnc (1 − λ1 + λ2)`` in modes I, II and mixed; the shear peak τ̂."""
    law = Trapezoidal(5.0, 0.01, lambda1=0.1, lambda2=0.6, shear_strength=2.5)
    dnc, dtc = law.openings
    assert dnc == pytest.approx(2 * 0.01 / (5.0 * 1.5)) and dtc == pytest.approx(2 * dnc)
    curve = [traction(law, [x * dnc, 0, 0])[0][0] for x in (0.05, 0.1, 0.4, 0.6, 0.8, 1.0)]
    np.testing.assert_allclose(curve, [2.5, 5.0, 5.0, 5.0, 2.5, 0.0], atol=1e-9)
    assert traction(law, [0, 0.3 * dtc, 0])[0][1] == pytest.approx(2.5)
    for direction in ([1, 0, 0], [0, 1, 0], [dnc, dtc, 0]):
        reach = 1.01 * np.linalg.norm(np.asarray(direction) / np.linalg.norm(direction)
                                      * [1 / dnc, 1 / dtc, 1]) ** -1  # fmt: skip
        assert _work(law, direction, reach) == pytest.approx(0.01, rel=1e-4)
    with pytest.raises(ValueError):
        Trapezoidal(5.0, 0.01, lambda1=0.6, lambda2=0.5)


@pytest.mark.parametrize(
    "law", [XuNeedleman(5.0, 0.01), Trapezoidal(5.0, 0.01)], ids=["xu_needleman", "trapezoid"]
)
def test_secants_of_unloading(law):
    """Beyond the peak, a separation brought back carries the secant to the origin of the
    largest one, reloads along it and goes on along the curve; compression meets the
    penalty."""
    a = law.openings[0]
    far = 2.0 * a if isinstance(law, XuNeedleman) else 0.7 * a
    t_far, hist = traction(law, [far, 0, 0])
    t_back, kept = traction(law, [0.5 * far, 0, 0], hist)
    assert kept == hist and t_back[0] == pytest.approx(0.5 * t_far[0])
    assert traction(law, [far, 0, 0], hist)[0][0] == pytest.approx(t_far[0])
    beyond, _ = traction(law, [1.2 * far, 0, 0], hist)
    assert beyond[0] == pytest.approx(traction(law, [1.2 * far, 0, 0])[0][0])
    assert traction(law, [-1e-3 * a, 0, 0], hist)[0][0] < 0


@pytest.mark.parametrize(
    "law",
    [
        XuNeedleman(5.0, 0.005),
        XuNeedleman(5.0, 0.005, variant="modified"),
        Trapezoidal(5.0, 0.005),
    ],
    ids=["xu_needleman", "modified", "trapezoid"],
)
def test_bar_that_snaps_back_with_the_laws(law):
    """The bar of test_dissipation_control, its interface of each law: its peak N A and the
    energy it dissipates, the work of separation times the area, under the control of the
    dissipation."""
    from test_dissipation_control import _bar

    mesh, inter, prescribed = _bar()
    problem = CohesiveProblem(mesh, inter, {0: STEEL, 1: STEEL}, law)
    res = problem.run(prescribed, load=0.05, steps=50,
                      control=DissipationControl(switch=1e-6, max_step=4e-4))  # fmt: skip
    force = res.reactions[:, 3, 2]
    peak = int(np.argmax(force))
    assert force[peak] == pytest.approx(20.0, rel=2e-3)
    assert res.loads[peak:].min() < 0.5 * res.loads[peak]
    assert res.dissipated.sum() == pytest.approx(0.005 * 4.0, rel=0.01)


def test_laws_by_name():
    """The mappings of the periodic cells name the new laws."""
    law = interface_law({"law": "xu_needleman", "strength": 5.0, "energy": 0.01,
                         "variant": "modified", "r": 0.2}, 1000.0, 1.0)  # fmt: skip
    assert isinstance(law, XuNeedleman) and law.variant == "modified" and law.r == 0.2
    law = interface_law({"law": "trapezoidal", "strength": 5.0, "energy": 0.01,
                         "lambda2": 0.7}, 1000.0, 1.0)  # fmt: skip
    assert isinstance(law, Trapezoidal) and law.lambda1 == 0.15 and law.lambda2 == 0.7
    with pytest.raises(ValueError, match="unknown parameters"):
        interface_law({"law": "trapezoidal", "strength": 5.0, "energy": 0.01, "beta": 1.0},
                      1000.0, 1.0)  # fmt: skip


def test_laws_in_the_configuration():
    """The configuration of a cell checks the new laws: the variant a name, ``r`` of 0 or
    more, the strength and the energy required."""
    from morphogen.config import ConfigError, _interface_law

    law = _interface_law("cell", {"law": "xu_needleman", "strength": 5, "energy": 0.01,
                                  "variant": "modified", "r": 0})  # fmt: skip
    assert law == {"law": "xu_needleman", "variant": "modified", "strength": 5.0,
                   "energy": 0.01, "r": 0.0}  # fmt: skip
    assert isinstance(interface_law(law, 1000.0, 1.0), XuNeedleman)
    for bad in ({"law": "xu_needleman", "strength": 5}, {"law": "trapezoidal", "strength": 5,
                "energy": 0.01, "lambda1": -0.1}, {"law": "xu_needleman", "strength": 5,
                "energy": 0.01, "variant": "other"}):  # fmt: skip
        with pytest.raises(ConfigError):
            _interface_law("cell", bad)
