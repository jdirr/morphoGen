"""The laws of Xu & Needleman (1993, and its modification by van den Bosch, Schreurs & Geers
2006), the trapezoid of Tvergaard & Hutchinson (1992), the mode-dependent law of Yang &
Thouless (2001) and the initially rigid law of Camacho & Ortiz (1996): their curves and
works of separation in pure modes against their closed forms, the tractions of Xu &
Needleman's law as the gradient of its potential, the vanishing couplings of the modified
law, the criterion of Yang & Thouless along mixed paths, the onsets and the encoded
tractions of Camacho & Ortiz, the secants of unloading and reloading, a bar whose
interface snaps back under the control of the dissipation (each law dissipating its work
of separation), and the laws by name."""

import math

import numpy as np
import pytest

from morphogen.fracture import (
    CamachoOrtiz,
    CohesiveProblem,
    DissipationControl,
    Trapezoidal,
    XuNeedleman,
    YangThouless,
    interface_law,
    traction,
)
from morphogen.fracture.cohesive import STATE, _law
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
        YangThouless(5.0, 0.005, shear_energy=0.02),
        CamachoOrtiz(5.0, 0.005, stiffness=1e6),
    ],
    ids=["xu_needleman", "modified", "trapezoid", "yang_thouless", "camacho_ortiz"],
)
def test_bar_that_snaps_back_with_the_laws(law):
    """The bar of test_dissipation_control, its interface of each law: its peak N A and the
    energy it dissipates, the work of separation times the area, under the control of the
    dissipation. (Camacho & Ortiz's opened points carry no shear in pure tension, whatever
    the sliding: the upper block is held sideways as the lower one.)"""
    from test_dissipation_control import _bar

    mesh, inter, prescribed = _bar()
    if isinstance(law, CamachoOrtiz):
        x = mesh.nodes
        top = np.flatnonzero(x[:, 2] > 4 - 1e-9)
        prescribed = [*prescribed, (top[np.abs(x[top, 0]) < 1e-9], 0, 0.0),
                      (top[np.abs(x[top, 1]) < 1e-9], 1, 0.0)]  # fmt: skip
    problem = CohesiveProblem(mesh, inter, {0: STEEL, 1: STEEL}, law)
    res = problem.run(prescribed, load=0.05, steps=50,
                      control=DissipationControl(switch=1e-6, max_step=4e-4))  # fmt: skip
    force = res.reactions[:, 3, 2]
    peak = int(np.argmax(force))
    assert force[peak] == pytest.approx(20.0, rel=2e-3)
    assert res.loads[peak:].min() < 0.5 * res.loads[peak]
    assert res.dissipated.sum() == pytest.approx(0.005 * 4.0, rel=0.01)


def _path(law, separations):
    """The tractions along a path of separations (normal, shear, shear), the whole state
    of the point carried from each to the next; and its last state."""
    par, old, out = law.params(), np.zeros(STATE), []
    for d in separations:
        new = np.zeros(STATE)
        out.append(_law(law.kind, par, np.asarray(d, dtype=float), old, new))
        old = new
    return np.array(out), old


def _path_work(separations, tractions):
    """The work of the tractions along the path (trapezoidal rule)."""
    steps = np.diff(separations, axis=0)
    mean = 0.5 * (tractions[1:] + tractions[:-1])
    return float(np.sum(mean * steps))


def test_yang_thouless_in_pure_modes():
    """Two unrelated trapezoids: the opening's peak σ̂ and work Γ_I0, the sliding's (in any
    direction of the plane) τ̂ and Γ_II0, each untouched by the other mode until the
    criterion fails the point."""
    law = YangThouless(5.0, 0.01, shear_strength=3.0, shear_energy=0.03, shear_lambda1=0.1,
                       shear_lambda2=0.6)  # fmt: skip
    dnc, dtc = law.openings
    assert dnc == pytest.approx(2 * 0.01 / (5.0 * 1.35))
    assert dtc == pytest.approx(2 * 0.03 / (3.0 * 1.5))
    x = np.linspace(0.0, 1.05, 20001)
    sep = np.outer(x * dnc, [1.0, 0.0, 0.0])
    t, last = _path(law, sep)
    assert t[:, 0].max() == pytest.approx(5.0) and np.abs(t[:, 1:]).max() == 0.0
    assert _path_work(sep, t) == pytest.approx(0.01, rel=1e-4) and last[0] == 1.0
    for direction in ([0.0, 1.0, 0.0], [0.0, 0.6, -0.8]):
        sep = np.outer(x * dtc, direction)
        t, last = _path(law, sep)
        assert np.linalg.norm(t, axis=1).max() == pytest.approx(3.0)
        assert _path_work(sep, t) == pytest.approx(0.03, rel=1e-4) and last[0] == 1.0
    # uncoupled: an opening on the plateau of mode I keeps its traction under some sliding
    t, _ = _path(law, [[0.3 * dnc, 0.0, 0.0], [0.3 * dnc, 0.05 * dtc, 0.0]])
    assert t[1, 0] == pytest.approx(5.0) and t[1, 1] == pytest.approx(3.0 * 0.05 / 0.1)


@pytest.mark.parametrize("ratio", [0.5, 1.0, 3.0])
def test_criterion_of_yang_and_thouless(ratio):
    """Along a proportional path of opening and sliding, the point fails where the works
    absorbed in the two modes reach ``G_I/Γ_I0 + G_II/Γ_II0 = 1`` (their equation 3), before
    either trapezoid ends; it unloads along secants (the work of the criterion is then
    that of the path, given back) and stays broken."""
    law = YangThouless(5.0, 0.01, shear_strength=4.0, shear_energy=0.04)
    dnc = law.openings[0]
    x = np.linspace(0.0, 1.0, 40001)
    sep = np.column_stack([x * dnc, ratio * x * dnc, np.zeros_like(x)])
    t, last = _path(law, sep)
    broken = int(np.flatnonzero(np.linalg.norm(t, axis=1) == 0.0)[1])  # (the first: zero)
    gi = _path_work(sep[:broken, :1], t[:broken, :1])
    gii = _path_work(sep[:broken, 1:], t[:broken, 1:])
    assert gi / 0.01 + gii / 0.04 == pytest.approx(1.0, abs=2e-3)
    assert x[broken] < 1.0 and last[0] == 1.0
    assert traction(law, sep[broken] * 0.5, 1.0)[0] @ [1.0, 1.0, 1.0] == 0.0
    # unloaded halfway on the plateau: the secant
    t, state = _path(law, [[0.4 * dnc, 0, 0], [0.2 * dnc, 0, 0], [0.4 * dnc, 0, 0]])
    assert t[1, 0] == pytest.approx(0.5 * t[0, 0]) and t[2, 0] == pytest.approx(t[0, 0])
    assert state[5] == pytest.approx(0.4) and state[0] > 0.0


def test_camacho_ortiz():
    """Initially rigid (the stiff penalty) until the effective traction reaches σ_fr: in
    tension ``√(σ² + β τ²)``, where both tractions then fall linearly with the opening to
    nothing ``δσcr`` further (their 32, 33: the work ``G_c``, and the small elastic one
    of the rigid branch), unloading along secants (34, 35); in compression ``√β (|τ| −
    μ |σ|)``, the shear then falling with the sliding (36), its lips rubbing; pure sliding
    starts at ``σ_fr/√β`` either way."""
    law = CamachoOrtiz(5.0, 0.01, beta=2.0, friction=0.3)
    dsc, dtc = law.openings
    k0 = law.params()[4]
    assert dsc == dtc == pytest.approx(0.004) and k0 == pytest.approx(100 * 5.0 / 0.004)
    dn0 = 5.0 / k0
    x = np.linspace(0.0, dn0 + 1.01 * dsc, 40001)
    sep = np.outer(x, [1.0, 0.0, 0.0])
    t, last = _path(law, sep)
    assert t[:, 0].max() == pytest.approx(5.0, rel=1e-3) and last[0] == 1.0
    assert _path_work(sep, t) == pytest.approx(0.01 * (1 + dn0 / dsc), rel=1e-4)
    i = int(np.searchsorted(x, dn0 + 0.5 * dsc))
    assert t[i, 0] == pytest.approx(5.0 * (1 - (x[i] - dn0) / dsc), rel=1e-6)
    # a mixed onset in tension: σ0 and τ0 on the criterion, falling together with the opening
    y = np.linspace(0.0, 2 * dsc, 4001)
    sep = np.column_stack([y, 2.0 * y, np.zeros_like(y)])
    t, state = _path(law, sep)
    assert state[5] == 1.0  # the tensile case, its tractions encoded on the criterion
    s0, t0 = state[6], state[7]
    assert math.sqrt(s0**2 + 2.0 * t0**2) == pytest.approx(5.0) and t0 == pytest.approx(2 * s0)
    later = int(np.argmax(np.linalg.norm(t, axis=1))) + 200
    assert t[later, 1] / t[later, 0] == pytest.approx(2.0)
    assert t[later, 0] == pytest.approx(s0 * (1 - (y[later] - s0 / k0) / dsc), rel=1e-6)
    t, _ = _path(law, [sep[later], 0.5 * sep[later]])
    assert t[1] == pytest.approx(0.5 * t[0])
    # compression: pressed by 10, the onset at |τ| = σ_fr/√β + μ p, then the sliding
    press = -10.0 / k0
    z = np.linspace(0.0, 1.2 * dtc, 24001)
    sep = np.column_stack([np.full_like(z, press), z, np.zeros_like(z)])
    t, last = _path(law, sep)
    assert t[:, 1].max() == pytest.approx(5.0 / math.sqrt(2.0) + 3.0, rel=1e-3)
    assert t[-1, 0] == pytest.approx(-10.0) and t[-1, 1] == pytest.approx(3.0)  # μ p
    assert last[5] == 2.0 and last[0] == 1.0
    # pure sliding: the two criteria meet
    t, _ = _path(law, np.outer(np.linspace(0.0, 2e-4, 2001), [0.0, 0.0, 1.0]))
    assert np.abs(t[:, 2]).max() == pytest.approx(5.0 / math.sqrt(2.0), rel=1e-3)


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
    law = interface_law({"law": "yang_thouless", "strength": 5.0, "energy": 0.01,
                         "shear_energy": 0.03, "shear_lambda2": 0.7}, 1000.0, 1.0)  # fmt: skip
    assert isinstance(law, YangThouless) and law.shear_energy == 0.03
    assert law._shear_plateau == (0.15, 0.7)
    law = interface_law({"law": "camacho_ortiz", "strength": 5.0, "energy": 0.01,
                         "beta": 2.0, "friction": 0.3}, 1000.0, 1.0)  # fmt: skip
    assert isinstance(law, CamachoOrtiz) and law.stiffness == 1e5 and law.friction == 0.3


def test_laws_in_the_configuration():
    """The configuration of a cell checks the new laws: the variant a name, ``r`` of 0 or
    more, the strength and the energy required."""
    from morphogen.config import ConfigError, _interface_law

    law = _interface_law("cell", {"law": "xu_needleman", "strength": 5, "energy": 0.01,
                                  "variant": "modified", "r": 0})  # fmt: skip
    assert law == {"law": "xu_needleman", "variant": "modified", "strength": 5.0,
                   "energy": 0.01, "r": 0.0}  # fmt: skip
    assert isinstance(interface_law(law, 1000.0, 1.0), XuNeedleman)
    law = _interface_law("cell", {"law": "camacho_ortiz", "strength": 5, "energy": 0.01})
    assert isinstance(interface_law(law, 1000.0, 1.0), CamachoOrtiz)
    for bad in ({"law": "xu_needleman", "strength": 5}, {"law": "trapezoidal", "strength": 5,
                "energy": 0.01, "lambda1": -0.1}, {"law": "xu_needleman", "strength": 5,
                "energy": 0.01, "variant": "other"}, {"law": "yang_thouless",
                "strength": 5}, {"law": "camacho_ortiz", "strength": 5, "energy": 0.01,
                "beta": 0}):  # fmt: skip
        with pytest.raises(ConfigError):
            _interface_law("cell", bad)
