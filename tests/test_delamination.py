"""Delamination of laminates (:mod:`morphogen.laminates.delamination`): the 3D stiffness of a
ply; the solid-like shell, its forces the derivatives of its energy, its tangent exact, no
energy under a finite rigid motion; a thin strip as a cantilever free of locking; the
closed forms of the tests (the levers of the mixed-mode bending test against Camanho &
Dávila's, the exponent of Benzeggagh & Kenane fitted to their toughness); the double
cantilever beam against the corrected beam theory; and, slow, the tests of AS4/PEEK and
T300/977-2 against those measured (:mod:`morphogen.validation.delamination`)."""

import numpy as np
import pytest

from morphogen.fracture import Bilinear, DissipationControl, turon_strength
from morphogen.fracture.control import follow_path
from morphogen.laminates import delamination as dl
from morphogen.laminates.plies import Ply
from morphogen.validation import delamination as vd

PEEK = vd.AS4_PEEK


def test_ply_stiffness():
    """The inverse of the compliance of the constants; turned by 90°, the axes 1 and 2 swap;
    the trace of the strain energy of a unit strain is kept by any turn."""
    c = dl.ply_stiffness(PEEK)
    s = np.linalg.inv(c)
    assert 1 / s[0, 0] == pytest.approx(PEEK.E1) and 1 / s[1, 1] == pytest.approx(PEEK.E2)
    assert 1 / s[2, 2] == pytest.approx(PEEK.E2) and 1 / s[5, 5] == pytest.approx(PEEK.G12)
    assert 1 / s[3, 3] == pytest.approx(PEEK.G23) and -s[0, 1] / s[0, 0] == pytest.approx(0.25)
    c90 = dl.ply_stiffness(PEEK, 90.0)
    assert c90[1, 1] == pytest.approx(c[0, 0]) and c90[0, 0] == pytest.approx(c[1, 1])
    c30 = dl.ply_stiffness(PEEK, 30.0)
    assert np.allclose(c30, c30.T) and np.all(np.linalg.eigvalsh(c30) > 0)


def _element():
    rng = np.random.default_rng(1)
    xr = np.array([[0, 0, 0], [2, 0, 0], [2, 1.5, 0], [0, 1.5, 0],
                   [0, 0, 0.4], [2, 0, 0.4], [2, 1.5, 0.4], [0, 1.5, 0.4]], float)  # fmt: skip
    xr += 0.05 * rng.normal(size=xr.shape)
    c = np.stack([dl.ply_stiffness(PEEK, 0.0), dl.ply_stiffness(PEEK, 45.0)])
    return xr, c, np.array([[-1.0, 0.0], [0.0, 1.0]]), rng


def test_solid_like_shell_is_consistent():
    """Two plies (0° and 45°) on a distorted element: the forces are the derivatives of the
    energy and the tangent that of the forces (central differences), symmetric; a finite
    rigid motion stores no energy."""
    xr, c, zeta, rng = _element()
    ref = np.array([1.0, 0.0, 0.0])
    q = np.concatenate([0.02 * rng.normal(size=24), 0.01 * rng.normal(size=4)])

    def evaluate(q, tangent=False):
        return dl._sls(xr, q[:24].reshape(8, 3), q[24:], zeta, c, ref, tangent)

    f, k, _ = evaluate(q, True)
    h = 1e-6
    unit = np.eye(28)
    de = [(evaluate(q + h * e)[2] - evaluate(q - h * e)[2]) / (2 * h) for e in unit]
    assert np.abs(np.array(de) - f).max() < 1e-7 * np.abs(f).max()
    dk = np.array([(evaluate(q + h * e)[0] - evaluate(q - h * e)[0]) / (2 * h) for e in unit])
    assert np.abs(dk.T - k).max() < 1e-6 * np.abs(k).max()
    assert np.abs(k - k.T).max() < 1e-12 * np.abs(k).max()
    t1, t2 = 0.7, 0.4
    rz = np.array([[np.cos(t1), -np.sin(t1), 0], [np.sin(t1), np.cos(t1), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(t2), -np.sin(t2)], [0, np.sin(t2), np.cos(t2)]])
    u = xr @ (rz @ rx).T - xr + 0.3
    f, _, energy = dl._sls(xr, u, np.zeros(4), zeta, c, ref, False)
    assert energy < 1e-20 and np.abs(f).max() < 1e-9


def test_thin_cantilever_without_locking():
    """A strip 10 long, 1 wide and 0.1 thick (one element through it), clamped and loaded at
    its end: its deflection that of Euler and Bernoulli within 2 % from 10 elements, the
    shear locking of a plain solid element gone."""
    steel = Ply.isotropic("steel", young=1000.0, poisson=0.3, thickness=0.1, density=1.0)
    plate = dl.LaminatePlate(10.0, 1.0, [(steel, 0.0)], 10, 1)
    tip = plate.select(x=10.0)
    forces = np.zeros(plate.n_dofs)
    forces[plate.dofs(tip, 2)] = 1e-4 / len(tip)
    path = follow_path(plate, [(plate.dofs(plate.select(x=0.0), [0, 1, 2]), 0.0)], steps=1,
                       forces=forces)  # fmt: skip
    beam = 1e-4 * 10.0**3 / (3 * 1000.0 * 0.1**3 / 12)
    assert path.displacement[plate.dofs(tip, 2)].mean() == pytest.approx(beam, rel=0.02)


def test_closed_forms_of_the_tests():
    """The levers of the mixed-mode bending test for 20, 50 and 80 % of mode II (those of
    Camanho & Dávila's models, 109.4, 44.4, 28.4 mm, within 1 %), their energy release
    rates in that ratio; the exponent of Benzeggagh & Kenane fitted to the toughness of
    AS4/PEEK (2.284, as the paper)."""
    for ratio, theirs in ((0.2, 109.4), (0.5, 44.4), (0.8, 28.4)):
        c = dl.mmb_lever(ratio, 51.0)
        assert c == pytest.approx(theirs, rel=0.01)
        gi, gii = dl.mmb_rates(PEEK, width=25.4, arm=1.56, crack=34.0, half_span=51.0, lever=c)
        assert gii / (gi + gii) == pytest.approx(ratio)
    assert vd.bk_exponent() == pytest.approx(2.284, abs=1e-3)
    assert dl.bk_toughness(0.5, 0.969, 1.719, 2.284) == pytest.approx(0.969 + 0.75 * 0.5**2.284)
    with pytest.raises(ValueError):
        dl.mmb_lever(1.0, 51.0)


def test_double_cantilever_beam_against_the_corrected_beam_theory():
    """The double cantilever beam of AS4/PEEK, elements of 1 mm over 16 mm (the strength of
    the interface lowered after Turon et al. to keep three in its cohesive zone): its compliance
    before the crack grows that of the corrected beam theory within 5 % (3.3 % stiffer),
    its peak within 5 %, the force of the theory at each crack length within 9 % as it grows
    over the fine elements (3 % on average; the elements break one after the other), and the
    energy dissipated ``G_Ic B Δa``."""
    strength = turon_strength(PEEK.E2, 0.969, 1.0)  # three elements in its cohesive zone
    law = Bilinear(1e6, strength, 1.25 * strength, 0.969, 1.719, eta=2.284)
    spec = dl.double_cantilever_beam(PEEK, length=102.0, width=25.4, thickness=3.12,
                                     precrack=32.9, law=law, size=1.0, reach=16.0)  # fmt: skip
    res = spec.run(7.0, 28, control=DissipationControl(switch=1.0, step=2.0, max_step=12.0,
                                                       iterations=10))  # fmt: skip
    force, _ = dl.dcb_force(PEEK, width=25.4, arm=1.56, crack=res.crack, toughness=0.969)
    early = res.displacement[1:4]
    beam = dl.dcb_force(PEEK, width=25.4, arm=1.56, crack=32.9, toughness=0.969)
    compliance = beam[1] / beam[0]
    np.testing.assert_allclose(early / res.force[1:4], compliance, rtol=0.05)
    assert res.peak_before(46.0) == pytest.approx(beam[0], rel=0.05)
    growing = (res.crack > 35.0) & (res.crack < 46.0)
    assert growing.sum() > 5
    np.testing.assert_allclose(res.force[growing], force[growing], rtol=0.09)
    assert np.mean(res.force[growing] / force[growing]) == pytest.approx(1.0, abs=0.03)
    last = int(np.flatnonzero(res.crack < 46.0)[-1])
    grown = (res.crack[last] - 32.9) * 25.4
    assert res.dissipated[: last + 1].sum() == pytest.approx(0.969 * grown, rel=0.05)
    assert res.control.max() == 1 and np.all(np.diff(res.crack) >= 0)


@pytest.mark.slow
@pytest.mark.parametrize("case", vd.CASES, ids=[c.name for c in vd.CASES])
def test_tests_of_as4_peek(case):
    """The largest loads of the five tests of AS4/PEEK (elements of 0.5 mm) against those
    measured: within 16 % (from −15.4 % at 20 % of mode II to −0.9 % for the end-notched
    flexure; Camanho & Dávila's own model: from −20 % to +4 %)."""
    _, peak = vd.predict(case)
    assert peak == pytest.approx(case.measured, rel=0.16)


def test_dissipation_of_verhoosel_et_al():
    """The dissipative forces ``f − f*`` of Verhoosel et al. (2009) vanish on a laminate that
    bends far and damages nothing (its shells elastic, ``S = C E``) and follow its damaging
    points once it delaminates; the double cantilever beam under that measure dissipates
    ``G_Ic B Δa`` within 12 % (10 % less: the measure is forward) and keeps its peak; a
    system without them is refused."""
    strength = turon_strength(PEEK.E2, 0.969, 1.0)
    law = Bilinear(1e6, strength, 1.25 * strength, 0.969, 1.719, eta=2.284)
    spec = dl.double_cantilever_beam(PEEK, length=102.0, width=25.4, thickness=3.12,
                                     precrack=32.9, law=law, size=1.0, reach=16.0)  # fmt: skip
    plate = spec.plate
    plate.reset()
    path = follow_path(plate, spec.prescribed, load=1.0, steps=4)
    assert plate.damage()[plate.bonded].max() == 0.0
    scale = np.abs(plate.forces(path.displacement, False)[0]).max()
    assert np.abs(plate.dissipative_forces(path.displacement)).max() < 1e-8 * scale
    control = DissipationControl(switch=1.0, step=2.0, max_step=12.0, iterations=10,
                                 measure="nonlinear")  # fmt: skip
    res = spec.run(7.0, 28, control=control)
    last = int(np.flatnonzero(res.crack < 46.0)[-1])
    grown = (res.crack[last] - 32.9) * 25.4
    # (forward Euler: the points that start to damage in a step are not counted in it)
    assert res.dissipated[: last + 1].sum() == pytest.approx(0.969 * grown, rel=0.12)
    beam = dl.dcb_force(PEEK, width=25.4, arm=1.56, crack=32.9, toughness=0.969)
    assert res.peak_before(46.0) == pytest.approx(beam[0], rel=0.05)
    assert res.path.info["refused"] <= 2 and res.path.info["returns"] <= 1
    with pytest.raises(ValueError, match="measure"):
        DissipationControl(switch=1.0, measure="other")

    class Bare:
        n_dofs = 1

    with pytest.raises(ValueError, match="dissipative_forces"):
        follow_path(Bare(), [], control=control)
