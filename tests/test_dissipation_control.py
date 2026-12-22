"""Paths controlled by the energy they dissipate (:mod:`morphogen.fracture.control`): the
expression of the dissipated energy against those of Gutiérrez (2004) under prescribed
forces and displacements, the scaling of the steps, the settings refused; a bar whose
interface snaps back, followed on the closed form of its path with the bilinear and the
exponential laws, the energy it dissipates equal to G_c A, and the displacement control
that fails there; the double cantilever beam without viscosity against the corrected beam
theory."""

import math

import numpy as np
import pytest

from morphogen.fracture import (
    Bilinear,
    CohesiveProblem,
    Exponential,
    dcb_beam_theory,
    dcb_specimen,
    insert_interfaces,
)
from morphogen.fracture.control import DissipationControl, dissipated, next_step
from morphogen.homogenization.bloch import voxel_tet_mesh
from morphogen.homogenization.materials import Material
from morphogen.image import VoxelImage

STEEL = Material(young=1000.0, poisson=0.3)
ELASTO_PLASTIC = Material(young=1000.0, poisson=0.3, plasticity={"yield": 1.0, "hardening": 50.0})


def test_dissipated_energy_of_a_step():
    """½ (f₀ · u₁ − u₀ · f₁) is Gutiérrez's ½ (λ₀ Δu − Δλ u₀) · f̂ under forces λ f̂, and
    ½ (Δλ û · r₀ − λ₀ û · Δr) under displacements λ û; zero between two states of one
    elastic solid."""
    rng = np.random.default_rng(3)
    fhat, u0, u1 = rng.normal(size=(3, 7))
    lam0, lam1 = 1.3, 1.7
    expected = 0.5 * (lam0 * (u1 - u0) - (lam1 - lam0) * u0) @ fhat
    assert dissipated(lam0 * fhat, u0, lam1 * fhat, u1) == pytest.approx(expected)
    uhat, r0, r1 = rng.normal(size=(3, 7))
    expected = 0.5 * ((lam1 - lam0) * uhat @ r0 - lam0 * uhat @ (r1 - r0))
    assert dissipated(r0, lam0 * uhat, r1, lam1 * uhat) == pytest.approx(expected)
    a = rng.normal(size=(7, 7))
    k = a @ a.T
    assert dissipated(k @ u0, u0, k @ u1, u1) == pytest.approx(0.0, abs=1e-12)


def test_steps_and_settings():
    """The next step halves for four iterations above the optimum and doubles for four below,
    within its bounds; bad settings and controls of inelastic, rubbing or viscous problems
    are refused."""
    assert next_step(1.0, 9, 5) == pytest.approx(0.5)
    assert next_step(1.0, 1, 5) == pytest.approx(2.0)
    control = DissipationControl(switch=1.0, step=2.0, min_step=0.5, max_step=3.0)
    assert control.first(10.0) == 2.0 and control.next(2.0, 1) == 3.0
    assert control.next(0.6, 13) == 0.5
    assert DissipationControl(switch=1.0).first(0.25) == 0.25
    for bad in ({"switch": 0.0}, {"switch": 1.0, "step": -1.0}, {"switch": 1.0, "max_step": 0.0},
                {"switch": 1.0, "iterations": 0}):  # fmt: skip
        with pytest.raises(ValueError):
            DissipationControl(**bad)
    mesh, inter, prescribed = _bar()
    control = DissipationControl(switch=1e-6)
    with pytest.raises(ValueError, match="DissipationControl"):
        CohesiveProblem(mesh, inter, {0: STEEL, 1: STEEL}, LAW).run(prescribed, control=1.0)
    with pytest.raises(ValueError, match="friction"):
        rubbing = Bilinear(1e5, 5.0, 5.0, 0.005, 0.005, friction=0.3)
        CohesiveProblem(mesh, inter, {0: STEEL, 1: STEEL}, rubbing).run(prescribed, control=control)
    with pytest.raises(ValueError, match="viscosity"):
        CohesiveProblem(mesh, inter, {0: STEEL, 1: STEEL}, LAW).run(
            prescribed, viscosity=1e-3, control=control
        )
    with pytest.raises(ValueError, match="elastic bulk"):
        CohesiveProblem(mesh, inter, {0: ELASTO_PLASTIC, 1: STEEL}, LAW).run(
            prescribed, control=control
        )


#: A brittle interface on a long bar: the bar's compliance L/E = 0.004 exceeds that of the
#: softening, (δf − δ0)/N = 3.9e-4, so the path snaps back
LAW = Bilinear(1e5, 5.0, 5.0, 0.005, 0.005)


def _bar():
    """Two blocks of 2 x 2 x 2 bonded at z = 2, pulled along z, free to contract: a uniform
    traction on the interface. Each block is held sideways on its edges x = 0 and y = 0 (the
    lines the contraction leaves in place), so that the upper one stays held once the
    interface is broken."""
    data = np.zeros((2, 2, 4), np.uint8)
    data[:, :, 2:] = 1
    mesh, inter = insert_interfaces(voxel_tet_mesh(VoxelImage(data, periodic=False)), "phases")
    x = mesh.nodes
    bottom, top = np.flatnonzero(x[:, 2] < 1e-9), np.flatnonzero(x[:, 2] > 4 - 1e-9)
    bx, by, tx, ty = (ends[np.abs(x[ends, axis]) < 1e-9] for ends in (bottom, top)
                      for axis in (0, 1))  # fmt: skip
    # (the pull is the fourth: the reactions of the tests read it there)
    return mesh, inter, [(bottom, 2, 0.0), (bx, 0, 0.0), (by, 1, 0.0), (top, 2, 1.0),
                         (tx, 0, 0.0), (ty, 1, 0.0)]  # fmt: skip


def _closed_form_opening(law, traction, softening):
    """The opening of the interface under a normal traction, before the peak or on the
    softening branch."""
    if isinstance(law, Bilinear):
        d0, df = law.normal_strength / law.stiffness, 2 * law.mode_I / law.normal_strength
        soft = d0 + (law.normal_strength - traction) * (df - d0) / law.normal_strength
        return np.where(softening, soft, traction / law.stiffness)
    from scipy.optimize import brentq

    dc = law.critical_opening
    traction = np.minimum(traction, law.strength * (1 - 1e-12))

    def curve(d, t):
        return math.e * law.strength * d / dc * math.exp(-d / dc) - t

    return np.array([brentq(curve, dc, 60 * dc, args=(t,)) if s else brentq(curve, 0, dc, args=(t,))
                     for t, s in zip(traction, softening, strict=True)])  # fmt: skip


@pytest.mark.parametrize("law", [LAW, Exponential(5.0, 0.005)], ids=["bilinear", "exponential"])
def test_bar_that_snaps_back(law):
    """The displacement control fails at the snap-back; the dissipation control follows the
    path down its returning branch, ``U = t L / E + δ(t)`` of the law, to the end of the
    loading (back under the displacements once broken), dissipating ``G_c A``."""
    mesh, inter, prescribed = _bar()
    problem = CohesiveProblem(mesh, inter, {0: STEEL, 1: STEEL}, law)
    with pytest.raises(RuntimeError, match="no convergence"):
        problem.run(prescribed, load=0.05, steps=50)
    control = DissipationControl(switch=1e-6, max_step=4e-4)
    res = problem.run(prescribed, load=0.05, steps=50, control=control)
    force, opening = res.reactions[:, 3, 2], res.loads
    peak = int(np.argmax(force))
    assert force[peak] == pytest.approx(20.0, rel=2e-3)
    assert opening[peak:].min() < 0.3 * opening[peak]  # it came back
    assert res.control[peak + 1] == 1 and res.control[-1] == 0
    assert res.loads[-1] == pytest.approx(0.05) and abs(force[-1]) < 1e-6 * force[peak]
    traction = force / 4.0
    keep = traction > 0.05
    keep[peak] = False  # (its branch is ambiguous: the step may land just past the top)
    softening = np.arange(len(force)) > peak
    model = traction[keep] * 4.0 / 1000.0
    model += _closed_form_opening(law, traction[keep], softening[keep])
    np.testing.assert_allclose(opening[keep], model, atol=1e-3 * opening[peak])
    energy = law.mode_I if isinstance(law, Bilinear) else law.energy
    assert res.dissipated.sum() == pytest.approx(energy * 4.0, rel=1.5e-2)
    assert res.work["external"][-1] == pytest.approx(res.dissipated.sum(), rel=1e-9)
    assert res.dissipated[res.control == 1].max() <= 4e-4 * (1 + 1e-9)


@pytest.mark.slow
def test_double_cantilever_beam_without_viscosity():
    """The double cantilever beam of test_cohesive, without the viscosity that it needs under
    displacements alone: the peak of the corrected beam theory within 3 %, the loads of the
    propagation within 8 % and its crack lengths within 1.6."""
    mesh, inter, sets = dcb_specimen(60.0, 2.0, 4.0, 20.0, 1.0)
    problem = CohesiveProblem(mesh, inter, {0: STEEL}, Bilinear(1e5, 5.0, 5.0, 0.5, 0.5))
    res = problem.run(
        [
            (sets["top"], 2, 1.0),
            (sets["bottom"], 2, -1.0),
            (sets["top"], [0, 1], 0.0),
            (sets["bottom"], [0, 1], 0.0),
        ],
        load=3.0,
        steps=60,
        control=DissipationControl(switch=1e-3, max_step=0.5),
    )
    d = 2 * res.loads
    load = res.reactions[:, 0, 2]
    beam, crack = dcb_beam_theory(1000.0, 0.3, 2.0, 4.0, 20.0, 0.5, d)
    # the peak of the theory itself, not its largest value at the displacements of the path:
    # rounding moves those by a step about the peak (the load 1e-12 larger takes that value
    # from 4.506 to 4.551, and the test from 1 % to 2.3 % off), while the beam's peak stays
    # 2.2 to 2.5 % below the theory's 4.559 for steps of 0.5, 0.25 and 0.1
    peak, _ = dcb_beam_theory(1000.0, 0.3, 2.0, 4.0, 20.0, 0.5, np.linspace(0.5, 6.0, 5501))
    assert load.max() == pytest.approx(peak.max(), rel=0.03)
    growing = d > 4.4
    np.testing.assert_allclose(load[growing], beam[growing], rtol=0.08)
    np.testing.assert_allclose(20.0 + res.cracked[growing] / 2.0, crack[growing], atol=1.6)
    assert res.control.sum() > 20 and 3.0 <= res.loads[-1] < 3.1  # (passed in its last step)


# -- sections in bending broken by the phase-field cohesive zone model ------------------------


def _brittle_beam():
    """A beam of 8 x 40 notched to a quarter of its depth, in three-point bending over 32, of a
    brittle solid (Irwin's length E G_c / f_t² = 1.8, under a quarter of the depth): its force
    drops at once after the peak under the deflection."""
    from morphogen.fracture import BendingSpecimen

    h = 0.5
    ph = np.ones((80, 16), dtype=int)
    ph[40, :4] = 0
    mat = {0: None, 1: {"young": 450.0, "poisson": 0.3, "strength": 1.0, "toughness": 0.004}}
    return BendingSpecimen(ph, h, mat, length=2 * h, span=32.0, center=40.5 * h)


def test_beam_that_snaps_back_under_the_energy_of_its_cracks():
    """Under the deflection, the force of the brittle beam falls to a third in one step; under
    the energy of its cracks, its deflection comes back by a fifth after the peak, which is
    found again, and the beam ends as broken as under the deflection."""
    spec = _brittle_beam()
    plain = spec.run(0.3, 30)
    k = int(np.argmax(plain.force))
    assert plain.force[k + 1] < 0.35 * plain.force[k] and plain.control.sum() == 0
    res = spec.run(0.3, 30, control=DissipationControl(switch=1e-5, max_step=2e-3, iterations=20))
    k = int(np.argmax(res.force))
    assert res.peak > plain.peak and res.control[k + 1] == 1
    assert res.deflection[k:].min() < 0.85 * res.deflection[k]
    assert np.all(np.diff(res.crack_energy) >= -1e-12)
    assert np.diff(res.crack_energy)[res.control[1:] == 1].max() <= 2e-3 * (1 + 1e-6)
    assert res.crack_energy[-1] == pytest.approx(plain.crack_energy[-1], rel=0.05)
    with pytest.raises(ValueError, match="DissipationControl"):
        spec.run(0.3, 30, control=1e-5)


@pytest.mark.slow
def test_peak_of_the_beam_under_the_energy_of_its_cracks():
    """The peak under the energy of the cracks (steps of 1e-3) that of fine steps of the
    deflection (1e-3) within 1 %."""
    spec = _brittle_beam()
    fine = spec.run(0.06, 60, stop=None)
    res = spec.run(0.3, 30, control=DissipationControl(switch=1e-5, max_step=1e-3, iterations=20))
    assert res.peak == pytest.approx(fine.peak, rel=0.01)
