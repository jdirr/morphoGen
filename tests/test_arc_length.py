"""Paths followed by their arc length (``NonlinearFEProblem.run(control=ArcLength())``) and
the nonlocal ductile damage (``DuctileDamage(length=...)``): bars between frictionless
platens (a box wider than the bar, mixed conditions), whose response is that of a
material point until they localize."""

from itertools import pairwise

import numpy as np
import pytest

from helpers import box_mesh
from morphogen.homogenization import Material, NonlinearFEProblem, Plasticity
from morphogen.homogenization.behaviours import STATE_P
from morphogen.homogenization.laws import DuctileDamage
from morphogen.homogenization.nonlinear import ArcLength, _NonlocalDamage
from morphogen.mesh.tetra import TetMesh

E, NU = 1000.0, 0.3
LENGTH, HALF, WIDE = 4.0, 0.25, 0.4


def _bar(cells, weak=None, order=1):
    """A bar along x in a box wider than it: between frictionless platens under mixed
    conditions; ``weak(centres)`` gives the phase 1 of a weak section."""
    bar = box_mesh((cells, 1, 1), (0.0, -HALF, -HALF), (LENGTH, HALF, HALF), weak,
                   periodic=False, order=order)  # fmt: skip
    return TetMesh(bar.nodes, bar.elements, bar.phase, (0, -WIDE, -WIDE), (LENGTH, WIDE, WIDE))


def _pull(strain, increments=10):
    return {"times": [0, 1], "increments": increments,
            "strain": {"11": strain, "22": 0, "33": 0, "23": 0, "31": 0, "12": 0}}  # fmt: skip


def _broken(cells, length):
    """The bar of a weak section (yield 0.9 against 2 elsewhere) whose damage, nonlocal
    over ``length``, breaks it."""

    def damage():
        return DuctileDamage("lemaitre", S=5e-6, threshold=0.005, closure=0.0, length=length)

    def material(yield_stress):
        plastic = Plasticity(yield_stress=yield_stress, hardening=10.0)
        return Material(young=E, poisson=NU, plasticity=plastic, damage=damage())

    mesh = _bar(cells, lambda c: (np.abs(c[:, 0] - LENGTH / 2) < 0.1).astype(int), order=2)
    return NonlinearFEProblem(mesh, {0: material(2.0), 1: material(0.9)}, "mixed")


def _curve(res):
    """The end displacement of the bar and its stress (over its own section)."""
    return res.strain[:, 0] * LENGTH, res.stress[:, 0] * (WIDE / HALF) ** 2


def test_the_arc_length_of_a_hardening_bar():
    """Where the prescribed strain finds every equilibrium, the arc length finds the same:
    the uniaxial response of a bar that hardens (elastic, then the slope E H / (E + H)),
    within the tolerance of Newton's method, its load factor growing to the end."""
    hardening = 50.0
    mesh = _bar(8)
    plastic = Material(young=E, poisson=NU, plasticity=Plasticity(yield_stress=1.0,
                                                                  hardening=hardening))  # fmt: skip
    res = NonlinearFEProblem(mesh, {0: plastic}, "mixed").run(_pull(0.01),
                                                              control=ArcLength())  # fmt: skip
    u, sigma = _curve(res)
    strain = u / LENGTH
    exact = np.where(strain <= 1.0 / E, E * strain,
                     1.0 + E * hardening / (E + hardening) * (strain - 1.0 / E))  # fmt: skip
    assert np.abs(sigma - exact).max() < 1e-5
    lam = res.info["load_factor"]
    assert np.all(np.diff(lam) > 0) and lam[-1] >= 1.0 and res.info["ended"] == "end of the path"
    assert res.info["control"] == "arc length"


def test_the_arc_length_in_finite_strains():
    """With the volume changes averaged over the elements (B-bar) and in finite strains, the
    arc length finds the curve of the prescribed strain, that of a metal which keeps its
    volume, ``σ(p) exp(-ε)``; the monitor reads the state of each step."""
    law = Plasticity(yield_stress=1.0, isotropic=((1.0, 8.0),))
    metal = Material(young=E, poisson=NU, plasticity=law)
    plastic = []

    def follow(state) -> bool:
        plastic.append(float(state.state[:, STATE_P].max()))
        return False

    problem = NonlinearFEProblem(_bar(4, order=2), {0: metal}, "mixed", kinematics="finite",
                                 integration="bbar")  # fmt: skip
    res = problem.run(_pull(0.18, 10), control=ArcLength(), monitor=follow)
    strain, sigma = np.log1p(res.strain[1:, 0]), _curve(res)[1][1:]
    p = strain - sigma * np.exp(strain) / E
    assert np.array(plastic) == pytest.approx(p, abs=2e-3) and res.info["load_factor"][-1] >= 1
    assert sigma == pytest.approx((2 - np.exp(-8 * p)) * np.exp(-strain), rel=5e-3)


def test_a_bar_that_snaps_back():
    """A bar whose weak section breaks under a nonlocal damage: under its prescribed strain
    it breaks at once past the peak (the elastic rest of the bar gives back more than the
    section opens), its damage running on without settling; along its arc length the path
    goes past the peak and back in displacement (a snap-back) to a tenth of the peak's
    stress, its damage settled and its plastic strain growing at every step (the damaged bar
    has another branch, its elastic unloading, that goes to no stress without breaking).

    Rounding chooses the last steps, and with them the machine: 48 bars whose nodes are moved
    by 1e-12 end at 3 to 10 % of the peak in 11 to 21 steps, for a work of 9.47 to 9.60e-4.
    The damage of the last step alone may not settle, in 2 bars of 72 (theory §351, its limits).
    The point that has strained the most may rest over a step while the others go on, so the
    growth is that of the point that grows the most: for the same motion, 1.4 % of that of the
    step before or more in these bars, 0.06 % in a step of the elastic unloading."""
    pulled = _broken(40, 0.4)
    pulled.microdamage_options(passes=30)
    res = pulled.run(_pull(0.00375, 5))
    u, sigma = _curve(res)
    assert sigma[2] > 1.2 and sigma[-1] < 0.05 and res.info["nonlocal_unsettled"] > 0
    states = [(0.0, 0.0)]

    def monitor(state):
        states.append((state.state[:, STATE_P].copy(), state.q.copy()))
        return False

    res = _broken(40, 0.4).run(_pull(0.03, 40), control=ArcLength(floor=0.05), monitor=monitor)
    u, sigma = _curve(res)
    top = int(np.argmax(sigma))
    assert 1.2 < sigma[top] < 1.35 and res.info["nonlocal_passes"] > len(u)
    assert u[top:].min() < 0.8 * u[top]  # back in displacement
    assert sigma[-1] < 0.2 * sigma[top] and res.info["nonlocal_unsettled"] <= 1  # the last step
    assert states[-1][0].max() > 0.9  # broken
    grown = [np.max(b[0] - a[0]) / np.linalg.norm(b[1] - a[1]) for a, b in pairwise(states)]
    assert all(after > 5e-3 * before for before, after in pairwise(grown[top - 1 :]))
    work = np.trapezoid(sigma * (2 * HALF) ** 2, u)
    assert work == pytest.approx(9.55e-4, rel=0.03)


@pytest.mark.slow
def test_the_nonlocal_damage_is_objective():
    """The work to break the bar is that of a band whose width the length sets, whatever
    the elements: within 10 % on meshes of 40 and 80 elements along it. A local damage is
    not compared: rounding chooses the order in which the points of its uniform weak
    section break, and with it the work (a change of the nodes of 1e-12 moves it; on 40
    elements 1.8e-4 here and 2.8e-4 on another machine, theory §351)."""
    works = []
    for cells in (40, 80):
        res = _broken(cells, 0.4).run(_pull(0.03, 40), control=ArcLength(floor=0.05))
        u, sigma = _curve(res)
        works.append(np.trapezoid(sigma * (2 * HALF) ** 2, u))
    assert abs(works[1] / works[0] - 1.0) < 0.10


def test_the_field_of_a_uniform_damage():
    """The field of the nonlocal damage, ``chi - l^2 lap chi = D`` with no flux through the
    boundaries, is a uniform damage itself; a solver of a crystal's microdamage and a
    nonlocal damage at once refuses them."""
    mesh = _bar(6)
    damage = DuctileDamage("lemaitre", S=1e-3, length=0.5)
    material = Material(young=E, poisson=NU, plasticity=Plasticity(yield_stress=1.0),
                        damage=damage)  # fmt: skip
    problem = NonlinearFEProblem(mesh, {0: material}, "mixed")
    field = _NonlocalDamage(problem)
    ((length, _, points, column, source),) = field.parts
    width = column + 3
    old, new = np.zeros((problem.kind.size, width)), np.zeros((problem.kind.size, width))
    new[points, source] = 0.3
    change = field.settle(old, new, np.ones(problem.kind.size))
    assert length == 0.5 and change == pytest.approx(0.3, abs=1e-9)
    assert np.allclose(old[points, column], 0.3, atol=1e-9)
    assert np.allclose(new[points, column], 0.3, atol=1e-9)
    with pytest.raises(ValueError, match="arc length: a path of one segment"):
        problem.run({"times": [0, 1, 2], "strain": {"11": [0.01, 0.0], "22": 0, "33": 0,
                                                    "23": 0, "31": 0, "12": 0}},
                    control=ArcLength())  # fmt: skip
    with pytest.raises(ValueError, match="no fields"):
        problem.run(_pull(0.01), fields=True, control=ArcLength())
    with pytest.raises(ValueError, match="arc length"):
        ArcLength(smallest=2.0)


@pytest.mark.slow
def test_the_shifted_solves_of_an_indefinite_tangent():
    """Past the peak of the bar that snaps back, the tangent is indefinite (the mode of the
    snap) and the conjugate gradients of multigrid fail: the iterations of the arc length
    solve ``K + μ diag(K)`` instead (a damped Newton iteration), and reach the
    equilibria of the direct solver: the same peak, the same work to bring the bar down to
    a fifth of it. Not to the last step: rounding chooses where a path ends
    (:func:`test_a_bar_that_snaps_back`), and that alone moves the work by up to 1.4 %."""
    curves = {}
    for solver in ("direct", "amg"):
        base = _broken(40, 0.4)
        problem = NonlinearFEProblem(base.mesh, base.materials, "mixed", solver=solver)
        res = problem.run(_pull(0.03, 40), control=ArcLength(floor=0.05))
        u, sigma = _curve(res)
        top = int(np.argmax(sigma))
        low = 0.2 * sigma[top]
        assert sigma[-1] < low
        end = top + int(np.argmax(sigma[top:] < low))  # the first step below: cut there
        u[end] = np.interp(low, sigma[[end, end - 1]], u[[end, end - 1]])
        sigma[end] = low
        work = np.trapezoid(sigma[: end + 1] * (2 * HALF) ** 2, u[: end + 1])
        curves[solver] = (sigma[top], work, res.info["shift"])
    (peak, work, _), (peak_i, work_i, shift) = curves["direct"], curves["amg"]
    assert peak_i == pytest.approx(peak, rel=1e-4) and work_i == pytest.approx(work, rel=0.01)
    assert shift > 0.0
