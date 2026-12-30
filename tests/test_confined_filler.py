"""Nearly incompressible fillers in finite strains (theory notes, §433): the pressures of
the elements as unknowns of the iteration, the bulk modulus of the library, the warning of
a phase squeezed."""

import logging

import numpy as np
import pytest

from helpers import box_mesh
from morphogen import library
from morphogen.homogenization import Material, NonlinearFEProblem
from morphogen.homogenization import dilatation as dil
from morphogen.homogenization.laws import Hyperelasticity
from morphogen.homogenization.materials import bulk_shear

HARD = Material(young=100.0, poisson=0.3)


def rubber(bulk, shear=0.44):
    return Material(hyperelasticity=Hyperelasticity("neo_hookean", {"mu": shear}, bulk=bulk))


def cell(inside, outside):
    """A cubic inclusion in a periodic cell, on irregular 10-node elements."""
    mesh = box_mesh((3, 3, 3), upper=(1.0, 1.0, 1.0), order=2, perturb=0.1,
                    phase=lambda c: (np.abs(c - 0.5).max(axis=1) < 0.34).astype(int))  # fmt: skip
    return mesh, {0: outside, 1: inside}


def pressed(mesh, materials, strain=-0.2, **options):
    problem = NonlinearFEProblem(mesh, materials, "periodic", kinematics="finite",
                                 integration="bbar", newton_tol=1e-8, solver="direct",
                                 **options)  # fmt: skip
    return problem.run({"times": [0, 1], "increments": 4, "strain": {"33": strain}})


@pytest.mark.parametrize("filler", ["inside", "outside"])
def test_the_pressures_as_unknowns_change_the_iteration_not_the_solution(filler):
    """At the ratio K/G of a silicone (2,700), the same solution in a quarter of the
    iterations at most, without a step divided; at a ratio of 45, the same iterations."""
    for bulk, faster in ((1180.0, True), (20.0, False)):
        soft = rubber(bulk)
        pair = (soft, HARD) if filler == "inside" else (HARD, soft)
        mixed = pressed(*cell(*pair))
        plain = pressed(*cell(*pair), mixed=False)
        assert np.allclose(mixed.stress[-1], plain.stress[-1], atol=1e-7 * np.ptp(plain.stress))
        assert np.allclose(mixed.strain[-1], plain.strain[-1], atol=1e-8)
        assert mixed.info["cuts"] == 0 and mixed.iterations.max() <= 4
        if faster:
            assert plain.info["cuts"] > 0
            assert mixed.iterations.sum() < 0.5 * plain.iterations.sum()
        else:
            assert abs(int(mixed.iterations.sum()) - int(plain.iterations.sum())) <= 2


def test_a_filler_shut_in_takes_the_pressure_of_its_bulk_modulus():
    """A rubber alone, its sides held: ``J = 1 + H``, uniform, and the Cauchy stress of
    the neo-Hookean solid ``K (J - 1) + 2/3 mu (F² - 1) / J^(5/3)``."""
    mesh, _ = cell(HARD, HARD)
    k, mu, h = 1180.0, 0.44, -0.03
    held = {"times": [0, 1], "increments": 2,
            "strain": {"33": h, "11": 0, "22": 0, "23": 0, "31": 0, "12": 0}}  # fmt: skip
    problem = NonlinearFEProblem(mesh, {0: rubber(k), 1: rubber(k)}, "periodic", newton_tol=1e-9,
                                 kinematics="finite", integration="bbar")  # fmt: skip
    res = problem.run(held)
    j = 1.0 + h
    axial = k * (j - 1.0) + 2.0 / 3.0 * mu * (j**2 - 1.0) / j ** (5.0 / 3.0)
    assert res.cauchy[-1, 2] == pytest.approx(axial, rel=1e-9)
    assert res.phases[1]["volume_ratio"][-1] == pytest.approx(j, rel=1e-10)


def test_the_kernels_of_the_pressures():
    """The tangent of the stresses of a pressure of each element is their derivative, and
    their trace that of the pressure."""
    rng = np.random.default_rng(3)
    ng, count = 4, 5
    base = 0.15 * rng.uniform(-1, 1, (ng * count, 9))
    excess = rng.uniform(-3, 3, count)
    moduli = np.zeros((ng * count, 9, 9))
    dil.pressure_moduli(excess, ng, base, moduli)
    step, direction = 1e-6, rng.uniform(-1, 1, base.shape)
    out = [np.zeros_like(base) for _ in range(2)]
    for sign, array in zip((1, -1), out, strict=True):
        dil.pressure_stresses(excess, ng, base + sign * step * direction, array)
    slope = (out[0] - out[1]) / (2 * step)
    assert np.allclose(np.einsum("nij,nj->ni", moduli, direction), slope, atol=1e-7)
    stress = np.zeros_like(base)
    dil.pressure_stresses(np.full(count, 2.5), ng, base, stress)
    f = base.reshape(-1, 3, 3) + np.eye(3)
    assert np.allclose(np.einsum("nij,nij->n", stress.reshape(-1, 3, 3), f), 7.5)


def test_the_changes_of_the_pressures():
    """The first-order change of the mean pressure of each element, from the vectors of the
    tangent, is the derivative of that of its stresses (a law ``P = A : H``)."""
    rng = np.random.default_rng(4)
    ng, count = 4, 5
    n = ng * count
    wts = rng.uniform(0.5, 1.0, n)
    grads, change = 0.1 * rng.uniform(-1, 1, (n, 9)), rng.uniform(-1, 1, (n, 9))
    a = rng.uniform(-1, 1, (9, 9))
    a = a + a.T

    def state(h):
        """The mean pressures of the elements, the gradients and the stresses of the law."""
        bar, base, kept = h.copy(), np.zeros((n, 9)), np.zeros((n, 9))
        dil.mean_gradients(bar, wts, ng, base, False)
        stress = bar @ a
        dil.conjugate_piola(stress, wts, ng, base, kept, False)
        out = np.zeros(count)
        dil.element_pressures(kept, wts, ng, base, out)
        return out, base, kept

    _, base, kept = state(grads)
    tangent = np.broadcast_to(a, (n, 9, 9)).copy()
    moduli, vl, vr = np.zeros((n, 9, 9)), np.zeros((n, 9)), np.zeros((n, 9))
    kappa, fvec = np.zeros(n), np.zeros((n, 9))
    dil.bar_moduli_finite(tangent, wts, ng, base, kept, moduli, vl, vr, kappa, fvec, False)
    found = np.zeros(count)
    dil.pressure_changes(change, wts, ng, vr, kappa, fvec, found)
    step = 1e-6
    slope = (state(grads + step * change)[0] - state(grads - step * change)[0]) / (2 * step)
    assert np.allclose(found, slope, atol=1e-7 * np.abs(slope).max())


def test_the_bulk_modulus_of_the_library():
    """That of the speed of the waves in the elastomer, ``rho c²`` (Adams et al. 2026)."""
    pdms = library.material("pdms_sylgard_184")
    bulk, shear = bulk_shear(pdms.young, pdms.poisson)
    pascal = 1.0 if bulk > 1e8 else 1e6
    assert bulk * pascal == pytest.approx(1030.0 * 1072.0**2, rel=0.01)
    assert 3.0 * shear * pascal == pytest.approx(1.32e6, rel=1e-3)
    assert pdms.poisson == pytest.approx(0.49981, abs=1e-5)


def test_a_phase_squeezed_is_told(caplog):
    mesh, materials = cell(rubber(20.0), HARD)
    with caplog.at_level(logging.WARNING):
        res = pressed(mesh, materials)
    told = [r.getMessage() for r in caplog.records if "mean volume" in r.getMessage()]
    share = 100.0 * (res.phases[1]["volume_ratio"][-1] - 1.0)
    assert len(told) == 1 and f"phase 1: its mean volume has changed by {share:+.1f} %" in told[0]
    assert share < -10.0 and "its bulk modulus, 20 " in told[0]
    caplog.clear()
    foam = Material(young=1.0, poisson=0.3)
    with caplog.at_level(logging.WARNING):
        pressed(*cell(rubber(1180.0), HARD))
        pressed(*cell(foam, HARD))
    assert not [r for r in caplog.records if "mean volume" in r.getMessage()]


def test_the_opening_of_cracks_is_not_a_squeezed_phase():
    """A phase that breaks gains volume by its cracks: only its loss is told."""
    from morphogen.homogenization.fe import squeezed

    open_, shut = {1: np.array([1.0, 1.6])}, {1: np.array([1.0, 0.9, 1.6])}
    solid = {1: rubber(20.0)}
    assert len(squeezed(solid, open_, [0.0, 1.0])) == 1
    assert squeezed(solid, open_, [0.0, 1.0], breaks=True) == []
    told = squeezed(solid, shut, [0.0, 1.0, 2.0], breaks=True)
    assert len(told) == 1 and "-10.0 % at t = 1:" in told[0]
