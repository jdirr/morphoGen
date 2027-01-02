"""Loads and masses away from the faces that bear them (morphogen.structures.connections), on meshes
made without gmsh: each acts at its own point, a part gives way under them as with a stiff arm in
their place, and the files of the other codes name each one."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.linalg
from scipy.spatial.transform import Rotation

from helpers import brick_part
from morphogen.structures import (
    EffectiveMaterial,
    StructuralProblem,
    buckling_factors,
    displacement,
    fixed,
    force,
    gravity,
    mass,
    natural_modes,
    pressure,
)
from morphogen.structures.buckling import _turnings, geometric_stiffness
from morphogen.structures.connections import connect
from morphogen.structures.exports import write_calculix, write_code_aster
from morphogen.structures.problem import mass_matrix

YOUNG, DENSITY = 70e3, 2.7e-9
ALUMINIUM = EffectiveMaterial.isotropic(YOUNG, 0.3, density=DENSITY)
FOOT, END = {"plane": {"z": "min"}}, {"plane": {"z": "max"}}


def test_loads_that_share_a_name_act_each_at_its_point():
    """Loads without a name, given one after the other to one problem or both at once: what each
    gives in a problem of its own."""
    column = brick_part((1.0, 1.5, 12.0), (1, 2, 6))
    near, far = (force(END, [0, 0, -10.0], at=[0.5, 0.75, 12.0 + rise]) for rise in (-3.0, 6.0))
    side = force({"plane": {"y": "max"}}, [1.0, 0, 0], at=[0.5, 4.0, 6.0])

    def alone(*loads):
        return StructuralProblem(column, ALUMINIUM, [fixed(FOOT), *loads])

    one = alone()
    for load in (near, far, side):
        np.testing.assert_allclose(one.condition_loads(load), alone(load).condition_loads(load),
                                   atol=1e-12)  # fmt: skip
    told = []
    for loads in ([near], [far], [near, far]):
        told.append(buckling_factors(one, 1, loads=loads).critical)
        exact = buckling_factors(alone(*loads), 1).critical
        assert told[-1] == pytest.approx(exact, rel=1e-7)
    assert told[1] < 0.7 * told[0]  # (the points differ enough to tell them apart)


def test_the_turning_of_a_point_joined_to_any_faces():
    """Faces turned as a rigid body by small rotations: the work of a force at the point, its
    linear connection and the term of the buckling together, is that of the exact rotation to the
    second order."""
    rng = np.random.default_rng(1)
    at = np.array([[1 / 6, 1 / 6], [2 / 3, 1 / 6], [1 / 6, 2 / 3]])
    shapes = np.column_stack([1.0 - at.sum(axis=1), at])
    for case in range(20):
        nodes = rng.normal(size=(30, 3)) * rng.uniform(0.1, 3.0, 3) + 5.0 * rng.normal(size=3)
        if case % 2:  # all the faces in one plane
            nodes[:, 2] = 1.0
            nodes = nodes @ Rotation.random(random_state=case).as_matrix()
        faces = np.array([rng.choice(30, 3, replace=False) for _ in range(12)])
        a, b, c = (nodes[faces[:, k]] for k in range(3))
        areas = np.repeat(np.linalg.norm(np.cross(b - a, c - a), axis=1)[:, None] / 6, 3, axis=1)
        point, load = 10.0 * rng.normal(size=3), rng.normal(size=3)
        link = connect(nodes, faces, shapes, areas, point)
        problem = SimpleNamespace(connection=lambda c, link=link: link, carried=lambda: [])
        ((_, s),) = _turnings(problem, [SimpleNamespace(kind="force", at=1, value=load)])
        turn, arm = 1e-3 * rng.normal(size=3), point - link.centre
        missed = 0.0
        for v in (turn, -turn):  # (the odd orders go)
            by = Rotation.from_rotvec(v).as_matrix() - np.eye(3)
            missed += 0.5 * load @ (link.motion((nodes - link.centre) @ by.T) - by @ arm)
        scale = np.linalg.norm(load) * np.linalg.norm(arm) * (turn @ turn)
        assert 0.5 * turn @ s @ turn == pytest.approx(missed, abs=1e-4 * scale)


@pytest.mark.parametrize("arm", [10.0, 40.0])
def test_a_plate_gives_way_sideways_under_a_load_beyond_its_end(arm):
    """A strip clamped at its foot, a force in its plane and across its axis, beyond its end:
    lateral buckling, as with the same elements and a stiff block in the place of the arm. A mass
    there under gravity does the same."""
    deep, thick, long = 6.0, 1.0, 40.0
    soft = EffectiveMaterial.isotropic(1000.0, 0.0, density=1e-9)
    stiff = EffectiveMaterial.isotropic(1e6, 0.0, density=1e-9)
    strip = brick_part((deep, thick, long), (3, 1, 10))
    at = [deep / 2, thick / 2, long + arm]
    longer = brick_part((deep, thick, long + arm), (3, 1, 10 + int(arm / 4)),
                        phase=lambda c: c[:, 2] > long)  # fmt: skip
    block = StructuralProblem(longer, [soft, stiff], [fixed(FOOT), force(END, [1.0, 0, 0])])
    exact = np.abs(buckling_factors(block, 2).factors).min()
    for loads in ([force(END, [1.0, 0, 0], at=at)], [mass(END, 1e-3, at), gravity([1e3, 0, 0])]):
        problem = StructuralProblem(strip, soft, [fixed(FOOT), *loads])
        found = np.abs(buckling_factors(problem, 2).factors).min()
        assert found == pytest.approx(exact, rel=2e-2)


@pytest.mark.parametrize("size, cells, weight", [((5, 5, 150), (1, 1, 7), 1e-5),
                                                 ((3, 3, 300), (1, 1, 40), 1e-6),
                                                 ((60, 1, 30), (6, 1, 4), 1e-5)])  # fmt: skip
def test_the_modes_of_slender_parts_that_carry_a_mass(size, cells, weight):
    """Against the dense eigenvalue problem of the same matrices."""
    part = brick_part(size, cells)
    at = [size[0] / 2, size[1] / 2 + 20, size[2]]
    problem = StructuralProblem(part, ALUMINIUM, [fixed(FOOT), mass(END, weight, at)])
    free = np.flatnonzero(np.isnan(problem.prescribed()[0]))
    k = problem.stiffness()[free][:, free].toarray()
    m = np.kron(mass_matrix(part.mesh, DENSITY).toarray(), np.eye(3))
    (_, link), = problem.carried()  # fmt: skip
    joined = np.zeros((3, problem.n_dofs))
    joined[:, (3 * link.nodes[:, None] + np.arange(3)).ravel()] = np.hstack(list(link.matrix))
    m = (m + weight * joined.T @ joined)[np.ix_(free, free)]
    exact = np.sqrt(scipy.linalg.eigh(k, m, eigvals_only=True, subset_by_index=[0, 3]))
    found = natural_modes(problem, 4)
    np.testing.assert_allclose(2 * np.pi * found.frequencies, exact, rtol=1e-6)
    assert found.info["iterations"] < 15


def test_the_error_told_by_the_solver_cg():
    """``cg`` has no preconditioner good enough for the error of a mode: another one serves, also
    where the solver of the static analysis is handed over."""
    part = brick_part((1.0, 1.5, 24.0), (1, 1, 12))
    problem = StructuralProblem(part, ALUMINIUM, [fixed(FOOT), force(END, [0, 0, -1.0])])
    free = np.flatnonzero(np.isnan(problem.prescribed()[0]))
    handed = problem._solver(problem.stiffness()[free][:, free], free, "cg", 1e-9)
    modes = natural_modes(problem, 2, solver="direct").frequencies
    factors = buckling_factors(problem, 1, solver="direct").factors
    for given in ({"solver": "cg"}, {"factor": handed}, {"solver": "cg", "factor": handed}):
        found = natural_modes(problem, 2, **given).frequencies
        np.testing.assert_allclose(found, modes, rtol=1e-6)
        found = buckling_factors(problem, 1, **given).factors
        np.testing.assert_allclose(found, factors, rtol=1e-6)


