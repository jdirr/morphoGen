"""The buckling of beams from one cell (§519) against the closed forms of Euler, Engesser,
Timoshenko (lateral buckling) and Greenhill, against the buckling of plates, and against the
finite column of the structural solver."""

import math

import numpy as np
import pytest

from morphogen.homogenization.beam_buckling import beam_buckling, end_factor
from morphogen.homogenization.materials import Material
from morphogen.mesh.triangles import TriMesh, rectangle_mesh

YOUNG, POISSON = 1000.0, 0.3
SOLID = {0: Material(young=YOUNG, poisson=POISSON)}


def bar(b, h, n, length, layers):
    return rectangle_mesh((-b / 2, -h / 2), (b / 2, h / 2), n).extruded(
        thickness=length, z0=0.0, layers=layers
    )


def box_section(b, t, n):
    """A square tube of mean side ``b`` and thickness ``t``, ``n`` squares along each wall."""
    a, o = 0.5 * (b - t), 0.5 * (b + t)
    x = np.r_[-o, np.linspace(-a, a, n + 1), o]
    size = len(x)
    nodes = np.array([(u, v) for u in x for v in x])
    tri = []
    for i in range(size - 1):
        for j in range(size - 1):
            if 0 < i < size - 2 and 0 < j < size - 2:
                continue
            p = [i * size + j, (i + 1) * size + j, (i + 1) * size + j + 1, i * size + j + 1]
            tri += [[p[0], p[1], p[2]], [p[0], p[2], p[3]]]
    used, tri = np.unique(np.array(tri), return_inverse=True)
    return TriMesh(nodes[used], tri.reshape(-1, 3), np.zeros(tri.size // 3, dtype=int),
                   np.array([-o, -o]), np.array([o, o]))  # fmt: skip


def test_a_square_column_is_euler_s_then_engesser_s():
    res = beam_buckling(bar(1.0, 1.0, (2, 2), 0.5, 1), SOLID, half_waves=[2.0, 10.0, 40.0],
                        axis=2, modes=3)  # fmt: skip
    euler = math.pi**2 * YOUNG / 12.0 / res.half_waves**2
    assert res.homogenized(shear=False) == pytest.approx(euler, rel=1e-6)
    engesser = res.homogenized()
    assert engesser == pytest.approx(1.0 / (1.0 / euler + 1.0 / res.stiffness[1, 1]), rel=1e-4)
    # of the order of the strain before it bends apart: 4e-4 at 40, 7e-3 at 10
    assert res.factors[2, 0] == pytest.approx(engesser[2], rel=6e-4)
    assert res.factors[1, 0] == pytest.approx(engesser[1], rel=1e-2)
    # in a wave of two sides Euler's load is 60 % too high
    assert res.factors[0, 0] == pytest.approx(engesser[0], rel=0.06)
    assert set(res.kinds[:, :2].ravel()) == {"bending"}
    assert set(res.kinds[:, 2]) == {"torsion"} and res.shares.min() > 0.99
    # a square column twists at G J A / I_p
    twist = res.stiffness[3, 3] / (1.0 / 6.0)
    assert res.factors[2, 2] == pytest.approx(twist, rel=5e-3)


def test_heights_and_ends():
    res = beam_buckling(bar(1.0, 1.0, (2, 2), 0.5, 1), SOLID, half_waves=[5.0, 10.0, 20.0, 40.0],
                        axis=2, modes=2)  # fmt: skip
    assert res.critical(20.0) == pytest.approx(res.factors[1, 0], rel=1e-9)
    assert res.critical(10.0, "pinned") == pytest.approx(res.factors[1, 0], rel=1e-9)
    assert res.critical(20.0, "free") == pytest.approx(res.factors[3, 0], rel=1e-9)
    assert res.critical(10.0, 1.0) == res.critical(10.0, "pinned")
    assert res.gives_way(30.0) == "bending" and res.walls() == math.inf
    assert res.heights() == pytest.approx((10.0, 80.0))
    # the height where the load crosses a given one, between 10 and 20: on Engesser's curve
    load = float(res.homogenized(15.0)[0])
    assert res.crossing(load, "pinned") == pytest.approx(15.0, rel=6e-3)
    assert res.crossing(load) == pytest.approx(2.0 * res.crossing(load, "pinned"), rel=1e-12)
    assert res.crossing(0.1) == math.inf and res.crossing(1e4) == 0.0
    out = res.summary(20.0)
    assert out["gives_way"] == "bending" and out["euler"] > out["engesser"] > out["critical"]
    with pytest.raises(ValueError, match="longer than the longest"):
        res.critical(100.0)
    with pytest.raises(ValueError, match="shorter than the shortest"):
        res.critical(5.0)
    with pytest.raises(ValueError, match="ends"):
        end_factor("glued")
    with pytest.raises(ValueError, match="kind"):
        res.branch("sideways")
    res.plot(limit=5.0)


def test_a_strip_bent_in_its_plane_buckles_sideways():
    """M = (π / h) sqrt(EI GJ), Michell and Prandtl (the curvature before it buckles left out, as in
    every linear buckling)."""
    res = beam_buckling(bar(0.2, 2.0, (1, 8), 0.5, 2), SOLID, [0.0, 0.0, 1.0, 0.0],
                        half_waves=[20.0, 40.0], axis=2, modes=2)  # fmt: skip
    gj, ei = res.stiffness[3, 3], min(res.stiffness[4, 4], res.stiffness[5, 5])
    assert res.factors[:, 0] == pytest.approx(math.pi / res.half_waves * math.sqrt(ei * gj),
                                              rel=3e-3)  # fmt: skip
    with pytest.raises(ValueError, match="axial compression"):
        res.homogenized()


def test_a_shaft_under_a_torque_winds():
    """T = k EI, a helix of wave number k (Greenhill: 2π EI / H between hinges, a whole turn)."""
    res = beam_buckling(bar(1.0, 1.0, (2, 2), 0.5, 1), SOLID, [0.0, 1.0, 0.0, 0.0],
                        half_waves=[20.0, 40.0], axis=2, modes=1)  # fmt: skip
    assert res.factors[:, 0] == pytest.approx(math.pi / res.half_waves * res.stiffness[4, 4],
                                              rel=1e-3)  # fmt: skip


def test_the_walls_of_a_square_tube_are_plates():
    """Each wall a plate hinged along its edges, in square folds, at the stress 4 π² E / (12 (1 -
    ν²)) (t / b)²."""
    t = 0.04
    plate = 4.0 * math.pi**2 * YOUNG / (12.0 * (1.0 - POISSON**2)) * t**2
    cell = box_section(1.0, t, 8).extruded(thickness=0.5, z0=0.0, layers=4)
    res = beam_buckling(cell, SOLID, half_waves=[0.8, 1.0, 1.25], axis=2, modes=1)
    stress = res.walls() / (4.0 * t)
    assert stress == pytest.approx(plate, rel=0.05) and stress > plate
    assert np.argmin(res.factors[:, 0]) == 1  # square folds
    assert set(res.kinds.ravel()) == {"local"} and res.gives_way(2.0) == "local"


def test_the_folds_of_the_walls_do_not_depend_on_the_cell():
    """Cells of half a fold, of a fold and of two (whose folds are then those of k = 0, found at
    the longest waves): the same load of the walls."""
    section = box_section(1.0, 0.04, 4)
    walls = []
    for length, waves in ((0.5, [1.0, 20.0]), (1.0, [1.0]), (2.0, [200.0])):
        cell = section.extruded(thickness=length, z0=0.0, layers=int(4 * length))
        res = beam_buckling(cell, SOLID, half_waves=waves, axis=2, modes=6)
        walls.append(res.walls())
        if length == 2.0:  # a column of any height folds there, a tall one bends first
            assert res.critical(400.0, kind="local") == walls[-1] > res.critical(400.0)
    assert walls[1] == pytest.approx(walls[0], rel=1e-3)
    assert walls[2] == pytest.approx(walls[0], rel=2e-3)


def test_the_finite_column_of_the_structural_solver(tmp_path):
    """A stocky column held at both ends, whole: the load of its cell in waves of half its height
    (the linear buckling of both, the ends of one unable to swell)."""
    pytest.importorskip("gmsh")
    from morphogen.io.cad import mesh_cad, shape_step
    from morphogen.structures import (
        EffectiveMaterial,
        StructuralProblem,
        buckling_factors,
        displacement,
        fixed,
    )

    height = 8.0
    path = tmp_path / "column.step"
    shape_step(path, {"box": {"size": [1.0, 1.5, height]}})
    solid = EffectiveMaterial.isotropic(YOUNG, POISSON, density=1.0)
    guided = [fixed({"plane": {"z": "min"}}),
              displacement({"plane": {"z": "max"}}, {"x": 0.0, "y": 0.0, "z": -1e-3})]  # fmt: skip
    problem = StructuralProblem(mesh_cad(path, size=0.5, order=2), solid, guided)
    borne = problem.solve(local=False).reactions[problem.conditions[0].label][2]
    whole = borne * buckling_factors(problem, 1).critical
    cell = beam_buckling(bar(1.0, 1.5, (2, 3), 0.5, 1), SOLID, half_waves=[4.0], axis=2, modes=1)
    assert cell.critical(height) == pytest.approx(whole, rel=0.02)
    assert cell.homogenized(shear=False)[0] > 1.15 * whole


def test_what_a_beam_needs():
    mesh = bar(1.0, 1.0, (2, 2), 0.5, 1)
    with pytest.raises(ValueError, match="half_waves"):
        beam_buckling(mesh, SOLID, half_waves=[0.3], axis=2)
    with pytest.raises(ValueError, match="homogenized"):
        beam_buckling(mesh, SOLID, half_waves=[1.0, 500.0], axis=2)
    with pytest.raises(ValueError, match="resultants"):
        beam_buckling(mesh, SOLID, [1.0, 0.0], axis=2)
    with pytest.raises(ValueError, match="hollow"):
        beam_buckling(mesh, SOLID, half_waves=[1.0], axis=2, symmetry=4)
    hollow = box_section(1.0, 0.1, 3).extruded(thickness=0.5, z0=0.0)
    with pytest.raises(ValueError, match="do not repeat 3 times"):
        beam_buckling(hollow, SOLID, half_waves=[1.0], axis=2, symmetry=3)
    # its squares are all cut along the same diagonal: the nodes turn with the walls, not the mesh
    with pytest.raises(ValueError, match="elements"):
        beam_buckling(hollow, SOLID, half_waves=[1.0], axis=2, symmetry=4)
    with pytest.raises(TypeError, match="TetMesh"):
        beam_buckling("bar", SOLID)
