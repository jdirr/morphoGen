"""The yield of textured polycrystals (:mod:`morphogen.homogenization.polycrystal_yield`) and
the resistances of the slip systems by the size of the grains along their directions
(:class:`morphogen.homogenization.crystal.HallPetch`)."""

import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation

from morphogen.homogenization import CrystalPlasticity, Material, NonlinearFFTProblem
from morphogen.homogenization.crystal import HallPetch, mean_chords, slip_systems
from morphogen.homogenization.materials import material_table
from morphogen.homogenization.nonlinear import CP_KIND, behaviour_table
from morphogen.homogenization.polycrystal_yield import (
    _BASIS,
    _schmid,
    sachs_yield,
    slip_resistances,
    taylor_factors,
    taylor_yield,
)
from morphogen.image import VoxelImage
from morphogen.io.mfront import mfront_source
from morphogen.orientations import euler_to_matrix, matrix_to_euler

CUBE = np.eye(3)[None]


def test_mean_chord_is_the_volume_over_the_projected_area():
    """Chords of an ellipsoid along a direction drawn at random over its projection."""
    axes, rng = np.array([1.0, 2.0, 5.0]), np.random.default_rng(0)
    u = np.array([0.6, 0.0, 0.8])
    basis = np.linalg.svd(u[None])[2][1:]
    points = rng.uniform(-6, 6, (400_000, 2)) @ basis
    # |(p + t u) / a| = 1: the two roots are 2 sqrt(b^2 - a c) / a apart
    a, b, c = (u / axes) @ (u / axes), (points / axes) @ (u / axes), (points / axes) ** 2
    room = b**2 - a * (c.sum(axis=1) - 1)
    chords = 2 * np.sqrt(room[room > 0]) / a
    assert chords.mean() == pytest.approx(mean_chords(axes, u), rel=0.01)
    assert mean_chords([3.0] * 3, u) == pytest.approx(4.0)  # 4 r / 3
    with pytest.raises(ValueError):
        mean_chords([1.0, 0.0, 1.0], u)


@pytest.mark.parametrize(
    "direction, factor", [((0, 0, 1), 6**0.5), ((1, 1, 1), 1.5 * 6**0.5), ((1, 2, 3), None)]
)
def test_taylor_of_a_crystal_whose_shape_is_free_is_its_schmid_law(direction, factor):
    """One crystal with free lateral strains yields at the largest Schmid factor, whatever the
    resistances of its systems."""
    tau = np.random.default_rng(1).uniform(1, 2, 12) if factor is None else 1.0
    n = np.array(direction) / np.linalg.norm(direction)
    normals, slips = slip_systems("octahedral")
    schmid = (tau / np.maximum(np.abs((normals @ n) * (slips @ n)), 1e-12)).min()
    found = taylor_yield(CUBE, tau, direction)
    assert found == pytest.approx(schmid) == pytest.approx(sachs_yield(CUBE, tau, direction))
    if factor is not None:
        assert found == pytest.approx(factor)


def test_factors_without_texture():
    """The tension of a cubic polycrystal without texture: 3.067 by Taylor (Bishop & Hill
    1951), and by Sachs the mean of the inverse Schmid factors over the unit triangle ``0 <=
    u <= v <= w``, where one system has the largest, ``(w + v - u)(w + u) / sqrt 6``."""
    x, weight = np.polynomial.legendre.leggauss(40)
    x, weight = (x + 1) / 2, weight / 2
    v = x[:, None]  # over w, as u
    u = v * x[None]
    norm = 1 + u**2 + v**2
    solid = weight[:, None] * weight[None] * v / norm**1.5
    sachs = np.sum(solid * 6**0.5 * norm / ((1 + v - u) * (1 + u))) / solid.sum()
    g = Rotation.random(40_000, random_state=0).as_matrix()
    assert sachs_yield(g, 1.0, (0, 0, 1)) == pytest.approx(sachs, rel=1e-3)
    assert taylor_yield(g[:600], 1.0, (0, 0, 1)) == pytest.approx(3.067, abs=0.04)


def test_the_factor_of_each_grain():
    """The factors of a cube, of a crystal pulled along <111> and of one along <110>
    (√6, 3/2 √6 and 3/2 √6 under axisymmetric flow), those of a
    texture of random orientations (3.067), and the bound of the polycrystal, which the free
    contraction of :func:`taylor_yield` lowers."""
    n = np.array([0.0, 0.0, 1.0])
    turned = Rotation.align_vectors([[1, 1, 1]], [n])[0].as_matrix()  # crystal = g sample
    edge = Rotation.align_vectors([[0, 1, 1]], [n])[0].as_matrix()
    factors = taylor_factors(np.stack([np.eye(3), turned, edge]), n)
    assert factors == pytest.approx([6**0.5, 1.5 * 6**0.5, 1.5 * 6**0.5], rel=1e-6)
    g = Rotation.random(400, random_state=np.random.RandomState(0)).as_matrix()
    many = taylor_factors(g, (1.0, 2.0, 3.0))
    assert many.mean() == pytest.approx(3.067, abs=0.03)
    assert many.max() <= 1.5 * 6**0.5 + 1e-6  # <111> and <110> are the hardest
    # the dual, of Bishop & Hill: the work of the stress that no system resists
    m = _schmid(g[:5], "octahedral")
    along = np.array([1.0, 2.0, 3.0]) / 14**0.5
    rate = 1.5 * np.outer(along, along) - 0.5 * np.eye(3)
    for k, systems in enumerate(m):
        rows = np.einsum("sij,bij->sb", systems, _BASIS)
        found = linprog(-np.einsum("bij,ij->b", _BASIS, rate), A_ub=np.vstack([rows, -rows]),
                        b_ub=np.ones(2 * len(rows)), bounds=(None, None))  # fmt: skip
        assert -found.fun == pytest.approx(many[k], rel=1e-6)
    assert taylor_yield(g[:60], 1.0, n) <= taylor_factors(g[:60], n).mean() + 1e-9
    # what the sample is turned by turns the factors with it
    turn = Rotation.from_rotvec([0.3, -0.2, 0.5]).as_matrix()
    assert taylor_factors(g[:20] @ turn, turn.T @ n) == pytest.approx(taylor_factors(g[:20], n))


def test_taylor_is_the_bound_of_bishop_and_hill():
    """The dual: the largest stress along the direction of deviatoric stresses, one per grain,
    that no system resists, whose mean is a uniaxial stress."""
    g = Rotation.random(4, random_state=3).as_matrix()
    share = np.array([0.4, 0.3, 0.2, 0.1])
    tau = np.random.default_rng(3).uniform(1, 3, (4, 12))
    normals, slips = slip_systems("octahedral")
    # unknowns: the six components of the stress of each grain
    index = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    rows = np.zeros((48, 24))
    for k in range(4):
        m = np.einsum("si,sj->sij", slips @ g[k], normals @ g[k])
        m = m + m.swapaxes(1, 2)
        rows[12 * k : 12 * k + 12, 6 * k : 6 * k + 6] = np.stack(
            [m[:, i, j] * (0.5 if i == j else 1.0) for i, j in index], axis=1
        )
    mean = np.kron(share, np.eye(6))
    found = linprog(-mean[2], A_ub=np.vstack([rows, -rows]), b_ub=np.tile(tau.ravel(), 2),
                    A_eq=mean[[0, 1, 3, 4, 5]], b_eq=np.zeros(5), bounds=(None, None))  # fmt: skip
    assert taylor_yield(g, tau, (0, 0, 1), weights=share) == pytest.approx(-found.fun, rel=1e-6)
    assert sachs_yield(g, tau, (0, 0, 1), weights=share) <= -found.fun


def test_resistances_by_grain_shape_and_by_cells():
    """The slip directions of a cube along the axes of the sample see the chords of the columns
    at 45°, or across them; the cells follow the edge of the cube closest to the build
    direction."""
    slips = slip_systems("octahedral")[1]
    columns = HallPetch(6.0, (4.0, 4.0, 36.0))
    across = np.isclose(slips[:, 2], 0.0)
    found = slip_resistances(CUBE, 10.0, columns)[0]
    assert np.allclose(found[across], 10 + 6 / 2.0)
    tilted = 2**0.5 / (1 / 16 + 1 / 36**2) ** 0.5
    assert np.allclose(found[~across], 10 + 6 / tilted**0.5)
    # the crystal turned by 90° about y: its first axis along the build direction
    turned = euler_to_matrix(matrix_to_euler(np.array([[[0, 0, 1], [0, 1, 0], [-1, 0, 0.0]]])))
    cells = HallPetch(6.0, (4.0, 4.0, 36.0), cells=(0, 0, 1))
    assert np.allclose(cells.added(CUBE, slips), columns.added(CUBE, slips))
    assert np.allclose(cells.added(turned, slips)[0, np.isclose(slips[:, 0], 0)], 3.0)
    # grains of one size: Hall and Petch's law
    round_ = HallPetch(6.0, (9.0,) * 3)
    assert np.allclose(slip_resistances(turned, 1.0, round_), 3.0)
    assert np.allclose(slip_resistances(turned, 1.0), 1.0)


@pytest.mark.parametrize(
    "spec", [{"k": -1, "lengths": [1, 1, 1]}, {"k": 1, "lengths": [1, 0, 1]}, {"k": 1},
             {"k": 1, "lengths": [1, 1]}, {"k": 1, "lengths": [1, 1, 1], "cells": [0, 0, 0]},
             {"k": 1, "lengths": [1, 1, 1], "size": 2}]
)  # fmt: skip
def test_hall_petch_configuration(spec):
    with pytest.raises(ValueError, match="hall_petch"):
        CrystalPlasticity.from_config({"tau0": 1.0, "K": 1.0, "n": 5.0, "hall_petch": spec})


def _alloy(hall_petch=None, tau0=100.0):
    law = CrystalPlasticity.from_config(
        {"tau0": tau0, "K": 2.0, "n": 20.0, "hall_petch": hall_petch}
    )
    assert CrystalPlasticity.from_config(law.to_config()) == law
    return Material.from_config({"cubic": [240e3, 160e3, 120e3], "crystal_plasticity": law})


def test_each_grain_has_its_resistances_in_the_solvers():
    size = HallPetch(300.0, (4.0, 9.0, 36.0))
    euler = np.array([[10.0, 40.0, 70.0], [0.0, 0.0, 0.0], [120.0, 80.0, 20.0]])
    grains, phase = np.array([2, 0, 0, 2]), np.zeros(4, dtype=np.uint8)
    materials = {0: _alloy(size)}
    table = material_table(phase, materials, "elastic", grains=grains, orientations=euler)
    beh = behaviour_table(phase, materials, table)
    expected = slip_resistances(euler[grains], 100.0, size)
    assert np.allclose(beh.data[5][beh.pmat, :, 0], expected)
    assert np.allclose(beh.data[5][:, :, 1:CP_KIND], materials[0].crystal_plasticity
                       .params_array()[None, :, 1:])  # fmt: skip
    with pytest.raises(ValueError, match="hall_petch"):
        mfront_source(materials[0], "Grains")
    with pytest.raises(ValueError, match="slip systems alone"):
        CrystalPlasticity.from_config(
            {"tau0": 1.0, "K": 1.0, "n": 5.0, "families": ["octahedral"], "twins": ["twin111"],
             "hall_petch": size}
        )  # fmt: skip


def test_the_flow_of_a_crystal_and_of_grains_in_the_fft_solver():
    """A single crystal flows at its Schmid law with the resistances of its systems; two
    grains as one of the two when both have its orientation."""
    size = HallPetch(300.0, (4.0, 9.0, 36.0))
    euler = np.array([[30.0, 25.0, 40.0]])
    image = VoxelImage(np.zeros((2, 2, 2), dtype=np.uint8), spacing=(0.5,) * 3)
    path = {"times": [0, 10], "increments": 10, "strain": {"33": 0.01}}
    grains = np.arange(8).reshape(2, 2, 2) % 2
    found = NonlinearFFTProblem(image, {0: _alloy(size)}, grains=grains,
                                orientations=np.repeat(euler, 2, axis=0)).run(path)  # fmt: skip
    tau = slip_resistances(euler, 100.0, size)
    flow = sachs_yield(euler, tau, (0, 0, 1))
    viscous = 2.0 * (1e-3 * 2.3) ** (1 / 20) * 2.3  # K rate^(1/n) over the Schmid factor
    assert found.stress[-1, 2] == pytest.approx(flow + viscous, rel=0.005)
    assert flow > 1.1 * sachs_yield(euler, 100.0, (0, 0, 1))
