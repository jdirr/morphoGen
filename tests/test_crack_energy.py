"""The effective crack energy of a microstructure (morphogen.fracture.crack_energy, theory.md
§397).

Exact references: the layers at any angle (their flow is known up to one number), the
homogeneous anisotropic solids, the flat sections, the crack that follows a weak circular
interface; the conic optimum of small cells by an interior-point solver; the minimal cut of a
graph; and the published values of Schneider (2020) and of Ernesti & Schneider (2021, 2022).
"""

import importlib.util
import logging
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

from morphogen import Domain
from morphogen.config import ConfigError, load_config
from morphogen.fracture import (
    CrackEnergyProblem,
    Toughness,
    effective_crack_energy,
    graph_cut_energy,
)
from morphogen.fracture.crack_energy import _edges, crack_energy_options, crack_entry_names
from morphogen.homogenization import homogenize
from morphogen.homogenization.materials import Material
from morphogen.image import VoxelImage
from morphogen.models import get_model
from morphogen.orientations import euler_to_matrix, half_sphere, random_orientations
from morphogen.seeding import derive_seed


def layers(shape=(12, 1, 1), thick=4):
    """Layers normal to x: ``thick`` of the voxels of the phase 1."""
    data = np.zeros(shape, dtype=np.int32)
    data[:thick] = 1
    return VoxelImage(data, 1.0 / shape[0], periodic=True)


def disk(n, radius=0.3):
    x = (np.arange(n) + 0.5) / n - 0.5
    data = (x[:, None] ** 2 + x[None] ** 2 < radius**2).astype(np.int32)[:, :, None]
    return VoxelImage(data, 1.0 / n, periodic=True)


def ball(n, fraction=0.1289):
    x = (np.arange(n) + 0.5) / n - 0.5
    radius = (0.75 * fraction / math.pi) ** (1 / 3)
    data = x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None] ** 2 < radius**2
    return VoxelImage(data.astype(np.int32), 1.0 / n, periodic=True)


def scattered(n, count, radius, dim=3, seed=0):
    """Overlapping balls (or disks) at random in the periodic cell."""
    rng = np.random.default_rng(seed)
    x = (np.arange(n) + 0.5) / n
    data = np.zeros((n, n, n if dim == 3 else 1), dtype=np.int32)
    for centre in rng.random((count, dim)):
        d = [(x - c + 0.5) % 1.0 - 0.5 for c in centre] + [np.zeros(1)] * (3 - dim)
        data[d[0][:, None, None] ** 2 + d[1][:, None] ** 2 + d[2] ** 2 < radius**2] = 1
    return VoxelImage(data, 1.0 / n, periodic=True)


def layered_energy(toughness, fractions, angle):
    """Layers at an ``angle`` to the normal of the crack: the flow across them is one number
    ``s``, that along them ``sqrt(gamma^2 - s^2)``."""
    g, f = np.asarray(toughness, float), np.asarray(fractions, float)
    s = np.linspace(0.0, g.min(), 200001)
    along = np.sqrt(np.maximum(g[:, None] ** 2 - s**2, 0.0))
    return float((s * math.cos(angle) + (f @ along) * math.sin(angle)).max())


# --- closed forms -------------------------------------------------------------------------


@pytest.mark.parametrize("contrast", [0.01, 0.1, 10.0, 100.0])
@pytest.mark.parametrize("degrees", [0, 20, 45, 70, 90])
def test_layers_at_any_angle(contrast, degrees):
    """Across the layers the crack takes the weakest one, along them it pays their mean, and
    in between it follows the weak ones and crosses the others."""
    problem = CrackEnergyProblem(layers(), {0: 1.0, 1: contrast})
    crack = problem.rose([degrees])[0]
    exact = layered_energy([1.0, contrast], [2 / 3, 1 / 3], math.radians(degrees))
    assert crack.converged
    assert crack.lower * (1 - 1e-6) <= exact <= crack.upper * (1 + 1e-6)
    assert crack.energy == pytest.approx(exact, rel=1e-3)
    if degrees == 0:
        assert exact == pytest.approx(min(1.0, contrast))
        assert crack.flat == pytest.approx(exact)
    if degrees == 90:
        assert exact == pytest.approx((2 + contrast) / 3)


def test_a_homogeneous_anisotropic_solid():
    """``gamma_eff(n) = |G n|``: from the three toughnesses, from the tensor, and turned."""
    image = VoxelImage(np.zeros((4, 4, 4), dtype=np.int32), 1.0, periodic=True)
    semi = np.array([1.0, 3.0, 5.0])
    normal = np.array([1.0, 2.0, -1.0]) / math.sqrt(6)
    crack = CrackEnergyProblem(image, semi).solve(normal)
    assert crack.energy == pytest.approx(np.linalg.norm(semi * normal), rel=1e-6)
    euler = np.array([[30.0, 50.0, 70.0]])
    turn = euler_to_matrix(euler)[0]
    tensor = turn.T @ np.diag(semi) @ turn
    exact = np.linalg.norm(tensor @ normal)
    assert CrackEnergyProblem(image, tensor).solve(normal).energy == pytest.approx(exact, rel=1e-6)
    grains = np.zeros(image.shape, dtype=int)
    turned = CrackEnergyProblem(image, semi, grains=grains, orientations=euler)
    assert turned.solve(normal).energy == pytest.approx(exact, rel=1e-6)
    assert turned.mean(normal) == pytest.approx(exact)


def test_the_flat_section_through_a_ball():
    """A weak ball centred in a cubic cell: the flat section through its centre, whose energy
    is ``1 - (1 - c) pi R^2``; a tough one: the matrix alone. Schneider (2020, 32^3 voxels):
    0.6946, 0.7225, 1 and 1 for the contrasts 0.01, 0.1, 10 and 100."""
    image = ball(32)
    for contrast, published in ((0.01, 0.6946), (0.1, 0.7225), (10.0, 1.0), (100.0, 1.0)):
        problem = CrackEnergyProblem(image, {0: 1.0, 1: contrast})
        crack = problem.solve("x")
        assert crack.lower <= problem.flat("x")[0] * (1 + 1e-9)
        assert crack.energy == pytest.approx(crack.flat, rel=1e-3)
        assert crack.energy == pytest.approx(published, rel=1.5e-3)
        assert crack.area == pytest.approx(1.0, abs=0.02)


def test_a_crack_that_follows_a_weak_interface():
    """A tough disk in the plane, its interface weak: the crack reaches it at the angle
    ``phi`` of its normal, ``cos phi = gamma_i / gamma``, follows it and leaves it; ``E = 1 -
    2 R (sin phi - gamma_i phi)``. The layer of two voxels of the interface makes an error of
    the first order, which the extrapolation of two grids removes."""
    for weak in (0.2, 0.5):
        phi = math.acos(weak)
        exact = 1.0 - 2.0 * 0.3 * (math.sin(phi) - weak * phi)
        found = [CrackEnergyProblem(disk(n), {0: 1.0, 1: 50.0}, interfaces=weak).solve("x")
                 for n in (32, 64)]  # fmt: skip
        coarse, fine = (crack.energy for crack in found)
        assert coarse < fine < exact
        assert (exact - fine) / (exact - coarse) < 0.65
        assert 2 * fine - coarse == pytest.approx(exact, rel=0.02)
        assert found[1].phases["interfaces"]["area"] == pytest.approx(2 * 0.3 * phi, rel=0.1)


def test_voids():
    """Pores that the crack crosses at no cost, a solid cut by its pores, and one without
    any."""
    data = np.zeros((16, 16, 1), dtype=np.int32)
    data[4:12, 4:12] = 1  # a square hole: half of the best section
    problem = CrackEnergyProblem(data, {0: 1.0, 1: 0.0})
    crack = problem.solve("x")
    assert crack.energy == pytest.approx(0.5, rel=1e-3)
    assert crack.area == pytest.approx(0.5, rel=1e-2)
    assert set(crack.phases) == {0}
    data[:] = 0
    for k in range(16):  # a crenellated gap that no flat section follows
        data[slice(9, 12) if k // 4 % 2 else slice(3, 6), k] = 1
    data[3:12, [3, 7, 11, 15]] = 1  # (its walls)
    cut = CrackEnergyProblem(data, {0: 1.0, 1: 0.0})
    assert cut.flat("x")[0] == pytest.approx(6 / 16)
    assert cut.solve("x").energy == cut.solve("x").upper == 0.0
    assert cut.solve("y").energy == pytest.approx(7 / 16, rel=1e-3)  # along a wall
    assert CrackEnergyProblem(np.ones((4, 4, 4), dtype=int), 0.0).solve("z").energy == 0.0


# --- independent solvers ------------------------------------------------------------------


def conic_energy(problem, normal):
    """The same maximum flow as a second-order cone program on the faces of the voxels, by
    an interior-point solver."""
    clarabel = pytest.importorskip("clarabel")
    from scipy import sparse

    count = problem.mat.size
    ids = np.arange(count).reshape(problem.shape)
    one = sparse.identity(count, format="csr")
    back = [sparse.csr_matrix((np.ones(count), (np.arange(count), np.roll(ids, 1, c).ravel())))
            for c in range(3)]  # fmt: skip
    divergence = sparse.hstack([one - s for s in back]).tocsr()[1:]
    m = problem.mat.ravel()
    semi, turn = problem.semi[m], problem.turn[m]
    solid = semi.max(axis=1) > 0
    rows = [sparse.csr_matrix((count, 3 * count))]
    for shifted in (False, True):
        for a in range(3):
            scale = np.where(solid[:, None], turn[:, a] / np.where(solid, semi[:, a], 1.0)[:, None],
                             np.eye(3)[a]) / math.sqrt(2)  # fmt: skip
            rows.append(sparse.hstack([sparse.diags(scale[:, c]) @ (back[c] if shifted else one)
                                       for c in range(3)]))  # fmt: skip
    cones = sparse.vstack(rows).tocsr()[np.arange(7 * count).reshape(7, count).T.ravel()]
    bounds = np.zeros((count, 7))
    bounds[:, 0] = solid
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    solution = clarabel.DefaultSolver(
        sparse.csc_matrix((3 * count, 3 * count)), -np.repeat(normal, count) / count,
        sparse.vstack([divergence, -cones]).tocsc(),
        np.concatenate([np.zeros(count - 1), bounds.ravel()]),
        [clarabel.ZeroConeT(count - 1)] + [clarabel.SecondOrderConeT(7)] * count, settings,
    ).solve()  # fmt: skip
    return -solution.obj_val


def cells():
    rng = np.random.default_rng(0)
    disks, balls = scattered(24, 4, 0.18, dim=2), scattered(8, 2, 0.25)
    flat = rng.integers(0, 8, (4, 4, 1)).repeat(6, 0).repeat(6, 1)
    solid = rng.integers(0, 8, (2, 2, 2)).repeat(4, 0).repeat(4, 1).repeat(4, 2)
    turned = np.stack([rng.uniform(0, 360, 8), np.zeros(8), np.zeros(8)], axis=1)
    weak_plane = [1.0, 10.0, 10.0]
    return {
        "tough disks": CrackEnergyProblem(disks, {0: 1.0, 1: 10.0}),
        "weak disks": CrackEnergyProblem(disks, {0: 1.0, 1: 0.05}),
        "holes": CrackEnergyProblem(disks, {0: 1.0, 1: 0.0}),
        "weak interfaces": CrackEnergyProblem(disks, {0: 1.0, 1: 10.0}, interfaces=0.4),
        "tough balls": CrackEnergyProblem(balls, {0: 1.0, 1: 5.0}),
        "grains of the plane": CrackEnergyProblem(
            np.zeros_like(flat), weak_plane, grains=flat, orientations=turned),
        "grains": CrackEnergyProblem(
            np.zeros_like(solid), weak_plane, grains=solid,
            orientations=random_orientations(rng, 8)),
    }  # fmt: skip


@pytest.mark.parametrize("name", list(cells()))
def test_the_bounds_hold_the_optimum_of_a_conic_solver(name):
    problem = cells()[name]
    for normal in ((1.0, 0.0, 0.0), (2 / math.sqrt(5), 1 / math.sqrt(5), 0.0)):
        exact = conic_energy(problem, np.array(normal))
        crack = problem.solve(normal, tol=5e-4)
        assert crack.converged and crack.gap <= 5e-4
        assert crack.lower * (1 - 1e-5) <= exact <= crack.upper * (1 + 1e-5)


def test_the_minimal_cut_of_a_graph():
    """Staggered balls that deflect the crack: the minimal cut finds the same detour. A
    facet of another normal than the axis costs up to 9 % more than its area on the graph of
    26 neighbours: the cut stays between the energy and that much above it."""
    edges, weights = _edges(26)
    facets = np.abs(half_sphere(24)[0] @ edges.T) @ weights / (np.abs(edges[:, 0]) @ weights)
    assert 1.0 - 1e-3 < facets.min() < facets.max() < 1.095
    for contrast in (0.01, 100.0):
        assert graph_cut_energy(layers((8, 4, 4), 3), {0: 1.0, 1: contrast}) == pytest.approx(
            min(1.0, contrast), rel=1e-5)  # fmt: skip
    x = (np.arange(24) + 0.5) / 24
    data = np.zeros((24, 24, 24), dtype=np.int32)
    for centre in ((0.0, 0.25, 0.25), (0.25, 0.75, 0.25), (0.5, 0.75, 0.75), (0.75, 0.25, 0.75)):
        d = [(x - c + 0.5) % 1.0 - 0.5 for c in centre]
        data[d[0][:, None, None] ** 2 + d[1][:, None] ** 2 + d[2] ** 2 < 0.2**2] = 1
    for contrast in (0.1, 10.0):
        toughness = {0: 1.0, 1: contrast}
        crack = CrackEnergyProblem(data, toughness).solve("x")
        cut = graph_cut_energy(data, toughness, "x")
        assert crack.energy < 0.98 * crack.flat
        assert 0.99 * crack.energy < cut < 1.01 * facets.max() * crack.energy
        assert cut <= crack.flat * (1 + 1e-6)
    with pytest.raises(ValueError, match="isotropic"):
        graph_cut_energy(data, [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="neighbours"):
        graph_cut_energy(data, {0: 1.0, 1: 2.0}, neighbours=8)


# --- properties of the solution -----------------------------------------------------------


def test_the_energy_of_a_cell_does_not_depend_on_its_origin():
    """Shifted, mirrored, repeated, of toughnesses times a number, of longer voxels in a
    direction where nothing changes: the bounds overlap."""
    image = scattered(20, 12, 0.17, seed=2)
    problem = CrackEnergyProblem(image, {0: 1.0, 1: 8.0})
    crack = problem.solve("x")
    assert crack.energy > 1.02  # (it meets the balls)
    data = image.data
    same = [(np.roll(data, (3, 7, 5), (0, 1, 2)), 1.0, "x"), (data[::-1], 1.0, "x"),
            (data, 1.0, (-1.0, 0.0, 0.0)), (np.moveaxis(data, 0, 2), 1.0, "z"),
            (np.concatenate([data, data], axis=1), 1.0, "x"), (data, 1e-6, "x")]  # fmt: skip
    for other, unit, normal in same:
        found = CrackEnergyProblem(np.ascontiguousarray(other), {0: unit, 1: 8.0 * unit})
        found = found.solve(normal)
        assert found.lower / unit <= crack.upper * (1 + 1e-9)
        assert found.upper / unit >= crack.lower * (1 - 1e-9)
    flat = scattered(24, 4, 0.18, dim=2).data
    energies = [CrackEnergyProblem(VoxelImage(np.repeat(flat, k, axis=2), (1.0, 1.0, dz)),
                                   {0: 1.0, 1: 5.0}).solve((1, 0.4, 0)).energy
                for k, dz in ((1, 1.0), (3, 1.0), (3, 2.5))]  # fmt: skip
    assert energies == pytest.approx([energies[0]] * 3, rel=1e-3)


def test_the_bounds_order_with_the_toughness():
    """Tougher phases, tougher cells; between the least toughness and the mean one."""
    image = scattered(20, 5, 0.17, seed=2)
    last = 0.0
    for contrast in (0.0, 0.1, 1.0, 3.0, 30.0):
        crack = CrackEnergyProblem(image, {0: 1.0, 1: contrast}).solve("x")
        assert crack.upper >= last
        assert min(1.0, contrast) * (1 - 1e-3) <= crack.energy <= crack.mean * (1 + 1e-3)
        assert crack.upper <= crack.flat * (1 + 1e-9)
        last = crack.lower
    assert CrackEnergyProblem(image, 2.0).solve((1, 1, 1)).energy == pytest.approx(2.0, rel=1e-3)


def test_the_crack_and_its_shares():
    """The field of the crack is that of its surface: around tough balls, through weak
    ones. The flow of the lower bound stays within the toughness."""
    image = scattered(24, 4, 0.18, dim=2)
    around = CrackEnergyProblem(image, {0: 1.0, 1: 20.0}).solve("x", tol=1e-3, fields=True)
    through = CrackEnergyProblem(image, {0: 1.0, 1: 0.1}).solve("x", tol=1e-3)
    for crack in (around, through):
        assert crack.crack.data.mean() == pytest.approx(crack.area, rel=1e-5)
        assert sum(p["energy"] for p in crack.phases.values()) == pytest.approx(1.0)
        assert sum(p["area"] for p in crack.phases.values()) == pytest.approx(crack.area)
        inside = crack.crack.data[image.data == 1].sum() / image.data.size
        assert inside == pytest.approx(crack.phases[1]["area"], rel=1e-4)
        assert crack.to_dict()["energy"] == crack.energy
    assert around.phases[1]["area"] < 0.02 < 0.3 < through.phases[1]["area"]
    toughness = np.where(image.data == 1, 20.0, 1.0)
    assert np.linalg.norm(around.flow, axis=-1).max() <= 20.0
    assert (np.linalg.norm(around.flow, axis=-1) <= toughness * (1 + 1e-5)).all()
    assert around.flow[..., 0].mean() == pytest.approx(around.lower, rel=1e-5)


def test_interfaces_and_grain_boundaries():
    """Weak layers of the interfaces of layers; those of the pairs asked alone; none along
    the voids; the boundaries of the grains of one phase."""
    data = np.zeros((12, 2, 2), dtype=np.int32)
    data[4:8], data[8:] = 1, 2
    phases = {0: 1.0, 1: 2.0, 2: 3.0}
    for interfaces, expected in ((None, 1.0), (0.3, 0.3), ({"0-1": 0.4}, 0.4),
                                 ({(1, 2): 0.6, (0, 1): 5.0}, 0.6),
                                 ({"phases": 0.2, "1-0": 7.0}, 0.2)):  # fmt: skip
        problem = CrackEnergyProblem(data, phases, interfaces=interfaces)
        assert problem.solve("x").energy == pytest.approx(expected, rel=1e-3)
    given = Toughness(phases, interfaces={(0, 1): 0.7})
    assert CrackEnergyProblem(data, given).solve("x").energy == pytest.approx(0.7, rel=1e-3)
    porous = CrackEnergyProblem(data, {**phases, 0: 0.0}, interfaces=0.5)
    assert sorted(np.unique(porous.semi[porous.mat, 0])) == [0.0, 0.5, 2.0, 3.0]
    assert (porous.semi[porous.mat[4, 0, 0]] == 2.0).all()
    grains = np.repeat([0, 0, 0, 1, 1, 1], 2)[:, None, None] * np.ones((1, 2, 2), dtype=int)
    whole = np.zeros((12, 2, 2), dtype=int)
    boundary = CrackEnergyProblem(whole, 1.0, interfaces={"grains": 0.25}, grains=grains)
    assert boundary.solve("x").energy == pytest.approx(0.25, rel=1e-3)
    assert boundary.solve("y").energy == pytest.approx((8 + 4 * 0.25) / 12, rel=1e-3)
    # an interface limits each of the three toughnesses of a crystal
    crystal = CrackEnergyProblem(whole, [1.0, 9.0, 9.0], interfaces={"grains": 3.0},
                                 grains=grains, orientations=np.zeros((2, 3)))  # fmt: skip
    assert crystal.solve("x").energy == pytest.approx(1.0, rel=1e-3)
    assert crystal.solve("y").energy == pytest.approx((8 * 9 + 4 * 3) / 12, rel=1e-3)


def test_what_is_refused():
    image = layers()
    with pytest.raises(ValueError, match=r"no toughness for the phase\(s\) \[1\]"):
        CrackEnergyProblem(image, {0: 1.0})
    for bad in (-1.0, math.inf, [1.0, 0.0, 2.0], [1.0, 2.0], np.arange(9.0).reshape(3, 3)):
        with pytest.raises(ValueError, match="toughness of the phase"):
            CrackEnergyProblem(image, bad)
    for bad in (0.0, {"0-0": 1.0}, {"walls": 1.0}, {"0-1": -2.0}):
        with pytest.raises(ValueError, match="interfaces"):
            CrackEnergyProblem(image, 1.0, interfaces=bad)
    with pytest.raises(ValueError, match="labels"):
        CrackEnergyProblem(image, 1.0, interfaces={"grains": 0.5})
    with pytest.raises(ValueError, match="integer phase image"):
        CrackEnergyProblem(np.random.default_rng(0).random((4, 4, 4)), 1.0)
    problem = CrackEnergyProblem(image, 1.0)
    for bad in ("w", (0, 0, 0), (1, 2, 3, 4)):
        with pytest.raises(ValueError, match="normal"):
            problem.solve(bad)
    with pytest.raises(ValueError, match="plane"):
        problem.rose([0], plane="xx")
    with pytest.raises(ValueError, match="tol"):
        problem.solve("x", tol=0.0)
    with pytest.raises(ValueError, match="flat"):
        problem.flat((1, 1, 0))


def test_a_solve_stopped_early_says_so(caplog):
    problem = CrackEnergyProblem(scattered(24, 4, 0.18, dim=2), {0: 1.0, 1: 20.0})
    exact = problem.solve("x")
    with caplog.at_level(logging.WARNING, logger="morphogen"):
        stopped = problem.solve("x", maxiter=20)
    assert not stopped.converged and stopped.iterations == 20
    assert "after 20 iterations" in caplog.text
    assert stopped.lower <= exact.upper and stopped.upper >= exact.lower  # bounds all the same


# --- the property of the homogenization ---------------------------------------------------


def test_the_property_of_the_homogenization():
    image = scattered(16, 3, 0.2)
    materials = {0: Material(young=1.0, poisson=0.3), 1: Material(void=True)}
    options = {"toughness": 2.0, "normals": ["x", [1, 1, 0]], "angles": [30], "plane": "yz"}
    out = homogenize(image, materials, properties=("crack_energy",), crack_energy=options)
    res = out["crack_energy.periodic"]
    assert set(res["cracks"]) == {"x", "n2", "yz30"}
    alone = effective_crack_energy(image, {0: 2.0, 1: 0.0})  # (the void has none)
    assert set(alone) == {"x", "y", "z"}
    assert res["energy_x"] == pytest.approx(alone["x"].energy, rel=1e-9)
    assert res["lower_x"] <= res["energy_x"] <= res["upper_x"] < res["mean_x"] < 2.0
    names = [n for n, v in res.items() if isinstance(v, float)]
    assert sorted(names) == sorted(crack_entry_names(options))
    energies = [c.energy for c in res["cracks"].values()]
    assert res["energy"] == pytest.approx(np.mean(energies))
    assert res["anisotropy"] == pytest.approx(max(energies) / min(energies))
    chosen = crack_energy_options(options)["normals"]
    assert chosen["yz30"] == pytest.approx([0.0, math.cos(math.pi / 6), 0.5])
    for bad, message in ((None, "toughness"), ({"toughness": 1.0, "axes": "x"}, "unknown"),
                         ({"toughness": 1.0, "plane": "xy"}, "plane"),
                         ({"toughness": 1.0, "tolerance": 2.0}, "tolerance"),
                         ({"toughness": {"a": 1.0}}, "integers")):  # fmt: skip
        with pytest.raises(ValueError, match=message):
            homogenize(image, materials, properties=("crack_energy",), crack_energy=bad)


CONFIG = {
    "model": {"type": "voronoi", "n_cells": 12, "crystal_orientations": True},
    "domain": {"size": 1.0, "periodic": True},
    "seed": 3,
    "voxels": {"shape": 12},
    "outputs": {"name": "grains"},
    "homogenization": {
        "properties": ["crack_energy"],
        "crack_energy": {"toughness": [1.0, 5.0, 5.0], "interfaces": {"grains": 2.0},
                         "normals": ["x", "z"]},
        "fields": True,
    },
}  # fmt: skip


def configured(tmp_path, **changes):
    homogenization = {**CONFIG["homogenization"], **changes}
    homogenization = {k: v for k, v in homogenization.items() if v is not None}
    outputs = {**CONFIG["outputs"], "directory": str(tmp_path / "out")}
    return load_config({**CONFIG, "outputs": outputs, "homogenization": homogenization})


def test_a_run_from_a_configuration(tmp_path):
    """Without materials (the toughness alone counts), the grains turning their weak planes;
    the energies among the results, the cracks in an image."""
    import csv

    from morphogen.pipeline import run

    run(configured(tmp_path))
    folder = tmp_path / "out"
    with open(folder / "grains_0000_crack_energy_periodic.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["name"] for r in rows] == ["x", "z"]
    model = get_model("voronoi")(n_cells=12, crystal_orientations=True)
    grains = model.generate(Domain((1.0, 1.0, 1.0), periodic=True), seed=derive_seed(3, 0))
    problem = CrackEnergyProblem(grains.voxelize((12, 12, 12)), [1.0, 5.0, 5.0],
                                 interfaces={"grains": 2.0}, grains=grains.labels((12, 12, 12)),
                                 orientations=grains.orientations)  # fmt: skip
    with open(folder / "results.csv", encoding="utf-8") as f:
        results = next(csv.DictReader(f))
    assert float(rows[1]["energy"]) == pytest.approx(problem.solve("z").energy, rel=1e-6)
    assert float(results["crack_energy.periodic.energy_z"]) == float(rows[1]["energy"])
    assert "solid_fraction" not in results
    text = (folder / "grains_0000_crack_energy_periodic.vti").read_bytes()
    assert b'"crack_x"' in text and b'"crack_z"' in text and b'"phase"' in text


def test_the_configuration_is_checked(tmp_path):
    options = CONFIG["homogenization"]["crack_energy"]
    material = {1: {"young": 1.0, "poisson": 0.3}}
    assert configured(tmp_path).homogenization.method == "fft"
    for changes, message in (
        ({"crack_energy": None}, "toughness"),
        ({"crack_energy": {**options, "toughness": {2: 1.0}}}, r"none for phase\(s\) \[1\]"),
        ({"crack_energy": {**options, "normals": ["w"]}}, "normal"),
        ({"properties": ["stiffness"], "materials": material}, "options of the property"),
        ({"properties": ["crack_energy", "stiffness"]}, "materials"),
        ({"method": "xfem"}, "xfem|voxel"),
    ):
        with pytest.raises(ConfigError, match=message):
            configured(tmp_path, **changes)


# --- published values ---------------------------------------------------------------------


@pytest.mark.slow
def test_published_polycrystals():
    """Grains with a weak plane, ten times weaker than the other two (Ernesti & Schneider
    2022), read on their Figs. 7a and 4a: 5.17 in space (216 grains) and, in the plane, 1.47
    ± 0.11 for 256 grains."""
    box = Domain((1.0, 1.0, 1.0), periodic=True)
    model = get_model("voronoi")(n_cells=216, crystal_orientations=True)
    grains = model.generate(box, seed=1)
    labels = grains.labels((48, 48, 48)).data
    problem = CrackEnergyProblem(np.zeros(labels.shape, dtype=int), [1.0, 10.0, 10.0],
                                 grains=labels, orientations=grains.orientations)  # fmt: skip
    energies = [problem.solve(axis, tol=3e-3).energy for axis in "xyz"]
    assert np.mean(energies) == pytest.approx(5.17, rel=0.05)
    model = get_model("voronoi")(n_cells=256, crystal_orientations=True)
    labels = model.generate(Domain((1.0, 1.0, 0.02), periodic=True), seed=1).labels((128, 128, 1))
    euler = np.zeros((256, 3))
    euler[:, 0] = np.random.default_rng(3).uniform(0, 360, 256)
    problem = CrackEnergyProblem(np.zeros((128, 128, 1), dtype=int), [1.0, 10.0, 10.0],
                                 grains=labels.data, orientations=euler)  # fmt: skip
    energies = [crack.energy for crack in problem.rose((0, 45, 90, 135), tol=5e-3)]
    assert np.mean(energies) == pytest.approx(1.47, rel=0.06)


@pytest.mark.slow
def test_published_fibres():
    """Sections of 100 fibres at 50 %, ten times tougher than their matrix, on 256^2 pixels:
    1.034 on average over the directions, with a deviation of 0.009 (Schneider 2020)."""
    radius = math.sqrt(0.5 / 100 / math.pi)
    fibres = get_model("long_fibers")(radius=radius, volume_fraction=0.5, misalignment=0.0,
                                      min_gap=0.2 * radius)  # fmt: skip
    image = fibres.generate(Domain((1.0, 1.0, 0.05), periodic=True), seed=1)
    image = image.voxelize((256, 256, 1))
    cracks = CrackEnergyProblem(image, {0: 1.0, 1: 10.0}).rose((0, 30, 60, 90), tol=3e-3)
    energies = [crack.energy for crack in cracks]
    assert np.mean(energies) == pytest.approx(1.034, abs=0.02)
    assert np.std(energies) < 0.03


def test_published_pores():
    """Two hundred equal pores at 25 %, a tenth of a diameter apart, packed by mechanical
    contraction (``examples/crack_energy.py``): 0.535 for one cell in one direction (Ernesti &
    Schneider 2021), 0.53 ± 0.02 here. The packing counts: spread evenly by the force-biased
    algorithm, the same pores, as far apart, leave a tougher solid."""
    path = Path(__file__).resolve().parents[1] / "examples" / "crack_energy.py"
    spec = importlib.util.spec_from_file_location("example_crack_energy", path)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    energies = []
    for seed in range(4):
        centres, radius = example.contracted(0.25, seed=seed)
        nearest = cKDTree(centres, boxsize=1.0).query(centres, k=2)[0][:, 1]
        assert nearest.min() == pytest.approx(2.2 * radius, rel=1e-5)
        pores = example.spheres(centres, radius, 48)
        assert pores.mean() == pytest.approx(0.25, abs=0.003)
        energies.append(CrackEnergyProblem(pores, {0: 1.0, 1: 0.0}).solve("x", tol=5e-3).energy)
    assert np.mean(energies) == pytest.approx(0.535, abs=0.03)
    even = get_model("hardcore_spheres")(radius=radius, volume_fraction=0.25,
                                         min_gap=0.2 * radius, method="force_biased")  # fmt: skip
    image = even.generate(Domain((1.0, 1.0, 1.0), periodic=True), seed=1).voxelize((48, 48, 48))
    crack = CrackEnergyProblem(image, {0: 1.0, 1: 0.0}).solve("x", tol=5e-3)
    assert crack.energy > np.mean(energies) + 0.03
