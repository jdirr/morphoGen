"""What porous samples hold, from the connections of their parts: against the null space of the
whole operator, by every solver, and in the results of slender, contrasted and layered samples at
any tolerance."""

import logging
import math
from itertools import product

import numpy as np
import pytest
import scipy.sparse as sp

import morphogen as mg
from helpers import box_mesh
from morphogen.homogenization import VOID, Loading, Material, connections, homogenize, make_problem
from morphogen.homogenization.connections import (
    among,
    basis,
    bears,
    condensed,
    definite,
    held_by_elements,
    held_by_translates,
    held_by_voxels,
    projected,
)
from morphogen.homogenization.elements import VOIGT
from morphogen.homogenization.fe import periodic_map
from morphogen.homogenization.periodic_element import PeriodicElement
from morphogen.mesh.tetra import TetMesh
from morphogen.mesh.triangles import rectangle_mesh

SOLID = Material(young=200.0, poisson=0.3, conductivity=40.0, expansion=1e-5)
MATS = {0: VOID, 1: SOLID}


def by_brute_force(mesh, conditions, elastic):
    """The projector on the macroscopic strains (gradients) that cost some energy whatever the
    fluctuations ``conditions @ z`` of a mesh of linear tetrahedra."""
    x = mesh.nodes[mesh.elements]
    grad = np.linalg.inv(np.dstack([np.ones(x.shape[:2]), x]))[:, 1:]  # (m, 3, 4)
    n, d = (6, 3) if elastic else (3, 1)
    whole = np.zeros((len(x), n, mesh.n_nodes, d))
    for corner, node in enumerate(mesh.elements.T):
        g, of = grad[:, :, corner], np.arange(len(x))
        if elastic:
            for v, (i, j) in enumerate(VOIGT):
                whole[of, v, node, i] += g[:, j]
                whole[of, v, node, j] += g[:, i] * (i != j)
        else:
            whole[of, :, node, 0] += g
    fluctuations = np.einsum("mnad,az->mnzd", whole, conditions.toarray()).reshape(len(x) * n, -1)
    macro = np.tile(np.eye(n), (len(x), 1))
    rest = macro - fluctuations @ np.linalg.lstsq(fluctuations, macro, rcond=1e-10)[0]
    _, s, vt = np.linalg.svd(rest, full_matrices=False)
    held = vt[s > 1e-8 * math.sqrt(len(x))]
    return held.T @ held


def random_solid(rng) -> np.ndarray:
    """A few voxels at random, in columns, in layers or in oblique planes."""
    shape = tuple(int(n) for n in rng.integers(1, 4, 3))
    fraction, kind = rng.choice([0.1, 0.25, 0.4, 0.7]), rng.integers(4)
    if kind == 3:
        return np.tensordot(rng.integers(-1, 2, 3), np.indices(shape), 1) % rng.integers(2, 4) == 0
    size = {0: shape, 1: (*shape[:2], 1), 2: (1, 1, shape[2])}[int(kind)]
    return np.broadcast_to(rng.random(size) < fraction, shape).copy()


def conditions(nodes, spacing, shape) -> dict:
    """The fluctuations that the conditions at the boundary of a box of cells allow, the same at
    the translates of a node, at its antipode, or none: as matrices nodes x unknowns, and as
    ``held_by_elements`` takes them."""
    node = np.rint(nodes / spacing).astype(int)
    face = np.any((node == 0) | (node == shape), axis=1)
    antipode = np.where(face[:, None], shape - node, node)
    first = [min(pair) for pair in zip(node.tolist(), antipode.tolist(), strict=True)]
    size, every = spacing * shape, np.arange(len(node))
    out = {}
    for name, key in (("periodic", node % shape), ("antipodal", first)):
        _, head, unknown = np.unique(key, axis=0, return_index=True, return_inverse=True)
        unknown = unknown.reshape(-1)
        tied = np.setdiff1d(every, head)
        corners = np.repeat(head[unknown[tied]][:, None], 3, axis=1)
        where = {"periodic": {"same": unknown, "periods": np.diag(size)},
                 "antipodal": {"ties": (tied, corners, size - nodes[tied])}}  # fmt: skip
        out[name] = sp.csr_matrix((np.ones(len(node)), (every, unknown))), where[name]
    inside = every[~face]
    out["kubc"] = sp.csr_matrix((np.ones(inside.size), (inside, np.arange(inside.size))),
                                shape=(len(node), inside.size)), {"fixed": every[face]}  # fmt: skip
    return out


def test_the_strains_that_random_samples_hold():
    """Voxels and tetrahedra that share faces, edges or corners, with themselves and with their
    translates, their antipodes or the boundary: the strains that nothing holds are those that
    cost no energy by the whole operator, for a displacement and for a potential."""
    ranks = {(name, elastic): set() for name in ("periodic", "antipodal", "kubc")
             for elastic in (True, False)}  # fmt: skip
    for seed in range(120):
        rng = np.random.default_rng(seed)
        solid = random_solid(rng)
        if not solid.any():
            continue
        shape, spacing = np.array(solid.shape), rng.choice([1.0, 0.7, 2.0], 3)

        def phase(centres, solid=solid, spacing=spacing):
            return solid[tuple((centres / spacing).astype(int).T)]

        mesh = box_mesh(solid.shape, upper=spacing * shape, phase=phase).subset([1])
        t, _ = conditions(mesh.nodes, spacing, shape)["periodic"]
        for elastic in (True, False):
            held = held_by_voxels(solid, spacing, elastic=elastic)
            np.testing.assert_allclose(held, by_brute_force(mesh, t, elastic), atol=1e-6,
                                       err_msg=f"voxels {seed}")  # fmt: skip
        # the same with its nodes moved and some tetrahedra taken off, by every condition
        mesh = box_mesh(solid.shape, upper=spacing * shape, phase=phase, perturb=0.2, seed=seed)
        mesh.phase[rng.random(mesh.n_elements) < 0.15] = 0
        if not mesh.phase.any():
            continue
        mesh = mesh.subset([1])
        for name, (t, where) in conditions(mesh.nodes, spacing, shape).items():
            for elastic in (True, False):
                held = held_by_elements(mesh.nodes, mesh.elements, elastic=elastic, **where)
                np.testing.assert_allclose(held, by_brute_force(mesh, t, elastic), atol=1e-6,
                                           err_msg=f"{name} {seed}")  # fmt: skip
                ranks[name, elastic].add(round(np.trace(held)))
    for name in ("periodic", "antipodal"):
        assert ranks[name, False] == {0, 1, 2, 3} and {0, 1, 3, 6} <= ranks[name, True]
    assert ranks["kubc", True] == {6} and ranks["kubc", False] == {3}


def along(*directions) -> dict[bool, np.ndarray]:
    """The projectors on the stresses ``a (x) b`` (the fluxes ``a``) of some ``directions``, by
    elasticity or not."""
    if not directions:
        return {True: np.zeros((6, 6)), False: np.zeros((3, 3))}
    a = np.array(directions, dtype=float)
    stresses = [[x[i] * y[j] + x[j] * y[i] for i, j in VOIGT] for x in a for y in a]
    return {elastic: np.linalg.pinv(m) @ m for elastic, m in ((True, stresses), (False, a))}


I, J, K = np.indices((4, 4, 4))
X, Y, Z = np.eye(3)
SAMPLES = {
    "layers": (K < 2, (X, Y)),
    "oblique layers": ((I + J) % 4 < 2, (X - Y, Z)),
    "fibres": (np.maximum(I, J) < 2, (Z,)),
    "grains": (np.maximum(np.maximum(I, J), K) < 2, ()),
    "grid": (np.minimum(np.minimum(I, J), K) < 1, (X, Y, Z)),
    # parts that share edges or corners: hinges
    "sheets of prisms": (I == J, (X + Y, Z)),
    "chains of cubes": ((I == J) & (J == K), (X + Y + Z,)),
    "checkerboard of prisms": ((I + J) % 2 == 0, (X, Y, Z)),
    "checkerboard of cubes": ((I + J + K) % 2 == 0, (X, Y, Z)),
}
PRISMS = [name for name, (solid, _) in SAMPLES.items() if not np.diff(solid, axis=2).any()]


@pytest.mark.parametrize(
    ("kind", "name"),
    [*product(("voxels", "tetrahedra"), SAMPLES), *product(("triangles",), PRISMS)],
)
def test_what_common_samples_hold(kind, name):
    """The stresses (fluxes) along the vectors that take a part to its translates, for all the
    solvers: those of their plane for layers, of their axis for fibres and for chains."""
    solid, directions = SAMPLES[name]
    if kind == "voxels":
        sample = mg.VoxelImage(solid.astype(np.uint8), 0.25, periodic=True)
    elif kind == "tetrahedra":
        sample = box_mesh((4, 4, 4), upper=(1.0, 1.0, 1.0),
                          phase=lambda c: solid[tuple((4 * c).astype(int).T)])  # fmt: skip
    else:
        sample = rectangle_mesh(shape=(4, 4))
        centres = sample.nodes[sample.elements].mean(axis=1)
        sample.phase[:] = solid[..., 0][tuple((4 * centres).astype(int).T)]
    for elastic, wanted in along(*directions).items():
        held = make_problem(sample, MATS, "elastic" if elastic else "thermal").held
        wanted = wanted[: len(held), : len(held)]  # (the gradients of the plane only)
        np.testing.assert_allclose(held, wanted, atol=1e-9)
        exact = np.isclose(wanted, np.rint(wanted), rtol=0.0)
        np.testing.assert_array_equal(held[exact], np.rint(wanted[exact]))


def unmatched(solid, seed) -> TetMesh:
    """The unit box in two cells along each axis for each voxel of ``solid``, the nodes inside the
    faces of the voxels moved on those of the box: the opposite faces do not match."""
    shape = 2 * np.array(solid.shape)
    mesh = box_mesh(shape, upper=(1.0, 1.0, 1.0),
                    phase=lambda c: solid[tuple((c * solid.shape).astype(int).T)])  # fmt: skip
    x = mesh.nodes
    on = np.isclose(x, 0.0) | np.isclose(x, 1.0)
    void, full = (np.isin(np.arange(len(x)), mesh.elements[mesh.phase == p]) for p in (0, 1))
    moved = (on.sum(axis=1) == 1) & (void != full)
    step = 0.3 / shape * np.random.default_rng(seed).uniform(-1.0, 1.0, x.shape)
    x[moved] += np.where(on, 0.0, step)[moved]
    return mesh


def test_parts_that_meet_on_faces_that_do_not_match():
    """The nodes of a face follow points of the opposite one, where there is no node. A fibre in
    the edges of the box, whose four quarters meet, holds the stress along it only; and random
    samples hold what the whole operator of the solver does."""
    fibre = np.zeros((1, 3, 3), bool)
    fibre[:, ::2, ::2] = True
    law = homogenize(unmatched(fibre, 0), MATS, properties=["stiffness"])["stiffness.periodic"]
    assert law["E1"] == pytest.approx(4 / 9 * SOLID.young, rel=0.01) and np.isnan(law["nu12"])
    assert law["E2"] == law["E3"] == law["G12"] == law["G23"] == 0.0
    ranks, interpolated = set(), 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        solid = rng.random(tuple(rng.integers(1, 3, 3))) < rng.choice([0.2, 0.6])
        if not solid.any() or solid.all():
            continue
        for physics in ("elastic", "thermal"):
            problem = make_problem(unmatched(solid, seed), MATS, physics)
            t, _, counts = periodic_map(problem.mesh)
            wanted = by_brute_force(problem.mesh, t, physics == "elastic")
            np.testing.assert_allclose(problem.held, wanted, atol=1e-6, err_msg=f"{seed}")
            ranks.add(round(np.trace(wanted)))
            interpolated += counts["interpolated"]
    assert {1, 2, 3, 6} <= ranks and interpolated > 100


@pytest.mark.parametrize("low", [0.0, 0.25, 0.5])
def test_a_layer_wherever_it_lies_in_its_box(low):
    """On the lower face of the box, on neither or on the upper one: the same medium, that the
    tetrahedra refused on the upper face and the periodic element on any."""
    n = 4

    def phase(centres):
        return ((centres[:, 1] > low) & (centres[:, 1] < low + 0.5)).astype(int)

    box = box_mesh((n, n, n), upper=(1.0, 1.0, 1.0), phase=phase)
    square = rectangle_mesh(shape=(n, n))
    square.phase[:] = phase(square.nodes[square.elements].mean(axis=1))
    young, nu = SOLID.young, SOLID.poisson
    along, shear = 0.5 * young / (1.0 - nu**2), 0.25 * young / (1.0 + nu)
    wanted = np.diag([along, 0.0, along, 0.0, shear, 0.0])
    wanted[0, 2] = wanted[2, 0] = nu * along
    for sample in (box, box.subset([1]), square):
        law = homogenize(sample, MATS, properties=["stiffness"], tol=1e-9)["stiffness.periodic"]
        np.testing.assert_allclose(law["tensor"], wanted, atol=1e-5)
        assert not np.diag(law["tensor"])[[1, 3, 5]].any()
    for sample, plane, kept in ((box, None, np.arange(6)), (square, "strain", [0, 1, 5])):
        law = PeriodicElement(sample, MATS, plane=plane, tol=1e-9).effective().matrix
        np.testing.assert_allclose(law, wanted[np.ix_(kept, kept)], atol=1e-5)


@pytest.mark.parametrize(("seed", "rank"), [(0, 3), (1, 4)])
def test_noisy_pictures(seed, rank):
    """Pixels at random near the threshold where they meet: thousands of hinges, which the least
    squares take thousands of iterations to tell from rigid links."""
    solid = np.random.default_rng(seed).random((80, 80)) < 0.45
    mesh = rectangle_mesh(shape=(80, 80))
    mesh.phase[:] = solid[tuple((80 * mesh.nodes[mesh.elements].mean(axis=1)).astype(int).T)]
    law = homogenize(mesh, MATS, properties=["stiffness"])["stiffness.periodic"]
    held = held_by_voxels(solid[..., None], (1.0, 1.0, 1.0))
    np.testing.assert_allclose(make_problem(mesh, MATS, "elastic").held, held, atol=1e-6)
    assert round(np.trace(held)) == rank and law["E3"] == pytest.approx(0.45 * 200.0, rel=0.02)
    assert (law["E1"] > 0.0) == (held[0, 0] == 1.0) and law["G12"] == 0.0


def test_the_two_ways_to_solve_the_hinges(monkeypatch, caplog):
    """A factorization gives what the iterations do; of a network that is too large for it, all
    the strains count as held, with a warning."""
    pictures = [np.random.default_rng(seed).random((12, 12, 1)) < 0.5 for seed in range(12)]
    boxes = [np.random.default_rng(seed).random((5, 5, 5)) < 0.3 for seed in range(8)]
    samples = [solid for solid, _ in SAMPLES.values()] + pictures + boxes
    held = [held_by_voxels(solid, (1.0, 1.0, 1.0)) for solid in samples]
    monkeypatch.setattr(connections, "_ITERATIONS", 1)
    for solid, wanted in zip(samples, held, strict=True):
        found = held_by_voxels(solid, (1.0, 1.0, 1.0))
        np.testing.assert_allclose(found, wanted, atol=1e-6)
    assert {round(np.trace(wanted)) for wanted in held} >= {0, 1, 3, 6} and not caplog.text
    monkeypatch.setattr(connections, "_FILL", 0)
    checkerboard = SAMPLES["checkerboard of cubes"][0]
    np.testing.assert_array_equal(held_by_voxels(checkerboard, (1.0, 1.0, 1.0)), np.eye(6))
    assert "too many to tell" in caplog.text


def test_the_algebra_of_what_is_held():
    """Layers normal to 3 and what they leave: exact zeros, and no value for a stress across."""
    held = along(X, Y)[True]
    np.testing.assert_array_equal(np.round(held, 12), np.diag([1.0, 1.0, 0.0, 0.0, 0.0, 1.0]))
    rng = np.random.default_rng(0)
    c = rng.normal(size=(6, 6))
    c = c @ c.T + 6.0 * np.eye(6)
    law = projected(c, np.round(held))
    assert not law[2:5].any() and not law[:, 2:5].any() and projected(c, np.eye(6)) is c
    assert definite(law, held) and definite(-law, held) and definite(c, np.zeros((6, 6)))
    assert not definite(law - 1.1 * law[0, 0] * np.diag(np.eye(6)[0]), held)
    plane = [0, 1, 5]
    stress = np.array([1.0, -2.0, 0.0, 0.0, 0.0, 3.0])
    assert bears(held, stress) and not bears(held, stress + 1e-3 * np.eye(6)[2])
    x = condensed(c, stress, stress, held)
    np.testing.assert_allclose(x[plane], np.linalg.solve(c[np.ix_(plane, plane)], stress[plane]))
    assert not x[2:5].any()
    assert condensed(c, stress + np.eye(6)[2], stress + np.eye(6)[2], held) is None
    np.testing.assert_allclose(condensed(c, stress, stress, np.eye(6)), np.linalg.solve(c, stress))
    # among some components only: a strain that others hold is not held by itself
    oblique = along(X + Z, Y)[True]
    assert round(np.trace(among(oblique, [0, 1]))) == 2 and round(np.trace(oblique)) == 3
    b = basis(oblique)
    np.testing.assert_allclose(b @ b.T, oblique, atol=1e-12)
    # one part and its translates, however many, in a flat cell too
    flat = 1e-6 * Z
    for vectors, directions in (((), ()), ((X, -2 * X), (X,)), ((X, Y, X - Y), (X, Y)),
                                ((X + Z, Y), (X + Z, Y)), ((X, flat, X + flat), (X, Z)),
                                ((X, X + Y, Y + flat), (X, Y, Z))):  # fmt: skip
        some = np.array([0.0 * X, *vectors])
        np.testing.assert_allclose(held_by_translates(some), along(*directions)[True], atol=1e-9)
    np.testing.assert_array_equal(held_by_translates(np.array([Y[:2]])), np.diag([0.0, 1.0, 0.0]))


def rough_layers(n=10, seed=0) -> mg.VoxelImage:
    """Layers normal to 3 of uneven faces that void separates."""
    rng = np.random.default_rng(seed)
    low, high = 2 - rng.integers(0, 2, (n, n, 1)), 4 + rng.integers(0, 3, (n, n, 1))
    z = np.arange(n)
    return mg.VoxelImage(((z >= low) & (z < high)).astype(np.uint8), 1.0, periodic=True)


@pytest.mark.parametrize("wall", [1, 2])
def test_thin_walls_keep_their_shear_modulus(wall):
    """A honeycomb whose walls bend: its shear modulus, down to 1e-5 of that of its solid, is of
    the size of the errors of a coarse solution, but its walls hold together."""
    solid = np.zeros((64, 64, 1), np.uint8)
    solid[:wall], solid[:, :wall] = 1, 1
    image = mg.VoxelImage(solid, 1.0, periodic=True)
    fine, coarse = (homogenize(image, MATS, properties=["stiffness"], tol=tol)["stiffness.periodic"]
                    for tol in (1e-10, 1e-3))  # fmt: skip
    assert 0.0 < fine["G12"] < 1e-4 * SOLID.young
    assert 0.5 < coarse["G12"] / fine["G12"] < 2.0
    for name in ("E1", "E2", "E3", "G23", "G31"):
        assert coarse[name] == pytest.approx(fine[name], rel=0.02), name
    assert np.isfinite(coarse["compliance"]).all()


def test_a_porous_gel_that_holds_stiff_fibres():
    """By finite elements in the plane: the moduli are in proportion to that of the gel, even eight
    orders of magnitude under that of the fibres."""
    mesh = rectangle_mesh(shape=(50, 50))
    centres = mesh.nodes[mesh.elements].mean(axis=1)

    def disc(x, y, radius):
        d = centres - np.array([x, y])
        return ((d - np.rint(d)) ** 2).sum(axis=1) < radius**2

    mesh.phase[:] = 1
    mesh.phase[disc(0.75, 0.25, 0.12) | disc(0.25, 0.7, 0.08)] = 0
    mesh.phase[disc(0.25, 0.25, 0.18) | disc(0.7, 0.7, 0.2)] = 2
    found = {}
    for young in (1e7, 1e3):
        materials = {0: VOID, 1: Material(young=young, poisson=0.45, expansion=1e-4),
                     2: Material(young=70e9, poisson=0.22, expansion=5e-6)}  # fmt: skip
        pull = {"pull": Loading.stress([0.01 * young, 0.0, 0.0, 0.0, 0.0, 0.0])}
        res = homogenize(mesh, materials, properties=["stiffness", "thermal_expansion"],
                         loadings=pull)  # fmt: skip
        law = res["stiffness.periodic"]
        found[young] = [*(law[name] / young for name in ("E1", "E2", "G12", "G23", "G31")),
                        law["nu12"], 1e4 * res["thermal_expansion.periodic"]["A11"],
                        1e2 * res["pull.periodic"].solution.strain[0, 0]]  # fmt: skip
    np.testing.assert_allclose(found[1e3], found[1e7], rtol=0.01)
    assert 0.4 < min(found[1e3]) < max(found[1e3]) < 1.5


@pytest.mark.parametrize("tol", [1e-8, 1e-3])
def test_a_single_stress_across_layers(tol, caplog):
    """A strain that nothing holds has no value under a stress and is zero without one, among
    strains or among stresses."""
    across = {value: [None, None, value, None, None, None] for value in (0.0, 1.0)}
    loads = {
        "stress": Loading.mixed(strain=[0, 0, None, 0, 0, 0], stress=across[1.0]),
        "no stress": Loading.mixed(strain=[0.01, 0, None, 0, 0, 0], stress=across[0.0]),
        "along": Loading.stress([1.0, 0, 0, 0, 0, 0]),
        "flux": Loading.mixed(gradient=[0.0, 0.0, None], flux=[None, None, 1.0]),
        "no flux": Loading.mixed(gradient=[1.0, 0.0, None], flux=[None, None, 0.0]),
    }  # fmt: skip
    with caplog.at_level(logging.WARNING, logger="morphogen"):
        res = homogenize(rough_layers(), MATS, properties=[], loadings=loads, tol=tol)
    assert caplog.text.count("does not bear the stress") == 2
    found = {name: res[f"{name}.periodic"].solution for name in loads}
    assert np.isnan(found["stress"].strain[2, 2]) and np.isnan(found["flux"].strain[2])
    assert found["no stress"].strain[2, 2] == 0.0 and found["no flux"].strain[2] == 0.0
    assert found["along"].strain[2, 2] == 0.0 and 0.0 < found["along"].strain[0, 0] < 0.05
    # and the tables take what has no value
    assert np.isnan(res["stress.periodic"].components()["E33"])


@pytest.mark.parametrize("kind", ["voxels", "mesh"])
def test_the_scalar_moduli_of_what_a_sample_does_not_bear(kind):
    """Exactly zero, as in the tensors, with the stresses of a strain that nothing holds: the
    scatter of the errors of the solver is not that of a medium."""
    names = ["bulk_modulus", "shear_modulus", "conductivity"]
    loads = {"pull": Loading.strain([0, 0, 0.01, 0, 0, 0])}

    def moduli(solid):
        sample = mg.VoxelImage(solid.astype(np.uint8), 1 / 6, periodic=True)
        if kind == "mesh":
            data = sample.data
            sample = box_mesh((6, 6, 6), upper=(1.0, 1.0, 1.0),
                              phase=lambda c: data[tuple((6 * c).astype(int).T)])  # fmt: skip
        found = homogenize(sample, MATS, properties=names, loadings=loads, tol=1e-3)
        return [found[f"{name}.periodic"] for name in names], found["pull.periodic"].solution

    grain, layer = np.zeros((2, 6, 6, 6), bool)
    grain[1:4, 1:4, 1:4] = layer[:, :, 2:4] = True
    scalars, pull = moduli(grain)
    assert all(one.value == one.energy == 0.0 and not one.response.any() for one in scalars)
    assert not pull.stress.any() and pull.energy == 0.0
    scalars, pull = moduli(layer)
    assert all(one.value > 0.0 for one in scalars) and not scalars[0].response[2].any()
    assert not pull.stress.any() and pull.energy == 0.0
