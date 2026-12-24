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
from morphogen.homogenization import VOID, Loading, Material, homogenize, make_problem
from morphogen.homogenization.connections import (
    among,
    basis,
    bears,
    condensed,
    definite,
    held_by_elements,
    held_by_voxels,
    projected,
)
from morphogen.homogenization.elements import VOIGT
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
    """The fluctuations that the conditions at the boundary of a box of cells allow, as matrices
    nodes x unknowns: the same at the translates of a node, at its antipode, or none."""
    node = np.rint(nodes / spacing).astype(int)
    face = np.any((node == 0) | (node == shape), axis=1)
    antipode = np.where(face[:, None], shape - node, node)
    first = [min(pair) for pair in zip(node.tolist(), antipode.tolist(), strict=True)]
    size = spacing * shape
    out = {}
    for name, key, where in (("periodic", node % shape, {"periods": np.diag(size)}),
                             ("antipodal", first, {"centre": 0.5 * size})):  # fmt: skip
        unknown = np.unique(key, axis=0, return_inverse=True)[1].reshape(-1)
        out[name] = sp.csr_matrix((np.ones(len(node)), (np.arange(len(node)), unknown))), where
    inside = np.flatnonzero(~face)
    out["kubc"] = sp.csr_matrix((np.ones(inside.size), (inside, np.arange(inside.size))),
                                shape=(len(node), inside.size)), {}  # fmt: skip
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
                held = held_by_elements(mesh.nodes, mesh.elements, t, elastic=elastic, **where)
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
