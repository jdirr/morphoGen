"""The grains of a part and their stresses from its homogenized analysis
(morphogen.structures.grains): their sizes and volumes, a part under a uniform stress, the
law of the largest against draws of the grains."""

import math
import types

import numpy as np
import pytest

from morphogen.homogenization.localization import Polycrystal
from morphogen.homogenization.materials import Material
from morphogen.io.cad import CadMesh
from morphogen.mesh.tetra import TET_FACES, TetMesh
from morphogen.structures import EffectiveMaterial, analyze, displacement, fixed
from morphogen.structures.grains import (
    LargestGrain,
    PartGrains,
    boundary_distance,
    graded_size,
    grain_stresses,
    hard_core_points,
    largest_grain,
    neighbour_scatter,
    part_grains,
)
from morphogen.structures.material import von_mises

_CRYSTAL = Material.cubic(259.6e3, 179.0e3, 109.6e3)
ALLOY = Polycrystal(Material(stiffness=_CRYSTAL.stiffness, expansion=13e-6))


def block(cells=(4, 3, 2), size=(4.0, 3.0, 2.0)):
    """The mesh of a box as a part (its six faces numbered 1 to 6: -x, +x, -y, +y, -z, +z),
    each cell cut into six tetrahedra, without a CAD kernel."""
    axes = [np.linspace(0, s, n + 1) for s, n in zip(size, cells, strict=True)]
    nodes = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    index = np.arange(len(nodes)).reshape([n + 1 for n in cells])
    elements = []
    for i, j, k in np.ndindex(*cells):
        c = index[i : i + 2, j : j + 2, k : k + 2]
        for path in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
            at = np.zeros(3, dtype=int)
            corner = [c[tuple(at)]]
            for axis in path:
                at[axis] = 1
                corner.append(c[tuple(at)])
            elements.append(corner)
    elements = np.array(elements)
    x = nodes[elements]
    volume = np.einsum(
        "ei,ei->e", np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), x[:, 3] - x[:, 0]
    )
    elements[volume < 0] = elements[volume < 0][:, [0, 2, 1, 3]]
    mesh = TetMesh(nodes, elements, np.zeros(len(elements), int), np.zeros(3), np.array(size))
    faces = elements[:, TET_FACES].reshape(-1, 3)
    owner, side = np.repeat(np.arange(len(elements)), 4), np.tile(np.arange(4), len(elements))
    ids = np.zeros(len(faces), int)
    for axis in range(3):
        for end, value in enumerate((0.0, size[axis])):
            ids[np.all(np.isclose(nodes[faces][:, :, axis], value), axis=1)] = 2 * axis + end + 1
    keep = ids > 0
    solid = types.SimpleNamespace(name="block")
    body = types.SimpleNamespace(
        solids=[solid],
        bounds=(np.zeros(3), np.array(size)),
        unit="millimeter",
        boundary_faces=list(range(1, 7)),
    )
    return CadMesh(mesh, faces[keep], ids[keep], owner[keep], side[keep], body)


def stretched(part, material, strain=1e-3, **options):
    """The part stretched along x, free to contract: a uniform stress."""
    x = part.mesh.nodes
    corner = np.flatnonzero(np.all(np.isclose(x, 0.0), axis=1))
    edge = np.flatnonzero(np.isclose(x[:, 0], 0) & np.isclose(x[:, 2], 0) & (x[:, 1] > 0))
    assert len(corner) == 1 and len(edge)
    length = part.mesh.upper[0]
    conditions = [
        fixed({"plane": {"x": "min"}}, "x"),
        fixed({"point": [0.0, 0.0, 0.0]}, "xyz"),
        fixed({"point": x[edge[-1]].tolist()}, "z"),
        displacement({"plane": {"x": "max"}}, [strain * length, None, None]),
    ]
    return analyze(part, material, conditions, local=False, **options)


def test_hard_core_points():
    n = 400
    x = hard_core_points(n, 0.6, seed=1)
    d = (x[:, None] - x[None] + 0.5) % 1.0 - 0.5
    r = np.linalg.norm(d, axis=2)
    np.fill_diagonal(r, 9)
    assert r.min() >= 0.6 * (6 / (math.pi * n)) ** (1 / 3)
    assert np.array_equal(x, hard_core_points(n, 0.6, seed=1))
    with pytest.raises(ValueError, match="smaller one"):
        hard_core_points(100, 1.1, seed=0)


def test_boundary_distance_and_graded_size():
    part = block()
    points = np.array([[2.0, 1.5, 1.0], [0.1, 1.5, 1.0], [3.7, 2.8, 0.9]])
    assert np.allclose(boundary_distance(part, points), [1.0, 0.1, 0.2])
    assert np.allclose(boundary_distance(part, points, faces=[1]), points[:, 0])
    size = graded_size(part, 0.2, 0.8, 0.5, faces=[1])
    x = part.mesh.nodes[:, 0]
    assert np.allclose(size, 0.2 + 0.6 * np.minimum(x / 0.5, 1))
    with pytest.raises(ValueError, match="no face"):
        boundary_distance(part, points, faces=[9])


def test_grains_of_a_part():
    """As many grains as the size asks for, their volumes that of the part, apart by the hard
    core, their centroids inside, those of the surface among those near it."""
    part = block()
    grains = part_grains(part, 0.5, polycrystal=ALLOY, seed=2, samples=100)
    assert abs(len(grains) - 24.0 / (math.pi / 6 * 0.5**3)) <= 1.0
    assert grains.volumes.sum() == pytest.approx(24.0, rel=1e-12)
    assert grains.diameters.mean() == pytest.approx(0.5, rel=0.03)
    assert np.allclose(np.asarray(grains.overlap.sum(axis=0)).ravel(), part.mesh.volumes())
    d = np.linalg.norm(grains.seeds[:, None] - grains.seeds[None], axis=2)
    np.fill_diagonal(d, 9)
    assert d.min() >= 0.6 * 0.5
    depth = boundary_distance(part, grains.centres)
    assert np.all((grains.centres > 0) & (grains.centres < [4, 3, 2]))
    assert depth[grains.surface].max() < 0.5 and depth[~grains.surface].min() > 0.1
    again = part_grains(part, 0.5, polycrystal=ALLOY, seed=2, samples=100)
    assert np.array_equal(again.orientations, grains.orientations)
    assert len(part_grains(part, None, centres=[[1.0, 1, 1], [3, 1, 1]], seed=0)) == 2
    with pytest.raises(ValueError, match="size of the grains"):
        part_grains(part, None)
    with pytest.raises(ValueError, match="one for each"):
        part_grains(part, 0.5, orientations=np.zeros((3, 3)), seed=0)


def test_graded_grains():
    """The number of grains follows the integral of ``6 / (π D³)`` and their sizes the
    position."""
    part = block((8, 3, 2))
    grains = part_grains(part, lambda x: 0.3 + 0.1 * x[:, 0], seed=3, samples=60)
    expected = 6 / math.pi * 6.0 * (0.3**-2 - 0.7**-2) / 0.2
    assert len(grains) == pytest.approx(expected, rel=0.01)
    local = 0.3 + 0.1 * grains.centres[:, 0]
    for low in (0.0, 1.0, 2.0, 3.0):
        here = (grains.centres[:, 0] >= low) & (grains.centres[:, 0] < low + 1)
        mean = grains.volumes[here].mean() ** (1 / 3)
        assert mean == pytest.approx(
            (local[here] ** 3).mean() ** (1 / 3) * (math.pi / 6) ** (1 / 3), rel=0.06
        )


def test_stresses_of_a_uniform_part():
    """A part under a uniform tension: each grain alone has the self-consistent stress of its
    orientation, the resolved shears are those of the tensor, the mean stress is the
    macroscopic one."""
    part = block()
    result = stretched(part, ALLOY.effective())
    young = 1 / np.linalg.inv(ALLOY.stiffness)[0, 0]
    assert np.allclose(result.stress, [1e-3 * young, 0, 0, 0, 0, 0], atol=1e-6 * young)
    grains = part_grains(part, 0.45, polycrystal=ALLOY, seed=4, samples=100)
    alone = grain_stresses(result, grains, neighbours=False)
    e = np.linalg.solve(ALLOY.stiffness, [1e-3 * young, 0, 0, 0, 0, 0])
    exact = ALLOY.localize(e, grains.orientations)
    assert np.allclose(alone.stress, exact.stress, rtol=0, atol=1e-5 * young)
    near = grain_stresses(result, grains)
    share = grains.volumes / grains.volumes.sum()
    assert share @ near.stress[:, 0] == pytest.approx(1e-3 * young, rel=0.02)
    spread = np.log(near.von_mises / alone.von_mises).std()
    assert 0.03 < spread < 0.12
    tau, normal = near.resolved_shears()
    assert tau.shape == (len(grains), 12)
    # the invariants: the shear on the octahedral systems against the tensor, grain by grain
    from morphogen.homogenization.crystal import slip_systems
    from morphogen.orientations import euler_to_matrix

    n, m = slip_systems("octahedral")
    g = euler_to_matrix(grains.orientations[7:8])[0]
    s = near.stress[7][np.array([[0, 5, 4], [5, 1, 3], [4, 3, 2]])]
    assert np.allclose(tau[7], [(g.T @ a) @ s @ (g.T @ b) for a, b in zip(n, m, strict=True)])
    assert np.allclose(normal[7], [(g.T @ a) @ s @ (g.T @ a) for a in n])
    assert np.allclose(near.measure("octahedral"), np.abs(tau).max(axis=1))
    assert np.all(near.measure("octahedral") <= near.von_mises / math.sqrt(3) * 1.16)
    top = near.highest(3)
    assert top[0]["von_mises"] == pytest.approx(near.von_mises.max())
    assert top[0]["von_mises"] >= top[1]["von_mises"] >= top[2]["von_mises"]
    assert near.summary()["grains"] == len(grains)


def test_a_hot_part_free_of_stress(tmp_path):
    """A cubic polycrystal heated uniformly and held nowhere it does not have to be: no
    stress in its grains; and the table of the grains."""
    part = block()
    conditions = [
        fixed({"point": [0.0, 0, 0]}, "xyz"),
        fixed({"point": [4.0, 0, 0]}, "yz"),
        fixed({"point": [0.0, 3.0, 0]}, "z"),
    ]
    result = analyze(
        part, ALLOY.effective(), conditions, temperature=120.0, reference=20.0, local=False
    )
    grains = part_grains(part, 0.8, seed=1, samples=50)
    stresses = grain_stresses(result, grains)
    assert np.allclose(stresses.changes, 100.0)
    assert stresses.von_mises.max() < 1e-6 * ALLOY.stiffness[0, 0] * 1.3e-3
    path = stresses.write(tmp_path / "grains.csv")
    lines = path.read_text().splitlines()
    assert lines[0].startswith("x,y,z,diameter") and len(lines) == len(grains) + 1


def test_the_material_must_be_the_polycrystal():
    part = block()
    result = stretched(part, EffectiveMaterial.isotropic(200e3, 0.3))
    grains = part_grains(part, 0.8, seed=1, samples=20)
    with pytest.raises(ValueError, match="one polycrystal"):
        grain_stresses(result, grains)
    turned = ALLOY.effective().turned({"axis": [0, 0, 1], "angle": 30})
    with pytest.raises(ValueError, match="axes of the part"):
        grain_stresses(stretched(part, turned), grains)
    with pytest.raises(ValueError, match="grain of each element"):
        PartGrains.of_mesh(part)


@pytest.mark.parametrize("measure", ["von_mises", "octahedral"])
def test_law_of_the_largest(measure):
    """Under a uniform stress, the largest of ``N`` independent grains: its law against the
    distribution of the largest of draws of ``N`` orientations (Kolmogorov and Smirnov)."""
    part = block()
    result = stretched(part, ALLOY.effective())
    grains = part_grains(part, 0.9, seed=1, samples=20)
    n = len(grains)
    law = largest_grain(result, grains, measure=measure, orientations=20000, seed=7)
    assert law.grains == n
    e = result.strains()[0]
    rng = np.random.default_rng(8)
    draws = 2000
    angles = ALLOY.draw(rng, draws * n)
    stress = ALLOY.localize(e, angles).stress
    made = types.SimpleNamespace(orientations=angles)
    from morphogen.structures.grains import GrainStresses

    values = GrainStresses(made, ALLOY, None, stress, None, None).measure(measure)
    largest = np.sort(values.reshape(draws, n).max(axis=1))
    empirical = (np.arange(draws) + 0.5) / draws
    assert np.abs(law.cdf(largest) - empirical).max() < 1.95 / math.sqrt(draws) + 0.03
    assert law.quantile(0.5) == pytest.approx(np.median(largest), rel=2e-3)
    assert law.cdf(law.quantile(0.3)) == pytest.approx(0.3, abs=0.03)
    # by the size: a grain count that is not whole
    sized = largest_grain(result, 0.9, measure=measure, orientations=20000, seed=7)
    assert sized.grains == pytest.approx(24 / (math.pi / 6 * 0.9**3), rel=1e-9)
    assert sized.quantile() == pytest.approx(law.quantile(), rel=5e-3)


def test_law_of_the_largest_with_neighbours():
    """The scatter of the neighbours, log-normal: against draws; it moves the largest up."""
    part = block()
    result = stretched(part, ALLOY.effective())
    grains = part_grains(part, 0.9, seed=1, samples=20)
    n, scatter = len(grains), 0.07
    law = largest_grain(result, grains, scatter=scatter, orientations=20000, seed=7)
    rng = np.random.default_rng(9)
    draws = 2000
    stress = ALLOY.localize(result.strains()[0], ALLOY.draw(rng, draws * n)).stress
    values = von_mises(stress) * np.exp(scatter * rng.standard_normal(draws * n))
    largest = np.sort(values.reshape(draws, n).max(axis=1))
    for q in (0.1, 0.5, 0.9):
        assert law.quantile(q) == pytest.approx(np.quantile(largest, q), rel=6e-3)
    assert law.quantile() > 1.05 * largest_grain(result, grains).quantile()
    with pytest.raises(ValueError, match="between 0 and 1"):
        LargestGrain(np.array([1.0, 2]), np.array([-1.0, 0]), 1, "von_mises").quantile(1.0)


def test_neighbour_scatter():
    assert 0.05 < neighbour_scatter(ALLOY, grains=400, seed=0) < 0.12
    assert neighbour_scatter(Polycrystal(Material(young=200.0, poisson=0.3)), grains=50) < 1e-9
