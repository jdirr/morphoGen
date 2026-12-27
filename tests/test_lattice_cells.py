"""Strut lattices: cells of three edges, and the fluorite, truncated cube, isotruss and
Weaire-Phelan cells (theory.md §411)."""

import itertools
import math

import numpy as np
import pytest
from scipy.spatial import ConvexHull, HalfspaceIntersection

import morphogen as mg
from morphogen.design.frames import Framework
from morphogen.homogenization import Material, homogenize
from morphogen.homogenization.hierarchy_buckling import lattice_levels
from morphogen.lattices import effective_stiffness, lattice_structure
from morphogen.models import RandomLattice, StrutLattice
from morphogen.models.base import model_from_config
from morphogen.models.design import PARENT_COORDINATION
from morphogen.models.lattice import (
    CELLS,
    lattice_struts,
    periodic_struts,
    unit_cell_struts,
)

#: The thinner struts of Messner's isotruss: the area of those along the axes over that of
#: the diagonals
RATIO = 4.0 / (3.0 * math.sqrt(3.0))
S = 2.0 ** (7.0 / 3.0)


def _frame_stiffness(families, radius, cell_size=1.0, **options):
    structure = lattice_structure((1, 1, 1), cell_size, families, radius)
    return effective_stiffness(structure, {"young": 1.0, "poisson": 0.3}, **options).stiffness


@pytest.mark.parametrize(
    ("cell", "nodes", "bars", "length", "floppy"),
    [
        ("fluorite", 12, 32, 8.0 * math.sqrt(3.0), 5),
        ("truncated_cube", 6, 15, 15.0 * (math.sqrt(2.0) - 1.0), 3),
        ("isotruss", 2, 14, 6.0 + 4.0 * math.sqrt(3.0), 0),
        ("weaire_phelan", 46, 92, 21.400608, 5),
    ],
)
def test_topology(cell, nodes, bars, length, floppy):
    """The nodes and the struts per cell, their length, their coordination and the floppy
    macroscopic strains of the pin-jointed framework (none: stretching-dominated)."""
    for n in (1, 2):
        frame = Framework.lattice(cell, n)
        assert (frame.n_nodes, frame.n_bars) == (nodes * n**3, bars * n**3)
        assert np.linalg.norm(frame.vectors(), axis=1).sum() == pytest.approx(length * n**3)
    assert Framework.lattice(cell).rigidity()["floppy_strains"] == floppy
    assert StrutLattice(cell=cell, cell_size=2.0, strut_radius=0.1).length_density == (
        pytest.approx(length / 4.0)
    )
    # each strut once in a periodic box (those across its faces whole)
    unit = mg.Domain.cube(1.0)
    start, _ = periodic_struts(*lattice_struts(cell, 1.0, unit.lower, unit.upper), unit)
    assert len(start) == bars
    # the pieces of a cell lie in its cube
    pieces = unit_cell_struts(cell)
    assert pieces.min() >= 0.0 and pieces.max() <= 1.0


def test_parent_coordination():
    """The coordination of every named cell, and the theory of the random lattice."""
    assert set(PARENT_COORDINATION) == set(CELLS)
    for cell in CELLS:
        value = Framework.lattice(cell).coordination()
        assert PARENT_COORDINATION[cell] == pytest.approx(value)
        theory = RandomLattice(cell=cell, strut_radius=0.05).theory()
        assert theory["parent_coordination"] == pytest.approx(value)


def test_fluorite_is_the_rhombic_dodecahedron_moved():
    """The two cells are one lattice, moved by half an edge."""
    unit = mg.Domain.cube(1.0)

    def struts(cell, shift):
        start, end = lattice_struts(cell, 1.0, unit.lower, unit.upper)
        start, end = periodic_struts(start + shift, end + shift, unit)
        return {tuple(np.round(row, 9)) for row in np.hstack([start, end]) + 0.0}

    assert struts("fluorite", [0.0, 0.0, 0.5]) == struts("rhombic_dodecahedron", 0.0)


def test_weaire_phelan_cells_have_equal_volumes():
    """The nodes of the cell are the vertices of a partition of space into eight convex
    cells of volume 1/8 around the sites of the A15 structure, two of 12 faces and six of
    14: the power diagram of the sites, computed by the intersection of half-spaces."""
    a15 = [(0, 0, 0), (0.5, 0.5, 0.5), (0.25, 0.5, 0), (0.75, 0.5, 0), (0, 0.25, 0.5),
           (0, 0.75, 0.5), (0.5, 0, 0.25), (0.5, 0, 0.75)]  # fmt: skip
    sites = np.array(a15, dtype=float)
    weight = np.array([(S - 5.0) / 16.0] * 2 + [0.0] * 6)
    shifts = np.array(list(itertools.product((-1, 0, 1), repeat=3)), dtype=float)
    others = (sites[None] + shifts[:, None]).reshape(-1, 3)
    others_weight = np.tile(weight, len(shifts))
    vertices, faces = [], []
    for site, w in zip(sites, weight, strict=True):
        d = others - site
        near = (np.linalg.norm(d, axis=1) > 1e-9) & (np.linalg.norm(d, axis=1) < 1.3)
        normal = 2.0 * d[near]
        offset = np.sum(others[near] ** 2, axis=1) - site @ site - others_weight[near] + w
        cell = HalfspaceIntersection(np.column_stack([normal, -offset]), site)
        hull = ConvexHull(cell.intersections)
        assert hull.volume == pytest.approx(1.0 / 8.0, rel=1e-9)
        faces.append(len(np.unique(np.round(hull.equations, 6), axis=0)))
        vertices.append(cell.intersections)
    assert faces == [12, 12, 14, 14, 14, 14, 14, 14]
    found = np.unique(np.mod(np.round(np.vstack(vertices), 7), 1.0), axis=0)
    nodes = Framework.lattice("weaire_phelan").nodes
    assert len(found) == len(nodes) == 46
    assert np.allclose(np.unique(np.mod(np.round(nodes, 7), 1.0), axis=0), found, atol=1e-6)


def test_isotruss():
    """Thin struts work as a truss: of one radius, the anisotropy ratio of the isotruss is
    4 / (3 sqrt(3)); with the struts along the axes thinner by that ratio of areas, the
    stiffness is Messner's isotropic one, E rho / 15 (3 on the diagonal, 1 beside)."""
    r = 1e-3
    c = _frame_stiffness("isotruss", r, joints="none")
    assert 2.0 * c[3, 3] / (c[0, 0] - c[0, 1]) == pytest.approx(RATIO, rel=1e-4)
    axes = [[0.5, 0.5, 0.5, *(0.5 + 0.5 * s * e)] for e in np.eye(3) for s in (-1.0, 1.0)]
    families = ["bcc", "cubic", {"cell": "custom", "struts": axes}]
    c = _frame_stiffness(families, [r, r * RATIO**0.5, r * RATIO**0.5], joints="none")
    density = 20.0 / math.sqrt(3.0) * math.pi * r * r
    expected = np.diag([2.0, 2.0, 2.0, 1.0, 1.0, 1.0])
    expected[:3, :3] += 1.0
    assert np.allclose(15.0 * c / density, expected, atol=1e-3)


@pytest.mark.parametrize("cell", ["bcc", "fluorite", "truncated_cube", "isotruss", "weaire_phelan"])
def test_three_edges_against_the_structure(cell):
    """The model on a stretched cell is the structure of cells of the same edges, voxel
    for voxel, and its fraction the one announced."""
    edges, r = (1.0, 0.8, 1.3), 0.07
    domain = mg.Domain((2.0, 0.8, 1.3), periodic=True)
    model = StrutLattice(cell=cell, cell_size=edges, strut_radius=r)
    image = model.generate(domain, seed=1).voxelize((80, 32, 52)).data
    # (the middle cell of a block, clear of its ends)
    block = lattice_structure((3, 3, 3), edges, cell, r, origin=(-1.0, -0.8, -1.3)).realization()
    window = mg.Domain((1.0, 0.8, 1.3), periodic=False)
    inner = block.voxelize(grid=mg.Grid(window, (40, 32, 52))).data
    assert np.array_equal(image[:40], inner) and np.array_equal(image[40:], inner)
    assert model.theory()["volume_fraction"] == pytest.approx(image.mean(), abs=0.004)
    assert model.expected_count(domain) == pytest.approx(2.0)


def test_three_edges_of_a_cube():
    """Three equal edges are one edge, to the last bit; the closed form of the cubic cell
    for three edges against a count of voxels; a custom cell of the same struts."""
    one = StrutLattice(cell="bcc", cell_size=1.3, volume_fraction=0.2)
    three = StrutLattice(cell="bcc", cell_size=(1.3, 1.3, 1.3), volume_fraction=0.2)
    assert one.radius == three.radius and one.theory() == three.theory()
    edges, r = (1.0, 1.5, 2.0), 0.15
    model = StrutLattice(cell="cubic", cell_size=edges, strut_radius=r)
    exact = (math.pi * r * r * 4.5 - 8.0 * math.sqrt(2.0) * r**3) / 3.0
    assert model.theory()["volume_fraction"] == pytest.approx(exact, rel=1e-12)
    struts = [[0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1]]
    custom = StrutLattice(cell="custom", struts=struts, cell_size=edges, strut_radius=r)
    assert custom.theory()["volume_fraction"] == pytest.approx(exact, rel=5e-3)
    assert model.length_density == pytest.approx(4.5 / 3.0)


def test_three_edges_options():
    """The radius of a fraction, hollow struts, a gradient and a rotation on a stretched
    cell, read from a configuration."""
    config = {"type": "strut_lattice", "cell": "bcc", "cell_size": [1.0, 1.0, 1.25]}
    domain = mg.Domain((1.0, 1.0, 1.25), periodic=True)
    solid = model_from_config({**config, "volume_fraction": 0.2})
    image = solid.generate(domain, 1).voxelize((64, 64, 80))
    assert image.data.mean() == pytest.approx(0.2, abs=5e-3)
    hollow = model_from_config({**config, "volume_fraction": 0.12, "wall_thickness": 0.05})
    image = hollow.generate(domain, 1).voxelize((64, 64, 80))
    assert image.data.mean() == pytest.approx(0.12, abs=0.01)
    free = mg.Domain((2.0, 2.0, 2.5), periodic=False)
    graded = model_from_config({**config, "radius_gradient": [0.05, 0.15], "gradient_axis": 2})
    data = graded.generate(free, 1).voxelize((48, 48, 60)).data
    assert data.mean() == pytest.approx(graded.theory()["volume_fraction"], abs=0.02)
    assert data[:, :, :15].mean() < 0.5 * data[:, :, -15:].mean()
    # a quarter turn about z is the same lattice; one about x lays the long edge along y
    turned = model_from_config({**config, "strut_radius": 0.1, "rotation": [0, 90, 0]})
    a = turned.generate(mg.Domain((2.0, 2.5, 2.0), periodic=False), 1).voxelize((40, 50, 40)).data
    b = model_from_config({**config, "strut_radius": 0.1})
    b = b.generate(mg.Domain((2.0, 2.0, 2.5), origin=(-1.0, -1.0, -1.25), periodic=False), 1)
    assert np.array_equal(a, b.voxelize((40, 40, 50)).data.transpose(0, 2, 1))


def test_stretched_cell_stiffness():
    """The stiffness of a stretched bcc cell, solid (FFT) and as a frame of beams with
    their joints: the same anisotropy within 5 %, the values within 15 %."""
    edges = (1.0, 1.0, 1.25)
    model = StrutLattice(cell="bcc", cell_size=edges, strut_radius=0.08)
    image = model.generate(mg.Domain(edges, periodic=True), 1).voxelize((32, 32, 40))
    materials = {0: Material(void=True), 1: Material(young=1.0, poisson=0.3)}
    out = homogenize(image, materials, bcs=["periodic"], properties=["stiffness"], solver="fft",
                     tol=1e-3)  # fmt: skip
    solid = out["stiffness.periodic"]["tensor"]
    frame = _frame_stiffness("bcc", 0.08, edges)
    assert solid[2, 2] / solid[0, 0] == pytest.approx(frame[2, 2] / frame[0, 0], rel=0.05)
    assert np.allclose(np.diag(solid), np.diag(frame), rtol=0.15)
    assert solid[2, 2] > 1.5 * solid[0, 0]


def test_errors():
    with pytest.raises(ValueError, match="cell_size"):
        StrutLattice(cell="bcc", cell_size=(1.0, 2.0), strut_radius=0.1)
    with pytest.raises(ValueError, match="half the cell"):
        StrutLattice(cell="bcc", cell_size=(1.0, 1.0, 0.3), strut_radius=0.2)
    with pytest.raises(ValueError, match="already"):
        StrutLattice(cell="isotruss", strut_radius=0.1, reinforcement="axis")
    with pytest.raises(ValueError, match="whole number"):
        StrutLattice(cell="bcc", cell_size=(1.0, 1.0, 1.25), strut_radius=0.1).generate(
            mg.Domain.cube(2.0), 1
        )
    levels = {"type": "hierarchy", "frames": ["members"], "models": [
        {"type": "strut_lattice", "cell": "cubic", "cell_size": [2.0, 2.0, 3.0],
         "strut_radius": 0.2},
        {"type": "strut_lattice", "cell": "octet", "cell_size": 0.2, "strut_radius": 0.02},
    ]}  # fmt: skip
    with pytest.raises(ValueError, match="cubic cell"):
        lattice_levels(model_from_config(levels))
