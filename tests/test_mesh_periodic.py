"""Periodic meshes of any shape: the links of their nodes by the periods of their lattice
(the multi-point constraints of the periodic element) and the meshes of whole cells of
power diagrams of oblique lattices of the plane and of space, and of whole grains in
space."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

import morphogen as mg
from helpers import box_mesh
from morphogen.mesh.conforming import has_mmg
from morphogen.mesh.periodic import (
    as_periods,
    boundary_nodes,
    cell_measure,
    free_edges,
    lattice_coordinates,
    mesh_links,
    mesh_periods,
    periodic_links,
    random_germs,
    reduce_periods,
    whole_cell_mesh,
)
from morphogen.mesh.tetra import TetMesh

OBLIQUE = np.array([[1.0, 0.1], [0.35, 0.8]])
HEXAGONAL = np.array([[1.0, 0.0], [0.5, np.sqrt(3) / 2]])
TRICLINIC = np.array([[1.0, 0.1, 0.05], [0.35, 0.8, 0.1], [0.2, -0.3, 0.9]])
FCC = 0.5 * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
needs_mmg = pytest.mark.skipif(not has_mmg(), reason="MMG (pymmg) is not installed")


def test_a_reduced_basis_of_a_lattice_of_the_plane():
    skew = np.array([[1.0, 0.0], [7.3, 0.5]])  # the lattice of (1, 0) and (0.3, 0.5)
    reduced, m = reduce_periods(skew)
    assert np.allclose(reduced, m @ skew, atol=1e-12)
    assert abs(round(np.linalg.det(m))) == 1 and np.issubdtype(m.dtype, np.integer)
    lengths = np.linalg.norm(reduced, axis=1)
    # (the shortest vector, then the shortest independent one: (1, 0) - (0.3, 0.5))
    assert lengths[0] == pytest.approx(np.hypot(0.3, 0.5))
    assert lengths[1] == pytest.approx(np.hypot(0.7, 0.5))
    assert abs(reduced[0] @ reduced[1]) <= 0.5 * reduced[0] @ reduced[0] + 1e-12
    assert cell_measure(reduced) == pytest.approx(cell_measure(skew)) == pytest.approx(0.5)
    space = np.eye(3)
    assert np.array_equal(reduce_periods(space)[0], space)
    coords = lattice_coordinates([[1.35, 0.9]], OBLIQUE)
    assert np.allclose(coords, [[1.0, 1.0]])
    with pytest.raises(ValueError, match="independent"):
        as_periods([[1.0, 0.0], [2.0, 0.0]])
    with pytest.raises(ValueError, match="dimension 3"):
        as_periods([[1.0, 0.0], [0.0, 1.0]], 3)


def test_a_reduced_basis_of_a_lattice_of_space():
    """Lenstra, Lenstra and Lovasz: a skewed basis of the cubic lattice reduced to the
    unit vectors, a basis of the face-centred cubic one to its shortest vectors; the
    classes of translates of points found in any basis."""
    from morphogen.mesh.polyhedra import lattice_classes

    skew = np.array([[1.0, 0.0, 0.0], [5.0, 1.0, 0.0], [3.0, 7.0, 1.0]])
    reduced, m = reduce_periods(skew)
    assert np.allclose(reduced, m @ skew, atol=1e-12)
    assert abs(round(np.linalg.det(m))) == 1 and np.issubdtype(m.dtype, np.integer)
    assert np.allclose(np.abs(reduced) @ np.abs(reduced).T, np.eye(3))  # (+-) unit vectors
    sheared = np.array([[1, 0, 0], [3, 1, 0], [-2, 4, 1]]) @ FCC
    reduced, m = reduce_periods(sheared)
    assert np.allclose(reduced, m @ sheared, atol=1e-12)
    assert np.allclose(np.linalg.norm(reduced, axis=1), np.sqrt(0.5))
    assert cell_measure(reduced) == pytest.approx(cell_measure(FCC)) == pytest.approx(0.25)
    rng = np.random.default_rng(0)
    points = rng.random((5, 3))
    n = rng.integers(-3, 4, size=(5, 3))
    labels, shift = lattice_classes(np.vstack([points, points + n @ sheared]), sheared, 1e-9)
    assert np.array_equal(labels[:5], labels[5:]) and len(np.unique(labels)) == 5
    assert np.array_equal(shift[5:] - shift[:5], n)


def test_whole_cells_of_a_lattice_of_space_whatever_its_basis():
    """The whole cells of germs repeated by a lattice of space: those of the unit lattice
    in any of its bases are the cells of the periodic box; their volumes sum to the
    measure of the cell of the lattice; each facet bounding their union is the translate
    of another by the period of its neighbour."""
    from morphogen.mesh.polyhedra import periodic_cells

    germs = np.random.default_rng(1).random((20, 3))
    box = periodic_cells(germs).cell_volumes(20)
    assert np.allclose(periodic_cells(germs, periods=np.eye(3)).cell_volumes(20), box,
                       rtol=0, atol=1e-14)  # fmt: skip
    sheared = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [-2.0, 3.0, 1.0]])
    assert np.allclose(periodic_cells(germs, periods=sheared).cell_volumes(20), box,
                       rtol=0, atol=1e-12)  # fmt: skip
    g = random_germs(30, TRICLINIC, seed=2)
    weights = np.random.default_rng(3).random(30) * 2e-3
    cx = periodic_cells(g, weights, periods=TRICLINIC)
    assert cx.n_pieces == 30 and np.allclose(cx.periods, TRICLINIC)
    assert cx.piece_volumes().sum() == pytest.approx(cell_measure(TRICLINIC), rel=1e-12)
    outer = np.flatnonzero(cx.facet_pieces[:, 1] < 0)
    centres = np.array([cx.vertices[cx.facets[f]].mean(axis=0) for f in outer])
    tree = cKDTree(centres)
    for k, f in enumerate(outer):
        offset = cx.facet_shift[f] @ TRICLINIC
        dist, j = tree.query(centres[k] - offset)
        assert dist < 1e-12
        loop = cx.vertices[cx.facets[outer[j]]]
        assert np.max(cKDTree(loop).query(cx.vertices[cx.facets[f]] - offset)[0]) < 1e-12
        assert np.array_equal(cx.facet_shift[outer[j]], -cx.facet_shift[f])


def test_the_links_of_a_box_are_its_classes_of_translates():
    """A box of 3 x 3 x 3 cells: the nodes of the faces in pairs, those of the edges in
    fours, the corners in one class of eight; each slave the image of its master, the
    same links as those of the mesh of the box."""
    mesh = box_mesh((3, 3, 3), upper=(1.0, 1.0, 1.0))
    links = mesh_links(mesh)
    assert np.allclose(mesh_periods(mesh), np.eye(3))
    assert links.residual(mesh.nodes) < 1e-12
    sizes = np.bincount(np.bincount(links.master))
    # the classes by their slaves: 12 of the faces (1), 6 of the edges (3), the corners (7)
    assert sizes[1] == 12 and sizes[3] == 6 and sizes[7] == 1 and links.classes() == 19
    assert len(links) == 12 + 18 + 7
    assert np.all(links.master < links.slave)
    slave, master, _ = mesh.periodic_links()
    assert set(zip(links.slave.tolist(), links.master.tolist(), strict=True)) == set(
        zip(slave.tolist(), master.tolist(), strict=True)
    )
    owner = links.masters(mesh.n_nodes)
    assert np.all(owner[links.slave] == links.master)
    assert np.all(owner[np.setdiff1d(np.arange(mesh.n_nodes), links.slave)] >= 0)
    assert links.to_dict()["shift"] == links.shift.tolist()


def test_links_of_points_of_an_oblique_lattice_in_any_basis():
    rng = np.random.default_rng(2)
    points = rng.random((20, 2)) @ OBLIQUE
    shifts = rng.integers(-2, 3, size=(20, 2))
    shifts[np.all(shifts == 0, axis=1)] = [1, -1]  # (images, not the same points)
    nodes = np.vstack([points, points + shifts @ OBLIQUE])
    links = periodic_links(nodes, OBLIQUE)
    assert len(links) == 20 and links.residual(nodes) < 1e-12
    assert np.array_equal(np.sort(links.slave), np.arange(20, 40))
    assert np.array_equal(links.shift, shifts[links.slave - 20])
    # another basis of the same lattice: the same classes, other integer shifts
    other = np.array([[1, 0], [1, 1]]) @ OBLIQUE
    again = periodic_links(nodes, other)
    assert np.array_equal(np.sort(again.slave), np.arange(20, 40))
    assert again.residual(nodes) < 1e-12
    # the same position twice is no translate
    with pytest.raises(ValueError, match="same position"):
        periodic_links(np.vstack([nodes, nodes[:1]]), OBLIQUE)


@pytest.mark.parametrize("periods", [HEXAGONAL, OBLIQUE], ids=["hexagonal", "oblique"])
@pytest.mark.parametrize("order", [1, 2])
def test_whole_cells_of_a_lattice_of_the_plane(periods, order):
    """The whole cells of the Voronoi diagram of germs repeated by the lattice tile it:
    their area is that of the cell of the lattice, their boundary edges come in pairs of
    translates with the same nodes, every element is in the cell of one germ."""
    germs = random_germs(14, periods, seed=5)
    mesh = whole_cell_mesh(germs, periods, size=0.08, order=order, phases=np.arange(14) % 3)
    assert mesh.metadata["whole"] and np.allclose(mesh.metadata["periods"], periods)
    assert np.allclose(mesh_periods(mesh), periods)
    assert np.abs(mesh.areas()).sum() == pytest.approx(cell_measure(periods), rel=1e-9)
    links = mesh_links(mesh)
    assert links.residual(mesh.nodes) < 1e-9
    linked = np.zeros(mesh.n_nodes, dtype=bool)
    linked[links.slave] = linked[links.master] = True
    assert linked[boundary_nodes(mesh)].all()
    assert mesh.metadata["links"] == len(links)
    edges = free_edges(mesh.elements)
    if order == 2:
        assert edges.shape[1] == 3
    # each free edge has a translate among the free edges
    master = links.masters(mesh.n_nodes)
    keys = {tuple(sorted(master[e[:2]].tolist())) for e in edges}
    assert len(keys) == len(edges) // 2
    assert np.array_equal(np.unique(mesh.cell), np.arange(14))
    assert np.array_equal(mesh.phase, (np.arange(14) % 3)[mesh.cell])
    # the cell of each germ is the region of the points nearest to it and its images
    centres = mesh.nodes[mesh.elements[:, :3]].mean(axis=1)
    images = np.array([[i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)]) @ periods
    frac = germs @ np.linalg.inv(periods)
    inside = (frac - np.floor(frac)) @ periods
    d = np.linalg.norm(centres[:, None, None] - inside[None, :, None] - images[None, None],
                       axis=-1).min(axis=2)  # fmt: skip
    assert np.array_equal(d.argmin(axis=1), mesh.cell)


def test_whole_cells_of_a_seeded_tessellation_in_the_plane():
    """A tessellation of coplanar germs: its periods, phases and the crystals of its
    grains (cells of several germs)."""
    from morphogen.models.seeded import SeededLaguerre

    micro = SeededLaguerre(dimension=2, aspect_ratio=2.0, crystal_orientations=True).generate(
        mg.Domain(size=(3.0, 3.0, 0.1), periodic=True), seed=3
    )
    mesh = whole_cell_mesh(micro, size=0.2)
    assert np.allclose(mesh.metadata["periods"], np.diag([3.0, 3.0]))
    assert np.abs(mesh.areas()).sum() == pytest.approx(9.0, rel=1e-9)
    assert mesh.cell.max() < micro.n_grains and len(mesh.orientations) == micro.n_grains
    with pytest.raises(ValueError, match="periods"):
        whole_cell_mesh(random_germs(5, OBLIQUE, seed=0), size=0.1)
    with pytest.raises(ValueError, match="one per germ"):
        whole_cell_mesh(random_germs(5, OBLIQUE, seed=0), OBLIQUE, size=0.1,
                        orientations=np.zeros((3, 3)))  # fmt: skip


def test_whole_grains_in_space_are_linked_alike():
    """The mesh of whole grains of a periodic tessellation (a raspberry): the links by
    the periods of its box are those of the mesh, and cover its outer boundary."""
    from morphogen.mesh.conforming import conforming_mesh

    micro = mg.models.Voronoi(n_cells=6).generate(mg.Domain.cube(1.0, periodic=True), seed=3)
    cells = conforming_mesh(micro, size=0.3, cells="whole")
    assert cells.whole
    links = mesh_links(cells)
    slave, master, _ = cells.periodic_links()
    assert set(zip(links.slave.tolist(), links.master.tolist(), strict=True)) == set(
        zip(slave.tolist(), master.tolist(), strict=True)
    )
    linked = np.zeros(cells.n_nodes, dtype=bool)
    linked[links.slave] = linked[links.master] = True
    assert linked[cells.boundary_nodes()].all()
    assert np.abs(cells.volumes()).sum() == pytest.approx(1.0, rel=1e-9)


@needs_mmg
@pytest.mark.parametrize("order", [1, 2])
def test_whole_cells_of_an_oblique_lattice_of_space(order):
    """The tetrahedra of the whole cells of a triclinic lattice (a raspberry of space):
    every node of its boundary linked to a translate, exactly; the volume of the cell of
    the lattice; the elements labelled by their cells and phases."""
    germs = random_germs(12, TRICLINIC, seed=4)
    phases = np.arange(12) % 2
    mesh = whole_cell_mesh(germs, TRICLINIC, size=0.15, phases=phases, order=order)
    assert isinstance(mesh, TetMesh) and mesh.elements.shape[1] == (4, 10)[order - 1]
    assert np.allclose(mesh_periods(mesh), TRICLINIC) and not mesh.periodic
    links = mesh_links(mesh)
    linked = np.zeros(mesh.n_nodes, dtype=bool)
    linked[links.slave] = linked[links.master] = True
    assert linked[boundary_nodes(mesh)].all() and mesh.metadata["links"] == len(links)
    assert links.residual(mesh.nodes) < 1e-12
    assert np.abs(mesh.volumes()).sum() == pytest.approx(cell_measure(TRICLINIC), rel=1e-9)
    assert np.array_equal(np.unique(mesh.cell), np.arange(12))
    assert np.array_equal(mesh.phase, phases[mesh.cell])


@needs_mmg
def test_the_cell_of_the_face_centred_cubic_lattice():
    """A germ alone in the cell of its lattice: its Voronoi cell, the rhombic
    dodecahedron, whose facets are each the translate of the opposite one (translates of
    each of its vertices bound several facets)."""
    mesh = whole_cell_mesh([[0.1, 0.2, 0.3]], FCC, size=0.1)
    assert np.abs(mesh.volumes()).sum() == pytest.approx(0.25, rel=1e-9)
    assert np.allclose(mesh.lower, [-0.4, -0.3, -0.2]) and np.allclose(mesh.upper, [0.6, 0.7, 0.8])
    links = mesh_links(mesh)
    linked = np.zeros(mesh.n_nodes, dtype=bool)
    linked[links.slave] = linked[links.master] = True
    assert linked[boundary_nodes(mesh)].all() and links.residual(mesh.nodes) < 1e-12
    # its vertices, nodes of the mesh: the six of four facets translates of each other,
    # the eight of three facets in two classes (the vertices of two tetrahedra)
    axes = np.vstack([np.eye(3), -np.eye(3)]) / 2
    diagonals = np.array(np.meshgrid(*[[-0.25, 0.25]] * 3)).reshape(3, -1).T
    dist, ids = cKDTree(mesh.nodes).query(np.array([0.1, 0.2, 0.3]) + np.vstack([axes, diagonals]))
    assert dist.max() < 1e-12
    master = links.masters(mesh.n_nodes)[ids]
    assert len(np.unique(master[:6])) == 1 and len(np.unique(master[6:])) == 2


def test_the_multi_point_constraints_of_an_oblique_cell_are_written(tmp_path):
    """The equations of Abaqus and CalculiX of the cell of an oblique lattice: an affine
    field ``u = E x``, its reference nodes displaced by ``E a_k``, satisfies all of them;
    the table of the links gives each node, its image and their translation."""
    from morphogen import io

    mesh = whole_cell_mesh(random_germs(9, OBLIQUE, seed=7), OBLIQUE, size=0.1, order=2)
    text = io.write_periodic_equations(tmp_path / "eq.inp", mesh).read_text(encoding="ascii")
    lines = [line.strip() for line in text.splitlines() if not line.startswith("**")]
    refs = {}
    equations = []
    i = 0
    while i < len(lines):
        if lines[i].startswith("*NSET, NSET=REF_"):
            refs[int(lines[i].rsplit("_", 1)[1])] = int(lines[i + 1])
        if lines[i] == "*EQUATION":
            n = int(lines[i + 1])
            values, j = [], i + 2
            while len(values) < 3 * n:
                values += [float(v) for v in lines[j].split(",")]
                j += 1
            equations.append([(int(values[k]), int(values[k + 1]), values[k + 2])
                              for k in range(0, 3 * n, 3)])  # fmt: skip
            i = j
            continue
        i += 1
    links = mesh_links(mesh)
    assert sorted(refs) == [1, 2] and len(equations) == 2 * len(links)
    e = np.array([[0.1, 0.03], [-0.02, 0.05]])
    u = {k + 1: e @ x for k, x in enumerate(mesh.nodes)}
    for k, node in refs.items():
        u[node] = e @ OBLIQUE[k - 1]
    for eq in equations:
        assert abs(sum(c * u[n][dof - 1] for n, dof, c in eq)) < 1e-12
    assert "b_1 = " in text and "*NSET, NSET=CORNER" in text
    table = io.write_periodic_pairs(tmp_path / "pairs.csv", mesh).read_text().splitlines()
    assert table[0] == "node,image,n_1,n_2,offset_x,offset_y" and len(table) == len(links) + 1
    rows = np.array([[float(v) for v in row.split(",")] for row in table[1:]])
    slave, master = rows[:, 0].astype(int) - 1, rows[:, 1].astype(int) - 1
    assert np.allclose(mesh.nodes[slave] - mesh.nodes[master], rows[:, 4:], atol=1e-12)
    assert np.allclose(rows[:, 2:4] @ OBLIQUE, rows[:, 4:], atol=1e-12)
    thermal = io.write_periodic_equations(tmp_path / "t.inp", mesh, physics="thermal")
    assert thermal.read_text().count("*EQUATION") == len(links)
