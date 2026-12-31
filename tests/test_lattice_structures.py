"""Lattice structures built cell by cell (morphogen.lattices.structure, grading): the
struts of the cells and those they share, the radii of hybrid and graded cells, removed
cells, random radii and nodes, mappings, trims and files."""

import numpy as np
import pytest

from morphogen.io.printing import read_3mf
from morphogen.lattices import (
    Expression,
    Gradient,
    LatticeStructure,
    coordinates,
    cylindrical,
    lattice_structure,
    surface,
)
from morphogen.lattices.run import load_lattice_config, run_lattice
from morphogen.lattices.structure import family_spec, merge_points


def test_struts_of_the_cells_and_those_they_share():
    bcc = lattice_structure((3, 3, 3), 1.0, "bcc", 0.1)
    # 64 corners and 27 centres; 8 struts in each cell, none shared
    assert (bcc.n_nodes, bcc.n_struts) == (91, 216)
    assert np.all(bcc.owner >= 0) and np.all(np.bincount(bcc.owner) == 8)
    hybrid = lattice_structure((3, 3, 3), 1.0, ("bcc", "cubic"), (0.1, 0.05))
    # the edges of the grid: 3 x 4 x 4 along each axis, shared by 1, 2 or 4 cells
    assert np.bincount(hybrid.family).tolist() == [216, 144]
    shared = (hybrid.sharing >= 0).sum(axis=1)[hybrid.family == 1]
    assert np.bincount(shared, minlength=5)[[1, 2, 4]].tolist() == [36, 72, 36]
    assert np.all(hybrid.owner[hybrid.family == 1][shared > 1] == -1)
    np.testing.assert_allclose(np.unique(hybrid.radii), [0.05, 0.1])


def test_graded_radii_sizes_and_materials():
    gradients = [
        {"property": "radius", "along": "x", "values": [1.0, 2.0], "families": ["cubic"]},
        {"property": "cell_size", "along": "z", "profile": "power", "values": [1.0, 3.0]},
        {"property": "material", "along": "y", "values": [0, 1, 1]},
    ]
    s = lattice_structure(
        (4, 3, 2),
        2.0,
        ("bcc", "cubic"),
        (0.2, 0.1),
        gradients=gradients,
        materials=("ti6al4v", {"young": 1.0, "poisson": 0.3}),
    )
    ijk = s.cell_indices()
    t = (ijk[:, 0] + 0.5) / 4
    np.testing.assert_allclose(s.cell_radii[:, 1], 0.1 * (1 + t))
    np.testing.assert_allclose(s.cell_radii[:, 0], 0.2)
    widths = np.diff(s.edges[2])
    np.testing.assert_allclose(widths, 2.0 * (1 + 2 * np.array([0.25, 0.75]) ** 2))
    assert s.cell_material.tolist() == np.where(ijk[:, 1] == 0, 0, 1).tolist()
    # a strut of a face takes the mean radius of the cells that share it
    edge = np.flatnonzero((s.family == 1) & ((s.sharing >= 0).sum(axis=1) == 4))[0]
    cells = s.sharing[edge][s.sharing[edge] >= 0]
    assert s.radii[edge] == pytest.approx(s.cell_radii[cells, 1].mean())
    # the derivatives of the radii of the struts with respect to those of the cells
    w = s.radius_weights()
    np.testing.assert_allclose(w @ s.cell_radii.ravel(), s.radii)
    with pytest.raises(ValueError, match="material"):
        lattice_structure(
            (2, 2, 2), gradients={"property": "material", "values": [0, 3]}, materials=("a", "b")
        )


def test_profiles_and_radial_gradients():
    g = Gradient("radius", "radial", "parabolic", (1.0, 2.0), axis="z")
    t = np.array([0.0, 0.5, 1.0])
    np.testing.assert_allclose(g.factor(t), [1.0, 2.0, 1.0])
    np.testing.assert_allclose(Gradient(profile="sine").factor(t), [1.0, 2.0, 1.0])
    centres = np.array([[0.5, 0.5, 0.0], [1.0, 0.5, 3.0], [0.5, 1.0, 1.0]])
    np.testing.assert_allclose(g.reduced(centres, [0, 0, 0], [1, 1, 1]), [0, 1, 1])
    with pytest.raises(ValueError, match="unknown keys"):
        Gradient.from_config({"property": "radius", "slope": 2})
    with pytest.raises(ValueError, match="size of the cells"):
        Gradient("cell_size", "radial")


def test_expressions_evaluate_and_refuse_code():
    e = Expression("z + 0.1 * sin(2 * pi * x) * where(y > 0.5, 1, 0)")
    p = np.array([[0.25, 1.0, 2.0], [0.25, 0.0, 2.0]])
    np.testing.assert_allclose(e(p), [2.1, 2.0])
    np.testing.assert_allclose(Expression("r")(np.array([[3.0, 4.0, 0.0]])), [5.0])
    for bad in ("__import__('os')", "x.real", "open('f')", "[x for x in y]", "lambda: 1"):
        with pytest.raises(ValueError):
            Expression(bad)


def test_removed_cells_keep_the_struts_still_held():
    s = lattice_structure((3, 3, 1), 1.0, ("bcc", "cubic"), 0.1)
    hole = s.remove_cells({"i": [1, 1], "j": [1, 1]})
    assert hole.present.sum() == 8
    # the 8 struts of the bcc of the cell go; its edges stay, held by its neighbours
    assert hole.n_struts == s.n_struts - 8
    corner = s.remove_cells(np.array([0]))
    # the corner cell: its bcc struts and the 5 edges it holds alone (2 along x, 2 along
    # y on the faces of the grid, 1 along z at its corner)
    assert corner.n_struts == s.n_struts - 8 - 5
    box = s.remove_cells(np.array([[0.0, 0.0, 0.0], [1.0, 3.0, 1.0]]))
    assert box.present.sum() == 6
    same = s.remove_cells(lambda c: c[:, 0] < 1.0)
    assert same.n_struts == box.n_struts
    with pytest.raises(ValueError, match="indices"):
        s.remove_cells([12])


def test_random_radii_and_nodes_are_reproducible():
    s = lattice_structure((3, 3, 3), 1.0, "octet", 0.05)
    a = s.random_radii(0.03, 0.06, seed=4)
    b = s.random_radii(0.03, 0.06, seed=4)
    np.testing.assert_array_equal(a.cell_radii, b.cell_radii)
    assert a.cell_radii.min() >= 0.03 and a.cell_radii.max() <= 0.06
    c = s.random_radii(cv=0.1, seed=1)
    assert c.scatter.std() == pytest.approx(0.1, abs=0.02)
    moved = s.perturbed(0.02, seed=2)
    outer = s.boundary_nodes()
    np.testing.assert_array_equal(moved.nodes[outer], s.nodes[outer])
    assert np.abs(moved.nodes[~outer] - s.nodes[~outer]).max() > 0.01
    np.testing.assert_array_equal(moved.reference, s.reference)


def test_cylindrical_mapping_closes_its_seam():
    s = lattice_structure((6, 1, 3), 1.0, ("bcc", "cubic"), 0.05)
    stent = s.mapped(cylindrical(2.0, around="x", radial="y", axis="z"))
    # the nodes of the faces x = 0 and x = 6 merge: 4 x 2 of them
    assert stent.n_nodes == s.n_nodes - 8
    # the 4 + 6 edges of the face x = 6, those of x = 0 again
    assert stent.n_struts == s.n_struts - 10
    rho = np.hypot(stent.nodes[:, 0], stent.nodes[:, 1])
    assert rho.min() == pytest.approx(2.0) and rho.max() == pytest.approx(3.0)
    # the seam's struts are shared by the cells on both sides
    assert ((stent.sharing >= 0).sum(axis=1) > 2).any()
    half = s.mapped(cylindrical(2.0, angle=180.0))
    assert half.n_nodes == s.n_nodes


def test_surface_and_coordinate_mappings():
    s = lattice_structure((2, 2, 1), 1.0, "cubic", 0.05)
    lifted = s.mapped(surface("0.1 * x * y"))
    np.testing.assert_allclose(
        lifted.nodes[:, 2], s.nodes[:, 2] + 0.1 * s.nodes[:, 0] * s.nodes[:, 1]
    )
    twisted = s.mapped({"x": "x + 0.2 * z"})
    np.testing.assert_allclose(twisted.nodes[:, 0], s.nodes[:, 0] + 0.2 * s.nodes[:, 2])
    same = s.mapped(coordinates(y="y"))
    np.testing.assert_array_equal(same.nodes, s.nodes)


def test_trimmed_by_a_sphere_cuts_the_struts_at_its_surface():
    s = lattice_structure((4, 4, 4), 1.0, ("bcc", "cubic"), 0.05)
    center, radius = np.array([2.0, 2.0, 2.0]), 1.7
    cut = s.trimmed("sphere", radius=radius, center=center)
    d = np.linalg.norm(cut.nodes - center, axis=1)
    assert d.max() <= radius + 1e-9
    assert np.sum(np.abs(d - radius) < 1e-9) > 10  # the new nodes on the sphere
    whole = s.trimmed("sphere", radius=radius, center=center, mode="whole")
    inside = s.trimmed("sphere", radius=radius, center=center, mode="inside")
    assert inside.n_struts < cut.n_struts == whole.n_struts
    assert np.linalg.norm(whole.nodes - center, axis=1).max() > radius
    # a box trims the grid itself; a function of the positions
    slab = s.trimmed(lambda p: p[:, 2] - 1.5)
    assert slab.nodes[:, 2].max() == pytest.approx(1.5)
    assert cut.metadata["history"][-1]["trimmed"] == "sphere"


def test_largest_component_and_merging():
    s = lattice_structure((3, 1, 1), 1.0, "bcc", 0.05)
    # the middle cell removed leaves two parts of 8 struts
    split = s.remove_cells([1])
    assert split.largest_component().n_struts == 8
    p = np.array([[0.0, 0.0, 0.0], [1e-9, 0.0, 0.0], [1.0, 0.0, 0.0]])
    unique, inverse = merge_points(p, 1e-6)
    assert len(unique) == 2 and inverse.tolist() == [0, 0, 1]


def test_files_and_families(tmp_path):
    s = lattice_structure(
        (2, 2, 2),
        1.0,
        ({"cell": "bcc", "reinforcement": "edges", "axis": "z"}, "kelvin"),
        (0.1, 0.05),
    )
    s = s.remove_cells([0]).random_radii(cv=0.05, seed=0)
    back = LatticeStructure.load(s.save(tmp_path / "lattice.json"))
    np.testing.assert_allclose(back.radii, s.radii)
    np.testing.assert_array_equal(back.struts, s.struts)
    assert back.families == s.families and back.summary()["families"][0].startswith("bcc+")
    beams = s.beams_3mf()
    assert beams["beams"].max() < len(beams["vertices"]) and len(beams["radii"]) == s.n_struts
    with pytest.raises(ValueError, match="family"):
        family_spec("nope")


@pytest.mark.parametrize(("units", "unit"), [
    ("MPa mm", "millimeter"), ("MPa m", "meter"), ("MPa um", "micron"), ("SI", "meter"),
    ({"stress": "MPa", "length": "m"}, "meter"), ("MPa", "millimeter"), (None, "millimeter"),
    ("MPa nm", "millimeter"),
])  # fmt: skip
def test_unit_of_the_struts_of_a_run(tmp_path, caplog, units, unit):
    """The struts that a run writes are in the unit of its lengths: millimetres when its
    ``units`` name none, and, with a warning, when 3MF does not have it."""
    cell = {"cells": [1, 1, 1], "cell_size": 1.0, "families": ["bcc"], "radius": [0.1]}
    outputs = {"directory": str(tmp_path), "beams_3mf": True}
    run_lattice(load_lattice_config({"lattice": cell, "units": units, "outputs": outputs}))
    assert read_3mf(tmp_path / "structure.3mf")["unit"] == unit
    assert ["'nm'" in line for line in caplog.messages] == [True] * (units == "MPa nm")


def test_volume_and_relative_density():
    s = lattice_structure((2, 2, 2), 1.0, "cubic", 0.05)
    first = s.volume_first_order() / 8.0
    # thin struts: the union is the cylinders less their overlaps at the nodes
    assert s.relative_density(160) == pytest.approx(first, rel=0.15)
    realization = s.realization()
    assert len(realization.segments) == s.n_struts
