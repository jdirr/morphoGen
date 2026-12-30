"""Triangular meshes of the plane (mesh.triangles) and their finite elements
(homogenization.plane): the exact polygons of the planar tessellations, graded from their
small features, the sections of the implicit structures, the matching sides of the periodic
ones, the layers of tetrahedra extruded from them, their files; the problems of the plane
checked against the uniform fields, the laminates, the checkerboard of Dykhne and the same
problems in space on the extruded layers; the curved six-node triangles of the sections
(mesh.curved) against the areas of discs, the conductivity of square arrays of cylinders
(Perrins et al., Keller) and the neutral coated cylinder of Hashin; the exact discs of the
sections of fibres and spheres, graded from their gaps, those that touch the sides of the box
or cross them at a grazing angle and those given in place of the structure's, and the rings of
coated and hollow ones."""

from __future__ import annotations

import itertools
import sys
import warnings

import numpy as np
import pytest

import morphogen as mg
from morphogen.distributions import Uniform
from morphogen.homogenization import Material, homogenize
from morphogen.homogenization.apparent import conductivity_tensor, stiffness_tensor
from morphogen.homogenization.fe import FEElasticProblem, FEThermalProblem
from morphogen.homogenization.materials import isotropic_matrix, rotate_stiffness
from morphogen.homogenization.plane import PlaneElasticProblem, PlaneThermalProblem
from morphogen.io import read_tri_mesh, save_mesh, write_periodic_pairs
from morphogen.mesh.conforming import mmg_executable
from morphogen.mesh.contours import contour_mesh
from morphogen.mesh.curved import curved_triangles
from morphogen.mesh.triangles import (
    TriMesh,
    background_triangulation,
    disc_layers,
    disc_mesh,
    disc_sections,
    planar_pieces,
    planar_tessellation,
    plane_level_set,
    plane_mesh,
    section_mesh,
    tessellation_mesh,
)
from morphogen.models.long_fibers import LongFibers
from morphogen.models.nested import CoatedStructure, Coating
from morphogen.models.seeded import SeededLaguerre
from morphogen.models.tessellation import Tessellation
from morphogen.models.union import PrimitiveUnion
from morphogen.primitives import Segments, Spheres


def _has_mmg2d() -> bool:
    try:
        mmg_executable(None, "mmg2d")
    except (ImportError, FileNotFoundError):
        return False
    return True


needs_mmg2d = pytest.mark.skipif(not _has_mmg2d(), reason="mmg2d (pymmg) is not installed")


def _shoelace(p: np.ndarray) -> float:
    return 0.5 * float(
        np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))
    )


def _seeds(periodic: bool, size=3.0, seed=3):
    return SeededLaguerre(dimension=2, aspect_ratio=2.0, crystal_orientations=True).generate(
        mg.Domain(size=(size, size, 0.1), periodic=periodic), seed=seed
    )


def _square(n: int, length=1.0, phase=None, **options) -> TriMesh:
    nodes, tri, _, _ = background_triangulation((n, n), (0.0, 0.0), (length, length))
    phase = np.zeros(len(tri), dtype=np.int64) if phase is None else phase(nodes[tri].mean(axis=1))
    return TriMesh(nodes, tri, phase, (0.0, 0.0), (length, length), periodic=True, **options)


# -- the meshes ----------------------------------------------------------------------------


def test_triangles_and_their_layers():
    """A mesh of the plane orients its triangles counterclockwise, gives the edges and the
    facing nodes of its sides, its six-node elements and its layer of tetrahedra: three per
    triangle, of the volume of the area times the thickness, matching across the layer."""
    mesh = _square(4)
    assert mesh.areas().min() > 0 and mesh.areas().sum() == pytest.approx(1.0)
    flipped = TriMesh(mesh.nodes, mesh.elements[:, [0, 2, 1]], mesh.phase, mesh.lower,
                      mesh.upper)  # fmt: skip
    assert flipped.areas().min() > 0
    assert mesh.matching_sides() and len(mesh.periodic_pairs(0)) == 5
    assert len(mesh.side_edges(1, 1)) == 4
    quad = mesh.quadratic()
    assert quad.order == 2 and quad.n_nodes == 25 + 56 and quad.side_edges(0, 0).shape == (4, 3)
    assert quad.matching_sides() and quad.linear().n_nodes == 25
    layer = TriMesh(mesh.nodes, mesh.elements, mesh.phase, mesh.lower, mesh.upper, True,
                    thickness=0.3, z=1.0).extruded()  # fmt: skip
    assert layer.n_elements == 3 * mesh.n_elements
    assert layer.volumes().min() > 0 and layer.volumes().sum() == pytest.approx(0.3)
    np.testing.assert_allclose(layer.lower, [0.0, 0.0, 0.85])
    with pytest.raises(ValueError, match=r"3 \(linear\) or 6"):
        TriMesh(mesh.nodes, mesh.elements[:, :2], mesh.phase[:1], mesh.lower, mesh.upper)


def test_power_diagram_of_the_plane():
    """The pieces of the power diagram of coplanar germs fill the box and are those of the
    exact cells in space: their areas are the volumes of the cells over the thickness."""
    rng = np.random.default_rng(1)
    germs = np.column_stack([rng.random((40, 2)) * 2.0, np.full(40, 0.05)])
    for periodic in (True, False):
        tess = Tessellation(mg.Domain(size=(2.0, 2.0, 0.1), periodic=periodic), germs,
                            rng.uniform(0.0, 0.02, 40), np.ones(40, dtype=np.uint8))  # fmt: skip
        assert planar_tessellation(tess)
        vertices, loops, cell = planar_pieces(tess)
        areas = np.array([_shoelace(vertices[loop]) for loop in loops])
        assert areas.min() > 0 and areas.sum() == pytest.approx(4.0, rel=1e-12)
        per_cell = np.bincount(cell, areas, minlength=40)
        exact = tess.grain_shapes()["volume"] / 0.1
        np.testing.assert_allclose(per_cell, exact, rtol=1e-9, atol=1e-12)
    assert not planar_tessellation(mg.models.Voronoi(n_cells=5).generate(mg.Domain.cube(1.0),
                                                                         seed=1))  # fmt: skip


@needs_mmg2d
@pytest.mark.parametrize("periodic", [True, False])
def test_exact_grains_of_the_plane(periodic):
    """The mesh of the columnar grains of seeds of the plane: each element in its grain,
    their areas those of the exact grains to round-off, triangles of angles above a few
    degrees (the edges graded from the small features of the polygons), the opposite sides
    of a periodic structure matching."""
    seeds = _seeds(periodic)
    mesh = tessellation_mesh(seeds, size=0.2, min_feature=0)
    exact = seeds.grain_shapes()["area"]
    per = np.bincount(mesh.cell, mesh.areas(), minlength=seeds.n_grains)
    np.testing.assert_allclose(per, exact, rtol=1e-9, atol=1e-12)
    assert mesh.areas().sum() == pytest.approx(9.0, rel=1e-12)
    assert mesh.min_angles().min() > 3.0
    assert mesh.periodic == periodic
    if periodic:
        assert mesh.matching_sides()
    assert mesh.orientations is not None and mesh.thickness == pytest.approx(0.1)
    quad = plane_mesh(seeds, size=0.2, order=2, min_feature=0)
    assert quad.order == 2 and quad.n_elements == mesh.n_elements
    middle = 0.5 * (quad.nodes[quad.elements[:, 0]] + quad.nodes[quad.elements[:, 1]])
    np.testing.assert_allclose(quad.nodes[quad.elements[:, 3]], middle, atol=1e-12)


@needs_mmg2d
@pytest.mark.parametrize("periodic", [True, False])
def test_small_features_removed(periodic):
    """By default, as the cells in space, the features of the polygons smaller than a
    quarter of the elements are removed (short edges collapsed, the vertices near the
    sides moved onto them): far fewer elements, none flat, the areas of the grains within
    a few percent of the exact ones and their sum that of the box, the sides matching."""
    seeds = SeededLaguerre(dimension=2, diameter=Uniform(0.08, 0.16), aspect_ratio=2.5,
                           orientation="aligned").generate(
        mg.Domain(size=(1.0, 1.0, 0.05), periodic=periodic), seed=4)  # fmt: skip
    exact = tessellation_mesh(seeds, size=0.025, min_feature=0)
    mesh = tessellation_mesh(seeds, size=0.025)
    assert mesh.n_elements < 0.5 * exact.n_elements
    assert mesh.min_angles().min() > 5.0
    assert mesh.areas().sum() == pytest.approx(1.0, rel=1e-12)
    areas = seeds.grain_shapes()["area"]
    per = np.bincount(mesh.cell, mesh.areas(), minlength=seeds.n_grains)
    used = areas > 1e-3
    error = np.abs(per[used] - areas[used]) / areas[used]
    assert error.max() < 0.08 and error.mean() < 0.01
    if periodic:
        assert mesh.matching_sides()


@needs_mmg2d
def test_sections_of_implicit_structures():
    """The section of spheres in the plane z: the fraction of the discs that of their level
    set on a fine grid of the plane, matching sides; the phases kept."""
    micro = mg.models.HardcoreSpheres(volume_fraction=0.3, radius=0.3).generate(
        mg.Domain.cube(2.0, periodic=True), seed=4
    )
    mesh = section_mesh(micro, size=0.08, z=1.0)
    assert mesh.matching_sides() and set(np.unique(mesh.phase)) == {0, 1}
    values, _ = plane_level_set(micro, 0.005, 1.0)  # the discs on a fine grid of the plane
    voxels = float(np.mean(values[:-1, :-1] < 0.0))
    assert mesh.phase_fractions()[1] == pytest.approx(voxels, abs=0.01)
    solid = section_mesh(micro, size=0.08, z=1.0, phases="solid")
    assert set(np.unique(solid.phase)) == {1}
    assert solid.areas().sum() == pytest.approx(4.0 * mesh.phase_fractions()[1], rel=1e-9)


@needs_mmg2d
def test_files_of_the_plane(tmp_path):
    """The meshes of the plane in .vtu, .mesh, .msh and .inp, read back with their grains,
    orientations, rectangle, periodicity, plane and thickness; the plane elements of
    Abaqus, their sides and the crystals of each grain turned into the axes of the box."""
    seeds = _seeds(True)
    mesh = tessellation_mesh(seeds, size=0.3)
    for order in (1, 2):
        m = mesh if order == 1 else mesh.quadratic()
        for ext in ("vtu", "mesh"):
            back = read_tri_mesh(save_mesh(m, tmp_path / f"m{order}.{ext}"))
            assert back.order == (order if ext == "vtu" else 1)
            assert back.n_elements == m.n_elements and back.periodic
            assert back.z == pytest.approx(m.z) and back.thickness == pytest.approx(0.1)
            np.testing.assert_array_equal(back.cell, m.cell)
            np.testing.assert_allclose(np.sort(back.areas()), np.sort(m.linear().areas()))
        assert read_tri_mesh(tmp_path / f"m{order}.vtu").orientations is not None
        text = save_mesh(m, tmp_path / f"m{order}.inp").read_text()
        assert ("CPE3" if order == 1 else "CPE6") in text and "*NSET, NSET=Y1" in text
        msh = save_mesh(m, tmp_path / f"m{order}.msh").read_text()
        assert '1 104 "y1"' in msh and '2 2 "phase_1"' in msh
    cubic = Material.cubic(c11=168.0, c12=121.0, c44=75.0)
    text = save_mesh(mesh, tmp_path / "grains.inp", materials={1: cubic}).read_text()
    grains = len(np.unique(mesh.cell))
    assert text.count("*ELASTIC, TYPE=ANISOTROPIC") == grains
    assert text.count("*SOLID SECTION, ELSET=CELL_") == grains
    with pytest.raises(ValueError, match="plane stress"):
        save_mesh(mesh, tmp_path / "stress.inp", materials={1: cubic}, plane="stress")
    pairs = write_periodic_pairs(tmp_path / "pairs.csv", mesh).read_text().splitlines()
    assert pairs[0] == "axis,node_lower,node_upper" and {r[0] for r in pairs[1:]} == {"x", "y"}


# -- the finite elements of the plane ------------------------------------------------------


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("bc", ["periodic", "kubc", "subc"])
def test_uniform_fields(order, bc):
    """A homogeneous square: the stiffness and the conductivity of its material under every
    condition, in generalized plane strain and in plane strain, to round-off."""
    mesh = _square(5)
    mesh = mesh if order == 1 else mesh.quadratic()
    mat = {0: Material(young=200.0, poisson=0.3, conductivity=5.0)}
    lam, mu = 200.0 * 0.3 / (1.3 * 0.4), 200.0 / 2.6
    for plane in ("generalized", "strain"):
        c, _ = stiffness_tensor(PlaneElasticProblem(mesh, mat, bc, plane=plane))
        np.testing.assert_allclose(c, isotropic_matrix(lam, mu), atol=1e-9)
    k, _ = conductivity_tensor(PlaneThermalProblem(mesh, mat, bc))
    np.testing.assert_allclose(k, 5.0 * np.eye(3), atol=1e-11)


@pytest.mark.parametrize("order", [1, 2])
def test_laminates_of_crystals(order):
    """Three layers of turned crystals and of an isotropic phase across x: the periodic
    stiffness of the plane is that of the laminate, exactly (the strains uniform in each
    layer), the anti-plane shears coupled to the plane."""
    nodes, tri, _, _ = background_triangulation((12, 4), (0.0, 0.0), (1.2, 1.0))
    x = nodes[tri].mean(axis=1)[:, 0]
    phase = np.where(x < 0.4, 0, np.where(x < 0.9, 1, 2))
    euler = np.array([[30.0, 40.0, 10.0], [0.0, 0.0, 0.0], [80.0, 20.0, 60.0]])
    mesh = TriMesh(nodes, tri, phase, (0, 0), (1.2, 1.0), True, cell=phase, orientations=euler)
    mesh = mesh if order == 1 else mesh.quadratic()
    mats = {0: Material.cubic(c11=168.0, c12=121.0, c44=75.0),
            1: Material(young=70.0, poisson=0.33),
            2: Material.cubic(c11=250.0, c12=150.0, c44=120.0)}  # fmt: skip
    layers = [rotate_stiffness(mats[0].stiffness, euler[0]), mats[1].matrix("elastic"),
              rotate_stiffness(mats[2].stiffness, euler[2])]  # fmt: skip
    fractions = [0.4 / 1.2, 0.5 / 1.2, 0.3 / 1.2]
    n, t = [0, 5, 4], [1, 2, 3]  # the components across the layers, and along them
    inv = [np.linalg.inv(c[np.ix_(n, n)]) for c in layers]
    cnn = np.linalg.inv(sum(f * i for f, i in zip(fractions, inv, strict=True)))
    a = sum(f * i @ c[np.ix_(n, t)] for f, i, c in zip(fractions, inv, layers, strict=True))
    ctt = sum(f * (c[np.ix_(t, t)] - c[np.ix_(t, n)] @ i @ c[np.ix_(n, t)])
              for f, i, c in zip(fractions, inv, layers, strict=True)) + a.T @ cnn @ a  # fmt: skip
    ref = np.zeros((6, 6))
    ref[np.ix_(n, n)], ref[np.ix_(n, t)], ref[np.ix_(t, t)] = cnn, cnn @ a, ctt
    ref[np.ix_(t, n)] = (cnn @ a).T
    c, _ = stiffness_tensor(PlaneElasticProblem(mesh, mats, "periodic"))
    np.testing.assert_allclose(c, ref, atol=1e-10 * np.abs(ref).max())


def test_checkerboard_of_dykhne():
    """The conductivity of a checkerboard of two phases tends to the geometric mean of
    theirs (Dykhne), from above, with the refinement and the order of the elements; across
    the plane, it is their arithmetic mean."""
    mats = {0: Material(conductivity=1.0), 1: Material(conductivity=10.0)}

    def board(xy):
        return ((np.floor(2.0 * xy[:, 0]) + np.floor(2.0 * xy[:, 1])) % 2).astype(np.int64)

    errors = []
    for n in (16, 32):
        for order in (1, 2):
            mesh = _square(n, phase=board)
            k, _ = conductivity_tensor(
                PlaneThermalProblem(mesh if order == 1 else mesh.quadratic(), mats, "periodic")
            )
            errors.append(k[0, 0] / np.sqrt(10.0) - 1.0)
            assert k[2, 2] == pytest.approx(5.5, rel=1e-12)
            assert k[0, 0] == pytest.approx(k[1, 1], rel=1e-9) and abs(k[0, 1]) < 1e-9
    assert all(e > 0 for e in errors)
    assert errors[1] < errors[0] and errors[3] < errors[2] and errors[2] < errors[0]
    assert errors[3] < 0.04


def test_the_layer_in_space():
    """The problems of the plane and those of the layer of tetrahedra extruded from its mesh
    (periodic across it) are the same: the stiffness and the conductivity of grains of turned
    crystals, to round-off; kinematic conditions stiffer than periodic ones, static ones
    softer."""
    rng = np.random.default_rng(5)

    def grains(xy):
        return np.floor(4 * xy[:, 0]).astype(np.int64) + 4 * np.floor(4 * xy[:, 1]).astype(np.int64)

    base = _square(12, phase=grains)
    cell = base.phase.copy()
    mesh = TriMesh(base.nodes, base.elements, np.zeros_like(cell), base.lower, base.upper, True,
                   cell=cell, orientations=rng.uniform(0, 90, (16, 3)), thickness=0.2)  # fmt: skip
    mats = {0: Material.cubic(c11=168.0, c12=121.0, c44=75.0, conductivity=3.0)}
    c2, _ = stiffness_tensor(PlaneElasticProblem(mesh, mats, "periodic"))
    c3, _ = stiffness_tensor(FEElasticProblem(mesh.extruded(), mats, "periodic", solver="direct"))
    np.testing.assert_allclose(c2, c3, atol=1e-9 * np.abs(c3).max())
    anisotropic = Material(conductivities=np.diag([1.0, 2.0, 5.0]))
    k2, _ = conductivity_tensor(PlaneThermalProblem(mesh, {0: anisotropic}, "periodic"))
    k3, _ = conductivity_tensor(FEThermalProblem(mesh.extruded(), {0: anisotropic}, "periodic",
                                                 solver="direct"))  # fmt: skip
    np.testing.assert_allclose(k2, k3, atol=1e-10)
    kubc, _ = stiffness_tensor(PlaneElasticProblem(mesh, mats, "kubc"))
    subc, _ = stiffness_tensor(PlaneElasticProblem(mesh, mats, "subc"))
    assert np.all(np.linalg.eigvalsh(kubc - c2) > -1e-9)
    assert np.all(np.linalg.eigvalsh(c2 - subc) > -1e-9)
    strain, _ = stiffness_tensor(PlaneElasticProblem(mesh, mats, "periodic", plane="strain"))
    assert np.all(np.linalg.eigvalsh(strain - c2) > -1e-9)  # the anti-plane constrained


def test_homogenize_the_plane():
    """``homogenize`` of a mesh of the plane: the moduli, the tensors, the thermal expansion
    and the named loadings under its conditions, the fields of its solutions; what it does
    not solve refused."""
    mesh = _square(6, phase=lambda xy: (xy[:, 0] > 0.5).astype(np.int64))
    mats = {0: Material(young=100.0, poisson=0.25, conductivity=1.0, expansion=1e-5),
            1: Material(young=300.0, poisson=0.25, conductivity=4.0, expansion=1e-5)}  # fmt: skip
    out = homogenize(mesh, mats, bcs=("periodic", "kubc"), fields=True,
                     properties=("bulk_modulus", "stiffness", "thermal_expansion",
                                 "conductivity_tensor"),
                     loadings={"pull": {"strain": {"11": 0.01}}})  # fmt: skip
    np.testing.assert_allclose(out["thermal_expansion.periodic"]["tensor"], 1e-5 * np.eye(3),
                               atol=1e-15)  # fmt: skip
    k = out["conductivity_tensor.periodic"]["tensor"]
    assert k[0, 0] == pytest.approx(1.0 / (0.5 / 1.0 + 0.5 / 4.0)) and k[1, 1] == pytest.approx(2.5)
    pull = out["pull.periodic"].components()
    assert pull["S22"] == pytest.approx(0.0, abs=1e-9) and pull["E22"] < 0
    sol = out["bulk_modulus.periodic"].solution
    assert sol.fields["displacement"].shape == (mesh.n_nodes, 3) and sol.support is mesh
    assert {p.phase for p in sol.phases} == {0, 1}
    with pytest.raises(ValueError, match="not by the finite elements of the plane"):
        homogenize(mesh, mats, properties=("swelling",))
    with pytest.raises(ValueError, match="conditions kubc, periodic and subc"):
        homogenize(mesh, mats, bcs=("mixed",))
    with pytest.raises(ValueError, match="plane: the hypothesis"):
        homogenize(
            mg.models.Voronoi(n_cells=3)
            .generate(mg.Domain.cube(1.0), seed=1)
            .voxelize(shape=(4, 4, 4)),
            mats,
            plane="strain",
        )
    porous = _square(6, phase=lambda xy: (np.hypot(xy[:, 0] - 0.5, xy[:, 1] - 0.5) < 0.3)
                     .astype(np.int64))  # fmt: skip
    voids = {0: Material(young=100.0, poisson=0.25), 1: Material(void=True)}
    soft = homogenize(porous, voids, bcs=("periodic", "kubc"))
    assert 0 < soft["bulk_modulus.periodic"].value < soft["bulk_modulus.kubc"].value < 100.0
    with pytest.raises(ValueError, match="porous"):
        PlaneElasticProblem(porous, voids, "subc")


def test_fractions_of_a_mesh_without_its_pores():
    """A phase left out of a mesh leaves the others their shares of the box, as in 3D."""
    mesh = _square(8, phase=lambda xy: (xy[:, 0] < 0.25).astype(np.int64))
    assert mesh.phase_fractions() == pytest.approx({0: 0.75, 1: 0.25})
    solid = mesh.phase == 0
    porous = TriMesh(mesh.nodes, mesh.elements[solid], mesh.phase[solid], mesh.lower, mesh.upper)
    assert porous.phase_fractions() == pytest.approx({0: 0.75})


# -- the runs ------------------------------------------------------------------------------


@needs_mmg2d
def test_columnar_grains_in_space():
    """The mesher in space takes the columnar grains of seeds of the plane: their exact
    polygons extruded through the box in layers, the volume of each grain its area times
    the thickness, the faces matching, ten-node elements on demand."""
    seeds = _seeds(True)
    mesh = mg.mesh.conforming_mesh(seeds, size=0.05, min_feature=0)
    assert mesh.metadata["layers"] == 2 and mesh.periodic and mesh.matching_faces()
    per = np.bincount(mesh.cell, np.abs(mesh.volumes()), minlength=seeds.n_grains)
    np.testing.assert_allclose(per, 0.1 * seeds.grain_shapes()["area"], rtol=1e-9, atol=1e-13)
    quad = mg.mesh.conforming_mesh(seeds, size=0.3, order=2)
    assert quad.order == 2 and quad.volumes().min() > 0
    with pytest.raises(ValueError, match="x and y together"):
        mg.mesh.conforming_mesh(seeds, size=0.3, periodic=(True, False, True))


def _plane_config(tmp_path, **changes) -> dict:
    data = {
        "model": {"type": "seeded_laguerre", "dimension": 2, "diameter": 0.6,
                  "crystal_orientations": True},
        "domain": {"size": [3.0, 3.0, 0.1], "periodic": True},
        "seed": 3,
        "mesh": {"size": 0.25},
        "homogenization": {"method": "fe", "materials": {1: {"cubic": [168.0, 121.0, 75.0],
                                                             "conductivity": 3.0}},
                           "boundary_conditions": ["periodic", "kubc"],
                           "properties": ["stiffness", "conductivity"]},
        "outputs": {"directory": str(tmp_path / "out"), "name": "sheet",
                    "conforming_mesh": ["vtu", "inp"], "periodic_pairs": True},
    }  # fmt: skip
    for key, value in changes.items():
        section, _, name = key.partition("__")
        if name:
            data[section][name] = value
        else:
            data[section] = value
    return data


@needs_mmg2d
def test_runs_of_the_plane(tmp_path):
    """A configuration of seeds of the plane meshes its grains in their plane by default and
    solves them by the finite elements of the plane: the files of the triangles, the plane
    elements of Abaqus with their crystals, the stiffness of the grains (their bulk modulus
    that of the crystals) under periodic and kinematic conditions; plane strain asked."""
    from morphogen.config import load_config
    from morphogen.pipeline import run

    cfg = load_config(_plane_config(tmp_path), base_dir=tmp_path)
    assert cfg.mesh.plane is None and cfg.mesh.order == 2
    run(cfg)
    out = tmp_path / "out"
    names = {p.name for p in out.iterdir()}
    assert {"sheet_0000_tri.vtu", "sheet_0000_tri.inp", "sheet_0000_tri_periodic.csv"} <= names
    mesh = read_tri_mesh(out / "sheet_0000_tri.vtu")
    assert mesh.order == 2 and mesh.periodic and mesh.orientations is not None
    assert "CPE6" in (out / "sheet_0000_tri.inp").read_text()
    rows = (out / "results.csv").read_text().splitlines()
    header = rows[0].split(",")
    values = dict(zip(header, rows[1].split(","), strict=True))
    bulk = float(values["stiffness.periodic.bulk_modulus"])
    assert bulk == pytest.approx((168.0 + 2 * 121.0) / 3.0, rel=1e-9)
    assert float(values["mesh_time_s"]) > 0.0  # (the meshes of the plane timed too)
    assert float(values["conductivity.kubc"]) == pytest.approx(3.0)
    assert float(values["stiffness.kubc.C11"]) >= float(values["stiffness.periodic.C11"])
    strain = load_config(_plane_config(tmp_path, homogenization__plane="strain"),
                         base_dir=tmp_path)  # fmt: skip
    assert strain.homogenization.plane == "strain"


def test_configurations_of_the_plane(tmp_path):
    """The keys of the meshes of the plane and what they do not take."""
    from morphogen.config import ConfigError, load_config

    base = _plane_config(tmp_path)
    cfg = load_config({**base, "mesh": {"size": 0.25, "plane": True, "z": 0.05}},
                      base_dir=tmp_path)  # fmt: skip
    assert cfg.mesh.plane is True and cfg.mesh.z == 0.05
    assert cfg.mesh.plane_kwargs()["z"] == 0.05
    straight = {"size": 0.25, "plane": True, "order": 2, "curved": False}
    cfg = load_config({**base, "mesh": straight}, base_dir=tmp_path)
    assert cfg.mesh.plane_kwargs()["curved"] is False
    with pytest.raises(ConfigError, match=r"mesh\.plane: true"):
        load_config({**base, "mesh": {"size": 0.25, "plane": "yes"}}, base_dir=tmp_path)
    with pytest.raises(ConfigError, match=r"mesh\.z"):
        load_config({**base, "mesh": {"size": 0.25, "plane": False, "z": 0.05}},
                    base_dir=tmp_path)  # fmt: skip
    with pytest.raises(ConfigError, match=r"homogenization\.plane"):
        load_config(_plane_config(tmp_path, homogenization__plane="stress"), base_dir=tmp_path)
    with pytest.raises(ConfigError, match=r"homogenization\.plane: the elastic problems"):
        load_config({**_plane_config(tmp_path, homogenization__plane="strain"),
                     "mesh": {"size": 0.25, "plane": False}}, base_dir=tmp_path)  # fmt: skip
    with pytest.raises(ConfigError, match=r"do not take outputs\.code_aster"):
        outputs = {**base["outputs"], "code_aster": True}
        load_config({**base, "mesh": {"size": 0.25, "plane": True}, "outputs": outputs},
                    base_dir=tmp_path)  # fmt: skip


@needs_mmg2d
def test_the_command_line_of_the_plane(tmp_path, capsys):
    """``morphogen homogenize`` of a geometry of seeds of the plane: its triangles and the
    finite elements of the plane, in plane strain on demand; a mesh of the plane read back."""
    import json

    from morphogen import cli

    seeds = _seeds(True)
    geometry = tmp_path / "seeds.json"
    mg.io.save_microstructure(seeds, geometry)
    spec = "1=cubic:168/121/75"
    code = cli.main(["homogenize", str(geometry), "--size", "0.3", "--order", "1",
                     "--material", spec, "--property", "stiffness", "--plane", "strain",
                     "--save-mesh", str(tmp_path / "plane.vtu"), "--json"])  # fmt: skip
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["plane"] == "strain" and out["order"] == 1
    assert cli.main(["homogenize", str(tmp_path / "plane.vtu"), "--material", spec,
                     "--property", "bulk_modulus", "--periodic"]) == 0  # fmt: skip
    assert "triangles" in capsys.readouterr().out


@needs_mmg2d
def test_figures_of_the_plane(tmp_path):
    """The figures of a mesh of the plane and of a field of its solution, on its triangles
    deformed by the displacement."""
    pytest.importorskip("matplotlib")
    from morphogen.viz.figures import mesh_figure, mesh_section

    seeds = _seeds(True)
    mesh = tessellation_mesh(seeds, size=0.3)
    polygons, elements = mesh_section(mesh)
    assert len(polygons) == mesh.n_elements and elements.tolist() == list(range(mesh.n_elements))
    fig = mesh_figure(mesh, values=np.arange(mesh.n_elements), label="element")
    fig.savefig(tmp_path / "mesh.png")
    assert (tmp_path / "mesh.png").stat().st_size > 1000


@needs_mmg2d
@pytest.mark.parametrize("periodic", [True, False])
def test_exact_sections_of_tessellations(periodic):
    """The section of a Laguerre tessellation in space by a plane is the power diagram of the
    plane of the weights w - (z - z_k)²: the areas of its grains those of the points of the
    plane in each cell (Monte Carlo), its mesh their exact polygons."""
    micro = mg.models.Laguerre(n_cells=60, radius=Uniform(0.05, 0.15), crystal_orientations=True)
    micro = micro.generate(mg.Domain.cube(1.0, periodic=periodic), seed=2)
    vertices, loops, cell = planar_pieces(micro, 0.37)
    areas = np.bincount(cell, [_shoelace(vertices[loop]) for loop in loops], minlength=60)
    assert areas.sum() == pytest.approx(1.0, rel=1e-12)
    rng = np.random.default_rng(0)
    points = np.column_stack([rng.random((200_000, 2)), np.full(200_000, 0.37)])
    sampled = np.bincount(micro.cell_of(points), minlength=60) / 200_000
    sigma = np.sqrt(np.maximum(areas * (1 - areas), 1e-6) / 200_000)
    assert np.all(np.abs(areas - sampled) < 5 * sigma + 1e-4)
    mesh = plane_mesh(micro, size=0.05, z=0.37, min_feature=0)
    per = np.bincount(mesh.cell, mesh.areas(), minlength=60)
    np.testing.assert_allclose(per, areas, rtol=1e-9, atol=1e-12)
    assert mesh.z == pytest.approx(0.37) and mesh.periodic == periodic
    if periodic:
        assert mesh.matching_sides()


def test_paths_of_the_plane():
    """The loading paths of a mesh of the plane: on its layer of tetrahedra in space, periodic
    across it, the same as on that layer itself; under periodic conditions only; not in plane
    strain."""
    from morphogen.homogenization import LoadingPath
    from morphogen.homogenization.behaviours import Plasticity

    mesh = _square(6, phase=lambda xy: (np.hypot(xy[:, 0] - 0.5, xy[:, 1] - 0.5) < 0.3)
                   .astype(np.int64)).quadratic()  # fmt: skip
    mats = {0: Material(young=70e3, poisson=0.3, plasticity=Plasticity(yield_stress=100.0,
                                                                       hardening=1000.0)),
            1: Material(young=400e3, poisson=0.25)}  # fmt: skip
    path = LoadingPath.from_spec({"times": [0, 1], "increments": 4, "strain": {"11": 0.01}})
    plane = homogenize(mesh, mats, bcs=("periodic", "kubc"), properties=(), paths={"pull": path})
    assert "pull.kubc" not in plane
    layer = homogenize(mesh.layer(), mats, properties=(), paths={"pull": path})
    a, b = plane["pull.periodic"].components(), layer["pull.periodic"].components()
    assert a["S11"] == pytest.approx(b["S11"], rel=1e-9) and abs(a["S22"]) < 1e-6
    assert 100.0 < a["S11"] < 400e3 * 0.01
    assert mesh.layer().order == 2 and mesh.layer().periodic
    with pytest.raises(ValueError, match="generalized plane strain"):
        homogenize(mesh, mats, properties=(), paths={"pull": path}, plane="strain")


def test_assembled_by_chunks(monkeypatch):
    """The stiffness of the problems of the plane assembled by chunks of elements is the
    stiffness assembled at once (the global unknowns of static conditions among them)."""
    import morphogen.homogenization.plane as plane

    mesh = _square(10, phase=lambda xy: (xy[:, 0] > 0.5).astype(np.int64)).quadratic()
    mats = {0: Material.cubic(c11=168.0, c12=121.0, c44=75.0), 1: Material(young=70.0, poisson=0.3)}
    whole = PlaneElasticProblem(mesh, mats, "subc")._stiffness()
    monkeypatch.setattr(plane, "CHUNK", 37)
    parts = PlaneElasticProblem(mesh, mats, "subc")._stiffness()
    assert abs(whole - parts).max() <= 1e-12 * abs(whole).max()


def test_periodic_equations_of_the_plane(tmp_path):
    """The periodic equations of Abaqus and CalculiX of a mesh of the plane: the reference
    nodes of its two axes, the two degrees of freedom of the plane elements of each node of
    its upper sides tied to its image, the areas of its sides times its thickness."""
    from morphogen.io import write_periodic_equations

    mesh = _square(3, length=2.0)
    mesh.thickness = 0.5
    text = write_periodic_equations(tmp_path / "equations.inp", mesh).read_text()
    assert "*NSET, NSET=REF_Y" in text and "REF_Z" not in text
    upper = np.unique(np.concatenate([mesh.side_nodes(0, 1), mesh.side_nodes(1, 1)]))
    assert text.count("*EQUATION") == 2 * len(upper)
    assert "A_x = 1, A_y = 1" in text
    thermal = write_periodic_equations(tmp_path / "heat.inp", mesh, physics="thermal")
    assert thermal.read_text().count("*EQUATION") == len(upper)


def test_plane_hypothesis_of_tetrahedra(tmp_path):
    """The hypothesis of the plane asked of a run whose meshes are tetrahedra is refused."""
    from morphogen.config import ConfigError, load_config

    data = {"model": {"type": "voronoi", "n_cells": 5}, "domain": {"size": 1.0, "periodic": True},
            "mesh": {"size": 0.3},
            "homogenization": {"method": "fe", "plane": "strain",
                               "materials": {1: {"young": 1.0, "poisson": 0.3}}},
            "outputs": {"directory": str(tmp_path)}}  # fmt: skip
    with pytest.raises(ConfigError, match=r"homogenization\.plane"):
        load_config(data, base_dir=tmp_path)


def test_maps_of_grains(tmp_path):
    """An orientation map (EBSD) meshed in its plane by its pixels: two triangles per pixel,
    each with the grain and the orientation of its pixel; the bulk modulus of its crystals
    under every condition, kinematic conditions stiffer than static ones; in space, the
    pixels extruded with their grains; the pixels of no grain one more grain; a run of the
    map by the finite elements of the plane."""
    from morphogen.config import load_config
    from morphogen.mesh.triangles import lattice_map, lattice_mesh
    from morphogen.models.ebsd import EBSD
    from morphogen.models.lattice_field import LatticeField
    from morphogen.pipeline import run

    micro = EBSD(file="ebsd_map.ctf").generate(mg.Domain(size=(16.0, 12.0, 0.5), periodic=False),
                                               seed=1)  # fmt: skip
    assert lattice_map(micro)
    mesh = plane_mesh(micro, size=0.5)
    assert mesh.n_elements == 2 * 32 * 24 and mesh.areas() == pytest.approx(np.full(1536, 0.125))
    labels = micro.cell_labels[:, :, 0].ravel()
    np.testing.assert_array_equal(mesh.cell, np.repeat(labels, 2))
    np.testing.assert_allclose(mesh.orientations, micro.orientations)
    nickel = {1: Material.cubic(c11=246.5, c12=147.3, c44=124.7)}
    out = homogenize(mesh, nickel, bcs=("kubc", "subc"), properties=("bulk_modulus", "stiffness"))
    for bc in ("kubc", "subc"):
        assert out[f"bulk_modulus.{bc}"].value == pytest.approx((246.5 + 2 * 147.3) / 3)
    assert out["stiffness.kubc"]["E1"] > out["stiffness.subc"]["E1"]
    solid = mg.mesh.conforming_mesh(micro, size=0.5)  # in space: the pixels extruded
    assert len(np.unique(solid.cell)) == len(np.unique(labels)) and solid.orientations is not None
    assert np.abs(solid.volumes()).sum() == pytest.approx(16.0 * 12.0 * 0.5)
    phases = np.ones((4, 3, 1), dtype=np.uint8)
    holes = np.zeros((4, 3, 1), dtype=np.int32)
    holes[0, 0, 0] = -1
    field = LatticeField(mg.Domain(size=(4.0, 3.0, 1.0), periodic=False), phases, labels=holes,
                         orientations=[[10.0, 20.0, 30.0]])  # fmt: skip
    grains = lattice_mesh(field)
    assert set(np.unique(grains.cell)) == {0, 1} and len(grains.orientations) == 2
    data = {"model": {"type": "ebsd", "file": "ebsd_map.ctf"},
            "domain": {"size": [16.0, 12.0, 0.5], "periodic": False}, "seed": 1,
            "mesh": {"size": 0.5},
            "homogenization": {"method": "fe", "boundary_conditions": ["kubc"],
                               "materials": {1: {"cubic": [246.5, 147.3, 124.7]}},
                               "properties": ["bulk_modulus"]},
            "outputs": {"directory": str(tmp_path / "out"), "name": "map",
                        "conforming_mesh": ["vtu"]}}  # fmt: skip
    cfg = load_config(data, base_dir=tmp_path)
    assert cfg.mesh.on_plane(micro)
    run(cfg)
    assert (tmp_path / "out" / "map_0000_tri.vtu").exists()


@needs_mmg2d
def test_small_features_halved_where_they_fold(caplog):
    """Where the polygons would fold when their features below a quarter of the size are
    removed, those below half of it are: no flat element, the sides matching."""
    import logging

    from morphogen.distributions import LogNormal

    sheet = SeededLaguerre(dimension=2, diameter=LogNormal(0.12, 0.03), aspect_ratio=2.5,
                           orientation="aligned", crystal_orientations=True).generate(
        mg.Domain(size=(1.0, 1.0, 0.05), periodic=True), seed=1)  # fmt: skip
    with caplog.at_level(logging.INFO, logger="morphogen"):
        mesh = tessellation_mesh(sheet, size=0.05)
    assert "below half of it instead" in caplog.text
    assert mesh.matching_sides() and mesh.min_angles().min() > 3.0
    assert mesh.n_elements < 0.5 * tessellation_mesh(sheet, size=0.05, min_feature=0).n_elements


# -- curved six-node triangles ---------------------------------------------------------------


def _fibres(fraction: float):
    """Long straight fibres in a square array, four in a periodic box of edge 2: the section
    of a square array of cylinders, one per unit cell."""
    radius = float(np.sqrt(fraction / np.pi))
    return LongFibers(radius=radius, volume_fraction=fraction, arrangement="square").generate(
        mg.Domain(size=(2.0, 2.0, 0.5), periodic=True), seed=0
    )


def _coated(core: float = 0.2, coat: float = 0.3):
    """A coated cylinder in a periodic unit cell: its core (phase 1) of radius ``core``, its
    coating (phase 2) to the radius ``coat``, the matrix about them (phase 0)."""
    domain = mg.Domain(size=(1.0, 1.0, 1.0), periodic=True)
    axis = Segments(np.array([[0.47, 0.53, 0.0]]), np.array([[0.47, 0.53, 1.0]]), np.array([core]))
    return CoatedStructure(domain, PrimitiveUnion(domain, None, axis), coat - core, "outside", 2, 0)


class _Sampled:
    """A structure that gives its implicit functions on grids only."""

    def __init__(self, micro):
        self._micro = micro

    def __getattr__(self, name):
        if name in ("implicit_at", "phase_level_sets_at", "level_set_at"):
            raise AttributeError(name)
        return getattr(self._micro, name)


def _perrins(fraction: float, ratio: float) -> float:
    """The conductivity of a square array of cylinders of conductivity ``ratio`` in a matrix
    of unit conductivity (Perrins, McKenzie & McPhedran 1979, Proc. R. Soc. A 369, 207)."""
    f, t = fraction, (1.0 + ratio) / (1.0 - ratio)
    return 1.0 - 2.0 * f / (t + f - 0.305827 * f**4 * t / (t**2 - 1.402958 * f**8)
                            - 0.013362 * f**8)  # fmt: skip


def _conducting(ratio: float) -> dict:
    """A matrix of unit conductivity and cylinders of conductivity ``ratio`` (pores for 0)."""
    cylinders = (Material(void=True) if ratio == 0.0
                 else Material(young=1.0, poisson=0.3, conductivity=ratio))  # fmt: skip
    return {0: Material(young=1.0, poisson=0.3, conductivity=1.0), 1: cylinders}


@needs_mmg2d
def test_curved_triangles_of_discs():
    """The six-node triangles of the section of a square array of fibres (0.4 of the area),
    their nodes on the circles: the area of the fibres within 1e-5 at the size 0.1 and 1e-6
    at 0.05, falling as the fourth power of the size (the straight edges between the nodes of
    the circles 8e-3 and 3e-3 off); the box keeps its area, the sides their matching nodes,
    the elements more than 0.3 of the area elements of their straight triangles. Meshed by
    the level sets, their corners moved onto the circles too: 2e-6 at 0.1. The functions of a
    structure sampled on a grid of the plane put the nodes on their splines: 1e-5."""
    micro = _fibres(0.4)
    errors = []
    for size in (0.1, 0.05):
        straight = plane_mesh(micro, size=size, order=2, curved=False)
        mesh = plane_mesh(micro, size=size, order=2)
        assert mesh.curved and not straight.curved and not mesh.straight().curved
        info = mesh.metadata["curved"]
        assert info["nodes"] == info["interface_nodes"] > 0 and info["sampling"] == 0.0
        assert mesh.areas().sum() == pytest.approx(4.0, rel=1e-13)
        assert mesh.matching_sides() and mesh.min_jacobian() > 0.3
        errors.append(abs(mesh.phase_fractions()[1] / 0.4 - 1.0))
        assert abs(straight.phase_fractions()[1] / 0.4 - 1.0) > 1000 * errors[-1]
    assert errors[0] < 1e-5 and errors[1] < 1e-6 and errors[0] > 6 * errors[1]
    levels = section_mesh(micro, size=0.1, order=2)
    assert levels.metadata["curved"]["nodes"] == levels.metadata["curved"]["interface_nodes"]
    assert levels.phase_fractions()[1] == pytest.approx(0.4, rel=2e-6)
    sampled = curved_triangles(plane_mesh(micro, size=0.1), _Sampled(micro))
    assert sampled.metadata["curved"]["sampling"] > 0.0
    assert sampled.phase_fractions()[1] == pytest.approx(0.4, rel=1e-5)
    with pytest.raises(ValueError, match="six-node"):
        plane_mesh(micro, size=0.1, curved=True)


@needs_mmg2d
@pytest.mark.parametrize("ratio", [10.0, 0.0])
def test_conductivity_of_a_square_array_of_cylinders(ratio):
    """Cylinders filling 0.4 of the plane, ten times as conducting as their matrix or
    insulating (pores left out of the mesh, their walls curved): the curved six-node
    triangles of size 0.05 give the conductivity of Perrins, McKenzie & McPhedran (1979)
    within 2e-5, where the straight ones are 2e-3 off."""
    micro = _fibres(0.4)
    reference = _perrins(0.4, ratio)
    assert reference == pytest.approx({10.0: 1.980607, 0.0: 0.425351}[ratio], abs=1e-6)
    phases = "all" if ratio else "matrix"
    errors = []
    for curved in (True, False):
        mesh = plane_mesh(micro, size=0.05, order=2, curved=curved, phases=phases)
        out = homogenize(mesh, _conducting(ratio), properties=["conductivity_tensor"])
        k = out["conductivity_tensor.periodic"]["tensor"]
        errors.append(abs(k[0, 0] / reference - 1.0))
        if curved:  # the square symmetry of the array, to the error of the elements
            assert abs(k[0, 1]) < 1e-5 * k[0, 0] and k[1, 1] == pytest.approx(k[0, 0], rel=1e-4)
    assert errors[0] < 2e-5 and errors[1] > 2e-3


@needs_mmg2d
def test_reciprocal_theorem_of_keller():
    """Cylinders filling 0.6 of the plane, where the series of Perrins et al. is 5e-4 off:
    the conductivities of the ratios 10 and 1/10 obey the reciprocal theorem of Keller
    (1964), their product 1, within 1e-4 on curved six-node triangles of size 0.1."""
    micro = _fibres(0.6)
    mesh = plane_mesh(micro, size=0.1, order=2)
    k = [homogenize(mesh, _conducting(t), properties=["conductivity_tensor"])
         ["conductivity_tensor.periodic"]["tensor"][0, 0] for t in (10.0, 0.1)]  # fmt: skip
    assert k[0] * k[1] == pytest.approx(1.0, abs=1e-4)
    assert _perrins(0.6, 10.0) * _perrins(0.6, 0.1) == pytest.approx(1.0, abs=1e-3)


def _neutral(core: float, coat: float) -> tuple[dict, float, float]:
    """The materials of a neutral coated cylinder (Hashin & Rosen 1964): its core (phase 1),
    its coating (phase 2), the matrix (phase 0) of the conductivity and of the plane bulk
    modulus ``k = lambda + mu`` of the assemblage of coated cylinders, which the coated
    cylinder then does not disturb; and these two."""
    c = (core / coat) ** 2
    sc, ss = 10.0, 1.0
    sm = ss * ((1 + c) * sc + (1 - c) * ss) / ((1 - c) * sc + (1 + c) * ss)
    kc, muc, ks, mus = 20.0, 8.0, 3.0, 1.5
    km = ks + c / (1.0 / (kc - ks) + (1.0 - c) / (ks + mus))
    out = {}
    for phase, (k, mu, s) in {1: (kc, muc, sc), 2: (ks, mus, ss), 0: (km, 2.0, sm)}.items():
        lam = k - mu  # in plane strain, k = lambda + mu
        young, poisson = mu * (3 * lam + 2 * mu) / (lam + mu), lam / (2 * (lam + mu))
        out[phase] = Material(young=young, poisson=poisson, conductivity=s)
    return out, sm, km


@needs_mmg2d
def test_neutral_coated_cylinder():
    """A coated cylinder whose coating makes it neutral (Hashin & Rosen 1964; Milton 2002): the
    matrix about it keeps its uniform field, and the cell the conductivity and the plane bulk
    modulus of the matrix whatever its conditions. The curved six-node triangles of size 0.1
    give them within 3e-5 under the three conditions, the straight ones 1e-3 off."""
    materials, sm, km = _neutral(0.2, 0.3)
    micro = _coated(0.2, 0.3)
    bcs = ["kubc", "periodic", "subc"]
    for curved, low, high in ((True, 0.0, 3e-5), (False, 5e-4, 5e-3)):
        mesh = plane_mesh(micro, size=0.1, order=2, curved=curved)
        assert set(np.unique(mesh.phase)) == {0, 1, 2}
        out = homogenize(mesh, materials, bcs=bcs, properties=["conductivity_tensor", "stiffness"])
        for bc in bcs:
            k = out[f"conductivity_tensor.{bc}"]["tensor"]
            c = out[f"stiffness.{bc}"]["tensor"]
            bulk = (c[0, 0] + c[0, 1]) / (2 * km) - 1.0
            for error in (k[0, 0] / sm - 1.0, k[1, 1] / sm - 1.0, bulk):
                assert low <= abs(error) < high


@needs_mmg2d
def test_curved_layer_in_space(tmp_path):
    """The layer in space of curved six-node triangles: ten-node tetrahedra whose edges over
    the curved edges are curved as they are, the areas of the phases the volumes of the
    layer over its thickness exactly; its periodic tensors those of the plane within 1e-5
    (the integration points of the curved triangles and tetrahedra differ). The files of
    VTK keep the curved edges."""
    materials, _, _ = _neutral(0.2, 0.3)
    mesh = plane_mesh(_coated(0.2, 0.3), size=0.15, order=2)
    layer = mesh.layer()
    assert layer.curved and layer.min_jacobian() == pytest.approx(mesh.min_jacobian())
    thickness = float(layer.upper[2] - layer.lower[2])
    for p in (0, 1, 2):
        area = mesh.areas()[mesh.phase == p].sum()
        assert layer.volumes()[layer.phase == p].sum() / thickness == pytest.approx(area, rel=1e-12)
    properties = ["stiffness", "conductivity_tensor"]
    plane = homogenize(mesh, materials, properties=properties)
    space = homogenize(layer, materials, properties=properties)
    for key in ("stiffness.periodic", "conductivity_tensor.periodic"):
        a, b = plane[key]["tensor"], space[key]["tensor"]
        assert np.abs(a - b).max() < 1e-5 * np.abs(a).max()
    back = read_tri_mesh(save_mesh(mesh, tmp_path / "curved.vtu"))
    assert back.curved and back.areas().sum() == pytest.approx(1.0, rel=1e-12)
    np.testing.assert_allclose(np.sort(back.areas()), np.sort(mesh.areas()), rtol=1e-9)


# -- the exact discs of the sections -----------------------------------------------------------


@needs_mmg2d
def test_exact_discs_of_fibres():
    """A random bed of fibres (twelve, gaps of 0.02 at least): their discs meshed by their
    circles, the nodes of the interfaces on them to round-off, the edges there at most the
    narrowest gap (three elements across it; the pores in one part), the sides matching,
    the elements of good shape; the areas of the fibres within 1e-5 on six-node triangles,
    which have only their middle nodes to move; the same fibres in a box that is not
    periodic, its sides then walls."""
    from morphogen.homogenization.plane_flow import plane_permeability
    from morphogen.mesh.curved import _plane_interfaces

    micro = LongFibers(radius=0.1, number=12, arrangement="random", min_gap=0.02).generate(
        mg.Domain(size=(1.0, 1.0, 0.25), periodic=True), seed=2
    )
    centres, radii = disc_sections(micro)
    assert len(radii) == 12 and np.allclose(radii, 0.1)
    linear = plane_mesh(micro, size=0.05)
    assert linear.metadata["mesher"] == "exact discs (mmg2d)" and linear.matching_sides()
    assert linear.min_angles().min() > 10.0
    shifts = np.array([[i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)], dtype=float)
    images = (centres[:, None, :] + shifts[None]).reshape(-1, 2)
    interfaces, _ = _plane_interfaces(linear.quadratic())
    corners = linear.quadratic().nodes[interfaces[:, :2]]  # (edges, 2, 2)
    to = np.linalg.norm(corners[:, :, None, :] - images[None, None], axis=3) - 0.1
    assert np.abs(to).min(axis=2).max() < 1e-12  # the nodes of the circles on them
    gaps = np.linalg.norm(images[:, None] - images[None], axis=2) - 0.2
    middles = 0.5 * (images[:, None] + images[None])
    gaps[(gaps < -0.1) | np.any((middles < 0.0) | (middles > 1.0), axis=2)] = np.inf
    a, b = np.unravel_index(np.argmin(gaps), gaps.shape)
    narrowest, middle = gaps[a, b], 0.5 * (images[a] + images[b])
    assert narrowest == pytest.approx(0.02, rel=1e-3)
    near = np.linalg.norm(corners.mean(axis=1) - middle, axis=1) < 0.05
    length = np.linalg.norm(corners[:, 1] - corners[:, 0], axis=1)
    assert near.any() and length[near].max() < narrowest
    mesh = plane_mesh(micro, size=0.05, order=2)
    assert mesh.phase_fractions()[1] == pytest.approx(12 * np.pi * 0.01, rel=1e-5)
    pores = {0: Material(void=True), 1: Material(young=1.0, poisson=0.3)}
    assert plane_permeability(mesh, pores)["parts"] == 1
    window = LongFibers(radius=0.1, number=10, arrangement="random", min_gap=0.02).generate(
        mg.Domain(size=(1.0, 1.0, 0.25), periodic=False), seed=3
    )
    closed = plane_mesh(window, size=0.05, order=2)
    assert closed.metadata["mesher"] == "exact discs (mmg2d)" and not closed.periodic
    assert closed.areas().sum() == pytest.approx(1.0, rel=1e-12)


@needs_mmg2d
def test_exact_discs_of_spheres_and_what_they_leave():
    """The section of hardcore spheres in a plane: discs of the radii of their cuts, meshed
    exactly (2e-6 of their area at the size 0.04); two fibres that meet, by the union of
    their discs, within 1e-5 of its area, two discs less their lens, at the size 0.05 (4e-6;
    3e-8 at 0.0125, the fourth power of the size), 5e-3 off at least with the chords;
    tangent fibres and oblique ones by the level sets."""
    spheres = mg.models.HardcoreSpheres(volume_fraction=0.3, radius=0.3).generate(
        mg.Domain.cube(2.0, periodic=True), seed=4
    )
    _, radii = disc_sections(spheres, 1.0)
    assert len(radii) and np.all(radii <= 0.3)
    mesh = plane_mesh(spheres, size=0.04, z=1.0, order=2)
    assert mesh.metadata["mesher"] == "exact discs (mmg2d)" and mesh.matching_sides()
    exact = np.pi * float((radii**2).sum()) / 4.0
    assert mesh.phase_fractions()[1] == pytest.approx(exact, rel=1e-5)
    oblique = LongFibers(radius=0.1, volume_fraction=0.3, misalignment=5.0).generate(
        mg.Domain.cube(1.0, periodic=True), seed=1
    )
    assert disc_sections(oblique) is None
    domain = mg.Domain(size=(1.0, 1.0, 0.2), periodic=True)

    def pair(distance: float):
        axes = Segments(np.array([[0.3, 0.5, 0.0], [0.3 + distance, 0.5, 0.0]]),
                        np.array([[0.3, 0.5, 0.2], [0.3 + distance, 0.5, 0.2]]),
                        np.array([0.2, 0.2]))  # fmt: skip
        return PrimitiveUnion(domain, None, axes)

    union = plane_mesh(pair(0.3), size=0.05, order=2)
    assert union.metadata["mesher"] == "exact discs (mmg2d)" and union.metadata["meeting"] == 1
    lens = 2 * 0.04 * np.arccos(0.3 / 0.4) - 0.15 * np.sqrt(0.16 - 0.09)
    exact = 2 * np.pi * 0.04 - lens
    assert union.phase_fractions()[1] == pytest.approx(exact, rel=1e-5)
    chords = plane_mesh(pair(0.3), size=0.05, order=2, curved=False).phase_fractions()[1]
    assert abs(chords / exact - 1.0) > 5e-3
    assert disc_mesh(pair(0.4), size=0.05) is None  # tangent
    assert plane_mesh(pair(0.4), size=0.05).metadata["mesher"].startswith("section")


@needs_mmg2d
def test_exact_rings_of_coated_and_hollow_fibres():
    """The coated cylinder of the neutral inclusion meshed by its exact rings — its core, its
    coating and the matrix: its conductivity and plane bulk modulus within 5e-6 at the size
    0.1, five times closer than on its level sets; shells of fibres about a core of a third
    phase or hollow, by their rings, their areas within 1e-5; two coated spheres cut by the
    plane, the coating of each cut that of the coated sphere; coatings that meet, by the
    exact contours of their union (tests/test_plane_contours.py)."""
    materials, sm, km = _neutral(0.2, 0.3)
    mesh = plane_mesh(_coated(0.2, 0.3), size=0.1, order=2)
    assert mesh.metadata["mesher"] == "exact discs (mmg2d)"
    out = homogenize(mesh, materials, properties=["conductivity_tensor", "stiffness"])
    k, c = out["conductivity_tensor.periodic"]["tensor"], out["stiffness.periodic"]["tensor"]
    assert abs(k[0, 0] / sm - 1.0) < 5e-6 and abs((c[0, 0] + c[0, 1]) / (2 * km) - 1.0) < 5e-6
    fibres = LongFibers(radius=0.1, number=10, arrangement="random", min_gap=0.05)
    domain = mg.Domain(size=(1.0, 1.0, 0.25), periodic=True)
    for core in (3, 0):
        shells = Coating(model=fibres, thickness=0.03, side="inside", core_phase=core)
        micro = shells.generate(domain, seed=2)
        _, radii, bands = disc_layers(micro)
        assert np.allclose(radii, [0.07, 0.1]) and list(bands) == [core, 1, 0]
        mesh = plane_mesh(micro, size=0.05, order=2)
        assert mesh.metadata["mesher"] == "exact discs (mmg2d)"
        fractions = mesh.phase_fractions()
        assert fractions[1] == pytest.approx(10 * np.pi * (0.1**2 - 0.07**2), rel=1e-5)
        if core:
            assert fractions[core] == pytest.approx(10 * np.pi * 0.07**2, rel=1e-5)
    box = mg.Domain.cube(2.0, periodic=True)
    centres = np.array([[0.5, 0.5, 1.1], [1.4, 1.3, 0.8]])
    two = PrimitiveUnion(box, Spheres(centres, np.array([0.3, 0.25])), None)
    coated = CoatedStructure(box, two, 0.06, "outside", 2, 0)
    _, radii, bands = disc_layers(coated, 1.0)
    cut = np.sqrt(np.array([[0.3, 0.36], [0.25, 0.31]]) ** 2 - np.array([[0.01], [0.04]]))
    np.testing.assert_allclose(np.sort(radii, axis=0), np.sort(cut, axis=0), rtol=1e-12)
    mesh = plane_mesh(coated, size=0.05, z=1.0, order=2)
    fractions = mesh.phase_fractions()
    assert fractions[1] == pytest.approx(np.pi * (cut[:, 0] ** 2).sum() / 4.0, rel=1e-5)
    assert fractions[2] == pytest.approx(np.pi * np.diff(cut**2, axis=1).sum() / 4.0, rel=1e-5)
    close = LongFibers(radius=0.1, number=10, arrangement="random", min_gap=0.02)
    meeting = Coating(model=close, thickness=0.03).generate(domain, seed=2)
    assert disc_mesh(meeting, size=0.05) is None
    assert plane_mesh(meeting, size=0.05).metadata["mesher"] == "exact contours (mmg2d)"


def _grid_fraction(centres: np.ndarray, radii: np.ndarray, n: int = 4000) -> float:
    """The fraction of the periodic unit square in the union of discs, counted at the centres
    of the cells of an ``n`` x ``n`` grid (within about 1e-5 for ``n`` 4000)."""
    inside = np.zeros((n, n), dtype=bool)
    h = 1.0 / n
    for (x, y), r in zip(centres, radii, strict=True):
        i = np.arange(int(np.floor((x - r) / h)), int(np.ceil((x + r) / h)) + 1)
        j = np.arange(int(np.floor((y - r) / h)), int(np.ceil((y + r) / h)) + 1)
        mask = ((i + 0.5) * h - x)[:, None] ** 2 + ((j + 0.5) * h - y)[None, :] ** 2 < r * r
        inside[np.ix_(i % n, j % n)] |= mask
    return float(inside.mean())


@needs_mmg2d
def test_exact_union_of_boolean_discs():
    """Boolean cylinders along z cut by a plane: discs that meet (a Boolean model of discs),
    meshed by the arcs of the boundary of their union — the circles cut where they cross,
    the corners of the union nodes of both, the arcs inside other discs left out: the area
    of the union within 5e-5 of a count on a grid of 4000 x 4000 points (which is within
    1e-5), 1e-3 off at least with the chords; the sides matching. The reciprocal theorem of
    Keller holds for the conductivity tensors of any microstructure of two phases in the
    plane (Mendelson 1975), ``K(t) R K(1/t) R^T = I`` with ``R`` the quarter turn: within
    6e-4 on these curved triangles, their sizes graded toward the corners of the union,
    where the fields are singular — 1.5e-3 off at least without. A disc inside another,
    which a third crosses, is left out: the mesh of the other two, the area of their union
    within 1e-5."""
    from morphogen.models.boolean import BooleanCylinders
    from morphogen.orientations import Aligned

    model = BooleanCylinders(radius=0.06, length=0.4, volume_fraction=0.4,
                             orientation=Aligned(direction=(0.0, 0.0, 1.0)))  # fmt: skip
    micro = model.generate(mg.Domain.cube(1.0, periodic=True), seed=1)
    centres, radii = disc_sections(micro)
    mesh = plane_mesh(micro, size=0.04, order=2)
    assert mesh.metadata["mesher"] == "exact discs (mmg2d)" and mesh.metadata["meeting"] > 20
    assert mesh.matching_sides() and mesh.min_jacobian() > 0.3
    counted = _grid_fraction(centres, radii)
    assert mesh.phase_fractions()[1] == pytest.approx(counted, abs=5e-5)
    chords = plane_mesh(micro, size=0.04, order=2, curved=False).phase_fractions()[1]
    assert abs(chords - counted) > 1e-3
    quarter = np.array([[0.0, -1.0], [1.0, 0.0]])

    def keller(mesh: TriMesh) -> float:
        k = [homogenize(mesh, _conducting(t), properties=["conductivity_tensor"])
             ["conductivity_tensor.periodic"]["tensor"][:2, :2] for t in (10.0, 0.1)]  # fmt: skip
        return float(np.abs(k[0] @ quarter @ k[1] @ quarter.T - np.eye(2)).max())

    assert keller(mesh) < 6e-4
    with pytest.MonkeyPatch.context() as patch:  # the sizes not graded toward the corners
        patch.setattr("morphogen.mesh.triangles.CORNER_REFINEMENT", 1.0)
        flat = plane_mesh(micro, size=0.04, order=2)
        assert len(flat.elements) < 0.6 * len(mesh.elements) and keller(flat) > 1.5e-3
    domain = mg.Domain(size=(1.0, 1.0, 0.2), periodic=True)

    def fibres(xy: list, radii: list):
        xy = np.asarray(xy, dtype=float)
        ends = [np.column_stack([xy, np.full(len(xy), z)]) for z in (0.0, 0.2)]
        axes = Segments(ends[0], ends[1], np.asarray(radii))
        return plane_mesh(PrimitiveUnion(domain, None, axes), size=0.05, order=2)

    two = fibres([[0.5, 0.5], [0.72, 0.5]], [0.25, 0.15])
    three = fibres([[0.5, 0.5], [0.72, 0.5], [0.55, 0.5]], [0.25, 0.15, 0.05])
    assert three.metadata["meeting"] == 3 and len(three.elements) == len(two.elements)
    d, a, b = 0.22, 0.25, 0.15  # the lens of the two
    lens = (a * a * np.arccos((d * d + a * a - b * b) / (2.0 * d * a))
            + b * b * np.arccos((d * d + b * b - a * a) / (2.0 * d * b))
            - 0.5 * np.sqrt((a + b - d) * (d + a - b) * (d - a + b) * (d + a + b)))  # fmt: skip
    exact = np.pi * (a * a + b * b) - lens
    assert three.phase_fractions()[1] == pytest.approx(exact, rel=1e-5)


def _rods(centres, radii, periodic=True, size=(1.0, 1.0)) -> PrimitiveUnion:
    """Straight fibres along z: the discs of their section, in a box of the sides ``size``."""
    xy = np.asarray(centres, dtype=float).reshape(-1, 2)
    ends = [np.column_stack([xy, np.full(len(xy), z)]) for z in (0.0, 0.25)]
    domain = mg.Domain(size=(*size, 0.25), periodic=periodic)
    return PrimitiveUnion(domain, None, Segments(*ends, np.broadcast_to(radii, len(xy)).copy()))


def _inside(mesh: TriMesh, centres, radii, tol: float) -> np.ndarray:
    """The triangles whose three corners lie in one disc, within ``tol`` of it (in one of its
    images in a periodic box): those of the polygon of its nodes, the others outside it."""
    images = np.arange(-1, 2) if mesh.periodic else [0]
    shifts = np.array([(i, j) for i in images for j in images]) * mesh.size
    inside = np.zeros(mesh.n_elements, dtype=bool)
    for c, r in zip(np.reshape(centres, (-1, 2)), np.ravel(radii), strict=True):
        for shift in shifts:
            near = np.linalg.norm(mesh.nodes - c - shift, axis=1) <= r + tol
            inside |= near[mesh.elements[:, :3]].all(axis=1)
    return inside


def _nodes_at(mesh: TriMesh, point, tol: float) -> int:
    """The number of nodes of a mesh within ``tol`` of a point."""
    return int(np.count_nonzero(np.linalg.norm(mesh.nodes - point, axis=1) <= tol))


@needs_mmg2d
def test_discs_of_an_array_that_touch_the_sides():
    """A hexagonal array of cylinders of radius 1 in a periodic box of edge 8, the centres at
    x = 1, 3, 5, 7: the discs touch the sides x = 0 and x = 8 at one point each, where mmg2d
    failed. Meshed by their exact circles, these points nodes of both sides, the sides
    matching: the fraction of the four discs within 1e-5 on curved edges, below it by 1 % at
    most on chords, and the phase of each triangle that of its place in or out of the
    polygons of the discs."""
    micro = LongFibers(radius=1.0, volume_fraction=0.15, arrangement="hexagonal").generate(
        mg.Domain(size=(8.0, 8.0, 4.0), periodic=True), seed=1
    )
    centres, radii = disc_sections(micro)
    left = np.isclose(centres[:, 0], 1.0, atol=1e-9)
    right = np.isclose(centres[:, 0], 7.0, atol=1e-9)
    assert left.any() and right.any() and np.allclose(radii, 1.0)
    exact = len(radii) * np.pi / 64.0
    for order in (1, 2):
        mesh = plane_mesh(micro, size=0.5, order=order)
        assert mesh.metadata["mesher"] == "exact discs (mmg2d)" and mesh.matching_sides()
        assert mesh.areas().sum() == pytest.approx(64.0, rel=1e-12)
        assert np.array_equal(mesh.phase == 1, _inside(mesh, centres, radii, 1e-8))
        for y in centres[left | right, 1]:
            assert _nodes_at(mesh, (0.0, y), 1e-8) == _nodes_at(mesh, (8.0, y), 1e-8) == 1
        fraction = mesh.phase_fractions()[1]
        if order == 1:
            assert 0.99 * exact < fraction < exact
        else:
            assert fraction == pytest.approx(exact, rel=1e-5) and mesh.min_jacobian() >= 0.3


@needs_mmg2d
@pytest.mark.parametrize("periodic", [True, False])
def test_discs_that_touch_a_side_or_a_corner(periodic):
    """A disc of radius 0.17 that touches a side of the unit square, two of them, or whose
    circle passes by a corner, at gaps of 0 and of 1e-15 to 1e-6 of the square on either side
    of the contact: meshed without a warning, the point of contact a node of the side (of
    the opposite one too in a periodic square). The area of the disc in the square within
    1e-5 on curved edges: that of the disc, but for a circle by the corner of a square with
    walls — by Thales' theorem half a disc and the right triangle between the corner and the
    ends of a diameter if its centre is inside, none if it is outside."""
    r, u = 0.17, np.array([0.6, 0.8])
    disc, half = np.pi * r**2, 0.5 * np.pi * r**2 + 0.5 * (1.2 * r) * (1.6 * r)
    places = {
        "left": (lambda d: (d, 0.43), [(0.0, 0.43)], disc),
        "right": (lambda d: (1.0 - d, 0.43), [(1.0, 0.43)], disc),
        "bottom": (lambda d: (0.43, d), [(0.43, 0.0)], disc),
        "top": (lambda d: (0.43, 1.0 - d), [(0.43, 1.0)], disc),
        "two sides": (lambda d: (d, 1.0 - d), [(0.0, 1.0 - r), (r, 1.0)], disc),
        "corner": (lambda d: 1.0 - d * u, [(1.0, 1.0)], disc if periodic else half),
        "corner, from outside": (lambda d: -d * u, [(0.0, 0.0)], disc if periodic else 0.0),
    }
    gaps = [0.0, *(sign * g for g in (1e-15, 1e-12, 1e-9, 1e-6) for sign in (1.0, -1.0))]
    for name, (centre, contacts, area) in places.items():
        for k, gap in enumerate(gaps):
            c, order = centre(r + gap), 2 if k % 3 == 0 else 1
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                mesh = plane_mesh(_rods([c], r, periodic), size=0.1, order=order)
            assert mesh.metadata["mesher"] == "exact discs (mmg2d)", (name, gap)
            assert mesh.periodic == periodic and (not periodic or mesh.matching_sides())
            assert mesh.areas().sum() == pytest.approx(1.0, rel=1e-12)
            assert mesh.min_jacobian() >= 0.3
            inside = _inside(mesh, [c], [r], abs(gap) + 1e-9)
            assert np.array_equal(mesh.phase == 1, inside), (name, gap)
            for x, y in contacts:
                shared = [(x, y)]
                if periodic:  # (the same point of the opposite side)
                    shared += [(1.0 - x, y)] if x in (0.0, 1.0) else []
                    shared += [(x, 1.0 - y)] if y in (0.0, 1.0) else []
                for point in shared:
                    assert _nodes_at(mesh, point, 3e-6) == 1, (name, gap, point)
            found = float(mesh.areas()[mesh.phase == 1].sum())
            if order == 2:
                assert found == pytest.approx(area, rel=1e-5, abs=1e-12), (name, gap)
            else:
                assert 0.988 * area - 1e-12 <= found <= area + 1e-6, (name, gap)


@needs_mmg2d
def test_coated_and_crossing_discs_that_touch_a_side():
    """The contacts of rings and of unions with a side of a periodic square: a coated disc
    whose coating touches it; two discs that cross each other and touch it both; two that
    cross each other at a point of the side, the corner of their union, or within 1e-9 to
    1e-6 of it (triangles of the wrong phase, sides that did not match or mmg2d failing);
    the areas of the closed forms, two discs less their lens, within 2e-5."""
    core, coat = 0.2, 0.3
    domain = mg.Domain(size=(1.0, 1.0, 1.0), periodic=True)
    axis = Segments(np.array([[coat, 0.53, 0.0]]), np.array([[coat, 0.53, 1.0]]), np.array([core]))
    coated = CoatedStructure(domain, PrimitiveUnion(domain, None, axis), coat - core, "outside",
                             2, 0)  # fmt: skip
    mesh = plane_mesh(coated, size=0.1, order=2)
    assert mesh.metadata["mesher"] == "exact discs (mmg2d)" and mesh.matching_sides()
    assert _nodes_at(mesh, (0.0, 0.53), 3e-6) == _nodes_at(mesh, (1.0, 0.53), 3e-6) == 1
    fractions = mesh.phase_fractions()
    assert fractions[1] == pytest.approx(np.pi * core**2, rel=2e-5)
    assert fractions[2] == pytest.approx(np.pi * (coat**2 - core**2), rel=2e-5)

    def union(centres, r=0.2):
        d = float(np.linalg.norm(np.subtract(*centres)))
        lens = 2 * r * r * np.arccos(d / (2 * r)) - 0.5 * d * np.sqrt(4 * r * r - d * d)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            mesh = plane_mesh(_rods(centres, r), size=0.1, order=2)
        assert mesh.metadata["mesher"] == "exact discs (mmg2d)" and mesh.matching_sides()
        assert mesh.areas().sum() == pytest.approx(1.0, rel=1e-12)
        exact = 2 * np.pi * r * r - lens
        assert mesh.phase_fractions()[1] == pytest.approx(exact, rel=2e-5)
        return mesh

    both = union([[0.2, 0.35], [0.2, 0.65]])
    for y in (0.35, 0.65):
        assert _nodes_at(both, (0.0, y), 3e-6) == _nodes_at(both, (1.0, y), 3e-6) == 1
    for gap in (0.0, 1e-9, -1e-9, 3e-8, -3e-8, 1e-6, -1e-6):  # (0.16, 0.12, 0.2: a right angle)
        corner = union([[0.16 + gap, 0.38], [0.16 + gap, 0.62]])
        assert _nodes_at(corner, (0.0, 0.5), 3e-6) == _nodes_at(corner, (1.0, 0.5), 3e-6) == 1


@needs_mmg2d
@pytest.mark.parametrize("periodic", [True, False])
def test_discs_that_graze_a_side(periodic):
    """A disc of radius 0.17 that crosses a side of the unit square by a depth of 13 % to 0.01 %
    of its radius (at 30 to 0.8 degrees), or two of them, or whose centre is beyond the side:
    its area in the square within 1e-5 on curved edges, the least ratio of the Jacobian 0.3,
    the opposite sides matching. Triangles that spanned the thin wedges between the circle and
    the side flat would have folded, and their middle nodes gave way toward the chords: up to
    2e-3 of the area was lost, an eighth of that of a cap alone in a square with walls. Discs
    of half the size of the elements too, whose circles have few points in the wedges."""
    r, disc = 0.17, np.pi * 0.17**2
    for depth in (0.13, 0.08, 0.05, 0.035, 0.03, 0.01, 3e-3, 1e-3, 1e-4):
        d, angle = r * (1.0 - depth), np.arccos(1.0 - depth)
        cap = 0.0 if periodic else r * r * (angle - np.sin(angle) * np.cos(angle))
        places = {
            "left": ((d, 0.43), disc - cap),
            "right": ((1.0 - d, 0.43), disc - cap),
            "bottom": ((0.43, d), disc - cap),
            "top": ((0.43, 1.0 - d), disc - cap),
            "two sides": ((d, 1.0 - d), disc - 2.0 * cap),
            "from outside": ((-d, 0.43), disc if periodic else cap),
        }
        for name, (centre, area) in places.items():
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                mesh = disc_mesh(_rods([centre], r, periodic), size=0.1, order=2)
            assert mesh.min_jacobian() >= 0.3 and (not periodic or mesh.matching_sides())
            found = float(mesh.areas()[mesh.phase == 1].sum())
            assert found == pytest.approx(area, rel=1e-5), (name, depth)
    for r, angle in itertools.product((0.1, 0.05), (5.0, 16.0, 20.0)):
        mesh = disc_mesh(_rods([(r * np.cos(np.radians(angle)), 0.43)], r), size=0.1, order=2)
        assert mesh.phase_fractions()[1] == pytest.approx(np.pi * r * r, rel=2e-5), (r, angle)


@needs_mmg2d
def test_coated_and_crossing_discs_that_graze_a_side():
    """Rings and unions that cross a side of a periodic square at a grazing angle: a coated
    disc whose coating crosses it at 5 or 20 degrees, or whose core does, the areas of both
    within 1e-5; two discs that cross each other, in the square or at a point of the side, and
    both cross the side at 8 to 12 degrees or at 20, less their lens (7e-5 to 3e-4 off
    before)."""
    core, coat = 0.2, 0.3
    domain = mg.Domain(size=(1.0, 1.0, 0.25), periodic=True)
    for grazing, angle in itertools.product((coat, core), (5.0, 20.0)):
        rod = _rods([(grazing * np.cos(np.radians(angle)), 0.53)], core)
        coated = CoatedStructure(domain, rod, coat - core, "outside", 2, 0)
        mesh = disc_mesh(coated, size=0.1, order=2)
        assert mesh.min_jacobian() >= 0.3 and mesh.matching_sides()
        fractions = mesh.phase_fractions()
        assert fractions[1] == pytest.approx(np.pi * core**2, rel=1e-5)
        assert fractions[2] == pytest.approx(np.pi * (coat**2 - core**2), rel=1e-5)
    r = 0.17
    on_side = [((a, a), r * np.sin(np.radians(a))) for a in (10.0, 20.0)]
    for angles, half in (((8.0, 12.0), 0.1), ((20.0, 17.0), 0.1), *on_side):
        x = r * np.cos(np.radians(angles))
        centres = [(x[0], 0.5 - half), (x[1], 0.5 + half)]
        mesh = disc_mesh(_rods(centres, r), size=0.1, order=2)
        d = float(np.linalg.norm(np.subtract(*centres)))
        lens = 2 * r * r * np.arccos(d / (2 * r)) - 0.5 * d * np.sqrt(4 * r * r - d * d)
        assert mesh.metadata["meeting"] > 0 and mesh.min_jacobian() >= 0.3
        assert mesh.matching_sides()
        assert mesh.phase_fractions()[1] == pytest.approx(2 * np.pi * r * r - lens, rel=1e-5)


@needs_mmg2d
def test_discs_that_do_not_graze_a_side_keep_their_meshes(monkeypatch):
    """The grading of the wedges by a side (``contours.GRAZING``, ``SHARP_CROSSING``) leaves
    the meshes of the other discs as they are without it, node for node: those that cross a
    side at 31 or 45 degrees, that touch it (within 1e-6 too) or pass it by, or that cross it
    at 8 or 20 degrees inside another disc or beyond its end. A disc that crosses it at 14
    degrees is refined, and one at 29 degrees, by less."""
    from morphogen.mesh import contours, triangles

    def at(angle, y=0.43, **options):
        return _rods([(0.17 * np.cos(np.radians(angle)), y)], 0.17, **options)

    others = [
        *(at(angle) for angle in (31.0, 45.0)),
        *(_rods([(0.17 + gap, 0.43)], 0.17) for gap in (0.0, 1e-6, -1e-6, 1e-3)),
        *(_rods([(0.17 * np.cos(np.radians(angle)), 0.5), (0.03, 0.5)], [0.17, 0.12])
          for angle in (8.0, 20.0)),
        *(at(angle, y=-0.1, periodic=False) for angle in (8.0, 20.0)),
    ]  # fmt: skip
    micros = [at(14.0), at(29.0), *others]
    graded = [disc_mesh(micro, size=0.1, order=2) for micro in micros]
    monkeypatch.setattr(contours, "GRAZING", 0.0)
    monkeypatch.setattr(triangles, "SHARP_CROSSING", 0.0)
    plain = [disc_mesh(micro, size=0.1, order=2) for micro in micros]
    assert graded[0].n_elements > 2 * plain[0].n_elements
    assert 1.2 * plain[1].n_elements < graded[1].n_elements < 0.6 * graded[0].n_elements
    for k, (mesh, before) in enumerate(zip(graded[2:], plain[2:], strict=True)):
        assert np.array_equal(mesh.nodes, before.nodes), k
        assert np.array_equal(mesh.elements, before.elements), k


def test_sizes_where_a_circle_grazes_a_side():
    """The size field of a circle of radius 0.4 that crosses the side x = 0 of a unit square at
    10 degrees: along the circle and along the side, a third of the gap between them on the
    rays from the centre up to 15 degrees from the normal (within the spacing of its points),
    the least size at the crossings; so too across the lens of a circle whose centre is
    outside the square, but not across the one beyond the side of a square with walls."""
    from morphogen.mesh.triangles import GAP_ELEMENTS, GRADE, _DiscSizes

    r, floor, off = 0.4, 1e-4, 0.4 * np.cos(np.radians(10.0))
    for sign in (1.0, -1.0):  # (the centre in the square, or outside)
        field = _DiscSizes(np.array([[sign * off, 0.5]]), np.array([r]), np.zeros(2), np.ones(2),
                           0.1, False, floor)  # fmt: skip
        a = np.radians(np.linspace(10.0, 15.0, 41) if sign > 0 else np.linspace(0.0, 10.0, 81))
        circle = np.column_stack([sign * (off - r * np.cos(a)), 0.5 + r * np.sin(a)])
        side = np.column_stack([np.zeros(len(a)), 0.5 + off * np.tan(a)])
        third = np.maximum(np.abs(circle[:, 0]) / GAP_ELEMENTS, floor)
        for points in (circle, side):
            sizes = field(points)
            assert np.all(sizes >= third * (1.0 - 1e-9))
            assert np.all(sizes <= third + GRADE * 0.1 / 4.0)
        crossing = r * np.sin(np.radians(10.0))
        np.testing.assert_allclose(field([[0.0, 0.5 - crossing], [0.0, 0.5 + crossing]]), floor)
        middle = floor + GRADE * crossing if sign > 0 else (r - off) / GAP_ELEMENTS
        assert field([[0.0, 0.5]])[0] == pytest.approx(middle, rel=1e-9)


def test_sizes_where_a_circle_crosses_a_side_at_a_sharp_angle(monkeypatch):
    """The size field of a circle of radius 0.4 that crosses the side x = 0 of a unit square at
    20 degrees: an eighth of what it would be at the two crossings (the least size at least),
    growing from there, and what it was far from them; as it was at 31 degrees, and at 20
    degrees where the crossings are inside another disc or beyond the end of the side."""
    from morphogen.mesh import triangles

    r, size, floor = 0.4, 0.1, 1e-4
    x = np.column_stack([np.zeros(401), np.linspace(0.0, 1.0, 401)])  # along the side

    def fields(angle, y=0.5, others=(), least=floor):
        """On the points of the side and at its crossings, with the rule and without it."""
        cs = np.array([(r * np.cos(np.radians(angle)), y), *(c for c, _ in others)])
        rs = np.array([r, *(s for _, s in others)])
        ends = y + r * np.sin(np.radians(angle)) * np.array([-1.0, 1.0])
        at = np.concatenate([x, np.column_stack([np.zeros(2), ends])])
        out = []
        for sharp in (30.0, 0.0):
            monkeypatch.setattr(triangles, "SHARP_CROSSING", sharp)
            pairs = {(0, k) for k in range(1, len(rs))}
            field = triangles._DiscSizes(cs, rs, np.zeros(2), np.ones(2), size, False, least,
                                         pairs)  # fmt: skip
            out.append(field(at))
        return *out, np.abs(at[:, 1:] - ends).min(axis=1)

    ratio = triangles.CORNER_REFINEMENT
    for least in (floor, 0.02):
        with_, without, distance = fields(20.0, least=least)
        tip = np.maximum(without[-2:] / ratio, least)
        np.testing.assert_allclose(with_[-2:], tip, rtol=1e-12)
        grown = np.minimum(without, tip[0] + triangles.GRADE * distance)
        np.testing.assert_allclose(with_, grown, rtol=1e-9)
    for case in ({"angle": 31.0}, {"angle": 20.0, "others": [((0.0, 0.5), 0.2)]},
                 {"angle": 20.0, "y": -0.2}):  # fmt: skip
        with_, without, _ = fields(**case)
        np.testing.assert_array_equal(with_, without)


@needs_mmg2d
def test_phases_across_the_gaps_of_a_dense_bed():
    """The phases of the triangles between fibres packed in contact, 6e-8 of the box apart:
    those of the regions of their circles — a triangle is in a fibre if its corners are —,
    where the centroids of some 40 of them, between a chord and its arc, gave them that of the
    fibres and joined these; a square without a circle, that of its middle."""
    micro = LongFibers(radius=0.07, volume_fraction=0.4).generate(
        mg.Domain(size=(1.0, 1.0, 1.0), periodic=True), seed=0
    )
    centres, radii = disc_sections(micro)
    mesh = disc_mesh(micro, size=0.05)
    assert np.array_equal(mesh.phase == 1, _inside(mesh, centres, radii, 1e-9))
    # in a disc about it, and by one that touches it from outside
    for centre, radius, phase in (((0.5, 0.5), 2.0, 1), ((-0.3, 0.5), 0.3, 0)):
        mesh = disc_mesh(_rods([centre], radius, periodic=False), size=0.25, order=2)
        assert mesh.phase_fractions() == {phase: pytest.approx(1.0, rel=1e-12)}


@needs_mmg2d
def test_discs_where_mmg2d_fails(monkeypatch):
    """The discs given to mmg2d again in another order of their nodes where it fails, loses
    an edge or leaves a triangle of no area that has none across its longest edge; where it
    does so twice, a warning, None, and plane_mesh meshes them by their contours."""
    from morphogen.mesh import triangles

    micro, calls, run = _rods([[0.4, 0.5]], 0.2), [], triangles._run
    exact = np.pi * 0.04

    def failing(times: int, how: str = "fails"):
        def tried(*args):
            calls.append(args)
            if len(calls) > times:
                return run(*args)
            if how == "loses":  # a mesh of the square that holds neither its nodes nor its circle
                nodes, elements, _, _ = background_triangulation((4, 4), (0.0, 0.0), (1.0, 1.0))
                return {"Vertices": nodes, "Triangles": elements}
            if how == "flat":  # one triangle more, on three nodes of a side
                out = run(*args)
                flat = np.flatnonzero(out["Vertices"][:, 1] == 0.0)[:3]
                return {**out, "Triangles": np.vstack([out["Triangles"], flat])}
            raise RuntimeError("mmg2d_O3 failed (exit code 1):\n  -- MMG2D")

        calls.clear()
        monkeypatch.setattr(triangles, "_run", tried)

    reasons = {
        "fails": r"mmg2d_O3 failed \(exit code 1\)",
        "loses": r"mmg2d lost \d+ of the \d+ edges",
        "flat": "mmg2d left a triangle of no area",
    }
    for how, reason in reasons.items():
        failing(1, how)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            mesh = disc_mesh(micro, size=0.1, order=2)
        assert len(calls) == 2 and mesh.matching_sides()
        assert mesh.phase_fractions()[1] == pytest.approx(exact, rel=1e-5)
        failing(2, how)
        with pytest.warns(RuntimeWarning, match=f"disc mesh: {reason}; the section is left to"):
            assert disc_mesh(micro, size=0.1) is None
        assert len(calls) == 2
    failing(2)
    with pytest.warns(RuntimeWarning, match="the section is left to its contours"):
        mesh = plane_mesh(micro, size=0.1, order=2)
    assert mesh.metadata["mesher"] == "exact contours (mmg2d)"
    assert mesh.phase_fractions()[1] == pytest.approx(exact, rel=1e-5)


def test_triangles_of_no_area_flipped():
    """Three triangles on the nodes 0 to 3 of a line and the node 4 over it, two of them of no
    area, one on the longest edge of the other: flipped, in whatever order they come, they
    leave the fan from the node 4. A RuntimeError where none lies across that edge."""
    from morphogen.mesh import triangles

    nodes = np.array([[0.0, 0.0], [0.25, 0.0], [0.5, 0.0], [1.0, 0.0], [0.5, 1.0]])
    for elements in itertools.permutations([(0, 1, 2), (0, 2, 3), (0, 3, 4)]):
        mesh = TriMesh(nodes, elements, np.zeros(3, dtype=int), (0.0, 0.0), (1.0, 1.0))
        assert len(triangles._flat(mesh)) == 2
        triangles._flip_flat(mesh)
        fan = mesh.elements[np.argsort(mesh.elements.sum(axis=1))]
        assert np.sort(fan, axis=1).tolist() == [[0, 1, 4], [1, 2, 4], [2, 3, 4]]
        # (counterclockwise still)
        assert triangles._signed_areas(nodes, fan).tolist() == [0.125, 0.125, 0.25]
    mesh = TriMesh(nodes, [(0, 1, 2)], np.zeros(1, dtype=int), (0.0, 0.0), (1.0, 1.0))
    with pytest.raises(RuntimeError, match="mmg2d left a triangle of no area"):
        triangles._flip_flat(mesh)


@needs_mmg2d
@pytest.mark.parametrize(("mesher", "gap"), [(disc_mesh, -1.5e-6), (contour_mesh, 0.1)])
def test_a_triangle_of_no_area_left_by_mmg2d(mesher, gap, monkeypatch):
    """A triangle of no area on three nodes of a side, as mmg2d leaves one at times, on fine
    meshes, beneath the first chord of a circle that touches the side: made in its mesh by
    flipping the edge from a node of the side, the nearest to that point that has two
    triangles, to the node over it. The mesher flips it back: the triangles are those of
    mmg2d, the sides match, their middle nodes too, and the disc keeps its area."""
    module, given = sys.modules[mesher.__module__], []
    run = module._run

    def triangles(elements):
        """The triangles, whatever the order of their corners and their own."""
        return np.unique(np.sort(elements, axis=1), axis=0)

    def flattened(*args):
        out = run(*args)
        x, tri = out["Vertices"], np.array(out["Triangles"])
        given.append(triangles(tri))
        low = np.flatnonzero(x[:, 1] == 0.0)
        for node in low[np.argsort(np.abs(x[low, 0] - 0.5))]:
            about = np.flatnonzero((tri == node).any(axis=1))
            if len(about) == 2:
                one, two = tri[about]
                (a,), (b,) = np.setdiff1d(one, two), np.setdiff1d(two, one)
                over = np.setdiff1d(np.intersect1d(one, two), node)
                tri[about] = np.where(one == node, b, one), np.where(two == over, a, two)
                assert np.all(x[tri[about[1]], 1] == 0.0)
                return {**out, "Triangles": tri}
        raise AssertionError("no such node")

    monkeypatch.setattr(module, "_run", flattened)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mesh = mesher(_rods([[0.5, 0.2 + gap]], 0.2), size=0.1, order=2)
    assert len(given) == 1 and np.array_equal(triangles(mesh.elements[:, :3]), given[0])
    assert mesh.matching_sides() and mesh.min_jacobian() >= 0.3
    assert mesh.phase_fractions()[1] == pytest.approx(np.pi * 0.04, rel=1e-5)


@needs_mmg2d
def test_discs_given_in_place_of_those_of_the_structure():
    """The six-node triangles of discs given to disc_mesh follow their circles, not those of
    the structure: a square array of four discs of radius 1.1 for fibres of radius 1, whose
    fraction, 0.18772, is within 2e-5 on curved edges (0.15515 before: the middle nodes on
    the fibres) and 1.2 % below on chords; the middle nodes at the middles of the arcs; rings
    of three bands, two of one phase, about the axes of the fibres, their areas within 2e-5,
    the edges between the bands of one phase straight; the discs alone, the matrix left
    out."""
    micro = LongFibers(radius=1.0, volume_fraction=0.15, arrangement="square").generate(
        mg.Domain(size=(9.0, 9.0, 4.0), periodic=True), seed=1
    )
    centres, radii = disc_sections(micro)
    assert len(centres) == 4 and np.allclose(radii, 1.0)
    discs = (centres, np.full(len(centres), 1.1))
    exact = 4 * np.pi * 1.1**2 / 81.0

    def edges(mesh):
        """The two ends and the middle node of each edge of the triangles of the phase 1."""
        e = mesh.elements[mesh.phase == 1]
        ends = e[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
        return mesh.nodes[ends], mesh.nodes[e[:, 3:].ravel()]

    def from_axes(points):
        d = points[:, None] - centres
        return np.linalg.norm(d - 9.0 * np.round(d / 9.0), axis=2).min(axis=1)

    for phases in ("all", "solid"):
        mesh = disc_mesh(micro, discs=discs, size=0.5, order=2, phases=phases)
        assert mesh.areas()[mesh.phase == 1].sum() / 81.0 == pytest.approx(exact, rel=2e-5)
        assert set(np.unique(mesh.phase)) == ({0, 1} if phases == "all" else {1})
        info = mesh.metadata["curved"]
        assert info["nodes"] == info["interface_nodes"] > 0 and info["sampling"] == 0.0
        assert mesh.min_jacobian() > 0.3
        ends, middles = edges(mesh)
        moved = np.linalg.norm(middles - ends.mean(axis=1), axis=1) > 1e-6
        assert 2 * np.count_nonzero(moved) == info["nodes"]  # (as many edges as corners)
        np.testing.assert_allclose(from_axes(middles[moved]), 1.1, rtol=1e-12)
        chords = np.linalg.norm(ends[moved] - middles[moved, None], axis=2)
        np.testing.assert_allclose(chords[:, 0], chords[:, 1], rtol=1e-9)
    chords = disc_mesh(micro, discs=discs, size=0.5, order=2, curved=False)
    assert chords.phase_fractions()[1] == pytest.approx(0.98862 * exact, rel=1e-4)
    rings = (centres, np.tile([0.5, 0.8, 1.2], (4, 1)), [2, 1, 1, 0])
    mesh = disc_mesh(micro, discs=rings, size=0.5, order=2)
    fractions = mesh.phase_fractions()
    assert fractions[2] == pytest.approx(4 * np.pi * 0.5**2 / 81.0, rel=2e-5)
    assert fractions[1] == pytest.approx(4 * np.pi * (1.2**2 - 0.5**2) / 81.0, rel=2e-5)
    ends, middles = edges(mesh)
    for radius, curved in ((0.5, True), (0.8, False), (1.2, True)):
        on = np.isclose(from_axes(ends.reshape(-1, 2)).reshape(-1, 2), radius, rtol=1e-9)
        on = on.all(axis=1)
        assert on.any() and np.all(np.isclose(from_axes(middles[on]), radius) == curved)


def test_size_field_beyond_its_nearest_points():
    """The size field of the contours and discs: the least over all its points, not over
    the 48 nearest only — 200 points of size 0.04 along a line (a contour traced finely)
    hide none of a point of size 0.001 a little farther, across a periodic side too."""
    from morphogen.mesh.triangles import GRADE, _PointSizes

    line = np.column_stack([np.linspace(0.0, 0.01, 200), np.zeros(200)])
    points = np.vstack([line, [[0.02, 0.0]]])
    h = np.append(np.full(200, 0.04), 0.001)
    field = _PointSizes(points, h, (-1.0, -1.0), (1.0, 1.0), 0.05, False)
    assert field([[0.0, 0.0]])[0] == pytest.approx(0.001 + GRADE * 0.02, rel=1e-12)
    assert field([[0.5, 0.5]])[0] == pytest.approx(0.05)  # (beyond them all: the size)
    shifted = points - [0.015, 0.0]  # the small one across the side x = -1 from the line
    periodic = _PointSizes(np.mod(shifted + 1.0, 2.0) - 1.0, h, (-1.0, -1.0), (1.0, 1.0), 0.05,
                           True)  # fmt: skip
    assert periodic([[-0.015, 0.0]])[0] == pytest.approx(0.001 + GRADE * 0.02, rel=1e-12)
