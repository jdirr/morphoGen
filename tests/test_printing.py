"""Bodies for additive manufacturing: the closed surfaces of phases that tile their box,
layers of TPMS, 3MF and STEP files (theory.md §145)."""

import zipfile

import numpy as np
import pytest

import morphogen as mg
from morphogen import io, pipeline
from morphogen.config import ConfigError, load_config
from morphogen.io.printing import read_3mf_bodies, read_step_bodies, write_3mf, write_step
from morphogen.mesh.distance import is_closed
from morphogen.mesh.surface import SurfaceMesh, node_grid, phase_surfaces
from morphogen.models.base import Microstructure
from morphogen.models.lattice import StrutLattice
from morphogen.models.tpms import TPMS, TPMSLayers


def _edge_uses(surface: SurfaceMesh) -> set[int]:
    f = surface.faces
    edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    return set(np.unique(np.unique(edges, axis=0, return_counts=True)[1]).tolist())


def _tetrahedron() -> SurfaceMesh:
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    return SurfaceMesh(v, np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]))


@pytest.mark.parametrize(
    "model, domain",
    [
        (TPMS(surface="gyroid", variant="sheet", volume_fraction=0.3), mg.Domain.cube(1.0)),
        (TPMS(surface="schoen_iwp", volume_fraction=0.4),
         mg.Domain(size=(2.0, 1.0, 1.0), periodic=False)),
        (StrutLattice(cell="octet", volume_fraction=0.2), mg.Domain.cube(2.0)),
    ],
)  # fmt: skip
def test_complementary_bodies_tile_the_box(model, domain):
    """The solid and its complement: closed (each edge of two triangles), their volumes
    adding up to the box, their interfaces made of the same vertices."""
    micro = model.generate(domain, seed=1)
    bodies = phase_surfaces(micro, [0, 1], domain.grid(32))
    assert _edge_uses(bodies[0]) == {2} and _edge_uses(bodies[1]) == {2}
    assert bodies[0].volume() + bodies[1].volume() == pytest.approx(domain.volume, rel=1e-12)
    lo, hi = domain.lower, domain.upper

    def inner(v):
        keep = np.all((v > lo + 1e-9) & (v < hi - 1e-9), axis=1)
        return {tuple(np.round(p, 9)) for p in v[keep]}

    assert inner(bodies[0].vertices) == inner(bodies[1].vertices)


def test_node_grid():
    """The nodes of a grid, its faces included, as the centres of another grid."""
    grid = mg.Domain(size=(2.0, 1.0, 1.0), periodic=False).grid(shape=(8, 4, 4))
    nodes = node_grid(grid)
    assert nodes.shape == (9, 5, 5)
    centres = nodes.center_points()
    assert np.allclose(centres.min(axis=0), [0.0, 0.0, 0.0])
    assert np.allclose(centres.max(axis=0), [2.0, 1.0, 1.0])


def test_tpms_layers():
    """Layers of a gyroid: the fractions of the phases, the bands of the levels, the
    functions of the phases negative exactly on their voxels, at points too, the three
    bodies tiling the box; a realization read back; errors."""
    model = TPMSLayers(surface="gyroid", variant="sheet", fractions=(0.2, 0.3))
    micro = model.generate(mg.Domain.cube(1.0))
    img = micro.voxelize(shape=64)
    for k, f in ((1, 0.2), (2, 0.3), (0, 0.5)):
        assert np.mean(img.data == k) == pytest.approx(f, abs=0.01)
        assert model.theory()[f"volume_fraction_{k}"] == pytest.approx(f)
    grid = micro.domain.grid(24)
    phases = micro.voxelize(grid=grid).data
    values = micro.phase_level_sets_at(grid.center_points())
    for k in range(3):
        assert np.array_equal(micro.phase_level_set(k, grid=grid).data <= 0, phases == k)
        assert np.array_equal(values[k].reshape(grid.shape) <= 0, phases == k)
    bodies = phase_surfaces(micro, [0, 1, 2], micro.domain.grid(32))
    assert sum(b.volume() for b in bodies.values()) == pytest.approx(1.0, rel=1e-3)
    back = Microstructure.from_dict(micro.to_dict())
    assert np.array_equal(back.voxelize(shape=16).data, micro.voxelize(shape=16).data)
    full = TPMSLayers(surface="schwarz_p", variant="network", fractions=(0.4, 0.6))
    assert np.isinf(full.bounds()[-1])
    assert set(np.unique(full.generate(mg.Domain.cube(1.0)).voxelize(shape=16).data)) == {1, 2}
    with pytest.raises(ValueError, match="fractions"):
        TPMSLayers(fractions=(0.6, 0.6))
    with pytest.raises(ValueError, match="surface"):
        TPMSLayers(surface="schwarz_h")


def test_3mf(tmp_path):
    """A 3MF package: its parts, the bodies of their materials and colours, read back."""
    tetra = _tetrahedron()
    moved = SurfaceMesh(tetra.vertices + 2.0, tetra.faces)
    path = write_3mf(tmp_path / "two.3mf", {"steel": tetra, "resin & co": moved},
                     unit="micron", colors=["#112233", "#445566"])  # fmt: skip
    with zipfile.ZipFile(path) as package:
        names = set(package.namelist())
        model = package.read("3D/3dmodel.model").decode()
    assert names == {"[Content_Types].xml", "_rels/.rels", "3D/3dmodel.model"}
    assert 'unit="micron"' in model and "resin &amp; co" in model
    bodies = read_3mf_bodies(path)
    assert [(n, c) for n, _, c in bodies] == [("steel", "#112233FF"), ("resin & co", "#445566FF")]
    assert np.allclose(bodies[1][1].vertices, moved.vertices)
    assert np.array_equal(bodies[0][1].faces, tetra.faces)
    assert bodies[0][1].volume() == pytest.approx(1.0 / 6.0)
    io.save_mesh(tetra, tmp_path / "one.3mf")
    assert len(read_3mf_bodies(tmp_path / "one.3mf")) == 1
    with pytest.raises(ValueError, match="unit"):
        write_3mf(tmp_path / "bad.3mf", tetra, unit="furlong")


@pytest.mark.parametrize("kind", ["solid", "faceted"])
def test_step(tmp_path, kind):
    """A STEP file of two bodies: its entities, a solid per connected piece, the bodies
    read back with their volumes."""
    micro = TPMS(surface="gyroid", variant="sheet", volume_fraction=0.3).generate(
        mg.Domain(size=(2.0, 2.0, 2.0), periodic=False)
    )
    bodies = phase_surfaces(micro, [0, 1], micro.domain.grid(16))
    path = write_step(tmp_path / "gyroid.step", {"solid": bodies[1], "void": bodies[0]},
                      kind=kind)  # fmt: skip
    text = path.read_text(encoding="ascii")
    assert text.startswith("ISO-10303-21;") and text.rstrip().endswith("END-ISO-10303-21;")
    assert "AUTOMOTIVE_DESIGN" in text and "SI_UNIT(.MILLI.,.METRE.)" in text
    if kind == "solid":
        assert text.count("=MANIFOLD_SOLID_BREP(") >= 2 and "=ADVANCED_FACE(" in text
        assert text.count("=EDGE_CURVE(") == sum(
            len({tuple(sorted(e)) for f in b.faces for e in ((f[0], f[1]), (f[1], f[2]),
                                                              (f[2], f[0]))})
            for b in bodies.values()
        )  # fmt: skip
    else:
        assert text.count("=FACETED_BREP(") == 2 and "=POLY_LOOP(" in text
    if kind == "faceted":
        back = dict(read_step_bodies(path))
        assert back["solid"].volume() == pytest.approx(bodies[1].volume(), rel=1e-9)
        assert back["void"].volume() == pytest.approx(bodies[0].volume(), rel=1e-9)
    io.save_mesh(_tetrahedron(), tmp_path / "tetra.step")
    assert "=MANIFOLD_SOLID_BREP(" in (tmp_path / "tetra.step").read_text()
    with pytest.raises(ValueError, match="unit"):
        write_step(tmp_path / "bad.step", _tetrahedron(), unit="inch")


def test_step_with_opencascade(tmp_path):
    """The solids of a STEP file read by OpenCascade (where it is installed: the package
    cadquery-ocp): a solid per connected piece, valid, of the volume of its surface."""
    pytest.importorskip("OCP")
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer

    lattice = StrutLattice(cell="octet", volume_fraction=0.15, cell_size=5.0)
    micro = lattice.generate(mg.Domain(size=(10.0, 10.0, 10.0), periodic=False), seed=1)
    body = phase_surfaces(micro, [1], micro.domain.grid(32))[1]
    path = write_step(tmp_path / "octet.step", {"octet": body})
    reader = STEPControl_Reader()
    reader.ReadFile(str(path))
    reader.TransferRoots()
    shape = reader.Shape(1)
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    solids = TopExp_Explorer(shape, TopAbs_SOLID)
    assert solids.More() and BRepCheck_Analyzer(shape).IsValid()
    assert props.Mass() == pytest.approx(body.volume(), rel=1e-9)


def test_surface_outputs_of_a_run(tmp_path):
    """The surfaces of a run: by default the STL of the solid; with phases, a file per
    body and one 3MF and one STEP of all of them; errors of the configuration."""
    base = {
        "model": {"type": "tpms", "surface": "gyroid", "variant": "sheet",
                  "volume_fraction": 0.3},
        "domain": {"size": 1.0, "periodic": True},
        "voxels": {"shape": 16},
    }  # fmt: skip
    default = pipeline.run(load_config({**base, "outputs": {
        "directory": str(tmp_path / "a"), "name": "g", "surface": ["stl"]}}))  # fmt: skip
    assert [p.name for p in default.rglob("*.stl")] == ["g_0000.stl"]
    bodies = pipeline.run(load_config({**base, "outputs": {
        "directory": str(tmp_path / "b"), "name": "g",
        "surface": {"formats": ["stl", "3mf", "step"], "phases": "all"}}}))  # fmt: skip
    assert sorted(p.name for p in bodies.rglob("g*.*") if p.suffix != ".json") == [
        "g_0000.3mf", "g_0000.step", "g_0000_phase0.stl", "g_0000_phase1.stl"]  # fmt: skip
    package = read_3mf_bodies(next(bodies.rglob("g_0000.3mf")))
    assert [n for n, _, _ in package] == ["void", "solid"]
    assert sum(s.volume() for _, s, _ in package) == pytest.approx(1.0, rel=1e-9)
    assert all(is_closed(s) for _, s, _ in package)
    for bad, message in (
        ({"formats": ["stl"], "phases": "solid"}, "phases"),
        ({"formats": ["stl"], "unit": "furlong"}, "unit"),
        ({"formats": ["step"], "unit": "inch"}, "STEP"),
        ({"formats": ["obj"]}, "surface"),
    ):
        with pytest.raises(ConfigError, match=message):
            load_config({**base, "outputs": {"directory": str(tmp_path), "surface": bad}})


def test_the_surfaces_of_a_phase_that_a_realization_lacks(tmp_path, caplog):
    """Rare inclusions, of which some realizations have none: the surfaces of their other phases,
    and a word on it; a phase asked for by its number, an error that says where."""
    gyroid = {"type": "tpms", "surface": "gyroid", "cell_size": 1.0, "volume_fraction": 0.5}
    rare = {"type": "boolean_spheres", "radius": 0.15, "volume_fraction": 0.014}
    base = {
        "model": {"type": "combination", "operation": "inclusions", "models": [gyroid, rare]},
        "domain": {"size": 1.0, "periodic": True},
        "voxels": {"shape": 16},
        "realizations": 4,
        "seed": 4,
    }
    held, folder = {}, tmp_path / "all"
    outputs = {"directory": str(folder), "name": "g", "image": ["npy"],
               "surface": {"formats": ["stl"], "phases": "all"}}  # fmt: skip
    with caplog.at_level("WARNING", logger="morphogen"):
        pipeline.run(load_config({**base, "outputs": outputs}))
    for path in folder.rglob("g_????.npy"):
        held[path.stem] = {int(k) for k in np.unique(np.load(path))}
    assert len(held) == 4 and {frozenset(v) for v in held.values()} == {
        frozenset({0, 1}), frozenset({0, 1, 2})}  # fmt: skip
    for stem, phases in held.items():
        written = {int(p.stem[-1]) for p in folder.rglob(f"{stem}_phase?.stl")}
        assert written == phases
        assert (f"{stem}: no voxel in phase 2" in caplog.text) == (2 not in phases)
    outputs = {"directory": str(tmp_path / "one"), "name": "g",
               "surface": {"formats": ["stl"], "phases": [2]}}  # fmt: skip
    without = min(stem for stem, phases in held.items() if 2 not in phases)
    with pytest.raises(ValueError, match=f"{without}: outputs.surface: phase 2: no surface"):
        pipeline.run(load_config({**base, "outputs": outputs}))
