"""Meshes and files of kirigami (morphogen.kirigami.mesh, files): the triangles of cut
sheets, conforming to the cuts with their nodes duplicated, the exact area of the material,
the meshes written for other codes, the cut files of a laser cutter written and read back
as strings, and the sheet as a solid to print."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from morphogen.io.meshes import read_stl
from morphogen.io.vtk import read_vtu
from morphogen.kirigami import corpus
from morphogen.kirigami.files import (
    GROUPS,
    MESH_FORMATS,
    node_groups,
    read_cut_file,
    write_dxf,
    write_stl,
    write_svg,
)
from morphogen.kirigami.mesh import MeshError, material_area, mesh_sheet, outline
from morphogen.kirigami.notation import expand


def test_single_slit_mesh():
    m = mesh_sheet("V80@0,0", 182.0, 100.0)
    assert m.area() == pytest.approx(182.0 * 100.0, rel=1e-12)
    assert np.all(m.areas() > 0.0)  # counterclockwise
    assert m.min_angles().min() >= 25.0 - 1e-6
    # the 79 inner points of the cut (h_cut 1 mm) duplicated, the two tips shared
    assert len(m.lips()) == 79 and m.summary()["duplicated_nodes"] == 79
    assert m.boundary_length([5]) == pytest.approx(160.0)  # the two lips
    assert m.boundary_length([1, 2, 3, 4]) == pytest.approx(2 * 182.0 + 2 * 100.0)
    a, b = m.lips().T
    assert np.allclose(m.nodes[a], m.nodes[b]) and np.allclose(m.nodes[a][:, 0], 91.0)
    # the two lips do not share a triangle: the cut is open
    owner = [set(np.flatnonzero(np.any(m.triangles == n, axis=1))) for n in (a[40], b[40])]
    assert not owner[0] & owner[1]
    assert len(m.clamped(0)) == len(m.clamped(1)) == 11  # h_far 10 mm on the ends


def test_the_paper_pitch_cell():
    """The pitch actuator cell of Dias et al. (2017) on its 180 x 60 mm sheet: a boundary of
    1047 mm, the two clamped ends and the free boundary of the paper."""
    m = mesh_sheet(corpus.get("pitch actuator cell").pattern())
    assert m.boundary_length() == pytest.approx(1047.0)
    assert m.area() == pytest.approx(10800.0)
    assert m.min_angles().min() >= 25.0 - 1e-6


@pytest.mark.parametrize(
    "name", ["lift cell", "roll actuator", "yaw actuator", "kagome", "grid of"]
)
def test_material_area_is_that_of_the_mesh(name):
    """Holes, slots and solids added back: the area of the material from the oriented
    boundary of the arrangement equals the sum of the triangles."""
    pattern = corpus.get(name).pattern()
    assert material_area(pattern) == pytest.approx(mesh_sheet(pattern).area(), rel=1e-10)


def test_material_area_closed_form():
    # a square hole of 20 mm and a slot of 40 mm by 2 (square caps of 1 mm)
    p = expand("X(-10,-10;10,-10;10,10;-10,10);V40@30,0k2", 100.0, 60.0)
    assert material_area(p) == pytest.approx(6000.0 - 400.0 - 2.0 * 42.0)
    # a solid added back in the hole: its area returns
    q = expand("X(-10,-10;10,-10;10,10;-10,10);+(-5,-5;5,-5;5,5;-5,5)", 100.0, 60.0)
    assert material_area(q) == pytest.approx(6000.0 - 400.0 + 100.0)
    vertices, _, kind = outline(q)
    assert len(vertices) and set(np.unique(kind)) <= {1, 2, 4}


def test_meshes_refused():
    with pytest.raises(MeshError):
        mesh_sheet("X(-60,-40;60,-40;60,40;-60,40)", 100.0, 60.0)  # nothing left


@pytest.mark.slow
def test_every_design_of_the_corpus_meshes():
    for entry in corpus.CORPUS:
        pattern = entry.pattern()
        m = mesh_sheet(pattern)
        assert m.min_angles().min() > 23.0, entry.name
        assert m.area() == pytest.approx(material_area(pattern), rel=1e-9), entry.name


def _sheet_for_files():
    return mesh_sheet("V40@0,0;C(20,b;20,b+10)k0.5", 100.0, 40.0, h_far=5.0)


def test_mesh_files(tmp_path):
    m = _sheet_for_files()
    groups = node_groups(m)
    assert set(np.unique(groups)) <= {0, *GROUPS}
    assert np.all(groups[m.clamped(0)] == 1) and np.all(groups[m.clamped(1)] == 2)
    for suffix in MESH_FORMATS:
        assert m.write(tmp_path / f"sheet{suffix}").stat().st_size > 0
    text = (tmp_path / "sheet.msh").read_text()
    assert '"lips"' in text and '"x0"' in text and '"cuts"' in text  # the physical groups
    grid = read_vtu(tmp_path / "sheet.vtu")
    assert np.array_equal(grid["cells"], m.triangles)
    assert np.array_equal(grid["point_data"]["group"], groups)
    xdmf = ET.parse(tmp_path / "sheet.xdmf").getroot()
    items = list(xdmf.iter("DataItem"))
    assert items[0].get("Dimensions") == f"{m.n_triangles} 3"
    inp = (tmp_path / "sheet.inp").read_text()
    assert "*ELEMENT, TYPE=S3" in inp.upper() and "*NSET, NSET=LIPS" in inp.upper()
    with pytest.raises(ValueError, match="mesh formats"):
        m.write(tmp_path / "sheet.stl")


def test_mesh_files_read_by_meshio(tmp_path):
    meshio = pytest.importorskip("meshio")
    m = _sheet_for_files()
    for suffix in (".msh", ".inp", ".vtk"):
        read = meshio.read(m.write(tmp_path / f"sheet{suffix}"))
        tri = np.concatenate([c.data for c in read.cells if c.type == "triangle"])
        assert np.allclose(read.points[:, :2], m.nodes) and np.array_equal(tri, m.triangles)


@pytest.mark.parametrize(
    "name",
    ["single slit", "lift cell", "roll actuator", "rotating squares (orthogonal slits)",
     "kagome", "multistable star", "random link"],
)  # fmt: skip
def test_cut_files_read_back(tmp_path, name):
    """A design written as SVG and DXF and read back: the same geometry key, the string
    within the rounding to 1 um of the file."""
    entry = corpus.get(name)
    for writer, suffix in ((write_svg, "svg"), (write_dxf, "dxf")):
        path = writer(entry.string, tmp_path / f"cut.{suffix}", entry.length, entry.width)
        found = read_cut_file(path)
        assert (found.length, found.width) == pytest.approx((entry.length, entry.width))
        assert found.key() == entry.key(), suffix
        assert found.deviation < 1e-3


def test_cut_files_keep_holes_and_solids(tmp_path):
    """The strips of the yaw cell straddle the edge of its hole: the files say they are
    solids (an SVG class, a DXF layer); each comes back as the polygon of its outline."""
    entry = corpus.get("yaw actuator cell")
    for writer, suffix in ((write_svg, "svg"), (write_dxf, "dxf")):
        path = writer(entry.string, tmp_path / f"yaw.{suffix}", entry.length, entry.width)
        found = read_cut_file(path)
        assert found.counts == {"cuts": 2, "slots": 0, "holes": 1, "solids": 3}
        assert found.deviation < 1e-3
        pattern = found.design.pattern(found.length, found.width)
        assert material_area(pattern) == pytest.approx(material_area(entry.pattern()), rel=1e-4)


def test_foreign_svg(tmp_path):
    """An SVG drawn elsewhere, in px of 96 per inch, with a transform: a rectangle around
    the drawing (the sheet), a path with lines and a cubic curve (a cut), a stroke of 1 mm
    (a slot), a circle (a hole) and a circle in it (a solid)."""
    svg = """<svg xmlns="http://www.w3.org/2000/svg" width="100mm" height="50mm"
         viewBox="0 0 100 50">
      <g transform="translate(10,5)" fill="none" stroke="red">
        <rect x="-10" y="-5" width="100" height="50" stroke-width="0.01"/>
        <path d="M 10 5 L 10 15 C 10 25 20 25 20 35" stroke-width="0.01"/>
        <line x1="60" y1="0" x2="60" y2="20" stroke-width="1"/>
        <circle cx="40" cy="20" r="8" stroke-width="0.01"/>
        <circle cx="40" cy="20" r="3" stroke-width="0.01"/>
      </g>
    </svg>"""
    path = tmp_path / "drawing.svg"
    path.write_text(svg)
    found = read_cut_file(path)
    assert (found.length, found.width) == pytest.approx((100.0, 50.0))
    assert found.counts == {"cuts": 1, "slots": 1, "holes": 1, "solids": 1}
    pattern = found.design.pattern(100.0, 50.0)
    slot = next(c for c in pattern.cuts if c.kerf > 0.0)
    assert slot.kerf == pytest.approx(1.0)
    assert slot.points[:, 0] == pytest.approx([70.0, 70.0])
    assert sorted(slot.points[:, 1]) == pytest.approx([25.0, 45.0])  # y upwards
    (solid,) = pattern.solids
    assert solid.shape == "ellipse" and solid.params[2:4] == pytest.approx((3.0, 3.0))
    with pytest.raises(ValueError, match="cut files are"):
        read_cut_file(tmp_path / "drawing.pdf")


def test_foreign_dxf(tmp_path):
    """A DXF of lines, a polyline with a bulge (a half circle) and a circle, the sheet
    given by its size."""

    def entity(*pairs):
        return [str(v) for pair in pairs for v in pair]

    body = ["0", "SECTION", "2", "ENTITIES"]
    body += entity((0, "LINE"), (8, "0"), (10, 20), (20, 10), (11, 20), (21, 30))
    body += entity((0, "LWPOLYLINE"), (8, "0"), (90, 2), (70, 0), (10, 50), (20, 20), (42, 1),
                   (10, 60), (20, 20))  # fmt: skip
    body += entity((0, "CIRCLE"), (8, "0"), (10, 80), (20, 20), (40, 5))
    body += ["0", "ENDSEC", "0", "EOF"]
    path = tmp_path / "drawing.dxf"
    path.write_text("\n".join(body))
    found = read_cut_file(path, 100.0, 40.0)
    assert found.counts == {"cuts": 2, "slots": 0, "holes": 1, "solids": 0}
    pattern = found.design.pattern(100.0, 40.0)
    arc = max(pattern.cuts, key=lambda c: len(c.points))
    assert arc.length == pytest.approx(np.pi * 5.0, rel=1e-3)  # a half circle of radius 5
    assert np.linalg.norm(arc.points - [55.0, 20.0], axis=1) == pytest.approx(5.0, abs=1e-3)


# the codes of $INSUNITS that a cut file may carry, and the mm of their unit
DXF_UNITS = {"none": (0, 1.0), "inches": (1, 25.4), "feet": (2, 304.8),
             "millimetres": (4, 1.0), "centimetres": (5, 10.0), "metres": (6, 1000.0),
             "microinches": (8, 25.4e-6), "mils": (9, 0.0254), "yards": (10, 914.4),
             "microns": (13, 1e-3), "decimetres": (14, 100.0)}  # fmt: skip


@pytest.mark.parametrize("unit", DXF_UNITS)
def test_dxf_units(tmp_path, unit):
    """A DXF drawn in any unit ($INSUNITS) is read in mm: its sheet of 100 x 40 mm, a cut of
    20 mm, and a hole of radius 5 mm whose circle is flattened within the tolerance in mm."""
    code, mm = DXF_UNITS[unit]

    def entity(*pairs):  # the pairs of an entity, its lengths given in mm
        return [str(v / mm if isinstance(v, float) else v) for pair in pairs for v in pair]

    body = ["0", "SECTION", "2", "HEADER", "9", "$INSUNITS", "70", str(code), "0", "ENDSEC"]
    body += ["0", "SECTION", "2", "ENTITIES"]
    corners = [(0.0, 0.0), (100.0, 0.0), (100.0, 40.0), (0.0, 40.0)]  # the sheet
    body += entity((0, "LWPOLYLINE"), (8, "0"), (90, 4), (70, 1),
                   *[pair for x, y in corners for pair in ((10, x), (20, y))])  # fmt: skip
    body += entity((0, "LINE"), (8, "0"), (10, 30.0), (20, 10.0), (11, 30.0), (21, 30.0))
    body += entity((0, "CIRCLE"), (8, "0"), (10, 70.0), (20, 20.0), (40, 5.0))
    body += ["0", "ENDSEC", "0", "EOF"]
    path = tmp_path / f"{unit}.dxf"
    path.write_text("\n".join(body))
    found = read_cut_file(path, tolerance=0.01)
    assert found.counts == {"cuts": 1, "slots": 0, "holes": 1, "solids": 0}
    assert (found.length, found.width) == pytest.approx((100.0, 40.0), rel=1e-9)
    pattern = found.design.pattern(100.0, 40.0)
    (cut,), (hole,) = pattern.cuts, pattern.holes
    assert cut.length == pytest.approx(20.0, rel=1e-6)
    assert np.linalg.norm(hole.points - [70.0, 20.0], axis=1) == pytest.approx(5.0, abs=2e-3)
    n = len(np.unique(np.round(hole.points, 3), axis=0))  # its vertices
    assert 5.0 * (1.0 - np.cos(np.pi / n)) <= 0.01  # its chords within 0.01 mm of the circle


def test_solid_sheet_to_print(tmp_path):
    """A slit drawn as a slot of 0.2 mm with square caps: the volume of the solid is that
    of the material times the thickness."""
    path = write_stl("V20@0,0", tmp_path / "sheet.stl", 100.0, 40.0, thickness=0.5, kerf=0.2)
    surface = read_stl(path)
    v = surface.vertices[surface.faces]
    volume = np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() / 6.0
    assert volume == pytest.approx((4000.0 - 0.2 * 20.2) * 0.5, rel=1e-6)
    with pytest.raises(ValueError, match="thickness"):
        write_stl("V40@0,0", tmp_path / "x.stl", 100.0, 40.0, thickness=0.0)
