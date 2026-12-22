"""Files of kirigami: the meshes of cut sheets for other codes, the cut files of the
patterns, and cut files read back as strings.

* :func:`write_mesh`: a :class:`~morphogen.kirigami.mesh.SheetMesh` as linear triangles in
  millimetres, the nodes along every cut duplicated, so that the two lips of a cut are free
  edges in any code that reads the file: gmsh ``.msh`` (2.2, the edges of the sheet and
  the cut lines as physical groups), Abaqus ``.inp`` (S3 shells), Nastran ``.bdf``
  (CTRIA3), VTK ``.vtk``/``.vtu`` and XDMF ``.xdmf`` (data inline);
* :func:`write_svg`, :func:`write_dxf`: the cut file of a pattern for a laser cutter, every
  piece by itself (a slot as its centre line stroked with the width of its kerf, square
  caps and mitred joins, which draw it exactly), a cut that opens a free edge started
  ``overcut`` outside the sheet; :func:`write_stl`: the cut sheet as a solid of its
  thickness for 3D printing;
* :func:`read_cut_file`: an SVG or DXF file as a string in the free form (lines,
  polylines, rectangles, circles, ellipses, arcs, Bezier curves and splines, the units and
  transformations of SVG, the unit of a DXF, segments that meet end to end joined): open
  curves are cuts, closed curves holes or solids, as the file marks them (the class of an
  SVG element, the layer of a DXF entity: ``hole``, ``solid``), otherwise holes, a closed
  curve wholly inside a hole a solid; a curve stroked wider than a hairline is a slot of
  that kerf; the sheet is the closed rectangle around the drawing or of the size given. It
  reports how far the string lies from the file.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from morphogen._version import __version__
from morphogen.kirigami.notation import (
    OVERCUT,
    Cut,
    Design,
    Hole,
    Pattern,
    Solid,
    ellipse_outline,
    freeform,
    parse,
)
from morphogen.units import length_unit

MESH_FORMATS = {
    ".msh": "msh",
    ".inp": "inp",
    ".bdf": "bdf",
    ".nas": "bdf",
    ".vtk": "vtk",
    ".vtu": "vtu",
    ".xdmf": "xdmf",
}
#: The groups of the boundary edges of a sheet mesh, by kind (``SheetMesh.edge_kind``).
GROUPS = {1: "x0", 2: "x1", 3: "y0", 4: "y1", 5: "lips", 6: "sides"}
#: The tag of the cut lines (one lip of each) in a gmsh file.
CUT_TAG = 7
#: The width of the strokes of the cuts of zero width in a cut file (mm), and the widest
#: stroke read as such.
HAIRLINE = 0.01
HAIRLINE_READ = 0.0254


def _pattern(design, length, width) -> Pattern:
    if isinstance(design, Pattern):
        return design
    if length is None or width is None:
        raise ValueError("a string is drawn on a sheet of a given length and width")
    if not isinstance(design, Design):
        design = parse(design)
    return design.pattern(float(length), float(width))


# -- meshes -----------------------------------------------------------------------------


def node_groups(mesh) -> np.ndarray:
    """The group of each node of a sheet mesh: the smallest kind of the boundary edges at
    it (:data:`GROUPS`; the clamped ends first), 0 inside the sheet."""
    out = np.full(mesh.n_nodes, 99, dtype=np.int64)
    for k in (0, 1):
        np.minimum.at(out, mesh.edges[:, k], mesh.edge_kind)
    out[out == 99] = 0
    return out


def _cut_lines(mesh) -> np.ndarray:
    """One lip of every cut: the boundary edges along the cuts, one of each pair."""
    lips = mesh.edges[mesh.edge_kind == 5]
    if not len(lips):
        return lips
    o = np.sort(mesh.origin[lips], axis=1)
    _, first = np.unique(o[:, 0].astype(np.int64) * (int(o.max()) + 1) + o[:, 1], return_index=True)
    return lips[np.sort(first)]


def _material(young, poisson, thickness, density) -> dict | None:
    given = [v is not None for v in (young, poisson, thickness)]
    if any(given) and not all(given):
        raise ValueError("a material is written with young, poisson and thickness together")
    if not all(given):
        return None
    return {"young": float(young), "poisson": float(poisson), "thickness": float(thickness),
            "density": None if density is None else float(density)}  # fmt: skip


def write_mesh(mesh, path, fmt: str | None = None, *, young: float | None = None,
               poisson: float | None = None, thickness: float | None = None,
               density: float | None = None) -> Path:  # fmt: skip
    """Writes a sheet mesh (linear triangles, mm, the nodes along the cuts duplicated) in
    the format of its extension (``fmt`` otherwise): ``msh`` (gmsh 2.2: the physical
    surface ``sheet`` and the physical lines of :data:`GROUPS`, tags 1-6, and ``cuts``,
    tag 7, one lip of every cut), ``inp`` (Abaqus: S3 elements, node sets X0, X1, Y0, Y1,
    LIPS, SIDES), ``bdf`` (Nastran free field: GRID, CTRIA3, the groups as SET1 1-6),
    ``vtk`` (legacy ASCII), ``vtu`` or ``xdmf`` (the group of each node as point data).
    ``young`` (MPa), ``poisson`` and ``thickness`` (mm), and ``density`` (t/mm3), all
    three or none, write the elastic material and the shell section (Abaqus, Nastran)."""
    path = Path(path)
    if fmt is None:
        fmt = MESH_FORMATS.get(path.suffix.lower())
        if fmt is None:
            raise ValueError(f"{path.name}: the mesh formats are {', '.join(sorted(MESH_FORMATS))}")
    material = _material(young, poisson, thickness, density)
    writer = {"msh": _write_msh, "inp": _write_inp, "bdf": _write_bdf, "vtk": _write_vtk,
              "vtu": _write_vtu, "xdmf": _write_xdmf}.get(fmt)  # fmt: skip
    if writer is None:
        raise ValueError(f"unknown mesh format {fmt!r}")
    if material is not None and fmt in ("inp", "bdf"):
        writer(mesh, path, material)
    else:
        writer(mesh, path)
    return path


def _title(mesh) -> str:
    text = getattr(mesh.pattern, "text", "") if mesh.pattern is not None else ""
    head = f"morphoGen {__version__} kirigami sheet {mesh.length:.12g} x {mesh.width:.12g} mm"
    return head + (f": {text}" if text else "")


def _rows(f, rows, fmt: str) -> None:
    np.savetxt(f, rows, fmt=fmt)


def _write_msh(mesh, path: Path) -> None:
    groups = {k: mesh.edges[mesh.edge_kind == k] for k in GROUPS}
    groups = {k: e for k, e in groups.items() if len(e)}
    cuts = _cut_lines(mesh)
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n")
        f.write(f"{1 + len(groups) + (1 if len(cuts) else 0)}\n")
        f.write('2 1 "sheet"\n')
        for k in groups:
            f.write(f'1 {k} "{GROUPS[k]}"\n')
        if len(cuts):
            f.write(f'1 {CUT_TAG} "cuts"\n')
        f.write("$EndPhysicalNames\n$Nodes\n")
        f.write(f"{mesh.n_nodes}\n")
        _rows(f, np.column_stack([np.arange(1, mesh.n_nodes + 1), mesh.nodes,
                                  np.zeros(mesh.n_nodes)]), "%d %.12g %.12g %.12g")  # fmt: skip
        f.write("$EndNodes\n$Elements\n")
        lines = [(k, e) for k, e in groups.items()] + ([(CUT_TAG, cuts)] if len(cuts) else [])
        f.write(f"{mesh.n_triangles + sum(len(e) for _, e in lines)}\n")
        eid = 1
        for tag, e in lines:
            ids = np.arange(eid, eid + len(e))
            rows = np.column_stack([ids, np.full((len(e), 4), [1, 2, tag, tag]), e + 1])
            _rows(f, rows, "%d %d %d %d %d %d %d")
            eid += len(e)
        m = mesh.n_triangles
        ids = np.arange(eid, eid + m)
        rows = np.column_stack([ids, np.full((m, 4), [2, 2, 1, 1]), mesh.triangles + 1])
        _rows(f, rows, "%d %d %d %d %d %d %d %d")
        f.write("$EndElements\n")


def _id_lines(f, ids, per_line: int = 16) -> None:
    for start in range(0, len(ids), per_line):
        f.write(", ".join(str(int(i)) for i in ids[start : start + per_line]) + "\n")


def _write_inp(mesh, path: Path, material: dict | None = None) -> None:
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write(f"*HEADING\n{_title(mesh)[:250]}\n*NODE\n")
        ids = np.arange(1, mesh.n_nodes + 1)
        rows = np.column_stack([ids, mesh.nodes, np.zeros(mesh.n_nodes)])
        _rows(f, rows, "%d, %.12g, %.12g, %.12g")
        f.write("*ELEMENT, TYPE=S3, ELSET=SHEET\n")
        _rows(
            f,
            np.column_stack([np.arange(1, mesh.n_triangles + 1), mesh.triangles + 1]),
            "%d, %d, %d, %d",
        )
        for k, name in GROUPS.items():
            nodes = np.unique(mesh.edges[mesh.edge_kind == k])
            if len(nodes):
                f.write(f"*NSET, NSET={name.upper()}\n")
                _id_lines(f, nodes + 1)
        if material is not None:
            young, poisson = material["young"], material["poisson"]
            f.write(f"*MATERIAL, NAME=SHEET\n*ELASTIC\n{young:.12g}, {poisson:.12g}\n")
            if material["density"] is not None:
                f.write(f"*DENSITY\n{material['density']:.12g}\n")
            f.write(
                f"*SHELL SECTION, ELSET=SHEET, MATERIAL=SHEET\n{material['thickness']:.12g}, 5\n"
            )


def _write_bdf(mesh, path: Path, material: dict | None = None) -> None:
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write(
            f"$ {_title(mesh)[:76]}\n$ linear triangles, mm; the nodes along the cuts duplicated\n"
        )
        f.write("BEGIN BULK\n")
        _rows(
            f,
            np.column_stack([np.arange(1, mesh.n_nodes + 1), mesh.nodes]),
            "GRID,%d,,%.12g,%.12g,0.",
        )
        _rows(
            f,
            np.column_stack([np.arange(1, mesh.n_triangles + 1), mesh.triangles + 1]),
            "CTRIA3,%d,1,%d,%d,%d",
        )
        if material is not None:
            t = material["thickness"]
            f.write(f"PSHELL,1,1,{t:.10g},1,,1\n")
            rho = "" if material["density"] is None else f"{material['density']:.10g}"
            f.write(f"MAT1,1,{material['young']:.10g},,{material['poisson']:.10g},{rho}\n")
        for k, name in GROUPS.items():
            nodes = np.unique(mesh.edges[mesh.edge_kind == k]) + 1
            if not len(nodes):
                continue
            f.write(f"$ SET1 {k}: the nodes of {name}\n")
            first, rest = nodes[:7], nodes[7:]
            f.write(f"SET1,{k}," + ",".join(str(int(i)) for i in first) + "\n")
            for start in range(0, len(rest), 8):
                f.write("," + ",".join(str(int(i)) for i in rest[start : start + 8]) + "\n")
        f.write("ENDDATA\n")


def _write_vtk(mesh, path: Path) -> None:
    n, m = mesh.n_nodes, mesh.n_triangles
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write(
            f"# vtk DataFile Version 3.0\n{_title(mesh)[:250]}\nASCII\nDATASET UNSTRUCTURED_GRID\n"
        )
        f.write(f"POINTS {n} double\n")
        _rows(f, np.column_stack([mesh.nodes, np.zeros(n)]), "%.12g %.12g %.12g")
        f.write(f"CELLS {m} {4 * m}\n")
        _rows(f, np.column_stack([np.full(m, 3), mesh.triangles]), "%d %d %d %d")
        f.write(f"CELL_TYPES {m}\n")
        _rows(f, np.full((m, 1), 5), "%d")
        f.write(f"POINT_DATA {n}\nSCALARS group int 1\nLOOKUP_TABLE default\n")
        _rows(f, node_groups(mesh)[:, None], "%d")


def _write_vtu(mesh, path: Path) -> None:
    from morphogen.io.vtk import write_vtu

    points = np.column_stack([mesh.nodes, np.zeros(mesh.n_nodes)])
    write_vtu(
        path,
        points,
        mesh.triangles,
        5,
        point_data={"group": node_groups(mesh).astype(np.int32)},
        field_data={"length": np.array([mesh.length]), "width": np.array([mesh.width])},
    )


def _write_xdmf(mesh, path: Path) -> None:
    n, m = mesh.n_nodes, mesh.n_triangles
    with open(path, "w", encoding="ascii", newline="\n") as f:
        title = _xml(_title(mesh)).replace("--", "- -")
        f.write(f'<?xml version="1.0" ?>\n<!-- {title} -->\n<Xdmf Version="3.0">\n <Domain>\n')
        f.write('  <Grid Name="sheet" GridType="Uniform">\n')
        f.write(f'   <Topology TopologyType="Triangle" NumberOfElements="{m}">\n')
        f.write(f'    <DataItem Dimensions="{m} 3" NumberType="Int" Format="XML">\n')
        _rows(f, mesh.triangles, "%d %d %d")
        f.write('    </DataItem>\n   </Topology>\n   <Geometry GeometryType="XYZ">\n')
        f.write(
            f'    <DataItem Dimensions="{n} 3" NumberType="Float" Precision="8" Format="XML">\n'
        )
        _rows(f, np.column_stack([mesh.nodes, np.zeros(n)]), "%.12g %.12g %.12g")
        f.write(
            "    </DataItem>\n   </Geometry>\n"
            '   <Attribute Name="group" AttributeType="Scalar" Center="Node">\n'
        )
        f.write(f'    <DataItem Dimensions="{n}" NumberType="Int" Format="XML">\n')
        _rows(f, node_groups(mesh)[:, None], "%d")
        f.write("    </DataItem>\n   </Attribute>\n  </Grid>\n </Domain>\n</Xdmf>\n")


def _xml(text: str) -> str:
    return (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    )


# -- cut files --------------------------------------------------------------------------


def _drawn_cut(cut: Cut, width: float, overcut: float) -> np.ndarray:
    """The centre line of a cut as drawn in a cut file: an end on a free edge carried
    beyond it, so that the cut (with the square cap of its slot) starts ``overcut``
    outside the sheet."""
    pts = np.array(cut.points, dtype=float)
    reach = max(overcut - 0.5 * cut.kerf, 0.0)
    if reach <= 0.0 or len(pts) < 2 or np.linalg.norm(pts[0] - pts[-1]) <= 1e-9:
        return pts
    for end, inner in ((0, 1), (-1, -2)):
        if abs(pts[end, 1]) <= 1e-9 or abs(pts[end, 1] - width) <= 1e-9:
            d = pts[end] - pts[inner]
            pts[end] = pts[end] + reach * d / np.linalg.norm(d)
    return pts


def _f(value: float) -> str:
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def write_svg(design, path, length: float | None = None, width: float | None = None, *,
              overcut: float = OVERCUT) -> Path:  # fmt: skip
    """The cut file of a pattern as SVG, in millimetres, ``y`` upwards (a group flips the
    page): the sheet (``id="sheet"``, blue), the cuts (black: a cut of zero width a
    hairline, a slot its centre line stroked with the width of its kerf, square caps,
    mitred joins), the holes (black, ``class="hole"``) and the solids (filled grey,
    ``class="solid"``) as closed curves. A cut that opens a free edge starts ``overcut``
    outside the sheet."""
    pattern = _pattern(design, length, width)
    L, W = pattern.length, pattern.width
    out = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{_f(L)}mm" height="{_f(W)}mm" '
        f'viewBox="0 0 {_f(L)} {_f(W)}">',
        f"<title>{_xml(pattern.text or 'kirigami sheet')}</title>",
        f"<desc>morphoGen {__version__}: a kirigami sheet of {_f(L)} x {_f(W)} mm</desc>",
        f'<g transform="matrix(1 0 0 -1 0 {_f(W)})" fill="none" stroke-linejoin="miter" '
        'stroke-miterlimit="4">',
        f'<rect id="sheet" x="0" y="0" width="{_f(L)}" height="{_f(W)}" stroke="#0000ff" '
        f'stroke-width="{_f(HAIRLINE)}"/>',
    ]
    for cut in pattern.cuts:
        pts = _drawn_cut(cut, W, overcut)
        closed = len(pts) > 3 and np.linalg.norm(pts[0] - pts[-1]) <= 1e-9
        stroke = cut.kerf if cut.kerf > 0.0 else HAIRLINE
        coords = " ".join(f"{_f(x)},{_f(y)}" for x, y in (pts[:-1] if closed else pts))
        tag = "polygon" if closed else "polyline"
        cap = ' stroke-linecap="square"' if cut.kerf > 0.0 and not closed else ""
        out.append(f'<{tag} points="{coords}" stroke="#000000" stroke-width="{_f(stroke)}"{cap}/>')
    for hole in pattern.holes:
        coords = " ".join(f"{_f(x)},{_f(y)}" for x, y in hole.points)
        out.append(f'<polygon class="hole" points="{coords}" stroke="#000000" '
                   f'stroke-width="{_f(HAIRLINE)}"/>')  # fmt: skip
    for solid in pattern.solids:
        style = f'class="solid" stroke="#000000" stroke-width="{_f(HAIRLINE)}" fill="#c0c0c0"'
        if solid.shape == "ellipse":
            cx, cy, a, b, angle = solid.params
            out.append(f'<ellipse cx="{_f(cx)}" cy="{_f(cy)}" rx="{_f(a)}" ry="{_f(b)}" '
                       f'transform="rotate({_f(angle)} {_f(cx)} {_f(cy)})" {style}/>')  # fmt: skip
        else:
            coords = " ".join(f"{_f(x)},{_f(y)}" for x, y in solid.points)
            out.append(f'<polygon points="{coords}" {style}/>')
    out += ["</g>", "</svg>", ""]
    path = Path(path)
    path.write_text("\n".join(out), encoding="utf-8")
    return path


def write_dxf(design, path, length: float | None = None, width: float | None = None, *,
              overcut: float = OVERCUT) -> Path:  # fmt: skip
    """The cut file of a pattern as DXF (R12, millimetres): polylines on the layers SHEET,
    CUTS (a slot with the width of its kerf), HOLES and SOLIDS (closed). A cut that opens
    a free edge starts ``overcut`` outside the sheet."""
    pattern = _pattern(design, length, width)
    L, W = pattern.length, pattern.width
    lines = ["0", "SECTION", "2", "HEADER", "9", "$ACADVER", "1", "AC1009", "9", "$INSUNITS",
             "70", "4", "0", "ENDSEC", "0", "SECTION", "2", "ENTITIES"]  # fmt: skip

    def polyline(layer, pts, closed, kerf=0.0):
        lines.extend(["0", "POLYLINE", "8", layer, "66", "1", "70", "1" if closed else "0"])
        if kerf > 0.0:
            lines.extend(["40", _f(kerf), "41", _f(kerf)])
        lines.extend(["10", "0", "20", "0", "30", "0"])
        for x, y in pts:
            lines.extend(["0", "VERTEX", "8", layer, "10", _f(x), "20", _f(y), "30", "0"])
        lines.extend(["0", "SEQEND", "8", layer])

    polyline("SHEET", [(0.0, 0.0), (L, 0.0), (L, W), (0.0, W)], True)
    for cut in pattern.cuts:
        pts = _drawn_cut(cut, W, overcut)
        closed = len(pts) > 3 and np.linalg.norm(pts[0] - pts[-1]) <= 1e-9
        polyline("CUTS", pts[:-1] if closed else pts, closed, cut.kerf)
    for hole in pattern.holes:
        polyline("HOLES", hole.points, True)
    for solid in pattern.solids:
        polyline("SOLIDS", solid.points, True)
    lines.extend(["0", "ENDSEC", "0", "EOF", ""])
    path = Path(path)
    path.write_text("\n".join(lines), encoding="ascii")
    return path


def write_stl(
    design,
    path,
    length: float | None = None,
    width: float | None = None,
    *,
    thickness: float,
    kerf: float | None = None,
    h_cut: float | None = None,
) -> Path:
    """The cut sheet as a closed surface for 3D printing (binary STL, mm): its triangles
    at ``z = 0`` and ``z = thickness`` and the walls of its boundary. A cut of zero width
    is two walls that touch: ``kerf`` gives every such cut a slot of that width, so that
    it prints open. ``h_cut``: the size of the triangles along the cuts (that of
    :func:`~morphogen.kirigami.mesh.mesh_sheet` by default)."""
    from morphogen.io.meshes import write_stl as _stl
    from morphogen.kirigami.mesh import mesh_sheet
    from morphogen.mesh.surface import SurfaceMesh

    pattern = _pattern(design, length, width)
    if thickness <= 0.0:
        raise ValueError("thickness must be positive")
    if kerf is not None and kerf > 0.0:
        cuts = tuple(
            c if c.kerf > 0.0 else Cut(c.points, float(kerf), c.kind) for c in pattern.cuts
        )
        pattern = Pattern(pattern.length, pattern.width, cuts, pattern.holes, pattern.solids,
                          pattern.band, pattern.lattice_points, pattern.text)  # fmt: skip
    mesh = mesh_sheet(pattern, h_cut=h_cut, min_angle=20.0)
    n, tris = mesh.n_nodes, mesh.triangles
    vertices = np.concatenate(
        [
            np.column_stack([mesh.nodes, np.zeros(n)]),
            np.column_stack([mesh.nodes, np.full(n, float(thickness))]),
        ]
    )
    # the boundary edges in the order of their triangle (the material on their left)
    e = tris[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    key = np.sort(e, axis=1)
    _, inverse, counts = np.unique(
        key[:, 0] * n + key[:, 1], return_inverse=True, return_counts=True
    )
    bnd = e[counts[inverse] == 1]
    a, b = bnd[:, 0], bnd[:, 1]
    faces = np.concatenate([tris[:, ::-1], tris + n, np.column_stack([a, b, b + n]),
                            np.column_stack([a, b + n, a + n])])  # fmt: skip
    return _stl(path, SurfaceMesh(vertices, faces), name="kirigami sheet")


# -- reading cut files ------------------------------------------------------------------


@dataclass
class CutFile:
    """A cut file read as a string: the ``design`` (free form), the sheet (``length`` x
    ``width``, mm, its corner at ``origin`` in the file), the largest distance between the
    pieces of the string and the curves of the file (``deviation``, mm: the rounding to
    1 um), the flattening ``tolerance`` of its curves, the pieces read (``counts``) and the
    entities left out (``skipped``: name -> number)."""

    design: Design
    length: float
    width: float
    origin: tuple[float, float]
    deviation: float
    tolerance: float
    counts: dict
    skipped: dict = field(default_factory=dict)

    @property
    def string(self) -> str:
        return self.design.canonical

    def key(self) -> str:
        return self.design.key(self.length, self.width)

    def __str__(self) -> str:
        counts = ", ".join(f"{v} {k}" for k, v in self.counts.items() if v)
        text = (
            f"{self.length:g} x {self.width:g} mm sheet: {counts or 'no pieces'}; the string "
            f"lies within {self.deviation:.2e} mm of the file (curves flattened to "
            f"{self.tolerance:g} mm)"
        )
        if self.skipped:
            text += "; left out: " + ", ".join(f"{v} {k}" for k, v in sorted(self.skipped.items()))
        return text


@dataclass
class _Curve:
    points: np.ndarray  # (k, 2), mm
    closed: bool
    kerf: float = 0.0
    ellipse: tuple | None = None  # (cx, cy, a, b, angle) of an ellipse drawn as such
    role: str | None = None  # "hole" or "solid" where the file says so (class, layer)


def _arc_points(cx, cy, rx, ry, phi, t0, dt, tol) -> np.ndarray:
    r = max(rx, ry, 1e-12)
    step = 2.0 * math.acos(max(-1.0, min(1.0, 1.0 - tol / r))) if tol < r else math.pi / 2
    n = max(2, math.ceil(abs(dt) / max(step, 1e-6)) + 1)
    t = t0 + np.linspace(0.0, dt, n)
    c, s = math.cos(phi), math.sin(phi)
    x, y = rx * np.cos(t), ry * np.sin(t)
    return np.column_stack([cx + c * x - s * y, cy + s * x + c * y])


def _bezier_points(ctrl: np.ndarray, tol: float) -> np.ndarray:
    ctrl = np.asarray(ctrl, dtype=float)
    deg = len(ctrl) - 1
    second = np.diff(ctrl, n=2, axis=0) if deg >= 2 else np.zeros((1, 2))
    bound = deg * (deg - 1) * np.linalg.norm(second, axis=1).max() if deg >= 2 else 0.0
    n = max(1, math.ceil(math.sqrt(bound / (8.0 * tol)))) if bound > 0 else 1
    t = np.linspace(0.0, 1.0, n + 1)[:, None]
    pts = np.zeros((len(t), 2))
    for k in range(deg + 1):
        pts += math.comb(deg, k) * t**k * (1 - t) ** (deg - k) * ctrl[k]
    return pts


# SVG


# mm per unit of a length of SVG (those of CSS; a number alone: pixels)
_UNITS = {"pt": 25.4 / 72.0, "pc": 25.4 / 6.0, "px": 25.4 / 96.0, "": 25.4 / 96.0, "q": 0.25}
_UNITS.update({name: length_unit(name) / 1e-3 for name in ("mm", "cm", "in", "m")})
_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def _length(text: str | None) -> float | None:
    if text is None:
        return None
    m = re.fullmatch(rf"\s*({_NUMBER})\s*([a-zA-Z%]*)\s*", text)
    if not m or m.group(2) == "%":
        return None
    unit = m.group(2).lower()
    return float(m.group(1)) * _UNITS[unit] if unit in _UNITS else None


def _numbers(text: str | None) -> list[float]:
    return [float(v) for v in re.findall(_NUMBER, text or "")]


def _transform(text: str | None) -> np.ndarray:
    out = np.eye(3)
    for name, args in re.findall(r"([a-zA-Z]+)\s*\(([^)]*)\)", text or ""):
        v = _numbers(args)
        m = np.eye(3)
        if name == "matrix" and len(v) == 6:
            m[:2] = [[v[0], v[2], v[4]], [v[1], v[3], v[5]]]
        elif name == "translate" and v:
            m[:2, 2] = [v[0], v[1] if len(v) > 1 else 0.0]
        elif name == "scale" and v:
            m[0, 0], m[1, 1] = v[0], v[1] if len(v) > 1 else v[0]
        elif name == "rotate" and v:
            a = math.radians(v[0])
            r = np.array(
                [[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]]
            )
            if len(v) >= 3:
                t1, t2 = np.eye(3), np.eye(3)
                t1[:2, 2], t2[:2, 2] = [v[1], v[2]], [-v[1], -v[2]]
                r = t1 @ r @ t2
            m = r
        elif name == "skewX" and v:
            m[0, 1] = math.tan(math.radians(v[0]))
        elif name == "skewY" and v:
            m[1, 0] = math.tan(math.radians(v[0]))
        out = out @ m
    return out


def _style(element, inherited: dict) -> dict:
    style = dict(inherited)
    for key in ("stroke-width", "display", "visibility", "stroke"):
        if element.get(key) is not None:
            style[key] = element.get(key)
    for item in (element.get("style") or "").split(";"):
        if ":" in item:
            k, v = item.split(":", 1)
            style[k.strip()] = v.strip()
    role = _role(element.get("class") or "")
    if role is not None:
        style["role"] = role
    return style


def _role(name: str) -> str | None:
    """What a class of an SVG element or a layer of a DXF file says a closed curve is:
    "solid", "hole" or nothing."""
    words = name.lower().replace("-", " ").replace("_", " ").split()
    if any(w.startswith("solid") for w in words):
        return "solid"
    if any(w.startswith("hole") for w in words):
        return "hole"
    return None


def _path_curves(d: str, tol: float) -> list[tuple[np.ndarray, bool]]:
    tokens = re.findall(rf"[MmLlHhVvCcSsQqTtAaZz]|{_NUMBER}", d or "")
    out, current, start = [], None, np.zeros(2)
    pos = np.zeros(2)
    last_ctrl, last_cmd = None, ""
    k, cmd = 0, None

    def flush(closed=False):
        nonlocal current
        if current is not None and len(current) >= 2:
            out.append((np.array(current), closed))
        current = None

    def take(n):
        nonlocal k
        vals = [float(t) for t in tokens[k : k + n]]
        k += n
        return vals

    def is_num(i):
        return i < len(tokens) and not tokens[i].isalpha()

    while k < len(tokens):
        if tokens[k].isalpha():
            cmd = tokens[k]
            k += 1
            if cmd in "Zz":
                if current is not None:
                    current.append(start.copy())
                    flush(True)
                pos = start.copy()
                last_cmd = cmd
                continue
        elif cmd is None:
            break
        rel = cmd.islower()
        c = cmd.upper()
        base = pos if rel else np.zeros(2)
        if c == "M":
            if not is_num(k + 1):
                break
            flush()
            pos = base + take(2)
            start = pos.copy()
            current = [pos.copy()]
            cmd = "l" if rel else "L"
        elif c in "LHV":
            if c == "L":
                pos = base + take(2)
            elif c == "H":
                pos = np.array([(pos[0] if rel else 0.0) + take(1)[0], pos[1]])
            else:
                pos = np.array([pos[0], (pos[1] if rel else 0.0) + take(1)[0]])
            if current is None:
                current = [start.copy()]
            current.append(pos.copy())
        elif c in "CSQT":
            if c == "C":
                v = take(6)
                ctrl = [pos, base + v[0:2], base + v[2:4], base + v[4:6]]
            elif c == "S":
                v = take(4)
                first = (
                    2 * pos - last_ctrl
                    if last_cmd.upper() in "CS" and last_ctrl is not None
                    else pos
                )
                ctrl = [pos, first, base + v[0:2], base + v[2:4]]
            elif c == "Q":
                v = take(4)
                ctrl = [pos, base + v[0:2], base + v[2:4]]
            else:
                v = take(2)
                first = (
                    2 * pos - last_ctrl
                    if last_cmd.upper() in "QT" and last_ctrl is not None
                    else pos
                )
                ctrl = [pos, first, base + v[0:2]]
            ctrl = np.array(ctrl, dtype=float)
            if current is None:
                current = [pos.copy()]
            current.extend(_bezier_points(ctrl, tol)[1:])
            last_ctrl = ctrl[-2]
            pos = ctrl[-1].copy()
            last_cmd = c
            continue
        elif c == "A":
            rx, ry, phi, large, sweep, x, y = take(7)
            end = base + np.array([x, y])
            if current is None:
                current = [pos.copy()]
            current.extend(
                _svg_arc(pos, end, abs(rx), abs(ry), phi, bool(large), bool(sweep), tol)[1:]
            )
            pos = end
        else:
            k += 1
        last_cmd, last_ctrl = c, None
    flush()
    return out


def _svg_arc(p0, p1, rx, ry, phi_deg, large, sweep, tol) -> np.ndarray:
    """The SVG elliptical arc from ``p0`` to ``p1`` (endpoint to centre parametrization,
    SVG 1.1, F.6.5) as points."""
    if rx == 0.0 or ry == 0.0 or np.allclose(p0, p1):
        return np.array([p0, p1], dtype=float)
    phi = math.radians(phi_deg)
    c, s = math.cos(phi), math.sin(phi)
    dx, dy = 0.5 * (p0[0] - p1[0]), 0.5 * (p0[1] - p1[1])
    x1, y1 = c * dx + s * dy, -s * dx + c * dy
    lam = (x1 / rx) ** 2 + (y1 / ry) ** 2
    if lam > 1.0:
        rx, ry = rx * math.sqrt(lam), ry * math.sqrt(lam)
    num = rx**2 * ry**2 - rx**2 * y1**2 - ry**2 * x1**2
    den = rx**2 * y1**2 + ry**2 * x1**2
    coef = math.sqrt(max(num / den, 0.0)) if den > 0 else 0.0
    if large == sweep:
        coef = -coef
    cx1, cy1 = coef * rx * y1 / ry, -coef * ry * x1 / rx
    cx = c * cx1 - s * cy1 + 0.5 * (p0[0] + p1[0])
    cy = s * cx1 + c * cy1 + 0.5 * (p0[1] + p1[1])

    def angle(ux, uy, vx, vy):
        return math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)

    t0 = angle(1.0, 0.0, (x1 - cx1) / rx, (y1 - cy1) / ry)
    dt = angle((x1 - cx1) / rx, (y1 - cy1) / ry, (-x1 - cx1) / rx, (-y1 - cy1) / ry)
    if not sweep and dt > 0:
        dt -= 2 * math.pi
    elif sweep and dt < 0:
        dt += 2 * math.pi
    pts = _arc_points(cx, cy, rx, ry, phi, t0, dt, tol)
    pts[0], pts[-1] = p0, p1
    return pts


def _read_svg(path: Path, tol: float) -> tuple[list[_Curve], dict, float | None]:
    root = ET.parse(path).getroot()

    def local(tag):
        return tag.rsplit("}", 1)[-1]

    width, height = _length(root.get("width")), _length(root.get("height"))
    box = _numbers(root.get("viewBox"))
    top = np.eye(3)
    canvas_h = None
    if len(box) == 4 and box[2] > 0 and box[3] > 0:
        sx = width / box[2] if width else (height / box[3] if height else 25.4 / 96.0)
        sy = height / box[3] if height else sx
        scale = min(sx, sy)
        top = np.array(
            [[scale, 0.0, -box[0] * scale], [0.0, scale, -box[1] * scale], [0.0, 0.0, 1.0]]
        )
        canvas_h = box[3] * scale
    else:
        unit = 25.4 / 96.0
        top = np.diag([unit, unit, 1.0])
        canvas_h = height
    curves, skipped = [], {}

    def add(points, closed, m, style, ellipse=None):
        pts = np.asarray(points, dtype=float)
        if len(pts) < 2:
            return
        pts = pts @ m[:2, :2].T + m[:2, 2]
        sw = _length(style.get("stroke-width")) if style.get("stroke-width") else None
        kerf = 0.0  # no stroke width given: a cut of zero width
        if sw is not None and style.get("stroke", "") != "none":
            kerf = sw / (25.4 / 96.0) * math.sqrt(abs(np.linalg.det(m[:2, :2])))
        kerf = kerf if kerf > HAIRLINE_READ else 0.0
        curves.append(_Curve(pts, closed, kerf, ellipse, style.get("role")))

    def walk(node, m, style):
        for child in node:
            name = local(child.tag)
            st = _style(child, style)
            if st.get("display") == "none" or name in (
                "defs",
                "title",
                "desc",
                "metadata",
                "style",
                "clipPath",
                "mask",
                "symbol",
                "marker",
                "pattern",
            ):
                continue
            mm = m @ _transform(child.get("transform"))
            scale = math.sqrt(abs(np.linalg.det(mm[:2, :2]))) or 1.0
            t = tol / scale

            def get(k, d=0.0, c=child):  # a length of the element, in user units
                value = _length(c.get(k))
                return value / (25.4 / 96.0) if value is not None else d

            if name in ("g", "svg", "a", "switch"):
                walk(child, mm, st)
            elif name == "line":
                add([(get("x1"), get("y1")), (get("x2"), get("y2"))], False, mm, st)
            elif name in ("polyline", "polygon"):
                v = _numbers(child.get("points"))
                pts = np.array(v[: len(v) // 2 * 2]).reshape(-1, 2)
                closed = name == "polygon"
                if closed and len(pts) >= 3:
                    pts = np.vstack([pts, pts[:1]])
                add(pts, closed, mm, st)
            elif name == "rect":
                x, y, w, h = get("x"), get("y"), get("width"), get("height")
                if w > 0 and h > 0:
                    add([(x, y), (x + w, y), (x + w, y + h), (x, y + h), (x, y)], True, mm, st)
            elif name in ("circle", "ellipse"):
                cx, cy = get("cx"), get("cy")
                rx, ry = (get("r"), get("r")) if name == "circle" else (get("rx"), get("ry"))
                if rx > 0 and ry > 0:
                    pts = _arc_points(cx, cy, rx, ry, 0.0, 0.0, 2 * math.pi, t)
                    pts[-1] = pts[0]
                    add(pts, True, mm, st, ellipse=(cx, cy, rx, ry, mm))
            elif name == "path":
                for pts, closed in _path_curves(child.get("d"), t):
                    add(pts, closed, mm, st)
            else:
                skipped[name] = skipped.get(name, 0) + 1

    walk(root, top, {})
    return curves, skipped, canvas_h


# DXF


def _dxf_pairs(path: Path) -> list[tuple[int, str]]:
    raw = path.read_bytes().decode("utf-8", errors="replace").splitlines()
    pairs = []
    for k in range(0, len(raw) - 1, 2):
        try:
            pairs.append((int(raw[k].strip()), raw[k + 1].strip()))
        except ValueError:
            continue
    return pairs


# mm per unit of the drawing, for the codes of $INSUNITS: 0 none (read as mm), 1 inches,
# 2 feet, 4 millimetres, 5 centimetres, 6 metres, 8 microinches, 9 mils, 10 yards,
# 13 microns, 14 decimetres; another code is read as mm
_DXF_UNITS = {0: 1.0, 1: 25.4, 2: 304.8, 4: 1.0, 5: 10.0, 6: 1000.0, 8: 25.4e-6, 9: 25.4e-3,
              10: 914.4, 13: 1e-3, 14: 100.0}  # fmt: skip


def _bulge_points(vertices: list, closed: bool, tol: float) -> np.ndarray:
    """The points of a DXF polyline with bulges (``(x, y, bulge)`` per vertex: the tangent
    of a quarter of the angle of the arc to the next vertex, counterclockwise if
    positive)."""
    pts = []
    n = len(vertices)
    for k in range(n if closed else n - 1):
        (x0, y0, b), (x1, y1, _) = vertices[k], vertices[(k + 1) % n]
        p0, p1 = np.array([x0, y0]), np.array([x1, y1])
        chord = float(np.linalg.norm(p1 - p0))
        if abs(b) < 1e-12 or chord == 0.0:
            seg = np.array([p0, p1])
        else:
            theta = 4.0 * math.atan(b)
            r = chord / (2.0 * abs(math.sin(0.5 * theta)))
            left = np.array([-(p1 - p0)[1], (p1 - p0)[0]]) / chord
            centre = 0.5 * (p0 + p1) + math.copysign(1.0, b) * r * math.cos(0.5 * theta) * left
            t0 = math.atan2(p0[1] - centre[1], p0[0] - centre[0])
            seg = _arc_points(centre[0], centre[1], r, r, 0.0, t0, theta, tol)
            seg[0], seg[-1] = p0, p1
        pts.extend(seg if not pts else seg[1:])
    if closed and pts:
        pts.append(pts[0])
    return np.array(pts)


def _read_dxf(path: Path, tol: float) -> tuple[list[_Curve], dict, float]:
    pairs = _dxf_pairs(path)
    unit = 1.0
    for k, (code, value) in enumerate(pairs):
        if code == 9 and value == "$INSUNITS" and k + 1 < len(pairs):
            unit = _DXF_UNITS.get(int(float(pairs[k + 1][1])), 1.0)
    tol = tol / unit  # the curves are flattened in the units of the drawing
    # the entities of the ENTITIES section
    try:
        start = next(k for k in range(len(pairs) - 1) if pairs[k] == (2, "ENTITIES"))
    except StopIteration:
        return [], {}, unit
    entities, current = [], None
    for code, value in pairs[start + 1 :]:
        if code == 0:
            if current is not None:
                entities.append(current)
            if value in ("ENDSEC", "EOF"):
                current = None
                break
            current = (value, [])
        elif current is not None:
            current[1].append((code, value))
    curves, skipped = [], {}
    k = 0
    while k < len(entities):
        name, data = entities[k]
        k += 1
        first = len(curves)
        role = _role(next((v for c, v in data if c == 8), ""))

        def get(code, default=0.0, data=data):
            for c, v in data:
                if c == code:
                    return float(v)
            return default

        if name == "LINE":
            curves.append(_Curve(np.array([[get(10), get(20)], [get(11), get(21)]]), False))
        elif name == "LWPOLYLINE":
            closed = int(get(70)) & 1 == 1
            verts, width = [], get(43, 0.0)
            for c, v in data:
                if c == 10:
                    verts.append([float(v), 0.0, 0.0])
                elif c == 20 and verts:
                    verts[-1][1] = float(v)
                elif c == 42 and verts:
                    verts[-1][2] = float(v)
            if len(verts) >= 2:
                curves.append(_Curve(_bulge_points(verts, closed, tol), closed, width))
        elif name == "POLYLINE":
            closed = int(get(70)) & 1 == 1
            width = get(40, 0.0)
            verts = []
            while k < len(entities) and entities[k][0] == "VERTEX":
                vd = entities[k][1]
                vx = next((float(v) for c, v in vd if c == 10), 0.0)
                vy = next((float(v) for c, v in vd if c == 20), 0.0)
                vb = next((float(v) for c, v in vd if c == 42), 0.0)
                verts.append([vx, vy, vb])
                k += 1
            if k < len(entities) and entities[k][0] == "SEQEND":
                k += 1
            if len(verts) >= 2:
                curves.append(_Curve(_bulge_points(verts, closed, tol), closed, width))
        elif name in ("CIRCLE", "ARC"):
            cx, cy, r = get(10), get(20), get(40)
            if name == "CIRCLE":
                pts = _arc_points(cx, cy, r, r, 0.0, 0.0, 2 * math.pi, tol)
                pts[-1] = pts[0]
                curves.append(_Curve(pts, True, 0.0, (cx, cy, r, r, 0.0)))
            else:
                a0, a1 = math.radians(get(50)), math.radians(get(51))
                sweep = (a1 - a0) % (2 * math.pi) or 2 * math.pi
                curves.append(_Curve(_arc_points(cx, cy, r, r, 0.0, a0, sweep, tol), False))
        elif name == "ELLIPSE":
            cx, cy, mx, my = get(10), get(20), get(11), get(21)
            a = math.hypot(mx, my)
            b = a * get(40, 1.0)
            phi = math.atan2(my, mx)
            t0, t1 = get(41, 0.0), get(42, 2 * math.pi)
            sweep = (t1 - t0) % (2 * math.pi) or 2 * math.pi
            pts = _arc_points(cx, cy, a, b, phi, t0, sweep, tol)
            full = abs(sweep - 2 * math.pi) < 1e-9
            if full:
                pts[-1] = pts[0]
            curves.append(
                _Curve(pts, full, 0.0, (cx, cy, a, b, math.degrees(phi)) if full else None)
            )
        elif name == "SPLINE":
            curve = _dxf_spline(data, tol)
            if curve is not None:
                curves.append(curve)
        else:
            skipped[name] = skipped.get(name, 0) + 1
        for c in curves[first:]:
            c.role = role
    for c in curves:
        c.points = c.points * unit
        c.kerf = c.kerf * unit if c.kerf * unit > HAIRLINE_READ else 0.0
        if c.ellipse is not None:
            cx, cy, a, b, ang = c.ellipse
            c.ellipse = (cx * unit, cy * unit, a * unit, b * unit, ang)
    return curves, skipped, unit


def _dxf_spline(data, tol: float) -> _Curve | None:
    from scipy.interpolate import BSpline

    degree = int(next((float(v) for c, v in data if c == 71), 3))
    flags = int(next((float(v) for c, v in data if c == 70), 0))
    knots = [float(v) for c, v in data if c == 40]
    weights = [float(v) for c, v in data if c == 41]
    xs = [float(v) for c, v in data if c == 10]
    ys = [float(v) for c, v in data if c == 20]
    ctrl = np.column_stack([xs, ys[: len(xs)]]) if xs else np.zeros((0, 2))
    if len(ctrl) <= degree or len(knots) != len(ctrl) + degree + 1:
        fit = np.column_stack(
            [[float(v) for c, v in data if c == 11], [float(v) for c, v in data if c == 21]]
        )
        return _Curve(fit, bool(flags & 1)) if len(fit) >= 2 else None
    w = np.array(weights) if len(weights) == len(ctrl) else np.ones(len(ctrl))
    spline = BSpline(np.array(knots), np.column_stack([ctrl * w[:, None], w]), degree)
    lo, hi = knots[degree], knots[-degree - 1]
    span = np.linalg.norm(np.diff(ctrl, axis=0), axis=1).sum()
    n = max(8, math.ceil(span / max(math.sqrt(8.0 * tol * max(span, tol) / 4.0), 1e-6)))
    t = np.linspace(lo, hi, n + 1)
    h = spline(t)
    pts = h[:, :2] / h[:, 2:3]
    closed = bool(flags & 1) or np.linalg.norm(pts[0] - pts[-1]) <= 1e-9
    return _Curve(pts, closed)


# the pieces


def _joined(curves: list[_Curve], tol: float) -> list[_Curve]:
    """Open curves of zero width that meet end to end joined into polylines: two ends at
    a point and nothing else there (slots are left as drawn: their caps are not their
    joins); a chain that comes back to its start is closed."""
    from scipy.spatial import cKDTree

    out = [c for c in curves if c.closed]
    open_ = [c for c in curves if not c.closed]
    n = len(open_)
    if n == 0:
        return out
    ends = np.array([[c.points[0], c.points[-1]] for c in open_]).reshape(-1, 2)  # end 2 i + side
    groups = cKDTree(ends).query_ball_point(ends, tol)
    partner = np.full(2 * n, -1)
    for e, found in enumerate(groups):
        if len(found) == 2:
            o = found[0] if found[1] == e else found[1]
            if len(groups[o]) == 2 and open_[e // 2].kerf == 0.0 and open_[o // 2].kerf == 0.0:
                partner[e] = o
    used = np.zeros(n, dtype=bool)

    def walk(first: int, side: int) -> np.ndarray:
        chain, cur, at = [], first, side
        while True:
            used[cur] = True
            pts = open_[cur].points if at == 0 else open_[cur].points[::-1]
            chain.append(pts if not chain else pts[1:])
            nxt = partner[2 * cur + 1 - at]
            if nxt < 0 or used[nxt // 2]:
                return np.concatenate(chain)
            cur, at = nxt // 2, nxt % 2

    for e in range(2 * n):  # the chains, from a free end
        if not used[e // 2] and partner[e] < 0:
            out.append(_Curve(walk(e // 2, e % 2), False, open_[e // 2].kerf))
    for i in range(n):  # the loops
        if not used[i]:
            pts = walk(i, 0)
            pts[-1] = pts[0]
            out.append(_Curve(pts, True, open_[i].kerf))
    return out


def _is_rectangle(c: _Curve, tol: float):
    if not c.closed or c.kerf > 0.0:
        return None
    pts = c.points[:-1] if np.linalg.norm(c.points[0] - c.points[-1]) <= tol else c.points
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    on_x = (np.abs(pts[:, 0] - lo[0]) <= tol) | (np.abs(pts[:, 0] - hi[0]) <= tol)
    on_y = (np.abs(pts[:, 1] - lo[1]) <= tol) | (np.abs(pts[:, 1] - hi[1]) <= tol)
    if not np.all(on_x | on_y) or np.any(hi - lo <= tol):
        return None
    corners = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    near = np.linalg.norm(pts[:, None, :] - corners[None], axis=2).min(axis=0)
    if np.any(near > tol):
        return None
    area = 0.5 * abs(
        np.dot(pts[:, 0], np.roll(pts[:, 1], -1)) - np.dot(pts[:, 1], np.roll(pts[:, 0], -1))
    )
    if abs(area - np.prod(hi - lo)) > 1e-6 * np.prod(hi - lo) + tol:
        return None
    return lo, hi


def _inside(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    from morphogen.kirigami.geometry import in_polygon

    return in_polygon(points, polygon)


def read_cut_file(path, length: float | None = None, width: float | None = None, *,
                  tolerance: float = 0.01) -> CutFile:  # fmt: skip
    """An SVG or DXF cut file as a string in the free form (:class:`CutFile`): its curves
    flattened within ``tolerance`` (mm), segments that meet end to end joined; the sheet
    the largest closed rectangle around the drawing (``length`` and ``width`` given: the
    sheet ``[0, length] x [0, width]`` of the file, its outline dropped if drawn); open
    curves are cuts (a stroke or a polyline width above a hairline the kerf of a slot),
    closed curves holes or solids as the file marks them (the class of an SVG element or
    of its group, the layer of a DXF entity, that names a ``hole`` or a ``solid``),
    otherwise holes, a closed curve wholly inside a hole a solid (an ellipse drawn as such
    an ellipse); every piece clipped by the free edges, written to 1 um."""
    from morphogen.kirigami.notation import _clipped
    from morphogen.kirigami.notation import _pattern as _make_pattern

    path = Path(path)
    tolerance = float(tolerance)
    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive")
    ext = path.suffix.lower()
    if ext == ".svg":
        curves, skipped, canvas_h = _read_svg(path, tolerance)
        if curves:
            top = canvas_h if canvas_h is not None else max(c.points[:, 1].max() for c in curves)
            for c in curves:  # y upwards
                c.points = np.column_stack([c.points[:, 0], top - c.points[:, 1]])
                if c.ellipse is not None:
                    cx, cy, rx, ry, m = c.ellipse
                    c.ellipse = _ellipse_axes(cx, cy, rx, ry, m, top)
    elif ext == ".dxf":
        curves, skipped, _ = _read_dxf(path, tolerance)
    else:
        raise ValueError(f"{path.name}: cut files are .svg or .dxf")
    if not curves:
        raise ValueError(f"{path.name}: no curve was read")
    scale = max(np.abs(np.concatenate([c.points for c in curves])).max(), 1.0)
    join = max(1e-4, 1e-9 * scale)
    curves = _joined(curves, join)
    # the sheet
    origin = np.zeros(2)
    rects = [
        (k, r)
        for k, r in ((k, _is_rectangle(c, join)) for k, c in enumerate(curves))
        if r is not None
    ]
    sheet = None
    if length is not None and width is not None:
        L, W = float(length), float(width)
        for k, (lo, hi) in rects:
            if np.allclose(lo, 0.0, atol=1e-3) and np.allclose(hi, (L, W), atol=1e-3):
                sheet = k
    else:
        best = None
        for k, (lo, hi) in rects:
            others = np.concatenate(
                [c.points for j, c in enumerate(curves) if j != k] or [np.zeros((0, 2))]
            )
            inner = others[(others[:, 1] >= lo[1] - 1e-3) & (others[:, 1] <= hi[1] + 1e-3)]
            if np.all(inner[:, 0] >= lo[0] - 1e-3) and np.all(inner[:, 0] <= hi[0] + 1e-3):
                area = np.prod(hi - lo)
                if best is None or area > best[0]:
                    best = (area, k, lo, hi)
        if best is None:
            raise ValueError(
                f"{path.name}: no closed rectangle around the drawing: give the sheet's length "
                "and width"
            )
        _, sheet, lo, hi = best
        origin = lo
        L, W = float(hi[0] - lo[0]), float(hi[1] - lo[1])
    pieces, counts = [], {"cuts": 0, "slots": 0, "holes": 0, "solids": 0}
    closed_curves = [c for k, c in enumerate(curves) if k != sheet and c.closed and c.kerf == 0.0]
    boxes = np.array(
        [[*c.points.min(axis=0), *c.points.max(axis=0)] for c in closed_curves]
    ).reshape(-1, 4)
    for k, c in enumerate(curves):
        if k == sheet:
            continue
        pts = c.points - origin
        if not c.closed or c.kerf > 0.0:
            counts["slots" if c.kerf > 0.0 else "cuts"] += 1
            pieces.extend(_clipped(Cut(pts, float(c.kerf)), W))
            continue
        ring = pts[:-1] if np.linalg.norm(pts[0] - pts[-1]) <= join else pts
        if len(ring) < 3:
            continue
        lo, hi = c.points.min(axis=0), c.points.max(axis=0)
        around = np.flatnonzero(
            np.all(boxes[:, :2] <= lo, axis=1) & np.all(boxes[:, 2:] >= hi, axis=1)
        )
        solid = c.role == "solid"
        if c.role is None:  # a solid lies inside a hole
            depth = sum(
                1 for j in around if closed_curves[j] is not c
                and np.all(_inside(ring, closed_curves[j].points - origin))
                and not np.all(_inside(closed_curves[j].points[:-1] - origin, ring))
            )  # fmt: skip
            solid = depth % 2 == 1
        if solid:
            counts["solids"] += 1
            if c.ellipse is not None:
                cx, cy, a, b, ang = c.ellipse
                params = (cx - origin[0], cy - origin[1], a, b, ang)
                pieces.extend(_clipped(Solid(ellipse_outline(*params), "ellipse", params), W))
            else:
                pieces.extend(_clipped(Solid(ring), W))
        else:
            counts["holes"] += 1
            pieces.extend(_clipped(Hole(ring), W))
    pattern = _make_pattern(L, W, pieces)
    string = freeform(pattern)
    design = parse(string)
    deviation = _deviation(pattern, design.pattern(L, W))
    return CutFile(
        design, L, W, (float(origin[0]), float(origin[1])), deviation, tolerance, counts, skipped
    )


def _ellipse_axes(cx, cy, rx, ry, m: np.ndarray, top: float):
    """An ellipse of an SVG file (its centre and radii in user units, under the affine map
    ``m``) in the frame of the sheet (``y`` upwards): ``(cx, cy, a, b, angle)``."""
    a2 = m[:2, :2] @ np.diag([rx, ry])
    u, s, _ = np.linalg.svd(a2)
    centre = m[:2, :2] @ [cx, cy] + m[:2, 2]
    axis = u[:, 0] * np.array([1.0, -1.0])
    angle = math.degrees(math.atan2(axis[1], axis[0])) % 180.0
    return (float(centre[0]), float(top - centre[1]), float(s[0]), float(s[1]), angle)


def _deviation(a: Pattern, b: Pattern) -> float:
    from scipy.spatial import cKDTree

    def points(p):
        pts = (
            [c.points for c in p.cuts] + [h.points for h in p.holes] + [s.points for s in p.solids]
        )
        return np.concatenate(pts) if pts else np.zeros((0, 2))

    pa, pb = points(a), points(b)
    if not len(pa) or not len(pb):
        return 0.0 if len(pa) == len(pb) else math.inf
    return float(max(cKDTree(pb).query(pa)[0].max(), cKDTree(pa).query(pb)[0].max()))
