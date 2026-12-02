"""Files for additive manufacturing and CAD: 3MF (bodies of several materials in one file)
and STEP (faceted boundary representations).

3MF (3MF Consortium, core specification 1.3): a ZIP package whose model
(``3D/3dmodel.model``) lists the vertices and triangles of each body (an ``object`` of type
``model``, its triangles counter-clockwise seen from outside) and a base material per body
(name and display colour), so that a slicer prints each body with its own material; the
unit of the coordinates is the model's (millimetres by default).

STEP (ISO 10303-21, the schema AUTOMOTIVE_DESIGN of AP214): each body a faceted boundary
representation (``FACETED_BREP``: a closed shell of planar faces bounded by poly-loops),
within the product structure that CAD programs read (product, definition, shape
representation in a context of length units).
"""

from __future__ import annotations

import io as _io
import re
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from morphogen.mesh.surface import SurfaceMesh

_CORE = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
_CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>
"""
_RELS = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>
"""
#: Display colours of the bodies, in turn (navy, red, green, gold, violet, grey).
COLORS = ("#1F4E79", "#D6604D", "#199E70", "#E0A526", "#7B5EA7", "#8C8C8C")
#: The units of 3MF files.
UNITS_3MF = ("micron", "millimeter", "centimeter", "inch", "foot", "meter")
#: The units of length of STEP files and their prefixes (SI_UNIT).
UNITS_STEP = {"millimeter": ".MILLI.", "meter": "$", "centimeter": ".CENTI.",
              "micron": ".MICRO."}  # fmt: skip


def _bodies(bodies) -> list[tuple[str, SurfaceMesh]]:
    """The bodies as (name, surface) pairs: a surface, a list of surfaces or of pairs, or
    a mapping of names to surfaces."""
    if isinstance(bodies, SurfaceMesh):
        return [("body", bodies)]
    if isinstance(bodies, dict):
        return [(str(k), v) for k, v in bodies.items()]
    out = []
    for k, item in enumerate(bodies):
        if isinstance(item, SurfaceMesh):
            out.append((f"body {k + 1}", item))
        else:
            name, surface = item
            out.append((str(name), surface))
    return out


def write_3mf(path, bodies, *, unit: str = "millimeter", colors=None) -> Path:
    """Bodies (closed surfaces) written as one 3MF package, each body an object of its own
    base material (named as the body, of the display colours ``colors`` or
    :data:`COLORS`)."""
    if unit not in UNITS_3MF:
        raise ValueError(f"unit: one of {', '.join(UNITS_3MF)}")
    items = _bodies(bodies)
    colors = list(colors) if colors is not None else [COLORS[k % len(COLORS)]
                                                      for k in range(len(items))]  # fmt: skip
    out = _io.StringIO()
    out.write('<?xml version="1.0" encoding="UTF-8"?>\n')
    out.write(f'<model unit="{unit}" xml:lang="en-US" xmlns="{_CORE}">\n')
    out.write(' <metadata name="Application">morphoGen</metadata>\n <resources>\n')
    out.write('  <basematerials id="1">\n')
    for (name, _), color in zip(items, colors, strict=True):
        hexa = color.upper() + ("FF" if len(color) == 7 else "")
        out.write(f'   <base name="{_escape(name)}" displaycolor="{hexa}"/>\n')
    out.write("  </basematerials>\n")
    for k, (name, surface) in enumerate(items):
        v = np.asarray(surface.vertices, dtype=float)
        f = np.asarray(surface.faces, dtype=np.int64)
        out.write(f'  <object id="{k + 2}" type="model" name="{_escape(name)}" pid="1" '
                  f'pindex="{k}">\n   <mesh>\n    <vertices>\n')  # fmt: skip
        out.write("".join(f'     <vertex x="{x:.9g}" y="{y:.9g}" z="{z:.9g}"/>\n'
                          for x, y, z in v))  # fmt: skip
        out.write("    </vertices>\n    <triangles>\n")
        out.write("".join(f'     <triangle v1="{a}" v2="{b}" v3="{c}"/>\n' for a, b, c in f))
        out.write("    </triangles>\n   </mesh>\n  </object>\n")
    out.write(" </resources>\n <build>\n")
    out.write("".join(f'  <item objectid="{k + 2}"/>\n' for k in range(len(items))))
    out.write(" </build>\n</model>\n")
    path = Path(path)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as package:
        package.writestr("[Content_Types].xml", _CONTENT_TYPES)
        package.writestr("_rels/.rels", _RELS)
        package.writestr("3D/3dmodel.model", out.getvalue())
    return path


def read_3mf(path) -> list[tuple[str, SurfaceMesh, str]]:
    """The bodies of a 3MF package: (name, surface, display colour) for each object of
    type ``model`` with a mesh."""
    with zipfile.ZipFile(path) as package:
        root = ElementTree.fromstring(package.read("3D/3dmodel.model"))
    ns = {"m": _CORE}
    colors = [b.get("displaycolor", "") for b in root.iterfind(".//m:basematerials/m:base", ns)]
    out = []
    for obj in root.iterfind(".//m:resources/m:object", ns):
        mesh = obj.find("m:mesh", ns)
        if mesh is None:
            continue
        v = np.array([[float(e.get(a)) for a in "xyz"]
                      for e in mesh.iterfind("m:vertices/m:vertex", ns)])  # fmt: skip
        triangles = mesh.iterfind("m:triangles/m:triangle", ns)
        f = np.array([[int(e.get(a)) for a in ("v1", "v2", "v3")] for e in triangles],
                     dtype=np.int64)  # fmt: skip
        index = int(obj.get("pindex", 0))
        out.append((obj.get("name", ""), SurfaceMesh(v, f), colors[index] if colors else ""))
    return out


def _escape(text: str) -> str:
    return (text.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;")
            .replace(">", "&gt;"))  # fmt: skip


def _step_string(text: str) -> str:
    """A string of a STEP file (ISO 10303-21: apostrophes doubled, ASCII)."""
    ascii_text = text.encode("ascii", "replace").decode("ascii")
    return "'" + ascii_text.replace("'", "''") + "'"


def _components(faces: np.ndarray, n_vertices: int) -> list[np.ndarray]:
    """The faces of each connected piece of a surface (faces joined by their vertices)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    m = len(faces)
    rows = np.repeat(np.arange(m), 3)
    graph = coo_matrix((np.ones(3 * m), (rows, faces.ravel())), shape=(m, n_vertices))
    adjacency = (graph @ graph.T).tocsr()
    _, labels = connected_components(adjacency, directed=False)
    return [np.flatnonzero(labels == k) for k in np.unique(labels)]


class _Step:
    """The entities of a STEP file, numbered as they are added."""

    def __init__(self):
        self.lines: list[str] = []

    def add(self, entity: str) -> int:
        self.lines.append(entity)
        return len(self.lines)

    def direction(self, d) -> int:
        return self.add(f"DIRECTION('',({d[0]:.12g},{d[1]:.12g},{d[2]:.12g}))")

    def points(self, v: np.ndarray) -> int:
        """The Cartesian points of the vertices; the number of the first."""
        first = len(self.lines) + 1
        self.lines.extend(f"CARTESIAN_POINT('',({x:.12g},{y:.12g},{z:.12g}))" for x, y, z in v)
        return first

    def planes(self, v: np.ndarray, tri: np.ndarray, first: int) -> list[int]:
        """The plane of each triangle: through its first vertex, normal to it (outward)."""
        normal = np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-300)
        ref = v[tri[:, 1]] - v[tri[:, 0]]
        ref /= np.maximum(np.linalg.norm(ref, axis=1, keepdims=True), 1e-300)
        out = []
        for f in range(len(tri)):
            axis, x = self.direction(normal[f]), self.direction(ref[f])
            placement = self.add(f"AXIS2_PLACEMENT_3D('',#{first + tri[f, 0]},#{axis},#{x})")
            out.append(self.add(f"PLANE('',#{placement})"))
        return out

    def faceted(self, label: str, v, tri, geometry: int) -> int:
        """A faceted boundary representation; its shape representation."""
        first = self.points(v)
        planes = self.planes(v, tri, first)
        faces = []
        for f, (a, b, c) in enumerate(tri):
            loop = self.add(f"POLY_LOOP('',(#{first + a},#{first + b},#{first + c}))")
            bound = self.add(f"FACE_OUTER_BOUND('',#{loop},.T.)")
            faces.append(self.add(f"FACE_SURFACE('',(#{bound}),#{planes[f]},.T.)"))
        shell = self.add("CLOSED_SHELL('',(" + ",".join(f"#{f}" for f in faces) + "))")
        brep = self.add(f"FACETED_BREP({label},#{shell})")
        return self.add(f"FACETED_BREP_SHAPE_REPRESENTATION({label},(#{brep}),#{geometry})")

    def solid(self, label: str, v, tri, geometry: int) -> int:
        """A solid of planar faces bounded by loops of shared edges, per connected piece;
        their shape representation."""
        first = self.points(v)
        planes = self.planes(v, tri, first)
        vertex = {}
        for k in np.unique(tri):
            vertex[int(k)] = self.add(f"VERTEX_POINT('',#{first + k})")
        edges = np.sort(np.stack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], axis=1),
                        axis=2).reshape(-1, 2)  # fmt: skip
        unique, inverse = np.unique(edges, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1, 3)
        curves = []
        for a, b in unique:
            d = v[b] - v[a]
            size = float(np.linalg.norm(d))
            vector = self.add(f"VECTOR('',#{self.direction(d / max(size, 1e-300))},{size:.12g})")
            line = self.add(f"LINE('',#{first + a},#{vector})")
            curves.append(self.add(f"EDGE_CURVE('',#{vertex[int(a)]},#{vertex[int(b)]},"
                                   f"#{line},.T.)"))  # fmt: skip
        solids = []
        for piece in _components(tri, len(v)):
            faces = []
            for f in piece:
                oriented = []
                for side in range(3):
                    e = inverse[f, side]
                    sense = ".T." if unique[e][0] == tri[f, side] else ".F."
                    oriented.append(self.add(f"ORIENTED_EDGE('',*,*,#{curves[e]},{sense})"))
                loop = self.add("EDGE_LOOP('',(" + ",".join(f"#{o}" for o in oriented) + "))")
                bound = self.add(f"FACE_OUTER_BOUND('',#{loop},.T.)")
                faces.append(self.add(f"ADVANCED_FACE('',(#{bound}),#{planes[f]},.T.)"))
            shell = self.add("CLOSED_SHELL('',(" + ",".join(f"#{f}" for f in faces) + "))")
            solids.append(self.add(f"MANIFOLD_SOLID_BREP({label},#{shell})"))
        items = ",".join(f"#{s}" for s in solids)
        return self.add(f"ADVANCED_BREP_SHAPE_REPRESENTATION({label},({items}),#{geometry})")


def write_step(
    path, bodies, *, unit: str = "millimeter", name: str = "morphoGen", kind: str = "solid"
) -> Path:
    """Bodies (closed surfaces) written as one STEP file (AP214). ``kind="solid"``: each
    connected piece of a body a solid (``MANIFOLD_SOLID_BREP`` of planar ``ADVANCED_FACE``
    bounded by loops of shared edges and vertices: a closed shell that CAD programs read
    as a solid); ``"faceted"``: a lighter shell of planar faces bounded by poly-loops of
    shared points (``FACETED_BREP``), read as a shell."""
    if unit not in UNITS_STEP:
        raise ValueError(f"unit: one of {', '.join(UNITS_STEP)}")
    if kind not in ("solid", "faceted"):
        raise ValueError("kind: 'solid' or 'faceted'")
    step = _Step()
    add = step.add
    context = add("APPLICATION_CONTEXT('automotive design')")
    add("APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,"
        f"#{context})")  # fmt: skip
    product_context = add(f"PRODUCT_CONTEXT('',#{context},'mechanical')")
    definition_context = add(f"PRODUCT_DEFINITION_CONTEXT('part definition',#{context},'design')")
    length = add(f"(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT({UNITS_STEP[unit]},.METRE.))")
    angle = add("(NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.))")
    solid_angle = add("(NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT())")
    uncertainty = add(f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-07),#{length},"
                      "'distance_accuracy_value','confusion accuracy')")  # fmt: skip
    geometry = add(
        "(GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT("
        f"(#{uncertainty})) GLOBAL_UNIT_ASSIGNED_CONTEXT((#{length},#{angle},#{solid_angle})) "
        "REPRESENTATION_CONTEXT('Context #1','3D Context with UNIT and UNCERTAINTY'))"
    )
    for body, surface in _bodies(bodies):
        label = _step_string(body)
        product = add(f"PRODUCT({label},{label},'',(#{product_context}))")
        formation = add(f"PRODUCT_DEFINITION_FORMATION('','',#{product})")
        definition = add(f"PRODUCT_DEFINITION('design','',#{formation},#{definition_context})")
        shape = add(f"PRODUCT_DEFINITION_SHAPE('','',#{definition})")
        v = np.asarray(surface.vertices, dtype=float)
        tri = np.asarray(surface.faces, dtype=np.int64)
        writer = step.solid if kind == "solid" else step.faceted
        representation = writer(label, v, tri, geometry)
        add(f"SHAPE_DEFINITION_REPRESENTATION(#{shape},#{representation})")
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S")
    header = (
        "ISO-10303-21;\nHEADER;\n"
        "FILE_DESCRIPTION(('morphoGen bodies'),'2;1');\n"
        f"FILE_NAME({_step_string(Path(path).name)},'{stamp}',(''),(''),"
        f"{_step_string(name)},{_step_string(name)},'');\n"
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\nENDSEC;\nDATA;\n"
    )
    body_text = "".join(f"#{k + 1}={e};\n" for k, e in enumerate(step.lines))
    path = Path(path)
    path.write_text(header + body_text + "ENDSEC;\nEND-ISO-10303-21;\n", encoding="ascii")
    return path


_ENTITY = re.compile(r"#(\d+)=([A-Z_]+)\((.*)\);")


def read_step_bodies(path) -> list[tuple[str, SurfaceMesh]]:
    """The faceted bodies of a STEP file written by :func:`write_step` (its own entities:
    a check of the files, not a general reader)."""
    entities = {}
    for line in Path(path).read_text(encoding="ascii").splitlines():
        m = _ENTITY.match(line)
        if m:
            entities[int(m.group(1))] = (m.group(2), m.group(3))

    def refs(text):
        return [int(r) for r in re.findall(r"#(\d+)", text)]

    out = []
    for kind, args in entities.values():
        if kind != "FACETED_BREP":
            continue
        name = re.match(r"'((?:[^']|'')*)'", args).group(1).replace("''", "'")
        shell = refs(args)[-1]
        points: dict[int, int] = {}
        coords, faces = [], []
        for face in refs(entities[shell][1]):
            bound = refs(entities[face][1])[0]
            loop = refs(entities[bound][1])[0]
            tri = []
            for p in refs(entities[loop][1]):
                if p not in points:
                    xyz = re.search(r"\(([^()]*)\)$", entities[p][1]).group(1)
                    points[p] = len(coords)
                    coords.append([float(c) for c in xyz.split(",")])
                tri.append(points[p])
            faces.append(tri)
        out.append((name, SurfaceMesh(np.array(coords), np.array(faces, dtype=np.int64))))
    return out
