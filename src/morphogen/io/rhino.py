"""Rhino files (3DM, OpenNURBS) through McNeel's ``rhino3dm`` (an optional package: ``pip
install 'morphogen[rhino]'``), for Rhino and Grasshopper.

:func:`write_3dm` writes bodies (closed surfaces) as closed meshes, each on a layer of its
own named and coloured as the body (its name in the user text of the layer and of the
mesh), the axes of members (:class:`Axis`: lines and polylines with the radius of their
tube in their user text, spheres as exact surfaces) on a sub-layer of the layer of their
phase, the document's user text (``morphogen.*``: the model, the domain, morphoGen's
version) and the unit of the model (millimetres by default). :func:`micro_3dm` writes a
realization in the unit of its domain: the bodies of its phases, which tile its box
(:func:`morphogen.mesh.surface.phase_surfaces`), and the axes of its members
(:func:`member_axes`: the struts of lattices, fibres and spheres of unions of primitives,
the wires of strands and ropes, the beams of scale-rich networks), from which Rhino and
Grasshopper rebuild exact pipes and spheres.

:func:`read_3dm` reads the meshes of a file back as one surface, in a unit of length (the
file's converted): a body drawn in Rhino filled by the model ``part`` (``shape: mesh``).
Rhino keeps the render meshes of the polysurfaces it saves; those of a file saved without
them cannot be read (``rhino3dm`` does not mesh NURBS): mesh the body in Rhino first.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from morphogen.mesh.surface import SurfaceMesh
from morphogen.units import known_unit, length_unit, unit_of

#: The units of length of 3DM files (their names in Rhino) and their millimetres
UNITS_3DM = {
    name: (system, length_unit(name) / 1e-3)
    for name, system in (
        ("millimeter", "Millimeters"),
        ("centimeter", "Centimeters"),
        ("meter", "Meters"),
        ("micron", "Microns"),
        ("inch", "Inches"),
        ("foot", "Feet"),
    )
}
#: The kinds of the axes of members
AXIS_KINDS = ("line", "polyline", "sphere")


def _rhino():
    try:
        import rhino3dm
    except ImportError:  # pragma: no cover - depends on the environment
        raise ImportError(
            "Rhino files (3DM) need the optional package rhino3dm: pip install 'morphogen[rhino]'"
        ) from None
    return rhino3dm


def _known(unit: str) -> str:
    """The name of ``unit`` in :data:`UNITS_3DM` (``millimeter`` for ``mm``...)."""
    name = known_unit(unit, UNITS_3DM)
    if name is None:
        raise ValueError(f"unit: one of {', '.join(UNITS_3DM)}, got {unit!r}")
    return name


@dataclass
class Axis:
    """The axis of a member: a ``line`` (two points), a ``polyline`` (its nodes) or a
    ``sphere`` (its centre), the radius of its tube or sphere, the phase it belongs to and
    a name."""

    kind: str
    points: np.ndarray
    radius: float
    phase: int = 1
    name: str = ""

    def __post_init__(self) -> None:
        if self.kind not in AXIS_KINDS:
            raise ValueError(f"Axis.kind: one of {', '.join(AXIS_KINDS)}")
        self.points = np.asarray(self.points, dtype=float).reshape(-1, 3)
        self.radius = float(self.radius)
        self.phase = int(self.phase)


def _clip(a, b, lower, upper):
    """The part of the segment ``[a, b]`` inside the box ``[lower, upper]`` (Liang and
    Barsky), or None."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    d = b - a
    t0, t1 = 0.0, 1.0
    for k in range(3):
        for p, q in ((-d[k], a[k] - lower[k]), (d[k], upper[k] - a[k])):
            if p == 0.0:
                if q < 0.0:
                    return None
                continue
            t = q / p
            if p < 0.0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
            if t0 > t1:
                return None
    if (t1 - t0) * float(np.linalg.norm(d)) <= 1e-12 * max(1.0, float(np.max(np.abs(upper)))):
        return None
    return a + t0 * d, a + t1 * d


def member_axes(micro, *, clip: bool = True) -> list[Axis]:
    """The axes of the members of a realization that has them (none for the others):
    the wires of strands and ropes (polylines), the segments and spheres of unions of
    primitives (strut lattices, fibres, packings of spheres) and the beams of scale-rich
    networks (lines). ``clip``: the lines cut by the box of the domain, the spheres that
    meet it kept (a union of primitives holds the members around its box too)."""
    from morphogen.models.strand import StrandStructure
    from morphogen.models.union import PrimitiveUnion

    lower = np.asarray(micro.domain.lower, dtype=float)
    upper = lower + np.asarray(micro.domain.lengths, dtype=float)
    out: list[Axis] = []

    def lines(start, end, radii, phase=1):
        for k, (a, b, r) in enumerate(zip(start, end, radii, strict=True)):
            piece = _clip(a, b, lower, upper) if clip else (a, b)
            if piece is not None:
                out.append(Axis("line", piece, r, phase, f"segment {k}"))

    if isinstance(micro, StrandStructure):
        phases = micro.wire_phases()
        for wire, (nodes, _, _) in zip(micro.geometry.wires(), micro.polylines(), strict=True):
            out.append(Axis("polyline", nodes, wire.radius, phases[wire.layer],
                            f"layer {wire.layer} wire {wire.rank}"))  # fmt: skip
        return out
    if isinstance(micro, PrimitiveUnion):
        seg = micro.segments
        lines(seg.start, seg.end, seg.radii)
        sph = micro.spheres
        for k, (c, r) in enumerate(zip(sph.centers, sph.radii, strict=True)):
            if not clip or float(np.linalg.norm(np.clip(c, lower, upper) - c)) < r:
                out.append(Axis("sphere", c, r, 1, f"sphere {k}"))
        return out
    segments = getattr(micro, "segments", None)
    if callable(segments):
        seg = segments()
        if getattr(seg, "start", None) is not None:
            lines(seg.start, seg.end, seg.radii)
    return out


def _color(value) -> tuple[int, int, int, int]:
    """An RGBA tuple of a colour ``#RRGGBB`` or ``(r, g, b)``."""
    if isinstance(value, str):
        text = value.lstrip("#")
        return int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16), 255
    r, g, b = (int(v) for v in list(value)[:3])
    return r, g, b, 255


def _mesh(r, surface: SurfaceMesh):
    """A Rhino mesh of a triangle surface, its coincident vertices merged (a closed body
    stays closed: no naked edges along the caps on the faces of a box), its normals
    computed."""
    from morphogen.mesh.distance import merged

    surface = merged(surface)
    mesh = r.Mesh()
    add = mesh.Vertices.Add
    for x, y, z in np.asarray(surface.vertices, dtype=float).tolist():
        add(x, y, z)
    add_face = mesh.Faces.AddFace
    for a, b, c in np.asarray(surface.faces, dtype=np.int64).tolist():
        add_face(a, b, c)
    mesh.Normals.ComputeNormals()
    mesh.Compact()
    return mesh


def _add_layer(model, layer) -> int:
    """Add ``layer`` to the layers of ``model``: its index, which ``Layers.Add`` returns up
    to rhino3dm 8 and not from 9 (None), the layer then the last of the table."""
    index = model.Layers.Add(layer)
    return len(model.Layers) - 1 if index is None else int(index)


def _set_string(model, key: str, value: str) -> None:
    """Set the document's user text ``key``: ``Strings.SetString`` from rhino3dm 9, the
    item of the table up to rhino3dm 8."""
    if hasattr(model.Strings, "SetString"):
        model.Strings.SetString(key, value)
    else:
        model.Strings[key] = value


def _document_text(model, key: str) -> str | None:
    """The document's user text ``key`` of a 3DM model (``rhino3dm.File3dm``, as
    ``File3dm.Read`` gives it), whichever the version of rhino3dm; None where it has none."""
    strings = model.Strings
    if hasattr(strings, "GetValue"):
        value = strings.GetValue(key)
        return None if value is None or value == "" else value
    try:
        return strings[key]
    except (KeyError, IndexError):
        return None


def _attributes(r, layer: int, name: str, **user):
    att = r.ObjectAttributes()
    att.LayerIndex = int(layer)
    if name:
        att.Name = name
    for key, value in user.items():
        att.SetUserString(key, str(value))
    return att


def write_3dm(path, bodies=(), *, axes=(), unit: str = "millimeter", colors=None,
              metadata: dict | None = None, version: int = 7) -> Path:  # fmt: skip
    """Bodies (closed surfaces: a surface, a list of surfaces or of ``(name, surface)``
    pairs, or a mapping) and the axes of members (:class:`Axis`) written as a 3DM file of
    Rhino ``version`` (7 by default, which Rhino 7 and 8 read; see the module): a layer per
    body (named and coloured as it, of ``colors`` or
    :data:`morphogen.io.printing.COLORS`), the axes of a phase on a sub-layer ``axes`` of
    the layer of their phase (of their own, ``axes, phase k``, when the phase has no body),
    ``metadata`` in the document's user text (``morphogen.<key>``, JSON)."""
    from morphogen.io.printing import COLORS, _bodies

    known = _known(unit)
    r = _rhino()
    items = _bodies(bodies) if not (isinstance(bodies, (list, tuple)) and not bodies) else []
    colors = list(colors) if colors is not None else [COLORS[k % len(COLORS)]
                                                      for k in range(len(items))]  # fmt: skip
    model = r.File3dm()
    model.Settings.ModelUnitSystem = getattr(r.UnitSystem, UNITS_3DM[known][0])
    model.ApplicationName = "morphoGen"
    phase_layers: dict[int, int] = {}
    for (name, surface), color in zip(items, colors, strict=True):
        layer = r.Layer()
        layer.Name = name
        layer.Color = _color(color)
        layer.SetUserString("morphogen.body", name)
        index = _add_layer(model, layer)
        model.Objects.AddMesh(_mesh(r, surface), _attributes(r, index, name, **{
            "morphogen.body": name}))  # fmt: skip
        phase = _phase_of(name)
        if phase is not None:
            phase_layers.setdefault(phase, index)
    axis_layers: dict[int, int] = {}
    for axis in axes:
        if axis.phase not in axis_layers:
            layer = r.Layer()
            parent = phase_layers.get(axis.phase)
            if parent is not None:
                layer.Name = "axes"
                layer.ParentLayerId = model.Layers[parent].Id
                layer.Color = model.Layers[parent].Color
            else:
                layer.Name = f"axes, phase {axis.phase}"
                layer.Color = _color(COLORS[(len(axis_layers) + len(items)) % len(COLORS)])
            layer.SetUserString("morphogen.phase", str(axis.phase))
            axis_layers[axis.phase] = _add_layer(model, layer)
        att = _attributes(r, axis_layers[axis.phase], axis.name, **{
            "morphogen.radius": repr(axis.radius), "morphogen.phase": axis.phase,
            "morphogen.kind": axis.kind})  # fmt: skip
        p = axis.points
        if axis.kind == "sphere":
            model.Objects.AddSphere(r.Sphere(r.Point3d(*p[0]), axis.radius), att)
        elif axis.kind == "line" or len(p) == 2:
            model.Objects.AddCurve(r.LineCurve(r.Point3d(*p[0]), r.Point3d(*p[-1])), att)
        else:
            polyline = r.Polyline(len(p))
            for x, y, z in p.tolist():
                polyline.Add(x, y, z)
            model.Objects.AddPolyline(polyline, att)
    for key, value in (metadata or {}).items():
        text = value if isinstance(value, str) else json.dumps(value)
        _set_string(model, f"morphogen.{key}", text)
    path = Path(path)
    if not model.Write(str(path), int(version)):
        raise OSError(f"{path}: the 3DM file could not be written")
    return path


def _phase_of(name: str) -> int | None:
    """The phase of a body named ``phase k...`` or ``k ...`` (None otherwise)."""
    words = name.replace(",", " ").split()
    for k, word in enumerate(words):
        if word.isdigit() and (k == 0 or words[k - 1].lower() == "phase"):
            return int(word)
    return None


def micro_3dm(path, micro, *, grid=None, shape=None, voxel_size=None, phases=None,
              bodies: bool = True, axes: bool = True, unit: str | None = None,
              version: int = 7) -> Path:  # fmt: skip
    """A realization written as a 3DM file (:func:`write_3dm`): the bodies of ``phases``
    (by default every phase but 0, the matrix or the pores) on ``grid`` (or a grid of the
    domain of ``shape`` or ``voxel_size``; 96 voxels along its longest edge by default),
    named ``phase k (name)``, and the axes of its members (:func:`member_axes`); the model,
    the domain, the phases and morphoGen's version in the document's user text. ``unit``: by
    default that of the domain when Rhino has it, else millimetres."""
    from morphogen import __version__
    from morphogen.mesh.surface import phase_surfaces

    domain = micro.domain
    if grid is None:
        if shape is None and voxel_size is None:
            shape = 96
        grid = domain.grid(shape, voxel_size=voxel_size)
    names = dict(getattr(micro, "phase_names", None) or {})
    if not names and micro.model is not None:
        names = dict(micro.model.active_phases())
    chosen = [int(k) for k in (phases if phases is not None else
                               [p for p in micro.implicit_phases() if p != 0])]  # fmt: skip
    items = []
    if bodies and chosen:
        surfaces = phase_surfaces(micro, chosen, grid)
        for k in chosen:
            label = names.get(k)
            items.append((f"phase {k}" + (f" ({label})" if label else ""), surfaces[k]))
    members = member_axes(micro) if axes else []
    metadata = {
        "version": __version__,
        "domain": {
            "lower": np.asarray(domain.lower).tolist(),
            "lengths": np.asarray(domain.lengths).tolist(),
            "periodic": bool(domain.periodic),
        },
        "phases": {str(k): v for k, v in names.items()},
    }
    if micro.model is not None:
        metadata["model"] = micro.model.to_config()
    unit = unit or known_unit(unit_of(micro), UNITS_3DM) or "millimeter"
    return write_3dm(path, items, axes=members, unit=unit, metadata=metadata, version=version)


def _triangles(faces) -> np.ndarray:
    """Triangles of the faces of a Rhino mesh: ``(a, b, c, c)`` a triangle, ``(a, b, c,
    d)`` a quad split along ``a c``."""
    out = []
    for a, b, c, d in faces:
        out.append((a, b, c))
        if d != c:
            out.append((a, c, d))
    return np.asarray(out, dtype=np.int64).reshape(-1, 3)


def _rhino_meshes(r, geometry) -> list:
    """The meshes of a geometry of a 3DM file: a mesh, or the render meshes that Rhino
    saved with a polysurface or an extrusion (none when it saved none)."""
    if isinstance(geometry, r.Mesh):
        return [geometry]
    if isinstance(geometry, r.Extrusion):
        geometry = geometry.ToBrep(True)
    if isinstance(geometry, r.Brep):
        out = []
        for k in range(len(geometry.Faces)):
            mesh = geometry.Faces[k].GetMesh(r.MeshType.Any)
            if mesh is not None:
                out.append(mesh)
        return out
    return []


def read_3dm(path, *, layer: str | None = None, unit: str = "millimeter") -> SurfaceMesh:
    """The meshes of a 3DM file (of the layer named ``layer``, or every layer) as one
    triangle surface in ``unit`` (the coordinates converted from the file's unit), the
    coincident vertices merged; meshes, and the render meshes saved with polysurfaces and
    extrusions (see the module)."""
    from morphogen.mesh.distance import merged

    known = _known(unit)
    r = _rhino()
    model = r.File3dm.Read(str(path))
    if model is None:
        raise ValueError(f"{path}: not a 3DM file")
    names = {k: model.Layers[k].Name for k in range(len(model.Layers))}
    scale = _scale(r, model.Settings.ModelUnitSystem) / UNITS_3DM[known][1]
    vertices, faces, skipped = [], [], 0
    offset = 0
    for obj in model.Objects:
        if layer is not None and names.get(obj.Attributes.LayerIndex) != layer:
            continue
        meshes = _rhino_meshes(r, obj.Geometry)
        if not meshes and isinstance(obj.Geometry, (r.Brep, r.Extrusion)):
            skipped += 1
        for mesh in meshes:
            v = np.array(
                [[p.X, p.Y, p.Z] for p in (mesh.Vertices[i] for i in range(len(mesh.Vertices)))],
                dtype=float,
            )
            f = _triangles([mesh.Faces[i] for i in range(len(mesh.Faces))])
            vertices.append(v * scale)
            faces.append(f + offset)
            offset += len(v)
    if not faces:
        where = f" on the layer {layer!r}" if layer is not None else ""
        hint = (" (polysurfaces saved without their render meshes: mesh them in Rhino)"
                if skipped else "")  # fmt: skip
        raise ValueError(f"{path}: no mesh{where}{hint}")
    return merged(SurfaceMesh(np.concatenate(vertices), np.concatenate(faces)))


#: The millimetres of the other units of 3DM files, by their names in Rhino
_OTHER_UNITS = {"Nanometers": 1e-6, "Decimeters": 100.0, "Dekameters": 1e4, "Hectometers": 1e5,
                "Kilometers": 1e6, "Yards": 914.4, "Miles": 1609344.0, "Mils": 0.0254,
                "Microinches": 2.54e-5, "Angstroms": 1e-7}  # fmt: skip


def _scale(r, system) -> float:
    """The millimetres of the unit of a 3DM file (1 for a file without units)."""
    table = {name: mm for name, mm in UNITS_3DM.values()} | _OTHER_UNITS
    return float(table.get(getattr(system, "name", ""), 1.0))


def read_3dm_axes(path) -> list[Axis]:
    """The axes of members written by :func:`write_3dm` (lines, polylines and spheres with
    their radius and phase in their user text)."""
    r = _rhino()
    model = r.File3dm.Read(str(path))
    out = []
    for obj in model.Objects:
        att = obj.Attributes
        kind = att.GetUserString("morphogen.kind")
        if not kind:
            continue
        radius = float(att.GetUserString("morphogen.radius"))
        phase = int(att.GetUserString("morphogen.phase"))
        g = obj.Geometry
        if kind == "sphere":
            surface = g if not isinstance(g, r.Brep) else g.Faces[0]
            centre = _sphere_centre(r, surface, radius)
            out.append(Axis("sphere", centre, radius, phase, att.Name))
        elif isinstance(g, r.PolylineCurve):
            pts = [[p.X, p.Y, p.Z] for p in (g.Point(i) for i in range(g.PointCount))]
            out.append(Axis(kind, pts, radius, phase, att.Name))
        else:
            a, b = g.PointAtStart, g.PointAtEnd
            out.append(Axis(kind, [[a.X, a.Y, a.Z], [b.X, b.Y, b.Z]], radius, phase, att.Name))
    return out


def _sphere_centre(r, surface, radius: float) -> np.ndarray:
    """The centre of a spherical surface: the mean of two antipodal points of its
    parameterization (its domain's corners at the poles; the equator's points)."""
    u0, u1 = surface.Domain(0).T0, surface.Domain(0).T1
    v0, v1 = surface.Domain(1).T0, surface.Domain(1).T1
    vm = 0.5 * (v0 + v1)
    a = surface.PointAt(u0, vm)
    b = surface.PointAt(0.5 * (u0 + u1), vm)
    p, q = np.array([a.X, a.Y, a.Z]), np.array([b.X, b.Y, b.Z])
    # two points of the equator half a turn apart
    centre = 0.5 * (p + q)
    if not math.isclose(float(np.linalg.norm(p - q)), 2.0 * radius, rel_tol=1e-6):
        c = surface.PointAt(0.25 * (3 * u0 + u1), vm)
        d = surface.PointAt(0.25 * (u0 + 3 * u1), vm)
        centre = 0.25 * (p + q + np.array([c.X, c.Y, c.Z]) + np.array([d.X, d.Y, d.Z]))
    return centre
