"""Files for additive manufacturing and CAD: 3MF packages (bodies of several materials,
the struts of lattices, slices and toolpaths; written, read back and checked), STEP solids,
and the parts of realizations written for printing (toolpaths as G-code:
:mod:`morphogen.io.gcode`).

**3MF** (3D Manufacturing Format). A 3MF document is a ZIP archive of XML parts (the Open
Packaging Conventions): the content types of the parts, the relationships of the package
(its start part, the 3D model ``/3D/3dmodel.model``) and, for toolpaths, one part per
layer. :func:`write_3mf` writes, in the units of the model (millimetres by default):

* bodies (closed :class:`~morphogen.mesh.surface.SurfaceMesh` surfaces, their triangles
  counter-clockwise seen from outside), each an object of the core specification (3MF
  Core 1.4.0) with a base material of its own (named as the body, of a display colour),
  so that a slicer prints each body with its own material; the vertices of identical
  coordinates merged and the triangles that then repeat a vertex left out;
* the struts of a lattice as a beam lattice (Beam Lattice extension 1.2.0): the segments
  of a union of spheres and segments (:class:`~morphogen.models.union.PrimitiveUnion`,
  with their periodic images in a periodic domain), their ends merged into shared
  vertices, round caps written ``sphere`` and flat ones ``butt``, the spheres larger than
  the struts at a node written as balls (namespace ``b2``, mode ``mixed``); a lattice
  whose struts leave the box of its domain is clipped by that box (``clippingmode
  inside``, the box an object of its own that no build item prints);
* slices (Slice extension 1.0.2): closed polygons per layer, counter-clockwise around the
  solid and clockwise around its holes (filled with the positive fill rule), referenced by
  the object of the first body;
* a toolpath (Toolpath extension 1.0, namespace of 2026/03, with the UUIDs of the
  Production extension 1.2): its profiles, one part per layer under
  ``/Toolpath/Layers/``, contours as ``loop`` segments, hatches as one ``hatch`` segment,
  the infill of extrusion as ``polyline`` segments, in integer toolpath units, on the
  build item of the first body.

Every package carries a mesh for each object, as the core specification requires: the
bodies given, the lattice, or the box of the slices (marked ``lowres``, which makes the
Slice extension required). Every object, build item and build has a UUID of the
Production extension (lowercase), required only with a toolpath. Numbers are written in
the English locale with nine significant digits (``format(x, ".9g")``), non-finite values
refused; UUIDs are random (version 4) unless a ``seed`` makes them reproducible. The XML
is written as text: the prefixes listed in ``requiredextensions`` must be those declared
on ``<model>``, which ``xml.etree.ElementTree`` renames.

:func:`read_3mf` reads such packages back (and the packages of the same extensions that
it can represent; it refuses the others with a message), :func:`read_3mf_bodies` their
bodies and materials, and :func:`check_3mf` lists what in a package breaks the rules that
no XML schema checks: content types and relationships of the parts, required extensions
declared, materials and meshes that are oriented 2-manifolds of positive volume, beams no
shorter than ``minlength``, closed slices, toolpath layers whose parts, profiles and points
are those of the model.

**STEP** (ISO 10303-21, the schema AUTOMOTIVE_DESIGN of AP214): each body a faceted
boundary representation (``FACETED_BREP``: a closed shell of planar faces bounded by
poly-loops) or a solid of planar faces, within the product structure that CAD programs
read (product, definition, shape representation in a context of length units).

**Parts.** :func:`write_part` writes the solid of a realization or of a voxel image as
STL or 3MF (its surface, or its struts as a beam lattice), checked and made printable for
a process on the way (:mod:`morphogen.analysis.printability`); :func:`morphogen.export`
calls it for ``.stl`` and ``.3mf``.

Sources: the specifications of the 3MF Consortium (github.com/3MFConsortium:
``spec_core``, ``spec_materials``, ``spec_beamlattice``, ``spec_slice``,
``spec_production``, ``spec_toolpath``), read on 1 December 2026. Where they are silent,
the choices of the reference library lib3mf are followed (an empty ``<triangles/>``
element in the meshes of lattice-only objects); the content type ``application/xml`` of
the toolpath layers is the writer's choice, the Toolpath extension defines none.
"""

from __future__ import annotations

import itertools
import math
import posixpath
import random
import re
import uuid
import warnings
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

import numpy as np

from morphogen.image import VoxelImage, _part_unit
from morphogen.mesh.surface import SurfaceMesh

# -- namespaces, content types, relationships ------------------------------------------

CORE = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
BEAM = "http://schemas.microsoft.com/3dmanufacturing/beamlattice/2017/02"
BALLS = "http://schemas.microsoft.com/3dmanufacturing/beamlattice/balls/2020/07"
SLICE = "http://schemas.microsoft.com/3dmanufacturing/slice/2015/07"
PRODUCTION = "http://schemas.microsoft.com/3dmanufacturing/production/2015/06"
TOOLPATH = "http://schemas.3mf.io/3dmanufacturing/toolpath/2026/03"
CONTENT_TYPES = "http://schemas.openxmlformats.org/package/2006/content-types"
RELATIONSHIPS = "http://schemas.openxmlformats.org/package/2006/relationships"
#: The prefixes of the extensions in the model parts written here.
PREFIXES = {"p": PRODUCTION, "b": BEAM, "b2": BALLS, "s": SLICE, "tp": TOOLPATH}
#: Content types of the model parts, of the relationships and of the toolpath layers.
MODEL_TYPE = "application/vnd.ms-package.3dmanufacturing-3dmodel+xml"
RELS_TYPE = "application/vnd.openxmlformats-package.relationships+xml"
LAYER_TYPE = "application/xml"
#: Relationship types: the start part (and the other model parts), a toolpath layer.
MODEL_REL = "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"
LAYER_REL = TOOLPATH + "/layer"
#: The root model part.
MODEL_PART = "/3D/3dmodel.model"
#: The units of 3MF and their lengths in metres.
UNITS = {"micron": 1e-6, "millimeter": 1e-3, "centimeter": 1e-2, "inch": 0.0254,
         "foot": 0.3048, "meter": 1.0}  # fmt: skip
#: The units of 3MF files (their symbols are read too: ``mm``...).
UNITS_3MF = tuple(UNITS)
#: The units of length of STEP files and their prefixes (SI_UNIT).
UNITS_STEP = {"millimeter": ".MILLI.", "meter": "$", "centimeter": ".CENTI.",
              "micron": ".MICRO."}  # fmt: skip
#: Display colours of the bodies, in turn (navy, red, green, gold, violet, grey).
COLORS = ("#1F4E79", "#D6604D", "#199E70", "#E0A526", "#7B5EA7", "#8C8C8C")
#: The names of metadata that need no namespace (Core 1.4.0, 3.4.1).
METADATA = ("Title", "Designer", "Description", "Copyright", "LicenseTerms", "Rating",
            "CreationDate", "ModificationDate", "Application")  # fmt: skip
#: The parameters of a toolpath profile (Toolpath 1.0) and their units.
PROFILE_PARAMETERS = {
    "laserpower": "W", "laserspeed": "mm/s", "jumpspeed": "mm/s", "laserfocus": "mm",
    "spotradius": "mm", "laserindex": "", "depositionspeed": "mm/s", "beadwidth": "mm",
    "beadheight": "mm", "prewaittime": "us", "postwaittime": "us",
}  # fmt: skip
#: The segments of planar toolpaths and their least numbers of points (hatch lines).
SEGMENT_POINTS = {"loop": 3, "polyline": 2, "hatch": 1}
#: The object types whose meshes are solids (oriented 2-manifolds).
SOLID_TYPES = ("model", "solidsupport")
#: The triangles of a box on its 8 corners (``x`` fastest, bottom face first), outward.
BOX_TRIANGLES = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                          [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4],
                          [3, 4, 7]])  # fmt: skip
_INT32 = (-(2**31), 2**31 - 1)
_P_UUID = f"{{{PRODUCTION}}}UUID"
_P_PATH = f"{{{PRODUCTION}}}path"
_UUID_P = re.compile(r"^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$")
_UUID_TP = re.compile(r"^[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$")
#: The namespaces of the extensions that :func:`read_3mf` reads.
_SUPPORTED = {BEAM, BALLS, SLICE, PRODUCTION, TOOLPATH}
#: The factors of the modifiers of the Toolpath extension (not read).
_FACTORS = {"e", "f", "g", "h", "e1", "e2", "f1", "f2", "g1", "g2", "h1", "h2"}


def _c(tag: str) -> str:
    return f"{{{CORE}}}{tag}"


def _b(tag: str) -> str:
    return f"{{{BEAM}}}{tag}"


def _s(tag: str) -> str:
    return f"{{{SLICE}}}{tag}"


def _tp(tag: str) -> str:
    return f"{{{TOOLPATH}}}{tag}"


# -- numbers and identifiers -------------------------------------------------------------


def _finite(values, what: str) -> np.ndarray:
    out = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{what}: non-finite values (NaN or infinite) cannot be written")
    return out


def _num(x) -> str:
    """A number of 3MF: nine significant digits, ``.`` as decimal separator."""
    x = float(x)
    if not math.isfinite(x):
        raise ValueError(f"3MF: non-finite number {x!r}")
    return format(x + 0.0, ".9g")


def _unit(unit: str) -> tuple[str, float]:
    """The name of a unit in 3MF and its length in metres."""
    from morphogen.printing.processes import length_unit

    metres = length_unit(unit)
    for name, value in UNITS.items():
        if math.isclose(metres, value, rel_tol=1e-12):
            return name, value
    raise ValueError(f"unit: 3MF knows {', '.join(UNITS)} (or their symbols), got {unit!r}")


class _Uuids:
    """Random UUIDs (version 4), lowercase as the Production extension requires; the same
    ones for the same ``seed``."""

    def __init__(self, seed=None) -> None:
        self.rng = None if seed is None else random.Random(seed)

    def __call__(self) -> str:
        if self.rng is None:
            return str(uuid.uuid4())
        return str(uuid.UUID(int=self.rng.getrandbits(128), version=4))


def _most_common(strings: list[str]) -> str:
    return Counter(strings).most_common(1)[0][0]


# -- the geometry to write -----------------------------------------------------------------


def _mesh_arrays(mesh) -> tuple[np.ndarray, np.ndarray]:
    """The vertices and triangles of a surface mesh as written: the vertices of identical
    coordinates merged (in the order they first appear), the triangles that then repeat a
    vertex left out, the vertices no triangle uses dropped."""
    vertices = _finite(getattr(mesh, "vertices", None), "mesh vertices").reshape(-1, 3) + 0.0
    faces = np.asarray(getattr(mesh, "faces", None)).reshape(-1, 3)
    if faces.dtype.kind not in "iu":
        raise ValueError("mesh: the triangles must be indices of vertices (integers)")
    faces = faces.astype(np.int64)
    if faces.size and (faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("mesh: a triangle refers to a vertex that does not exist")
    if len(vertices):
        unique, first, inverse = np.unique(vertices, axis=0, return_index=True,
                                           return_inverse=True)  # fmt: skip
        order = np.argsort(first)
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        vertices = unique[order]
        faces = rank[np.asarray(inverse).reshape(-1)][faces]
    keep = ((faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2])
            & (faces[:, 0] != faces[:, 2]))  # fmt: skip
    faces = faces[keep]
    if len(faces) < 4:
        raise ValueError(
            f"mesh: an object of type model needs at least 4 triangles, {len(faces)} left "
            "once the degenerate ones are dropped"
        )
    used = np.zeros(len(vertices), dtype=bool)
    used[faces] = True
    if not used.all():
        vertices, faces = vertices[used], (np.cumsum(used) - 1)[faces]
    return vertices, faces


def _box(lower, upper) -> tuple[np.ndarray, np.ndarray]:
    """The closed mesh of a box (8 vertices, 12 outward triangles)."""
    lo, hi = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if not np.all(hi > lo):
        raise ValueError("box: its extent is zero along an axis")
    corners = np.array([[lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]],
                        [lo[0], hi[1], lo[2]], [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]],
                        [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]]])  # fmt: skip
    return corners, BOX_TRIANGLES.copy()


def _merged(points: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """The points merged where closer than ``tol``: the index of each point among the
    merged ones (numbered in the order they first appear) and the merged points (the first
    of each group)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    n = len(points)
    pairs = cKDTree(points).query_pairs(tol, output_type="ndarray")
    if len(pairs):
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
        labels = connected_components(graph, directed=False)[1]
    else:
        labels = np.arange(n)
    _, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return rank[np.asarray(inverse).reshape(-1)], points[first[order]]


def _lattice(beams) -> dict:
    """The beam lattice of a union of spheres and segments, or of a mapping ``{"vertices",
    "beams", "radii", "balls", "cap", "clip"}``: its vertices, beams (pairs of vertices),
    radii at both ends, cap, balls ``{vertex: radius}`` and clipping box (or None)."""
    if isinstance(beams, Mapping):
        return _lattice_mapping(beams)
    if not (hasattr(beams, "segments") and hasattr(beams, "domain")):
        raise TypeError("beams: a union of spheres and segments (PrimitiveUnion) or a mapping")
    from scipy.spatial import cKDTree

    from morphogen.primitives import with_periodic_images

    domain, segments, spheres = beams.domain, beams.segments, getattr(beams, "spheres", None)
    has_spheres = spheres is not None and len(spheres) > 0
    if not len(segments):
        raise ValueError("beams: the union has no segments (a beam lattice is made of struts)")
    lower, upper = domain.lower, domain.upper
    if domain.periodic:
        segments = with_periodic_images(segments, domain, 0.0)
        if has_spheres:
            spheres = with_periodic_images(spheres, domain, 0.0)

    def meeting(prims):
        lo, hi = prims.bounds()
        return np.all((hi > lower) & (lo < upper), axis=1)

    segments = segments.subset(meeting(segments))
    if has_spheres:
        spheres = spheres.subset(meeting(spheres))
        has_spheres = len(spheres) > 0
    if not len(segments):
        raise ValueError("beams: no segment of the union meets the box of its domain")
    start, end = _finite(segments.start, "beams"), _finite(segments.end, "beams")
    radii = _finite(segments.radii, "beam radii")
    if np.any(radii <= 0):
        raise ValueError("beams: the radii of the segments must be positive")
    tol = 1e-4 * float(radii.min())
    index, vertices = _merged(np.concatenate([start, end]), tol)
    pairs = np.column_stack([index[: len(radii)], index[len(radii) :]])
    # segments reduced to a point: spheres of their radius (round caps), or nothing
    point = pairs[:, 0] == pairs[:, 1]
    centres = [np.asarray(spheres.centers, dtype=float)] if has_spheres else []
    sizes = [np.asarray(spheres.radii, dtype=float)] if has_spheres else []
    if point.any() and segments.round_caps:
        centres.append(vertices[pairs[point, 0]])
        sizes.append(radii[point])
    pairs, radii = pairs[~point], radii[~point]
    if not len(pairs):
        raise ValueError("beams: every segment of the union is shorter than the tolerance")
    # the same strut twice (periodic images, duplicates): the thickest one, in place
    key = np.sort(pairs, axis=1)
    order = np.lexsort((-radii, key[:, 1], key[:, 0]))
    _, first = np.unique(key[order], axis=0, return_index=True)
    kept = np.sort(order[first])
    pairs, radii = pairs[kept], radii[kept]
    balls: dict[int, float] = {}
    if centres:
        centres_all = _finite(np.concatenate(centres), "spheres")
        sizes_all = _finite(np.concatenate(sizes), "sphere radii")
        dist, nearest = cKDTree(vertices).query(centres_all)
        away = int((dist > tol).sum())
        if away:
            raise ValueError(
                f"beams: {away} spheres of the union lie away from the ends of its segments; "
                "a beam lattice holds balls at the ends of beams only (write the surface mesh "
                "of the union instead)"
            )
        thickest = np.zeros(len(vertices))
        np.maximum.at(thickest, pairs[:, 0], radii)
        np.maximum.at(thickest, pairs[:, 1], radii)
        for v, r in zip(nearest.tolist(), sizes_all.tolist(), strict=True):
            if r <= 0 or (segments.round_caps and r <= thickest[v] * (1 + 1e-12)):
                continue  # nothing, or inside the round cap of a strut
            balls[v] = max(r, balls.get(v, 0.0))
    reach_lo = np.minimum(start, end) - segments.radii[:, None]
    reach_hi = np.maximum(start, end) + segments.radii[:, None]
    if has_spheres:
        lo, hi = spheres.bounds()
        reach_lo, reach_hi = np.vstack([reach_lo, lo]), np.vstack([reach_hi, hi])
    clip = None
    if np.any(reach_lo < lower - tol) or np.any(reach_hi > upper + tol):
        clip = (np.asarray(lower, dtype=float), np.asarray(upper, dtype=float))
    cap = "sphere" if segments.round_caps else "butt"
    return {"vertices": vertices, "beams": pairs, "radii": np.column_stack([radii, radii]),
            "cap": cap, "balls": balls, "clip": clip}  # fmt: skip


def _lattice_mapping(data: Mapping) -> dict:
    unknown = sorted(set(data) - {"vertices", "beams", "radii", "balls", "cap", "clip"})
    if unknown:
        raise ValueError(f"beams: unknown keys {unknown}")
    vertices = _finite(data["vertices"], "beam vertices").reshape(-1, 3)
    pairs = np.asarray(data["beams"]).reshape(-1, 2)
    if pairs.dtype.kind not in "iu":
        raise ValueError("beams: the beams must be pairs of vertex indices (integers)")
    pairs = pairs.astype(np.int64)
    if not len(pairs):
        raise ValueError("beams: no beam")
    if pairs.min() < 0 or pairs.max() >= len(vertices):
        raise ValueError("beams: a beam refers to a vertex that does not exist")
    if np.any(pairs[:, 0] == pairs[:, 1]):
        raise ValueError("beams: a beam joins a vertex to itself")
    radii = _finite(data.get("radii", 1.0), "beam radii")
    if radii.ndim == 0:
        radii = np.full((len(pairs), 2), float(radii))
    elif radii.shape == (len(pairs),):
        radii = np.column_stack([radii, radii])
    elif radii.shape != (len(pairs), 2):
        raise ValueError("beams: radii is a number, one per beam, or two per beam (its ends)")
    if np.any(radii <= 0):
        raise ValueError("beams: the radii must be positive")
    cap = str(data.get("cap", "sphere"))
    if cap not in ("sphere", "hemisphere", "butt"):
        raise ValueError(f"beams: cap is sphere, hemisphere or butt, got {cap!r}")
    ends = set(pairs.ravel().tolist())
    balls = {}
    for v, r in dict(data.get("balls") or {}).items():
        v, r = int(v), float(r)
        if v not in ends:
            raise ValueError(f"beams: ball at vertex {v}, which ends no beam")
        if not (math.isfinite(r) and r > 0):
            raise ValueError(f"beams: the radius of the ball at vertex {v} must be positive")
        balls[v] = r
    clip = data.get("clip")
    if clip is not None:
        lo, hi = _finite(clip[0], "clip"), _finite(clip[1], "clip")
        if lo.shape != (3,) or hi.shape != (3,) or not np.all(hi > lo):
            raise ValueError("beams: clip is a box, (lower, upper) corners")
        clip = (lo, hi)
    return {"vertices": vertices, "beams": pairs, "radii": radii, "cap": cap, "balls": balls,
            "clip": clip}  # fmt: skip


def _slices(slices) -> tuple[float, list[tuple[float, list[np.ndarray]]]]:
    """The bottom and the layers ``(ztop, polygons)`` of a stack of slices; each polygon
    without its closing point and its repeated points, those of fewer than three points
    left out."""
    if isinstance(slices, Mapping):
        unknown = sorted(set(slices) - {"zbottom", "slices"})
        if unknown:
            raise ValueError(f"slices: unknown keys {unknown}")
        zbottom, layers = float(slices.get("zbottom", 0.0)), slices["slices"]
    else:
        zbottom, layers = 0.0, slices
    out = []
    last = zbottom
    for k, (ztop, polygons) in enumerate(layers):
        ztop = float(ztop)
        if not math.isfinite(ztop) or ztop <= last:
            raise ValueError(
                f"slices: slice {k}: ztop {ztop!r} must exceed the ztop below (or the bottom "
                f"of the stack, z = {zbottom:g} unless given)"
            )
        last = ztop
        clean = [_open_ring(_finite(p, f"slices: slice {k}").reshape(-1, 2)) for p in polygons]
        out.append((ztop, [p for p in clean if len(p) >= 3]))
    if not out:
        raise ValueError("slices: no slice")
    return zbottom, out


def _open_ring(p: np.ndarray) -> np.ndarray:
    """A closed polygon without its repeated points (consecutive ones, and the last one
    when it repeats the first)."""
    if len(p) < 2:
        return p
    keep = np.any(p != np.roll(p, -1, axis=0), axis=1)
    return p[keep] if keep.any() else p[:1]


def _bounds(points: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray] | None:
    points = [p for p in points if len(p)]
    if not points:
        return None
    allp = np.concatenate(points)
    return allp.min(axis=0), allp.max(axis=0)


# -- toolpaths -----------------------------------------------------------------------------


def _profile_values(name: str, params: Mapping) -> dict[str, str]:
    out = {}
    for key, value in dict(params).items():
        if key not in PROFILE_PARAMETERS:
            raise ValueError(
                f"toolpath profile {name!r}: unknown parameter {key!r}; the parameters are "
                f"{', '.join(PROFILE_PARAMETERS)}"
            )
        if key == "laserindex":
            if isinstance(value, bool) or int(value) != value or int(value) < 0:
                raise ValueError(f"toolpath profile {name!r}: laserindex is an integer >= 0")
            out[key] = str(int(value))
            continue
        v = float(value)
        if not math.isfinite(v):
            raise ValueError(f"toolpath profile {name!r}: {key} must be finite")
        if key == "laserpower" and v < 0:
            raise ValueError(f"toolpath profile {name!r}: laserpower must not be negative")
        if key not in ("laserpower", "laserfocus") and v <= 0:
            raise ValueError(f"toolpath profile {name!r}: {key} must be positive")
        out[key] = _num(v)
    return out


def _unitfactor(layer: float, metres: float) -> float:
    """One toolpath unit in model units: the power of ten at most a micrometre and a
    hundredth of the layer."""
    target = min(1e-6 / metres, layer / 100.0)
    return 10.0 ** math.floor(math.log10(target) + 1e-9)


def _integers(points, factor: float, what: str) -> np.ndarray:
    out = np.rint(np.asarray(points, dtype=float) * factor)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{what}: non-finite coordinates")
    if out.size and (out.min() < _INT32[0] or out.max() > _INT32[1]):
        raise ValueError(
            f"{what}: coordinates beyond the 32-bit integers of the Toolpath extension (the "
            "part is too large for its toolpath unit)"
        )
    return out.astype(np.int64)


def _toolpath(tp, metres: float) -> dict:
    """The toolpath in integer toolpath units: its unit factor, profiles, bottom and layers
    (the segments of each), and the factor from its unit to the unit written."""
    from morphogen.printing.processes import length_unit

    factor = length_unit(tp.unit) / metres
    layer = float(tp.layer) * factor
    if not (math.isfinite(layer) and layer > 0):
        raise ValueError("toolpath: the layer thickness must be positive")
    unitfactor = _unitfactor(layer, metres)
    scale = factor / unitfactor
    profiles = {}
    for name, params in dict(tp.profiles).items():
        if not str(name):
            raise ValueError("toolpath: a profile needs a name")
        profiles[str(name)] = _profile_values(str(name), params or {})
    layers = list(tp.layers)
    zbottom = float(getattr(tp, "zbottom", layers[0].ztop - tp.layer if layers else 0.0))
    last = zb = round(zbottom * scale)
    if zb < 0:
        raise ValueError("toolpath: the bottom of the first layer lies below z = 0")
    out_layers = []
    for k, lay in enumerate(layers):
        ztop = round(float(lay.ztop) * scale)
        if ztop < last:
            raise ValueError(f"toolpath: layer {k} lies below the layer before it")
        last = ztop
        segments = []
        what = f"toolpath layer {k}"
        jobs = [("loop", lay.contour_profile, lay.contours),
                ("hatch", lay.hatch_profile, [lay.hatches]),
                ("polyline", lay.polyline_profile, lay.polylines)]  # fmt: skip
        for kind, profile, items in jobs:
            for item in items:
                pts = np.asarray(item, dtype=float)
                if not pts.size:
                    continue
                if kind == "hatch":
                    ints = _integers(pts.reshape(-1, 4), scale, what)
                    ints = ints[np.any(ints[:, :2] != ints[:, 2:], axis=1)]
                elif kind == "loop":
                    ints = _open_ring(_integers(pts.reshape(-1, 2), scale, what))
                else:
                    ints = _integers(pts.reshape(-1, 2), scale, what)
                    keep = np.r_[True, np.any(ints[1:] != ints[:-1], axis=1)]
                    ints = ints[keep]
                if len(ints) < SEGMENT_POINTS[kind]:
                    continue
                if profile not in profiles:
                    raise ValueError(
                        f"{what}: profile {profile!r} of its {kind} segments is not among the "
                        f"profiles of the toolpath ({', '.join(profiles) or 'none'})"
                    )
                segments.append((kind, str(profile), ints))
        out_layers.append((ztop, segments))
    return {"unitfactor": unitfactor, "zbottom": zb, "profiles": profiles,
            "layers": out_layers, "factor": factor}  # fmt: skip


def _toolpath_points(tp) -> list[np.ndarray]:
    out = []
    for lay in tp.layers:
        out += [np.asarray(c, dtype=float).reshape(-1, 2) for c in lay.contours]
        out += [np.asarray(c, dtype=float).reshape(-1, 2) for c in lay.polylines]
        out.append(np.asarray(lay.hatches, dtype=float).reshape(-1, 2))
    return out


# -- XML ---------------------------------------------------------------------------------


def _mesh_xml(vertices: np.ndarray, triangles: np.ndarray | None, extra: str = "") -> str:
    """The ``<mesh>`` of an object: its vertices, its triangles (an empty element when
    None: a lattice-only object) and the elements of extensions after them."""
    v = _finite(vertices, "mesh vertices") + 0.0
    out = ["   <mesh>\n    <vertices>\n"]
    out.append("".join(f'     <vertex x="{x:.9g}" y="{y:.9g}" z="{z:.9g}"/>\n'
                       for x, y, z in v.tolist()))  # fmt: skip
    out.append("    </vertices>\n")
    if triangles is None or not len(triangles):
        out.append("    <triangles/>\n")
    else:
        out.append("    <triangles>\n")
        out.append("".join(f'     <triangle v1="{a}" v2="{b}" v3="{c}"/>\n'
                           for a, b, c in np.asarray(triangles).tolist()))  # fmt: skip
        out.append("    </triangles>\n")
    out.append(extra)
    out.append("   </mesh>\n")
    return "".join(out)


def _lattice_xml(lat: dict, clip_id: int | None) -> str:
    vertices, pairs, radii = lat["vertices"], lat["beams"], lat["radii"]
    lengths = np.linalg.norm(vertices[pairs[:, 0]] - vertices[pairs[:, 1]], axis=1)
    if np.any(lengths <= 0):
        raise ValueError("beams: a beam joins two vertices at the same place")
    r1 = [_num(r) for r in radii[:, 0].tolist()]
    r2 = [_num(r) for r in radii[:, 1].tolist()]
    default = _most_common(r1)
    attrs = (f'radius="{default}" minlength="{_num(1e-3 * float(lengths.min()))}" '
             f'cap="{lat["cap"]}"')  # fmt: skip
    if clip_id is not None:
        attrs += f' clippingmode="inside" clippingmesh="{clip_id}"'
    balls = lat["balls"]
    ball_r = [_num(r) for r in balls.values()]
    if balls:
        ball_default = _most_common(ball_r)
        attrs += f' b2:ballmode="mixed" b2:ballradius="{ball_default}"'
    out = [f"    <b:beamlattice {attrs}>\n     <b:beams>\n"]
    for (a, b), s1, s2 in zip(pairs.tolist(), r1, r2, strict=True):
        if s2 != s1:
            out.append(f'      <b:beam v1="{a}" v2="{b}" r1="{s1}" r2="{s2}"/>\n')
        elif s1 != default:
            out.append(f'      <b:beam v1="{a}" v2="{b}" r1="{s1}"/>\n')
        else:
            out.append(f'      <b:beam v1="{a}" v2="{b}"/>\n')
    out.append("     </b:beams>\n")
    if balls:
        out.append("     <b2:balls>\n")
        for v, r in zip(balls, ball_r, strict=True):
            size = "" if r == ball_default else f' r="{r}"'
            out.append(f'      <b2:ball vindex="{v}"{size}/>\n')
        out.append("     </b2:balls>\n")
    out.append("    </b:beamlattice>\n")
    return "".join(out)


def _slicestack_xml(stack_id: int, zbottom: float, layers) -> str:
    out = [f'  <s:slicestack id="{stack_id}" zbottom="{_num(zbottom)}">\n']
    for ztop, polygons in layers:
        if not polygons:
            out.append(f'   <s:slice ztop="{_num(ztop)}"/>\n')
            continue
        out.append(f'   <s:slice ztop="{_num(ztop)}">\n    <s:vertices>\n')
        out.append("".join(f'     <s:vertex x="{x:.9g}" y="{y:.9g}"/>\n'
                           for x, y in (np.concatenate(polygons) + 0.0).tolist()))  # fmt: skip
        out.append("    </s:vertices>\n")
        start = 0
        for p in polygons:
            out.append(f'    <s:polygon startv="{start}">\n')
            out.append("".join(f'     <s:segment v2="{i}"/>\n'
                               for i in [*range(start + 1, start + len(p)), start]))  # fmt: skip
            out.append("    </s:polygon>\n")
            start += len(p)
        out.append("   </s:slice>\n")
    out.append("  </s:slicestack>\n")
    return "".join(out)


def _layer_xml(part_uuid: str, profile_uuids: dict[str, str], segments) -> str:
    out = ['<?xml version="1.0" encoding="UTF-8"?>\n', f'<layer xmlns="{TOOLPATH}">\n']
    if segments:
        used = list(dict.fromkeys(profile for _, profile, _ in segments))
        ids = {name: i + 1 for i, name in enumerate(used)}
        out.append(f' <parts>\n  <part id="1" uuid="{part_uuid}"/>\n </parts>\n <profiles>\n')
        out += [f'  <profile id="{ids[name]}" uuid="{profile_uuids[name]}"/>\n' for name in used]
        out.append(" </profiles>\n <segments>\n")
        for kind, profile, ints in segments:
            out.append(f'  <segment type="{kind}" profileid="{ids[profile]}" partid="1">\n')
            if kind == "hatch":
                out.append("".join(f'   <hatch x1="{a}" y1="{b}" x2="{c}" y2="{d}"/>\n'
                                   for a, b, c, d in ints.tolist()))  # fmt: skip
            else:
                out.append("".join(f'   <point x="{x}" y="{y}"/>\n' for x, y in ints.tolist()))
            out.append("  </segment>\n")
        out.append(" </segments>\n")
    out.append("</layer>\n")
    return "".join(out)


def _rels_xml(rels: list[tuple[str, str, str]]) -> str:
    out = ['<?xml version="1.0" encoding="UTF-8"?>\n',
           f'<Relationships xmlns="{RELATIONSHIPS}">\n']  # fmt: skip
    out += [f'  <Relationship Id="{i}" Target="{t}" Type="{ty}"/>\n' for i, t, ty in rels]
    out.append("</Relationships>\n")
    return "".join(out)


def _content_types_xml(layers: bool) -> str:
    out = ['<?xml version="1.0" encoding="UTF-8"?>\n', f'<Types xmlns="{CONTENT_TYPES}">\n',
           f'  <Default Extension="rels" ContentType="{RELS_TYPE}"/>\n',
           f'  <Default Extension="model" ContentType="{MODEL_TYPE}"/>\n']  # fmt: skip
    if layers:
        out.append(f'  <Default Extension="xml" ContentType="{LAYER_TYPE}"/>\n')
    out.append("</Types>\n")
    return "".join(out)


# -- writing -----------------------------------------------------------------------------


def write_3mf(
    path,
    bodies=None,
    *,
    beams=None,
    slices=None,
    toolpath=None,
    unit: str = "millimeter",
    colors=None,
    title: str | None = None,
    metadata: Mapping | None = None,
    seed=None,
) -> Path:
    """A 3MF package of a part: its bodies, its struts, its slices, its toolpath.

    Parameters
    ----------
    bodies
        Closed surfaces (:class:`~morphogen.mesh.surface.SurfaceMesh`, triangles
        counter-clockwise seen from outside): one surface, a list of surfaces or of
        ``(name, surface)`` pairs, or a mapping of names to surfaces. Each an object of
        type model with a base material of its own, named as the body, its display colour
        from ``colors`` (``#RRGGBB``; :data:`COLORS` in turn by default); at least 4
        triangles once the vertices of identical coordinates are merged and the triangles
        that repeat a vertex dropped.
    beams
        A beam lattice: a :class:`~morphogen.models.union.PrimitiveUnion` (its segments
        with their radii, ``sphere`` caps if they are round, ``butt`` otherwise; their
        ends closer than 1e-4 of the least radius merged; its spheres larger than the
        struts at a node as balls; clipped by the box of its domain when struts leave it),
        or a mapping ``{"vertices": (n, 3), "beams": (m, 2) indices, "radii": a number,
        (m,) or (m, 2) for the two ends, "balls": {vertex: radius}, "cap": "sphere",
        "hemisphere" or "butt", "clip": (lower, upper) box}`` (only the first two
        required). A lattice-only object: its mesh has an empty ``<triangles/>`` element,
        as lib3mf writes it (the Beam Lattice specification omits the element in its
        example; both are valid). ``minlength`` is a thousandth of the shortest beam.
    slices
        A stack of layers ``[(ztop, polygons), ...]``, each polygon a closed ``(k, 2)``
        array (outer contours counter-clockwise, holes clockwise), the stack starting at z
        = 0; or ``{"zbottom": z, "slices": [...]}``. Written as a slice stack of the
        object of the first body (``fullres``; the Slice extension recommended), or of
        the lattice, or of the box of the slices (``lowres``: the Slice extension
        required).
    toolpath
        A :class:`~morphogen.printing.toolpaths.Toolpath` (or an object with its
        attributes: ``unit``, ``layer``, ``layers``, ``profiles``), written with the
        Toolpath extension 1.0: one layer part per layer, its segments on the build item
        of the part (the first body, else the lattice, else the box of the slices; without
        bodies, lattice or slices, the slices are the outer contours of the toolpath,
        :meth:`~morphogen.printing.toolpaths.Toolpath.to_slices`). One toolpath unit is the
        power of ten of the model unit at most a micrometre and a hundredth of the layer;
        the coordinates must fit 32-bit integers.
    unit
        The unit of the coordinates: a unit of 3MF (micron, millimeter, centimeter,
        inch, foot, meter) or its symbol (``"mm"``...). A toolpath of another unit is
        converted.
    colors
        The display colours of the bodies (``#RRGGBB`` or ``#RRGGBBAA``).
    title, metadata
        The title of the package and other metadata of the core specification (Designer,
        Description, Copyright, LicenseTerms, Rating, CreationDate, ModificationDate,
        Application, by default ``morphoGen <version>``).
    seed
        A seed for reproducible UUIDs (random ones otherwise).

    Returns
    -------
    pathlib.Path
        The path of the package.
    """
    from morphogen._version import __version__

    if bodies is None and beams is None and slices is None and toolpath is None:
        raise ValueError("write_3mf: nothing to write (give bodies, beams, slices or a toolpath)")
    path = Path(path)
    unit_name, metres = _unit(unit)
    uuids = _Uuids(seed)
    meta = {} if title is None else {"Title": str(title)}
    for key, value in dict(metadata or {}).items():
        if key not in METADATA:
            raise ValueError(
                f"metadata: {key!r} is not a name of the core specification ({', '.join(METADATA)})"
            )
        meta[key] = str(value)
    meta.setdefault("Application", f"morphoGen {__version__}")

    items = _bodies(bodies) if bodies is not None else []
    meshes = [(name, _mesh_arrays(surface)) for name, surface in items]
    colors = (list(colors) if colors is not None
              else [COLORS[k % len(COLORS)] for k in range(len(items))])  # fmt: skip
    if len(colors) < len(items):
        raise ValueError(f"colors: {len(colors)} for {len(items)} bodies")
    lat = _lattice(beams) if beams is not None else None
    tp = _toolpath(toolpath, metres) if toolpath is not None else None
    if tp is not None and not any(segments for _, segments in tp["layers"]):
        raise ValueError("toolpath: no layer has a segment to write")
    stack = None
    if slices is not None:
        stack = _slices(slices)
    elif tp is not None and not meshes and beams is None:
        f = tp["factor"]
        stack_layers = (toolpath.to_slices() if hasattr(toolpath, "to_slices")
                        else [(lay.ztop, lay.contours) for lay in toolpath.layers])  # fmt: skip
        stack = _slices({"zbottom": tp["zbottom"] * tp["unitfactor"],
                         "slices": [(z * f, [np.asarray(p, dtype=float) * f for p in polygons])
                                    for z, polygons in stack_layers]})  # fmt: skip

    ids = itertools.count(1)
    resources, objects, items = [], [], []
    stack_id = next(ids) if stack is not None else None
    tp_id = next(ids) if tp is not None else None
    material_id = next(ids) if meshes else None
    lowres = stack is not None and not meshes and lat is None
    if stack is not None:
        resources.append(_slicestack_xml(stack_id, *stack))
    if meshes:
        bases = []
        for (name, _), color in zip(meshes, colors, strict=False):
            bases.append(f"   <base name={quoteattr(name)} displaycolor="
                         f'"{_display_color(color)}"/>\n')  # fmt: skip
        resources.append(f'  <basematerials id="{material_id}">\n{"".join(bases)}'
                         "  </basematerials>\n")  # fmt: skip

    def add_object(name, mesh_xml, sliced=False, resolution="fullres", printed=True,
                   material=None):  # fmt: skip
        object_id = next(ids)
        attrs = f'id="{object_id}" type="model" name={quoteattr(name)} p:UUID="{uuids()}"'
        if material is not None:
            attrs += f' pid="{material_id}" pindex="{material}"'
        if sliced:
            attrs += f' s:slicestackid="{stack_id}" s:meshresolution="{resolution}"'
        objects.append(f"  <object {attrs}>\n{mesh_xml}  </object>\n")
        if printed:
            items.append(object_id)
        return object_id

    for k, (name, data) in enumerate(meshes):
        add_object(name, _mesh_xml(*data), sliced=stack is not None and k == 0, material=k)
    if lat is not None:
        clip_id = None
        if lat["clip"] is not None:
            clip_id = add_object("clipping box", _mesh_xml(*_box(*lat["clip"])), printed=False)
        lattice_xml = _mesh_xml(lat["vertices"], None, _lattice_xml(lat, clip_id))
        add_object("lattice", lattice_xml, sliced=stack is not None and not meshes)
    if lowres:
        points = [p for _, polygons in stack[1] for p in polygons]
        if tp is not None:
            points += [p * tp["factor"] for p in _toolpath_points(toolpath)]
        bounds = _bounds(points)
        if bounds is None:
            raise ValueError("slices: no polygon in any slice (nothing bounds the part)")
        lo, hi = np.append(bounds[0], stack[0]), np.append(bounds[1], stack[1][-1][0])
        add_object("slice box", _mesh_xml(*_box(lo, hi)), sliced=True, resolution="lowres")

    item_uuids = [uuids() for _ in items]
    layer_parts, layer_rels = [], []
    if tp is not None:
        profile_uuids = {name: uuids() for name in tp["profiles"]}
        out = [f'  <tp:toolpathresource id="{tp_id}" uuid="{uuids()}" '
               f'unitfactor="{_num(tp["unitfactor"])}" toolpathtype="planar">\n']  # fmt: skip
        if tp["profiles"]:
            out.append("   <tp:toolpathprofiles>\n")
            for name, params in tp["profiles"].items():
                values = "".join(f' {k}="{v}"' for k, v in params.items())
                out.append(f'    <tp:toolpathprofile uuid="{profile_uuids[name]}" '
                           f"name={quoteattr(name)}{values}/>\n")  # fmt: skip
            out.append("   </tp:toolpathprofiles>\n")
        out.append(f'   <tp:toolpathlayers zbottom="{tp["zbottom"]}">\n')
        for k, (ztop, segments) in enumerate(tp["layers"], start=1):
            part = f"/Toolpath/Layers/layer{k:05d}.xml"
            out.append(f'    <tp:toolpathlayer ztop="{ztop}" path="{part}"/>\n')
            layer_parts.append((part, _layer_xml(item_uuids[0], profile_uuids, segments)))
            layer_rels.append((f"tplayer{k}", part, LAYER_REL))
        out.append("   </tp:toolpathlayers>\n  </tp:toolpathresource>\n")
        resources.append("".join(out))

    declared, required, recommended = ["p"], [], []
    if lat is not None:
        declared.append("b")
        required.append("b")
        if lat["balls"]:
            declared.append("b2")
            required.append("b2")
    if stack is not None:
        declared.append("s")
        (required if lowres else recommended).append("s")
    if tp is not None:
        declared.append("tp")
        required = ["p", *required, "tp"]
    head = [f'unit="{unit_name}"', 'xml:lang="en-US"', f'xmlns="{CORE}"']
    head += [f'xmlns:{p}="{PREFIXES[p]}"' for p in declared]
    if required:
        head.append(f'requiredextensions="{" ".join(required)}"')
    if recommended:
        head.append(f'recommendedextensions="{" ".join(recommended)}"')
    model = ['<?xml version="1.0" encoding="UTF-8"?>\n', "<model " + " ".join(head) + ">\n"]
    model += [f" <metadata name={quoteattr(k)}>{escape(v)}</metadata>\n" for k, v in meta.items()]
    model += [" <resources>\n", *resources, *objects, " </resources>\n"]
    build = f' <build p:UUID="{uuids()}"'
    if tp is not None:
        build += f' tp:toolpathid="{tp_id}"'
    model.append(build + ">\n")
    model += [f'  <item objectid="{o}" p:UUID="{u}"/>\n'
              for o, u in zip(items, item_uuids, strict=True)]  # fmt: skip
    model.append(" </build>\n</model>\n")

    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", _content_types_xml(bool(layer_parts)))
        z.writestr("_rels/.rels", _rels_xml([("rel0", MODEL_PART, MODEL_REL)]))
        z.writestr(MODEL_PART.lstrip("/"), "".join(model))
        if layer_rels:
            z.writestr("3D/_rels/3dmodel.model.rels", _rels_xml(layer_rels))
        for part, text in layer_parts:
            z.writestr(part.lstrip("/"), text)
    return path


# -- reading -----------------------------------------------------------------------------


def _xml(data: bytes, name: str):
    """The root element of an XML part and the namespaces declared on it (prefix: URI)."""
    if b"<!DOCTYPE" in data:
        raise ValueError(f"{name}: a document type declaration (DTD), which 3MF does not allow")
    namespaces = {}
    pull = ET.XMLPullParser(events=("start-ns", "start"))
    try:
        started = False
        for i in range(0, max(len(data), 1), 1 << 16):
            pull.feed(data[i : i + (1 << 16)])
            for event, item in pull.read_events():
                if event == "start":
                    started = True
                    break
                namespaces[item[0]] = item[1]
            if started:
                break
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise ValueError(f"{name}: not well-formed XML ({exc})") from None
    return root, namespaces


def _local(key: str) -> str:
    return key.rsplit("}", 1)[-1]


def _int(el, key: str, where: str, default=None) -> int:
    value = el.get(key)
    if value is None:
        if default is None:
            raise ValueError(f"{where}: missing attribute {_local(key)}")
        return default
    try:
        return int(value)
    except ValueError:
        raise ValueError(f"{where}: {_local(key)}={value!r} is not an integer") from None


def _float(el, key: str, where: str, default=None) -> float:
    value = el.get(key)
    if value is None:
        if default is None:
            raise ValueError(f"{where}: missing attribute {_local(key)}")
        return float(default)
    try:
        out = float(value)
    except ValueError:
        raise ValueError(f"{where}: {_local(key)}={value!r} is not a number") from None
    if not math.isfinite(out):
        raise ValueError(f"{where}: {_local(key)}={value!r} is not a finite number")
    return out


def _optional(el, key: str, where: str, kind=int):
    if el.get(key) is None:
        return None
    return _int(el, key, where) if kind is int else _float(el, key, where)


def _array(rows: list, dtype, width: int, where: str) -> np.ndarray:
    if not rows:
        return np.empty((0, width), dtype=dtype)
    if any(v is None for row in rows for v in row):
        raise ValueError(f"{where}: an element lacks one of its coordinates or indices")
    try:
        out = np.array(rows, dtype=dtype).reshape(-1, width)
    except (ValueError, OverflowError):
        raise ValueError(f"{where}: values that are not numbers of their kind") from None
    if dtype is float and not np.all(np.isfinite(out)):
        raise ValueError(f"{where}: non-finite numbers")
    return out


def _transform(text: str | None, where: str) -> np.ndarray:
    """A transform of 3MF as a 4 x 3 matrix (rows: the images of x, y, z and the
    translation); the identity when absent."""
    if text is None:
        return np.vstack([np.eye(3), np.zeros(3)])
    try:
        values = [float(v) for v in text.split()]
    except ValueError:
        raise ValueError(f"{where}: transform {text!r} is not 12 numbers") from None
    if len(values) != 12 or not all(math.isfinite(v) for v in values):
        raise ValueError(f"{where}: transform {text!r} is not 12 finite numbers")
    return np.array(values).reshape(4, 3)


def _model(data: bytes, name: str) -> dict:
    """A model part, parsed: unit, namespaces, extensions, metadata, resources in order,
    build."""
    root, namespaces = _xml(data, name)
    if root.tag != _c("model"):
        raise ValueError(f"{name}: the root element is not the <model> of 3MF Core")
    out = {"name": name, "unit": root.get("unit", "millimeter"), "namespaces": namespaces,
           "required": (root.get("requiredextensions") or "").split(),
           "recommended": (root.get("recommendedextensions") or "").split(),
           "metadata": {}, "resources": [], "build": None}  # fmt: skip
    for child in root:
        if child.tag == _c("metadata"):
            out["metadata"][child.get("name", "")] = child.text or ""
        elif child.tag == _c("resources"):
            out["resources"] += [_resource(res, name) for res in child]
        elif child.tag == _c("build"):
            items = []
            for k, item in enumerate(child.iter(_c("item"))):
                where = f"{name}: build item {k}"
                items.append({"objectid": _int(item, "objectid", where),
                              "uuid": item.get(_P_UUID), "path": item.get(_P_PATH),
                              "transform": _transform(item.get("transform"), where)})  # fmt: skip
            tpid = _optional(child, f"{{{TOOLPATH}}}toolpathid", f"{name}: build")
            out["build"] = {"uuid": child.get(_P_UUID), "items": items, "toolpathid": tpid}
    return out


def _resource(el, part: str) -> dict:
    if el.tag == _c("object"):
        return _object(el, part)
    if el.tag == _c("basematerials"):
        where = f"{part}: basematerials"
        bases = [{"name": b.get("name", ""), "color": b.get("displaycolor", "")}
                 for b in el.iter(_c("base"))]  # fmt: skip
        return {"kind": "basematerials", "id": _int(el, "id", where), "bases": bases}
    if el.tag == _s("slicestack"):
        return _slicestack(el, part)
    if el.tag == _tp("toolpathresource"):
        return _toolpath_resource(el, part)
    return {"kind": "other", "tag": _local(el.tag), "id": _optional(el, "id", part)}


def _object(el, part: str) -> dict:
    oid = _int(el, "id", f"{part}: object")
    where = f"{part}: object {oid}"
    obj = {"kind": "object", "id": oid, "type": el.get("type", "model"), "name": el.get("name"),
           "uuid": el.get(_P_UUID),
           "slicestackid": _optional(el, f"{{{SLICE}}}slicestackid", where),
           "meshresolution": el.get(f"{{{SLICE}}}meshresolution", "fullres"),
           "pid": _optional(el, "pid", where), "pindex": _optional(el, "pindex", where),
           "shape": "other", "vertices": np.empty((0, 3)),
           "triangles": np.empty((0, 3), dtype=np.int64), "lattice": None,
           "components": []}  # fmt: skip
    mesh, components = el.find(_c("mesh")), el.find(_c("components"))
    if mesh is not None:
        obj["shape"] = "mesh"
        verts = mesh.find(_c("vertices"))
        rows = [] if verts is None else [(v.get("x"), v.get("y"), v.get("z"))
                                         for v in verts.iter(_c("vertex"))]  # fmt: skip
        obj["vertices"] = _array(rows, float, 3, f"{where}: vertices")
        tris = mesh.find(_c("triangles"))
        rows = [] if tris is None else [(t.get("v1"), t.get("v2"), t.get("v3"))
                                        for t in tris.iter(_c("triangle"))]  # fmt: skip
        obj["triangles"] = _array(rows, np.int64, 3, f"{where}: triangles")
        lattice = mesh.find(_b("beamlattice"))
        if lattice is not None:
            obj["lattice"] = _beam_lattice(lattice, where)
    elif components is not None:
        obj["shape"] = "components"
        for k, comp in enumerate(components.iter(_c("component"))):
            w = f"{where}: component {k}"
            transform = _transform(comp.get("transform"), w)
            obj["components"].append({"objectid": _int(comp, "objectid", w),
                                      "uuid": comp.get(_P_UUID), "path": comp.get(_P_PATH),
                                      "transform": transform})  # fmt: skip
    else:
        shapes = [_local(c.tag) for c in el if c.tag != _c("metadatagroup")]
        obj["other"] = shapes[0] if shapes else "nothing"
    return obj


def _beam_lattice(el, where: str) -> dict:
    where = f"{where}: beam lattice"
    radius = _float(el, "radius", where)
    cap = el.get("cap", "sphere")
    balls_ns = f"{{{BALLS}}}"
    out = {"radius": radius, "minlength": _float(el, "minlength", where), "cap": cap,
           "clippingmode": el.get("clippingmode", "none"),
           "clippingmesh": _optional(el, "clippingmesh", where),
           "representationmesh": _optional(el, "representationmesh", where),
           "ballmode": el.get(balls_ns + "ballmode", "none"),
           "ballradius": _optional(el, balls_ns + "ballradius", where, float)}  # fmt: skip
    pairs, r1, r2, caps, alone = [], [], [], [], 0
    beams = el.find(_b("beams"))
    for k, b in enumerate([] if beams is None else beams.iter(_b("beam"))):
        w = f"{where}: beam {k}"
        pairs.append((_int(b, "v1", w), _int(b, "v2", w)))
        alone += b.get("r2") is not None and b.get("r1") is None
        r1.append(_float(b, "r1", w, radius))
        r2.append(_float(b, "r2", w, r1[-1]))
        caps.append((b.get("cap1", cap), b.get("cap2", cap)))
    out["beams"] = np.array(pairs, dtype=np.int64).reshape(-1, 2)
    out["radii"] = np.column_stack([r1, r2]) if r1 else np.empty((0, 2))
    out["caps"] = np.array(caps, dtype=object).reshape(-1, 2)
    out["r2_without_r1"] = alone
    balls = {}
    holder = el.find(balls_ns + "balls")
    for k, ball in enumerate([] if holder is None else holder.iter(balls_ns + "ball")):
        w = f"{where}: ball {k}"
        if ball.get("r") is None and out["ballradius"] is None:
            raise ValueError(f"{w}: no radius (no r, no ballradius on the lattice)")
        balls[_int(ball, "vindex", w)] = _float(ball, "r", w, out["ballradius"])
    out["balls"] = balls
    return out


def _slicestack(el, part: str) -> dict:
    sid = _int(el, "id", f"{part}: slicestack")
    where = f"{part}: slicestack {sid}"
    out = {"kind": "slicestack", "id": sid, "zbottom": _float(el, "zbottom", where, 0.0),
           "slices": [], "refs": []}  # fmt: skip
    for k, child in enumerate(el):
        if child.tag == _s("slice"):
            w = f"{where}: slice {k}"
            verts = child.find(_s("vertices"))
            rows = [] if verts is None else [(v.get("x"), v.get("y"))
                                             for v in verts.iter(_s("vertex"))]  # fmt: skip
            polygons = []
            for j, poly in enumerate(child.iter(_s("polygon"))):
                wp = f"{w}: polygon {j}"
                seq = [_int(g, "v2", wp) for g in poly.iter(_s("segment"))]
                polygons.append((_int(poly, "startv", wp), seq))
            vertices = _array(rows, float, 2, f"{w}: vertices")
            out["slices"].append({"ztop": _float(child, "ztop", w), "polygons": polygons,
                                  "vertices": vertices})  # fmt: skip
        elif child.tag == _s("sliceref"):
            w = f"{where}: sliceref {k}"
            if child.get("slicepath") is None:
                raise ValueError(f"{w}: missing attribute slicepath")
            out["refs"].append((_int(child, "slicestackid", w), child.get("slicepath")))
    return out


def _toolpath_resource(el, part: str) -> dict:
    rid = _int(el, "id", f"{part}: toolpath resource")
    where = f"{part}: toolpath resource {rid}"
    out = {"kind": "toolpath", "id": rid, "uuid": el.get("uuid"),
           "unitfactor": _float(el, "unitfactor", where),
           "type": el.get("toolpathtype", "planar"), "profiles": [], "zbottom": 0,
           "layers": [], "lasersources": el.find(_tp("lasersources")) is not None}  # fmt: skip
    profiles = el.find(_tp("toolpathprofiles"))
    for k, prof in enumerate([] if profiles is None else profiles.iter(_tp("toolpathprofile"))):
        w = f"{where}: profile {k}"
        params = {}
        for key, value in prof.attrib.items():
            if key in ("uuid", "name"):
                continue
            if key not in PROFILE_PARAMETERS:
                params[key] = value
            else:
                params[key] = _int(prof, key, w) if key == "laserindex" else _float(prof, key, w)
        out["profiles"].append({"uuid": prof.get("uuid"), "name": prof.get("name"),
                                "params": params,
                                "modifiers": len(prof.findall(_tp("modifier")))})  # fmt: skip
    layers = el.find(_tp("toolpathlayers"))
    if layers is not None:
        out["zbottom"] = _int(layers, "zbottom", where, 0)
        for k, lay in enumerate(layers.iter(_tp("toolpathlayer"))):
            w = f"{where}: layer {k}"
            if lay.get("path") is None:
                raise ValueError(f"{w}: missing attribute path")
            out["layers"].append((_optional(lay, "ztop", w), lay.get("path")))
    return out


def _layer(data: bytes, name: str) -> dict:
    """A toolpath layer part, parsed: its parts and profiles (local id: UUID), its
    segments (type, profile id, part id, integer points or hatch lines, whether their
    points carry modifier factors)."""
    root, _ = _xml(data, name)
    if root.tag != _tp("layer"):
        raise ValueError(f"{name}: the root element is not the <layer> of the Toolpath extension")
    out = {"parts": {}, "profiles": {}, "segments": []}
    for key, tag in (("parts", "part"), ("profiles", "profile")):
        holder = root.find(_tp(key))
        for el in [] if holder is None else holder.iter(_tp(tag)):
            out[key][_int(el, "id", f"{name}: {tag}")] = el.get("uuid")
    holder = root.find(_tp("segments"))
    for k, seg in enumerate([] if holder is None else holder.iter(_tp("segment"))):
        w = f"{name}: segment {k}"
        kind = seg.get("type")
        if kind == "hatch":
            children = seg.findall(_tp("hatch"))
            rows = [(h.get("x1"), h.get("y1"), h.get("x2"), h.get("y2")) for h in children]
            points = _array(rows, np.int64, 4, f"{w}: hatches")
        else:
            children = seg.findall(_tp("point"))
            rows = [(p.get("x"), p.get("y")) for p in children]
            points = _array(rows, np.int64, 2, f"{w}: points")
        factors = any((set(c.attrib) & _FACTORS) or c.find(_tp("sub")) is not None
                      for c in children)  # fmt: skip
        out["segments"].append({"type": kind, "profileid": _int(seg, "profileid", w),
                                "partid": _int(seg, "partid", w), "points": points,
                                "factors": factors})  # fmt: skip
    return out


class _Package:
    """The parts of a 3MF package (a ZIP archive), their content types and their
    relationships, with the problems found while reading them."""

    def __init__(self, path) -> None:
        self.path = Path(path)
        try:
            self.zip = zipfile.ZipFile(self.path)
        except (zipfile.BadZipFile, OSError) as exc:
            raise ValueError(f"{self.path}: not a 3MF package (a ZIP archive): {exc}") from None
        self.problems: list[str] = []
        self.entries: dict[str, str] = {}  # lowercase part name: entry of the archive
        self.names: dict[str, str] = {}  # lowercase part name: part name
        for info in self.zip.infolist():
            if info.is_dir():
                continue
            part = "/" + info.filename
            if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                self.problems.append(f"{part}: compressed by a method other than Deflate")
            if part.lower() in self.entries:
                self.problems.append(f"{part}: two parts of the same name")
            self.entries[part.lower()] = info.filename
            self.names[part.lower()] = part
        self.defaults: dict[str, str] = {}
        self.overrides: dict[str, str] = {}
        if "/[content_types].xml" not in self.entries:
            self.problems.append("no [Content_Types].xml")
        else:
            try:
                root, _ = _xml(self.read("/[Content_Types].xml"), "[Content_Types].xml")
                for el in root:
                    if el.tag == f"{{{CONTENT_TYPES}}}Default":
                        self.defaults[(el.get("Extension") or "").lower()] = el.get("ContentType")
                    elif el.tag == f"{{{CONTENT_TYPES}}}Override":
                        self.overrides[(el.get("PartName") or "").lower()] = el.get("ContentType")
            except ValueError as exc:
                self.problems.append(str(exc))
        self.rels: dict[str, list[dict]] = {}  # source part ("/": the package): relationships
        for low, part in self.names.items():
            if low.endswith(".rels"):
                self._relationships(part)

    def _relationships(self, part: str) -> None:
        folder, base = posixpath.split(part)
        if posixpath.basename(folder) != "_rels":
            self.problems.append(f"{part}: a relationships part outside a _rels folder")
            return
        source = posixpath.join(posixpath.dirname(folder), base[: -len(".rels")])
        if source != "/" and not self.exists(source):
            self.problems.append(f"{part}: relationships of {source}, which does not exist")
        try:
            root, _ = _xml(self.read(part), part)
        except ValueError as exc:
            self.problems.append(str(exc))
            return
        rels = []
        for el in root.iter(f"{{{RELATIONSHIPS}}}Relationship"):
            target = el.get("Target") or ""
            external = el.get("TargetMode") == "External"
            if not external:
                folder_of = "/" if source == "/" else posixpath.dirname(source)
                target = posixpath.normpath(posixpath.join(folder_of, target))
            rels.append({"id": el.get("Id"), "type": el.get("Type"), "target": target,
                         "external": external})  # fmt: skip
        self.rels[source] = rels

    def __enter__(self) -> _Package:
        return self

    def __exit__(self, *args) -> None:
        self.zip.close()

    def exists(self, part: str) -> bool:
        return part.lower() in self.entries

    def read(self, part: str) -> bytes:
        entry = self.entries.get(part.lower())
        if entry is None:
            raise ValueError(f"{self.path}: no part {part}")
        return self.zip.read(entry)

    def content_type(self, part: str) -> str | None:
        low = part.lower()
        if low in self.overrides:
            return self.overrides[low]
        base = low.rsplit("/", 1)[-1]
        return self.defaults.get(base.rsplit(".", 1)[1] if "." in base else "")

    def rels_of(self, source: str) -> list[dict]:
        for key, rels in self.rels.items():
            if key.lower() == source.lower():
                return rels
        return []

    def start_part(self) -> str:
        starts = [r for r in self.rels.get("/", []) if r["type"] == MODEL_REL]
        if len(starts) != 1:
            raise ValueError(f"{self.path}: {len(starts)} start parts (3D models) in /_rels/.rels")
        target = starts[0]["target"]
        if not self.exists(target):
            raise ValueError(f"{self.path}: the start part {target} does not exist")
        return self.names[target.lower()]

    def related(self, source: str, kind: str) -> list[str]:
        return [r["target"] for r in self.rels_of(source) if r["type"] == kind]


def _supported(model: dict) -> None:
    for prefix in model["required"]:
        uri = model["namespaces"].get(prefix)
        if uri is None:
            raise ValueError(
                f"{model['name']}: required extension {prefix!r} is not a declared prefix"
            )
        if uri not in _SUPPORTED:
            raise ValueError(
                f"{model['name']}: required extension {prefix} ({uri}) is not one that "
                "morphoGen reads"
            )


def read_3mf(path) -> dict:
    """The content of a 3MF package written by :func:`write_3mf` (or of the same
    extensions): a mapping of

    ``unit``, ``metadata``, ``required``
        the unit of the model, its metadata, the prefixes of the required extensions;
    ``objects``
        each object: ``id``, ``type``, ``name``, ``uuid``, ``shape`` (mesh or components);
    ``meshes``
        the objects with triangles: ``object`` (its id), ``name``, ``vertices`` (n, 3),
        ``triangles`` (m, 3), ``material`` and ``color`` (its base material, or None),
        ``printed`` (whether a build item prints it);
    ``materials``
        the base materials: ``id`` and ``bases`` (each ``name`` and ``color``);
    ``lattices``
        the beam lattices: ``object``, ``vertices``, ``beams`` (m, 2), ``radii`` (m, 2:
        both ends), ``caps`` (m, 2), ``balls`` ({vertex: radius}), ``ballmode``,
        ``ballradius``, ``radius``, ``cap``, ``minlength``, ``clipping`` (``{"mode",
        "mesh"}`` or None);
    ``slicestacks``
        ``id``, ``object`` (the id of the object that uses it, or None), ``zbottom``,
        ``ztops`` (array) and ``polygons`` (a list per slice of closed ``(k, 2)``
        arrays, the closing point not repeated), the slices of other model parts read
        through their references;
    ``toolpath``
        None, or ``id``, ``uuid``, ``unitfactor``, ``type``, ``zbottom``, ``profiles``
        ({name: {uuid, parameters}}), ``layers`` (each ``ztop``, ``path`` and
        ``segments``: ``type``, ``profile`` (its name), ``part`` (the UUID of the build
        item), ``points``: (k, 2) for loops and polylines, (m, 2, 2) for hatches), lengths
        in model units;
    ``build``
        ``uuid``, ``toolpathid`` and ``items`` (``objectid``, ``uuid``, ``path``,
        ``transform``: a 4 x 3 matrix, the rows the images of x, y, z and the
        translation);
    ``parts``, ``relationships``
        the parts of the package and their content types, the relationships of each source
        part (``"/"`` for the package): ``id``, ``type``, ``target``.

    Raises ValueError for what it cannot read: a package that is not a 3MF archive, a
    required extension other than beam lattices, slices, production and toolpaths,
    objects of other shapes (level sets...), toolpaths that are not planar, of several
    lasers or with modifiers.
    """
    with _Package(path) as pkg:
        root_name = pkg.start_part()
        model = _model(pkg.read(root_name), root_name)
        _supported(model)
        others = {target.lower(): _model(pkg.read(target), target)
                  for target in pkg.related(root_name, MODEL_REL)
                  if pkg.exists(target) and target.lower() != root_name.lower()}  # fmt: skip
        parts = {pkg.names[low]: pkg.content_type(pkg.names[low]) for low in pkg.names
                 if low != "/[content_types].xml"}  # fmt: skip
        relationships = {source: [{k: r[k] for k in ("id", "type", "target")} for r in rels]
                         for source, rels in pkg.rels.items()}  # fmt: skip
        out = {"unit": model["unit"], "metadata": dict(model["metadata"]),
               "required": list(model["required"]), "objects": [], "meshes": [],
               "lattices": [], "slicestacks": [], "toolpath": None, "build": None,
               "materials": [], "parts": parts, "relationships": relationships}  # fmt: skip
        objects = [r for r in model["resources"] if r["kind"] == "object"]
        materials = {r["id"]: r["bases"] for r in model["resources"]
                     if r["kind"] == "basematerials"}  # fmt: skip
        out["materials"] = [{"id": k, "bases": v} for k, v in materials.items()]
        printed = {item["objectid"] for item in (model["build"] or {}).get("items", [])}
        users = {o["slicestackid"]: o["id"] for o in objects if o["slicestackid"] is not None}
        for obj in objects:
            if obj["shape"] == "other":
                raise ValueError(
                    f"{root_name}: object {obj['id']} is a {obj.get('other')}, which morphoGen "
                    "does not read (meshes and components only)"
                )
            out["objects"].append({k: obj[k] for k in ("id", "type", "name", "uuid", "shape")})
            if len(obj["triangles"]):
                base = {}
                bases = materials.get(obj["pid"])
                if bases is not None and obj["pindex"] is not None and obj["pindex"] < len(bases):
                    base = bases[obj["pindex"]]
                out["meshes"].append({"object": obj["id"], "name": obj["name"],
                                      "vertices": obj["vertices"],
                                      "triangles": obj["triangles"],
                                      "material": base.get("name"), "color": base.get("color"),
                                      "printed": obj["id"] in printed})  # fmt: skip
            lat = obj["lattice"]
            if lat is not None:
                clip = None
                if lat["clippingmode"] != "none":
                    clip = {"mode": lat["clippingmode"], "mesh": lat["clippingmesh"]}
                keys = ("beams", "radii", "caps", "balls", "ballmode", "ballradius", "radius",
                        "cap", "minlength")  # fmt: skip
                out["lattices"].append({"object": obj["id"], "vertices": obj["vertices"],
                                        **{k: lat[k] for k in keys}, "clipping": clip})  # fmt: skip
        for stack in (r for r in model["resources"] if r["kind"] == "slicestack"):
            slices = list(stack["slices"])
            for ref_id, ref_path in stack["refs"]:
                other = others.get(ref_path.lower())
                if other is None:
                    raise ValueError(
                        f"{root_name}: slicestack {stack['id']} refers to {ref_path}, which is "
                        "not a model part related to it"
                    )
                found = [r for r in other["resources"]
                         if r["kind"] == "slicestack" and r["id"] == ref_id]  # fmt: skip
                if not found:
                    raise ValueError(f"{ref_path}: no slicestack {ref_id}")
                slices += found[0]["slices"]
            where = f"{root_name}: slicestack {stack['id']}"
            out["slicestacks"].append({
                "id": stack["id"], "object": users.get(stack["id"]), "zbottom": stack["zbottom"],
                "ztops": np.array([sl["ztop"] for sl in slices]),
                "polygons": [_polygons(sl, f"{where}: slice {k}") for k, sl in enumerate(slices)],
            })  # fmt: skip
        if model["build"] is None:
            raise ValueError(f"{root_name}: no <build>")
        out["build"] = model["build"]
        tps = [r for r in model["resources"] if r["kind"] == "toolpath"]
        if tps:
            out["toolpath"] = _read_toolpath(pkg, root_name, tps, model["build"])
    return out


def _polygons(sl: dict, where: str) -> list[np.ndarray]:
    verts = sl["vertices"]
    out = []
    for j, (start, seq) in enumerate(sl["polygons"]):
        idx = [start, *seq]
        if min(idx) < 0 or max(idx) >= len(verts):
            raise ValueError(f"{where}: polygon {j} refers to a vertex that does not exist")
        out.append(verts[idx[:-1]] if idx[-1] == idx[0] else verts[idx])
    return out


def _read_toolpath(pkg: _Package, root_name: str, tps: list[dict], build: dict) -> dict:
    tpid = build["toolpathid"]
    if tpid is None and len(tps) > 1:
        raise ValueError(f"{root_name}: several toolpaths and no tp:toolpathid on the build")
    tp = tps[0] if tpid is None else next((t for t in tps if t["id"] == tpid), None)
    if tp is None:
        raise ValueError(f"{root_name}: the build refers to toolpath {tpid}, absent")
    if tp["type"] != "planar":
        raise ValueError(f"{root_name}: a {tp['type']} toolpath, which morphoGen does not read")
    if tp["lasersources"]:
        raise ValueError(f"{root_name}: laser sources (toolpaths of several lasers) are not read")
    if any(p["modifiers"] for p in tp["profiles"]):
        raise ValueError(f"{root_name}: profile modifiers are not read")
    factor = tp["unitfactor"]
    names = {p["uuid"]: p["name"] for p in tp["profiles"]}
    layers = []
    for k, (ztop, part) in enumerate(tp["layers"]):
        if ztop is None:
            raise ValueError(f"{root_name}: toolpath layer {k} has no ztop")
        if not pkg.exists(part):
            raise ValueError(f"{root_name}: toolpath layer {k}: part {part} does not exist")
        data = _layer(pkg.read(part), part)
        segments = []
        for j, seg in enumerate(data["segments"]):
            where = f"{part}: segment {j}"
            if seg["type"] not in SEGMENT_POINTS:
                raise ValueError(f"{where}: segments of type {seg['type']} are not read")
            if seg["factors"]:
                raise ValueError(f"{where}: modifier factors are not read")
            profile = names.get(data["profiles"].get(seg["profileid"]))
            if profile is None:
                raise ValueError(f"{where}: profile {seg['profileid']} is not one of the toolpath")
            pts = np.asarray(seg["points"], dtype=float) * factor
            if seg["type"] == "hatch":
                pts = pts.reshape(-1, 2, 2)
            segments.append({"type": seg["type"], "profile": profile,
                             "part": data["parts"].get(seg["partid"]), "points": pts})  # fmt: skip
        layers.append({"ztop": ztop * factor, "path": part, "segments": segments})
    profiles = {p["name"]: {"uuid": p["uuid"], **p["params"]} for p in tp["profiles"]}
    return {"id": tp["id"], "uuid": tp["uuid"], "unitfactor": factor, "type": tp["type"],
            "zbottom": tp["zbottom"] * factor, "profiles": profiles, "layers": layers}  # fmt: skip


# -- checking ----------------------------------------------------------------------------


def check_3mf(path) -> list[str]:
    """The problems of a 3MF package that no XML schema finds (an empty list when there are
    none), those of the rules of 3MF Core, Beam Lattice, Slice, Production and Toolpath
    that :func:`write_3mf` follows:

    * the package: a content type for every part, relationship targets that exist (and
      are inside the package), one start part, of the content type of 3D models, each
      part other than the content types and the relationships the target of a
      relationship;
    * the model: required extensions that are declared prefixes and not also recommended,
      metadata of the core or prefixed, resource ids unique and defined before they are
      referred to, build items of existing objects that are not of type ``other``;
    * meshes of solids (types model and solidsupport): indices in range, no triangle
      repeating a vertex, oriented 2-manifolds (each edge used once in each direction),
      positive volume, at least 4 triangles (unless the object is a lattice only);
    * beam lattices: beams between two distinct vertices of the mesh, no shorter than
      ``minlength``, ``r2`` only with ``r1``, a ball radius when the balls are on, balls at
      the ends of beams, a clipping mesh that is an earlier object of type model without a
      lattice;
    * slices: ``ztop`` increasing, polygons closed, without repeated vertices in a row,
      counter-clockwise around the solid and clockwise around holes (by the parity of the
      polygons that hold them), a ``lowres`` mesh only with the Slice extension required,
      slice stacks that exist and references one level deep to related model parts;
    * toolpaths: the Production and Toolpath extensions required, UUIDs on the build, its
      items and the objects, a ``tp:toolpathid`` that exists, one layer relationship per
      layer whose target is its ``path``, ``ztop`` non-decreasing from ``zbottom``,
      segments of declared parts and profiles, parts that are build items, profiles of the
      toolpath, enough points, coordinates within 32-bit integers, planar segments.
    """
    try:
        pkg = _Package(path)
    except ValueError as exc:
        return [str(exc)]
    with pkg:
        problems = list(pkg.problems)
        targets = set()
        for source, rels in pkg.rels.items():
            ids = [r["id"] for r in rels]
            for rid in sorted({i for i in ids if ids.count(i) > 1}, key=str):
                problems.append(f"relationships of {source}: Id {rid!r} used more than once")
            seen = set()
            for r in rels:
                if r["external"]:
                    problems.append(f"relationship {r['id']} of {source}: external target")
                    continue
                key = (r["type"], r["target"].lower())
                if key in seen:
                    problems.append(f"relationships of {source}: two of type {r['type']} to "
                                    f"{r['target']}")  # fmt: skip
                seen.add(key)
                targets.add(r["target"].lower())
                if not pkg.exists(r["target"]):
                    problems.append(f"relationship {r['id']} of {source}: target {r['target']} "
                                    "does not exist")  # fmt: skip
        for low, part in pkg.names.items():
            if low == "/[content_types].xml":
                continue
            if pkg.content_type(part) is None:
                problems.append(f"{part}: no content type")
            if not low.endswith(".rels") and low not in targets:
                problems.append(f"{part}: no relationship reaches it")
        try:
            root_name = pkg.start_part()
            if pkg.content_type(root_name) != MODEL_TYPE:
                problems.append(f"{root_name}: the start part is not of the 3D model content type")
            model = _model(pkg.read(root_name), root_name)
        except ValueError as exc:
            return [*problems, str(exc)]
        others = {}
        for target in pkg.related(root_name, MODEL_REL):
            if pkg.exists(target):
                try:
                    others[target.lower()] = _model(pkg.read(target), target)
                except ValueError as exc:
                    problems.append(str(exc))
        problems += _check_model(model, others)
        problems += _check_toolpath(pkg, model)
    return problems


def _check_model(model: dict, others: dict) -> list[str]:
    name = model["name"]
    out = []
    declared = model["namespaces"]
    for prefix in model["required"] + model["recommended"]:
        if not prefix or prefix not in declared:
            out.append(f"{name}: extension {prefix!r} (required or recommended) is not a "
                       "declared prefix")  # fmt: skip
    for prefix in sorted(set(model["required"]) & set(model["recommended"])):
        out.append(f"{name}: extension {prefix!r} both required and recommended")
    required = {declared.get(p) for p in model["required"]}
    for key in model["metadata"]:
        if ":" not in key and key not in METADATA:
            out.append(f"{name}: metadata {key!r} is neither a name of the core nor prefixed")
    defined: dict[int, dict] = {}
    for res in model["resources"]:
        rid = res.get("id")
        if rid is None:
            continue
        if rid in defined:
            out.append(f"{name}: resource id {rid} used more than once")
        if res["kind"] == "object":
            out += _check_object(res, defined, name, required)
        elif res["kind"] == "slicestack":
            out += _check_stack(res, name, others)
        defined[rid] = res
    build = model["build"]
    if build is None:
        return [*out, f"{name}: no <build>"]
    for k, item in enumerate(build["items"]):
        target = defined.get(item["objectid"])
        if item["path"] is not None:
            continue
        if target is None or target["kind"] != "object":
            out.append(f"{name}: build item {k} refers to object {item['objectid']}, absent")
        elif target["type"] == "other":
            out.append(f"{name}: build item {k} refers to object {item['objectid']} of type other")
    return out


def _check_object(obj: dict, defined: dict, part: str, required: set) -> list[str]:
    where = f"{part}: object {obj['id']}"
    out = []
    if obj["type"] not in ("model", "solidsupport", "support", "surface", "other"):
        out.append(f"{where}: unknown type {obj['type']!r}")
    if obj["shape"] == "components":
        for comp in obj["components"]:
            if comp["path"] is None and comp["objectid"] not in defined:
                out.append(f"{where}: component of object {comp['objectid']}, not defined before")
        return out
    if obj["pid"] is not None:
        group = defined.get(obj["pid"])
        if group is None or group["kind"] != "basematerials":
            out.append(f"{where}: pid {obj['pid']}, no base materials defined before it")
        elif obj["pindex"] is None or not 0 <= obj["pindex"] < len(group["bases"]):
            out.append(f"{where}: pindex {obj['pindex']} out of its base materials")
    if obj["shape"] != "mesh":
        return out
    lattice = obj["lattice"]
    if len(obj["triangles"]) or lattice is None:
        out += _check_mesh(obj["vertices"], obj["triangles"], where, obj["type"] in SOLID_TYPES)
    if lattice is not None:
        out += _check_lattice(lattice, obj, defined, where)
    stack_id = obj["slicestackid"]
    if stack_id is not None:
        stack = defined.get(stack_id)
        if stack is None or stack["kind"] != "slicestack":
            out.append(f"{where}: slicestack {stack_id}, not defined before it")
    if obj["meshresolution"] not in ("fullres", "lowres"):
        out.append(f"{where}: unknown meshresolution {obj['meshresolution']!r}")
    elif obj["meshresolution"] == "lowres" and SLICE not in required:
        out.append(f"{where}: a lowres mesh, but the Slice extension is not required")
    return out


def _check_mesh(vertices, triangles, where: str, solid: bool) -> list[str]:
    out = []
    n = len(vertices)
    if solid and len(triangles) < 4:
        out.append(f"{where}: {len(triangles)} triangles, fewer than the 4 of a solid")
    if not len(triangles):
        return out
    if triangles.min() < 0 or triangles.max() >= n:
        return [*out, f"{where}: a triangle refers to a vertex that does not exist"]
    t = triangles
    bad = (t[:, 0] == t[:, 1]) | (t[:, 1] == t[:, 2]) | (t[:, 0] == t[:, 2])
    if bad.any():
        out.append(f"{where}: {int(bad.sum())} triangles repeat a vertex")
    if not solid:
        return out
    src, dst = t.ravel(), np.roll(t, -1, axis=1).ravel()
    unique, counts = np.unique(src * n + dst, return_counts=True)
    twice = int((counts > 1).sum())
    lonely = int((~np.isin(dst * n + src, unique)).sum())
    if twice or lonely:
        out.append(f"{where}: not an oriented 2-manifold ({twice} edges used twice in the "
                   f"same direction, {lonely} edges without their opposite)")  # fmt: skip
    v = vertices[t]
    volume = float(np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() / 6.0)
    if not volume > 0:
        out.append(f"{where}: volume {volume:.6g} not positive (triangles wound inward)")
    return out


def _check_lattice(lat: dict, obj: dict, defined: dict, where: str) -> list[str]:
    where = f"{where}: beam lattice"
    out = []
    if obj["type"] not in SOLID_TYPES:
        out.append(f"{where}: on an object of type {obj['type']} (model or solidsupport only)")
    vertices, pairs = obj["vertices"], lat["beams"]
    caps = {lat["cap"], *lat["caps"].ravel().tolist()} - {"sphere", "hemisphere", "butt"}
    if caps:
        out.append(f"{where}: unknown caps {sorted(caps)}")
    if len(pairs):
        if pairs.min() < 0 or pairs.max() >= len(vertices):
            return [*out, f"{where}: a beam refers to a vertex that does not exist"]
        same = int((pairs[:, 0] == pairs[:, 1]).sum())
        if same:
            out.append(f"{where}: {same} beams join a vertex to itself")
        lengths = np.linalg.norm(vertices[pairs[:, 0]] - vertices[pairs[:, 1]], axis=1)
        short = int((lengths < lat["minlength"]).sum())
        if short:
            out.append(f"{where}: {short} beams shorter than minlength {lat['minlength']:g}")
    if np.any(lat["radii"] <= 0) or lat["radius"] <= 0:
        out.append(f"{where}: radii that are not positive")
    if lat["r2_without_r1"]:
        out.append(f"{where}: {lat['r2_without_r1']} beams give r2 without r1")
    if lat["ballmode"] not in ("none", "mixed", "all"):
        out.append(f"{where}: unknown ballmode {lat['ballmode']!r}")
    elif lat["ballmode"] != "none" and lat["ballradius"] is None:
        out.append(f"{where}: ballmode {lat['ballmode']} without ballradius")
    ends = set(pairs.ravel().tolist())
    away = [v for v in lat["balls"] if v not in ends]
    if away:
        out.append(f"{where}: {len(away)} balls at vertices that end no beam")
    for key in ("clippingmesh", "representationmesh"):
        ref = lat[key]
        target = defined.get(ref)
        if ref is None:
            continue
        if ref == obj["id"]:
            out.append(f"{where}: {key} is the object itself")
        elif target is None or target["kind"] != "object":
            out.append(f"{where}: {key} {ref} is not an object defined before it")
        elif target["shape"] != "mesh" or target["lattice"] is not None:
            out.append(f"{where}: {key} {ref} is not a mesh without a beam lattice")
        elif target["type"] != "model":
            out.append(f"{where}: {key} {ref} is not of type model")
    if lat["clippingmode"] not in ("none", "inside", "outside"):
        out.append(f"{where}: unknown clippingmode {lat['clippingmode']!r}")
    elif lat["clippingmode"] != "none" and lat["clippingmesh"] is None:
        out.append(f"{where}: clippingmode {lat['clippingmode']} without a clippingmesh")
    return out


def _check_stack(stack: dict, part: str, others: dict) -> list[str]:
    where = f"{part}: slicestack {stack['id']}"
    out = []
    if stack["slices"] and stack["refs"]:
        out.append(f"{where}: both slices and slicerefs")
    if not stack["slices"] and not stack["refs"]:
        out.append(f"{where}: no slice")
    out += _check_slices(stack["slices"], where)
    for ref_id, ref_path in stack["refs"]:
        other = others.get(ref_path.lower())
        if other is None:
            out.append(f"{where}: sliceref to {ref_path}, not a model part related to {part}")
            continue
        found = [r for r in other["resources"] if r["kind"] == "slicestack" and r["id"] == ref_id]
        if not found:
            out.append(f"{where}: sliceref to slicestack {ref_id} of {ref_path}, absent")
        elif found[0]["refs"]:
            out.append(f"{where}: sliceref to a stack of slicerefs (one level only)")
        else:
            out += _check_slices(found[0]["slices"], f"{ref_path}: slicestack {ref_id}")
    return out


def _check_slices(slices: list[dict], where: str) -> list[str]:
    out = []
    last = None
    for k, sl in enumerate(slices):
        w = f"{where}: slice {k} (ztop {sl['ztop']:g})"
        if last is not None and not sl["ztop"] > last:
            out.append(f"{w}: ztop does not increase")
        last = sl["ztop"]
        verts = sl["vertices"]
        if sl["polygons"] and len(verts) < 2:
            out.append(f"{w}: fewer than 2 vertices")
        rings = []
        for j, (start, seq) in enumerate(sl["polygons"]):
            idx = [start, *seq]
            if not seq:
                out.append(f"{w}: polygon {j} has no segment")
            elif min(idx) < 0 or max(idx) >= len(verts):
                out.append(f"{w}: polygon {j} refers to a vertex that does not exist")
            elif idx[-1] != idx[0]:
                out.append(f"{w}: polygon {j} is not closed")
            else:
                if any(a == b for a, b in itertools.pairwise(seq)):
                    out.append(f"{w}: polygon {j} repeats a vertex in a row")
                rings.append(verts[idx[:-1]])
        out += _check_windings(rings, w)
    return out


def _signed_area(ring: np.ndarray) -> float:
    x, y = ring[:, 0], ring[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def _check_windings(rings: list[np.ndarray], where: str, most: int = 50_000_000) -> list[str]:
    """Polygons counter-clockwise when an even number of the others holds them (the
    solid), clockwise when an odd number does (the holes); beyond ``most`` pairs of a
    point and an edge, only the sign of the area they enclose."""
    if not rings:
        return []
    areas = np.array([_signed_area(r) for r in rings])
    flat = int((areas == 0).sum())
    out = [f"{where}: {flat} polygons of zero area"] if flat else []
    a = np.concatenate(rings)
    b = np.concatenate([np.roll(r, -1, axis=0) for r in rings])
    owner = np.repeat(np.arange(len(rings)), [len(r) for r in rings])
    tests = np.array([r[0] for r in rings])
    if len(tests) * len(a) > most:
        if areas.sum() <= 0:
            out.append(f"{where}: the polygons enclose no positive area (wound clockwise)")
        return out
    depth = np.zeros(len(rings), dtype=np.int64)
    chunk = max(1, 4_000_000 // len(a))
    for s in range(0, len(tests), chunk):
        p = tests[s : s + chunk]
        px, py = p[:, 0:1], p[:, 1:2]
        with np.errstate(divide="ignore", invalid="ignore"):
            cross_x = a[:, 0] + (py - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
        hit = ((a[:, 1] > py) != (b[:, 1] > py)) & (px < cross_x)
        hit &= owner[None, :] != np.arange(s, s + len(p))[:, None]
        counts = np.zeros((len(p), len(rings)), dtype=np.int64)
        rows, edges = np.nonzero(hit)
        np.add.at(counts, (rows, owner[edges]), 1)
        depth[s : s + len(p)] = (counts % 2).sum(axis=1)
    wrong = int(np.sum(((areas > 0) != (depth % 2 == 0)) & (areas != 0)))
    if wrong:
        out.append(f"{where}: {wrong} polygons wound the wrong way (outer contours "
                   "counter-clockwise, holes clockwise)")  # fmt: skip
    return out


def _check_toolpath(pkg: _Package, model: dict) -> list[str]:
    name = model["name"]
    tps = [r for r in model["resources"] if r["kind"] == "toolpath"]
    build = model["build"]
    if not tps:
        if build is not None and build["toolpathid"] is not None:
            return [f"{name}: tp:toolpathid on the build, but no toolpath resource"]
        return []
    out = []
    required = {model["namespaces"].get(p) for p in model["required"]}
    for uri, extension in ((TOOLPATH, "Toolpath"), (PRODUCTION, "Production")):
        if uri not in required:
            out.append(f"{name}: a toolpath, but the {extension} extension is not required")
    items = build["items"] if build is not None else []
    if build is not None:
        if not build["uuid"] or not _UUID_P.match(build["uuid"]):
            out.append(f"{name}: the build has no valid p:UUID")
        for k, item in enumerate(items):
            if not item["uuid"] or not _UUID_P.match(item["uuid"]):
                out.append(f"{name}: build item {k} has no valid p:UUID")
        if build["toolpathid"] is not None and build["toolpathid"] not in {t["id"] for t in tps}:
            out.append(f"{name}: tp:toolpathid {build['toolpathid']} is not a toolpath resource")
    for res in model["resources"]:
        if res["kind"] != "object":
            continue
        if not res["uuid"] or not _UUID_P.match(res["uuid"]):
            out.append(f"{name}: object {res['id']} has no valid p:UUID")
        for comp in res["components"]:
            if not comp["uuid"] or not _UUID_P.match(comp["uuid"]):
                out.append(f"{name}: a component of object {res['id']} has no valid p:UUID")
    item_uuids = {i["uuid"] for i in items}
    layer_rels = [r for r in pkg.rels_of(name) if r["type"] == LAYER_REL]
    rel_targets = [r["target"].lower() for r in layer_rels]
    paths = set()
    for tp in tps:
        out += _check_toolpath_resource(pkg, tp, name, item_uuids, rel_targets, paths)
    for r in layer_rels:
        if r["target"].lower() not in paths:
            out.append(f"{name}: layer relationship {r['id']} to {r['target']}, no layer of a "
                       "toolpath")  # fmt: skip
    return out


def _check_toolpath_resource(pkg, tp, name, item_uuids, rel_targets, paths) -> list[str]:
    where = f"{name}: toolpath {tp['id']}"
    out = []
    if not tp["uuid"] or not _UUID_TP.match(tp["uuid"]):
        out.append(f"{where}: no valid uuid")
    if not tp["unitfactor"] > 0:
        out.append(f"{where}: unitfactor not positive")
    if tp["type"] not in ("planar", "3axis", "6axis"):
        out.append(f"{where}: unknown toolpathtype {tp['type']!r}")
    names = [p["name"] for p in tp["profiles"]]
    for dup in sorted({n for n in names if names.count(n) > 1}, key=str):
        out.append(f"{where}: profile name {dup!r} used more than once")
    profiles = {}
    for p in tp["profiles"]:
        if not p["name"]:
            out.append(f"{where}: a profile without a name")
        if not p["uuid"] or not _UUID_TP.match(p["uuid"]):
            out.append(f"{where}: profile {p['name']!r} has no valid uuid")
        elif p["uuid"] in profiles:
            out.append(f"{where}: profile uuid {p['uuid']} used more than once")
        profiles[p["uuid"]] = p["name"]
    last = tp["zbottom"]
    if last < 0:
        out.append(f"{where}: zbottom below zero")
    allowed = {"planar": set(SEGMENT_POINTS), "3axis": {"polyline3d"},
               "6axis": {"polyline6d"}}.get(tp["type"], set())  # fmt: skip
    for k, (ztop, part) in enumerate(tp["layers"]):
        w = f"{where}: layer {k}"
        paths.add(part.lower())
        if tp["type"] == "planar":
            if ztop is None:
                out.append(f"{w}: no ztop")
            elif ztop < last:
                out.append(f"{w}: ztop {ztop} below the layer before it (or zbottom)")
            else:
                last = ztop
        count = rel_targets.count(part.lower())
        if count != 1:
            out.append(f"{w}: {count} layer relationships of {name} reach its path {part}")
        if not pkg.exists(part):
            out.append(f"{w}: part {part} does not exist")
            continue
        try:
            data = _layer(pkg.read(part), part)
        except ValueError as exc:
            out.append(str(exc))
            continue
        for pid, puuid in data["parts"].items():
            if puuid not in item_uuids:
                out.append(f"{part}: part {pid} has uuid {puuid}, which is no build item")
        for pid, puuid in data["profiles"].items():
            if puuid not in profiles:
                out.append(f"{part}: profile {pid} has uuid {puuid}, no profile of the toolpath")
        for j, seg in enumerate(data["segments"]):
            ws = f"{part}: segment {j}"
            if seg["type"] not in allowed:
                out.append(f"{ws}: type {seg['type']!r} in a {tp['type']} toolpath")
            if seg["partid"] not in data["parts"]:
                out.append(f"{ws}: partid {seg['partid']} is not a part of the layer")
            if seg["profileid"] not in data["profiles"]:
                out.append(f"{ws}: profileid {seg['profileid']} is not a profile of the layer")
            pts = seg["points"]
            least = SEGMENT_POINTS.get(seg["type"], 2)
            if len(pts) < least:
                out.append(f"{ws}: {len(pts)} points, fewer than the {least} of a {seg['type']}")
            if len(pts) and (pts.min() < _INT32[0] or pts.max() > _INT32[1]):
                out.append(f"{ws}: coordinates beyond 32-bit integers")
    return out


# -- bodies ------------------------------------------------------------------------------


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


def _display_color(color: str) -> str:
    """A display colour of 3MF (``#RRGGBBAA``) from ``#RRGGBB`` or ``#RRGGBBAA``."""
    color = str(color).strip().upper()
    if not re.fullmatch(r"#[0-9A-F]{6}([0-9A-F]{2})?", color):
        raise ValueError(f"colors: {color!r} is not #RRGGBB or #RRGGBBAA")
    return color + ("FF" if len(color) == 7 else "")


def read_3mf_bodies(path) -> list[tuple[str, SurfaceMesh, str]]:
    """The bodies of a 3MF package: (name, surface, display colour) for each object printed
    by a build item that has triangles (its colour that of its base material, or "")."""
    return [(m["name"] or "", SurfaceMesh(m["vertices"], m["triangles"]), m["color"] or "")
            for m in read_3mf(path)["meshes"] if m["printed"]]  # fmt: skip


# -- STEP --------------------------------------------------------------------------------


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


def _cavities(v: np.ndarray, tri: np.ndarray, pieces: list[np.ndarray]) -> dict[int, int]:
    """The cavities among the closed ``pieces`` of a surface, those wound inwards: the piece that
    each is in, the smallest of those around it (their triangles fill its view)."""

    def volume(t) -> float:
        a, b, c = np.moveaxis(t - t[0, 0], 1, 0)
        return float(np.einsum("ij,ij->", a, np.cross(b, c)))

    def around(t, point) -> bool:
        a, b, c = np.moveaxis(t - point, 1, 0)
        la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
        ab, bc, ca = (np.einsum("ij,ij->i", x, y) for x, y in ((a, b), (b, c), (c, a)))
        angles = np.arctan2(np.einsum("ij,ij->i", a, np.cross(b, c)),
                            la * lb * lc + ab * lc + bc * la + ca * lb)  # fmt: skip
        return float(angles.sum()) > np.pi

    corners = [v[tri[p]] for p in pieces]
    volumes = np.array([volume(t) for t in corners])
    low, high = (np.array([f(t, axis=(0, 1)) for t in corners]) for f in (np.min, np.max))
    out = {}
    for k in np.flatnonzero(volumes < 0.0).tolist():
        larger = volumes > -volumes[k]
        larger &= np.all((low <= low[k]) & (high >= high[k]), axis=1)
        held = [j for j in np.flatnonzero(larger).tolist() if around(corners[j], corners[k][0, 0])]
        if held:
            out[k] = min(held, key=volumes.__getitem__)
    return out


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
        """A solid of planar faces bounded by loops of shared edges, per connected piece,
        with the cavities in it; their shape representation."""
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
        pieces = _components(tri, len(v))
        holders, voids, solids = _cavities(v, tri, pieces), {}, []
        for k in sorted(range(len(pieces)), key=lambda k: k not in holders):  # the cavities first
            faces = []
            for f in pieces[k]:
                oriented = []
                for side in range(3):
                    e = inverse[f, side]
                    sense = ".T." if unique[e][0] == tri[f, side] else ".F."
                    oriented.append(self.add(f"ORIENTED_EDGE('',*,*,#{curves[e]},{sense})"))
                loop = self.add("EDGE_LOOP('',(" + ",".join(f"#{o}" for o in oriented) + "))")
                bound = self.add(f"FACE_OUTER_BOUND('',#{loop},.T.)")
                faces.append(self.add(f"ADVANCED_FACE('',(#{bound}),#{planes[f]},.T.)"))
            shell = self.add("CLOSED_SHELL('',(" + ",".join(f"#{f}" for f in faces) + "))")
            if k in holders:
                void = self.add(f"ORIENTED_CLOSED_SHELL('',*,#{shell},.T.)")
                voids.setdefault(holders[k], []).append(f"#{void}")
            elif k in voids:
                inner = ",".join(voids[k])
                solids.append(self.add(f"BREP_WITH_VOIDS({label},#{shell},({inner}))"))
            else:
                solids.append(self.add(f"MANIFOLD_SOLID_BREP({label},#{shell})"))
        items = ",".join(f"#{s}" for s in solids)
        return self.add(f"ADVANCED_BREP_SHAPE_REPRESENTATION({label},({items}),#{geometry})")


def write_step(
    path, bodies, *, unit: str = "millimeter", name: str = "morphoGen", kind: str = "solid"
) -> Path:
    """Bodies (closed surfaces) written as one STEP file (AP214). ``kind="solid"``: each
    connected piece of a body a solid (``MANIFOLD_SOLID_BREP`` of planar ``ADVANCED_FACE``
    bounded by loops of shared edges and vertices: a closed shell that CAD programs read
    as a solid; ``BREP_WITH_VOIDS`` with the cavities in it, wound inwards);
    ``"faceted"``: a lighter shell of planar faces bounded by poly-loops of shared points
    (``FACETED_BREP``), read as a shell."""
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


# -- parts written for printing -----------------------------------------------------------

#: The suffixes of the parts.
SUFFIXES = (".stl", ".3mf")
#: The options of ``printability`` of :func:`write_part` besides the limits of the process.
OPTIONS = ("process", "fixes", "strict", "build", "checks", "voxel_size", "solid", "unit",
           "max_voxels")  # fmt: skip


def unit_3mf(unit: str | None) -> str:
    """The name of a unit of length in 3MF (millimeter for none)."""
    return _unit(unit)[0] if unit else "millimeter"


def part_surface(obj, *, voxel_size=None, shape=None, solid=1, sharp: bool | None = None):
    """The closed surface of the solid of a part (a realization or a voxel image): the zero
    level set of the implicit function of its phase ``solid`` (of its voxels for an image,
    or a realization without one), closed on the faces of the box.

    ``sharp``: the sharp edges of the solid restored on the surface
    (:func:`~morphogen.mesh.surface.sharpened`): those where two leaves of its tree meet
    (the infill and the shell of a part, the components of a combination, the primitives
    of a union; :func:`~morphogen.models.trees.tree_of`) and its rims on the faces of the
    box, which marching cubes cut off over a voxel. By default for the phase 1 of a
    realization that gives its function at any point; false keeps the surface of the
    marching cubes."""
    from morphogen.mesh.surface import sharpened, surface_mesh

    if isinstance(obj, VoxelImage):
        if sharp:
            raise ValueError("sharp: the sharp edges of a realization, not of a voxel image")
        return surface_mesh(obj, phase=int(solid), closed=True)
    micro = obj
    if shape is None and voxel_size is None:
        shape = 64
    grid = micro.grid(shape, voxel_size=voxel_size)
    solid = int(solid)
    tree = None
    if sharp is None or sharp:
        from morphogen.models.trees import tree_of

        tree = tree_of(micro, 0.5 * float(np.max(grid.spacing))) if solid == 1 else None
        if tree is None and sharp:
            raise ValueError(
                "sharp: the phase 1 of a realization whose function is known at any point"
            )
    try:
        field = (
            micro.level_set(grid=grid) if solid == 1 else micro.phase_level_set(solid, grid=grid)
        )
    except NotImplementedError:
        image = micro.voxelize(grid=grid)
        return surface_mesh(image, phase=solid, closed=True)
    surface = surface_mesh(field, closed=True)
    if tree is None:
        return surface
    domain = micro.domain
    return sharpened(surface, tree, spacing=float(np.max(grid.spacing)),
                     box=(domain.lower, domain.upper))  # fmt: skip


def _settings(printability) -> tuple[dict, dict]:
    """The options and the limits of ``printability``: a process name or a mapping."""
    if isinstance(printability, str):
        return {"process": printability}, {}
    if not isinstance(printability, dict) or "process" not in printability:
        raise ValueError("printability: the name of a process, or a mapping with 'process'")
    options = {k: v for k, v in printability.items() if k in OPTIONS}
    limits = {k: v for k, v in printability.items() if k not in OPTIONS}
    return options, limits


def write_part(
    obj,
    path,
    *,
    printability=None,
    beams: bool = False,
    voxel_size=None,
    shape=None,
    solid=1,
    unit: str | None = None,
    title: str | None = None,
    sharp: bool | None = None,
):
    """Write a part, a realization or a voxel image, to ``path`` (``.stl`` or ``.3mf``):

    * its surface: the zero level set of the implicit function of the solid (the phase 1
      by default, ``solid``), meshed by marching cubes on a grid of ``voxel_size`` (or
      ``shape``; 64 voxels along the longest edge by default), closed on the faces of the
      box, its triangles turned outward (the part is the box of the domain), its sharp
      edges and its rims on the faces of the box restored (``sharp``, see
      :func:`part_surface`), one body ``part`` of the 3MF package;
    * ``beams=True``: the struts of a union of spherocylinders (the strut lattices, open
      foams, networks and aperiodic tilings) as a beam lattice of 3MF, exact and compact,
      instead of their surface;
    * ``printability``: the name of a process, or a mapping of its options (``process``,
      ``fixes``, ``strict``, ``build``, ``checks``, ``voxel_size``, ``solid`` and limits
      of the process with their units): the part is checked
      (:func:`~morphogen.analysis.printability.printability`), the report written beside
      the file (``<stem>_printability.json``), the ``fixes`` applied to its voxels (whose
      surface is then written, :func:`~morphogen.analysis.printability.make_printable`),
      and a part that is not printable refused when ``strict``.

    The unit of a 3MF file is that of the domain (micron, millimeter, centimeter, inch,
    foot or meter; millimetres when the domain gives none, as STL files are read). Returns
    the path written, or the paths (the part first) with reports."""
    from morphogen.io.meshes import write_stl
    from morphogen.models.base import Microstructure

    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUFFIXES:
        raise ValueError(f"write_part: a part is written as {' or '.join(SUFFIXES)}")
    if not isinstance(obj, (Microstructure, VoxelImage)):
        raise TypeError("write_part: a realization or a voxel image")
    unit = _part_unit(obj, unit)
    written = []
    part = obj
    if printability is not None:
        from morphogen.analysis.printability import make_printable
        from morphogen.analysis.printability import printability as check

        options, limits = _settings(printability)
        fixes = options.pop("fixes", None) or ()
        strict = bool(options.pop("strict", False))
        options.setdefault("solid", solid)
        options.setdefault("unit", unit)
        if voxel_size is not None:
            options.setdefault("voxel_size", voxel_size)
        report = check(obj, options.pop("process"), **options, **limits)
        written.append(report.write(path.with_name(f"{path.stem}_printability.json")))
        if fixes:
            keep = {k: options[k] for k in ("build", "voxel_size", "solid", "unit",
                                            "max_voxels") if k in options}  # fmt: skip
            part = make_printable(obj, report.process, fixes=fixes, **keep)
            solid = 1
            report = check(part, report.process, unit=unit, build=report.build)
            written.append(report.write(path.with_name(f"{path.stem}_printability_fixed.json")))
        if not report.printable:
            failed = [f.check for f in report.findings if f.severity == "error" and not f.passed]
            message = f"{path.name}: not printable by {report.process.name} ({', '.join(failed)})"
            if strict:
                raise ValueError(message)
            warnings.warn(message, stacklevel=3)
    if beams:
        segments = getattr(part, "segments", None)
        if segments is None or suffix != ".3mf":
            raise ValueError("beams: the struts of a union of spherocylinders, as 3MF")
        written.insert(0, write_3mf(path, beams=part, unit=unit_3mf(unit), title=title))
        return written[0] if len(written) == 1 else written
    mesh = part_surface(part, voxel_size=voxel_size, shape=shape, solid=solid,
                        sharp=sharp if isinstance(part, Microstructure) else False)  # fmt: skip
    if len(mesh.faces) == 0:
        raise ValueError(f"{path.name}: the part has no solid to write")
    if suffix == ".stl":
        written.insert(0, write_stl(path, mesh))
    else:
        written.insert(0, write_3mf(path, [("part", mesh)], unit=unit_3mf(unit), title=title))
    return written[0] if len(written) == 1 else written
