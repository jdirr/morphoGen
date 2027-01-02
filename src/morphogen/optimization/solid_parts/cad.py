"""The CAD body of a design (:mod:`morphogen.optimization.solid_parts`): the design as a
solid whose bores, seats and mounting planes are true cylinders and planes.

**The blank** (:class:`Blank`) is the smooth body of the design
(:class:`~morphogen.optimization.solid_parts.body.DesignBody`) before anything is cut in it: the
design goes on through the void zones that follow its solid ones, and beyond the faces of the box,
and the solid zones are thicker by a ``skin``. Its surface is that of a mesh of tetrahedra fitted to
it, written as plane triangles.

**The tools** then cut it in the CAD kernel, as a machine would the rough part: the faces of the box
it passes, and the void zones, each with its own shape. What they leave are the exact planes and
cylinders of the zones, that CAD programs and
:func:`morphogen.interop.text_to_structure.check_design` recognize (a bore cut in triangles that
follow it would leave slivers along its edges; here the tools only cross them, and a corner of the
triangles that is close to the surface of a tool is moved into it first, by two fifths of a voxel at
most: a cut beside it would leave a tiny face). Those that are deeper in the tool already make room
for it, each in its order, up to the middle of a thin tool. A solid zone that comes after a void one
is joined with its own shape as well, before the faces of the box cut. Each piece that the supports
hold is a solid of the file. The kernel and the file are in millimetres, whatever the unit of the
design. A design that stands away from the origin is cut near it, and what is left is moved to its
place (``FAR``).

**What is smoothed before** (:func:`write_design`): inner corners are rounded to the radius of a
ball (``fillet``), flakes and spikes thinner than ``least`` are taken off, and the folds of the
triangles are ironed out (``iron``, :mod:`morphogen.mesh.folds`): a fold along the bottom of a
valley raises a stress there that the smooth body does not have.
"""

from __future__ import annotations

import itertools
import logging
import tempfile
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy import ndimage

from morphogen.mesh.surface import SurfaceMesh
from morphogen.optimization.solid_parts.body import DesignBody

__all__ = ["Blank", "write_design"]

log = logging.getLogger("morphogen")

#: How much thicker than the solid zones the blank is, in voxels
SKIN = 0.1
#: The smallest triangles of its surface, in voxels
FINEST = 1.0
#: The least distance between the surface of a tool and the corners of these triangles, in voxels
CLEAR = 0.2
#: Two triangles of its surface that face each other closer than this (degrees) are a slit.
_SLIT = 20.0
#: How far the blank goes beyond the faces of the box, in voxels
BEYOND = 1.0
#: A design whose middle is further than this from the origin, in diagonals of its box, is cut near
#: it, and its solids are moved back: the lengths of the CAD kernel are exact to 1e-7 mm, and it
#: loses a bore now and then from some ten diagonals on
FAR = 1.0


class Blank(DesignBody):
    """The rough part of a design ``body`` (see the module), its solid zones thicker by ``skin``,
    its inner corners rounded to the radius ``fillet`` and without what is thinner than ``least``
    between them (lengths)."""

    def __init__(self, body: DesignBody, skin: float, fillet: float = 0.0, least: float = 0.0):
        from morphogen.domain import Domain

        part = body.part
        beyond = BEYOND * np.asarray(part.spacing)
        size = np.asarray(part.size) + 2.0 * beyond
        origin = np.asarray(part.origin) - beyond
        super(DesignBody, self).__init__(Domain(size=tuple(size), origin=tuple(origin),
                                                periodic=False))  # fmt: skip
        self.design, self.part, self.skin = body.design, part, float(skin)
        # into the voids, whose voxels have the values of those around them, by a voxel and a half;
        # what is left of them is hollow when it is some voxels wide
        away = ndimage.distance_transform_edt(~part.inside, sampling=part.spacing)
        hollow = away > (BEYOND + 0.5) * part.edges[1]
        hollow = ndimage.binary_opening(hollow, iterations=2)
        self._field = body._field
        if hollow.any():
            out = ndimage.distance_transform_edt(~hollow, sampling=part.spacing)
            within = ndimage.distance_transform_edt(hollow, sampling=part.spacing)
            self._field = np.minimum(body._field, body._level + out - within)
        self._level = body._level
        voids = [k for k, z in enumerate(part.zones) if not z.material]
        self.first = voids[0] if voids else len(part.zones)
        self._rounded, self._opened = None, None
        if fillet > 0:
            # where two members pass at almost the diameter of the ball, a web much thinner than
            # they are is left between them, which would break: what a ball of half the radius
            # cannot fill goes (the design itself stays, see level_set_at)
            self._rounded = self._offset(float(fillet), (1.0, -1.5, 0.5))
        if least > 0:
            self._opened = self._offset(0.5 * float(least), (-1.0, 1.0))

    def _offset(self, radius: float, shifts):
        """Its function once its surface has moved by some ``shifts`` of a ``radius``, one after the
        other (outwards when positive): grown by it, then shrunk as much, it is closed by a ball,
        which leaves no inner corner sharper than it; the reverse takes off what the ball does not
        enter."""
        from morphogen.domain import Domain, Grid

        step = min(0.5 * self.part.edges[0], 0.4 * radius)
        beyond = 1.5 * radius + 3.0 * step
        shape = tuple(int(n) for n in np.ceil((self.domain.lengths + 2.0 * beyond) / step))
        origin = np.asarray(self.domain.origin) - beyond
        grid = Grid(Domain(size=tuple(step * np.array(shape)), origin=tuple(origin),
                           periodic=False), shape)  # fmt: skip
        axes = [o + (np.arange(n) + 0.5) * step for n, o in zip(shape, origin, strict=True)]
        points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        values = self.level_set_at(points).reshape(shape)
        band = int(np.ceil(1.5 * radius / step)) + 2
        for shift in shifts:
            values = _distance(values, grid, band) - shift * radius
        first = np.array([a[0] for a in axes])
        return lambda x: ndimage.map_coordinates(values, ((x - first) / step).T, order=1,
                                                 mode="nearest")  # fmt: skip

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        if self._opened is not None:  # the solid zones stay whole
            zones = [self._zone(sides, points) for _, sides in self._shapes]
            return np.clip(np.min([self._opened(points), *zones], axis=0), -reach, reach)
        out = super().level_set_at(points)
        if self._rounded is not None:
            out = np.minimum(out, self._rounded(points))
        return np.clip(out, -reach, reach)

    @cached_property
    def _shapes(self) -> list:
        out = []
        for k, zone in enumerate(self.part.zones[: self.first]):
            sides = {
                name: self._sampled(f) if zone.drawn else f for name, f in zone.sides().items()
            }
            out.append((k, {name: (lambda x, f=f: f(x) - self.skin) for name, f in sides.items()}))
        return out

    def implicit_tree(self, depth: float = 0.0):
        """One smooth surface: nothing asks for the edges where the zones meet the design."""
        from morphogen.models.trees import Tree

        return Tree.leaf("blank", lambda x, band: self.level_set_at(x), 1.0)

    def surface(self, size: float, mesher: str = "auto"):
        """Its closed surface, in triangles of ``size`` at most."""
        from morphogen.mesh.conforming import conforming_mesh, has_mmg

        edge, _ = self.part.edges
        if mesher == "stuffing" or (mesher == "auto" and not has_mmg()):
            return _without_slits(self.mesh(size, 1, mesher=mesher).body.surface)
        mesh = conforming_mesh(self, size=size, min_size=min(FINEST * edge, 0.5 * size),
                               hausdorff=0.2 * edge, phases="solid", order=1,
                               periodic=False)  # fmt: skip
        faces = (mesh := self._held(mesh)).free_faces()[:, :3]
        used, corners = np.unique(faces, return_inverse=True)
        return _without_slits(SurfaceMesh(mesh.nodes[used], corners.reshape(-1, 3)))


def _distance(values, grid, band: int) -> np.ndarray:
    """The distance to the surface where some ``values`` at the centres of the voxels of a ``grid``
    are zero, negative where they are, and that of ``band`` voxels beyond them."""
    from morphogen.image import VoxelImage
    from morphogen.mesh.distance import _band_distances
    from morphogen.mesh.surface import surface_mesh

    surface = surface_mesh(VoxelImage.from_grid(values, grid, name="distance"))
    near = np.full(values.shape, np.inf)  # the squares of the distances, close to the surface
    _band_distances(np.ascontiguousarray(surface.vertices, dtype=float),
                    np.ascontiguousarray(surface.faces, dtype=np.int64),
                    np.asarray(grid.origin, dtype=float), np.asarray(grid.spacing, dtype=float),
                    band, near)  # fmt: skip
    near = np.minimum(np.sqrt(near), band * float(min(grid.spacing)))
    return np.where(values < 0.0, -near, near)


def _without_slits(surface: SurfaceMesh, angle: float = _SLIT) -> SurfaceMesh:
    """A closed ``surface`` once its slits are filled: where two of its triangles face each other
    across an edge, less than an ``angle`` (degrees) apart, the tetrahedron between them joins the
    solid. A mesher leaves such cracks where an element without volume counts as outside."""
    x, faces = np.asarray(surface.vertices, dtype=float), np.asarray(surface.faces)
    filled, nodes = 0, len(x)
    for _ in range(100):
        t = np.arange(len(faces))
        ends = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        tip, own = np.concatenate([faces[:, 2], faces[:, 0], faces[:, 1]]), np.tile(t, 3)
        key, back = ends @ [nodes, 1], ends @ [1, nodes]
        order = np.argsort(key)
        at = np.minimum(np.searchsorted(key[order], back), len(key) - 1)
        other = order[at]
        single = np.unique(key, return_counts=True)
        alone = np.isin(key, single[0][single[1] == 1])  # (not where four triangles meet)
        pair = np.flatnonzero((key < back) & (key[other] == back) & alone & alone[other])
        a, b, c, d = *ends[pair].T, tip[pair], tip[other[pair]]
        along = x[b] - x[a]
        along /= np.linalg.norm(along, axis=1)[:, None]
        u, v = x[c] - x[a], x[d] - x[a]
        inner = np.einsum("ij,ij->i", np.cross(x[b] - x[a], u), v) > 0  # an inner corner
        u -= np.einsum("ij,ij->i", u, along)[:, None] * along
        v -= np.einsum("ij,ij->i", v, along)[:, None] * along
        cosine = np.einsum("ij,ij->i", u, v)
        cosine /= np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-300
        found = np.flatnonzero(inner & (cosine > np.cos(np.radians(angle))) & (c != d))
        free, new = np.ones(len(faces), dtype=bool), []
        for k in found[np.argsort(-cosine[found])]:  # the narrowest first
            pair_of = [own[pair[k]], own[other[pair[k]]]]
            if free[pair_of].all():
                free[pair_of] = False
                new += [(a[k], d[k], c[k]), (b[k], c[k], d[k])]
        if not new:
            break
        filled += len(new) // 2
        faces = np.vstack([faces[free], np.array(new, dtype=faces.dtype)])
        # two triangles back to back vanish
        turned = np.take_along_axis(
            faces, (faces.argmin(axis=1)[:, None] + np.arange(3)) % 3, axis=1
        )
        left: dict = {}
        for k, (p, q, r) in enumerate(turned.tolist()):
            if left.get((p, r, q)):
                left[p, r, q].pop()
            else:
                left.setdefault((p, q, r), []).append(k)
        faces = faces[sorted(k for rest in left.values() for k in rest)]
    if not filled:
        return surface
    log.info("slits of the surface filled by %d tetrahedra", filled)
    used, corners = np.unique(faces, return_inverse=True)
    return SurfaceMesh(x[used], corners.reshape(-1, 3))


def _cleared(vertices, tools, distance: float) -> np.ndarray:
    """The ``vertices`` without any within a ``distance`` of the surface of a tool: those closer
    are moved into it, beyond that depth, and those down to three times as deep give way to them,
    each in its order. At one depth, three of them could be on a line: a triangle without area. In a
    tool thinner than six times the distance they stop at its middle, at least as deep as the
    distance, or as a third of its thickness where that is less. ``tools``: the lists of the
    functions of their sides, negative within them."""
    x = np.array(vertices, dtype=float)
    for _ in range(3):  # what one tool moves may come close to another
        moved = False
        for sides in tools:
            within = np.flatnonzero(np.max([f(x) for f in sides], axis=0) < distance)
            ways = [_way_in(x[within], f, sides, distance) for f in sides]
            if not any((value > -(1.0 - 1e-9) * least).any() for value, _, least, _ in ways):
                continue
            moved = True
            for f in sides:
                value, inward, least, most = _way_in(x[within], f, sides, distance)
                go = -value < most
                depth = most - (most + value) * (most - least) / (most + distance)
                x[within[go]] += ((depth + value)[:, None] * inward)[go]
        if not moved:
            break
    return x


def _way_in(x, side, sides, distance: float) -> tuple:
    """From some points ``x``, the way into a tool through one of its ``sides``: the value of its
    function, the direction, and the depths between which those close to it are kept, the
    ``distance`` and three times as much, or less where the tool is thin."""
    value, step = side(x), 0.1 * distance * np.eye(3)
    gradient = np.stack([side(x + d) - side(x - d) for d in step], axis=1)
    length = np.linalg.norm(gradient, axis=1, keepdims=True)
    inward = -gradient / np.where(length > 0.0, length, 1.0)
    # three distances deep, how far is what ends the tool beyond: another side, or this one again
    deep = x + (value + 3.0 * distance)[:, None] * inward
    beyond = side(deep)
    for f in sides:
        nearer = f(deep)
        beyond = np.where(nearer > f(x) + 1e-3 * distance, np.maximum(nearer, beyond), beyond)
    most = np.clip(0.5 * (3.0 * distance - beyond), 0.0, 3.0 * distance)
    return value, inward, np.minimum(distance, most / 1.5), most


def _cylinder(occ, spec: dict, middle, reach: float) -> int | None:
    """A cylinder of a zone, as far as ``reach`` along its axis from its point next to ``middle``;
    None when it ends before."""
    from morphogen.structures.conditions import _direction

    axis = np.asarray(_direction(spec.get("axis", "z"), "cylinder"))
    centre = np.asarray(spec["center"], dtype=float)
    ends, here = [spec.get("from"), spec.get("to")], float((middle - centre) @ axis)
    low = here - reach if ends[0] is None else max(float(ends[0]), here - reach)
    high = here + reach if ends[1] is None else min(float(ends[1]), here + reach)
    if high <= low:
        return None
    start, along = centre + low * axis, (high - low) * axis
    radius, rounding = float(spec["radius"]), float(spec.get("round") or 0.0)
    tag = occ.addCylinder(*start, *along, radius)
    if rounding and (spec.get("from"), spec.get("to")) != (None, None):
        curves = set()
        for face in np.concatenate(occ.getSurfaceLoops(tag)[1]):
            for curve in np.concatenate(occ.getCurveLoops(int(face))[1]):
                at = (np.asarray(occ.getCenterOfMass(1, abs(int(curve)))) - centre) @ axis
                given = [float(e) for e in ends if e is not None]
                whole = occ.getMass(1, abs(int(curve))) > 1.5 * np.pi * radius
                if whole and np.abs(np.array(given) - at).min() < 1e-6 * reach:
                    curves.add(abs(int(curve)))
        if curves:
            ((_, tag),) = occ.fillet([tag], sorted(curves), [rounding])
    if spec.get("inner"):
        inner = occ.addCylinder(*start, *along, float(spec["inner"]))
        ((_, tag),) = occ.cut([(3, tag)], [(3, inner)])[0]
    return tag


def _half_space(occ, point, normal, reach: float) -> int:
    """A cube of edge ``2 reach`` whose face stands on a ``point``, on the side of a ``normal``."""
    normal = np.asarray(normal, dtype=float) / np.linalg.norm(normal)
    other = np.eye(3)[int(np.argmin(np.abs(normal)))]
    a = np.cross(normal, other)
    a /= np.linalg.norm(a)
    b = np.cross(normal, a)
    corners = [np.asarray(point) + reach * (i * a + j * b) for i, j in
               ((-1, -1), (1, -1), (1, 1), (-1, 1))]  # fmt: skip
    points = [occ.addPoint(*c) for c in corners]
    lines = [occ.addLine(points[k], points[(k + 1) % 4]) for k in range(4)]
    face = occ.addPlaneSurface([occ.addCurveLoop(lines)])
    ((_, tag),) = [t for t in occ.extrude([(2, face)], *(2.0 * reach * normal)) if t[0] == 3]
    return tag


def _placed(shape, scale: float, shift):
    """The shape of a zone once its lengths are multiplied by a ``scale``, then its points moved by
    a ``shift``."""
    if isinstance(shape, dict):
        return {k: v if v is None or k in ("axis", "normal") else
                np.add(scale * np.asarray(v, dtype=float), shift) if k in ("box", "center", "point")
                else _placed(v, scale, shift) for k, v in shape.items()}  # fmt: skip
    return scale * float(shape)


def _tools(session, zone, middle, reach: float, unit: str, shift) -> list[tuple[int, int]]:
    """The solids of a zone in the model of a ``session`` of gmsh, those without an end as far as
    ``reach`` from the ``middle`` of the part (in millimetres, the zone in a ``unit``), all moved by
    ``shift``."""
    from morphogen.io.cad import UNITS, _import, unit_name
    from morphogen.structures.conditions import _direction

    occ, middle = session.gmsh.model.occ, middle + shift
    shape = zone.shape if zone.drawn else _placed(zone.shape, UNITS[unit], shift)
    if "cylinder" in shape:
        tag = _cylinder(occ, shape["cylinder"], middle, reach)
        return [] if tag is None else [(3, tag)]
    if "box" in shape:
        low, high = shape["box"]
        return [(3, occ.addBox(*low, *(high - low)))]
    if "sphere" in shape:
        # in two halves: a STEP file may give a whole sphere that the box cuts back inside out
        centre, radius = shape["sphere"]["center"], shape["sphere"]["radius"]
        halves = [(3, occ.addSphere(*centre, radius, angle3=np.pi)) for _ in range(2)]
        occ.rotate(halves[1:], *centre, 0.0, 0.0, 1.0, np.pi)
        return halves
    if "beyond" in shape:
        normal = np.asarray(_direction(shape["beyond"]["normal"], "beyond"))
        above = float((middle - shape["beyond"]["point"]) @ normal)
        point = middle - np.clip(above, -reach, reach) * normal
        return [(3, _half_space(occ, point, normal, reach))]
    path = shape.get("file") or shape.get("outside")
    if path is None or unit_name(shape.get("unit", "millimeter")) != unit:
        raise ValueError(f"zone {zone.name}: a CAD file read in {unit}, the unit of the design, to "
                         "cut it")  # fmt: skip
    found = [t for t in _import(session, Path(path), "MM") if t[0] == 3]
    occ.translate(found, *shift)
    if "file" in shape:
        return found
    every = [(3, occ.addBox(*(middle - reach), *(2.0 * reach * np.ones(3))))]
    return occ.cut(every, found)[0]


def _triangles(part, mesher: str) -> float:
    """The largest triangles of the smooth surface of a part by default: 1.5 voxels, or one without
    MMG (the elements of the stuffing have one size, which a web of one voxel needs)."""
    from morphogen.mesh.conforming import has_mmg

    return (1.5 if mesher != "stuffing" and has_mmg() else 1.0) * part.edges[0]


def _near(low, high) -> np.ndarray:
    """What takes a box, from its corner ``low`` to its corner ``high``, near the origin when it is
    far from it (``FAR``)."""
    middle = 0.5 * (low + high)
    far = np.abs(middle).max() > FAR * np.linalg.norm(high - low)
    return -middle if far else np.zeros(3)


def _cut_body(session, body: DesignBody, joined, shift, *, size, skin, fillet: float,
              least: float, iron: bool, mesher: str, unit: str) -> list:  # fmt: skip
    """The solid of the ``body`` of a design in the model of a ``session`` of gmsh: its blank,
    cut, both moved by ``shift`` (in millimetres)."""
    from morphogen.io.cad import UNITS, _import
    from morphogen.io.printing import write_step
    from morphogen.mesh.folds import ironed

    occ, part = session.gmsh.model.occ, body.part
    edge, _ = part.edges
    size = _triangles(part, mesher) if size is None else float(size)
    blank = Blank(body, SKIN * edge if skin is None else skin, fillet, least)
    surface = blank.surface(size, mesher)
    if iron:
        surface = ironed(surface, blank.level_set_at, min(FINEST * edge, 0.5 * size))
    reach = float(np.linalg.norm(part.size)) + 2.0 * size
    low, high = np.asarray(part.origin), np.asarray(part.origin) + np.asarray(part.size)
    middle = 0.5 * (low + high)
    faces = [(a, side, corner[a]) for a in range(3) for side, corner in ((-1.0, low), (1.0, high))]
    # the faces of the box, the voids and what is joined, by functions negative within them
    tools = [[lambda x, a=a, side=side, at=at: side * (at - x[:, a])] for a, side, at in faces]
    tools += [[body._sampled(f) if z.drawn else f for f in z.sides().values()]
              for z in [*part.zones[blank.first :], *joined]]  # fmt: skip
    scale = UNITS[unit]  # to the millimetres of the kernel
    place, shift = shift, _near(scale * low, scale * high)  # (where it is cut)
    vertices = scale * _cleared(surface.vertices, tools, CLEAR * edge) + shift
    middle, reach = scale * middle, scale * reach
    with tempfile.TemporaryDirectory() as folder:
        rough = write_step(Path(folder) / "blank.step", [SurfaceMesh(vertices, surface.faces)])
        solids = [t for t in _import(session, rough, "MM") if t[0] == 3]
    span, cutters = [vertices.min(axis=0), vertices.max(axis=0)], []
    for zone in part.zones[blank.first :]:
        tools = _tools(session, zone, middle, reach, unit, shift)
        if zone.material and tools:
            if cutters:
                solids, cutters = _boolean(occ.cut, solids, cutters), []
            solids = _boolean(occ.fuse, solids, tools)
            for tool in tools:
                span += np.reshape(occ.getBoundingBox(*tool), (2, 3)).tolist()
        elif not zone.material:
            cutters += tools
    beyond = []
    for a, side, at in faces:  # those that the solids pass
        if (side * (np.array(span)[:, a] - scale * at - shift[a])).max() > 1e-6 * reach:
            point = np.where(np.arange(3) == a, scale * at, middle) + shift
            beyond.append((3, _half_space(occ, point, side * np.eye(3)[a], reach)))
    if cutters := beyond + cutters:
        solids = _boolean(occ.cut, solids, cutters)
    if np.any(place != shift):
        occ.translate(solids, *(place - shift))
    return solids


def _boolean(operation, solids, tools) -> list:
    """The solids that a ``fuse`` or a ``cut`` of gmsh gives. What they are made of stays in the
    model: to remove a solid of 20,000 faces takes gmsh minutes, far more than the operation."""
    made = operation(solids, tools, removeObject=False, removeTool=False)[0]
    return [t for t in made if t[0] == 3]


def _held(session, solids, bodies, scale: float, shift) -> list:
    """Those of some ``solids`` of the model, a ``scale`` times larger than the designs of the
    ``bodies`` and then moved by ``shift``, that the supports of these hold, or else the largest: a
    design may have several pieces, and the cuts leave crumbs."""
    if len(solids) < 2:
        return solids
    model, volumes, kept = session.gmsh.model, [], []
    model.occ.synchronize()
    first = scale * np.min([b.part.origin for b in bodies], axis=0)
    last = scale * np.max([np.add(b.part.origin, b.part.size) for b in bodies], axis=0)
    slack = 0.01 * scale * min(b.part.edges[0] for b in bodies)
    borne = [_borne(b.part, b.design.layout) for b in bodies]
    for solid in solids:
        low, high = np.reshape(model.occ.getBoundingBox(*solid), (2, 3)) - shift
        firm = any(_stands(model, solid, scale, shift, b.part, voxels, low, high)
                   for b, voxels in zip(bodies, borne, strict=True))  # fmt: skip
        kept += [solid] if firm else []
        # what a zone has far beyond the box is not of the body
        out = not firm and np.any((low < first - slack) | (high > last + slack))
        volumes.append(0.0 if out else model.occ.getMass(*solid))
    kept = kept or [solids[int(np.argmax(volumes))]]
    lost = sum(v for t, v in zip(solids, volumes, strict=True) if t not in kept)
    if lost > scale**3 * min(b.part.voxel for b in bodies):
        log.warning("%.2g %% of the volume of the CAD body is left out: no support holds it",
                    100.0 * lost / sum(volumes))  # fmt: skip
    return kept


def _borne(part, layout) -> np.ndarray:
    """The voxels of a layout at the supports of a part (n x 3): one of each patch of them that is
    held along the same axes in turn, those of a patch in any order."""
    held = (part.held @ [1, 2, 4]).reshape(np.add(part.shape, 1))
    axes = np.zeros(part.shape, dtype=np.int64)
    for corner in itertools.product((0, 1), repeat=3):
        axes |= held[tuple(slice(c, c + n) for c, n in zip(corner, part.shape, strict=True))]
    rng, voxels, turns = np.random.default_rng(0), [np.empty((0, 3), dtype=np.int64)], [[]]
    for along in range(1, 8):
        labels, count = ndimage.label(layout & (axes == along))
        for patch in range(1, count + 1):
            voxels.append(rng.permutation(np.argwhere(labels == patch)))
            turns.append(np.arange(len(voxels[-1])))
    return np.concatenate(voxels)[np.argsort(np.concatenate(turns), kind="stable")]


def _stands(model, solid, scale: float, shift, part, voxels, low, high) -> bool:
    """Whether the supports of a part hold a ``solid`` of the model, which its ``scale`` and then
    its ``shift`` leave in the box from ``low`` to ``high`` before this shift, by the centres of the
    ``voxels`` at these supports that it holds, in their order: once it has 1, 2, 4, 8... of them,
    and all."""
    centres = scale * part.centres()[tuple(voxels.T)]
    inside, found = np.zeros(part.shape, dtype=np.int64), 0
    for k in np.flatnonzero(np.all((centres > low) & (centres < high), axis=1)):
        if model.isInside(*solid, (centres[k] + shift).tolist()):
            inside[tuple(voxels[k])] = 1
            found += 1
            if found & (found - 1) == 0 and part._firm(inside, 1)[1]:
                return True
    return found > 0 and bool(part._firm(inside, 1)[1])


def write_design(design, path, *, size: float | None = None, skin: float | None = None,
                 fillet: float = 0.0, least: float = 0.0, iron: bool = False, joined=(),
                 mesher: str = "auto", unit: str = "millimeter") -> Path:  # fmt: skip
    """The CAD body (see the module) of a stiffness ``design``
    (:class:`~morphogen.optimization.solid_parts.optimizer.SolidPartDesign`, or its
    :class:`~morphogen.optimization.solid_parts.body.DesignBody`), or of several made one, in the
    file ``path`` (STEP, IGES or BREP, in millimetres): a solid, or several when the design has
    pieces that nothing joins. ``size``: the largest triangle of its smooth surface (1.5 voxels by
    default, one without MMG); ``skin``: the extra thickness of the solid zones, a length;
    ``fillet``: the least radius of the inner corners of the smooth surface (those that the tools
    leave have that of the ``round`` cylinders among the zones); ``least``: the least thickness of
    the design between the solid zones, which what is thinner leaves; ``iron``: whether the folds
    of the surface are ironed out (:func:`morphogen.mesh.folds.ironed`);
    ``joined``: solid zones (:class:`~morphogen.optimization.solid_parts.part.Zone` or their
    mappings) joined to it at the end, such as the links between the parts of a bracket designed
    one by one; ``mesher``: that of the smooth surface
    (:meth:`~morphogen.optimization.solid_parts.body.DesignBody.mesh`); ``unit``: that of the
    lengths of the design, its zones and these options (:data:`morphogen.io.cad.UNITS`), which the
    file has in millimetres."""
    from morphogen.io.cad import UNITS, _finish_step, _session, _write_shapes, unit_name
    from morphogen.optimization.solid_parts.part import Zone

    designs = list(design) if isinstance(design, (list, tuple)) else [design]
    bodies, unit = [d if isinstance(d, DesignBody) else d.body for d in designs], unit_name(unit)
    options = {"size": size, "skin": skin, "fillet": fillet, "least": least, "iron": iron,
               "mesher": mesher, "unit": unit}  # fmt: skip
    path, joined = Path(path), [Zone.from_config(z) for z in joined]
    with _session("morphogen_design") as session:
        occ = session.gmsh.model.occ
        session.number("Geometry.OCCParallel", 1)
        session.number("Geometry.OCCUnionUnify", 0)  # looks for faces to merge, for minutes
        scale = UNITS[unit]
        low = scale * np.min([b.part.origin for b in bodies], axis=0)
        high = scale * np.max([np.add(b.part.origin, b.part.size) for b in bodies], axis=0)
        middle, reach, shift = 0.5 * (low + high), np.linalg.norm(high - low), _near(low, high)
        solids = [t for b in bodies for t in _cut_body(session, b, joined, shift, **options)]
        links = [t for zone in joined for t in _tools(session, zone, middle, reach, unit, shift)]
        room = scale**3 * sum(np.prod(b.part.size) for b in bodies)
        room += sum(occ.getMass(*t) for t in links)
        if others := (solids[1:] if len(bodies) > 1 else []) + links:
            solids = _boolean(occ.fuse, [t for t in solids if t not in others], others)
        if not solids:
            raise ValueError("nothing is left of the design once its zones are cut")
        solids = _held(session, solids, bodies, scale, shift)
        if (volume := sum(occ.getMass(*t) for t in solids)) > (1.0 + 1e-6) * room:
            raise ValueError(f"the CAD kernel failed: solids of {volume:.4g} mm³ for a design in "
                             f"{room:.4g} mm³; another size of triangles may pass")  # fmt: skip
        if np.any(shift):
            occ.translate(solids, *-shift)
        _write_shapes(session, path, only=solids)
    if path.suffix.lower() in (".step", ".stp"):
        _finish_step(path, "millimeter", path.stem)
    return path
