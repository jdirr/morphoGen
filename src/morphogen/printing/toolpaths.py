"""Toolpaths of a part for additive manufacturing: its layers, the contours of their
sections and the lines that fill them, for the beam of powder bed fusion and of vat
photopolymerization, and for the beads of material extrusion and of directed energy
deposition (:func:`process_kind`).

:func:`toolpath` cuts a part (a realization of a model, or a voxel image of it) into
layers of the thickness of a process, from the bottom of its box, and traces each layer on
a grid of its plane (spacing ``resolution``: a quarter of the beam spot or a fifth of the
bead width by default, coarser when a layer would hold more than about four million
samples):

* the section of the solid at the mid-height of the layer: the implicit function of the
  solid sampled at the nodes of the grid when the structure has one
  (:meth:`~morphogen.models.base.Microstructure.implicit_at`), its voxels otherwise (a
  slab of voxels for a batch of layers, or the voxels of an image); the solid is cut by
  the box of the domain, a periodic cell printed as one cell;
* the signed distance to the boundary of the section in the plane (negative in the
  solid): the exact Euclidean feature transform of the grid
  (``scipy.ndimage.distance_transform_edt``) gives each node the nearest node of the
  boundary, and the distance is measured to the foot of the boundary at that node (one
  Newton step of the sampled function, or the crossing of the function along an edge of
  the grid where the step fails); near the iso-lines traced, the nearest of the feet of
  that node and of its eight neighbours on the boundary. Sub-pixel distances, within about
  a tenth of the spacing for smooth sections given by an implicit function, about half a
  spacing for voxels (their staircase): good enough at this resolution, a fraction of the
  spot or of the bead;
* the contours: iso-lines of that distance (marching squares, the saddle cells resolved
  by the mean of their corners), closed, counter-clockwise around the solid and clockwise
  around its holes (the solid on their left), the loops spanning less than two nodes of
  the grid dropped and the points in line merged. The first contour lies at the offset of
  the beam compensation (``offset``: the radius of the spot, half the bead), each further
  one deeper by the hatch distance (laser) or the bead width (extrusion);
* laser processes: hatches, lines of direction ``angle * k`` degrees in layer ``k`` (67
  degrees from one layer to the next by default) spaced by ``hatch``, clipped exactly to
  the inside of the last contour (the crossings of each line with its edges, paired
  along the line), those shorter than the spacing dropped, in a zig-zag (each line run
  the other way from the line before it);
* extrusion: ``perimeters`` loops (the first half a bead inside the boundary, the next
  ones a bead apart), then the infill, lines at +45 and -45 degrees in turn (``angle``:
  their rotation from one layer to the next, 90 degrees by default) spaced by the bead
  width divided by the density ``infill``, clipped to the last perimeter like the
  hatches, each line joined to the next into a polyline where its end lies within two
  spacings of the start of the next and the move between them stays inside. Other patterns
  of infill (``pattern``, :data:`morphogen.models.infills.PATTERNS`) lay the same length
  of bead at the same density: several families of lines in each layer (grid, triangles,
  trihexagon), families that shift with the height (cubic, octet, quarter cubic), the
  sections of a gyroid (iso-lines sampled on the grid of the layer, cut where they leave
  the inside), or the outline repeated inwards (concentric: closed polylines, their last
  point the first).

The paths of a layer are printed as traced unless ``order`` is given: the moves between
them, which print nothing (:meth:`Toolpath.travel`), are then shortened, as they can be
longer than the paths themselves in a lattice (:meth:`Toolpath.ordered`).

Lengths are in the unit of the part (``Domain.unit``, ``unit=`` otherwise, millimetres by
default); the limits of the process (:mod:`morphogen.printing.processes`), in metres, are
converted. The profiles carry the parameters of the Toolpath extension of 3MF in its units
(W, mm/s, mm): by default only the geometric ones known from the process (spot radius;
bead width and height), the powers and speeds given by ``profiles``.
:meth:`Toolpath.write` writes a toolpath to a 3MF package
(:func:`morphogen.io.printing.write_3mf`), as the point-by-point commands of NIST's testbed
(:func:`morphogen.io.xypt.write_xypt`) or as G-code
(:func:`morphogen.io.gcode.write_gcode`).
"""

from __future__ import annotations

import itertools
import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from morphogen.image import VoxelImage, _part_unit
from morphogen.kernels import travel as _travel
from morphogen.models import infills
from morphogen.printing.processes import Process, get_process, length_unit

log = logging.getLogger("morphogen")

#: The most samples of the grid of a layer (the resolution is coarsened beyond).
MAX_SAMPLES = 4_000_000
#: Samples of the grid across the beam spot (laser) and across the bead (extrusion).
SPOT_SAMPLES = 4
BEAD_SAMPLES = 5
#: The hatch distance as a fraction of the spot diameter when the process gives none.
HATCH_OF_SPOT = 0.7
#: The rotation of the hatches from one layer to the next (laser), degrees.
LASER_ROTATION = 67.0
#: The direction of the infill of the first layer and its rotation from one layer to the
#: next (extrusion), degrees: lines at +45 and -45 degrees in turn.
INFILL_START = 45.0
INFILL_ROTATION = 90.0
#: The parameters of the profiles of the Toolpath extension and their units.
PROFILE_PARAMETERS = {
    "laserpower": "W", "laserspeed": "mm/s", "jumpspeed": "mm/s", "laserfocus": "mm",
    "spotradius": "mm", "laserindex": "", "depositionspeed": "mm/s", "beadwidth": "mm",
    "beadheight": "mm", "prewaittime": "us", "postwaittime": "us",
}  # fmt: skip
#: The kinds of processes and the profiles of their contours and fillings.
KINDS = {"laser": ("contour", "hatch"), "extrusion": ("perimeter", "infill")}
#: The orders of the paths that shorten the travels (:meth:`Toolpath.ordered`).
ORDERS = ("ranks", "free")
#: The search of an order: the points looked at around each end of a path, the most sweeps
#: over a layer, the most changes of the points where its loops are entered.
_NEIGHBOURS, _SWEEPS, _PASSES = 8, 100, 10


@dataclass
class ToolpathLayer:
    """One layer of a toolpath, lengths in the unit of the part.

    ``ztop`` is the top of the layer; ``contours`` the closed loops (``(k, 2)`` arrays,
    the first point not repeated), counter-clockwise around the solid and clockwise around
    its holes, the outer ones (nearest the boundary) first, then the inner ones, each
    traced once; ``hatches`` the independent lines of a beam, ``(m, 2, 2)`` (start and
    end), in the order they are scanned; ``polylines`` the open paths of an extrusion
    (``(k, 2)`` arrays); ``angle`` the direction of the hatches or of the infill
    (degrees from x, modulo 180); the names of the profiles of the contours, the hatches
    and the polylines; ``ranks`` the rank of each contour from the boundary (0 for the
    outer ones; None: all 0).
    """

    ztop: float
    contours: list[np.ndarray] = field(default_factory=list)
    hatches: np.ndarray = field(default_factory=lambda: np.empty((0, 2, 2)))
    polylines: list[np.ndarray] = field(default_factory=list)
    angle: float = 0.0
    contour_profile: str = "contour"
    hatch_profile: str = "hatch"
    polyline_profile: str = "infill"
    ranks: list[int] | None = None

    def length(self) -> float:
        """The length of the paths of the layer: the contours closed, the hatches, the
        polylines with the moves that join their lines."""
        total = 0.0
        for c in self.contours:
            c = np.asarray(c, dtype=float)
            total += float(np.linalg.norm(np.roll(c, -1, axis=0) - c, axis=1).sum())
        h = np.asarray(self.hatches, dtype=float).reshape(-1, 2, 2)
        total += float(np.linalg.norm(h[:, 1] - h[:, 0], axis=1).sum())
        for p in self.polylines:
            total += float(
                np.linalg.norm(np.diff(np.asarray(p, dtype=float), axis=0), axis=1).sum()
            )
        return total

    def travel(self) -> float:
        """The length of the moves of the layer that print nothing, straight from the end
        of each path to the start of the next: the contours, the hatches, the polylines, in
        that order."""
        return _between(*_ends(self))

    def points(self) -> np.ndarray:
        """All the points of the layer, ``(n, 2)``."""
        parts = [np.asarray(c, dtype=float).reshape(-1, 2) for c in self.contours]
        parts += [np.asarray(p, dtype=float).reshape(-1, 2) for p in self.polylines]
        parts.append(np.asarray(self.hatches, dtype=float).reshape(-1, 2))
        return np.concatenate(parts)


@dataclass
class Toolpath:
    """The toolpath of a part: its layers (:class:`ToolpathLayer`, from the bottom up),
    lengths in ``unit``; ``layer`` the thickness of the layers; ``profiles`` the
    parameters of each profile in the units of the Toolpath extension of 3MF (laserpower
    in W; laserspeed, jumpspeed, depositionspeed in mm/s; spotradius, beadwidth,
    beadheight, laserfocus in mm); ``kind``: ``"laser"`` (contours and hatches) or
    ``"extrusion"`` (perimeters and polylines)."""

    unit: str
    layer: float
    layers: list[ToolpathLayer]
    profiles: dict[str, dict[str, float]] = field(default_factory=dict)
    kind: str = "laser"

    @property
    def zbottom(self) -> float:
        """The bottom of the first layer."""
        return float(self.layers[0].ztop) - float(self.layer) if self.layers else 0.0

    def length(self) -> float:
        """The length of all the paths (:meth:`ToolpathLayer.length`)."""
        return float(sum(lay.length() for lay in self.layers))

    def travel(self) -> float:
        """The length of the moves that print nothing, in the plane: those of the layers
        (:meth:`ToolpathLayer.travel`) and those from the end of a layer to the start of the
        next."""
        ends = [_ends(lay) for lay in self.layers]
        if not ends:
            return 0.0
        return _between(*(np.concatenate(points) for points in zip(*ends, strict=True)))

    def ordered(self, order: str = "ranks") -> Toolpath:
        """The same paths in an order that shortens the travels: from each path to the
        nearest one left, then runs of paths reversed or put elsewhere as long as that
        shortens the way (:mod:`morphogen.kernels.travel`), each layer from the end of the
        one before. The travel is never longer than that of this toolpath, but not proven
        the shortest.

        The contours are still traced before the hatches or the infill, wound as they
        were: each may start at another of its points (the seam of a bead moves). Hatches
        and polylines may be run from their other end, so that the hatches no longer follow
        a zig-zag. ``order``: ``"ranks"`` keeps the contours rank by rank, from the boundary
        inwards, as they are traced; ``"free"`` lets those of all ranks mix, which is
        shorter with several contours or perimeters.

        The order of the paths of a beam also sets where its heat accumulates, which is
        not looked at here."""
        _check_order(order)
        layers, position = [], None
        for lay in self.layers:
            lay, position = _ordered_layer(lay, order, position)
            layers.append(lay)
        new = replace(self, layers=layers)
        return new if new.travel() < self.travel() else self

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """The lower and upper corners of the box of the toolpath: x and y of its points
        (NaN when it has none), z from the bottom of the first layer to the top of the
        last."""
        points = [p for p in (lay.points() for lay in self.layers) if len(p)]
        top = float(self.layers[-1].ztop) if self.layers else 0.0
        if not points:
            return np.array([np.nan, np.nan, self.zbottom]), np.array([np.nan, np.nan, top])
        allp = np.concatenate(points)
        return np.append(allp.min(axis=0), self.zbottom), np.append(allp.max(axis=0), top)

    def to_slices(self) -> list[tuple[float, list[np.ndarray]]]:
        """The stack of the contours, ``[(ztop, polygons), ...]``, for the Slice extension
        of 3MF: the outer contours of each layer (rank 0), whose inside is the section of
        the part less the offset of the beam compensation. The inner contours, nested in
        them with the same orientation, would read as holes wound the wrong way."""
        out = []
        for lay in self.layers:
            ranks = lay.ranks if lay.ranks is not None else [0] * len(lay.contours)
            outer = [np.array(c, dtype=float) for c, r in zip(lay.contours, ranks, strict=True)
                     if r == 0]  # fmt: skip
            out.append((float(lay.ztop), outer))
        return out

    def write(self, path, *, mesh=None, title=None, metadata=None, seed=None, **options) -> Path:
        """The toolpath as a 3MF package (``.3mf``, :func:`~morphogen.io.printing.write_3mf`):
        with the surface ``mesh`` of the part when given, otherwise the box of the
        toolpath as a coarse mesh and its outer contours as slices (``seed``: the UUIDs of
        the package); or as G-code (``.gcode``, ``.gco`` or ``.nc``,
        :func:`~morphogen.io.gcode.write_gcode`), the title and the metadata as comments,
        with the ``options`` of G-code (speeds, power, commands of the source, filament,
        retraction, dwell...); or as the point-by-point commands of a laser (``.csv``, a file
        per layer, or ``.h5``, :func:`~morphogen.io.xypt.write_xypt`, with its ``options``:
        speeds, power, acceleration, rate, triggers...). Returns the file, the first of them
        when each layer has its own."""
        from morphogen.io.gcode import SUFFIXES, write_gcode
        from morphogen.io.xypt import SUFFIXES as COMMANDS
        from morphogen.io.xypt import write_xypt

        path = Path(path)
        suffix = path.suffix.lower()
        if suffix in SUFFIXES:
            if mesh is not None:
                raise ValueError("toolpath: a mesh is written to 3MF packages, not to G-code")
            return write_gcode(path, self, title=title, metadata=metadata, **options)
        if suffix in COMMANDS:
            if mesh is not None:
                raise ValueError("toolpath: a mesh is written to 3MF packages, not to commands")
            return write_xypt(path, self, title=title, metadata=metadata, **options)[0]
        if suffix != ".3mf":
            raise ValueError(
                f"toolpath: written to .3mf or G-code ({', '.join(SUFFIXES)}) files, or as the "
                f"commands of a laser ({', '.join(COMMANDS)}), got "
                f"{path.name!r}"
            )
        if options:
            raise ValueError(
                f"toolpath: {', '.join(sorted(options))}: options of G-code, not of 3MF packages"
            )
        from morphogen.io.printing import write_3mf

        bodies = None if mesh is None else [("part", mesh)]
        return write_3mf(path, bodies, toolpath=self, unit=self.unit, title=title,
                         metadata=metadata, seed=seed)  # fmt: skip

    def __repr__(self) -> str:
        contours = sum(len(lay.contours) for lay in self.layers)
        hatches = sum(len(lay.hatches) for lay in self.layers)
        polylines = sum(len(lay.polylines) for lay in self.layers)
        return (f"<Toolpath {self.kind}: {len(self.layers)} layers of {self.layer:.4g} "
                f"{self.unit}, {contours} contours, {hatches} hatches, {polylines} polylines, "
                f"length {self.length():.6g} {self.unit}>")  # fmt: skip


# -- the order of the paths ----------------------------------------------------------------


def _check_order(order: str) -> None:
    if order not in ORDERS:
        raise ValueError(f"toolpath: order is one of {', '.join(ORDERS)}, got {order!r}")


def _ends(layer: ToolpathLayer) -> tuple[np.ndarray, np.ndarray]:
    """The starts and the ends of the paths of a layer, ``(n, 2)``, as they are printed."""
    loops = [np.asarray(c, dtype=float).reshape(-1, 2) for c in layer.contours if len(c)]
    lines = [np.asarray(p, dtype=float).reshape(-1, 2) for p in layer.polylines if len(p)]
    hatches = np.asarray(layer.hatches, dtype=float).reshape(-1, 2, 2)
    corners = np.array([c[0] for c in loops]).reshape(-1, 2)
    starts = [corners, hatches[:, 0], np.array([p[0] for p in lines]).reshape(-1, 2)]
    ends = [corners, hatches[:, 1], np.array([p[-1] for p in lines]).reshape(-1, 2)]
    return np.concatenate(starts), np.concatenate(ends)


def _between(starts: np.ndarray, ends: np.ndarray) -> float:
    """The length of the moves from the end of each path to the start of the next."""
    return float(np.linalg.norm(starts[1:] - ends[:-1], axis=1).sum())


def _neighbours(a: np.ndarray, b: np.ndarray, closed: np.ndarray) -> np.ndarray:
    """The points near the entry (row ``2 i``) and the exit (``2 i + 1``) of each path, as
    :func:`morphogen.kernels.travel.improve` reads them."""
    points = np.stack([a, b], axis=1).reshape(-1, 2)
    ids = np.flatnonzero(~(np.repeat(closed, 2) & (np.arange(len(points)) % 2 == 1)))
    count = min(_NEIGHBOURS + 1, len(ids))
    near = np.full((len(points), count), -1, dtype=np.int64)
    found = cKDTree(points[ids]).query(points[ids], k=count)[1].reshape(len(ids), count)
    near[ids] = ids[found]
    return near


def _shortened(paths: list[np.ndarray], closed: bool, start: np.ndarray):
    """Paths, all closed or all open, in an order that shortens the moves from ``start``
    through them: their indices, the vertex where each is entered (0 or the last one for an
    open path) and the point where the last one ends."""
    n = len(paths)
    parts = paths if closed else [p[[0, -1]] for p in paths]
    points = np.ascontiguousarray(np.concatenate(parts))
    offsets = np.concatenate([[0], np.cumsum([len(p) for p in parts])])
    loops = np.full(n, closed)
    # from the nearest path to the nearest path, or as they are when that is shorter
    traced = (np.arange(n), offsets[:-1].copy())
    count = 0 if closed else min(_NEIGHBOURS, len(points))
    near = np.empty((len(points), count), dtype=np.int64)
    if count:
        near[:] = cKDTree(points).query(points, k=count)[1].reshape(len(points), count)
    ways = [_travel.nearest(points, offsets, loops, start, near), traced]
    exits = [e if closed else 2 * offsets[o] + 1 - e for o, e in ways]
    sequences = [
        (np.vstack([start, points[e]]), np.vstack([start, points[x]]))
        for (_, e), x in zip(ways, exits, strict=True)
    ]
    k = int(np.argmin([_travel.length(a, b) for a, b in sequences]))
    (order, entry), (a, b) = ways[k], sequences[k]
    tol = 1e-9 * max(float(np.ptp(points, axis=0).max()), 1e-300)
    for _ in range(_PASSES):
        fixed = np.full(n + 1, closed)
        fixed[0] = True  # the starting point
        near = _neighbours(a, b, fixed)
        items, flipped = _travel.improve(a, b, fixed, near, tol, _SWEEPS)
        order, entry = order[items[1:] - 1], entry[items[1:] - 1]
        if not closed:
            turned = flipped[items[1:]]
            entry = np.where(turned, 2 * offsets[order] + 1 - entry, entry)
            break
        if _travel.enter(a, b, order, points, offsets, loops, entry) <= n * tol:
            break
    first = np.where(entry > offsets[order], entry - offsets[order], 0)
    if not closed:
        first = np.where(first > 0, -1, 0)
    return order, first, b[-1]


def _ordered_layer(layer: ToolpathLayer, order: str, position):
    """A layer with its paths ordered (:meth:`Toolpath.ordered`) from ``position`` (None:
    the start of its first path), and where it ends."""
    starts, _ = _ends(layer)
    if not len(starts):
        return layer, position
    if position is None:
        position = starts[0]
    loops = [np.asarray(c, dtype=float).reshape(-1, 2) for c in layer.contours]
    ranks = np.asarray(layer.ranks or [0] * len(loops), dtype=np.int64)
    kept = np.array([k for k, c in enumerate(loops) if len(c)], dtype=np.int64)
    groups = [kept[ranks[kept] == r] for r in np.unique(ranks[kept])]
    if order == "free" and groups:
        groups = [kept]
    contours, new_ranks = [], []
    for group in groups:
        which, first, position = _shortened([loops[k] for k in group], True, position)
        for k, vertex in zip(group[which], first, strict=True):
            contours.append(np.roll(loops[k], -vertex, axis=0))
            new_ranks.append(int(ranks[k]))
    hatches = np.asarray(layer.hatches, dtype=float).reshape(-1, 2, 2)
    if len(hatches):
        which, first, position = _shortened(list(hatches), False, position)
        hatches = np.where((first < 0)[:, None, None], hatches[which, ::-1], hatches[which])
    lines = [np.asarray(p, dtype=float).reshape(-1, 2) for p in layer.polylines if len(p)]
    if lines:
        which, first, position = _shortened(lines, False, position)
        lines = [lines[k][::-1] if f < 0 else lines[k] for k, f in zip(which, first, strict=True)]
    ranks_ = None if layer.ranks is None else new_ranks
    return replace(layer, contours=contours, hatches=hatches, polylines=lines,
                   ranks=ranks_), position  # fmt: skip


# -- the section of the part in a layer ----------------------------------------------------


class _Section:
    """The function of the solid of a part (negative inside) on the grid of the plane of
    its layers, padded by a ring of nodes of void; the layers of the part."""

    def __init__(self, obj, solid, resolution: float | None, default: float, layer: float):
        from morphogen.models.base import Microstructure

        self.obj = obj
        self.solid = np.atleast_1d(np.asarray(solid))
        if isinstance(obj, VoxelImage):
            if resolution is not None:
                raise ValueError("resolution: a voxel image is traced on its own voxels")
            self.lower = np.asarray(obj.origin, dtype=float)
            self.upper = self.lower + np.asarray(obj.shape) * np.asarray(obj.spacing)
            self.nx, self.ny = obj.shape[0], obj.shape[1]
            self.hx, self.hy = float(obj.spacing[0]), float(obj.spacing[1])
            self.mode = "image"
        elif isinstance(obj, Microstructure):
            self.lower = np.asarray(obj.domain.lower, dtype=float)
            self.upper = np.asarray(obj.domain.upper, dtype=float)
            lx, ly = self.upper[:2] - self.lower[:2]
            h = _length(default if resolution is None else resolution, "resolution")
            h = max(h, math.sqrt(lx * ly / MAX_SAMPLES))
            self.nx, self.ny = max(1, math.ceil(lx / h - 1e-9)), max(1, math.ceil(ly / h - 1e-9))
            self.hx, self.hy = lx / self.nx, ly / self.ny
            self.mode = "implicit"
        else:
            raise TypeError("toolpath: a microstructure or a voxel image")
        self.layer = layer
        self.n_layers = max(1, round(float(self.upper[2] - self.lower[2]) / layer))
        # the nodes of the padded grid: the centres of the pixels and a ring of void
        self.x = self.lower[0] + (np.arange(self.nx + 2) - 0.5) * self.hx
        self.y = self.lower[1] + (np.arange(self.ny + 2) - 0.5) * self.hy
        x, y = self.x[:, None], self.y[None, :]
        self.box = np.maximum(np.maximum(self.lower[0] - x, x - self.upper[0]),
                              np.maximum(self.lower[1] - y, y - self.upper[1]))  # fmt: skip
        self.band = 4.0 * max(self.hx, self.hy)
        self._points: np.ndarray | None = None
        self._slab: tuple[int, np.ndarray] | None = None

    def values(self, k: int, zmid: float) -> np.ndarray:
        """The function of the solid in layer ``k`` (at height ``zmid``) on the padded
        grid, cut by the box of the part (the ring of void takes the function of the
        box)."""
        if self.mode == "implicit":
            phi = self._implicit(zmid)
            if phi is not None:
                return np.maximum(phi, self.box)
            self.mode = "voxels"
        if self.mode == "voxels":
            return np.maximum(self._binary(self._voxels(k)), self.box)
        data = np.asarray(self.obj.data)
        kz = math.floor((zmid - self.lower[2]) / self.obj.spacing[2])
        plane = data[:, :, min(max(kz, 0), data.shape[2] - 1)]
        if plane.dtype.kind != "f":
            return np.maximum(self._binary(np.isin(plane, self.solid)), self.box)
        if not np.all(np.isfinite(plane)):
            raise ValueError("toolpath: the image holds non-finite values")
        phi = np.full((self.nx + 2, self.ny + 2), -np.inf)
        phi[1:-1, 1:-1] = 0.5 - plane if self.obj.name == "fraction" else plane
        return np.maximum(phi, self.box)

    def _implicit(self, zmid: float) -> np.ndarray | None:
        shape = (len(self.x), len(self.y))
        if self._points is None:
            gx, gy = np.meshgrid(self.x, self.y, indexing="ij")
            self._points = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
        self._points[:, 2] = zmid
        phi = None
        for phase in self.solid.tolist():
            v = self.obj.implicit_at(int(phase), self._points, self.band)
            if v is None:
                return None
            v = np.asarray(v, dtype=float).reshape(shape)
            phi = v if phi is None else np.minimum(phi, v)
        return phi

    def _voxels(self, k: int) -> np.ndarray:
        """The solid of layer ``k`` from the voxels of a slab of layers (a batch of them),
        voxelized at the mid-heights of the layers: with the layers beyond the batch that the
        coats measured on the voxels look at (those of the box in a window, around it in a
        periodic box); periodic leaves one layer at a time, on cells as thick as the box; the
        other structures right only as a whole, all the layers at once."""
        from morphogen.domain import Domain, Grid
        from morphogen.viz.sections import _coats_reach, _only_whole, _slab, _wrapped_leaves

        if self._slab is None or not 0 <= k - self._slab[0] < self._slab[1].shape[2]:
            leaves = _wrapped_leaves(self.obj)
            reach = _coats_reach(self.obj, max(self.hx, self.hy, self.layer))
            beyond = math.ceil(reach / self.layer)
            start, batch = k, max(1, beyond, MAX_SAMPLES // (self.nx * self.ny))
            if (leaves and beyond) or _only_whole(self.obj, (self.nx, self.ny, self.n_layers)):
                start, batch, beyond, leaves = 0, self.n_layers, 0, False
            batch = min(batch, self.n_layers - start)
            first, last = start - beyond, start + batch + beyond
            most = batch + 2 * beyond  # layers held at once, away from the ends of the part
            if not self.obj.domain.periodic:
                first, last = max(first, 0), min(last, self.n_layers)
                most = min(most, self.n_layers)
            n, voxels = last - first, most * self.nx * self.ny
            if self._slab is None and voxels > 4 * MAX_SAMPLES:
                log.warning("toolpath: the voxels of this structure (%s) depend on those around "
                            "them: up to %d voxels in memory at once (fewer with a coarser "
                            "resolution)", self.obj.kind, voxels)  # fmt: skip
            size = (*(self.upper[:2] - self.lower[:2]), n * self.layer)
            origin = (self.lower[0], self.lower[1], self.lower[2] + first * self.layer)
            grid = Grid(Domain(size=size, origin=origin, periodic=False), (self.nx, self.ny, n))
            if leaves:
                grid = _slab(grid, 2, 0, thickness=float(self.obj.domain.lengths[2]))
            data = np.asarray(self.obj.voxelize(grid=grid).data)
            inside = data >= 0.5 if data.dtype.kind == "f" else np.isin(data, self.solid)
            self._slab = (start, inside[:, :, start - first : start - first + batch])
        start, inside = self._slab
        return inside[:, :, k - start]

    def _binary(self, inside: np.ndarray) -> np.ndarray:
        """A function of the solid from pixels on the padded grid: the distance from each
        pixel centre to the pixels of the other side, less half a pixel (negative
        inside)."""
        padded = np.pad(inside.astype(bool), 1, constant_values=False)
        if not padded.any():
            return np.full(padded.shape, self.band)
        sampling, half = (self.hx, self.hy), 0.5 * min(self.hx, self.hy)
        out = ndimage.distance_transform_edt(~padded, sampling=sampling) - half
        depth = ndimage.distance_transform_edt(padded, sampling=sampling) - half
        out[padded] = -depth[padded]
        return out

    def interpolated(self, values: np.ndarray, points: np.ndarray) -> np.ndarray:
        """The values given on the padded grid at points of the plane (bilinear)."""
        coords = [(points[:, 0] - self.x[0]) / self.hx, (points[:, 1] - self.y[0]) / self.hy]
        return ndimage.map_coordinates(values, coords, order=1, mode="nearest")


def _signed_distance(phi: np.ndarray, hx: float, hy: float, depths=()) -> np.ndarray | None:
    """The signed distance to the zero line of ``phi`` on its grid (node ``(i, j)`` at
    ``(i hx, j hy)``), negative where ``phi`` is; None when ``phi`` is nowhere negative.

    The nodes next to a node of the other side (the boundary nodes) get the foot of the
    line near them: a Newton step ``-phi grad(phi) / |grad(phi)|^2`` (central differences),
    or, where that step is longer than a spacing, the nearest crossing of ``phi`` along the
    edges to the nodes of the other side (linear interpolation). Every node then takes the
    distance to the foot of its nearest boundary node (the feature transform); the nodes
    within two spacings of the iso-lines at ``-depths`` take the nearest of the feet of
    that boundary node and of its eight neighbours on the boundary, which removes most of
    the excess of the first estimate (the foot of the nearest boundary node lies beside the
    nearest foot)."""
    inside = phi < 0
    if not inside.any():
        return None
    nx, ny = phi.shape
    boundary = np.zeros(phi.shape, dtype=bool)
    ex, ey = inside[1:, :] != inside[:-1, :], inside[:, 1:] != inside[:, :-1]
    boundary[1:, :] |= ex
    boundary[:-1, :] |= ex
    boundary[:, 1:] |= ey
    boundary[:, :-1] |= ey
    bi, bj = np.nonzero(boundary)
    p = phi[bi, bj]
    ip, im = np.minimum(bi + 1, nx - 1), np.maximum(bi - 1, 0)
    jp, jm = np.minimum(bj + 1, ny - 1), np.maximum(bj - 1, 0)
    gx = (phi[ip, bj] - phi[im, bj]) / np.maximum(ip - im, 1) / hx
    gy = (phi[bi, jp] - phi[bi, jm]) / np.maximum(jp - jm, 1) / hy
    g2 = gx * gx + gy * gy
    with np.errstate(divide="ignore", invalid="ignore"):
        sx = np.where(g2 > 0, -p * gx / g2, np.inf)
        sy = np.where(g2 > 0, -p * gy / g2, np.inf)
    newton = sx * sx + sy * sy <= max(hx, hy) ** 2
    fx, fy = bi * hx + np.where(newton, sx, 0.0), bj * hy + np.where(newton, sy, 0.0)
    rest = ~newton
    if rest.any():
        ri, rj, rp = bi[rest], bj[rest], p[rest]
        best = np.full(len(ri), np.inf)
        cx, cy = ri * hx + 0.0, rj * hy + 0.0
        for di, dj, h in ((1, 0, hx), (-1, 0, hx), (0, 1, hy), (0, -1, hy)):
            ni, nj = ri + di, rj + dj
            valid = (ni >= 0) & (ni < nx) & (nj >= 0) & (nj < ny)
            ni, nj = np.clip(ni, 0, nx - 1), np.clip(nj, 0, ny - 1)
            other = valid & (inside[ni, nj] != inside[ri, rj])
            with np.errstate(divide="ignore", invalid="ignore"):
                t = np.where(other, np.clip(rp / (rp - phi[ni, nj]), 0.0, 1.0), 0.0)
            dist = t * h
            better = other & (dist < best)
            best = np.where(better, dist, best)
            cx = np.where(better, ri * hx + di * dist, cx)
            cy = np.where(better, rj * hy + dj * dist, cy)
        fx[rest], fy[rest] = cx, cy
    lookup = np.full(phi.shape, -1, dtype=np.int64)
    lookup[bi, bj] = np.arange(len(bi))
    ni, nj = ndimage.distance_transform_edt(
        ~boundary, sampling=(hx, hy), return_distances=False, return_indices=True
    )
    foot = lookup[ni, nj]
    d = np.hypot(np.arange(nx)[:, None] * hx - fx[foot], np.arange(ny)[None, :] * hy - fy[foot])
    d = np.where(inside, -d, d)
    if len(depths):
        band = 2.0 * max(hx, hy)
        near = np.zeros(phi.shape, dtype=bool)
        for depth in depths:
            near |= np.abs(d + depth) <= band
        qi, qj = np.nonzero(near)
        ki, kj = ni[qi, qj], nj[qi, qj]
        x, y = qi * hx, qj * hy
        best = np.abs(d[qi, qj])
        for di, dj in itertools.product((-1, 0, 1), repeat=2):
            k = lookup[np.clip(ki + di, 0, nx - 1), np.clip(kj + dj, 0, ny - 1)]
            dist = np.hypot(x - fx[k], y - fy[k])
            best = np.where((k >= 0) & (dist < best), dist, best)
        d[qi, qj] = np.where(inside[qi, qj], -best, best)
    return d


# -- contours: marching squares ------------------------------------------------------------


def _case_table() -> tuple[np.ndarray, np.ndarray]:
    """For each case of a cell (bit ``k`` set when corner ``k`` is inside; corners
    counter-clockwise from ``(i, j)``), the edge where its segment starts and the edge
    where it ends (edge ``k`` joins corners ``k`` and ``k + 1``), the inside on its left:
    from the edge where the corners go from inside to outside counter-clockwise to the
    edge where they come back. The saddles (5 and 10) are resolved apart."""
    start, end = np.full(16, -1, dtype=np.int64), np.full(16, -1, dtype=np.int64)
    for case in range(1, 15):
        if case in (5, 10):
            continue
        ins = [(case >> k) & 1 for k in range(4)]
        start[case] = next(k for k in range(4) if ins[k] and not ins[(k + 1) % 4])
        end[case] = next(k for k in range(4) if not ins[k] and ins[(k + 1) % 4])
    return start, end


_START, _END = _case_table()


def _iso_loops(F: np.ndarray, x0: float, y0: float, hx: float, hy: float) -> list[np.ndarray]:
    """The closed iso-lines ``F = 0`` of a grid of values (node ``(i, j)`` at ``(x0 + i
    hx, y0 + j hy)``), ``F < 0`` inside and the nodes of the border outside: loops with the
    inside on their left (counter-clockwise around the inside, clockwise around holes), one
    point per edge of the grid they cross."""
    inside = F < 0
    nx, ny = F.shape
    case = (inside[:-1, :-1].astype(np.int64) + 2 * inside[1:, :-1] + 4 * inside[1:, 1:]
            + 8 * inside[:-1, 1:])  # fmt: skip
    ci, cj = np.nonzero((case > 0) & (case < 15))
    if not len(ci):
        return []
    cc = case[ci, cj]
    saddle = (cc == 5) | (cc == 10)
    si, sj, sc = ci[~saddle], cj[~saddle], cc[~saddle]
    ai, aj, ac = ci[saddle], cj[saddle], cc[saddle]
    centre = (F[ai, aj] + F[ai + 1, aj] + F[ai + 1, aj + 1] + F[ai, aj + 1]) < 0
    first = np.where(ac == 5, 0, 1)  # the edges from inside to outside: first, first + 2
    step = np.where(centre, 1, -1)  # to the next edge back inside, or to the previous one
    cell_i, cell_j = np.concatenate([si, ai, ai]), np.concatenate([sj, aj, aj])
    edge_s = np.concatenate([_START[sc], first, first + 2])
    edge_e = np.concatenate([_END[sc], (first + step) % 4, (first + 2 + step) % 4])
    n_h = (nx - 1) * ny  # edges along x, (i, j)-(i+1, j); then along y, (i, j)-(i, j+1)

    def ident(k):
        return np.select([k == 0, k == 1, k == 2],
                         [cell_i * ny + cell_j, n_h + (cell_i + 1) * (ny - 1) + cell_j,
                          cell_i * ny + cell_j + 1],
                         n_h + cell_i * (ny - 1) + cell_j)  # fmt: skip

    gs, ge = ident(edge_s), ident(edge_e)
    position = np.full(n_h + nx * (ny - 1), -1, dtype=np.int64)
    position[gs] = np.arange(len(gs))
    nxt = position[ge]
    if np.any(nxt < 0):  # pragma: no cover - the border of the grid is outside
        raise RuntimeError("marching squares: an open iso-line (the border must be outside)")
    # the point where each segment starts
    px, py = np.empty(len(gs)), np.empty(len(gs))
    along_x = gs < n_h
    e = gs[along_x]
    i, j = e // ny, e % ny
    t = F[i, j] / (F[i, j] - F[i + 1, j])
    px[along_x], py[along_x] = x0 + (i + t) * hx, y0 + j * hy
    e = gs[~along_x] - n_h
    i, j = e // (ny - 1), e % (ny - 1)
    t = F[i, j] / (F[i, j] - F[i, j + 1])
    px[~along_x], py[~along_x] = x0 + i * hx, y0 + (j + t) * hy
    # the loops: the cycles of the permutation ``nxt``, labelled by their least segment
    # (pointer jumping), and the rank of each segment from that one (list ranking)
    n = len(nxt)
    label, jump = np.arange(n), nxt.copy()
    while True:
        new = np.minimum(label, label[jump])
        if np.array_equal(new, label):
            break
        label, jump = new, jump[jump]
    end = (label == np.arange(n))[nxt]  # the segment before the least one of its loop
    succ, dist = np.where(end, np.arange(n), nxt), np.where(end, 0, 1)
    while True:
        hop = succ[succ]
        if np.array_equal(hop, succ):
            break
        dist, succ = dist + dist[succ], hop
    order = np.lexsort((-dist, label))
    points = np.column_stack([px[order], py[order]])
    return _split(points, np.flatnonzero(np.r_[True, np.diff(label[order]) != 0]))


def _split(points: np.ndarray, starts: np.ndarray) -> list[np.ndarray]:
    return [points[a:b] for a, b in itertools.pairwise(np.r_[starts, len(points)])]


def _cleaned(loops: list[np.ndarray], min_size: float) -> list[np.ndarray]:
    """The loops without their repeated points and the points in line with their
    neighbours, those spanning less than ``min_size`` (or of fewer than 3 points)
    dropped."""
    loops = [lp for lp in loops if len(lp) >= 3 and np.ptp(lp, axis=0).max() >= min_size]
    if not loops:
        return []
    lengths = np.array([len(lp) for lp in loops])
    points = np.concatenate(loops)
    first = np.repeat(np.cumsum(lengths) - lengths, lengths)
    last = first + np.repeat(lengths, lengths) - 1
    idx = np.arange(len(points))
    prev, nxt = np.where(idx == first, last, idx - 1), np.where(idx == last, first, idx + 1)
    e1, e2 = points - points[prev], points[nxt] - points
    n1, n2 = np.hypot(e1[:, 0], e1[:, 1]), np.hypot(e2[:, 0], e2[:, 1])
    cross = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    straight = (np.abs(cross) <= 1e-12 * n1 * n2) & ((e1 * e2).sum(axis=1) > 0)
    keep = (n1 > 0) & ~straight
    counts = np.bincount(np.repeat(np.arange(len(loops)), lengths)[keep], minlength=len(loops))
    out = _split(points[keep], np.cumsum(counts) - counts)
    return [lp for lp, c in zip(out, counts, strict=True) if c >= 3]


# -- hatches and infill ----------------------------------------------------------------------


def _lines(loops: list[np.ndarray], angle: float, spacing: float, centre: np.ndarray,
           shortest: float | None = None):  # fmt: skip
    """The lines of direction ``angle`` (degrees) spaced by ``spacing`` (at half-integer
    multiples of it from ``centre``) clipped to the inside of the loops: the segments
    ``(m, 2, 2)`` no shorter than ``shortest`` (the spacing by default), in a zig-zag, and
    the index of their line."""
    empty = (np.empty((0, 2, 2)), np.empty(0, dtype=np.int64))
    if not loops:
        return empty
    theta = math.radians(angle)
    u = np.array([math.cos(theta), math.sin(theta)])
    nrm = np.array([-math.sin(theta), math.cos(theta)])
    a = np.concatenate(loops) - centre
    b = np.concatenate([np.roll(lp, -1, axis=0) for lp in loops]) - centre
    ca, cb = a @ nrm, b @ nrm
    # line j at c = (j + 0.5) spacing; k(v), the last line at or below v: an edge crosses
    # the lines in (k(low), k(high)], each vertex of two edges counted once, so that each
    # line crosses the loops an even number of times
    ka = np.floor(ca / spacing - 0.5).astype(np.int64)
    kb = np.floor(cb / spacing - 0.5).astype(np.int64)
    lo, hi = np.minimum(ka, kb), np.maximum(ka, kb)
    counts = hi - lo
    total = int(counts.sum())
    if not total:
        return empty
    edge = np.repeat(np.arange(len(a)), counts)
    line = lo[edge] + 1 + np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
    tau = ((line + 0.5) * spacing - ca[edge]) / (cb[edge] - ca[edge])
    t = (a[edge] + tau[:, None] * (b[edge] - a[edge])) @ u
    order = np.lexsort((t, line))
    line, t = line[order], t[order]
    if not np.array_equal(line[0::2], line[1::2]):  # pragma: no cover - parity is exact
        raise RuntimeError("hatching: a line crosses the contours an odd number of times")
    line, t0, t1 = line[0::2], t[0::2], t[1::2]
    long = t1 - t0 >= (spacing if shortest is None else shortest)
    line, t0, t1 = line[long], t0[long], t1[long]
    if not len(line):
        return empty
    odd = (line - line.min()) % 2 == 1
    order = np.lexsort((np.where(odd, -t0, t0), line))
    line, t0, t1, odd = line[order], t0[order], t1[order], odd[order]
    ts, te = np.where(odd, t1, t0), np.where(odd, t0, t1)
    base = centre + ((line + 0.5) * spacing)[:, None] * nrm
    return np.stack([base + ts[:, None] * u, base + te[:, None] * u], axis=1), line


def _joined(segments: np.ndarray, line: np.ndarray, spacing: float, inside) -> list[np.ndarray]:
    """The lines of an infill joined into polylines: each to the next where they are on
    neighbouring lines, the end of one within two spacings of the start of the next and
    the move between them inside (``inside``: whether points are)."""
    if not len(segments):
        return []
    ends, starts = segments[:-1, 1], segments[1:, 0]
    near = (np.abs(np.diff(line)) == 1) & (np.linalg.norm(starts - ends, axis=1) <= 2 * spacing)
    if near.any():
        s = np.linspace(0.0, 1.0, 9)[1:-1]
        pts = ends[near][:, None, :] + s[None, :, None] * (starts - ends)[near][:, None, :]
        near[np.flatnonzero(near)] = inside(pts.reshape(-1, 2)).reshape(-1, len(s)).all(axis=1)
    groups = _split(np.arange(len(segments)), np.r_[0, np.flatnonzero(~near) + 1])
    return [segments[g].reshape(-1, 2) for g in groups]


def _cut(loops: list[np.ndarray], inside, shortest: float) -> list[np.ndarray]:
    """The parts of closed iso-lines where the function ``inside`` of their points is
    negative, as polylines ending where it vanishes along an edge (linear interpolation),
    those shorter than ``shortest`` dropped; a loop that never leaves is closed by its first
    point."""
    out = []
    for loop in loops:
        f = inside(loop)
        within = f < 0
        if within.all():
            out.append(np.vstack([loop, loop[:1]]))
            continue
        if not within.any():
            continue
        first = int(np.flatnonzero(~within)[0])  # start outside, so that no part wraps
        loop, f = np.roll(loop, -first, axis=0), np.roll(f, -first)
        loop, f = np.vstack([loop, loop[:1]]), np.append(f, f[0])
        within = f < 0
        change = np.flatnonzero(within[1:] != within[:-1])
        t = f[change] / (f[change] - f[change + 1])
        crossing = loop[change] + t[:, None] * (loop[change + 1] - loop[change])
        for k in range(0, len(change), 2):
            part = loop[change[k] + 1 : change[k + 1] + 1]
            out.append(np.vstack([crossing[k : k + 1], part, crossing[k + 1 : k + 2]]))
    return [p for p in out if np.linalg.norm(np.diff(p, axis=0), axis=1).sum() >= shortest]


class _Pattern:
    """The paths of an infill pattern other than the zig-zag in the layers of a part: beads
    of ``width`` laid at ``spacing`` (the distance between the lines of one family of the
    same density) inside the region at the depth ``level``, the lines from the point
    ``centre`` at the height ``base``; the loops of ``concentric`` from the depth ``first``."""

    def __init__(self, name, spacing, width, level, first, centre, base, rotation, section):
        self.name, self.spacing, self.width, self.level = name, spacing, width, level
        self.first = first
        self.centre, self.base, self.rotation, self.section = centre, base, rotation, section
        self.rise = infills.rise(name, spacing)

    def angle(self, k: int) -> float:
        return 0.0 if self.name == "gyroid" else INFILL_START + self.rotation * k

    def paths(self, k: int, zmid: float, d: np.ndarray, region: list[np.ndarray]):
        if self.name == "concentric":
            return self._concentric(d)
        phase = 0.0 if self.rise is None else (zmid - self.base) / self.rise
        if self.name == "gyroid":
            return self._gyroid(phase, d)
        families = infills.line_families(self.name, self.spacing, phase,
                                         direction=self.angle(k), width=self.width)  # fmt: skip
        out = []
        for f in families:  # _lines sets its lines at half-integer multiples of the pitch
            origin = self.centre + (f.shift - 0.5) * f.pitch * f.normal
            out += list(_lines(region, f.angle, f.pitch, origin, self.width)[0])
        return out

    def _gyroid(self, phase: float, d: np.ndarray) -> list[np.ndarray]:
        s = self.section
        period = infills.gyroid_period(self.spacing)
        x, y = (s.x - self.centre[0]) / period, (s.y - self.centre[1]) / period
        values = infills.gyroid_function(x[:, None], y[None, :], phase, 1.0)
        values[[0, -1], :] = values[:, [0, -1]] = 1.0  # the border outside closes the loops
        return _cut(_iso_loops(values, s.x[0], s.y[0], s.hx, s.hy),
                    lambda p: s.interpolated(d, p) + self.level, self.width)  # fmt: skip

    def _concentric(self, d: np.ndarray) -> list[np.ndarray]:
        s = self.section
        out, level = [], self.first
        while level < -float(d.min()):
            loops = _cleaned(_iso_loops(d + level, s.x[0], s.y[0], s.hx, s.hy), self.width)
            out += [np.vstack([lp, lp[:1]]) for lp in loops]
            level += self.spacing
        return out


# -- the toolpath ----------------------------------------------------------------------------


def _length(value, what: str) -> float:
    v = float(value)
    if not (math.isfinite(v) and v > 0):
        raise ValueError(f"toolpath: {what} must be a positive length, got {value!r}")
    return v


def _profiles(defaults: dict, given) -> dict[str, dict[str, float]]:
    out = {name: dict(params) for name, params in defaults.items()}
    for name, params in dict(given or {}).items():
        if not isinstance(params, Mapping):
            raise ValueError(f"profiles: {name!r} must map parameters to values")
        for key in params:
            if key not in PROFILE_PARAMETERS:
                raise ValueError(
                    f"profiles: {name!r}: unknown parameter {key!r}; the parameters are "
                    f"{', '.join(PROFILE_PARAMETERS)}"
                )
        out.setdefault(str(name), {}).update({k: float(v) for k, v in params.items()})
    return out


def _spacings(proc: Process, kind: str, unit: str, hatch, offset):
    """The distance between the contours and between the lines (laser: the hatch
    distance; extrusion: the bead width), the offset of the first contour, the default
    resolution and the spot diameter (None when unknown), in ``unit``."""
    lim = proc.lengths(unit)
    spot = lim["spot"]
    if kind == "laser":
        if spot is None and offset is None:
            raise ValueError(
                f"toolpath: the process {proc.name} gives no beam spot: give the offset (the "
                "beam compensation) and the hatch distance"
            )
        off = 0.5 * spot if offset is None else float(offset)
        diameter = spot if spot is not None else 2.0 * off
        given = hatch if hatch is not None else (lim["hatch"] or HATCH_OF_SPOT * diameter)
        spacing = _length(given, "hatch")
        resolution = (diameter if diameter > 0 else spacing) / SPOT_SAMPLES
    else:
        width = hatch if hatch is not None else (lim["hatch"] or spot)
        if width is None:
            raise ValueError(
                f"toolpath: the process {proc.name} gives neither a line distance nor a "
                "nozzle: give the bead width (hatch)"
            )
        spacing = _length(width, "bead width (hatch)")
        off = 0.5 * spacing if offset is None else float(offset)
        resolution = spacing / BEAD_SAMPLES
    if not (math.isfinite(off) and off >= 0):
        raise ValueError(f"toolpath: offset must be a length >= 0, got {offset!r}")
    return spacing, off, resolution, spot


def process_kind(process) -> str:
    """The kind of toolpath of a process: ``"extrusion"`` for the beads of material
    extrusion (MEX) and of directed energy deposition (DED), ``"laser"`` for the beam of
    powder bed fusion (PBF, the electron beam too) and of vat photopolymerization (VPP).
    Material jetting (MJT) and binder jetting (BJT) print whole layers through the nozzles
    of a print head: they have no toolpath (their slices describe their layers)."""
    proc = process if isinstance(process, Process) else get_process(process)
    category = proc.category.strip().upper()
    if category.startswith(("MEX", "DED")):
        return "extrusion"
    if category.startswith(("PBF", "VPP")):
        return "laser"
    raise ValueError(
        f"toolpath: {proc.name} ({proc.category}) prints whole layers through a print head, "
        "with no toolpath: write its slices, or give kind='laser' or 'extrusion'"
    )


def toolpath(
    obj,
    process,
    *,
    unit: str | None = None,
    layer: float | None = None,
    hatch: float | None = None,
    angle: float | None = None,
    contours: int = 1,
    offset: float | None = None,
    perimeters: int = 2,
    infill: float | None = None,
    pattern: str = "zigzag",
    overlap: float = 1.0,
    profiles: Mapping | None = None,
    resolution: float | None = None,
    solid=1,
    kind: str | None = None,
    order: str | None = None,
) -> Toolpath:
    """The toolpath of a part (a realization, or a voxel image of it: a phase image or a
    level set, traced on its own voxels) for ``process`` (a
    :class:`~morphogen.printing.processes.Process` or a name of
    :func:`~morphogen.printing.processes.get_process`); lengths in the unit of the part.

    Parameters
    ----------
    unit
        The unit of the part (by default that of its domain, else millimetres).
    layer
        The thickness of the layers (by default that of the process).
    hatch
        Laser: the distance between the hatches and between the contours (by default
        that of the process, else 0.7 times the spot diameter). Extrusion: the bead width
        (by default the distance between the lines of the process, else its nozzle).
    angle
        The rotation of the lines from one layer to the next, degrees: 67 for laser
        processes (the first layer along x), 90 for extrusion (the first layer at 45
        degrees: lines at +45 and -45 degrees in turn). The patterns of several families of
        lines do not turn by default (their walls stand one above the other), and those that
        follow the height or the outline take no angle.
    contours
        Laser: the number of contours (0: hatches only, clipped at the offset).
    offset
        The distance from the boundary to the first contour, the beam compensation (by
        default the radius of the spot; half the bead width for extrusion).
    perimeters
        Extrusion: the number of perimeters.
    infill
        Extrusion: the density of the infill (1: solid, the default; 0: none), the lines
        spaced by the bead width over it.
    pattern
        Extrusion: the pattern of the infill, one of :data:`morphogen.models.infills.
        PATTERNS`: ``"zigzag"`` (the default: lines turned from layer to layer, joined where
        they can be; those shorter than their spacing left out), ``"lines"`` (the same, each
        line its own path, down to the length of a bead width), ``"grid"``,
        ``"triangles"``, ``"trihexagon"``, ``"cubic"``, ``"quarter_cubic"``, ``"octet"``,
        ``"gyroid"`` or ``"concentric"`` (the loops after the last perimeter, one spacing
        apart).
    overlap
        Extrusion: how far the lines of the infill run into the last perimeter, as a
        fraction of the bead width: 1 (the default), up to its axis; 0, a bead short of it,
        so that the turns of the infill lie side by side with the perimeter. Without
        perimeters the lines end at the ``offset``; the loops of ``concentric`` do not move.
    profiles
        Parameters of the profiles in the units of the Toolpath extension (laserpower in W,
        laserspeed and jumpspeed in mm/s...), added to the default ones (laser: "contour"
        and "hatch" with their spotradius; extrusion: "perimeter" and "infill" with their
        beadwidth and beadheight).
    resolution
        The spacing of the grid of the layers (by default a quarter of the spot, or a
        fifth of the bead width).
    solid
        The phase or phases printed.
    kind
        ``"laser"`` (contours and hatches of a beam) or ``"extrusion"`` (perimeters and
        infill of beads), by default that of the process (:func:`process_kind`).
    order
        None (the default): the paths of a layer in the order they are traced. ``"ranks"``
        or ``"free"``: in one that shortens the travels between them, the contours still
        rank by rank from the boundary inwards or not (:meth:`Toolpath.ordered`).
    """
    if order is not None:
        _check_order(order)
    proc = process if isinstance(process, Process) else get_process(process)
    kind = kind or process_kind(proc)
    if kind not in KINDS:
        raise ValueError(f"kind: one of {', '.join(KINDS)}, got {kind!r}")
    for name, value in (("contours", contours), ("perimeters", perimeters)):
        if isinstance(value, bool) or int(value) != value or int(value) < 0:
            raise ValueError(f"toolpath: {name} must be a whole number >= 0, got {value!r}")
    density = 1.0 if infill is None else float(infill)
    if not 0.0 <= density <= 1.0:
        raise ValueError(f"toolpath: infill is a density from 0 to 1, got {infill!r}")
    pattern = infills.check_pattern(pattern)
    lines = pattern in ("zigzag", "lines")
    if kind == "laser" and pattern != "zigzag":
        raise ValueError("toolpath: pattern is that of the infill of an extrusion")
    if kind == "laser" and float(overlap) != 1.0:
        raise ValueError("toolpath: overlap is that of the infill of an extrusion")
    if angle is not None and (pattern in infills.RISING or pattern in ("gyroid", "concentric")):
        raise ValueError(f"toolpath: the pattern {pattern} does not turn between layers (angle)")
    default_rotation = LASER_ROTATION if kind == "laser" else INFILL_ROTATION if lines else 0.0
    rotation = default_rotation if angle is None else float(angle)
    if not math.isfinite(rotation):
        raise ValueError("toolpath: angle must be finite")
    unit = _part_unit(obj, unit)
    thickness = layer if layer is not None else proc.lengths(unit)["layer"]
    if thickness is None:
        raise ValueError(f"toolpath: the process {proc.name} gives no layer thickness: give layer")
    thickness = _length(thickness, "layer")
    spacing, offset_, default_resolution, spot = _spacings(proc, kind, unit, hatch, offset)
    section = _Section(obj, solid, resolution, default_resolution, thickness)
    names = KINDS[kind]
    mm = length_unit(unit) / 1e-3
    if kind == "laser":
        radius = 0.5 * spot if spot else offset_
        defaults = {name: {"spotradius": radius * mm} for name in names}
    else:
        defaults = {name: {"beadwidth": spacing * mm, "beadheight": thickness * mm}
                    for name in names}  # fmt: skip
    profile_map = _profiles(defaults, profiles)
    line_spacing = spacing if kind == "laser" else (spacing / density if density > 0 else 0.0)
    count = int(contours) if kind == "laser" else int(perimeters)
    levels = [offset_ + k * spacing for k in range(count)]
    clip_level = levels[-1] if levels else offset_
    if not 0.0 <= float(overlap) <= 1.0:
        raise ValueError(f"toolpath: overlap is a fraction from 0 to 1, got {overlap!r}")
    if kind == "extrusion" and levels:
        clip_level += (1.0 - float(overlap)) * spacing
    x0, y0, hx, hy = float(section.x[0]), float(section.y[0]), section.hx, section.hy
    min_size = 2.0 * max(hx, hy)
    centre = 0.5 * (section.lower[:2] + section.upper[:2])
    depths = [*levels, clip_level]
    other = None
    if pattern != "zigzag" and line_spacing > 0:
        first = levels[-1] + line_spacing if levels else offset_  # after the last perimeter
        other = _Pattern(pattern, line_spacing, spacing, clip_level, first, centre,
                         float(section.lower[2]), rotation, section)  # fmt: skip
        if pattern == "concentric":  # the levels of the infill need the refined distance too
            deepest = 0.5 * float(np.min(section.upper[:2] - section.lower[:2]))
            depths += np.arange(first, deepest, line_spacing).tolist()
    layers = []
    for k in range(section.n_layers):
        zmid = float(section.lower[2] + (k + 0.5) * thickness)
        direction = rotation * k if kind == "laser" else INFILL_START + rotation * k
        lay = ToolpathLayer(ztop=float(section.lower[2] + (k + 1) * thickness),
                            angle=float(direction % 180.0), contour_profile=names[0],
                            hatch_profile=names[1], polyline_profile=names[1],
                            ranks=[])  # fmt: skip
        layers.append(lay)
        d = _signed_distance(section.values(k, zmid), hx, hy, depths)
        if d is None:
            continue
        loops_at = {}
        for rank, level in enumerate(levels):
            loops_at[level] = _cleaned(_iso_loops(d + level, x0, y0, hx, hy), min_size)
            lay.contours += loops_at[level]
            lay.ranks += [rank] * len(loops_at[level])
        if line_spacing <= 0:
            continue
        region = loops_at.get(clip_level)
        if region is None:
            region = _cleaned(_iso_loops(d + clip_level, x0, y0, hx, hy), min_size)
        if other is not None:
            lay.angle = float(other.angle(k) % 180.0)
            lay.polylines = other.paths(k, zmid, d, region)
            continue
        segments, line = _lines(region, lay.angle, line_spacing, centre)
        if kind == "laser":
            lay.hatches = segments
            continue

        def inside(points, d=d):
            return section.interpolated(d, points) <= -clip_level + 0.5 * min(hx, hy)

        lay.polylines = _joined(segments, line, line_spacing, inside)
    path = Toolpath(unit=unit, layer=thickness, layers=layers, profiles=profile_map, kind=kind)
    return path if order is None else path.ordered(order)
