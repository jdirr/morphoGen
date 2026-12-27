"""Printed beads: the solid that extruded beads leave, with the gaps between them.

A part built by material extrusion is a stack of beads: a nozzle lays a filament of width
``w`` and height ``h`` along the paths of each layer, and what makes the part softer and
lighter than its material is the place that the beads leave between them. This module
builds that solid from the paths:

* the bead: a rounded rectangle ``w x h`` whose corners have the radius ``r = rounding h /
  2``, swept along its path, its ends round seen from above. ``rounding`` 1 (the default) is
  the rectangle with half-round sides that slicers take to turn a flow into a width; 0 is a
  sharp rectangle, whose beads side by side leave no gap. The area of the section is ``w h -
  (4 - pi) r^2`` (:func:`bead_area`; :func:`bead_width` and :func:`rounding_for_voids` invert
  it: the width that a flow gives, the rounding that leaves the voids of a weighed part);
* :class:`BeadStructure`: the beads of given paths (segments in the planes of the layers),
  their union exact at any resolution, the direction of the bead at each point for the
  materials that a nozzle orients (short fibres). :func:`morphogen.printing.beads.
  printed_solid` makes one of a toolpath or of a file of G-code;
* :class:`PrintedBeads`: the cell of the inside of a part, periodic: rasters turned from
  layer to layer, with an air gap or a density, or one of the infill patterns of
  :mod:`morphogen.models.infills`; :meth:`PrintedBeads.cell` gives the box of its period.

The beads touch along the flats of their sections, perfectly bonded there: beads of the
same layer along a flat of height ``h - 2 r`` (a line when ``rounding`` is 1), those of two
layers along the flats of width ``w - 2 r``. ``bonded_height`` and ``bonded_width`` give other
bonds, measured on a micrograph for instance: where they are larger than the flats, the gap
between the two beads is filled up to them (:meth:`PrintedBeads.with_voids` gives the
rounding that leaves the same voids); where they are smaller, the rest of the contact is a
joint without thickness, open, that an image does not show and that the stiffness keeps
through :meth:`BeadStructure.thin_gaps`. The material that crossing lines lay twice is
counted once (the solid is the union of the beads).

::

    import morphogen as mg

    beads = mg.models.PrintedBeads(width=0.5, height=0.25, angles=(45, -45), gap=0.25)
    cell = beads.cell()                       # a period: 1.06 x 1.06 x 0.5
    image = beads.generate(cell).voxelize(voxel_size=0.025)
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace
from typing import ClassVar

import numpy as np

from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.kernels import beads as kernel
from morphogen.models import infills
from morphogen.models.base import Microstructure, Model, param, register, register_kind

#: The largest relative change of a pitch, a direction or a height that makes a pattern
#: periodic in a box
TOLERANCE = 0.05
#: The names of the kinds of beads and their phases when they are kept apart
KINDS = {"perimeter": 1, "infill": 2}
_MAX_CELLS_PER_AXIS = 256
_MAX_CELLS = 2**22
_MAX_LAYERS = 100_000
#: The nodes along a period of the gyroid
_GYROID_NODES = 48


# -- the section of a bead -------------------------------------------------------------------


def _corner(height, rounding: float):
    rounding = float(rounding)
    if not 0.0 <= rounding <= 1.0:
        raise ValueError(f"rounding: from 0 (a rectangle) to 1 (half-round sides), got {rounding}")
    return 0.5 * rounding * np.asarray(height, dtype=float)


def bead_area(width, height, rounding: float = 1.0):
    """The area of the section of a bead, ``w h - (4 - pi) r^2``, ``r = rounding h / 2``."""
    return np.asarray(width) * np.asarray(height) - (4.0 - math.pi) * _corner(height, rounding) ** 2


def bead_width(area, height, rounding: float = 1.0):
    """The width of the bead of a given section ``area`` (the volume of material per unit
    length of path) and height: the inverse of :func:`bead_area`."""
    r = _corner(height, rounding)
    width = (np.asarray(area, dtype=float) + (4.0 - math.pi) * r**2) / np.asarray(height)
    if np.any(width < 2.0 * r * (1.0 - 1e-9)):
        raise ValueError("bead_width: a section too small for a bead of that height and rounding")
    return width


def rounding_for_voids(voids: float, width: float, height: float) -> float:
    """The rounding of beads laid side by side (their pitch the width ``w``) that leaves the
    volume fraction ``voids`` between them: ``(4 - pi) r^2 = voids w h``. A part weighed gives
    its voids. Beads of height ``h`` cannot leave more than ``(1 - pi / 4) h / w``."""
    voids = float(voids)
    if not 0.0 <= voids < 1.0:
        raise ValueError("voids: a volume fraction from 0 to 1")
    rounding = 2.0 * math.sqrt(voids * width * height / (4.0 - math.pi)) / height
    if rounding > 1.0 + 1e-9:
        most = (1.0 - 0.25 * math.pi) * height / width
        raise ValueError(f"voids: beads {width:g} x {height:g} side by side leave at most "
                         f"{most:.3g}, got {voids:g}")  # fmt: skip
    return min(rounding, 1.0)


def _slices(width: float, height: float, rounding: float, order: int = 48, *, at_height=(),
            at_width=()):  # fmt: skip
    """The widths of the section of a bead at the points of a quadrature over its height,
    their weights (of sum 1) and their distances to the middle of the bead: exact for the
    area, the round part by its angle, cut at the distances ``at_height`` and at the widths
    ``at_width``."""
    r = float(_corner(height, rounding))
    flat = 0.5 * height - r
    cuts = [0.0, 0.5 * math.pi]
    if r > 0.0:
        cuts += [math.asin(min(max((t - flat) / r, 0.0), 1.0)) for t in at_height]
        cuts += [math.acos(min(max(0.5 * (b - width) / r + 1.0, 0.0), 1.0)) for b in at_width]
    cuts = np.unique(cuts)
    x, w = np.polynomial.legendre.leggauss(order)
    half = 0.5 * np.diff(cuts)[:, None]
    angle, w = (cuts[:-1, None] + half * (x + 1.0)).ravel(), (half * w).ravel()
    core = np.unique([0.0, flat, *(min(t, flat) for t in at_height)])
    widths = [np.full(len(core) - 1, width), width - 2.0 * r + 2.0 * r * np.cos(angle)]
    weights = [2.0 * np.diff(core), 2.0 * r * np.cos(angle) * w]
    places = [0.5 * (core[1:] + core[:-1]), flat + r * np.sin(angle)]
    return np.concatenate(widths), np.concatenate(weights) / height, np.concatenate(places)


def _shared(first: float, second: float, offset: float) -> float:
    """The length common to two strips of widths up to 1 repeated with the period 1, their
    middles ``offset`` apart."""
    total = 0.0
    for k in (-1, 0, 1):
        d = offset % 1.0 + k
        lo, hi = max(-0.5 * first, d - 0.5 * second), min(0.5 * first, d + 0.5 * second)
        total += max(hi - lo, 0.0)
    return min(total, 1.0)


# -- the structure ---------------------------------------------------------------------------


class _Accelerator:
    """The segments of the beads (and their periodic images) in a grid of cells."""

    def __init__(self, micro: BeadStructure, band: float) -> None:
        from morphogen.kernels.raster import build_cells

        domain = micro.domain
        start, end = micro.start, micro.end
        reach = np.hypot(0.5 * micro.width, 0.5 * micro.height) + float(band)
        if micro.bonded and len(start):  # from a bond, which reaches into the corner of the other
            reach = reach + np.max(_corner(micro.height, micro.rounding))
        lo = np.minimum(start, end) - reach[:, None]
        hi = np.maximum(start, end) + reach[:, None]
        box_lo, box_hi = domain.lower - band, domain.upper + band
        index, offset = [], []
        lengths = domain.lengths
        shifts = [(0, 0, 0)]
        if domain.periodic and len(lo):  # as many images along each axis as reach the box
            m = np.ceil(np.max(hi - lo, axis=0) / lengths).astype(int) + 1
            shifts = itertools.product(*(range(-k, k + 1) for k in m))
        for shift in shifts:
            s = np.array(shift, dtype=float) * lengths
            keep = np.flatnonzero(np.all((hi + s >= box_lo) & (lo + s <= box_hi), axis=1))
            index.append(keep)
            offset.append(np.repeat(s[None], len(keep), axis=0))
        index, offset = np.concatenate(index), np.concatenate(offset)

        def taken(values, dtype=float):
            return np.ascontiguousarray(values[index], dtype=dtype)

        self.start = np.ascontiguousarray(start[index] + offset)
        self.end = np.ascontiguousarray(end[index] + offset)
        self.reach = taken(reach)
        # a billionth wider and higher, so that beads that touch leave no slit between them
        grown = 1.0 + 1e-9
        self.arrays = (taken(grown * micro.width), taken(grown * micro.height),
                       taken(_corner(micro.height, micro.rounding)), self.reach,
                       index.astype(np.int64), taken(micro.phase, np.int64))  # fmt: skip
        self.arrays += tuple(taken(v) if micro.bonded else np.empty(0) for v in micro.bonds())
        extent = np.asarray(box_hi - box_lo, dtype=float)
        size = np.array([np.median(micro.width), np.median(micro.width),
                         np.median(micro.height)]) if len(index) else extent  # fmt: skip
        n = np.clip(np.floor(extent / np.maximum(size, 1e-300)), 1, _MAX_CELLS_PER_AXIS)
        n = n.astype(np.int64)
        while np.prod(n) > _MAX_CELLS:
            n = np.maximum(1, n // 2)
        self.cell_n = n
        self.cell_lo = np.asarray(box_lo, dtype=float).copy()
        self.cell_h = extent / n
        self.offsets, self.items = build_cells(
            "segments", (self.start, self.end, self.reach), 0.0, self.cell_lo, self.cell_h, n
        )

    def args(self) -> tuple:
        return (self.offsets, self.items, self.start, self.end, *self.arrays)


@register_kind
class BeadStructure(Microstructure):
    """The beads laid along segments, each in the plane of the middle of its layer: their
    ``start`` and ``end`` (rows of 3 coordinates of the same height), their ``width`` and
    ``height`` (one value, or one per segment), the ``rounding`` of their sections, and their
    ``phase`` (one value, or one per segment; 1 by default) in the void (phase 0). In a
    periodic domain the segments are those of a period, clipped to it. Where beads of two
    phases overlap, the place is that of the lower phase, as of the bead laid first.

    ``bonded_width`` and ``bonded_height`` (one value, or one per segment; by default those of
    the flats that touch): the width over which the beads of two layers are bonded, at most
    that of the beads, and the height over which those of a layer are, at most theirs (see the
    module). Beads less than a hundredth of their size apart touch.

    The label of a point is the index of its segment, that of the void the last
    (:attr:`n_labels` - 1); :attr:`orientations` turns the axes of the material of each
    label: the axis 3 along the bead, the axis 1 along the height."""

    kind = "beads"
    has_labels = True
    #: The slope of the functions of the bonds; that of the beads is 1
    lipschitz = 2.0

    def __init__(self, domain, start, end, width, height, *, rounding: float = 1.0, phase=1,
                 names: dict[int, str] | None = None, bonded_width=None, bonded_height=None,
                 **kwargs) -> None:  # fmt: skip
        super().__init__(domain, **kwargs)
        self.start = np.ascontiguousarray(start, dtype=float).reshape(-1, 3)
        self.end = np.ascontiguousarray(end, dtype=float).reshape(-1, 3)
        n = len(self.start)
        if len(self.end) != n or not np.allclose(self.start[:, 2], self.end[:, 2]):
            raise ValueError("beads: as many ends as starts, each at the height of its start")
        self.width = np.broadcast_to(np.asarray(width, dtype=float), (n,)).copy()
        self.height = np.broadcast_to(np.asarray(height, dtype=float), (n,)).copy()
        self.phase = np.broadcast_to(np.asarray(phase, dtype=np.int64), (n,)).copy()
        self.rounding = float(rounding)
        corner = _corner(self.height, self.rounding)
        if n and not (self.height.min() > 0 and np.all(self.width >= 2 * corner * (1 - 1e-9))):
            raise ValueError("beads: positive heights, and widths of at least rounding x height")
        if n and not (self.phase.min() >= 1 and self.phase.max() <= 255):
            raise ValueError("beads: phases from 1 to 255")
        self.bonded_width, self.bonded_height = (
            None if v is None else np.broadcast_to(np.asarray(v, dtype=float), (n,)).copy()
            for v in (bonded_width, bonded_height))  # fmt: skip
        for name in ("bonded_width", "bonded_height"):
            v = getattr(self, name)
            if v is not None and n and not (np.isfinite(v).all() and v.min() >= 0.0):
                raise ValueError(f"beads: {name}: lengths of 0 or more")
        self._names = {0: "void", **{int(k): str(v) for k, v in (names or {1: "beads"}).items()}}
        self._accelerators: dict = {}

    # -- description -----------------------------------------------------------------------

    @property
    def n_segments(self) -> int:
        return len(self.start)

    @property
    def n_labels(self) -> int:
        """The labels: one per segment, and the void."""
        return self.n_segments + 1

    @property
    def matrix_label(self) -> int:
        return self.n_segments

    @property
    def cell_phases(self) -> np.ndarray:
        """The phase of each label (uint8)."""
        return np.append(self.phase, 0).astype(np.uint8)

    @property
    def orientations(self) -> np.ndarray:
        """Bunge angles (degrees) of the axes of the material of each label: the axis 3 along
        the bead, the axis 1 along the height; zeros for the void."""
        from morphogen.orientations import matrix_to_euler

        out = np.zeros((self.n_labels, 3))
        if self.n_segments:
            t = self.end - self.start
            norm = np.linalg.norm(t, axis=1, keepdims=True)
            t = np.where(norm > 0.0, t / np.where(norm > 0.0, norm, 1.0), [1.0, 0.0, 0.0])
            up = np.tile([0.0, 0.0, 1.0], (len(t), 1))
            out[:-1] = matrix_to_euler(np.stack([up, np.cross(t, up), t], axis=1))
        return out

    @property
    def bonded(self) -> bool:
        """Whether the bonds between the beads are given (or are the flats that touch)."""
        return self.bonded_width is not None or self.bonded_height is not None

    def flats(self) -> tuple[np.ndarray, np.ndarray]:
        """The width and the height of the flats of each bead, over which they touch."""
        corner = _corner(self.height, self.rounding)
        return self.width - 2.0 * corner, self.height - 2.0 * corner

    def bonds(self) -> tuple[np.ndarray, np.ndarray]:
        """The width bonded to the next layers and the height bonded to the beads of the same
        layer, for each bead: those given, at most its own, or its flats."""
        given = zip((self.bonded_width, self.bonded_height), self.flats(),
                    (self.width, self.height), strict=True)  # fmt: skip
        return tuple(flat if v is None else np.minimum(v, most) for v, flat, most in given)

    def implicit_phases(self) -> list[int]:
        return sorted({0, 1} | set(self.phase.tolist()))

    @property
    def phase_names(self) -> dict[int, str]:
        return {p: self._names.get(p, f"beads {p}") for p in self.implicit_phases()}

    def length(self) -> float:
        """The length of the paths."""
        return float(np.linalg.norm(self.end - self.start, axis=1).sum())

    def deposited_volume(self) -> float:
        """The volume of material laid along the paths, that of the crossings and overlaps
        counted each time (the ends of the beads and what fills the bonds left out)."""
        lengths = np.linalg.norm(self.end - self.start, axis=1)
        return float(np.sum(lengths * bead_area(self.width, self.height, self.rounding)))

    def summary(self) -> dict:
        heights = np.unique(np.round(self.start[:, 2], 9))
        return {
            "segments": self.n_segments,
            "layers": len(heights),
            "length": self.length(),
            "deposited_volume": self.deposited_volume(),
            "deposited_fraction": self.deposited_volume() / self.domain.volume,
        }

    # -- evaluations -----------------------------------------------------------------------

    def _accelerator(self, band: float) -> _Accelerator:
        key = round(float(band), 12)
        if key not in self._accelerators:
            self._accelerators.clear()
            self._accelerators[key] = _Accelerator(self, float(band))
        return self._accelerators[key]

    def _points(self, points, band: float):
        """Phase, label and the smallest functions of the beads of each phase at points."""
        pts = np.ascontiguousarray(points, dtype=float).reshape(-1, 3)
        if self.domain.periodic:
            pts = np.ascontiguousarray(self.domain.wrap(pts))
        phase = np.zeros(len(pts), dtype=np.uint8)
        label = np.zeros(len(pts), dtype=np.int32)
        depth = np.full((max(self.implicit_phases()), len(pts)), float(band))
        acc = self._accelerator(band)
        kernel.bead_points(*acc.args(), float(band), self.matrix_label, acc.cell_lo, acc.cell_h,
                           acc.cell_n, pts, phase, label, depth)  # fmt: skip
        return phase, label, depth

    def _grid(self, grid: Grid, band: float, *, phase=False, label=False, depth=False):
        shape = tuple(int(n) for n in grid.shape)

        def array(wanted, dims, dtype):
            return np.zeros(dims if wanted else (0,) * len(dims), dtype=dtype)

        out_phase = array(phase, shape, np.uint8)
        out_label = array(label, shape, np.int32)
        out_depth = array(depth, (max(self.implicit_phases()), *shape), np.float32)
        acc = self._accelerator(band)
        kernel.bead_grid(*acc.args(), float(band), self.matrix_label, acc.cell_lo, acc.cell_h,
                         acc.cell_n, np.asarray(grid.origin, dtype=float),
                         np.asarray(grid.spacing, dtype=float), np.asarray(shape, np.int64),
                         out_phase, out_label, out_depth)  # fmt: skip
        return out_phase, out_label, out_depth

    def _combined(self, depth: np.ndarray) -> dict[int, np.ndarray]:
        """The functions of the phases from the smallest distances ``D_p`` of the beads of
        each: ``phi_0 = -min_p D_p``, ``phi_p = max(D_p, -min_(q < p) D_q)``."""
        phases = [p for p in self.implicit_phases() if p]
        out, first = {}, None
        for p in phases:
            own = depth[p - 1]
            out[p] = own if first is None else np.maximum(own, -first)
            first = own if first is None else np.minimum(first, own)
        return {0: -first, **out}

    def phase_of(self, points) -> np.ndarray:
        """The phase of each point (uint8)."""
        return self._points(points, 0.0)[0]

    phases_at = phase_of

    def label_of(self, points) -> np.ndarray:
        """The label of each point (int32): its segment, or the void."""
        return self._points(points, 0.0)[1]

    def contains(self, points) -> np.ndarray:
        """Whether points lie in a bead."""
        return self._points(points, 0.0)[0] > 0

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        if ss == 1:
            phase = self._grid(grid, 0.0, phase=True)[0]
            return VoxelImage.from_grid(phase, grid, name="phase", metadata=self.image_metadata())
        if self.implicit_phases() != [0, 1]:
            raise ValueError("beads: one sample per voxel for several phases")
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        inside = self._grid(fine, 0.0, phase=True)[0] > 0
        nx, ny, nz = grid.shape
        data = inside.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def thin_gaps(self, shape=None, *, voxel_size=None, grid: Grid | None = None):
        """The voxels that a gap between two beads thinner than they are crosses, their centre
        in a bead or in the gap: the width of the gap at each (0 elsewhere), its normal and,
        where a gap of another direction crosses the voxel too, the direction of the line where
        they meet (zeros elsewhere): arrays of the shape of the grid, the last two with one
        more axis. Where rounded beads touch, the gap beside their contact is
        thinner than any voxel, and :meth:`voxelize`, which samples the centres, closes it:
        the stiffness across such beads needs :func:`morphogen.homogenization.gaps.gap_sample`.
        Where the beads are bonded over less than they touch, the joint beyond the bond is a
        gap too, of next to no width."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        spacing = np.asarray(grid.spacing, dtype=float)
        acc = self._accelerator(2.0 * float(np.linalg.norm(spacing)))

        width = np.zeros(grid.shape, dtype=np.float32)
        normal, edge = (np.zeros((*grid.shape, 3), dtype=np.float32) for _ in range(2))
        joints = any(np.any(b < flat * (1.0 - 1e-6))
                     for b, flat in zip(self.bonds(), self.flats(), strict=True))  # fmt: skip
        kernel.thin_gaps(*acc.args(), joints, acc.cell_lo, acc.cell_h, acc.cell_n,
                         np.asarray(grid.origin, dtype=float), spacing,
                         np.asarray(grid.shape, np.int64), width, normal, edge)  # fmt: skip
        return width, normal, edge

    def labels(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The label of each voxel: its segment, or the void."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        label = self._grid(grid, 0.0, label=True)[1]
        return VoxelImage.from_grid(label, grid, name="labels", metadata=self.image_metadata())

    def phase_level_set(self, phase, shape=None, *, voxel_size=None, grid: Grid | None = None):
        """The function of a phase: the signed distance to its beads (exact outside them),
        outside those of the phases before it; the void outside them all."""
        phase = int(phase)
        if phase not in self.implicit_phases():
            raise ValueError(f"phase {phase}: the phases are {self.implicit_phases()}")
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        band = 4.0 * float(np.max(grid.spacing)) + float(np.max(self.height, initial=0.0))
        data = self._combined(self._grid(grid, band, depth=True)[2].astype(float))[phase]
        return VoxelImage.from_grid(data.astype(np.float32), grid, name="level_set",
                                    metadata=self.image_metadata())  # fmt: skip

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The signed distance to the union of the beads, exact outside them (beside the bonds
        given, at most the distance)."""
        image = self.phase_level_set(0, shape, voxel_size=voxel_size, grid=grid)
        return image.with_data(-np.asarray(image.data))

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        band = float(reach) if np.isfinite(reach) else float(np.max(self.domain.lengths))
        return self._combined(self._points(points, band)[2])

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """The signed distance to the union of the beads at points, exact outside them."""
        return -self.phase_level_sets_at(points, reach)[0]

    # -- files -----------------------------------------------------------------------------

    def _geometry(self) -> dict:
        def compact(values):
            return values[:1].tolist() if len(values) and np.ptp(values) == 0 else values.tolist()

        n = self.n_segments
        return {
            "start": self.start.tolist(),
            "end": self.end.tolist(),
            "width": compact(self.width),
            "height": compact(self.height),
            "phase": compact(self.phase),
            "rounding": self.rounding,
            **{
                name: compact(getattr(self, name))
                for name in ("bonded_width", "bonded_height")
                if n and getattr(self, name) is not None
            },
            "names": {str(k): v for k, v in self._names.items() if k},
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        n = len(geometry["start"])
        width, height, phase = (geometry[k] if n else 1 for k in ("width", "height", "phase"))
        return cls(domain, geometry["start"], geometry["end"], width, height,
                   rounding=geometry["rounding"], phase=phase,
                   bonded_width=geometry.get("bonded_width"),
                   bonded_height=geometry.get("bonded_height"),
                   names={int(k): v for k, v in geometry["names"].items()}, **kwargs)  # fmt: skip


# -- the periodic cell -----------------------------------------------------------------------


def _whole(value: float, tolerance: float) -> int | None:
    """The whole number within ``tolerance`` (relative) of a positive value, or None."""
    n = round(value)
    return n if n >= 1 and abs(n - value) <= tolerance * value else None


def _recurrence(fraction: float) -> int:
    """The least number of times a shift by a fraction of a pitch repeats itself."""
    for m in range(1, 65):
        if abs(m * fraction - round(m * fraction)) < 1e-9:
            return m
    raise ValueError("stagger: a simple fraction of the pitch (0.5: half a pitch)")


@register
@dataclass(frozen=True)
class PrintedBeads(Model):
    """The inside of a part built by material extrusion: beads of ``width`` and ``height``
    (their section rounded by ``rounding``) laid along the lines of an infill ``pattern`` in
    layers of that height, in the void (see :mod:`morphogen.models.beads`).

    The pattern ``lines`` turns from layer to layer by the directions ``angles`` (degrees
    from x, repeated upwards), its beads ``width / infill`` apart, or ``gap`` apart from edge
    to edge (the air gap of slicers, negative to overlap them); ``stagger`` shifts each layer
    from the one below of the same direction by that fraction of the pitch (0.5: beads over
    the joints of the layer below). The others (:data:`morphogen.models.infills.PATTERNS`,
    all but ``concentric``) start from the first of the ``angles`` in every layer.

    ``bonded_width`` and ``bonded_height`` say how far the beads fuse with those of the next
    layers and with their neighbours of the same layer, beyond the flats of their sections or
    short of them (see the module); :meth:`with_voids` then finds the rounding that leaves the
    voids of a part.

    In a periodic domain the pitches, directions and heights are changed, by less than
    ``tolerance`` (relative), into periodic ones; :meth:`cell` gives the box of a period."""

    name = "printed_beads"
    phases: ClassVar[dict[int, str]] = {0: "void", 1: "beads"}
    has_level_set: ClassVar[bool] = True

    width: float = param(0.4, doc="The width of the beads")
    height: float = param(0.2, doc="The height of the beads, the thickness of the layers")
    pattern: str = param(
        "lines",
        doc="The pattern: lines (or zigzag), grid, triangles, trihexagon, cubic, "
        "quarter_cubic, octet or gyroid",
        kind="str",
    )
    infill: float = param(1.0, doc="The density: the area of beads laid over that of the layer")
    gap: float | None = param(
        None, doc="Lines: the air gap between the edges of the beads, instead of infill"
    )
    angles: tuple | None = param(
        None,
        doc="The directions of the lines, degrees from x: those of the layers in turn (lines; "
        "by default 45 and -45), or that of the first family (the others; by default 0)",
        kind="floats",
    )
    stagger: float = param(
        0.0, doc="Lines: the shift of a layer over the last one of its direction, in pitches"
    )
    rounding: float = param(
        1.0, doc="The rounding of the section: 1 for half-round sides, 0 for a rectangle"
    )
    bonded_width: float | None = param(
        None,
        doc="The width over which the beads of two layers are bonded, up to that of the "
        "beads; by default that of the flats that touch",
    )
    bonded_height: float | None = param(
        None,
        doc="The height over which two beads of a layer that touch are bonded, up to that "
        "of the beads; by default that of the flats that touch",
    )
    tolerance: float = param(
        TOLERANCE, doc="The largest relative change that makes the pattern periodic"
    )

    def _validate(self) -> None:
        if not (self.width > 0.0 and self.height > 0.0):
            raise ValueError("width, height: positive lengths")
        if self.width < self.rounding * self.height * (1.0 - 1e-9):
            raise ValueError("width: at least rounding x height")
        _corner(self.height, self.rounding)
        for name, most in (("bonded_width", self.width), ("bonded_height", self.height)):
            value = getattr(self, name)
            if value is not None and not 0.0 <= value <= most * (1.0 + 1e-9):
                raise ValueError(f"{name}: from 0 to the size of the beads, {most:g}")
        infills.check_pattern(self.pattern)
        if self.pattern == "concentric":
            raise ValueError("pattern: concentric follows the outline of a part, it has no cell")
        if not 0.0 < self.infill <= 1.0:
            raise ValueError("infill: a density above 0, up to 1")
        if self.gap is not None:
            if not self.straight:
                raise ValueError("gap: of the pattern lines; the others take their density infill")
            if self.infill != 1.0:
                raise ValueError("give infill or gap, not both")
            if not self.width + self.gap > 0.0:
                raise ValueError("gap: the beads must stay apart from one another's axis")
        if not self.straight and self.stagger:
            raise ValueError("stagger: of the pattern lines")
        _recurrence(self.stagger)
        if not 0.0 <= self.tolerance < 1.0:
            raise ValueError("tolerance: from 0 to 1")
        if not self.directions:
            raise ValueError("angles: at least one direction")

    # -- the pattern -----------------------------------------------------------------------

    @property
    def straight(self) -> bool:
        """Whether the pattern is a single family of lines in each layer."""
        return self.pattern in ("lines", "zigzag")

    @property
    def directions(self) -> tuple[float, ...]:
        if self.angles is None:
            return (45.0, -45.0) if self.straight else (0.0,)
        return tuple(float(a) for a in self.angles)

    @property
    def spacing(self) -> float:
        """The distance between the lines of a single family laying the same density."""
        return self.width / self.infill if self.gap is None else self.width + self.gap

    def _sequence(self) -> int:
        """The number of layers after which the pattern repeats (those of a fixed height)."""
        if self.straight:
            turns = [_recurrence(self._rank(k)[1] * self.stagger)
                     for k in range(len(self.directions))]  # fmt: skip
            return len(self.directions) * math.lcm(*turns)
        return 1

    def _rank(self, k: int) -> tuple[int, int, bool]:
        """How many of the directions before the ``k``-th run along it, how many of all, and
        whether it runs the other way than the first of them."""
        same = [abs(math.remainder(d - self.directions[k], 180.0)) < 1e-9
                for d in self.directions]  # fmt: skip
        first = self.directions[same.index(True)]
        back = abs(math.remainder(self.directions[k] - first, 360.0)) > 90.0
        return sum(same[:k]), sum(same), back

    def _families(self, layer: int, phase: float) -> tuple[infills.Family, ...]:
        """The families of lines of a layer."""
        if self.straight:
            turn, k = divmod(layer, len(self.directions))
            before, count, back = self._rank(k)
            shift = 0.5 + (turn * count + before) * self.stagger
            shift = (-shift if back else shift) % 1.0  # counted along the normal, which turns
            return (infills.Family(self.directions[k], self.spacing, shift),)
        return infills.line_families(self.pattern, self.spacing, phase,
                                     direction=self.directions[0], width=self.width)  # fmt: skip

    def cell(self, *, unit: str = "") -> Domain:
        """The smallest periodic box of the pattern: along x and y, the least lengths that
        hold whole numbers of pitches of every family of lines; along the height, the layers
        after which the pattern repeats, or the whole number of layers nearest to its rise, or
        to the first multiple of it that they fit within the ``tolerance``."""
        rise = infills.rise(self.pattern, self.spacing)
        if self.pattern == "gyroid":
            lx = ly = rise
        else:
            count = len(self.directions) if self.straight else 1
            families = [f for k in range(count) for f in self._families(k, 0.0)]
            lx, ly = (self._period([abs(f.normal[a]) / f.pitch for f in families]) for a in (0, 1))
        layers = self._sequence() if rise is None else self._rising(rise)
        return Domain(size=(lx, ly, layers * self.height), periodic=True, unit=unit)

    def _rising(self, rise: float) -> int:
        """The least number of layers that holds a whole number of rises, within the tolerance."""
        for turns in range(1, 1001):
            layers = max(1, round(turns * rise / self.height))
            if _whole(layers * self.height / rise, self.tolerance) == turns:
                return layers
        raise ValueError(f"printed_beads: no whole number of layers of {self.height:g} holds "
                         f"the rise {rise:g} of {self.pattern} within the tolerance "
                         f"{self.tolerance:g}")  # fmt: skip

    def _period(self, waves: list[float]) -> float:
        """The least length that holds a whole number of each of the wave numbers."""
        waves = [w for w in waves if w * self.width > 1e-9]
        if not waves:
            return self.spacing
        base = max(waves)
        for exact in (1e-9, 0.1 * self.tolerance):
            for m in range(1, 201):
                if all(_whole(w * m / base, exact) for w in waves):
                    return m / base
        raise ValueError("printed_beads: directions with no common period; give the domain")

    def _lines(self, layer: int, phase: float, domain: Domain):
        """The segments of the axes of the beads of a layer, in the plane."""
        lower, lengths = domain.lower[:2], domain.lengths[:2]
        margin = 0.0 if domain.periodic else self.width
        lo, hi = lower - margin, lower + lengths + margin
        if self.pattern == "gyroid":
            return self._gyroid(phase, domain, lo, hi)
        reach = float(np.hypot(*(hi - lo)))
        corners = np.array(list(itertools.product((lo[0], hi[0]), (lo[1], hi[1])))) - lower
        starts, ends = [], []
        for f in self._families(layer, phase):
            wave = f.normal / f.pitch
            if domain.periodic:
                whole = np.round(wave * lengths)
                change = float(np.hypot(*(whole / lengths - wave))) * f.pitch
                if change > self.tolerance:
                    raise ValueError(
                        f"printed_beads: a box of {lengths[0]:g} x {lengths[1]:g} changes the "
                        f"lines at {f.angle:g} degrees by {100 * change:.1f} % (more than "
                        f"{100 * self.tolerance:g} %); take the box of cell(), or multiples of it"
                    )
                wave = whole / lengths
            along = corners @ wave - f.shift
            j = np.arange(math.floor(along.min()), math.ceil(along.max()) + 1) + f.shift
            size = float(np.hypot(*wave))
            tangent = np.array([wave[1], -wave[0]]) / size
            foot = lower + (j / size**2)[:, None] * wave
            middle = 0.5 * (lo + hi)
            foot += ((middle - foot) @ tangent)[:, None] * tangent
            a, b, _ = infills.clip_segments(foot - reach * tangent, foot + reach * tangent, lo, hi)
            if domain.periodic:  # a line along the upper face is the one along the lower face
                kept = ~np.any(np.minimum(a, b) > hi - 1e-9 * lengths, axis=1)
                a, b = a[kept], b[kept]
            starts.append(a)
            ends.append(b)
        return np.concatenate(starts), np.concatenate(ends)

    def _gyroid(self, phase: float, domain: Domain, lo, hi):
        """The segments of a section of the gyroid."""
        period = np.full(2, infills.gyroid_period(self.spacing))
        if domain.periodic:
            count = [_whole(v, self.tolerance) for v in domain.lengths[:2] / period]
            if None in count:
                raise ValueError(f"printed_beads: a gyroid of period {period[0]:g} in a box of "
                                 f"{domain.lengths[0]:g} x {domain.lengths[1]:g}: take the box "
                                 "of cell(), or multiples of it")  # fmt: skip
            period = domain.lengths[:2] / count
        x, y = (np.linspace(lo[a], hi[a],
                            max(8, math.ceil(_GYROID_NODES * (hi[a] - lo[a]) / period[a])) + 1)
                for a in (0, 1))  # fmt: skip
        gx, gy = np.meshgrid((x - domain.lower[0]) / period[0], (y - domain.lower[1]) / period[1],
                             indexing="ij")  # fmt: skip
        return infills.level_segments(infills.gyroid_function(gx, gy, phase, 1.0), x, y)

    # -- the realization -------------------------------------------------------------------

    def generate(self, domain: Domain, seed=None) -> BeadStructure:
        self._check_domain(domain)
        size = float(domain.lengths[2])
        rise = infills.rise(self.pattern, self.spacing)
        thickness, turns = self.height, None
        if domain.periodic:
            count = _whole(size / self.height, self.tolerance)
            sequence = self._sequence()
            if count is None or count % sequence:
                raise ValueError(
                    f"printed_beads: a periodic box holds a multiple of {sequence} layers of "
                    f"{self.height:g}, not a height of {size:g}"
                )
            thickness = size / count
            if rise is not None:
                turns = _whole(size / rise, self.tolerance)
                if turns is None:
                    raise ValueError(f"printed_beads: the pattern {self.pattern} repeats after "
                                     f"{rise:g} along the height, not {size:g}")  # fmt: skip
        else:
            count = math.ceil(size / self.height - 1e-9)
        if count > _MAX_LAYERS:
            raise ValueError(f"printed_beads: more than {_MAX_LAYERS} layers")
        starts, ends = [], []
        for layer in range(count):
            z = (layer + 0.5) * thickness
            phase = 0.0 if rise is None else (turns * z / size if turns else z / rise)
            a, b = self._lines(layer, phase, domain)
            level = np.full((len(a), 1), domain.lower[2] + z)
            starts.append(np.hstack([a, level]))
            ends.append(np.hstack([b, level]))
        bond = self.bonded_height
        return BeadStructure(domain, np.concatenate(starts), np.concatenate(ends), self.width,
                             thickness, rounding=self.rounding, bonded_width=self.bonded_width,
                             bonded_height=None if bond is None else bond * thickness / self.height,
                             model=self, seed=None)  # fmt: skip

    @property
    def _section(self) -> tuple[float, float, float]:
        return self.width, self.height, self.rounding

    def _bonded_fraction(self) -> float:
        """The volume fraction of the lines with their bonds, exact: at each height, the strips
        of the section there, whole between beads side by side up to ``bonded_height``, and
        beyond, the part of the strips of ``bonded_width`` under or over those of the next
        layer."""
        p, h = self.spacing, self.height
        flat = 2.0 * float(_corner(h, self.rounding))
        wide = self.width - flat if self.bonded_width is None else self.bonded_width
        tall = h - flat if self.bonded_height is None else self.bonded_height
        widths, weights, places = _slices(*self._section, at_height=[0.5 * tall],
                                          at_width=[wide, p])  # fmt: skip
        own, bond = np.minimum(1.0, widths / p), min(1.0, wide / p)
        whole = (places <= 0.5 * tall) & (p <= (1.0 + kernel.TOUCH) * self.width)
        count, n = self._sequence(), len(self.directions)
        total = 0.0
        for layer in range(count):  # the half of each layer next to the one above it
            k, m = layer % n, (layer + 1) % n
            aligned = abs(math.remainder(self.directions[m] - self.directions[k], 180.0)) < 1e-9
            shift = self.stagger
            for sign in (1.0, -1.0):  # seen from below, then from above
                if aligned:
                    more = _shared(bond, bond, sign * shift) - np.array(
                        [_shared(min(o, bond), bond, sign * shift) for o in own])  # fmt: skip
                else:
                    more = np.maximum(bond - own, 0.0) * bond
                total += float(weights @ np.where(whole, 1.0, own + more))
        return total / (2 * count)

    def with_voids(self, voids: float) -> PrintedBeads:
        """The same beads, lines side by side or apart, with the rounding that leaves the volume
        fraction ``voids``, their bonds kept: a part weighed gives its voids and a micrograph its
        bonds. (:func:`rounding_for_voids` gives that of beads side by side bonded along their
        flats.)"""
        from scipy.optimize import brentq

        if not self.straight:
            raise ValueError("with_voids: of the pattern lines")

        def left(rounding: float) -> float:
            model = replace(self, rounding=rounding)
            return 1.0 - model.theory()["volume_fraction"] - float(voids)

        most = min(1.0, self.width / self.height)
        low, high = left(0.0), left(most)
        if abs(low) < 1e-12:
            return replace(self, rounding=0.0)
        if low * high > 0.0:
            raise ValueError(f"voids: these beads and bonds leave from {low + voids:.3g} to "
                             f"{high + voids:.3g}, got {voids:g}")  # fmt: skip
        return replace(self, rounding=float(brentq(left, 0.0, most, xtol=1e-12)))

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The volume fraction of the beads: of the lines and of the grid, exact (at each
        height, the share of the plane under strips of the width of the section there); of the
        others, the fraction laid, which counts their crossings each time. With bonds given,
        that of the lines alone."""
        laid = float(bead_area(self.width, self.height, self.rounding)) / self.height
        out = {"deposited_fraction": laid / self.spacing}
        widths, weights, _ = _slices(*self._section, at_width=[self.spacing])
        if self.bonded_width is not None or self.bonded_height is not None:
            if self.straight:
                out["volume_fraction"] = self._bonded_fraction()
        elif self.straight:
            out["volume_fraction"] = float(weights @ np.minimum(1.0, widths / self.spacing))
        elif self.pattern == "grid":
            free = np.maximum(0.0, 1.0 - widths / (2.0 * self.spacing))
            out["volume_fraction"] = float(1.0 - weights @ free**2)
        return out
