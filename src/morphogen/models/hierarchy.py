"""Hierarchical structures: models nested in the phases of others, at any number of scales.

A hierarchy is a list of levels, from the largest scale to the smallest. The first is a
realization of its model in the domain; each next one is a realization of its model in a
periodic cell, repeated through a phase of the level above (its ``fill``, phase 1 by
default): a point of that phase takes the phase of the cell at its local coordinates,
and so on down the levels — a lattice whose struts are lattices of struts, a foam whose
walls are porous, fibres made of fibrils, grains made of lamellae, four or five scales
deep (Lakes 1993; Rayneau-Kirkhope, Mao & Farr 2012; Meza et al. 2015). Any model is a
level: its parameters are in its own units, the cell of the next level given in them.

The local coordinates of a level are those of the level above, turned by its ``frame``
and divided by its ``scale`` (the size of its units in those of the level above: 1 when
its parameters are in the units of the domain, ``r`` for a copy ``r`` times smaller):

* ``global``: the axes of the domain, the cell translated at random;
* ``members``: the axes of the element of the level above that holds the point (a sphere
  or a segment of the structures made of them: struts, fibres, particles), each with its
  own random translation — the axis of a segment the third axis of the cell, so that the
  sub-structure runs along each strut and fibre, turned about it at random; a random
  rotation in a sphere;
* ``grains``: the orientation of the grain of a polycrystal (a tessellation) that holds
  the point — the cell is the crystal frame of the grain, as its Bunge angles say, or a
  random rotation where the grains have none;
* ``random``: a random rotation for each element of the level above (its spheres,
  segments or grains).

In the global frame, the cell of a level, at its scale, tiles the periodic box of the
level above (the domain, or the cell of that level): the hierarchy stays periodic. In the
others, each element carries its frame to its periodic images.

``generations`` repeats the last level, each copy ``ratio`` times smaller than the one
above it, in the same frame: self-similar structures (an octet truss whose struts are
octet trusses, and so on).

``branches`` fill other phases of the levels with other models: the levels form a tree.
A branch is a model in its periodic cell that fills the phase ``fill`` of the level
``level`` of the chain (0: the first; not the phase that the next level of the chain
fills), at its ``scale``, in its ``frame``, its phase 0 given the phase ``pores`` — the
tows of a fabric made of fibres and its matrix of a porous resin, the osteons of a bone
and its interstitial lamellae. A branch, as any level, may be a hierarchy itself: the
tree has any depth. Those of the last level of the chain are one level more (``depth``).

The phases: those of each level; the phase of the level above that a level fills is
replaced by the phases of that level, its phase 0 (the pores of the level) given the
phase ``pores`` (0 by default: the pores of every level the same phase); the other
phases are kept. A structure of 4 or 5 levels does not fit in a voxel image at the
resolution of its smallest one: the points are resolved one by one (:meth:`phases_at`),
``depth`` stops at a level (the points of the phase it fills keeping that phase: the
material of the levels below it, homogenized, see
:mod:`morphogen.homogenization.hierarchy`), and a voxel grid of a part of the domain
(:meth:`HierarchicalStructure.window`) shows its smaller levels at a finer resolution.

The levels are independent of one another (each translated at random): the volume
fraction of the phase 1 of a hierarchy whose levels fill their phase 1 is the product of
theirs, and its specific surface that of the intersection of independent random sets,
``S = sum_k S_k prod_(j != k) p_j`` (Matheron 1975), the surfaces of the levels in the
units of the domain.

References: R. Lakes, Nature 361 (1993) 511; D. Rayneau-Kirkhope, Y. Mao, R. Farr, Phys.
Rev. Lett. 109 (2012) 204301; L. R. Meza, A. J. Zelhofer, N. Clarke, A. J. Mateos,
D. M. Kochmann, J. R. Greer, Proc. Natl. Acad. Sci. 112 (2015) 11502; G. Matheron,
Random Sets and Integral Geometry (1975).
"""

from __future__ import annotations

import itertools
import logging
import math
from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar

import numpy as np

from morphogen._jit import njit, prange
from morphogen._utils import as_integer, as_number, as_numbers, check_keys, is_list
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.kernels import raster
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.implicit import (
    band_of,
    fractions_on,
    phase_function,
    phases_of,
    sampled_spacing,
)
from morphogen.orientations import euler_to_matrix, orthonormal_basis
from morphogen.seeding import SeedLike, make_rng, seed_from_description

log = logging.getLogger("morphogen")

#: How a level is oriented in the level above it
FRAMES = ("global", "members", "grains", "random")

#: The points resolved at once (memory)
_CHUNK = 1 << 18
#: The voxels along the smallest edge of the cell of a level, at its scale, that resolve
#: that level in a voxel image (:meth:`HierarchicalStructure.resolved_depth`)
RESOLVED = 8


# -- the elements of a level: the sphere, the segment or the grain that holds a point ----


@njit(parallel=True, cache=True)
def _owners(sc, sr, so, si, ga, gb, gr, round_caps, go, gi, cell_lo, cell_h, cell_n, pts, out):
    """The primitive of least signed distance at each point among those registered in its
    cell (spheres first, then segments, numbered on), -1 where none is."""
    ns = sc.shape[0]
    for p in prange(pts.shape[0]):
        x, y, z = pts[p, 0], pts[p, 1], pts[p, 2]
        cell = raster._cell_of(x, y, z, cell_lo, cell_h, cell_n)
        best, which = np.inf, -1
        for t in range(so[cell], so[cell + 1]):
            s = si[t]
            dx, dy, dz = x - sc[s, 0], y - sc[s, 1], z - sc[s, 2]
            d = math.sqrt(dx * dx + dy * dy + dz * dz) - sr[s]
            if d < best:
                best, which = d, s
        for t in range(go[cell], go[cell + 1]):
            s = gi[t]
            ax, ay, az = ga[s, 0], ga[s, 1], ga[s, 2]
            bx, by, bz = gb[s, 0], gb[s, 1], gb[s, 2]
            u = raster._segment_param(x, y, z, ax, ay, az, bx, by, bz)
            c = min(max(u, 0.0), 1.0)
            d = math.sqrt(raster._dist2_to_point_on_axis(x, y, z, ax, ay, az, bx, by, bz, c))
            d -= gr[s]
            if not round_caps and (u < 0.0 or u > 1.0):  # beyond a flat cap
                length = math.sqrt((bx - ax) ** 2 + (by - ay) ** 2 + (bz - az) ** 2)
                d = max(d, (-u if u < 0.0 else u - 1.0) * length)
            if d < best:
                best, which = d, ns + s
        out[p] = which


def _images(lower, upper, lo, hi, box: Domain, margin: float):
    """The primitives (their bounding boxes ``lo``, ``hi``) and the periodic shifts that
    bring them within ``margin`` of the box: their indices and their shifts."""
    lengths = box.lengths
    if not box.periodic:
        keep = np.flatnonzero(np.all((hi >= lower - margin) & (lo <= upper + margin), axis=1))
        return keep, np.zeros((keep.size, 3))
    span = np.max((hi - lo + 2 * margin) / lengths) if len(lo) else 0.0
    m = int(np.ceil(span)) + 1
    index, shift = [], []
    for k in itertools.product(range(-m, m + 1), repeat=3):
        s = np.array(k, dtype=float) * lengths
        keep = np.flatnonzero(
            np.all((hi + s >= lower - margin) & (lo + s <= upper + margin), axis=1)
        )
        if keep.size:
            index.append(keep)
            shift.append(np.broadcast_to(s, (keep.size, 3)))
    if not index:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 3))
    return np.concatenate(index), np.concatenate(shift)


class _Elements:
    """The elements of a realization (its spheres and segments, its grains, the segments
    of the yarns of a woven textile, or the visible leaves of dead leaves): the element
    that holds each point and the reference point of that element (the centre of a sphere
    or of a leaf, the start of a segment, the germ of a cell: the periodic image nearest
    the point), and the axis of each segment or spheroidal leaf (None for grains)."""

    def __init__(self, micro: Microstructure) -> None:
        self.micro = micro
        self.kind = None
        self.axes = None
        self.yarn_starts = None
        self.leaf_centers = None
        spheres = getattr(micro, "spheres", None)
        segments = getattr(micro, "segments", None)
        if spheres is not None and segments is not None:
            self.kind = "primitives"
            self.count = len(spheres) + len(segments)
            self._build(spheres, segments)
        elif hasattr(micro, "grain_of") and hasattr(micro, "germs"):
            self.kind = "grains"
            self.count = int(getattr(micro, "n_grains", len(micro.germs)))
        elif hasattr(micro, "label_of") and hasattr(micro, "yarns"):
            # the segments of the yarns of a textile: grains of their own orientations (the
            # axis 3 along the segment, the axis 1 across the width of its yarn)
            self.kind = "grains"
            self.count = int(micro.n_segments)
            starts, axes = [np.zeros((0, 3))], [np.zeros((0, 3))]
            for yarn in micro.yarns:
                start, end = yarn.ends()[:2]
                t = end - start
                starts.append(start)
                axes.append(t / np.linalg.norm(t, axis=1, keepdims=True))
            self.yarn_starts = np.concatenate(starts)
            self.axes = np.concatenate(axes)
        elif hasattr(micro, "leaf_of") and hasattr(micro, "centers"):
            # the visible leaves of dead leaves: grains of their orientations (the axis of
            # a spheroidal leaf for the frame of the members)
            self.kind = "grains"
            self.count = int(micro.n_leaves)
            self.leaf_centers = np.asarray(micro.centers, dtype=float).reshape(-1, 3)
            leaf_axes = getattr(micro, "axes", None)
            if leaf_axes is not None and float(getattr(micro, "aspect", 1.0)) != 1.0:
                t = np.asarray(leaf_axes, dtype=float).reshape(-1, 3)
                self.axes = t / np.linalg.norm(t, axis=1, keepdims=True)
        else:
            self.count = 0

    def _build(self, spheres, segments) -> None:
        box = self.micro.domain
        lower, upper = box.lower, box.upper
        if len(spheres):
            r = spheres.radii[:, None]
            si, ss = _images(lower, upper, spheres.centers - r, spheres.centers + r, box, 0.0)
        else:
            si, ss = np.zeros(0, dtype=np.int64), np.zeros((0, 3))
        if len(segments):
            lo, hi = segments.bounds()
            gi, gs = _images(lower, upper, lo, hi, box, 0.0)
        else:
            gi, gs = np.zeros(0, dtype=np.int64), np.zeros((0, 3))
        self.sphere_index, self.sphere_shift = si, ss
        self.segment_index, self.segment_shift = gi, gs
        self.centers = np.ascontiguousarray(spheres.centers[si] + ss)
        self.radii = np.ascontiguousarray(spheres.radii[si])
        self.start = np.ascontiguousarray(segments.start[gi] + gs)
        self.end = np.ascontiguousarray(segments.end[gi] + gs)
        self.seg_radii = np.ascontiguousarray(segments.radii[gi])
        self.round_caps = bool(segments.round_caps)
        self.n_spheres = len(spheres)
        typical = [2.0 * float(np.median(x)) for x in (self.radii, self.seg_radii) if x.size]
        lengths = box.lengths
        n = raster.cell_counts(lengths, min(typical, default=lengths.max()))
        self.cell_n, self.cell_lo, self.cell_h = n, lower.copy(), lengths / n
        self.s_off, self.s_items = raster.build_cells(
            "spheres", (self.centers, self.radii), 0.0, self.cell_lo, self.cell_h, n
        )
        self.g_off, self.g_items = raster.build_cells(
            "segments", (self.start, self.end, self.seg_radii), 0.0, self.cell_lo, self.cell_h, n
        )
        # the axis of each segment (zero for the spheres): the third axis of its frame
        axes = segments.end - segments.start
        norms = np.linalg.norm(axes, axis=1)
        self.axes = np.zeros((self.count, 3))
        if len(segments):
            self.axes[len(spheres) :] = axes / np.where(norms > 0, norms, 1.0)[:, None]

    def of(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The element of each point (-1 where none holds it) and the reference point of
        that element."""
        pts = np.ascontiguousarray(points, dtype=float).reshape(-1, 3)
        if self.yarn_starts is not None:  # the segments of the yarns of a textile
            labels = np.asarray(self.micro.label_of(pts), dtype=np.int64).reshape(-1)
            inside = (labels >= 0) & (labels < self.count)
            element = np.where(inside, labels, -1)
            origin = np.zeros_like(pts)
            d = pts[inside] - self.yarn_starts[labels[inside]]
            if self.micro.domain.periodic:
                lengths = self.micro.domain.lengths
                d -= lengths * np.rint(d / lengths)
            origin[inside] = pts[inside] - d
            return element, origin
        if self.leaf_centers is not None:  # the visible leaves of dead leaves
            leaves = np.asarray(self.micro.leaf_of(pts), dtype=np.int64).reshape(-1)
            inside = (leaves >= 0) & (leaves < self.count)
            element = np.where(inside, leaves, -1)
            origin = np.zeros_like(pts)
            d = pts[inside] - self.leaf_centers[leaves[inside]]
            if self.micro.domain.periodic:
                lengths = self.micro.domain.lengths
                d -= lengths * np.rint(d / lengths)
            origin[inside] = pts[inside] - d
            return element, origin
        if self.kind == "grains":
            micro = self.micro
            grains = np.asarray(micro.grain_of(pts), dtype=np.int64)
            cells = np.asarray(micro.cell_of(pts), dtype=np.int64)
            d = pts - micro.germs[cells]
            if micro.domain.periodic:
                lengths = micro.domain.lengths
                d -= lengths * np.rint(d / lengths)
            return grains, pts - d
        if self.kind != "primitives":
            return np.full(len(pts), -1, dtype=np.int64), np.zeros_like(pts)
        if self.micro.domain.periodic:
            pts = np.ascontiguousarray(self.micro.domain.wrap(pts))
        cover = np.empty(len(pts), dtype=np.int64)
        _owners(self.centers, self.radii, self.s_off, self.s_items, self.start, self.end,
                self.seg_radii, self.round_caps, self.g_off, self.g_items, self.cell_lo,
                self.cell_h, self.cell_n, pts, cover)  # fmt: skip
        element = np.full(len(pts), -1, dtype=np.int64)
        origin = np.zeros_like(pts)
        nc = len(self.centers)
        sphere = (cover >= 0) & (cover < nc)
        k = cover[sphere]
        element[sphere] = self.sphere_index[k]
        origin[sphere] = self.centers[k]
        segment = cover >= nc
        k = cover[segment] - nc
        element[segment] = self.n_spheres + self.segment_index[k]
        origin[segment] = self.start[k]
        return element, origin


# -- reading a phase at points --------------------------------------------------------------


class _Reader:
    """The phases of a realization and their functions at points, repeated periodically. A
    structure that does not know them there is read in an image of it: of ``texture`` voxels along
    the longest edge of its box, or for a grid as fine as its voxels (``spacing``, in the units of
    the structure), down to those of 256^3 in the box."""

    def __init__(self, micro: Microstructure, texture: int) -> None:
        self.micro = micro
        self.coarsest = float(np.max(micro.domain.lengths)) / int(texture)
        self.finest = float(micro.domain.volume) ** (1.0 / 3.0) / 256.0

    def _voxels(self, spacing: float) -> float:
        return min(self.coarsest, max(spacing, self.finest)) if spacing else 0.0

    def __call__(self, points: np.ndarray, spacing: float = np.inf) -> np.ndarray:
        points = self.micro._in_box(points)
        return phases_of(self.micro, points, self._voxels(spacing)).astype(np.uint8)

    @cached_property
    def phases(self) -> list[int]:
        return self.micro.implicit_phases()

    def function(self, phase: int, reach: float, spacing: float | None = None):
        """The function of a phase, to be called with points: exact within ``reach`` of its
        boundary (in a periodic cell, within half its smallest edge at most), infinite where there
        is none (the only phase of the structure, or one that it does not have). Without the
        ``spacing`` of a grid, NotImplementedError for the structures whose functions are those of
        grids only."""
        if phase not in self.phases or len(self.phases) == 1:
            value = -np.inf if phase in self.phases else np.inf
            return lambda points: np.full(len(points), value)
        voxels = None if spacing is None else self._voxels(spacing)
        box = self.micro.domain
        if not box.periodic:
            return phase_function(self.micro, phase, reach, voxels)
        if np.isfinite(reach):  # (else that of the kind: all of the cell, or a part of it)
            reach = min(reach, 0.5 * float(box.lengths.min()))
        function = phase_function(self.micro, phase, reach, voxels)
        return lambda points: function(box.wrap(points))


# -- the levels ------------------------------------------------------------------------------


@dataclass
class Level:
    """A level below the first of a hierarchy: the periodic ``cell`` (three edges, in
    the units of its model) in which its model is realized, its ``scale`` (the size of
    its units in those of the level above), its ``frame``, the phase of the level above
    it ``fill``s, the phase of its ``pores``, the random ``shift`` of its cell, and the
    rotation of each element of the level above (``rotations``: the rows of each the axes
    of the cell in the frame of the level above; None in the global frame) with a
    random shift of each (``shifts``); ``mapping``, the phase of the hierarchy of each
    phase of its model (by default its own number, ``pores`` for its phase 0)."""

    cell: np.ndarray
    scale: float
    frame: str
    fill: int
    pores: int
    shift: np.ndarray
    rotations: np.ndarray | None = None
    shifts: np.ndarray | None = None
    mapping: dict | None = None

    def label(self, phase: int) -> int:
        """The phase of the hierarchy of a phase of the model of the level."""
        if self.mapping and int(phase) in self.mapping:
            return int(self.mapping[int(phase)])
        return int(self.pores) if int(phase) == 0 else int(phase)

    def relabel(self, raw: np.ndarray) -> np.ndarray:
        """The phases of the hierarchy of the phases of the model (an array of them)."""
        table = np.arange(256, dtype=np.uint8)
        table[0] = self.pores
        for model_phase, phase in (self.mapping or {}).items():
            table[int(model_phase)] = int(phase)
        return table[np.asarray(raw, dtype=np.uint8)]

    def to_dict(self) -> dict:
        out = {"cell": self.cell.tolist(), "scale": self.scale, "frame": self.frame,
               "fill": self.fill, "pores": self.pores, "shift": self.shift.tolist()}  # fmt: skip
        if self.rotations is not None:
            out["rotations"] = self.rotations.reshape(-1, 9).tolist()
            out["shifts"] = self.shifts.tolist()
        if self.mapping:
            out["mapping"] = {str(k): int(v) for k, v in self.mapping.items()}
        return out

    @classmethod
    def from_dict(cls, data: dict) -> Level:
        rotations = data.get("rotations")
        return cls(
            np.asarray(data["cell"], dtype=float),
            float(data["scale"]),
            str(data["frame"]),
            int(data["fill"]),
            int(data["pores"]),
            np.asarray(data["shift"], dtype=float),
            None if rotations is None else np.asarray(rotations, dtype=float).reshape(-1, 3, 3),
            None if rotations is None else np.asarray(data["shifts"], dtype=float),
            {int(k): int(v) for k, v in data["mapping"].items()} if data.get("mapping") else None,
        )


@dataclass
class Branch:
    """A branch of a hierarchy: the realization ``part`` of its model in its cell, which
    fills a phase of the level ``at`` of the chain (0: the first) as its :class:`Level`
    says (the phase it fills, its scale, frame and pores, the rotations of the elements of
    that level)."""

    at: int
    level: Level
    part: Microstructure

    def to_dict(self) -> dict:
        return {"at": self.at, "level": self.level.to_dict(), "part": self.part.to_dict()}

    @classmethod
    def from_dict(cls, data: dict) -> Branch:
        return cls(int(data["at"]), Level.from_dict(data["level"]),
                   Microstructure.from_dict(data["part"]))  # fmt: skip


def _random_rotations(rng: np.random.Generator, n: int) -> np.ndarray:
    """``n`` rotations uniform on SO(3) (the rows of each: the axes of a frame)."""
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1)[:, None]
    w, x, y, z = q.T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], axis=1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], axis=1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=1),
    ], axis=1)  # fmt: skip


def _frames(level: Level, above: Microstructure, elements: _Elements, rng) -> None:
    """The rotations and the shifts of the elements of the level above (see the module)."""
    if level.frame == "global":
        return
    n = elements.count
    if elements.kind is None:
        raise ValueError(
            f"frame {level.frame!r}: the level above has no elements (spheres, segments or "
            "grains); take the frame 'global'"
        )
    if level.frame == "grains" and elements.kind != "grains":
        raise ValueError("frame 'grains': the level above is not a polycrystal (a tessellation), "
                         "a woven textile or dead leaves")  # fmt: skip
    if level.frame == "members" and elements.axes is None:
        raise ValueError("frame 'members': the level above is not made of spheres or segments "
                         "(or the yarns of a woven textile)")  # fmt: skip
    count = max(n, 1)
    rotations = _random_rotations(rng, count)
    if level.frame == "members":
        axes = elements.axes
        along = np.linalg.norm(axes, axis=1) > 0  # the segments
        if np.any(along):
            t = axes[along]
            e1, e2 = orthonormal_basis(t)
            spin = rng.uniform(0.0, 2.0 * np.pi, len(t))
            c, s = np.cos(spin)[:, None], np.sin(spin)[:, None]
            rotations[along] = np.stack([c * e1 + s * e2, -s * e1 + c * e2, t], axis=1)
    elif level.frame == "grains":
        euler = getattr(above, "orientations", None)
        if euler is not None:
            grains = euler_to_matrix(np.asarray(euler, dtype=float).reshape(-1, 3))
            rotations[: min(len(grains), count)] = grains[:count]
    level.rotations = rotations
    level.shifts = rng.uniform(0.0, 1.0, (count, 3)) * level.cell


@register_kind
class HierarchicalStructure(Microstructure):
    """A realization of a hierarchy: the realization of each level (the first in the
    domain, the others in their periodic cells) and their :class:`Level` (see the
    module)."""

    kind = "hierarchy"
    pointwise = True  # its levels read at the points one by one

    def __init__(self, domain: Domain, parts, levels, texture: int = 32, branches=(),
                 **kwargs) -> None:  # fmt: skip
        super().__init__(domain, **kwargs)
        self.parts = list(parts)
        self.levels = list(levels)
        if len(self.parts) != len(self.levels) + 1:
            raise ValueError("a hierarchy: one level below each realization but the first")
        self.texture = int(texture)
        self.branches = [b if isinstance(b, Branch) else Branch.from_dict(b) for b in branches]
        for b in self.branches:
            if not 0 <= b.at <= len(self.levels):
                raise ValueError(f"a branch at the level {b.at}: one of the chain's (0 to "
                                 f"{len(self.levels)})")  # fmt: skip
        self._readers = [_Reader(p, self.texture) for p in self.parts]
        self._branch_readers = [_Reader(b.part, self.texture) for b in self.branches]
        self._elements: dict[int, _Elements] = {}

    @property
    def depth(self) -> int:
        """The number of levels below the first."""
        return len(self.levels)

    def elements(self, k: int) -> _Elements:
        """The elements of the realization of level ``k``."""
        if k not in self._elements:
            self._elements[k] = _Elements(self.parts[k])
        return self._elements[k]

    def sizes(self) -> np.ndarray:
        """The size of a unit of each level in the units of the domain (1 for the first)."""
        return np.cumprod([1.0] + [lv.scale for lv in self.levels])

    def _depth(self, depth: int | None = None) -> int:
        """``depth``, or the one that shows everything: :attr:`depth`, one more for the branches
        that fill phases of the last level of the chain."""
        deepest = max([self.depth, *(b.at + 1 for b in self.branches)])
        return deepest if depth is None else max(0, min(int(depth), deepest))

    def resolved_depth(self, spacing: float) -> int:
        """The deepest level whose cell, and those of the levels above it, spans
        :data:`RESOLVED` voxels of edge ``spacing`` or more: the depth of the voxel images
        and of the grids of the functions of the phases. The branches of the last level of the
        chain are one more, resolved with the largest of their cells."""
        cells = [float(level.cell.min()) * size
                 for level, size in zip(self.levels, self.sizes()[1:], strict=True)]  # fmt: skip
        last = [float(b.level.cell.min()) * b.level.scale * self.sizes()[-1]
                for b in self.branches if b.at == self.depth]  # fmt: skip
        for depth, cell in enumerate([*cells, *([max(last)] if last else [])]):
            if cell < RESOLVED * float(spacing):
                return depth
        return self._depth()

    def _depth_of(self, grid: Grid, depth: int | None) -> int:
        if depth is not None:
            return self._depth(depth)
        spacing = float(sampled_spacing(grid).max())
        resolved = self.resolved_depth(spacing)
        if resolved < self._depth():
            log.info(
                "hierarchy: the levels below %d are finer than the voxels (%.4g): their "
                "phase is the one they fill (depth: %d)", resolved, spacing, resolved,
            )  # fmt: skip
        return resolved

    # -- the phases at points -------------------------------------------------------------

    def local(self, k: int, points: np.ndarray) -> np.ndarray:
        """The coordinates in the cell of level ``k`` (1 or more) of points of the level
        above it (in its own coordinates), all of them in the phase that level fills."""
        return self._to_cell(self.levels[k - 1], k - 1, points)

    def _to_cell(self, level: Level, at: int, points: np.ndarray) -> np.ndarray:
        """The coordinates in the cell of a ``level`` (of the chain, or of a branch) of
        points of the level ``at`` of the chain that holds it (in its own coordinates)."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        if level.rotations is None:
            return pts / level.scale + level.shift
        above = self.parts[at].domain
        if above.periodic:
            pts = above.wrap(pts)
        element, origin = self.elements(at).of(pts)
        alone = element < 0  # (rounding at the surface of an element: the first one)
        element = np.where(alone, 0, element)
        if np.any(alone):
            origin[alone] = 0.0
        g = level.rotations[element]
        y = np.einsum("nij,nj->ni", g, pts - origin) / level.scale
        return y + level.shifts[element]

    def phases_at(self, points, depth: int | None = None, spacing: float = np.inf) -> np.ndarray:
        """The phase of the hierarchy at each point (rows of ``points``), resolved down to
        the level ``depth`` (all of them by default): the points of the phase that the
        next level fills keep that phase (the levels below, homogenized). ``spacing``: the voxels,
        in the units of the domain, of the images of the levels without point queries, if finer
        than those of the ``texture`` (0: none, NotImplementedError)."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        depth = self._depth(depth)
        out = np.empty(len(pts), dtype=np.uint8)
        for start in range(0, len(pts), _CHUNK):
            out[start : start + _CHUNK] = self._phases(pts[start : start + _CHUNK], depth, spacing)
        return out

    def _reached(self, pts: np.ndarray, depth: int, spacing: float = np.inf) -> list[tuple]:
        """The points that each level of the chain holds, down to ``depth`` or to the last level
        that holds some: their indices, their coordinates in the level and the phases there of
        its model."""
        sizes = self.sizes()
        out = [(np.arange(len(pts)), pts, self._readers[0](pts, spacing))]
        for k in range(1, min(depth, self.depth) + 1):
            index, local, raw = out[-1]
            keep = raw == self.levels[k - 1].fill
            if not np.any(keep):
                break
            local = self.local(k, local[keep])
            out.append((index[keep], local, self._readers[k](local, spacing / sizes[k])))
        return out

    def _phases(self, pts: np.ndarray, depth: int, spacing: float) -> np.ndarray:
        sizes = self.sizes()
        reached = self._reached(pts, depth, spacing)
        phase = reached[0][2].copy()
        for level, (index, _, raw) in zip(self.levels, reached[1:], strict=False):
            phase[index] = level.relabel(raw)
        for branch, reader in zip(self.branches, self._branch_readers, strict=True):
            if branch.at >= min(depth, len(reached)):  # (not resolved at this depth)
                continue
            index, local, raw = reached[branch.at]
            keep = raw == branch.level.fill
            if not np.any(keep):
                continue
            values = reader(self._to_cell(branch.level, branch.at, local[keep]),
                            spacing / (sizes[branch.at] * branch.level.scale))  # fmt: skip
            phase[index[keep]] = branch.level.relabel(values)
        return phase

    def contains(self, points) -> np.ndarray:
        return self.phases_at(points) == 1

    # -- discretization ----------------------------------------------------------------------

    def window(self, lower, upper) -> Domain:
        """The box ``[lower, upper]`` of the domain, for a voxel grid of a part of the
        structure (``voxelize(grid=Grid.for_domain(window, shape=n))``): a zoom."""
        lower = np.asarray(lower, dtype=float).reshape(3)
        upper = np.asarray(upper, dtype=float).reshape(3)
        if np.any(upper <= lower):
            raise ValueError("window: upper corner above the lower one")
        return Domain(size=tuple(upper - lower), origin=tuple(lower), periodic=False,
                      unit=self.domain.unit)  # fmt: skip

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None,
                 supersampling: int = 1, depth: int | None = None) -> VoxelImage:  # fmt: skip
        """The phases at the centres of the voxels, resolved down to ``depth`` (by default
        the levels that the voxels resolve, :meth:`resolved_depth`; the phase a finer
        level fills stays); with ``supersampling`` the fractions of phase 1."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        depth = self._depth_of(grid, depth)
        ss = int(supersampling)
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")

        def phases_on(grid):
            spacing = float(sampled_spacing(grid).min())
            return self._at_centres(grid, lambda p: self.phases_at(p, depth, spacing), np.uint8,
                                    _CHUNK)  # fmt: skip

        data = phases_on(grid) if ss == 1 else fractions_on(phases_on, grid, ss)
        name = "phase" if ss == 1 else "fraction"
        return VoxelImage.from_grid(data, grid, name=name, metadata=self.image_metadata())

    def frame_at(self, point, k: int) -> np.ndarray:
        """The axes of the cell of level ``k`` at a point of the domain, in the axes of the
        domain (the rows; the product of the rotations of the elements of the levels above
        that hold the point: the identity in the global frames)."""
        y = np.asarray(point, dtype=float).reshape(1, 3)
        frame = np.eye(3)
        for j in range(1, int(k) + 1):
            level = self.levels[j - 1]
            if level.rotations is not None:
                above = self.parts[j - 1].domain
                local = above.wrap(y) if above.periodic else y
                element, _ = self.elements(j - 1).of(local)
                frame = level.rotations[max(int(element[0]), 0)] @ frame
            y = self.local(j, y)
        return frame

    def zoom(self, resolution: int = 200, cells: float = 1.5, axis: int = 2) -> list[dict]:
        """Sections of the levels one inside the other: the first normal to ``axis``
        through the middle of the domain; each next one ``cells`` of its own cells wide,
        through the most interior point of the phase it fills in the section above, in the
        plane of the first and third axes of its cell (along the strut or the fibre that
        holds it, in the frame of the members: a longitudinal section), of ``resolution``
        pixels along its edge and resolved down to its own level. Each: ``{"level",
        "centre", "axes"`` (the two directions of the plane, unit vectors of the domain),
        ``"size", "phases"}`` (the 2D phases, the first index along the first axis)."""
        from scipy import ndimage

        if axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        n = int(resolution)
        sizes = self.sizes()
        lengths = self.domain.lengths.astype(float)
        plane = [a for a in range(3) if a != axis]
        centre = self.domain.lower + 0.5 * lengths
        axes = np.eye(3)[plane]
        size = float(lengths[plane].max())
        shown = [*range(self.depth), None]  # (the last level with its branches)
        out = []
        for k in range(self.depth + 1):
            t = (np.arange(n) + 0.5) / n - 0.5
            a, b = np.meshgrid(t * size, t * size, indexing="ij")
            points = centre + a[..., None] * axes[0] + b[..., None] * axes[1]
            phases = self.phases_at(points.reshape(-1, 3), shown[k]).reshape(n, n)
            out.append({"level": k, "centre": centre.copy(), "axes": axes.copy(),
                        "size": size, "phases": phases})  # fmt: skip
            if k == self.depth:
                break
            level = self.levels[k]
            owners = np.full(n * n, -2, dtype=np.int64)  # (-2: out of the phase that it fills)
            reached = self._reached(points.reshape(-1, 3), k)
            if len(reached) == k + 1:
                index, local, raw = reached[k]
                held = raw == level.fill
                owners[index[held]] = -1
                if level.rotations is not None:  # (where its elements meet, each its own part)
                    box = self.parts[k].domain
                    local = box.wrap(local[held]) if box.periodic else local[held]
                    owners[index[held]] = self.elements(k).of(local)[0]
            owners = owners.reshape(n, n)
            if np.any(owners > -2):  # the most interior point of an element of the filled phase
                best, where = -1.0, None
                for owner in np.unique(owners[owners > -2]):
                    mask = owners == owner
                    depth = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
                    if depth.max() > best:
                        best = float(depth.max())
                        where = np.unravel_index(int(np.argmax(depth)), depth.shape)
                centre = points[where].copy()
            frame = self.frame_at(centre, k + 1)
            axes = frame[[0, 2]]
            size = float(cells * level.cell.min() * sizes[k + 1])
            # the plane, shifted along its normal within a cell, that cuts the most of the phase
            # that the next level fills (of the last level, of its phases but 0): the members in
            # the plane rather than across it
            step = float(level.cell.min() * sizes[k + 1])
            t = (np.arange(32) + 0.5) / 32 - 0.5
            a, b = np.meshgrid(t * size, t * size, indexing="ij")
            flat = (a[..., None] * axes[0] + b[..., None] * axes[1]).reshape(-1, 3)
            best, shift = -1, 0.0
            for offset in (np.arange(8) / 8 - 0.5) * step:
                reached = self._reached(centre + offset * frame[1] + flat, k + 1)
                raw = reached[k + 1][2] if len(reached) == k + 2 else np.zeros(0)
                seen = raw != 0 if k + 1 == self.depth else raw == self.levels[k + 1].fill
                count = int(np.count_nonzero(seen))
                if count > best:
                    best, shift = count, offset
            centre = centre + shift * frame[1]
        return out

    def _tree(self, depth: int | None = None) -> list[tuple[int, Level | None, _Reader]]:
        """The levels down to ``depth``, those of the chain, then the branches: the place in this
        list of the one that each fills (-1: the first), its :class:`Level` and its reader."""
        chain = zip(range(-1, self.depth), [None, *self.levels], self._readers, strict=True)
        twigs = [(b.at, b.level, r) for b, r in zip(self.branches, self._branch_readers,
                                                    strict=True)]  # fmt: skip
        return [node for node in [*chain, *twigs] if node[0] < self._depth(depth)]

    @staticmethod
    def _places(tree) -> dict[int, list[tuple[int, int]]]:
        """Where each phase of the hierarchy is: ``(i, q)``, the phase ``q`` of the level ``i`` of
        the ``tree``, which no other fills."""
        filled = {(at, level.fill) for at, level, _ in tree[1:]}
        out: dict[int, list[tuple[int, int]]] = {}
        for i, (_, level, reader) in enumerate(tree):
            for q in reader.phases:
                if (i, q) not in filled:
                    out.setdefault(level.label(q) if i else q, []).append((i, q))
        return dict(sorted(out.items()))

    def implicit_phases(self) -> list[int]:
        return list(self._places(self._tree()))

    @property
    def lipschitz(self) -> float:
        parts = [*self.parts, *(b.part for b in self.branches)]
        return max(float(getattr(p, "lipschitz", 1.0)) for p in parts)

    def _functions(self, tree, places, reach: float, beyond: bool, spacing: float | None):
        """The function of the union of the ``places`` of each phase (:meth:`_places`), to be
        called with points: the least of theirs, each the largest of those of its phase and of the
        phases that hold it above, at the local coordinates of each: down to the first one that
        does not hold the point, or ``beyond`` it too, within ``reach`` (the levels in the global
        frame: the others have no coordinates out of the elements that turn them)."""
        own: dict = {}  # the function of each phase of each level: one for all the calls
        levels = {i for found in places.values() for i, _ in found}
        for i in range(len(tree) - 1, 0, -1):  # and those that hold them, before them in the tree
            if i in levels:
                levels.add(tree[i][0])

        def functions(points: np.ndarray) -> dict[int, np.ndarray]:
            # of each level: the function of what holds it, the points in it, their coordinates
            # in its cell, and the size of its units
            held = {0: (np.full(len(points), -np.inf), np.arange(len(points)), points, 1.0)}

            def function(i: int, phase: int) -> np.ndarray:
                above, index, local, size = held[i]
                if (i, phase) not in own:
                    voxels = None if spacing is None else spacing / size
                    own[i, phase] = tree[i][2].function(phase, reach / size, voxels)
                out = above.copy()
                out[index] = np.maximum(above[index], size * own[i, phase](local))
                return out

            for i in sorted(levels - {0}):
                at, level, _ = tree[i]
                above = function(at, level.fill)
                _, index, local, size = held[at]
                inside = above[index] < (reach if beyond and level.rotations is None else 0.0)
                local = self._to_cell(level, at, local[inside])
                held[i] = above, index[inside], local, size * level.scale
            return {p: np.minimum.reduce([function(*place) for place in found])
                    for p, found in places.items()}  # fmt: skip

        return functions

    def _phase_functions(self, phases, reach: float, depth: int | None, spacing=None):
        """The functions of ``phases`` (None: of all), to be called with points
        (:meth:`phase_level_sets_at`; with the ``spacing`` of a grid, :meth:`phase_level_set`)."""
        tree = self._tree(depth)
        places = self._places(tree)
        asked = [int(p) for p in (places if phases is None else phases)]
        shown = [p for p in asked if p in places]  # (the others: of levels too deep)
        alone = {p for p, found in places.items() if len(found) == 1}
        needed = {p: places[p] for p in (shown if alone.issuperset(shown) else places)}
        one = min(alone, key=lambda p: p != 1) if len(places) == 2 and alone else None
        if one is not None:  # (one function for both phases)
            needed = {one: places[one]}
        functions = self._functions(tree, needed, reach, one is None, spacing)

        def of(phase: int, found: dict, points: np.ndarray) -> np.ndarray:
            if phase not in places or len(places) == 1:  # (nowhere, or everywhere)
                return np.full(len(points), -np.inf if phase in places else np.inf)
            if one is not None:
                return found[one] if phase == one else -found[one]
            if phase in alone:
                return found[phase]
            others = np.minimum.reduce([found[p] for p in found if p != phase])
            return np.where(found[phase] < 0, -others, found[phase])

        def at(points: np.ndarray) -> dict[int, np.ndarray]:
            found = functions(points) if shown and len(places) > 1 else {}
            return {p: np.clip(of(p, found, points), -reach, reach) for p in asked}

        return at

    def phase_level_sets_at(
        self, points, reach: float = np.inf, depth: int | None = None, phases=None
    ) -> dict[int, np.ndarray]:
        """The functions of the phases at points (of ``phases``: of some of them), in the units of
        the domain, down to ``depth`` (all the levels by default). A phase in one place: the
        largest of the functions of the levels down to it, at the local coordinates of each. A
        phase in several places, which may touch: out of it the least of theirs, in it the opposite
        of the least of those of the other phases, which vanishes on the boundary of their union
        alone (but on the faces of the elements that turn a level: the frames, and the functions,
        change there). Of two phases, one of them in one place, as those of levels that fill their
        phases 1: its function, of the levels that hold each point, and its opposite.
        NotImplementedError where the functions of a level are those of grids only
        (:meth:`phase_level_set` reads them in an image of its cell)."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        functions = self._phase_functions(phases, reach, depth)
        blocks = range(0, max(len(pts), 1), _CHUNK)
        found = [functions(pts[start : start + _CHUNK]) for start in blocks]
        return {p: np.concatenate([values[p] for values in found]) for p in found[0]}

    def level_set_at(self, points, reach: float = np.inf, depth: int | None = None) -> np.ndarray:
        """The function of phase 1 at points (:meth:`phase_level_sets_at`)."""
        return self.phase_level_sets_at(points, reach, depth, phases=[1])[1]

    def phase_level_set(self, phase: int, shape=None, *, voxel_size=None, grid: Grid | None = None,
                        depth: int | None = None) -> VoxelImage:  # fmt: skip
        """The function of a phase at the centres of the voxels, clipped to a band of four of
        them, down to ``depth`` (that of the voxel image of the grid by default). The levels whose
        functions are those of grids only are read in an image of their cell, as fine as the grid
        and of ``texture`` voxels along its longest edge at least (256^3 at most). Positive
        everywhere for a phase of the model that this realization lacks."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        phase, own, down = int(phase), self.implicit_phases(), self._depth_of(grid, depth)
        shown = list(self._places(self._tree(down)))
        if phase not in {1, *own, *shown, *(self.model.active_phases() if self.model else ())}:
            raise ValueError(f"phase {phase}: the phases of this structure are {own}")
        filled = sorted(set(shown) - set(own))
        if depth is None and filled:
            raise NotImplementedError(f"the functions of the phases {own} on voxels too large for "
                                      f"the levels of the hierarchy below {down}, which fill the "
                                      f"phases {filled}: give smaller ones")  # fmt: skip
        spacing = float(sampled_spacing(grid).min())
        functions = self._phase_functions([phase], band_of(grid), down, spacing)
        data = self._at_centres(grid, lambda p: functions(p)[phase], np.float32, _CHUNK)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None,
                  depth: int | None = None) -> VoxelImage:  # fmt: skip
        """The function of phase 1 (:meth:`phase_level_set`)."""
        return self.phase_level_set(1, shape, voxel_size=voxel_size, grid=grid, depth=depth)

    # -- description --------------------------------------------------------------------------

    def summary(self) -> dict:
        sizes = self.sizes()
        out = {"levels": self.depth + 1}
        if self.levels:
            out["smallest_cell"] = float(self.levels[-1].cell.min() * sizes[-1])
        if self.branches:
            out["branches"] = len(self.branches)
        return out

    def _geometry(self) -> dict:
        out = {
            "parts": [p.to_dict() for p in self.parts],
            "levels": [lv.to_dict() for lv in self.levels],
            "texture": self.texture,
        }
        if self.branches:
            out["branches"] = [b.to_dict() for b in self.branches]
        return out

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        parts = [Microstructure.from_dict(d) for d in geometry["parts"]]
        levels = [Level.from_dict(d) for d in geometry["levels"]]
        branches = [Branch.from_dict(d) for d in geometry.get("branches", [])]
        return cls(domain, parts, levels, int(geometry.get("texture", 32)), branches,
                   **kwargs)  # fmt: skip


# -- the model --------------------------------------------------------------------------------


def _mapping(value, name: str) -> dict[int, int] | None:
    """A mapping {phase of a model: phase of the hierarchy}, checked (None: none)."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"{name}: a mapping {{phase of the model: phase of the hierarchy}}")
    out = {as_integer(k, name): as_integer(v, name) for k, v in value.items()}
    if any(not (0 <= k <= 255 and 0 <= v <= 255) for k, v in out.items()):
        raise ValueError(f"{name}: phases from 0 to 255")
    return out or None


def _cell_of(model: Model, value) -> np.ndarray:
    """The periodic cell of a level: given, or the ``cell_size`` (or the ``period``) of
    its model."""
    if value is None:
        value = getattr(model, "cell_size", None)
        if value is None:
            value = getattr(model, "period", None)
        if value is None:
            raise ValueError(f"cells: the cell of the level of {model.name!r} (its model has "
                             "no cell_size)")  # fmt: skip
    cell = as_numbers(value, "cells")
    if cell.shape not in ((), (1,), (3,)) or not np.all(np.isfinite(cell) & (cell > 0)):
        raise ValueError(f"cells: positive edges, got {value!r}")
    return np.broadcast_to(cell, (3,)).astype(float)


@register
@dataclass(frozen=True)
class Hierarchy(Model):
    """Models nested in the phases of others, at any number of scales: a lattice of
    lattices, porous walls, fibres of fibrils (see :mod:`morphogen.models.hierarchy`)."""

    name = "hierarchy"
    family = "Combinations and nested models"
    phases: ClassVar[dict[int, str]] = {0: "pores", 1: "solid of every level"}
    count_label = "levels"

    models: tuple = param(
        (), doc="The models of the levels, from the largest scale to the smallest: mappings "
        "with a 'type' key and their parameters", kind="models")  # fmt: skip
    cells: tuple | None = param(
        None, doc="The periodic cell of each level after the first, in the units of its "
        "model: an edge or three (default: the cell_size of its model)", kind="json")  # fmt: skip
    scales: tuple | None = param(
        None, doc="The size of the units of each level after the first in those of the "
        "level above (default 1: the units of the domain)", kind="floats")  # fmt: skip
    frames: tuple | None = param(
        None, doc="How each level after the first is oriented in the level above: global, "
        "members (along its struts and fibres), grains (their orientations) or random",
        kind="json")  # fmt: skip
    fills: tuple | None = param(
        None, doc="The phase of the level above that each level fills (default 1)",
        kind="ints")  # fmt: skip
    pores: tuple | None = param(
        None, doc="The phase given to the phase 0 of each level after the first (default 0)",
        kind="ints")  # fmt: skip
    maps: tuple | None = param(
        None, doc="The phases of the hierarchy of the phases of the model of each level after "
        "the first: a mapping {phase of the model: phase of the hierarchy} (or null) per "
        "level; the others keep their numbers, the phase 0 that of 'pores'",
        kind="json")  # fmt: skip
    generations: int = param(
        1, doc="Copies of the last level, each 'ratio' times smaller than the one above it",
        kind="int")  # fmt: skip
    ratio: float = param(0.1, doc="The scale of each copy of the last level in the one above")
    texture: int = param(
        32,
        doc="Voxels along the cell of a level whose model has no point queries (on a grid, "
        "as many as its voxels where they are finer)",
        kind="int",
    )
    branches: tuple | None = param(
        None, doc="Other models filling other phases of the levels (a tree): mappings of a "
        "'model' (a mapping with its 'type'; a hierarchy too), the 'fill' phase of the level "
        "'level' that it fills (0: the first), and its 'scale', 'cell', 'frame' and 'pores' "
        "as those of a level", kind="json")  # fmt: skip

    @staticmethod
    def _lists(values: dict) -> dict:
        """One value for the single level below the first (as the forms of the page give
        it): the list of that value."""
        out = dict(values)
        for name in ("cells", "scales", "frames", "fills", "pores"):
            value = out.get(name)
            if value is not None and (isinstance(value, (str, int, float)) or (
                    name != "cells" and not is_list(value))):  # fmt: skip
                out[name] = (value,)
        return out

    def __post_init__(self) -> None:
        for name, value in self._lists({n: getattr(self, n) for n in ("cells", "scales",
                                        "frames", "fills", "pores")}).items():  # fmt: skip
            object.__setattr__(self, name, value)
        super().__post_init__()

    @classmethod
    def from_config(cls, cfg: dict) -> Model:
        return super().from_config(cls._lists(cfg))

    def _validate(self) -> None:
        if len(self.models) < 2:
            raise ValueError("models: two levels at least")
        n = len(self.models) - 1
        for name in ("cells", "scales", "frames", "fills", "pores", "maps"):
            value = getattr(self, name)
            if value is not None and len(value) != n:
                raise ValueError(f"{name}: one value per level after the first ({n})")
        for k, mapping in enumerate(self.maps or ()):
            _mapping(mapping, f"maps[{k}]")
        for frame in self.frames or ():
            if frame not in FRAMES:
                raise ValueError(f"frames: each one of {FRAMES}, got {frame!r}")
        for scale in self.scales or ():
            if not 0 < as_number(scale, "scales") < math.inf:
                raise ValueError(f"scales: positive values, got {scale!r}")
        for phase in tuple(self.fills or ()) + tuple(self.pores or ()):
            if not 0 <= phase <= 255:
                raise ValueError("fills and pores: phases from 0 to 255")
        if not 1 <= self.generations <= 8:
            raise ValueError("generations: from 1 to 8")
        if not 0.0 < self.ratio < 1.0:
            raise ValueError("ratio: between 0 and 1")
        if not 4 <= self.texture <= 512:
            raise ValueError("texture: from 4 to 512 voxels")
        for k in range(n):
            _cell_of(self.models[k + 1], None if self.cells is None else self.cells[k])
        if self.branches is not None:
            self.branch_levels()  # (checks them)

    def levels(self) -> list[tuple[Model, Level]]:
        """The model and the :class:`Level` of each level after the first (``generations``
        copies of the last), before their random shifts and frames."""
        n = len(self.models) - 1
        out = []
        for k in range(n):
            model = self.models[k + 1]
            out.append((model, Level(
                _cell_of(model, None if self.cells is None else self.cells[k]),
                1.0 if self.scales is None else float(self.scales[k]),
                "global" if self.frames is None else str(self.frames[k]),
                1 if self.fills is None else int(self.fills[k]),
                0 if self.pores is None else int(self.pores[k]),
                np.zeros(3),
                mapping=None if self.maps is None else _mapping(self.maps[k], f"maps[{k}]"),
            )))  # fmt: skip
        model, last = out[-1]
        for _ in range(self.generations - 1):
            out.append((model, Level(last.cell.copy(), float(self.ratio), last.frame,
                                     last.fill, last.pores, np.zeros(3),
                                     mapping=last.mapping)))  # fmt: skip
        return out

    def branch_levels(self) -> list[tuple[int, Model, Level]]:
        """The level of the chain that each branch fills, its model and its
        :class:`Level` (before its random shifts and frames), checked."""
        from morphogen.models.base import model_from_config

        chain = self.levels()
        fills = {(k, level.fill) for k, (_, level) in enumerate(chain)}
        out, seen = [], set()
        for i, spec in enumerate(self.branches or ()):
            if not isinstance(spec, dict) or "model" not in spec or "fill" not in spec:
                raise ValueError(f"branches[{i}]: a mapping with a 'model' and the 'fill' "
                                 "phase that it fills")  # fmt: skip
            check_keys(f"branches[{i}]", spec,
                       {"model", "fill", "level", "scale", "cell", "frame", "pores",
                        "phases"})  # fmt: skip
            at = as_integer(spec.get("level", 0), f"branches[{i}].level")
            fill = as_integer(spec["fill"], f"branches[{i}].fill")
            if not 0 <= at <= len(chain):
                raise ValueError(f"branches[{i}].level: a level of the chain, 0 to {len(chain)}")
            if (at, fill) in fills:
                raise ValueError(f"branches[{i}]: the phase {fill} of the level {at} is that "
                                 "the next level of the chain fills")  # fmt: skip
            if (at, fill) in seen:
                raise ValueError(f"branches[{i}]: the phase {fill} of the level {at} has a "
                                 "branch already")  # fmt: skip
            seen.add((at, fill))
            raw = spec["model"]
            model = raw if isinstance(raw, Model) else model_from_config(raw)
            frame = str(spec.get("frame", "global"))
            if frame not in FRAMES:
                raise ValueError(f"branches[{i}].frame: one of {FRAMES}, got {frame!r}")
            scale = as_number(spec.get("scale", 1.0), f"branches[{i}].scale")
            pores = as_integer(spec.get("pores", 0), f"branches[{i}].pores")
            if not (math.isfinite(scale) and scale > 0):
                raise ValueError(f"branches[{i}].scale: a positive value")
            if not (0 <= fill <= 255 and 0 <= pores <= 255):
                raise ValueError(f"branches[{i}]: phases from 0 to 255")
            if not model.supports_periodic:
                raise ValueError(f"branches[{i}]: the model {model.name!r} has no periodic "
                                 "cell")  # fmt: skip
            mapping = _mapping(spec.get("phases"), f"branches[{i}].phases")
            level = Level(_cell_of(model, spec.get("cell")), scale, frame, fill, pores,
                          np.zeros(3), mapping=mapping)  # fmt: skip
            out.append((at, model, level))
        return out

    @property
    def supports_periodic(self) -> bool:
        return self.models[0].supports_periodic if self.models else True

    @property
    def level_set_of_phase_1(self) -> bool:
        return 1 in self.active_phases()

    def active_phases(self) -> dict[int, str]:
        return self._phases(lambda model: model.active_phases())

    @property
    def next_phase(self) -> int:
        """The one after those that the models of the levels count (:attr:`next_phase`)."""
        return max(self._phases(lambda m: {k: "" for k in (*m.active_phases(), m.next_phase - 1)
                                           if k < m.next_phase})) + 1  # fmt: skip

    def _phases(self, of) -> dict[int, str]:
        """The phases of the hierarchy, from those of the model of each level (``of(model)``): all
        but those that a level or a branch fills, by their level (the pores of a level below may
        have the number of a phase that is filled above)."""
        chain = [(k, *below) for k, below in enumerate(self.levels())]
        below = [*chain, *self.branch_levels()]
        filled = {(at, level.fill) for at, _, level in below}
        out = {k: name for k, name in of(self.models[0]).items() if (0, k) not in filled}
        for i, (_, model, level) in enumerate(below, start=1):
            for phase, name in of(model).items():
                if (i, phase) not in filled:
                    out.setdefault(level.label(phase), f"{name} ({model.name})")
        return dict(sorted(out.items()))

    def generate(self, domain: Domain, seed: SeedLike = None) -> HierarchicalStructure:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        levels = self.levels()
        branch_levels = self.branch_levels()
        count = len(levels) + 2
        source = seed_from_description(seed_info) if seed_info is not None else rng
        seeds = list(source.spawn(count))  # (children of the seed sequence: reproducible)
        extra = list(source.spawn(len(branch_levels) + 1)) if branch_levels else []
        parts = [self.models[0].generate(domain, seeds[0])]
        for k, (model, level) in enumerate(levels, start=1):
            cell = Domain(size=tuple(level.cell), periodic=True, unit=domain.unit)
            part = model.generate(cell, seeds[k])
            parts.append(part)
        frames = np.random.default_rng(seeds[-1])
        out_levels = []
        for k, (_, level) in enumerate(levels, start=1):
            box = parts[k - 1].domain
            if level.frame == "global" and box.periodic:  # the cells tile the box above
                tiles = box.lengths / (level.cell * level.scale)
                if np.any(np.abs(tiles - np.rint(tiles)) > 1e-6 * np.maximum(tiles, 1.0)):
                    raise ValueError(
                        f"level {k}: its cell at its scale ({level.cell * level.scale}) does "
                        f"not tile the periodic box of the level above ({box.lengths}); "
                        "change its cell or its scale, or take another frame"
                    )
            level.shift = frames.uniform(0.0, 1.0, 3) * level.cell
            if level.frame != "global":
                _frames(level, parts[k - 1], _Elements(parts[k - 1]), frames)
            out_levels.append(level)
        branches = []
        if branch_levels:
            twigs = np.random.default_rng(extra[-1])
            for i, (at, model, level) in enumerate(branch_levels):
                cell = Domain(size=tuple(level.cell), periodic=True, unit=domain.unit)
                part = model.generate(cell, extra[i])
                box = parts[at].domain
                if level.frame == "global" and box.periodic:
                    tiles = box.lengths / (level.cell * level.scale)
                    if np.any(np.abs(tiles - np.rint(tiles)) > 1e-6 * np.maximum(tiles, 1.0)):
                        raise ValueError(f"the branch {i}: its cell at its scale does not "
                                         "tile the periodic box of its level")  # fmt: skip
                level.shift = twigs.uniform(0.0, 1.0, 3) * level.cell
                if level.frame != "global":
                    _frames(level, parts[at], _Elements(parts[at]), twigs)
                branches.append(Branch(at, level, part))
        return HierarchicalStructure(domain, parts, out_levels, self.texture, branches,
                                     model=self, seed=seed_info)  # fmt: skip

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The volume fraction of the phase 1 of a hierarchy whose levels fill their phase
        1, and its specific surface, from those of the levels (independent: see the
        module), when they are known."""
        levels = self.levels()
        if self.branches or any(level.fill != 1 or level.pores == 1 or level.mapping
                                for _, level in levels):  # fmt: skip
            return {}
        values = []
        try:
            values.append(self.models[0].theory(domain))
            for model, level in levels:
                values.append(model.theory(Domain(size=tuple(level.cell), periodic=True)))
        except (ValueError, NotImplementedError):
            return {}
        if not all("volume_fraction" in t for t in values):
            return {}
        p = [float(t["volume_fraction"]) for t in values]
        out = {"volume_fraction": math.prod(p), "levels": float(len(values))}
        if all("specific_surface" in t for t in values):
            sizes = np.cumprod([1.0] + [level.scale for _, level in levels])
            s = [float(t["specific_surface"]) / size for t, size in zip(values, sizes,
                                                                          strict=True)]  # fmt: skip
            out["specific_surface"] = sum(
                si * math.prod(x for j, x in enumerate(p) if j != i) for i, si in enumerate(s)
            )
        return out
