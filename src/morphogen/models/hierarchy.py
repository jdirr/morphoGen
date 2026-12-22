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
tree has any depth.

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
from typing import ClassVar

import numpy as np

from morphogen._jit import njit, prange
from morphogen._utils import as_number, as_numbers
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.kernels import raster
from morphogen.models.base import Microstructure, Model, param, register, register_kind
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
        target = max(min(typical) if typical else float(lengths.max()), 1e-12)
        n = np.clip(np.floor(lengths / target), 1, 128).astype(np.int64)
        while np.prod(n) > 2_000_000:
            n = np.maximum(1, n // 2)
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
    """The phases of a realization at points: by its own point queries, or, for the
    structures known on grids only, the voxel of an image of it (``texture`` voxels along
    the longest edge of its box, repeated periodically)."""

    def __init__(self, micro: Microstructure, texture: int) -> None:
        self.micro = micro
        self.texture = int(texture)
        self.mode = None
        self.image = None

    def _detect(self) -> None:
        probe = self.micro.domain.lower[None, :] + 0.5 * self.micro.domain.lengths[None, :]
        if hasattr(self.micro, "phases_at"):  # (a hierarchy nested in a level)
            self.mode = "phases_at"
            return
        phases = self.micro.implicit_phases()
        if phases == [0, 1]:
            for mode in ("contains", "level_set"):
                try:
                    self._read(mode, probe)
                except NotImplementedError:
                    continue
                self.mode = mode
                return
        else:
            try:
                self._read("phases", probe)
            except NotImplementedError:
                pass
            else:
                self.mode = "phases"
                return
        self.mode = "texture"

    def _read(self, mode: str, pts: np.ndarray) -> np.ndarray:
        micro = self.micro
        if mode == "phases_at":
            return np.asarray(micro.phases_at(pts), dtype=np.uint8)
        if mode == "contains":
            return np.asarray(micro.contains(pts), dtype=bool).astype(np.uint8)
        if mode == "level_set":
            return (np.asarray(micro.level_set_at(pts), dtype=float) <= 0.0).astype(np.uint8)
        if mode == "phases":
            values = micro.phase_level_sets_at(pts)
            keys = sorted(values)
            stack = np.stack([np.asarray(values[k], dtype=float) for k in keys])
            return np.asarray(keys, dtype=np.uint8)[np.argmin(stack, axis=0)]
        if self.image is None:
            self.image = np.asarray(micro.voxelize(shape=self.texture).data, dtype=np.uint8)
        shape = np.array(self.image.shape)
        box = micro.domain
        idx = np.floor((pts - box.lower) / box.lengths * shape).astype(np.int64)
        idx = np.mod(idx, shape)
        return self.image[idx[:, 0], idx[:, 1], idx[:, 2]]

    def __call__(self, points: np.ndarray) -> np.ndarray:
        if self.mode is None:
            self._detect()
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        if self.micro.domain.periodic:
            pts = self.micro.domain.wrap(pts)
        return self._read(self.mode, pts)

    def level_set(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        if self.micro.domain.periodic:
            pts = self.micro.domain.wrap(pts)
        return np.asarray(self.micro.level_set_at(pts), dtype=float)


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

    def resolved_depth(self, spacing: float) -> int:
        """The deepest level whose cell, and those of the levels above it, spans
        :data:`RESOLVED` voxels of edge ``spacing`` or more: the depth of the voxel images
        and of the grids of the functions of the phases."""
        sizes = self.sizes()
        depth = 0
        for k, level in enumerate(self.levels, start=1):
            if float(level.cell.min()) * sizes[k] < RESOLVED * float(spacing):
                break
            depth = k
        return depth

    def _depth_of(self, grid: Grid, depth: int | None) -> int:
        if depth is not None:
            return max(0, min(int(depth), self.depth))
        resolved = self.resolved_depth(float(grid.spacing.max()))
        if resolved < self.depth:
            log.info("hierarchy: the levels below %d are finer than the voxels (%.4g): their "
                     "phase is the one they fill (depth: %d)", resolved,
                     float(grid.spacing.max()), resolved)  # fmt: skip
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

    def phases_at(self, points, depth: int | None = None) -> np.ndarray:
        """The phase of the hierarchy at each point (rows of ``points``), resolved down to
        the level ``depth`` (all of them by default): the points of the phase that the
        next level fills keep that phase (the levels below, homogenized)."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        depth = self.depth if depth is None else max(0, min(int(depth), self.depth))
        out = np.empty(len(pts), dtype=np.uint8)
        for start in range(0, len(pts), _CHUNK):
            out[start : start + _CHUNK] = self._phases(pts[start : start + _CHUNK], depth)
        return out

    def _phases(self, pts: np.ndarray, depth: int) -> np.ndarray:
        raw = np.asarray(self._readers[0](pts), dtype=np.uint8)  # the phases of the level
        phase = raw.copy()
        index, local = np.arange(len(pts)), pts
        reached = [(index, local, raw)]  # the points of each level of the chain
        for k in range(1, depth + 1):
            level = self.levels[k - 1]
            keep = raw == level.fill
            index, local = index[keep], local[keep]
            if not index.size:
                break
            local = self.local(k, local)
            raw = np.asarray(self._readers[k](local), dtype=np.uint8)
            phase[index] = level.relabel(raw)
            reached.append((index, local, raw))
        for branch, reader in zip(self.branches, self._branch_readers, strict=True):
            if branch.at >= min(depth, len(reached)):  # (not resolved at this depth)
                continue
            index, local, raw = reached[branch.at]
            keep = raw == branch.level.fill
            if not np.any(keep):
                continue
            values = np.asarray(reader(self._to_cell(branch.level, branch.at, local[keep])),
                                dtype=np.uint8)  # fmt: skip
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
        fine = grid if ss == 1 else Grid(grid.domain, tuple(n * ss for n in grid.shape))
        data = np.empty(fine.shape, dtype=np.uint8)
        step = max(1, _CHUNK // (fine.shape[0] * fine.shape[1]))
        for k0 in range(0, fine.shape[2], step):
            k1 = min(fine.shape[2], k0 + step)
            values = self.phases_at(fine.center_points(k0, k1), depth)
            data[:, :, k0:k1] = values.reshape(fine.shape[0], fine.shape[1], k1 - k0)
        meta = self.image_metadata()
        if ss == 1:
            return VoxelImage.from_grid(data, grid, name="phase", metadata=meta)
        nx, ny, nz = grid.shape
        frac = (data == 1).reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(frac, grid, name="fraction", metadata=meta)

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
        out = []
        for k in range(self.depth + 1):
            t = (np.arange(n) + 0.5) / n - 0.5
            a, b = np.meshgrid(t * size, t * size, indexing="ij")
            points = centre + a[..., None] * axes[0] + b[..., None] * axes[1]
            phases = self.phases_at(points.reshape(-1, 3), k).reshape(n, n)
            out.append({"level": k, "centre": centre.copy(), "axes": axes.copy(),
                        "size": size, "phases": phases})  # fmt: skip
            if k == self.depth:
                break
            level = self.levels[k]
            filled = phases == level.fill
            if filled.any():  # the most interior point of an element of the filled phase
                owners = np.full(filled.shape, -1, dtype=np.int64)
                if self.levels[k].rotations is not None:  # (where its elements meet, each
                    local = points[filled]  # its own part)
                    for j in range(1, k + 1):
                        local = self.local(j, local)
                    box = self.parts[k].domain
                    owners[filled] = self.elements(k).of(box.wrap(local) if box.periodic
                                                         else local)[0]  # fmt: skip
                best, where = -1.0, None
                for owner in np.unique(owners[filled]):
                    mask = filled & (owners == owner)
                    depth = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
                    if depth.max() > best:
                        best = float(depth.max())
                        where = np.unravel_index(int(np.argmax(depth)), depth.shape)
                centre = points[where].copy()
            frame = self.frame_at(centre, k + 1)
            axes = frame[[0, 2]]
            size = float(cells * level.cell.min() * sizes[k + 1])
            # the plane, shifted along its normal within a cell, that cuts the most of the
            # structure of its level (its members in the plane rather than across it)
            step = float(level.cell.min() * sizes[k + 1])
            t = (np.arange(32) + 0.5) / 32 - 0.5
            a, b = np.meshgrid(t * size, t * size, indexing="ij")
            flat = (a[..., None] * axes[0] + b[..., None] * axes[1]).reshape(-1, 3)
            best, shift = -1, 0.0
            for offset in (np.arange(8) / 8 - 0.5) * step:
                probe = centre + offset * frame[1] + flat
                count = int(np.count_nonzero(self.phases_at(probe, k + 1) != 0))
                if count > best:
                    best, shift = count, offset
            centre = centre + shift * frame[1]
        return out

    def implicit_phases(self) -> list[int]:
        out: set[int] = set()
        for a, part in enumerate(self.parts):
            raw = set(part.implicit_phases())
            if a < len(self.levels):  # (filled by the next level of the chain)
                raw.discard(self.levels[a].fill)
            raw -= {b.level.fill for b in self.branches if b.at == a}
            out |= {self.levels[a - 1].label(p) if a else p for p in raw}
        for b in self.branches:
            out |= {b.level.label(p) for p in b.part.implicit_phases()}
        return sorted(out)

    def _binary(self) -> bool:
        return not self.branches and self.implicit_phases() == [0, 1] and all(
            lv.fill == 1 and lv.pores == 0 and not lv.mapping for lv in self.levels
        ) and all(p.implicit_phases() == [0, 1] for p in self.parts)  # fmt: skip

    @property
    def lipschitz(self) -> float:
        return max(float(getattr(p, "lipschitz", 1.0)) for p in self.parts)

    def level_set_at(self, points, reach: float = np.inf, depth: int | None = None) -> np.ndarray:
        """The function of phase 1 at points: the largest of the functions of the levels
        at the local coordinates of each (in the units of the domain), each where the
        levels above hold the point — the intersection of the phases 1 of the levels,
        down to ``depth`` (all by default), for the hierarchies of two phases whose levels
        fill their phase 1."""
        if not self._binary():
            raise NotImplementedError("the function of phase 1 of a hierarchy of two phases")
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        depth = self.depth if depth is None else max(0, min(int(depth), self.depth))
        sizes = self.sizes()
        phi = np.asarray(self._readers[0].level_set(pts), dtype=float)
        index, local = np.flatnonzero(phi < 0), pts[phi < 0]
        for k in range(1, depth + 1):
            if not index.size:
                break
            local = self.local(k, local)
            values = np.asarray(self._readers[k].level_set(local), dtype=float) * sizes[k]
            phi[index] = np.maximum(phi[index], values)
            keep = values < 0
            index, local = index[keep], local[keep]
        if np.isfinite(reach):
            phi = np.clip(phi, -reach, reach)
        return phi

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None,
                  depth: int | None = None) -> VoxelImage:  # fmt: skip
        """The function of phase 1 at the centres of the voxels, down to ``depth`` (that of
        the voxel image of the grid by default)."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        depth = self._depth_of(grid, depth)
        band = 4.0 * float(grid.spacing.max())
        data = np.empty(grid.shape, dtype=np.float32)
        step = max(1, _CHUNK // (grid.shape[0] * grid.shape[1]))
        for k0 in range(0, grid.shape[2], step):
            k1 = min(grid.shape[2], k0 + step)
            values = self.level_set_at(grid.center_points(k0, k1), band, depth)
            data[:, :, k0:k1] = values.reshape(grid.shape[0], grid.shape[1], k1 - k0)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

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
    try:
        out = {int(k): int(v) for k, v in value.items()}
    except (TypeError, ValueError):
        raise ValueError(f"{name}: phases are integers") from None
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
        32, doc="Voxels along the cell of a level whose model has no point queries", kind="int"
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
                    name != "cells" and np.ndim(value) == 0)):  # fmt: skip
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
            if not (math.isfinite(scale) and scale > 0):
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
            unknown = sorted(set(spec) - {"model", "fill", "level", "scale", "cell", "frame",
                                          "pores", "phases"})  # fmt: skip
            if unknown:
                raise ValueError(f"branches[{i}]: unknown keys {unknown}")
            at = as_number(spec.get("level", 0), f"branches[{i}].level", int)
            fill = as_number(spec["fill"], f"branches[{i}].fill", int)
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
            pores = as_number(spec.get("pores", 0), f"branches[{i}].pores", int)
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

    def active_phases(self) -> dict[int, str]:
        out = dict(self.models[0].active_phases())
        for model, level in self.levels():
            out.pop(level.fill, None)
            for phase, name in model.active_phases().items():
                out.setdefault(level.label(phase), f"{name} ({model.name})")
        for _, model, level in self.branch_levels():
            out.pop(level.fill, None)
            for phase, name in model.active_phases().items():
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
