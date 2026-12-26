"""Structures made of shapes in a periodic cell: unions of solid shapes minus unions of
holes, in the plane (prisms along an axis) or in space.

A :class:`ShapeTable` holds the shapes of one cell of a lattice (or of a whole periodic
box): capsules, annuli, convex polygons, polar holes and thick arcs in the plane; capsules,
spherical shells, rounded boxes and finite cylinders in space (:mod:`morphogen.kernels.shapes`). The
structure is periodic with the cell: a point of space is brought into the cell, and the
images of the shapes that reach it are those of the neighbouring cells. A point is solid
when it lies in a solid shape (or in the matrix, when the solid fills the cell around the
holes) and in no hole; the implicit function of the solid is ``max(d_s, -d_h)``, the
smallest signed distances to the solids and to the holes, exact on the interfaces and
near them (the first-order distance for the polar holes). The structures of the plane are
prisms along their ``axis``: their voxels, sections and implicit functions are those of
the plane, extruded.

A structure may keep the graph of its beams (the ribs, struts, ligaments and hinges of
a lattice, :class:`CellGraph`): :meth:`ShapeStructure.frame` makes from it the periodic
frame of beams of :mod:`morphogen.homogenization.frames` (rectangular sections of unit
depth in the plane, circular sections in space), whose stiffness
:func:`morphogen.homogenization.networks.frame_stiffness` solves.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.kernels import shapes as K
from morphogen.models.base import Microstructure, register_kind
from morphogen.models.planar import plane_axes

#: Points per evaluation (bounds the memory of large grids)
_CHUNK = 1 << 20
#: Largest number of bins along an axis, and in all
MAX_BINS_PER_AXIS = 256
MAX_BINS = 1 << 21
#: Roles of the beams of a cell graph: ribs (the material), rigid arms (inside a rigid
#: node or unit, not material) and hinges (the necks between rigid units)
RIB, ARM, HINGE = 0, 1, 2
#: The stiffness of the rigid arms over that of a rib of their section
ARM_STIFFNESS = 1e4


def capsule(a, b, radius: float, hole: bool = False) -> tuple:
    """A capsule from ``a`` to ``b`` (two or three coordinates) of ``radius``."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return (K.CAPSULE, hole, [*a, *b, float(radius)])


def annulus(centre, inner: float, outer: float, hole: bool = False) -> tuple:
    """An annulus (a disc for ``inner`` 0) in the plane, or a spherical shell (a ball) in
    space."""
    return (K.ANNULUS, hole, [*np.asarray(centre, dtype=float), float(inner), float(outer)])


def polygon(vertices, hole: bool = False) -> tuple:
    """A convex polygon of the plane (its vertices, turned counterclockwise if needed)."""
    v = np.asarray(vertices, dtype=float).reshape(-1, 2)
    if not 3 <= len(v) <= K.MAX_VERTICES:
        raise ValueError(f"polygon: from 3 to {K.MAX_VERTICES} vertices")
    area = 0.5 * np.sum(v[:, 0] * np.roll(v[:, 1], -1) - np.roll(v[:, 0], -1) * v[:, 1])
    if area < 0:
        v = v[::-1]
    centre = v.mean(axis=0)
    return (K.POLYGON, hole, [*centre, float(len(v)), *v.ravel()])


def ellipse(centre, a: float, b: float, angle: float = 0.0, hole: bool = True) -> tuple:
    """An ellipse of semi-axes ``a`` (along the direction ``angle``, radians) and ``b``."""
    c = np.asarray(centre, dtype=float)
    return (K.POLAR, hole, [*c, float(angle), 1.0, float(a), float(b), 0.0, min(a, b)])


def polar(centre, r0: float, c2: float, c4: float = 0.0, angle: float = 0.0,
          hole: bool = True) -> tuple:  # fmt: skip
    """A polar curve ``r(φ) = r0 (1 + c2 cos 2φ + c4 cos 4φ)``, ``φ`` from ``angle``."""
    phi = np.linspace(0.0, 2.0 * math.pi, 721)
    r = r0 * (1.0 + c2 * np.cos(2.0 * phi) + c4 * np.cos(4.0 * phi))
    if r.min() <= 0.0:
        raise ValueError("polar: a positive radius in every direction")
    c = np.asarray(centre, dtype=float)
    return (K.POLAR, hole, [*c, float(angle), 0.0, float(r0), float(c2), float(c4),
                            float(r.min())])  # fmt: skip


def arc(centre, radius: float, direction: float, half_angle: float, thickness: float,
        hole: bool = False) -> tuple:  # fmt: skip
    """A kidney of the plane: the arc of the circle of ``centre`` and ``radius`` within
    ``half_angle`` (radians, at most a right angle) of ``direction``, thickened by
    ``thickness`` on either side (at most the radius)."""
    if not 0.0 <= half_angle <= 0.5 * math.pi + 1e-12:
        raise ValueError("arc: a half angle from 0 to a right angle")
    if not 0.0 < thickness <= radius * (1.0 + 1e-12):
        raise ValueError("arc: a thickness above 0, at most the radius of the arc")
    c = np.asarray(centre, dtype=float)
    return (K.ARC, hole, [*c, float(radius), float(direction), float(half_angle),
                          float(thickness)])  # fmt: skip


def box(centre, half, rotation=None, rounding: float = 0.0, hole: bool = False) -> tuple:
    """A box of space: centre, half sizes along its axes (the columns of ``rotation``),
    edges rounded by ``rounding``."""
    r = np.eye(3) if rotation is None else np.asarray(rotation, dtype=float).reshape(3, 3)
    half = np.asarray(half, dtype=float).reshape(3)
    if not 0.0 <= rounding <= half.min():
        raise ValueError("box: a rounding between 0 and the smallest half size")
    return (K.BOX, hole, [*np.asarray(centre, dtype=float), *half, float(rounding), *r.ravel()])


def cylinder(centre, axis, radius: float, half_length: float, hole: bool = False) -> tuple:
    """A finite cylinder of space."""
    e = np.asarray(axis, dtype=float)
    e = e / np.linalg.norm(e)
    return (K.CYLINDER, hole, [*np.asarray(centre, dtype=float), *e, float(radius),
                               float(half_length)])  # fmt: skip


@dataclass
class _Bins:
    owner: np.ndarray
    shifts: np.ndarray
    h: np.ndarray
    n: np.ndarray
    offsets: np.ndarray
    items: np.ndarray


@dataclass
class ShapeTable:
    """The shapes of a periodic cell ``[0, period)`` of the plane or of space: their kinds,
    whether each is a hole, their parameters (rows of :mod:`morphogen.kernels.shapes`) and
    whether the solid fills the cell around the holes (``matrix``)."""

    dimension: int
    period: np.ndarray
    kinds: np.ndarray
    holes: np.ndarray
    params: np.ndarray
    matrix: bool = False
    _bins: dict = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.dimension = int(self.dimension)
        if self.dimension not in (2, 3):
            raise ValueError("shapes: a dimension of 2 or 3")
        width = K.WIDTH_2D if self.dimension == 2 else K.WIDTH_3D
        self.period = np.asarray(self.period, dtype=float).reshape(self.dimension)
        self.kinds = np.asarray(self.kinds, dtype=np.int64).reshape(-1)
        self.holes = np.asarray(self.holes, dtype=np.bool_).reshape(-1)
        params = np.zeros((len(self.kinds), width))
        if len(self.kinds):
            given = np.asarray(self.params, dtype=float).reshape(len(self.kinds), -1)
            params[:, : given.shape[1]] = given[:, :width]
        self.params = params
        if np.any(self.period <= 0):
            raise ValueError("shapes: a positive period")

    @classmethod
    def of(cls, dimension: int, period, shapes, matrix: bool = False) -> ShapeTable:
        """The table of a list of shapes (the tuples of :func:`capsule`, :func:`annulus`,
        :func:`polygon`, :func:`ellipse`, :func:`polar`, :func:`arc`, :func:`box`,
        :func:`cylinder`)."""
        width = K.WIDTH_2D if int(dimension) == 2 else K.WIDTH_3D
        params = np.zeros((len(shapes), width))
        for k, (_, _, p) in enumerate(shapes):
            params[k, : len(p)] = p
        kinds = [s[0] for s in shapes]
        holes = [bool(s[1]) for s in shapes]
        return cls(int(dimension), period, kinds, holes, params, bool(matrix))

    def __len__(self) -> int:
        return len(self.kinds)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """The boxes of the shapes (lower and upper corners, rows)."""
        d, p = self.dimension, self.params
        lo, hi = np.empty((len(self), d)), np.empty((len(self), d))
        for k, kind in enumerate(self.kinds):
            row = p[k]
            if kind == K.CAPSULE:
                a, b, r = row[:d], row[d : 2 * d], row[2 * d]
                lo[k], hi[k] = np.minimum(a, b) - r, np.maximum(a, b) + r
            elif kind == K.ANNULUS:
                c, r = row[:d], row[d + 1]
                lo[k], hi[k] = c - r, c + r
            elif d == 2 and kind == K.POLYGON:
                v = row[3 : 3 + 2 * int(row[2])].reshape(-1, 2)
                lo[k], hi[k] = v.min(axis=0), v.max(axis=0)
            elif d == 2 and kind == K.ARC:
                c, r, psi, half = row[:2], row[2], row[3], row[4]
                turns = np.array([psi - half, psi + half, *(0.5 * math.pi * np.arange(4))])
                off = np.abs((turns[2:] - psi + math.pi) % (2.0 * math.pi) - math.pi)
                turns = np.concatenate([turns[:2], turns[2:][off <= half]])
                ends = c + r * np.column_stack([np.cos(turns), np.sin(turns)])
                lo[k], hi[k] = ends.min(axis=0) - row[5], ends.max(axis=0) + row[5]
            elif d == 2:  # polar
                if int(row[3]) == 1:
                    r = max(row[4], row[5])
                else:
                    r = row[4] * (1.0 + abs(row[5]) + abs(row[6]))
                lo[k], hi[k] = row[:2] - r, row[:2] + r
            elif kind == K.BOX:
                rot = row[7:16].reshape(3, 3)
                extent = np.abs(rot) @ row[3:6]
                lo[k], hi[k] = row[:3] - extent, row[:3] + extent
            else:  # cylinder
                e, r, h = row[3:6], row[6], row[7]
                extent = np.abs(e) * h + r * np.sqrt(np.clip(1.0 - e * e, 0.0, 1.0))
                lo[k], hi[k] = row[:3] - extent, row[:3] + extent
        return lo, hi

    def bins(self, reach: float) -> _Bins:
        """The images of the shapes that reach the cell within ``reach``, in their bins."""
        key = round(float(reach), 12)
        if key in self._bins:
            return self._bins[key]
        d, period = self.dimension, self.period
        lo, hi = self.bounds()
        lo, hi = lo - reach, hi + reach
        owner, shifts, lower, upper = [], [], [], []
        for k in range(len(self)):
            first = np.ceil(-hi[k] / period - 1e-12).astype(int)
            last = np.ceil(1.0 - lo[k] / period - 1e-12).astype(int) - 1
            for idx in itertools.product(
                *[range(a, b + 1) for a, b in zip(first, last, strict=True)]
            ):
                s = np.asarray(idx, dtype=float) * period
                owner.append(k)
                shifts.append(s)
                lower.append(lo[k] + s)
                upper.append(hi[k] + s)
        size = hi - lo
        typical = float(np.median(size.max(axis=1))) if len(self) else float(period.max())
        target = max(typical, 2.0 * float(reach), 1e-9 * float(period.max()))
        n = np.clip(np.floor(period / target), 1, MAX_BINS_PER_AXIS).astype(np.int64)
        while np.prod(n) > MAX_BINS:
            n = np.maximum(1, n // 2)
        h = period / n
        owner_a = np.asarray(owner, dtype=np.int64)
        shifts_a = np.asarray(shifts, dtype=float).reshape(-1, d)
        lower_a = np.asarray(lower, dtype=float).reshape(-1, d)
        upper_a = np.asarray(upper, dtype=float).reshape(-1, d)
        offsets, items = K.register_images(lower_a, upper_a, shifts_a, owner_a, h, n, d)
        bins = _Bins(owner_a, shifts_a, h, n, offsets, items)
        if len(self._bins) > 8:
            self._bins.clear()
        self._bins[key] = bins
        return bins

    def evaluate(self, points, reach: float) -> np.ndarray:
        """The function of the solid at points of the cell's frame (rows), clipped to
        ``[-reach, reach]``."""
        pts = np.asarray(points, dtype=float).reshape(-1, self.dimension)
        out = np.empty(len(pts))
        for start in range(0, len(pts), _CHUNK):
            stop = min(len(pts), start + _CHUNK)
            out[start:stop] = K.evaluate(pts[start:stop], self, reach)
        return out

    @property
    def lipschitz(self) -> float:
        """A bound of the slope of the function (polar holes: their first-order distance)."""
        return 2.0 if np.any(self.kinds[self.holes] == K.POLAR) and self.dimension == 2 else 1.0

    def to_dict(self) -> dict:
        width = 3 + 2 * K.MAX_VERTICES if self.dimension == 2 else K.WIDTH_3D
        return {
            "dimension": self.dimension,
            "period": self.period.tolist(),
            "kinds": self.kinds.tolist(),
            "holes": self.holes.astype(int).tolist(),
            "params": self.params[:, :width].tolist(),
            "matrix": bool(self.matrix),
        }

    @classmethod
    def from_dict(cls, data: dict) -> ShapeTable:
        return cls(int(data["dimension"]), data["period"], data["kinds"],
                   np.asarray(data["holes"], dtype=bool), data["params"],
                   bool(data.get("matrix", False)))  # fmt: skip


@dataclass
class CellGraph:
    """The beams of a periodic cell ``[0, period)``: ``nodes`` (rows, in the cell), beams
    from node ``edges[k, 0]`` to node ``edges[k, 1]`` moved by ``shifts[k]`` periods, their
    ``widths`` (the thickness of a rib of the plane, the diameter of a strut of space) and
    their ``roles`` (:data:`RIB`, :data:`ARM` or :data:`HINGE`)."""

    period: np.ndarray
    nodes: np.ndarray
    edges: np.ndarray
    shifts: np.ndarray
    widths: np.ndarray
    roles: np.ndarray

    def __post_init__(self) -> None:
        self.period = np.asarray(self.period, dtype=float).reshape(-1)
        d = len(self.period)
        self.nodes = np.asarray(self.nodes, dtype=float).reshape(-1, d)
        self.edges = np.asarray(self.edges, dtype=np.int64).reshape(-1, 2)
        self.shifts = np.asarray(self.shifts, dtype=np.int64).reshape(-1, d)
        self.widths = np.asarray(self.widths, dtype=float).reshape(-1)
        self.roles = np.asarray(self.roles, dtype=np.int64).reshape(-1)

    @property
    def dimension(self) -> int:
        return len(self.period)

    @classmethod
    def of(cls, period, ends, widths, roles=None, tol: float = 1e-7) -> CellGraph:
        """The graph of beams given by their two ends (rows of ``ends``, shape ``(m, 2,
        d)``, anywhere in space): the ends brought into the cell are its nodes (merged
        within ``tol`` times the period), and the beams that are the images of another
        are kept once."""
        period = np.asarray(period, dtype=float).reshape(-1)
        d = len(period)
        ends = np.asarray(ends, dtype=float).reshape(-1, 2, d)
        widths = np.broadcast_to(np.asarray(widths, dtype=float), (len(ends),))
        roles = np.zeros(len(ends), dtype=np.int64) if roles is None else np.broadcast_to(
            np.asarray(roles, dtype=np.int64), (len(ends),))  # fmt: skip
        pts = ends.reshape(-1, d)
        frac = pts / period
        cell = np.floor(frac + tol)
        wrapped = np.clip(frac - cell, 0.0, None)
        keys = np.round(wrapped / tol).astype(np.int64)
        top = np.round(1.0 / tol).astype(np.int64)
        keys = np.where(keys >= top, 0, keys)  # the upper faces are the lower ones
        cell = np.where(np.round(wrapped / tol).astype(np.int64) >= top, cell + 1, cell)
        uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        nodes = uniq * tol * period
        ids = inverse.reshape(-1, 2)
        shifts = (cell[1::2] - cell[0::2]).astype(np.int64)
        # one beam per pair of nodes and relative shift, whatever its direction
        a, b = ids[:, 0], ids[:, 1]
        first = shifts[np.arange(len(shifts)), np.argmax(shifts != 0, axis=1)]
        swap = (a > b) | ((a == b) & (first < 0))
        lo = np.where(swap, b, a)
        hi = np.where(swap, a, b)
        rel = np.where(swap[:, None], -shifts, shifts)
        _, keep = np.unique(np.column_stack([lo, hi, rel]), axis=0, return_index=True)
        keep.sort()
        return cls(period, nodes, np.column_stack([lo, hi])[keep], rel[keep], widths[keep],
                   roles[keep])  # fmt: skip

    def vectors(self) -> np.ndarray:
        """The vector of each beam, from its first end to its second."""
        return self.nodes[self.edges[:, 1]] + self.shifts * self.period - self.nodes[
            self.edges[:, 0]]  # fmt: skip

    def lengths(self) -> np.ndarray:
        return np.linalg.norm(self.vectors(), axis=1)

    def material_length(self) -> float:
        """The length of the ribs and hinges (the arms are inside rigid nodes)."""
        return float(np.sum(self.lengths()[self.roles != ARM]))

    def framework(self):
        """The pin-jointed framework of the graph in space (:class:`morphogen.design.frames.
        Framework`; the plane at height 0)."""
        from morphogen.design.frames import Framework

        d = self.dimension
        nodes = np.zeros((len(self.nodes), 3))
        nodes[:, :d] = self.nodes
        shifts = np.zeros((len(self.edges), 3), dtype=np.int64)
        shifts[:, :d] = self.shifts
        box = np.ones(3)
        box[:d] = self.period
        if d == 2:
            box[2] = float(self.period.max())
        return Framework(nodes, self.edges, shifts, box)

    def frame(self, young: float = 1.0, poisson: float = 0.3, shear_coefficient=None):
        """The periodic frame of beams of the graph: in the plane a
        :class:`~morphogen.homogenization.frames.Frame` of rectangular sections ``w x 1``
        (``EA = E w``, ``EI = E w^3 / 12`` per unit depth), in space a
        :class:`~morphogen.homogenization.frames.SpaceFrame` of circular sections of
        diameter ``w``; the arms (rigid nodes and units) as thick as they are long, at least,
        and of :data:`ARM_STIFFNESS` times the modulus, out of the fraction of the frame.
        With a ``shear_coefficient`` (a value, or ``"cowper"``: Cowper's coefficient of the
        section), Timoshenko beams."""
        from morphogen.homogenization import frames

        arm = self.roles == ARM
        e = np.where(arm, ARM_STIFFNESS * young, young)
        # an arm is as thick as it is long (at least), whatever the ribs: a rigid body
        w = np.where(arm, np.maximum(self.widths, self.lengths()), self.widths)
        if self.dimension == 2:
            area, inertia = w, w**3 / 12.0
            shear = frames._shear_stiffness(shear_coefficient, e, poisson, area, "rectangular")
            return frames.Frame(
                self.nodes.copy(), self.edges.copy(), self.shifts.copy(), np.diag(self.period),
                e * area, e * inertia, np.zeros(2), [(np.eye(2), np.zeros(2))],
                np.where(arm, 0.0, area), shear,
            )  # fmt: skip
        r = 0.5 * w
        area = np.pi * r**2
        inertia = np.pi * r**4 / 4.0
        g = e / (2.0 * (1.0 + poisson))
        shear = frames._shear_stiffness(shear_coefficient, e, poisson, area, "circular")
        return frames.SpaceFrame(
            self.nodes.copy(), self.edges.copy(), self.shifts.copy(), np.diag(self.period),
            e * area, e * inertia, g * 2.0 * inertia, 2.0 * inertia / area, np.zeros(3),
            [(np.eye(3), np.zeros(3))], np.where(arm, 0.0, area), shear,
        )  # fmt: skip

    def to_dict(self) -> dict:
        return {
            "period": self.period.tolist(),
            "nodes": self.nodes.tolist(),
            "edges": self.edges.tolist(),
            "shifts": self.shifts.tolist(),
            "widths": self.widths.tolist(),
            "roles": self.roles.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> CellGraph:
        return cls(data["period"], data["nodes"], data["edges"], data["shifts"],
                   data["widths"], data["roles"])  # fmt: skip


@register_kind
class ShapeStructure(Microstructure):
    """Shapes of a periodic cell (:class:`ShapeTable`) tiling space from ``origin``: in the
    plane, prisms along ``axis`` (the cell in the plane of the two other axes, in
    increasing order); in space, the cell along x, y and z. Phase 1 is the solid. The
    graph of its beams, if any (:class:`CellGraph`), is kept in the metadata
    (``cell_graph``), with the framework of its bars (``framework``)."""

    kind = "shape_structure"

    def __init__(self, domain: Domain, table: ShapeTable, *, axis: int = 2, origin=None,
                 **kwargs) -> None:  # fmt: skip
        super().__init__(domain, **kwargs)
        self.table = table
        self.axis = int(axis)
        self.origin = np.asarray(domain.lower if origin is None else origin, dtype=float)
        self.origin = self.origin.reshape(3)
        if table.dimension == 2:
            self._axes = plane_axes(self.axis)
        else:
            self._axes = (0, 1, 2)
        self.lipschitz = table.lipschitz

    @property
    def dimension(self) -> int:
        return self.table.dimension

    def _local(self, points) -> np.ndarray:
        p = np.asarray(points, dtype=float).reshape(-1, 3)
        idx = list(self._axes)
        return p[:, idx] - self.origin[idx]

    def _reach(self, reach: float) -> float:
        cap = 0.25 * float(self.table.period.min())
        return cap if not np.isfinite(reach) else min(float(reach), cap)

    # -- point queries -----------------------------------------------------------------

    def function_at(self, points, reach: float) -> np.ndarray:
        """The implicit function of the solid at points of space, clipped to ``reach``."""
        return self.table.evaluate(self._local(points), float(reach))

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """The implicit function of the solid (phase 1) at points, exact within ``reach``
        of its boundary (at most a quarter of the smallest period)."""
        return self.function_at(points, self._reach(reach))

    def contains(self, points) -> np.ndarray:
        return self.function_at(points, self._reach(1e-6)) < 0.0

    # -- grids -------------------------------------------------------------------------

    def _on_grid(self, grid: Grid, reach: float, supersampling: int = 1) -> np.ndarray:
        """The function at the centres of the voxels of a grid (``supersampling``: the
        fraction of the solid among sub-samples of each voxel instead)."""
        ss = int(supersampling)
        if self.dimension == 2:
            u, v = self._axes
            cu = grid.domain.lower[u] + (np.arange(grid.shape[u] * ss) + 0.5) * (
                grid.spacing[u] / ss)  # fmt: skip
            cv = grid.domain.lower[v] + (np.arange(grid.shape[v] * ss) + 0.5) * (
                grid.spacing[v] / ss)  # fmt: skip
            uu, vv = np.meshgrid(cu - self.origin[u], cv - self.origin[v], indexing="ij")
            values = self.table.evaluate(np.column_stack([uu.ravel(), vv.ravel()]), reach)
            values = values.reshape(len(cu), len(cv))
            if ss > 1:
                inside = (values < 0.0).astype(np.float32)
                values = inside.reshape(grid.shape[u], ss, grid.shape[v], ss).mean(axis=(1, 3))
            na = int(grid.shape[self.axis])
            out = np.broadcast_to(values[:, :, None], (*values.shape, na))
            return np.ascontiguousarray(np.moveaxis(out, [0, 1, 2], [u, v, self.axis]))
        axes = [grid.domain.lower[a] + (np.arange(grid.shape[a] * ss) + 0.5)
                * (grid.spacing[a] / ss) - self.origin[a] for a in range(3)]  # fmt: skip
        shape = tuple(len(c) for c in axes)
        out = np.empty(shape)
        xx, yy = np.meshgrid(axes[0], axes[1], indexing="ij")
        plane = np.column_stack([xx.ravel(), yy.ravel()])
        step = max(1, _CHUNK // max(1, len(plane)))
        for k0 in range(0, shape[2], step):
            zs = axes[2][k0 : k0 + step]
            pts = np.empty((len(plane) * len(zs), 3))
            pts[:, :2] = np.tile(plane, (len(zs), 1))
            pts[:, 2] = np.repeat(zs, len(plane))
            vals = self.table.evaluate(pts, reach).reshape(len(zs), shape[0], shape[1])
            out[:, :, k0 : k0 + len(zs)] = np.moveaxis(vals, 0, 2)
        if ss > 1:
            inside = (out < 0.0).astype(np.float32)
            n = grid.shape
            return inside.reshape(n[0], ss, n[1], ss, n[2], ss).mean(axis=(1, 3, 5))
        return out

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        reach = self._reach(1e-6)
        if ss == 1:
            data = (self._on_grid(grid, reach) < 0.0).astype(np.uint8)
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        data = self._on_grid(grid, reach, ss).astype(np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def level_set(
        self, shape=None, *, voxel_size=None, grid: Grid | None = None, band: float | None = None
    ) -> VoxelImage:
        """The implicit function of the solid at the centres of the voxels, clipped to
        ``[-band, band]`` (default: 4 voxels)."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        band = 4.0 * float(grid.spacing.max()) if band is None else float(band)
        data = self._on_grid(grid, self._reach(band)).astype(np.float32)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    # -- beams -------------------------------------------------------------------------

    @property
    def cell_graph(self) -> CellGraph | None:
        """The graph of the beams of the cell (None for a continuum)."""
        data = self.metadata.get("cell_graph")
        return None if data is None else CellGraph.from_dict(data)

    def frame(self, young=1.0, poisson=0.3, shear_coefficient=None, rigid_joints=None):
        """The periodic frame of beams of the structure (:meth:`CellGraph.frame`); its
        effective stiffness is that of the infinite structure."""
        graph = self.cell_graph
        if graph is None:
            name = self.model.name if self.model is not None else self.kind
            raise ValueError(f"{name}: a continuum without a frame of beams")
        return graph.frame(young, poisson, shear_coefficient)

    # -- description ---------------------------------------------------------------------

    def summary(self) -> dict:
        out = {
            "n_shapes": int(np.sum(~self.table.holes)),
            "n_holes": int(np.sum(self.table.holes)),
        }
        out.update(self.metadata.get("summary", {}))
        return out

    def _geometry(self) -> dict:
        return {
            "table": self.table.to_dict(),
            "axis": self.axis,
            "origin": self.origin.tolist(),
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        table = ShapeTable.from_dict(geometry["table"])
        return cls(domain, table, axis=int(geometry.get("axis", 2)),
                   origin=geometry.get("origin"), **kwargs)  # fmt: skip
