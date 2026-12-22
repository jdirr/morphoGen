"""Tesserae: the tessellated cartilage of sharks and rays.

The skeleton of sharks and rays is of unmineralized cartilage wrapped in a mat of
mineralized tiles, the tesserae, some 200 to 500 um wide in adults, four- to twelve-sided
and mostly hexagonal (square in the jaws of some rays), joined by narrow intertesseral
joints: contact zones of 1 to 5 um and fibrous zones of 20 to 30 um whose collagen fibres
run normal to the edges of the tiles (Jayasankar et al. 2017, after Seidel et al. 2016).
The joints of such a "true tessellation" (no gaps, no overlaps, no interdigitation) let the
skeleton bend while the tiles stiffen it; Jayasankar et al. (2017) estimate its in-plane
modulus by a rule of mixtures modified for the orientation of the joint fibres, and find
the hexagonal tiling the stiffest for a given joint width. Dunlop, Weinkamer and Fratzl
(2011) count the tesserae among the interfaces that let stiff biological materials deform.

The model is a mat in the plane normal to ``axis``. In the plane, the tiles are the cells
of a tessellation shrunk by half the joint width ``g`` (the points of a cell farther than
``g / 2`` from its sides; the joint between two tiles is ``g`` wide, Jayasankar's joint
thickness ``t = g / 2`` around each tile):

* ``hexagonal``, ``square``, ``triangular``: the regular tilings, the Voronoi cells of the
  triangular, square and honeycomb lattices, one family of edges along the first axis of
  the plane (as in the figures of Jayasankar et al. 2017), displaced at random by up to
  ``disorder`` cell; a periodic box holds whole cells (the lattice stretches to fit it);
* ``voronoi``: the cells of germs at least ``regularity`` jamming distance of their random
  sequential addition apart (Poisson germs for 0);
* ``laguerre``: the power cells of the discs of the random sequential addition of discs of
  random radii (coefficient of variation ``size_dispersion``), whose cells grow with their
  discs: tiles of unequal sizes.

``tile_size`` is the square root of the mean area of the cells. Each joint between two
tiles is a label whose orientation turns the third axis of a crystal along the normal to
its edge, the direction of its fibres, so that a transversely isotropic joint material
(``Material.hexagonal``) follows them. Along ``axis``, from the lower face of the box: the
cartilage core (``core_thickness``), the tiles (``tile_thickness``; by default up to the
perichondrium), the perichondrium (``perichondrium_thickness``) and, if the box is
taller, the outside.

Closed forms (Jayasankar et al. 2017, Table A.1 and Appendix A): for regular tiles of side
``L`` and joints ``t`` thick around them, the fraction of the mat in the tiles, ``L^2 / (L
+ 2 t / tan 30)^2`` (triangles), ``L^2 / (L + 2 t)^2`` (squares), ``L^2 / (L + t / sin
60)^2`` (hexagons), and the modified rule of mixtures of their in-plane modulus,
:func:`rule_of_mixtures`. The fraction of the joints of a realization is exact (the cells
and the tiles as polygons, :meth:`TesseraeStructure.areas`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar

import numpy as np
from scipy.spatial import cKDTree

from morphogen import settings
from morphogen._utils import check_positive
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.planar import (
    RSA_JAMMING_2D,
    hardcore_germs,
    jamming_distance,
    pixel_centres,
    plane_axes,
)
from morphogen.orientations import matrix_to_euler
from morphogen.seeding import SeedLike, make_rng

TILINGS = ("hexagonal", "square", "triangular", "voronoi", "laguerre")
REGULAR = ("hexagonal", "square", "triangular")
JOINTS, TILES, CORE, PERICHONDRIUM, OUTSIDE = 0, 1, 2, 3, 4

#: Points per k-d tree query (bounds the memory of large grids)
_CHUNK = 1 << 17
#: Range of the shifts of the periodic images in the keys of the edges
_SHIFTS = 5


# ----------------------------------------------------------------------------------
# Regular tilings: geometry and the rule of mixtures of Jayasankar et al. (2017)


def tile_side(tiling: str, tile_size: float, joint_width: float) -> float:
    """The side ``L`` of a regular tile from the size of the cells (square root of their
    area) and the joint width: the cell is the tile grown by ``t = g / 2`` (its side ``L + 2
    t / tan 30`` for a triangle, ``L + 2 t`` for a square, ``L + t / sin 60`` for a hexagon)."""
    t = 0.5 * joint_width
    if tiling == "square":
        return tile_size - 2.0 * t
    if tiling == "hexagonal":
        return tile_size * math.sqrt(2.0 / (3.0 * math.sqrt(3.0))) - t / math.sin(math.pi / 3)
    if tiling == "triangular":
        return tile_size * math.sqrt(4.0 / math.sqrt(3.0)) - 2.0 * t / math.tan(math.pi / 6)
    raise ValueError(f"tiling: one of {list(REGULAR)}")


def tile_fraction(tiling: str, side: float, t: float) -> float:
    """The fraction of the mat in the tiles of a regular tiling (Jayasankar et al. 2017,
    Table A.1): tiles of side ``L``, joints ``t`` thick around them (``t``: half the joint
    between two tiles)."""
    if tiling == "triangular":
        return side**2 / (side + 2.0 * t / math.tan(math.pi / 6)) ** 2
    if tiling == "square":
        return side**2 / (side + 2.0 * t) ** 2
    if tiling == "hexagonal":
        return side**2 / (side + t / math.sin(math.pi / 3)) ** 2
    raise ValueError(f"tiling: one of {list(REGULAR)}")


def tile_area(tiling: str, side: float) -> float:
    """The area of a regular tile of side ``L``."""
    factor = {"triangular": math.sqrt(3.0) / 4.0, "square": 1.0,
              "hexagonal": 1.5 * math.sqrt(3.0)}  # fmt: skip
    return factor[tiling] * side * side


def _reuss(e1: float, e2: float, af: float) -> float:
    return e1 * e2 / (e1 * (1.0 - af) + e2 * af)


def _voigt(e1: float, e2: float, af: float) -> float:
    return e1 * af + e2 * (1.0 - af)


def oriented_mixture(e_tile: float, e_axial: float, e_transverse: float, af: float,
                     theta: float) -> float:  # fmt: skip
    """The modified rule of mixtures of Jayasankar et al. (2017), Eq. 1: ``cos^2(theta)``
    times the Reuss modulus of the tile and of the joint along its fibres plus
    ``sin^2(theta)`` times the Voigt modulus of the tile and of the joint across them
    (``af``: the area fraction of the tile, ``theta``: the angle of the fibres to the load,
    radians)."""
    c2, s2 = math.cos(theta) ** 2, math.sin(theta) ** 2
    return c2 * _reuss(e_tile, e_axial, af) + s2 * _voigt(e_tile, e_transverse, af)


def rule_of_mixtures(tiling: str, side: float, t: float, e_tile: float, e_axial: float,
                     e_transverse: float) -> float:  # fmt: skip
    """The in-plane modulus of a regular tiling by the modified rule of mixtures of
    Jayasankar et al. (2017), Appendix A (their partition scheme A), loaded normal to one
    family of edges: the tile and its joints split into sections, the joint of each a
    Reuss (fibres along the load), Voigt (fibres across it) or oriented (Eq. 1, fibres at
    60 degrees to it) element with the tile, and the sections in series with the joints
    whose fibres run along the load. ``side``: the side ``L`` of the tiles, ``t``: the
    joint around them (half the joint between two tiles), ``e_tile``: the modulus of the
    tiles, ``e_axial`` and ``e_transverse``: those of the joints along and across their
    fibres. At ``t / sqrt(A) = 0.002`` and ``e_tile / e_axial = 23.3`` (``e_transverse /
    e_axial = 1 / 30``), 90.69, 91.51 and 92.22 % of ``e_tile`` for triangles, squares and
    hexagons."""
    theta = math.pi / 3.0
    if tiling == "square":
        af = side / (side + 2.0 * t)
        section = _voigt(e_tile, e_transverse, af)
        return _reuss(section, e_axial, af)
    if tiling == "triangular":
        h1 = t / math.tan(math.pi / 6)
        tile_half = 0.5 * tile_area("triangular", side)
        joint = (2.0 * side + 2.0 * h1) / 2.0 * t
        section = oriented_mixture(e_tile, e_axial, e_transverse,
                                   tile_half / (tile_half + joint), theta)  # fmt: skip
        total = tile_area("triangular", side + 2.0 * h1)
        af = (tile_area("triangular", side) + 2.0 * joint) / total
        return _reuss(section, e_axial, af)
    if tiling == "hexagonal":
        a = t / math.sin(math.pi / 3)
        tile_quarter = 0.25 * tile_area("hexagonal", side)
        joint = (2.0 * side + a) / 2.0 * t
        section = oriented_mixture(e_tile, e_axial, e_transverse,
                                   tile_quarter / (tile_quarter + joint), theta)  # fmt: skip
        af = (tile_area("hexagonal", side) + 4.0 * joint) / tile_area("hexagonal", side + a)
        return _reuss(section, e_axial, af)
    raise ValueError(f"tiling: one of {list(REGULAR)}")


def _lattice(tiling: str, tile_size: float) -> tuple[np.ndarray, np.ndarray]:
    """The rectangular period of a regular lattice (its sides) and the germs of one
    period, in fractions of it: their Voronoi cells are the tiles."""
    if tiling == "square":
        return np.array([tile_size, tile_size]), np.array([[0.5, 0.5]])
    if tiling == "hexagonal":  # flat-topped hexagons: neighbours at 30, 90, 150 degrees
        s = tile_size * math.sqrt(2.0 / math.sqrt(3.0))
        return np.array([s * math.sqrt(3.0), s]), np.array([[0.25, 0.25], [0.75, 0.75]])
    if tiling == "triangular":  # the honeycomb lattice: triangles with horizontal bases
        s = tile_size * math.sqrt(4.0 / math.sqrt(3.0))
        return np.array([s, s * math.sqrt(3.0)]), np.array(
            [[0.25, 1.0 / 6.0], [0.75, 1.0 / 3.0], [0.75, 2.0 / 3.0], [0.25, 5.0 / 6.0]]
        )
    raise ValueError(f"tiling: one of {list(REGULAR)}")


# ----------------------------------------------------------------------------------
# Cells: Voronoi and power (Laguerre) tessellations of the plane


def _polygon_area(poly: np.ndarray) -> float:
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _clip(poly: np.ndarray, tags: list, a: np.ndarray, b: float, tag):
    """The part of a convex polygon (its vertices counterclockwise, ``tags[k]`` the tag of
    its side from vertex ``k`` to ``k + 1``) where ``a . x <= b``, the new side tagged
    ``tag`` (Sutherland and Hodgman)."""
    if not len(poly):
        return poly, tags
    s = poly @ a - b
    out, out_tags = [], []
    m = len(poly)
    for k in range(m):
        p, q = poly[k], poly[(k + 1) % m]
        sp, sq = s[k], s[(k + 1) % m]
        if sp <= 0.0:
            out.append(p)
            out_tags.append(tags[k])
            if sq > 0.0:
                out.append(p + (q - p) * (sp / (sp - sq)))
                out_tags.append(tag)
        elif sq <= 0.0:
            out.append(p + (q - p) * (sp / (sp - sq)))
            out_tags.append(tags[k])
    return np.array(out).reshape(-1, 2), out_tags


class TileCells:
    """The power cells (Laguerre; Voronoi for equal weights) of germs of the plane, in a
    periodic rectangle ``[0, lengths)`` from ``origin`` (the germs and their eight
    neighbouring images, a cell bounded by its own images too: a tile and its image are
    two tiles of the periodic mat) or in the plane (the germs of a window larger than the
    region of interest). The cell of germ ``i`` holds the points of least power ``|x -
    g_i|^2 - w_i``; its side shared with germ ``j`` (an image of it) is the line where their
    powers are equal, at the distance ``(p_j - p_i) / (2 |g_j - g_i|)`` from a point of the
    cell."""

    def __init__(self, germs, weights, lengths, periodic: bool, origin=(0.0, 0.0)) -> None:
        self.origin = np.asarray(origin, dtype=float).reshape(2)
        self.lengths = np.asarray(lengths, dtype=float).reshape(2)
        self.periodic = bool(periodic)
        g = np.asarray(germs, dtype=float).reshape(-1, 2) - self.origin
        if self.periodic:
            g = np.mod(g, self.lengths)
            g[g >= self.lengths] = 0.0
        self.germs = g
        self.n = len(g)
        if self.n < 1 or (self.n < 2 and not self.periodic):
            raise ValueError("tesserae: no cells")
        self.weights = (
            np.zeros(self.n) if weights is None else np.asarray(weights, dtype=float).reshape(-1)
        )
        if self.periodic:
            shifts = np.array([(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)])
        else:
            shifts = np.zeros((1, 2), dtype=int)
        self.shifts = shifts  # the image of index k: shifts[k // n]
        #: the images of the germs in the rectangle: indices home * n + i
        self.home = int(np.flatnonzero((shifts == 0).all(axis=1))[0])
        self.positions = (g[None, :, :] + shifts[:, None, :] * self.lengths).reshape(-1, 2)
        top = float(self.weights.max())
        self.heights = np.tile(np.sqrt(np.maximum(top - self.weights, 0.0)), len(shifts))
        self.tree = cKDTree(np.column_stack([self.positions, self.heights]))
        self.plane_tree = cKDTree(self.positions)

    def _local(self, points) -> np.ndarray:
        p = np.asarray(points, dtype=float).reshape(-1, 2) - self.origin
        if self.periodic:
            p = np.mod(p, self.lengths)
            p[p >= self.lengths] = 0.0
        return p

    # -- points --------------------------------------------------------------------------

    def locate(self, points, reach: float = math.inf):
        """The cell of each point, the germ across its nearest side, the key of that side
        (:meth:`edge_key`) and the distance of the point to it (exact within ``reach``, at
        least ``reach`` beyond)."""
        q = self._local(points)
        m = len(q)
        n = self.n
        total = len(self.positions)
        cell = np.zeros(m, dtype=np.int64)
        across = np.zeros(m, dtype=np.int64)
        key = np.zeros(m, dtype=np.int64)
        dist = np.full(m, np.inf)
        q3 = np.column_stack([q, np.zeros(m)])
        for start in range(0, m, _CHUNK):
            todo, k = np.arange(start, min(m, start + _CHUNK)), min(total, 12)
            while todo.size:
                dd, idx = self.tree.query(q3[todo], k=k, workers=settings.workers())
                own = idx[:, :1]
                pos = self.positions[idx]
                gap = np.linalg.norm(pos[:, 1:] - pos[:, :1], axis=2)
                d = (dd[:, 1:] ** 2 - dd[:, :1] ** 2) / (2.0 * np.maximum(gap, 1e-300))
                j = np.argmin(d, axis=1)
                rows = np.arange(len(todo))
                dmin = d[rows, j]
                other = idx[rows, j + 1]
                cell[todo] = own[:, 0] % n
                across[todo] = other % n
                key[todo] = self.edge_key(own[:, 0], other)
                dist[todo] = dmin
                bound = dd[:, 0] + 2.0 * np.minimum(dmin, reach)
                again = (dd[:, -1] <= bound) & (k < total)
                todo, k = todo[again], min(total, 2 * k)
        return cell, across, key, dist

    def edge_key(self, a, b) -> np.ndarray:
        """The key of the side between the images ``a`` and ``b`` (indices of
        :attr:`positions`): the pair of germs, the smaller first, and the shift of the
        image of the second from that of the first (for a germ and its own image, the shift
        whose first nonzero component is positive)."""
        a, b = np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
        n = self.n
        i, j = a % n, b % n
        shift = self.shifts[b // n] - self.shifts[a // n]
        negative = (shift[:, 0] < 0) | ((shift[:, 0] == 0) & (shift[:, 1] < 0))
        swap = (i > j) | ((i == j) & negative)
        lo, hi = np.where(swap, j, i), np.where(swap, i, j)
        shift = np.where(swap[:, None], -shift, shift)
        h = _SHIFTS // 2
        code = (shift[:, 0] + h) * _SHIFTS + (shift[:, 1] + h)
        return (lo * n + hi) * _SHIFTS * _SHIFTS + code

    # -- polygons ------------------------------------------------------------------------

    def _cell(self, i: int, bounds: np.ndarray):
        """The polygon of the cell of germ ``i`` (counterclockwise) and the image across
        each of its sides (-1: the bounds of the window)."""
        g = self.germs[i]
        w = self.weights
        top = float(w.max())
        (x0, y0), (x1, y1) = bounds
        poly0 = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)
        total = len(self.positions)
        k = min(total, 16)
        own = self.home * self.n + i
        while True:
            dd, idx = self.plane_tree.query(g, k=k)
            poly, tags = poly0, [-1, -1, -1, -1]
            for jj in np.atleast_1d(idx):
                if jj == own:
                    continue
                q = self.positions[jj]
                a = 2.0 * (q - g)
                b = float(q @ q - g @ g - w[jj % self.n] + w[i])
                poly, tags = _clip(poly, tags, a, b, int(jj))
                if not len(poly):
                    return poly, tags
            radius = float(np.max(np.linalg.norm(poly - g, axis=1))) if len(poly) else 0.0
            needed = radius + math.sqrt(radius * radius + top - w[i])
            if k >= total or np.atleast_1d(dd)[-1] > needed:
                return poly, tags
            k = min(total, 2 * k)

    def _bounds(self) -> np.ndarray:
        if self.periodic:
            return np.array([-self.lengths, 2.0 * self.lengths])
        lo, hi = self.germs.min(axis=0), self.germs.max(axis=0)
        pad = 0.5 * (hi - lo) + 1e-9
        return np.array([lo - pad, hi + pad])

    @cached_property
    def polygons(self) -> list[tuple[np.ndarray, list]]:
        """The cell of each germ: its polygon (in the coordinates from the origin) and the
        image across each of its sides."""
        bounds = self._bounds()
        return [self._cell(i, bounds) for i in range(self.n)]

    @cached_property
    def edges(self) -> np.ndarray:
        """The sorted keys of the sides of the cells (each side between two cells once)."""
        keys = []
        for i, (poly, tags) in enumerate(self.polygons):
            m = len(poly)
            for k, tag in enumerate(tags):
                if tag < 0:
                    continue
                length = np.linalg.norm(poly[(k + 1) % m] - poly[k])
                if length > 1e-9 * float(self.lengths.max()):
                    own = self.home * self.n + i
                    keys.append(int(self.edge_key(np.array([own]), np.array([tag]))[0]))
        return np.unique(np.array(keys, dtype=np.int64))

    def edge_directions(self) -> np.ndarray:
        """The unit normals of the sides (:attr:`edges`): from the first germ of each
        pair to the image of the second, the direction of the fibres of its joint."""
        n = self.n
        keys = self.edges
        h = _SHIFTS // 2
        code = keys % (_SHIFTS * _SHIFTS)
        pair = keys // (_SHIFTS * _SHIFTS)
        i, j = pair // n, pair % n
        shift = np.column_stack([code // _SHIFTS - h, code % _SHIFTS - h])
        v = self.germs[j] + shift * self.lengths - self.germs[i]
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def edge_index(self, keys) -> np.ndarray:
        """The index of sides of given keys among :attr:`edges` (-1 if none)."""
        keys = np.asarray(keys, dtype=np.int64)
        pos = np.searchsorted(self.edges, keys)
        pos = np.minimum(pos, len(self.edges) - 1)
        return np.where(self.edges[pos] == keys, pos, -1)

    def tile(self, i: int, joint_width: float) -> np.ndarray:
        """The polygon of the tile of germ ``i``: its cell less the joint, each side moved
        in by half the joint width (the sides of the bounds of a window kept)."""
        poly, tags = self.polygons[i]
        g = self.germs[i]
        w = self.weights
        out = poly
        out_tags = list(tags)
        for tag in set(tags):
            if tag < 0 or not len(out):
                continue
            q = self.positions[tag]
            a = 2.0 * (q - g)
            b = float(q @ q - g @ g - w[tag % self.n] + w[i])
            out, out_tags = _clip(out, out_tags, a, b - 0.5 * joint_width * np.linalg.norm(a),
                                  -2)  # fmt: skip
        return out

    def areas(self, joint_width: float) -> tuple[np.ndarray, np.ndarray]:
        """The areas of the cells and of their tiles (exact: polygons)."""
        cells = np.array([_polygon_area(p) for p, _ in self.polygons])
        tiles = np.array([_polygon_area(self.tile(i, joint_width)) for i in range(self.n)])
        return cells, tiles


# ----------------------------------------------------------------------------------
# Realizations


def _fibre_frames(fibres: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Bunge angles (degrees) turning the third axis of a crystal along each fibre (rows
    of ``fibres``, in the plane normal to ``normal``), its first along ``normal``."""
    f = fibres / np.linalg.norm(fibres, axis=1, keepdims=True)
    e1 = np.broadcast_to(normal, f.shape)
    e2 = np.cross(f, e1)
    return matrix_to_euler(np.stack([e1, e2, f], axis=1))


@register_kind
class TesseraeStructure(Microstructure):
    """A mat of tiles in the plane normal to ``axis``: the cells of ``germs`` (power cells
    of ``weights``, Voronoi cells without them) shrunk by half the ``joint_width``, over
    ``[base + core, base + core + tiles)`` along the axis, the core below them and the
    perichondrium above them (thicknesses ``core``, ``tiles``, ``perichondrium``), the
    outside beyond."""

    kind = "tesserae"
    pointwise = True

    def __init__(self, domain, axis, germs, weights, joint_width, base, core, tiles,
                 perichondrium, **kwargs):  # fmt: skip
        super().__init__(domain, **kwargs)
        self.axis = int(axis)
        self.germs = np.asarray(germs, dtype=float).reshape(-1, 2)
        self.weights = None if weights is None else np.asarray(weights, dtype=float).reshape(-1)
        self.joint_width = float(joint_width)
        self.base = float(base)
        self.core = float(core)
        self.tiles = float(tiles)
        self.perichondrium = float(perichondrium)

    @property
    def axes(self) -> tuple[int, int]:
        return plane_axes(self.axis)

    @cached_property
    def cells(self) -> TileCells:
        b, c = self.axes
        d = self.domain
        return TileCells(self.germs, self.weights, d.lengths[[b, c]], d.periodic,
                         d.lower[[b, c]])  # fmt: skip

    @property
    def n_cells(self) -> int:
        return len(self.germs)

    # -- layers --------------------------------------------------------------------------

    def layer_bounds(self) -> dict[int, tuple[float, float]]:
        """The intervals along the axis of the core, the tiles, the perichondrium and the
        outside (those of positive thickness, cut at the top of the box; in a box that is
        not periodic, the first extends below it and the last above it)."""
        top = float(self.domain.upper[self.axis])
        z = self.base
        out = {}
        for phase, h in ((CORE, self.core), (TILES, self.tiles),
                         (PERICHONDRIUM, self.perichondrium)):  # fmt: skip
            if h > 0 and z < top:
                out[phase] = (z, min(top, z + h))
            z += h
        if z < top:
            out[OUTSIDE] = (z, top)
        if not self.domain.periodic and out:
            first, last = min(out, key=lambda k: out[k][0]), max(out, key=lambda k: out[k][1])
            out[first] = (-np.inf, out[first][1])
            out[last] = (out[last][0], np.inf)
        return out

    def _wrap_axis(self, z: np.ndarray) -> np.ndarray:
        if not self.domain.periodic:
            return np.asarray(z, dtype=float)
        lo, length = self.domain.lower[self.axis], self.domain.lengths[self.axis]
        z = lo + np.mod(np.asarray(z, dtype=float) - lo, length)
        return np.where(z >= lo + length, lo, z)

    def _layer_of(self, z: np.ndarray) -> np.ndarray:
        """The layer (its phase, the tiles standing for the mat) of each coordinate."""
        z = self._wrap_axis(z)
        out = np.full(len(z), OUTSIDE, dtype=np.uint8)
        for phase, (lo, hi) in self.layer_bounds().items():
            out[(z >= lo) & (z < hi)] = phase
        return out

    def _slab(self, z: np.ndarray, phase: int) -> np.ndarray:
        """The signed distance along the axis to the layer of a phase (negative in it)."""
        bounds = self.layer_bounds().get(phase)
        if bounds is None:
            return np.full(len(z), np.inf)
        lo, hi = bounds
        z = self._wrap_axis(z)
        with np.errstate(invalid="ignore"):
            out = np.maximum(lo - z, z - hi)
            if self.domain.periodic:
                length = self.domain.lengths[self.axis]
                if hi - lo >= length:  # the layer fills the box
                    return np.full(len(z), -np.inf)
                for shift in (-length, length):  # the layer of the neighbouring periods
                    out = np.minimum(out, np.maximum(lo + shift - z, z - hi - shift))
        return out

    # -- the plane -------------------------------------------------------------------------

    def _plane(self, plane: np.ndarray, reach: float):
        """The cell, the side key and the distance to the sides of points of the plane."""
        cell, _, key, dist = self.cells.locate(plane, reach)
        return cell, key, dist

    def _plane_phases(self, plane: np.ndarray) -> np.ndarray:
        _, _, dist = self._plane(plane, 0.5 * self.joint_width)
        return np.where(dist > 0.5 * self.joint_width, TILES, JOINTS).astype(np.uint8)

    # -- point classification ------------------------------------------------------------

    def phases(self, points) -> np.ndarray:
        """The phase of each point."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        b, c = self.axes
        out = self._layer_of(pts[:, self.axis])
        mat = out == TILES
        if mat.any():
            out[mat] = self._plane_phases(pts[mat][:, [b, c]])
        return out

    phases_at = phases

    def contains(self, points) -> np.ndarray:
        """Whether points lie in the tiles (phase 1)."""
        return self.phases(points) == TILES

    # -- labels --------------------------------------------------------------------------

    @property
    def n_edges(self) -> int:
        return len(self.cells.edges)

    @property
    def has_labels(self) -> bool:
        return True

    @property
    def n_labels(self) -> int:
        return self.n_cells + self.n_edges + 3

    @property
    def cell_phases(self) -> np.ndarray:
        """The phase of each label: the tiles, the joints (one label per edge), the core,
        the perichondrium and the outside."""
        return np.concatenate([
            np.full(self.n_cells, TILES), np.full(self.n_edges, JOINTS),
            [CORE, PERICHONDRIUM, OUTSIDE],
        ]).astype(np.uint8)  # fmt: skip

    @cached_property
    def orientations(self) -> np.ndarray:
        """Bunge angles (degrees) of each label: the third crystal axis of each joint along
        the normal to its edge (its collagen fibres), the first along the axis; none for
        the tiles and the layers."""
        b, c = self.axes
        normal = np.eye(3)[self.axis]
        fib2 = self.cells.edge_directions()
        fib = np.zeros((len(fib2), 3))
        fib[:, b], fib[:, c] = fib2[:, 0], fib2[:, 1]
        joints = _fibre_frames(fib, normal) if len(fib) else np.zeros((0, 3))
        return np.vstack([np.zeros((self.n_cells, 3)), joints, np.zeros((3, 3))])

    def _labels_of(self, points) -> np.ndarray:
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        b, c = self.axes
        layer = self._layer_of(pts[:, self.axis])
        first = self.n_cells + self.n_edges
        out = np.where(layer == CORE, first, np.where(layer == PERICHONDRIUM, first + 1,
                                                       first + 2)).astype(np.int64)  # fmt: skip
        mat = layer == TILES
        if mat.any():
            cell, key, dist = self._plane(pts[mat][:, [b, c]], 0.5 * self.joint_width)
            edge = self.cells.edge_index(key)
            out[mat] = np.where(dist > 0.5 * self.joint_width, cell, self.n_cells + edge)
        return out

    # -- discretization ------------------------------------------------------------------

    def _image(self, grid: Grid, plane_fn, layer_values) -> np.ndarray:
        """An image of the grid from the values of the plane of the tiles (computed once on
        the pixels of the plane) and those of the layers."""
        pts, shape = pixel_centres(grid, self.axes)
        z = grid.centers(self.axis)
        layer = self._layer_of(z)
        plane = None
        out = None
        for k, ph in enumerate(layer):
            if ph == TILES:
                if plane is None:
                    plane = plane_fn(pts).reshape(shape)
                values = plane
            else:
                values = np.full(shape, layer_values[int(ph)])
            if out is None:
                out = np.empty((len(z), *shape), dtype=values.dtype)
            out[k] = values
        return np.ascontiguousarray(np.moveaxis(out, 0, self.axis))

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        layers = {CORE: CORE, PERICHONDRIUM: PERICHONDRIUM, OUTSIDE: OUTSIDE}
        if ss == 1:
            data = self._image(grid, self._plane_phases, layers).astype(np.uint8)
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        ph = (self._image(fine, self._plane_phases, layers) == TILES).astype(np.float32)
        nx, ny, nz = grid.shape
        data = ph.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def labels(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """Image of the labels: each tile, each joint between two tiles (see
        :attr:`orientations`), the core, the perichondrium and the outside."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        first = self.n_cells + self.n_edges

        def plane_fn(pts):
            cell, key, dist = self._plane(pts, 0.5 * self.joint_width)
            edge = self.cells.edge_index(key)
            return np.where(dist > 0.5 * self.joint_width, cell, self.n_cells + edge).astype(
                np.int32
            )

        layers = {CORE: first, PERICHONDRIUM: first + 1, OUTSIDE: first + 2}
        data = self._image(grid, plane_fn, layers).astype(np.int32)
        return VoxelImage.from_grid(data, grid, name="cell", metadata=self.image_metadata())

    # -- implicit functions ----------------------------------------------------------------

    def implicit_phases(self) -> list[int]:
        present = set(self.layer_bounds())
        out = {JOINTS, TILES} if TILES in present else set()
        return sorted(out | (present - {TILES}))

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        """The implicit functions of the phases at points: ``max(slab, g / 2 - d)`` for the
        tiles and ``max(slab, d - g / 2)`` for the joints (``slab``: the signed distance to
        the layer of the tiles along the axis, ``d``: the distance to the sides of the
        cells), the signed distances to their layers for the others."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        if self.domain.periodic:
            pts = self.domain.wrap(pts)
        b, c = self.axes
        if not np.isfinite(reach):
            extent = np.ptp(self.germs, axis=0) if not self.domain.periodic else (
                self.domain.lengths[[b, c]])  # fmt: skip
            size = math.sqrt(float(np.prod(np.maximum(extent, 1e-300))) / self.n_cells)
            reach = 0.5 * self.joint_width + 0.25 * size
        z = pts[:, self.axis]
        out = {}
        if TILES in self.layer_bounds():
            slab = self._slab(z, TILES)
            _, _, d = self._plane(pts[:, [b, c]], float(reach))
            half = 0.5 * self.joint_width
            out[TILES] = np.maximum(slab, half - d)
            out[JOINTS] = np.maximum(slab, d - half)
        for phase in (CORE, PERICHONDRIUM, OUTSIDE):
            if phase in self.layer_bounds():
                out[phase] = self._slab(z, phase)
        return {k: out[k] for k in self.implicit_phases()}

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """The implicit function of the tiles."""
        return self.phase_level_sets_at(points, reach)[TILES]

    def phase_level_set(self, phase: int, shape=None, *, voxel_size=None,
                        grid: Grid | None = None) -> VoxelImage:  # fmt: skip
        from morphogen.models.implicit import band_of

        phase = int(phase)
        if phase not in self.implicit_phases():
            raise ValueError(f"phase {phase}: the phases are {self.implicit_phases()}")
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        reach = band_of(grid) + 0.5 * self.joint_width
        nx, ny, nz = grid.shape
        out = np.empty(grid.shape, dtype=np.float32)
        k_step = max(1, _CHUNK // max(1, nx * ny))
        for k0 in range(0, nz, k_step):
            k1 = min(nz, k0 + k_step)
            val = self.phase_level_sets_at(grid.center_points(k0, k1), reach)[phase]
            out[:, :, k0:k1] = val.reshape(nx, ny, k1 - k0)
        return VoxelImage.from_grid(out, grid, name="level_set", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The implicit function of the tiles on a grid."""
        return self.phase_level_set(TILES, shape, voxel_size=voxel_size, grid=grid)

    # -- exact measures ------------------------------------------------------------------

    def cell_areas(self) -> np.ndarray:
        """The areas of the cells (exact polygons)."""
        return np.array([_polygon_area(p) for p, _ in self.cells.polygons])

    def areas(self) -> tuple[np.ndarray, np.ndarray]:
        """The areas of the cells and of their tiles (exact polygons)."""
        return self.cells.areas(self.joint_width)

    def joint_fraction(self) -> float:
        """The fraction of the plane of a periodic box in the joints (exact)."""
        if not self.domain.periodic:
            raise ValueError("joint_fraction: the cells of a periodic box tile it")
        cells, tiles = self.areas()
        return 1.0 - float(tiles.sum() / cells.sum())

    # -- description ---------------------------------------------------------------------

    def summary(self) -> dict:
        return {"n_tiles": self.n_cells}

    def _geometry(self) -> dict:
        return {
            "axis": self.axis,
            "germs": self.germs.tolist(),
            "weights": None if self.weights is None else self.weights.tolist(),
            "joint_width": self.joint_width,
            "base": self.base,
            "core": self.core,
            "tiles": self.tiles,
            "perichondrium": self.perichondrium,
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        g = geometry
        return cls(domain, g["axis"], g["germs"], g.get("weights"), g["joint_width"], g["base"],
                   g["core"], g["tiles"], g["perichondrium"], **kwargs)  # fmt: skip


@register
@dataclass(frozen=True)
class Tesserae(Model):
    """Tessellated cartilage: a mat of mineralized tiles joined by fibrous joints, over a
    cartilage core and under the perichondrium (sharks and rays; Jayasankar et al. 2017).

    Tiles of ``tile_size`` (square root of the mean area of the cells), regular
    (``hexagonal``, ``square``, ``triangular``) or the cells of germs (``voronoi``,
    ``laguerre``), separated by joints ``joint_width`` wide whose fibres run normal to the
    edges, in the plane normal to ``axis``; along it, the core, the tiles and the
    perichondrium.
    """

    name = "tesserae"
    family = "Bio-inspired structures"
    phases: ClassVar[dict[int, str]] = {
        JOINTS: "joints",
        TILES: "tiles",
        CORE: "cartilage core",
        PERICHONDRIUM: "perichondrium",
        OUTSIDE: "outside",
    }
    count_label = "tiles"

    tile_size: float = param(
        1.0, doc="Size of the tiles: the square root of the mean area of the cells (a tile "
        "and its share of the joints)", unit="length",
    )  # fmt: skip
    joint_width: float = param(
        0.04, doc="Width of the joints between neighbouring tiles (twice the joint thickness "
        "t around each tile of Jayasankar et al.)", unit="length",
    )  # fmt: skip
    tiling: str = param(
        "hexagonal", doc="hexagonal, square, triangular, voronoi or laguerre", kind="str"
    )
    regularity: float = param(
        0.7, doc="voronoi, laguerre: least distance of the germs, in jamming distances (0: "
        "Poisson)", kind="fraction",
    )  # fmt: skip
    size_dispersion: float = param(
        0.3, doc="laguerre: coefficient of variation of the radii of the discs of the germs"
    )
    disorder: float = param(
        0.0, doc="hexagonal, square, triangular: random displacement of the germs, in cells",
        kind="fraction",
    )  # fmt: skip
    tile_thickness: float | None = param(
        None, doc="Thickness of the tiles along the axis (default: up to the perichondrium, "
        "at the top of the box)", unit="length",
    )  # fmt: skip
    core_thickness: float = param(
        0.0, doc="Thickness of the cartilage core below the tiles", unit="length"
    )
    perichondrium_thickness: float = param(
        0.0, doc="Thickness of the perichondrium over the tiles", unit="length"
    )
    axis: int = param(2, doc="Normal to the mat (0: x, 1: y, 2: z)", kind="int")

    def _validate(self) -> None:
        check_positive(self.tile_size, "tile_size")
        check_positive(self.joint_width, "joint_width", allow_zero=True)
        check_positive(self.core_thickness, "core_thickness", allow_zero=True)
        check_positive(self.perichondrium_thickness, "perichondrium_thickness", allow_zero=True)
        check_positive(self.size_dispersion, "size_dispersion", allow_zero=True)
        if self.tile_thickness is not None:
            check_positive(self.tile_thickness, "tile_thickness")
        if self.tiling not in TILINGS:
            raise ValueError(f"tiling: one of {list(TILINGS)}")
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        if not 0.0 <= self.regularity <= 0.95:
            raise ValueError("regularity: from 0 (Poisson germs) to 0.95 (near jamming)")
        if not 0.0 <= self.disorder < 0.5:
            raise ValueError("disorder: from 0 to 0.5 cell")
        if self.tiling in REGULAR:
            if not tile_side(self.tiling, self.tile_size, self.joint_width) > 0:
                raise ValueError("joint_width: narrower than the tiles")
        elif self.joint_width >= 0.5 * self.tile_size:
            raise ValueError("joint_width: narrower than the tiles")

    def active_phases(self) -> dict[int, str]:
        out = {JOINTS: self.phases[JOINTS], TILES: self.phases[TILES]}
        if self.core_thickness > 0:
            out[CORE] = self.phases[CORE]
        if self.perichondrium_thickness > 0:
            out[PERICHONDRIUM] = self.phases[PERICHONDRIUM]
        if self.tile_thickness is not None:
            out[OUTSIDE] = self.phases[OUTSIDE]
        return out

    @property
    def has_level_set(self) -> bool:  # type: ignore[override]
        return (
            self.tile_thickness is None
            and self.core_thickness == 0
            and self.perichondrium_thickness == 0
        )

    # -- generation ----------------------------------------------------------------------

    def _regular(self, rng, lower, lengths, periodic: bool) -> np.ndarray:
        cell, basis = _lattice(self.tiling, self.tile_size)
        if periodic:
            counts = np.maximum(1, np.rint(lengths / cell)).astype(int)
            cell = lengths / counts  # whole cells: the lattice stretches to fit the box
            lo, hi = np.zeros(2, dtype=int), counts
            origin = lower + rng.random(2) * cell
        else:
            origin = lower + rng.random(2) * cell
            lo = np.floor((lower - 2.0 * cell - origin) / cell).astype(int)
            hi = np.ceil((lower + lengths + 2.0 * cell - origin) / cell).astype(int)
        i, j = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]), indexing="ij")
        corners = np.column_stack([i.ravel(), j.ravel()])
        germs = ((corners[:, None, :] + basis[None]) * cell).reshape(-1, 2) + origin
        if self.disorder > 0:
            spacing = float(np.sqrt(np.prod(cell) / len(basis)))
            germs += (rng.random(germs.shape) - 0.5) * 2.0 * self.disorder * spacing
        return germs

    def _random(self, rng, lower, lengths, periodic: bool):
        """Germs at least ``regularity`` jamming distance apart, and the weights of their
        power cells (laguerre: the squared radii of their discs)."""
        margin = 0.0 if periodic else 3.0 * self.tile_size
        window = lengths + 2.0 * margin
        area = float(np.prod(window))
        mean = area / self.tile_size**2
        n = max(2, round(mean)) if periodic else max(2, int(rng.poisson(mean)))
        if self.tiling == "voronoi" or self.size_dispersion == 0:
            distance = self.regularity * jamming_distance(n, area)
            return lower - margin + hardcore_germs(n, window, distance, rng), None
        # discs of lognormal radii (unit mean), their coverage that of equal discs at the
        # same regularity, placed from the largest
        cv = self.size_dispersion
        s2 = math.log1p(cv * cv)
        radii = np.sort(rng.lognormal(-0.5 * s2, math.sqrt(s2), n))[::-1]
        cover = (self.regularity**2) * RSA_JAMMING_2D
        if cover > 0:
            radii *= math.sqrt(cover * area / (math.pi * float(np.sum(radii**2))))
            from morphogen.kernels.rsa import random_sequential_addition

            box = np.array([window[0], window[1], 1e-9 * float(window.min())])
            pos = random_sequential_addition(radii, box, 0.0, rng, max_attempts=4000 * n
                                             + 100_000)[:, :2]  # fmt: skip
        else:
            radii *= math.sqrt(0.2 * area / (math.pi * float(np.sum(radii**2))))
            pos = rng.random((n, 2)) * window
        return lower - margin + pos, radii**2

    def generate(self, domain: Domain, seed: SeedLike = None) -> TesseraeStructure:
        rng, seed_info = make_rng(seed)
        ax = self.axis
        b, c = plane_axes(ax)
        lower, lengths = domain.lower[[b, c]], domain.lengths[[b, c]]
        if self.tiling in REGULAR:
            germs, weights = self._regular(rng, lower, lengths, domain.periodic), None
        else:
            germs, weights = self._random(rng, lower, lengths, domain.periodic)
        height = float(domain.lengths[ax])
        tiles = self.tile_thickness
        if tiles is None:
            tiles = height - self.core_thickness - self.perichondrium_thickness
            if not tiles > 0:
                raise ValueError(
                    "tesserae: no room for the tiles between the core and the perichondrium "
                    "(a taller box)"
                )
        return TesseraeStructure(
            domain, ax, germs, weights, self.joint_width, float(domain.lower[ax]),
            self.core_thickness, float(tiles), self.perichondrium_thickness, model=self,
            seed=seed_info,
        )  # fmt: skip

    # -- theory --------------------------------------------------------------------------

    def expected_count(self, domain: Domain) -> float:
        """Mean number of tiles in the domain."""
        b, c = plane_axes(self.axis)
        return float(domain.lengths[b] * domain.lengths[c] / self.tile_size**2)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The fraction of the mat in the tiles and in the joints: exact for regular tiles
        (Jayasankar et al. 2017, Table A.1), to first order in the joint width for the cells
        of Poisson germs (sides ``2 sqrt(lambda)`` long per unit area); Jayasankar's ratio
        ``t / sqrt(A)`` of the joint thickness around a tile to the square root of its area."""
        g = self.joint_width
        out: dict[str, float] = {"tiles_per_area": 1.0 / self.tile_size**2}
        if self.tiling in REGULAR:
            side = tile_side(self.tiling, self.tile_size, g)
            t = 0.5 * g
            frac = tile_fraction(self.tiling, side, t)
            out.update(
                tile_side=side,
                joint_thickness=t,
                t_over_sqrt_area=t / math.sqrt(tile_area(self.tiling, side)),
                tile_fraction=frac,
                joint_fraction=1.0 - frac,
            )
        elif self.regularity == 0 and self.tiling == "voronoi":
            out["joint_fraction_first_order"] = 2.0 * g / self.tile_size
        return out
