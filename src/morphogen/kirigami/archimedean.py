"""Kirigami sheets on the eleven Archimedean tilings (Avanzini & Mizzi 2026).

An Archimedean tiling covers the plane with regular polygons, every vertex surrounded by
the same polygons in the same order: its vertex configuration (``3.4.6.4``: a triangle, a
square, a hexagon and a square around each vertex). There are eleven of them
(:data:`TILINGS`). The kirigami of a tiling of edge ``l`` (Avanzini & Mizzi 2026, Fig. 2)
cuts at each vertex one slit along each of its edges, from the vertex to a free end, and
turns all of them by the same angle ``alpha`` about their vertex: the two slits of an
edge, one from each of its ends, become parallel, ``l sin(alpha)`` apart. The slits are
slots of width ``b`` (the cut), square at their vertex and round at their free end. The
strip of material between the two slits of an edge is a ligament of width

    ``d = l sin(alpha) - b``,  that is  ``sin(alpha) = (d + b) / l``,

and the polygons of the tiling become blocks, each joined to the ligaments of its edges
through necks: the material between the free end of a slit and the opposing slit, the one
that leaves the far vertex of its edge into the same polygon, ``p`` wide (the
interconnection width of the paper). ``l``, ``b``, ``d`` and ``p`` set the whole sheet: the
neck fixes the length of each slit, the same for the slits that enter the same kind of
polygon (:attr:`ArchimedeanSheet.slit_lengths`). The paper (its Supporting Information,
Eq. S16) measures the neck from the free end to the centre line of the opposing slit,
``p + b``, so that a slit entering a polygon of interior angle ``beta`` is

    ``s = sqrt(l^2 - (d + b)^2) - (d + b) / tan(beta) - (p + b) / sin(beta)``
    ``  = (l sin(beta - alpha) - p - b) / sin(beta)``

(``neck_rule="paper"``, the default). In the octagons and dodecagons the foot of that
distance falls behind the vertex of the opposing slit, where the slot ends: the true gap
is wider than ``p``. ``neck_rule="clearance"`` makes the true gap ``p`` instead (the free
end ``p + b / 2`` from the nearest slot of the far vertex), which lengthens those slits by
up to 2 % at the prototypes of the paper. The blocks turn as the sheet is pulled, winding
the ligaments: chiral mechanisms whose Poisson's ratio is negative.

* :func:`archimedean_tiling`: a tiling of unit edge in its rectangular periodic cell (the
  cells of the paper's Table 1): its vertices, its directed edges with the polygon on
  their left, its faces and vertex configurations;
* :class:`ArchimedeanSheet`: the cut sheet: the angle ``alpha``, the slits (their
  vertices, directions, lengths and polygons), the ligaments (their overlap and
  slenderness, length over width), the exact porosity, the narrowest wall between two
  cuts, the conditions of the paper (:meth:`~ArchimedeanSheet.issues`: ligaments that
  form and end before the vertices of their edge, a slenderness between 4 and 100, no
  cuts that overlap; its Eq. S27), the slots as capsules of
  a periodic cell, and a finite sheet of cells between two clamping pads as a
  :class:`~morphogen.kirigami.notation.Pattern` (its cut files, checks, meshes and
  simulations: :mod:`morphogen.kirigami`);
* :func:`feasibility`: the conditions over a grid of ``d`` and ``p`` (the feasibility
  domains of the paper);
* :func:`effective_properties`: the small-strain plane-stress Young's moduli and
  Poisson's ratios of the periodic cell, by finite elements (``mmg2d`` meshes).

The model ``archimedean_kirigami`` (:class:`morphogen.models.ArchimedeanKirigami`) makes
the periodic cell a microstructure of morphoGen.
"""

from __future__ import annotations

import functools
import itertools
import math
import re
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.spatial import cKDTree

#: The eleven tilings by their vertex configuration, in the order of the paper
TILINGS = (
    "3.3.3.3.3.3",
    "4.4.4.4",
    "6.6.6",
    "3.3.3.3.6",
    "3.3.3.4.4",
    "3.3.4.3.4",
    "3.4.6.4",
    "3.6.3.6",
    "3.12.12",
    "4.6.12",
    "4.8.8",
)
#: Their names
NAMES = {
    "3.3.3.3.3.3": "triangular",
    "4.4.4.4": "square",
    "6.6.6": "hexagonal",
    "3.3.3.3.6": "snub hexagonal",
    "3.3.3.4.4": "elongated triangular",
    "3.3.4.3.4": "snub square",
    "3.4.6.4": "rhombitrihexagonal",
    "3.6.3.6": "trihexagonal (kagome)",
    "3.12.12": "truncated hexagonal",
    "4.6.12": "truncated trihexagonal",
    "4.8.8": "truncated square",
}
#: The design rules of the paper on the slenderness of the ligaments (length over width)
SLENDERNESS = (4.0, 100.0)
#: The chord tolerance of the round ends of the slots in the polygons of a sheet (mm)
ARC_TOLERANCE = 0.01
#: How the neck sets the length of a slit: the closed form of the paper, or the true gap
NECK_RULES = ("paper", "clearance")

_S3 = math.sqrt(3.0)


def _ring(centre, radius: float, start: float, n: int) -> np.ndarray:
    """The vertices of a regular ``n``-gon of circumradius ``radius``, the first at the
    angle ``start`` (degrees)."""
    a = np.radians(start + 360.0 / n * np.arange(n))
    return np.asarray(centre, dtype=float) + radius * np.column_stack([np.cos(a), np.sin(a)])


def _circumradius(n: int) -> float:
    return 1.0 / (2.0 * math.sin(math.pi / n))


def _definition(name: str):
    """The tiling of unit edge: two lattice vectors, the vertices of a primitive cell and
    the sides of the rectangular cell (those of the paper)."""
    if name == "3.3.3.3.3.3":
        return (1.0, 0.0), (0.5, _S3 / 2), [(0.0, 0.0)], (1.0, _S3)
    if name == "4.4.4.4":
        return (1.0, 0.0), (0.0, 1.0), [(0.0, 0.0)], (1.0, 1.0)
    if name == "6.6.6":  # hexagons with a vertex up, sharing their vertical edges along x
        return (_S3, 0.0), (_S3 / 2, 1.5), _ring((0, 0), 1.0, 90.0, 6), (_S3, 3.0)
    if name == "3.3.3.3.6":  # hexagons turned by atan(sqrt(3) / 5) from their lattice
        a = math.sqrt(7.0)
        phi = math.degrees(math.atan(_S3 / 5.0))
        return (a, 0.0), (a / 2, a * _S3 / 2), _ring((0, 0), 1.0, phi, 6), (a, a * _S3)
    if name == "3.3.3.4.4":  # rows of squares along x between rows of triangles
        return (1.0, 0.0), (0.5, 1.0 + _S3 / 2), [(0.0, 0.0), (0.0, 1.0)], (1.0, 2.0 + _S3)
    if name == "3.3.4.3.4":  # squares turned by +15 and -15 degrees, sharing their corners
        a = math.sqrt(2.0 + _S3)
        return (a, 0.0), (0.0, a), _ring((0, 0), 1 / math.sqrt(2), 60.0, 4), (a, a)
    if name == "3.4.6.4":  # hexagons with a flat side to their neighbours, squares between
        a = 1.0 + _S3
        return (a, 0.0), (a / 2, a * _S3 / 2), _ring((0, 0), 1.0, 30.0, 6), (a, a * _S3)
    if name == "3.6.3.6":
        return (2.0, 0.0), (1.0, _S3), [(0, 0), (1, 0), (0.5, _S3 / 2)], (2.0, 2 * _S3)
    if name == "3.12.12":  # dodecagons sharing an edge with their neighbours
        a = 2.0 + _S3
        ring = _ring((0, 0), _circumradius(12), 15.0, 12)
        return (a, 0.0), (a / 2, a * _S3 / 2), ring, (a, a * _S3)
    if name == "4.6.12":  # dodecagons with squares between them, a lattice vector along y
        a = 3.0 + _S3
        ring = _ring((0, 0), _circumradius(12), 15.0, 12)
        return (0.0, a), (a * _S3 / 2, a / 2), ring, (a * _S3, a)
    if name == "4.8.8":  # the cell of the paper: squares along the axes
        h = (1.0 + math.sqrt(2.0)) / math.sqrt(2.0)
        side = 2.0 + math.sqrt(2.0)
        return (h, h), (-h, h), _ring((0, 0), _circumradius(8), 22.5, 8), (side, side)
    raise KeyError(name)


def _expanded(text: str) -> list[int]:
    """The polygons of a vertex configuration written with dots and powers (``3^4.6``)."""
    out = []
    for part in text.split("."):
        m = re.fullmatch(r"(\d+)(?:\^(\d+))?", part.strip())
        if m is None:
            raise ValueError(f"tiling: not a vertex configuration: {text!r}")
        out += [int(m.group(1))] * int(m.group(2) or 1)
    return out


def _cyclic_forms(seq: list[int]) -> set[tuple[int, ...]]:
    n = len(seq)
    forms = set()
    for s in (seq, seq[::-1]):
        for k in range(n):
            forms.add(tuple(s[k:] + s[:k]))
    return forms


def tiling_name(name: str) -> str:
    """The canonical vertex configuration of a tiling: a configuration in any order or
    direction around the vertex, with powers (``3^4.6``, ``6.3.6.3``), or a name
    (``kagome``, ``snub square``)."""
    key = str(name).strip().lower().replace("_", " ").replace("-", " ")
    for canon, label in NAMES.items():
        if key == label or (label.endswith(")") and key in label.strip(")").split(" (")):
            return canon
    if key == "honeycomb":
        return "6.6.6"
    try:
        forms = _cyclic_forms(_expanded(key))
    except ValueError:
        raise ValueError(f"tiling: one of {list(TILINGS)} or their names, got {name!r}") from None
    for canon in TILINGS:
        if tuple(int(x) for x in canon.split(".")) in forms:
            return canon
    raise ValueError(f"tiling: {name!r} is not one of the eleven Archimedean tilings")


@dataclass(frozen=True, eq=False)
class ArchimedeanTiling:
    """An Archimedean tiling of unit edge in its rectangular periodic cell ``period``: the
    vertices in the cell, the directed edges (``tails`` to ``heads``, unit ``vectors``,
    the index of the ``reverse`` of each), the face on the left of each directed edge
    (``left``, an index of ``face_sizes``)."""

    name: str
    period: np.ndarray
    vertices: np.ndarray
    tails: np.ndarray
    heads: np.ndarray
    vectors: np.ndarray
    reverse: np.ndarray
    left: np.ndarray
    face_sizes: np.ndarray

    @property
    def n_vertices(self) -> int:
        return len(self.vertices)

    @property
    def n_edges(self) -> int:
        """The edges of the cell (each directed edge and its reverse count once)."""
        return len(self.tails) // 2

    def angles(self) -> np.ndarray:
        """The directions of the directed edges (radians)."""
        return np.arctan2(self.vectors[:, 1], self.vectors[:, 0])

    def outgoing(self, vertex: int) -> np.ndarray:
        """The directed edges from a vertex, counterclockwise from the direction ``-pi``."""
        out = np.flatnonzero(self.tails == vertex)
        return out[np.argsort(self.angles()[out], kind="stable")]

    def configuration(self, vertex: int = 0) -> tuple[int, ...]:
        """The polygons around a vertex, counterclockwise."""
        return tuple(int(self.face_sizes[self.left[e]]) for e in self.outgoing(vertex))

    def interior_angles(self) -> np.ndarray:
        """The interior angle of the polygon on the left of each directed edge."""
        n = self.face_sizes[self.left].astype(float)
        return math.pi * (n - 2.0) / n


@functools.cache
def archimedean_tiling(name: str) -> ArchimedeanTiling:
    """The tiling of unit edge in its rectangular cell (see :class:`ArchimedeanTiling`):
    the cells of the paper (Avanzini & Mizzi 2026, Table 1), ``l x l sqrt(3)`` for the
    triangles, ``l sqrt(7) x l sqrt(21)`` for the snub hexagonal tiling, ``l (2 + sqrt(2))``
    square for the truncated square tiling (its squares along the axes), and so on."""
    name = tiling_name(name)
    a1, a2, motif, (width, height) = _definition(name)
    a1, a2 = np.asarray(a1, dtype=float), np.asarray(a2, dtype=float)
    motif = np.asarray(motif, dtype=float).reshape(-1, 2)
    period = np.array([width, height])
    span = math.ceil(2.0 * (width + height) / min(np.linalg.norm(a1), np.linalg.norm(a2)))
    ij = np.array(list(itertools.product(range(-span, span + 1), repeat=2)), dtype=float)
    points = (motif[None, :, :] + (ij @ np.vstack([a1, a2]))[:, None, :]).reshape(-1, 2)
    tol = 1e-9
    wrapped = points - np.floor(points / period + tol) * period
    wrapped[np.abs(wrapped - period) < tol * period] = 0.0
    wrapped[np.abs(wrapped) < tol] = 0.0
    order = np.lexsort((wrapped[:, 1], wrapped[:, 0]))
    unique = []
    for p in wrapped[order]:
        if not unique or np.abs(p - unique[-1]).max() > 1e-7:
            unique.append(p)
    vertices = np.array(unique)
    tree = cKDTree(vertices, boxsize=period + 1e-12)
    keep = np.ones(len(vertices), dtype=bool)
    for i, j in sorted(tree.query_pairs(1e-6)):
        keep[max(i, j)] = False
    vertices = vertices[keep]
    # the directed edges: the vertices at unit distance, images in the cells around
    shifts = np.array([(i * width, j * height) for i in (-1, 0, 1) for j in (-1, 0, 1)])
    cloud = (vertices[None, :, :] + shifts[:, None, :]).reshape(-1, 2)
    owner = np.tile(np.arange(len(vertices)), len(shifts))
    near = cKDTree(cloud).query_ball_point(vertices, 1.0 + 1e-6)
    tails, heads, vectors = [], [], []
    for i, found in enumerate(near):
        for k in found:
            d = cloud[k] - vertices[i]
            if abs(math.hypot(d[0], d[1]) - 1.0) < 1e-6:
                tails.append(i)
                heads.append(int(owner[k]))
                vectors.append(d)
    tails, heads = np.array(tails), np.array(heads)
    vectors = np.array(vectors)
    vectors /= np.linalg.norm(vectors, axis=1)[:, None]
    m = len(tails)
    reverse = np.full(m, -1)
    for e in range(m):
        cand = np.flatnonzero((tails == heads[e]) & (heads == tails[e]))
        hit = cand[np.abs(vectors[cand] + vectors[e]).max(axis=1) < 1e-6]
        reverse[e] = hit[0]
    # the faces: the next edge of the face on the left of a -> b leaves b just clockwise
    # of b -> a
    angles = np.arctan2(vectors[:, 1], vectors[:, 0])
    ranked = {}
    for v in range(len(vertices)):
        out = np.flatnonzero(tails == v)
        ranked[v] = list(out[np.argsort(angles[out], kind="stable")])
    nxt = np.empty(m, dtype=int)
    for e in range(m):
        around = ranked[int(heads[e])]
        nxt[e] = around[(around.index(reverse[e]) - 1) % len(around)]
    left = np.full(m, -1)
    sizes = []
    for e in range(m):
        if left[e] >= 0:
            continue
        cycle, f = [], e
        while left[f] < 0:
            left[f] = len(sizes)
            cycle.append(f)
            f = nxt[f]
        sizes.append(len(cycle))
    tiling = ArchimedeanTiling(name, period, vertices, tails, heads, vectors, reverse, left,
                               np.array(sizes))  # fmt: skip
    expected = _cyclic_forms([int(x) for x in name.split(".")])
    if any(tiling.configuration(v) not in expected for v in range(len(vertices))):
        raise RuntimeError(f"the tiling {name} was not built right")  # pragma: no cover
    return tiling


# -- the cut sheet --------------------------------------------------------------------------


def _rotated(u: np.ndarray, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.column_stack([c * u[..., 0] - s * u[..., 1], s * u[..., 0] + c * u[..., 1]])


def _clip(t0, t1, r0, r1, bounds) -> float:
    """The first parameter ``L >= 0`` of the line ``(t0 + L t1, r0 + L r1)`` in the box
    ``bounds = (tmin, tmax, rmin, rmax)`` (``inf``: never)."""
    lo, hi = 0.0, math.inf
    for p0, p1, a, b in ((t0, t1, bounds[0], bounds[1]), (r0, r1, bounds[2], bounds[3])):
        if abs(p1) < 1e-15:
            if not a <= p0 <= b:
                return math.inf
            continue
        x, y = (a - p0) / p1, (b - p0) / p1
        lo, hi = max(lo, min(x, y)), min(hi, max(x, y))
    return lo if lo <= hi else math.inf


def _disc(t0, t1, r0, r1, ct, cr, radius) -> float:
    """The first parameter ``L >= 0`` of the line in the disc (``inf``: never)."""
    dt, dr = t0 - ct, r0 - cr
    a = t1 * t1 + r1 * r1
    b = 2.0 * (dt * t1 + dr * r1)
    c = dt * dt + dr * dr - radius * radius
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return math.inf
    root = math.sqrt(disc)
    lo, hi = (-b - root) / (2.0 * a), (-b + root) / (2.0 * a)
    if hi < 0.0:
        return math.inf
    return max(lo, 0.0)


def _reach(direction, start, slot, half: float, reach: float) -> float:
    """The length of a slit from the origin along ``direction`` at which its free end
    comes within ``reach`` of the slot that leaves ``start`` along ``slot`` (a half-strip
    of half-width ``half``, square at its start): the first entry of the line into the
    slot grown by ``reach``, a half-strip, a rectangle at its end and two discs."""
    n = np.array([-slot[1], slot[0]])
    t0, r0 = -float(start @ slot), -float(start @ n)
    t1, r1 = float(direction @ slot), float(direction @ n)
    return min(
        _clip(t0, t1, r0, r1, (0.0, math.inf, -half - reach, half + reach)),
        _clip(t0, t1, r0, r1, (-reach, 0.0, -half, half)),
        _disc(t0, t1, r0, r1, 0.0, half, reach),
        _disc(t0, t1, r0, r1, 0.0, -half, reach),
    )


def _segment_distances(a0, a1, b0, b1) -> np.ndarray:
    """The distances between the segments ``a0 a1`` and ``b0 b1`` (rows)."""
    from morphogen.kirigami.geometry import segment_distances

    return segment_distances(a0, a1, b0, b1)[0]


@dataclass(frozen=True)
class ArchimedeanSheet:
    """The kirigami of an Archimedean tiling (see the module): ``tiling`` (a vertex
    configuration or a name), ``edge`` ``l`` the edge of the tiling, ``cut_width`` ``b``
    the width of the cuts, ``ligament`` ``d`` the distance between the two parallel cuts
    of an edge (the width of the ligaments), ``neck`` ``p`` the interconnection width,
    from the free end of a cut to the opposing cut, ``handedness`` the turn of the cuts
    about their vertex, counterclockwise (1) or clockwise (-1) seen from above the sheet
    (the mirror image of the sheet, but for the snub hexagonal tiling, itself chiral,
    whose two senses give two sheets), and ``neck_rule`` how the neck sets the length of
    the slits (see the module: ``"paper"``, the closed form of the paper, or
    ``"clearance"``, the true gap). Lengths in any unit (mm in the paper: ``l = 15``,
    ``b = 1``, ``d`` from 0.1 to 6.5, ``p`` from 0.1 to 4)."""

    tiling: str = "3.6.3.6"
    edge: float = 15.0
    cut_width: float = 1.0
    ligament: float = 1.0
    neck: float = 2.25
    handedness: int = 1
    neck_rule: str = "paper"

    def __post_init__(self) -> None:
        object.__setattr__(self, "tiling", tiling_name(self.tiling))
        for key in ("edge", "cut_width", "ligament", "neck"):
            value = float(getattr(self, key))
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{key}: positive")
            object.__setattr__(self, key, value)
        if self.handedness not in (1, -1):
            raise ValueError("handedness: 1 (counterclockwise) or -1 (clockwise)")
        if self.neck_rule not in NECK_RULES:
            raise ValueError(f"neck_rule: one of {list(NECK_RULES)}")
        if self.ligament + self.cut_width >= self.edge:
            raise ValueError(
                f"ligament + cut_width ({self.ligament + self.cut_width:g}) must stay below "
                f"the edge ({self.edge:g}): sin(alpha) = (d + b) / l"
            )

    # -- the geometry ----------------------------------------------------------------------

    @property
    def base(self) -> ArchimedeanTiling:
        """The tiling of unit edge."""
        return archimedean_tiling(self.tiling)

    @property
    def alpha(self) -> float:
        """The turn of the cuts about their vertex (radians): ``sin(alpha) = (d + b) / l``."""
        return math.asin((self.ligament + self.cut_width) / self.edge)

    @property
    def period(self) -> np.ndarray:
        """The sides of the rectangular periodic cell."""
        return self.edge * self.base.period

    @property
    def vertices(self) -> np.ndarray:
        return self.edge * self.base.vertices

    @cached_property
    def directions(self) -> np.ndarray:
        """The unit direction of the slit along each directed edge of the cell."""
        return _rotated(self.base.vectors, self.handedness * self.alpha)

    @cached_property
    def entered(self) -> np.ndarray:
        """The number of sides of the polygon that each slit enters (on the side of its
        turn: the left of its edge for a counterclockwise turn)."""
        t = self.base
        face = t.left if self.handedness == 1 else t.left[t.reverse]
        return t.face_sizes[face]

    @cached_property
    def lengths(self) -> np.ndarray:
        """The length of each slit, from its vertex to the centre of its round end. By the
        paper's rule, its free end ``p + b`` from the centre line of the opposing slit
        (Eq. S16; 0 where ``p`` reaches the bound of Eq. S20, ``l sin(beta - alpha) - b``);
        by the clearance, ``p`` from the slots of the far vertex of its edge, but the slot
        parallel to it (``nan``: never that close; 0: closer from the start)."""
        t, l = self.base, self.edge
        if self.neck_rule == "paper":
            n = self.entered.astype(float)
            beta = np.pi * (n - 2.0) / n
            s = (l * np.sin(beta - self.alpha) - self.neck - self.cut_width) / np.sin(beta)
            return np.maximum(s, 0.0)
        half = 0.5 * self.cut_width
        reach = self.neck + half
        out = np.empty(len(t.tails))
        for e in range(len(t.tails)):
            start = l * t.vectors[e]  # the far vertex, from the near one
            others = [f for f in t.outgoing(int(t.heads[e])) if f != t.reverse[e]]
            best = min(_reach(self.directions[e], start, self.directions[f], half, reach)
                       for f in others)  # fmt: skip
            out[e] = best if math.isfinite(best) else math.nan
        return out

    @property
    def slit_lengths(self) -> dict[int, tuple[float, ...]]:
        """The distinct lengths of the slits by the number of sides of the polygon they
        enter (one length but where the far vertices of the slits that enter the same
        polygon differ)."""
        out: dict[int, tuple[float, ...]] = {}
        for n in sorted(set(self.entered.tolist())):
            values = np.sort(self.lengths[self.entered == n])
            distinct = [float(values[0])]
            for x in values[1:]:
                if not abs(x - distinct[-1]) <= 1e-9 * self.edge:
                    distinct.append(float(x))
            out[int(n)] = tuple(distinct)
        return out

    @cached_property
    def overlaps(self) -> np.ndarray:
        """The overlap of the two parallel slits of each edge of the cell along their
        direction (the length of the ligament between them; negative: no ligament), one
        per edge (each directed edge with a lower index than its reverse)."""
        t = self.base
        own = np.flatnonzero(np.arange(len(t.tails)) < t.reverse)
        c = self.edge * math.cos(self.alpha)
        mine, theirs = self.lengths[own], self.lengths[t.reverse[own]]
        return np.minimum(mine, c) - np.maximum(0.0, c - theirs)

    @property
    def slenderness(self) -> np.ndarray:
        """The slenderness of the ligaments of the cell: their length over their width."""
        return self.overlaps / self.ligament

    def ligament_types(self) -> dict[tuple[int, int], float]:
        """The slenderness of the ligaments by the polygons of their two slits."""
        t = self.base
        own = np.flatnonzero(np.arange(len(t.tails)) < t.reverse)
        out: dict[tuple[int, int], float] = {}
        for k, e in enumerate(own):
            key = tuple(sorted((int(self.entered[e]), int(self.entered[t.reverse[e]]))))
            out[key] = float(self.slenderness[k])
        return dict(sorted(out.items()))

    def slits(self) -> tuple[np.ndarray, np.ndarray]:
        """The centre lines of the slits of the cell: their vertices and free ends."""
        start = self.vertices[self.base.tails]
        return start, start + self.lengths[:, None] * self.directions

    @cached_property
    def min_wall(self) -> float:
        """The narrowest wall of material between the slots of two different vertices, the
        periodic images included (``d`` and ``p`` for a sheet whose slits meet nothing
        else; negative: the cuts overlap)."""
        if not np.all(np.isfinite(self.lengths)):
            return -math.inf
        a, b = self.slits()
        t = self.base
        reach = 2.0 * float(np.max(self.lengths)) + 2.0 * self.cut_width
        span = math.ceil(reach / float(self.period.min()))
        steps = range(-span, span + 1)
        shifts = np.array(list(itertools.product(steps, steps)), dtype=float) * self.period
        i, j = np.triu_indices(len(a))
        same = t.tails[i] == t.tails[j]
        rows, cols, offs = [], [], []
        for s in shifts:
            far = np.linalg.norm(self.vertices[t.tails[j]] + s - self.vertices[t.tails[i]],
                                 axis=1)  # fmt: skip
            sel = far < reach
            if not np.any(s):
                sel &= ~same  # the slots of one vertex meet at it
            rows.append(i[sel])
            cols.append(j[sel])
            offs.append(np.broadcast_to(s, (int(sel.sum()), 2)))
        rows, cols, offs = np.concatenate(rows), np.concatenate(cols), np.concatenate(offs)
        if len(rows) == 0:  # slits too short to come near those of another vertex
            return math.inf
        dist = _segment_distances(a[rows], b[rows], a[cols] + offs, b[cols] + offs)
        return float(dist.min()) - self.cut_width

    def star_polygons(self, tolerance: float = ARC_TOLERANCE) -> list[np.ndarray]:
        """The outline of the slots of each vertex of the cell, counterclockwise: the
        slots, square at the vertex and round at their free ends (chords within
        ``tolerance``), meet in a star whose notches between two slots are the
        intersections of their sides."""
        half = 0.5 * self.cut_width
        chord = math.acos(max(-1.0, 1.0 - tolerance / half))  # the half angle of a chord
        steps = max(4, math.ceil(math.pi / (2.0 * chord)))
        arc = np.linspace(-0.5 * math.pi, 0.5 * math.pi, steps + 1)
        out = []
        t = self.base
        for v in range(t.n_vertices):
            edges = np.flatnonzero(t.tails == v)
            ang = np.arctan2(self.directions[edges, 1], self.directions[edges, 0])
            edges = edges[np.argsort(ang, kind="stable")]
            centre = self.vertices[v]
            ring = []
            k = len(edges)
            for q in range(k):
                e, f = edges[q], edges[(q + 1) % k]
                u, w = self.directions[e], self.directions[f]
                n = np.array([-u[1], u[0]])
                tip = centre + self.lengths[e] * u
                ring.extend(tip + half * (np.cos(arc)[:, None] * u + np.sin(arc)[:, None] * n))
                theta = (math.atan2(w[1], w[0]) - math.atan2(u[1], u[0])) % (2.0 * math.pi)
                bis = (u + w) / np.linalg.norm(u + w)
                ring.append(centre + half / math.sin(0.5 * theta) * bis)
            out.append(np.array(ring))
        return out

    @cached_property
    def porosity(self) -> float:
        """The exact area fraction of the slots (the stars of the vertices, apart when the
        cuts do not overlap): per vertex, the polygon of the sides of its slots and the
        notches between them, and a half disc at each free end."""
        if self.min_wall < 0.0:
            raise ValueError("porosity: the cuts overlap")
        half = 0.5 * self.cut_width
        t = self.base
        area = 0.0
        for v in range(t.n_vertices):
            edges = np.flatnonzero(t.tails == v)
            ang = np.arctan2(self.directions[edges, 1], self.directions[edges, 0])
            edges = edges[np.argsort(ang, kind="stable")]
            centre = self.vertices[v]
            ring = []
            k = len(edges)
            for q in range(k):
                e, f = edges[q], edges[(q + 1) % k]
                u, w = self.directions[e], self.directions[f]
                n = np.array([-u[1], u[0]])
                tip = centre + self.lengths[e] * u
                theta = (math.atan2(w[1], w[0]) - math.atan2(u[1], u[0])) % (2.0 * math.pi)
                if half / math.tan(0.5 * theta) > min(self.lengths[e], self.lengths[f]):
                    raise ValueError("porosity: slits shorter than the notches of their vertex")
                bis = (u + w) / np.linalg.norm(u + w)
                notch = centre + half / math.sin(0.5 * theta) * bis
                ring += [tip - half * n, tip + half * n, notch]
            ring = np.array(ring)
            x, y = ring[:, 0], ring[:, 1]
            area += 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
            area += k * 0.5 * math.pi * half * half
        return area / float(np.prod(self.period))

    # -- the conditions of the paper ---------------------------------------------------------

    def issues(self, slenderness=SLENDERNESS) -> list[str]:
        """What keeps the sheet from the designs of the paper (empty: feasible; its
        Eq. S27): slits that cannot reach the neck ``p`` or overlap other cuts (the sheet
        falls apart), slits that run past the far vertex of their edge (its ``u <= 0``: the
        ligament would run over the vertex), parallel slits that do not overlap (no
        ligaments form), ligaments too stout or too slender (their length over their width
        outside ``slenderness``, 4 to 100)."""
        out = []
        if not np.all(np.isfinite(self.lengths)) or np.any(self.lengths <= 0.0):
            out.append("a neck of p cannot be left at the free end of some slits")
            return out
        if np.any(self.lengths >= self.edge * math.cos(self.alpha)):
            out.append("some slits run past the far vertex of their edge: their ligament "
                       "would run over it")  # fmt: skip
        if self.min_wall <= 0.0:
            out.append(f"the cuts overlap (narrowest wall {self.min_wall:.4g}): the sheet "
                       "falls apart")  # fmt: skip
        if np.any(self.overlaps <= 0.0):
            out.append("the parallel cuts of some edges do not overlap: no ligament forms")
        else:
            low, high = slenderness
            s = self.slenderness
            if s.min() < low:
                out.append(f"ligaments too stout: slenderness {s.min():.4g} below {low:g}")
            if s.max() > high:
                out.append(f"ligaments too slender: slenderness {s.max():.4g} above {high:g}")
        return out

    @property
    def feasible(self) -> bool:
        """Whether the sheet meets the conditions of the paper (:meth:`issues`)."""
        return not self.issues()

    def summary(self) -> dict:
        """The geometry of the sheet in numbers."""
        out = {
            "tiling": self.tiling,
            "alpha_deg": math.degrees(self.alpha),
            "period": tuple(float(x) for x in self.period),
            "slit_lengths": self.slit_lengths,
            "slenderness": self.ligament_types(),
            "min_wall": self.min_wall,
            "feasible": self.feasible,
        }
        if self.min_wall >= 0.0:
            out["porosity"] = self.porosity
        return out

    # -- the slots as shapes, a finite sheet ------------------------------------------------

    def capsules(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """The centre lines of the slots of the cell, each the capsule of radius ``b / 2``
        about it: the union of the slots of a vertex is that of their capsules, the round
        ends at the vertex covered by the other slots (their angles below 180 degrees)."""
        a, b = self.slits()
        return list(zip(a, b, strict=True))

    def pattern(self, columns: int = 3, rows: int = 3, *, pad: float = 12.0, pull: str = "x",
                tolerance: float = ARC_TOLERANCE):  # fmt: skip
        """A sheet of ``columns x rows`` cells between two solid pads ``pad`` long at its
        clamped ends, as a :class:`~morphogen.kirigami.notation.Pattern` of holes (the
        stars of the vertices, clipped to the band of the cells): its cut files
        (:func:`~morphogen.kirigami.write_svg`, :func:`~morphogen.kirigami.write_dxf`), its
        checks, meshes and simulations. ``pull``: ``"x"`` (the first side of the cell
        along the pull) or ``"y"`` (the cell turned a quarter, its second side along the
        pull: the sheets of the paper pulled along ``y``)."""
        from morphogen.kirigami.notation import Hole, Pattern

        if pull not in ("x", "y"):
            raise ValueError("pull: 'x' or 'y'")
        columns, rows = int(columns), int(rows)
        if columns < 1 or rows < 1:
            raise ValueError("columns and rows: at least 1")
        pad = float(pad)
        if pad < 0.0:
            raise ValueError("pad: not negative")
        w, h = self.period if pull == "x" else self.period[::-1]
        stars = self.star_polygons(tolerance)
        centres = self.vertices
        if pull == "y":  # turned a quarter clockwise: (x, y) -> (y, W - x)
            turn = np.array([[0.0, 1.0], [-1.0, 0.0]])
            stars = [s @ turn.T + [0.0, self.period[0]] for s in stars]
            centres = centres @ turn.T + [0.0, self.period[0]]
        length, width = columns * w + 2.0 * pad, rows * h
        lo, hi = pad, pad + columns * w
        holes = []
        reach = float(np.nanmax(self.lengths)) + self.cut_width
        for i in range(-1, columns + 1):
            for j in range(-1, rows + 1):
                shift = np.array([pad + i * w, j * h])
                for star, c in zip(stars, centres, strict=True):
                    x, y = c + shift
                    if x < lo - reach or x > hi + reach or y < -reach or y > width + reach:
                        continue
                    holes.extend(Hole(q) for q in _clip_box(star + shift, lo, hi, 0.0, width))
        text = (f"{self.tiling} kirigami: l={self.edge:g} b={self.cut_width:g} "
                f"d={self.ligament:g} p={self.neck:g}")  # fmt: skip
        if self.neck_rule != "paper":
            text += f" ({self.neck_rule})"
        return Pattern(length, width, holes=tuple(holes), band=(lo, hi), text=text)


def _area(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _clip_half(poly: np.ndarray, axis: int, bound: float, above: bool) -> list[np.ndarray]:
    """The parts of a simple polygon on one side of the line ``x[axis] = bound`` (above it
    or below), each a simple polygon: the stretches of its outline on that side, joined
    along the line between the two ends of each interval of the line inside the polygon
    (a concave polygon may leave several parts)."""
    side = poly[:, axis] - bound if above else bound - poly[:, axis]
    inside = side > 1e-12
    if inside.all():
        return [poly]
    if not inside.any():
        return []
    n = len(poly)
    start = int(np.flatnonzero(~inside)[0])
    chains, current = [], None
    for k in range(start, start + n):
        p, q = poly[k % n], poly[(k + 1) % n]
        ip, iq = inside[k % n], inside[(k + 1) % n]
        if ip:
            current.append(p)
        if ip != iq:
            cut = p + (side[k % n] / (side[k % n] - side[(k + 1) % n])) * (q - p)
            if iq:
                current = [cut]
            else:
                current.append(cut)
                chains.append(current)
    # along the line, the intervals inside the polygon run between consecutive crossings
    other = 1 - axis
    ends = sorted([(c[0][other], i, 0) for i, c in enumerate(chains)]
                  + [(c[-1][other], i, 1) for i, c in enumerate(chains)])  # fmt: skip
    partner = {}
    for a, b in zip(ends[0::2], ends[1::2], strict=True):
        exit_, entry = (a, b) if a[2] == 1 else (b, a)
        partner[exit_[1]] = entry[1]
    out, used = [], set()
    for first in range(len(chains)):
        if first in used:
            continue
        ring, c = [], first
        while c not in used:
            used.add(c)
            ring.extend(chains[c])
            c = partner[c]
        part = np.array(ring)
        keep = np.r_[True, np.linalg.norm(np.diff(part, axis=0), axis=1) > 1e-12]
        part = part[keep]
        if len(part) >= 3 and abs(_area(part)) > 1e-12:
            out.append(part)
    return out


def _clip_box(poly: np.ndarray, x0: float, x1: float, y0: float, y1: float) -> list[np.ndarray]:
    """The parts of a simple polygon in the box ``[x0, x1] x [y0, y1]``."""
    parts = [poly]
    for axis, bound, above in ((0, x0, True), (0, x1, False), (1, y0, True), (1, y1, False)):
        parts = [q for part in parts for q in _clip_half(part, axis, bound, above)]
    return parts


# -- the feasibility domain and the mechanics --------------------------------------------------


def feasibility(tiling: str, edge: float = 15.0, cut_width: float = 1.0, ligaments=None,
                necks=None, *, handedness: int = 1, slenderness=SLENDERNESS,
                neck_rule: str = "paper") -> dict:  # fmt: skip
    """The conditions of the paper over a grid of ligament widths ``d`` (rows) and necks
    ``p`` (columns), as in its feasibility domains (Fig. 2L and Fig. S2; by default ``d``
    and ``p`` from 0.1 to the edge over 2 and 4 in 40 steps): ``feasible`` (bool), the
    smallest and largest slenderness of the ligaments (``nan`` where the slits cannot be
    drawn) and ``issues`` (the first issue of each point, or "")."""
    d = np.linspace(0.1, 0.5 * edge, 40) if ligaments is None else np.asarray(ligaments, float)
    p = np.linspace(0.1, 4.0, 40) if necks is None else np.asarray(necks, dtype=float)
    shape = (len(d), len(p))
    ok = np.zeros(shape, dtype=bool)
    smin, smax = np.full(shape, np.nan), np.full(shape, np.nan)
    first = np.full(shape, "", dtype=object)
    for i, di in enumerate(d):
        for j, pj in enumerate(p):
            if di + cut_width >= edge:
                first[i, j] = "d + b reaches the edge"
                continue
            k = ArchimedeanSheet(tiling, edge, cut_width, float(di), float(pj), handedness,
                                 neck_rule)  # fmt: skip
            found = k.issues(slenderness)
            ok[i, j] = not found
            first[i, j] = found[0] if found else ""
            if np.all(np.isfinite(k.lengths)) and np.all(k.overlaps > 0.0):
                smin[i, j], smax[i, j] = k.slenderness.min(), k.slenderness.max()
    return {"ligament": d, "neck": p, "feasible": ok, "slenderness_min": smin,
            "slenderness_max": smax, "issues": first}  # fmt: skip


def plane_stress_material(young: float, poisson: float):
    """The material whose plane strain is the plane stress of ``(young, poisson)``:
    ``E' = E (1 + 2 nu) / (1 + nu)^2``, ``nu' = nu / (1 + nu)``."""
    from morphogen.homogenization import Material

    nu = float(poisson)
    young = float(young) * (1.0 + 2.0 * nu) / (1.0 + nu) ** 2
    return Material(young=young, poisson=nu / (1.0 + nu))


def effective_properties(sheet: ArchimedeanSheet, young: float = 1.0, poisson: float = 0.3,
                         *, size: float | None = None, order: int = 2,
                         hausdorff: float | None = None) -> dict:  # fmt: skip
    """The small-strain plane-stress properties of the periodic cell by finite elements
    (periodic conditions on the rectangular cell, the slots void): the in-plane stiffness
    ``C`` (Voigt 11, 22, 12, engineering shear), the Young's moduli over that of the
    material ``E_x / E`` and ``E_y / E``, the Poisson's ratios ``nu_xy = -S_12 / S_11``
    and ``nu_yx = -S_12 / S_22`` and the shear modulus ``G_xy / E`` (the other stresses
    free), the solid fraction and the mesh. ``size`` (default: a third of the narrowest
    of ``b``, ``d`` and ``p``, at most a twentieth of the edge) is the largest edge of the
    triangles, six-node by default (``order``), meshed by ``mmg2d`` on the implicit
    functions of the slots (:func:`~morphogen.mesh.triangles.section_mesh`)."""
    from morphogen.homogenization.core import Loading
    from morphogen.homogenization.plane import PlaneElasticProblem
    from morphogen.mesh.triangles import section_mesh
    from morphogen.models.archimedean_kirigami import ArchimedeanKirigami as Model

    if sheet.min_wall <= 0.0:
        raise ValueError("effective properties: the cuts overlap")
    model = Model(tiling=sheet.tiling, edge=sheet.edge, cut_width=sheet.cut_width,
                  ligament=sheet.ligament, neck=sheet.neck, handedness=sheet.handedness,
                  neck_rule=sheet.neck_rule)  # fmt: skip
    narrow = min(sheet.cut_width, sheet.ligament, sheet.neck)
    if size is None:
        size = min(narrow / 3.0, sheet.edge / 20.0)
    micro = model.generate(model.cell_domain(1, thickness=size), seed=0)
    mesh = section_mesh(micro, size=float(size), phases="solid", order=order,
                        hausdorff=hausdorff)  # fmt: skip
    problem = PlaneElasticProblem(mesh, {1: plane_stress_material(young, poisson)}, "periodic",
                                  plane="strain")  # fmt: skip
    comps = (0, 1, 5)
    c = np.zeros((3, 3))
    for k, j in enumerate(comps):
        unit = np.zeros(6)
        unit[j] = 1.0
        sol = problem.solve(Loading.strain(unit))
        stress = sol.stress
        c[:, k] = [stress[0, 0], stress[1, 1], stress[0, 1]]
    c = 0.5 * (c + c.T)
    s = np.linalg.inv(c)
    young = float(young)
    return {
        "C": c,
        "E_x": 1.0 / s[0, 0] / young,
        "E_y": 1.0 / s[1, 1] / young,
        "nu_xy": -s[0, 1] / s[0, 0],
        "nu_yx": -s[0, 1] / s[1, 1],
        "G_xy": 1.0 / s[2, 2] / young,
        "solid_fraction": float(np.abs(mesh.areas()).sum() / mesh.box_area()),
        "mesh": mesh,
    }
