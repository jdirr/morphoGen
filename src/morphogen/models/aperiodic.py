"""Aperiodic tilings: struts along the edges of tiles that cover the plane or space
without any period.

The tilings of :class:`AperiodicTiling` (``tiling``):

``penrose``
    the thick and thin rhombi of Penrose's tiling (angles 72° and 36°, in the ratio of
    the golden mean τ), by de Bruijn's pentagrid: fivefold quasi-periodic;
``ammann_beenker``
    the squares and 45° rhombi of the Ammann-Beenker tiling (in the ratio ``1 : √2``), by
    four grids at 45°: eightfold quasi-periodic;
``icosahedral``
    the prolate and oblate golden rhombohedra of the icosahedral tiling of Ammann, Kramer
    and Neri (in the ratio τ), by six grids of planes normal to the fivefold axes of the
    icosahedron: the quasi-periodic tiling of space with the symmetry of the icosahedron;
``pinwheel``
    the right triangles of legs 1 and 2 of Conway and Radin's pinwheel tiling, by
    substitution: in infinitely many orientations, both hands in equal shares;
``hat``
    the hat of Smith, Myers, Kaplan and Goodman-Strauss (2024a), eight kites of the
    [3.4.6.4] Laves tiling, which tiles the plane only aperiodically, with its mirror image
    (one hat in ``1 + τ⁴``), by the substitution of its metatiles H, T, P and F; ``edge``
    its short sides, the long ones √3 as long, or of any ``long_side``: the continuous
    family Tile(a, b) of the same authors, ``a = edge`` and ``b = long_side``, of area
    ``√3 (2 a² + √3 a b + b²)`` and perimeter ``8 a + 6 b`` (the turtle: ``a = √3 b``);
``spectre``
    the spectre of the same authors (2024b), fourteen equal edges, which tiles the plane
    only aperiodically without its mirror image (the chiral aperiodic monotile), by the
    substitution of its nine clusters (the Mystic, two spectres, and eight single ones), in
    twelve orientations, a share ``(5 - √15)/10`` of them turned by 30° from the others.

The substitutions of the hats and spectres follow the constructions of these papers, with
the data of their metatiles, clusters and key points of C. S. Kaplan's programs hatviz and
spectre (BSD 3-Clause license, Copyright (c) 2023 Craig S. Kaplan), written here anew.

The quasi-periodic tilings are those of :mod:`morphogen.automata.tilings`, dual to multigrids (de
Bruijn 1981; Gähler and Rhyner 1986): their offsets are drawn from the seed (a Penrose
pentagrid's summing to 0), which shifts the tiling at random in its hull, so that the
realizations are stationary. Two Penrose tilings have a centre of global fivefold symmetry,
which ``pattern`` places at the centre of the domain: the ``sun`` and the ``star`` (Gardner
1977), their five offsets equal to 1/5 and 2/5. A periodic domain takes their periodic
approximant of order ``approximant`` (the same tiles, the golden or silver mean of the
grids replaced by a ratio of Fibonacci or Pell numbers: a rectangle, or a cube for the
icosahedral tiling, of which the box holds a whole number, fitted to it exactly).

The struts are spherocylinders of radius ``radius`` along every edge of the tiles, with
spheres of ``node_ratio`` radii at their vertices; the radius is given, or solved on each
realization for a ``volume_fraction`` (a distribution draws one radius per strut, its
scale solved for the fraction). The planar tilings are planar networks in the middle
plane ``z`` of the domain (``dimension: 2``), or are stacked in layers ``layer_height``
apart joined by struts along ``z`` at every vertex (``dimension: 3``: prisms over the
tiles, as in the decagonal and octagonal quasicrystals, periodic along their axis). The
framework of the nodes and struts is kept in the metadata, and with ``frame_stiffness``
the stiffness of its frame of beams: that of the cell in a periodic domain, or read inside
the domain when it is not periodic (:mod:`morphogen.homogenization.networks`: the hats,
spectres and pinwheel triangles have no approximant), which is then large (about 40 edges
for the rhombi and struts of a radius above 0.02 edge, more for thinner ones).

Struts bent in arcs (``curvature``, their sagitta over their length): the vertices of the
rhombus tilings, hats and spectres take two colours, the two ends of every strut of
different colours (their tiles have an even number of sides), and every arc bulges to the
left of the way from its end of the first colour to the other. The arcs leave each node
turned to one side, and its neighbours to the other: when the lattice swells, the nodes of
the two colours turn in opposite senses. With struts thicker at their ends (``end_ratio``
over the part ``end_share`` of their length), the nodes turn as solid pieces, and the
rhombus tilings become auxetic, isotropic by their five- or eightfold symmetry (theory
notes). A periodic approximant must have loops of an even number of struts across its box:
those of Penrose have them, those of Ammann and Beenker in an even number of periods.

Approximants and slender struts. The bulk modulus of the rhombus tilings with welded
slender struts converges slowly with the order of the approximant (0.33, 0.39, 0.43, 0.47,
0.49 and 0.50 ``E A / ℓ`` for the orders 3 to 8 of Penrose's tiling and struts of radius
0.01 edge, against 0.48 to 0.52 for a radius of 0.1): small approximants underestimate it
by up to a third, when the Young's modulus, that of the bending of the struts, is within
0.5 % of its limit from order 4 on.

Every rhombus tiling has as many vertices as tiles and four edges at a vertex on
average (``E = 2 F``, Euler's ``V - E + F = 0``): the edges of tiles of mean area ``a``
and edge ``ℓ`` are ``L_A = 2 ℓ / a`` long per unit area. The rhombohedra of the
icosahedral tiling meet six edges at a vertex on average, ``L_V = 3 ℓ / v`` per unit
volume for a mean volume ``v``; stacked layers ``h`` apart, ``L_V = 2 ℓ / (a h) + 1 / a``,
also six edges at a vertex. Thin struts take the fraction ``π r² L_V`` to first order.
"""

from __future__ import annotations

import functools
import itertools
import math
import warnings
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.spatial import cKDTree

from morphogen._utils import check_fraction, check_positive
from morphogen.automata.tilings import (
    GOLDEN,
    GOLDEN_RHOMBOHEDRA,
    SILVER,
    approximant_period,
    make_tiling,
    star,
    tile_edge,
)
from morphogen.design.frames import Framework
from morphogen.distributions import Distribution
from morphogen.domain import Domain
from morphogen.models import _sizes as sizes
from morphogen.models.base import Model, param, register
from morphogen.models.foam import FRAME_STIFFNESS, OpenFoam, frame_summary
from morphogen.models.union import PrimitiveUnion
from morphogen.seeding import SeedLike, make_rng

#: The quasi-periodic tilings dual to multigrids (:mod:`morphogen.automata.tilings`).
MULTIGRID = ("penrose", "ammann_beenker", "icosahedral")
#: The tilings by substitution (non-periodic domains only: they have no approximant).
SUBSTITUTION = ("pinwheel", "hat", "spectre")
#: The tilings of the model.
TILINGS = MULTIGRID + SUBSTITUTION
#: The tilings of space (the others tile the plane).
SPATIAL = ("icosahedral",)
#: The planar tilings whose tiles have an even number of sides: two colours for their
#: vertices, and struts bent in arcs that turn the nodes in alternate senses.
EVEN = ("penrose", "ammann_beenker", "hat", "spectre")
#: The number of offsets of the grids of each multigrid tiling.
GRIDS = {"penrose": 5, "ammann_beenker": 4, "icosahedral": 6}
#: The Penrose tilings of a centre of global fivefold symmetry, and the offset common to the
#: five grids that gives each (the others that sum to an integer, 3/5 and 4/5, give the same
#: two turned by 36°; 0 is singular, five lines through a point): de Bruijn 1981.
PATTERNS = {"sun": 0.2, "star": 0.4}
#: The names of the tiles of each tiling, the larger first (the kinds of its cells).
TILES = {
    "penrose": ("thick", "thin"),
    "ammann_beenker": ("square", "rhombus"),
    "icosahedral": ("prolate", "oblate"),
    "pinwheel": ("direct", "mirror"),
    "hat": ("direct", "mirror"),
    "spectre": ("even", "odd"),
}
#: The share of the larger tile among the tiles of the infinite tiling: τ / (1 + τ) for
#: Penrose rhombi and golden rhombohedra, 1 / (1 + √2) for the squares of Ammann-Beenker,
#: (5 + √15) / 10 for the even spectres (turned by a multiple of 60° from one another),
#: 1/2 + √5/6 for the hats that are not reflected (τ⁴ of them for one reflected).
SHARES = {
    "penrose": GOLDEN / (1.0 + GOLDEN),
    "ammann_beenker": 1.0 / SILVER,
    "icosahedral": GOLDEN / (1.0 + GOLDEN),
    "pinwheel": 0.5,
    "hat": 0.5 + math.sqrt(5.0) / 6.0,
    "spectre": (5.0 + math.sqrt(15.0)) / 10.0,
}
#: The measures (areas, volumes) of the tiles of unit edge, the larger first.
MEASURES = {
    "penrose": (math.sin(2 * math.pi / 5), math.sin(math.pi / 5)),
    "ammann_beenker": (1.0, math.sqrt(0.5)),
    "icosahedral": GOLDEN_RHOMBOHEDRA,
    "pinwheel": (1.0, 1.0),
    "hat": (8.0 * math.sqrt(3.0),) * 2,
    "spectre": (3.0 + 3.0 * math.sqrt(3.0),) * 2,
}
#: The perimeters of the planar tiles of unit edge (the same for both kinds).
PERIMETERS = {
    "penrose": 4.0,
    "ammann_beenker": 4.0,
    "pinwheel": 3.0 + math.sqrt(5.0),
    "hat": 8.0 + 6.0 * math.sqrt(3.0),
    "spectre": 14.0,
}


def mean_tile(name: str) -> float:
    """The mean area (volume for a tiling of space) of the tiles of unit edge of the
    infinite tiling ``name``: their measures weighted by their frequencies."""
    share = SHARES[name]
    large, small = MEASURES[name]
    return share * large + (1.0 - share) * small


def arc_length(sagitta: float) -> float:
    """The length of a circular arc of ``sagitta``, over that of its chord."""
    half = 2.0 * math.atan(2.0 * sagitta)
    return half / math.sin(half) if half > 0 else 1.0


def pinned_stiffness(
    sagitta: float, radius: float, end_ratio: float = 1.0, end_share: float = 0.5,
    length: float = 1.0,
) -> float:  # fmt: skip
    """The stiffness ``F / δ`` along its chord of an elastic arc hinged at its two ends, over
    the Young's modulus of its solid: a circular arc of ``sagitta`` (over its chord of some
    ``length``) and of circular section, its radius ``end_ratio`` times ``radius`` over the
    part ``end_share`` of its length, half at each end. ``δ / F = ∫ y² / EI + ∫ cos² / EA``
    along the arc, ``y`` the height over the chord (Euler-Bernoulli)."""
    half = 2.0 * math.atan(2.0 * sagitta)

    def integrals(t: float) -> tuple[float, float]:  # from -t to t, for a unit chord
        if half == 0.0:
            return 0.0, t
        big = 0.5 / math.sin(half)
        c = math.cos(half)
        height = t * (1.0 + 2.0 * c * c) + 0.5 * math.sin(2.0 * t) - 4.0 * c * math.sin(t)
        return big**3 * height, big * (t + 0.5 * math.sin(2.0 * t))

    whole = integrals(half if half else 1.0)
    share = end_share if end_ratio > 1.0 else 0.0
    thin = integrals((1.0 - share) * (half if half else 1.0))
    bending = (thin[0] + (whole[0] - thin[0]) / end_ratio**4) * length**3
    axial = (thin[1] + (whole[1] - thin[1]) / end_ratio**2) * length
    area = math.pi * radius**2
    return 1.0 / (4.0 * bending / (area * radius**2) + axial / area)


def strut_contacts(frame: Framework, radii, owners, bars, periodic: bool = True) -> int:
    """The number of pairs of struts that touch away from their nodes: struts cut into the
    pieces of a ``frame`` (:meth:`morphogen.design.frames.Framework.divided`, as many for
    each strut, in order) of some ``radii`` (one value or one per piece), ``owners`` the
    strut of each piece and ``bars`` the two nodes of each strut. The struts that share a
    node meet there: they count when they still touch, or touch again, beyond the half of
    the length of one of them."""
    from morphogen.mesh.contours import _segment_distances  # (mesh imports the models)

    if not frame.n_bars:
        return 0
    r = np.broadcast_to(np.asarray(radii, dtype=float), (frame.n_bars,))
    v = frame.vectors()
    start = frame.nodes[frame.bars[:, 0]]
    middle = start + 0.5 * v
    half = 0.5 * np.linalg.norm(v, axis=1)
    box = None
    if periodic:
        middle, box = np.mod(middle, frame.box), frame.box
        middle = np.where(middle >= frame.box, 0.0, middle)
    reach = 2.0 * float((r + half).max())
    i, j = cKDTree(middle, boxsize=box).query_pairs(reach, output_type="ndarray").T
    a, b = owners[i], owners[j]
    i, j, a, b = (k[a != b] for k in (i, j, a, b))
    many = frame.n_bars // len(bars)
    order = np.arange(frame.n_bars) % many
    near = np.column_stack([2 * order < many, 2 * (many - 1 - order) < many])
    shared = bars[a][:, :, None] == bars[b][:, None, :]
    joint = np.any(shared & near[i][:, :, None] & near[j][:, None, :], axis=(1, 2))
    i, j = i[~joint], j[~joint]
    gap = middle[j] - middle[i]
    if periodic:
        gap -= frame.box * np.rint(gap / frame.box)
    p, q = -0.5 * v[i], gap - 0.5 * v[j]
    touch = _segment_distances(p, p + v[i], q, q + v[j]) < r[i] + r[j]
    a, b = np.sort(np.stack([owners[i[touch]], owners[j[touch]]]), axis=0)
    return len(np.unique(a * len(bars) + b))


def edge_framework(ends, ids, box, origin, periodic: bool) -> Framework:
    """The framework of the edges of a tiling: ``ends`` ``(e, 2, 3)``, the two ends of
    each edge, and ``ids`` ``(e, 2)``, the numbers of their vertices. The nodes are given
    from ``origin``, wrapped into the ``box`` of a periodic tiling (whose bars then carry
    the periods they cross, :class:`~morphogen.design.frames.Framework`)."""
    ends = np.asarray(ends, dtype=float).reshape(-1, 2, 3)
    ids = np.asarray(ids, dtype=np.int64).reshape(-1, 2)
    box = np.asarray(box, dtype=float).reshape(3)
    uniq, inverse = np.unique(ids.ravel(), return_inverse=True)
    inverse = inverse.reshape(-1, 2)
    first = np.full(len(uniq), -1, dtype=np.int64)
    flat = inverse.ravel()
    first[flat[::-1]] = np.arange(flat.size)[::-1]  # the first end at each vertex
    nodes = ends.reshape(-1, 3)[first] - np.asarray(origin, dtype=float)
    vectors = ends[:, 1] - ends[:, 0]
    p, q = inverse[:, 0], inverse[:, 1]
    shifts = np.zeros((len(p), 3), dtype=np.int64)
    if periodic:
        nodes = np.mod(nodes, box)
        shifts = np.rint((nodes[p] + vectors - nodes[q]) / box).astype(np.int64)
    return Framework(nodes, np.c_[p, q], shifts, box)


def clipped_length(start, end, lower, upper) -> float:
    """The total length of the parts of the segments ``start``-``end`` (rows) inside the
    box ``[lower, upper]`` (Liang and Barsky's clipping)."""
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    d = end - start
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        t0 = (lower - start) / d
        t1 = (upper - start) / d
    flat = d == 0
    inside = (start >= lower) & (start <= upper)
    lo = np.where(flat, np.where(inside, -np.inf, np.inf), np.minimum(t0, t1))
    hi = np.where(flat, np.where(inside, np.inf, -np.inf), np.maximum(t0, t1))
    t_in = np.maximum(lo.max(axis=1), 0.0)
    t_out = np.minimum(hi.min(axis=1), 1.0)
    return float(np.sum(np.clip(t_out - t_in, 0.0, None) * np.linalg.norm(d, axis=1)))


def stacked_framework(
    plane: Framework, layers: int, height: float, z0: float, periodic: bool
) -> Framework:
    """A planar framework copied on planes ``height`` apart from ``z0`` (``layers`` of
    them in a periodic box, ``layers + 1`` otherwise), each vertex joined to its copy on
    the next plane: the edges of prisms over the tiles."""
    n = plane.n_nodes
    planes = layers if periodic else layers + 1
    nodes, bars, shifts = [], [], []
    for k in range(planes):
        at = plane.nodes.copy()
        at[:, 2] = z0 + k * height
        nodes.append(at)
        bars.append(plane.bars + k * n)
        shifts.append(plane.shifts * np.array([1, 1, 0]))
    for k in range(layers):
        nxt = (k + 1) % planes
        bars.append(np.c_[np.arange(n) + k * n, np.arange(n) + nxt * n])
        up = np.zeros((n, 3), dtype=np.int64)
        up[:, 2] = 1 if periodic and nxt == 0 else 0
        shifts.append(up)
    box = plane.box.copy()
    if periodic:
        box[2] = layers * height
    return Framework(np.concatenate(nodes), np.concatenate(bars), np.concatenate(shifts), box)


# -- substitution tilings ----------------------------------------------------------------


def polygon_framework(polygons, tol: float) -> Framework:
    """The framework of the sides of polygons that tile a part of the plane (a list of
    ``(k, 2)`` arrays, each polygon's vertices in order), in the plane ``z = 0``: their
    vertices closer than ``tol`` merged, and each side split at the vertices of the other
    polygons that lie on it (the T-junctions of tilings that are not edge to edge), each
    edge once. Not periodic: the box of the framework is that of the vertices."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    sizes_ = np.array([len(p) for p in polygons])
    pts = np.concatenate([np.asarray(p, dtype=float).reshape(-1, 2) for p in polygons])
    n = len(pts)
    pairs = cKDTree(pts).query_pairs(tol, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    label = connected_components(graph, directed=False)[1]
    first = np.full(label.max() + 1, -1, dtype=np.int64)
    first[label[::-1]] = np.arange(n)[::-1]
    nodes = pts[first]
    start = np.concatenate([[0], np.cumsum(sizes_)[:-1]])
    idx = np.arange(n)
    nxt = idx + 1
    last = start + sizes_ - 1
    nxt[last] = start
    a, b = label[idx], label[nxt]
    sides = np.unique(np.sort(np.c_[a, b], axis=1), axis=0)
    sides = sides[sides[:, 0] != sides[:, 1]]
    # split the sides at the vertices lying on them
    tree = cKDTree(nodes)
    pa, pb = nodes[sides[:, 0]], nodes[sides[:, 1]]
    mid, half = 0.5 * (pa + pb), 0.5 * np.linalg.norm(pb - pa, axis=1)
    near = tree.query_ball_point(mid, half + tol)
    bars = []
    for k, cand in enumerate(near):
        i, j = sides[k]
        d = pb[k] - pa[k]
        length2 = float(d @ d)
        inner = []
        for c in cand:
            if c in (i, j):
                continue
            w = nodes[c] - pa[k]
            t = float(w @ d) / length2
            if tol / math.sqrt(length2) < t < 1 - tol / math.sqrt(length2):
                if abs(w[0] * d[1] - w[1] * d[0]) / math.sqrt(length2) < tol:
                    inner.append((t, c))
        chain = [i] + [c for _, c in sorted(inner)] + [j]
        bars.extend(itertools.pairwise(chain))
    bars = np.unique(np.sort(np.array(bars, dtype=np.int64).reshape(-1, 2), axis=1), axis=0)
    xyz = np.c_[nodes, np.zeros(len(nodes))]
    box = np.r_[np.ptp(nodes, axis=0), 1.0] if len(nodes) else np.ones(3)
    return Framework(xyz, bars, np.zeros((len(bars), 3), dtype=np.int64), box)


#: The pinwheel triangle of unit short leg: its right angle, the end of its short leg
#: (1) and that of its long leg (2); its hypotenuse is √5 long.
PINWHEEL = np.array([[0.0, 0.0], [0.0, 1.0], [2.0, 0.0]])


def pinwheel_children(triangles: np.ndarray) -> np.ndarray:
    """The five triangles of the pinwheel substitution of each of ``triangles`` (``(k, 3,
    2)``: right angle, end of the short leg, end of the long leg), scaled by ``1/√5``
    (Radin 1994, after Conway): the triangle cut by its altitude, whose small part is one
    child, the other split into two pairs of mirror images, so that both hands occur."""
    r, s, l = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    d = l - s
    t = np.einsum("ij,ij->i", r - s, d) / np.einsum("ij,ij->i", d, d)
    f = s + t[:, None] * d  # the foot of the altitude
    m = 0.5 * (r + l)  # the middle of the long leg
    g = 0.5 * (l + f)
    h = 0.5 * (r + f)
    out = np.stack(
        [
            np.stack([f, s, r], axis=1),
            np.stack([g, m, l], axis=1),
            np.stack([g, m, f], axis=1),
            np.stack([h, r, m], axis=1),
            np.stack([h, f, m], axis=1),
        ],
        axis=1,
    )
    return out.reshape(-1, 3, 2)


def _handedness(triangles: np.ndarray) -> np.ndarray:
    """0 for the triangles turning counterclockwise (right angle, short leg, long leg), 1
    for their mirror images."""
    u = triangles[:, 1] - triangles[:, 0]
    v = triangles[:, 2] - triangles[:, 0]
    return (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0] < 0).astype(np.int8)


def pinwheel_patch(radius: float, edge: float, rng) -> tuple[list, np.ndarray]:
    """The triangles of a pinwheel tiling of short leg ``edge`` that meet the disc of
    ``radius`` about the origin: a supertile large enough to hold a disc twice as wide,
    substituted until its triangles have that leg, the disc placed at random in its
    inscribed disc and the tiling turned at random (its law is isotropic). Returns the
    triangles and their hands (:func:`_handedness`)."""
    inradius = 0.5 * (3.0 - math.sqrt(5.0))  # of the unit pinwheel triangle
    level = 0
    while inradius * math.sqrt(5.0) ** level * edge < 2.0 * radius + 3.0 * edge:
        level += 1
    scale = math.sqrt(5.0) ** level * edge
    tri = PINWHEEL[None] * scale
    a, b, c = 1.0, 2.0, math.sqrt(5.0)  # the incentre of the triangle (a, b, c opposite)
    corners = PINWHEEL * scale
    incentre = (c * corners[0] + b * corners[1] + a * corners[2]) / (a + b + c)
    room = inradius * scale - radius - 1.5 * edge
    rho, phi = room * math.sqrt(rng.random()), 2 * math.pi * rng.random()
    centre = incentre + rho * np.array([math.cos(phi), math.sin(phi)])
    reach = radius + 2.5 * edge
    for _ in range(level):
        tri = pinwheel_children(tri)
        mid = 0.5 * (tri[:, 1] + tri[:, 2])  # the centre of the circumscribed circle
        half = 0.5 * np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1)
        tri = tri[np.linalg.norm(mid - centre, axis=1) <= reach + half]
    theta = 2 * math.pi * rng.random()
    rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    tri = (tri - centre) @ rot.T
    return list(tri), _handedness(tri)


_H = math.sqrt(3.0) / 2.0
#: The spectre of unit edge, Tile(1, 1) of Smith, Myers, Kaplan and Goodman-Strauss
#: (2024): fourteen unit edges at multiples of 30°, its vertices counterclockwise.
SPECTRE = np.array([
    [0.0, 0.0], [1.0, 0.0], [1.5, -_H], [1.5 + _H, 0.5 - _H], [1.5 + _H, 1.5 - _H],
    [2.5 + _H, 1.5 - _H], [3.0 + _H, 1.5], [3.0, 2.0], [3.0 - _H, 1.5], [2.5 - _H, 1.5 + _H],
    [1.5 - _H, 1.5 + _H], [0.5 - _H, 1.5 + _H], [-_H, 1.5], [0.0, 1.0],
])  # fmt: skip
#: The four key points of the spectre that place the clusters of its substitution.
SPECTRE_KEYS = (3, 5, 7, 11)
#: The clusters of the substitution of the spectres: the Mystic (Gamma: two spectres, the
#: second turned by 30° about the eighth vertex of the first), and eight single spectres
#: whose labels set the clusters they become; the children of each, in the order of the
#: transforms of :func:`spectre_transforms` (None: no child at that place).
SPECTRE_RULES = {
    "Gamma": ("Pi", "Delta", None, "Theta", "Sigma", "Xi", "Phi", "Gamma"),
    "Delta": ("Xi", "Delta", "Xi", "Phi", "Sigma", "Pi", "Phi", "Gamma"),
    "Theta": ("Psi", "Delta", "Pi", "Phi", "Sigma", "Pi", "Phi", "Gamma"),
    "Lambda": ("Psi", "Delta", "Xi", "Phi", "Sigma", "Pi", "Phi", "Gamma"),
    "Xi": ("Psi", "Delta", "Pi", "Phi", "Sigma", "Psi", "Phi", "Gamma"),
    "Pi": ("Psi", "Delta", "Xi", "Phi", "Sigma", "Psi", "Phi", "Gamma"),
    "Sigma": ("Xi", "Delta", "Xi", "Phi", "Sigma", "Pi", "Lambda", "Gamma"),
    "Phi": ("Psi", "Delta", "Psi", "Phi", "Sigma", "Pi", "Phi", "Gamma"),
    "Psi": ("Psi", "Delta", "Psi", "Phi", "Sigma", "Psi", "Phi", "Gamma"),
}
#: The turns placing the eight children of a cluster one after another: the angle added
#: (degrees), the key point of the previous child and that of the next that meet.
SPECTRE_TURNS = ((60, 3, 1), (0, 2, 0), (60, 3, 1), (60, 3, 1), (0, 2, 0), (60, 3, 1),
                 (-120, 3, 3))  # fmt: skip


def _turn(degrees: float) -> np.ndarray:
    t = math.radians(degrees)
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _shift(v) -> np.ndarray:
    out = np.eye(3)
    out[:2, 2] = v
    return out


def _apply(t: np.ndarray, points) -> np.ndarray:
    return np.asarray(points, dtype=float) @ t[:2, :2].T + t[:2, 2]


def spectre_transforms(levels: int) -> list[list[np.ndarray]]:
    """The transforms (3 x 3 affine matrices) of the eight children of the clusters of each
    level of the substitution of the spectres, from the first: each child turned by the
    angles of :data:`SPECTRE_TURNS` and moved so that its key point meets that of the
    previous one, the whole mirrored (the clusters of a level are mirror images of those
    of the level below); the key points of a level are four of those of its children."""
    keys = SPECTRE[list(SPECTRE_KEYS)]
    mirror = np.diag([-1.0, 1.0, 1.0])
    out = []
    for _ in range(levels):
        ts = [np.eye(3)]
        total, turn, turned = 0.0, np.eye(3), keys.copy()
        for angle, previous, nxt in SPECTRE_TURNS:
            total += angle
            if angle:
                turn = _turn(total)
                turned = _apply(turn, keys)
            meet = _apply(ts[-1], keys[previous])
            ts.append(_shift(meet - turned[nxt]) @ turn)
        ts = [mirror @ t for t in ts]
        keys = np.array([_apply(ts[6], keys[2]), _apply(ts[5], keys[1]),
                         _apply(ts[3], keys[2]), _apply(ts[0], keys[1])])  # fmt: skip
        out.append(ts)
    return out


@functools.cache
def _spectre_supertile(levels: int, cluster: str) -> tuple[np.ndarray, np.ndarray]:
    transforms, kinds = _spectres(levels, cluster)
    transforms.flags.writeable = False
    kinds.flags.writeable = False
    return transforms, kinds


def spectre_supertile(levels: int, cluster: str = "Delta") -> tuple[np.ndarray, np.ndarray]:
    """The spectres of a cluster substituted ``levels`` times (a mirror image of itself when
    the number is odd: mirrored back here): the transforms of its spectres ``(n, 3, 3)`` and
    their kinds, 1 for the spectres turned by 30° from the others (the second of each
    Mystic), 0 for the others (kept for the next calls)."""
    transforms, kinds = _spectre_supertile(int(levels), str(cluster))
    return transforms.copy(), kinds.copy()


def _spectres(levels: int, cluster: str) -> tuple[np.ndarray, np.ndarray]:
    """The spectres of a cluster substituted ``levels`` times (:func:`spectre_supertile`)."""
    transforms = spectre_transforms(levels)
    stack = [(cluster, levels, np.eye(3))]
    out, kinds = [], []
    second = _shift(SPECTRE[8]) @ _turn(30.0)
    while stack:
        name, level, t = stack.pop()
        if level == 0:
            out.append(t)
            kinds.append(0)
            if name == "Gamma":
                out.append(t @ second)
                kinds.append(1)
            continue
        for child, place in zip(SPECTRE_RULES[name], transforms[level - 1], strict=True):
            if child is not None:
                stack.append((child, level - 1, t @ place))
    out = np.array(out)
    if levels % 2:  # mirrored back: spectres, not their mirror images
        out = np.diag([-1.0, 1.0, 1.0]) @ out
    return out, np.array(kinds, dtype=np.int8)


def _room(polygons: list, radius: float, rng, tol: float):
    """A centre for a disc of ``radius`` covered by a patch of polygons that meet edge to
    edge: the centroid of a polygon drawn at random among those at least ``radius`` from
    the boundary of the patch (the sides that belong to a single polygon), or None."""
    from scipy.spatial import cKDTree

    pts = np.concatenate(polygons)
    counts_ = np.array([len(p) for p in polygons])
    keys = np.round(pts / tol).astype(np.int64)
    _, ids = np.unique(keys, axis=0, return_inverse=True)
    ids = ids.ravel()
    start = np.concatenate([[0], np.cumsum(counts_)[:-1]])
    nxt = np.arange(len(pts)) + 1
    nxt[start + counts_ - 1] = start
    sides = np.sort(np.c_[ids, ids[nxt]], axis=1)
    _, inverse, counts = np.unique(sides, axis=0, return_inverse=True, return_counts=True)
    single = counts[inverse.ravel()] == 1
    a, b = pts[single], pts[nxt][single]
    if not len(a):
        return None
    centres = np.array([p.mean(axis=0) for p in polygons])
    reach = 0.5 * float(np.linalg.norm(b - a, axis=1).max())
    near = cKDTree(0.5 * (a + b)).query(centres)[0]
    candidates = np.flatnonzero(near >= radius + reach)
    if not len(candidates):
        return None
    return centres[rng.choice(candidates)]


def spectre_patch(radius: float, edge: float, rng) -> tuple[list, np.ndarray]:
    """The spectres of edge ``edge`` that meet the disc of ``radius`` about the origin: a
    supertile substituted until a disc of that radius (and two edges) fits in it, the disc
    centred on a spectre drawn at random among those that leave room for it, the tiling
    turned at random (its law is isotropic). Returns the polygons and their kinds (1: the
    spectres turned by 30° from the others)."""
    reach = radius / edge + 2.0
    for levels in range(1, 8):
        transforms, kinds = spectre_supertile(levels)
        polygons = [_apply(t, SPECTRE) for t in transforms]
        centre = _room(polygons, reach, rng, 1e-6)
        if centre is not None:
            break
    else:  # pragma: no cover - a disc of thousands of edges
        raise ValueError("spectre: the domain is too large for the patches of spectres")
    theta = 2 * math.pi * rng.random()
    rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    out, kept = [], []
    for poly, kind in zip(polygons, kinds, strict=True):
        moved = (poly - centre) @ rot.T * edge
        if np.min(np.linalg.norm(moved, axis=1)) <= radius + 2.0 * edge:
            out.append(moved)
            kept.append(kind)
    return out, np.array(kept, dtype=np.int8)


def _hex(x: float, y: float) -> tuple[float, float]:
    """A point of the triangular lattice of the kites, by its coordinates in the basis of
    the vectors at 0° and 60°."""
    return x + 0.5 * y, _H * y


#: The vertices of the hat on the triangular lattice of its kites (:func:`_hex`).
_HAT_LATTICE = ((0, 0), (-1, -1), (0, -2), (2, -2), (2, -1), (4, -2), (5, -1), (4, 0), (3, 0),
                (2, 2), (0, 3), (0, 2), (-1, 2))  # fmt: skip
#: The hat of Smith, Myers, Kaplan and Goodman-Strauss (2024): eight kites of the
#: [3.4.6.4] Laves tiling, its thirteen sides of lengths 1 and √3 (one of length 2, two
#: collinear kite edges), its vertices counterclockwise, in the units of its short sides.
HAT = np.array([_hex(*v) for v in _HAT_LATTICE])
#: The hat with the middle of its side of length 2 (fourteen vertices): the tilings of hats
#: are then edge to edge.
HAT_VERTICES = np.insert(HAT, 3, 0.5 * (HAT[2] + HAT[3]), axis=0)
#: The patch of 29 metatiles of a substitution of the hats (Smith et al. 2024, the
#: construction of Kaplan's hatviz): the first an H, each other glued by its side ``f`` to
#: the side ``e`` of the metatile ``i`` placed before it, ``(i, e, X, f)``, or between the
#: vertex ``a`` of ``i`` and the vertex ``b`` of ``j``, ``(i, a, j, b, X, f)``.
HAT_RULES = (
    ("H",), (0, 0, "P", 2), (1, 0, "H", 2), (2, 0, "P", 2), (3, 0, "H", 2), (4, 4, "P", 2),
    (0, 4, "F", 3), (2, 4, "F", 3), (4, 1, 3, 2, "F", 0), (8, 3, "H", 0), (9, 2, "P", 0),
    (10, 2, "H", 0), (11, 4, "P", 2), (12, 0, "H", 2), (13, 0, "F", 3), (14, 2, "F", 1),
    (15, 3, "H", 4), (8, 2, "F", 1), (17, 3, "H", 0), (18, 2, "P", 0), (19, 2, "H", 2),
    (20, 4, "F", 3), (20, 0, "P", 2), (22, 0, "H", 2), (23, 4, "F", 3), (23, 0, "F", 3),
    (16, 0, "P", 2), (9, 4, 0, 2, "T", 2), (4, 0, "F", 3),
)  # fmt: skip
#: The metatiles of the patch that each new metatile holds.
HAT_CHILDREN = {
    "H": (0, 9, 16, 27, 26, 6, 1, 8, 10, 15),
    "P": (7, 2, 3, 4, 28),
    "F": (21, 20, 22, 23, 24, 25),
    "T": (11,),
}


class _Metatile:
    """A metatile of the hats: its outline and its children, ``(transform, child)``, each
    child a metatile or the kind of a hat (0 direct, 1 reflected)."""

    def __init__(self, outline) -> None:
        self.outline = np.asarray(outline, dtype=float)
        self.children: list = []

    def vertex(self, child: int, index: int) -> np.ndarray:
        t, tile = self.children[child]
        return _apply(t, tile.outline[index % len(tile.outline)])

    def hats(self, t: np.ndarray, out: list) -> None:
        for place, child in self.children:
            if isinstance(child, _Metatile):
                child.hats(t @ place, out)
            else:
                out.append((t @ place, child))


def _segment(p, q) -> np.ndarray:
    """The direct similarity mapping the unit segment along x onto ``p``-``q``."""
    return np.array([[q[0] - p[0], p[1] - q[1], p[0]], [q[1] - p[1], q[0] - p[0], p[1]],
                     [0.0, 0.0, 1.0]])  # fmt: skip


def _match(p1, q1, p2, q2) -> np.ndarray:
    """The direct similarity mapping ``p1`` to ``p2`` and ``q1`` to ``q2``."""
    return _segment(p2, q2) @ np.linalg.inv(_segment(p1, q1))


def _hat_metatiles() -> dict[str, _Metatile]:
    """The four metatiles of the first level (H, T, P, F), their hats half as large as
    :data:`HAT`, one of the four of H reflected."""
    h = _Metatile([(0, 0), (4, 0), (4.5, _H), (2.5, 5 * _H), (1.5, 5 * _H), (-0.5, _H)])
    o = h.outline
    h.children = [
        (_match(HAT[5], HAT[7], o[5], o[0]), 0),
        (_match(HAT[9], HAT[11], o[1], o[2]), 0),
        (_match(HAT[5], HAT[7], o[3], o[4]), 0),
        (_shift((2.5, _H)) @ _turn(120.0) @ np.diag([0.5, -0.5, 1.0]), 1),
    ]
    half = np.diag([0.5, 0.5, 1.0])
    t = _Metatile([(0, 0), (3, 0), (1.5, 3 * _H)])
    t.children = [(_shift((0.5, _H)) @ half, 0)]
    pair = [(_shift((1.5, _H)) @ half, 0), (_shift((0.0, 2 * _H)) @ _turn(-60.0) @ half, 0)]
    p = _Metatile([(0, 0), (4, 0), (3, 2 * _H), (-1, 2 * _H)])
    p.children = list(pair)
    f = _Metatile([(0, 0), (3, 0), (3.5, _H), (3, 2 * _H), (-1, 2 * _H)])
    f.children = list(pair)
    return {"H": h, "T": t, "P": p, "F": f}


def _hat_substitution(tiles: dict[str, _Metatile]) -> dict[str, _Metatile]:
    """The metatiles of the next level: the patch of :data:`HAT_RULES`, from which the new
    outlines are drawn through its key points, each new metatile centred on its outline."""
    patch = _Metatile([])
    for rule in HAT_RULES:
        if len(rule) == 1:
            patch.children.append((np.eye(3), tiles[rule[0]]))
            continue
        if len(rule) == 4:
            i, e, name, side = rule
            p, q = patch.vertex(i, e + 1), patch.vertex(i, e)
        else:
            i, a, j, b, name, side = rule
            p, q = patch.vertex(j, b), patch.vertex(i, a)
        new = tiles[name].outline
        place = _match(new[side], new[(side + 1) % len(new)], p, q)
        patch.children.append((place, tiles[name]))
    v = patch.vertex
    bps1, bps2 = v(8, 2), v(21, 2)
    rbps = _apply(_shift(bps1) @ _turn(-120.0) @ _shift(-bps1), bps2)
    p72, p252 = v(7, 2), v(25, 2)
    # the corner of the new H: where the line through bps1 and rbps meets that of 6.2 and 7.2
    d1, d2 = rbps - bps1, p72 - v(6, 2)
    s = np.linalg.solve(np.c_[d1, -d2], v(6, 2) - bps1)[0]
    llc = bps1 + s * d1
    w = _apply(_turn(-60.0), v(6, 2) - llc)
    outline_h = [llc, bps1, bps1 + w]
    outline_h.append(v(14, 2))
    w = _apply(_turn(-60.0), w)
    outline_h += [outline_h[3] - w, v(6, 2)]
    outlines = {
        "H": outline_h,
        "P": [p72, p72 + (bps1 - llc), bps1, llc],
        "F": [bps2, v(24, 2), v(25, 0), p252, p252 + (llc - bps1)],
    }
    a = outline_h[2]
    b = outline_h[1] + (outline_h[4] - outline_h[5])
    c = _apply(_shift(b) @ _turn(-60.0) @ _shift(-b), a)
    outlines["T"] = [b, c, a]
    out = {}
    for name, outline in outlines.items():
        centre = np.mean(outline, axis=0)
        tile = _Metatile(np.asarray(outline) - centre)
        tile.children = [(_shift(-centre) @ patch.children[k][0], patch.children[k][1])
                         for k in HAT_CHILDREN[name]]  # fmt: skip
        out[name] = tile
    return out


def hat_supertile(levels: int, metatile: str = "H") -> tuple[np.ndarray, np.ndarray]:
    """The hats of a metatile of level ``levels`` (1: the metatiles of four, one, two and two
    hats; each further level by the substitution of :func:`_hat_substitution`): their
    transforms ``(n, 3, 3)`` (from :data:`HAT`, half as large) and their kinds, 1 for the
    reflected hats (kept for the next calls)."""
    transforms, kinds = _hat_supertile(int(levels), str(metatile))
    return transforms.copy(), kinds.copy()


@functools.cache
def _hat_supertile(levels: int, metatile: str) -> tuple[np.ndarray, np.ndarray]:
    tiles = _hat_metatiles()
    for _ in range(levels - 1):
        tiles = _hat_substitution(tiles)
    out: list = []
    tiles[metatile].hats(np.eye(3), out)
    transforms = np.array([t for t, _ in out])
    kinds = (np.linalg.det(transforms[:, :2, :2]) < 0).astype(np.int8)
    transforms.flags.writeable = False
    kinds.flags.writeable = False
    return transforms, kinds


def hat_area(ratio: float = math.sqrt(3.0)) -> float:
    """The area ``√3 (2 + √3 ρ + ρ²)`` of Tile(1, ρ), the hat whose long sides are ``ratio``
    times the short ones (``8 √3`` for the hat)."""
    return math.sqrt(3.0) * (2.0 + math.sqrt(3.0) * ratio + ratio * ratio)


def hat_member(polygons, ratio: float, index: int) -> np.ndarray:
    """A patch of hats edge to edge (``n x 14 x 2``, :data:`HAT_VERTICES`, short sides of 1)
    with its long sides brought from √3 to ``ratio``, every side keeping its direction: the
    patch of Tile(1, ratio) of the same combinatorics (Smith et al. 2024), as the sides of
    each length of a tile add up to zero by themselves. The vertices are those of a tree of
    sides from the tile ``index``, whose centroid is the origin."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import breadth_first_order, connected_components
    from scipy.spatial import cKDTree

    hats = np.asarray(polygons, dtype=float)
    n, k = hats.shape[:2]
    pts, count = hats.reshape(-1, 2), n * k
    pairs = cKDTree(pts).query_pairs(1e-6, output_type="ndarray")
    close = csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(count,) * 2)
    vertices, ids = connected_components(close, directed=False)
    sides = np.roll(hats, -1, axis=1) - hats
    long = np.linalg.norm(sides, axis=2) > 0.5 * (1.0 + math.sqrt(3.0))
    sides = np.where(long[..., None], ratio / math.sqrt(3.0), 1.0) * sides
    a, b = ids, ids.reshape(n, k)[:, np.r_[1:k, 0]].ravel()
    graph = csr_matrix((np.ones(count), (a, b)), shape=(vertices,) * 2)
    order, parent = breadth_first_order(graph, ids[index * k], directed=False)
    steps = {}
    for i, j, d in zip(a.tolist(), b.tolist(), sides.reshape(-1, 2), strict=True):
        steps[i, j], steps[j, i] = d, -d
    x = np.zeros((vertices, 2))
    for v in order[1:].tolist():
        x[v] = x[parent[v]] + steps[int(parent[v]), v]
    out = x[ids].reshape(n, k, 2)
    return out - out[index].mean(axis=0)


def hat_patch(
    radius: float, edge: float, rng, long_side: float | None = None
) -> tuple[list, np.ndarray]:
    """The hats of short side ``edge`` that meet the disc of ``radius`` about the origin, as
    :func:`spectre_patch` gives spectres (an H metatile substituted until the disc fits in
    it, centred on a hat drawn at random among those that leave room for it, turned at
    random); their kinds, 1 for the reflected hats. With long sides of ``long_side`` (√3
    ``edge`` for the hat), the patch of Tile(``edge``, ``long_side``) of the same
    combinatorics (:func:`hat_member`): that of the hats turned by an angle and enlarged by
    the square root of the ratio of the areas, but for displacements that stay bounded (1.6
    times ``edge + long_side`` at most on patches of 1,300 tiles)."""
    ratio = math.sqrt(3.0) if long_side is None else float(long_side) / edge
    member = abs(ratio - math.sqrt(3.0)) > 1e-12
    reach = radius / edge + 2.0
    if member:  # the displacements and the size of a tile, in the patch of the hats
        reach = (radius / edge + 4.0 * (1.0 + ratio)) / math.sqrt(hat_area(ratio) / hat_area())
    for levels in range(2, 9):
        transforms, kinds = hat_supertile(levels)
        polygons = [_apply(t, HAT_VERTICES) * 2.0 for t in transforms]  # short sides of 1
        centre = _room(polygons, reach, rng, 1e-6)
        if centre is not None:
            break
    else:  # pragma: no cover - a disc of thousands of edges
        raise ValueError("hat: the domain is too large for the patches of hats")
    theta = 2 * math.pi * rng.random()
    rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    margin = 2.0 * edge
    if member:
        tiles = np.stack(polygons) - centre
        near = np.linalg.norm(tiles.mean(axis=1), axis=1)
        inside = near <= reach + 2.0  # the sides of a disc of tiles join any two of them
        kinds = np.asarray(kinds)[inside]
        tiles, near = tiles[inside], near[inside]
        polygons, centre = hat_member(tiles, ratio, int(np.argmin(near))), np.zeros(2)
        margin = edge + float(long_side)
    out, kept = [], []
    for poly, kind in zip(polygons, kinds, strict=True):
        moved = (poly - centre) @ rot.T * edge
        if np.min(np.linalg.norm(moved, axis=1)) <= radius + margin:
            out.append(moved)
            kept.append(kind)
    return out, np.array(kept, dtype=np.int8)


#: The patches of the substitution tilings: ``(radius, edge, rng) -> (polygons, kinds)``.
PATCHES = {"pinwheel": pinwheel_patch, "spectre": spectre_patch, "hat": hat_patch}


@register
@dataclass(frozen=True)
class AperiodicTiling(Model):
    """Struts along the edges of an aperiodic tiling of the plane or of space: Penrose
    rhombi, Ammann-Beenker squares and rhombi, golden rhombohedra (Ammann, Kramer and
    Neri).

    Quasi-periodic tilings dual to multigrids (de Bruijn's pentagrid for Penrose rhombi),
    of edge ``edge``, their offsets drawn from the seed (or given: ``offsets``); in
    periodic domains, their periodic approximants of order ``approximant`` (Fibonacci or
    Pell ratios in place of the golden or silver mean), fitted to the box. Planar tilings
    are networks in the middle plane z of the domain (``dimension: 2``, the default), or
    are stacked in layers joined along z (``dimension: 3``: prisms over the tiles,
    ``layer_height`` apart, the edge by default); the icosahedral tiling fills space.
    Spherocylinders of ``radius`` along the edges, spheres of ``node_ratio`` radii at the
    vertices; the radius is given, or solved on each realization for a
    ``volume_fraction`` (a distribution: one radius per strut). The framework of the
    nodes and struts is kept in the metadata, the counts of tiles of each kind, the
    coordination and the length of the struts per unit volume (per unit area in a plane)
    in the summary, and with ``frame_stiffness`` the stiffness of its frame of beams.

    One parameter of the pair is given: the ``radius`` of the struts or their
    ``volume_fraction``.
    """

    name = "aperiodic_tiling"
    phases: ClassVar[dict[int, str]] = {0: "void", 1: "struts"}
    count_label = "tiles"

    tiling: str = param(
        "penrose",
        doc="Tiling: penrose (thick and thin rhombi), ammann_beenker (squares and 45° "
        "rhombi), icosahedral (golden rhombohedra, in space), pinwheel (triangles in all "
        "orientations), hat or spectre (the aperiodic monotiles)",
        kind="str",
    )
    edge: float = param(1.0, doc="Edge of the tiles (the short sides of the hats)", unit="length")
    radius: Distribution | None = param(
        None,
        doc="Radius of the struts: a number, or a distribution (one radius per strut; with "
        "volume_fraction, the shape of the law whose scale is solved)",
        kind="distribution",
        unit="length",
    )
    volume_fraction: float | None = param(
        None, doc="Volume fraction of the struts, reached on each realization", kind="fraction"
    )
    node_ratio: float = param(1.0, doc="Radius of the spheres at the nodes, in strut radii")
    dimension: int | None = param(
        None,
        doc="2: a planar network in the middle plane z (planar tilings, the default); 3: the "
        "planar tilings stacked in layers of prisms, or the icosahedral tiling",
        kind="int",
    )
    layer_height: float | None = param(
        None,
        doc="Distance between the stacked layers of a planar tiling (dimension 3; default: "
        "the edge)",
        unit="length",
    )
    approximant: int | None = param(
        None,
        doc="Order (1, 2, ...) of the periodic approximant of the tiling, for periodic "
        "domains: the same tiles, periodic in a rectangle or a cube that the box holds a "
        "whole number of times (fitted to it; morphogen.automata.tilings.approximant_period)",
        kind="int",
    )
    offsets: tuple[float, ...] | None = param(
        None,
        doc="Offsets of the grids of the tiling (5 for Penrose, summing to 0; 4 for "
        "Ammann-Beenker; 6 for the icosahedral tiling); default: drawn from the seed",
        kind="floats",
    )
    pattern: str | None = param(
        None,
        doc="sun or star: the Penrose tiling of global fivefold symmetry of that name, its "
        "centre at that of the domain, in place of a tiling drawn from the seed",
        kind="str",
    )
    long_side: float | None = param(
        None,
        doc="Length of the long sides of the hats (default: √3 times the edge): the tile "
        "Tile(a, b) of Smith et al., a the edge and b the long side; the turtle for the edge "
        "over √3",
        unit="length",
    )
    curvature: float = param(
        0.0,
        doc="Struts of a planar network bent into circular arcs: the sagitta over the length "
        "(0: straight; 0.5: half circles), to one side or the other by the two colours of "
        "the vertices, so that neighbouring nodes turn in opposite senses",
    )
    arc_segments: int = param(12, doc="Straight pieces of each curved strut", kind="int")
    end_ratio: float = param(
        1.0, doc="Radius of the struts at their two ends, in radii of their middle"
    )
    end_share: float = param(
        0.5,
        doc="Part of the length of the struts at their ends, half at each, where the radius "
        "is that of the ends (end_ratio above 1)",
        kind="fraction",
    )
    frame_stiffness: bool = param(False, doc=FRAME_STIFFNESS, kind="bool", kw_only=True)

    # the radius of a fraction and the union of the open foams
    _solve_radius = OpenFoam._solve_radius
    _radii = OpenFoam._radii
    _union = OpenFoam._union

    def _validate(self) -> None:
        if self.tiling not in TILINGS:
            raise ValueError(f"tiling: one of {list(TILINGS)}, got {self.tiling!r}")
        check_positive(self.edge, "edge")
        sizes.check_scale(self.radius, self.volume_fraction, "radius")
        if self.volume_fraction is not None:
            check_fraction(self.volume_fraction, "volume_fraction")
        elif self.radius.upper() >= 0.5 * self.edge:
            raise ValueError("radius: smaller than half the edge of the tiles")
        if self.long_side is not None:
            check_positive(self.long_side, "long_side")
            if self.tiling != "hat":
                raise ValueError("long_side: of the hats (tiling hat)")
            if self.radius is not None and self.radius.upper() >= 0.5 * self.long_side:
                raise ValueError("radius: smaller than half the sides of the tiles")
        if not 1.0 <= self.node_ratio < math.inf:
            raise ValueError("node_ratio: at least 1 (nodes as thick as the struts), finite")
        if not 0.0 <= self.curvature <= 0.5:
            raise ValueError("curvature: from 0 (straight struts) to 0.5 (half circles)")
        if self.curvature > 0 and self.tiling not in EVEN:
            raise ValueError(
                f"curvature: the tilings of two-coloured vertices {list(EVEN)} (a {self.tiling} "
                "tile has an odd number of sides)"
                if self.tiling not in SPATIAL
                else "curvature: planar networks"
            )
        if self.curvature > 0 and self.dimension == 3:
            raise ValueError("curvature: planar networks (dimension 2)")
        if not 4 <= self.arc_segments <= 200:
            raise ValueError("arc_segments: from 4 to 200")
        if not 1.0 <= self.end_ratio < math.inf:
            raise ValueError("end_ratio: at least 1 (ends as thick as the middle), finite")
        if not 0.0 < self.end_share < 1.0:
            raise ValueError("end_share: between 0 and 1")
        if self.node_ratio > 1.0 and self._cut:
            raise ValueError("node_ratio: of straight struts of one radius (the nodes of the "
                             "others take end_ratio)")  # fmt: skip
        if self.dimension not in (None, 2, 3):
            raise ValueError("dimension: 2 or 3")
        if self.tiling in SPATIAL and self.dimension == 2:
            raise ValueError(f"tiling {self.tiling}: a tiling of space (dimension 3)")
        if self.layer_height is not None:
            check_positive(self.layer_height, "layer_height")
            if not self.stacked:
                raise ValueError("layer_height: planar tilings stacked in layers (dimension 3)")
        if self.approximant is not None:
            if self.tiling not in MULTIGRID:
                raise ValueError(f"approximant: the quasi-periodic tilings {list(MULTIGRID)}")
            if self.approximant < 1:
                raise ValueError("approximant: an order of at least 1")
        if self.offsets is not None:
            if self.tiling not in MULTIGRID:
                raise ValueError(f"offsets: the quasi-periodic tilings {list(MULTIGRID)}")
            if len(self.offsets) != GRIDS[self.tiling]:
                raise ValueError(
                    f"offsets: {GRIDS[self.tiling]} numbers for the {self.tiling} tiling"
                )
            total = math.fsum(self.offsets)
            if self.tiling == "penrose" and abs(total - round(total)) > 1e-9:
                raise ValueError(
                    f"offsets: those of a Penrose tiling sum to an integer, got {total:.6g} (the "
                    "others give generalized tilings, whose rhombi meet against the matching "
                    "rules)"
                )
        if self.pattern is not None:
            if self.pattern not in PATTERNS:
                raise ValueError(f"pattern: one of {list(PATTERNS)}, got {self.pattern!r}")
            if self.tiling != "penrose":
                raise ValueError("pattern: of the Penrose tiling")
            if self.offsets is not None or self.approximant is not None:
                raise ValueError("pattern: in place of the offsets, in the infinite tiling (no "
                                 "approximant)")  # fmt: skip

    # -- geometry ----------------------------------------------------------------------

    @property
    def spatial(self) -> bool:
        """Whether the struts fill space (a tiling of space, or stacked planar tilings)."""
        return self.tiling in SPATIAL or self.dimension == 3

    @property
    def stacked(self) -> bool:
        """Whether a planar tiling is stacked in layers (dimension 3)."""
        return self.tiling not in SPATIAL and self.dimension == 3

    @property
    def _cut(self) -> bool:
        """Whether the struts are cut into pieces: bent in arcs, or thicker at their ends."""
        return self.curvature > 0 or self.end_ratio > 1.0

    @property
    def height(self) -> float:
        """Distance between the layers of a stacked planar tiling."""
        return float(self.layer_height if self.layer_height is not None else self.edge)

    def period(self, order: int | None = None) -> np.ndarray:
        """The rectangle (cube) of the periodic approximant of order ``order`` (that of
        the model by default) of a quasi-periodic tiling of edge ``edge``: the size of the
        periodic domains that it fills without being stretched (or their whole multiples;
        the third length of a planar tiling, the height of its layers)."""
        order = self.approximant if order is None else order
        if self.tiling not in MULTIGRID or order is None:
            raise ValueError("period: the approximants of the quasi-periodic tilings")
        h = self.edge / tile_edge(self.tiling, 1.0)
        period = approximant_period(self.tiling, order, h)
        if len(period) == 2:
            period = np.r_[period, self.height]
        return period

    def offsets_of(self, rng) -> np.ndarray:
        """The offsets of the grids of a realization: those given, or drawn uniformly on
        the torus of their classes (each in [0, 1), those of a Penrose pentagrid then
        made to sum to 0 by the last one)."""
        if self.offsets is not None:
            return np.asarray(self.offsets, dtype=float)
        if self.pattern is not None:
            return np.full(GRIDS[self.tiling], PATTERNS[self.pattern])
        u = rng.random(GRIDS[self.tiling])
        if self.tiling == "penrose":
            u[-1] = -u[:-1].sum()
        return u

    def _multigrid(self, domain: Domain, rng) -> tuple[Framework, np.ndarray, dict]:
        """The framework of the edges of a multigrid tiling over the domain (enlarged by
        two edges and the translation below when it is not periodic: a free patch, or a
        window of an approximant), the origin of its nodes, and its description: the
        offsets of its grids, the kinds of its tiles whose centres lie in the domain, and
        the periods and stretch of an approximant fitted to its box.

        The tiling of offsets ``γ`` is translated by ``-ℓ sum_j γ_j e_j``: the tilings
        ``T_γ`` of de Bruijn's dual method move by ``sum_j m_j e_j`` when the offsets move
        by integers ``m_j``, so that these translates depend on the offsets modulo 1 only,
        and offsets drawn uniformly on that torus place the domain uniformly in the
        tiling (its translation-invariant law: stationary realizations). A periodic
        approximant is shifted at random on its torus."""
        name = self.tiling
        h = self.edge / tile_edge(name, 1.0)  # the size of the cells of tiles of this edge
        dims = 3 if name in SPATIAL else 2
        offsets = self.offsets_of(rng)
        periodic = domain.periodic or self.approximant is not None
        if domain.periodic and self.approximant is None:
            raise ValueError(
                f"aperiodic_tiling: the {name} tiling tiles no periodic box; give an "
                "approximant (1, 2, ...), or use a non-periodic domain"
            )
        move = np.zeros(3)
        if not periodic:
            move[:dims] = -self.edge * (offsets @ star(name))
        pad = np.zeros(3)
        if not domain.periodic:
            pad[:dims] = 2.0 * self.edge + np.abs(move[:dims])
        box = domain.lengths + 2 * pad
        origin = domain.lower - pad
        if self.approximant is not None and not domain.periodic:  # whole periods, unstretched
            nominal = approximant_period(name, self.approximant, h)
            box[: len(nominal)] = np.ceil(box[: len(nominal)] / nominal) * nominal
        tiling = make_tiling(
            name, box, h, dims=dims, periodic=periodic, origin=origin, offsets=offsets,
            approximant=self.approximant,
        )  # fmt: skip
        if periodic:  # a uniform shift on the torus of the approximant
            move[:dims] = rng.random(dims) * box[:dims]
        ends, ids = tiling.edges()
        frame = edge_framework(ends + move, ids, box, origin, periodic)
        info: dict = {"offsets": [float(v) for v in offsets]}
        c = tiling.centres[:, :dims] + move[:dims]
        if periodic:
            c = origin[:dims] + np.mod(c - origin[:dims], box[:dims])
        inside = np.all((c >= domain.lower[:dims]) & (c < domain.upper[:dims]), axis=1)
        if domain.periodic:  # every tile of the torus
            inside[:] = True
        info["kinds"] = np.bincount(tiling.kinds[inside], minlength=2)
        if self.approximant is not None:
            nominal = approximant_period(name, self.approximant, h)
            counts = np.maximum(1, np.rint(box[: len(nominal)] / nominal))
            info["periods"] = counts.astype(int).tolist()
            stretch = box[: len(nominal)] / (counts * nominal)
            info["stretch"] = float(np.max(np.abs(stretch - 1.0)))
        return frame, origin, info

    def _substitution(self, domain: Domain, rng) -> tuple[Framework, np.ndarray, dict]:
        """The framework of the edges of a substitution tiling over the domain (a patch
        of a supertile, turned and placed at random), from its lower corner, and the kinds
        of its tiles whose centroids lie in the domain."""
        if domain.periodic:
            raise ValueError(
                f"aperiodic_tiling: the {self.tiling} tiling has no periodic approximant; use "
                "a non-periodic domain"
            )
        lengths = domain.lengths
        radius = 0.5 * float(np.hypot(lengths[0], lengths[1]))
        options = {} if self.long_side is None else {"long_side": self.long_side}
        polygons, kinds = PATCHES[self.tiling](radius, self.edge, rng, **options)
        centre = domain.center[:2]
        polygons = [p + centre for p in polygons]
        frame = polygon_framework(polygons, 1e-6 * self.edge)
        frame.nodes[:, :2] -= domain.lower[:2]
        frame.nodes[:, 2] = 0.5 * float(lengths[2])
        frame.box = lengths.copy()
        c = np.array([p.mean(axis=0) for p in polygons])
        inside = np.all((c >= domain.lower[:2]) & (c < domain.upper[:2]), axis=1)
        info = {"kinds": np.bincount(np.asarray(kinds)[inside], minlength=2)}
        return frame, domain.lower.copy(), info

    def framework(self, domain: Domain, rng) -> tuple[Framework, np.ndarray, dict]:
        """The nodes (from the returned origin) and struts of a realization, and the
        description of its tiling (:meth:`_multigrid`): in a periodic domain, the periodic
        framework of the box (from its lower corner); otherwise the struts meeting the
        domain. Curved struts, or struts thicker at their ends, come in pieces
        (:meth:`morphogen.design.frames.Framework.divided`): the description then holds the
        strut of each piece (``owners``), whether it belongs to the ``ends`` and the numbers
        of ``nodes`` and ``struts`` of the tiling."""
        if self.tiling in MULTIGRID:
            frame, origin, info = self._multigrid(domain, rng)
        else:
            frame, origin, info = self._substitution(domain, rng)
        periodic = domain.periodic
        if self.stacked:
            lz = float(domain.lengths[2])
            if periodic:
                layers = max(1, round(lz / self.height))
                height = lz / layers
                z0 = rng.random() * height
            else:
                height = self.height
                z0 = -rng.random() * height
                layers = math.ceil((lz - z0) / height)
            frame = stacked_framework(frame, layers, height, z0, periodic)
            info["layers"] = layers
            info["layer_height"] = height
        keep = np.ones(frame.n_bars, dtype=bool)
        if not periodic:  # the struts meeting the domain
            start = frame.nodes[frame.bars[:, 0]]
            end = start + frame.vectors()
            lo = np.minimum(start, end) + origin
            hi = np.maximum(start, end) + origin
            margin = 0.5 * self.edge
            keep = np.all((hi >= domain.lower - margin) & (lo <= domain.upper + margin), axis=1)
        whole = frame if periodic else frame.with_bars(keep).without_isolated_nodes()
        if not self._cut:
            return whole, origin, info
        try:  # the arcs of the whole patch, whose vertices have one colouring
            pieces, owners, ends = frame.divided(
                self.curvature,
                end_share=self.end_share if self.end_ratio > 1.0 else 0.0,
                pieces=self.arc_segments,
                periodic=periodic,
            )
        except ValueError as exc:
            if "odd number" not in str(exc):
                raise
            raise ValueError(
                f"curvature: the approximant of order {self.approximant} of the {self.tiling} "
                "tiling has loops of an odd number of struts across the box: take an even "
                "number of periods along each axis"
            ) from exc
        kept = keep[owners]
        info["owners"] = (np.cumsum(keep) - 1)[owners[kept]]
        info["ends"] = ends[kept]
        info["nodes"], info["struts"] = whole.n_nodes, whole.n_bars
        info["bars"] = whole.bars
        return pieces.with_bars(kept).without_isolated_nodes(), origin, info

    # -- realizations ------------------------------------------------------------------

    def generate(self, domain: Domain, seed: SeedLike = None) -> PrimitiveUnion:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        frame, origin, info = self.framework(domain, rng)
        vectors = frame.vectors()
        start = frame.nodes[frame.bars[:, 0]] + origin
        ends = np.stack([start, start + vectors], axis=1)
        vertices = frame.nodes + origin
        lengths = np.linalg.norm(vectors, axis=1)
        total = float(lengths.sum())
        inside = total
        if not domain.periodic:  # the length of the struts within the domain
            inside = clipped_length(ends[:, 0], ends[:, 1], domain.lower, domain.upper)
        nodes, struts = frame.n_nodes, frame.n_bars
        if self._cut:
            nodes, struts = info["nodes"], info["struts"]
            r, spread = self._piece_radii(rng, domain, ends, vertices, total, frame, info)
            touching = strut_contacts(frame, r, info["owners"], info["bars"], domain.periodic)
            spread["strut_contacts"] = touching
            if touching:
                warnings.warn(
                    f"aperiodic_tiling: {touching} pairs of struts touch away from their nodes, "
                    "which stiffens the solid and is left out of its frame of beams: a smaller "
                    "curvature, radius, end_ratio or end_share keeps them apart",
                    RuntimeWarning,
                    stacklevel=2,
                )
            hidden = self._hidden_middles(frame, r, info)
            if hidden:
                warnings.warn(
                    f"aperiodic_tiling: the round caps of the thick ends cover the middle of "
                    f"{hidden} struts, thick all along: a smaller radius, end_ratio or "
                    "end_share leaves it free",
                    RuntimeWarning,
                    stacklevel=2,
                )
        else:
            r, spread = self._radii(self.radius, rng, domain, ends, vertices, total, frame.bars)
        names = TILES[self.tiling]
        kinds = info.pop("kinds")
        summary = {
            "tiles": int(kinds.sum()),
            **{f"tiles_{names[k]}": int(kinds[k]) for k in range(2)},
            "nodes": nodes,
            "struts": struts,
            "coordination": round(2.0 * struts / nodes, 6),
            "mean_strut_length": total / struts,
            "strut_length_density": inside / domain.volume,
            "radius": float(np.mean(r)),
            **spread,
        }
        if not self.spatial:
            summary["strut_length_per_area"] = inside / float(np.prod(domain.lengths[:2]))
        for key in ("periods", "stretch", "layers", "layer_height"):
            if key in info:
                summary[key] = info[key]
        metadata = {
            "summary": summary,
            "framework": frame.to_dict(),
            "offsets": info.get("offsets"),
        }
        window = None
        if not domain.periodic:  # the domain among the nodes of the framework
            window = [(corner - origin).tolist() for corner in (domain.lower, domain.upper)]
            metadata["window"] = window
        if self._cut:  # the strut of the tiling of each bar of the framework
            metadata["owners"] = info["owners"].tolist()
        if self.frame_stiffness:
            summary.update(frame_summary(frame, r, 3 if self.spatial else 2, window))
        if np.ndim(r):  # the radius of each strut, in the order of the bars of the framework
            metadata["radii"] = np.asarray(r).tolist()
        return self._union(domain, ends, vertices, r, bars=frame.bars, model=self,
                           seed=seed_info, metadata=metadata)  # fmt: skip

    def _hidden_middles(self, frame: Framework, radii, info) -> int:
        """The number of struts whose thin middle lies inside the round caps of their thick
        ends (the half spheres at the ends of the pieces)."""
        if not info["ends"].any():
            return 0
        v = frame.vectors()
        middle = np.zeros((info["struts"], 3))
        thin = np.zeros(info["struts"])
        for_thin = ~info["ends"]
        np.add.at(middle, info["owners"][for_thin], v[for_thin])
        thin[info["owners"][for_thin]] = np.asarray(radii)[for_thin]
        caps = 2.0 * thin * math.sqrt(self.end_ratio**2 - 1.0)
        return int(np.sum(np.linalg.norm(middle, axis=1) <= caps))

    def _piece_radii(self, rng, domain, ends, vertices, total, frame, info) -> tuple:
        """The radii of the pieces of the struts, ``end_ratio`` times that of the middle at
        the ends (one value when they are equal), and their summary: the radius of the middle
        of the struts (``radius``), those of a law."""
        owners = info["owners"]
        profile = np.where(info["ends"], self.end_ratio, 1.0)
        law, out = self.radius, {}
        if sizes.polydisperse(law):
            drawn = sizes.draw(law, rng, info["struts"])
            out = sizes.size_summary("radius", drawn, law)
            profile = profile * drawn[owners]
        elif self.volume_fraction is None:
            profile = profile * law.moment(1)
        if self.volume_fraction is not None:
            scale = self._solve_radius(domain, ends, vertices, total, unit=profile, bars=frame.bars)
            profile = scale * profile
            if law is not None:
                out["radius_scale"] = scale
        out["radius"] = float(np.mean(profile[~info["ends"]]))
        return (profile if np.ptp(profile) > 0 else float(profile[0])), out

    # -- theory ------------------------------------------------------------------------

    def _tile(self) -> tuple[float, float]:
        """The mean area and the perimeter of the tiles of a planar tiling."""
        if self.long_side is not None:
            ratio = self.long_side / self.edge
            return hat_area(ratio) * self.edge**2, 8.0 * self.edge + 6.0 * self.long_side
        return mean_tile(self.tiling) * self.edge**2, PERIMETERS[self.tiling] * self.edge

    def _measure(self, domain: Domain) -> float:
        """The volume of the domain, or the area of its plane for a planar network."""
        lengths = domain.lengths
        return float(np.prod(lengths) if self.spatial else np.prod(lengths[:2]))

    def expected_count(self, domain: Domain) -> float:
        """Mean number of tiles in the domain (prisms for stacked planar tilings)."""
        e = self.edge
        if self.tiling in SPATIAL:
            return domain.volume / (mean_tile(self.tiling) * e**3)
        count = float(np.prod(domain.lengths[:2])) / self._tile()[0]
        if self.stacked:
            count *= float(domain.lengths[2]) / self.height
        return count

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """Those of the infinite tiling: the share of the larger tile (τ / (1 + τ) for
        Penrose rhombi and golden rhombohedra, 1 / (1 + √2) for the squares of
        Ammann-Beenker, 1/2 for each hand of the pinwheel triangles), the number of tiles
        per unit area (volume), the length of the struts per unit area of a planar tiling,
        ``L_A = P / (2 a)`` (``P`` the perimeter of the tiles and ``a`` their mean area:
        each side is shared by two tiles), and per unit volume (of the domain for a planar
        network), the vertices and their mean coordination for the tilings by rhombi and
        rhombohedra (as many vertices as tiles: 4 edges at a vertex in the plane, 6 for
        golden rhombohedra and stacked layers, :mod:`morphogen.models.aperiodic`), and the
        fraction of thin struts to first order (``π E[R²] L_V``, and ``2 E[R] L_A`` for the
        section of a planar network), the joints left out: of struts of one radius, or of
        the mean radii of struts thicker at their ends. A periodic approximant differs
        by its phason strain (its frequencies are ratios of Fibonacci or Pell numbers).

        For planar rhombus tilings of struts of a given radius,
        ``frame_bulk_modulus_bound``: a bound from above of the bulk modulus ``(C11 + C22 +
        2 C12) / 4`` of the frame of beams (a unit Young's modulus), ``k e Σe / 4A`` with the
        stiffness ``k`` of a strut hinged at its ends (:func:`pinned_stiffness`) and ``Σe / A``
        the length of the edges per unit area: every node follows the mean strain, and
        the nodes of the two colours turn in opposite senses."""
        name, e = self.tiling, self.edge
        out: dict[str, float] = {f"share_{TILES[name][0]}": SHARES[name]}
        law = self.radius
        thin = law is not None and self.volume_fraction is None
        rhombic = name in MULTIGRID
        if name in SPATIAL:
            mean = mean_tile(name) * e**3
            out.update(tile_density=1.0 / mean, vertex_density=1.0 / mean, coordination=6.0)
            out["strut_length_density"] = 3.0 * e / mean
        else:
            area, perimeter = self._tile()
            per_area = perimeter / (2.0 * area) * arc_length(self.curvature)
            out["strut_length_per_area"] = per_area
            if self.stacked:
                h = self.height
                out["tile_density"] = 1.0 / (area * h)
                if rhombic:
                    out.update(vertex_density=1.0 / (area * h), coordination=6.0)
                    out["strut_length_density"] = per_area / h + 1.0 / area
            else:
                out["tile_density"] = 1.0 / area
                if rhombic:
                    out.update(vertex_density=1.0 / area, coordination=4.0)
                if domain is not None:
                    out["strut_length_density"] = per_area / float(domain.lengths[2])
                if thin:
                    out["area_fraction_first_order"] = 2.0 * law.moment(1) * per_area
        if rhombic and thin and not self.spatial and not sizes.polydisperse(law):
            spring = pinned_stiffness(
                self.curvature, law.moment(1), self.end_ratio, self.end_share, e
            )
            out["frame_bulk_modulus_bound"] = spring * e * perimeter / (8.0 * area)
        if thin and "strut_length_density" in out:
            out["volume_fraction_first_order"] = sizes.first_order_fraction(
                law, out["strut_length_density"]
            )
        return out
