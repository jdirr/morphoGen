"""Straight ribs of the plane: the fillets of their corners, and the finite pieces of their
lattices.

The ribs of a plane lattice (:class:`~morphogen.models.shapes.CellGraph`) are capsules: segments
thickened by half their thickness, with round ends. Where two of them meet, the outer side of the
corner is round (the radius of the caps, half the thickness) and the inner side is sharp.

**Fillets** (:func:`fillets`). A drawing gives the inner corners a radius ``R``. Between two
neighbouring ribs of a node, of thicknesses ``t1`` and ``t2`` along the unit vectors ``u1`` and
``u2``, at the angle ``phi < 180`` degrees, the disc of radius ``R`` tangent to both has its
centre at

    C = N + a u1 + b u2,   a = (R + t2 / 2) / sin(phi),   b = (R + t1 / 2) / sin(phi),

and its feet on the axes of the ribs at ``a + b cos(phi)`` and ``b + a cos(phi)`` from the node
``N`` (``(R + t / 2) / tan(phi / 2)`` for equal thicknesses). The kite ``N``, foot, ``C``, foot,
less the disc, fills the corner up to the circular arc: a solid and a hole of
:class:`~morphogen.models.shapes.ShapeTable`, exact, without a grid. The material added is
``R^2 (1 / tan(phi / 2) - (pi - phi) / 2)`` (:func:`fillet_area`), whatever the thicknesses. The
disc is a void: it must leave the other ribs alone, and the feet must lie on their ribs, which
bounds the radius.

**Finite pieces** (:func:`lattice_ribs`, :func:`rib_piece`). A specimen is not a rectangle cut out
of a lattice. Its sides are whole ribs, and only the grips cut some. :func:`lattice_ribs` keeps
the ribs of a lattice whose two ends lie between the sides of a window, and cuts those that cross
the grips; :func:`rib_piece` makes a structure of any list of ribs, whose box ends at the grips.
The section of such a structure (:func:`~morphogen.mesh.triangles.section_mesh`) is the mesh of a
specimen (:mod:`morphogen.homogenization.plane_specimens`).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from morphogen.domain import Domain
from morphogen.models import shapes as S

#: The angle beyond which a corner is flat: nothing to fill (radians below 180 degrees)
FLAT = 1e-6


@dataclass(frozen=True)
class Corner:
    """The inner side of the corner of two neighbouring ribs at a ``node``: their unit vectors
    ``first`` and ``second`` (counterclockwise), their ``angle`` (radians, below ``pi``), their
    thicknesses ``widths`` and ``lengths``, and the numbers of their ``edges``."""

    node: np.ndarray
    first: np.ndarray
    second: np.ndarray
    angle: float
    widths: tuple[float, float]
    lengths: tuple[float, float]
    edges: tuple[int, int]

    def disc(self, radius: float) -> tuple[np.ndarray, tuple[float, float]]:
        """The centre of the disc of ``radius`` tangent to both ribs, and the distances from the
        node to its feet on their axes."""
        s, c = math.sin(self.angle), math.cos(self.angle)
        a = (radius + 0.5 * self.widths[1]) / s
        b = (radius + 0.5 * self.widths[0]) / s
        return self.node + a * self.first + b * self.second, (a + b * c, b + a * c)


def corners(graph: S.CellGraph) -> list[Corner]:
    """The inner corners of the ribs of a plane graph: the pairs of neighbours around each node
    at less than 180 degrees."""
    if graph.dimension != 2:
        raise ValueError("corners: ribs of the plane")
    vectors, lengths = graph.vectors(), graph.lengths()
    around: dict[int, list] = {}
    for k, (i, j) in enumerate(graph.edges):
        u = vectors[k] / lengths[k]
        around.setdefault(int(i), []).append((math.atan2(u[1], u[0]), k, u))
        around.setdefault(int(j), []).append((math.atan2(-u[1], -u[0]), k, -u))
    out = []
    for node, ribs in sorted(around.items()):
        if len(ribs) < 2:
            continue
        ribs.sort(key=lambda r: (r[0], r[1]))
        for (g1, k1, u1), (g2, k2, u2) in zip(ribs, ribs[1:] + ribs[:1], strict=True):
            angle = (g2 - g1) % (2.0 * math.pi)
            if not FLAT < angle < math.pi - FLAT:
                continue
            out.append(Corner(graph.nodes[node], u1, u2, angle,
                              (float(graph.widths[k1]), float(graph.widths[k2])),
                              (float(lengths[k1]), float(lengths[k2])), (k1, k2)))  # fmt: skip
    return out


def fillet_area(angle, radius: float):
    """The material that a fillet of ``radius`` adds between two straight edges at ``angle``
    (radians): ``R^2 (1 / tan(phi / 2) - (pi - phi) / 2)``."""
    angle = np.asarray(angle, dtype=float)
    return radius**2 * (1.0 / np.tan(0.5 * angle) - 0.5 * (math.pi - angle))


def fillets(graph: S.CellGraph, radius: float) -> list[tuple]:
    """The shapes that round the inner corners of the ribs of a plane graph by ``radius``: a
    kite and a disc of void each (see the module). A radius too large for the ribs, or whose
    discs would cut another one, is refused."""
    radius = float(radius)
    if radius < 0.0:
        raise ValueError("corner radius: at least 0")
    if radius == 0.0:
        return []
    out = []
    # the length of each rib taken by the fillets of each of its two sides
    taken: dict[tuple[int, bool], float] = {}
    vectors = graph.vectors()
    for corner in corners(graph):
        centre, feet = corner.disc(radius)
        for k, u, foot, side in zip(corner.edges, (corner.first, corner.second), feet,
                                    (1.0, -1.0), strict=True):  # fmt: skip
            # the side of the rib, seen along its own direction
            left = side * float(np.dot(u, vectors[k])) > 0.0
            taken[k, left] = taken.get((k, left), 0.0) + max(foot, 0.0)
        ends = [corner.node + f * u for f, u in zip(feet, (corner.first, corner.second),
                                                    strict=True)]  # fmt: skip
        if min(feet) <= 0.0:
            raise ValueError(f"corner radius {radius:g}: beyond the end of a rib (thicknesses too "
                             "different at a corner)")  # fmt: skip
        out.append(S.polygon([corner.node, ends[0], centre, ends[1]]))
        out.append(S.annulus(centre, 0.0, radius, hole=True))
        if _clearance(graph, centre) < radius * (1.0 - 1e-9):
            raise ValueError(f"corner radius {radius:g}: its disc cuts a rib; take a smaller one")
    lengths = graph.lengths()
    if any(length > lengths[k] * (1.0 + 1e-9) for (k, _), length in taken.items()):
        raise ValueError(f"corner radius {radius:g}: the fillets of a rib meet; take a smaller one")
    return out


def _clearance(graph: S.CellGraph, point: np.ndarray) -> float:
    """The distance from a point to the nearest rib of the lattice, its surface."""
    start, vectors = graph.nodes[graph.edges[:, 0]], graph.vectors()
    around = np.array(list(itertools.product((-2, -1, 0, 1, 2), repeat=2))) * graph.period
    home = np.floor(point / graph.period) * graph.period
    p = point - home - around[:, None] - start[None]
    t = np.einsum("aij,ij->ai", p, vectors) / np.einsum("ij,ij->i", vectors, vectors)
    d = np.linalg.norm(p - np.clip(t, 0.0, 1.0)[..., None] * vectors, axis=2)
    return float(np.min(d - 0.5 * graph.widths))


def lattice_ribs(model, lower, upper, *, pull: int = 1) -> np.ndarray:
    """The ribs of a plane lattice in the window ``[lower, upper]``, as their two ends
    (``(m, 2, 2)``), the cell of the lattice at the origin: those whose two ends lie between the
    sides across ``pull`` (0 or 1), cut by the grips, the sides of the window along ``pull``.
    ``model``: a model with a cell of straight ribs
    (:class:`~morphogen.models.auxetics.AuxeticLattice`), or its
    :class:`~morphogen.models.shapes.CellGraph`."""
    graph = model if isinstance(model, S.CellGraph) else model._cell().graph
    if graph is None or graph.dimension != 2 or np.any(graph.roles != S.RIB):
        raise ValueError("lattice_ribs: a lattice of straight ribs of the plane")
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if pull not in (0, 1):
        raise ValueError("pull: 0 or 1")
    if np.any(upper <= lower):
        raise ValueError("lattice_ribs: a window of positive sides")
    tol = 1e-7 * float(np.max(upper - lower))
    start, vectors = graph.nodes[graph.edges[:, 0]], graph.vectors()
    # the ribs of a cell may leave it by a few periods: more cells than the window holds
    more = np.ceil(np.max(np.abs(vectors), axis=0) / graph.period).astype(int) + 1
    first = np.floor(lower / graph.period).astype(int) - more
    last = np.ceil(upper / graph.period).astype(int) + more
    cells = np.array(list(itertools.product(*(range(a, b) for a, b in zip(first, last,
                                                                       strict=True)))))  # fmt: skip
    a = (start[None] + (cells * graph.period)[:, None]).reshape(-1, 2)
    b = a + np.tile(vectors, (len(cells), 1))
    across = 1 - pull
    inside = np.ones(len(a), dtype=bool)
    for end in (a, b):
        inside &= (end[:, across] >= lower[across] - tol) & (end[:, across] <= upper[across] + tol)
    out = []
    for p, q in zip(a[inside], b[inside], strict=True):
        lo, hi = 0.0, 1.0
        d = q[pull] - p[pull]
        if abs(d) <= tol:
            if not lower[pull] + tol < p[pull] < upper[pull] - tol:
                continue
        else:
            cuts = sorted(((lower[pull] - p[pull]) / d, (upper[pull] - p[pull]) / d))
            lo, hi = max(lo, cuts[0]), min(hi, cuts[1])
        if (hi - lo) * float(np.hypot(*(q - p))) > tol:
            out.append([p + lo * (q - p), p + hi * (q - p)])
    if not out:
        raise ValueError("lattice_ribs: no whole rib between the sides of the window")
    return np.array(out)


def rib_piece(ribs, thickness, *, lower, upper, pull: int = 1, corner_radius: float = 0.0,
              depth: float | None = None) -> S.ShapeStructure:  # fmt: skip
    """The structure of a finite set of ribs of the plane between two grips: ``ribs`` their two
    ends (``(m, 2, 2)``, :func:`lattice_ribs`), ``thickness`` one or one each, the inner corners
    rounded by ``corner_radius``. ``lower`` and ``upper``: the window. The box ends at its sides
    along ``pull``, the grips, where the ribs that reach them are cut square; across, it leaves
    room for the thickness of the ribs. ``depth``: the extent out of the plane (default: the
    thickness of the ribs)."""
    ribs = np.asarray(ribs, dtype=float).reshape(-1, 2, 2)
    widths = np.broadcast_to(np.asarray(thickness, dtype=float), (len(ribs),)).copy()
    lower, upper = np.asarray(lower, dtype=float).copy(), np.asarray(upper, dtype=float).copy()
    if pull not in (0, 1):
        raise ValueError("pull: 0 or 1")
    if not len(ribs) or not np.all(widths > 0.0):
        raise ValueError("rib_piece: ribs of positive thickness")
    top = float(widths.max())
    across = 1 - pull
    ends = ribs.reshape(-1, 2)
    if ends[:, across].min() < lower[across] - top or ends[:, across].max() > upper[across] + top:
        raise ValueError("rib_piece: ribs beyond the sides of the window")
    lower[across] = min(lower[across], ends[:, across].min()) - top
    upper[across] = max(upper[across], ends[:, across].max()) + top
    # the ribs held by the grips go on into them: cut square, not round
    tol = 1e-6 * float(np.max(upper - lower))
    ribs = ribs.copy()
    for p, q in ribs:
        for end, other in ((p, q), (q, p)):
            if abs(end[pull] - lower[pull]) <= tol or abs(end[pull] - upper[pull]) <= tol:
                u = end - other
                along = abs(u[pull]) / np.hypot(*u)
                if along > 0.1:
                    end += u / np.hypot(*u) * 2.0 * top / along
    # one cell holds the whole piece: its images stay out of the box
    room = np.full(2, 4.0 * top)
    origin = np.minimum(lower, ribs.min(axis=(0, 1))) - room
    period = np.maximum(upper, ribs.max(axis=(0, 1))) + room - origin
    graph = S.CellGraph.of(period, ribs - origin, widths)
    shapes = [S.capsule(a, a + v, 0.5 * w)
              for a, v, w in zip(graph.nodes[graph.edges[:, 0]], graph.vectors(), graph.widths,
                                 strict=True)]  # fmt: skip
    shapes += fillets(graph, corner_radius)
    depth = top if depth is None else float(depth)
    domain = Domain(tuple([*(upper - lower), depth]), origin=(*lower, 0.0), periodic=False)
    return S.ShapeStructure(domain, S.ShapeTable.of(2, period, shapes, False), axis=2,
                            origin=(*origin, 0.0),
                            metadata={"summary": {"n_ribs": len(ribs)}})  # fmt: skip


__all__ = ["Corner", "corners", "fillet_area", "fillets", "lattice_ribs", "rib_piece"]
