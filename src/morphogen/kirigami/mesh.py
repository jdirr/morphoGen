"""Triangular meshes of cut sheets, the two lips of every cut free to part.

The pieces of a pattern enter the mesh in two ways (Hanakata 2026, Sec. IV B): the cuts of
zero width are lines in the sheet, along which the edges of the triangles run, and whose
nodes are then duplicated, one copy for the triangles of each side, so that the two lips
can separate (the tips of the cuts within the sheet stay single nodes); the holes and the
slots of the cuts with a kerf are removed from the sheet as polygons, and the solids added
back. Either way the lips are boundaries of the mesh: free edges, without any condition.

The mesh is graded from the geometry alone: the size of the elements is ``h_cut`` along
every cut and every side of a hole, a slot or a solid, ``h_cut / 2`` at the tips of the
cuts, ``h_far`` elsewhere, growing linearly between them over the distance ``grading``;
optionally ``h_hinge`` within half the gap of the necks narrower than ``gap`` between two
pieces, or between a piece and a free edge (the hinges of rotating units).

The mesher is morphoGen's own, a Delaunay refinement (Ruppert 1995; Shewchuk 2002): the
segments of the pattern and their crossings (their arrangement, every side split where
another meets it) are sorted into the lines of the cuts and the boundaries of the
material, split at the sizes of the field, and their Delaunay triangulation is made to
conform to them (a segment whose diametral circle holds a point is split, at a power of two
from its end where it meets another segment: concentric shells); the triangles of the
material too large for the field, or with an angle below ``min_angle``, then receive their
circumcentres, or split the segments these would encroach. The triangulation is made with
Qhull (``scipy.spatial.Delaunay``); nothing else is needed.

:func:`mesh_sheet` returns a :class:`SheetMesh`, with its kinds of boundary edges (the two
clamped ends, the free edges, the lips of the cuts, the sides of the holes) and its
exports: gmsh, Abaqus, Nastran, VTK and XDMF files of linear triangles, in mm, the nodes
along the cuts already duplicated (the gmsh file keeps the cut lines as a group).
"""

from __future__ import annotations

import itertools
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, cKDTree

from morphogen.kirigami.geometry import (
    classify,
    edges_of,
    line_segments,
    removed_polygons,
)
from morphogen.kirigami.notation import OVERCUT, Design, Pattern, parse

log = logging.getLogger("morphogen")

#: The kinds of the segments of the arrangement (bits)
SHEET, SIDE, CUT = 1, 2, 4
#: The kinds of the boundary edges of a mesh
EDGE_KINDS = {
    1: "clamped end x = 0",
    2: "clamped end x = L",
    3: "bottom edge",
    4: "top edge",
    5: "lip of a cut",
    6: "side of a hole, a slot or a solid",
}
#: The most points of a mesh
MAX_POINTS = 3_000_000


class MeshError(RuntimeError):
    """A pattern that cannot be meshed (an invalid design, or sizes that would make too
    many elements)."""


# -- the arrangement of the segments -------------------------------------------------------------


def _constraints(pattern: Pattern, overcut: float) -> tuple[np.ndarray, np.ndarray]:
    L, W = pattern.length, pattern.width
    rect = np.array([[0.0, 0.0], [L, 0.0], [L, W], [0.0, W]])
    segs, kinds = [edges_of(rect)], [np.full(4, SHEET)]
    for _, polygon in removed_polygons(pattern, overcut):
        segs.append(edges_of(polygon))
        kinds.append(np.full(len(polygon), SIDE))
    for solid in pattern.solids:
        polygon = np.asarray(solid.points, dtype=float)
        segs.append(edges_of(polygon))
        kinds.append(np.full(len(polygon), SIDE))
    lines, _ = line_segments(pattern)
    segs.append(lines)
    kinds.append(np.full(len(lines), CUT))
    segs = np.concatenate(segs).astype(float)
    kinds = np.concatenate(kinds)
    keep = np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1) > 0.0
    return segs[keep], kinds[keep]


def _candidate_pairs(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """The pairs of boxes that overlap: the short ones by a tree of their centres, the
    long ones against all."""
    n = len(lo)
    if n < 2:
        return np.zeros((0, 2), dtype=int)
    span = np.linalg.norm(hi - lo, axis=1)
    cut = max(4.0 * float(np.median(span)), 1e-12)
    long_ = np.flatnonzero(span > cut)
    short = np.flatnonzero(span <= cut)
    pairs = []
    if len(short) > 1:
        centre = 0.5 * (lo[short] + hi[short])
        found = cKDTree(centre).query_pairs(float(span[short].max()) + 1e-12, output_type="ndarray")
        if len(found):
            pairs.append(short[found])
    for i in long_:
        others = np.flatnonzero(np.all(lo <= hi[i], axis=1) & np.all(hi >= lo[i], axis=1))
        others = others[others != i]
        pairs.append(np.column_stack([np.full(len(others), i), others]))
    if not pairs:
        return np.zeros((0, 2), dtype=int)
    pairs = np.sort(np.concatenate(pairs), axis=1)
    pairs = np.unique(pairs, axis=0)
    a, b = pairs[:, 0], pairs[:, 1]
    overlap = np.all(lo[a] <= hi[b], axis=1) & np.all(lo[b] <= hi[a], axis=1)
    return pairs[overlap]


def _cross(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def _arrangement(segs: np.ndarray, kinds: np.ndarray, tol: float):
    """The vertices and sub-segments of segments split wherever they meet (crossings,
    touches, overlaps), the vertices within ``tol`` merged; the kinds of the
    sub-segments (bits of the segments they lie on)."""
    n = len(segs)
    a, b = segs[:, 0], segs[:, 1]
    params: list[list[float]] = [[0.0, 1.0] for _ in range(n)]
    lo = np.minimum(a, b) - tol
    hi = np.maximum(a, b) + tol
    pairs = _candidate_pairs(lo, hi)
    if len(pairs):
        i, j = pairs[:, 0], pairs[:, 1]
        p, r, q, s = a[i], b[i] - a[i], a[j], b[j] - a[j]
        rr, ss = np.linalg.norm(r, axis=1), np.linalg.norm(s, axis=1)
        den = _cross(r, s)
        qp = q - p
        parallel = np.abs(den) <= 1e-12 * rr * ss
        with np.errstate(divide="ignore", invalid="ignore"):
            t = _cross(qp, s) / den
            u = _cross(qp, r) / den
        ti, tj = tol / rr, tol / ss
        hit = ~parallel & (t >= -ti) & (t <= 1 + ti) & (u >= -tj) & (u <= 1 + tj)
        for k in np.flatnonzero(hit):
            params[i[k]].append(float(np.clip(t[k], 0.0, 1.0)))
            params[j[k]].append(float(np.clip(u[k], 0.0, 1.0)))
        collinear = parallel & (np.abs(_cross(qp, r)) / rr <= tol)
        for k in np.flatnonzero(collinear):
            ik, jk = i[k], j[k]
            for point in (q[k], q[k] + s[k]):
                tt = float(np.dot(point - p[k], r[k]) / rr[k] ** 2)
                if -ti[k] <= tt <= 1 + ti[k]:
                    params[ik].append(min(max(tt, 0.0), 1.0))
            for point in (p[k], p[k] + r[k]):
                uu = float(np.dot(point - q[k], s[k]) / ss[k] ** 2)
                if -tj[k] <= uu <= 1 + tj[k]:
                    params[jk].append(min(max(uu, 0.0), 1.0))
    # the points: the ends of the segments first (kept where points merge), then the splits
    ts = [np.unique(np.asarray(v)) for v in params]
    ends = np.concatenate([a, b])
    inner = [(k, t) for k in range(n) for t in ts[k] if 0.0 < t < 1.0]
    inner_xy = np.array([a[k] + t * (b[k] - a[k]) for k, t in inner]).reshape(-1, 2)
    xy = np.concatenate([ends, inner_xy])
    tree = cKDTree(xy)
    close = tree.query_pairs(tol, output_type="ndarray")
    m = len(xy)
    if len(close):
        graph = coo_matrix((np.ones(len(close)), (close[:, 0], close[:, 1])), shape=(m, m))
        _, label = connected_components(graph, directed=False)
    else:
        label = np.arange(m)
    first = np.full(label.max() + 1, m)
    np.minimum.at(first, label, np.arange(m))
    vertex_of_point = np.searchsorted(np.unique(first), first[label])
    vertices = xy[np.unique(first)]
    # the sub-segments along each segment
    point_of = {}
    for k in range(n):
        point_of[(k, 0.0)] = k
        point_of[(k, 1.0)] = n + k
    for idx, (k, t) in enumerate(inner):
        point_of[(k, t)] = 2 * n + idx
    sub_u, sub_v, sub_k = [], [], []
    for k in range(n):
        chain = [vertex_of_point[point_of[(k, t)]] for t in ts[k]]
        for u, v in itertools.pairwise(chain):
            if u != v:
                sub_u.append(min(u, v))
                sub_v.append(max(u, v))
                sub_k.append(kinds[k])
    if not sub_u:
        raise MeshError("the pattern has no segments")
    key = np.array(sub_u, dtype=np.int64) * len(vertices) + np.array(sub_v, dtype=np.int64)
    uniq, inv = np.unique(key, return_inverse=True)
    kind = np.zeros(len(uniq), dtype=int)
    np.bitwise_or.at(kind, inv, np.array(sub_k))
    edges = np.column_stack([uniq // len(vertices), uniq % len(vertices)]).astype(int)
    return vertices, edges, kind


# -- the size field -------------------------------------------------------------------------------


def _sides(pattern: Pattern, overcut: float, tol: float | None):
    """The arrangement of the lines of a pattern and whether there is material on the left
    and on the right of each of its sub-segments."""
    L, W = pattern.length, pattern.width
    if tol is None:
        tol = max(1e-9 * max(L, W), 1e-6)
    segs, kinds = _constraints(pattern, overcut)
    vertices, edges, kind = _arrangement(segs, kinds, tol)
    for axis, ends in ((0, (0.0, L)), (1, (0.0, W))):
        for end in ends:
            near = np.abs(vertices[:, axis] - end) <= tol
            vertices[near, axis] = end
    a, b = vertices[edges[:, 0]], vertices[edges[:, 1]]
    d = b - a
    ll = np.linalg.norm(d, axis=1)
    normal = np.column_stack([-d[:, 1], d[:, 0]]) / ll[:, None]
    mid = 0.5 * (a + b)
    eps = np.minimum(0.1 * tol, 1e-3 * ll)
    left = classify(pattern, mid + eps[:, None] * normal, overcut)
    right = classify(pattern, mid - eps[:, None] * normal, overcut)
    return vertices, edges, kind, left, right


def outline(pattern: Pattern, overcut: float = OVERCUT, tol: float | None = None):
    """The lines of a cut sheet as an arrangement of sub-segments that never cross:
    ``(vertices, edges, kind)``, where ``kind`` is ``CUT`` for a cut of zero width with
    material on both sides, ``SHEET`` for an outer edge of the sheet, ``SIDE`` for a side
    of a hole, a slot or a solid (material on one side only). ``tol``: the distance under
    which two points are merged (a millionth of a millimetre by default)."""
    vertices, edges, kind, left, right = _sides(pattern, overcut, tol)
    is_cut = (kind & CUT).astype(bool) & left & right
    is_bound = left != right
    keep = is_cut | is_bound
    edges = edges[keep]
    kind = np.where(is_cut[keep], CUT, np.where(kind[keep] & SIDE, SIDE, SHEET))
    used = np.unique(edges)
    renum = np.full(len(vertices), -1)
    renum[used] = np.arange(len(used))
    return vertices[used], renum[edges], kind


def material_area(pattern: Pattern, overcut: float = OVERCUT, tol: float | None = None) -> float:
    """The area of the material of a pattern (mm2): the sheet less its holes and slots,
    its solids added back. The integral of ``(x dy - y dx) / 2`` along its boundary, the
    sub-segments of the arrangement with material on one side only, each run with the
    material on its left (exact for the polygons of the pieces)."""
    vertices, edges, _, left, right = _sides(pattern, overcut, tol)
    bound = left != right
    a, b = vertices[edges[bound, 0]], vertices[edges[bound, 1]]
    flip = right[bound][:, None]  # the material on the right: run the other way
    a, b = np.where(flip, b, a), np.where(flip, a, b)
    return 0.5 * float(np.sum(a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]))


@dataclass
class SizeField:
    """The size of the elements: ``h_far`` far from everything, ``h`` on a set of points
    (the samples of lines, the tips, the hinges) within their ``radius``, growing linearly
    from them to ``h_far`` over ``grading``."""

    h_far: float
    grading: float
    sources: list = field(default_factory=list)  # (tree, h, radius)

    def add(self, points: np.ndarray, h: float, radius: float = 0.0) -> None:
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        if len(points) and h < self.h_far:
            self.sources.append((cKDTree(points), float(h), float(radius)))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float).reshape(-1, 2)
        h = np.full(len(x), float(self.h_far))
        for tree, h0, radius in self.sources:
            reach = radius + self.grading
            d, _ = tree.query(x, distance_upper_bound=reach)
            near = np.isfinite(d)
            if near.any():
                grow = np.clip((d[near] - radius) / self.grading, 0.0, 1.0)
                h[near] = np.minimum(h[near], h0 + (self.h_far - h0) * grow)
        return h


def _feature_sizes(vertices: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """The size of the features at each vertex of the arrangement: the shortest of its
    sub-segments, and its distance to the nearest other vertex."""
    lfs = np.full(len(vertices), np.inf)
    if len(edges):
        lengths = np.linalg.norm(vertices[edges[:, 1]] - vertices[edges[:, 0]], axis=1)
        np.minimum.at(lfs, edges[:, 0], lengths)
        np.minimum.at(lfs, edges[:, 1], lengths)
    if len(vertices) > 1:
        d, _ = cKDTree(vertices).query(vertices, k=2)
        lfs = np.minimum(lfs, d[:, 1])
    return lfs


def _sampled(points: np.ndarray, edges: np.ndarray, step: float) -> np.ndarray:
    a, b = points[edges[:, 0]], points[edges[:, 1]]
    n = np.maximum(np.ceil(np.linalg.norm(b - a, axis=1) / step).astype(int), 1)
    seg = np.repeat(np.arange(len(edges)), n + 1)
    t = np.concatenate([np.linspace(0.0, 1.0, k + 1) for k in n])
    return a[seg] + t[:, None] * (b - a)[seg]


def _hinges(pattern: Pattern, gap: float) -> np.ndarray:
    """The middles of the necks narrower than ``gap`` between two pieces, or between a
    piece and a free edge."""
    from morphogen.kirigami.checks import _distance, _pairs, _pieces

    pieces = _pieces(pattern)
    out = []
    if pieces:
        boxes = np.array([pc.box() for pc in pieces])
        for i, j in _pairs(boxes, gap):
            d, at = _distance(pieces[i], pieces[j])
            if 1e-6 < d < gap:
                out.append(at)
        for piece in pieces:
            pts = piece.points
            lo, hi = pts[:, 1].min(), pattern.width - pts[:, 1].max()
            if 1e-6 < lo < gap:
                out.append((pts[np.argmin(pts[:, 1]), 0], 0.5 * lo))
            if 1e-6 < hi < gap:
                out.append((pts[np.argmax(pts[:, 1]), 0], pattern.width - 0.5 * hi))
    return np.array(out, dtype=float).reshape(-1, 2)


# -- the mesh -------------------------------------------------------------------------------------


@dataclass(eq=False)
class SheetMesh:
    """A mesh of linear triangles of a cut sheet (mm): ``nodes`` (``n x 2``),
    ``triangles`` (``m x 3``, counterclockwise), the nodes along the cuts duplicated
    (``origin``: the point of the triangulation each node copies, the same for the two lips
    of a cut); its boundary ``edges`` (``b x 2``) and their kinds (:data:`EDGE_KINDS`);
    ``cut_edges``: the segments of the cut lines (pairs of points of the triangulation,
    ``points``)."""

    nodes: np.ndarray
    triangles: np.ndarray
    length: float
    width: float
    origin: np.ndarray
    edges: np.ndarray
    edge_kind: np.ndarray
    points: np.ndarray
    cut_edges: np.ndarray
    sizes: dict = field(default_factory=dict)
    pattern: Pattern | None = None

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_triangles(self) -> int:
        return len(self.triangles)

    def areas(self) -> np.ndarray:
        p = self.nodes[self.triangles]
        return 0.5 * _cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])

    def area(self) -> float:
        return float(self.areas().sum())

    def min_angles(self) -> np.ndarray:
        """The smallest angle of each triangle (degrees)."""
        p = self.nodes[self.triangles]
        out = np.full(len(p), 180.0)
        for k in range(3):
            u = p[:, (k + 1) % 3] - p[:, k]
            v = p[:, (k + 2) % 3] - p[:, k]
            c = np.einsum("ij,ij->i", u, v) / np.maximum(
                np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-300
            )
            out = np.minimum(out, np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))
        return out

    def boundary_length(self, kinds=None) -> float:
        """The length of the boundary edges (of the given kinds: all by default); the free
        boundary is the outline of the sheet and both lips of every cut."""
        keep = (
            np.ones(len(self.edges), dtype=bool)
            if kinds is None
            else np.isin(self.edge_kind, kinds)
        )
        e = self.edges[keep]
        return float(np.linalg.norm(self.nodes[e[:, 1]] - self.nodes[e[:, 0]], axis=1).sum())

    def clamped(self, side: int) -> np.ndarray:
        """The nodes of the clamped end ``x = 0`` (``side`` 0) or ``x = L`` (1)."""
        e = self.edges[self.edge_kind == (1 if side == 0 else 2)]
        return np.unique(e)

    def edge_nodes(self, kind: int) -> np.ndarray:
        return np.unique(self.edges[self.edge_kind == kind])

    def lips(self) -> np.ndarray:
        """The pairs of nodes on the two lips of the cuts (copies of one point)."""
        order = np.argsort(self.origin, kind="stable")
        o = self.origin[order]
        same = np.flatnonzero(o[1:] == o[:-1])
        return np.column_stack([order[same], order[same + 1]])

    def summary(self) -> dict:
        ang = self.min_angles()
        return {
            "nodes": self.n_nodes,
            "triangles": self.n_triangles,
            "area_mm2": round(self.area(), 6),
            "min_angle_deg": round(float(ang.min()), 3) if len(ang) else None,
            "duplicated_nodes": int(self.n_nodes - len(np.unique(self.origin))),
            "free_boundary_mm": round(self.boundary_length([3, 4, 5, 6]), 4),
            **{k: v for k, v in self.sizes.items()},
        }

    def __repr__(self) -> str:
        return (
            f"SheetMesh({self.length:g} x {self.width:g} mm: {self.n_nodes} nodes, "
            f"{self.n_triangles} triangles)"
        )

    def to_trimesh(self):
        """The mesh as a :class:`~morphogen.mesh.triangles.TriMesh` (one phase)."""
        from morphogen.mesh.triangles import TriMesh

        return TriMesh(
            self.nodes,
            self.triangles,
            np.zeros(self.n_triangles, dtype=int),
            (0.0, 0.0),
            (self.length, self.width),
            metadata={"kirigami": self.sizes},
        )

    def write(self, path, fmt: str | None = None) -> Path:
        """Writes the mesh (linear triangles, mm, the nodes along the cuts duplicated):
        gmsh ``.msh`` (format 2.2, the boundary edges and the cut lines as physical
        groups), Abaqus ``.inp``, Nastran ``.bdf``/``.nas``, VTK ``.vtk`` or ``.vtu``,
        XDMF ``.xdmf`` (its data inline)."""
        from morphogen.kirigami.files import write_mesh

        return write_mesh(self, path, fmt)


def _min_angle_ratio(min_angle: float) -> float:
    """The circumradius over the shortest edge of a triangle of smallest angle
    ``min_angle`` (degrees)."""
    return 1.0 / (2.0 * math.sin(math.radians(min_angle)))


def _circumcentres(p: np.ndarray, tris: np.ndarray):
    a, b, c = p[tris[:, 0]], p[tris[:, 1]], p[tris[:, 2]]
    ba, ca = b - a, c - a
    d = 2.0 * _cross(ba, ca)
    bb, cc = np.einsum("ij,ij->i", ba, ba), np.einsum("ij,ij->i", ca, ca)
    with np.errstate(divide="ignore", invalid="ignore"):
        ux = (ca[:, 1] * bb - ba[:, 1] * cc) / d
        uy = (ba[:, 0] * cc - ca[:, 0] * bb) / d
    centre = a + np.column_stack([ux, uy])
    radius = np.hypot(ux, uy)
    shortest = np.sqrt(np.minimum(np.minimum(bb, cc), np.einsum("ij,ij->i", c - b, c - b)))
    return centre, radius, shortest


def _split_point(p: np.ndarray, u: int, v: int, apex: np.ndarray) -> np.ndarray:
    """Where to split the sub-segment ``u v``: its middle, or the power of two nearest to
    it from an end that is a vertex of the pattern (concentric shells)."""
    a, b = p[u], p[v]
    length = float(np.linalg.norm(b - a))
    for start, end, flag in ((a, b, apex[u]), (b, a, apex[v])):
        if flag:
            k = round(math.log2(0.5 * length / 1e-3))
            dist = 1e-3 * 2.0**k
            if 0.2 * length < dist < 0.8 * length:
                return start + (end - start) * (dist / length)
    return 0.5 * (a + b)


def _discretized(vertices: np.ndarray, edges: np.ndarray, kind: np.ndarray, size: SizeField):
    """The sub-segments split at the sizes of the field: the new points, the pieces
    (pairs of points, the new ones numbered after the vertices) and their kinds."""
    a, b = vertices[edges[:, 0]], vertices[edges[:, 1]]
    length = np.linalg.norm(b - a, axis=1)
    h_end = size(np.concatenate([a, b, 0.5 * (a + b)])).reshape(3, -1).min(axis=0)
    m = np.clip(np.ceil(4.0 * length / np.maximum(h_end, 1e-12)).astype(int), 8, 100_000)
    seg = np.repeat(np.arange(len(edges)), m + 1)
    t = np.concatenate([np.linspace(0.0, 1.0, k + 1) for k in m])
    density = 1.0 / size(a[seg] + t[:, None] * (b - a)[seg])
    offsets = np.concatenate([[0], np.cumsum(m + 1)])
    new_pts, pieces, kinds = [], [], []
    count = len(vertices)
    for k in range(len(edges)):
        tk = t[offsets[k] : offsets[k + 1]]
        dk = density[offsets[k] : offsets[k + 1]]
        cum = np.concatenate([[0.0], np.cumsum(0.5 * (dk[1:] + dk[:-1]) * np.diff(tk))]) * length[k]
        n = max(1, math.ceil(cum[-1] - 1e-9))
        tt = np.interp(np.linspace(0.0, cum[-1], n + 1)[1:-1], cum, tk)
        ids = [edges[k, 0], *range(count, count + len(tt)), edges[k, 1]]
        count += len(tt)
        new_pts.append(a[k] + tt[:, None] * (b[k] - a[k]))
        pieces.extend(itertools.pairwise(ids))
        kinds += [kind[k]] * (len(ids) - 1)
    return np.concatenate(new_pts), np.array(pieces, dtype=int), np.array(kinds, dtype=int)


def _seeds(pattern: Pattern, size: SizeField, h_far: float, overcut: float) -> np.ndarray:
    """Points of a hexagonal lattice of spacing ``h_far`` in the material where the field
    is ``h_far`` (away from the pieces and the edges of the sheet)."""
    L, W = pattern.length, pattern.width
    dy = h_far * math.sqrt(3.0) / 2.0
    ny, nx = int(W / dy), int(L / h_far)
    if nx < 3 or ny < 3 or nx * ny > MAX_POINTS:
        return np.zeros((0, 2))
    j, i = np.mgrid[1:ny, 1:nx]
    x = (i + 0.5 * (j % 2)) * h_far + 0.5 * (L - nx * h_far)
    y = j * dy + 0.5 * (W - ny * dy)
    pts = np.column_stack([x.ravel(), y.ravel()])
    margin = (
        (pts[:, 0] > h_far)
        & (pts[:, 0] < L - h_far)
        & (pts[:, 1] > h_far)
        & (pts[:, 1] < W - h_far)
    )
    pts = pts[margin]
    pts = pts[size(pts) >= 0.999 * h_far]
    return pts[classify(pattern, pts, overcut)] if len(pts) else pts


def mesh_sheet(
    design: str | Design | Pattern,
    length: float | None = None,
    width: float | None = None,
    *,
    h_cut: float | None = None,
    h_far: float | None = None,
    h_tip: float | None = None,
    grading: float | None = None,
    h_hinge: float | None = None,
    gap: float | None = None,
    min_angle: float = 25.0,
    overcut: float = OVERCUT,
    max_iterations: int = 200,
) -> SheetMesh:
    """The triangular mesh of a cut sheet (a :class:`SheetMesh`).

    ``h_cut``: the size of the elements along the cuts and the sides of the holes, slots
    and solids (default: a fiftieth of the width, at most 1 mm); ``h_far``: far from
    them (default: ten times ``h_cut``, at most a tenth of the width); ``h_tip``: at the
    tips of the cuts within the sheet (``h_cut / 2``); ``grading``: the distance over which
    the size grows from those to ``h_far`` (``4 h_far``); ``h_hinge`` and ``gap``: the size
    within half the gap of the necks narrower than ``gap`` (both or neither);
    ``min_angle``: the smallest angle of a triangle (degrees, below 33), refined but near
    the small angles of the pattern; ``overcut``: how far beyond a free edge a slot that
    starts there begins."""
    if isinstance(design, Pattern):
        pattern = design
    else:
        if length is None or width is None:
            raise ValueError("a sheet is meshed with its length and width")
        pattern = parse(design).pattern(length, width)
    L, W = pattern.length, pattern.width
    if h_cut is None:
        h_cut = min(W / 50.0, 1.0)
    if h_far is None:
        h_far = min(10.0 * h_cut, 0.1 * min(L, W))
    h_far = max(h_far, h_cut)
    if h_tip is None:
        h_tip = 0.5 * h_cut
    if grading is None:
        grading = 4.0 * h_far
    h_cut, h_far, h_tip, grading = float(h_cut), float(h_far), float(h_tip), float(grading)
    if h_hinge is not None:
        h_hinge, gap = float(h_hinge), float(gap)
    if min(h_cut, h_far, h_tip, grading, h_hinge or 1.0, gap or 1.0) <= 0.0:
        raise ValueError("the sizes of the mesh must be positive")
    if (h_hinge is None) != (gap is None):
        raise ValueError("refining the hinges takes both h_hinge and gap")
    if not (0.0 < min_angle < 33.0):
        raise ValueError("min_angle must lie between 0 and 33 degrees")
    h_floor = 0.25 * min(h_cut, h_tip, h_hinge or h_cut)
    scale = max(L, W)
    tol = max(1e-9 * scale, min(1e-6, 1e-4 * h_floor))

    # the arrangement, and the sub-segments that bound the material or cut it
    vertices, edges, kind = outline(pattern, overcut, tol)
    if len(edges) == 0:
        raise MeshError("no material is left in the sheet")

    # the size field
    size = SizeField(h_far, grading)
    inner = edges[(kind & (SIDE | CUT)).astype(bool)]
    if len(inner):
        size.add(_sampled(vertices, inner, 0.5 * h_cut), h_cut)
    cut_edges = edges[kind == CUT]
    tips = np.zeros((0, 2))
    if len(cut_edges):
        deg = np.bincount(cut_edges.ravel(), minlength=len(vertices))
        bound_deg = np.bincount(edges[kind != CUT].ravel(), minlength=len(vertices))
        tips = vertices[(deg == 1) & (bound_deg == 0)]
        size.add(tips, h_tip)
    hinges = np.zeros((0, 2))
    if h_hinge is not None:
        hinges = _hinges(pattern, gap)
        size.add(hinges, h_hinge, 0.5 * gap)
    # the small features of the pattern (short sub-segments, vertices close together):
    # the size no larger than they are nearby, by octaves of h_cut
    lfs = _feature_sizes(vertices, edges)
    small = lfs < size(vertices)
    if small.any():
        octave = np.floor(np.log2(np.maximum(lfs[small], 10.0 * tol) / h_cut)).astype(int)
        for k in np.unique(octave):
            size.add(vertices[small][octave == k], h_cut * 2.0 ** float(k))

    def floor(x):  # no edge shorter than this is refined for its angles
        return np.minimum(h_floor, 0.25 * size(x))

    # the points: the vertices, and the sub-segments split at the sizes of the field
    extra, seg_list, seg_kind = _discretized(vertices, edges, kind, size)
    p = np.concatenate([vertices, extra])
    apex = np.zeros(len(p), dtype=bool)
    apex[: len(vertices)] = True
    segments = seg_list
    # a frame around the sheet: its outline is never on the hull of the triangulation
    m = 0.5 * scale
    frame = np.array(
        [
            [-m, -m],
            [L / 2, -m],
            [L + m, -m],
            [L + m, W / 2],
            [L + m, W + m],
            [L / 2, W + m],
            [-m, W + m],
            [-m, W / 2],
        ]
    )
    p = np.concatenate([frame, p])
    segments = segments + len(frame)
    apex = np.concatenate([np.zeros(len(frame), dtype=bool), apex])
    fixed = np.ones(len(p), dtype=bool)  # the points on segments (and the frame)
    # the far field seeded on a hexagonal lattice of the size h_far
    seeds = _seeds(pattern, size, h_far, overcut)
    if len(seeds):
        p = np.concatenate([p, seeds])
        apex = np.concatenate([apex, np.zeros(len(seeds), dtype=bool)])
        fixed = np.concatenate([fixed, np.zeros(len(seeds), dtype=bool)])

    ratio = _min_angle_ratio(min_angle)
    material = None
    for _ in range(max_iterations):
        if len(p) > MAX_POINTS:
            raise MeshError(f"the mesh would exceed {MAX_POINTS} points: coarser sizes are needed")
        # 1. sub-segments encroached by a point: split (the free points within removed)
        a, b = p[segments[:, 0]], p[segments[:, 1]]
        mids, radii = 0.5 * (a + b), 0.5 * np.linalg.norm(b - a, axis=1)
        near = cKDTree(p).query_ball_point(mids, radii * (1.0 + 1e-9))
        least = floor(mids)
        split, drop = [], set()
        for k, found in enumerate(near):
            if len(found) <= 2:
                continue
            u, v = segments[k]
            hits = [q for q in found if q != u and q != v]
            if not hits:
                continue
            free = [q for q in hits if not fixed[q]]
            drop.update(free)
            if (len(free) < len(hits) or radii[k] > least[k]) and 2.0 * radii[k] > 1e-3 * least[k]:
                split.append(k)
        if split or drop:
            p, segments, seg_kind, apex, fixed = _apply(
                p, segments, seg_kind, apex, fixed, split, drop
            )
            continue
        # 2. the triangulation, the material by regions bounded by the boundary segments
        tri = Delaunay(p)
        simplices = tri.simplices
        tri_edges = np.sort(simplices[:, [[1, 2], [2, 0], [0, 1]]], axis=2)
        keys = tri_edges[..., 0].astype(np.int64) * len(p) + tri_edges[..., 1]
        seg_sorted = np.sort(segments, axis=1)
        seg_keys = seg_sorted[:, 0].astype(np.int64) * len(p) + seg_sorted[:, 1]
        present = np.isin(seg_keys, keys.ravel())
        if not present.all():  # a segment missing from the triangulation: split it
            missing = list(np.flatnonzero(~present))
            p, segments, seg_kind, apex, fixed = _apply(
                p, segments, seg_kind, apex, fixed, missing, set()
            )
            continue
        wall = np.isin(keys, seg_keys[seg_kind != CUT])
        nb = tri.neighbors
        rows, cols = np.nonzero((nb >= 0) & ~wall)
        graph = coo_matrix(
            (np.ones(len(rows)), (rows, nb[rows, cols])), shape=(len(simplices),) * 2
        )
        n_comp, comp = connected_components(graph, directed=False)
        first = np.zeros(n_comp, dtype=int)
        first[comp[::-1]] = np.arange(len(simplices))[::-1]
        centroid = p[simplices].mean(axis=1)
        material = classify(pattern, centroid[first], overcut)[comp]
        # 3. the triangles of the material too large or too skinny: their circumcentres,
        # an independent set of them (no two sharing a point), worst first
        tris = simplices[material]
        centre, radius, shortest = _circumcentres(p, tris)
        h = size(centroid[material])
        badness = np.maximum(radius * math.sqrt(3.0) / (1.3 * h), radius / (ratio * shortest))
        bad = np.flatnonzero(
            (radius * math.sqrt(3.0) > 1.3 * h)
            | ((radius > ratio * shortest) & (shortest > np.minimum(h_floor, 0.25 * h)))
        )
        bad = bad[np.all(np.isfinite(centre[bad]), axis=1)]
        if len(bad) == 0:
            break
        bad = bad[np.argsort(-badness[bad], kind="stable")]
        taken = np.zeros(len(p), dtype=bool)
        chosen = []
        for t in bad.tolist():
            corners = tris[t]
            if not taken[corners].any():
                taken[corners] = True
                chosen.append(t)
        cand = centre[chosen]
        # none closer than a third of the local size to a better one (symmetric triangles
        # have nearly the same circumcentre)
        if len(cand) > 1:
            close = cKDTree(cand).query_ball_point(cand, size(cand) / 3.0)
            keep_c = np.ones(len(cand), dtype=bool)
            for k, found in enumerate(close):
                if keep_c[k]:
                    for j in found:
                        if j > k:
                            keep_c[j] = False
            cand = cand[keep_c]
        # those that encroach a sub-segment split it instead
        enc = cKDTree(cand).query_ball_point(mids, radii * (1.0 + 1e-9))
        hit = np.zeros(len(cand), dtype=bool)
        split = []
        for k, found in enumerate(enc):
            if found:
                hit[found] = True
                split.append(k)
        cand = cand[~hit]
        if len(cand):
            cand = cand[classify(pattern, cand, overcut)]
        if not split and not len(cand):
            break
        if len(cand):
            p = np.concatenate([p, cand])
            apex = np.concatenate([apex, np.zeros(len(cand), dtype=bool)])
            fixed = np.concatenate([fixed, np.zeros(len(cand), dtype=bool)])
        if split:
            p, segments, seg_kind, apex, fixed = _apply(
                p, segments, seg_kind, apex, fixed, split, set()
            )
    else:
        log.warning("kirigami mesh: refinement stopped after %d iterations", max_iterations)
    if material is None:
        raise MeshError("the triangulation of the sheet did not conform to its pattern")

    # the triangles of the material, the nodes along the cuts duplicated
    tris = simplices[material]
    seg_sorted = np.sort(segments, axis=1)
    cut_keys = seg_sorted[seg_kind == CUT]
    nodes, triangles, origin = _duplicated(p, tris, cut_keys)
    edges_b, kinds_b = _boundary(nodes, triangles, origin, cut_keys, L, W, tol)
    sizes = {
        "h_cut": h_cut,
        "h_far": h_far,
        "h_tip": h_tip,
        "grading": grading,
        "min_angle": min_angle,
        "tips": len(tips),
        "hinges": len(hinges),
    }
    if h_hinge is not None:
        sizes.update(h_hinge=h_hinge, gap=gap)
    return SheetMesh(
        nodes=nodes,
        triangles=triangles,
        length=L,
        width=W,
        origin=origin,
        edges=edges_b,
        edge_kind=kinds_b,
        points=p,
        cut_edges=cut_keys,
        sizes=sizes,
        pattern=pattern,
    )


def _apply(p, segments, seg_kind, apex, fixed, split, drop):
    """Splits sub-segments (at their middles, or on concentric shells about the vertices of
    the pattern) and removes free points."""
    split = sorted(set(split))
    new_pts, new_segs, new_kind = [], [], []
    keep_seg = np.ones(len(segments), dtype=bool)
    n = len(p)
    for s in split:
        u, v = segments[s]
        new_pts.append(_split_point(p, u, v, apex))
        new_segs += [(u, n), (n, v)]
        new_kind += [seg_kind[s]] * 2
        keep_seg[s] = False
        n += 1
    if new_pts:
        p = np.concatenate([p, np.array(new_pts)])
        apex = np.concatenate([apex, np.zeros(len(new_pts), dtype=bool)])
        fixed = np.concatenate([fixed, np.ones(len(new_pts), dtype=bool)])
        segments = np.concatenate([segments[keep_seg], np.array(new_segs, dtype=int)])
        seg_kind = np.concatenate([seg_kind[keep_seg], np.array(new_kind, dtype=int)])
    if drop:
        keep = np.ones(len(p), dtype=bool)
        keep[list(drop)] = False
        keep |= fixed
        renum = np.cumsum(keep) - 1
        p, apex, fixed = p[keep], apex[keep], fixed[keep]
        segments = renum[segments]
    return p, segments, seg_kind, apex, fixed


def _duplicated(p: np.ndarray, tris: np.ndarray, cut_keys: np.ndarray):
    """The nodes of the triangles, one per fan of triangles about a point between the
    cuts through it (two copies along a cut, one at its tip); ``origin``: the point of
    each node."""
    m = len(tris)
    corner = np.arange(3 * m).reshape(m, 3)
    local = np.array([[0, 1], [1, 2], [2, 0]])
    ev = tris[:, local].reshape(-1, 2)  # the points of the edges
    ec = corner[:, local].reshape(-1, 2)  # the corners at their ends
    lo, hi = ev.min(axis=1), ev.max(axis=1)
    key = lo.astype(np.int64) * len(p) + hi
    order = np.argsort(key, kind="stable")
    ks = key[order]
    pair = np.flatnonzero(ks[1:] == ks[:-1])
    e1, e2 = order[pair], order[pair + 1]
    if len(cut_keys):
        cut_key = cut_keys[:, 0].astype(np.int64) * len(p) + cut_keys[:, 1]
        joined = ~np.isin(ks[pair], cut_key)
        e1, e2 = e1[joined], e2[joined]
    rows, cols = [], []
    for side in (0, 1):
        point = ev[e1, side]
        rows.append(ec[e1, side])
        cols.append(np.where(ev[e2, 0] == point, ec[e2, 0], ec[e2, 1]))
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(3 * m, 3 * m))
    _, label = connected_components(graph, directed=False)
    point = tris.ravel()
    uniq, first = np.unique(label, return_index=True)
    origin = point[first]
    triangles = np.searchsorted(uniq, label).reshape(m, 3)
    return p[origin], triangles, origin


def _boundary(nodes, triangles, origin, cut_keys, L, W, tol):
    """The boundary edges of a mesh and their kinds (:data:`EDGE_KINDS`)."""
    local = np.array([[0, 1], [1, 2], [2, 0]])
    e = np.sort(triangles[:, local].reshape(-1, 2), axis=1)
    key = e[:, 0].astype(np.int64) * len(nodes) + e[:, 1]
    uniq, count = np.unique(key, return_counts=True)
    once = uniq[count == 1]
    edges = np.column_stack([once // len(nodes), once % len(nodes)]).astype(int)
    a, b = nodes[edges[:, 0]], nodes[edges[:, 1]]
    kind = np.full(len(edges), 6)
    if len(cut_keys):
        n = int(max(origin.max(), cut_keys.max())) + 1
        oa, ob = origin[edges[:, 0]], origin[edges[:, 1]]
        ekey = np.minimum(oa, ob).astype(np.int64) * n + np.maximum(oa, ob)
        ckey = cut_keys[:, 0].astype(np.int64) * n + cut_keys[:, 1]
        kind[np.isin(ekey, ckey)] = 5
    tol = max(tol, 1e-9)

    def on(v, x):
        return np.abs(v - x) <= tol

    kind[on(a[:, 1], 0.0) & on(b[:, 1], 0.0)] = 3
    kind[on(a[:, 1], W) & on(b[:, 1], W)] = 4
    kind[on(a[:, 0], 0.0) & on(b[:, 0], 0.0)] = 1
    kind[on(a[:, 0], L) & on(b[:, 0], L)] = 2
    return edges, kind
