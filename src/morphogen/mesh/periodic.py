"""Periodic meshes of any shape: the links of their nodes by their periods, and meshes of
whole cells in the plane and in space.

A periodic microstructure repeats along the *periods* of its lattice, the rows of a
matrix ``A`` (two vectors in the plane, three in space; orthogonal or not, the edges of
a box or not). A mesh of one of its cells is periodic when the nodes of its boundary
come in classes of translates: with a node at ``x``, its images ``x + n A`` (``n``:
integers) that lie on the boundary are nodes too. The cell may be a box, a parallelogram
of an oblique lattice, or the union of whole grains of a polycrystal that no face of a
box cuts (a *raspberry*, whose boundary follows the grain boundaries: non-convex, yet
made of pairs of translated faces). The periodic conditions are then multi-point
constraints (MPC) within each class: one node, the *master*, carries the unknowns, and
each other, a *slave*, follows it through the macroscopic gradient ``E``,

    u(slave) - u(master) = E (x(slave) - x(master)),   x(slave) - x(master) = n A,

the equations of the periodic element
(:class:`~morphogen.homogenization.periodic_element.PeriodicElement`).

:func:`periodic_links` finds the classes of any mesh from its periods alone: the
coordinates of the nodes in the basis of the periods, wrapped onto the torus (their
fractional parts), are matched within a tolerance by a periodic k-d tree; each class is
linked to its node of lowest index, with the integers ``n`` of each link. Edges and
corners, which have several images, form classes of four or eight nodes (in a box), so
that no constraint is written twice nor in a cycle.

**Whole cells in the plane** (:func:`whole_cell_mesh`). The power diagram (Voronoi,
Laguerre) of germs repeated by a lattice of the plane: each cell is taken whole around
its germ (a convex polygon), and their union tiles the plane by the lattice. The diagram
is the projection of the lower convex hull of the germs lifted onto the paraboloid ``z =
|x|^2 - w`` (their regular triangulation; Aurenhammer 1987), computed with the images of
the germs in a reduced basis of the lattice (Lagrange and Gauss). Each vertex of a cell
is the power centre of a triangle of the hull, computed once for the triangles that are
translates of each other, so that the vertices of translated edges are translates to the
last bit; vertices that coincide (four cocircular germs) are merged on the torus. Each
edge is subdivided at the element size once for all its translates, and each cell meshed
by triangles within its subdivided boundary (a triangular lattice of points and a
constrained Delaunay triangulation). The edges bounding the union come in translated
pairs with the same nodes, whatever the lattice, so that :func:`periodic_links` links
every node of the boundary.

**Whole cells in space** (:func:`whole_cell_mesh` with three periods). The whole cells of
germs repeated by any lattice of space (:func:`~morphogen.mesh.polyhedra.periodic_cells`
with ``periods``: the images of the germs by a reduced basis of the lattice, Lenstra,
Lenstra and Lovasz), their vertices that are translates of each other made exact
translates, their short edges contracted alike on their translates, then the cones of
their facets remeshed by MMG with the triangles of the facets bounding their union kept,
each pair of translated facets meshed once. The meshes of whole grains of periodic
tessellations in their box are those of
:func:`~morphogen.mesh.polycrystal.polycrystal_mesh` (``cells="whole"``), linked alike.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, cKDTree

from morphogen.mesh.triangles import TriMesh

if TYPE_CHECKING:
    from morphogen.mesh.tetra import TetMesh

log = logging.getLogger("morphogen")

#: Relative tolerance of the matching of translates (times the longest period)
TOLERANCE = 1e-7


# -- lattices ---------------------------------------------------------------------------


def as_periods(periods, dim: int | None = None) -> np.ndarray:
    """The periods of a lattice as the rows of a matrix (``k`` vectors of dimension
    ``dim``, ``k <= dim``), checked: finite and linearly independent."""
    a = np.atleast_2d(np.asarray(periods, dtype=float))
    if a.ndim != 2 or not 1 <= a.shape[0] <= a.shape[1]:
        raise ValueError("periods: one to three vectors, as the rows of a matrix")
    if dim is not None and a.shape[1] != dim:
        raise ValueError(f"periods: vectors of dimension {dim}, got {a.shape[1]}")
    if not np.all(np.isfinite(a)):
        raise ValueError("periods: finite vectors")
    s = np.linalg.svd(a, compute_uv=False)
    if not s.min() > 1e-12 * s.max():
        raise ValueError("periods: linearly independent vectors")
    return a


def reduce_periods(periods) -> tuple[np.ndarray, np.ndarray]:
    """A reduced basis of a lattice, and the unimodular integer matrix ``M`` with
    ``reduced = M @ periods``: in the plane, the basis of Lagrange and Gauss (its first
    vector the shortest of the lattice, its second the shortest independent of it); in
    space, that of Lenstra, Lenstra and Lovasz (``delta = 0.99``: nearly orthogonal
    vectors, by increasing lengths). A basis already reduced is returned as it is."""
    a = as_periods(periods)
    if a.shape[0] == 3:
        return _lll(a)
    if a.shape[0] != 2:
        return a.copy(), np.eye(len(a), dtype=np.int64)
    b = a.copy()
    m = np.eye(2, dtype=np.int64)
    if b[0] @ b[0] > b[1] @ b[1]:
        b, m = b[::-1].copy(), m[::-1].copy()
    for _ in range(200):
        mu = round(float(b[0] @ b[1]) / float(b[0] @ b[0]))
        b[1] -= mu * b[0]
        m[1] -= mu * m[0]
        if b[1] @ b[1] >= b[0] @ b[0] * (1.0 - 1e-12):
            break
        b, m = b[::-1].copy(), m[::-1].copy()
    return b, m


def _lll(a: np.ndarray, delta: float = 0.99) -> tuple[np.ndarray, np.ndarray]:
    """The reduction of Lenstra, Lenstra and Lovasz of the rows of ``a``, with its
    unimodular matrix (the vectors recomputed from it, free of the rounding of the
    reduction steps)."""
    k = len(a)
    m = np.eye(k, dtype=np.int64)
    b = a.copy()

    def orthogonal() -> tuple[np.ndarray, np.ndarray]:
        """Gram and Schmidt: the orthogonalized vectors and the coefficients."""
        star, mu = np.zeros_like(b), np.zeros((k, k))
        for i in range(k):
            star[i] = b[i]
            for j in range(i):
                mu[i, j] = float(b[i] @ star[j]) / float(star[j] @ star[j])
                star[i] = star[i] - mu[i, j] * star[j]
        return star, mu

    i = 1
    for _ in range(1000):
        if i >= k:
            break
        star, mu = orthogonal()
        for j in range(i - 1, -1, -1):  # size reduction
            q = round(mu[i, j])
            if q:
                m[i] -= q * m[j]
                b = (m @ a).astype(float)
                star, mu = orthogonal()
        if star[i] @ star[i] >= (delta - mu[i, i - 1] ** 2) * (star[i - 1] @ star[i - 1]):
            i += 1
        else:
            m[[i - 1, i]] = m[[i, i - 1]]
            b = (m @ a).astype(float)
            i = max(i - 1, 1)
    else:
        raise RuntimeError("reduce periods: the reduction did not end")
    return (m @ a).astype(float), m


def _basis(periods: np.ndarray) -> np.ndarray:
    """The periods completed by an orthonormal basis of their orthogonal complement."""
    k, dim = periods.shape
    if k == dim:
        return periods
    _, _, vh = np.linalg.svd(periods)
    return np.vstack([periods, vh[k:]])


def lattice_coordinates(points, periods) -> np.ndarray:
    """The coordinates of points in the basis of the periods: fractional along them, and
    lengths along the orthogonal complement of fewer periods than dimensions."""
    a = as_periods(periods)
    return np.asarray(points, dtype=float) @ np.linalg.inv(_basis(a))


def cell_measure(periods) -> float:
    """The volume (area in the plane) of the cell of a lattice: ``|det A|``."""
    a = as_periods(periods)
    if a.shape[0] != a.shape[1]:
        raise ValueError("cell measure: as many periods as dimensions")
    return float(abs(np.linalg.det(a)))


# -- links of the nodes --------------------------------------------------------------------


@dataclass(frozen=True)
class PeriodicLinks:
    """The multi-point constraints of a periodic mesh: each ``slave`` node is the image
    of its ``master`` by ``shift`` periods, ``x[slave] = x[master] + shift @ periods``
    (``offsets``); the masters are the nodes of lowest index of their classes."""

    periods: np.ndarray
    slave: np.ndarray
    master: np.ndarray
    shift: np.ndarray

    def __len__(self) -> int:
        return len(self.slave)

    @property
    def offsets(self) -> np.ndarray:
        """The translations ``x[slave] - x[master]`` of the links."""
        return self.shift @ self.periods

    def masters(self, n_nodes: int) -> np.ndarray:
        """The master of each of ``n_nodes`` nodes (itself for the nodes not linked)."""
        out = np.arange(int(n_nodes))
        out[self.slave] = self.master
        return out

    def residual(self, nodes) -> float:
        """The largest distance between a slave and the image of its master."""
        if not len(self):
            return 0.0
        x = np.asarray(nodes, dtype=float)
        return float(np.linalg.norm(x[self.slave] - x[self.master] - self.offsets, axis=1).max())

    def classes(self) -> int:
        """The number of classes of more than one node."""
        return len(np.unique(self.master))

    def to_dict(self) -> dict:
        return {
            "periods": self.periods.tolist(),
            "slave": self.slave.tolist(),
            "master": self.master.tolist(),
            "shift": self.shift.tolist(),
        }


def _torus_labels(points: np.ndarray, periods: np.ndarray, tol: float):
    """Classes of points that are translates of each other by the lattice of the
    periods (within ``tol``), and the fractional coordinates of the points."""
    k = periods.shape[0]
    coords = lattice_coordinates(points, periods)
    frac = coords[:, :k]
    lengths = np.linalg.norm(periods, axis=1)
    wrapped = np.mod(frac, 1.0) * lengths
    wrapped[wrapped >= lengths] = 0.0
    data, box = [wrapped], [lengths]
    if coords.shape[1] > k:  # the coordinates across fewer periods than dimensions
        rest = coords[:, k:] - coords[:, k:].min(axis=0)
        data.append(rest)
        box.append(3.0 * (rest.max(axis=0) + tol) + 1.0)
    tree = cKDTree(np.hstack(data), boxsize=np.concatenate(box))
    pairs = tree.query_pairs(r=tol, output_type="ndarray")
    m = len(points)
    graph = sparse.coo_matrix(
        (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])) if len(pairs) else ([], ([], [])),
        shape=(m, m),
    )
    _, labels = connected_components(graph, directed=False)
    return labels, frac


def periodic_links(nodes, periods, *, candidates=None, tol: float | None = None) -> PeriodicLinks:
    """The links of the nodes of a periodic mesh (see the module): the nodes that are
    translates of each other by the lattice of ``periods`` (rows), among ``candidates``
    (default: all the nodes; give those of the boundary where nodes of the inside could
    coincide, as the two faces of a crack). ``tol``: the distance within which two
    positions are the same (default :data:`TOLERANCE` times the longest period)."""
    x = np.asarray(nodes, dtype=float)
    if x.ndim != 2:
        raise ValueError("nodes: an array of coordinates (n x dim)")
    a = as_periods(periods, x.shape[1])
    k = a.shape[0]
    ids = np.arange(len(x)) if candidates is None else np.unique(np.asarray(candidates, int))
    empty = np.zeros(0, dtype=np.int64)
    if len(ids) < 2:
        return PeriodicLinks(a, empty, empty, np.zeros((0, k), dtype=np.int64))
    scale = float(np.linalg.norm(a, axis=1).max())
    tol = TOLERANCE * scale if tol is None else float(tol)
    labels, frac = _torus_labels(x[ids], a, tol)
    first = np.full(int(labels.max()) + 1, -1)
    first[labels[::-1]] = np.arange(len(ids))[::-1]
    slave = np.flatnonzero(first[labels] != np.arange(len(ids)))
    master = first[labels[slave]]
    shift = np.rint(frac[slave] - frac[master]).astype(np.int64)
    links = PeriodicLinks(a, ids[slave], ids[master], shift)
    if np.any(np.all(shift == 0, axis=1)):
        raise ValueError(
            "periodic links: distinct nodes at the same position (the faces of a crack, or "
            "duplicated nodes): give the nodes of the outer boundary as candidates"
        )
    keys = np.column_stack([labels[slave], shift])
    if len(np.unique(keys, axis=0)) != len(keys):
        raise ValueError("periodic links: two nodes of a class at the same position")
    if links.residual(x) > 10.0 * tol:
        raise RuntimeError(
            f"periodic links: images {links.residual(x):.3g} apart (tolerance {tol:.3g})"
        )
    return links


def boundary_nodes(mesh) -> np.ndarray:
    """The nodes of the boundary of a mesh: those of its free faces (tetrahedra) or free
    edges (triangles), or those of the faces of the box of a periodic mesh of a box."""
    from morphogen.mesh.tetra import TetMesh

    if isinstance(mesh, TetMesh):
        if mesh.whole or (mesh.periodic and not mesh.metadata.get("periods")):
            return mesh.boundary_nodes()
        return np.unique(mesh.free_faces())
    if isinstance(mesh, TriMesh):
        return np.unique(free_edges(mesh.elements))
    raise TypeError("boundary nodes: a TetMesh or a TriMesh")


def free_edges(elements) -> np.ndarray:
    """The edges of triangles (corner pairs, then the middle node of quadratic ones)
    that belong to a single triangle."""
    c = np.asarray(elements, dtype=np.int64)
    pairs = [(0, 1, 3), (1, 2, 4), (2, 0, 5)]
    edges = np.concatenate([c[:, [a, b]] for a, b, _ in pairs])
    key = np.sort(edges, axis=1)
    _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    free = counts[inverse.ravel()] == 1
    if c.shape[1] == 6:
        mids = np.concatenate([c[:, m] for _, _, m in pairs])
        return np.column_stack([edges[free], mids[free]])
    return edges[free]


def mesh_periods(mesh) -> np.ndarray:
    """The periods of a periodic mesh: those recorded by its mesher
    (``metadata["periods"]``: whole cells of an oblique lattice), or the sides of the box
    of a periodic mesh."""
    meta = getattr(mesh, "metadata", None) or {}
    if meta.get("periods") is not None:
        return as_periods(meta["periods"], mesh.nodes.shape[1])
    if getattr(mesh, "periodic", False) or getattr(mesh, "whole", False):
        size = np.asarray(mesh.upper, dtype=float) - np.asarray(mesh.lower, dtype=float)
        return np.diag(size)
    raise ValueError("the mesh is not periodic: give its periods")


def mesh_links(mesh, periods=None, *, tol: float | None = None) -> PeriodicLinks:
    """The links of the nodes of the boundary of a periodic mesh by its periods
    (:func:`mesh_periods` by default)."""
    a = mesh_periods(mesh) if periods is None else as_periods(periods, mesh.nodes.shape[1])
    return periodic_links(mesh.nodes, a, candidates=boundary_nodes(mesh), tol=tol)


# -- whole cells in the plane ------------------------------------------------------------


class _FewImages(RuntimeError):
    """The images of the germs did not cover the neighbourhoods of the cells."""


def _power_centre(p: np.ndarray, w: np.ndarray) -> np.ndarray:
    """The point of equal power distances ``|x - p_i|^2 - w_i`` to three points."""
    m = 2.0 * (p[1:] - p[0])
    r = (p[1:] ** 2).sum(axis=1) - w[1:] - (p[0] @ p[0] - w[0])
    return np.linalg.solve(m, r)


def _polygon_area(xy: np.ndarray) -> float:
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _whole_cells(germs, weights, reduced, reach: int, tol: float):
    """The whole cells of the power diagram of germs repeated by a lattice (the rows of
    ``reduced``): for each germ, its loop of vertices ``(class, shift)`` counterclockwise;
    the position of each class of vertices (shift 0) and the shifts in ``reduced``."""
    n = len(germs)
    rng = np.arange(-reach, reach + 1)
    shifts = np.array([(i, j) for i in rng for j in rng], dtype=np.int64)
    ext = (germs[None, :, :] + (shifts @ reduced)[:, None, :]).reshape(-1, 2)
    ext_b = np.tile(np.arange(n), len(shifts))
    ext_s = np.repeat(shifts, n, axis=0)
    lifted = np.column_stack([ext, (ext**2).sum(axis=1) - weights[ext_b]])
    hull = ConvexHull(lifted)
    lower = hull.equations[:, 2] < -1e-12
    tris = hull.simplices[lower]
    s0 = int(np.flatnonzero((shifts == 0).all(axis=1))[0])
    base = (tris >= s0 * n) & (tris < (s0 + 1) * n)
    tris = tris[base.any(axis=1)]
    keys: dict = {}
    centres: list = []
    instances: list = []  # (germ, angle, position)
    for tri in tris.tolist():
        members = [(int(ext_b[i]), tuple(int(v) for v in ext_s[i])) for i in tri]
        anchor = min(members)
        t = np.array(anchor[1])
        canon = tuple(sorted((b, (s[0] - int(t[0]), s[1] - int(t[1]))) for b, s in members))
        if canon not in keys:
            p = np.array([germs[b] + np.array(s) @ reduced for b, s in canon])
            keys[canon] = len(centres)
            centres.append(_power_centre(p, weights[[b for b, _ in canon]]))
        position = centres[keys[canon]] + t @ reduced
        for b, s in members:
            if s == (0, 0):
                d = position - germs[b]
                instances.append((b, math.atan2(d[1], d[0]), position))
    if not instances:
        raise _FewImages("no cell")
    points = np.array([p for _, _, p in instances])
    labels, frac = _torus_labels(points, reduced, tol)
    first = np.full(int(labels.max()) + 1, -1)
    first[labels[::-1]] = np.arange(len(points))[::-1]
    shift = np.rint(frac - frac[first[labels]]).astype(np.int64)
    positions = points[first]
    loops: list = [[] for _ in range(n)]
    for (b, angle, _), lab, s in zip(instances, labels, shift.tolist(), strict=True):
        loops[b].append((angle, (int(lab), s[0], s[1])))
    out = []
    for b in range(n):
        ring = [v for _, v in sorted(loops[b])]
        ring = [v for i, v in enumerate(ring) if v != ring[i - 1]] if len(ring) > 1 else ring
        out.append(ring)
    return out, positions


def _collapse(loops: list, positions: np.ndarray, reduced: np.ndarray, feature: float):
    """The cells with their edges shorter than ``feature`` collapsed, the shortest first:
    the two classes of vertices of such an edge merged at its middle (with their shift,
    so that its translates collapse alike), by passes over edges that share no class; an
    edge from a vertex to its own image is kept. Returns the loops and positions of the
    classes left."""
    k = len(positions)
    parent = np.arange(k)
    offset = np.zeros((k, 2), dtype=np.int64)
    pos = np.array(positions, dtype=float)
    edges = {}
    for ring in loops:
        for i, v1 in enumerate(ring):
            v2 = ring[(i + 1) % len(ring)]
            edges[(v1, v2) if v1 < v2 else (v2, v1)] = None
    e = np.array([[*a, *b] for a, b in edges], dtype=np.int64).reshape(-1, 6)

    def roots() -> tuple[np.ndarray, np.ndarray]:
        """The root of each class and the shift of the class within it."""
        root, shift = np.arange(k), np.zeros((k, 2), dtype=np.int64)
        for c in range(k):
            x = c
            while parent[x] != x:
                shift[c] += offset[x]
                x = parent[x]
            root[c] = x
        return root, shift

    for _ in range(64):
        root, shift = roots()
        c1, s1 = root[e[:, 0]], e[:, 1:3] + shift[e[:, 0]]
        c2, s2 = root[e[:, 3]], e[:, 4:6] + shift[e[:, 3]]
        p1, p2 = pos[c1] + s1 @ reduced, pos[c2] + s2 @ reduced
        d = np.linalg.norm(p1 - p2, axis=1)
        short = np.flatnonzero((c1 != c2) & (d < feature))
        if not len(short):
            break
        used: set = set()
        for j in short[np.argsort(d[short])].tolist():
            a, b = int(c1[j]), int(c2[j])
            if a in used or b in used:
                continue
            used.update((a, b))
            parent[b] = a
            offset[b] = s1[j] - s2[j]
            pos[a] = 0.5 * (p1[j] + p2[j]) - s1[j] @ reduced
    root, shift = roots()
    kept = np.unique(root)
    renumber = np.full(k, -1)
    renumber[kept] = np.arange(len(kept))
    out = []
    for ring in loops:
        ring = [(int(renumber[root[c]]), int(sx + shift[c, 0]), int(sy + shift[c, 1]))
                for c, sx, sy in ring]  # fmt: skip
        ring = [v for i, v in enumerate(ring) if v != ring[i - 1]] if len(ring) > 1 else ring
        out.append(ring)
    return out, pos[kept]


def whole_cell_mesh(
    germs,
    periods=None,
    *,
    size: float,
    weights=None,
    phases=None,
    orientations=None,
    order: int = 1,
    min_feature: float | None = None,
    executable: str | None = None,
    workdir=None,
    timeout: float | None = None,
) -> TriMesh | TetMesh:
    """The mesh of the whole cells of the power diagram (Voronoi, or Laguerre with
    ``weights``) of germs repeated by a lattice of the plane or of space (see the module):
    a *raspberry*, the union of the cells around the germs brought into the cell of the
    ``periods`` (the rows of a matrix: two vectors in the plane, three in space;
    orthogonal or not), whose boundary is made of pairs of translated edges (facets) with
    the same nodes. ``germs``: their coordinates (n x 2, or n x 3), or a periodic
    tessellation of :mod:`morphogen.models` (its germs, weights, phases, orientations and,
    as the periods, the sides of its box: those of the plane if its germs are coplanar).
    Triangles in the plane; in space, tetrahedra of the cells regularized and remeshed by
    MMG (``executable``, ``workdir``, ``timeout`` as for
    :func:`~morphogen.mesh.polycrystal.polycrystal_mesh`), the triangles of the facets
    bounding the union kept. Each element gets the phase of its cell (``phases``,
    default 1) and its grain (``mesh.cell``: the germ, or the grain of the cells of
    several germs of a seeded tessellation), the index of its crystal orientation
    (``orientations``, one per germ, or per grain); the periods are recorded in
    ``mesh.metadata["periods"]``. ``min_feature`` (default ``size / 4``): the edges of
    the cells shorter than it collapsed first, alike on their translates (0 keeps the
    exact cells, at the price of small elements at their short edges)."""
    from morphogen.mesh.polycrystal import _mesh_polygon
    from morphogen.models.tessellation import Tessellation

    grain_of = None  # the grain of the cell of each germ (the cells of a seeded grain)
    lower = None
    if isinstance(germs, Tessellation):
        micro = germs
        if not micro.domain.periodic:
            raise ValueError("whole cells: a periodic tessellation")
        lengths = np.asarray(micro.domain.lengths, dtype=float)
        planar = np.ptp(np.asarray(micro.germs)[:, 2]) <= 1e-9 * float(np.max(lengths))
        if periods is None:
            periods = np.diag(lengths[:2]) if planar else np.diag(lengths)
        weights = micro.weights if weights is None else weights
        phases = micro.cell_phases if phases is None else phases
        if orientations is None:
            grain_of = np.asarray(micro.cell_grains(), dtype=np.int64)
            orientations = micro.orientations
        germs = np.asarray(micro.germs)
        lower = np.asarray(micro.domain.lower, dtype=float)
        if as_periods(periods).shape[1] == 2:
            if not planar:
                raise ValueError("whole cells: the germs of the tessellation in one plane")
            germs = germs[:, :2]
    if periods is None:
        raise ValueError("whole cells: give the periods of the lattice")
    a = as_periods(periods)
    if a.shape[1] == 3 and a.shape[0] != 3:
        raise ValueError("whole cells: three periods in space (two in the plane)")
    if a.shape[1] == 2 and a.shape[0] != 2:
        raise ValueError("whole cells: two periods in the plane")
    dim = a.shape[1]
    g = np.asarray(germs, dtype=float)
    if g.ndim != 2 or g.shape[1] not in (dim, 3) or not len(g):
        raise ValueError(
            "germs: n x 3 coordinates in space"
            if dim == 3
            else "germs: n x 2 coordinates (or n x 3 in a plane)"
        )
    g = g[:, :dim]
    n = len(g)
    size = float(size)
    if not size > 0:
        raise ValueError("size: must be positive")
    if order not in (1, 2):
        raise ValueError("order: 1 or 2")
    w = np.zeros(n) if weights is None else np.asarray(weights, dtype=float).reshape(n)
    phase_of = np.ones(n, dtype=np.int64) if phases is None else np.asarray(phases).astype(np.int64)
    if phase_of.shape != (n,):
        raise ValueError("phases: one per germ")
    if grain_of is None:
        grain_of = np.arange(n, dtype=np.int64)
    if orientations is not None:
        orientations = np.asarray(orientations, dtype=float).reshape(-1, 3)
        if len(orientations) != int(grain_of.max()) + 1:
            raise ValueError("orientations: one per germ (per grain of a tessellation)")
    if dim == 3:
        return _whole_cells_in_space(
            g,
            a,
            lower=np.zeros(3) if lower is None else lower,
            size=size,
            weights=w,
            phases=phase_of,
            grains=grain_of,
            orientations=orientations,
            order=order,
            min_feature=min_feature,
            executable=executable,
            workdir=workdir,
            timeout=timeout,
        )
    frac = g @ np.linalg.inv(a)
    g = (frac - np.floor(frac)) @ a  # the germs in the cell of the periods
    reduced, _ = reduce_periods(a)
    scale = float(np.linalg.norm(a, axis=1).max())
    tol = 1e-9 * scale
    area = cell_measure(a)

    def covered(loops, positions) -> tuple[float, float]:
        """The area of the cells and the smallest one."""
        areas = [
            _polygon_area(np.array([positions[c] + np.array(s) @ reduced for c, *s in ring]))
            for ring in loops
            if len(ring) >= 3
        ]
        return float(sum(areas)), float(min(areas))

    for reach in (2, 3, 4):
        exact, positions = _whole_cells(g, w, reduced, reach, tol)
        cells_area, _ = covered(exact, positions)
        if abs(cells_area - area) <= 1e-9 * area:
            break
    else:
        raise RuntimeError(f"whole cells: the cells cover {cells_area:.6g}, the lattice {area:.6g}")
    feature = size / 4.0 if min_feature is None else float(min_feature)
    loops = exact
    for attempt in range(3):  # the features removed at half the length where cells fold
        if not feature > 0:
            break
        trial, moved = _collapse(exact, positions, reduced, feature / 2**attempt)
        cells_area, smallest = covered(trial, moved)
        if abs(cells_area - area) <= 1e-9 * area and smallest > 0:
            loops, positions = trial, moved
            break

    def vertex_xy(v) -> np.ndarray:
        c, sx, sy = v
        return positions[c] + np.array([sx, sy]) @ reduced

    nodes: list = []
    index: dict = {}

    def node(key, xy) -> int:
        if key not in index:
            index[key] = len(nodes)
            nodes.append(xy)
        return index[key]

    def edge(v1, v2) -> list[int]:
        """The nodes inside an edge, from v1 to v2: subdivided once for its translates."""
        (c1, *s1), (c2, *s2) = v1, v2
        d = (s2[0] - s1[0], s2[1] - s1[1])
        forward = c1 < c2 or (c1 == c2 and d > (0, 0))
        if forward:
            key, t = (c1, c2, d), s1
        else:
            key, t = (c2, c1, (-d[0], -d[1])), s2
        p1 = positions[key[0]]
        p2 = positions[key[1]] + np.array(key[2]) @ reduced
        m = max(1, math.ceil(float(np.linalg.norm(p2 - p1)) / size - 1e-9))
        offset = np.array(t) @ reduced
        inner = [
            node(("e", key, j, tuple(t)), p1 + (p2 - p1) * (j / m) + offset) for j in range(1, m)
        ]
        return inner if forward else inner[::-1]

    elements, element_cell = [], []
    for b, ring in enumerate(loops):
        if len(ring) < 3:  # a germ hidden by the weights of its neighbours: no cell
            continue
        loop = []
        for i, v in enumerate(ring):
            loop.append(node(("v", *v), vertex_xy(v)))
            loop.extend(edge(v, ring[(i + 1) % len(ring)]))
        xy = np.array([nodes[k] for k in loop])
        lifted, tri = _mesh_polygon(np.column_stack([xy, np.zeros(len(xy))]), size)
        ids = np.concatenate([np.asarray(loop, dtype=np.int64),
                              np.arange(len(nodes), len(nodes) + len(lifted))])  # fmt: skip
        nodes.extend(lifted[:, :2])
        elements.append(ids[tri])
        element_cell.append(np.full(len(tri), b))
    xy = np.asarray(nodes, dtype=float)
    tri = np.concatenate(elements)
    cell = np.concatenate(element_cell)
    mesh = TriMesh(
        nodes=xy,
        elements=tri,
        phase=phase_of[cell],
        lower=xy.min(axis=0),
        upper=xy.max(axis=0),
        periodic=False,
        metadata={
            "mesher": "whole cells of a periodic power diagram",
            "periods": a.tolist(),
            "whole": True,
            "size": size,
            "min_feature": feature,
            "n_cells": int(sum(len(r) >= 3 for r in loops)),
        },
        cell=grain_of[cell],
        orientations=orientations,
    )
    if order == 2:
        mesh = mesh.quadratic()
    links = mesh_links(mesh)
    boundary = np.unique(free_edges(mesh.elements))
    linked = np.zeros(mesh.n_nodes, dtype=bool)
    linked[links.slave] = linked[links.master] = True
    if not linked[boundary].all():
        raise RuntimeError("whole cells: nodes of the boundary without an image")
    mesh.metadata["links"] = len(links)
    return mesh


def _whole_cells_in_space(
    g: np.ndarray,
    a: np.ndarray,
    *,
    lower: np.ndarray,
    size: float,
    weights: np.ndarray,
    phases: np.ndarray,
    grains: np.ndarray,
    orientations,
    order: int,
    min_feature: float | None,
    executable,
    workdir,
    timeout,
):
    """The tetrahedra of the whole cells of germs repeated by a lattice of space (see
    :func:`whole_cell_mesh`): the exact cells (:func:`~morphogen.mesh.polyhedra.periodic_cells`),
    their short edges contracted alike on their translates, the cones of their facets
    remeshed by MMG with the triangles of the facets bounding their union kept."""
    import time

    from morphogen.mesh.polycrystal import mesh_cells
    from morphogen.mesh.polyhedra import periodic_cells
    from morphogen.mesh.regularize import regularize
    from morphogen.mesh.tetra import TetMesh

    t0 = time.perf_counter()
    volume = cell_measure(a)
    cx = periodic_cells(g, weights, lower, periods=a)
    filled = float(cx.piece_volumes().sum())
    if abs(filled - volume) > 1e-9 * volume:
        raise RuntimeError(f"whole cells: the cells fill {filled:.9g}, the lattice {volume:.9g}")
    n_cells = cx.n_pieces
    feature = size / 4.0 if min_feature is None else float(min_feature)
    exact = feature == 0.0  # the exact facets, given to MMG as planes with their ridges
    seeded = not np.array_equal(grains, np.arange(len(grains)))
    by_cell = seeded and exact  # MMG does not end with merged grains of exact facets
    if seeded and not by_cell:
        cx = cx.merged(grains)
    if feature > 0:
        cx = regularize(cx, feature)
    t_cells = time.perf_counter() - t0
    hausd = 1e-6 * size if exact else size / 20.0
    sizing = ["-hmax", f"{size:.10g}", "-hmin", f"{size / 10.0:.10g}", "-hausd", f"{hausd:.10g}"]
    sizing += ["-hgrad", "2", "-v", "-1"]
    nodes, elements, refs, t_mmg = mesh_cells(
        cx,
        size=size,
        sizing=sizing,
        periodic=True,
        exact=exact,
        executable=executable,
        workdir=workdir,
        timeout=timeout,
    )
    cell = refs - 1  # the grain (the germ, but for the grains of seeds)
    if by_cell:
        cell = grains[cell]
    grain_phase = np.ones(int(grains.max()) + 1, dtype=np.int64)
    grain_phase[grains] = phases
    used, inverse = np.unique(elements, return_inverse=True)
    xyz = nodes[used]
    mesh = TetMesh(
        nodes=xyz,
        elements=inverse.reshape(elements.shape),
        phase=grain_phase[cell],
        lower=xyz.min(axis=0),
        upper=xyz.max(axis=0),
        periodic=False,
        cell=cell,
        orientations=orientations,
        metadata={
            "mesher": "whole cells of a periodic power diagram (mmg3d)",
            "periods": a.tolist(),
            "whole": True,
            "size": size,
            "min_feature": feature,
            "exact_facets": exact,
            "contracted_edges": int(cx.metadata.get("contracted_edges", 0)),
            "n_cells": int(n_cells),
            "time_cells_s": round(t_cells, 3),
            "time_mmg_s": round(t_mmg, 3),
        },
    )
    if order == 2:
        mesh = mesh.quadratic()
    links = mesh_links(mesh)
    boundary = boundary_nodes(mesh)
    linked = np.zeros(mesh.n_nodes, dtype=bool)
    linked[links.slave] = linked[links.master] = True
    if not linked[boundary].all():
        raise RuntimeError("whole cells: nodes of the boundary without an image")
    filled = float(mesh.volumes().sum())
    if abs(filled - volume) > 1e-6 * volume:
        raise RuntimeError(f"whole cells: the mesh fills {filled:.9g}, the lattice {volume:.9g}")
    mesh.metadata["links"] = len(links)
    log.info("whole cells: %d tetrahedra, %d nodes, %d links", mesh.n_elements, mesh.n_nodes,
             len(links))  # fmt: skip
    return mesh


def random_germs(n: int, periods, *, seed=None) -> np.ndarray:
    """``n`` germs uniformly distributed in the cell of a lattice (a Poisson process
    conditioned on its number of points)."""
    a = as_periods(periods)
    rng = np.random.default_rng(seed)
    return rng.random((int(n), a.shape[0])) @ a
