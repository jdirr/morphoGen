"""Tetrahedral meshes of the two phases of an implicit structure without MMG, by isosurface
stuffing (Labelle and Shewchuk 2007; as Aebersold, Bräunlich and Fuge 2026 mesh their
solids): a lattice of tetrahedra, the vertices near the surface moved onto it, then each
tetrahedron cut by fixed stencils.

**The lattice.** The body-centred cubic lattice of cubes of side ``h`` (``size``, adjusted
to divide the box): its vertices the corners (black) and the centres (red) of the cubes,
its tetrahedra those of two adjacent centres and an edge of the face between them (all
their dihedral angles 60 or 90 degrees). Their edges between two centres or two corners are
long (black, ``h``), the others short (red, ``√3 h/2``); each of their faces has one long
edge. On the faces of the box, where the neighbouring centre is missing, the halves of these
tetrahedra end at the centre of the face: the box is filled exactly, its faces made of the
triangles of the corners and of the centres of the faces of the cubes, alike on opposite
faces.

**Warping.** Along every edge whose ends lie on opposite sides of the surface, the root of
the function (``φ`` of phase 1, negative inside), by the Illinois method. A cut point
nearer an end than ``α`` of the length of its edge violates that end. The vertices are
taken one after the other: one violated by a cut point still there moves to the nearest of
them, onto the surface, and the cut points of all its edges go (so that no cut point is
left on an edge of a warped vertex, as the proof of the bounds assumes). The thresholds are
those of the paper's Table 1 that bound the smallest angle: ``α_long = 0.24999``,
``α_short = 0.41189`` for one phase (``sides="single"``: dihedral angles between 9.3171 and
161.6432 degrees), ``0.22383`` and ``0.39700`` for both (``"double"``: between 7.6872 and
168.0481 degrees, the tetrahedra with four warped vertices included, which then mesh
either side). The vertices of the faces of the box move within their faces only, those of
its edges along them, and its corners do not move: the box keeps its shape. When the cut
points that violate one lie off its faces, they are held back to ``α`` of their edges from
it instead (the surface moves by less than that, along the edge): left where they are, they
would lie in the part of the edge that the proof of the bounds excludes, and slivers would
follow. In a periodic box, the images of a vertex on the faces are decided together (all
warped within their faces, or none), so that the opposite faces still match.

**Stencils.** A tetrahedron whose vertices are all on one side (or on the surface) is kept
whole for that side; one whose four vertices are on the surface goes to the side of its
centre (with one phase, dropped if its angles break the bounds, as the paper allows). One
cut by the surface is split into the part of each side: a tetrahedron, a pyramid or a prism,
made of the vertices of that side, those on the surface and the cut points. The
quadrilaterals on the faces of the lattice are split by the paper's rules: when the long
edge of the face is cut, along the diagonal from its cut point; when it is whole, by its
parity rule (with ``a``, ``b`` the ends of the long edge and ``c``, ``d`` the cut points
across from them, ``ac`` when ``a`` exceeds ``c`` in an odd number of coordinates for a
black edge, an even one for a red edge, else ``bd``): every rule reads the geometry of the
face only, so the two tetrahedra about it, and the opposite faces of a periodic box, split
it alike. A prism's quadrilateral on the surface then takes the one diagonal that its other
two allow (both phases agree on it), and the prism and the pyramid split as their diagonals
say: these are the paper's stencils, and the angles of the elements off the faces of the box
keep its bounds (checked on planes, spheres, slabs, gyroids and rings). The halves of
tetrahedra on the faces of the box, which the paper does not have, split their other
quadrilaterals from their least vertex (Dompierre et al. 1999), ranked by keys that the
periodic images share, and a prism whose diagonals turn all the same way around it gets a
vertex at its centre: their angles are not bounded, and :func:`dihedral_angles` measures
them.
"""

from __future__ import annotations

import time

import numpy as np

from morphogen.mesh.tetra import TET_EDGES, TetMesh

#: The thresholds of the warping on the long and short edges for one side of the surface or
#: both (Labelle and Shewchuk 2007, Table 1: those that bound the smallest angle, "safe")
ALPHAS = {"single": (0.24999, 0.41189), "double": (0.22383, 0.39700)}
#: The bounds of the dihedral angles (degrees) that they guarantee off the faces of the box
BOUNDS = {"single": (9.3171, 161.6432), "double": (7.6872, 168.0481)}


def _lattice(lower, lengths, counts):
    """The vertices of the lattice (corners, centres, centres of the faces of the box), its
    tetrahedra and the lattice indices of the vertices (in units of half a cube)."""
    nx, ny, nz = counts
    h = lengths / np.asarray(counts, dtype=float)
    corners = np.stack(np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), np.arange(nz + 1),
                                   indexing="ij"), axis=-1).reshape(-1, 3) * 2  # fmt: skip
    centres = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"),
                       axis=-1).reshape(-1, 3) * 2 + 1  # fmt: skip

    def corner(i, j, k):
        return (i * (ny + 1) + j) * (nz + 1) + k

    n_corners = len(corners)

    def centre(i, j, k):
        return n_corners + (i * ny + j) * nz + k

    faces, tets = [], []
    n_lattice = n_corners + len(centres)
    for a in range(3):
        b, c = [d for d in range(3) if d != a]
        na, nb, nc = counts[a], counts[b], counts[c]
        ia, ub, vc = np.meshgrid(np.arange(na + 1), np.arange(nb), np.arange(nc), indexing="ij")
        ia, ub, vc = ia.ravel(), ub.ravel(), vc.ravel()

        def at(index_a, index_b, index_c, fn, a=a, b=b, c=c):
            idx = [None, None, None]
            idx[a], idx[b], idx[c] = index_a, index_b, index_c
            return fn(*idx)

        quad = [at(ia, ub, vc, corner), at(ia, ub + 1, vc, corner),
                at(ia, ub + 1, vc + 1, corner), at(ia, ub, vc + 1, corner)]  # fmt: skip
        below = np.where(ia > 0, at(np.maximum(ia - 1, 0), ub, vc, centre), -1)
        above = np.where(ia < na, at(np.minimum(ia, na - 1), ub, vc, centre), -1)
        # the centres of the faces of the box: new vertices
        boundary = (ia == 0) | (ia == na)
        count = int(boundary.sum())
        middle = np.full(len(ia), -1)
        middle[boundary] = n_lattice + np.arange(count)
        n_lattice += count
        index = np.zeros((count, 3), dtype=np.int64)
        index[:, a] = 2 * ia[boundary]
        index[:, b] = 2 * ub[boundary] + 1
        index[:, c] = 2 * vc[boundary] + 1
        faces.append(index)
        for e in range(4):
            p, q = quad[e], quad[(e + 1) % 4]
            inner = ~boundary
            tets.append(np.stack([below[inner], above[inner], p[inner], q[inner]], axis=1))
            low = ia == 0
            tets.append(np.stack([above[low], middle[low], p[low], q[low]], axis=1))
            high = ia == na
            tets.append(np.stack([below[high], middle[high], p[high], q[high]], axis=1))
    index = np.concatenate([corners, centres, *faces])
    points = lower + index * (0.5 * h)
    return points, np.concatenate(tets), index


def _roots(function, a, b, fa, fb, iterations: int):
    """The roots of the function on the segments ``[a, b]`` (values of opposite signs at
    their ends) by the Illinois method: their parameters along the segments."""
    t0, t1 = np.zeros(len(a)), np.ones(len(a))
    f0, f1 = fa.copy(), fb.copy()
    t = np.full(len(a), 0.5)
    for _ in range(iterations):
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(f1 != f0, t1 - f1 * (t1 - t0) / (f1 - f0), 0.5 * (t0 + t1))
        t = np.clip(np.nan_to_num(t, nan=0.5), 1e-12, 1.0 - 1e-12)
        ft = function(a + t[:, None] * (b - a))
        same = np.sign(ft) == np.sign(f1)
        # the new point replaces the end of its sign; the end kept has its value halved
        t0, f0 = np.where(same, t0, t1), np.where(same, 0.5 * f0, f1)
        t1, f1 = t, ft
    return t


class _Stencils:
    """The stencils of the cut tetrahedra (see the module): the lattice ``index`` of the
    vertices (half cubes: corners even, centres odd, centres of the faces of the box mixed),
    their periodic ``keys``, the ``cut`` points of the edges (sorted pairs of vertices), and
    the ``nodes`` (the vertices at the centres of prisms appended)."""

    def __init__(self, index, keys, cut, nodes):
        self.index = index
        self.keys = keys
        self.cut = cut
        self.nodes = nodes
        self.extra: list = []
        self.steiner = 0
        self.conflicts = 0
        self._surface: dict = {}

    def c(self, u, v):
        return self.cut[(u, v) if u < v else (v, u)]

    def _lattice_face(self, a, b, w) -> bool:
        """Whether a face is one of the body-centred lattice (no centre of a face of the box
        among its vertices: the parities of their indices all alike)."""
        for x in (a, b, w):
            odd = self.index[x] % 2
            if odd.min() != odd.max():
                return False
        return True

    def diagonal(self, a, b, w):
        """The diagonal of the quadrilateral ``a, b, cut(b, w), cut(a, w)`` of the face
        ``a, b, w`` (``a``, ``b`` on one side, ``w`` on the other)."""
        c, d = self.c(b, w), self.c(a, w)
        index = self.index
        if self._lattice_face(a, b, w):
            if np.count_nonzero(index[a] != index[b]) == 1:  # the long edge ab, whole
                axis = int(np.flatnonzero(index[a] != index[b])[0])
                count = int(index[b, axis] < index[a, axis])
                count += int(np.count_nonzero(np.delete(index[w] < index[a], axis)))
                black = int(index[a, 0]) % 2 == 0
                take_ac = (count % 2 == 1) if black else (count % 2 == 0)
                return (a, c) if take_ac else (b, d)
            if np.count_nonzero(index[a] != index[w]) == 1:  # the long edge aw, cut at d
                return (b, d)
            return (a, c)  # the long edge bw, cut at c
        k = self.keys
        return (a, c) if min(k[a], k[c]) < min(k[b], k[d]) else (b, d)

    def key_diagonal(self, quad):
        """The diagonal of a quadrilateral (a cycle) from its least vertex."""
        q0, q1, q2, q3 = quad
        k = self.keys
        return (q0, q2) if min(k[q0], k[q2]) < min(k[q1], k[q3]) else (q1, q3)

    @staticmethod
    def _turns(ends_a, ends_b, diagonals):
        """The way each diagonal turns about the prism (``F``: from ``a_i`` to ``b_(i+1)``,
        ``B``: from ``a_(i+1)`` to ``b_i``), the quadrilateral ``i`` between its edges ``i``
        and ``i + 1``."""
        out = []
        for i in range(3):
            j = (i + 1) % 3
            pair = set(diagonals[i])
            if pair == {ends_a[i], ends_b[j]}:
                out.append("F")
            elif pair == {ends_a[j], ends_b[i]}:
                out.append("B")
            else:
                raise RuntimeError("stuffing: a diagonal that is not one of its quadrilateral")
        return out

    def prism(self, ends_a, ends_b, diagonals):
        """The tetrahedra of a prism (``ends_a[i]`` to ``ends_b[i]`` its edges) whose three
        quadrilaterals take the given diagonals; a vertex at its centre when they all turn
        the same way."""
        turns = self._turns(ends_a, ends_b, diagonals)
        if turns[0] == turns[1] == turns[2]:
            return self._centred(ends_a, ends_b, diagonals)
        for j in range(3):
            if turns[j - 1] == "B" and turns[j] == "F":  # a_j ends two diagonals
                a, b = ends_a, ends_b
                j1, j2 = (j + 1) % 3, (j + 2) % 3
                out = [(a[j], b[0], b[1], b[2])]
                if turns[j1] == "F":  # the diagonal a_(j+1) - b_(j+2)
                    out += [(a[j], a[j1], a[j2], b[j2]), (a[j], a[j1], b[j2], b[j1])]
                else:  # the diagonal a_(j+2) - b_(j+1)
                    out += [(a[j], a[j1], a[j2], b[j1]), (a[j], a[j2], b[j2], b[j1])]
                return out
        return self.prism(ends_b, ends_a, diagonals)  # b_j ends two: the prism turned over

    def _centred(self, ends_a, ends_b, diagonals):
        """A prism split from a vertex at its centre (its diagonals as given)."""
        centre = len(self.nodes) + len(self.extra)
        six = list(ends_a) + list(ends_b)
        position = np.mean([self.nodes[v] if v < len(self.nodes)
                            else self.extra[v - len(self.nodes)] for v in six], axis=0)  # fmt: skip
        self.extra.append(position)
        self.steiner += 1
        out = [(centre, *ends_a), (centre, *ends_b)]
        for i in range(3):
            j = (i + 1) % 3
            quad = {ends_a[i], ends_a[j], ends_b[j], ends_b[i]}
            x, y = diagonals[i]
            for other in quad - {x, y}:
                out.append((centre, x, y, other))
        return out

    def part(self, vertices, signs, side):
        """The tetrahedra of the part of a cut tetrahedron on ``side`` (-1 or 1)."""
        p = [v for v, s in zip(vertices, signs, strict=True) if s == side]
        z = [v for v, s in zip(vertices, signs, strict=True) if s == 0]
        q = [v for v, s in zip(vertices, signs, strict=True) if s == -side]
        if not p:
            return []
        if not q:
            return [tuple(vertices)]
        c = self.c
        if len(p) == 1:
            if len(q) == 3:
                return [(p[0], c(p[0], q[0]), c(p[0], q[1]), c(p[0], q[2]))]
            if len(q) == 2:
                return [(p[0], z[0], c(p[0], q[0]), c(p[0], q[1]))]
            return [(p[0], z[0], z[1], c(p[0], q[0]))]
        if len(p) == 2 and len(q) == 1:  # a pyramid on the face (p0, p1, q0)
            a, b, w = p[0], p[1], q[0]
            base = (a, b, c(b, w), c(a, w))
            x, y = self.diagonal(a, b, w)
            others = [v for v in base if v not in (x, y)]
            return [(z[0], x, y, others[0]), (z[0], x, y, others[1])]
        if len(p) == 3:  # a prism on the face of p, its quadrilaterals on the lattice
            ends_b = tuple(c(v, q[0]) for v in p)
            diagonals = [self.diagonal(p[i], p[(i + 1) % 3], q[0]) for i in range(3)]
            return self.prism(tuple(p), ends_b, diagonals)
        # two on each side: the quadrilateral on the surface takes the diagonal that both
        # prisms allow
        a, b = p
        w1, w2 = q
        ends_a = (a, c(a, w1), c(a, w2))
        ends_b = (b, c(b, w1), c(b, w2))
        inner, outer = ((a, b), (w1, w2)) if side == -1 else ((w1, w2), (a, b))
        surface = self.surface_diagonal(inner, outer)
        diagonals = [self.diagonal(a, b, w1), surface, self.diagonal(a, b, w2)]
        return self.prism(ends_a, ends_b, diagonals)

    def _forced(self, a, b, w1, w2):
        """The diagonal of the quadrilateral on the surface that the prism of ``a``, ``b``
        (on one side; ``w1``, ``w2`` on the other) needs, or None if both do."""
        c = self.c
        ends_a = (a, c(a, w1), c(a, w2))
        ends_b = (b, c(b, w1), c(b, w2))
        first, last = self.diagonal(a, b, w1), self.diagonal(a, b, w2)
        options = [(c(a, w1), c(b, w2)), (c(a, w2), c(b, w1))]
        good = [o for o in options
                if len(set(self._turns(ends_a, ends_b, [first, o, last]))) > 1]  # fmt: skip
        return good[0] if len(good) == 1 else None

    def surface_diagonal(self, inner, outer):
        """The diagonal of the quadrilateral on the surface of a tetrahedron cut two and
        two (``inner`` the two vertices of phase 1, ``outer`` the other two), the same for
        the prisms of both sides: the one the prism of phase 1 needs, else the one the other
        needs, else from its least vertex. When each needs another, the prism of phase 0
        gets a vertex at its centre."""
        (a, b), (w1, w2) = inner, outer
        c = self.c
        quad = (c(a, w1), c(b, w1), c(b, w2), c(a, w2))
        key = frozenset(quad)
        if key not in self._surface:
            mine, theirs = self._forced(a, b, w1, w2), self._forced(w1, w2, a, b)
            if mine is not None and theirs is not None and set(mine) != set(theirs):
                self.conflicts += 1
            choice = mine or theirs or self.key_diagonal(quad)
            self._surface[key] = choice
        return self._surface[key]


def _warped(points, sign, cu, cv, t, alpha, mask, group):
    """The sequential warping of the module: the vertices moved and the parameters of the
    cut points held back changed, in place; the cut points left (a mask), the vertices
    warped and the number of cut points held back. The periodic images of a vertex (one
    ``group``) are decided together."""
    length = np.linalg.norm(points[cv] - points[cu], axis=1)
    vertex, distance, which, allowed = [], [], [], []
    for end, other, d in ((cu, cv, t * length), (cv, cu, (1.0 - t) * length)):
        pick = np.flatnonzero(d < alpha * length)
        vertex.append(end[pick])
        distance.append(d[pick])
        which.append(pick)
        allowed.append((mask[end[pick]] & ~mask[other[pick]]) == 0)  # stays on its planes
    vertex, distance, which, allowed = (np.concatenate(x)
                                        for x in (vertex, distance, which, allowed))  # fmt: skip
    alive = np.ones(len(cu), dtype=bool)
    moved, held = [], 0
    if not len(vertex):
        return alive, np.zeros(0, dtype=np.int64), 0
    order = np.lexsort((distance, ~allowed, vertex))  # by vertex, allowed and nearest first
    vertex, which, allowed = vertex[order], which[order], allowed[order]
    starts = np.flatnonzero(np.r_[True, vertex[1:] != vertex[:-1]])
    stops = np.r_[starts[1:], len(vertex)]
    span = {int(vertex[a]): (int(a), int(b)) for a, b in zip(starts, stops, strict=True)}
    # the cut points on the edges of each vertex
    ends = np.concatenate([cu, cv])
    cuts_of = np.concatenate([np.arange(len(cu)), np.arange(len(cu))])
    by_end = np.argsort(ends, kind="stable")
    ends_sorted = ends[by_end]
    # the images of each group of the vertices violated
    members = np.flatnonzero(np.isin(group, group[vertex[starts]]))
    members = members[np.lexsort((members, group[members]))]
    breaks = np.flatnonzero(np.r_[True, group[members][1:] != group[members][:-1]])
    for first, last in zip(breaks, np.r_[breaks[1:], len(members)], strict=True):
        images = members[first:last].tolist()
        live = {}
        for q in images:
            if q in span:
                lo, hi = span[q]
                keep = alive[which[lo:hi]]
                if keep.any():
                    live[q] = (which[lo:hi][keep], allowed[lo:hi][keep])
        if not live:  # their violators went with vertices warped before them
            continue
        if len(live) == len(images) and all(bool(f[0]) for _, f in live.values()):
            for q in images:  # warped to their nearest cut point within their faces
                k = int(live[q][0][0])
                points[q] = points[cu[k]] + t[k] * (points[cv[k]] - points[cu[k]])
                sign[q] = 0.0
                moved.append(q)
                lo, hi = np.searchsorted(ends_sorted, [q, q + 1])
                alive[cuts_of[by_end[lo:hi]]] = False
        else:  # on the faces of the box, violated off them: the cut points held back
            for q, (ks, _) in live.items():
                for k in ks.tolist():
                    t[k] = alpha[k] if cu[k] == q else 1.0 - alpha[k]
                    held += 1
    return alive, np.asarray(moved, dtype=np.int64), held


def stuffed_mesh(micro, *, size: float, phases="all", order: int = 1, sides: str | None = None,
                 alpha_long: float | None = None, alpha_short: float | None = None,
                 iterations: int = 30) -> TetMesh:  # fmt: skip
    """The conforming mesh of the two phases of ``micro`` by isosurface stuffing (see the
    module): cubes of about ``size``; both phases (``"all"``) or one (``[1]``, ``[0]``);
    4-node elements, or 10-node ones whose nodes on the surface lie on it (``order=2``,
    :func:`~morphogen.mesh.curved.curved_mesh`); the thresholds of the warping for one side
    of the surface or both (``sides``: ``"single"`` or ``"double"``, by default as many as
    the phases meshed; :data:`ALPHAS`, which the thresholds given replace); the iterations of
    the roots. Needs the function of phase 1 at any point
    (:meth:`~morphogen.models.base.Microstructure.level_set_at`)."""
    start = time.perf_counter()
    if order not in (1, 2):
        raise ValueError("order: 1 or 2")
    if phases == "all":
        wanted = (0, 1)
    else:
        wanted = tuple(sorted({int(p) for p in phases}))
        if not wanted or not set(wanted) <= {0, 1}:
            raise ValueError("phases: 'all', or among 0 and 1")
    sides = sides or ("double" if len(wanted) == 2 else "single")
    if sides not in ALPHAS:
        raise ValueError("sides: 'single' or 'double'")
    alpha_long = ALPHAS[sides][0] if alpha_long is None else float(alpha_long)
    alpha_short = ALPHAS[sides][1] if alpha_short is None else float(alpha_short)
    if micro.implicit_phases() != [0, 1]:
        raise ValueError("isosurface stuffing meshes two phases (phase 1 and the rest)")
    domain = micro.domain
    lower = np.asarray(domain.lower, dtype=float)
    lengths = np.asarray(domain.lengths, dtype=float)
    counts = tuple(max(2, round(float(n))) for n in lengths / float(size))
    h = lengths / np.asarray(counts, dtype=float)
    reach = 2.0 * float(h.max())

    def function(points):
        return np.asarray(micro.level_set_at(points, reach), dtype=float)

    points, background, index = _lattice(lower, lengths, counts)
    values = function(points)
    # the planes of the box each vertex lies on (bits x0, x1, y0, y1, z0, z1)
    top = 2 * np.asarray(counts)
    mask = np.zeros(len(points), dtype=np.int64)
    for d in range(3):
        mask |= (index[:, d] == 0).astype(np.int64) << (2 * d)
        mask |= (index[:, d] == top[d]).astype(np.int64) << (2 * d + 1)
    # the periodic keys: the indices of the vertices wrapped onto the lower faces
    wrapped = np.where(index == top, 0, index)
    m = int(top.max()) + 1
    _, key = np.unique(wrapped @ np.array([m * m, m, 1]), return_inverse=True)
    key = key.ravel()

    edges = background[:, TET_EDGES].reshape(-1, 2)
    edges.sort(axis=1)
    edges = np.unique(edges, axis=0)
    u, v = edges[:, 0], edges[:, 1]
    long = np.count_nonzero(index[u] != index[v], axis=1) == 1
    sign = np.sign(values)
    crossing = sign[u] * sign[v] < 0
    cu, cv = u[crossing], v[crossing]
    t = _roots(function, points[cu], points[cv], values[cu], values[cv], iterations)
    alpha = np.where(long[crossing], alpha_long, alpha_short)
    points = points.copy()
    group = key if domain.periodic else np.arange(len(points))
    alive, moved, held = _warped(points, sign, cu, cv, t, alpha, mask, group)
    cu, cv, t = cu[alive], cv[alive], t[alive]  # their ends were not warped
    cuts = points[cu] + t[:, None] * (points[cv] - points[cu])
    n_lattice = len(points)
    cut_ids = n_lattice + np.arange(len(cuts))
    cut = dict(zip(zip(cu.tolist(), cv.tolist(), strict=True), cut_ids.tolist(), strict=True))
    # the keys of the cut points: those of their edges, which the periodic images share
    pair = np.sort(np.stack([key[cu], key[cv]], axis=1), axis=1)
    _, edge_key = np.unique(pair, axis=0, return_inverse=True)
    keys = np.concatenate([key, key.max() + 1 + edge_key.ravel()])
    nodes = np.concatenate([points, cuts])

    s = sign[background]
    whole_in = np.all(s <= 0, axis=1) & np.any(s < 0, axis=1)
    whole_out = np.all(s >= 0, axis=1) & np.any(s > 0, axis=1)
    flat = np.flatnonzero(np.all(s == 0, axis=1))  # four on the surface: by their centre
    dropped = 0
    if flat.size:
        centre_in = function(nodes[background[flat]].mean(axis=1)) < 0.0
        if sides == "single":  # with one side, those that break the bounds are dropped
            x = nodes[background[flat]]
            angles = _angles(x)
            low, high = BOUNDS["single"]
            poor = (angles.min(axis=1) < low) | (angles.max(axis=1) > high)
            dropped = int(poor.sum())
            keep = ~poor
            flat, centre_in = flat[keep], centre_in[keep]
        whole_in[flat[centre_in]] = True
        whole_out[flat[~centre_in]] = True
    elements, phase = [], []
    for ph, whole in ((1, whole_in), (0, whole_out)):
        if ph in wanted:
            elements.append(background[whole])
            phase.append(np.full(int(whole.sum()), ph))
    split = np.flatnonzero(~(whole_in | whole_out) & np.any(s < 0, axis=1) & np.any(s > 0, axis=1))
    stencils = _Stencils(index, keys, cut, nodes)
    pieces, piece_phase = [], []
    for e in split:
        verts = background[e].tolist()
        signs = s[e].astype(int).tolist()
        for ph, side in ((1, -1), (0, 1)):
            if ph not in wanted:
                continue
            part = stencils.part(verts, signs, side)
            pieces += part
            piece_phase += [ph] * len(part)
    if pieces:
        elements.append(np.asarray(pieces, dtype=np.int64))
        phase.append(np.asarray(piece_phase, dtype=np.int64))
    if stencils.extra:
        nodes = np.concatenate([nodes, np.asarray(stencils.extra)])
    elements = np.concatenate(elements)
    phase = np.concatenate(phase)
    a, b, c, d = (nodes[elements[:, i]] for i in range(4))
    volume = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) / 6.0
    flip = volume < 0
    elements[flip] = elements[flip][:, [0, 2, 1, 3]]
    flat_elements = int(np.count_nonzero(np.abs(volume) <= 1e-12 * float(np.prod(h))))
    used, inverse = np.unique(elements, return_inverse=True)
    mesh = TetMesh(
        nodes[used], inverse.reshape(elements.shape), phase, lower, lower + lengths,
        periodic=bool(domain.periodic),
        metadata={
            "mesher": "isosurface stuffing", "size": float(size), "cubes": list(counts),
            "phases": list(wanted), "sides": sides, "alpha": [alpha_long, alpha_short],
            "warped": len(moved), "held_back": held, "cut_points": len(cuts),
            "flat_elements": flat_elements,
            "four_on_surface_dropped": dropped, "centred_prisms": stencils.steiner,
            "surface_conflicts": stencils.conflicts,
            "seconds": round(time.perf_counter() - start, 3),
        },
    )  # fmt: skip
    if order == 2:
        from morphogen.mesh.curved import curved_mesh

        mesh = curved_mesh(mesh, micro)
    return mesh


def _angles(x) -> np.ndarray:
    """The six dihedral angles (degrees) of tetrahedra given by their corners (rows of four
    points)."""
    faces = ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1))  # opposite vertex 0, 1, 2, 3
    a, b, c, d = (x[:, i] for i in range(4))
    if np.any(np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) < 0):
        x = x.copy()
        neg = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) < 0
        x[neg] = x[neg][:, [0, 2, 1, 3]]
    normals = []
    for f in faces:
        p, q, r = (x[:, i] for i in f)
        n = np.cross(q - p, r - p)
        normals.append(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300))
    out = []
    for i, j in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
        cos = -np.einsum("ij,ij->i", normals[i], normals[j])
        out.append(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
    return np.stack(out, axis=1)


def dihedral_angles(mesh: TetMesh) -> np.ndarray:
    """The six dihedral angles of each element (degrees; rows of elements)."""
    return _angles(mesh.nodes[mesh.elements[:, :4]])


__all__ = ["ALPHAS", "BOUNDS", "dihedral_angles", "stuffed_mesh"]
