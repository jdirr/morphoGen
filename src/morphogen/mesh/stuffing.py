"""Tetrahedral meshes of the two phases of an implicit structure without MMG, by isosurface
stuffing (Labelle and Shewchuk 2007; as Aebersold, Bräunlich and Fuge 2026 mesh their
solids): a lattice of tetrahedra, the vertices near the surface moved onto it, then each
tetrahedron cut by fixed stencils.

**The lattice.** The body-centred cubic lattice of cubes of side ``h`` (``size``, adjusted
to divide the box): its vertices the corners and the centres of the cubes, its tetrahedra
those of two adjacent centres and an edge of the face between them (all their dihedral
angles 60 or 90 degrees). On the faces of the box, where the neighbouring centre is
missing, the halves of these tetrahedra end at the centre of the face: the box is filled
exactly, its faces made of the triangles of the corners and of the centres of the faces of
the cubes. The edges between two centres or two corners are long (``h``), the others short.

**Warping.** Along every edge whose ends lie on opposite sides of the surface, the root of
the function (``φ`` of phase 1, negative inside), by the Illinois method. A cut point
nearer an end than ``α`` of the length of the edge (``alpha_long = 0.24999`` for the long
edges, ``alpha_short = 0.41189`` for the short ones, the values of the paper) violates that
end; each violated vertex moves to the nearest cut point that violates it and lies on the
surface from then on (the cut points of its other edges dropped). The vertices of the faces
of the box move within their faces only, those of its edges along them, and its corners do
not move: the box keeps its shape.

**Stencils.** A tetrahedron whose vertices are all on one side (or on the surface) is kept
whole for that phase. One cut by the surface is split into the part of each side: a
tetrahedron, a pyramid or a prism, made of the vertices of that side, those on the surface
and the cut points. The quadrilaterals of the pyramids and the prisms are split along the
diagonal from their least vertex, and a prism from its least vertex (Dompierre et al.
1999), the vertices ranked by keys that the periodic images share: a quadrilateral of the
faces between two tetrahedra, or of the surface between the two phases, is split alike from
both sides, and so are the faces of a periodic box: the mesh is conforming, the faces of
the box match. The paper's own choice of diagonals, by the parity of the lattice, bounds the
dihedral angles between 10.7 and 164.8 degrees; this one does not, and the angles it gives
are measured (:func:`dihedral_angles`).
"""

from __future__ import annotations

import time

import numpy as np

from morphogen.mesh.tetra import TET_EDGES, TetMesh

#: The thresholds of the warping on the long and short edges (Labelle and Shewchuk 2007)
ALPHA_LONG = 0.24999
ALPHA_SHORT = 0.41189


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


def _prism(bottom, top, key):
    """The three tetrahedra of a prism (``bottom`` and ``top`` triangles, ``bottom[i]`` to
    ``top[i]`` its edges), its faces split from their least vertices (``key``)."""
    six = list(bottom) + list(top)
    least = min(range(6), key=lambda i: key[six[i]])
    if least >= 3:  # the least vertex at the bottom
        bottom, top = top, bottom
        least -= 3
    a, b, c = (bottom[(least + i) % 3] for i in range(3))
    a2, b2, c2 = (top[(least + i) % 3] for i in range(3))
    out = [(a, a2, b2, c2)]
    if min(key[b], key[c2]) < min(key[c], key[b2]):  # the diagonal b - c'
        out += [(a, b, c, c2), (a, b, c2, b2)]
    else:  # the diagonal c - b'
        out += [(a, b, c, b2), (a, c, c2, b2)]
    return out


def _pyramid(apex, base, key):
    """The two tetrahedra of a pyramid, its base (a cycle of four) split from its least
    vertex."""
    q0, q1, q2, q3 = base
    if min(key[q0], key[q2]) < min(key[q1], key[q3]):
        return [(apex, q0, q1, q2), (apex, q0, q2, q3)]
    return [(apex, q1, q2, q3), (apex, q1, q3, q0)]


def _part(vertices, signs, cut, side, key):
    """The tetrahedra of the part of a tetrahedron on ``side`` (-1 or 1) of the surface:
    ``vertices`` and their ``signs`` (-1, 0, 1), ``cut`` the cut points of its edges."""
    p = [v for v, s in zip(vertices, signs, strict=True) if s == side]
    z = [v for v, s in zip(vertices, signs, strict=True) if s == 0]
    q = [v for v, s in zip(vertices, signs, strict=True) if s == -side]
    if not p:
        return []
    if not q:
        return [tuple(vertices)]

    def c(u, v):
        return cut[(u, v) if u < v else (v, u)]

    if len(p) == 1:
        if len(q) == 3:
            return [(p[0], c(p[0], q[0]), c(p[0], q[1]), c(p[0], q[2]))]
        if len(q) == 2:
            return [(p[0], z[0], c(p[0], q[0]), c(p[0], q[1]))]
        return [(p[0], z[0], z[1], c(p[0], q[0]))]
    if len(p) == 2:
        if len(q) == 2:
            bottom = (p[0], c(p[0], q[0]), c(p[0], q[1]))
            top = (p[1], c(p[1], q[0]), c(p[1], q[1]))
            return _prism(bottom, top, key)
        return _pyramid(z[0], (p[0], p[1], c(p[1], q[0]), c(p[0], q[0])), key)
    return _prism(tuple(p), tuple(c(v, q[0]) for v in p), key)


def stuffed_mesh(micro, *, size: float, phases="all", order: int = 1,
                 alpha_long: float = ALPHA_LONG, alpha_short: float = ALPHA_SHORT,
                 iterations: int = 30) -> TetMesh:  # fmt: skip
    """The conforming mesh of the two phases of ``micro`` by isosurface stuffing (see the
    module): cubes of about ``size``; both phases (``"all"``) or phase 1 alone (``[1]``);
    4-node elements, or 10-node ones whose nodes on the surface lie on it (``order=2``,
    :func:`~morphogen.mesh.curved.curved_mesh`); the thresholds of the warping; the
    iterations of the roots. Needs the function of phase 1 at any point
    (:meth:`~morphogen.models.base.Microstructure.level_set_at`)."""
    start = time.perf_counter()
    if order not in (1, 2):
        raise ValueError("order: 1 or 2")
    if phases == "all":
        wanted = (0, 1)
    else:
        wanted = tuple(sorted({int(p) for p in phases}))
        if not set(wanted) <= {0, 1}:
            raise ValueError("phases: 'all', or among 0 and 1")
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
    length = np.linalg.norm(points[cv] - points[cu], axis=1)
    cuts = points[cu] + t[:, None] * (points[cv] - points[cu])
    # warping: each violated vertex to the nearest cut point that violates it, within the
    # planes of the box it lies on
    target = np.full(len(points), -1)
    vertex, near, which = [], [], []
    for end, other, distance in ((cu, cv, t * length), (cv, cu, (1.0 - t) * length)):
        pick = np.flatnonzero((distance < alpha * length) & ((mask[end] & ~mask[other]) == 0))
        vertex.append(end[pick])
        near.append(distance[pick])
        which.append(pick)
    vertex, near, which = np.concatenate(vertex), np.concatenate(near), np.concatenate(which)
    if len(vertex):
        order_ = np.lexsort((near, vertex))  # by vertex, the nearest first
        first = order_[np.r_[True, vertex[order_][1:] != vertex[order_][:-1]]]
        target[vertex[first]] = which[first]
    moved = np.flatnonzero(target >= 0)
    points = points.copy()
    points[moved] = cuts[target[moved]]
    sign[moved] = 0.0
    values[moved] = 0.0
    keep = sign[cu] * sign[cv] < 0  # the cut points left
    cu, cv, cuts = cu[keep], cv[keep], cuts[keep]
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
    flat = np.all(s == 0, axis=1)  # all four on the surface: by the sign at their centre
    if flat.any():
        centre_in = function(nodes[background[flat]].mean(axis=1)) < 0.0
        whole_in[np.flatnonzero(flat)[centre_in]] = True
        whole_out[np.flatnonzero(flat)[~centre_in]] = True
    elements, phase = [], []
    for ph, whole in ((1, whole_in), (0, whole_out)):
        if ph in wanted:
            elements.append(background[whole])
            phase.append(np.full(int(whole.sum()), ph))
    split = np.flatnonzero(~(whole_in | whole_out))
    pieces, piece_phase = [], []
    for e in split:
        verts = background[e].tolist()
        signs = s[e].astype(int).tolist()
        for ph, side in ((1, -1), (0, 1)):
            if ph not in wanted:
                continue
            part = _part(verts, signs, cut, side, keys)
            pieces += part
            piece_phase += [ph] * len(part)
    if pieces:
        elements.append(np.asarray(pieces, dtype=np.int64))
        phase.append(np.asarray(piece_phase, dtype=np.int64))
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
            "phases": list(wanted), "warped": len(moved), "cut_points": len(cuts),
            "flat_elements": flat_elements,
            "seconds": round(time.perf_counter() - start, 3),
        },
    )  # fmt: skip
    if order == 2:
        from morphogen.mesh.curved import curved_mesh

        mesh = curved_mesh(mesh, micro)
    return mesh


def dihedral_angles(mesh: TetMesh) -> np.ndarray:
    """The six dihedral angles of each element (degrees; rows of elements)."""
    x = mesh.nodes[mesh.elements[:, :4]]
    faces = ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1))  # opposite vertex 0, 1, 2, 3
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


__all__ = ["ALPHA_LONG", "ALPHA_SHORT", "dihedral_angles", "stuffed_mesh"]
