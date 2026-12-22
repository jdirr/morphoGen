"""Persistent homology of the cubical complex of a grid of values: its vertices are the
voxels, its edges their pairs of face neighbours, its squares and cubes their 2 x 2 and
2 x 2 x 2 blocks, each cell entering at the largest value of its voxels (the
V-construction; the grid wraps around the periodic axes). The cells of a dimension are
numbered from the voxel of their lowest corner: edge ``3 v + a`` along axis ``a``, square
``3 v + q`` normal to axis ``q`` (in a plane, ``3 v + 2``), cube ``v``.

``components`` pairs vertices and edges: the edges in increasing order join the
components of a union-find, the younger root dying at the edge (the elder rule).
``dual_pairs`` pairs the cells of the top dimension with their facets by the same
union-find on the dual complex, the facets in decreasing order: the persistence pairs of a
closed manifold are those of its dual complex in the reversed order (de Silva, Morozov &
Vejdemo-Johansson 2011), and a box is closed by one more cell outside it, which enters
last. ``reduce_squares`` pairs the edges and squares of a volume by the reduction of the
boundaries of the squares in increasing order (Edelsbrunner, Letscher & Zomorodian 2002),
those of the squares that the dual already paired left out, as they reduce to zero
(clearing: Chen & Kerber 2011).
"""

from __future__ import annotations

import numpy as np

from morphogen._jit import njit


@njit(cache=True, inline="always")
def _step(v, axis, step, n0, n1, n2):
    """The voxel next to ``v`` along ``axis`` (``step`` = 1 or -1), around the grid."""
    i = v // (n1 * n2)
    j = (v // n2) % n1
    k = v % n2
    if axis == 0:
        i = (i + step) % n0
    elif axis == 1:
        j = (j + step) % n1
    else:
        k = (k + step) % n2
    return (i * n1 + j) * n2 + k


@njit(cache=True, inline="always")
def _coordinate(v, axis, n0, n1, n2):
    if axis == 0:
        return v // (n1 * n2)
    if axis == 1:
        return (v // n2) % n1
    return v % n2


@njit(cache=True, inline="always")
def _find(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


@njit(cache=True)
def components(vertex_value, vertex_rank, edge_order, edge_value, n0, n1, n2):
    """The pairs of dimension 0: the births and deaths of the components that die (the
    pairs of zero length left out), whether each edge joined two components (a negative
    edge), and the roots of the components that never die (their oldest voxels)."""
    n = vertex_value.size
    parent = np.arange(n)
    births = np.empty(n, np.float64)
    deaths = np.empty(n, np.float64)
    count = 0
    negative = np.zeros(edge_value.size, np.bool_)
    for e in edge_order:
        v = e // 3
        w = _step(v, e % 3, 1, n0, n1, n2)
        rv = _find(parent, v)
        rw = _find(parent, w)
        if rv == rw:
            continue
        negative[e] = True
        if vertex_rank[rv] < vertex_rank[rw]:
            old, young = rv, rw
        else:
            old, young = rw, rv
        parent[young] = old
        if edge_value[e] > vertex_value[young]:
            births[count] = vertex_value[young]
            deaths[count] = edge_value[e]
            count += 1
    roots = np.empty(n, np.int64)
    m = 0
    for v in range(n):
        if parent[v] == v:
            roots[m] = v
            m += 1
    return births[:count], deaths[:count], negative, roots[:m]


@njit(cache=True)
def dual_pairs(facet_order_desc, first, second, facet_value, top_value, top_rank):
    """The pairs of the top dimension: the facets in decreasing order join the components
    of the top cells (``first`` and ``second``: the two cofaces of each facet, the outside
    ``top_value.size`` where it has none), the younger root (the smaller rank: the roots
    are the cells of largest rank of their components) dying, so that the facet and that
    root are a pair. Returns the births and deaths (zero lengths left out), whether each
    facet was paired, and the roots that never die (the outside excluded)."""
    m = top_value.size
    parent = np.arange(m + 1)
    births = np.empty(m, np.float64)
    deaths = np.empty(m, np.float64)
    count = 0
    paired = np.zeros(facet_value.size, np.bool_)
    for s in facet_order_desc:
        ra = _find(parent, first[s])
        rb = _find(parent, second[s])
        if ra == rb:
            continue
        rank_a = top_rank[ra] if ra < m else m + 1  # the outside: the oldest
        rank_b = top_rank[rb] if rb < m else m + 1
        if rank_a < rank_b:
            young, old = ra, rb
        else:
            young, old = rb, ra
        parent[young] = old
        paired[s] = True
        if top_value[young] > facet_value[s]:
            births[count] = facet_value[s]
            deaths[count] = top_value[young]
            count += 1
    roots = np.empty(m, np.int64)
    k = 0
    for t in range(m):
        if parent[t] == t and np.isfinite(top_value[t]):
            roots[k] = t
            k += 1
    return births[:count], deaths[:count], paired, roots[:k]


@njit(cache=True)
def _xor(a, na, b, out):
    """The sorted symmetric difference of the sorted ``a[:na]`` and ``b`` into ``out``."""
    i = 0
    j = 0
    k = 0
    nb = b.size
    while i < na and j < nb:
        if a[i] < b[j]:
            out[k] = a[i]
            i += 1
            k += 1
        elif b[j] < a[i]:
            out[k] = b[j]
            j += 1
            k += 1
        else:
            i += 1
            j += 1
    while i < na:
        out[k] = a[i]
        i += 1
        k += 1
    while j < nb:
        out[k] = b[j]
        j += 1
        k += 1
    return k


@njit(cache=True)
def reduce_squares(square_order, cleared, square_value, edge_rank, edge_value_by_rank,
                   n0, n1, n2):  # fmt: skip
    """The pairs of dimension 1 of a volume: the boundaries of the squares (the ranks of
    their four edges) in increasing order, those ``cleared`` left out, each reduced by the
    columns already reduced while its largest edge is the lowest of one of them. Returns
    the births and deaths (zero lengths left out), whether each square reduced to zero (a
    positive square) and whether each edge (by rank) is the lowest of a column."""
    planes = np.array([[1, 2], [0, 2], [0, 1]])
    n_edges = edge_value_by_rank.size
    owner = np.full(n_edges, -1, np.int64)  # the column whose lowest edge it is
    starts = np.empty(square_order.size + 1, np.int64)
    starts[0] = 0
    store = np.empty(max(16, 4 * square_order.size), np.int64)
    columns = 0
    births = np.empty(square_order.size, np.float64)
    deaths = np.empty(square_order.size, np.float64)
    count = 0
    zero = np.zeros(square_value.size, np.bool_)
    work = np.empty(64, np.int64)
    spare = np.empty(64, np.int64)
    for s in square_order:
        if cleared[s]:
            continue
        v = s // 3
        a = planes[s % 3, 0]
        b = planes[s % 3, 1]
        work[0] = edge_rank[3 * v + a]
        work[1] = edge_rank[3 * v + b]
        work[2] = edge_rank[3 * _step(v, b, 1, n0, n1, n2) + a]
        work[3] = edge_rank[3 * _step(v, a, 1, n0, n1, n2) + b]
        work[:4].sort()
        n = 0  # the edges met twice (on grids of one or two voxels around) cancel
        i = 0
        while i < 4:
            if i + 1 < 4 and work[i] == work[i + 1]:
                i += 2
            else:
                work[n] = work[i]
                n += 1
                i += 1
        while n > 0:
            j = owner[work[n - 1]]
            if j < 0:
                break
            other = store[starts[j] : starts[j + 1]]
            if spare.size < n + other.size:
                spare = np.empty(2 * (n + other.size), np.int64)
            n = _xor(work, n, other, spare)
            work, spare = spare, work
        if n == 0:
            zero[s] = True
            continue
        low = work[n - 1]
        owner[low] = columns
        end = starts[columns] + n
        if end > store.size:
            bigger = np.empty(max(2 * store.size, end), np.int64)
            bigger[: starts[columns]] = store[: starts[columns]]
            store = bigger
        store[starts[columns] : end] = work[:n]
        columns += 1
        starts[columns] = end
        if square_value[s] > edge_value_by_rank[low]:
            births[count] = edge_value_by_rank[low]
            deaths[count] = square_value[s]
            count += 1
    pivot = owner >= 0
    return births[:count], deaths[:count], zero, pivot


@njit(cache=True)
def square_cofaces(present, n0, n1, n2, p0, p1, p2):
    """The two cubes of each square of a volume (the outside, ``n0 n1 n2``, on the faces
    of a box): the cube from the voxel of its lowest corner and the one below it along
    its normal."""
    n = n0 * n1 * n2
    first = np.full(3 * n, n, np.int64)
    second = np.full(3 * n, n, np.int64)
    periodic = (p0, p1, p2)
    sizes = (n0, n1, n2)
    for s in range(3 * n):
        if not present[s]:
            continue
        v = s // 3
        q = s % 3
        c = _coordinate(v, q, n0, n1, n2)
        if periodic[q] or c < sizes[q] - 1:
            first[s] = v
        if periodic[q] or c > 0:
            second[s] = _step(v, q, -1, n0, n1, n2)
    return first, second


@njit(cache=True)
def edge_cofaces(present, n0, n1, n2, p0, p1):
    """The two squares of each edge of a plane (by the voxel of their lowest corner; the
    outside, ``n0 n1``, on the sides of a rectangle)."""
    n = n0 * n1 * n2
    first = np.full(3 * n, n, np.int64)
    second = np.full(3 * n, n, np.int64)
    for e in range(3 * n):
        if not present[e]:
            continue
        v = e // 3
        b = 1 - e % 3  # the other axis of the plane
        c = _coordinate(v, b, n0, n1, n2)
        size = n0 if b == 0 else n1
        periodic = p0 if b == 0 else p1
        if periodic or c < size - 1:
            first[e] = v
        if periodic or c > 0:
            second[e] = _step(v, b, -1, n0, n1, n2)
    return first, second
