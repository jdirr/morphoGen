"""The reduction of a network of conductances to its conductivity, without a subtraction of
conductances: accurate however far apart they are.

The nodes of a periodic network are joined by conductances ``G``, each from a node ``i`` to an
image of a node ``j``, ``w`` sides of the box away (integers). Under a mean gradient that drops
the potential by ``e_a`` across the box along the axis ``a``, the drop of a conductance is ``w
· e + u_j - u_i`` and the power of the network the least of ``Σ G (w · e + u_j - u_i)²`` over
the periodic parts ``u`` of the potentials: a quadratic form ``e · C e``, and ``C_ab l_a l_b /
V`` is the conductivity.

* A node ``k`` joined to ``j`` by ``(g_j, d_j)`` is eliminated by the star-mesh transformation:
  each pair of its neighbours gets a conductance ``g_i g_j / Σ g``, of the winding ``d_j -
  d_i``.
* Two conductances ``G_1, d_1`` and ``G_2, d_2`` between the same nodes make one, ``G_1 + G_2``
  of the winding ``(G_1 d_1 + G_2 d_2) / (G_1 + G_2)``, and give ``C`` the term ``G_1 G_2 / (G_1
  + G_2) (d_1 - d_2) ⊗ (d_1 - d_2)``, the power lost in the current that turns in their loop.
* A conductance from a node to an image of itself gives ``C`` the term ``G w ⊗ w``.

All the terms are sums and products of positive numbers (the elimination of Grassmann, Taksar &
Heyman), so that each keeps its relative precision where the matrix of the potentials of a
tunnelling network, whose conductances span tens of decades, is singular to the precision of
the machine. The windings of parallel paths that do not wrap are equal integers, whose
difference is exactly zero. The nodes of least degree go first; the last ones, all joined to one
another, in a full matrix.
"""

from __future__ import annotations

import heapq

import numpy as np
from numba import njit, prange


@njit(cache=True)
def _joined(g1, d1, g2, d2, out, c):
    """Two conductances in parallel: the sum, its winding in ``out``, their loop in ``c``."""
    total = g1 + g2
    if g1 >= g2:  # from the larger one: unchanged, exactly, by one far smaller
        share = g2 / total
        loop = g1 * share
        a0, a1, a2 = d2[0] - d1[0], d2[1] - d1[1], d2[2] - d1[2]
        out[0], out[1], out[2] = d1[0] + share * a0, d1[1] + share * a1, d1[2] + share * a2
    else:
        share = g1 / total
        loop = g2 * share
        a0, a1, a2 = d1[0] - d2[0], d1[1] - d2[1], d1[2] - d2[2]
        out[0], out[1], out[2] = d2[0] + share * a0, d2[1] + share * a1, d2[2] + share * a2
    c[0] += loop * a0 * a0
    c[1] += loop * a1 * a1
    c[2] += loop * a2 * a2
    c[3] += loop * a1 * a2
    c[4] += loop * a0 * a2
    c[5] += loop * a0 * a1
    return total


@njit(cache=True, parallel=True)
def _dense(G, D, c):
    """The elimination of all the nodes of a full network (``G`` and ``D`` from ``i`` to ``j``
    for ``i > j``)."""
    n = G.shape[0]
    parts = np.zeros((n, 6))
    for k in range(n - 1, 0, -1):
        s = 0.0
        for j in range(k):
            s += G[k, j]
        if s <= 0.0:
            continue
        for i in prange(1, k):
            gi = G[k, i] / s
            if gi <= 0.0:
                continue
            e0, e1, e2 = D[k, i, 0], D[k, i, 1], D[k, i, 2]
            c0 = c1 = c2 = c3 = c4 = c5 = 0.0
            for j in range(i):  # (_joined, written out: nine tenths of the time)
                g = gi * G[k, j]
                if g <= 0.0:
                    continue
                old = G[i, j]
                total = old + g
                n0, n1, n2 = D[k, j, 0] - e0, D[k, j, 1] - e1, D[k, j, 2] - e2
                a0, a1, a2 = n0 - D[i, j, 0], n1 - D[i, j, 1], n2 - D[i, j, 2]
                if old >= g:
                    share = g / total
                    loop = old * share
                    D[i, j, 0] += share * a0
                    D[i, j, 1] += share * a1
                    D[i, j, 2] += share * a2
                else:
                    share = old / total
                    loop = g * share
                    D[i, j, 0] = n0 - share * a0
                    D[i, j, 1] = n1 - share * a1
                    D[i, j, 2] = n2 - share * a2
                G[i, j] = total
                c0 += loop * a0 * a0
                c1 += loop * a1 * a1
                c2 += loop * a2 * a2
                c3 += loop * a1 * a2
                c4 += loop * a0 * a2
                c5 += loop * a0 * a1
            parts[i, 0] += c0
            parts[i, 1] += c1
            parts[i, 2] += c2
            parts[i, 3] += c3
            parts[i, 4] += c4
            parts[i, 5] += c5
    for i in range(n):
        for a in range(6):
            c[a] += parts[i, a]


@njit(cache=True)
def _merged_edges(n, tail, head, g, w, c):
    """The conductances of each pair of nodes in parallel, those from a node to itself taken
    into ``c``: rows of neighbours ``start, length, idx, val`` (``val``: conductance, winding)."""
    m = len(g)
    degree = np.zeros(n + 1, dtype=np.int64)
    for e in range(m):
        i, j = tail[e], head[e]
        if i == j:
            w0, w1, w2 = float(w[e, 0]), float(w[e, 1]), float(w[e, 2])
            c[0] += g[e] * w0 * w0
            c[1] += g[e] * w1 * w1
            c[2] += g[e] * w2 * w2
            c[3] += g[e] * w1 * w2
            c[4] += g[e] * w0 * w2
            c[5] += g[e] * w0 * w1
        else:
            degree[i] += 1
            degree[j] += 1
    start = np.zeros(n + 1, dtype=np.int64)
    for i in range(n):
        start[i + 1] = start[i] + degree[i]
    idx = np.empty(start[n], dtype=np.int64)
    val = np.empty((start[n], 4))
    length = np.zeros(n, dtype=np.int64)
    for e in range(m):
        i, j = tail[e], head[e]
        if i == j:
            continue
        for side in range(2):
            a, b = (i, j) if side == 0 else (j, i)
            sign = 1.0 if side == 0 else -1.0
            p = start[a] + length[a]
            idx[p] = b
            val[p, 0] = g[e]
            for k in range(3):
                val[p, 1 + k] = sign * w[e, k]
            length[a] += 1
    where = np.full(n, -1, dtype=np.int64)
    none = np.zeros(6)
    out = np.empty(3)
    for i in range(n):
        q = start[i]
        for p in range(start[i], start[i] + length[i]):
            j = idx[p]
            at = where[j]
            if at < 0:
                where[j] = q
                idx[q] = j
                val[q] = val[p]
                q += 1
            else:
                total = _joined(val[at, 0], val[at, 1:], val[p, 0], val[p, 1:], out,
                                c if i < j else none)  # fmt: skip
                val[at, 0] = total
                val[at, 1:] = out
        for p in range(start[i], q):
            where[idx[p]] = -1
        length[i] = q - start[i]
    return start[:n].copy(), length, degree[:n].copy(), idx, val


@njit(cache=True)
def _room(i, need, start, length, room, idx, val, end):
    """Space for ``need`` neighbours in the row of ``i``, moved to the end of the table when it
    has not; the table made again, of twice the size, when it is full."""
    if need <= room[i]:
        return idx, val, end
    want = max(2 * room[i], need, 8)
    if end + want > len(idx):
        live = 0
        for k in range(len(start)):
            live += length[k]
        size = 2 * (live + want) + len(start)
        idx2 = np.empty(size, dtype=np.int64)
        val2 = np.empty((size, 4))
        q = 0
        for k in range(len(start)):
            for p in range(length[k]):
                idx2[q + p] = idx[start[k] + p]
                val2[q + p] = val[start[k] + p]
            start[k] = q
            room[k] = length[k]
            q += length[k]
        idx, val, end = idx2, val2, q
    for p in range(length[i]):
        idx[end + p] = idx[start[i] + p]
        val[end + p] = val[start[i] + p]
    start[i] = end
    room[i] = want
    return idx, val, end + want


@njit(cache=True)
def reduce_network(n, tail, head, g, w, full):
    """The form ``C`` of a network of ``n`` nodes: its components ``11, 22, 33, 23, 31, 12``
    (see the module). ``full``: the share of the other nodes that the node of least degree is
    joined to from which the rest is eliminated in a full matrix; also the number of nodes of
    that matrix."""
    c = np.zeros(6)
    start, length, room, idx, val = _merged_edges(n, tail, head, g, w, c)
    end = len(idx)
    gone = np.zeros(n, dtype=np.bool_)
    where = np.full(n, -1, dtype=np.int64)
    none = np.zeros(6)
    out = np.empty(3)
    new = np.empty(3)
    heap = [(length[i], i) for i in range(n)]
    heapq.heapify(heap)
    left = n
    while left > 1:
        deg, k = heapq.heappop(heap)
        if gone[k] or deg != length[k]:
            continue
        if deg >= full * (left - 1) and deg > 8:
            heapq.heappush(heap, (deg, k))
            break
        m = length[k]
        near = idx[start[k] : start[k] + m].copy()
        star = val[start[k] : start[k] + m].copy()
        s = 0.0
        for p in range(m):
            s += star[p, 0]
        for p in range(m):
            i = near[p]
            a = start[i]
            for q in range(length[i]):  # the row of i without k
                if idx[a + q] == k:
                    last = a + length[i] - 1
                    idx[a + q] = idx[last]
                    val[a + q] = val[last]
                    length[i] -= 1
                    break
            if m == 1:
                continue
            idx, val, end = _room(i, length[i] + m - 1, start, length, room, idx, val, end)
            a = start[i]
            for q in range(length[i]):
                where[idx[a + q]] = a + q
            for q in range(m):
                if q == p:
                    continue
                j = near[q]
                gij = star[p, 0] * star[q, 0] / s
                if gij <= 0.0:
                    continue
                for b in range(3):
                    new[b] = star[q, 1 + b] - star[p, 1 + b]
                at = where[j]
                if at < 0:
                    at = a + length[i]
                    idx[at] = j
                    val[at, 0] = gij
                    val[at, 1:] = new
                    length[i] += 1
                    where[j] = at
                else:
                    total = _joined(val[at, 0], val[at, 1:], gij, new, out,
                                    c if i < j else none)  # fmt: skip
                    val[at, 0] = total
                    val[at, 1:] = out
            for q in range(length[i]):
                where[idx[a + q]] = -1
        for p in range(m):
            heapq.heappush(heap, (length[near[p]], near[p]))
        gone[k] = True
        length[k] = 0
        left -= 1
    if left < 2:
        return c, 0
    rest = np.flatnonzero(~gone)
    for p in range(left):
        where[rest[p]] = p
    G = np.zeros((left, left))
    D = np.zeros((left, left, 3))
    for p in range(left):
        i = rest[p]
        for q in range(start[i], start[i] + length[i]):
            r = where[idx[q]]
            if r < p:
                G[p, r] = val[q, 0]
                D[p, r] = val[q, 1:]
    _dense(G, D, c)
    return c, left


@njit(cache=True)
def wrapping_edges(n, tail, head, w):
    """The edges of a periodic network taken in their order: the index of the first that closes
    a loop around the box along each axis (-1: none), by a union of the clusters that keeps
    the winding of each node from the root of its cluster."""
    parent = np.arange(n)
    off = np.zeros((n, 3), dtype=np.int64)  # the winding from the parent
    size = np.ones(n, dtype=np.int64)
    found = np.full(3, -1, dtype=np.int64)
    left = 3
    roots = np.empty(2, dtype=np.int64)
    at = np.empty((2, 3), dtype=np.int64)
    for e in range(len(tail)):
        for side in range(2):
            i = tail[e] if side == 0 else head[e]
            r = i
            at[side] = 0
            while parent[r] != r:
                for a in range(3):
                    at[side, a] += off[r, a]
                r = parent[r]
            roots[side] = r
            # the path, pointed at the root
            x0, x1, x2 = at[side, 0], at[side, 1], at[side, 2]
            while parent[i] != r and i != r:
                up = parent[i]
                o0, o1, o2 = off[i, 0], off[i, 1], off[i, 2]
                parent[i] = r
                off[i, 0], off[i, 1], off[i, 2] = x0, x1, x2
                x0, x1, x2 = x0 - o0, x1 - o1, x2 - o2
                i = up
        ri, rj = roots[0], roots[1]
        if ri == rj:
            for a in range(3):
                if found[a] < 0 and at[0, a] + w[e, a] - at[1, a] != 0:
                    found[a] = e
                    left -= 1
            if left == 0:
                break
        elif size[ri] >= size[rj]:  # x_rj = x_ri + (at_i + w - at_j)
            parent[rj] = ri
            for a in range(3):
                off[rj, a] = at[0, a] + w[e, a] - at[1, a]
            size[ri] += size[rj]
        else:
            parent[ri] = rj
            for a in range(3):
                off[ri, a] = at[1, a] - at[0, a] - w[e, a]
            size[rj] += size[ri]
    return found
