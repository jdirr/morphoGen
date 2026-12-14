"""Geodesic distances on the voxels of a grid and the zones of influence of germs
(:mod:`morphogen.models.geodesic`).

The voxels are the nodes of a graph, each joined to its 26 neighbours (8 in a grid one
voxel thick), an edge of length ``l`` between the voxels ``a`` and ``b`` weighing ``l (c_a +
c_b) / 2 + w |f_a - f_b|``: ``c`` a cost per unit length (the inverse of a local speed of
growth), ``f`` a function whose variations cost ``w`` (the topographic distance of a
watershed). The geodesic distance between two voxels is the weight of the lightest path
between them (Dijkstra's algorithm, an indexed binary heap). The zone of influence of a
germ is the set of the voxels nearer to it than to any other germ, each germ starting at
its own delay (the time of its birth times a speed, for Johnson-Mehl germs).
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit


@njit(cache=True)
def _neighbours(shape, spacing):
    """The offsets of the neighbours of a voxel and their lengths (26, or 8 when a side of
    the grid is one voxel)."""
    n = 0
    off = np.zeros((26, 3), dtype=np.int64)
    length = np.zeros(26)
    for dx in range(-1, 2):
        for dy in range(-1, 2):
            for dz in range(-1, 2):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                if (
                    (shape[0] == 1 and dx != 0)
                    or (shape[1] == 1 and dy != 0)
                    or (shape[2] == 1 and dz != 0)
                ):
                    continue
                off[n, 0], off[n, 1], off[n, 2] = dx, dy, dz
                length[n] = math.sqrt((dx * spacing[0]) ** 2 + (dy * spacing[1]) ** 2
                                      + (dz * spacing[2]) ** 2)  # fmt: skip
                n += 1
    return off[:n], length[:n]


@njit(cache=True)
def zones(cost, field, weight, spacing, periodic, sources, delays, slowness, labels, dist):
    """The zones of influence of the ``sources`` (flat indices of voxels of the grid of
    ``cost``, each starting at its ``delays`` and growing at the inverse of its ``slowness``,
    the weight of an edge multiplied by the slowness of the source that crosses it):
    ``labels`` the index of the nearest source of each voxel (``-1`` if none reaches it),
    ``dist`` its time of arrival (module docstring)."""
    nx, ny, nz = cost.shape
    shape = np.array([nx, ny, nz])
    off, length = _neighbours(shape, spacing)
    n = nx * ny * nz
    c = cost.reshape(-1)
    f = field.reshape(-1)
    heap = np.empty(n, dtype=np.int64)
    pos = np.full(n, -1, dtype=np.int64)
    done = np.zeros(n, dtype=np.bool_)
    for i in range(n):
        dist[i] = np.inf
        labels[i] = -1
    size = 0
    for s in range(sources.shape[0]):
        v = sources[s]
        if delays[s] < dist[v]:
            dist[v] = delays[s]
            labels[v] = s
            if pos[v] < 0:
                heap[size] = v
                pos[v] = size
                size += 1
    for i in range(size // 2, -1, -1):  # heapify
        j = i
        while True:
            left = 2 * j + 1
            best = j
            if left < size and dist[heap[left]] < dist[heap[best]]:
                best = left
            if left + 1 < size and dist[heap[left + 1]] < dist[heap[best]]:
                best = left + 1
            if best == j:
                break
            heap[j], heap[best] = heap[best], heap[j]
            pos[heap[j]] = j
            pos[heap[best]] = best
            j = best
    while size > 0:
        u = heap[0]
        size -= 1
        pos[u] = -1
        done[u] = True
        if size > 0:
            last = heap[size]
            heap[0] = last
            pos[last] = 0
            j = 0
            while True:
                left = 2 * j + 1
                best = j
                if left < size and dist[heap[left]] < dist[heap[best]]:
                    best = left
                if left + 1 < size and dist[heap[left + 1]] < dist[heap[best]]:
                    best = left + 1
                if best == j:
                    break
                heap[j], heap[best] = heap[best], heap[j]
                pos[heap[j]] = j
                pos[heap[best]] = best
                j = best
        ux = u // (ny * nz)
        uy = (u // nz) % ny
        uz = u % nz
        for k in range(off.shape[0]):
            vx, vy, vz = ux + off[k, 0], uy + off[k, 1], uz + off[k, 2]
            if periodic:
                vx %= nx
                vy %= ny
                vz %= nz
            elif vx < 0 or vy < 0 or vz < 0 or vx >= nx or vy >= ny or vz >= nz:
                continue
            v = (vx * ny + vy) * nz + vz
            if done[v]:
                continue
            nd = dist[u] + slowness[labels[u]] * (
                length[k] * 0.5 * (c[u] + c[v]) + weight * abs(f[u] - f[v])
            )
            if nd < dist[v]:
                dist[v] = nd
                labels[v] = labels[u]
                if pos[v] < 0:
                    heap[size] = v
                    pos[v] = size
                    size += 1
                j = pos[v]
                while j > 0:  # sift up
                    parent = (j - 1) // 2
                    if dist[heap[j]] < dist[heap[parent]]:
                        heap[j], heap[parent] = heap[parent], heap[j]
                        pos[heap[j]] = j
                        pos[heap[parent]] = parent
                        j = parent
                    else:
                        break


@njit(cache=True)
def dominated(a, b, out):
    """``out[y]``: the number of the voxels ``z`` with ``a[z] < a[y]`` and ``b[z] < b[y]``
    (a sweep in ``a`` with a Fenwick tree of the ranks of ``b``)."""
    n = a.shape[0]
    order = np.argsort(a)
    rank = np.empty(n, dtype=np.int64)
    rank[np.argsort(b)] = np.arange(n)
    tree = np.zeros(n + 1, dtype=np.int64)
    i = 0
    while i < n:
        j = i
        while j < n and a[order[j]] == a[order[i]]:  # equal a: not below one another
            j += 1
        for k in range(i, j):
            y = order[k]
            r = rank[y]  # the voxels of b below b[y]: ranks below rank[y], ties apart
            count = 0
            while r > 0:
                count += tree[r]
                r -= r & (-r)
            out[y] = count
        for k in range(i, j):
            r = rank[order[k]] + 1
            while r <= n:
                tree[r] += 1
                r += r & (-r)
        i = j
