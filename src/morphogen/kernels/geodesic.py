"""Geodesic distances on the voxels of a grid and the zones of influence of germs
(:mod:`morphogen.models.geodesic`).

The voxels are the nodes of a graph, each joined to its 26 neighbours (8 in a grid one
voxel thick; ``reach`` 1), or to the 98 voxels of the 5^3 block about it in directions of
their own (16 in the plane; ``reach`` 2: the vectors of ``[-2, 2]^3`` whose components have
no common divisor), which makes the lattice distance far less anisotropic. An edge of
length ``l`` between the voxels ``a`` and ``b`` weighs ``l (c_a + c_b) / 2 + w |f_a - f_b|``
(a long edge: ``l (c_a / 4 + c_m / 2 + c_b / 4) + w (|f_a - f_m| + |f_m - f_b|)``, ``m`` the
midpoint of the edge, the mean of the two voxels nearest to it): ``c`` a cost per unit
length (the inverse of a local speed of growth), ``f`` a function whose variations cost
``w`` (the topographic distance of a watershed). The geodesic distance between two voxels
is the weight of the lightest path between them (Dijkstra's algorithm, an indexed binary
heap). The zone of influence of a germ is the set of the voxels nearer to it than to any
other germ, each germ starting at its own delay (the time of its birth times a speed, for
Johnson-Mehl germs); for Laguerre germs, of the least power ``d^2 - R^2`` (one search per
germ, bounded: :func:`power_zones`).
"""

from __future__ import annotations

import math

import numpy as np

from morphogen._jit import njit


@njit(cache=True)
def _gcd(a, b):
    while b:
        a, b = b, a % b
    return a


@njit(cache=True)
def _neighbours(shape, spacing, reach):
    """The offsets of the neighbours of a voxel, their lengths and the two voxels about the
    midpoint of each edge (``reach`` 1: the 26 neighbours, 8 when a side of the grid is one
    voxel; ``reach`` 2: the primitive vectors of ``[-2, 2]^3``, 98, or 16 in a plane)."""
    size = (2 * reach + 1) ** 3
    off = np.zeros((size, 3), dtype=np.int64)
    mid_a = np.zeros((size, 3), dtype=np.int64)
    mid_b = np.zeros((size, 3), dtype=np.int64)
    long = np.zeros(size, dtype=np.bool_)
    length = np.zeros(size)
    n = 0
    for dx in range(-reach, reach + 1):
        for dy in range(-reach, reach + 1):
            for dz in range(-reach, reach + 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                if (
                    (shape[0] == 1 and dx != 0)
                    or (shape[1] == 1 and dy != 0)
                    or (shape[2] == 1 and dz != 0)
                ):
                    continue
                if _gcd(_gcd(abs(dx), abs(dy)), abs(dz)) != 1:
                    continue
                off[n, 0], off[n, 1], off[n, 2] = dx, dy, dz
                length[n] = math.sqrt((dx * spacing[0]) ** 2 + (dy * spacing[1]) ** 2
                                      + (dz * spacing[2]) ** 2)  # fmt: skip
                if max(abs(dx), abs(dy), abs(dz)) > 1:
                    long[n] = True
                    for a, d in enumerate((dx, dy, dz)):
                        mid_a[n, a] = d // 2  # floor of d / 2
                        mid_b[n, a] = -((-d) // 2)  # ceiling of d / 2
                n += 1
    return off[:n], length[:n], long[:n], mid_a[:n], mid_b[:n]


@njit(cache=True)
def _index(ux, uy, uz, d, nx, ny, nz, periodic):
    """The flat index of the voxel ``u + d`` (-1 out of a box that is not periodic)."""
    vx, vy, vz = ux + d[0], uy + d[1], uz + d[2]
    if periodic:
        vx %= nx
        vy %= ny
        vz %= nz
    elif vx < 0 or vy < 0 or vz < 0 or vx >= nx or vy >= ny or vz >= nz:
        return -1
    return (vx * ny + vy) * nz + vz


@njit(cache=True)
def _weight(u, v, k, ux, uy, uz, c, f, weight, off, length, long, mid_a, mid_b, nx, ny, nz,
            periodic):  # fmt: skip
    """The weight of the edge ``k`` from the voxel ``u`` to ``v`` (module docstring)."""
    if not long[k]:
        return length[k] * 0.5 * (c[u] + c[v]) + weight * abs(f[u] - f[v])
    a = _index(ux, uy, uz, mid_a[k], nx, ny, nz, periodic)
    b = _index(ux, uy, uz, mid_b[k], nx, ny, nz, periodic)
    cm = 0.5 * (c[a] + c[b])
    fm = 0.5 * (f[a] + f[b])
    return (length[k] * (0.25 * c[u] + 0.5 * cm + 0.25 * c[v])
            + weight * (abs(f[u] - fm) + abs(fm - f[v])))  # fmt: skip


@njit(cache=True)
def zones(cost, field, weight, spacing, periodic, sources, delays, slowness, labels, dist,
          reach=1):  # fmt: skip
    """The zones of influence of the ``sources`` (flat indices of voxels of the grid of
    ``cost``, each starting at its ``delays`` and growing at the inverse of its ``slowness``,
    the weight of an edge multiplied by the slowness of the source that crosses it):
    ``labels`` the index of the nearest source of each voxel (``-1`` if none reaches it),
    ``dist`` its time of arrival (module docstring)."""
    nx, ny, nz = cost.shape
    shape = np.array([nx, ny, nz])
    off, length, long, mid_a, mid_b = _neighbours(shape, spacing, reach)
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
            v = _index(ux, uy, uz, off[k], nx, ny, nz, periodic)
            if v < 0 or done[v]:
                continue
            nd = dist[u] + slowness[labels[u]] * _weight(
                u,
                v,
                k,
                ux,
                uy,
                uz,
                c,
                f,
                weight,
                off,
                length,
                long,
                mid_a,
                mid_b,
                nx,
                ny,
                nz,
                periodic,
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
def power_zones(cost, field, weight, spacing, periodic, sources, radii, cutoff, near, labels,
                best, reach=1):  # fmt: skip
    """The Laguerre zones of the ``sources`` for the geodesic distance ``d`` (module
    docstring): ``labels`` the source of the least power ``d^2 - R^2`` at each voxel (``-1``
    if none reaches it), ``best`` that power. One search per source, bounded: the source
    ``s`` wins a voxel ``x`` only if ``d(x, s)^2 <= P + R_s^2``, ``cutoff`` a bound ``P`` on the
    least power over the voxels, and every voxel ``u`` of a shortest path from ``s`` to such
    a voxel has ``d(u, s)^2 <= d_0(u)^2 + R_s^2``, ``near`` the distance ``d_0`` to the nearest
    source (as ``d_0(x) <= d_0(u) + d(u, x)``): the search passes no voxel beyond either
    bound, and the zones are exact. The voxels a search reaches are reset after it."""
    nx, ny, nz = cost.shape
    shape = np.array([nx, ny, nz])
    off, length, long, mid_a, mid_b = _neighbours(shape, spacing, reach)
    n = nx * ny * nz
    c = cost.reshape(-1)
    f = field.reshape(-1)
    d0 = near.reshape(-1)
    dist = np.full(n, np.inf)
    heap = np.empty(n, dtype=np.int64)
    pos = np.full(n, -1, dtype=np.int64)
    done = np.zeros(n, dtype=np.bool_)
    touched = np.empty(n, dtype=np.int64)
    for i in range(n):
        best[i] = np.inf
        labels[i] = -1
    for s in range(sources.shape[0]):
        r2 = radii[s] * radii[s]
        limit = cutoff + r2  # bounds on the squared distances
        v0 = sources[s]
        dist[v0] = 0.0
        heap[0] = v0
        pos[v0] = 0
        size = 1
        m = 0
        touched[m] = v0
        m += 1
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
                    smallest = j
                    if left < size and dist[heap[left]] < dist[heap[smallest]]:
                        smallest = left
                    if left + 1 < size and dist[heap[left + 1]] < dist[heap[smallest]]:
                        smallest = left + 1
                    if smallest == j:
                        break
                    heap[j], heap[smallest] = heap[smallest], heap[j]
                    pos[heap[j]] = j
                    pos[heap[smallest]] = smallest
                    j = smallest
            power = dist[u] * dist[u] - r2
            if power < best[u]:
                best[u] = power
                labels[u] = s
            ux = u // (ny * nz)
            uy = (u // nz) % ny
            uz = u % nz
            for k in range(off.shape[0]):
                v = _index(ux, uy, uz, off[k], nx, ny, nz, periodic)
                if v < 0 or done[v]:
                    continue
                nd = dist[u] + _weight(u, v, k, ux, uy, uz, c, f, weight, off, length, long,
                                       mid_a, mid_b, nx, ny, nz, periodic)  # fmt: skip
                if nd < dist[v] and nd * nd <= min(limit, d0[v] * d0[v] + r2):
                    if dist[v] == np.inf:
                        touched[m] = v
                        m += 1
                    dist[v] = nd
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
        for t in range(m):  # reset what this search reached
            v = touched[t]
            dist[v] = np.inf
            done[v] = False
            pos[v] = -1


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
