"""Cells of arrangements of hyperplanes in any dimension: the key of the cell of each
point, the phase that the key draws, and the implicit functions of the phases of a mosaic
(:mod:`morphogen.models.poisson_mosaic`).

A hyperplane ``j`` is ``{x: u_j . x = t_j}``, of unit normal ``u_j``; a point is on its
positive side where ``u_j . x - t_j > 0``. The cell of a point is the set of points on the
same sides of every hyperplane: its key is the exclusive or of the random 64-bit keys of the
hyperplanes whose positive side holds it, the same for every point of the cell and, with
probability ``1 - O(c^2 / 2^64)`` for ``c`` cells, different from that of every other cell.
Crossing a hyperplane flips its bit of the key. A periodic family of parallel hyperplanes
(normal to an axis of a periodic box, wrapping around it) has keys whose exclusive or is
zero, so that wrapping around the box, which crosses all of them, leaves the key as it was.

The phase of a cell is drawn from its key alone (:func:`splitmix64`, then the cumulated
probabilities of the phases): every point of a cell, whatever the order or the splitting of
the points, gets the same phase. The implicit function of a phase is the signed distance to
its boundary (:func:`mosaic_functions`), found among the faces of the hyperplanes near
each point.
"""

from __future__ import annotations

import numpy as np

from morphogen._jit import njit, prange

_INC = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_S30 = np.uint64(30)
_S27 = np.uint64(27)
_S31 = np.uint64(31)
_S11 = np.uint64(11)
_UNIT = 1.0 / 9007199254740992.0  # 2^-53


@njit(cache=True, inline="always")
def splitmix64(x):
    """The mixer of Steele, Lea & Flood (2014): a bijection of the 64-bit integers whose
    outputs of consecutive or related inputs look independent."""
    z = x + _INC
    z = (z ^ (z >> _S30)) * _M1
    z = (z ^ (z >> _S27)) * _M2
    return z ^ (z >> _S31)


@njit(cache=True, inline="always")
def phase_of(key, cum):
    """The phase drawn from a key: the first ``k`` with ``u < cum[k]``, ``u`` uniform in
    ``[0, 1)`` from the 53 upper bits of the mixed key."""
    u = float(splitmix64(key) >> _S11) * _UNIT
    k = 0
    last = cum.shape[0] - 1
    while k < last and u >= cum[k]:
        k += 1
    return k


@njit(cache=True, inline="always")
def _side(x, normals, offsets, j):
    d = -offsets[j]
    for a in range(normals.shape[1]):
        d += normals[j, a] * x[a]
    return d


@njit(parallel=True, cache=True)
def cell_keys(points, normals, offsets, keys, base, out):
    """The key of the cell of each point (rows of ``points``, in the box of a periodic
    family): ``base`` (the keys of the hyperplanes left out, on whose positive side all the
    points lie) exclusive-or the keys of the hyperplanes whose positive side holds it."""
    for p in prange(points.shape[0]):
        h = base
        for j in range(offsets.shape[0]):
            if _side(points[p], normals, offsets, j) > 0.0:
                h ^= keys[j]
        out[p] = h


@njit(parallel=True, cache=True)
def key_phases(cell, cum, out):
    """The phase of each key (:func:`phase_of`)."""
    for p in prange(cell.shape[0]):
        out[p] = phase_of(cell[p], cum)


@njit(cache=True, inline="always")
def _local(d, period):
    """The signed distance to the nearest image of a periodic hyperplane."""
    if period > 0.0:
        d -= period * np.floor(d / period + 0.5)
    return d


@njit(cache=True)
def _solve(gram, rhs, c, z):
    """Solves the ``c x c`` system ``gram z = rhs`` by Gaussian elimination with partial
    pivoting (``gram`` and ``rhs`` overwritten); False when it is singular (normals not
    independent: no face)."""
    for col in range(c):
        piv = col
        for r in range(col + 1, c):
            if abs(gram[r, col]) > abs(gram[piv, col]):
                piv = r
        if abs(gram[piv, col]) < 1e-10:
            return False
        if piv != col:
            for a in range(c):
                gram[col, a], gram[piv, a] = gram[piv, a], gram[col, a]
            rhs[col], rhs[piv] = rhs[piv], rhs[col]
        for r in range(col + 1, c):
            f = gram[r, col] / gram[col, col]
            for a in range(col, c):
                gram[r, a] -= f * gram[col, a]
            rhs[r] -= f * rhs[col]
    for r in range(c - 1, -1, -1):
        v = rhs[r]
        for a in range(r + 1, c):
            v -= gram[r, a] * z[a]
        z[r] = v / gram[r, r]
    return True


@njit(cache=True)
def _functions_at(x, normals, offsets, keys, periods, planes, base, band, cum, idx, dist,
                  best, comb, gram, rhs, z, out_row):  # fmt: skip
    """The implicit functions of the phases at the point ``x`` (see
    :func:`mosaic_functions`), among the hyperplanes ``planes`` (the others of the
    arrangement on the positive side of ``x`` when their key is in ``base``, farther than
    ``band``); returns the distance to the nearest of them, capped at ``band``."""
    n = normals.shape[1]
    h = base
    nn = 0
    dmin = band
    for q in range(planes.shape[0]):
        j = planes[q]
        d = _side(x, normals, offsets, j)
        if d > 0.0:
            h ^= keys[j]
        d = _local(d, periods[j])
        ad = abs(d)
        if ad < dmin:
            dmin = ad
        if ad < band:
            idx[nn] = j
            dist[nn] = d
            nn += 1
    n_phases = cum.shape[0]
    own = phase_of(h, cum)
    for k in range(n_phases):
        best[k] = band
    band2 = band * band
    for c in range(1, min(n, nn) + 1):  # the faces of codimension c: c of the near planes
        for a in range(c):
            comb[a] = a
        while True:
            for a in range(c):
                rhs[a] = dist[comb[a]]
                for b in range(c):
                    dot = 0.0
                    for s in range(n):
                        dot += normals[idx[comb[a]], s] * normals[idx[comb[b]], s]
                    gram[a, b] = dot
            if _solve(gram, rhs, c, z):
                d2 = 0.0
                for a in range(c):
                    d2 += dist[comb[a]] * z[a]  # |x - y|^2 = d . G^-1 d
                if d2 < band2:
                    dy = np.sqrt(max(d2, 0.0))
                    hc = h  # the planes crossed from x to the foot y on the face flip
                    for b in range(nn):
                        inface = False
                        for a in range(c):
                            if comb[a] == b:
                                inface = True
                        if inface:
                            continue
                        j = idx[b]
                        side = dist[b]
                        for a in range(c):
                            dot = 0.0
                            for s in range(n):
                                dot += normals[j, s] * normals[idx[comb[a]], s]
                            side -= dot * z[a]
                        if side * dist[b] < 0.0:
                            hc ^= keys[j]
                    for mask in range(1 << c):  # the 2^c cells about the face at y
                        hm = hc
                        for a in range(c):
                            if (mask >> a) & 1:
                                hm ^= keys[idx[comb[a]]]
                        if hm == h:
                            continue  # the cell of x
                        k = phase_of(hm, cum)
                        if dy < best[k]:
                            best[k] = dy
            # the next combination of c of the nn near planes
            a = c - 1
            while a >= 0 and comb[a] == nn - c + a:
                a -= 1
            if a < 0:
                break
            comb[a] += 1
            for b in range(a + 1, c):
                comb[b] = comb[b - 1] + 1
    away = band  # the distance to the nearest cell of another phase than that of x
    for k in range(n_phases):
        if k != own and best[k] < away:
            away = best[k]
    for k in range(n_phases):
        out_row[k] = -away if k == own else best[k]
    return dmin


@njit(parallel=True, cache=True)
def mosaic_functions(points, normals, offsets, keys, periods, base, band, cum, out, nearest):
    """The implicit functions of the phases of a mosaic at ``points`` (``out``: one column
    per phase) and the distance to the nearest hyperplane (``nearest``, capped at
    ``band``).

    The function of phase ``k`` is the signed distance to its boundary, clipped to
    ``band``: minus the distance to the nearest cell of another phase in a cell of phase
    ``k``, the distance to the nearest cell of phase ``k`` elsewhere. The point ``y`` of a
    cell nearest to ``x`` is in the relative interior of one of its faces, the
    intersection of ``c`` hyperplanes (a facet, an edge, a vertex...), and ``y`` is the
    foot of ``x`` on it: the distance from ``x`` to the cells of each phase is the least
    of the distances to the feet on the faces of the hyperplanes nearer than ``band``
    (``d . G^-1 d`` squared, ``d`` the distances to the ``c`` hyperplanes and ``G`` the
    Gram matrix of their normals) over the ``2^c`` cells about each foot, those of the
    sides of its hyperplanes with the bits of the hyperplanes crossed on the way from
    ``x`` flipped. Exact within ``band``, of slope 1."""
    m = offsets.shape[0]
    n = normals.shape[1]
    n_phases = cum.shape[0]
    chunk = 256
    n_chunks = (points.shape[0] + chunk - 1) // chunk
    planes = np.arange(m)
    for c in prange(n_chunks):
        idx = np.empty(max(m, 1), dtype=np.int64)
        dist = np.empty(max(m, 1))
        best = np.empty(n_phases)
        comb = np.empty(n, dtype=np.int64)
        gram = np.empty((n, n))
        rhs = np.empty(n)
        z = np.empty(n)
        for p in range(c * chunk, min(points.shape[0], (c + 1) * chunk)):
            nearest[p] = _functions_at(points[p], normals, offsets, keys, periods, planes,
                                       base, band, cum, idx, dist, best, comb, gram, rhs, z,
                                       out[p])  # fmt: skip


@njit(cache=True, inline="always")
def _block(b, counts, block, shape):
    """The voxels ``[lo, hi)`` along each axis of the block ``b``."""
    nb1, nb2 = counts[1], counts[2]
    i0 = (b // (nb1 * nb2)) * block
    j0 = ((b // nb2) % nb1) * block
    k0 = (b % nb2) * block
    return (i0, min(shape[0], i0 + block), j0, min(shape[1], j0 + block), k0,
            min(shape[2], k0 + block))  # fmt: skip


@njit(cache=True, inline="always")
def _near_block(normals, offsets, keys, periods, base, centre, radius, planes):
    """The hyperplanes within ``radius`` of ``centre`` (into ``planes``, their number
    returned) and the key of the others at the centre, whose sides do not change in the
    block."""
    h = base
    nc = 0
    for j in range(offsets.shape[0]):
        d = _side(centre, normals, offsets, j)
        if abs(_local(d, periods[j])) <= radius:
            planes[nc] = j
            nc += 1
        elif d > 0.0:
            h ^= keys[j]
    return nc, h


@njit(parallel=True, cache=True)
def grid_cells(origin, spacing, shape, normals, offsets, keys, periods, base, cum, cap,
               out_key, out_phase, out_dist):  # fmt: skip
    """The keys and phases of the cells of the voxel centres of a 3D grid, and their
    distances to the nearest hyperplane capped at ``cap`` (none when ``cap`` is 0), by
    blocks of 8³ voxels: the hyperplanes that miss a block (beyond ``cap``) count once for
    all its voxels."""
    block = 8
    counts = np.empty(3, dtype=np.int64)
    for a in range(3):
        counts[a] = (shape[a] + block - 1) // block
    m = offsets.shape[0]
    for b in prange(counts[0] * counts[1] * counts[2]):
        i0, i1, j0, j1, k0, k1 = _block(b, counts, block, shape)
        centre = np.empty(3)
        r2 = 0.0
        for a, lo, hi in ((0, i0, i1), (1, j0, j1), (2, k0, k1)):
            centre[a] = origin[a] + 0.5 * (lo + hi) * spacing[a]
            r2 += (0.5 * (hi - lo - 1) * spacing[a]) ** 2
        radius = np.sqrt(r2) * (1.0 + 1e-12) + 1e-300 + cap
        planes = np.empty(max(m, 1), dtype=np.int64)
        nc, hb = _near_block(normals, offsets, keys, periods, base, centre, radius, planes)
        x = np.empty(3)
        for i in range(i0, i1):
            x[0] = origin[0] + (i + 0.5) * spacing[0]
            for j in range(j0, j1):
                x[1] = origin[1] + (j + 0.5) * spacing[1]
                for k in range(k0, k1):
                    x[2] = origin[2] + (k + 0.5) * spacing[2]
                    h = hb
                    dmin = cap
                    for q in range(nc):
                        p = planes[q]
                        d = _side(x, normals, offsets, p)
                        if d > 0.0:
                            h ^= keys[p]
                        if cap > 0.0:
                            ad = abs(_local(d, periods[p]))
                            if ad < dmin:
                                dmin = ad
                    out_key[i, j, k] = h
                    out_phase[i, j, k] = phase_of(h, cum)
                    out_dist[i, j, k] = dmin


@njit(parallel=True, cache=True)
def grid_functions(origin, spacing, shape, normals, offsets, keys, periods, base, band, cum,
                   out, nearest):  # fmt: skip
    """:func:`mosaic_functions` at the voxel centres of a 3D grid (``out``: the grid then
    the phases), by blocks of 8³ voxels: only the hyperplanes within ``band`` of a block
    enter the functions of its voxels."""
    block = 8
    counts = np.empty(3, dtype=np.int64)
    for a in range(3):
        counts[a] = (shape[a] + block - 1) // block
    m = offsets.shape[0]
    n_phases = cum.shape[0]
    for b in prange(counts[0] * counts[1] * counts[2]):
        i0, i1, j0, j1, k0, k1 = _block(b, counts, block, shape)
        centre = np.empty(3)
        r2 = 0.0
        for a, lo, hi in ((0, i0, i1), (1, j0, j1), (2, k0, k1)):
            centre[a] = origin[a] + 0.5 * (lo + hi) * spacing[a]
            r2 += (0.5 * (hi - lo - 1) * spacing[a]) ** 2
        radius = np.sqrt(r2) * (1.0 + 1e-12) + 1e-300 + band
        planes = np.empty(max(m, 1), dtype=np.int64)
        nc, hb = _near_block(normals, offsets, keys, periods, base, centre, radius, planes)
        near = planes[:nc]
        idx = np.empty(max(nc, 1), dtype=np.int64)
        dist = np.empty(max(nc, 1))
        best = np.empty(n_phases)
        comb = np.empty(3, dtype=np.int64)
        gram = np.empty((3, 3))
        rhs = np.empty(3)
        z = np.empty(3)
        x = np.empty(3)
        for i in range(i0, i1):
            x[0] = origin[0] + (i + 0.5) * spacing[0]
            for j in range(j0, j1):
                x[1] = origin[1] + (j + 0.5) * spacing[1]
                for k in range(k0, k1):
                    x[2] = origin[2] + (k + 0.5) * spacing[2]
                    nearest[i, j, k] = _functions_at(x, normals, offsets, keys, periods,
                                                     near, hb, band, cum, idx, dist, best,
                                                     comb, gram, rhs, z, out[i, j, k])  # fmt: skip
