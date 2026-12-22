"""First covering leaf of every voxel centre (perfect simulation of dead leaves): spheres,
or spheroids of a given aspect ratio about their axes; the same at any points, with the
level sets of what is visible of the leaves; and the field of transparent leaves,
accumulated in their order of fall."""

from __future__ import annotations

import math

import numpy as np

from morphogen._jit import njit


@njit(cache=True, inline="always")
def _offset(index, a, s, centers, lower, spacing, length, periodic):
    """Coordinate of a voxel centre minus that of a leaf centre (nearest image)."""
    d = lower[a] + (index + 0.5) * spacing[a] - centers[s, a]
    if periodic:
        d -= length * math.floor(d / length + 0.5)
    return d


@njit(cache=True)
def first_cover(centers, radii, axes, aspect, first, lower, spacing, shape, periodic, out):
    """Give each voxel of ``out`` (-1: not covered yet) the index (from ``first``) of the
    first leaf containing its centre; returns the number of voxels still uncovered. The
    leaves are spheres of radii ``radii`` (``aspect`` 1), or spheroids of equatorial
    semi-axes ``radii`` and polar semi-axes ``aspect * radii`` along the unit ``axes``."""
    n = np.array([shape[0], shape[1], shape[2]], dtype=np.int64)
    length = np.array([n[0] * spacing[0], n[1] * spacing[1], n[2] * spacing[2]])
    sphere = aspect == 1.0
    left = 0
    for i in range(n[0]):
        for j in range(n[1]):
            for k in range(n[2]):
                if out[i, j, k] < 0:
                    left += 1
    lo = np.empty(3, dtype=np.int64)
    hi = np.empty(3, dtype=np.int64)
    half = np.empty(3)
    for s in range(len(radii)):
        if left == 0:
            break
        r = radii[s]
        r2 = r * r
        c2 = (aspect * r) ** 2
        for a in range(3):
            # the half extent of the leaf along the axis a of the grid
            u2 = 0.0 if sphere else axes[s, a] ** 2
            half[a] = r if sphere else math.sqrt(r2 * (1.0 - u2) + c2 * u2)
            lo[a] = math.ceil((centers[s, a] - half[a] - lower[a]) / spacing[a] - 0.5)
            hi[a] = math.floor((centers[s, a] + half[a] - lower[a]) / spacing[a] - 0.5)
            if not periodic:
                lo[a] = max(lo[a], 0)
                hi[a] = min(hi[a], n[a] - 1)
            elif hi[a] - lo[a] >= n[a]:  # wider than the box: each voxel once
                hi[a] = lo[a] + n[a] - 1
        for i in range(lo[0], hi[0] + 1):
            dx = _offset(i, 0, s, centers, lower, spacing, length[0], periodic)
            ii = i % n[0] if periodic else i
            for j in range(lo[1], hi[1] + 1):
                dy = _offset(j, 1, s, centers, lower, spacing, length[1], periodic)
                d2 = dx * dx + dy * dy
                if sphere and d2 > r2:
                    continue
                jj = j % n[1] if periodic else j
                for k in range(lo[2], hi[2] + 1):
                    dz = _offset(k, 2, s, centers, lower, spacing, length[2], periodic)
                    if sphere:
                        if d2 + dz * dz > r2:
                            continue
                    else:
                        t = dx * axes[s, 0] + dy * axes[s, 1] + dz * axes[s, 2]
                        if (d2 + dz * dz - t * t) / r2 + t * t / c2 > 1.0:
                            continue
                    kk = k % n[2] if periodic else k
                    if out[ii, jj, kk] < 0:
                        out[ii, jj, kk] = first + s
                        left -= 1
    return left


@njit(cache=True, inline="always")
def _cells_near(center, reach, origin, size, shape, periodic, lo, hi):
    """The cells ``lo[a]`` to ``hi[a]`` along each axis ``a`` that hold what is within
    ``reach`` of ``center`` (in a periodic box: modulo ``shape[a]``, each cell once)."""
    for a in range(3):
        lo[a] = math.floor((center[a] - origin[a] - reach) / size[a] - 1e-9)
        hi[a] = math.floor((center[a] - origin[a] + reach) / size[a] + 1e-9)
        if not periodic:
            lo[a] = max(lo[a], 0)
            hi[a] = min(hi[a], shape[a] - 1)
        elif hi[a] - lo[a] >= shape[a]:
            hi[a] = lo[a] + shape[a] - 1


@njit(cache=True, inline="always")
def _from_leaf(point, center, axis, sphere, size, shape, periodic):
    """The square of the distance of a point to the centre of a leaf (nearest image), and
    its coordinate along the axis of the leaf (0 for a sphere)."""
    d2 = 0.0
    t = 0.0
    for a in range(3):
        d = point[a] - center[a]
        if periodic:
            length = size[a] * shape[a]
            d -= length * math.floor(d / length + 0.5)
        d2 += d * d
        if not sphere:
            t += d * axis[a]
    return d2, t


@njit(cache=True)
def cover_of_points(points, cells, centers, radii, axes, aspect, periodic, rank, out):
    """Give each point of ``out`` the index of the ``rank``-th leaf containing it (the last
    one if fewer do; left as it is where none does). The leaves are those of
    :func:`first_cover`; ``cells``: the points by the cells of a grid (its origin, the sides
    and the numbers of its cells, the points in their order and the first one of each cell
    in it), that of the whole box if it is periodic."""
    origin, size, shape, inside, first = cells
    sphere = aspect == 1.0
    count = np.zeros(len(points), dtype=np.int64)
    left = len(points)
    lo = np.empty(3, dtype=np.int64)
    hi = np.empty(3, dtype=np.int64)
    for s in range(len(radii)):
        if left == 0:
            break
        r2 = radii[s] ** 2
        c2 = aspect**2 * r2
        reach = radii[s] * max(1.0, aspect)
        _cells_near(centers[s], reach, origin, size, shape, periodic, lo, hi)
        for i in range(lo[0], hi[0] + 1):
            for j in range(lo[1], hi[1] + 1):
                for k in range(lo[2], hi[2] + 1):
                    b = (i % shape[0] * shape[1] + j % shape[1]) * shape[2] + k % shape[2]
                    for p in inside[first[b] : first[b + 1]]:
                        if count[p] == rank:
                            continue
                        d2, t = _from_leaf(points[p], centers[s], axes[0 if sphere else s],
                                           sphere, size, shape, periodic)  # fmt: skip
                        if d2 <= r2 if sphere else (d2 - t * t) / r2 + t * t / c2 <= 1.0:
                            out[p] = s
                            count[p] += 1
                            if count[p] == rank:
                                left -= 1


@njit(cache=True)
def levels_of_points(points, cells, centers, radii, axes, aspect, periodic, phases, background,
                     reach, out):  # fmt: skip
    """The level sets of the visible parts of the leaves of each phase (columns of ``out``)
    at the points of :func:`cover_of_points`: for each phase, the minimum over its leaves
    ``i`` of ``max(d_i, -min_{j < i} d_j)``, ``d`` the signed distance to a leaf (the
    ellipsoidal radius minus one times the smallest semi-axis for spheroids: a lower bound
    of the distance outside, 1-Lipschitz), and ``-min_j d_j`` too for the ``background``
    phase (the uncovered space; -1: none); within ``[-reach, reach]``."""
    origin, size, shape, inside, first = cells
    sphere = aspect == 1.0
    lowest = np.full(len(points), np.inf)
    out[:] = np.inf
    left = len(points)
    longest = radii.max() * max(1.0, aspect)
    lo = np.empty(3, dtype=np.int64)
    hi = np.empty(3, dtype=np.int64)
    for s in range(len(radii)):
        if left == 0:  # the leaves below are hidden beyond the reach
            break
        r = radii[s]
        near = (r if sphere else longest) + reach
        _cells_near(centers[s], near, origin, size, shape, periodic, lo, hi)
        for i in range(lo[0], hi[0] + 1):
            for j in range(lo[1], hi[1] + 1):
                for k in range(lo[2], hi[2] + 1):
                    b = (i % shape[0] * shape[1] + j % shape[1]) * shape[2] + k % shape[2]
                    for p in inside[first[b] : first[b + 1]]:
                        if lowest[p] <= -reach:
                            continue
                        d2, t = _from_leaf(points[p], centers[s], axes[0 if sphere else s],
                                           sphere, size, shape, periodic)  # fmt: skip
                        if d2 > near * near:
                            continue
                        if sphere:
                            d = math.sqrt(d2) - r
                        else:
                            q = (d2 - t * t) / (r * r) + t * t / (aspect * aspect * r * r)
                            d = (math.sqrt(q) - 1.0) * r * min(1.0, aspect)
                        ph = phases[s]
                        out[p, ph] = min(out[p, ph], max(d, -lowest[p]))
                        if d < lowest[p]:
                            lowest[p] = d
                            if d <= -reach:
                                left -= 1
    for p in range(len(points)):
        if background >= 0:
            out[p, background] = min(out[p, background], -lowest[p])
        for ph in range(out.shape[1]):
            out[p, ph] = min(max(out[p, ph], -reach), reach)


@njit(cache=True)
def transparent_cover(centers, radii, values, alpha, lower, spacing, shape, periodic, z, w, tol):
    """Transparent leaves (spheres) in their order of fall backwards (the first on top):
    each leaf covering a voxel centre whose weight ``w`` exceeds ``tol`` adds ``alpha * w``
    times its value to the field ``z`` and multiplies the weight by ``1 - alpha``; returns
    the number of voxels whose weight still exceeds ``tol``."""
    n = np.array([shape[0], shape[1], shape[2]], dtype=np.int64)
    length = np.array([n[0] * spacing[0], n[1] * spacing[1], n[2] * spacing[2]])
    keep = 1.0 - alpha
    left = 0
    for i in range(n[0]):
        for j in range(n[1]):
            for k in range(n[2]):
                if w[i, j, k] > tol:
                    left += 1
    lo = np.empty(3, dtype=np.int64)
    hi = np.empty(3, dtype=np.int64)
    for s in range(len(radii)):
        if left == 0:
            break
        r = radii[s]
        r2 = r * r
        for a in range(3):
            lo[a] = math.ceil((centers[s, a] - r - lower[a]) / spacing[a] - 0.5)
            hi[a] = math.floor((centers[s, a] + r - lower[a]) / spacing[a] - 0.5)
            if not periodic:
                lo[a] = max(lo[a], 0)
                hi[a] = min(hi[a], n[a] - 1)
            elif hi[a] - lo[a] >= n[a]:
                hi[a] = lo[a] + n[a] - 1
        for i in range(lo[0], hi[0] + 1):
            dx = _offset(i, 0, s, centers, lower, spacing, length[0], periodic)
            ii = i % n[0] if periodic else i
            for j in range(lo[1], hi[1] + 1):
                dy = _offset(j, 1, s, centers, lower, spacing, length[1], periodic)
                d2 = dx * dx + dy * dy
                if d2 > r2:
                    continue
                jj = j % n[1] if periodic else j
                for k in range(lo[2], hi[2] + 1):
                    dz = _offset(k, 2, s, centers, lower, spacing, length[2], periodic)
                    if d2 + dz * dz > r2:
                        continue
                    kk = k % n[2] if periodic else k
                    weight = w[ii, jj, kk]
                    if weight > tol:
                        z[ii, jj, kk] += alpha * weight * values[s]
                        w[ii, jj, kk] = weight * keep
                        if weight * keep <= tol:
                            left -= 1
    return left


@njit(cache=True)
def mth_cover(centers, radii, axes, aspect, rank, first, lower, spacing, shape, periodic, out,
              count, last):  # fmt: skip
    """Dead leaves of rank ``rank`` (Jeulin 2021, §11.7): give each voxel of ``out`` (-1: not
    yet) the index (from ``first``) of the ``rank``-th leaf containing its centre, counting
    in ``count`` the leaves found so far and keeping in ``last`` the latest of them; returns
    the number of voxels still short of ``rank`` leaves. The leaves are spheres, or
    spheroids as in :func:`first_cover`."""
    n = np.array([shape[0], shape[1], shape[2]], dtype=np.int64)
    length = np.array([n[0] * spacing[0], n[1] * spacing[1], n[2] * spacing[2]])
    sphere = aspect == 1.0
    left = 0
    for i in range(n[0]):
        for j in range(n[1]):
            for k in range(n[2]):
                if out[i, j, k] < 0:
                    left += 1
    lo = np.empty(3, dtype=np.int64)
    hi = np.empty(3, dtype=np.int64)
    half = np.empty(3)
    for s in range(len(radii)):
        if left == 0:
            break
        r = radii[s]
        r2 = r * r
        c2 = (aspect * r) ** 2
        for a in range(3):
            u2 = 0.0 if sphere else axes[s, a] ** 2
            half[a] = r if sphere else math.sqrt(r2 * (1.0 - u2) + c2 * u2)
            lo[a] = math.ceil((centers[s, a] - half[a] - lower[a]) / spacing[a] - 0.5)
            hi[a] = math.floor((centers[s, a] + half[a] - lower[a]) / spacing[a] - 0.5)
            if not periodic:
                lo[a] = max(lo[a], 0)
                hi[a] = min(hi[a], n[a] - 1)
            elif hi[a] - lo[a] >= n[a]:
                hi[a] = lo[a] + n[a] - 1
        for i in range(lo[0], hi[0] + 1):
            dx = _offset(i, 0, s, centers, lower, spacing, length[0], periodic)
            ii = i % n[0] if periodic else i
            for j in range(lo[1], hi[1] + 1):
                dy = _offset(j, 1, s, centers, lower, spacing, length[1], periodic)
                d2 = dx * dx + dy * dy
                if sphere and d2 > r2:
                    continue
                jj = j % n[1] if periodic else j
                for k in range(lo[2], hi[2] + 1):
                    dz = _offset(k, 2, s, centers, lower, spacing, length[2], periodic)
                    if sphere:
                        if d2 + dz * dz > r2:
                            continue
                    else:
                        t = dx * axes[s, 0] + dy * axes[s, 1] + dz * axes[s, 2]
                        if (d2 + dz * dz - t * t) / r2 + t * t / c2 > 1.0:
                            continue
                    kk = k % n[2] if periodic else k
                    if out[ii, jj, kk] < 0:
                        count[ii, jj, kk] += 1
                        last[ii, jj, kk] = first + s
                        if count[ii, jj, kk] == rank:
                            out[ii, jj, kk] = first + s
                            left -= 1
    return left
