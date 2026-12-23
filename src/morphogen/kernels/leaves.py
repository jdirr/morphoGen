"""The first leaf over every voxel centre, or the next ones (perfect simulation of dead leaves):
spheres, or spheroids of a given aspect ratio about their axes; the same at any points, with the
level sets of what is visible of the leaves; and the field of transparent leaves, accumulated in
their order of fall."""

from __future__ import annotations

import math

import numpy as np

from morphogen._jit import njit


@njit(cache=True, inline="always")
def _voxels_within(center, half, lower, spacing, n):
    """The first and the last of the ``n`` voxels of an axis of a grid whose centres are within
    ``half`` of a coordinate (none: the last before the first)."""
    first = math.ceil((center - half - lower) / spacing - 0.5)
    last = math.floor((center + half - lower) / spacing - 0.5)
    return max(first, 0), min(last, n - 1)


@njit(cache=True)
def cover_of_voxels(centers, radii, axes, aspect, numbers, rank, lower, spacing, out, count,
                    last):  # fmt: skip
    """The leaves seen from above on the voxels of a grid (from ``lower``, of sides ``spacing``):
    give each voxel of ``out`` (-1: not yet) the number of the ``rank``-th leaf that contains its
    centre, in the order of the leaves (rank 1: the first; dead leaves of rank ``m``: Jeulin 2021,
    §11.7), and return the number of voxels still without. The leaves are spheres of radii
    ``radii`` (``aspect`` 1), or spheroids of equatorial semi-axes ``radii`` and polar semi-axes
    ``aspect * radii`` along the unit ``axes``; those of a periodic box come with their images, one
    after the other and of the same number (``numbers``). For a rank above 1, ``count`` holds the
    number of leaves found over each voxel, each once whatever its images, and ``last`` the latest
    of them."""
    n0, n1, n2 = out.shape
    sphere = aspect == 1.0
    left = 0
    for i in range(n0):
        for j in range(n1):
            for k in range(n2):
                if out[i, j, k] < 0:
                    left += 1
    lo = np.empty(3, dtype=np.int64)
    hi = np.empty(3, dtype=np.int64)
    for s in range(len(radii)):
        if left == 0:
            break
        r = radii[s]
        r2 = r * r
        c2 = (aspect * r) ** 2
        number = numbers[s]
        for a in range(3):
            half = r
            if not sphere:
                u2 = axes[s, a] ** 2
                half = math.sqrt(r2 * (1.0 - u2) + c2 * u2)
            lo[a], hi[a] = _voxels_within(centers[s, a], half, lower[a], spacing[a], out.shape[a])
        for i in range(lo[0], hi[0] + 1):
            dx = lower[0] + (i + 0.5) * spacing[0] - centers[s, 0]
            for j in range(lo[1], hi[1] + 1):
                dy = lower[1] + (j + 0.5) * spacing[1] - centers[s, 1]
                d2 = dx * dx + dy * dy
                if sphere and d2 > r2:
                    continue
                for k in range(lo[2], hi[2] + 1):
                    if out[i, j, k] >= 0:
                        continue
                    dz = lower[2] + (k + 0.5) * spacing[2] - centers[s, 2]
                    if sphere:
                        if d2 + dz * dz > r2:
                            continue
                    else:
                        t = dx * axes[s, 0] + dy * axes[s, 1] + dz * axes[s, 2]
                        if (d2 + dz * dz - t * t) / r2 + t * t / c2 > 1.0:
                            continue
                    if rank > 1:
                        if last[i, j, k] == number:  # another image of the same leaf
                            continue
                        last[i, j, k] = number
                        count[i, j, k] += 1
                        if count[i, j, k] < rank:
                            continue
                    out[i, j, k] = number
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
def _from_sphere(point, center, size, shape, periodic):
    """The square of the distance of a point to the centre of a sphere (nearest image)."""
    d2 = 0.0
    for a in range(3):
        d = point[a] - center[a]
        if periodic:
            length = size[a] * shape[a]
            d -= length * math.floor(d / length + 0.5)
        d2 += d * d
    return d2


@njit(cache=True, inline="always")
def images_within(d, length, reach, periodic):
    """The first and the last of the periodic images of an offset ``d`` along an axis, ``length``
    apart, that are within ``reach``: the numbers of periods to add to it (none within: the last
    before the first; 0 and 0 if not ``periodic``)."""
    if not periodic:
        return 0, 0
    return math.ceil((-reach - d) / length), math.floor((reach - d) / length)


@njit(cache=True, inline="always")
def _from_spheroid(point, center, axis, r2, c2, reach, size, shape, periodic):
    """The square of the gauge of a spheroid at a point (1 on it): the least of those of its
    periodic images whose centres are within ``reach`` of the point (inf: none)."""
    x, y, z = point[0] - center[0], point[1] - center[1], point[2] - center[2]
    lx, ly, lz = size[0] * shape[0], size[1] * shape[1], size[2] * shape[2]
    least = np.inf
    first, last = images_within(x, lx, reach, periodic)
    for i in range(first, last + 1):
        dx = x + i * lx
        first_j, last_j = images_within(y, ly, reach, periodic)
        for j in range(first_j, last_j + 1):
            dy = y + j * ly
            first_k, last_k = images_within(z, lz, reach, periodic)
            for k in range(first_k, last_k + 1):
                dz = z + k * lz
                d2 = dx * dx + dy * dy + dz * dz
                if d2 <= reach * reach:
                    t = dx * axis[0] + dy * axis[1] + dz * axis[2]
                    least = min(least, (d2 - t * t) / r2 + t * t / c2)
    return least


@njit(cache=True)
def cover_of_points(points, cells, centers, radii, axes, aspect, periodic, rank, out):
    """Give each point of ``out`` the index of the ``rank``-th leaf containing it (the last
    one if fewer do; left as it is where none does). The leaves are those of
    :func:`cover_of_voxels`; ``cells``: the points by the cells of a grid (its origin, the sides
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
                        if sphere:
                            d2 = _from_sphere(points[p], centers[s], size, shape, periodic)
                            covers = d2 <= r2
                        else:
                            q = _from_spheroid(points[p], centers[s], axes[s], r2, c2, reach, size,
                                               shape, periodic)  # fmt: skip
                            covers = q <= 1.0
                        if covers:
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
                        if sphere:
                            d2 = _from_sphere(points[p], centers[s], size, shape, periodic)
                            if d2 > near * near:
                                continue
                            d = math.sqrt(d2) - r
                        else:
                            q = _from_spheroid(points[p], centers[s], axes[s], r * r,
                                               aspect * aspect * r * r, near, size, shape,
                                               periodic)  # fmt: skip
                            if q == np.inf:
                                continue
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
def transparent_cover(centers, radii, values, alpha, numbers, lower, spacing, z, w, last, tol):
    """Transparent leaves (spheres) in their order of fall backwards (the first on top) on the
    voxels of a grid: each leaf covering a voxel centre whose weight ``w`` exceeds ``tol`` adds
    ``alpha * w`` times its value to the field ``z`` and multiplies the weight by ``1 - alpha``;
    returns the number of voxels whose weight still exceeds ``tol``. The leaves of a periodic box
    come with their images, as in :func:`cover_of_voxels`; where some are wider than it, ``last``
    keeps the number of the latest leaf over each voxel (otherwise empty): each counts once."""
    n0, n1, n2 = w.shape
    keep = 1.0 - alpha
    wide = last.size > 0
    left = 0
    for i in range(n0):
        for j in range(n1):
            for k in range(n2):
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
            lo[a], hi[a] = _voxels_within(centers[s, a], r, lower[a], spacing[a], w.shape[a])
        for i in range(lo[0], hi[0] + 1):
            dx = lower[0] + (i + 0.5) * spacing[0] - centers[s, 0]
            for j in range(lo[1], hi[1] + 1):
                dy = lower[1] + (j + 0.5) * spacing[1] - centers[s, 1]
                d2 = dx * dx + dy * dy
                if d2 > r2:
                    continue
                for k in range(lo[2], hi[2] + 1):
                    weight = w[i, j, k]
                    if weight <= tol:
                        continue
                    dz = lower[2] + (k + 0.5) * spacing[2] - centers[s, 2]
                    if d2 + dz * dz > r2:
                        continue
                    if wide:
                        if last[i, j, k] == numbers[s]:  # another image of the same leaf
                            continue
                        last[i, j, k] = numbers[s]
                    z[i, j, k] += alpha * weight * values[s]
                    w[i, j, k] = weight * keep
                    if weight * keep <= tol:
                        left -= 1
    return left
