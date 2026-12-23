"""What is near what in a box, through its faces if it is periodic: the images of an object near a
point or in another box, the points near an object by the cells of a grid."""

from __future__ import annotations

import math

import numpy as np

from morphogen._jit import njit


@njit(cache=True, inline="always")
def images_within(d, length, reach, periodic):
    """The first and the last of the periodic images of an offset ``d`` along an axis, ``length``
    apart, that are within ``reach``: the numbers of periods to add to it (none within: the last
    before the first; 0 and 0 if not ``periodic``)."""
    if not periodic:
        return 0, 0
    return math.ceil((-reach - d) / length), math.floor((reach - d) / length)


def points_by_cells(points, low, lengths, periodic: bool, side: float) -> tuple:
    """Points by the cells of a grid, for the kernels that go from each object to the points near
    it (:func:`cells_near`): the origin of the grid, the sides and the numbers of its cells, the
    points in the order of their cells and the first of each cell in it. The grid is that of the
    whole box, from ``low``, if it is periodic (the points come back into it), otherwise that of
    the points; its cells are about ``side`` wide, and no more than the points."""
    if periodic:
        at = np.mod(points - low, lengths)
        at[at >= lengths] = 0.0  # (rounded up to the far face)
        span = np.asarray(lengths, dtype=float)
    else:
        low, span = points.min(axis=0), np.ptp(points, axis=0)
        at = points - low
    side = max(side, float(span.max()) / np.cbrt(len(points)))
    shape = np.maximum(np.ceil(span / side), 1).astype(np.int64)
    size = np.where(span > 0.0, span, 1.0) / shape
    cell = np.minimum((at / size).astype(np.int64), shape - 1)
    cell = (cell[:, 0] * shape[1] + cell[:, 1]) * shape[2] + cell[:, 2]
    first = np.cumsum(np.bincount(cell + 1, minlength=int(np.prod(shape)) + 1))
    return np.asarray(low, dtype=float), size, shape, np.argsort(cell), first


@njit(cache=True, inline="always")
def cells_near(center, reach, origin, size, shape, periodic, lo, hi):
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


@njit(cache=True)
def images_in_box(centers, reach, low, high, lengths, periodic, once):
    """The objects that come to the box from ``low`` to ``high``, each within ``reach`` of its
    centre, with those of their images that do (``lengths`` apart along the axes, if
    ``periodic``; if ``once``, those that are the nearest to a point of the box along each axis
    alone): the number of the object and the place of its centre, the images of one after the
    other."""
    which = np.empty(len(centers), dtype=np.int64)
    places = np.empty((len(centers), 3))
    found = 0
    middle, half = 0.5 * (low + high), 0.5 * (high - low)
    most = 0.5 * lengths * (1.0 + 1e-9) if once else np.full(3, np.inf)
    for s in range(len(centers)):
        r = reach[s]
        x, y, z = centers[s, 0], centers[s, 1], centers[s, 2]
        dx, dy, dz = x - middle[0], y - middle[1], z - middle[2]
        first_i, last_i = images_within(dx, lengths[0], half[0] + min(r, most[0]), periodic)
        first_j, last_j = images_within(dy, lengths[1], half[1] + min(r, most[1]), periodic)
        first_k, last_k = images_within(dz, lengths[2], half[2] + min(r, most[2]), periodic)
        for i in range(first_i, last_i + 1):
            gx = max(abs(dx + i * lengths[0]) - half[0], 0.0)
            for j in range(first_j, last_j + 1):
                gy = max(abs(dy + j * lengths[1]) - half[1], 0.0)
                for k in range(first_k, last_k + 1):
                    gz = max(abs(dz + k * lengths[2]) - half[2], 0.0)
                    if gx * gx + gy * gy + gz * gz > r * r:
                        continue
                    if found == len(which):  # room for as many again
                        which = np.concatenate((which, np.empty_like(which)))
                        places = np.concatenate((places, np.empty_like(places)))
                    which[found] = s
                    places[found, 0] = x + i * lengths[0]
                    places[found, 1] = y + j * lengths[1]
                    places[found, 2] = z + k * lengths[2]
                    found += 1
    return which[:found], places[:found]
