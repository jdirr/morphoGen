"""Exact Euclidean distance maps of sets of voxels, in a box or around a periodic one: the
square of the distance from the centre of each voxel to that of the nearest voxel of the set,
one axis after the other. Along the first axis it is read on each line; along the next ones,
``f(q) = min_p [g(p) + w (q - p)^2]`` of the map ``g`` before is the lower envelope of the
parabolas of the voxels of the line, built in one sweep (Felzenszwalb & Huttenlocher 2012).
Around a periodic axis the parabolas are repeated over half a period on each side, the
farthest that the nearest voxel can be. With a weight ``w`` of 1 the squares are whole
numbers, exact in floating point.
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True, inline="always")
def _along_line(inside, n, periodic, out):
    """The square of the distance, in voxels, to the nearest voxel of the set on a line."""
    first, last = -1, -1
    for q in range(n):
        if inside[q]:
            last = q
            if first < 0:
                first = q
    if first < 0:
        out[:n] = np.inf
        return
    before = np.inf  # the distance to the voxel of the set before, then to that after
    if periodic:
        before = float(n - 1 - last)
    for q in range(n):
        before = 0.0 if inside[q] else before + 1.0
        out[q] = before
    after = np.inf
    if periodic:
        after = float(first)
    for q in range(n - 1, -1, -1):
        after = 0.0 if inside[q] else after + 1.0
        nearest = min(out[q], after)
        out[q] = nearest * nearest


@njit(cache=True, inline="always")
def _envelope(g, n, w, periodic, foot, height, start, out):
    """``out[q] = min_p [g[p] + w (q - p)^2]``: the parabolas of the lower envelope from left to
    right, their feet, the heights there and the abscissa from which each is the lowest."""
    half = n // 2 if periodic else 0
    top = -1
    for p in range(-half, n + half):
        gp = g[p % n] if periodic else g[p]
        if gp == np.inf:
            continue
        s = -np.inf
        while top >= 0:
            v = foot[top]
            s = (gp - height[top] + w * (p * p - v * v)) / (2.0 * w * (p - v))
            if s > start[top]:
                break
            top -= 1
            s = -np.inf
        top += 1
        foot[top], height[top], start[top] = p, gp, s
    if top < 0:
        out[:n] = np.inf
        return
    k = 0
    for q in range(n):
        while k < top and start[k + 1] < q:
            k += 1
        step = q - foot[k]
        out[q] = height[k] + w * step * step


@njit(cache=True, nogil=True)
def squared_distances(inside, weights, periodic):
    """The square of the distance from each voxel to the nearest voxel of the set ``inside``
    (infinite when it is empty): ``weights`` the squares of the spacings of the voxels along
    the three axes, ``periodic`` whether each axis wraps around."""
    n0, n1, n2 = inside.shape
    d = np.empty((n0, n1, n2), np.float64)
    size = 2 * max(n0, n1, n2) + 2
    g, out = np.empty(size, np.float64), np.empty(size, np.float64)
    foot = np.empty(size, np.int64)
    height, start = np.empty(size, np.float64), np.empty(size, np.float64)
    for i in range(n0):
        for j in range(n1):
            _along_line(inside[i, j], n2, periodic[2], d[i, j])
            for k in range(n2):
                d[i, j, k] *= weights[2]
        if n1 > 1:
            for k in range(n2):
                for j in range(n1):
                    g[j] = d[i, j, k]
                _envelope(g, n1, weights[1], periodic[1], foot, height, start, out)
                for j in range(n1):
                    d[i, j, k] = out[j]
    if n0 > 1:
        for j in range(n1):
            for k in range(n2):
                for i in range(n0):
                    g[i] = d[i, j, k]
                _envelope(g, n0, weights[0], periodic[0], foot, height, start, out)
                for i in range(n0):
                    d[i, j, k] = out[i]
    return d


def distance_map(inside: np.ndarray, spacing=(1.0, 1.0, 1.0), periodic=False) -> np.ndarray:
    """The Euclidean distance from the centre of each voxel to that of the nearest voxel of the
    set ``inside`` (boolean, three axes), in the units of ``spacing``, around the box along
    the ``periodic`` axes (one flag, or one per axis); infinite when the set is empty. Voxels
    as long along every axis: the root of a whole number times their size."""
    inside = np.ascontiguousarray(inside, dtype=np.bool_)
    flags = np.broadcast_to(np.asarray(periodic, dtype=np.bool_), (3,)).copy()
    h = np.broadcast_to(np.asarray(spacing, dtype=np.float64), (3,)).copy()
    sizes = h[np.asarray(inside.shape) > 1]  # an axis of one voxel has no length
    if sizes.size == 0 or np.all(sizes == sizes[0]):
        unit = float(sizes[0]) if sizes.size else 1.0
        return unit * np.sqrt(squared_distances(inside, np.ones(3), flags))
    return np.sqrt(squared_distances(inside, h * h, flags))
