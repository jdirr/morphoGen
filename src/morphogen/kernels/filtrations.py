"""The cells of a growing family of sets of voxels, counted at all its levels in one pass over
the image. Each voxel enters at a level of its own, an integer; a pair of voxels, a 2 x 2
square or a 2 x 2 x 2 cube of voxels enters with the last of its voxels, at the largest of
their levels. One histogram of these levels for each kind of cell, summed from the first
level on, holds the number of cells of every set of the family: the counts of the Euler
characteristics of the sets and of their plane sections, and the pairs of voxels along the 13
directions of the grid, whose complement among the pairs of the image are the crossings of
Crofton's formula. The time does not depend on the number of levels.
"""

from __future__ import annotations

import numpy as np
from numba import njit

#: The kinds of cells, the rows of :func:`count_cells`: the voxels; their pairs along the
#: directions of :data:`morphogen.analysis.surface.DIRECTIONS_13`, in its order (the first
#: three are the edges along the axes); the squares normal to x, y and z; the cubes
VOXELS, PAIRS, SQUARES, CUBES = 0, 1, 14, 17


@njit(cache=True, inline="always")
def _cells_at(h, a0, b0, c0, d0, a1, b1, c1, d1, low):
    """The cells of the 2 x 2 x 2 block of a voxel added to the histograms: the levels of its
    corners, ``a`` at (0, 0), ``b`` at (0, 1), ``c`` at (1, 0) and ``d`` at (1, 1) along x and
    y, then 0 or 1 along z; ``low`` the largest of the four at 0. Returns that of the four at
    1, the ``low`` of the next voxel."""
    h[0, a0] += 1
    h[1, max(a0, c0)] += 1  # (1, 0, 0)
    h[2, max(a0, b0)] += 1  # (0, 1, 0)
    h[3, max(a0, a1)] += 1  # (0, 0, 1)
    h[4, max(a0, d0)] += 1  # (1, 1, 0)
    h[5, max(b0, c0)] += 1  # (1, -1, 0)
    xz, zx = max(a0, c1), max(a1, c0)
    h[6, xz] += 1  # (1, 0, 1)
    h[7, zx] += 1  # (1, 0, -1)
    yz, zy = max(a0, b1), max(a1, b0)
    h[8, yz] += 1  # (0, 1, 1)
    h[9, zy] += 1  # (0, 1, -1)
    h[10, max(a0, d1)] += 1  # (1, 1, 1)
    h[11, max(a1, d0)] += 1  # (1, 1, -1)
    h[12, max(b0, c1)] += 1  # (1, -1, 1)
    h[13, max(c0, b1)] += 1  # (-1, 1, 1)
    h[14, max(yz, zy)] += 1  # the square normal to x
    h[15, max(xz, zx)] += 1  # to y
    h[16, low] += 1  # to z
    high = max(max(a1, b1), max(c1, d1))
    h[17, max(low, high)] += 1
    return high


@njit(cache=True, nogil=True)
def count_cells(level, count, periodic):
    """The cells of each kind (:data:`VOXELS`, :data:`PAIRS`, :data:`SQUARES`,
    :data:`CUBES`) of the sets ``{level <= l}``, ``l`` from 0 to ``count - 1`` (18 x count),
    for the levels of the voxels of an image (``count``: never in the sets), the grid
    wrapping around its faces when ``periodic``."""
    n0, n1, n2 = level.shape
    h = np.zeros((18, count + 1), np.int64)
    out = np.full(n2, count, level.dtype)  # a row of voxels outside a box
    never = level.dtype.type(count)
    for i in range(n0):
        far_x = i + 1 == n0
        for j in range(n1):
            far_y = j + 1 == n1
            i1, j1 = 0 if far_x else i + 1, 0 if far_y else j + 1
            a = level[i, j]
            b = out if far_y and not periodic else level[i, j1]
            c = out if far_x and not periodic else level[i1, j]
            d = out if (far_x or far_y) and not periodic else level[i1, j1]
            a0, b0, c0, d0 = a[0], b[0], c[0], d[0]
            low = max(max(a0, b0), max(c0, d0))
            for k in range(1, n2):
                a1, b1, c1, d1 = a[k], b[k], c[k], d[k]
                low = _cells_at(h, a0, b0, c0, d0, a1, b1, c1, d1, low)
                a0, b0, c0, d0 = a1, b1, c1, d1
            if periodic:
                _cells_at(h, a0, b0, c0, d0, a[0], b[0], c[0], d[0], low)
            else:
                _cells_at(h, a0, b0, c0, d0, never, never, never, never, low)
    for kind in range(18):
        for m in range(1, count):
            h[kind, m] += h[kind, m - 1]
    return h[:, :count]
