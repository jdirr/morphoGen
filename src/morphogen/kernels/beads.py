"""Printed beads: rounded rectangles swept along the segments of the paths of a layer
(Numba kernels).

A bead lies flat in its layer: at the distance ``a`` of a point from its path, measured in
the plane, and ``b`` from the middle of the layer, measured along the height, its signed
distance is that to the rectangle ``w x h`` with corners rounded by the radius ``r``::

    q = (a - (w / 2 - r), b - (h / 2 - r)),   f = |max(q, 0)| + min(max(q_1, q_2), 0) - r

exact outside: its ends are half discs of the width ``w`` seen from above. The segments are
registered in the uniform grid of cells of :mod:`morphogen.kernels.raster` as capsules that
hold them. At a point, the smallest distance of the beads of each phase ``p`` lowers
``depth[p - 1]``; the deepest bead gives the phase and the label (its segment) of the point.

:func:`thin_gaps` finds the gaps between two beads thinner than the voxels they cross: the
cusps beside the height over which rounded beads touch, whose thin ends no sampling at the
centres of the voxels sees.

Loops over voxels are parallel over x-slices; each voxel is written by a single thread.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from morphogen.kernels.raster import _cell_of


@njit(cache=True)
def _evaluate(x, y, z, cell, offsets, items, start, end, width, height, corner, reach, label,
              phase, depth):  # fmt: skip
    """The beads at one point: ``depth[p - 1]`` lowered to the smallest signed distance of
    the beads of phase ``p``, and the distance, label and phase of the deepest bead."""
    best_f = np.inf
    best_label = -1
    best_phase = 0
    for k in range(offsets[cell], offsets[cell + 1]):
        s = items[k]
        b = abs(z - start[s, 2])
        if b > reach[s]:
            continue
        ax, ay = start[s, 0], start[s, 1]
        dx, dy = end[s, 0] - ax, end[s, 1] - ay
        dd = dx * dx + dy * dy
        t = 0.0
        if dd > 0.0:
            t = min(max(((x - ax) * dx + (y - ay) * dy) / dd, 0.0), 1.0)
        px = x - (ax + t * dx)
        py = y - (ay + t * dy)
        a2 = px * px + py * py
        if a2 > reach[s] * reach[s]:
            continue
        r = corner[s]
        q1 = math.sqrt(a2) - (0.5 * width[s] - r)
        q2 = b - (0.5 * height[s] - r)
        f = math.hypot(max(q1, 0.0), max(q2, 0.0)) + min(max(q1, q2), 0.0) - r
        p = phase[s]
        if f < depth[p - 1]:
            depth[p - 1] = f
        if f < best_f:
            best_f = f
            best_label = label[s]
            best_phase = p
    return best_f, best_label, best_phase


@njit(parallel=True, cache=True)
def bead_points(offsets, items, start, end, width, height, corner, reach, label, phase, band,
                matrix_label, cell_lo, cell_h, cell_n, points, out_phase, out_label,
                out_depth):  # fmt: skip
    """The beads at points (rows of ``points``): the phase and the label of the deepest bead
    that holds each point (0 and ``matrix_label`` outside them), and the smallest signed
    distance of the beads of each phase (``out_depth[p - 1]``, ``band`` beyond it)."""
    n_phases = out_depth.shape[0]
    for i in prange(points.shape[0]):
        depth = np.empty(n_phases)
        depth[:] = band
        x, y, z = points[i, 0], points[i, 1], points[i, 2]
        cell = _cell_of(x, y, z, cell_lo, cell_h, cell_n)
        f, lab, p = _evaluate(x, y, z, cell, offsets, items, start, end, width, height, corner,
                              reach, label, phase, depth)  # fmt: skip
        for q in range(n_phases):
            out_depth[q, i] = depth[q]
        out_phase[i] = p if f <= 0.0 else 0
        out_label[i] = lab if f <= 0.0 else matrix_label


@njit(parallel=True, cache=True)
def bead_grid(offsets, items, start, end, width, height, corner, reach, label, phase, band,
              matrix_label, cell_lo, cell_h, cell_n, grid_lo, spacing, grid_shape, out_phase,
              out_label, out_depth):  # fmt: skip
    """The beads at the voxel centres of a grid: the phase (uint8) and the label (int32) of
    the deepest bead, and the smallest signed distance of the beads of each phase
    (float32). The outputs of size 0 are not written."""
    n_phases = max(out_depth.shape[0], 1)
    for i in prange(grid_shape[0]):
        depth = np.empty(max(n_phases, 256))
        x = grid_lo[0] + (i + 0.5) * spacing[0]
        for j in range(grid_shape[1]):
            y = grid_lo[1] + (j + 0.5) * spacing[1]
            for k in range(grid_shape[2]):
                z = grid_lo[2] + (k + 0.5) * spacing[2]
                depth[:n_phases] = band
                cell = _cell_of(x, y, z, cell_lo, cell_h, cell_n)
                f, lab, p = _evaluate(x, y, z, cell, offsets, items, start, end, width, height,
                                      corner, reach, label, phase, depth)  # fmt: skip
                if out_phase.size:
                    out_phase[i, j, k] = p if f <= 0.0 else 0
                if out_label.size:
                    out_label[i, j, k] = lab if f <= 0.0 else matrix_label
                if out_depth.size:
                    for q in range(n_phases):
                        out_depth[q, i, j, k] = depth[q]


@njit(cache=True)
def _side(x, y, z, s, start, end, width, height, corner):
    """The signed distance of a point to the bead ``s`` and its gradient, the outward normal
    of the nearest side."""
    ax, ay = start[s, 0], start[s, 1]
    dx, dy = end[s, 0] - ax, end[s, 1] - ay
    dd = dx * dx + dy * dy
    t = 0.0
    if dd > 0.0:
        t = min(max(((x - ax) * dx + (y - ay) * dy) / dd, 0.0), 1.0)
    px, py, pz = x - (ax + t * dx), y - (ay + t * dy), z - start[s, 2]
    a, b = math.hypot(px, py), abs(pz)
    ux, uy = (px / a, py / a) if a > 0.0 else (0.0, 0.0)
    uz = 1.0 if pz >= 0.0 else -1.0
    r = corner[s]
    q1, q2 = a - (0.5 * width[s] - r), b - (0.5 * height[s] - r)
    if q1 > 0.0 and q2 > 0.0:
        d = math.hypot(q1, q2)
        return d - r, ux * q1 / d, uy * q1 / d, uz * q2 / d
    if q1 > q2:
        return q1 - r, ux, uy, 0.0
    return q2 - r, 0.0, 0.0, uz


@njit(parallel=True, cache=True)
def thin_gaps(offsets, items, start, end, width, height, corner, reach, label, phase, cell_lo,
              cell_h, cell_n, grid_lo, spacing, grid_shape, out_gap, out_normal):  # fmt: skip
    """The voxels whose centre lies in a bead but that a gap between two beads crosses: the
    width of the widest such gap in ``out_gap`` (0 elsewhere) and its normal in
    ``out_normal``. The middle of the gap, from the centre of the voxel towards each bead that
    faces it, is outside all the beads and within the voxel (a middle on a face counts for
    the voxel above)."""
    size = math.sqrt(spacing[0] ** 2 + spacing[1] ** 2 + spacing[2] ** 2)
    for i in prange(grid_shape[0]):
        depth = np.empty(256)
        x = grid_lo[0] + (i + 0.5) * spacing[0]
        for j in range(grid_shape[1]):
            y = grid_lo[1] + (j + 0.5) * spacing[1]
            for k in range(grid_shape[2]):
                out_gap[i, j, k] = 0.0
                z = grid_lo[2] + (k + 0.5) * spacing[2]
                cell = _cell_of(x, y, z, cell_lo, cell_h, cell_n)
                own, f = -1, np.inf
                nx = ny = nz = 0.0
                for m in range(offsets[cell], offsets[cell + 1]):
                    g, gx, gy, gz = _side(x, y, z, items[m], start, end, width, height, corner)
                    if g < f:
                        own, f, nx, ny, nz = items[m], g, gx, gy, gz
                if own < 0 or f > 0.0 or -f > 0.5 * size:
                    continue
                for m in range(offsets[cell], offsets[cell + 1]):
                    s = items[m]
                    if s == own:
                        continue
                    g, gx, gy, gz = _side(x, y, z, s, start, end, width, height, corner)
                    if (f + g <= out_gap[i, j, k] or g > 1.5 * size
                            or nx * gx + ny * gy + nz * gz > -0.2):  # fmt: skip
                        continue
                    step = 0.5 * (g - f)  # to the middle of the gap, along the normal
                    mx, my, mz = x + step * nx, y + step * ny, z + step * nz
                    tie = 1e-6
                    if not (-0.5 <= (mx - x) / spacing[0] + tie < 0.5
                            and -0.5 <= (my - y) / spacing[1] + tie < 0.5
                            and -0.5 <= (mz - z) / spacing[2] + tie < 0.5):  # fmt: skip
                        continue
                    there = _cell_of(mx, my, mz, cell_lo, cell_h, cell_n)
                    depth[:] = np.inf
                    if _evaluate(mx, my, mz, there, offsets, items, start, end, width, height,
                                 corner, reach, label, phase, depth)[0] > 0.0:  # fmt: skip
                        out_gap[i, j, k] = f + g
                        out_normal[i, j, k, 0] = nx
                        out_normal[i, j, k, 1] = ny
                        out_normal[i, j, k, 2] = nz
