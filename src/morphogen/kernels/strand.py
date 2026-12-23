"""Wires of stranded structures: circular sections swept along polylines (Numba kernels).

A wire is a polyline of segments of one radius; the tube of a polyline is the union of the
capsules of its segments (the segment and its round caps), whose signed distance at a
point is that to the nearest point of the polyline less the radius: exact, the round
caps joining the segments, and the pieces of a wire that leaves a periodic cell, and
enters it as another wire, joining across the faces. The segments are registered in the
uniform grid of cells of :mod:`morphogen.kernels.raster` as capsules whose radius is the
radius of the wire plus the band of the functions. At a point, the smallest distance of
the wires of each phase ``p`` lowers ``depth[p - 1]``; the deepest wire gives the phase
and the label (its segment) of the point; the matrix takes the points that no wire holds.

Loops over voxels are parallel over x-slices; each voxel is written by a single thread.
"""

from __future__ import annotations

import math

import numpy as np

from morphogen._jit import njit, prange
from morphogen.kernels.raster import _cell_of


@njit(cache=True)
def _evaluate(x, y, z, cell, offsets, items, start, end, radius, reach, label, phase, depth):
    """The wires at one point: ``depth[p - 1]`` lowered to the smallest signed distance of
    the wires of phase ``p`` (those beyond its length are not asked), and the distance, label
    and phase of the deepest wire."""
    best_f = np.inf
    best_label = -1
    best_phase = 0
    for k in range(offsets[cell], offsets[cell + 1]):
        s = items[k]
        ax, ay, az = start[s, 0], start[s, 1], start[s, 2]
        dx, dy, dz = end[s, 0] - ax, end[s, 1] - ay, end[s, 2] - az
        dd = dx * dx + dy * dy + dz * dz
        t = 0.0
        if dd > 0.0:
            t = ((x - ax) * dx + (y - ay) * dy + (z - az) * dz) / dd
            t = min(max(t, 0.0), 1.0)
        px = x - (ax + t * dx)
        py = y - (ay + t * dy)
        pz = z - (az + t * dz)
        d2 = px * px + py * py + pz * pz
        if d2 > reach[s] * reach[s]:
            continue
        f = math.sqrt(d2) - radius[s]
        p = phase[s]
        if p <= len(depth) and f < depth[p - 1]:
            depth[p - 1] = f
        if f < best_f:
            best_f = f
            best_label = label[s]
            best_phase = p
    return best_f, best_label, best_phase


@njit(parallel=True, cache=True)
def wire_points(
    offsets,
    items,
    start,
    end,
    radius,
    reach,
    label,
    phase,
    band,
    matrix_label,
    cell_lo,
    cell_h,
    cell_n,
    points,
    out_phase,
    out_label,
    out_depth,
):
    """The wires at points (rows of ``points``): the phase and the label of the deepest
    wire that holds each point (0 and ``matrix_label`` in the matrix), and the smallest
    signed distance of the wires of each phase (``out_depth[p - 1]``, ``band`` beyond
    it)."""
    n_phases = out_depth.shape[0]
    for i in prange(points.shape[0]):
        depth = np.empty(max(n_phases, 1))
        depth[:] = band
        x, y, z = points[i, 0], points[i, 1], points[i, 2]
        cell = _cell_of(x, y, z, cell_lo, cell_h, cell_n)
        f, lab, p = _evaluate(x, y, z, cell, offsets, items, start, end, radius, reach,
                              label, phase, depth)  # fmt: skip
        for q in range(n_phases):
            out_depth[q, i] = depth[q]
        if f <= 0.0:
            out_phase[i] = p
            out_label[i] = lab
        else:
            out_phase[i] = 0
            out_label[i] = matrix_label


@njit(parallel=True, cache=True)
def wire_grid(
    offsets,
    items,
    start,
    end,
    radius,
    reach,
    label,
    phase,
    band,
    matrix_label,
    cell_lo,
    cell_h,
    cell_n,
    grid_lo,
    spacing,
    grid_shape,
    out_phase,
    out_label,
    out_depth,
):
    """The wires at the voxel centres of a grid: the phase (uint8) and the label (int32;
    ``matrix_label`` in the matrix) of the deepest wire, and the smallest signed distance
    of the wires of each phase (``out_depth[p - 1]``, float32, ``band`` beyond it). The
    outputs of size 0 are not written."""
    n_phases = out_depth.shape[0] if out_depth.size else 1
    for i in prange(grid_shape[0]):
        depth = np.empty(n_phases)
        x = grid_lo[0] + (i + 0.5) * spacing[0]
        for j in range(grid_shape[1]):
            y = grid_lo[1] + (j + 0.5) * spacing[1]
            for k in range(grid_shape[2]):
                z = grid_lo[2] + (k + 0.5) * spacing[2]
                depth[:] = band
                cell = _cell_of(x, y, z, cell_lo, cell_h, cell_n)
                f, lab, p = _evaluate(x, y, z, cell, offsets, items, start, end, radius,
                                      reach, label, phase, depth)  # fmt: skip
                if out_phase.size:
                    out_phase[i, j, k] = p if f <= 0.0 else 0
                if out_label.size:
                    out_label[i, j, k] = lab if f <= 0.0 else matrix_label
                if out_depth.size:
                    for q in range(n_phases):
                        out_depth[q, i, j, k] = depth[q]
