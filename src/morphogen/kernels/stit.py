"""The cells of a STIT tessellation found by its tree of divisions
(:mod:`morphogen.models.stit`).

The cells of a STIT in a window are the leaves of a binary tree: each internal node is a
cell divided by the plane ``{x: u . x = r}``, its first child the part where ``u . x < r``,
its second the part where ``u . x > r``. A point descends from the root to its leaf, and
the planes it meets on the way are those of the ancestors of its cell: their distances
bound the distance to its boundary (the nearest of them is the nearest face of the cell
that is not a face of the window). The phase of a cell is drawn from its random 64-bit key
(:func:`morphogen.kernels.hyperplanes.phase_of`), the same for every point of the cell.

The implicit function of a phase at a point looks across the planes of its ancestors
within a band: the point mirrored just beyond the foot of each plane falls in a cell whose
phase says what lies across that face.
"""

from __future__ import annotations

import numpy as np

from morphogen._jit import njit, prange
from morphogen.kernels.hyperplanes import phase_of


@njit(cache=True, inline="always")
def _side(x, normals, offsets, node):
    return (normals[node, 0] * x[0] + normals[node, 1] * x[1] + normals[node, 2] * x[2]
            - offsets[node])  # fmt: skip


@njit(cache=True)
def _leaf_of(x, normals, offsets, children, leaf):
    node = 0
    while children[node, 0] >= 0:
        node = children[node, 1] if _side(x, normals, offsets, node) > 0.0 else children[node, 0]
    return leaf[node]


@njit(parallel=True, cache=True)
def locate(points, normals, offsets, children, leaf, cells, nearest):
    """The cell (leaf index) of each point, and the distance to the nearest plane of the
    ancestors of its cell (``inf`` for the root alone)."""
    for p in prange(points.shape[0]):
        x = points[p]
        node = 0
        d = np.inf
        while children[node, 0] >= 0:
            s = _side(x, normals, offsets, node)
            if abs(s) < d:
                d = abs(s)
            node = children[node, 1] if s > 0.0 else children[node, 0]
        cells[p] = leaf[node]
        nearest[p] = d


@njit(parallel=True, cache=True)
def phases(cells, keys, cum, out):
    """The phase of each cell index (the key of its leaf)."""
    for p in prange(cells.shape[0]):
        out[p] = phase_of(keys[cells[p]], cum)


@njit(parallel=True, cache=True)
def functions(points, normals, offsets, children, leaf, keys, cum, band, step, out, nearest):
    """The implicit functions of the phases at points, within ``band``: ``out[p, k]``,
    negative in the phase of the cell of the point, ``-d`` for the nearest face across
    which the phase changes; positive elsewhere, ``d`` for the nearest face beyond which
    lies phase ``k``; ``±band`` beyond. ``nearest``: the distance to the nearest plane of
    the ancestors (the walls). ``step``: how far beyond a plane the mirrored point is."""
    nphase = out.shape[1]
    for p in prange(points.shape[0]):
        x = points[p]
        own = phase_of(keys[_leaf_of(x, normals, offsets, children, leaf)], cum)
        for k in range(nphase):
            out[p, k] = band
        out[p, own] = -band
        node = 0
        d = np.inf
        probe = np.empty(3)
        while children[node, 0] >= 0:
            s = _side(x, normals, offsets, node)
            a = abs(s)
            if a < d:
                d = a
            if a < band:
                shift = s + (step if s > 0.0 else -step)
                for c in range(3):
                    probe[c] = x[c] - shift * normals[node, c]
                other = phase_of(keys[_leaf_of(probe, normals, offsets, children, leaf)], cum)
                if other != own:
                    if a < out[p, other]:
                        out[p, other] = a
                    if -a > out[p, own]:
                        out[p, own] = -a
            node = children[node, 1] if s > 0.0 else children[node, 0]
        nearest[p] = d
