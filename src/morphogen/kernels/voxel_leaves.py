"""Dead leaves of grains given as sets of voxels: the perfect simulation of a dead leaves
tessellation on a lattice (Kendall & Thönnes 1999), each new leaf falling under those
already there, until every cell is covered, and the classes of a realization cut out as
the grains of the next generation (Jeulin 2021, §11.2.9).

A grain is the array of the integer offsets of its cells from its germ; a library of
grains is their concatenation with the start of each (``starts``, one more than the
grains)."""

from __future__ import annotations

import numpy as np

from morphogen._jit import njit


@njit(cache=True)
def _stamp(labels, shape, periodic, centres, grains, offsets, starts, first):
    """Lay the leaves ``first, first + 1, ...`` (centres, grains) under those already
    there: each cell takes the first leaf that covers it. Returns the cells covered."""
    nx, ny, nz = shape[0], shape[1], shape[2]
    covered = 0
    for j in range(centres.shape[0]):
        g = grains[j]
        cx, cy, cz = centres[j, 0], centres[j, 1], centres[j, 2]
        for k in range(starts[g], starts[g + 1]):
            x = cx + offsets[k, 0]
            y = cy + offsets[k, 1]
            z = cz + offsets[k, 2]
            if periodic:
                x %= nx
                y %= ny
                z %= nz
            elif x < 0 or y < 0 or z < 0 or x >= nx or y >= ny or z >= nz:
                continue
            i = (x * ny + y) * nz + z
            if labels[i] < 0:
                labels[i] = first + j
                covered += 1
    return covered


def dead_leaves(shape, offsets, starts, rng, *, periodic: bool = True, batch: int | None = None):
    """A dead leaves tessellation of the lattice ``shape`` by grains drawn uniformly from
    the library: the label of each cell (the index of its leaf), the integer centres and
    the grains of the leaves (only the leaves laid are returned)."""
    shape = np.asarray(shape, dtype=np.int64)
    n = int(np.prod(shape))
    labels = np.full(n, -1, dtype=np.int64)
    sizes = np.diff(starts)
    mean = max(float(np.mean(sizes)), 1.0)
    remaining = n
    centres, grains = [], []
    laid = 0
    while remaining > 0:
        m = batch or int(max(64, min(200_000, 2.0 * remaining / mean)))
        c = np.column_stack([rng.integers(0, int(s), m) for s in shape]).astype(np.int64)
        g = rng.integers(0, len(sizes), m).astype(np.int64)
        remaining -= _stamp(labels, shape, periodic, c, g, offsets, starts, laid)
        centres.append(c)
        grains.append(g)
        laid += m
        if laid > 50 * n:  # grains of no cell, a guard
            raise RuntimeError("dead leaves: the grains do not cover the lattice")
    centres = np.concatenate(centres)
    grains = np.concatenate(grains)
    return labels.reshape(tuple(int(s) for s in shape)), centres, grains


def classes(labels, centres, shape):
    """The visible classes of a periodic realization as grains: for each leaf seen, the
    offsets of its cells from its centre (the minimum image). Returns ``(offsets,
    starts)``."""
    shape = np.asarray(shape, dtype=np.int64)
    flat = labels.ravel()
    order = np.argsort(flat, kind="stable")
    sorted_labels = flat[order]
    cut = np.flatnonzero(np.diff(sorted_labels)) + 1
    groups = np.split(order, cut)
    leaves = sorted_labels[np.concatenate([[0], cut])] if len(flat) else np.empty(0, np.int64)
    coords = np.column_stack(np.unravel_index(np.arange(len(flat)), tuple(shape)))
    pieces, starts = [], [0]
    for leaf, idx in zip(leaves, groups, strict=True):
        d = coords[idx] - centres[leaf]
        d -= shape * np.round(d / shape).astype(np.int64)
        pieces.append(d)
        starts.append(starts[-1] + len(d))
    return np.ascontiguousarray(np.concatenate(pieces), dtype=np.int64), np.asarray(
        starts, dtype=np.int64
    )


def masks(grain_offsets: list[np.ndarray]):
    """The library of a list of grains (each an ``(m, 3)`` array of integer offsets)."""
    starts = np.concatenate([[0], np.cumsum([len(g) for g in grain_offsets])]).astype(np.int64)
    return np.ascontiguousarray(np.concatenate(grain_offsets), dtype=np.int64), starts


def ball_offsets(radius_cells: float, shift=(0.0, 0.0, 0.0)) -> np.ndarray:
    """The cells of the lattice whose centres lie in the ball of radius ``radius_cells``
    (in cells) about a point ``shift`` away from the centre of a cell: a random ``shift``
    in the cell makes the number of cells the volume of the ball on average."""
    r = int(np.ceil(radius_cells)) + 1
    g = np.arange(-r, r + 1)
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    sx, sy, sz = shift
    inside = (x - sx) ** 2 + (y - sy) ** 2 + (z - sz) ** 2 <= radius_cells * radius_cells
    return np.column_stack([x[inside], y[inside], z[inside]]).astype(np.int64)


def cube_offsets(side_cells: float, angle: float, shift=(0.0, 0.0, 0.0)) -> np.ndarray:
    """The cells of a cube of side ``side_cells`` (in cells), its axis along ``z``, turned
    by ``angle`` about it, its centre ``shift`` away from the centre of a cell."""
    h = side_cells / 2.0
    r = int(np.ceil(h * np.sqrt(2.0))) + 1
    g = np.arange(-r, r + 1)
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    sx, sy, sz = shift
    c, s = np.cos(angle), np.sin(angle)
    u = c * (x - sx) + s * (y - sy)
    v = -s * (x - sx) + c * (y - sy)
    inside = (np.abs(u) <= h) & (np.abs(v) <= h) & (np.abs(z - sz) <= h)
    return np.column_stack([x[inside], y[inside], z[inside]]).astype(np.int64)
