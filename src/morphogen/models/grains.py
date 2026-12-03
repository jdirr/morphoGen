"""Grains inside grains: the helpers of the structures that divide the grains of a
polycrystal into finer units (the cores and shells of powder particles, the packets, blocks and
laths of martensite, the colonies and lamellae of pearlite and of titanium alloys).

A unit of a parent is the set of the points of the parent nearest one of its germs (a Voronoi
tessellation constrained to the parent): :func:`nearest_of_parent` finds, for each point, the
nearest germ among those of its parent, by the k nearest germs of all parents, doubling k for
the points whose parent has none among them. :func:`slab_index` cuts a parent into parallel
slabs of given widths along a normal (lamellae, laths): the index of the slab of each point and
its distance to the nearest face of its slab.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from morphogen import settings


def periodic_tree(points, lower, lengths, periodic: bool) -> tuple[cKDTree, np.ndarray]:
    """A k-d tree of points in a box (wrapped into it when periodic), and the points as stored."""
    p = np.asarray(points, dtype=float).reshape(-1, 3) - np.asarray(lower, dtype=float)
    if periodic:
        lengths = np.asarray(lengths, dtype=float)
        p = np.mod(p, lengths)
        p[p >= lengths] = 0.0
        return cKDTree(p, boxsize=lengths), p
    return cKDTree(p), p


def query_points(points, lower, lengths, periodic: bool) -> np.ndarray:
    """Points in the frame of :func:`periodic_tree`."""
    p = np.asarray(points, dtype=float).reshape(-1, 3) - np.asarray(lower, dtype=float)
    if periodic:
        lengths = np.asarray(lengths, dtype=float)
        p = np.mod(p, lengths)
        p[p >= lengths] = 0.0
    return p


def nearest_of_parent(tree: cKDTree, germ_parents, query, parents, k0: int = 8) -> np.ndarray:
    """For each query point (in the frame of the tree), the index of the nearest germ whose
    parent is the parent of the point (-1 when its parent has none)."""
    germ_parents = np.asarray(germ_parents)
    parents = np.asarray(parents)
    n = len(query)
    out = np.full(n, -1, dtype=np.int64)
    m = tree.n
    if m == 0 or n == 0:
        return out
    todo = np.arange(n)
    k = min(k0, m)
    while todo.size:
        _, idx = tree.query(query[todo], k=k, workers=settings.workers())
        idx = np.asarray(idx).reshape(len(todo), -1)
        match = germ_parents[np.minimum(idx, m - 1)] == parents[todo][:, None]
        match &= idx < m
        found = match.any(axis=1)
        first = np.argmax(match, axis=1)
        out[todo[found]] = idx[found, first[found]]
        if k >= m:
            break
        todo = todo[~found]
        k = min(2 * k, m)
    return out
