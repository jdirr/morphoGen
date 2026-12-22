"""Flooding trees of random functions (Jeulin 2021, §5.9.3): a function, flooded from its
lowest level, fills its catchment basins from their minima, the leaves of the tree; a node
joins two basins (or more) at the level where they first meet, their saddle. The trees of
the minima of ``-Z`` are those of the maxima of ``Z``. Random functions of primary functions
on Poisson points (the models of :mod:`morphogen.models.random_functions`) have locally
finite numbers of extrema, so their realizations give random trees; their probabilistic
properties are, the book says, an open question.

One of them follows from the univariate law: the apex of a primary function of a Boolean
random function of height ``H`` is a maximum when no other function exceeds ``H`` there, so
that the leaves of the tree of ``-Z`` number ``θ E[F(H)]`` per unit volume, ``F`` the law
of ``Z``, for primary functions peaked at their centres (:func:`boolean_maxima_density`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from morphogen._jit import njit


@njit(cache=True)
def _find(uf, p):
    root = p
    while uf[root] != root:
        root = uf[root]
    while uf[p] != root:  # path compression
        nxt = uf[p]
        uf[p] = root
        p = nxt
    return root


@njit(cache=True)
def _flood(values, order, shape, periodic):
    size = values.shape[0]
    dims = shape.shape[0]
    strides = np.ones(dims, np.int64)
    for a in range(dims - 2, -1, -1):
        strides[a] = strides[a + 1] * shape[a + 1]
    uf = -np.ones(size, np.int64)
    basin = -np.ones(size, np.int64)
    level = np.empty(2 * size, np.float64)
    parent = -np.ones(2 * size, np.int64)
    position = np.empty(2 * size, np.int64)
    n_nodes = 0
    leaves = 0
    roots = np.empty(2 * dims, np.int64)
    coord = np.empty(dims, np.int64)
    for p in order:
        rest = p
        for a in range(dims):
            coord[a] = rest // strides[a]
            rest -= coord[a] * strides[a]
        n_roots = 0
        for a in range(dims):
            for step in (-1, 1):
                c = coord[a] + step
                if c < 0 or c >= shape[a]:
                    if not periodic:
                        continue
                    c %= shape[a]
                q = p + (c - coord[a]) * strides[a]
                if uf[q] < 0:
                    continue
                r = _find(uf, q)
                new = True
                for k in range(n_roots):
                    if roots[k] == r:
                        new = False
                if new:
                    roots[n_roots] = r
                    n_roots += 1
        uf[p] = p
        if n_roots == 0:  # a minimum: a leaf
            level[n_nodes] = values[p]
            position[n_nodes] = p
            basin[p] = n_nodes
            n_nodes += 1
            leaves += 1
        elif n_roots == 1:
            uf[p] = roots[0]
        else:  # basins meet: a node at this level
            level[n_nodes] = values[p]
            position[n_nodes] = p
            for k in range(n_roots):
                parent[basin[roots[k]]] = n_nodes
                uf[roots[k]] = p
            basin[p] = n_nodes
            n_nodes += 1
    return level[:n_nodes], parent[:n_nodes], position[:n_nodes], leaves


@dataclass(frozen=True)
class FloodingTree:
    """The flooding tree of a function on a grid: for each node its level (a leaf: its
    minimum; another node: the level where its basins meet), its parent (-1: the root) and
    the flat index of its voxel; the leaves come before the nodes that join them."""

    levels: np.ndarray
    parents: np.ndarray
    positions: np.ndarray
    n_leaves: int
    shape: tuple[int, ...]

    @property
    def leaves(self) -> np.ndarray:
        """The indices of the leaves (the regional minima)."""
        children = np.bincount(self.parents[self.parents >= 0], minlength=len(self.levels))
        return np.flatnonzero(children == 0)

    def children(self) -> np.ndarray:
        """The number of children of each node (0 for the leaves, 2 for most joins)."""
        return np.bincount(self.parents[self.parents >= 0], minlength=len(self.levels))

    def depths(self) -> np.ndarray:
        """The number of joins between each node and its root."""
        out = np.zeros(len(self.levels), dtype=np.int64)
        for i in range(len(self.levels) - 1, -1, -1):  # parents come after their children
            p = self.parents[i]
            out[i] = 0 if p < 0 else out[p] + 1
        return out


def flooding_tree(field, *, periodic: bool = True, maxima: bool = False) -> FloodingTree:
    """The flooding tree of a field on a grid (2 or 3 dimensions; an image's data or an
    array), its voxels joined to their face neighbours, periodic or not: the minima are its
    leaves (``maxima``: the tree of ``-field``, whose leaves are the maxima)."""
    data = np.asarray(getattr(field, "data", field), dtype=float)
    data = np.squeeze(data) if data.ndim == 3 and 1 in data.shape else data
    values = (-data if maxima else data).ravel()
    order = np.argsort(values, kind="stable")
    shape = np.asarray(data.shape, dtype=np.int64)
    levels, parents, positions, leaves = _flood(values, order, shape, bool(periodic))
    if maxima:
        levels = -levels
    return FloodingTree(levels, parents, positions, int(leaves), tuple(int(n) for n in shape))


def boolean_maxima_density(model) -> float:
    """The maxima per unit volume of a Boolean random function of primary functions peaked at
    their centres (cones, paraboloids, half spheres, on points): ``θ E[F(H)]``, the apexes
    that no other function exceeds."""
    theta = float(model.theta)
    heights = model.height if model.height is not None else model.radius
    x, w = heights.quadrature(256)
    return theta * float(np.sum(w * model.distribution(x)) / np.sum(w))


__all__ = ["FloodingTree", "boolean_maxima_density", "flooding_tree"]
