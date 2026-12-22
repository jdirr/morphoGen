"""Grains implanted one after the other, each kept or not by the state of the space at its
germ (Jeulin 2021, ch. 12): the sequential Cox Boolean models and the conditional dead
leaves; and the intact grains of the dead leaves (§11.3), each kept when no grain fallen
before it overlaps it.

The candidates come in their order of time. A candidate of type ``i`` (1 to n) whose germ
is in the state ``j`` is kept with the probability ``rates[j, i] / rate_max[i]``, the
state being, by ``mode``:

* 0: the type of the first kept grain covering the germ (0: none covers it);
* 1: the type of the last kept grain covering it;
* 2: the set of the types of the kept grains covering it (bit ``i - 1`` for the type
  ``i``; bit ``n`` when the germ lies in an initial set given beforehand).

The kept grains are found through a grid of cells at least as wide as the largest
radius, each holding the list of its kept grains.
"""

from __future__ import annotations

import math

import numpy as np

from morphogen._jit import njit


@njit(cache=True)
def _cell_axis(x, lower, size, ncell, periodic):
    """The index of the cell of a coordinate along an axis (clipped to the grid)."""
    c = math.floor((x - lower) / size)
    if periodic:
        return c % ncell
    return min(max(c, 0), ncell - 1)


@njit(cache=True)
def sequential_states(centers, radii, types, uniforms, rates, rate_max, mode, initial, lower,
                      lengths, periodic, n_types):  # fmt: skip
    """Keep each candidate (in its order) with the probability of its state (see the
    module): returns the mask of the kept candidates and the state of each candidate's
    germ when it came."""
    n = len(radii)
    kept = np.zeros(n, dtype=np.bool_)
    state = np.zeros(n, dtype=np.int64)
    rmax = 0.0
    for s in range(n):
        rmax = max(rmax, radii[s])
    size = np.empty(3)
    ncell = np.empty(3, dtype=np.int64)
    for a in range(3):
        ncell[a] = max(1, int(lengths[a] / max(rmax, 1e-300)))
        size[a] = lengths[a] / ncell[a]
    head = np.full(ncell[0] * ncell[1] * ncell[2], -1, dtype=np.int64)
    nxt = np.full(n, -1, dtype=np.int64)
    # the cells to visit around a cell, per axis: the three neighbours, or every cell
    # of an axis of fewer than three (periodic: each once)
    span = np.empty(3, dtype=np.int64)
    for a in range(3):
        span[a] = 3 if ncell[a] >= 3 else ncell[a]
    for s in range(n):
        x0, x1, x2 = centers[s, 0], centers[s, 1], centers[s, 2]
        c0 = _cell_axis(x0, lower[0], size[0], ncell[0], periodic)
        c1 = _cell_axis(x1, lower[1], size[1], ncell[1], periodic)
        c2 = _cell_axis(x2, lower[2], size[2], ncell[2], periodic)
        first = n
        last = -1
        mask = 0
        for i0 in range(span[0]):
            a0 = c0 - 1 + i0 if span[0] == 3 else i0
            if periodic:
                a0 %= ncell[0]
            elif a0 < 0 or a0 >= ncell[0]:
                continue
            for i1 in range(span[1]):
                a1 = c1 - 1 + i1 if span[1] == 3 else i1
                if periodic:
                    a1 %= ncell[1]
                elif a1 < 0 or a1 >= ncell[1]:
                    continue
                for i2 in range(span[2]):
                    a2 = c2 - 1 + i2 if span[2] == 3 else i2
                    if periodic:
                        a2 %= ncell[2]
                    elif a2 < 0 or a2 >= ncell[2]:
                        continue
                    g = head[(a0 * ncell[1] + a1) * ncell[2] + a2]
                    while g >= 0:
                        d0 = x0 - centers[g, 0]
                        d1 = x1 - centers[g, 1]
                        d2 = x2 - centers[g, 2]
                        if periodic:
                            d0 -= lengths[0] * math.floor(d0 / lengths[0] + 0.5)
                            d1 -= lengths[1] * math.floor(d1 / lengths[1] + 0.5)
                            d2 -= lengths[2] * math.floor(d2 / lengths[2] + 0.5)
                        if d0 * d0 + d1 * d1 + d2 * d2 <= radii[g] * radii[g]:
                            first = min(first, g)
                            last = max(last, g)
                            mask |= 1 << (types[g] - 1)
                        g = nxt[g]
        if mode == 0:
            st = types[first] if first < n else 0
        elif mode == 1:
            st = types[last] if last >= 0 else 0
        else:
            st = mask | (1 << n_types) if initial[s] else mask
        state[s] = st
        t = types[s]
        if uniforms[s] * rate_max[t] < rates[st, t]:
            kept[s] = True
            c = (c0 * ncell[1] + c1) * ncell[2] + c2
            nxt[s] = head[c]
            head[c] = s
    return kept, state


def intact_grains(centers, radii, order, lengths=None) -> np.ndarray:
    """The intact grains of a fall of spheres (Jeulin 2021, §11.3): each sphere is kept
    when no sphere fallen before it (``order``: smaller first) overlaps it, kept or not.
    ``lengths``: those of a periodic box (None: no periodicity). Returns the mask of the
    kept spheres."""
    from scipy.spatial import cKDTree

    centers = np.asarray(centers, dtype=float)
    radii = np.asarray(radii, dtype=float)
    order = np.asarray(order)
    n = len(radii)
    kept = np.ones(n, dtype=bool)
    if n < 2:
        return kept
    if lengths is not None:
        box = np.asarray(lengths, dtype=float)
        tree = cKDTree(np.mod(centers, box), boxsize=box)
    else:
        tree = cKDTree(centers)
    rmax = float(radii.max())
    chunk = 20000
    for s in range(0, n, chunk):
        idx = np.arange(s, min(n, s + chunk))
        lists = tree.query_ball_point(tree.data[idx], radii[idx] + rmax, return_sorted=False)
        counts = np.fromiter((len(c) for c in lists), dtype=np.int64, count=len(lists))
        if not counts.sum():
            continue
        other = np.concatenate([np.asarray(c, dtype=np.int64) for c in lists])
        mine = np.repeat(idx, counts)
        before = order[other] < order[mine]
        mine, other = mine[before], other[before]
        d = tree.data[mine] - tree.data[other]
        if lengths is not None:
            d -= box * np.round(d / box)
        overlap = np.einsum("ij,ij->i", d, d) < (radii[mine] + radii[other]) ** 2
        kept[np.unique(mine[overlap])] = False
    return kept
