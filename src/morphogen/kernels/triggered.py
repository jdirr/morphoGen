"""Germs born when a front comes near them, and the cells of their fronts
(:mod:`morphogen.models.triggered`).

Every front advances at the speed 1. A germ is born when the nearest front is at its own
``reach``: ``t_j = min_k (t_k + max(d(x_j, x_k) - r_j, 0))`` over the germs ``k`` born before it
and a first plane front. In space the births follow in time from the first one
(:func:`births`, Dijkstra's algorithm on the complete graph of the germs); in a periodic medium,
in the regime where each period repeats the last one an ``advance`` later, they are the values
of a (min, +) eigenproblem, solved among the likely parents of each germ (:func:`likely`) and
checked against all of them (:func:`improve`). The fronts reach a point at the least of ``t_k +
d(x, x_k)``: the voxels are taken by blocks, whose candidates are told from their centres
(:func:`cells`), as each of these functions varies no faster than the distance.

The germs of a periodic box lie in it (between 0 and its ``lengths``; 0 along an axis that has no
period); the first component of a point is not special: ``axis`` is that of the front.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange


@njit(cache=True)
def _power(v, p):
    """The term of a component in the sum of the norm (the component itself for the maximum)."""
    if p == 2.0:
        return v * v
    v = abs(v)
    if p == 1.0 or p == np.inf:
        return v
    return v**p


@njit(cache=True)
def _joined(a, b, p):
    """The two parts of the sum of a norm together."""
    return max(a, b) if p == np.inf else a + b


@njit(cache=True)
def _root(s, p):
    if p == 2.0:
        return math.sqrt(s)
    if p == 1.0 or p == np.inf:
        return s
    return s ** (1.0 / p)


@njit(cache=True)
def _across(x, germs, k, lengths, axis, p):
    """The part of the sum of the norm across the axis of the front, from the nearest image of
    the germ ``k``."""
    s = 0.0
    for a in range(germs.shape[1]):
        if a != axis:
            v = x[a] - germs[k, a]
            if lengths[a] > 0.0:
                if v > 0.5 * lengths[a]:
                    v -= lengths[a]
                elif v < -0.5 * lengths[a]:
                    v += lengths[a]
            s = _joined(s, _power(v, p), p)
    return s


@njit(cache=True)
def _stretch(advance, period, p):
    """How far behind a point lie, over their distance across the axis, the germs whose fronts
    come first when that of the whole crosses a ``period`` in the time ``advance``: where the
    distance to a germ grows with the way along the axis as fast as its birth comes earlier."""
    if p == 1.0:
        return 0.0
    if p == np.inf:
        return 1.0
    ratio = (advance / period) ** (p / (p - 1.0))
    return (ratio / max(1.0 - ratio, 1e-300)) ** (1.0 / p)


@njit(cache=True)
def _image(far, along, period):
    """The last image of a germ, in periods behind the one at ``along``, that lies no further than
    ``far`` behind a point: the best one if it is not the next (a convex function of its place).
    Ten million periods at most, for a front that hardly goes faster than those of its germs."""
    return max(math.floor((min(far, 1e7 * period) - along) / period), 0.0)


@njit(cache=True)
def births(germs, reach, first, p, birth, parent):
    """The births of the germs (rows of ``germs``) and the germ whose front gives each one birth
    (``parent``; -1: the first front, which would alone at the times ``first``)."""
    n, axes = germs.shape
    todo = np.arange(n)
    birth[:] = first
    parent[:] = -1
    left, nearest = n, 0
    for k in range(1, n):
        if birth[k] < birth[nearest]:
            nearest = k
    while left > 0:
        j = todo[nearest]
        left -= 1
        todo[nearest] = todo[left]
        nearest = 0
        for k in range(left):
            i = todo[k]
            s = 0.0
            for a in range(axes):
                s = _joined(s, _power(germs[i, a] - germs[j, a], p), p)
            t = birth[j] + max(_root(s, p) - reach[i], 0.0)
            if t < birth[i]:
                birth[i] = t
                parent[i] = j
            if birth[i] < birth[todo[nearest]]:
                nearest = k


@njit(cache=True, parallel=True)
def likely(germs, lengths, axis, p, gain, parent, turns, distance):
    """The likely parents of each germ of a period, the columns of ``parent`` after the first (the
    germ itself, one period behind): those from which the front loses the least, ``d - (1 - gain)
    dx`` for a parent ``dx`` behind; their ``turns``, periods behind, and their ``distance``."""
    n, count = parent.shape
    period = lengths[axis]
    for j in prange(n):
        score = np.full(count, np.inf)
        score[0] = -np.inf
        parent[j, :], turns[j, :], distance[j, :] = j, 1, period
        for k in range(n):
            along = germs[j, axis] - germs[k, axis]
            for m in (0, 1):
                dx = along + m * period
                if dx < -0.25 * period or (k == j and dx <= period):
                    continue
                if abs(dx) - (1.0 - gain) * dx >= score[count - 1]:
                    continue
                across = _across(germs[j], germs, k, lengths, axis, p)
                d = _root(_joined(across, _power(dx, p), p), p)
                s = d - (1.0 - gain) * dx
                if s >= score[count - 1]:
                    continue
                c = count - 1
                while score[c - 1] > s:
                    score[c] = score[c - 1]
                    parent[j, c], turns[j, c] = parent[j, c - 1], turns[j, c - 1]
                    distance[j, c] = distance[j, c - 1]
                    c -= 1
                score[c] = s
                parent[j, c], turns[j, c], distance[j, c] = k, m, d


@njit(cache=True, parallel=True)
def improve(germs, reach, lengths, axis, p, value, advance, slack, parent, turns, distance):
    """For each germ of a period the front that gives it birth first, among those of all the
    germs, if it does so earlier than ``value`` by more than ``slack`` (and the round-off): its
    ``parent``, the ``turns`` periods behind, and its ``distance``; elsewhere ``parent`` is -1."""
    n = len(germs)
    period = lengths[axis]
    stretch = _stretch(advance, period, p)
    for j in prange(n):
        best = value[j] - slack
        near = _power(reach[j], p)
        parent[j] = -1
        for k in range(n):
            along = germs[j, axis] - germs[k, axis]
            m = 0
            if along < -0.5 * period:
                along, m = along + period, 1
            elif along >= 0.5 * period:
                along, m = along - period, -1
            start = value[k] - m * advance
            least = start + abs(along)  # (each image lies at |along| or more)
            if along < 0.0:
                least = min(least, start - advance + along + period)
            if least - reach[j] >= best:
                continue
            across = _across(germs[j], germs, k, lengths, axis, p)
            far = _root(across, p) * stretch
            if across < near:  # (nearer than the reach, the further behind the better)
                far = max(far, reach[j] if p == np.inf else _root(near - across, p))
            step = _image(far, along, period)
            for s in (step, step + 1.0):
                d = _root(_joined(across, _power(along + s * period, p), p), p)
                t = start - s * advance + max(d - reach[j], 0.0)
                if t + 1e-15 * d < best:
                    best = t
                    parent[j], turns[j], distance[j] = k, m + int(s), d


@njit(cache=True)
def _arrival(x, germs, k, born, lengths, axis, advance, stretch, p):
    """The time at which the front of a germ, or of an image of it, reaches a point."""
    across = _across(x, germs, k, lengths, axis, p)
    along = x[axis] - germs[k, axis]
    period = lengths[axis]
    if period == 0.0:
        return born + _root(_joined(across, _power(along, p), p), p)
    if along >= 0.5 * period:
        along, born = along - period, born + advance
    out = born + _root(_joined(across, _power(along, p), p), p)
    after = born - advance + _root(_joined(across, _power(along + period, p), p), p)
    if after < out:
        step = _image(_root(across, p) * stretch, along, period)
        for s in (step, step + 1.0):
            d = _root(_joined(across, _power(along + s * period, p), p), p)
            out = min(out, born - s * advance + d)
    return out


@njit(cache=True)
def _block(corner, levels, size, lower, spacing, germs, birth, start, lengths, axis, advance, p,
           labels, times):  # fmt: skip
    """The cells of the block of ``2 ** levels`` voxels a side at ``corner``, halved down to the
    voxels. A block keeps, of the germs of the block it comes from, those that may win in it: at
    its centre their fronts come after the first one by no more than twice its half-diagonal.
    The voxels are taken in the order of Morton: the first one of each block is its corner."""
    n, axes = germs.shape
    plane = np.isfinite(start)
    stretch = 0.0 if lengths[axis] == 0.0 else _stretch(advance, lengths[axis], p)
    kept = np.empty((levels + 2, n), dtype=np.int64)
    kept[levels + 1] = np.arange(n)  # (the last row: all the germs)
    many = np.full(levels + 2, n)
    reached, x, low = np.empty(n), np.empty(3), np.empty(3, dtype=np.int64)
    for code in range(1 << (axes * levels)):
        low[:] = corner
        for bit in range(axes * levels):
            low[bit % axes] += ((code >> bit) & 1) << (bit // axes)
        if low[0] >= size[0] or low[1] >= size[1] or low[2] >= size[2]:
            continue
        level = 0  # the largest block whose corner is this voxel
        while level < levels and (code >> (axes * level)) & ((1 << axes) - 1) == 0:
            level += 1
        first, own = np.inf, -1
        while level >= 0:
            s = 0.0
            for a in range(axes):
                high = min(low[a] + (1 << level), size[a])
                x[a] = lower[a] + 0.5 * (low[a] + high) * spacing[a]
                s = _joined(s, _power(0.5 * (high - low[a] - 1) * spacing[a], p), p)
            first, own = np.inf, -1
            if plane:
                first, own = x[axis] - start, n
            for c in range(many[level + 1]):
                k = kept[level + 1, c]
                reached[c] = _arrival(x, germs, k, birth[k], lengths, axis, advance, stretch, p)
                if reached[c] < first:
                    first, own = reached[c], k
            last, m = first + 2.0 * _root(s, p) * (1.0 + 1e-9), 0
            for c in range(many[level + 1]):
                if reached[c] <= last:
                    kept[level, m] = kept[level + 1, c]
                    m += 1
            many[level] = m
            level -= 1
        labels[low[0], low[1], low[2]] = own
        times[low[0], low[1], low[2]] = first


@njit(cache=True, parallel=True)
def cells(shape, lower, spacing, germs, birth, start, lengths, axis, advance, p, levels, labels,
          times):  # fmt: skip
    """The germ whose front reaches each voxel first (``labels``; the number of the germs for a
    plane front that leaves ``start`` along ``axis`` at the time 0; none if it is not finite) and
    the time (``times``), by blocks of ``2 ** levels`` voxels a side."""
    axes, side = germs.shape[1], 1 << levels
    size = np.array([shape[0], shape[1], shape[2]])
    count = np.ones(3, dtype=np.int64)
    count[:axes] = (size[:axes] + side - 1) // side
    for number in prange(count[0] * count[1] * count[2]):
        corner = side * np.array([number // (count[1] * count[2]), (number // count[2]) % count[1],
                                  number % count[2]])  # fmt: skip
        _block(corner, levels, size, lower, spacing, germs, birth, start, lengths, axis, advance,
               p, labels, times)  # fmt: skip
