"""The order of the paths of a layer that shortens the moves between them: a travelling
salesman whose cities are paths, entered at either end when they are open and at any
vertex when they are closed (left where they were entered).

:func:`nearest` goes to the nearest path left, again and again. :func:`improve` then
shortens a sequence by two moves until neither helps: reversing a run of paths (2-opt,
Croes 1958; the open paths of the run are run the other way, so that only its two ends
change) and putting a run of one to three paths elsewhere, either way round. It tries them
between points near each other only (lists of neighbours). :func:`enter` moves the vertex
where each closed path is entered to the best one between its neighbours.

A sequence is held by its entries ``a`` and exits ``b`` in the plane, position by position;
the position 0 is the starting point, which stays.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

#: The longest run of paths moved elsewhere by :func:`improve`.
RUN = 3


@njit(cache=True, inline="always")
def _dist(p, i, q, j):
    return math.hypot(p[i, 0] - q[j, 0], p[i, 1] - q[j, 1])


@njit(cache=True)
def nearest(points, offsets, closed, start, near):
    """The paths ``points[offsets[i]:offsets[i + 1]]`` (the vertices of a closed one, the
    two ends of an open one) from ``start``, each the nearest left to the exit of the one
    before: their order and the index in ``points`` of the entry of each. ``near[k]`` lists
    the points nearest to the point ``k``, by distance (no column: none), looked at before
    all the paths left."""
    n = len(offsets) - 1
    centre, radius = np.empty((n, 2)), np.zeros(n)  # discs that hold the paths
    path = np.empty(len(points), dtype=np.int64)  # the path of each point
    for i in range(n):
        lo, hi = offsets[i], offsets[i + 1]
        path[lo:hi] = i
        centre[i, 0] = points[lo:hi, 0].mean()
        centre[i, 1] = points[lo:hi, 1].mean()
        for k in range(lo, hi):
            radius[i] = max(radius[i], _dist(points, k, centre, i))
    left, place = np.arange(n), np.arange(n)
    order, entry = np.empty(n, dtype=np.int64), np.empty(n, dtype=np.int64)
    x, y, out = start[0], start[1], -1
    for step in range(n):
        m = n - step
        vertex = -1
        if out >= 0:
            for k in near[out]:
                if place[path[k]] < m:  # the nearest point of a path left
                    vertex = k
                    break
        if vertex < 0:
            best = np.inf
            for s in range(m):
                i = left[s]
                reach = best + radius[i]
                if (centre[i, 0] - x) ** 2 + (centre[i, 1] - y) ** 2 >= reach * reach:
                    continue
                for k in range(offsets[i], offsets[i + 1]):
                    d = math.hypot(points[k, 0] - x, points[k, 1] - y)
                    if d < best:
                        best, vertex = d, k
        i = path[vertex]
        s, last = place[i], left[m - 1]  # the paths left first, those done after them
        left[s], left[m - 1] = last, i
        place[last], place[i] = s, m - 1
        order[step], entry[step] = i, vertex
        out = vertex if closed[i] else offsets[i] + offsets[i + 1] - 1 - vertex
        x, y = points[out, 0], points[out, 1]
    return order, entry


@njit(cache=True)
def _reverse(a, b, items, where, flipped, i, j):
    """Run the positions ``i`` to ``j`` the other way."""
    while i <= j:
        for c in range(2):
            a[i, c], b[j, c] = b[j, c], a[i, c]
            if i < j:
                b[i, c], a[j, c] = a[j, c], b[i, c]
        items[i], items[j] = items[j], items[i]
        where[items[i]], where[items[j]] = i, j
        flipped[items[i]] = not flipped[items[i]]
        if i < j:
            flipped[items[j]] = not flipped[items[j]]
        i += 1
        j -= 1


@njit(cache=True)
def _two_opt(a, b, i, j, last):
    """The change of length when the positions ``i + 1`` to ``j`` are reversed."""
    change = _dist(b, i, b, j) - _dist(b, i, a, i + 1)
    if j < last:
        change += _dist(a, i + 1, a, j + 1) - _dist(b, j, a, j + 1)
    return change


@njit(cache=True)
def _move(a, b, s, e, r, last):
    """The change of length when the positions ``s`` to ``e`` go between ``r`` and ``r +
    1``, as they are and reversed."""
    out = -_dist(b, s - 1, a, s)
    if e < last:
        out += _dist(b, s - 1, a, e + 1) - _dist(b, e, a, e + 1)
    same, turned = out + _dist(b, r, a, s), out + _dist(b, r, b, e)
    if r < last:
        cut = _dist(b, r, a, r + 1)
        same += _dist(b, e, a, r + 1) - cut
        turned += _dist(a, s, a, r + 1) - cut
    return same, turned


@njit(cache=True)
def improve(a, b, closed, near, tol, sweeps):
    """Shorten the sequence ``a``, ``b`` in place. ``near[2 i]`` and ``near[2 i + 1]`` list
    the points near the entry and the exit of the path first at the position ``i``, by
    distance: ``2 j`` its entry, ``2 j + 1`` its exit (a closed path has its entry only; -1
    ends a list). Returns the paths by position, by their first position, and whether each
    is run the other way."""
    last = len(a) - 1
    items, where = np.arange(last + 1), np.arange(last + 1)
    flipped = np.zeros(last + 1, dtype=np.bool_)
    for _ in range(sweeps):
        improved = False
        for p in range(last):
            # the step from p to p + 1 replaced: from the exit of p to another exit, or
            # from another entry to the entry of p + 1
            for side in range(2):
                q = p + side
                item = items[q]
                row = 2 * item + (0 if closed[item] else int((side == 0) != flipped[item]))
                step = _dist(b, p, a, p + 1)
                for point in near[row]:
                    if point < 0:
                        break
                    other = point // 2
                    r = where[other]
                    is_exit = closed[other] or ((point % 2 == 1) != flipped[other])
                    is_entry = closed[other] or ((point % 2 == 0) != flipped[other])
                    gap = _dist(b, p, b, r) if side == 0 else _dist(a, p + 1, a, r)
                    if (is_exit if side == 0 else is_entry) and gap >= step:
                        break
                    if side == 0 and is_exit:
                        i, j = min(p, r), max(p, r)
                    elif side == 1 and is_entry and r >= 1:
                        i, j = min(p, r - 1), max(p, r - 1)
                    else:
                        continue
                    if i < j and _two_opt(a, b, i, j, last) < -tol:
                        _reverse(a, b, items, where, flipped, i + 1, j)
                        improved = True
                        break
        for s in range(1, last + 1):
            for e in range(s, min(s + RUN, last + 1)):
                best, at, turn = -tol, -1, False
                for side in range(2):
                    item = items[s if side == 0 else e]
                    row = 2 * item + (0 if closed[item] else int((side == 1) != flipped[item]))
                    for point in near[row]:
                        if point < 0:
                            break
                        r = where[point // 2]
                        for back in range(2):  # after that path, before it
                            t = r - back
                            if t < 0 or s - 1 <= t <= e:
                                continue
                            same, turned = _move(a, b, s, e, t, last)
                            if same < best:
                                best, at, turn = same, t, False
                            if turned < best:
                                best, at, turn = turned, t, True
                if at < 0:
                    continue
                lo, hi = (s, at) if at > e else (at + 1, e)
                n = e - s + 1
                _reverse(a, b, items, where, flipped, lo, hi)
                if at > e:  # the run now ends the stretch, reversed; the rest put back
                    _reverse(a, b, items, where, flipped, lo, hi - n)
                    if not turn:
                        _reverse(a, b, items, where, flipped, hi - n + 1, hi)
                else:
                    _reverse(a, b, items, where, flipped, lo + n, hi)
                    if not turn:
                        _reverse(a, b, items, where, flipped, lo, lo + n - 1)
                improved = True
                break
        if not improved:
            break
    return items, flipped


@njit(cache=True)
def enter(a, b, paths, points, offsets, closed, entry):
    """Enter each closed path of the sequence at its vertex of the shortest way from the
    exit before to the entry after (``paths``: the path at each position from 1; ``entry``:
    the vertex by position, updated with ``a`` and ``b``). Returns the length gained."""
    gain, last = 0.0, len(a) - 1
    for p in range(1, last + 1):
        i = paths[p - 1]
        if not closed[i]:
            continue
        now = _dist(b, p - 1, a, p) + (_dist(b, p, a, p + 1) if p < last else 0.0)
        best, vertex = now, entry[p - 1]
        for k in range(offsets[i], offsets[i + 1]):
            d = _dist(b, p - 1, points, k)
            if d < best and p < last:
                d += _dist(points, k, a, p + 1)
            if d < best:
                best, vertex = d, k
        entry[p - 1] = vertex
        for c in range(2):
            a[p, c] = b[p, c] = points[vertex, c]
        gain += now - best
    return gain


def length(a, b) -> float:
    """The length of the moves of a sequence."""
    return float(np.linalg.norm(a[1:] - b[:-1], axis=1).sum())
