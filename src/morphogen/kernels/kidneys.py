"""Kidneys packed in a periodic rectangle of the plane (Numba kernels of
:mod:`morphogen.models.kidney_fibers`).

A kidney is a circular arc thickened on both sides: the points closer than its half thickness
``t`` to an arc of radius ``rho`` seen from its centre within ``half`` of a direction. Two of
them are as far apart as their arcs, less the two half thicknesses; the distance of two arcs of
the plane is exact (:func:`arcs_distance`): zero when the circles cross on both, and otherwise
the least of the distances from the four ends to the other arc and of those along the line of
the centres, where both arcs are normal to it.

The packing (:func:`shake`) is a Monte Carlo of hard bodies: each kidney in turn is moved and
turned at random, the move kept when it comes no closer than the gap to its neighbours; between
the sweeps all grow together by what their neighbours leave them (:func:`fits`).
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from morphogen.kernels.shapes import arc_distance


@njit(cache=True, inline="always")
def _within(ux, uy, psi, half):
    """Whether the direction ``(ux, uy)`` lies within ``half`` of the direction ``psi``."""
    c, s = math.cos(psi), math.sin(psi)
    along, across = c * ux + s * uy, abs(c * uy - s * ux)
    return across * math.cos(half) <= along * math.sin(half) + 1e-15


@njit(cache=True)
def arcs_distance(ax, ay, ra, pa, ha, bx, by, rb, pb, hb):
    """The distance of two arcs of the plane: centres ``(ax, ay)`` and ``(bx, by)``, radii
    ``ra`` and ``rb``, directions of their middles ``pa`` and ``pb``, half angles ``ha`` and
    ``hb`` (at most a right angle)."""
    best = 1e300
    for sign in (-1.0, 1.0):  # the ends of each to the other
        t = pa + sign * ha
        x, y = ax + ra * math.cos(t), ay + ra * math.sin(t)
        best = min(best, arc_distance(x, y, bx, by, rb, pb, hb))
        t = pb + sign * hb
        x, y = bx + rb * math.cos(t), by + rb * math.sin(t)
        best = min(best, arc_distance(x, y, ax, ay, ra, pa, ha))
    dx, dy = bx - ax, by - ay
    d = math.hypot(dx, dy)
    if d <= 1e-14 * (ra + rb):
        return best  # concentric: an end of one faces the other if they face each other
    ux, uy = dx / d, dy / d
    for sa in (-1.0, 1.0):  # along the line of the centres
        if not _within(sa * ux, sa * uy, pa, ha):
            continue
        for sb in (-1.0, 1.0):
            if _within(sb * ux, sb * uy, pb, hb):
                best = min(best, abs(d + sb * rb - sa * ra))
    if abs(ra - rb) <= d <= ra + rb:  # the circles cross
        a = (d * d + (ra - rb) * (ra + rb)) / (2.0 * d)
        h = math.sqrt(max(0.0, ra * ra - a * a))
        for sign in (-1.0, 1.0):
            x, y = a * ux - sign * h * uy, a * uy + sign * h * ux  # from the centre of a
            if _within(x, y, pa, ha) and _within(x - dx, y - dy, pb, hb):
                return 0.0
    return best


@njit(cache=True, inline="always")
def _gap(x, y, phi, si, x2, y2, phi2, sj, scale, arc, box):
    """The distance of the surfaces of two kidneys of sizes ``scale si`` and ``scale sj`` (the
    nearest images), whose reference points and middles are ``x, y, phi``."""
    dx, dy = x2 - x, y2 - y
    dx -= box[0] * math.floor(dx / box[0] + 0.5)
    dy -= box[1] * math.floor(dy / box[1] + 0.5)
    rho, half, t, back, reach = arc[0], arc[1], arc[2], arc[3], arc[4]
    a, b = scale * si, scale * sj
    apart = math.hypot(dx, dy) - reach * (a + b)
    if apart > 0.5 * reach * (a + b):
        return apart  # a bound from below: far enough
    return arcs_distance(-a * back * math.cos(phi), -a * back * math.sin(phi), a * rho, phi, half,
                         dx - b * back * math.cos(phi2), dy - b * back * math.sin(phi2), b * rho,
                         phi2, half) - t * (a + b)  # fmt: skip


@njit(cache=True)
def _fill(x, box, n_cells, head, nxt, cell):
    head[:] = -1
    for i in range(len(x)):
        cx = min(int(x[i, 0] / box[0] * n_cells[0]), n_cells[0] - 1)
        cy = min(int(x[i, 1] / box[1] * n_cells[1]), n_cells[1] - 1)
        c = cx * n_cells[1] + cy
        cell[i] = c
        nxt[i] = head[c]
        head[c] = i


@njit(cache=True)
def _nearest(i, xi, yi, pi, x, phi, sizes, scale, arc, box, n_cells, head, nxt, stop):
    """The smallest gap between the kidney ``i``, placed at ``xi, yi, pi``, and the others (the
    first one below ``stop``)."""
    cx = min(int(xi / box[0] * n_cells[0]), n_cells[0] - 1)
    cy = min(int(yi / box[1] * n_cells[1]), n_cells[1] - 1)
    wx = 1 if n_cells[0] >= 3 else 0
    wy = 1 if n_cells[1] >= 3 else 0
    best = 1e300
    for a in range(-wx, wx + 1) if wx else range(n_cells[0]):
        ca = (cx + a) % n_cells[0]
        for b in range(-wy, wy + 1) if wy else range(n_cells[1]):
            j = head[ca * n_cells[1] + (cy + b) % n_cells[1]]
            while j >= 0:
                if j != i:
                    g = _gap(xi, yi, pi, sizes[i], x[j, 0], x[j, 1], phi[j], sizes[j], scale, arc,
                             box)  # fmt: skip
                    if g < best:
                        best = g
                        if best < stop:
                            return best
                j = nxt[j]
    return best


@njit(cache=True)
def smallest_gap(x, phi, sizes, scale, arc, box, n_cells):
    """The smallest gap between two kidneys of ``scale`` times their sizes."""
    n = len(x)
    head = np.empty(n_cells[0] * n_cells[1], np.int64)
    nxt, cell = np.empty(n, np.int64), np.empty(n, np.int64)
    _fill(x, box, n_cells, head, nxt, cell)
    best = 1e300
    for i in range(n):
        best = min(best, _nearest(i, x[i, 0], x[i, 1], phi[i], x, phi, sizes, scale, arc, box,
                                  n_cells, head, nxt, -1e300))  # fmt: skip
    return best


@njit(cache=True)
def clear(i, x, phi, sizes, scale, gap, arc, box):
    """Whether the kidney ``i`` comes no closer than ``gap`` to those before it."""
    for j in range(i):
        if _gap(x[i, 0], x[i, 1], phi[i], sizes[i], x[j, 0], x[j, 1], phi[j], sizes[j], scale, arc,
                box) < gap:  # fmt: skip
            return False
    return True


@njit(cache=True)
def fits(x, phi, sizes, scale, gap, arc, box, n_cells):
    """Whether no two kidneys of ``scale`` times their sizes come closer than ``gap``."""
    n = len(x)
    head = np.empty(n_cells[0] * n_cells[1], np.int64)
    nxt, cell = np.empty(n, np.int64), np.empty(n, np.int64)
    _fill(x, box, n_cells, head, nxt, cell)
    for i in range(n):
        if _nearest(i, x[i, 0], x[i, 1], phi[i], x, phi, sizes, scale, arc, box, n_cells, head,
                    nxt, gap) < gap:  # fmt: skip
            return False
    return True


@njit(cache=True)
def shake(x, phi, sizes, scale, gap, arc, box, n_cells, step, turn, trials):
    """One sweep: each kidney moved by up to ``step`` along each axis and turned by up to
    ``turn`` in place (``trials``: three uniform numbers of [0, 1) per kidney), when it then
    comes no closer than ``gap`` to the others. Returns the number of moves kept."""
    n = len(x)
    head = np.empty(n_cells[0] * n_cells[1], np.int64)
    nxt, cell = np.empty(n, np.int64), np.empty(n, np.int64)
    _fill(x, box, n_cells, head, nxt, cell)
    kept = 0
    for i in range(n):
        xi = x[i, 0] + step * (2.0 * trials[i, 0] - 1.0)
        yi = x[i, 1] + step * (2.0 * trials[i, 1] - 1.0)
        xi -= box[0] * math.floor(xi / box[0])
        yi -= box[1] * math.floor(yi / box[1])
        pi = phi[i] + turn * (2.0 * trials[i, 2] - 1.0)
        if _nearest(i, xi, yi, pi, x, phi, sizes, scale, arc, box, n_cells, head, nxt, gap) < gap:
            continue
        kept += 1
        x[i, 0], x[i, 1], phi[i] = xi, yi, pi
        cx = min(int(xi / box[0] * n_cells[0]), n_cells[0] - 1)
        cy = min(int(yi / box[1] * n_cells[1]), n_cells[1] - 1)
        c = cx * n_cells[1] + cy
        if c != cell[i]:  # to its new cell
            j = head[cell[i]]
            if j == i:
                head[cell[i]] = nxt[i]
            else:
                while nxt[j] != i:
                    j = nxt[j]
                nxt[j] = nxt[i]
            nxt[i] = head[c]
            head[c] = i
            cell[i] = c
    return kept
