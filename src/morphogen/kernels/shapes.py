"""Signed distances to unions of solid shapes minus unions of holes in a periodic cell
(Numba kernels of :mod:`morphogen.models.shapes`).

The shapes of a cell are rows of a table: a kind, a flag (solid or hole) and parameters.
In the plane: capsules (a segment thickened by a radius), annuli (a disc when the inner
radius is zero), convex polygons (at most :data:`MAX_VERTICES` vertices, counterclockwise),
polar holes (a curve ``r(φ)``: an ellipse, or ``r0 (1 + c2 cos 2φ + c4 cos 4φ)``) and arcs (a
circular arc thickened by a radius: a kidney). In
space: capsules, spherical shells (balls), oriented boxes with rounded edges and finite
cylinders. The images of the shapes that reach the cell are registered in a uniform grid
of bins over the cell (compressed sparse rows, as :mod:`morphogen.kernels.raster`), so that
a point only tests the candidates of its own bin. The function of a point is ``max(d_s,
-d_h)``, ``d_s`` the smallest distance to the solids and ``d_h`` to the holes (the solid
fills the cell when ``matrix`` is set), clipped to the reach.

The distances are exact for the capsules, annuli, polygons, arcs (no thicker than their radius
of curvature), shells, boxes and cylinders;
for a polar hole, ``(ρ - r) / sqrt(1 + (r' / ρ)²)``, the first-order distance to the
curve, exact on it.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

#: The kinds of the shapes, by name
CAPSULE, ANNULUS, POLYGON, POLAR, ARC = 0, 1, 2, 3, 4
#: The kinds of the shapes of space (same codes: capsules, shells, boxes, cylinders)
SHELL, BOX, CYLINDER = 1, 2, 3
#: The most vertices of a convex polygon
MAX_VERTICES = 8
#: Parameters of a row of the table, in the plane and in space
WIDTH_2D = 4 + 2 * MAX_VERTICES
WIDTH_3D = 16


# -- distances in the plane ---------------------------------------------------------------


@njit(cache=True, inline="always")
def _segment_2d(px, py, ax, ay, bx, by):
    ux, uy = bx - ax, by - ay
    uu = ux * ux + uy * uy
    t = 0.0
    if uu > 0.0:
        t = ((px - ax) * ux + (py - ay) * uy) / uu
        t = min(1.0, max(0.0, t))
    dx, dy = ax + t * ux - px, ay + t * uy - py
    return math.sqrt(dx * dx + dy * dy)


@njit(cache=True)
def arc_distance(x, y, cx, cy, rho, psi, half):
    """The distance from the point ``(x, y)`` to the arc of the circle of centre ``(cx, cy)``
    and radius ``rho`` seen from it within the angle ``half`` of the direction ``psi``."""
    dx, dy = x - cx, y - cy
    c, s = math.cos(psi), math.sin(psi)
    u, v = c * dx + s * dy, abs(c * dy - s * dx)  # along the middle of the arc, and across
    ch, sh = math.cos(half), math.sin(half)
    if v * ch <= u * sh:  # within the angle of the arc (half: at most a right angle)
        return abs(math.hypot(u, v) - rho)
    return math.hypot(u - rho * ch, v - rho * sh)


@njit(cache=True)
def evaluate_arc(points, row):
    """The distances from points of the plane (rows) to the arc ``cx, cy, rho, psi, half``."""
    out = np.empty(len(points))
    for i in range(len(points)):
        out[i] = arc_distance(points[i, 0], points[i, 1], row[0], row[1], row[2], row[3], row[4])
    return out


@njit(cache=True)
def _polar_radius(mode, p1, p2, p3, phi):
    """``r(φ)`` and ``r'(φ)`` of a polar curve: an ellipse of semi-axes ``p1, p2`` (mode
    1), or ``p1 (1 + p2 cos 2φ + p3 cos 4φ)`` (mode 0)."""
    if mode == 1:
        c, s = math.cos(phi), math.sin(phi)
        q = p2 * p2 * c * c + p1 * p1 * s * s
        r = p1 * p2 / math.sqrt(q)
        dr = -p1 * p2 * (p1 * p1 - p2 * p2) * s * c / (q * math.sqrt(q))
        return r, dr
    r = p1 * (1.0 + p2 * math.cos(2.0 * phi) + p3 * math.cos(4.0 * phi))
    dr = p1 * (-2.0 * p2 * math.sin(2.0 * phi) - 4.0 * p3 * math.sin(4.0 * phi))
    return r, dr


@njit(cache=True)
def _distance_2d(kind, p, x, y):
    """The signed distance of the point ``(x, y)`` to the shape of parameters ``p``."""
    if kind == CAPSULE:
        return _segment_2d(x, y, p[0], p[1], p[2], p[3]) - p[4]
    if kind == ANNULUS:
        rho = math.hypot(x - p[0], y - p[1])
        return max(rho - p[3], p[2] - rho)
    if kind == ARC:
        return arc_distance(x, y, p[0], p[1], p[2], p[3], p[4]) - p[5]
    if kind == POLYGON:
        n = int(p[2])
        inside = True
        largest = -1e300
        nearest = 1e300
        for i in range(n):
            ax, ay = p[3 + 2 * i], p[4 + 2 * i]
            j = (i + 1) % n
            bx, by = p[3 + 2 * j], p[4 + 2 * j]
            ex, ey = bx - ax, by - ay
            length = math.sqrt(ex * ex + ey * ey)
            if length == 0.0:
                continue
            s = (ey * (x - ax) - ex * (y - ay)) / length  # along the outward normal
            if s > 0.0:
                inside = False
            largest = max(largest, s)
            nearest = min(nearest, _segment_2d(x, y, ax, ay, bx, by))
        if inside:
            return largest
        return nearest
    # a polar hole: centre, angle, mode, three parameters and the least radius
    c, s = math.cos(p[2]), math.sin(p[2])
    dx, dy = x - p[0], y - p[1]
    u, v = c * dx + s * dy, -s * dx + c * dy
    rho = math.hypot(u, v)
    phi = math.atan2(v, u)
    r, dr = _polar_radius(int(p[3]), p[4], p[5], p[6], phi)
    g = dr / max(rho, 0.5 * p[7])
    return (rho - r) / math.sqrt(1.0 + g * g)


# -- distances in space -------------------------------------------------------------------


@njit(cache=True)
def _distance_3d(kind, p, x, y, z):
    """The signed distance of the point ``(x, y, z)`` to the shape of parameters ``p``."""
    if kind == CAPSULE:
        ux, uy, uz = p[3] - p[0], p[4] - p[1], p[5] - p[2]
        uu = ux * ux + uy * uy + uz * uz
        t = 0.0
        if uu > 0.0:
            t = ((x - p[0]) * ux + (y - p[1]) * uy + (z - p[2]) * uz) / uu
            t = min(1.0, max(0.0, t))
        dx, dy, dz = p[0] + t * ux - x, p[1] + t * uy - y, p[2] + t * uz - z
        return math.sqrt(dx * dx + dy * dy + dz * dz) - p[6]
    if kind == SHELL:
        dx, dy, dz = x - p[0], y - p[1], z - p[2]
        rho = math.sqrt(dx * dx + dy * dy + dz * dz)
        return max(rho - p[4], p[3] - rho)
    if kind == BOX:
        dx, dy, dz = x - p[0], y - p[1], z - p[2]
        rounding = p[6]
        outside = 0.0
        largest = -1e300
        for a in range(3):
            q = abs(dx * p[7 + a] + dy * p[10 + a] + dz * p[13 + a]) - (p[3 + a] - rounding)
            largest = max(largest, q)
            if q > 0.0:
                outside += q * q
        return math.sqrt(outside) + min(largest, 0.0) - rounding
    # a finite cylinder: centre, unit axis, radius, half length
    dx, dy, dz = x - p[0], y - p[1], z - p[2]
    t = dx * p[3] + dy * p[4] + dz * p[5]
    rx, ry, rz = dx - t * p[3], dy - t * p[4], dz - t * p[5]
    da = abs(t) - p[7]
    dr = math.sqrt(rx * rx + ry * ry + rz * rz) - p[6]
    return min(max(da, dr), 0.0) + math.sqrt(max(da, 0.0) ** 2 + max(dr, 0.0) ** 2)


# -- the bins of the images ---------------------------------------------------------------


@njit(cache=True)
def _bin_ranges(lo, hi, h, n, dim):
    """The ranges of the bins (per axis) that a box ``[lo, hi]`` meets."""
    out = np.empty((dim, 2), dtype=np.int64)
    for a in range(dim):
        i0 = math.floor(lo[a] / h[a])
        i1 = math.floor(hi[a] / h[a])
        out[a, 0] = max(0, i0)
        out[a, 1] = min(n[a] - 1, i1)
    return out


@njit(cache=True)
def register_images(lower, upper, shifts, owner, h, n, dim):
    """The bins of the images (compressed sparse rows): image ``k`` is shape ``owner[k]``
    moved by ``shifts[k]``, its box ``[lower[k], upper[k]]`` (the reach included)."""
    total = 1
    for a in range(dim):
        total *= n[a]
    counts = np.zeros(total, dtype=np.int64)
    for k in range(len(owner)):
        r = _bin_ranges(lower[k], upper[k], h, n, dim)
        if dim == 2:
            for i in range(r[0, 0], r[0, 1] + 1):
                for j in range(r[1, 0], r[1, 1] + 1):
                    counts[i * n[1] + j] += 1
        else:
            for i in range(r[0, 0], r[0, 1] + 1):
                for j in range(r[1, 0], r[1, 1] + 1):
                    for m in range(r[2, 0], r[2, 1] + 1):
                        counts[(i * n[1] + j) * n[2] + m] += 1
    offsets = np.zeros(total + 1, dtype=np.int64)
    for c in range(total):
        offsets[c + 1] = offsets[c] + counts[c]
    items = np.empty(offsets[total], dtype=np.int64)
    fill = np.zeros(total, dtype=np.int64)
    for k in range(len(owner)):
        r = _bin_ranges(lower[k], upper[k], h, n, dim)
        if dim == 2:
            for i in range(r[0, 0], r[0, 1] + 1):
                for j in range(r[1, 0], r[1, 1] + 1):
                    c = i * n[1] + j
                    items[offsets[c] + fill[c]] = k
                    fill[c] += 1
        else:
            for i in range(r[0, 0], r[0, 1] + 1):
                for j in range(r[1, 0], r[1, 1] + 1):
                    for m in range(r[2, 0], r[2, 1] + 1):
                        c = (i * n[1] + j) * n[2] + m
                        items[offsets[c] + fill[c]] = k
                        fill[c] += 1
    return offsets, items


# -- queries ------------------------------------------------------------------------------


@njit(parallel=True, cache=True)
def evaluate_2d(points, period, kinds, holes, params, owner, shifts, h, n, offsets, items,
                reach, matrix):  # fmt: skip
    """The function of the structure at points of the plane (rows), clipped to ``reach``:
    the points are brought into the cell ``[0, period)``, then each tests the images of
    its bin."""
    m = points.shape[0]
    out = np.empty(m)
    for k in prange(m):
        x = points[k, 0] - period[0] * math.floor(points[k, 0] / period[0])
        y = points[k, 1] - period[1] * math.floor(points[k, 1] / period[1])
        i = min(n[0] - 1, max(0, int(x / h[0])))
        j = min(n[1] - 1, max(0, int(y / h[1])))
        c = i * n[1] + j
        solid = -reach if matrix else reach
        hole = reach
        for q in range(offsets[c], offsets[c + 1]):
            image = items[q]
            s = owner[image]
            d = _distance_2d(kinds[s], params[s], x - shifts[image, 0], y - shifts[image, 1])
            if holes[s]:
                hole = min(hole, d)
            elif not matrix:
                solid = min(solid, d)
        value = max(solid, -hole)
        out[k] = min(reach, max(-reach, value))
    return out


@njit(parallel=True, cache=True)
def evaluate_3d(points, period, kinds, holes, params, owner, shifts, h, n, offsets, items,
                reach, matrix):  # fmt: skip
    """The function of the structure at points of space (rows), as :func:`evaluate_2d`."""
    m = points.shape[0]
    out = np.empty(m)
    for k in prange(m):
        x = points[k, 0] - period[0] * math.floor(points[k, 0] / period[0])
        y = points[k, 1] - period[1] * math.floor(points[k, 1] / period[1])
        z = points[k, 2] - period[2] * math.floor(points[k, 2] / period[2])
        i = min(n[0] - 1, max(0, int(x / h[0])))
        j = min(n[1] - 1, max(0, int(y / h[1])))
        g = min(n[2] - 1, max(0, int(z / h[2])))
        c = (i * n[1] + j) * n[2] + g
        solid = -reach if matrix else reach
        hole = reach
        for q in range(offsets[c], offsets[c + 1]):
            image = items[q]
            s = owner[image]
            d = _distance_3d(kinds[s], params[s], x - shifts[image, 0], y - shifts[image, 1],
                             z - shifts[image, 2])  # fmt: skip
            if holes[s]:
                hole = min(hole, d)
            elif not matrix:
                solid = min(solid, d)
        value = max(solid, -hole)
        out[k] = min(reach, max(-reach, value))
    return out


def evaluate(points, table, reach: float) -> np.ndarray:
    """The function of a table of shapes (:class:`morphogen.models.shapes.ShapeTable`) at
    points of its plane or space (rows, in the frame of its cell), clipped to ``reach``."""
    pts = np.ascontiguousarray(points, dtype=float)
    bins = table.bins(reach)
    args = (pts, table.period, table.kinds, table.holes, table.params, bins.owner,
            bins.shifts, bins.h, bins.n, bins.offsets, bins.items, float(reach),
            bool(table.matrix))  # fmt: skip
    if table.dimension == 2:
        return evaluate_2d(*args)
    return evaluate_3d(*args)
