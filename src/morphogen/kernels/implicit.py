"""Evaluation of triply periodic minimal surface (TPMS) level-set functions.

The surfaces are the nodal approximations ``phi(X, Y, Z) = 0`` of their Fourier series
(von Schnering & Nesper 1991; Lord & Mackay 2003), ``X = 2 pi x / a`` (and ``Y``, ``Z``)
for a cubic cell of edge ``a``; every function has the period ``2 pi`` along each axis.

A solid is a side of a level ``t`` of the function: ``phi <= t`` (the network),
``|phi| <= t`` (the sheet around the surface) or ``phi >= t`` (the other network). The
level may vary along an axis of the box: a table of levels at equally spaced positions
between two planes, interpolated linearly (graded TPMS); a table of one level is a
constant level. The wall of constant thickness is the points nearer to the surface
``phi = 0`` than half the thickness, which stands in the place of the level: a true
distance, found by iteration (:func:`foot_distance`).

The cells may also wrap around an axis (conformal TPMS of tubes and columns): in the
cylindrical coordinates ``(r, theta, s)`` about the axis through a centre, ``X = k_1 r``,
``Y = n theta`` (``n`` cells around) and ``Z = k_3 s``. The array ``frame`` gives
``(1, n, axis, centre)`` for cylindrical coordinates, ``(0, ...)`` for Cartesian ones.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

(
    GYROID,
    SCHWARZ_P,
    SCHWARZ_D,
    NEOVIUS,
    SCHOEN_IWP,
    SCHOEN_FRD,
    FISCHER_KOCH_S,
    LIDINOID,
    SPLIT_P,
    I2_Y,
) = range(10)
SURFACES = {
    "gyroid": GYROID,
    "schwarz_p": SCHWARZ_P,
    "schwarz_d": SCHWARZ_D,
    "neovius": NEOVIUS,
    "schoen_iwp": SCHOEN_IWP,
    "schoen_frd": SCHOEN_FRD,
    "fischer_koch_s": FISCHER_KOCH_S,
    "lidinoid": LIDINOID,
    "split_p": SPLIT_P,
    "i2_y": I2_Y,
}
#: The solids of a level: the network ``phi <= t``, the sheet ``|phi| <= t``, the other
#: network ``phi >= t``.
NETWORK, SHEET, UPPER_NETWORK = 0, 1, 2
#: The wall of constant thickness: the points at a distance of ``phi = 0`` of ``t`` at most.
WALL = 3
MODES = {"network": NETWORK, "sheet": SHEET, "upper_network": UPPER_NETWORK}


@njit(cache=True, inline="always")
def _cyclic(sx, sy, sz, cx, cy, cz, s2x, s2y, s2z, c2x, c2y, c2z):
    """``A = sin2X cosY sinZ + sinX sin2Y cosZ + cosX sinY sin2Z`` and its derivatives,
    ``B = cos2X cos2Y + cos2Y cos2Z + cos2Z cos2X`` and its derivatives (the brackets
    of the lidinoid, split P and I2-Y)."""
    a = s2x * cy * sz + sx * s2y * cz + cx * sy * s2z
    ax = 2.0 * c2x * cy * sz + cx * s2y * cz - sx * sy * s2z
    ay = -s2x * sy * sz + 2.0 * sx * c2y * cz + cx * cy * s2z
    az = s2x * cy * cz - sx * s2y * sz + 2.0 * cx * sy * c2z
    b = c2x * c2y + c2y * c2z + c2z * c2x
    bx = -2.0 * s2x * (c2y + c2z)
    by = -2.0 * s2y * (c2x + c2z)
    bz = -2.0 * s2z * (c2x + c2y)
    return a, ax, ay, az, b, bx, by, bz


@njit(cache=True, inline="always")
def tpms_value_gradient(code, X, Y, Z):
    """``phi`` and its derivatives with respect to ``X``, ``Y``, ``Z``."""
    sx, sy, sz = math.sin(X), math.sin(Y), math.sin(Z)
    cx, cy, cz = math.cos(X), math.cos(Y), math.cos(Z)
    if code == GYROID:
        v = sx * cy + sy * cz + sz * cx
        return v, cx * cy - sz * sx, -sx * sy + cy * cz, -sy * sz + cz * cx
    if code == SCHWARZ_P:
        return cx + cy + cz, -sx, -sy, -sz
    if code == SCHWARZ_D:
        v = sx * sy * sz + sx * cy * cz + cx * sy * cz + cx * cy * sz
        gx = cx * sy * sz + cx * cy * cz - sx * sy * cz - sx * cy * sz
        gy = sx * cy * sz - sx * sy * cz + cx * cy * cz - cx * sy * sz
        gz = sx * sy * cz - sx * cy * sz - cx * sy * sz + cx * cy * cz
        return v, gx, gy, gz
    if code == NEOVIUS:
        v = 3.0 * (cx + cy + cz) + 4.0 * cx * cy * cz
        return (
            v,
            -3.0 * sx - 4.0 * sx * cy * cz,
            -3.0 * sy - 4.0 * cx * sy * cz,
            (-3.0 * sz - 4.0 * cx * cy * sz),
        )
    s2x, s2y, s2z = 2.0 * sx * cx, 2.0 * sy * cy, 2.0 * sz * cz
    c2x, c2y, c2z = cx * cx - sx * sx, cy * cy - sy * sy, cz * cz - sz * sz
    if code == SCHOEN_IWP:
        v = 2.0 * (cx * cy + cy * cz + cz * cx) - (c2x + c2y + c2z)
        gx = -2.0 * sx * (cy + cz) + 2.0 * s2x
        gy = -2.0 * sy * (cx + cz) + 2.0 * s2y
        gz = -2.0 * sz * (cx + cy) + 2.0 * s2z
        return v, gx, gy, gz
    if code == SCHOEN_FRD:
        v = 4.0 * cx * cy * cz - (c2x * c2y + c2y * c2z + c2z * c2x)
        gx = -4.0 * sx * cy * cz + 2.0 * s2x * (c2y + c2z)
        gy = -4.0 * cx * sy * cz + 2.0 * s2y * (c2x + c2z)
        gz = -4.0 * cx * cy * sz + 2.0 * s2z * (c2x + c2y)
        return v, gx, gy, gz
    if code == FISCHER_KOCH_S:
        v = c2x * sy * cz + cx * c2y * sz + sx * cy * c2z
        gx = -2.0 * s2x * sy * cz - sx * c2y * sz + cx * cy * c2z
        gy = c2x * cy * cz - 2.0 * cx * s2y * sz - sx * sy * c2z
        gz = -c2x * sy * sz + cx * c2y * cz - 2.0 * sx * cy * s2z
        return v, gx, gy, gz
    a, ax, ay, az, b, bx, by, bz = _cyclic(sx, sy, sz, cx, cy, cz, s2x, s2y, s2z, c2x, c2y, c2z)
    if code == LIDINOID:
        return 0.5 * (a - b) + 0.15, 0.5 * (ax - bx), 0.5 * (ay - by), 0.5 * (az - bz)
    if code == SPLIT_P:
        v = 1.1 * a - 0.2 * b - 0.4 * (c2x + c2y + c2z)
        gx = 1.1 * ax - 0.2 * bx + 0.8 * s2x
        gy = 1.1 * ay - 0.2 * by + 0.8 * s2y
        gz = 1.1 * az - 0.2 * bz + 0.8 * s2z
        return v, gx, gy, gz
    # I2-Y
    return -2.0 * a + b, -2.0 * ax + bx, -2.0 * ay + by, -2.0 * az + bz


@njit(cache=True, inline="always")
def tpms_value(code, X, Y, Z):
    """phi(X, Y, Z) with X = 2 pi x / a (and similarly Y, Z)."""
    if code == GYROID:
        return math.sin(X) * math.cos(Y) + math.sin(Y) * math.cos(Z) + math.sin(Z) * math.cos(X)
    if code == SCHWARZ_P:
        return math.cos(X) + math.cos(Y) + math.cos(Z)
    return tpms_value_gradient(code, X, Y, Z)[0]


@njit(cache=True, inline="always")
def _level(levels, axis, lo, length, x, y, z):
    """The level at a point and its derivative along the axis of the table."""
    m = levels.shape[0]
    if m == 1:
        return levels[0], 0.0
    s = x if axis == 0 else (y if axis == 1 else z)
    u = (s - lo) / length * (m - 1)
    if u <= 0.0:
        return levels[0], 0.0
    if u >= m - 1:
        return levels[m - 1], 0.0
    j = int(u)
    f = u - j
    return levels[j] + f * (levels[j + 1] - levels[j]), (levels[j + 1] - levels[j]) * (
        m - 1
    ) / length


@njit(cache=True, inline="always")
def _cylindrical(frame, x, y, z):
    """The radius, angle and axial coordinate of a point about the axis of ``frame``, and
    the unit vectors ``e_r`` and ``e_theta`` (Cartesian components)."""
    a = int(frame[2])
    b, c = (a + 1) % 3, (a + 2) % 3
    q = (x - frame[3], y - frame[4], z - frame[5])
    u, v = q[b], q[c]
    r = math.sqrt(u * u + v * v)
    rr = max(r, 1e-300)
    er = np.zeros(3)
    et = np.zeros(3)
    er[b], er[c] = u / rr, v / rr
    et[b], et[c] = -v / rr, u / rr
    s = x if a == 0 else (y if a == 1 else z)
    return r, math.atan2(v, u), s, er, et


@njit(cache=True, inline="always")
def _mapped(k, offset, frame, x, y, z):
    """The arguments ``X, Y, Z`` of the function at a point."""
    if frame[0] > 0.5:
        r, theta, s, _, _ = _cylindrical(frame, x, y, z)
        return k[0] * r, frame[1] * theta, k[2] * (s - offset[int(frame[2])])
    return k[0] * (x - offset[0]), k[1] * (y - offset[1]), k[2] * (z - offset[2])


@njit(cache=True, inline="always")
def _value_gradient(code, k, offset, frame, x, y, z):
    """``phi`` at a point and its gradient in Cartesian coordinates."""
    if frame[0] > 0.5:
        r, theta, s, er, et = _cylindrical(frame, x, y, z)
        a = int(frame[2])
        v, gX, gY, gZ = tpms_value_gradient(
            code, k[0] * r, frame[1] * theta, k[2] * (s - offset[a])
        )
        cr, ct = k[0] * gX, frame[1] * gY / max(r, 1e-12)
        g = cr * er + ct * et
        g[a] += k[2] * gZ
        return v, g[0], g[1], g[2]
    v, gX, gY, gZ = tpms_value_gradient(
        code, k[0] * (x - offset[0]), k[1] * (y - offset[1]), k[2] * (z - offset[2])
    )
    return v, k[0] * gX, k[1] * gY, k[2] * gZ


#: Iterations of :func:`foot_distance`, and its tolerances (in cells over ``2 pi``) on the
#: displacement of the foot and on its own distance to the surface.
_FEET = 40
_FOOT_MOVE, _FOOT_MISS = 1e-7, 1e-4


@njit(cache=True)
def foot_distance(code, k, offset, frame, x, y, z):
    """The distance of a point to the surface ``phi = 0``: the point of the surface whose
    normal goes through it, by projections on the tangent plane at the last one. They
    converge while the distance is below the least radius of curvature, geometrically, by the
    ratio of the two; the first-order distance ``|phi| / |grad phi|`` stands for the points
    that they do not take to the surface, which are far from it."""
    scale = 1.0 / max(k[0], k[1], k[2])
    qx, qy, qz = x, y, z
    first = 0.0
    for step in range(_FEET):
        v, gx, gy, gz = _value_gradient(code, k, offset, frame, qx, qy, qz)
        g = max(math.sqrt(gx * gx + gy * gy + gz * gz), 1e-12 / scale)
        miss = v / g
        if step == 0:
            first = abs(miss)
        nx, ny, nz = gx / g, gy / g, gz / g
        h = (x - qx) * nx + (y - qy) * ny + (z - qz) * nz + miss
        ax, ay, az = x - h * nx, y - h * ny, z - h * nz
        move = abs(ax - qx) + abs(ay - qy) + abs(az - qz)
        qx, qy, qz = ax, ay, az
        if move < _FOOT_MOVE * scale:
            break
    v, gx, gy, gz = _value_gradient(code, k, offset, frame, qx, qy, qz)
    if abs(v) > _FOOT_MISS * scale * math.sqrt(gx * gx + gy * gy + gz * gz):
        return first
    return math.sqrt((x - qx) ** 2 + (y - qy) ** 2 + (z - qz) ** 2)


@njit(cache=True, inline="always")
def _inside(code, mode, levels, axis, lo, length, k, offset, frame, x, y, z):
    """Whether the point is in the solid."""
    if mode == WALL:
        t = _level(levels, axis, lo, length, x, y, z)[0]
        return foot_distance(code, k, offset, frame, x, y, z) <= t
    X, Y, Z = _mapped(k, offset, frame, x, y, z)
    v = tpms_value(code, X, Y, Z)
    t = _level(levels, axis, lo, length, x, y, z)[0]
    if mode == SHEET:
        return abs(v) <= t
    if mode == UPPER_NETWORK:
        return v >= t
    return v <= t


@njit(cache=True, inline="always")
def _distance(code, mode, levels, axis, lo, length, k, offset, frame, x, y, z):
    """First-order distance ``f / |grad f|`` of the function ``f`` of the solid
    (negative inside): ``phi - t``, ``|phi| - t`` or ``t - phi``; the distance itself to a
    wall of constant thickness."""
    if mode == WALL:
        t = _level(levels, axis, lo, length, x, y, z)[0]
        return foot_distance(code, k, offset, frame, x, y, z) - t
    v, gx, gy, gz = _value_gradient(code, k, offset, frame, x, y, z)
    t, dt = _level(levels, axis, lo, length, x, y, z)
    if mode == SHEET:
        if v < 0.0:
            v, gx, gy, gz = -v, -gx, -gy, -gz
        f = v - t
    elif mode == UPPER_NETWORK:
        f = t - v
    else:
        f = v - t
    if axis == 0:
        gx -= dt
    elif axis == 1:
        gy -= dt
    else:
        gz -= dt
    return f / max(math.sqrt(gx * gx + gy * gy + gz * gz), 1e-12)


@njit(parallel=True, cache=True)
def tpms_count(
    code, mode, levels, axis, lo, length, k, offset, frame, grid_lo, spacing, shape, ss, out
):
    """The number of the ``ss^3`` samples of each voxel in the solid."""
    inv = 1.0 / ss
    for i in prange(shape[0]):
        for j in range(shape[1]):
            for kk in range(shape[2]):
                cnt = 0
                for a in range(ss):
                    x = grid_lo[0] + (i + (a + 0.5) * inv) * spacing[0]
                    for b in range(ss):
                        y = grid_lo[1] + (j + (b + 0.5) * inv) * spacing[1]
                        for c in range(ss):
                            z = grid_lo[2] + (kk + (c + 0.5) * inv) * spacing[2]
                            if _inside(
                                code, mode, levels, axis, lo, length, k, offset, frame, x, y, z
                            ):
                                cnt += 1
                out[i, j, kk] = cnt


@njit(parallel=True, cache=True)
def tpms_level_set(
    code, mode, levels, axis, lo, length, k, offset, frame, grid_lo, spacing, shape, out
):
    """First-order distance of the solid (:func:`_distance`) at voxel centres."""
    for i in prange(shape[0]):
        x = grid_lo[0] + (i + 0.5) * spacing[0]
        for j in range(shape[1]):
            y = grid_lo[1] + (j + 0.5) * spacing[1]
            for kk in range(shape[2]):
                z = grid_lo[2] + (kk + 0.5) * spacing[2]
                out[i, j, kk] = _distance(
                    code, mode, levels, axis, lo, length, k, offset, frame, x, y, z
                )


@njit(parallel=True, cache=True)
def tpms_level_points(code, mode, levels, axis, lo, length, k, offset, frame, pts, out):
    """The first-order distance of :func:`tpms_level_set` at points."""
    for p in prange(pts.shape[0]):
        out[p] = _distance(
            code, mode, levels, axis, lo, length, k, offset, frame, pts[p, 0], pts[p, 1], pts[p, 2]
        )


@njit(parallel=True, cache=True)
def tpms_points(code, mode, levels, axis, lo, length, k, offset, frame, pts, out):
    """Whether the points are in the solid."""
    for p in prange(pts.shape[0]):
        out[p] = _inside(
            code, mode, levels, axis, lo, length, k, offset, frame, pts[p, 0], pts[p, 1], pts[p, 2]
        )


@njit(parallel=True, cache=True)
def tpms_fields(code, k, offset, frame, grid_lo, spacing, shape, phi, grad):
    """``phi`` and ``|grad phi|`` at voxel centres."""
    for i in prange(shape[0]):
        x = grid_lo[0] + (i + 0.5) * spacing[0]
        for j in range(shape[1]):
            y = grid_lo[1] + (j + 0.5) * spacing[1]
            for kk in range(shape[2]):
                z = grid_lo[2] + (kk + 0.5) * spacing[2]
                v, gx, gy, gz = _value_gradient(code, k, offset, frame, x, y, z)
                phi[i, j, kk] = v
                grad[i, j, kk] = math.sqrt(gx * gx + gy * gy + gz * gz)


@njit(parallel=True, cache=True)
def tpms_fields_points(code, k, offset, frame, pts, phi, grad):
    """``phi`` and ``|grad phi|`` at points."""
    for p in prange(pts.shape[0]):
        v, gx, gy, gz = _value_gradient(code, k, offset, frame, pts[p, 0], pts[p, 1], pts[p, 2])
        phi[p] = v
        grad[p] = math.sqrt(gx * gx + gy * gy + gz * gz)


@njit(parallel=True, cache=True)
def tpms_cell_values(code, n, out):
    """``phi`` at the centres of an ``n^3`` grid of one period ``[0, 2 pi)^3``."""
    h = 2.0 * math.pi / n
    for i in prange(n):
        X = (i + 0.5) * h
        for j in range(n):
            Y = (j + 0.5) * h
            for kk in range(n):
                out[i, j, kk] = tpms_value(code, X, Y, (kk + 0.5) * h)


@njit(parallel=True, cache=True)
def tpms_cell_distances(code, k, n, out):
    """The distance to ``phi = 0`` (:func:`foot_distance`) at the centres of an ``n^3`` grid
    of one cell of edges ``2 pi / k``."""
    offset, frame = np.zeros(3), np.zeros(6)
    h = 2.0 * math.pi / n / k
    for i in prange(n):
        for j in range(n):
            for kk in range(n):
                out[i, j, kk] = foot_distance(
                    code, k, offset, frame, (i + 0.5) * h[0], (j + 0.5) * h[1], (kk + 0.5) * h[2]
                )


@njit(parallel=True, cache=True)
def fourier_points(modes, re, im, lengths, origin, pts, out):
    """``Re sum_m (re_m + i im_m) exp(2 i pi m.(x - origin) / lengths)`` at points: the
    powers of ``exp(2 i pi (x_a - origin_a) / lengths_a)`` by recurrence, then a product
    per mode."""
    n_max = np.zeros(3, dtype=np.int64)
    for j in range(modes.shape[0]):
        for a in range(3):
            n_max[a] = max(n_max[a], abs(modes[j, a]))
    width = 2 * n_max.max() + 1
    for p in prange(pts.shape[0]):
        cr = np.empty((3, width))
        ci = np.empty((3, width))
        for a in range(3):
            t = 2.0 * math.pi * (pts[p, a] - origin[a]) / lengths[a]
            c, s = math.cos(t), math.sin(t)
            m0 = n_max[a]
            cr[a, m0], ci[a, m0] = 1.0, 0.0
            for q in range(1, m0 + 1):
                r0, i0 = cr[a, m0 + q - 1], ci[a, m0 + q - 1]
                cr[a, m0 + q], ci[a, m0 + q] = r0 * c - i0 * s, r0 * s + i0 * c
                cr[a, m0 - q], ci[a, m0 - q] = cr[a, m0 + q], -ci[a, m0 + q]
        total = 0.0
        for j in range(modes.shape[0]):
            i0, i1, i2 = modes[j, 0] + n_max[0], modes[j, 1] + n_max[1], modes[j, 2] + n_max[2]
            xr, xi = cr[0, i0], ci[0, i0]
            yr, yi = cr[1, i1], ci[1, i1]
            zr, zi = cr[2, i2], ci[2, i2]
            ar, ai = xr * yr - xi * yi, xr * yi + xi * yr
            br, bi = ar * zr - ai * zi, ar * zi + ai * zr
            total += re[j] * br - im[j] * bi
        out[p] = total
