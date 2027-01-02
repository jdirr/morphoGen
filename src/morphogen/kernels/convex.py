"""Convex particles: their implicit functions and support functions, the distance between two
of them by the algorithm of Gilbert, Johnson & Keerthi, their random sequential addition with
a gap, their compression by hard-particle Monte Carlo, and their rasterization.

A particle is a body made of one or more convex primitives (a clump), each of a shape in its
own frame: ``x = c + R y``, ``c`` its centre, the columns of ``R`` its axes in the sample.
The shapes and their parameters ``(a, b, c, p)``:

=================  ===========================================================================
code               shape (in its frame, ``y``)
=================  ===========================================================================
``SPHERE``         ``|y| <= a``
``ELLIPSOID``      ``(y1/a)^2 + (y2/b)^2 + (y3/c)^2 <= 1``
``SUPERELLIPSOID`` ``|y1/a|^p + |y2/b|^p + |y3/c|^p <= 1``, ``p >= 2`` (a rounded cuboid; a box
                   as ``p`` grows)
``BOX``            ``|y1| <= a``, ``|y2| <= b``, ``|y3| <= c``
``CYLINDER``       ``y1^2 + y2^2 <= a^2``, ``|y3| <= c`` (a disc, a plate, a rod)
``CAPSULE``        within ``a`` of the segment ``|y3| <= c`` of the third axis
``LENS``           the intersection of two balls: a biconvex lens of rim radius ``a`` and half
                   thickness ``c`` about the third axis
``POLYHEDRON``     a convex polyhedron of a table (its vertices and the planes of its faces),
                   stretched by ``(a, b, c)`` along the axes
=================  ===========================================================================

The implicit function of each shape (:func:`local_function`) is negative inside it, zero on
its surface and 1-Lipschitz: the signed distance for spheres, boxes, cylinders and capsules;
inside the lenses and polyhedra the distance to the surface, outside a lower bound of it (the
largest of the signed distances to the spheres and planes whose intersection they are); for
ellipsoids and superellipsoids, the smallest semi-axis times the excess of their (power) norm
over 1, ``min(a, b, c) (|y / s|_p - 1)``, which is 1-Lipschitz for ``p >= 2`` since the norm
``|u|_p`` is at most ``|u|_2``. Outside the ellipsoids, superellipsoids, lenses and polyhedra,
the function is the larger of that and the signed distance to their bounding box (the
cylinder of a lens): both bound the distance from below, so does the larger, and it stays
1-Lipschitz, its zero set and its values inside unchanged. Every function is thus at least
``|y| - r_out`` (``r_out`` the radius of the bounding box, the outer radius), which bounds
where a flat primitive (a crack, a plate) can fall below a level better than its inner
radius does.

The support function of a convex set ``K`` gives the point of ``K`` farthest along a direction
``u``: ``s_K(u) = argmax_{x in K} u . x`` (:func:`local_support`). That of the Minkowski
difference ``A - B`` is ``s_A(u) - s_B(-u)``, and the distance between ``A`` and ``B`` is the
norm of the point of ``A - B`` nearest the origin, which GJK approaches by simplices of support
points (Gilbert, Johnson & Keerthi 1988; the closest points of the simplices after Ericson
2005, §5.1.5–5.1.6). At each iteration, with ``v`` the point of the simplex nearest the origin
and ``w = s_{A-B}(-v)``, ``v . w / |v|`` is a lower bound of the distance and ``|v|`` an upper
bound: a test against a gap ``g`` ends as soon as one of them settles it.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

SPHERE = 0
ELLIPSOID = 1
SUPERELLIPSOID = 2
BOX = 3
CYLINDER = 4
CAPSULE = 5
LENS = 6
POLYHEDRON = 7

#: Iterations of GJK, and its relative tolerance on the distance
GJK_ITERATIONS = 96
GJK_TOLERANCE = 1e-10


# -- one shape in its frame ---------------------------------------------------------------------


@njit(cache=True)
def _box_distance(x, y, z, lx, ly, lz, hx, hy, hz):
    """The signed distance from ``(x, y, z)`` to the box ``[lx, hx] x [ly, hy] x [lz, hz]``."""
    cx, cy, cz = 0.5 * (lx + hx), 0.5 * (ly + hy), 0.5 * (lz + hz)
    qx = abs(x - cx) - 0.5 * (hx - lx)
    qy = abs(y - cy) - 0.5 * (hy - ly)
    qz = abs(z - cz) - 0.5 * (hz - lz)
    ox, oy, oz = max(qx, 0.0), max(qy, 0.0), max(qz, 0.0)
    return math.sqrt(ox * ox + oy * oy + oz * oz) + min(max(qx, max(qy, qz)), 0.0)


@njit(cache=True)
def _cylinder_distance(x, y, z, a, c):
    """The signed distance from ``(x, y, z)`` to the cylinder of radius ``a`` and half
    height ``c`` about the third axis."""
    dr = math.sqrt(x * x + y * y) - a
    dz = abs(z) - c
    orr, oz = max(dr, 0.0), max(dz, 0.0)
    return min(max(dr, dz), 0.0) + math.sqrt(orr * orr + oz * oz)


@njit(cache=True)
def local_function(code, a, b, c, p, poly, x, y, z, verts, vstart, vcount, planes, pstart, pcount):
    """The implicit function of a shape at the point ``(x, y, z)`` of its frame (see the
    module)."""
    if code == SPHERE:
        return math.sqrt(x * x + y * y + z * z) - a
    if code == ELLIPSOID:
        n = math.sqrt((x / a) ** 2 + (y / b) ** 2 + (z / c) ** 2)
        return max((n - 1.0) * min(a, min(b, c)), _box_distance(x, y, z, -a, -b, -c, a, b, c))
    if code == SUPERELLIPSOID:
        rx, ry, rz = abs(x) / a, abs(y) / b, abs(z) / c
        m = max(rx, max(ry, rz))
        if m == 0.0:
            return -min(a, min(b, c))
        n = m * ((rx / m) ** p + (ry / m) ** p + (rz / m) ** p) ** (1.0 / p)
        return max((n - 1.0) * min(a, min(b, c)), _box_distance(x, y, z, -a, -b, -c, a, b, c))
    if code == BOX:
        qx, qy, qz = abs(x) - a, abs(y) - b, abs(z) - c
        ox, oy, oz = max(qx, 0.0), max(qy, 0.0), max(qz, 0.0)
        return math.sqrt(ox * ox + oy * oy + oz * oz) + min(max(qx, max(qy, qz)), 0.0)
    if code == CYLINDER:
        return _cylinder_distance(x, y, z, a, c)
    if code == CAPSULE:
        t = min(max(z, -c), c)
        return math.sqrt(x * x + y * y + (z - t) ** 2) - a
    if code == LENS:
        radius = (a * a + c * c) / (2.0 * c)
        off = radius - c
        rho2 = x * x + y * y
        f = max(math.sqrt(rho2 + (z + off) ** 2), math.sqrt(rho2 + (z - off) ** 2)) - radius
        return max(f, _cylinder_distance(x, y, z, a, c))
    # POLYHEDRON: the planes n . u <= d of the unit polyhedron, u = y / (a, b, c)
    best = -np.inf
    for k in range(pstart[poly], pstart[poly] + pcount[poly]):
        mx, my, mz = planes[k, 0] / a, planes[k, 1] / b, planes[k, 2] / c
        norm = math.sqrt(mx * mx + my * my + mz * mz)
        best = max(best, (mx * x + my * y + mz * z - planes[k, 3]) / norm)
    lx = ly = lz = np.inf
    hx = hy = hz = -np.inf
    for k in range(vstart[poly], vstart[poly] + vcount[poly]):
        vx, vy, vz = a * verts[k, 0], b * verts[k, 1], c * verts[k, 2]
        lx, ly, lz = min(lx, vx), min(ly, vy), min(lz, vz)
        hx, hy, hz = max(hx, vx), max(hy, vy), max(hz, vz)
    return max(best, _box_distance(x, y, z, lx, ly, lz, hx, hy, hz))


@njit(cache=True)
def local_support(code, a, b, c, p, poly, ux, uy, uz, verts, vstart, vcount):
    """The point of a shape farthest along the direction ``(ux, uy, uz)`` of its frame."""
    if code == SPHERE:
        n = math.sqrt(ux * ux + uy * uy + uz * uz)
        if n == 0.0:
            return a, 0.0, 0.0
        return a * ux / n, a * uy / n, a * uz / n
    if code == ELLIPSOID:
        wx, wy, wz = a * ux, b * uy, c * uz
        n = math.sqrt(wx * wx + wy * wy + wz * wz)
        if n == 0.0:
            return a, 0.0, 0.0
        return a * wx / n, b * wy / n, c * wz / n
    if code == SUPERELLIPSOID:
        wx, wy, wz = a * ux, b * uy, c * uz
        m = max(abs(wx), max(abs(wy), abs(wz)))
        if m == 0.0:
            return a, 0.0, 0.0
        q = p / (p - 1.0)
        e = 1.0 / (p - 1.0)
        tx, ty, tz = abs(wx) / m, abs(wy) / m, abs(wz) / m
        norm = (tx**q + ty**q + tz**q) ** (1.0 / p)  # |t|_q^(q - 1)
        sx = math.copysign(tx**e, wx) / norm
        sy = math.copysign(ty**e, wy) / norm
        sz = math.copysign(tz**e, wz) / norm
        return a * sx, b * sy, c * sz
    if code == BOX:
        return math.copysign(a, ux), math.copysign(b, uy), math.copysign(c, uz)
    if code == CYLINDER:
        r = math.sqrt(ux * ux + uy * uy)
        z = math.copysign(c, uz)
        if r == 0.0:
            return 0.0, 0.0, z
        return a * ux / r, a * uy / r, z
    if code == CAPSULE:
        n = math.sqrt(ux * ux + uy * uy + uz * uz)
        z = math.copysign(c, uz)
        if n == 0.0:
            return 0.0, 0.0, z + a
        return a * ux / n, a * uy / n, z + a * uz / n
    if code == LENS:
        n = math.sqrt(ux * ux + uy * uy + uz * uz)
        if n == 0.0:
            return 0.0, 0.0, c
        vx, vy, vz = ux / n, uy / n, uz / n
        radius = (a * a + c * c) / (2.0 * c)
        off = radius - c
        cosine = off / radius
        if vz >= cosine:  # the upper cap, of the sphere centred below
            return radius * vx, radius * vy, radius * vz - off
        if vz <= -cosine:
            return radius * vx, radius * vy, radius * vz + off
        r = math.sqrt(vx * vx + vy * vy)
        return a * vx / r, a * vy / r, 0.0
    # POLYHEDRON: the vertex of the unit polyhedron farthest along (a, b, c) * u
    sx, sy, sz = a * ux, b * uy, c * uz
    best = -np.inf
    kb = vstart[poly]
    for k in range(vstart[poly], vstart[poly] + vcount[poly]):
        d = sx * verts[k, 0] + sy * verts[k, 1] + sz * verts[k, 2]
        if d > best:
            best = d
            kb = k
    return a * verts[kb, 0], b * verts[kb, 1], c * verts[kb, 2]


@njit(cache=True)
def world_support(code, par, poly, scale, cx, cy, cz, R, dx, dy, dz, verts, vstart, vcount):
    """The support point of a shape (its sizes times ``scale``) placed at ``c`` with axes
    ``R`` along ``d``."""
    ux = R[0, 0] * dx + R[1, 0] * dy + R[2, 0] * dz
    uy = R[0, 1] * dx + R[1, 1] * dy + R[2, 1] * dz
    uz = R[0, 2] * dx + R[1, 2] * dy + R[2, 2] * dz
    sx, sy, sz = local_support(
        code,
        scale * par[0],
        scale * par[1],
        scale * par[2],
        par[3],
        poly,
        ux,
        uy,
        uz,
        verts,
        vstart,
        vcount,
    )
    return (
        cx + R[0, 0] * sx + R[0, 1] * sy + R[0, 2] * sz,
        cy + R[1, 0] * sx + R[1, 1] * sy + R[1, 2] * sz,
        cz + R[2, 0] * sx + R[2, 1] * sy + R[2, 2] * sz,
    )


@njit(cache=True)
def world_function(
    code, par, poly, cx, cy, cz, R, x, y, z, verts, vstart, vcount, planes, pstart, pcount
):
    """The implicit function of a shape placed at ``c`` with axes ``R`` at the point ``x``."""
    dx, dy, dz = x - cx, y - cy, z - cz
    lx = R[0, 0] * dx + R[1, 0] * dy + R[2, 0] * dz
    ly = R[0, 1] * dx + R[1, 1] * dy + R[2, 1] * dz
    lz = R[0, 2] * dx + R[1, 2] * dy + R[2, 2] * dz
    return local_function(
        code,
        par[0],
        par[1],
        par[2],
        par[3],
        poly,
        lx,
        ly,
        lz,
        verts,
        vstart,
        vcount,
        planes,
        pstart,
        pcount,
    )


# -- the closest point of a simplex to the origin (Ericson 2005, §5.1) ---------------------------


@njit(cache=True)
def _dot(S, i, j):
    return S[i, 0] * S[j, 0] + S[i, 1] * S[j, 1] + S[i, 2] * S[j, 2]


@njit(cache=True)
def _keep(S, idx, m, tmp):
    """Keep the points ``idx[:m]`` of the simplex, in that order (``tmp``: scratch)."""
    for k in range(m):
        for c in range(3):
            tmp[k, c] = S[idx[k], c]
    for k in range(m):
        for c in range(3):
            S[k, c] = tmp[k, c]
    return m


@njit(cache=True)
def _triangle(S, ia, ib, ic, v, idx):
    """The point of the triangle of the points ``ia``, ``ib``, ``ic`` of ``S`` nearest the
    origin (in ``v``), and the points of its smallest face that holds it (``idx``; returns
    their number)."""
    ax, ay, az = S[ia, 0], S[ia, 1], S[ia, 2]
    abx, aby, abz = S[ib, 0] - ax, S[ib, 1] - ay, S[ib, 2] - az
    acx, acy, acz = S[ic, 0] - ax, S[ic, 1] - ay, S[ic, 2] - az
    d1 = -(abx * ax + aby * ay + abz * az)
    d2 = -(acx * ax + acy * ay + acz * az)
    if d1 <= 0.0 and d2 <= 0.0:
        v[0], v[1], v[2] = ax, ay, az
        idx[0] = ia
        return 1
    bx, by, bz = S[ib, 0], S[ib, 1], S[ib, 2]
    d3 = -(abx * bx + aby * by + abz * bz)
    d4 = -(acx * bx + acy * by + acz * bz)
    if d3 >= 0.0 and d4 <= d3:
        v[0], v[1], v[2] = bx, by, bz
        idx[0] = ib
        return 1
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        t = d1 / (d1 - d3)
        v[0], v[1], v[2] = ax + t * abx, ay + t * aby, az + t * abz
        idx[0], idx[1] = ia, ib
        return 2
    cx, cy, cz = S[ic, 0], S[ic, 1], S[ic, 2]
    d5 = -(abx * cx + aby * cy + abz * cz)
    d6 = -(acx * cx + acy * cy + acz * cz)
    if d6 >= 0.0 and d5 <= d6:
        v[0], v[1], v[2] = cx, cy, cz
        idx[0] = ic
        return 1
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        t = d2 / (d2 - d6)
        v[0], v[1], v[2] = ax + t * acx, ay + t * acy, az + t * acz
        idx[0], idx[1] = ia, ic
        return 2
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        t = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        v[0], v[1], v[2] = bx + t * (cx - bx), by + t * (cy - by), bz + t * (cz - bz)
        idx[0], idx[1] = ib, ic
        return 2
    total = va + vb + vc
    if total == 0.0:  # a degenerate triangle: its nearest edge
        v[0], v[1], v[2] = ax, ay, az
        idx[0] = ia
        return 1
    s = vb / total
    t = vc / total
    v[0], v[1], v[2] = ax + s * abx + t * acx, ay + s * aby + t * acy, az + s * abz + t * acz
    idx[0], idx[1], idx[2] = ia, ib, ic
    return 3


@njit(cache=True)
def _outside(S, ia, ib, ic, idd):
    """Whether the origin and the point ``idd`` lie on opposite sides of the plane of the
    points ``ia``, ``ib``, ``ic`` (-1: a degenerate tetrahedron)."""
    abx, aby, abz = S[ib, 0] - S[ia, 0], S[ib, 1] - S[ia, 1], S[ib, 2] - S[ia, 2]
    acx, acy, acz = S[ic, 0] - S[ia, 0], S[ic, 1] - S[ia, 1], S[ic, 2] - S[ia, 2]
    nx = aby * acz - abz * acy
    ny = abz * acx - abx * acz
    nz = abx * acy - aby * acx
    sp = -(nx * S[ia, 0] + ny * S[ia, 1] + nz * S[ia, 2])
    sd = nx * (S[idd, 0] - S[ia, 0]) + ny * (S[idd, 1] - S[ia, 1]) + nz * (S[idd, 2] - S[ia, 2])
    scale = (abs(nx) + abs(ny) + abs(nz)) * (
        abs(S[idd, 0] - S[ia, 0]) + abs(S[idd, 1] - S[ia, 1]) + abs(S[idd, 2] - S[ia, 2])
    )
    if abs(sd) <= 1e-13 * scale:
        return -1
    return 1 if sp * sd < 0.0 else 0


@njit(cache=True)
def closest_on_simplex(S, n, v, idx, bidx, w, tmp):
    """Reduce the simplex ``S[:n]`` to the smallest face holding its point nearest the origin
    (written in ``v``); returns the number of its points, 4 when the origin lies inside the
    tetrahedron, -1 for a degenerate tetrahedron (``idx``, ``bidx``, ``w``, ``tmp``:
    scratch)."""
    if n == 1:
        v[0], v[1], v[2] = S[0, 0], S[0, 1], S[0, 2]
        return 1
    if n == 2:
        abx, aby, abz = S[1, 0] - S[0, 0], S[1, 1] - S[0, 1], S[1, 2] - S[0, 2]
        den = abx * abx + aby * aby + abz * abz
        t = 0.0 if den == 0.0 else -(abx * S[0, 0] + aby * S[0, 1] + abz * S[0, 2]) / den
        if t <= 0.0:
            v[0], v[1], v[2] = S[0, 0], S[0, 1], S[0, 2]
            return 1
        if t >= 1.0:
            v[0], v[1], v[2] = S[1, 0], S[1, 1], S[1, 2]
            idx[0] = 1
            return _keep(S, idx, 1, tmp)
        v[0], v[1], v[2] = S[0, 0] + t * abx, S[0, 1] + t * aby, S[0, 2] + t * abz
        return 2
    if n == 3:
        m = _triangle(S, 0, 1, 2, v, idx)
        return _keep(S, idx, m, tmp)
    # a tetrahedron: the nearest of its faces that the origin is outside of
    best = np.inf
    found = False
    bm = 0
    for f in range(4):
        if f == 0:
            ia, ib, ic, idd = 0, 1, 2, 3
        elif f == 1:
            ia, ib, ic, idd = 0, 2, 3, 1
        elif f == 2:
            ia, ib, ic, idd = 0, 3, 1, 2
        else:
            ia, ib, ic, idd = 1, 3, 2, 0
        side = _outside(S, ia, ib, ic, idd)
        if side < 0:
            return -1
        if side == 1:
            m = _triangle(S, ia, ib, ic, w, idx)
            d = w[0] * w[0] + w[1] * w[1] + w[2] * w[2]
            if d < best:
                best = d
                found = True
                v[0], v[1], v[2] = w[0], w[1], w[2]
                bm = m
                for k in range(m):
                    bidx[k] = idx[k]
    if not found:
        v[0], v[1], v[2] = 0.0, 0.0, 0.0
        return 4
    return _keep(S, bidx, bm, tmp)


@njit(cache=True)
def gjk(
    codeA,
    parA,
    polyA,
    sA,
    cA,
    RA,
    codeB,
    parB,
    polyB,
    sB,
    cB,
    RB,
    gap,
    exact,
    verts,
    vstart,
    vcount,
    rtol=GJK_TOLERANCE,
    lower=False,
):
    """The distance between two shapes (their sizes times ``sA`` and ``sB``; 0 when they
    overlap). With ``exact`` false, the iterations stop as soon as the distance is known to
    be below ``gap`` (an upper bound below it is returned) or above it (a lower bound above
    it). With ``lower``, the best lower bound of the distance, within ``rtol`` (relative) of
    it.

    The support points are taken in the frame of the centre of ``B``: they are then of the
    size of the shapes and of their distance, not of their positions in the sample, whose
    round-off (about 1e-14 at 50) would hide the origin lying on a flat simplex (a needle in
    the mid-plane of a lens: all the support points in one plane through the origin). A
    nearest point within 1e-13 of the largest support point is the origin (contact), and an
    iteration that brings the simplex no nearer to the origin ends them: the distance has
    converged to round-off."""
    S = np.empty((4, 3))
    v = np.empty(3)
    w = np.empty(3)
    tmp = np.empty((4, 3))
    idx = np.empty(4, dtype=np.int64)
    bidx = np.empty(4, dtype=np.int64)
    ox, oy, oz = cA[0] - cB[0], cA[1] - cB[1], cA[2] - cB[2]  # A's centre, B's at the origin
    vx, vy, vz = ox, oy, oz
    if vx == 0.0 and vy == 0.0 and vz == 0.0:
        return 0.0
    n = 0
    gap2 = gap * gap
    bound = 0.0  # the best lower bound of the distance
    zero2 = 0.0  # the round-off of |v|^2: (1e-13 times the largest support point)^2
    vv = vx * vx + vy * vy + vz * vz
    nearest = False  # v the nearest point of a simplex (at first, the line of the centres)
    for _ in range(GJK_ITERATIONS):
        ax, ay, az = world_support(
            codeA, parA, polyA, sA, ox, oy, oz, RA, -vx, -vy, -vz, verts, vstart, vcount
        )
        bx, by, bz = world_support(
            codeB, parB, polyB, sB, 0.0, 0.0, 0.0, RB, vx, vy, vz, verts, vstart, vcount
        )
        wx, wy, wz = ax - bx, ay - by, az - bz
        zero2 = max(zero2, 1e-26 * (wx * wx + wy * wy + wz * wz))
        vw = vx * wx + vy * wy + vz * wz
        if vw > 0.0:
            bound = max(bound, vw / math.sqrt(vv))
        if not exact and vw > 0.0 and vw * vw > gap2 * vv:
            return vw / math.sqrt(vv)  # separated by more than the gap
        if vv - vw <= rtol * vv:
            break
        # a support point already in the simplex: no progress
        repeat = False
        for k in range(n):
            if S[k, 0] == wx and S[k, 1] == wy and S[k, 2] == wz:
                repeat = True
        if repeat:
            break
        S[n, 0], S[n, 1], S[n, 2] = wx, wy, wz
        n += 1
        m = closest_on_simplex(S, n, v, idx, bidx, w, tmp)
        if m == 4:
            return 0.0
        if m < 0:  # degenerate: the distance has converged to round-off
            break
        n = m
        d2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
        if d2 <= zero2:
            return 0.0
        if not exact and d2 < gap2:
            return math.sqrt(d2)  # closer than the gap
        if nearest and d2 >= vv:  # the simplex comes no nearer: converged to round-off
            break
        nearest = True
        vx, vy, vz = v[0], v[1], v[2]
        vv = d2
    if lower:
        return bound
    return 0.0 if vv <= zero2 else math.sqrt(vv)


# -- bodies: clumps of primitives ---------------------------------------------------------------


@njit(cache=True)
def _compose(R, Q, out):
    for i in range(3):
        for j in range(3):
            out[i, j] = R[i, 0] * Q[0, j] + R[i, 1] * Q[1, j] + R[i, 2] * Q[2, j]


@njit(cache=True)
def bodies_distance(
    ci,
    Ri,
    scale_i,
    cj,
    Rj,
    scale_j,
    si,
    sj,
    start,
    count,
    poff,
    prot,
    pcode,
    ppar,
    ppoly,
    prad,
    pin,
    gap,
    exact,
    verts,
    vstart,
    vcount,
    rtol=GJK_TOLERANCE,
    lower=False,
):
    """The distance between two bodies (their primitives ``start[b]`` to ``start[b] +
    count[b]``, at the offsets ``poff`` and axes ``prot`` of their frames, their sizes times
    ``scale_i`` and ``scale_j``): the smallest over the pairs of their primitives, 0 as soon
    as the inner spheres of two primitives (radii ``pin``) overlap; without ``exact``, a value
    below ``gap`` as soon as one pair is closer; with ``lower``, lower bounds of the
    distances of the pairs within ``rtol``."""
    Ra = np.empty((3, 3))
    Rb = np.empty((3, 3))
    ca = np.empty(3)
    cb = np.empty(3)
    best = np.inf
    for p in range(start[si], start[si] + count[si]):
        for k in range(3):
            ca[k] = ci[k] + scale_i * (
                Ri[k, 0] * poff[p, 0] + Ri[k, 1] * poff[p, 1] + Ri[k, 2] * poff[p, 2]
            )
        _compose(Ri, prot[p], Ra)
        for q in range(start[sj], start[sj] + count[sj]):
            for k in range(3):
                cb[k] = cj[k] + scale_j * (
                    Rj[k, 0] * poff[q, 0] + Rj[k, 1] * poff[q, 1] + Rj[k, 2] * poff[q, 2]
                )
            dx, dy, dz = ca[0] - cb[0], ca[1] - cb[1], ca[2] - cb[2]
            d2c = dx * dx + dy * dy + dz * dz
            inner = scale_i * pin[p] + scale_j * pin[q]
            if d2c < inner * inner:
                return 0.0
            outer = scale_i * prad[p] + scale_j * prad[q]
            if exact:
                if math.isfinite(best):
                    lim = outer + best
                    if d2c > lim * lim:
                        continue
            else:
                lim = outer + gap
                if d2c > lim * lim:
                    continue
            _compose(Rj, prot[q], Rb)
            d = gjk(
                pcode[p],
                ppar[p],
                ppoly[p],
                scale_i,
                ca,
                Ra,
                pcode[q],
                ppar[q],
                ppoly[q],
                scale_j,
                cb,
                Rb,
                gap,
                exact,
                verts,
                vstart,
                vcount,
                rtol,
                lower,
            )
            if d < best:
                best = d
            if best <= 0.0 or (not exact and best < gap):
                return best
    return best


@njit(cache=True)
def _quat_matrix(q, R):
    w, x, y, z = q[0], q[1], q[2], q[3]
    R[0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[0, 1] = 2.0 * (x * y - w * z)
    R[0, 2] = 2.0 * (x * z + w * y)
    R[1, 0] = 2.0 * (x * y + w * z)
    R[1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[1, 2] = 2.0 * (y * z - w * x)
    R[2, 0] = 2.0 * (x * z - w * y)
    R[2, 1] = 2.0 * (y * z + w * x)
    R[2, 2] = 1.0 - 2.0 * (x * x + y * y)


@njit(cache=True)
def _cell_of(x, lo, h, nc, periodic):
    i = math.floor((x - lo) / h)
    if periodic:
        return i % nc
    return min(max(i, 0), nc - 1)


@njit(cache=True)
def _build_cells(pos, n, lo, h, nc, periodic, head, nxt):
    head[:] = -1
    for b in range(n):
        ci = _cell_of(pos[b, 0], lo[0], h[0], nc[0], periodic)
        cj = _cell_of(pos[b, 1], lo[1], h[1], nc[1], periodic)
        ck = _cell_of(pos[b, 2], lo[2], h[2], nc[2], periodic)
        cell = (ci * nc[1] + cj) * nc[2] + ck
        nxt[b] = head[cell]
        head[cell] = b


@njit(cache=True)
def _overlaps_any(
    b,
    cb,
    Rb,
    sb,
    n,
    pos,
    rot,
    scale,
    brad,
    box,
    periodic,
    lo,
    h,
    nc,
    head,
    nxt,
    start,
    count,
    poff,
    prot,
    pcode,
    ppar,
    ppoly,
    prad,
    pin,
    gap,
    verts,
    vstart,
    vcount,
):
    """Whether body ``b`` at ``cb`` with axes ``Rb`` and the scale ``sb`` comes closer than
    ``gap`` to another body of the cells (the bodies ``< n`` listed in them, but ``b``, at
    their ``scale``)."""
    ci = _cell_of(cb[0], lo[0], h[0], nc[0], periodic)
    cj = _cell_of(cb[1], lo[1], h[1], nc[1], periodic)
    ck = _cell_of(cb[2], lo[2], h[2], nc[2], periodic)
    other = np.empty(3)
    ni, nj, nk = min(3, nc[0]), min(3, nc[1]), min(3, nc[2])
    for di in range(ni):
        ii = (ci + di - 1) if ni == 3 else di
        if periodic:
            ii %= nc[0]
        elif ii < 0 or ii >= nc[0]:
            continue
        for dj in range(nj):
            jj = (cj + dj - 1) if nj == 3 else dj
            if periodic:
                jj %= nc[1]
            elif jj < 0 or jj >= nc[1]:
                continue
            for dk in range(nk):
                kk = (ck + dk - 1) if nk == 3 else dk
                if periodic:
                    kk %= nc[2]
                elif kk < 0 or kk >= nc[2]:
                    continue
                s = head[(ii * nc[1] + jj) * nc[2] + kk]
                while s >= 0:
                    if s != b and s < n:
                        dx = pos[s, 0] - cb[0]
                        dy = pos[s, 1] - cb[1]
                        dz = pos[s, 2] - cb[2]
                        if periodic:
                            dx -= box[0] * math.floor(dx / box[0] + 0.5)
                            dy -= box[1] * math.floor(dy / box[1] + 0.5)
                            dz -= box[2] * math.floor(dz / box[2] + 0.5)
                        lim = sb * brad[b] + scale[s] * brad[s] + gap
                        if dx * dx + dy * dy + dz * dz < lim * lim:
                            other[0] = cb[0] + dx
                            other[1] = cb[1] + dy
                            other[2] = cb[2] + dz
                            d = bodies_distance(
                                cb,
                                Rb,
                                sb,
                                other,
                                rot[s],
                                scale[s],
                                b,
                                s,
                                start,
                                count,
                                poff,
                                prot,
                                pcode,
                                ppar,
                                ppoly,
                                prad,
                                pin,
                                gap,
                                False,
                                verts,
                                vstart,
                                vcount,
                            )
                            if d <= 0.0 or d < gap:
                                return True
                    s = nxt[s]
    return False


@njit(cache=True)
def _clearance(
    b,
    cb,
    Rb,
    sb,
    n,
    pos,
    rot,
    scale,
    brad,
    box,
    lo,
    h,
    nc,
    head,
    nxt,
    start,
    count,
    poff,
    prot,
    pcode,
    ppar,
    ppoly,
    prad,
    pin,
    horizon,
    verts,
    vstart,
    vcount,
):
    """A lower bound, within 5 %, of the distance from body ``b`` (at ``cb``, axes ``Rb``,
    scale ``sb``) to the nearest other body of the cells of a periodic box, or ``horizon``
    when none comes closer."""
    ci = _cell_of(cb[0], lo[0], h[0], nc[0], True)
    cj = _cell_of(cb[1], lo[1], h[1], nc[1], True)
    ck = _cell_of(cb[2], lo[2], h[2], nc[2], True)
    other = np.empty(3)
    best = horizon
    ni, nj, nk = min(3, nc[0]), min(3, nc[1]), min(3, nc[2])
    for di in range(ni):
        ii = ((ci + di - 1) if ni == 3 else di) % nc[0]
        for dj in range(nj):
            jj = ((cj + dj - 1) if nj == 3 else dj) % nc[1]
            for dk in range(nk):
                kk = ((ck + dk - 1) if nk == 3 else dk) % nc[2]
                s = head[(ii * nc[1] + jj) * nc[2] + kk]
                while s >= 0:
                    if s != b and s < n:
                        dx = pos[s, 0] - cb[0]
                        dy = pos[s, 1] - cb[1]
                        dz = pos[s, 2] - cb[2]
                        dx -= box[0] * math.floor(dx / box[0] + 0.5)
                        dy -= box[1] * math.floor(dy / box[1] + 0.5)
                        dz -= box[2] * math.floor(dz / box[2] + 0.5)
                        lim = sb * brad[b] + scale[s] * brad[s] + best
                        if dx * dx + dy * dy + dz * dz < lim * lim:
                            other[0] = cb[0] + dx
                            other[1] = cb[1] + dy
                            other[2] = cb[2] + dz
                            d = bodies_distance(
                                cb,
                                Rb,
                                sb,
                                other,
                                rot[s],
                                scale[s],
                                b,
                                s,
                                start,
                                count,
                                poff,
                                prot,
                                pcode,
                                ppar,
                                ppoly,
                                prad,
                                pin,
                                0.0,
                                True,
                                verts,
                                vstart,
                                vcount,
                                0.05,
                                True,
                            )
                            if d < best:
                                best = d
                                if best <= 0.0:
                                    return 0.0
                    s = nxt[s]
    return best


@njit(cache=True)
def rsa_bodies(
    rot,
    scale,
    brad,
    start,
    count,
    poff,
    prot,
    pcode,
    ppar,
    ppoly,
    prad,
    pin,
    box,
    periodic,
    lo,
    h,
    nc,
    gap,
    candidates,
    pos,
    placed,
    stop,
    head,
    nxt,
    verts,
    vstart,
    vcount,
):
    """Random sequential addition of bodies of fixed axes (``rot``) in the order given: try the
    ``candidates`` centres in turn for the body ``placed``, keep it where it comes no closer
    than ``gap`` to those placed, then the next one, up to the body ``stop`` (excluded). The
    cells (``head``, ``nxt``) list the bodies placed; they are at least as large as the
    largest interaction distance. Returns the number of bodies placed and of candidates
    used."""
    n_total = min(rot.shape[0], stop)
    used = 0
    cb = np.empty(3)
    for c in range(candidates.shape[0]):
        if placed >= n_total:
            break
        used += 1
        cb[0], cb[1], cb[2] = candidates[c, 0], candidates[c, 1], candidates[c, 2]
        if not _overlaps_any(
            placed,
            cb,
            rot[placed],
            scale[placed],
            placed,
            pos,
            rot,
            scale,
            brad,
            box,
            periodic,
            lo,
            h,
            nc,
            head,
            nxt,
            start,
            count,
            poff,
            prot,
            pcode,
            ppar,
            ppoly,
            prad,
            pin,
            gap,
            verts,
            vstart,
            vcount,
        ):
            pos[placed, 0], pos[placed, 1], pos[placed, 2] = cb[0], cb[1], cb[2]
            ci = _cell_of(cb[0], lo[0], h[0], nc[0], periodic)
            cj = _cell_of(cb[1], lo[1], h[1], nc[1], periodic)
            ck = _cell_of(cb[2], lo[2], h[2], nc[2], periodic)
            cell = (ci * nc[1] + cj) * nc[2] + ck
            nxt[placed] = head[cell]
            head[cell] = placed
            placed += 1
    return placed, used


@njit(cache=True)
def _blocked(b, Rb, t, x0, u, cb, pos, rot, scale, brad, box, periodic, lo, h, nc, head, nxt,
             start, count, poff, prot, pcode, ppar, ppoly, prad, pin, gap, verts, vstart,
             vcount):  # fmt: skip
    """Whether body ``b`` at ``x0 + t u`` (set in ``cb``) with the axes ``Rb`` leaves the box
    (not periodic) or comes closer than ``gap`` to one of the bodies ``< b`` placed in the
    cells."""
    for a in range(3):
        cb[a] = x0[a] + t * u[a]
        if periodic:
            cb[a] = cb[a] % box[a]
        elif cb[a] < 0.0 or cb[a] >= box[a]:
            return True
    return _overlaps_any(b, cb, Rb, scale[b], b, pos, rot, scale, brad, box, periodic, lo,
                         h, nc, head, nxt, start, count, poff, prot, pcode, ppar, ppoly, prad,
                         pin, gap, verts, vstart, vcount)  # fmt: skip


@njit(cache=True)
def absorb_bodies(rot, scale, brad, start, count, poff, prot, pcode, ppar, ppoly, prad, pin, box,
                  periodic, lo, h, nc, gap, candidates, directions, turns, turn, step, travel,
                  pos, placed, stop, head, nxt, verts, vstart, vcount):  # fmt: skip
    """The sequential absorption of Jeulin (2021, §7.7) of bodies, in the order given: the
    body ``placed`` set at a candidate centre, with the candidate axes (``turns``; its own
    axes when not ``turn``), and moved along the candidate direction by steps of
    ``step[b]``, up to ``travel[b]``: from a free start until it meets a body placed (the
    attraction), from a start where it overlaps one until it is free (the repulsion); kept
    at the free position nearest to the contact (a bisection of the last step: its centre
    in ``pos``, its axes in ``rot``), or the next candidate tried when none is found.
    Returns the number of bodies placed and of candidates used (the cells as in
    :func:`rsa_bodies`)."""
    n_total = min(rot.shape[0], stop)
    used = 0
    cb = np.empty(3)
    x0 = np.empty(3)
    u = np.empty(3)
    for c in range(candidates.shape[0]):
        if placed >= n_total:
            break
        used += 1
        b = placed
        for a in range(3):
            x0[a], u[a] = candidates[c, a], directions[c, a]
        Rc = turns[c] if turn else rot[b]
        s = step[b]
        m = max(1, math.ceil(travel[b] / s))
        start_blocked = _blocked(
            b,
            Rc,
            0.0,
            x0,
            u,
            cb,
            pos,
            rot,
            scale,
            brad,
            box,
            periodic,
            lo,
            h,
            nc,
            head,
            nxt,
            start,
            count,
            poff,
            prot,
            pcode,
            ppar,
            ppoly,
            prad,
            pin,
            gap,
            verts,
            vstart,
            vcount,
        )
        ok = False
        t_free = 0.0
        t_prev = 0.0
        for k in range(1, m + 1):
            t = k * s
            if (
                _blocked(
                    b,
                    Rc,
                    t,
                    x0,
                    u,
                    cb,
                    pos,
                    rot,
                    scale,
                    brad,
                    box,
                    periodic,
                    lo,
                    h,
                    nc,
                    head,
                    nxt,
                    start,
                    count,
                    poff,
                    prot,
                    pcode,
                    ppar,
                    ppoly,
                    prad,
                    pin,
                    gap,
                    verts,
                    vstart,
                    vcount,
                )
                != start_blocked
            ):
                lo_t, hi_t = t_prev, t  # the state changes between them
                for _ in range(10):
                    mid = 0.5 * (lo_t + hi_t)
                    if (
                        _blocked(
                            b,
                            Rc,
                            mid,
                            x0,
                            u,
                            cb,
                            pos,
                            rot,
                            scale,
                            brad,
                            box,
                            periodic,
                            lo,
                            h,
                            nc,
                            head,
                            nxt,
                            start,
                            count,
                            poff,
                            prot,
                            pcode,
                            ppar,
                            ppoly,
                            prad,
                            pin,
                            gap,
                            verts,
                            vstart,
                            vcount,
                        )
                        == start_blocked
                    ):
                        lo_t = mid
                    else:
                        hi_t = mid
                t_free = hi_t if start_blocked else lo_t
                ok = True
                break
            t_prev = t
        if not ok and not start_blocked:  # free all along: kept at the end of its travel
            t_free, ok = t_prev, True
        if not ok or _blocked(
            b,
            Rc,
            t_free,
            x0,
            u,
            cb,
            pos,
            rot,
            scale,
            brad,
            box,
            periodic,
            lo,
            h,
            nc,
            head,
            nxt,
            start,
            count,
            poff,
            prot,
            pcode,
            ppar,
            ppoly,
            prad,
            pin,
            gap,
            verts,
            vstart,
            vcount,
        ):
            continue
        pos[b, 0], pos[b, 1], pos[b, 2] = cb[0], cb[1], cb[2]
        rot[b, :, :] = Rc.copy()
        ci = _cell_of(cb[0], lo[0], h[0], nc[0], periodic)
        cj = _cell_of(cb[1], lo[1], h[1], nc[1], periodic)
        ck = _cell_of(cb[2], lo[2], h[2], nc[2], periodic)
        cell = (ci * nc[1] + cj) * nc[2] + ck
        nxt[b] = head[cell]
        head[cell] = b
        placed += 1
    return placed, used


@njit(cache=True)
def accept_bodies(pos, rot, brad, start, count, poff, prot, pcode, ppar, ppoly, prad, pin, box,
                  periodic, lo, h, nc, head, nxt, gap, order, accepted, wanted, verts, vstart,
                  vcount):  # fmt: skip
    """Random sequential addition of candidate bodies, each at its own centre and axes: in
    ``order``, a candidate is kept when it comes no closer than ``gap`` to those kept (and to
    the bodies already listed in the cells), until ``wanted`` are kept. Marks them in
    ``accepted`` and links them into the cells; returns their number."""
    n = pos.shape[0]
    ones = np.ones(n)
    kept = 0
    for t in range(order.shape[0]):
        if kept >= wanted:
            break
        b = order[t]
        if _overlaps_any(b, pos[b], rot[b], 1.0, n, pos, rot, ones, brad, box, periodic, lo, h,
                         nc, head, nxt, start, count, poff, prot, pcode, ppar, ppoly, prad, pin,
                         gap, verts, vstart, vcount):  # fmt: skip
            continue
        accepted[b] = True
        cell = _cell_index(pos[b], lo, h, nc, periodic)
        nxt[b] = head[cell]
        head[cell] = b
        kept += 1
    return kept


@njit(cache=True)
def any_overlap(
    pos,
    rot,
    scale,
    brad,
    start,
    count,
    poff,
    prot,
    pcode,
    ppar,
    ppoly,
    prad,
    pin,
    box,
    periodic,
    lo,
    h,
    nc,
    head,
    nxt,
    gap,
    verts,
    vstart,
    vcount,
):
    """Whether any two bodies come closer than ``gap``."""
    n = pos.shape[0]
    for b in range(n):
        if _overlaps_any(
            b,
            pos[b],
            rot[b],
            scale[b],
            n,
            pos,
            rot,
            scale,
            brad,
            box,
            periodic,
            lo,
            h,
            nc,
            head,
            nxt,
            start,
            count,
            poff,
            prot,
            pcode,
            ppar,
            ppoly,
            prad,
            pin,
            gap,
            verts,
            vstart,
            vcount,
        ):
            return True
    return False


@njit(cache=True)
def _cell_index(x, lo, h, nc, periodic):
    return (
        _cell_of(x[0], lo[0], h[0], nc[0], periodic) * nc[1]
        + _cell_of(x[1], lo[1], h[1], nc[1], periodic)
    ) * nc[2] + _cell_of(x[2], lo[2], h[2], nc[2], periodic)


@njit(cache=True)
def _random_turn(q, turn, tq):
    """``tq``: the quaternion ``q`` turned by an angle up to ``turn`` about a random axis."""
    ux, uy, uz = np.random.normal(), np.random.normal(), np.random.normal()  # noqa: NPY002
    un = math.sqrt(ux * ux + uy * uy + uz * uz) + 1e-300
    angle = turn * (2.0 * np.random.random() - 1.0)  # noqa: NPY002
    sa = math.sin(0.5 * angle) / un
    dq0, dq1, dq2, dq3 = math.cos(0.5 * angle), ux * sa, uy * sa, uz * sa
    tq[0] = dq0 * q[0] - dq1 * q[1] - dq2 * q[2] - dq3 * q[3]
    tq[1] = dq0 * q[1] + dq1 * q[0] + dq2 * q[3] - dq3 * q[2]
    tq[2] = dq0 * q[2] - dq1 * q[3] + dq2 * q[0] + dq3 * q[1]
    tq[3] = dq0 * q[3] + dq1 * q[2] - dq2 * q[1] + dq3 * q[0]
    qn = math.sqrt(tq[0] ** 2 + tq[1] ** 2 + tq[2] ** 2 + tq[3] ** 2)
    for k in range(4):
        tq[k] /= qn


@njit(cache=True)
def _relink(b, old, new, head, nxt):
    """Move body ``b`` from the cell ``old`` to the cell ``new`` of the linked lists."""
    if old == new:
        return
    s = head[old]
    prev = -1
    while s >= 0 and s != b:
        prev = s
        s = nxt[s]
    if prev < 0:
        head[old] = nxt[b]
    else:
        nxt[prev] = nxt[b]
    nxt[b] = head[new]
    head[new] = b


@njit(cache=True)
def grow_bodies(
    pos,
    quat,
    scale,
    brad,
    start,
    count,
    poff,
    prot,
    pcode,
    ppar,
    ppoly,
    prad,
    pin,
    box,
    axes,
    sweeps,
    step,
    turn,
    growth,
    patience,
    seed,
    verts,
    vstart,
    vcount,
):
    """Hard-particle Monte Carlo packing of bodies in a periodic box by their growth: sweeps of
    random translations (up to ``step``) and rotations (up to ``turn`` radians about a random
    axis) of each body, rejected when they bring it into contact with another, and of its
    growth: its ``scale`` ``s`` towards 1 by the part ``growth`` of its clearance ``d`` (the
    exact distance to its nearest neighbour) over its bounding radius ``r``, ``s' = s +
    growth d / r`` — scaled about its centre, it stays within ``(s' - s) r < d`` of itself,
    so that no growth needs a test. Each body grows as its neighbours leave it room: no
    single contact holds the others back, as an affine compression of the box would.
    ``axes`` masks the axes of the translations (all three, or two for bodies kept in a
    plane). The steps adapt to an acceptance near a third. Stops when every scale is 1, when
    their mean has not grown by a hundred-thousandth for ``patience`` sweeps (jammed), or
    after ``sweeps`` sweeps. Returns the number of sweeps run; ``pos``,
    ``quat`` and ``scale`` are updated in place."""
    np.random.seed(seed)  # noqa: NPY002 (the generator of Numba)
    n = pos.shape[0]
    rot = np.empty((n, 3, 3))
    for b in range(n):
        _quat_matrix(quat[b], rot[b])
    rmax = 0.0
    for b in range(n):
        rmax = max(rmax, brad[b])
    # cells of three bounding radii at least: the bodies of the 27 cells about a body are all
    # those whose surfaces may come within ``h - s r - rmax`` of it
    reach = 3.0 * rmax + 1e-12
    lo = np.zeros(3)
    h = np.empty(3)
    nc = np.empty(3, dtype=np.int64)
    for k in range(3):
        nc[k] = max(1, math.floor(box[k] / reach))
        h[k] = box[k] / nc[k]
    hmin = min(h[0], min(h[1], h[2]))
    bmin = min(box[0], min(box[1], box[2]))
    head = np.empty(nc[0] * nc[1] * nc[2], dtype=np.int64)
    nxt = np.empty(n, dtype=np.int64)
    for b in range(n):
        for k in range(3):
            pos[b, k] -= box[k] * math.floor(pos[b, k] / box[k])
    _build_cells(pos, n, lo, h, nc, True, head, nxt)
    trial = np.empty(3)
    tq = np.empty(4)
    tR = np.empty((3, 3))
    done = 0
    best = 0.0
    for b in range(n):
        best += scale[b]
    best /= max(n, 1)
    still = 0
    for sweep in range(sweeps):
        done = sweep + 1
        moved = 0
        grown = 0
        tried = 0
        for _ in range(n):
            b = np.random.randint(n)  # noqa: NPY002
            for k in range(3):
                trial[k] = pos[b, k]
                if axes[k]:
                    trial[k] += step * (2.0 * np.random.random() - 1.0)  # noqa: NPY002
                trial[k] -= box[k] * math.floor(trial[k] / box[k])
            _random_turn(quat[b], turn, tq)
            _quat_matrix(tq, tR)
            if not _overlaps_any(
                b,
                trial,
                tR,
                scale[b],
                n,
                pos,
                rot,
                scale,
                brad,
                box,
                True,
                lo,
                h,
                nc,
                head,
                nxt,
                start,
                count,
                poff,
                prot,
                pcode,
                ppar,
                ppoly,
                prad,
                pin,
                0.0,
                verts,
                vstart,
                vcount,
            ):
                old = _cell_index(pos[b], lo, h, nc, True)
                new = _cell_index(trial, lo, h, nc, True)
                for k in range(3):
                    pos[b, k] = trial[k]
                for k in range(4):
                    quat[b, k] = tq[k]
                for i in range(3):
                    for j in range(3):
                        rot[b, i, j] = tR[i, j]
                _relink(b, old, new, head, nxt)
                moved += 1
            if scale[b] < 1.0:
                # grow by a part of the room left: scaled about its centre by s'/s, the body
                # stays within (s' - s) brad of itself, closer than its clearance
                tried += 1
                horizon = min(
                    brad[b], min(hmin - scale[b] * brad[b] - rmax, 0.5 * bmin - 2.0 * rmax)
                )
                room = _clearance(
                    b,
                    pos[b],
                    rot[b],
                    scale[b],
                    n,
                    pos,
                    rot,
                    scale,
                    brad,
                    box,
                    lo,
                    h,
                    nc,
                    head,
                    nxt,
                    start,
                    count,
                    poff,
                    prot,
                    pcode,
                    ppar,
                    ppoly,
                    prad,
                    pin,
                    horizon,
                    verts,
                    vstart,
                    vcount,
                )
                # a margin above the round-off of the distances (relative 1e-12)
                room -= 1e-9 * rmax
                if room > 0.0:
                    scale[b] = min(1.0, scale[b] + growth * room / brad[b])
                    grown += 1
        rate = moved / max(n, 1)
        if rate > 0.4:
            step = min(step * 1.1, rmax + 1e-12)
            turn = min(turn * 1.1, math.pi)
        elif rate < 0.25:
            step *= 0.9
            turn *= 0.9
        mean = 0.0
        full = True
        for b in range(n):
            mean += scale[b]
            if scale[b] < 1.0:
                full = False
        if full:
            break
        mean /= max(n, 1)
        if mean > best * (1.0 + 1e-5):
            best = mean
            still = 0
        else:
            still += 1
            if still >= patience:
                break
    return done


@njit(cache=True)
def compress_bodies(
    pos,
    quat,
    brad,
    start,
    count,
    poff,
    prot,
    pcode,
    ppar,
    ppoly,
    prad,
    pin,
    box,
    axes,
    target_box,
    sweeps,
    step,
    turn,
    squeeze,
    min_squeeze,
    patience,
    seed,
    verts,
    vstart,
    vcount,
):
    """Hard-particle Monte Carlo compression of bodies in a periodic box: sweeps of random
    translations (up to ``step``) and rotations (up to ``turn`` radians about a random axis)
    of each body, rejected when they bring it into contact with another, each followed by a
    trial affine compression of the box along ``axes`` (a mask) by a factor ``exp(-u
    squeeze)``, ``u`` uniform in ``[0, 1)``, rejected when it makes two bodies overlap (the
    isobaric moves of an infinite pressure): a uniaxial compaction. The steps adapt to an
    acceptance near a third, ``squeeze`` to an acceptance of the compressions between a fifth
    and a half. Stops when the box reaches ``target_box`` along the compressed axes, when
    ``squeeze`` has stayed below ``min_squeeze`` for ``patience`` sweeps (jammed), or after
    ``sweeps`` sweeps. Returns the number of sweeps run; ``box``, ``pos`` and ``quat`` are
    updated in place."""
    np.random.seed(seed)  # noqa: NPY002 (the generator of Numba)
    n = pos.shape[0]
    rot = np.empty((n, 3, 3))
    for b in range(n):
        _quat_matrix(quat[b], rot[b])
    ones = np.ones(n)
    rmax = 0.0
    for b in range(n):
        rmax = max(rmax, brad[b])
    reach = 2.0 * rmax + 1e-12
    head = np.empty(1, dtype=np.int64)
    nxt = np.empty(n, dtype=np.int64)
    lo = np.zeros(3)
    h = np.empty(3)
    nc = np.empty(3, dtype=np.int64)
    trial = np.empty(3)
    tq = np.empty(4)
    tR = np.empty((3, 3))
    factor = np.empty(3)
    old_box = np.empty(3)
    done = 0
    tried = 0
    taken = 0
    stuck = 0
    for sweep in range(sweeps):
        done = sweep + 1
        for k in range(3):
            nc[k] = max(1, math.floor(box[k] / reach))
            h[k] = box[k] / nc[k]
        cells = nc[0] * nc[1] * nc[2]
        if head.shape[0] != cells:
            head = np.empty(cells, dtype=np.int64)
        for b in range(n):
            for k in range(3):
                pos[b, k] -= box[k] * math.floor(pos[b, k] / box[k])
        _build_cells(pos, n, lo, h, nc, True, head, nxt)
        accepted = 0
        for _ in range(n):
            b = np.random.randint(n)  # noqa: NPY002
            for k in range(3):
                trial[k] = pos[b, k] + step * (2.0 * np.random.random() - 1.0)  # noqa: NPY002
                trial[k] -= box[k] * math.floor(trial[k] / box[k])
            _random_turn(quat[b], turn, tq)
            _quat_matrix(tq, tR)
            if _overlaps_any(
                b,
                trial,
                tR,
                1.0,
                n,
                pos,
                rot,
                ones,
                brad,
                box,
                True,
                lo,
                h,
                nc,
                head,
                nxt,
                start,
                count,
                poff,
                prot,
                pcode,
                ppar,
                ppoly,
                prad,
                pin,
                0.0,
                verts,
                vstart,
                vcount,
            ):
                continue
            old = _cell_index(pos[b], lo, h, nc, True)
            new = _cell_index(trial, lo, h, nc, True)
            for k in range(3):
                pos[b, k] = trial[k]
            for k in range(4):
                quat[b, k] = tq[k]
            for i in range(3):
                for j in range(3):
                    rot[b, i, j] = tR[i, j]
            _relink(b, old, new, head, nxt)
            accepted += 1
        rate = accepted / max(n, 1)
        if rate > 0.4:
            step = min(step * 1.1, rmax + 1e-12)
            turn = min(turn * 1.1, math.pi)
        elif rate < 0.25:
            step *= 0.9
            turn *= 0.9
        reached = True
        for k in range(3):
            if axes[k] and box[k] > target_box[k] * (1.0 + 1e-12):
                reached = False
        if reached:
            break
        u = np.random.random()  # noqa: NPY002
        for k in range(3):
            factor[k] = 1.0
            if axes[k] and box[k] > target_box[k]:
                factor[k] = max(math.exp(-u * squeeze), target_box[k] / box[k])
            old_box[k] = box[k]
        for k in range(3):
            box[k] *= factor[k]
            for b in range(n):
                pos[b, k] *= factor[k]
            nc[k] = max(1, math.floor(box[k] / reach))
            h[k] = box[k] / nc[k]
        cells = nc[0] * nc[1] * nc[2]
        if head.shape[0] != cells:
            head = np.empty(cells, dtype=np.int64)
        _build_cells(pos, n, lo, h, nc, True, head, nxt)
        tried += 1
        if any_overlap(
            pos,
            rot,
            ones,
            brad,
            start,
            count,
            poff,
            prot,
            pcode,
            ppar,
            ppoly,
            prad,
            pin,
            box,
            True,
            lo,
            h,
            nc,
            head,
            nxt,
            0.0,
            verts,
            vstart,
            vcount,
        ):
            for k in range(3):
                for b in range(n):
                    pos[b, k] /= factor[k]
                box[k] = old_box[k]
        else:
            taken += 1
        if tried >= 10:
            if taken > 5:
                squeeze = min(squeeze * 1.5, 0.05)
            elif taken < 2:
                squeeze *= 0.6
            tried = 0
            taken = 0
        if squeeze < min_squeeze:
            stuck += 1
            if stuck >= patience:
                break
        else:
            stuck = 0
    return done


# -- rasterization and functions at points ------------------------------------------------------


@njit(cache=True)
def _image_range(c, r, x0, h, n, period, periodic):
    """The periodic images (shifts ``m * period``) of an interval ``[c - r, c + r]`` that
    meet the centres ``x0 + (i + 0.5) h`` of a grid of ``n`` points."""
    lo_x = x0 + 0.5 * h
    hi_x = x0 + (n - 0.5) * h
    if not periodic:
        return 0, 0
    first = math.floor((lo_x - r - c) / period)
    last = math.ceil((hi_x + r - c) / period)
    return first, last


@njit(cache=True)
def rasterize(
    bpos,
    brot,
    start,
    count,
    poff,
    prot,
    pcode,
    ppar,
    ppoly,
    prad,
    origin,
    spacing,
    shape,
    period,
    periodic,
    labels,
    verts,
    vstart,
    vcount,
    planes,
    pstart,
    pcount,
):
    """The label of the body that holds the centre of each voxel (bodies in order, the later
    over the earlier; voxels outside any body keep their label)."""
    Rw = np.empty((3, 3))
    cw = np.empty(3)
    for b in range(bpos.shape[0]):
        for p in range(start[b], start[b] + count[b]):
            for k in range(3):
                cw[k] = (
                    bpos[b, k]
                    + brot[b, k, 0] * poff[p, 0]
                    + brot[b, k, 1] * poff[p, 1]
                    + brot[b, k, 2] * poff[p, 2]
                )
            _compose(brot[b], prot[p], Rw)
            r = prad[p]
            f0, l0 = _image_range(cw[0], r, origin[0], spacing[0], shape[0], period[0], periodic)
            f1, l1 = _image_range(cw[1], r, origin[1], spacing[1], shape[1], period[1], periodic)
            f2, l2 = _image_range(cw[2], r, origin[2], spacing[2], shape[2], period[2], periodic)
            for m0 in range(f0, l0 + 1):
                cx = cw[0] + m0 * period[0]
                i0 = max(0, math.ceil((cx - r - origin[0]) / spacing[0] - 0.5))
                i1 = min(shape[0] - 1, math.floor((cx + r - origin[0]) / spacing[0] - 0.5))
                for m1 in range(f1, l1 + 1):
                    cy = cw[1] + m1 * period[1]
                    j0 = max(0, math.ceil((cy - r - origin[1]) / spacing[1] - 0.5))
                    j1 = min(shape[1] - 1, math.floor((cy + r - origin[1]) / spacing[1] - 0.5))
                    for m2 in range(f2, l2 + 1):
                        cz = cw[2] + m2 * period[2]
                        k0 = max(0, math.ceil((cz - r - origin[2]) / spacing[2] - 0.5))
                        k1 = min(shape[2] - 1, math.floor((cz + r - origin[2]) / spacing[2] - 0.5))
                        for i in range(i0, i1 + 1):
                            x = origin[0] + (i + 0.5) * spacing[0]
                            for j in range(j0, j1 + 1):
                                y = origin[1] + (j + 0.5) * spacing[1]
                                for k in range(k0, k1 + 1):
                                    z = origin[2] + (k + 0.5) * spacing[2]
                                    f = world_function(
                                        pcode[p],
                                        ppar[p],
                                        ppoly[p],
                                        cx,
                                        cy,
                                        cz,
                                        Rw,
                                        x,
                                        y,
                                        z,
                                        verts,
                                        vstart,
                                        vcount,
                                        planes,
                                        pstart,
                                        pcount,
                                    )
                                    if f <= 0.0:
                                        labels[i, j, k] = b


@njit(cache=True)
def function_grid(
    bpos,
    brot,
    bphase,
    start,
    count,
    poff,
    prot,
    pcode,
    ppar,
    ppoly,
    prad,
    pin,
    pout,
    origin,
    spacing,
    shape,
    period,
    periodic,
    band,
    out,
    verts,
    vstart,
    vcount,
    planes,
    pstart,
    pcount,
):
    """The smallest implicit function of the bodies of each phase at the centres of the voxels
    (``out[phase]``, initialized by the caller to ``band``; the last row: of all the bodies),
    wherever it is below ``band``: within ``min(r (1 + band / r_in), r_out + band)`` of the
    centre of each primitive (``r``, ``r_in`` and ``r_out`` its bounding, inner and outer
    radii; the set where the function of a convex primitive is below ``t`` lies in the
    primitive scaled by ``1 + t / r_in`` about its centre, the function of an intersection of
    half-spaces and balls holding the ball of radius ``r_in`` being the largest of their
    signed distances; and every function is at least ``|y| - r_out``)."""
    Rw = np.empty((3, 3))
    cw = np.empty(3)
    last = out.shape[0] - 1
    for b in range(bpos.shape[0]):
        ph = bphase[b]
        for p in range(start[b], start[b] + count[b]):
            for k in range(3):
                cw[k] = (
                    bpos[b, k]
                    + brot[b, k, 0] * poff[p, 0]
                    + brot[b, k, 1] * poff[p, 1]
                    + brot[b, k, 2] * poff[p, 2]
                )
            _compose(brot[b], prot[p], Rw)
            r = min(prad[p] * (1.0 + band / pin[p]), pout[p] + band)
            f0, l0 = _image_range(cw[0], r, origin[0], spacing[0], shape[0], period[0], periodic)
            f1, l1 = _image_range(cw[1], r, origin[1], spacing[1], shape[1], period[1], periodic)
            f2, l2 = _image_range(cw[2], r, origin[2], spacing[2], shape[2], period[2], periodic)
            for m0 in range(f0, l0 + 1):
                cx = cw[0] + m0 * period[0]
                i0 = max(0, math.ceil((cx - r - origin[0]) / spacing[0] - 0.5))
                i1 = min(shape[0] - 1, math.floor((cx + r - origin[0]) / spacing[0] - 0.5))
                for m1 in range(f1, l1 + 1):
                    cy = cw[1] + m1 * period[1]
                    j0 = max(0, math.ceil((cy - r - origin[1]) / spacing[1] - 0.5))
                    j1 = min(shape[1] - 1, math.floor((cy + r - origin[1]) / spacing[1] - 0.5))
                    for m2 in range(f2, l2 + 1):
                        cz = cw[2] + m2 * period[2]
                        k0 = max(0, math.ceil((cz - r - origin[2]) / spacing[2] - 0.5))
                        k1 = min(shape[2] - 1, math.floor((cz + r - origin[2]) / spacing[2] - 0.5))
                        for i in range(i0, i1 + 1):
                            x = origin[0] + (i + 0.5) * spacing[0]
                            for j in range(j0, j1 + 1):
                                y = origin[1] + (j + 0.5) * spacing[1]
                                for k in range(k0, k1 + 1):
                                    z = origin[2] + (k + 0.5) * spacing[2]
                                    f = world_function(
                                        pcode[p],
                                        ppar[p],
                                        ppoly[p],
                                        cx,
                                        cy,
                                        cz,
                                        Rw,
                                        x,
                                        y,
                                        z,
                                        verts,
                                        vstart,
                                        vcount,
                                        planes,
                                        pstart,
                                        pcount,
                                    )
                                    if f < out[ph, i, j, k]:
                                        out[ph, i, j, k] = f
                                    if f < out[last, i, j, k]:
                                        out[last, i, j, k] = f


@njit(cache=True)
def functions_at(
    points,
    cand_ptr,
    cand_body,
    cand_shift,
    bpos,
    brot,
    bphase,
    start,
    count,
    poff,
    prot,
    pcode,
    ppar,
    ppoly,
    out,
    verts,
    vstart,
    vcount,
    planes,
    pstart,
    pcount,
):
    """The smallest implicit function of the candidate bodies of each phase at points
    (``out[point, phase]``, initialized by the caller; the last column: of all the bodies),
    the candidates of point ``i`` being ``cand_body[cand_ptr[i]:cand_ptr[i + 1]]``, each at
    the periodic shift ``cand_shift``. Returns the body holding each point (-1: none; the
    last of the candidates that holds it)."""
    Rw = np.empty((3, 3))
    cw = np.empty(3)
    last = out.shape[1] - 1
    holder = np.full(points.shape[0], -1, dtype=np.int64)
    for i in range(points.shape[0]):
        for t in range(cand_ptr[i], cand_ptr[i + 1]):
            b = cand_body[t]
            ph = bphase[b]
            for p in range(start[b], start[b] + count[b]):
                for k in range(3):
                    cw[k] = (
                        bpos[b, k]
                        + cand_shift[t, k]
                        + brot[b, k, 0] * poff[p, 0]
                        + brot[b, k, 1] * poff[p, 1]
                        + brot[b, k, 2] * poff[p, 2]
                    )
                _compose(brot[b], prot[p], Rw)
                f = world_function(
                    pcode[p],
                    ppar[p],
                    ppoly[p],
                    cw[0],
                    cw[1],
                    cw[2],
                    Rw,
                    points[i, 0],
                    points[i, 1],
                    points[i, 2],
                    verts,
                    vstart,
                    vcount,
                    planes,
                    pstart,
                    pcount,
                )
                if f < out[i, ph]:
                    out[i, ph] = f
                if f < out[i, last]:
                    out[i, last] = f
                if f <= 0.0:
                    holder[i] = b
    return holder


@njit(cache=True)
def functions_at_primitives(points, cand_ptr, cand_prim, cand_shift, pc, pR, pbody, bphase,
                            pcode, ppar, ppoly, out, verts, vstart, vcount, planes, pstart,
                            pcount):  # fmt: skip
    """As :func:`functions_at`, with candidate primitives (their world centres ``pc`` and axes
    ``pR``, their bodies ``pbody``) rather than whole bodies: the clumps of many primitives
    (dendrites) need only those near each point. Returns the body holding each point (-1:
    none)."""
    last = out.shape[1] - 1
    holder = np.full(points.shape[0], -1, dtype=np.int64)
    for i in range(points.shape[0]):
        for t in range(cand_ptr[i], cand_ptr[i + 1]):
            p = cand_prim[t]
            b = pbody[p]
            ph = bphase[b]
            f = world_function(pcode[p], ppar[p], ppoly[p], pc[p, 0] + cand_shift[t, 0],
                               pc[p, 1] + cand_shift[t, 1], pc[p, 2] + cand_shift[t, 2], pR[p],
                               points[i, 0], points[i, 1], points[i, 2], verts, vstart, vcount,
                               planes, pstart, pcount)  # fmt: skip
            if f < out[i, ph]:
                out[i, ph] = f
            if f < out[i, last]:
                out[i, last] = f
            if f <= 0.0:
                holder[i] = b
    return holder


@njit(cache=True)
def contact_pairs(
    pos,
    rot,
    brad,
    start,
    count,
    poff,
    prot,
    pcode,
    ppar,
    ppoly,
    prad,
    pin,
    box,
    periodic,
    tolerance,
    verts,
    vstart,
    vcount,
):
    """The pairs of bodies closer than ``tolerance`` (in contact), with their exact distance (0
    when they overlap) and the unit vector between their centres (the nearest periodic
    images): ``(i, j, d, nx, ny, nz)`` rows, ``i < j``. All pairs are tested against their
    bounding spheres (quadratic: the assemblies of a few thousand bodies)."""
    n = pos.shape[0]
    out = np.empty((0, 6))
    rows = []
    other = np.empty(3)
    for i in range(n):
        for j in range(i + 1, n):
            dx = pos[j, 0] - pos[i, 0]
            dy = pos[j, 1] - pos[i, 1]
            dz = pos[j, 2] - pos[i, 2]
            if periodic:
                dx -= box[0] * math.floor(dx / box[0] + 0.5)
                dy -= box[1] * math.floor(dy / box[1] + 0.5)
                dz -= box[2] * math.floor(dz / box[2] + 0.5)
            lim = brad[i] + brad[j] + tolerance
            d2 = dx * dx + dy * dy + dz * dz
            if d2 >= lim * lim:
                continue
            other[0], other[1], other[2] = pos[i, 0] + dx, pos[i, 1] + dy, pos[i, 2] + dz
            d = bodies_distance(
                pos[i],
                rot[i],
                1.0,
                other,
                rot[j],
                1.0,
                i,
                j,
                start,
                count,
                poff,
                prot,
                pcode,
                ppar,
                ppoly,
                prad,
                pin,
                tolerance,
                False,
                verts,
                vstart,
                vcount,
            )
            if d < tolerance:
                if d > 0.0:  # (so far an upper bound of it, below the tolerance)
                    d = bodies_distance(
                        pos[i],
                        rot[i],
                        1.0,
                        other,
                        rot[j],
                        1.0,
                        i,
                        j,
                        start,
                        count,
                        poff,
                        prot,
                        pcode,
                        ppar,
                        ppoly,
                        prad,
                        pin,
                        0.0,
                        True,
                        verts,
                        vstart,
                        vcount,
                    )
                norm = math.sqrt(d2)
                rows.append((float(i), float(j), d, dx / norm, dy / norm, dz / norm))
    if len(rows):
        out = np.empty((len(rows), 6))
        for k in range(len(rows)):
            r = rows[k]
            out[k, 0], out[k, 1], out[k, 2], out[k, 3], out[k, 4], out[k, 5] = r
    return out


@njit(cache=True)
def near_images(pos, brad, box, periodic, reach, first, limit):
    """The pairs of bodies whose bounding spheres (radii ``brad``, centres ``pos`` in the box)
    come closer than ``reach``, with every periodic image: ``i, j`` and the shift ``w`` of the
    image of ``j`` in sides of the box, each pair once (``j`` no larger than ``i``; the images of
    a body itself in half of the directions). Body after body from ``first`` until ``limit``
    pairs: also the body where to go on. A cell list whose cells hold one body on average, that
    each body searches as far as twice its own radius: a few large bodies among many small
    ones cost no more than their own neighbourhoods."""
    n = pos.shape[0]
    nc = np.empty(3, dtype=np.int64)
    h = np.empty(3)
    side = (box[0] * box[1] * box[2] / max(n, 1)) ** (1.0 / 3.0)
    for k in range(3):
        nc[k] = min(max(int(box[k] / side), 1), 512)
        h[k] = box[k] / nc[k]
    head = np.full(nc[0] * nc[1] * nc[2], -1, dtype=np.int64)
    nxt = np.full(n, -1, dtype=np.int64)
    for b in range(n):
        c = 0
        for k in range(3):
            c = c * nc[k] + min(max(int(pos[b, k] / h[k]), 0), nc[k] - 1)
        nxt[b] = head[c]
        head[c] = b
    pairs = []
    lo = np.empty(3, dtype=np.int64)
    hi = np.empty(3, dtype=np.int64)
    i = first
    while i < n and len(pairs) < limit:
        far = 2.0 * brad[i] + reach
        for k in range(3):
            lo[k] = math.floor((pos[i, k] - far) / h[k])
            hi[k] = math.floor((pos[i, k] + far) / h[k])
            if not periodic:  # (a centre beyond a face is in the cell next to it)
                lo[k] = min(max(lo[k], 0), nc[k] - 1)
                hi[k] = min(max(hi[k], 0), nc[k] - 1)
        for a in range(lo[0], hi[0] + 1):
            wa = a // nc[0]
            for b in range(lo[1], hi[1] + 1):
                wb = b // nc[1]
                for c in range(lo[2], hi[2] + 1):
                    wc = c // nc[2]
                    j = head[((a - wa * nc[0]) * nc[1] + b - wb * nc[1]) * nc[2] + c - wc * nc[2]]
                    while j >= 0:
                        once = brad[j] < brad[i] or (brad[j] == brad[i] and j > i)
                        if j == i:  # its own images, in half of the directions
                            once = wa > 0 or (wa == 0 and (wb > 0 or (wb == 0 and wc > 0)))
                        if once:
                            dx = pos[j, 0] + wa * box[0] - pos[i, 0]
                            dy = pos[j, 1] + wb * box[1] - pos[i, 1]
                            dz = pos[j, 2] + wc * box[2] - pos[i, 2]
                            lim = brad[i] + brad[j] + reach
                            if dx * dx + dy * dy + dz * dz < lim * lim:
                                pairs.append((i, j, wa, wb, wc))
                        j = nxt[j]
        i += 1
    out = np.empty((len(pairs), 5), dtype=np.int64)
    for k in range(len(pairs)):
        for c in range(5):
            out[k, c] = pairs[k][c]
    return out, i


@njit(cache=True, parallel=True)
def image_gaps(pairs, pos, rot, start, count, poff, prot, pcode, ppar, ppoly, prad, pin, box,
               reach, verts, vstart, vcount):  # fmt: skip
    """The distance between the surfaces of the bodies of each row of :func:`near_images`: exact
    when below ``reach`` (0 when they overlap), else a value of ``reach`` or more."""
    m = pairs.shape[0]
    out = np.empty(m)
    for k in prange(m):
        i, j = pairs[k, 0], pairs[k, 1]
        other = np.empty(3)
        for c in range(3):
            other[c] = pos[j, c] + pairs[k, 2 + c] * box[c]
        d = bodies_distance(
            pos[i], rot[i], 1.0, other, rot[j], 1.0, i, j, start, count, poff, prot, pcode, ppar,
            ppoly, prad, pin, reach, False, verts, vstart, vcount)  # fmt: skip
        if 0.0 < d < reach:
            d = bodies_distance(
                pos[i], rot[i], 1.0, other, rot[j], 1.0, i, j, start, count, poff, prot, pcode,
                ppar, ppoly, prad, pin, 0.0, True, verts, vstart, vcount)  # fmt: skip
        out[k] = d
    return out


@njit(cache=True)
def body_extents(rot, start, count, poff, prot, pcode, ppar, ppoly, verts, vstart, vcount):
    """How far each body goes from its centre along ``-x, +x, -y, +y, -z, +z``."""
    n = start.shape[0]
    out = np.full((n, 3, 2), -np.inf)
    R = np.empty((3, 3))
    u = np.empty(3)
    for b in range(n):
        for p in range(start[b], start[b] + count[b]):
            _compose(rot[b], prot[p], R)
            for axis in range(3):
                off = (
                    rot[b, axis, 0] * poff[p, 0]
                    + rot[b, axis, 1] * poff[p, 1]
                    + rot[b, axis, 2] * poff[p, 2]
                )
                for side in range(2):
                    sign = 1.0 if side == 1 else -1.0
                    u[:] = 0.0
                    u[axis] = sign
                    s = world_support(pcode[p], ppar[p], ppoly[p], 1.0, 0.0, 0.0, 0.0, R, u[0],
                                      u[1], u[2], verts, vstart, vcount)  # fmt: skip
                    out[b, axis, side] = max(out[b, axis, side], sign * (off + s[axis]))
    return out


# -- filling the voids of fixed bodies; growth confined to convex cells ---------------------------


@njit(cache=True)
def _nearest_germ(x, germs, box):
    """The index of the germ nearest to ``x`` in a periodic box (``[0, box)``), -1 without germs."""
    best = np.inf
    k = -1
    for g in range(germs.shape[0]):
        dx = x[0] - germs[g, 0]
        dy = x[1] - germs[g, 1]
        dz = x[2] - germs[g, 2]
        dx -= box[0] * math.floor(dx / box[0] + 0.5)
        dy -= box[1] * math.floor(dy / box[1] + 0.5)
        dz -= box[2] * math.floor(dz / box[2] + 0.5)
        d = dx * dx + dy * dy + dz * dz
        if d < best:
            best = d
            k = g
    return k


@njit(cache=True)
def _cell_room(
    b, cb, Rb, sb, cell, germs, planes, pptr, margin, box, start, count, poff, prot, pcode, ppar,
    ppoly, verts, vstart, vcount,
):  # fmt: skip
    """The room left between body ``b`` (at ``cb``, axes ``Rb``, scale ``sb``) and the faces of
    the convex cell ``cell`` moved inwards by ``margin``: the smallest over the planes ``n .
    (x - g) <= d`` of the cell (``g`` its germ, the nearest periodic image) of ``d - margin -
    h(n)``, ``h`` the support function of the body; negative when the body crosses a face."""
    rx = cb[0] - germs[cell, 0]
    ry = cb[1] - germs[cell, 1]
    rz = cb[2] - germs[cell, 2]
    rx -= box[0] * math.floor(rx / box[0] + 0.5)
    ry -= box[1] * math.floor(ry / box[1] + 0.5)
    rz -= box[2] * math.floor(rz / box[2] + 0.5)
    A = np.empty((3, 3))
    room = np.inf
    for p in range(start[b], start[b] + count[b]):
        ox = rx + sb * (Rb[0, 0] * poff[p, 0] + Rb[0, 1] * poff[p, 1] + Rb[0, 2] * poff[p, 2])
        oy = ry + sb * (Rb[1, 0] * poff[p, 0] + Rb[1, 1] * poff[p, 1] + Rb[1, 2] * poff[p, 2])
        oz = rz + sb * (Rb[2, 0] * poff[p, 0] + Rb[2, 1] * poff[p, 1] + Rb[2, 2] * poff[p, 2])
        _compose(Rb, prot[p], A)
        for q in range(pptr[cell], pptr[cell + 1]):
            nx, ny, nz = planes[q, 0], planes[q, 1], planes[q, 2]
            sx, sy, sz = world_support(
                pcode[p], ppar[p], ppoly[p], sb, ox, oy, oz, A, nx, ny, nz, verts, vstart, vcount
            )
            left = planes[q, 3] - margin - (nx * sx + ny * sy + nz * sz)
            if left < room:
                room = left
    return room


@njit(cache=True)
def fill_voids(
    pos, rot, scale, brad, start, count, poff, prot, pcode, ppar, ppoly, prad, pin, box, order,
    hb, ncb, headb, nxtb, hs, ncs, heads, nxts, lam, trials, fallback, germs, planes, pptr,
    margin, home, max_missing, seed, verts, vstart, vcount,
):  # fmt: skip
    """Random sequential addition of bodies among fixed ones in a periodic box ``[0, box)``,
    with two lists of cells: the fixed bodies, already listed in the cells ``headb``/``nxtb``
    (of a side ``hb`` at least the largest distance of interaction between a fixed body and a
    new one), and the new ones, linked into the cells ``heads``/``nxts`` (of a side ``hs`` at
    least twice their largest bounding radius) as they are placed, in ``order``, each where it
    overlaps none: a small body tests the few fixed bodies of its large cells and the small
    ones of its small cells. The trial centres are uniform across the axes 0 and 1; along the
    axis 2, those of a body stay within an eighth of the box of its target, drawn from the
    density ``exp(-lam t)`` (``t`` from 0 at the lower face to 1 at the upper one; ``lam = 0``:
    uniform), for the first ``trials`` trials, then uniform for ``fallback`` more. With germs,
    each body stays inside the convex cell of the germ nearest its centre, ``margin`` from its
    faces (the planes ``planes[pptr[c]:pptr[c + 1]]`` of the cell ``c``,
    rows ``(nx, ny, nz, d)``: ``n . (x - g_c) <= d``), recorded in ``home``. A body that finds
    no room keeps a NaN centre; the addition stops when more than ``max_missing`` find none.
    Returns the number of bodies placed, and of those placed by the uniform trials after those
    of the profile."""
    np.random.seed(seed)  # noqa: NPY002 (the generator of Numba)
    n = pos.shape[0]
    lo = np.zeros(3)
    cb = np.empty(3)
    placed = 0
    moved = 0
    norm = 1.0 - math.exp(-lam) if lam != 0.0 else 1.0
    confined = germs.shape[0] > 0
    for t in range(order.shape[0]):
        pos[order[t], 0] = np.nan
    missing = 0
    for t in range(order.shape[0]):
        if missing > max_missing:
            break
        b = order[t]
        found = False
        # the target of the body along the axis 2, drawn from the profile: its trials stay
        # within a slab of an eighth of the box about it (reflected at the faces), so that
        # the bodies keep their profile where they crowd
        target = -math.log(1.0 - np.random.random() * norm) / lam if lam != 0.0 else 0.0  # noqa: NPY002
        for k in range(trials + fallback):
            cb[0] = box[0] * np.random.random()  # noqa: NPY002
            cb[1] = box[1] * np.random.random()  # noqa: NPY002
            u = np.random.random()  # noqa: NPY002
            if k < trials and lam != 0.0:
                tz = abs(target + 0.125 * (u - 0.5))
                if tz >= 1.0:
                    tz = 2.0 - tz
            else:
                tz = u
            cb[2] = min(box[2] * tz, np.nextafter(box[2], 0.0))
            cell = -1
            if confined:
                cell = _nearest_germ(cb, germs, box)
                room = _cell_room(b, cb, rot[b], scale[b], cell, germs, planes, pptr, margin,
                                  box, start, count, poff, prot, pcode, ppar, ppoly, verts,
                                  vstart, vcount)  # fmt: skip
                if room < 0.0:
                    continue
            if _overlaps_any(b, cb, rot[b], scale[b], n, pos, rot, scale, brad, box, True, lo,
                             hb, ncb, headb, nxtb, start, count, poff, prot, pcode, ppar, ppoly,
                             prad, pin, 0.0, verts, vstart, vcount):  # fmt: skip
                continue
            if _overlaps_any(b, cb, rot[b], scale[b], n, pos, rot, scale, brad, box, True, lo,
                             hs, ncs, heads, nxts, start, count, poff, prot, pcode, ppar, ppoly,
                             prad, pin, 0.0, verts, vstart, vcount):  # fmt: skip
                continue
            pos[b, 0], pos[b, 1], pos[b, 2] = cb[0], cb[1], cb[2]
            c = _cell_index(cb, lo, hs, ncs, True)
            nxts[b] = heads[c]
            heads[c] = b
            home[b] = cell
            placed += 1
            if k >= trials and lam != 0.0:
                moved += 1
            found = True
            break
        if not found:
            missing += 1
    return placed, moved


@njit(cache=True)
def grow_confined(
    pos, quat, scale, brad, start, count, poff, prot, pcode, ppar, ppoly, prad, pin, box, home,
    germs, planes, pptr, margin, sweeps, step, turn, growth, patience, seed, verts, vstart,
    vcount,
):  # fmt: skip
    """Hard-particle Monte Carlo growth of bodies in a periodic box, each kept inside its
    convex cell (:func:`fill_voids`: the cell ``home[b]``, ``margin`` from its faces): the
    sweeps of :func:`grow_bodies`, a move rejected when it brings the body into contact with
    another or across a face of its cell, the growth of a body by the part ``growth`` of the
    smaller of its clearance and of its room in its cell. Stops when every scale is 1, when
    their mean has not grown by a hundred-thousandth for ``patience`` sweeps, or after
    ``sweeps`` sweeps; returns the number of sweeps run, ``pos``, ``quat`` and ``scale``
    updated in place."""
    np.random.seed(seed)  # noqa: NPY002 (the generator of Numba)
    n = pos.shape[0]
    rot = np.empty((n, 3, 3))
    for b in range(n):
        _quat_matrix(quat[b], rot[b])
    rmax = 0.0
    for b in range(n):
        rmax = max(rmax, brad[b])
    reach = 3.0 * rmax + 1e-12
    lo = np.zeros(3)
    h = np.empty(3)
    nc = np.empty(3, dtype=np.int64)
    for k in range(3):
        nc[k] = max(1, math.floor(box[k] / reach))
        h[k] = box[k] / nc[k]
    hmin = min(h[0], min(h[1], h[2]))
    bmin = min(box[0], min(box[1], box[2]))
    head = np.empty(nc[0] * nc[1] * nc[2], dtype=np.int64)
    nxt = np.empty(n, dtype=np.int64)
    for b in range(n):
        for k in range(3):
            pos[b, k] -= box[k] * math.floor(pos[b, k] / box[k])
    _build_cells(pos, n, lo, h, nc, True, head, nxt)
    trial = np.empty(3)
    tq = np.empty(4)
    tR = np.empty((3, 3))
    done = 0
    best = 0.0
    for b in range(n):
        best += scale[b]
    best /= max(n, 1)
    still = 0
    for sweep in range(sweeps):
        done = sweep + 1
        moved = 0
        for _ in range(n):
            b = np.random.randint(n)  # noqa: NPY002
            for k in range(3):
                trial[k] = pos[b, k] + step * (2.0 * np.random.random() - 1.0)  # noqa: NPY002
                trial[k] -= box[k] * math.floor(trial[k] / box[k])
            _random_turn(quat[b], turn, tq)
            _quat_matrix(tq, tR)
            if (
                _cell_room(b, trial, tR, scale[b], home[b], germs, planes, pptr, margin, box,
                           start, count, poff, prot, pcode, ppar, ppoly, verts, vstart, vcount)
                >= 0.0
                and not _overlaps_any(b, trial, tR, scale[b], n, pos, rot, scale, brad, box,
                                      True, lo, h, nc, head, nxt, start, count, poff, prot,
                                      pcode, ppar, ppoly, prad, pin, 0.0, verts, vstart, vcount)
            ):  # fmt: skip
                old = _cell_index(pos[b], lo, h, nc, True)
                new = _cell_index(trial, lo, h, nc, True)
                for k in range(3):
                    pos[b, k] = trial[k]
                for k in range(4):
                    quat[b, k] = tq[k]
                for i in range(3):
                    for j in range(3):
                        rot[b, i, j] = tR[i, j]
                _relink(b, old, new, head, nxt)
                moved += 1
            if scale[b] < 1.0:
                horizon = min(
                    brad[b], min(hmin - scale[b] * brad[b] - rmax, 0.5 * bmin - 2.0 * rmax)
                )
                room = _clearance(b, pos[b], rot[b], scale[b], n, pos, rot, scale, brad, box,
                                  lo, h, nc, head, nxt, start, count, poff, prot, pcode, ppar,
                                  ppoly, prad, pin, horizon, verts, vstart, vcount)  # fmt: skip
                wall = _cell_room(b, pos[b], rot[b], scale[b], home[b], germs, planes, pptr,
                                  margin, box, start, count, poff, prot, pcode, ppar, ppoly,
                                  verts, vstart, vcount)  # fmt: skip
                room = min(room, wall) - 1e-9 * rmax
                if room > 0.0:
                    scale[b] = min(1.0, scale[b] + growth * room / brad[b])
        rate = moved / max(n, 1)
        if rate > 0.4:
            step = min(step * 1.1, rmax + 1e-12)
            turn = min(turn * 1.1, math.pi)
        elif rate < 0.25:
            step *= 0.9
            turn *= 0.9
        mean = 0.0
        full = True
        for b in range(n):
            mean += scale[b]
            if scale[b] < 1.0:
                full = False
        if full:
            break
        mean /= max(n, 1)
        if mean > best * (1.0 + 1e-5):
            best = mean
            still = 0
        else:
            still += 1
            if still >= patience:
                break
    return done


@njit(cache=True)
def grow_among(
    pos, quat, scale, brad, start, count, poff, prot, pcode, ppar, ppoly, prad, pin, box,
    n_fixed, hb, ncb, headb, nxtb, hs, ncs, home, germs, planes, pptr, margin, sweeps, step,
    turn, growth, patience, seed, verts, vstart, vcount,
):  # fmt: skip
    """Hard-particle Monte Carlo growth of the bodies ``n_fixed`` and beyond among fixed ones
    (the bodies below ``n_fixed``, listed in the cells ``headb``/``nxtb`` of a side ``hb``
    at least the largest distance of interaction between a fixed body and a moving one): the
    sweeps of :func:`grow_confined` (with germs, each moving body kept in its cell
    ``home[b]``) over the moving bodies only, which are listed in their own cells of a side
    ``hs`` at least four of their largest bounding radii. Returns the number of sweeps run."""
    np.random.seed(seed)  # noqa: NPY002 (the generator of Numba)
    n = pos.shape[0]
    m = n - n_fixed
    rot = np.empty((n, 3, 3))
    for b in range(n):
        _quat_matrix(quat[b], rot[b])
    rmax = 0.0
    for b in range(n_fixed, n):
        rmax = max(rmax, brad[b])
    lo = np.zeros(3)
    heads = np.full(ncs[0] * ncs[1] * ncs[2], -1, dtype=np.int64)
    nxts = np.full(n, -1, dtype=np.int64)
    for b in range(n_fixed, n):
        c = _cell_index(pos[b], lo, hs, ncs, True)
        nxts[b] = heads[c]
        heads[c] = b
    confined = germs.shape[0] > 0
    trial = np.empty(3)
    tq = np.empty(4)
    tR = np.empty((3, 3))
    done = 0
    best = 0.0
    for b in range(n_fixed, n):
        best += scale[b]
    best /= max(m, 1)
    still = 0
    for sweep in range(sweeps):
        done = sweep + 1
        moved = 0
        for _ in range(m):
            b = n_fixed + np.random.randint(m)  # noqa: NPY002
            for k in range(3):
                trial[k] = pos[b, k] + step * (2.0 * np.random.random() - 1.0)  # noqa: NPY002
                trial[k] -= box[k] * math.floor(trial[k] / box[k])
            _random_turn(quat[b], turn, tq)
            _quat_matrix(tq, tR)
            free = True
            if confined:
                free = (
                    _cell_room(b, trial, tR, scale[b], home[b], germs, planes, pptr, margin,
                               box, start, count, poff, prot, pcode, ppar, ppoly, verts, vstart,
                               vcount) >= 0.0
                )  # fmt: skip
            if free:
                free = not _overlaps_any(b, trial, tR, scale[b], n, pos, rot, scale, brad, box,
                                         True, lo, hb, ncb, headb, nxtb, start, count, poff,
                                         prot, pcode, ppar, ppoly, prad, pin, 0.0, verts,
                                         vstart, vcount)  # fmt: skip
            if free:
                free = not _overlaps_any(b, trial, tR, scale[b], n, pos, rot, scale, brad, box,
                                         True, lo, hs, ncs, heads, nxts, start, count, poff,
                                         prot, pcode, ppar, ppoly, prad, pin, 0.0, verts,
                                         vstart, vcount)  # fmt: skip
            if free:
                old = _cell_index(pos[b], lo, hs, ncs, True)
                new = _cell_index(trial, lo, hs, ncs, True)
                for k in range(3):
                    pos[b, k] = trial[k]
                for k in range(4):
                    quat[b, k] = tq[k]
                for i in range(3):
                    for j in range(3):
                        rot[b, i, j] = tR[i, j]
                _relink(b, old, new, heads, nxts)
                moved += 1
            if scale[b] < 1.0:
                horizon = min(brad[b], min(hs[0], min(hs[1], hs[2])) - scale[b] * brad[b] - rmax)
                room = _clearance(b, pos[b], rot[b], scale[b], n, pos, rot, scale, brad, box,
                                  lo, hs, ncs, heads, nxts, start, count, poff, prot, pcode,
                                  ppar, ppoly, prad, pin, horizon, verts, vstart,
                                  vcount)  # fmt: skip
                room = min(room, _clearance(b, pos[b], rot[b], scale[b], n, pos, rot, scale,
                                            brad, box, lo, hb, ncb, headb, nxtb, start, count,
                                            poff, prot, pcode, ppar, ppoly, prad, pin, horizon,
                                            verts, vstart, vcount))  # fmt: skip
                if confined:
                    room = min(room, _cell_room(b, pos[b], rot[b], scale[b], home[b], germs,
                                                planes, pptr, margin, box, start, count, poff,
                                                prot, pcode, ppar, ppoly, verts, vstart,
                                                vcount))  # fmt: skip
                room -= 1e-9 * rmax
                if room > 0.0:
                    scale[b] = min(1.0, scale[b] + growth * room / brad[b])
        rate = moved / max(m, 1)
        if rate > 0.4:
            step = min(step * 1.1, rmax + 1e-12)
            turn = min(turn * 1.1, math.pi)
        elif rate < 0.25:
            step *= 0.9
            turn *= 0.9
        mean = 0.0
        full = True
        for b in range(n_fixed, n):
            mean += scale[b]
            if scale[b] < 1.0:
                full = False
        if full:
            break
        mean /= max(m, 1)
        if mean > best * (1.0 + 1e-5):
            best = mean
            still = 0
        else:
            still += 1
            if still >= patience:
                break
    return done
