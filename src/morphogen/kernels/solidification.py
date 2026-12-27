"""Competitive growth of cubic dendritic grains behind a moving melt pool: the octahedra of
Gandin and Rappaz, captured cell by cell in the order of their events.

Each solid cell carries an octahedron, whose half diagonals along the ``<100>`` axes of its
grain grow at the velocity of the tips at the local undercooling. A liquid cell belongs to the
grain of the first octahedron that reaches its centre, and starts one of the same orientation
that shares the nearest corner of its parent (Gandin & Rappaz 1997). The liquid of a cell cools
at a constant rate from the time when it leaves the liquidus. The motion of a tip from a cell to
the next is solved for with the liquidus that recedes before it, in a few implicit steps, and
the captures are taken from a queue in the order of time: there is no time step, and the grains
compete where the undercooled layer is much thinner than a cell, as behind a shallow pool."""

from __future__ import annotations

import heapq
import math

import numpy as np
from numba import njit

#: Label of a cell without metal (powder that was not melted), and of the liquid
EMPTY, LIQUID = -1, -2
#: Implicit steps between the centres of two cells
STEPS = 4


@njit(cache=True)
def _velocity(under, law, limit):
    """The velocity of the tips ``law[0] dT + law[1] dT^2 + law[2] dT^3``, constant above
    ``limit``."""
    u = min(under, limit)
    return u * (law[0] + u * (law[1] + u * law[2]))


@njit(cache=True)
def _after(under, delay, way, rate, law, limit):
    """The undercooling of a tip after a step of length ``way`` that starts at the undercooling
    ``under``, towards a place that leaves the liquidus ``delay`` later: the root ``u`` of
    ``u = under + rate (way / v(u) - delay)`` (an implicit step of Euler, exact for a steady
    front however steep the gradient), by Newton's method kept between bounds."""
    c = under - rate * delay
    low, high = max(c, 0.0), math.inf
    u = under if under > low else low + 1e-3 * limit
    for _ in range(80):
        v = _velocity(u, law, limit)
        f = (u - c) * v - rate * way
        if f > 0.0:
            high = u
        else:
            low = u
        slope = v
        if u < limit:
            slope += (u - c) * (law[0] + u * (2.0 * law[1] + 3.0 * u * law[2]))
        new = u - f / slope if slope > 0.0 else -1.0
        if not low < new < high:
            new = 2.0 * low + 1e-3 * limit if high == math.inf else 0.5 * (low + high)
        if abs(new - u) <= 1e-10 * (limit if u > limit else u):
            return new
        u = new
    return u


@njit(cache=True)
def _arrival(way, start, here, there, rate, law, limit):
    """The time when a tip that leaves a cell at the time ``start`` has gone the distance
    ``way`` to the centre of a neighbour, the two leaving the liquidus at the times ``here`` and
    ``there``; for a neighbour that the octahedron holds already but that was not liquid under
    its liquidus, the time when it is at the undercooling of the tip."""
    under = max(rate * (start - here), 0.0)
    if way <= 0.0:
        return max(start, there + under / rate)
    time = start
    for _ in range(STEPS):
        under = _after(under, (there - here) / STEPS, way / STEPS, rate, law, limit)
        time += way / STEPS / _velocity(under, law, limit)
    return time


@njit(cache=True)
def _offer(queue, i, grain, axes, centre, size, start, liquidus, rate, law, limit):
    """The captures of the liquid neighbours of the cell ``i``, put in the queue."""
    nx, ny, nz = grain.shape
    ix, iy, iz = i // (ny * nz), (i // nz) % ny, i % nz
    a = axes[grain[ix, iy, iz]]
    for jx in range(max(ix - 1, 0), min(ix + 2, nx)):
        for jy in range(max(iy - 1, 0), min(iy + 2, ny)):
            for jz in range(max(iz - 1, 0), min(iz + 2, nz)):
                if grain[jx, jy, jz] != LIQUID:
                    continue
                x = jx - centre[ix, iy, iz, 0]
                y = jy - centre[ix, iy, iz, 1]
                z = jz - centre[ix, iy, iz, 2]
                needed = 0.0
                for k in range(3):
                    needed += abs(a[k, 0] * x + a[k, 1] * y + a[k, 2] * z)
                time = _arrival(needed - size[ix, iy, iz], start[ix, iy, iz],
                                liquidus[ix, iy, iz], liquidus[jx, jy, jz], rate, law,
                                limit)  # fmt: skip
                heapq.heappush(queue, (time, (jx * ny + jy) * nz + jz, i))


@njit(cache=True)
def _inherit(axes, centre, size, x, y, z):
    """The octahedron of a cell of centre ``(x, y, z)`` captured by the octahedron ``centre``,
    ``size``: it shares the nearest corner of the face that captures, and its edge is that of
    the face, cut at the diagonal of a cell on either side (Gandin & Rappaz 1997)."""
    q, sign = np.empty(3), np.empty(3)
    total = 0.0
    for k in range(3):
        d = axes[k, 0] * (x - centre[0]) + axes[k, 1] * (y - centre[1])
        d += axes[k, 2] * (z - centre[2])
        sign[k] = 1.0 if d >= 0.0 else -1.0
        q[k] = abs(d)
        total += q[k]
    for k in range(3):  # the centre of the cell seen on the face
        q[k] += (size - total) / 3.0
    near = int(np.argmax(q))
    edge, most, longest = math.sqrt(2.0) * size, math.sqrt(3.0), 0.0
    for k in range(3):
        if k != near:
            along = min(max((q[k] - q[near] + size) / (2.0 * size), 0.0), 1.0) * edge
            longest = max(longest, 0.5 * (min(along, most) + min(edge - along, most)))
    new = math.sqrt(2.0) * longest
    out = np.empty(3)
    for m in range(3):
        out[m] = centre[m] + (size - new) * sign[near] * axes[near, m]
    return out, new


@njit(cache=True)
def solidify(grain, axes, liquidus, rate, law, limit, sites, site_time, first, centre, size,
             start):  # fmt: skip
    """The solidification of the ``LIQUID`` cells of ``grain`` (nx, ny, nz), from the grains
    around them and from nuclei: the labels are written in ``grain``.

    Lengths are in cells and velocities in cells per second. ``axes``: the ``<100>`` axes of
    each grain, in rows; ``liquidus``: the time when each cell leaves the liquidus, ``rate``:
    its cooling rate; ``law``, ``limit``: see :func:`_velocity`; ``sites``, ``site_time``: the
    cells of the nuclei and their times, of the grains ``first``, ``first + 1``, ...; the last
    three arrays are workspace. The number of nuclei that grew."""
    nx, ny, nz = grain.shape
    queue = [(0.0, 0, 0)]
    queue.pop()
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                if grain[ix, iy, iz] != LIQUID:
                    continue
                for jx in range(max(ix - 1, 0), min(ix + 2, nx)):
                    for jy in range(max(iy - 1, 0), min(iy + 2, ny)):
                        for jz in range(max(iz - 1, 0), min(iz + 2, nz)):
                            if grain[jx, jy, jz] >= 0:
                                size[jx, jy, jz] = -1.0  # a solid cell that the liquid wets
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                if grain[ix, iy, iz] >= 0 and size[ix, iy, iz] < 0.0:
                    size[ix, iy, iz] = 0.0
                    start[ix, iy, iz] = liquidus[ix, iy, iz]
                    centre[ix, iy, iz, 0] = ix
                    centre[ix, iy, iz, 1] = iy
                    centre[ix, iy, iz, 2] = iz
                    _offer(queue, (ix * ny + iy) * nz + iz, grain, axes, centre, size, start,
                           liquidus, rate, law, limit)  # fmt: skip
    for s in range(len(sites)):
        heapq.heappush(queue, (site_time[s], sites[s], -1 - s))
    grew = 0
    while queue:
        time, j, i = heapq.heappop(queue)
        jx, jy, jz = j // (ny * nz), (j // nz) % ny, j % nz
        if grain[jx, jy, jz] != LIQUID:
            continue
        if i < 0:
            grain[jx, jy, jz] = first - 1 - i
            grew += 1
            centre[jx, jy, jz, 0], centre[jx, jy, jz, 1], centre[jx, jy, jz, 2] = jx, jy, jz
            size[jx, jy, jz] = 0.0
        else:
            ix, iy, iz = i // (ny * nz), (i // nz) % ny, i % nz
            g = grain[ix, iy, iz]
            a, c = axes[g], centre[ix, iy, iz]
            needed = 0.0
            for k in range(3):
                needed += abs(a[k, 0] * (jx - c[0]) + a[k, 1] * (jy - c[1]) + a[k, 2] * (jz - c[2]))
            c, s = _inherit(a, c, max(needed, size[ix, iy, iz]), jx, jy, jz)
            grain[jx, jy, jz] = g
            centre[jx, jy, jz, 0], centre[jx, jy, jz, 1], centre[jx, jy, jz, 2] = c
            size[jx, jy, jz] = s
        start[jx, jy, jz] = time
        _offer(queue, j, grain, axes, centre, size, start, liquidus, rate, law, limit)
    return grew
