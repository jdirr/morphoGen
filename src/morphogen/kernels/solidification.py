"""Competitive growth of cubic dendritic grains behind a moving melt pool: the octahedra of
Gandin and Rappaz, captured cell by cell in the order of their events.

Each solid cell carries an octahedron, whose half diagonals along the ``<100>`` axes of its
grain grow at the velocity of the tips at the local undercooling. A liquid cell belongs to the
grain of the first octahedron that reaches its centre, and starts one of the same orientation
that shares the nearest corner of its parent (Gandin & Rappaz 1997). The liquid of a cell cools
at a constant rate from the time when it leaves the liquidus. The motion of a tip from a cell to
the next is solved for with the liquidus that recedes before it, in a few implicit steps, and
the captures are taken from a queue in the order of time: there is no time step, and the grains
compete where the undercooled layer is much thinner than a cell, as behind a shallow pool.

The liquid can solidify as two phases, each with its own law of growth (the rule of Rolchigo et
al. 2027 for austenitic steels): the crystals of the border of the liquid grow on as the first
phase, whatever they had solidified as before, a nucleus has the phase that it is given, and a
captured cell that of its parent."""

from __future__ import annotations

import heapq
import math

import numpy as np
from numba import njit

#: Label of a cell without metal (powder that was not melted), and of the liquid
EMPTY, LIQUID = -1, -2
#: Implicit steps between the centres of two cells
STEPS = 4
#: The laws of the tips: ``a u + b u^2 + c u^3``, ``a u^b + c`` and ``a exp(b u) + c`` at the
#: undercooling ``u``
CUBIC, POWER, EXPONENTIAL = 0, 1, 2
#: When the solid at the border of a melt of given history leaves the liquidus, as a share of the
#: time that the melted cell beside it spends above it: from 0.1 to 0.6 the share of ferrite of a
#: printed 316L goes from 0.795 to 0.808 (theory notes §403)
EDGE = 0.3


@njit(cache=True)
def _velocity(under, law):
    """The velocity of the tips at the undercooling ``under``. ``law``: its kind
    (:data:`CUBIC`...), its three coefficients and the undercooling above which it is
    constant."""
    u = min(under, law[4])
    if law[0] == POWER:
        return max(law[1] * u ** law[2] + law[3], 0.0)
    if law[0] == EXPONENTIAL:
        return max(law[1] * math.exp(law[2] * u) + law[3], 0.0)
    return u * (law[1] + u * (law[2] + u * law[3]))


@njit(cache=True)
def _slope(under, law):
    """The derivative of :func:`_velocity` below the undercooling where it is constant."""
    if law[0] == POWER:
        return law[1] * law[2] * under ** (law[2] - 1.0)
    if law[0] == EXPONENTIAL:
        return law[1] * law[2] * math.exp(law[2] * under)
    return law[1] + under * (2.0 * law[2] + 3.0 * under * law[3])


@njit(cache=True)
def _after(under, delay, way, rate, law):
    """The undercooling of a tip after a step of length ``way`` that starts at the undercooling
    ``under``, towards a place that leaves the liquidus ``delay`` later: the root ``u`` of
    ``u = under + rate (way / v(u) - delay)`` (an implicit step of Euler, exact for a steady
    front however steep the gradient). Above the undercooling where the velocity is constant the
    root is explicit; under it, Newton's method is kept between bounds, since the steep laws
    are flat near zero. A law that is not zero without undercooling may hold the tip on the
    liquidus: 0."""
    c, limit = under - rate * delay, law[4]
    low, high = max(c, 0.0), limit
    if (low - c) * _velocity(low, law) >= rate * way:
        return low
    fast = c + rate * way / _velocity(limit, law)
    if fast >= limit:
        return fast
    u = min(max(under, low + 1e-3 * (high - low)), high)
    for _ in range(80):
        v = _velocity(u, law)
        f = (u - c) * v - rate * way
        if f > 0.0:
            high = u
        else:
            low = u
        slope = v + (u - c) * _slope(u, law)
        new = u - f / slope if slope > 0.0 else -1.0
        if not low < new < high:
            new = 0.5 * (low + high)
        if abs(new - u) <= 1e-10 * u:
            return new
        u = new
    return u


@njit(cache=True)
def _arrival(way, start, here, there, rate, law):
    """The time when a tip that leaves a cell at the time ``start`` has gone the distance
    ``way`` to the centre of a neighbour, the two leaving the liquidus at the times ``here`` and
    ``there``; for a neighbour that the octahedron holds already but that was not liquid under
    its liquidus, the time when it is at the undercooling of the tip."""
    under = max(rate * (start - here), 0.0)
    if way <= 0.0:
        return max(start, there + under / rate)
    time = start
    for _ in range(STEPS):
        delay = (there - here) / STEPS
        new = _after(under, delay, way / STEPS, rate, law)
        if new > 0.0:
            time += way / STEPS / _velocity(new, law)
        else:  # held on the liquidus
            time += delay - under / rate
        under = new
    return time


@njit(cache=True)
def _offer(queue, i, grain, axes, centre, size, start, liquidus, rate, law):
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
                                liquidus[ix, iy, iz], liquidus[jx, jy, jz], rate,
                                law)  # fmt: skip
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
def solidify(grain, axes, liquidus, rate, laws, sites, site_time, site_phase, first, phase,
             centre, size, start):  # fmt: skip
    """The solidification of the ``LIQUID`` cells of ``grain`` (nx, ny, nz), from the grains
    around them and from nuclei: the labels are written in ``grain``, the phases that the cells
    solidify as in ``phase``, given as zeros (the solid around the liquid grows as the phase 0).

    Lengths are in cells and velocities in cells per second. ``axes``: the ``<100>`` axes of
    each grain, in rows; ``liquidus``: the time when each cell leaves the liquidus, ``rate``:
    its cooling rate; ``laws``: the law of growth of each phase (:func:`_velocity`), one per
    row; ``sites``, ``site_time``, ``site_phase``: the cells of the nuclei, their times and
    their phases, of the grains ``first``, ``first + 1``, ...; the last three arrays are
    workspace. The number of nuclei that grew."""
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
                           liquidus, rate, laws[0])  # fmt: skip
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
            phase[jx, jy, jz] = site_phase[-1 - i]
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
            phase[jx, jy, jz] = phase[ix, iy, iz]
            centre[jx, jy, jz, 0], centre[jx, jy, jz, 1], centre[jx, jy, jz, 2] = c
            size[jx, jy, jz] = s
        start[jx, jy, jz] = time
        _offer(queue, j, grain, axes, centre, size, start, liquidus, rate, laws[phase[jx, jy, jz]])
    return grew


@njit(cache=True)
def _fastest(law):
    """The largest velocity of a law, a little over it: laws of growth need not be monotonic."""
    out = 0.0
    for n in range(1, 1001):
        out = max(out, _velocity(law[4] * n / 1000, law))
    return 1.001 * out


@njit(cache=True)
def _needed(axes, centre, x, y, z):
    """The half diagonal of the octahedron of a crystal around ``centre`` that reaches a point."""
    out = 0.0
    for k in range(3):
        d = axes[k, 0] * (x - centre[0]) + axes[k, 1] * (y - centre[1])
        out += abs(d + axes[k, 2] * (z - centre[2]))
    return out


@njit(cache=True)
def solidify_history(grain, last, axes, cell, melting, liquidus, rate, laws, event, site_time,
                     site_phase, first, edge=EDGE):  # fmt: skip
    """The solidification of cells that melt at given times, each as often as it does: the labels
    are written in ``grain`` (nx, ny, nz) and the phases that the cells solidified as, from 1, in
    ``last`` (the cells that never melt keep theirs). The number of nuclei that grew; the cells
    that no solid reached stay :data:`LIQUID`.

    Lengths are in cells and velocities in cells per second. ``cell``, ``melting``, ``liquidus``
    and ``rate``: the melted cell of each event (its flat index), the times when it melts and
    leaves the liquidus and its cooling rate, in the order of ``melting``; ``event``,
    ``site_time`` and ``site_phase``: the events in which a nucleus starts, in increasing order,
    its time and its phase, of the grains ``first``, ``first + 1``, ...; ``axes``, ``laws``: as in
    :func:`solidify`.

    The solid at the border of the melt grows on as the phase 0. It does not melt, and has no time
    of the liquidus: it is taken to leave it when its melted neighbour has spent the share ``edge``
    of its time above it. The captures of all the pools are one queue of events. A cell keeps the
    earliest of those that it was offered; should the cell that offered it melt first, its
    neighbours are asked again."""
    nx, ny, nz = grain.shape
    act = np.zeros(grain.shape, np.uint8)  # the phase that a solid cell grows as
    turn = np.zeros(grain.shape, np.int32)  # how often a cell has melted
    now = np.zeros(grain.shape, np.int32)  # the event that it is in
    best = np.zeros(grain.shape)  # the earliest capture offered to it
    done = np.full(grain.shape, -np.inf)  # when it solidified
    start = np.zeros(grain.shape)
    size = np.zeros(grain.shape, np.float32)
    centre = np.zeros((nx, ny, nz, 3), np.float32)
    fastest = np.array([_fastest(law) for law in laws])
    ask, none = np.int64(-(2**62)), np.int64(0)  # not a nucleus: the border of the melt
    queue = [(0.0, none, none, none, none)]
    queue.pop()
    e = s = grew = 0
    while e < len(cell) or queue:
        if e < len(cell) and (not queue or melting[e] <= queue[0][0]):  # a cell melts
            j = np.int64(cell[e])
            jx, jy, jz = j // (ny * nz), (j // nz) % ny, j % nz
            grain[jx, jy, jz], now[jx, jy, jz], best[jx, jy, jz] = LIQUID, e, np.inf
            turn[jx, jy, jz] += 1
            t = np.int64(turn[jx, jy, jz])
            heapq.heappush(queue, (liquidus[e], j, ask, none, t))
            while s < len(event) and event[s] == e:
                heapq.heappush(queue, (site_time[s], j, np.int64(-1 - s), none, t))
                s += 1
            e += 1
            continue
        time, j, i, ti, tj = heapq.heappop(queue)
        jx, jy, jz = j // (ny * nz), (j // nz) % ny, j % nz
        if grain[jx, jy, jz] != LIQUID or turn[jx, jy, jz] != tj:
            continue
        n = now[jx, jy, jz]
        if i >= 0:
            ix, iy, iz = i // (ny * nz), (i // nz) % ny, i % nz
            if turn[ix, iy, iz] != ti or grain[ix, iy, iz] < 0:  # it has melted since
                i = ask
        if i == ask:
            best[jx, jy, jz] = np.inf
            here = melting[n] + edge * (liquidus[n] - melting[n])
            for ix in range(max(jx - 1, 0), min(jx + 2, nx)):
                for iy in range(max(jy - 1, 0), min(jy + 2, ny)):
                    for iz in range(max(jz - 1, 0), min(jz + 2, nz)):
                        if grain[ix, iy, iz] < 0:
                            continue
                        c = centre[ix, iy, iz]
                        if done[ix, iy, iz] < melting[n]:  # older than this pool
                            act[ix, iy, iz], size[ix, iy, iz], start[ix, iy, iz] = 0, 0.0, here
                            c[0], c[1], c[2] = ix, iy, iz
                            q, cold = rate[n], here
                        else:
                            m = now[ix, iy, iz]
                            q = 0.5 * (rate[m] + rate[n])
                            cold = start[ix, iy, iz]
                            cold -= rate[m] / q * (cold - liquidus[m])
                        way = _needed(axes[grain[ix, iy, iz]], c, jx, jy, jz) - size[ix, iy, iz]
                        t = _arrival(way, start[ix, iy, iz], cold, liquidus[n], q,
                                     laws[act[ix, iy, iz]])  # fmt: skip
                        if t < best[jx, jy, jz]:
                            best[jx, jy, jz] = t
                            heapq.heappush(queue, (t, j, np.int64((ix * ny + iy) * nz + iz),
                                                   np.int64(turn[ix, iy, iz]), tj))  # fmt: skip
            continue
        if i < 0:
            g = first - 1 - i
            act[jx, jy, jz] = site_phase[-1 - i]
            centre[jx, jy, jz, 0], centre[jx, jy, jz, 1], centre[jx, jy, jz, 2] = jx, jy, jz
            size[jx, jy, jz] = 0.0
            grew += 1
        else:
            g = grain[ix, iy, iz]
            old = centre[ix, iy, iz].astype(np.float64)
            half = max(_needed(axes[g], old, jx, jy, jz), float(size[ix, iy, iz]))
            new, half = _inherit(axes[g], old, half, jx, jy, jz)
            act[jx, jy, jz] = act[ix, iy, iz]
            for k in range(3):
                centre[jx, jy, jz, k] = new[k]
            size[jx, jy, jz] = half
        phase = act[jx, jy, jz]
        grain[jx, jy, jz], last[jx, jy, jz] = g, phase + 1
        start[jx, jy, jz] = done[jx, jy, jz] = time
        for kx in range(max(jx - 1, 0), min(jx + 2, nx)):
            for ky in range(max(jy - 1, 0), min(jy + 2, ny)):
                for kz in range(max(jz - 1, 0), min(jz + 2, nz)):
                    if grain[kx, ky, kz] != LIQUID:
                        continue
                    m, bound = now[kx, ky, kz], best[kx, ky, kz]
                    if liquidus[m] >= bound:  # no tip gets there before the liquidus does
                        continue
                    way = _needed(axes[g], centre[jx, jy, jz], kx, ky, kz) - size[jx, jy, jz]
                    if time + way / fastest[phase] >= bound:
                        continue
                    # the undercooling at the start is that of this cell, at its own rate
                    q = 0.5 * (rate[n] + rate[m])
                    here = time - rate[n] / q * (time - liquidus[n])
                    t = _arrival(way, time, here, liquidus[m], q, laws[phase])
                    if t < bound:
                        best[kx, ky, kz] = t
                        heapq.heappush(queue, (t, np.int64((kx * ny + ky) * nz + kz), j, tj,
                                               np.int64(turn[kx, ky, kz])))  # fmt: skip
    return grew
