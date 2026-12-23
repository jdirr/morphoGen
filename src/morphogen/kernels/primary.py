"""Primary functions of the random-function models (Jeulin 2021, ch. 9, 11, 13, 15) at the
centres of the voxels of a grid.

A primary function is a radial profile ``H f(d / R)`` of the distance ``d`` to its germ (a
point, a line or a plane) over its support ``d <= R`` (:data:`PROFILES`). The models combine
them in the order of the list:

* ``SUP``: the supremum (Boolean random functions), from a floor ``z``, with the index of
  the function that reaches it (the classes of the tessellations it defines);
* ``FIRST``: the first function that covers a voxel gives its value and its index (the dead
  leaves functions, drawn backwards in time);
* ``ALTERNATE``: deposits ``x -> max(x, H f)`` and abrasions ``x -> min(x, top - H f)``
  (sequential alternate functions, drawn backwards in time): the composition of the
  functions drawn is ``x -> min(max(x, lo), hi)`` until ``lo`` reaches ``hi``, when the value
  no longer depends on what came before;
* ``SUM``: the sum (dilution functions).

In a periodic box, each function comes with its images. The nearest one to a voxel gives the
greatest value there: it stands for them all, but in a sum, where each of them counts (a function
wider than the box covers a voxel by several images).
"""

from __future__ import annotations

import math

import numpy as np

from morphogen._jit import njit
from morphogen.kernels.periodic import images_within

#: Profiles ``f(u)`` of the primary functions on ``0 <= u = d / R <= 1``: ``power`` ``1 -
#: u^alpha`` (cones for ``alpha = 1``, paraboloids for 2), ``sphere`` ``sqrt(1 - u^2)``,
#: ``cylinder`` 1, ``gaussian`` ``exp(-u^2 / (2 s^2))``, ``hat`` ``(1 - u^2 / (k s^2)) exp(-u^2
#: / (2 s^2))`` (the Laplacian of a Gaussian, whose integral over ``R^k`` is zero; ``k`` given
#: as ``alpha``), ``s = 1/4``
PROFILES = ("power", "sphere", "cylinder", "gaussian", "hat")
#: Germs of the primary functions.
GERMS = ("points", "lines", "planes")
#: Combinations.
SUP, FIRST, ALTERNATE, SUM = 0, 1, 2, 3


@njit(cache=True, inline="always")
def profile(code, alpha, u):
    """The profile ``f(u)`` of :data:`PROFILES` (by its index)."""
    if code == 0:
        return 1.0 - u**alpha
    if code == 1:
        return math.sqrt(max(1.0 - u * u, 0.0))
    if code == 2:
        return 1.0
    if code == 3:
        return math.exp(-8.0 * u * u)
    return (1.0 - 16.0 * u * u / alpha) * math.exp(-8.0 * u * u)


@njit(cache=True)
def _span(a, c, r, lower, spacing, n, period, periodic, every, idx, off):
    """The voxels of the axis ``a`` of a grid whose centres are within ``r`` of the
    coordinate ``c``, of its nearest image if ``periodic`` (images ``period[a]`` apart; all
    the voxels when ``2 r`` exceeds it): their indices and offsets ``x - c`` in ``idx[a]`` and
    ``off[a]``, each voxel once; returns their number. ``every``: of all the images, a voxel once
    for each that is within ``r`` of it. Any grid: the box, or a part of it."""
    h = spacing[a]
    cnt = 0
    if periodic and 2.0 * r >= period[a] and not every:
        length = period[a]
        for i in range(n):
            d = lower[a] + (i + 0.5) * h - c
            idx[a, cnt] = i
            off[a, cnt] = d - length * math.floor(d / length + 0.5)
            cnt += 1
        return cnt
    m0 = 0
    m1 = 0
    length = 0.0
    if periodic:  # the images whose interval meets the grid (disjoint where 2 r < period)
        length = period[a]
        m0 = math.ceil((lower[a] - r - c) / length)
        m1 = math.floor((lower[a] + n * h + r - c) / length)
    for m in range(m0, m1 + 1):
        cm = c + m * length
        i0 = max(math.ceil((cm - r - lower[a]) / h - 0.5), 0)
        i1 = min(math.floor((cm + r - lower[a]) / h - 0.5), n - 1)
        for i in range(i0, i1 + 1):
            idx[a, cnt] = i
            off[a, cnt] = lower[a] + (i + 0.5) * h - cm
            cnt += 1
    return cnt


@njit(cache=True)
def combine(mode, kind, centers, directions, radii, heights, deposits, code, alpha, top,
            lower, spacing, shape, period, periodic, z, lo, hi, label):  # fmt: skip
    """Combine the primary functions (in their order) into the field ``z`` at the centres of
    the voxels of a grid (``lower``, ``spacing``, ``shape``: the box or any part of it;
    ``periodic`` for germs that are points, with their images ``period`` apart).
    ``kind``: 0 points (``centers``), 1 lines and 2 planes (through ``centers``, along or
    normal to the unit ``directions``). ``mode``: :data:`SUP`, :data:`FIRST`,
    :data:`ALTERNATE` (``deposits``: whether each function is a deposit; ``lo`` and ``hi``
    the bounds of the composition), :data:`SUM`. ``label``: the index of the function that
    gives the value (-1: none yet, or not settled). Returns the number of voxels not yet
    settled (modes FIRST and ALTERNATE; 0 for the others)."""
    n = np.array([shape[0], shape[1], shape[2]], dtype=np.int64)
    settling = mode == FIRST or mode == ALTERNATE
    wrap = periodic and kind == 0
    every = wrap and mode == SUM
    left = 0
    if settling:
        for i in range(n[0]):
            for j in range(n[1]):
                for k in range(n[2]):
                    if label[i, j, k] < 0:
                        left += 1
    size = max(n[0], n[1], n[2])
    if every and len(radii):  # each voxel for each of the images within reach of it
        for a in range(3):
            size = max(size, n[a] * (int(2.0 * radii.max() / period[a]) + 2))
    idx = np.empty((3, size), dtype=np.int64)
    off = np.empty((3, size))
    cnt = np.empty(3, dtype=np.int64)
    for s in range(len(radii)):
        if settling and left == 0:
            break
        r = radii[s]
        h = heights[s]
        deposit = deposits[s]
        for a in range(3):
            if kind == 0:
                cnt[a] = _span(a, centers[s, a], r, lower, spacing, n[a], period, wrap, every,
                               idx, off)  # fmt: skip
            else:
                for i in range(n[a]):
                    idx[a, i] = i
                    off[a, i] = lower[a] + (i + 0.5) * spacing[a] - centers[s, a]
                cnt[a] = n[a]
        for a0 in range(cnt[0]):
            i = idx[0, a0]
            dx = off[0, a0]
            for a1 in range(cnt[1]):
                j = idx[1, a1]
                dy = off[1, a1]
                if kind == 0 and dx * dx + dy * dy > r * r:
                    continue
                for a2 in range(cnt[2]):
                    k = idx[2, a2]
                    if settling and label[i, j, k] >= 0:
                        continue
                    dz = off[2, a2]
                    if kind == 0:
                        d2 = dx * dx + dy * dy + dz * dz
                        if d2 > r * r:
                            continue
                        d = math.sqrt(d2)
                    elif kind == 1:
                        t = dx * directions[s, 0] + dy * directions[s, 1] + dz * directions[s, 2]
                        d2 = dx * dx + dy * dy + dz * dz - t * t
                        d = math.sqrt(max(d2, 0.0))
                        if d > r:
                            continue
                    else:
                        d = abs(dx * directions[s, 0] + dy * directions[s, 1]
                                + dz * directions[s, 2])  # fmt: skip
                        if d > r:
                            continue
                    v = h * profile(code, alpha, d / r)
                    if mode == SUP:
                        if v > z[i, j, k]:
                            z[i, j, k] = v
                            label[i, j, k] = s
                    elif mode == FIRST:
                        z[i, j, k] = v
                        label[i, j, k] = s
                        left -= 1
                    elif mode == ALTERNATE:
                        if deposit:
                            if v > lo[i, j, k]:
                                lo[i, j, k] = v
                            if lo[i, j, k] >= hi[i, j, k]:
                                z[i, j, k] = hi[i, j, k]
                                label[i, j, k] = s
                                left -= 1
                        else:
                            w = top - v
                            if w < hi[i, j, k]:
                                hi[i, j, k] = w
                            if hi[i, j, k] <= lo[i, j, k]:
                                z[i, j, k] = lo[i, j, k]
                                label[i, j, k] = s
                                left -= 1
                    else:
                        z[i, j, k] += v
    return left


@njit(cache=True)
def combine_points(mode, kind, centers, directions, radii, heights, deposits, code, alpha, top,
                   points, lengths, periodic, z, lo, hi, label):  # fmt: skip
    """:func:`combine` at points (rows of ``points``); ``lengths``: the edges of a periodic
    box (germs that are points)."""
    settling = mode == FIRST or mode == ALTERNATE
    wrap = periodic and kind == 0
    for p in range(len(points)):
        for s in range(len(radii)):
            if settling and label[p] >= 0:
                break
            dx = points[p, 0] - centers[s, 0]
            dy = points[p, 1] - centers[s, 1]
            dz = points[p, 2] - centers[s, 2]
            if wrap and mode == SUM:
                r = radii[s]
                first, last = images_within(dx, lengths[0], r, True)
                for i in range(first, last + 1):
                    first_j, last_j = images_within(dy, lengths[1], r, True)
                    for j in range(first_j, last_j + 1):
                        first_k, last_k = images_within(dz, lengths[2], r, True)
                        for k in range(first_k, last_k + 1):
                            d = math.sqrt((dx + i * lengths[0]) ** 2 + (dy + j * lengths[1]) ** 2
                                          + (dz + k * lengths[2]) ** 2)  # fmt: skip
                            if d <= r:
                                z[p] += heights[s] * profile(code, alpha, d / r)
                continue
            if wrap:
                dx -= lengths[0] * math.floor(dx / lengths[0] + 0.5)
                dy -= lengths[1] * math.floor(dy / lengths[1] + 0.5)
                dz -= lengths[2] * math.floor(dz / lengths[2] + 0.5)
            if kind == 0:
                d = math.sqrt(dx * dx + dy * dy + dz * dz)
            elif kind == 1:
                t = dx * directions[s, 0] + dy * directions[s, 1] + dz * directions[s, 2]
                d = math.sqrt(max(dx * dx + dy * dy + dz * dz - t * t, 0.0))
            else:
                d = abs(dx * directions[s, 0] + dy * directions[s, 1] + dz * directions[s, 2])
            r = radii[s]
            if d > r:
                continue
            v = heights[s] * profile(code, alpha, d / r)
            if mode == SUP:
                if v > z[p]:
                    z[p] = v
                    label[p] = s
            elif mode == FIRST:
                z[p] = v
                label[p] = s
            elif mode == ALTERNATE:
                if deposits[s]:
                    if v > lo[p]:
                        lo[p] = v
                    if lo[p] >= hi[p]:
                        z[p] = hi[p]
                        label[p] = s
                else:
                    w = top - v
                    if w < hi[p]:
                        hi[p] = w
                    if hi[p] <= lo[p]:
                        z[p] = lo[p]
                        label[p] = s
            else:
                z[p] += v


@njit(cache=True)
def influence(growth, centers, axes, aspects, frames, rough, modes, times, weights, phases,
              inner, reach, margin, lower, spacing, shape, period, periodic, best,
              label):  # fmt: skip
    """The zones of influence of the primary functions of germs (Jeulin 2021, ch. 10): over
    the voxels within the Euclidean ``reach`` of each germ ``s`` (of each of its periodic
    images, ``period`` apart, if ``periodic``), its value ``Z_s(x)``: ``d`` (growth 0,
    Voronoi), ``d + times[s]`` (1, Johnson-Mehl) or ``d^2 - weights[s]`` (2, Laguerre), ``d``
    the distance in the local metric of the germ (a spheroid of unit volume about
    ``axes[s]``, of aspect ratio ``aspects[s]``) divided by ``1 + rough g``, ``g = Re((u_x + i
    u_y)^modes)`` of the unit direction ``u`` in the frame ``frames[s]``. ``best[p]`` keeps
    the least value of the germs of the phase ``p``, ``best[-1]`` the least of all, ``label``
    the germ that gives it. The voxels within ``inner`` of a germ are skipped (a second pass,
    farther out), and those where its value is more than ``margin`` above the least of all
    (``best[p]`` is exact up to there). Any grid: the box, or a part of it."""
    n = np.array([shape[0], shape[1], shape[2]], dtype=np.int64)
    first = np.empty(3, dtype=np.int64)
    last = np.empty(3, dtype=np.int64)
    m0 = np.zeros(3, dtype=np.int64)
    m1 = np.zeros(3, dtype=np.int64)
    c = np.empty(3)
    top = best.shape[0] - 1
    r2 = reach * reach
    i2 = inner * inner
    high = np.empty((n[0], n[1]))  # the largest of the least values of each row, so far
    for i in range(n[0]):
        for j in range(n[1]):
            high[i, j] = best[top, i, j].max()
    for s in range(len(centers)):
        if periodic:
            for a in range(3):
                m0[a] = math.ceil((lower[a] - reach - centers[s, a]) / period[a])
                m1[a] = math.floor((lower[a] + n[a] * spacing[a] + reach - centers[s, a])
                                   / period[a])  # fmt: skip
        q = aspects[s]
        inv_a = q ** (1.0 / 3.0)  # 1 / the equatorial semi-axis
        inv_c = q ** (-2.0 / 3.0)  # 1 / the polar semi-axis
        # its value is more than ``margin`` above ``z`` where the square of its distance, not
        # modulated, is beyond ``(1 + rough)^2 (z + margin + shift)`` (of its square, but for
        # paraboloids); that square is ``least`` times that of the Euclidean one, or more
        shift = weights[s] if growth == 2 else (-times[s] if growth == 1 else 0.0)
        least = min(inv_a, inv_c) ** 2
        most = (1.0 + rough) ** 2 * (1.0 + 1e-9)
        p = phases[s]
        for mx in range(m0[0], m1[0] + 1):
            for my in range(m0[1], m1[1] + 1):
                for mz in range(m0[2], m1[2] + 1):
                    c[0] = centers[s, 0] + mx * period[0]
                    c[1] = centers[s, 1] + my * period[1]
                    c[2] = centers[s, 2] + mz * period[2]
                    empty = False
                    for a in range(3):
                        first[a] = max(math.ceil((c[a] - reach - lower[a]) / spacing[a] - 0.5), 0)
                        last[a] = min(math.floor((c[a] + reach - lower[a]) / spacing[a] - 0.5),
                                      n[a] - 1)  # fmt: skip
                        empty = empty or first[a] > last[a]
                    if empty:
                        continue
                    for i in range(first[0], last[0] + 1):
                        dx = lower[0] + (i + 0.5) * spacing[0] - c[0]
                        for j in range(first[1], last[1] + 1):
                            dy = lower[1] + (j + 0.5) * spacing[1] - c[1]
                            far = high[i, j] + margin + shift
                            if far < 0.0:
                                continue
                            half2 = most * (far if growth == 2 else far * far) / least
                            half2 = min(half2, r2) - dx * dx - dy * dy
                            if half2 < 0.0:
                                continue
                            half = math.sqrt(half2) / spacing[2] + 1e-6
                            middle = (c[2] - lower[2]) / spacing[2] - 0.5
                            k0 = max(first[2], math.ceil(middle - half))
                            k1 = min(last[2], math.floor(middle + half))
                            for k in range(k0, k1 + 1):
                                dz = lower[2] + (k + 0.5) * spacing[2] - c[2]
                                e2 = dx * dx + dy * dy + dz * dz
                                if e2 > r2 or (inner > 0.0 and e2 <= i2):
                                    continue
                                t = dx * axes[s, 0] + dy * axes[s, 1] + dz * axes[s, 2]
                                d2 = (max(e2 - t * t, 0.0) * inv_a * inv_a
                                      + t * t * inv_c * inv_c)  # fmt: skip
                                far = best[top, i, j, k] + margin + shift
                                if far < 0.0 or d2 > most * (far if growth == 2 else far * far):
                                    continue
                                d = math.sqrt(d2)
                                if rough > 0.0 and e2 > 0.0:
                                    norm = math.sqrt(e2)
                                    ux = (frames[s, 0, 0] * dx + frames[s, 0, 1] * dy
                                          + frames[s, 0, 2] * dz) / norm  # fmt: skip
                                    uy = (frames[s, 1, 0] * dx + frames[s, 1, 1] * dy
                                          + frames[s, 1, 2] * dz) / norm  # fmt: skip
                                    rxy = math.sqrt(ux * ux + uy * uy)
                                    g = rxy**modes * math.cos(modes * math.atan2(uy, ux))
                                    d /= 1.0 + rough * g
                                if growth == 0:
                                    v = d
                                elif growth == 1:
                                    v = d + times[s]
                                else:
                                    v = d * d - weights[s]
                                if v < best[p, i, j, k]:
                                    best[p, i, j, k] = v
                                if v < best[top, i, j, k]:
                                    best[top, i, j, k] = v
                                    label[i, j, k] = s
