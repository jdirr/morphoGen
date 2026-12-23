"""Kernels of the random tessellations of random functions (Jeulin 2021, ch. 10) beyond the
zones of influence of :func:`morphogen.kernels.primary.influence`:

* :func:`flower_measures`: the mean measure ``E_l μ(F_l(K, y))`` of the flower of a set of
  points ``K`` (10.19), the union of the sets ``B_l(x, z_x) = {c : Z_l(x - c) < z_x}`` of the
  germs ``c`` whose primary function ``l`` takes at ``x`` a value below ``z_x``, estimated by
  the estimator of Karp and Luby for the measure of a union: a set drawn with the probability
  of its measure, a point drawn in it, the sum of the measures over the number of sets that
  hold the point;
* :func:`boundary_distance`: the Euclidean distance from each voxel to the boundary of its
  class, for the Voronoi and Laguerre tessellations of the Euclidean metric (convex cells:
  the least distance to the planes that bound them);
* :func:`least_at`: the germ of the least primary function at points (zones of influence);
* :func:`watershed`: the catchment basins of a function on voxels flooded from markers.

The local metric of a germ is that of :func:`~morphogen.kernels.primary.influence`: a spheroid
of unit volume about ``axes[s]`` of aspect ratio ``aspects[s]``, the distance divided by ``1 +
rough g``, ``g = Re((u_x + i u_y)^modes)`` of the unit direction ``u`` in the frame
``frames[s]``.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from morphogen._jit import njit
from morphogen.kernels.periodic import images_within


@njit(cache=True, inline="always")
def metric(vx, vy, vz, axis, aspect, frame, rough, modes):
    """The distance ``d(v)`` of the vector ``v`` in a local metric (with its modulation)."""
    e2 = vx * vx + vy * vy + vz * vz
    t = vx * axis[0] + vy * axis[1] + vz * axis[2]
    inv_a = aspect ** (1.0 / 3.0)
    inv_c = aspect ** (-2.0 / 3.0)
    d = math.sqrt(max(e2 - t * t, 0.0) * inv_a * inv_a + t * t * inv_c * inv_c)
    if rough > 0.0 and e2 > 0.0:
        norm = math.sqrt(e2)
        ux = (frame[0, 0] * vx + frame[0, 1] * vy + frame[0, 2] * vz) / norm
        uy = (frame[1, 0] * vx + frame[1, 1] * vy + frame[1, 2] * vz) / norm
        rxy = math.sqrt(ux * ux + uy * uy)
        g = rxy**modes * math.cos(modes * math.atan2(uy, ux))
        d /= 1.0 + rough * g
    return d


@njit(cache=True, inline="always")
def value(growth, d, time, weight):
    """``Z`` at the distance ``d``: ``d`` (Voronoi), ``d + t`` (Johnson-Mehl), ``d^2 - w``
    (Laguerre)."""
    if growth == 0:
        return d
    if growth == 1:
        return d + time
    return d * d - weight


@njit(cache=True, inline="always")
def level_radius(growth, z, time, weight):
    """The radius of ``{Z < z}`` in the metric (0 if empty)."""
    if growth == 0:
        return max(z, 0.0)
    if growth == 1:
        return max(z - time, 0.0)
    return math.sqrt(max(z + weight, 0.0))


@njit(cache=True)
def _uniform_in(axis, aspect, frame, rough, modes, radius, out):
    """A point uniform in ``{v : d(v) < radius}`` (star-shaped about 0): a direction drawn
    with the density of the cube of its extent (by rejection), a radius by the cube root."""
    inv_a = aspect ** (1.0 / 3.0)
    inv_c = aspect ** (-2.0 / 3.0)
    dmin = min(inv_a, inv_c)
    top = (1.0 + rough) / dmin
    while True:
        z = 2.0 * np.random.random() - 1.0  # noqa: NPY002
        phi = 2.0 * math.pi * np.random.random()  # noqa: NPY002
        s = math.sqrt(max(1.0 - z * z, 0.0))
        ux, uy, uz = s * math.cos(phi), s * math.sin(phi), z
        unit = metric(ux, uy, uz, axis, aspect, frame, rough, modes)  # d of the unit vector
        extent = 1.0 / unit  # the boundary at |v| = radius / d(u)
        if np.random.random() * top**3 <= extent**3:  # noqa: NPY002
            r = radius * extent * np.random.random() ** (1.0 / 3.0)  # noqa: NPY002
            out[0], out[1], out[2] = r * ux, r * uy, r * uz
            return


@njit(cache=True)
def flower_measures(growth, points, values, axes, aspects, frames, times, weights, volumes,
                    rough, modes, samples, seed, out):  # fmt: skip
    """``out[s] = E_l μ(∪_i B_l(points[i], values[s, i]))`` for each row ``s`` of ``values``:
    ``samples`` draws of the estimator of Karp and Luby, the functions ``l`` taken in turn
    from the pool (``axes``, ``aspects``, ``frames``, ``times``, ``weights``; ``volumes[l]``
    the volume of the set of radius 1 of the metric of ``l``)."""
    np.random.seed(seed)  # noqa: NPY002 (the generator of Numba)
    m = points.shape[0]
    n_l = axes.shape[0]
    radii = np.empty(m)
    cum = np.empty(m)
    v = np.empty(3)
    k = 0
    for s in range(values.shape[0]):
        acc = 0.0
        for _ in range(samples):
            lf = k % n_l
            k += 1
            total = 0.0
            for i in range(m):
                radii[i] = level_radius(growth, values[s, i], times[lf], weights[lf])
                total += radii[i] ** 3
                cum[i] = total
            if total <= 0.0:
                continue
            pick = np.random.random() * total  # noqa: NPY002
            i = 0
            while i < m - 1 and cum[i] < pick:
                i += 1
            _uniform_in(axes[lf], aspects[lf], frames[lf], rough, modes, radii[i], v)
            cx = points[i, 0] - v[0]
            cy = points[i, 1] - v[1]
            cz = points[i, 2] - v[2]
            count = 0
            for j in range(m):
                if radii[j] <= 0.0:
                    continue
                d = metric(points[j, 0] - cx, points[j, 1] - cy, points[j, 2] - cz, axes[lf],
                           aspects[lf], frames[lf], rough, modes)  # fmt: skip
                if value(growth, d, times[lf], weights[lf]) < values[s, j]:
                    count += 1
            if count == 0:  # the drawn point on the boundary of its own set
                count = 1
            acc += volumes[lf] * total / count
        out[s] = acc / samples


@njit(cache=True)
def boundary_distance(centers, weights, label, reach, lower, spacing, shape, period, periodic,
                      out):  # fmt: skip
    """The Euclidean distance from the centre of each voxel to the boundary of its class
    ``label`` in the power diagram of the germs (Voronoi for zero ``weights``): the least
    ``(P_l(x) - P_k(x)) / (2 |x_l - x_k|)`` over the other germs ``l``, ``P_j = |x - x_j|^2 -
    w_j``, kept in ``out`` (start it at a bound); the germs ``l`` within ``reach`` of the
    voxel only (of their nearest periodic images if ``periodic``)."""
    n = np.array([shape[0], shape[1], shape[2]], dtype=np.int64)
    m0 = np.zeros(3, dtype=np.int64)
    m1 = np.zeros(3, dtype=np.int64)
    c = np.empty(3)
    for s in range(len(centers)):
        if periodic:
            for a in range(3):
                m0[a] = math.ceil((lower[a] - reach - centers[s, a]) / period[a])
                m1[a] = math.floor((lower[a] + n[a] * spacing[a] + reach - centers[s, a])
                                   / period[a])  # fmt: skip
        for mx in range(m0[0], m1[0] + 1):
            for my in range(m0[1], m1[1] + 1):
                for mz in range(m0[2], m1[2] + 1):
                    c[0] = centers[s, 0] + mx * period[0]
                    c[1] = centers[s, 1] + my * period[1]
                    c[2] = centers[s, 2] + mz * period[2]
                    i0 = max(math.ceil((c[0] - reach - lower[0]) / spacing[0] - 0.5), 0)
                    i1 = min(math.floor((c[0] + reach - lower[0]) / spacing[0] - 0.5), n[0] - 1)
                    j0 = max(math.ceil((c[1] - reach - lower[1]) / spacing[1] - 0.5), 0)
                    j1 = min(math.floor((c[1] + reach - lower[1]) / spacing[1] - 0.5), n[1] - 1)
                    k0 = max(math.ceil((c[2] - reach - lower[2]) / spacing[2] - 0.5), 0)
                    k1 = min(math.floor((c[2] + reach - lower[2]) / spacing[2] - 0.5), n[2] - 1)
                    for i in range(i0, i1 + 1):
                        x = lower[0] + (i + 0.5) * spacing[0]
                        for j in range(j0, j1 + 1):
                            y = lower[1] + (j + 0.5) * spacing[1]
                            for kk in range(k0, k1 + 1):
                                z = lower[2] + (kk + 0.5) * spacing[2]
                                own = label[i, j, kk]
                                if own == s or own < 0:
                                    continue
                                # the own germ: its image nearest to the voxel
                                ox = centers[own, 0]
                                oy = centers[own, 1]
                                oz = centers[own, 2]
                                if periodic:
                                    ox += period[0] * round((x - ox) / period[0])
                                    oy += period[1] * round((y - oy) / period[1])
                                    oz += period[2] * round((z - oz) / period[2])
                                pl = ((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2
                                      - weights[s])  # fmt: skip
                                pk = (x - ox) ** 2 + (y - oy) ** 2 + (z - oz) ** 2 - weights[own]
                                sep = math.sqrt((c[0] - ox) ** 2 + (c[1] - oy) ** 2
                                                + (c[2] - oz) ** 2)  # fmt: skip
                                if sep <= 0.0:
                                    continue
                                dist = (pl - pk) / (2.0 * sep)
                                if dist < out[i, j, kk]:
                                    out[i, j, kk] = dist


@njit(cache=True)
def least_at(growth, points, centers, axes, aspects, frames, rough, modes, times, weights,
             period, periodic, out_value, out_index):  # fmt: skip
    """The least primary function of the germs at each point and its germ (every germ, with all
    its periodic images if ``periodic``): the zone of influence of each point."""
    n = centers.shape[0]
    # a germ takes a value below ``z`` within ``extent`` times the radius of ``z`` in its metric
    # only; that of its images nearest to the point is the least if the metric is Euclidean
    extent = np.empty(n)
    for s in range(n):
        q = aspects[s]
        extent[s] = (1.0 + rough) / min(q ** (1.0 / 3.0), q ** (-2.0 / 3.0)) * (1.0 + 1e-9)
    half = 0.5 * min(period[0], period[1], period[2]) if periodic else np.inf
    for p in range(points.shape[0]):
        best = np.inf
        arg = -1
        for s in range(n):
            vx = points[p, 0] - centers[s, 0]
            vy = points[p, 1] - centers[s, 1]
            vz = points[p, 2] - centers[s, 2]
            if periodic:
                vx -= period[0] * round(vx / period[0])
                vy -= period[1] * round(vy / period[1])
                vz -= period[2] * round(vz / period[2])
            d = metric(vx, vy, vz, axes[s], aspects[s], frames[s], rough, modes)
            z = value(growth, d, times[s], weights[s])
            if z < best:
                best = z
                arg = s
        for s in range(n):
            if not periodic or (rough == 0.0 and aspects[s] == 1.0):
                continue
            far = extent[s] * level_radius(growth, best, times[s], weights[s])
            if far < half:  # (no image but the nearest)
                continue
            x = points[p, 0] - centers[s, 0]
            y = points[p, 1] - centers[s, 1]
            z = points[p, 2] - centers[s, 2]
            first_i, last_i = images_within(x, period[0], far, True)
            first_j, last_j = images_within(y, period[1], far, True)
            first_k, last_k = images_within(z, period[2], far, True)
            for i in range(first_i, last_i + 1):
                for j in range(first_j, last_j + 1):
                    for k in range(first_k, last_k + 1):
                        d = metric(x + i * period[0], y + j * period[1], z + k * period[2],
                                   axes[s], aspects[s], frames[s], rough, modes)  # fmt: skip
                        v = value(growth, d, times[s], weights[s])
                        if v < best:
                            best = v
                            arg = s
        out_value[p] = best
        out_index[p] = arg


@njit(cache=True)
def watershed(values, markers, periodic):
    """The catchment basins of ``values`` flooded from the ``markers`` (labels >= 0, -1
    elsewhere), by a priority queue (Meyer's flooding, 6 neighbours, through the faces of a
    ``periodic`` box): each voxel takes the label of the neighbour from which the flood
    reaches it first. Returns the labels."""
    nx, ny, nz = values.shape
    label = markers.copy()
    queued = label >= 0
    heap = [(0.0, 0, 0)]  # (value, order, flat index), typed by its first element
    heap.pop()
    order = 0
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                if label[i, j, k] >= 0:
                    heapq.heappush(heap, (values[i, j, k], order, (i * ny + j) * nz + k))
                    order += 1
    steps = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
    while len(heap):
        v, _, flat = heapq.heappop(heap)
        i = flat // (ny * nz)
        j = (flat // nz) % ny
        k = flat % nz
        for s in range(6):
            a, b, c = i + steps[s, 0], j + steps[s, 1], k + steps[s, 2]
            if periodic:
                a, b, c = a % nx, b % ny, c % nz
            elif a < 0 or b < 0 or c < 0 or a >= nx or b >= ny or c >= nz:
                continue
            if queued[a, b, c]:
                continue
            queued[a, b, c] = True
            label[a, b, c] = label[i, j, k]
            heapq.heappush(heap, (max(values[a, b, c], v), order, (a * ny + b) * nz + c))
            order += 1
    return label
