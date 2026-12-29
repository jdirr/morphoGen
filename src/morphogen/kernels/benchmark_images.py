"""The loops that draw the images of the benchmark ``descriptors``
(:mod:`morphogen.benchmarks.structures`).

Points and radii are integers, in units of a fraction of the voxel (``sub`` units a voxel),
in a cubic periodic box of ``box`` units; voxel ``i`` is centred at ``i sub + sub / 2``. The
comparisons that decide a voxel are then exact, or between numbers that every processor
rounds alike, and the same seed gives the same image everywhere. An image of one voxel along
z (``nz = 1``) is the section of the box by a plane.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

_LOW = np.uint64(0xFFFFFFFF)
_HALF = np.uint64(32)


@njit(cache=True, inline="always")
def _wrap(d, box):
    """The distance along an axis of the periodic box."""
    d = abs(d)
    return min(d, box - d)


@njit(cache=True, nogil=True)
def balls_distance(n, nz, centres, radii, box, sub):
    """The distance (units, negative inside) of the centre of each voxel to the union of the
    balls: the least of ``|x - c| - r``."""
    count = len(centres)
    out = np.empty((n, n, nz))
    plane = np.empty(count, np.int64)
    for i in range(n):
        x = i * sub + sub // 2
        for j in range(n):
            y = j * sub + sub // 2
            for q in range(count):
                dx = _wrap(x - centres[q, 0], box)
                dy = _wrap(y - centres[q, 1], box)
                plane[q] = dx * dx + dy * dy
            for k in range(nz):
                z = k * sub + sub // 2
                best = np.inf
                for q in range(count):
                    dz = _wrap(z - centres[q, 2], box)
                    d2 = plane[q] + dz * dz
                    reach = best + radii[q]
                    if reach > 0.0 and d2 < reach * reach:
                        best = math.sqrt(d2) - radii[q]
                out[i, j, k] = best
    return out


@njit(cache=True, nogil=True)
def nearest_point(n, nz, points, box, sub):
    """The number of the nearest of the points to the centre of each voxel (the first of
    those at the same distance)."""
    count = len(points)
    out = np.empty((n, n, nz), np.int64)
    plane = np.empty(count, np.int64)
    for i in range(n):
        x = i * sub + sub // 2
        for j in range(n):
            y = j * sub + sub // 2
            for q in range(count):
                dx = _wrap(x - points[q, 0], box)
                dy = _wrap(y - points[q, 1], box)
                plane[q] = dx * dx + dy * dy
            for k in range(nz):
                z = k * sub + sub // 2
                best = np.int64(1) << 62
                who = -1
                for q in range(count):
                    dz = _wrap(z - points[q, 2], box)
                    d2 = plane[q] + dz * dz
                    if d2 < best:
                        best = d2
                        who = q
                out[i, j, k] = who
    return out


@njit(cache=True, nogil=True)
def first_ball(n, nz, centres, radii, box, sub):
    """The number of the first of the balls that holds the centre of each voxel, -1 where
    none does."""
    out = np.empty((n, n, nz), np.int64)
    for i in range(n):
        x = i * sub + sub // 2
        for j in range(n):
            y = j * sub + sub // 2
            for k in range(nz):
                z = k * sub + sub // 2
                who = -1
                for q in range(len(centres)):
                    r = radii[q]
                    dz = _wrap(z - centres[q, 2], box)
                    if dz > r:
                        continue
                    dx = _wrap(x - centres[q, 0], box)
                    if dx > r:
                        continue
                    dy = _wrap(y - centres[q, 1], box)
                    if dx * dx + dy * dy + dz * dz <= r * r:
                        who = q
                        break
                out[i, j, k] = who
    return out


@njit(cache=True, nogil=True)
def segments_distance(n, nz, centres, directions, half, box):
    """The squared distance (voxels) of the centre of each voxel to the nearest of the
    segments of half length ``half`` around ``centres``, along the unit ``directions``, and
    of their images across the faces of the box (of ``box`` voxels, ``half`` at most a box)."""
    out = np.empty((n, n, nz))
    for i in range(n):
        for j in range(n):
            for k in range(nz):
                best = np.inf
                for q in range(len(centres)):
                    dx = i + 0.5 - centres[q, 0]
                    dy = j + 0.5 - centres[q, 1]
                    dz = k + 0.5 - centres[q, 2]
                    dx -= box * np.round(dx / box)
                    dy -= box * np.round(dy / box)
                    dz -= box * np.round(dz / box)
                    ux, uy, uz = directions[q, 0], directions[q, 1], directions[q, 2]
                    reach = math.sqrt(best) + half
                    for a in range(-1, 2):
                        ex = dx + a * box
                        if abs(ex) >= reach:
                            continue
                        for b in range(-1, 2):
                            ey = dy + b * box
                            if abs(ey) >= reach:
                                continue
                            for c in range(-1, 2):
                                ez = dz + c * box
                                r2 = ex * ex + ey * ey + ez * ez
                                if r2 >= reach * reach:
                                    continue
                                along = ex * ux + ey * uy + ez * uz
                                t = min(half, max(-half, along))
                                d2 = r2 - 2.0 * t * along + t * t
                                if d2 < best:
                                    best = d2
                                    reach = math.sqrt(best) + half
                out[i, j, k] = best
    return out


@njit(cache=True, inline="always")
def _overlap(x, y, z, r, i, centres, radii, box):
    """The overlap of the sphere ``i``, placed at (x, y, z), with the others: the sum of
    ``(r_i + r_j)^2 - d_ij^2`` over those it overlaps."""
    total = 0
    for j in range(len(centres)):
        if j != i:
            s = r + radii[j]
            dx = _wrap(x - centres[j, 0], box)
            dy = _wrap(y - centres[j, 1], box)
            dz = _wrap(z - centres[j, 2], box)
            total += max(0, s * s - dx * dx - dy * dy - dz * dz)
    return total


@njit(cache=True, nogil=True)
def move_spheres(centres, radii, box, step, raw):
    """Trial moves of spheres, in place: for each pair of the 64-bit numbers ``raw``, a sphere
    and a displacement within ``step`` units along each axis, accepted when the overlap of the
    sphere does not grow. Overlapping spheres come apart; spheres apart move as those of a
    fluid of hard spheres (Metropolis et al. 1953). Returns the overlap left, in all."""
    count = len(centres)
    width = np.uint64(2 * step + 1)
    for t in range(len(raw) // 2):
        a, b = raw[2 * t], raw[2 * t + 1]
        i = np.int64(((a >> _HALF) * np.uint64(count)) >> _HALF)
        x = (centres[i, 0] + np.int64(((a & _LOW) * width) >> _HALF) - step) % box
        y = (centres[i, 1] + np.int64(((b >> _HALF) * width) >> _HALF) - step) % box
        z = (centres[i, 2] + np.int64(((b & _LOW) * width) >> _HALF) - step) % box
        r = radii[i]
        before = _overlap(centres[i, 0], centres[i, 1], centres[i, 2], r, i, centres, radii, box)
        if _overlap(x, y, z, r, i, centres, radii, box) <= before:
            centres[i, 0], centres[i, 1], centres[i, 2] = x, y, z
    left = 0
    for i in range(count):
        left += _overlap(centres[i, 0], centres[i, 1], centres[i, 2], radii[i], i, centres, radii,
                         box)  # fmt: skip
    return left // 2


@njit(cache=True, nogil=True)
def add_points(points, placed, apart, box, raw):
    """Random sequential addition, in place: each pair of the 64-bit numbers ``raw`` gives a
    point, kept when it lies at ``apart`` or more from the ``placed`` points before it. Returns
    the number of points placed, ``len(points)`` once they all are."""
    size = np.uint64(box)
    for t in range(len(raw) // 2):
        if placed == len(points):
            break
        a, b = raw[2 * t], raw[2 * t + 1]
        x = np.int64(((a >> _HALF) * size) >> _HALF)
        y = np.int64(((a & _LOW) * size) >> _HALF)
        z = np.int64(((b >> _HALF) * size) >> _HALF)
        for q in range(placed):
            dx = _wrap(x - points[q, 0], box)
            dy = _wrap(y - points[q, 1], box)
            dz = _wrap(z - points[q, 2], box)
            if dx * dx + dy * dy + dz * dz < apart * apart:
                break
        else:
            points[placed, 0], points[placed, 1], points[placed, 2] = x, y, z
            placed += 1
    return placed
