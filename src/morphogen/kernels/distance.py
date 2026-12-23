"""Distances between voxels: from the centre of a voxel to the nearest interface, up to a band.

An interface lies between the centres of two voxels, half a voxel before that of the farther one.
This half is counted along the line between them, as the radius of the ellipsoid in the voxel: half
the edge of a cube in every direction, half of each side of a longer voxel along it. A voxel outside
a set, ``n = (n_x, n_y, n_z)`` voxels away, is at the distance ``|(n_x h_x, n_y h_y, n_z h_z)| (1 -
1 / (2 |n|))``, and the interface at the least of them all: the layer around two sets is the two
layers, and each voxel that touches a set is half of one of its sides away from it.

Between cubes, it is half an edge before the nearest centre, the square of whose distance is, axis
after axis, ``f(i) = min_m f(i + m) + (m h)^2`` (Saito & Toriwaki 1994). Between longer voxels, the
nearest centre may be farther than another one in the direction of a longer side. The distance grows
with the length and with the number of voxels: that of the centres of a row at the least length and
the least number of voxels to them is a bound, which one centre reaches nearly always; when none
does, they are looked at one after the other.

A layer, or the level set of a structure known by its voxels, only needs the distances up to its
thickness or to a few voxels: ``m`` stops there, and a voxel costs a few operations per voxel of the
band, over whole lines at a time."""

from __future__ import annotations

import math

import numpy as np

from morphogen._jit import njit, prange


@njit(parallel=True, cache=True)
def _squares_along_first(mask, h, wrap, out):
    """The squares of the distances of the voxels of ``mask`` to the nearest ones outside it
    along the first axis (0 outside, inf where it holds the whole line)."""
    nx, ny, nz = mask.shape
    for j in prange(ny):
        for way in (1, -1):  # (steps since a voxel outside, from one end then from the other)
            steps = np.full(nz, np.inf)
            for turn in range(0 if wrap else 1, 2):  # a first turn for what is across the faces
                for n in range(nx):
                    i = n if way == 1 else nx - 1 - n
                    inside, row = mask[i, j], out[i, j]
                    for k in range(nz):
                        steps[k] = steps[k] + 1.0 if inside[k] else 0.0
                    if turn == 0:
                        continue
                    for k in range(nz):
                        if way == 1 or steps[k] < row[k]:
                            row[k] = steps[k]
        for i in range(nx):
            row = out[i, j]
            for k in range(nz):
                row[k] = (row[k] * h) ** 2


@njit(parallel=True, cache=True)
def _least_along_second(out, squares, wrap):
    """``f(j) = min_m f(j + m) + squares[|m|]`` along the second axis, in place."""
    nx, ny, nz = out.shape
    r = len(squares) - 1
    for i in prange(nx):
        rows = np.full((ny + 2 * r, nz), np.inf)
        rows[r : r + ny] = out[i]
        if wrap:
            for m in range(r):  # (r <= ny / 2)
                rows[m] = out[i, ny - r + m]
                rows[r + ny + m] = out[i, m]
        for j in range(ny):
            row, largest = out[i, j], rows[r + j].max()
            for m in range(1, r + 1):
                c = squares[m]
                if c >= largest:
                    break
                before, after = rows[r + j - m], rows[r + j + m]
                for k in range(nz):
                    row[k] = min(row[k], min(before[k], after[k]) + c)


@njit(parallel=True, cache=True)
def _roots_along_third(out, squares, half, wrap):
    """The square roots of ``f(k) = min_m f(k + m) + squares[|m|]`` along the third axis, less
    ``half`` (0 at the least), in place."""
    nx, ny, nz = out.shape
    r = len(squares) - 1
    for i in prange(nx):
        line = np.full(nz + 2 * r, np.inf)
        for j in range(ny):
            row = out[i, j]
            line[r : r + nz] = row
            if wrap:
                for m in range(r):  # (r <= nz / 2)
                    line[m] = row[nz - r + m]
                    line[r + nz + m] = row[m]
            largest = row.max()
            for m in range(1, r + 1):
                c = squares[m]
                if c >= largest:
                    break
                before, after = line[r - m : r - m + nz], line[r + m : r + m + nz]
                for k in range(nz):
                    row[k] = min(row[k], min(before[k], after[k]) + c)
            for k in range(nz):
                row[k] = max(math.sqrt(row[k]) - half, 0.0)


@njit(parallel=True, cache=True)
def _steps_along_third(mask, wrap, out):
    """The numbers of voxels from those of ``mask`` to the nearest ones outside it along the third
    axis (0 outside, inf where it holds the whole line)."""
    nx, ny, nz = mask.shape
    for i in prange(nx):
        for j in range(ny):
            row = out[i, j]
            for way in (1, -1):  # (from one end, then from the other)
                steps = np.inf
                for n in range(-nz if wrap else 0, nz):  # (a first turn for what is across)
                    k = (n if way == 1 else -1 - n) % nz
                    steps = steps + 1.0 if mask[i, j, k] else 0.0
                    if n >= 0 and (way == 1 or steps < row[k]):
                        row[k] = steps


@njit(cache=True)
def _before(square, voxels):
    """The distance to the interface half a voxel before a centre, from the squares of the length
    and of the number of ``voxels`` to it."""
    return math.sqrt(square) * (1.0 - 0.5 / math.sqrt(voxels))


@njit(parallel=True, cache=True)
def _least_distances(steps, h, reach, band, wrap, out):
    """The least of the distances to the voxels outside a mask (:func:`_before`), from the numbers
    of ``steps`` to the nearest ones along the third axis; ``h``: the sides of the voxels, ``reach``
    the largest numbers of steps along the axes. Those farther than ``band`` may be left out."""
    nx, ny, nz = steps.shape
    a, b, c = h[0] ** 2, h[1] ** 2, h[2] ** 2
    half = 0.5 * max(h[0], h[1], h[2])  # (the most that a distance is shorter than the length)
    for j in prange(ny):
        # the centres outside in the plane of the first voxels: the square of the length to the
        # nearest, that of the number of voxels to it, and the least of these numbers
        lengths, counts, fewest = np.empty((nx, nz)), np.empty((nx, nz)), np.empty((nx, nz))
        least, farthest = np.empty(nz), np.empty(nz)
        for i in range(nx):
            length, count, few = lengths[i], counts[i], fewest[i]
            length[:] = np.inf
            count[:] = few[:] = np.inf
            for n in range(reach[1] + 1):  # (up to where none is nearer, nor fewer voxels away)
                if n % 8 == 1 and b * n * n >= length.max() and n * n >= few.max():
                    break
                for way in range(1 if n == 0 else 2):
                    at = j + n if way == 0 else j - n
                    if not wrap and not 0 <= at < ny:
                        continue
                    line = steps[i, at % ny]
                    for k in range(nz):
                        s = float(line[k]) ** 2
                        square, voxels = c * s + b * n * n, s + n * n
                        nearer = square < length[k]
                        length[k] = square if nearer else length[k]
                        count[k] = voxels if nearer else count[k]
                        few[k] = min(few[k], voxels)
        for i in range(nx):
            for k in range(nz):
                inside = steps[i, j, k] > 0
                least[k] = np.inf if inside else 0.0
                farthest[k] = (band + half) ** 2 * (1.0 + 1e-9) if inside else 0.0
            for m in range(reach[0] + 1):
                if m > 0 and h[0] * (m - 0.5) >= least.max():
                    break
                for way in range(1 if m == 0 else 2):
                    at, more = i + m if way == 0 else i - m, a * m * m
                    if not wrap and not 0 <= at < nx:
                        continue
                    at %= nx
                    length, count, few = lengths[at], counts[at], fewest[at]
                    nearer = False
                    for k in range(nz):
                        nearer |= length[k] + more < farthest[k]
                    if not nearer:
                        continue
                    for k in range(nz):
                        if length[k] + more >= farthest[k]:
                            continue
                        d = _before(length[k] + more, few[k] + m * m)
                        if d >= least[k]:
                            continue
                        if count[k] == few[k]:  # (the nearest is the fewest voxels away too)
                            least[k] = d
                        else:
                            most = int(min(1.0 * reach[1], math.sqrt((farthest[k] - more) / b)))
                            for n in range(-most, most + 1):
                                if not wrap and not 0 <= j + n < ny:
                                    continue
                                s = float(steps[at, (j + n) % ny, k]) ** 2
                                d = _before(c * s + b * n * n + more, s + n * n + m * m)
                                least[k] = min(least[k], d)
                        farthest[k] = min(farthest[k], (least[k] + half) ** 2 * (1.0 + 1e-9))
            out[i, j] = least


def _steps_within(shape, h, reach, wrap):
    """The steps along each axis to the voxels within ``reach``: 0, 1, 2..."""
    for n, s in zip(shape, h, strict=True):
        most = n // 2 if wrap else n - 1  # (the nearest image of each voxel)
        yield np.arange((min(most, math.floor(reach / s) + 1) if reach < most * s else most) + 1)


def _between_cubes(mask, h, half, band, wrap):
    """:func:`distances_within` for cubes of a ``half`` edge."""
    _, second, third = _steps_within(mask.shape, h, band + half, wrap)
    out = np.empty(mask.shape)
    _squares_along_first(mask, h[0], wrap, out)
    _least_along_second(out, (second * h[1]) ** 2, wrap)
    _roots_along_third(out, (third * h[2]) ** 2, half, wrap)
    return out


def _between_long_voxels(mask, h, band, wrap):
    """:func:`distances_within` for voxels longer than wide."""
    # the axes of the two sides the most alike at the end, the shorter one last: their nearest
    # centre is nearly always the fewest voxels away; an axis of one voxel first
    short, middle, long = sorted(range(3), key=lambda a: (mask.shape[a] == 1, h[a]))
    order = [long, middle, short]
    if mask.shape[long] > 1 and h[long] * h[short] < h[middle] ** 2:
        order = [short, long, middle]
    mask, sides = mask.transpose(order), np.array([h[a] for a in order])
    reach = np.array([len(n) - 1 for n in _steps_within(mask.shape, sides, band, wrap)])
    steps, out = np.empty(mask.shape, np.float32), np.empty(mask.shape)
    _steps_along_third(mask, wrap, steps)
    _least_distances(steps, sides, reach, band, wrap, out)
    return out.transpose(np.argsort(order))


def distances_within(mask: np.ndarray, spacing, band: float, wrap: bool) -> np.ndarray:
    """The distances of the centres of the voxels of ``mask`` to the interface with what is
    outside it (float64; 0 outside it), exact up to ``band`` and at least ``band`` beyond, inf where
    nothing is near; ``wrap``: across the faces of the image too."""
    h = [float(s) for s in spacing]
    sides = [s for n, s in zip(mask.shape, h, strict=True) if n > 1] or h
    if max(sides) - min(sides) <= 1e-9 * max(sides):
        return _between_cubes(mask, h, 0.5 * min(sides), band, wrap)
    return _between_long_voxels(mask, h, band, wrap)
