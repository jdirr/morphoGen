"""Distances between voxels: from the centre of a voxel to the nearest interface, up to a band.

An interface lies between the centres of two voxels, half a voxel before that of the farther one.
This half is counted along the line between them, as the radius of the ellipsoid in the voxel: half
the edge of a cube in every direction, half of each side of a longer voxel along it. The nearest
centre outside a set, ``n = (n_x, n_y, n_z)`` voxels away, gives the distance
``|(n_x h_x, n_y h_y, n_z h_z)| (1 - 1 / (2 |n|))``.

The square of the distance to the nearest centre is, axis after axis, ``f(i) = min_m f(i + m) + (m
h)^2`` (Saito & Toriwaki 1994). A layer, or the level set of a structure known by its voxels, only
needs the distances up to its thickness or to a few voxels: ``m`` stops there, and a voxel costs a
few operations per voxel of the band, over whole lines at a time."""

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
def _nearest_along_second(squares_to, voxels, squares, wrap):
    """``f(j) = min_m f(j + m) + squares[|m|]`` along the second axis for ``squares_to``, and the
    square of the number of ``voxels`` to the nearest, in place."""
    nx, ny, nz = squares_to.shape
    r = len(squares) - 1
    for i in prange(nx):
        rows = np.full((ny + 2 * r, nz), np.inf)
        counts = np.zeros((ny + 2 * r, nz), dtype=np.int32)
        rows[r : r + ny], counts[r : r + ny] = squares_to[i], voxels[i]
        if wrap:
            for m in range(r):  # (r <= ny / 2)
                for n, j in ((m, ny - r + m), (r + ny + m, m)):
                    rows[n], counts[n] = squares_to[i, j], voxels[i, j]
        for j in range(ny):
            row, count = rows[r + j].copy(), counts[r + j].copy()
            largest = row.max()
            for m in range(1, r + 1):
                c = squares[m]
                if c >= largest:
                    break
                for n in (r + j - m, r + j + m):
                    other, its = rows[n], counts[n]
                    for k in range(nz):
                        nearer = other[k] + c < row[k]
                        row[k] = other[k] + c if nearer else row[k]
                        count[k] = its[k] + m * m if nearer else count[k]
            squares_to[i, j], voxels[i, j] = row, count


@njit(parallel=True, cache=True)
def _to_the_interfaces(squares_to, voxels, less):
    """The distances to the interfaces from those to the nearest centres outside, whose squares are
    made larger by ``less`` for each of the squares of the numbers of ``voxels``, in place."""
    nx, ny, nz = squares_to.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                n = voxels[i, j, k]
                if n > 0:
                    length = math.sqrt(squares_to[i, j, k] - less * n)
                    squares_to[i, j, k] = length * (1.0 - 0.5 / math.sqrt(n))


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
    out, voxels = np.where(mask, np.inf, 0.0), np.zeros(mask.shape, dtype=np.int32)
    less = 1e-7 * min(h) ** 2  # (of two centres as far, the one that is the fewest voxels away)
    for axis, n in enumerate(_steps_within(mask.shape, h, band + 0.5 * max(h), wrap)):
        order = ((1, 0, 2), (0, 1, 2), (0, 2, 1))[axis]
        squares = n**2 * (h[axis] ** 2 + less)
        _nearest_along_second(out.transpose(order), voxels.transpose(order), squares, wrap)
    _to_the_interfaces(out, voxels, less)
    return out


def distances_within(mask: np.ndarray, spacing, band: float, wrap: bool) -> np.ndarray:
    """The distances of the centres of the voxels of ``mask`` to the interface with what is
    outside it (float64; 0 outside it), exact up to ``band`` and at least ``band`` beyond, inf where
    nothing is near; ``wrap``: across the faces of the image too."""
    h = [float(s) for s in spacing]
    sides = [s for n, s in zip(mask.shape, h, strict=True) if n > 1] or h
    if max(sides) - min(sides) <= 1e-9 * max(sides):
        return _between_cubes(mask, h, 0.5 * min(sides), band, wrap)
    return _between_long_voxels(mask, h, band, wrap)
