"""Distances between voxels: the Euclidean distance transform of an image, up to a band.

The square of the distance of a voxel to the nearest one outside a set is, axis after axis,
``f(i) = min_m f(i + m) + (m h)^2`` (Saito & Toriwaki 1994), started by the voxels of the set
along the first axis. A layer, or the level set of a structure known by its voxels, only needs
the distances up to its thickness or to a few voxels: ``m`` stops there, and a voxel costs a
few operations per voxel of the band, over whole lines at a time."""

from __future__ import annotations

import math

import numpy as np

from morphogen._jit import njit, prange


@njit(parallel=True, cache=True)
def _squares_along_first(mask, h, nearer, wrap, out):
    """The squares of the distances of the voxels of ``mask`` to the nearest ones outside it
    along the first axis, less ``nearer`` (0 outside, inf where it holds the whole line)."""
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
                row[k] = max(row[k] * h - nearer, 0.0) ** 2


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
def _roots_along_third(out, squares, wrap):
    """The square roots of ``f(k) = min_m f(k + m) + squares[|m|]`` along the third axis, in
    place."""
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
                row[k] = math.sqrt(row[k])


def distances_within(mask: np.ndarray, spacing, band: float, wrap: bool, cube=np.inf):
    """The distances of the centres of the voxels of ``mask`` to the nearest centre outside it
    (float64; 0 outside it), exact up to ``band`` and at least ``band`` beyond, inf where nothing
    is near; ``wrap``: across the faces of the image too. ``cube``: the edge of the cubes that a
    voxel longer than it is made of, the nearest of which counts, instead of its centre."""
    h = [float(s) for s in spacing]
    nearer = [max(0.5 * (s - cube), 0.0) for s in h]
    squares = []
    for n, s, less in zip(mask.shape, h, nearer, strict=True):
        reach = n // 2 if wrap else n - 1  # (the nearest image of each voxel)
        if band + less < reach * s:
            reach = min(reach, math.floor((band + less) / s) + 1)
        squares.append(np.maximum(np.arange(reach + 1) * s - less, 0.0) ** 2)
    out = np.empty(mask.shape)
    _squares_along_first(mask, h[0], nearer[0], wrap, out)
    _least_along_second(out, squares[1], wrap)
    _roots_along_third(out, squares[2], wrap)
    return out
