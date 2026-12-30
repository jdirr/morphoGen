"""The skeleton of a phase of a periodic image that keeps its topology on the torus.

:func:`periodic_skeleton` removes one voxel at a time, the voxels nearest to the other
phase first, as long as the removal changes neither the solid nor its complement up to a
deformation: only *simple points* go. What remains is thin and has the loops, the sheets and
the closed voids of the phase, those that go around the periodic box included; its dead ends,
and its islands but for one voxel each, are gone. Opposite faces of the box are neighbours
throughout: no margin is copied around the image, and the skeleton of a cell tiles.

A voxel ``p`` of a planar image (one voxel along z; the solid joined through the edges of its
pixels, the void through edges and corners) is simple when the solid pixels among its eight
neighbours make exactly one group that touches ``p`` through an edge, and one of the eight at
least is void. In space (the solid joined through faces, the void through faces, edges and
corners) it is simple when the solid voxels among its 18 neighbours by a face or an edge make
exactly one group that touches ``p`` through a face, and the void voxels among its 26
neighbours exactly one group (Bertrand & Malandain 1994).

Bertrand, G., Malandain, G. (1994). A new characterization of three-dimensional simple points.
*Pattern Recognit. Lett.* 15(2), 169-175.
"""

from __future__ import annotations

import heapq

import numpy as np
from numba import njit
from scipy import ndimage

__all__ = ["periodic_distance", "periodic_skeleton"]


def _tables():
    """For the 27 voxels of a block (index ``9 (i + 1) + 3 (j + 1) + k + 1``), the bits of
    those joined to each through a face within the 18-neighbourhood of the centre, and of
    those joined through a face, an edge or a corner within its 26-neighbourhood."""
    cells = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
    order = np.abs(cells).sum(axis=1)
    face = np.zeros(27, dtype=np.int64)
    full = np.zeros(27, dtype=np.int64)
    for a in range(27):
        for b in range(27):
            d = np.abs(cells[a] - cells[b])
            if a == b or order[a] == 0 or order[b] == 0:
                continue
            if d.sum() == 1 and order[a] <= 2 and order[b] <= 2:
                face[a] |= 1 << b
            if d.max() == 1:
                full[a] |= 1 << b
    faces = sum(1 << a for a in range(27) if order[a] == 1)
    near = sum(1 << a for a in range(27) if 1 <= order[a] <= 2)
    every = sum(1 << a for a in range(27) if order[a] >= 1)
    return cells.astype(np.int64), face, full, faces, near, every


_CELLS, _FACE, _FULL, _FACES, _NEAR, _EVERY = _tables()
#: The eight neighbours of a pixel in the order of a turn around it
_RING = np.array([(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)])


@njit(cache=True)
def _flood(seed, among, adjacency):
    """The bits of ``among`` joined to ``seed``."""
    group = seed
    front = seed
    while front:
        grown = 0
        for a in range(27):
            if front >> a & 1:
                grown |= adjacency[a]
        front = grown & among & ~group
        group |= front
    return group


@njit(cache=True)
def _simple_3d(solid, i, j, k):
    nx, ny, nz = solid.shape
    bits = 0
    for a in range(27):
        if a == 13:
            continue
        if solid[(i + _CELLS[a, 0]) % nx, (j + _CELLS[a, 1]) % ny, (k + _CELLS[a, 2]) % nz]:
            bits |= 1 << a
    touching = bits & _FACES
    if touching == 0:
        return False
    group = _flood(touching & -touching, bits & _NEAR, _FACE)
    if touching & ~group:
        return False
    void = ~bits & _EVERY
    if void == 0:
        return False
    return _flood(void & -void, void, _FULL) == void


@njit(cache=True)
def _simple_2d(solid, i, j):
    nx, ny, _ = solid.shape
    ring = np.empty(8, dtype=np.int64)
    n = 0
    for a in range(8):
        ring[a] = 1 if solid[(i + _RING[a, 0]) % nx, (j + _RING[a, 1]) % ny, 0] else 0
        n += ring[a]
    if n == 8:
        return False
    groups = 0  # the runs of solid pixels around the ring that hold an edge neighbour
    for a in range(0, 8, 2):
        if not ring[a]:
            continue
        # the edge neighbour before it in the turn is of the same run when the corner between
        # them is solid too: a run is counted at its first edge neighbour
        if not (ring[a - 1] and ring[a - 2]):
            groups += 1
    return groups == 1


@njit(cache=True)
def _thin(solid, depth):
    nx, ny, nz = solid.shape
    queued = np.zeros(solid.shape, dtype=np.uint8)
    heap = [(0.0, 0)]
    heap.pop()
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                if not solid[i, j, k]:
                    continue
                border = not (
                    solid[(i + 1) % nx, j, k] and solid[i - 1, j, k]
                    and solid[i, (j + 1) % ny, k] and solid[i, j - 1, k]
                    and solid[i, j, (k + 1) % nz] and solid[i, j, k - 1]
                )  # fmt: skip
                if border:
                    heap.append((depth[i, j, k], (i * ny + j) * nz + k))
                    queued[i, j, k] = 1
    heapq.heapify(heap)
    while len(heap):
        _, p = heapq.heappop(heap)
        k = p % nz
        j = (p // nz) % ny
        i = p // (ny * nz)
        queued[i, j, k] = 0
        simple = _simple_2d(solid, i, j) if nz == 1 else _simple_3d(solid, i, j, k)
        if not simple:
            continue
        solid[i, j, k] = 0
        for a in range(27):
            if nz == 1 and _CELLS[a, 2] != 0:
                continue
            u = (i + _CELLS[a, 0]) % nx
            v = (j + _CELLS[a, 1]) % ny
            w = (k + _CELLS[a, 2]) % nz
            if solid[u, v, w] and not queued[u, v, w]:
                queued[u, v, w] = 1
                heapq.heappush(heap, (depth[u, v, w], (u * ny + v) * nz + w))


def _planar_or_space(mask) -> np.ndarray:
    mask = np.asarray(mask)
    if mask.ndim == 2:
        mask = mask[:, :, None]
    if mask.ndim != 3:
        raise ValueError("a 3D image ((nx, ny, 1) for a planar one)")
    axes = mask.shape[:2] if mask.shape[2] == 1 else mask.shape
    if min(axes) < 3:
        raise ValueError("at least three voxels along each axis of the periodic image")
    return mask > 0


def periodic_distance(mask) -> np.ndarray:
    """The distance (in voxels) of the centre of each voxel to the interface of a periodic
    image, positive in the solid (``mask`` > 0), negative in the void: ± 1/2 in the voxels
    that touch it through a face. A solid or a void without interface is at an infinite
    distance."""
    solid = _planar_or_space(mask)
    if solid.all() or not solid.any():
        return np.full(solid.shape, np.inf if solid.all() else -np.inf)
    # the nearest point of the other phase is within half the box along each axis
    pad = [(0, 0) if n == 1 else (n // 2 + 1, n // 2 + 1) for n in solid.shape]
    inner = tuple(slice(p[0], p[0] + n) for p, n in zip(pad, solid.shape, strict=True))
    big = np.pad(solid, pad, mode="wrap")
    if solid.shape[2] == 1:
        inside = ndimage.distance_transform_edt(big[:, :, 0])[inner[:2]][:, :, None]
        outside = ndimage.distance_transform_edt(~big[:, :, 0])[inner[:2]][:, :, None]
    else:
        inside = ndimage.distance_transform_edt(big)[inner]
        outside = ndimage.distance_transform_edt(~big)[inner]
    return np.where(solid, inside - 0.5, 0.5 - outside)


def periodic_skeleton(mask, depth=None) -> np.ndarray:
    """The skeleton of the solid (``mask`` > 0) of a periodic image (see the module), a
    boolean image of its shape: the simple points removed one by one, those of the least
    ``depth`` first (by default their distance to the void, :func:`periodic_distance`: the
    skeleton lies near the middle of the walls and of the struts)."""
    solid = _planar_or_space(mask)
    if solid.all() or not solid.any():
        return solid.copy()
    depth = periodic_distance(solid) if depth is None else np.asarray(depth, dtype=float)
    out = solid.astype(np.uint8)
    _thin(out, np.ascontiguousarray(depth.reshape(solid.shape)))
    return out.astype(bool)
