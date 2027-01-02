"""Signed distances to closed triangle surfaces on grids, and the surfaces of files.

The inside of a surface is the parity of the crossings of the columns of the grid
(:func:`morphogen.kernels.meshes.surface_parity`); the distance is exact (the closest
point of each triangle, Ericson 2005) within a band of nodes about the surface, and the
Euclidean distance transform of the inside beyond it. Between the nodes, the distance is
interpolated trilinearly: a signed distance within a fraction of a cell of the exact one
near smooth surfaces.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
from numba import njit
from scipy import ndimage

from morphogen.domain import Grid
from morphogen.kernels.meshes import surface_parity
from morphogen.mesh.surface import SurfaceMesh, merge_vertices

#: Nodes about each triangle whose distance is exact.
BAND = 3


@njit(cache=True, inline="always")
def _closest(px, py, pz, a, b, c):
    """The squared distance from the point ``p`` to the triangle ``abc`` (Ericson,
    *Real-Time Collision Detection*, 5.1.5), in scalars."""
    abx, aby, abz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    acx, acy, acz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    apx, apy, apz = px - a[0], py - a[1], pz - a[2]
    d1 = abx * apx + aby * apy + abz * apz
    d2 = acx * apx + acy * apy + acz * apz
    if d1 <= 0.0 and d2 <= 0.0:
        qx, qy, qz = a[0], a[1], a[2]
    else:
        bpx, bpy, bpz = px - b[0], py - b[1], pz - b[2]
        d3 = abx * bpx + aby * bpy + abz * bpz
        d4 = acx * bpx + acy * bpy + acz * bpz
        vc = d1 * d4 - d3 * d2
        cpx, cpy, cpz = px - c[0], py - c[1], pz - c[2]
        d5 = abx * cpx + aby * cpy + abz * cpz
        d6 = acx * cpx + acy * cpy + acz * cpz
        vb = d5 * d2 - d1 * d6
        va = d3 * d6 - d5 * d4
        if d3 >= 0.0 and d4 <= d3:
            qx, qy, qz = b[0], b[1], b[2]
        elif vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
            t = d1 / (d1 - d3)
            qx, qy, qz = a[0] + t * abx, a[1] + t * aby, a[2] + t * abz
        elif d6 >= 0.0 and d5 <= d6:
            qx, qy, qz = c[0], c[1], c[2]
        elif vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
            t = d2 / (d2 - d6)
            qx, qy, qz = a[0] + t * acx, a[1] + t * acy, a[2] + t * acz
        elif va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
            t = (d4 - d3) / ((d4 - d3) + (d5 - d6))
            qx, qy, qz = (
                b[0] + t * (c[0] - b[0]),
                b[1] + t * (c[1] - b[1]),
                b[2] + t * (c[2] - b[2]),
            )
        else:
            denom = 1.0 / (va + vb + vc)
            v, w = vb * denom, vc * denom
            qx = a[0] + abx * v + acx * w
            qy = a[1] + aby * v + acy * w
            qz = a[2] + abz * v + acz * w
    dx, dy, dz = px - qx, py - qy, pz - qz
    return dx * dx + dy * dy + dz * dz


@njit(cache=True)
def _band_distances(vertices, faces, origin, spacing, band, out):
    """The squared distances of the nodes (voxel centres) within ``band`` nodes of each
    triangle to the nearest triangle (``out`` starts at infinity)."""
    lo = np.empty(3, dtype=np.int64)
    hi = np.empty(3, dtype=np.int64)
    for f in range(faces.shape[0]):
        a = vertices[faces[f, 0]]
        b = vertices[faces[f, 1]]
        c = vertices[faces[f, 2]]
        for d in range(3):
            m0 = min(a[d], b[d], c[d])
            m1 = max(a[d], b[d], c[d])
            lo[d] = max(0, math.floor((m0 - origin[d]) / spacing[d] - 0.5) - band)
            hi[d] = min(out.shape[d] - 1, math.ceil((m1 - origin[d]) / spacing[d] - 0.5) + band)
        for i in range(lo[0], hi[0] + 1):
            px = origin[0] + (i + 0.5) * spacing[0]
            for j in range(lo[1], hi[1] + 1):
                py = origin[1] + (j + 0.5) * spacing[1]
                for k in range(lo[2], hi[2] + 1):
                    pz = origin[2] + (k + 0.5) * spacing[2]
                    d2 = _closest(px, py, pz, a, b, c)
                    if d2 < out[i, j, k]:
                        out[i, j, k] = d2


def merged(surface: SurfaceMesh, tolerance: float = 1e-9) -> SurfaceMesh:
    """The surface with its coincident vertices merged (within ``tolerance`` of the size
    of its box) and its degenerate faces removed (:func:`morphogen.mesh.surface.
    merge_vertices`)."""
    return merge_vertices(surface, tolerance)


def is_closed(surface: SurfaceMesh) -> bool:
    """Whether every edge of the (merged) surface is shared by exactly two faces."""
    f = np.asarray(surface.faces, dtype=np.int64)
    edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    numbers = edges[:, 0] * (edges.max(initial=0) + 1) + edges[:, 1]  # (one for each edge)
    _, counts = np.unique(numbers, return_counts=True)
    return bool(len(counts)) and bool(np.all(counts == 2))


def read_surface(path) -> SurfaceMesh:
    """A triangle surface from a file: STL (binary or ASCII) by morphoGen, the meshes of a
    Rhino file (3DM, :func:`morphogen.io.rhino.read_3dm`, in millimetres), other formats
    (OBJ, PLY, OFF...) by meshio; merged (:func:`merged`)."""
    path = Path(path)
    if path.suffix.lower() == ".3dm":
        from morphogen.io.rhino import read_3dm

        return read_3dm(path)
    if path.suffix.lower() == ".stl":
        raw = path.read_bytes()
        n = int(np.frombuffer(raw, dtype="<u4", count=1, offset=80)[0]) if len(raw) >= 84 else -1
        if len(raw) == 84 + 50 * n:
            from morphogen.io.meshes import read_stl

            return merged(read_stl(path))
        text = raw.decode("ascii", errors="replace").split()
        values = [
            [float(text[i + 1]), float(text[i + 2]), float(text[i + 3])]
            for i, w in enumerate(text[:-3])
            if w == "vertex"
        ]
        verts = np.asarray(values, dtype=float).reshape(-1, 3)
        if len(verts) == 0 or len(verts) % 3:
            raise ValueError(f"{path}: not an STL surface")
        return merged(SurfaceMesh(verts, np.arange(len(verts)).reshape(-1, 3)))
    try:
        import meshio
    except ImportError:  # pragma: no cover - depends on the environment
        raise ImportError(
            f"{path}: reading this format needs the optional 'meshio' package: "
            "pip install 'morphogen[io]'"
        ) from None
    m = meshio.read(str(path))
    tri = [c.data for c in m.cells if c.type == "triangle"]
    if not tri:
        raise ValueError(f"{path}: no triangles")
    return merged(SurfaceMesh(np.asarray(m.points[:, :3], dtype=float), np.concatenate(tri)))


def signed_distance_grid(
    surface: SurfaceMesh, grid: Grid, band: int = BAND, *, faces=None
) -> np.ndarray:
    """The signed distance (negative inside) to a closed surface at the voxel centres of
    a grid: exact within ``band`` nodes of the surface, the distance transform of the
    inside beyond (see the module); or to some ``faces`` of it alone (n x 3)."""
    if not is_closed(surface):
        warnings.warn(
            "the surface is not closed: its inside, the parity of crossings, may be wrong",
            stacklevel=2,
        )
    origin = np.asarray(grid.origin, dtype=float)
    spacing = np.asarray(grid.spacing, dtype=float)
    vertices = np.ascontiguousarray(surface.vertices, dtype=float)
    every = np.ascontiguousarray(surface.faces, dtype=np.int64)
    counted = every if faces is None else np.ascontiguousarray(faces, dtype=np.int64)
    index = (vertices - origin) / spacing - 0.5  # the centre of voxel i at i
    inside = surface_parity(index, every, tuple(int(n) for n in grid.shape)).astype(bool)
    near = np.full(grid.shape, np.inf)
    _band_distances(vertices, counted, origin, spacing, int(band), near)
    near = np.sqrt(near)
    half = 0.5 * float(spacing.min())
    outer = ndimage.distance_transform_edt(~inside, sampling=spacing) - half
    inner = ndimage.distance_transform_edt(inside, sampling=spacing) - half
    far = np.where(inside, inner, outer)
    d = np.where(np.isfinite(near), near, np.maximum(far, band * float(spacing.min())))
    return np.where(inside, -d, d)


def interpolate(values: np.ndarray, grid: Grid, points) -> np.ndarray:
    """Trilinear interpolation of values at the voxel centres of a grid (the nearest
    values beyond its centres)."""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    index = (pts - np.asarray(grid.origin)) / np.asarray(grid.spacing) - 0.5
    return ndimage.map_coordinates(values, index.T, order=1, mode="nearest")


def fitted(surface: SurfaceMesh, lower, upper, margin: float = 0.02) -> SurfaceMesh:
    """The surface scaled (uniformly) and moved to the centre of the box ``[lower,
    upper]``, its largest extent ``1 - 2 margin`` of the box along that axis."""
    v = np.asarray(surface.vertices, dtype=float)
    lo, hi = v.min(axis=0), v.max(axis=0)
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    size = np.maximum(hi - lo, 1e-300)
    scale = float(np.min((1.0 - 2.0 * margin) * (upper - lower) / size))
    centre = 0.5 * (lo + hi)
    return SurfaceMesh((v - centre) * scale + 0.5 * (lower + upper), surface.faces)
