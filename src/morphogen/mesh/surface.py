"""Triangulated surfaces extracted from level-set or phase images (marching cubes)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from morphogen.domain import Grid
from morphogen.image import VoxelImage


@dataclass
class SurfaceMesh:
    vertices: np.ndarray  # (n, 3)
    faces: np.ndarray  # (m, 3), counter-clockwise seen from outside

    def face_normals(self) -> np.ndarray:
        v = self.vertices[self.faces]
        n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        norm = np.linalg.norm(n, axis=1, keepdims=True)
        return n / np.where(norm > 0, norm, 1.0)

    def area(self) -> float:
        v = self.vertices[self.faces]
        return float(
            0.5 * np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1).sum()
        )

    def volume(self) -> float:
        """Enclosed volume (divergence theorem; positive for outward-oriented surfaces)."""
        v = self.vertices[self.faces]
        return float(np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() / 6.0)

    def voxelize(self, voxel_size: float, *, margin: int = 1, box=None) -> VoxelImage:
        """The solid that a closed surface encloses, on cubic voxels: an image of 1 where the
        centre of the voxel is inside (its winding number is not zero) and 0 elsewhere. The box
        is that of the surface, its centre kept, with ``margin`` empty voxels on each side, or
        ``box``: its lower corner and its upper one, rounded up to whole voxels.

        A line of voxel centres along the third axis crosses the triangles whose projections
        hold it; each crossing adds the side on which its triangle faces to the winding number
        beyond it. A point on the shared edge of two projections belongs to one of them (the
        top-left rule of rasterization), so that a closed surface leaves no line open. The
        faces are counter-clockwise seen from outside, or all the reverse."""
        size = float(voxel_size)
        if not size > 0 or margin < 0:
            raise ValueError("voxelize: a positive voxel size and a margin not negative")
        v = np.asarray(self.vertices, dtype=float)
        used = v[np.unique(self.faces)]
        low, high = (used.min(axis=0), used.max(axis=0)) if box is None else np.asarray(box, float)
        n = np.maximum(np.ceil((high - low) / size - 1e-9).astype(int), 1)
        if box is None:
            low = 0.5 * (low + high) - 0.5 * n * size
        else:
            margin = 0
        n = n + 2 * margin
        origin = low - margin * size
        delta = np.zeros(tuple(n), dtype=np.int32)
        opened = np.zeros((n[0], n[1]), dtype=np.int32)
        _crossings((v - origin) / size, np.asarray(self.faces, dtype=np.int64), delta, opened)
        if opened.any():
            raise ValueError(f"voxelize: the surface is open on {np.count_nonzero(opened)} lines")
        solid = np.cumsum(delta, axis=2) != 0
        return VoxelImage(solid.astype(np.uint8), spacing=(size,) * 3, origin=tuple(origin))


@njit(cache=True)
def _crossings(points, faces, delta, opened):  # pragma: no cover - compiled
    """The crossings of the lines of voxel centres along the third axis with the triangles, in
    units of voxels from the corner of the box: the side of each is added to ``delta`` at the
    first centre beyond it, and to the sum ``opened`` of its line (zero for a closed surface)."""
    nx, ny, nz = delta.shape
    for f in range(faces.shape[0]):
        a, b, c = faces[f, 0], faces[f, 1], faces[f, 2]
        ax, ay, az = points[a, 0], points[a, 1], points[a, 2]
        bx, by, bz = points[b, 0], points[b, 1], points[b, 2]
        cx, cy, cz = points[c, 0], points[c, 1], points[c, 2]
        twice = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if twice == 0.0:
            continue
        side = -1 if twice > 0 else 1  # facing up: leaving the solid
        if twice < 0:  # counter-clockwise in the plane
            bx, by, bz, cx, cy, cz = cx, cy, cz, bx, by, bz
            twice = -twice
        first = max(int(np.ceil(min(ax, bx, cx) - 0.5)), 0)
        last = min(int(np.floor(max(ax, bx, cx) - 0.5)), nx - 1)
        low = max(int(np.ceil(min(ay, by, cy) - 0.5)), 0)
        high = min(int(np.floor(max(ay, by, cy) - 0.5)), ny - 1)
        for i in range(first, last + 1):
            x = i + 0.5
            for j in range(low, high + 1):
                y = j + 0.5
                wa = _edge(bx, by, cx, cy, x, y)
                wb = _edge(cx, cy, ax, ay, x, y)
                wc = _edge(ax, ay, bx, by, x, y)
                if wa < 0 or wb < 0 or wc < 0:
                    continue
                if (
                    (wa == 0 and not _owned(bx, by, cx, cy))
                    or (wb == 0 and not _owned(cx, cy, ax, ay))
                    or (wc == 0 and not _owned(ax, ay, bx, by))
                ):
                    continue
                z = (wa * az + wb * bz + wc * cz) / (wa + wb + wc)
                opened[i, j] += side
                k = max(int(np.ceil(z - 0.5)), 0)
                if k < nz:
                    delta[i, j, k] += side


@njit(cache=True)
def _edge(px, py, qx, qy, x, y):  # pragma: no cover - compiled
    """Twice the area of the triangle of an edge and a point, the same to the last bit but for
    its sign whichever way the edge runs."""
    if px < qx or (px == qx and py < qy):
        return (qx - px) * (y - py) - (qy - py) * (x - px)
    return -((px - qx) * (y - qy) - (py - qy) * (x - qx))


@njit(cache=True)
def _owned(px, py, qx, qy):  # pragma: no cover - compiled
    """Whether a counter-clockwise triangle holds the points of its edge from p to q: one of
    the two triangles that share it does."""
    return qy < py or (qy == py and qx < px)


def _marching_cubes():
    try:
        from skimage.measure import marching_cubes
    except ImportError:  # pragma: no cover - depends on the environment
        raise ImportError(
            "surface meshes need the optional 'scikit-image' package: "
            "pip install 'morphogen[surface]'"
        ) from None
    return marching_cubes


def surface_mesh(
    image: VoxelImage,
    *,
    level: float = 0.0,
    phase: int = 1,
    closed: bool = True,
    caps: str = "box",
) -> SurfaceMesh:
    """Surface of phase 1 from a level-set image (negative inside) or a phase image.

    Phase images (integers) and partial-volume images (floats named ``fraction``) are
    converted to ``0.5 - indicator``. With ``closed=True`` the solid is closed by caps on
    the faces of the box (watertight surface, e.g. for additive manufacturing). With
    ``caps="centres"`` the image samples its box at the nodes of a grid that includes
    the faces (the voxel centres of :func:`node_grid`): the caps lie on the planes of the
    outer centres, the field mirrored about its level beyond them (the cap a half cell
    out, moved back onto the planes), so that the closed surfaces of complementary
    functions share their interfaces and their caps tile the faces: bodies that tile the
    box.
    """
    if caps not in ("box", "centres"):
        raise ValueError("caps: 'box' or 'centres'")
    marching_cubes = _marching_cubes()
    data = image.data
    if data.dtype.kind in "iub":
        field = 0.5 - (data == phase).astype(np.float32)
        level = 0.0
    elif image.name == "fraction":
        field = 0.5 - data.astype(np.float32)
        level = 0.0
    else:
        field = data.astype(np.float32)
    # values exactly at the level put vertices on grid nodes, where several edges then
    # share a position and the surface is no longer manifold: push them slightly outside
    # (far enough for the vertices to stay distinct in single precision)
    scale = float(np.abs(field).max()) if field.size else 1.0
    field = np.where(field == level, np.float32(level + 1e-3 * max(scale, 1e-30)), field)
    spacing = np.asarray(image.spacing, dtype=float)
    origin = np.asarray(image.origin, dtype=float) + 0.5 * spacing
    if closed and caps == "centres":  # mirrored: the crossing half a cell out of the planes
        edge = np.pad(field, 1, mode="edge")
        field = np.where(np.pad(np.zeros(field.shape, bool), 1, constant_values=True),
                         np.float32(level) + np.abs(edge - np.float32(level)),
                         edge).astype(np.float32)  # fmt: skip
        field = np.where(field == level, np.float32(level + 1e-3 * max(scale, 1e-30)), field)
        origin = origin - spacing
    elif closed:
        outside = np.float32(max(float(np.abs(field).max()), 1.0) + abs(level) + 1.0)
        field = np.pad(field, 1, mode="constant", constant_values=outside)
        origin = origin - spacing
    verts, faces, _, _ = marching_cubes(
        field,
        level=level,
        spacing=tuple(spacing),
        gradient_direction="ascent",
        allow_degenerate=False,
    )
    verts = verts + origin
    if closed:
        # cap vertices lie on edges joining the outer voxel centres to the padding:
        # move them onto the faces of the box (or onto the planes of the outer centres)
        lower = np.asarray(image.origin, dtype=float)
        upper = lower + spacing * np.array(image.shape)
        first = lower + 0.5 * spacing
        last = upper - 0.5 * spacing
        eps = 1e-9 * spacing
        low, high = (first, last) if caps == "centres" else (lower, upper)
        verts = np.where(verts < first - eps, low, verts)
        verts = np.where(verts > last + eps, high, verts)
        if caps == "centres":  # the walls between the planes and the caps flattened
            v = verts[faces]
            area = np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)
            faces = faces[area > 1e-12 * float(np.max(spacing)) ** 2]
            used, faces = np.unique(faces, return_inverse=True)
            verts, faces = verts[used], faces.reshape(-1, 3)
    mesh = SurfaceMesh(verts, faces.astype(np.int64))
    if closed:  # the cap vertices moved onto the faces meet others: one vertex each
        mesh = merge_vertices(mesh)
        verts, faces = mesh.vertices, mesh.faces
    if mesh.volume() < 0:
        mesh = SurfaceMesh(verts, faces[:, ::-1].astype(np.int64))
    return mesh


def merge_vertices(surface: SurfaceMesh, tolerance: float = 1e-9) -> SurfaceMesh:
    """The surface with its coincident vertices merged (within ``tolerance`` of the size of
    its box) and the faces that the merge makes degenerate removed."""
    v = np.asarray(surface.vertices, dtype=float)
    if len(v) == 0:
        return surface
    size = float(np.ptp(v, axis=0).max())
    keys = np.round(v / (tolerance * max(size, 1e-300))).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    faces = inverse.reshape(-1)[np.asarray(surface.faces, dtype=np.int64)]
    a, b, c = faces[:, 0], faces[:, 1], faces[:, 2]
    return SurfaceMesh(v[first], faces[(a != b) & (b != c) & (a != c)])


def node_grid(grid: Grid) -> Grid:
    """The grid whose voxel centres are the nodes of ``grid``, its faces included: ``n + 1``
    centres along each axis, from the lower to the upper face of its box."""
    from morphogen.domain import Domain

    lower = np.asarray(grid.origin, dtype=float) - 0.5 * np.asarray(grid.spacing)
    size = np.asarray(grid.spacing) * (np.array(grid.shape) + 1)
    domain = Domain(size=tuple(size), origin=tuple(lower), periodic=False)
    return Grid(domain, tuple(int(n) + 1 for n in grid.shape))


def phase_surfaces(micro, phases, grid: Grid) -> dict[int, SurfaceMesh]:
    """The closed surfaces of phases of a realization that tile the box of ``grid``: the
    implicit function of each phase at the nodes of the grid (:func:`node_grid`), meshed
    with ``caps="centres"``. Adjacent phases share their interfaces, their caps tile the
    faces of the box, and their volumes add up to its volume."""
    nodes = node_grid(grid)
    phases = [int(k) for k in phases]
    fields = {k: micro.phase_level_set(k, grid=nodes) for k in phases}
    # the nodes on an interface (a function exactly zero: the faces of a part, the planes
    # of a cut) go to one phase, the one most inside: complementary bodies keep them once
    stack = np.stack([np.asarray(fields[k].data, dtype=np.float32) for k in phases])
    owner = np.argmin(stack, axis=0)
    tiny = np.float32(1e-6 * float(np.min(grid.spacing)))
    out = {}
    for i, k in enumerate(phases):
        data = stack[i].copy()
        zero = data == 0.0
        data[zero & (owner == i)] = -tiny
        data[zero & (owner != i)] = tiny
        out[k] = surface_mesh(fields[k].with_data(data), closed=True, caps="centres")
    return out
