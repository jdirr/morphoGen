"""Triangulated surfaces extracted from level-set or phase images (marching cubes)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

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
    if not field.min() < level < field.max():
        raise ValueError("no surface in this image: its voxels are all on one side (a phase "
                         "absent, or thinner than the voxels: give smaller ones)")  # fmt: skip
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
    faces of the box, and their volumes add up to its volume, but for thin gaps along the lines
    where three phases or more meet (in a polycrystal with seven voxels across a grain, from 1 %
    of the box with three phases to 4 % with many, and nearly four times less in voxels half as
    wide)."""
    from morphogen.models.implicit import phases_kept

    nodes = node_grid(grid)
    phases = [int(k) for k in phases]
    with phases_kept():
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
