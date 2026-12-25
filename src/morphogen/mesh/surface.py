"""Triangulated surfaces extracted from level-set or phase images (marching cubes)."""

from __future__ import annotations

import math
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

    def _tetrahedra(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Those of the faces and of a vertex of the surface: this vertex, the corners of the faces
        from it, and six times the signed volumes. (From the origin of the coordinates, which may be
        thousands of sizes away, what their sum leaves would be lost.)"""
        corners = self.vertices[self.faces]
        apex = corners[0, 0] if len(corners) else np.zeros(3)
        corners = corners - apex
        six = np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2]))
        return apex, corners, six

    def volume(self) -> float:
        """Enclosed volume (divergence theorem; positive for outward-oriented surfaces)."""
        return float(self._tetrahedra()[2].sum() / 6.0)

    def centroid(self) -> np.ndarray:
        """The centre of the volume enclosed (the signed tetrahedra of :meth:`volume`)."""
        apex, corners, six = self._tetrahedra()
        total = float(six.sum())
        if total == 0.0:
            return self.vertices.mean(axis=0)
        return apex + (six[:, None] * corners.sum(axis=1)).sum(axis=0) / (4.0 * total)


def _marching_cubes():
    """The marching cubes of scikit-image for the zero of a function, on values of order one
    whatever their unit: it compares products of values with an absolute constant where a face is
    ambiguous."""
    try:
        from skimage.measure import marching_cubes
    except ImportError:  # pragma: no cover - depends on the environment
        raise ImportError(
            "surface meshes need the optional 'scikit-image' package: "
            "pip install 'morphogen[surface]'"
        ) from None

    def of_any_unit(volume, own=False, **options):
        """The vertices, the faces and the normals at the vertices (``own``: the samples are
        of no other use, no copy of them is made)."""
        # (a power of two: the same vertices; those of the values next to the surface: a
        # function divided by its gradient is huge where the gradient vanishes)
        step = _cell_step(volume)
        unit = math.ldexp(1.0, -math.frexp(step)[1])
        volume = np.multiply(volume, volume.dtype.type(unit), out=volume if own else None)
        endless = np.isinf(volume)
        if endless.any():  # as large as the others beside the surface: about halfway to them
            volume[endless] = np.copysign(0.5 * step * unit, volume[endless])
        return marching_cubes(volume, 0.0, **options)[:3]

    return of_any_unit


def _cell_step(phi: np.ndarray, level: float = 0.0) -> float:
    """Typical change of a function from one sample to the next across a level: the median of
    the differences between neighbours on opposite sides of it (1 without any); twice the distance
    of the finite one to the level where the other is infinite."""
    phi = phi.transpose(np.argsort(phi.strides)[::-1])  # (in the order of the memory: quicker)
    below = phi < np.float64(level)  # (not the level as the type of the samples holds it)
    steps = []
    for a in range(phi.ndim):
        lo = [slice(None)] * phi.ndim
        hi = [slice(None)] * phi.ndim
        lo[a], hi[a] = slice(0, -1), slice(1, None)
        cross = below[tuple(lo)] != below[tuple(hi)]
        ends = phi[tuple(lo)][cross], phi[tuple(hi)][cross]
        step = np.abs(ends[1] - ends[0])
        endless = np.isinf(step)
        if endless.any():
            near = np.minimum(*(np.abs(end[endless] - level) for end in ends))
            step[endless] = 2.0 * near
        steps.append(step)
    steps = np.concatenate(steps)
    steps = steps[np.isfinite(steps) & (steps > 0)]
    return float(np.median(steps)) if steps.size else 1.0


def _from_level(data: np.ndarray, level: float) -> np.ndarray:
    """``data - level`` in single precision, in which the digits beside a level are lost: it is
    subtracted before, plane by plane. Zero where the values are at the level: to the rounding
    of decimals or of a copy in double precision, and as the type of the values holds it."""
    if not level:
        return np.ascontiguousarray(data, dtype=np.float32)
    step = _cell_step(data, level)
    near = min(abs(level) * 2.0**-22, 1e-3 * step)
    if np.issubdtype(data.dtype, np.floating):
        off = abs(float(data.dtype.type(level)) - level)
        near = max(near, 1.000001 * off if off <= 0.05 * step else 0.0)
    out = np.empty(data.shape, dtype=np.float32)
    for k, plane in enumerate(data):
        beside = np.subtract(plane, level, dtype=np.float64)
        beside[np.abs(beside) <= near] = 0.0
        out[k] = beside
    return out


def _level_surface(field: np.ndarray, closed: bool = True):
    """The surface where the samples of a function cross zero (below it: the solid): its
    vertices, in voxels from the lower corner of the first one, and its faces, seen counter-
    clockwise from outside.

    ``closed``: by one more layer of samples around, the absolute values of the outer ones,
    all outside; the caps lie on the outer faces of the voxels (:func:`_ends_on` brings the
    contours of the solid on the outer samples onto them)."""
    # zeros put vertices on grid nodes, where several edges then share a position and the
    # surface is no longer manifold: push them slightly outside (far enough for the vertices
    # to stay distinct in single precision)
    out = np.ascontiguousarray(field, dtype=np.float32)  # (an order that is quicker to mesh)
    above = np.float32(1e-3 * _cell_step(out))
    thin = [k for k in range(3) if closed and out.shape[k] == 1]
    for k in thin:  # one voxel through: the same samples near both of its faces
        out = np.repeat(out, 2, axis=k)
    out = np.pad(out, 1, mode="edge") if closed else out.copy()
    out[out == 0.0] = above
    if closed:
        for k in range(3):
            for end in (0, -1):
                layer = np.moveaxis(out, k, 0)[end]  # (a view)
                np.abs(layer, out=layer)
    # (its default direction, whose option speaks of the left hand)
    verts, faces, _ = _marching_cubes()(out, own=True, allow_degenerate=False)
    verts = verts.astype(float) + (-0.5 if closed else 0.5)
    verts[:, thin] *= 0.5
    return verts, faces.astype(np.int64)


def _missing_filled(field: np.ndarray, closed: bool = True, periodic: bool = False) -> np.ndarray:
    """The samples of a function (below zero: the solid) without the missing values (NaN) that its
    surface does not reach: a region of them whose neighbours are all in the solid is in it, one
    whose neighbours are all in the void is in the void, as infinite values. The surface crosses the
    others, which stay missing. Out of the box there is a void for a ``closed`` surface, the box
    again for a ``periodic`` image."""
    missing = np.isnan(field)
    if not missing.any():
        return field
    from scipy import ndimage
    from scipy.sparse import coo_array
    from scipy.sparse.csgraph import connected_components

    region, n = ndimage.label(missing)  # (neighbours by their faces: the edges that are crossed)
    if periodic:  # those that go on through a face of the box: one region
        faces = [np.stack([region.take(0, k), region.take(-1, k)], axis=-1) for k in range(3)]
        pairs = np.concatenate([face[(face > 0).all(axis=-1)] for face in faces])
        links = coo_array((np.ones(len(pairs)), pairs.T), shape=(n + 1, n + 1))
        region = connected_components(links, directed=False)[1][region]

    def touching(side, beyond):  # the regions with a neighbour on a side of the surface
        if periodic:
            around = ndimage.binary_dilation(np.pad(side, 1, mode="wrap"))[1:-1, 1:-1, 1:-1]
        else:
            around = ndimage.binary_dilation(side, border_value=beyond)
        return np.bincount(region[missing & around], minlength=n + 1) > 0

    solid, void = touching(field < 0.0, 0), touching(field >= 0.0, int(closed))
    value = np.where(solid & void, np.nan, np.where(solid, -np.inf, np.inf))
    field = field.copy()
    field[missing] = value[region[missing]]
    return field


def _ends_on(verts: np.ndarray, shape, low, high) -> np.ndarray:
    """The vertices of the closed surface of a grid of ``shape`` voxels, those on the planes of
    the outer samples and out of them moved onto the planes ``low`` and ``high``: its ends there
    are the sections of the solid by the planes of the outer samples."""
    n = np.asarray(shape, dtype=float)
    return np.where(verts <= 0.5, low, np.where(verts >= n - 0.5, high, verts))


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
    data = image.data
    if data.dtype.kind in "iub":
        field = 0.5 - (data == phase).astype(np.float32)
    elif image.name == "fraction":
        field = 0.5 - data.astype(np.float32)
    else:
        field = _from_level(data, float(level))
    # (a value at the level is outside)
    if not (np.any(field < 0.0) and (closed or np.any(field >= 0.0))):
        raise ValueError("no surface in this image: its voxels are all on one side (a phase "
                         "absent, or thinner than the voxels: give smaller ones)")  # fmt: skip
    field = _missing_filled(field, closed)
    if closed and np.isnan(field).any():
        raise ValueError("this surface reaches values that are missing (NaN): fill them first, "
                         "above the level out of the solid")  # fmt: skip
    verts, faces = _level_surface(field, closed)
    lost = np.isnan(verts).any(axis=1)
    if lost.any():  # the faces between the void and missing values
        used, faces = np.unique(faces[~lost[faces].any(axis=1)], return_inverse=True)
        verts, faces = verts[used], faces.reshape(-1, 3)
    if closed:
        n = np.array(image.shape, dtype=float)
        low, high = (0.5, n - 0.5) if caps == "centres" else (0.0, n)
        verts = _ends_on(verts, n, low, high)
    spacing = np.asarray(image.spacing, dtype=float)
    mesh = SurfaceMesh(np.asarray(image.origin, dtype=float) + verts * spacing, faces)
    # the vertices moved onto the ends meet others: one vertex each
    return merge_vertices(mesh) if closed else mesh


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
        if not np.any(data < 0.0):
            raise ValueError(f"phase {k}: no surface in this image (a phase absent, or thinner "
                             "than the voxels: give smaller ones)")  # fmt: skip
        out[k] = surface_mesh(fields[k].with_data(data), closed=True, caps="centres")
    return out
