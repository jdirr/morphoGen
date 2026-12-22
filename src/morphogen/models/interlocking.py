"""Topologically interlocked structures: layers of identical blocks, each held against every
move out of its place by its neighbours alone, the layer by a frame about it (Dyskin et al.
2001, 2003; Kanel-Belov et al. 2010; Estrin, Dyskin & Pasternak 2011).

Blocks of planar faces (``tilted``): on a tiling of the plane by squares or regular hexagons
of a ``tile_size`` (the distance between the centres of two neighbouring blocks), the face of
each block over each edge of its tile is the plane through the edge (in the midplane of the
layer) tilted by ``tilt`` from the normal of the layer, alternately outwards and inwards
around the tile: the faces whose outward normal points up (the block narrows upwards across
them) hold the block against upward moves, the others against downward ones. The blocks of the
hexagonal tiling are all alike; those of the square tiling alternate as a checkerboard, each a
quarter turn of its neighbours. The blocks are cut by the two faces of the layer
(``thickness``), or left whole: closed upwards and downwards by their tilted faces alone, into
an edge (squares) or a vertex (hexagons).

The five Platonic solids interlock with copies of themselves (Dyskin et al. 2003; Kanel-Belov
et al. 2010), each block a whole regular solid by default: ``tetrahedron`` the whole blocks of
the square tiling tilted by ``arctan(1/√2) ≈ 35.26°`` (regular tetrahedra of edge ``2s``, the
middle section a square of side ``s`` between two opposite edges), ``cube`` those of the
hexagonal tiling at the same tilt (cubes of edge ``s √(2/3)``, a body diagonal across the
layer, the middle section a regular hexagon), ``octahedron`` those of the hexagonal tiling
tilted by ``arctan(1/(2√2)) ≈ 19.47°``, cut by two faces ``2√2 s / 3`` apart (regular
octahedra of edge ``2s / √3``, a threefold axis across the layer, their own two faces those
of the layer). The ``dodecahedron`` and the ``icosahedron`` stand on a threefold axis too, in
the hexagonal tiling, translates of one another, closed by faces that touch no neighbour:
the dodecahedron (edge ``2s / (√3 φ²)``, ``φ`` the golden ratio) has a regular hexagon of
width ``s`` across flats as middle section, its six faces through it tilted by ``arcsin
√((5 − 2√5)/15) ≈ 10.81°`` (Kanel-Belov et al. 2010, who also lay dodecahedra and icosahedra
on their decagonal sections); the icosahedron (edge ``4s / (√6 φ²)``) has an equilateral
dodecagon about a circle of diameter ``s`` as middle section, the twelve faces through it all
tilted by ``arcsin(1/3) ≈ 19.47°``: those through every other side rest, up and down in turn,
on its six neighbours, the six others touch none. Each face
of a block against a neighbour touches the face of the neighbour across it on the part they
share: half of it for the tetrahedra and the octahedra, a quarter for the cubes, (15 − √5)/20
≈ 64 % for the dodecahedra and 3 / (8 φ²) ≈ 14 % for the icosahedra; the blocks fill 2/3, 4/9,
8/9, (10 − 2√5)/9 and 40 / (9 φ⁴) of the slab of their height. A block is held when no
translation ``d`` moves it away from every neighbour, ``n_k · d ≤ 0`` for the outward normals
``n_k`` of all its faces against them (a linear program); the joints of a width ``joint`` move
every face inwards by half of it.

Blocks of curved contacts (``osteomorphic``): blocks of length ``tile_size`` in rows of a
``width``, the rows in the bond of bricks (shifted by half a block from one to the next), the
ends of each block the surfaces ``x = k L + A sin(π z / h) sin(2π y / w)`` of its row (``y``
across the row from its side, ``z`` from the midplane of the layer, ``A`` the ``amplitude``):
each end is convex over one half of the width of the row and concave over the other, so that
each block is held against every translation by its two neighbours along its row, as the
osteomorphic blocks of Dyskin et al. (2003) whose contact surfaces are concave and convex in
turn. A block between two ends that are translates of one another has the volume ``L w h`` of
a brick.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, HalfspaceIntersection

from morphogen._utils import check_positive
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.kernels import convex as K
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.particles import Bodies, ParticleStructure, PolyhedronTable
from morphogen.seeding import SeedLike, make_rng

BLOCKS = ("tilted", "tetrahedron", "cube", "octahedron", "dodecahedron", "icosahedron",
          "osteomorphic")  # fmt: skip
TILINGS = ("square", "hexagonal")
#: The golden ratio
PHI = (1.0 + math.sqrt(5.0)) / 2.0

#: The Platonic layers: their tiling, the tilt (degrees) of the faces against their neighbours
#: and the thickness over the tile (None: whole)
PLATONIC_LAYERS = {
    "tetrahedron": ("square", math.degrees(math.atan(1.0 / math.sqrt(2.0))), None),
    "cube": ("hexagonal", math.degrees(math.atan(1.0 / math.sqrt(2.0))), None),
    "octahedron": (
        "hexagonal",
        math.degrees(math.atan(1.0 / (2.0 * math.sqrt(2.0)))),
        2.0 * math.sqrt(2.0) / 3.0,
    ),
    "dodecahedron": (
        "hexagonal",
        math.degrees(math.asin(math.sqrt((5.0 - 2.0 * math.sqrt(5.0)) / 15.0))),
        None,
    ),
    "icosahedron": ("hexagonal", math.degrees(math.asin(1.0 / 3.0)), None),
}
#: The Platonic solids whose faces against their neighbours do not close them: their other
#: faces, which touch no neighbour, do (:func:`platonic_block`)
CLOSED = ("dodecahedron", "icosahedron")

_CHUNK = 1 << 21


# -- blocks of planar faces ---------------------------------------------------------------------


def edge_directions(tiling: str) -> np.ndarray:
    """The outward horizontal unit normals of the edges of a tile, in turn around it."""
    m = 4 if tiling == "square" else 6
    t = 2.0 * math.pi * np.arange(m) / m
    return np.stack([np.cos(t), np.sin(t), np.zeros(m)], axis=1)


def face_normals(tiling: str, tilt: float) -> np.ndarray:
    """The outward unit normals of the tilted faces of a block (``tilt`` in degrees from the
    normal of the layer): the faces over the edges ``0, 2, 4...`` point up (the block narrows
    upwards across them), the others down."""
    h = edge_directions(tiling)
    t = math.radians(tilt)
    sign = np.where(np.arange(len(h)) % 2 == 0, 1.0, -1.0)
    return math.cos(t) * h + (math.sin(t) * sign)[:, None] * np.array([0.0, 0.0, 1.0])


def tilted_block(
    tiling: str,
    tile: float,
    tilt: float,
    thickness: float | None,
    joint: float = 0.0,
    cap_joint: float = 0.0,
) -> np.ndarray:
    """The vertices of a block of planar faces (see the module), centred at the origin: the
    tilted faces through the edges of its tile (at ``tile / 2`` from the centre in the
    midplane), each moved inwards by ``joint / 2``, cut by the planes ``z = ± (thickness -
    cap_joint) / 2`` (None: none, the block closed by its tilted faces)."""
    n = face_normals(tiling, tilt)
    t = math.radians(tilt)
    d = 0.5 * tile * math.cos(t) - 0.5 * joint
    if not d > 0:
        raise ValueError("joint: narrower than the tiles")
    rows = [np.r_[nk, -d] for nk in n]  # n . x - d <= 0
    if thickness is not None:
        cap = 0.5 * (thickness - cap_joint)
        if not cap > 0:
            raise ValueError("joint: thinner than the layers")
        rows += [np.array([0.0, 0.0, 1.0, -cap]), np.array([0.0, 0.0, -1.0, -cap])]
    elif not tilt > 0:
        raise ValueError("blocks of vertical faces need a thickness")
    hs = HalfspaceIntersection(np.asarray(rows, dtype=float), np.zeros(3))
    v = hs.intersections
    return v[np.unique(ConvexHull(v).vertices)]


def _solid(name: str) -> np.ndarray:
    """The vertices of a Platonic solid centred at the origin, in its usual coordinates."""
    signs = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float)
    pairs = [(a, b) for a in (-1.0, 1.0) for b in (-1.0, 1.0)]
    if name == "tetrahedron":
        return np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float)
    if name == "cube":
        return signs
    if name == "octahedron":
        return np.concatenate([np.eye(3), -np.eye(3)])
    if name == "dodecahedron":
        out = [signs]
        for a, b in pairs:
            out.append([[0.0, a / PHI, b * PHI], [a / PHI, b * PHI, 0.0], [a * PHI, 0.0, b / PHI]])
        return np.concatenate(out).astype(float)
    if name == "icosahedron":
        out = []
        for a, b in pairs:
            out += [[0.0, a, b * PHI], [a, b * PHI, 0.0], [a * PHI, 0.0, b]]
        return np.asarray(out, dtype=float)
    raise ValueError(f"a Platonic solid, got {name!r}")


def _rotation_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@functools.cache
def platonic_normals(name: str) -> np.ndarray:
    """The outward unit normals of the faces of a Platonic solid standing in its layer (see
    the module): its twofold axis (tetrahedron) or a threefold axis (the others) across the
    layer, turned about it so that its faces against its neighbours are those of
    :func:`face_normals` of its tiling and tilt (:data:`PLATONIC_LAYERS`), the first of them
    over the first edge of its tile."""
    tiling, tilt, _ = PLATONIC_LAYERS[name]
    v = _solid(name)
    axis = np.array([1.0, 0.0, 0.0]) if name == "tetrahedron" else np.ones(3) / math.sqrt(3.0)
    side = np.array([0.0, 1.0, 0.0]) if name == "tetrahedron" else np.array([1.0, 0.0, 0.0])
    side = side - (side @ axis) * axis
    side /= np.linalg.norm(side)
    v = v @ np.stack([side, np.cross(axis, side), axis]).T  # the axis along z
    planes = ConvexHull(v).equations
    normals = []
    for row in planes:  # the facets of the hull, merged into faces
        if not any(np.allclose(row[:3], n, atol=1e-9) for n in normals):
            normals.append(row[:3] / np.linalg.norm(row[:3]))
    normals = np.asarray(normals)
    target = face_normals(tiling, tilt)
    for n in normals:  # turn a face of the tilt upwards onto the face over the first edge
        if abs(n[2] - target[0, 2]) > 1e-9:
            continue
        turn = math.atan2(target[0, 1], target[0, 0]) - math.atan2(n[1], n[0])
        turned = normals @ _rotation_z(turn).T
        if all(np.min(np.linalg.norm(turned - t, axis=1)) < 1e-9 for t in target):
            turned[np.abs(turned) < 1e-14] = 0.0
            return turned
    raise AssertionError(f"{name}: no face of the solid against its neighbours")  # pragma: no cover


def platonic_block(
    name: str,
    tile: float,
    thickness: float | None = None,
    joint: float = 0.0,
    cap_joint: float = 0.0,
) -> np.ndarray:
    """The vertices of a Platonic solid standing in its layer (see the module), centred at the
    origin: all its faces at ``(tile / 2) cos(tilt)`` from the centre (those against its
    neighbours through the edges of its tile in the midplane), each moved inwards by ``joint /
    2``, cut by the planes ``z = ± (thickness - cap_joint) / 2`` (None: whole)."""
    tilt = PLATONIC_LAYERS[name][1]
    d = 0.5 * tile * math.cos(math.radians(tilt)) - 0.5 * joint
    if not d > 0:
        raise ValueError("joint: narrower than the tiles")
    rows = [np.r_[n, -d] for n in platonic_normals(name)]
    if thickness is not None:
        cap = 0.5 * (thickness - cap_joint)
        if not cap > 0:
            raise ValueError("joint: thinner than the layers")
        rows += [np.array([0.0, 0.0, 1.0, -cap]), np.array([0.0, 0.0, -1.0, -cap])]
    hs = HalfspaceIntersection(np.asarray(rows, dtype=float), np.zeros(3))
    v = hs.intersections
    return v[np.unique(ConvexHull(v).vertices)]


def block_vertices(
    block: str,
    tiling: str,
    tile: float,
    tilt: float,
    thickness: float | None,
    joint: float = 0.0,
    cap_joint: float = 0.0,
) -> np.ndarray:
    """The vertices of a block of planar faces: a solid of :data:`CLOSED`
    (:func:`platonic_block`), a block of tilted faces otherwise (:func:`tilted_block`)."""
    if block in CLOSED:
        return platonic_block(block, tile, thickness, joint, cap_joint)
    return tilted_block(tiling, tile, tilt, thickness, joint, cap_joint)


def interlocked(normals, tol: float = 1e-9) -> bool:
    """Whether no translation ``d`` moves a block away from all its neighbours, ``n_k · d <= 0``
    for every outward normal ``n_k`` of its faces against them (six linear programs)."""
    n = np.asarray(normals, dtype=float).reshape(-1, 3)
    for k in range(3):
        for s in (1.0, -1.0):
            c = np.zeros(3)
            c[k] = -s  # maximize s d_k
            res = linprog(
                c, A_ub=n, b_ub=np.zeros(len(n)), bounds=[(-1.0, 1.0)] * 3, method="highs"
            )
            if res.status == 0 and -res.fun > tol:
                return False
    return True


def _face_polygon(vertices: np.ndarray, normal: np.ndarray, tol: float = 1e-9):
    """The vertices of a convex polyhedron on its face of outward normal ``normal``, in turn,
    with the frame ``(o, e1, e2)`` of the plane of the face."""
    h = vertices @ normal
    on = vertices[h > h.max() - tol * max(1.0, abs(h.max()))]
    o = on.mean(axis=0)
    e1 = on[0] - o
    e1 -= normal * (e1 @ normal)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(normal, e1)
    uv = np.stack([(on - o) @ e1, (on - o) @ e2], axis=1)
    order = np.argsort(np.arctan2(uv[:, 1], uv[:, 0]))
    return on[order], o, e1, e2


def _cross(u, v) -> float:
    return float(u[0] * v[1] - u[1] * v[0])


def _clip(subject: np.ndarray, clip: np.ndarray) -> np.ndarray:
    """The intersection of two convex polygons of the plane (counterclockwise), by the
    algorithm of Sutherland & Hodgman."""
    out = np.asarray(subject, dtype=float)
    m = len(clip)
    for i in range(m):
        if not len(out):
            break
        a, edge = clip[i], clip[(i + 1) % m] - clip[i]
        side = np.array([_cross(edge, p - a) for p in out])
        res = []
        for j in range(len(out)):
            k = (j + 1) % len(out)
            p, q = out[j], out[k]
            if side[k] >= -1e-12:
                if side[j] < -1e-12:
                    res.append(p + (side[j] / (side[j] - side[k])) * (q - p))
                res.append(q)
            elif side[j] >= -1e-12:
                res.append(p + (side[j] / (side[j] - side[k])) * (q - p))
        out = np.asarray(res, dtype=float).reshape(-1, 2)
    return out


def _area(poly: np.ndarray) -> float:
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


def contact_areas(
    tiling: str, tile: float, tilt: float, thickness: float | None, block: str = "tilted"
) -> tuple[float, float]:
    """The area of the faces of a block (without joints) against its neighbours (its tilted
    faces), and the part of it that touches them: the intersection of each face with that of
    the neighbour across it."""
    v = block_vertices(block, tiling, tile, tilt, thickness)
    normals = face_normals(tiling, tilt)
    h = edge_directions(tiling)
    quarter = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    total = touching = 0.0
    for k, n in enumerate(normals):
        own, o, e1, e2 = _face_polygon(v, n)
        other_v = v @ quarter.T if tiling == "square" else v  # the neighbour across the face
        other_v = other_v + tile * h[k]
        other, _, _, _ = _face_polygon(other_v, -n)
        a = np.stack([(own - o) @ e1, (own - o) @ e2], axis=1)
        b = np.stack([(other - o) @ e1, (other - o) @ e2], axis=1)
        a = a[np.argsort(np.arctan2(a[:, 1] - a[:, 1].mean(), a[:, 0] - a[:, 0].mean()))]
        b = b[np.argsort(np.arctan2(b[:, 1] - b[:, 1].mean(), b[:, 0] - b[:, 0].mean()))]
        total += _area(a)
        touching += _area(_clip(a, b))
    return total, touching


def contact_fraction(
    tiling: str, tile: float, tilt: float, thickness: float | None, block: str = "tilted"
) -> float:
    """The share of the area of the faces of a block (without joints) against its neighbours
    that touches them (:func:`contact_areas`)."""
    total, touching = contact_areas(tiling, tile, tilt, thickness, block)
    return touching / total if total > 0 else 0.0


def tile_centres(
    tiling: str, tile: float, lower, lengths, periodic: bool, margin: float, offset=(0.0, 0.0)
):
    """The centres (x, y) of the tiles over a box and the parity of each (the checkerboard of
    the square tiling; 0 for the hexagons), a centre at the lower corner of the box shifted by
    ``offset`` tile sizes (by none, the faces of the box cut the blocks through their
    middles): whole periods of the tiling in a periodic box, every tile within ``margin`` of
    the box else."""
    lower = np.asarray(lower, dtype=float)[:2]
    lengths = np.asarray(lengths, dtype=float)[:2]
    if tiling == "square":
        cell = np.array([2.0 * tile, 2.0 * tile])
        basis = np.array([[0.0, 0.0], [tile, 0.0], [0.0, tile], [tile, tile]])
        parity = np.array([0, 1, 1, 0])
    else:
        cell = np.array([tile, tile * math.sqrt(3.0)])
        basis = np.array([[0.0, 0.0], [0.5 * tile, 0.5 * tile * math.sqrt(3.0)]])
        parity = np.array([0, 0])
    if periodic:
        counts = lengths / cell
        if np.any(np.abs(counts - np.round(counts)) > 1e-6 * np.maximum(counts, 1.0)) or np.any(
            np.round(counts) < 1
        ):
            raise ValueError(
                f"a periodic box of this {tiling} tiling spans whole periods of it along x and "
                f"y: multiples of {cell[0]:.6g} and {cell[1]:.6g}"
            )
        lo = np.zeros(2, dtype=int)
        hi = np.round(counts).astype(int)
    else:
        lo = np.floor(-margin / cell).astype(int) - 1
        hi = np.ceil((lengths + margin) / cell).astype(int) + 1
    i, j = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]), indexing="ij")
    origins = np.stack([i.ravel(), j.ravel()], axis=1) * cell
    pts = (origins[:, None, :] + basis[None, :, :]).reshape(-1, 2) + tile * np.asarray(offset)
    par = np.tile(parity, len(origins))
    return lower + pts, par


# -- blocks of curved contacts ------------------------------------------------------------------


@register_kind
class OsteomorphicLayer(Microstructure):
    """Layers of blocks of curved contacts (see :mod:`morphogen.models.interlocking`): rows
    along x of blocks of ``length`` and ``width``, layers of ``thickness`` stacked along z
    from ``bottom``, the ends of the blocks the surfaces ``x = k L + A sin(π z / h) sin(2π y /
    w)`` of their rows, joints of ``joint`` between the blocks (along the rows and between
    them) and between the layers, the centre of a block at the lower corner of the box shifted
    by ``offset`` (in lengths and widths of the blocks). The labels are the blocks (layer,
    row, block of the row), then the joints (phase 0); the blocks are of phase 1."""

    kind = "osteomorphic_layer"
    pointwise = True
    has_labels = True

    def __init__(
        self,
        domain: Domain,
        length: float,
        width: float,
        thickness: float,
        amplitude: float,
        joint: float,
        layers: int,
        bottom: float,
        offset=(0.0, 0.0),
        **kwargs,
    ) -> None:
        super().__init__(domain, **kwargs)
        self.offset = tuple(float(v) for v in offset)
        self.length = float(length)
        self.width = float(width)
        self.thickness = float(thickness)
        self.amplitude = float(amplitude)
        self.joint = float(joint)
        self.layers = int(layers)
        self.bottom = float(bottom)
        lengths = np.asarray(domain.lengths, dtype=float)
        #: a periodic box filled by the layers: each layer against the next, through the box
        self.fills = bool(domain.periodic) and self.layers * self.thickness >= lengths[2] * (
            1.0 - 1e-9
        )
        self.n_rows = max(1, math.ceil(lengths[1] / self.width) + 2)
        self.n_per_row = max(1, math.ceil(lengths[0] / self.length) + 2)
        if domain.periodic:
            self.n_rows = round(lengths[1] / self.width)
            self.n_per_row = round(lengths[0] / self.length)

    @property
    def n_blocks(self) -> int:
        return self.layers * self.n_rows * self.n_per_row

    @property
    def cell_phases(self) -> np.ndarray:
        return np.concatenate([np.ones(self.n_blocks), [0]]).astype(np.uint8)

    @property
    def orientations(self) -> np.ndarray:
        return np.zeros((self.n_blocks + 1, 3))

    def implicit_phases(self) -> list[int]:
        return [0, 1]

    def surface(self, y, z) -> np.ndarray:
        """The offset ``A sin(π z / h) sin(2π y / w)`` of the ends of the blocks along their
        rows, at ``y`` across the row from its side and ``z`` from the midplane of the layer."""
        return (
            self.amplitude
            * np.sin(math.pi * np.asarray(z) / self.thickness)
            * np.sin(2.0 * math.pi * np.asarray(y) / self.width)
        )

    def label_of(self, points) -> np.ndarray:
        """The block at points (the joints, ``n_blocks``, between them and outside the
        layers)."""
        p = np.asarray(points, dtype=float).reshape(-1, 3)
        lower = np.asarray(self.domain.lower, dtype=float)
        h, w, L, half = self.thickness, self.width, self.length, 0.5 * self.joint
        zr = p[:, 2] - self.bottom
        layer = np.floor(zr / h).astype(np.int64)
        z = zr - (layer + 0.5) * h
        if self.fills:
            layer %= self.layers
        # the centre of a block at the lower corner of the box, shifted by the offset
        yr = p[:, 1] - lower[1] + (0.5 - self.offset[1]) * w
        row = np.floor(yr / w).astype(np.int64)
        y = yr - row * w
        shift = 0.5 * L * ((row + layer) % 2)  # the bond of bricks, row to row and layer to layer
        xr = p[:, 0] - lower[0] + (0.5 - self.offset[0]) * L - shift - self.surface(y, z)
        col = np.floor(xr / L).astype(np.int64)
        x = xr - col * L
        stacked = self.layers > 1 or self.fills
        joint = (
            (x < half)
            | (x > L - half)
            | (y < half)
            | (y > w - half)
            | (np.abs(z) > 0.5 * h - (half if stacked else 0.0))
            | (layer < 0)
            | (layer >= self.layers)
        )
        if self.domain.periodic:
            row %= self.n_rows
            col %= self.n_per_row
        else:  # the first block of a row, and the first row, may start before the box
            col += 1
            row += 1
        label = (layer * self.n_rows + row) * self.n_per_row + col
        bad = joint | (row < 0) | (row >= self.n_rows) | (col < 0) | (col >= self.n_per_row)
        return np.where(bad, self.n_blocks, label).astype(np.int64)

    def contains(self, points) -> np.ndarray:
        return self.label_of(points) < self.n_blocks

    def labels(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        nx, ny, nz = grid.shape
        data = np.empty(grid.shape, dtype=np.int32)
        step = max(1, _CHUNK // (nx * ny))
        for k0 in range(0, nz, step):
            k1 = min(nz, k0 + step)
            data[:, :, k0:k1] = self.label_of(grid.center_points(k0, k1)).reshape(nx, ny, -1)
        return VoxelImage.from_grid(data, grid, name="cell", metadata=self.image_metadata())

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        phases = self.cell_phases
        if ss == 1:
            data = phases[self.labels(grid=grid).data]
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        ph = (phases[self.labels(grid=fine).data] == 1).astype(np.float32)
        nx, ny, nz = grid.shape
        data = ph.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def phase_level_set(
        self, phase: int, shape=None, *, voxel_size=None, grid: Grid | None = None
    ) -> VoxelImage:
        """The function of a phase on a grid: the signed distance of the voxels of the phase
        to those of the other (the interfaces half a voxel from the centres on either side),
        clipped to a band of four voxels."""
        from morphogen.models.implicit import band_of
        from morphogen.models.transformed import _distance

        phase = int(phase)
        if phase not in (0, 1):
            raise ValueError(f"phase {phase}: the phases of this structure are [0, 1]")
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        band = band_of(grid)
        image = self.voxelize(grid=grid).data == phase
        spacing = np.asarray(grid.spacing, dtype=float)
        mode = "wrap" if self.domain.periodic else "nearest"
        inside = _distance(image, spacing, mode, band)
        outside = _distance(~image, spacing, mode, band)
        h = 0.5 * float(spacing.min())
        data = np.where(image, -(inside - h), outside - h).astype(np.float32)
        np.clip(data, -band, band, out=data)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        return self.phase_level_set(1, shape, voxel_size=voxel_size, grid=grid)

    def contact_normals(self, n: int = 24) -> np.ndarray:
        """The outward normals of the two ends of a block on a grid of ``n x n`` points of each
        (the normals of its contacts with its neighbours along its row)."""
        y = (np.arange(n) + 0.5) * self.width / n
        z = (np.arange(n) + 0.5) * self.thickness / n - 0.5 * self.thickness
        Y, Z = np.meshgrid(y, z, indexing="ij")
        a, h, w = self.amplitude, self.thickness, self.width
        gy = a * np.sin(math.pi * Z / h) * (2.0 * math.pi / w) * np.cos(2.0 * math.pi * Y / w)
        gz = a * (math.pi / h) * np.cos(math.pi * Z / h) * np.sin(2.0 * math.pi * Y / w)
        right = np.stack([np.ones_like(gy), -gy, -gz], axis=-1).reshape(-1, 3)  # x - g = L
        right /= np.linalg.norm(right, axis=1)[:, None]
        return np.concatenate([right, -right])

    def summary(self) -> dict:
        out = {"n_blocks": self.n_blocks}
        out.update(self.metadata.get("summary", {}))
        return out

    def _geometry(self) -> dict:
        return {
            "length": self.length,
            "width": self.width,
            "thickness": self.thickness,
            "amplitude": self.amplitude,
            "joint": self.joint,
            "layers": self.layers,
            "bottom": self.bottom,
            "offset": list(self.offset),
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        return cls(
            domain,
            geometry["length"],
            geometry["width"],
            geometry["thickness"],
            geometry["amplitude"],
            geometry["joint"],
            geometry["layers"],
            geometry["bottom"],
            geometry.get("offset", (0.0, 0.0)),
            **kwargs,
        )


# -- the model ----------------------------------------------------------------------------------


@register
@dataclass(frozen=True)
class Interlocking(Model):
    """Topologically interlocked structures (see :mod:`morphogen.models.interlocking`): layers
    of blocks of tilted planar faces on a square or hexagonal tiling, of identical Platonic
    solids (tetrahedra, cubes, octahedra, dodecahedra or icosahedra), or of blocks with curved
    contacts in rows (osteomorphic blocks), each held by its neighbours, with joints between
    them."""

    name = "interlocking"
    family = "Cracked, interlocked and granular media"
    phases: ClassVar[dict[int, str]] = {0: "joints", 1: "blocks"}
    count_label = "blocks"

    block: str = param(
        "tilted",
        doc="tilted (planar faces tilted in turn over the edges of a tiling), tetrahedron, "
        "cube, octahedron, dodecahedron, icosahedron (layers of one Platonic solid, "
        "interlocked) or osteomorphic (curved contacts)",
        kind="str",
    )
    tiling: str = param("square", doc="tilted: square or hexagonal", kind="str")
    tile_size: float = param(
        1.0,
        doc="The distance between the centres of neighbouring blocks (squares: their side; "
        "hexagons: their width across flats; osteomorphic: the length of a block)",
        unit="length",
    )
    tilt: float = param(
        20.0, doc="tilted: the angle of the faces from the normal of the layer (degrees)"
    )
    thickness: float | None = param(
        None,
        doc="The thickness of a layer, the blocks cut by its faces (default: tilted and "
        "osteomorphic blocks half the tile size, the Platonic solids whole)",
        unit="length",
    )
    width: float | None = param(
        None, doc="osteomorphic: the width of the rows (default half the tile size)", unit="length"
    )
    amplitude: float | None = param(
        None,
        doc="osteomorphic: the amplitude of the ends of the blocks along their rows (default "
        "a tenth of the tile size)",
        unit="length",
    )
    joint: float = param(0.0, doc="The width of the joints between the blocks", unit="length")
    layers: int = param(1, doc="The number of layers stacked across the plane", kind="int")
    offset: tuple[float, ...] = param(
        (0.0, 0.0),
        doc="The shift of the tiling along x and y, in tile sizes (osteomorphic: in lengths "
        "and widths of the blocks); none puts the centre of a block at the lower corner of "
        "the box, whose faces then cut the blocks through their middles",
        kind="floats",
    )

    def _validate(self) -> None:
        if self.block not in BLOCKS:
            raise ValueError(f"block: one of {', '.join(BLOCKS)}, got {self.block!r}")
        if self.tiling not in TILINGS:
            raise ValueError(f"tiling: one of {', '.join(TILINGS)}, got {self.tiling!r}")
        check_positive(self.tile_size, "tile_size")
        if not 0.0 <= self.tilt < 90.0:
            raise ValueError(f"tilt: in [0, 90) degrees, got {self.tilt!r}")
        for name in ("thickness", "width", "amplitude"):
            if getattr(self, name) is not None:
                check_positive(getattr(self, name), name)
        check_positive(self.joint, "joint", allow_zero=True)
        if self.layers < 1:
            raise ValueError("layers: 1 or more")
        if len(self.offset) != 2 or not all(math.isfinite(v) for v in self.offset):
            raise ValueError(f"offset: two numbers (x, y), got {self.offset!r}")
        if self.block == "osteomorphic":
            if not self.joint < min(self.tile_size, self.row_width()):
                raise ValueError("joint: narrower than the blocks")
            return
        tiling, tilt, thickness = self.layout()
        if thickness is None and self.layers > 1:
            raise ValueError("layers: stacked layers need blocks cut by a thickness")
        if thickness is None and not tilt > 0:
            raise ValueError("tilted blocks of vertical faces need a thickness")
        block_vertices(
            self.block, tiling, self.tile_size, tilt, thickness, self.joint, self._cap_joint()
        )

    # -- geometry ---------------------------------------------------------------------

    def layout(self) -> tuple[str, float, float | None]:
        """The tiling, tilt (degrees) and thickness of a layer of blocks of planar faces."""
        if self.block in PLATONIC_LAYERS:
            tiling, tilt, rel = PLATONIC_LAYERS[self.block]
            whole = None if rel is None else rel * self.tile_size
            thickness = whole if self.thickness is None else self.thickness
            if whole is not None and thickness > whole:
                thickness = whole
            return tiling, tilt, thickness
        thickness = 0.5 * self.tile_size if self.thickness is None else self.thickness
        return self.tiling, float(self.tilt), thickness

    def _cap_joint(self) -> float:
        """The joint between stacked layers (none on the faces of a single layer)."""
        return self.joint if self.layers > 1 else 0.0

    def row_width(self) -> float:
        return 0.5 * self.tile_size if self.width is None else float(self.width)

    def layer_thickness(self) -> float:
        """The thickness of a layer (the height of the blocks)."""
        if self.block == "osteomorphic":
            return 0.5 * self.tile_size if self.thickness is None else float(self.thickness)
        tiling, tilt, thickness = self.layout()
        if thickness is not None:
            return float(thickness)
        v = block_vertices(self.block, tiling, self.tile_size, tilt, None)
        return float(np.ptp(v[:, 2]))

    def tile_area(self) -> float:
        """The area of the layer per block."""
        if self.block == "osteomorphic":
            return self.tile_size * self.row_width()
        tiling = self.layout()[0]
        s = self.tile_size
        return s * s if tiling == "square" else 0.5 * math.sqrt(3.0) * s * s

    def expected_count(self, domain: Domain) -> float:
        lengths = np.asarray(domain.lengths, dtype=float)
        return float(lengths[0] * lengths[1] / self.tile_area() * self.layers)

    # -- realizations -----------------------------------------------------------------

    def generate(self, domain: Domain, seed: SeedLike = None):
        _, seed_info = make_rng(seed)
        h = self.layer_thickness()
        lengths = np.asarray(domain.lengths, dtype=float)
        stack = h * self.layers
        if domain.periodic and stack > lengths[2] * (1.0 + 1e-9):
            raise ValueError(
                f"the layers ({stack:.6g} thick) are thicker than the periodic box "
                f"({lengths[2]:.6g})"
            )
        # a periodic box filled by the layers: its faces through the middle of the first one
        fills = bool(domain.periodic) and stack >= lengths[2] * (1.0 - 1e-9)
        mid = float(domain.lower[2]) + 0.5 * lengths[2]
        bottom = float(domain.lower[2]) - 0.5 * h if fills else mid - 0.5 * stack
        if self.block == "osteomorphic":
            return self._osteomorphic(domain, bottom, seed_info)
        tiling, tilt, thickness = self.layout()
        cap = self.joint if self.layers > 1 or fills else 0.0
        verts = block_vertices(self.block, tiling, self.tile_size, tilt, thickness, self.joint, cap)
        table = PolyhedronTable.build([verts], [self.block])
        radius = float(np.max(np.linalg.norm(verts, axis=1)))
        quarter = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        centres, rots = [], []
        for layer in range(self.layers):
            lower = np.asarray(domain.lower, dtype=float).copy()
            lower[0] += 0.5 * self.tile_size * (layer % 2)  # each layer half a tile along x
            xy, parity = tile_centres(
                tiling, self.tile_size, lower, lengths, bool(domain.periodic), radius, self.offset
            )
            z = bottom + (layer + 0.5) * h
            centres.append(np.c_[xy, np.full(len(xy), z)])
            rots.append(np.where(parity[:, None, None] == 1, quarter, np.eye(3)))
        c = np.concatenate(centres)
        if domain.periodic:
            c = np.asarray(domain.lower) + np.mod(c - np.asarray(domain.lower), lengths)
        n = len(c)
        bodies = Bodies.single(
            c,
            np.concatenate(rots),
            np.ones(n),
            K.POLYHEDRON,
            np.tile([1.0, 1.0, 1.0, 0.0], (n, 1)),
            0,
            table,
        )
        if not domain.periodic:
            bodies = bodies.subset(domain.distance_to_box(bodies.centers) <= bodies.body_radii())
        out = ParticleStructure(domain, bodies, 0, model=self, seed=seed_info)
        summary = {"n_blocks": len(bodies), **self._block_measures(verts, tiling, tilt, thickness)}
        if domain.periodic:
            summary["solid_fraction"] = float(len(bodies) * summary["block_volume"] / domain.volume)
        out.metadata["summary"] = summary
        return out

    def _osteomorphic(self, domain: Domain, bottom: float, seed_info) -> OsteomorphicLayer:
        w = self.row_width()
        h = self.layer_thickness()
        amp = 0.1 * self.tile_size if self.amplitude is None else float(self.amplitude)
        lengths = np.asarray(domain.lengths, dtype=float)
        if domain.periodic:
            for value, period, axis in (
                (lengths[0], self.tile_size, "x"),
                (lengths[1], 2.0 * w, "y"),
            ):
                k = value / period
                if abs(k - round(k)) > 1e-6 * max(k, 1.0) or round(k) < 1:
                    raise ValueError(
                        f"a periodic box of osteomorphic blocks spans whole periods along "
                        f"{axis}: multiples of {period:.6g}"
                    )
        out = OsteomorphicLayer(
            domain,
            self.tile_size,
            w,
            h,
            amp,
            self.joint,
            self.layers,
            bottom,
            self.offset,
            model=self,
            seed=seed_info,
        )
        summary = {
            "block_volume": self.tile_size * w * h,
            "locked": interlocked(out.contact_normals()),
        }
        if domain.periodic:
            share = self._layer_fraction(self.layers > 1 or out.fills)
            summary["solid_fraction"] = float(share * h * self.layers / lengths[2])
        out.metadata["summary"] = summary
        return out

    def _layer_fraction(self, stacked: bool | None = None) -> float:
        """The share of the blocks in the layers of osteomorphic blocks (the joints along
        the rows, between them and, stacked, between the layers)."""
        j = self.joint
        stacked = self.layers > 1 if stacked is None else stacked
        out = (1.0 - j / self.tile_size) * (1.0 - j / self.row_width())
        return out * (1.0 - j / self.layer_thickness()) if stacked else out

    def _block_measures(self, verts, tiling, tilt, thickness) -> dict:
        hull = ConvexHull(verts)
        normals = face_normals(tiling, tilt)
        return {
            "block_volume": float(hull.volume),
            "block_area": float(hull.area),
            "block_height": float(np.ptp(verts[:, 2])),
            "locked": interlocked(normals) if tilt > 0 else False,
        }

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        out: dict[str, float] = {"blocks_per_area": 1.0 / self.tile_area()}
        if self.block == "osteomorphic":
            w, h = self.row_width(), self.layer_thickness()
            out["block_volume"] = self.tile_size * w * h
            out["solid_fraction"] = self._layer_fraction()
            return out
        tiling, tilt, thickness = self.layout()
        verts = block_vertices(
            self.block, tiling, self.tile_size, tilt, thickness, self.joint, self._cap_joint()
        )
        m = self._block_measures(verts, tiling, tilt, thickness)
        out["block_volume"] = m["block_volume"]
        out["block_height"] = m["block_height"]
        out["solid_fraction"] = m["block_volume"] / (self.tile_area() * self.layer_thickness())
        out["interlocked"] = 1.0 if m["locked"] else 0.0
        if tilt > 0:
            total, touching = contact_areas(tiling, self.tile_size, tilt, thickness, self.block)
            out["contact_fraction"] = touching / total if total > 0 else 0.0
            out["contact_area"] = touching
        return out
