"""Particles of convex shapes and clumps of them, as microstructures: the shapes and their
closed forms, the table of convex polyhedra (the Platonic solids and others), the bodies of a
realization and their placement (random sequential addition with a gap, hard-particle Monte
Carlo compression), and the structure :class:`ParticleStructure` that voxelizes them, labels
them, gives the implicit functions of their phases at any point and finds their contacts.

A body (a particle) is one convex primitive or a clump of several (the three arms of a jack,
the arms of a dendrite), each primitive a shape of :mod:`morphogen.kernels.convex` placed in
the frame of its body: the centre of primitive ``p`` of body ``b`` is ``c_b + R_b o_p`` and
its axes ``R_b Q_p``. The distance between two bodies is the smallest over the pairs of their
primitives, each computed by the algorithm of Gilbert, Johnson & Keerthi (exact for convex
primitives). The labels of a realization are its bodies (``0 .. n - 1``), then its matrix
(``n``); each label has a phase and a crystal orientation (the matrix its own, the bodies the
axes of their shapes unless given).

Sizes are equivalent diameters, the diameter ``d`` of the sphere of the same volume, and the
proportions of a shape its relative semi-axes ``(α, β, γ)`` (``axes``): the semi-axes of a
particle are ``s (α, β, γ)``, ``s`` solved so that its volume is ``π d³ / 6``. The volumes of
the shapes for ``s = 1`` (``a, b, c`` the semi-axes):

* ellipsoid ``4π abc / 3``; superellipsoid of exponent ``p``: ``8 abc Γ(1 + 1/p)³ / Γ(1 +
  3/p)``; box ``8 abc``;
* cylinder of radius ``a`` and half height ``c``: ``2π a² c``; capsule: ``2π a² c + 4π a³ /
  3``; lens of rim radius ``a`` and half thickness ``c`` (two caps of the sphere of radius
  ``R = (a² + c²) / 2c``): ``2π c² (3R - c) / 3``;
* polyhedra: the volume of the unit polyhedron times ``abc``.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.kernels import convex as K
from morphogen.models.base import Microstructure, register_kind
from morphogen.orientations import euler_to_matrix, matrix_to_euler

#: The shapes of the primitives, by name
SHAPE_CODES = {
    "sphere": K.SPHERE,
    "ellipsoid": K.ELLIPSOID,
    "superellipsoid": K.SUPERELLIPSOID,
    "box": K.BOX,
    "cylinder": K.CYLINDER,
    "capsule": K.CAPSULE,
    "lens": K.LENS,
    "polyhedron": K.POLYHEDRON,
}
SHAPE_NAMES = {v: k for k, v in SHAPE_CODES.items()}

_GOLDEN = (1.0 + math.sqrt(5.0)) / 2.0


def _cyclic(points) -> list[tuple[float, float, float]]:
    """The cyclic permutations of the coordinates of points, with all their signs."""
    out = set()
    for p in points:
        for k in range(3):
            q = (p[k % 3], p[(k + 1) % 3], p[(k + 2) % 3])
            for signs in itertools.product((1.0, -1.0), repeat=3):
                out.add(tuple(round(s * v, 12) + 0.0 for s, v in zip(signs, q, strict=True)))
    return sorted(out)


def _all_permutations(points) -> list[tuple[float, float, float]]:
    out = set()
    for p in points:
        for q in itertools.permutations(p):
            for signs in itertools.product((1.0, -1.0), repeat=3):
                out.add(tuple(round(s * v, 12) + 0.0 for s, v in zip(signs, q, strict=True)))
    return sorted(out)


def _polyhedra() -> dict[str, np.ndarray]:
    g = _GOLDEN
    tetra = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    return {
        "tetrahedron": np.array(tetra, dtype=float),
        "cube": np.array(list(itertools.product((-1.0, 1.0), repeat=3))),
        "octahedron": np.array(_all_permutations([(1, 0, 0)])),
        "dodecahedron": np.array(_cyclic([(1, 1, 1), (0, 1 / g, g)])),
        "icosahedron": np.array(_cyclic([(0, 1, g)])),
        "cuboctahedron": np.array(_all_permutations([(1, 1, 0)])),
        "truncated_octahedron": np.array(_all_permutations([(0, 1, 2)])),
        "rhombic_dodecahedron": np.array(
            list(itertools.product((-1.0, 1.0), repeat=3)) + _all_permutations([(2, 0, 0)])
        ),
    }


#: The vertices of the named convex polyhedra (centred on their centroids)
POLYHEDRA: dict[str, np.ndarray] = _polyhedra()
#: The five Platonic solids
PLATONIC = ("tetrahedron", "cube", "octahedron", "dodecahedron", "icosahedron")


def hull_planes(vertices) -> tuple[np.ndarray, np.ndarray]:
    """The vertices of the convex hull of points, and the planes ``n . x <= d`` of its faces
    (unit normals, coplanar facets merged): ``(vertices, planes)``, ``planes`` of rows
    ``(nx, ny, nz, d)``."""
    v = np.asarray(vertices, dtype=float).reshape(-1, 3)
    hull = ConvexHull(v)
    eq = hull.equations  # n . x + e <= 0 inside
    planes = []
    for n, e in zip(eq[:, :3], eq[:, 3], strict=True):
        row = np.array([*n, -e])
        if not any(np.allclose(row, q, atol=1e-9) for q in planes):
            planes.append(row)
    return v[np.unique(hull.vertices)], np.asarray(planes)


def polyhedron_moments(vertices) -> tuple[float, float]:
    """The volume and surface area of the convex hull of points."""
    hull = ConvexHull(np.asarray(vertices, dtype=float))
    return float(hull.volume), float(hull.area)


@dataclass
class PolyhedronTable:
    """Convex polyhedra in one table: the vertices of each (``vertices[vstart[k] : vstart[k] +
    vcount[k]]``) and the planes of its faces (``planes[pstart[k] : pstart[k] + pcount[k]]``,
    rows ``(nx, ny, nz, d)``, ``n . x <= d`` inside), in their own frames, as the kernels of
    :mod:`morphogen.kernels.convex` take them."""

    vertices: np.ndarray = field(default_factory=lambda: np.zeros((1, 3)))
    vstart: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.int64))
    vcount: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.int64))
    planes: np.ndarray = field(default_factory=lambda: np.zeros((1, 4)))
    pstart: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.int64))
    pcount: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.int64))
    names: list = field(default_factory=list)

    def __post_init__(self) -> None:
        self.vertices = np.ascontiguousarray(self.vertices, dtype=float).reshape(-1, 3)
        self.planes = np.ascontiguousarray(self.planes, dtype=float).reshape(-1, 4)
        for name in ("vstart", "vcount", "pstart", "pcount"):
            setattr(self, name, np.ascontiguousarray(getattr(self, name), dtype=np.int64))
        self.names = list(self.names)

    @classmethod
    def build(cls, polyhedra: list, names=None) -> PolyhedronTable:
        """The table of polyhedra given by their vertices (their convex hulls)."""
        verts, planes, vstart, vcount, pstart, pcount = [], [], [], [], [], []
        nv = npl = 0
        for poly in polyhedra:
            v, p = hull_planes(poly)
            verts.append(v)
            planes.append(p)
            vstart.append(nv)
            vcount.append(len(v))
            pstart.append(npl)
            pcount.append(len(p))
            nv += len(v)
            npl += len(p)
        if not polyhedra:
            return cls()
        return cls(
            np.concatenate(verts),
            np.array(vstart),
            np.array(vcount),
            np.concatenate(planes),
            np.array(pstart),
            np.array(pcount),
            list(names) if names is not None else [""] * len(polyhedra),
        )

    def __len__(self) -> int:
        return len(self.names) if self.names else int(np.count_nonzero(self.pcount))

    def polyhedron(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """The vertices and planes of polyhedron ``k``."""
        v = self.vertices[self.vstart[k] : self.vstart[k] + self.vcount[k]]
        p = self.planes[self.pstart[k] : self.pstart[k] + self.pcount[k]]
        return v, p

    def kernel_args(self) -> tuple:
        return self.vertices, self.vstart, self.vcount, self.planes, self.pstart, self.pcount

    def to_dict(self) -> dict:
        return {
            "polyhedra": [
                self.polyhedron(k)[0].tolist()
                for k in range(len(self.vstart))
                if self.vcount[k] > 0
            ],
            "names": self.names,
        }

    @classmethod
    def from_dict(cls, data: dict) -> PolyhedronTable:
        polys = [np.asarray(p, dtype=float) for p in data.get("polyhedra", [])]
        return cls.build(polys, data.get("names")) if polys else cls()


def shape_volume(code: int, params, table: PolyhedronTable | None = None, poly: int = -1):
    """The volume of primitives of a shape (``params``: rows ``(a, b, c, p)``)."""
    par = np.asarray(params, dtype=float).reshape(-1, 4)
    a, b, c, p = par.T
    if code == K.SPHERE:
        return 4.0 / 3.0 * math.pi * a**3
    if code == K.ELLIPSOID:
        return 4.0 / 3.0 * math.pi * a * b * c
    if code == K.SUPERELLIPSOID:
        g = np.vectorize(math.gamma)
        return 8.0 * a * b * c * g(1.0 + 1.0 / p) ** 3 / g(1.0 + 3.0 / p)
    if code == K.BOX:
        return 8.0 * a * b * c
    if code == K.CYLINDER:
        return 2.0 * math.pi * a**2 * c
    if code == K.CAPSULE:
        return 2.0 * math.pi * a**2 * c + 4.0 / 3.0 * math.pi * a**3
    if code == K.LENS:
        radius = (a**2 + c**2) / (2.0 * c)
        return 2.0 * math.pi * c**2 * (3.0 * radius - c) / 3.0
    if table is None or poly < 0:
        raise ValueError("the volume of a polyhedron needs its table")
    v, _ = table.polyhedron(poly)
    return polyhedron_moments(v)[0] * a * b * c


def shape_area(code: int, params, table: PolyhedronTable | None = None, poly: int = -1):
    """The surface area of primitives of a shape (the superellipsoids by a quadrature; NaN for
    the polyhedra stretched by unequal factors)."""
    par = np.asarray(params, dtype=float).reshape(-1, 4)
    a, b, c, _ = par.T
    if code == K.SPHERE:
        return 4.0 * math.pi * a**2
    if code == K.ELLIPSOID:
        return ellipsoid_area(a, b, c)
    if code == K.SUPERELLIPSOID:
        return np.array([superellipsoid_area(*q) for q in par])
    if code == K.BOX:
        return 8.0 * (a * b + b * c + c * a)
    if code == K.CYLINDER:
        return 2.0 * math.pi * a**2 + 4.0 * math.pi * a * c
    if code == K.CAPSULE:
        return 4.0 * math.pi * a * c + 4.0 * math.pi * a**2
    if code == K.LENS:
        radius = (a**2 + c**2) / (2.0 * c)
        return 4.0 * math.pi * radius * c  # two caps, 2 pi R h each
    if code == K.POLYHEDRON and table is not None and poly >= 0:
        v, _ = table.polyhedron(poly)
        out = np.full(len(a), np.nan)
        same = np.isclose(a, b) & np.isclose(b, c)
        out[same] = polyhedron_moments(v)[1] * a[same] ** 2
        return out
    return np.full(len(a), np.nan)


def superellipsoid_area(a: float, b: float, c: float, p: float, n: int = 400) -> float:
    """The area of the superellipsoid ``|x/a|^p + |y/b|^p + |z/c|^p = 1`` (``p >= 2``): the
    surface of the unit one ``|u|^p + |v|^p + |w|^p = 1`` mapped by ``(a, b, c)``, in three
    patches per octant, where ``|w|``, ``|u|`` or ``|v|`` is the largest, each a graph over
    the other two of bounded slopes (``|w_u| = (u/w)^(p-1) <= 1``), by the midpoint rule on
    ``n²`` points (within 0.2 % of marching cubes)."""
    p = float(p)
    t = (np.arange(n) + 0.5) / n
    u, v = np.meshgrid(t, t, indexing="ij")
    rest = 1.0 - u**p - v**p
    w = np.where(rest > 0, np.abs(rest) ** (1.0 / p), 0.0)
    patch = (rest > 0) & (u <= w) & (v <= w)
    with np.errstate(divide="ignore", invalid="ignore"):
        wu = np.where(patch, (u / np.where(w > 0, w, 1.0)) ** (p - 1.0), 0.0)
        wv = np.where(patch, (v / np.where(w > 0, w, 1.0)) ** (p - 1.0), 0.0)
    total = 0.0
    for x, y, z in ((a, b, c), (b, c, a), (c, a, b)):  # w along z, then along x, then y
        element = np.sqrt((y * z * wu) ** 2 + (x * z * wv) ** 2 + (x * y) ** 2)
        total += float(np.sum(np.where(patch, element, 0.0))) / n**2
    return 8.0 * total


def ellipsoid_area(a, b, c) -> np.ndarray:
    """The surface area of ellipsoids of semi-axes ``a, b, c`` (Legendre's formula by the
    incomplete elliptic integrals; exact)."""
    from scipy.special import ellipeinc, ellipkinc

    abc = np.sort(
        np.stack(np.broadcast_arrays(*map(np.asarray, (a, b, c))), axis=-1).astype(float), axis=-1
    )[..., ::-1]
    a1, b1, c1 = abc[..., 0], abc[..., 1], abc[..., 2]
    out = np.empty(a1.shape)
    sphere = np.isclose(a1, c1)
    out[sphere] = 4.0 * math.pi * a1[sphere] ** 2
    rest = ~sphere
    if np.any(rest):
        A, B, C = a1[rest], b1[rest], c1[rest]
        phi = np.arccos(C / A)
        m = (A**2 * (B**2 - C**2)) / (B**2 * (A**2 - C**2))
        m = np.clip(m, 0.0, 1.0)
        s = np.sin(phi)
        out[rest] = 2.0 * math.pi * C**2 + 2.0 * math.pi * A * B / s * (
            ellipeinc(phi, m) * s**2 + (C**2 / A**2) * ellipkinc(phi, m)
        )
    return out


def bounding_radius(code: int, params, table: PolyhedronTable | None = None, poly=None):
    """The radius of the smallest sphere about its centre that holds each primitive."""
    par = np.asarray(params, dtype=float).reshape(-1, 4)
    a, b, c, _ = par.T
    if code == K.SPHERE:
        return a.copy()
    if code == K.ELLIPSOID:
        return np.maximum(a, np.maximum(b, c))
    if code in (K.SUPERELLIPSOID, K.BOX):
        return np.sqrt(a**2 + b**2 + c**2)
    if code == K.CYLINDER:
        return np.sqrt(a**2 + c**2)
    if code == K.CAPSULE:
        return a + c
    if code == K.LENS:
        return np.maximum(a, c)
    polys = np.broadcast_to(np.asarray(poly, dtype=np.int64), a.shape)
    out = np.empty(len(a))
    for i, k in enumerate(polys):
        v, _ = table.polyhedron(int(k))
        out[i] = float(np.max(np.linalg.norm(v * par[i, :3], axis=1)))
    return out


def outer_radius(code: int, params, table: PolyhedronTable | None = None, poly=None):
    """The radius ``r_out`` of each primitive such that its implicit function is at least
    ``|y| - r_out`` at the point ``y`` of its frame: its bounding radius for the shapes of an
    exact signed distance, that of the box (the cylinder of a lens) whose signed distance
    bounds the function of the others (:func:`morphogen.kernels.convex.local_function`)."""
    par = np.asarray(params, dtype=float).reshape(-1, 4)
    a, b, c, _ = par.T
    if code in (K.ELLIPSOID, K.SUPERELLIPSOID):
        return np.sqrt(a**2 + b**2 + c**2)
    if code == K.LENS:
        return np.sqrt(a**2 + c**2)
    if code != K.POLYHEDRON:
        return bounding_radius(code, params, table, poly)
    polys = np.broadcast_to(np.asarray(poly, dtype=np.int64), a.shape)
    out = np.empty(len(a))
    for i, k in enumerate(polys):
        v, _ = table.polyhedron(int(k))
        w = np.abs(v * par[i, :3]).max(axis=0)  # the far corner of the bounding box
        out[i] = float(np.linalg.norm(w))
    return out


def inner_radius(code: int, params, table: PolyhedronTable | None = None, poly=None):
    """The radius of a sphere about its centre that each primitive holds."""
    par = np.asarray(params, dtype=float).reshape(-1, 4)
    a, b, c, _ = par.T
    if code == K.SPHERE:
        return a.copy()
    if code in (K.ELLIPSOID, K.SUPERELLIPSOID, K.BOX):
        return np.minimum(a, np.minimum(b, c))
    if code in (K.CYLINDER,):
        return np.minimum(a, c)
    if code == K.CAPSULE:
        return a.copy()
    if code == K.LENS:
        return np.minimum(a, c)
    polys = np.broadcast_to(np.asarray(poly, dtype=np.int64), a.shape)
    out = np.empty(len(a))
    for i, k in enumerate(polys):
        _, planes = table.polyhedron(int(k))
        m = planes[:, :3] / par[i, :3]
        out[i] = float(np.min(planes[:, 3] / np.linalg.norm(m, axis=1)))
    return out


def random_rotations(rng: np.random.Generator, n: int) -> np.ndarray:
    """Rotation matrices uniform on SO(3) (unit quaternions uniform on the 3-sphere)."""
    q = rng.normal(size=(int(n), 4))
    q /= np.linalg.norm(q, axis=1)[:, None]
    return quaternion_matrices(q)


def quaternion_matrices(q) -> np.ndarray:
    """The rotation matrices of unit quaternions ``(w, x, y, z)``."""
    q = np.asarray(q, dtype=float).reshape(-1, 4)
    w, x, y, z = q.T
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def matrix_quaternions(R) -> np.ndarray:
    """The unit quaternions ``(w, x, y, z)`` of rotation matrices (Shepperd's method)."""
    R = np.asarray(R, dtype=float).reshape(-1, 3, 3)
    out = np.empty((len(R), 4))
    for i, m in enumerate(R):
        t = np.trace(m)
        if t > 0:
            s = 2.0 * math.sqrt(1.0 + t)
            out[i] = (
                0.25 * s,
                (m[2, 1] - m[1, 2]) / s,
                (m[0, 2] - m[2, 0]) / s,
                (m[1, 0] - m[0, 1]) / s,
            )
        else:
            k = int(np.argmax(np.diag(m)))
            j, l = (k + 1) % 3, (k + 2) % 3
            s = 2.0 * math.sqrt(max(1.0 + m[k, k] - m[j, j] - m[l, l], 1e-300))
            q = np.empty(4)
            q[0] = (m[l, j] - m[j, l]) / s
            q[1 + k] = 0.25 * s
            q[1 + j] = (m[j, k] + m[k, j]) / s
            q[1 + l] = (m[l, k] + m[k, l]) / s
            out[i] = q
    out /= np.linalg.norm(out, axis=1)[:, None]
    return out


def axes_from_directions(directions, rng: np.random.Generator | None = None) -> np.ndarray:
    """Rotations whose third axis is each of ``directions``, turned at random about it (or
    by a fixed choice of the first axis without ``rng``)."""
    d = np.asarray(directions, dtype=float).reshape(-1, 3)
    d = d / np.linalg.norm(d, axis=1)[:, None]
    helper = np.where(np.abs(d[:, [0]]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    e1 = np.cross(helper, d)
    e1 /= np.linalg.norm(e1, axis=1)[:, None]
    e2 = np.cross(d, e1)
    if rng is not None:
        t = rng.uniform(0.0, 2.0 * math.pi, len(d))[:, None]
        e1, e2 = np.cos(t) * e1 + np.sin(t) * e2, -np.sin(t) * e1 + np.cos(t) * e2
    return np.stack([e1, e2, d], axis=2)


# -- bodies -------------------------------------------------------------------------------------


@dataclass
class Bodies:
    """The bodies of a realization: their centres ``(n, 3)``, axes ``(n, 3, 3)`` (columns: the
    axes of each body in the sample) and phases; their primitives ``start[b] .. start[b] +
    count[b]``, each of a shape ``code`` with parameters ``params`` ``(a, b, c, p)``, at the
    ``offset`` of the frame of its body with the axes ``axes_in_body``, ``poly`` the index of
    its polyhedron in the ``table`` (-1 for the other shapes)."""

    centers: np.ndarray
    rotations: np.ndarray
    phases: np.ndarray
    start: np.ndarray
    count: np.ndarray
    codes: np.ndarray
    params: np.ndarray
    offsets: np.ndarray
    axes_in_body: np.ndarray
    poly: np.ndarray
    table: PolyhedronTable = field(default_factory=PolyhedronTable)

    def __post_init__(self) -> None:
        self.centers = np.ascontiguousarray(self.centers, dtype=float).reshape(-1, 3)
        n = len(self.centers)
        self.rotations = np.ascontiguousarray(self.rotations, dtype=float).reshape(n, 3, 3)
        self.phases = np.ascontiguousarray(self.phases, dtype=np.int64).reshape(n)
        self.start = np.ascontiguousarray(self.start, dtype=np.int64).reshape(n)
        self.count = np.ascontiguousarray(self.count, dtype=np.int64).reshape(n)
        self.codes = np.ascontiguousarray(self.codes, dtype=np.int64).reshape(-1)
        m = len(self.codes)
        self.params = np.ascontiguousarray(self.params, dtype=float).reshape(m, 4)
        self.offsets = np.ascontiguousarray(self.offsets, dtype=float).reshape(m, 3)
        self.axes_in_body = np.ascontiguousarray(self.axes_in_body, dtype=float).reshape(m, 3, 3)
        self.poly = np.ascontiguousarray(self.poly, dtype=np.int64).reshape(m)

    def __len__(self) -> int:
        return len(self.centers)

    @property
    def n_primitives(self) -> int:
        return len(self.codes)

    @classmethod
    def empty(cls, table: PolyhedronTable | None = None) -> Bodies:
        return cls(
            np.zeros((0, 3)),
            np.zeros((0, 3, 3)),
            np.zeros(0),
            np.zeros(0),
            np.zeros(0),
            np.zeros(0),
            np.zeros((0, 4)),
            np.zeros((0, 3)),
            np.zeros((0, 3, 3)),
            np.zeros(0),
            table or PolyhedronTable(),
        )

    @classmethod
    def single(
        cls,
        centers,
        rotations,
        phases,
        code: int,
        params,
        poly=-1,
        table: PolyhedronTable | None = None,
    ) -> Bodies:
        """Bodies of one primitive each, all of one shape (``params``: one row each)."""
        n = len(np.asarray(centers).reshape(-1, 3))
        return cls(
            centers,
            rotations,
            phases,
            np.arange(n),
            np.ones(n),
            np.full(n, int(code)),
            params,
            np.zeros((n, 3)),
            np.broadcast_to(np.eye(3), (n, 3, 3)),
            np.broadcast_to(np.asarray(poly, dtype=np.int64), (n,)),
            table or PolyhedronTable(),
        )

    @classmethod
    def clumps(
        cls,
        centers,
        rotations,
        phases,
        template: list[dict],
        table: PolyhedronTable | None = None,
        scales=None,
    ) -> Bodies:
        """Bodies that are each a clump of the same primitives (``template``: mappings of
        ``code``, ``params``, ``offset``, ``axes`` and ``poly``), each body scaled by
        ``scales`` (sizes and offsets)."""
        n = len(np.asarray(centers).reshape(-1, 3))
        k = len(template)
        sc = np.ones(n) if scales is None else np.asarray(scales, dtype=float).reshape(n)
        codes = np.tile([int(t["code"]) for t in template], n)
        params = (
            np.concatenate(
                [[np.asarray(t["params"], float) * [s, s, s, 1.0] for t in template] for s in sc]
            )
            if n
            else np.zeros((0, 4))
        )
        offsets = (
            np.concatenate(
                [[np.asarray(t.get("offset", (0, 0, 0)), float) * s for t in template] for s in sc]
            )
            if n
            else np.zeros((0, 3))
        )
        axes = np.tile(
            np.stack([np.asarray(t.get("axes", np.eye(3)), float) for t in template]), (n, 1, 1)
        )
        poly = np.tile([int(t.get("poly", -1)) for t in template], n)
        return cls(
            centers,
            rotations,
            phases,
            np.arange(n) * k,
            np.full(n, k),
            codes,
            params,
            offsets,
            axes,
            poly,
            table or PolyhedronTable(),
        )

    def subset(self, mask) -> Bodies:
        idx = (
            np.flatnonzero(np.asarray(mask, dtype=bool))
            if np.asarray(mask).dtype == bool
            else np.asarray(mask, dtype=np.int64)
        )
        prims = [np.arange(self.start[b], self.start[b] + self.count[b]) for b in idx]
        p = np.concatenate(prims) if prims else np.zeros(0, dtype=np.int64)
        counts = self.count[idx]
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]]) if len(idx) else np.zeros(0)
        return Bodies(
            self.centers[idx],
            self.rotations[idx],
            self.phases[idx],
            starts,
            counts,
            self.codes[p],
            self.params[p],
            self.offsets[p],
            self.axes_in_body[p],
            self.poly[p],
            self.table,
        )

    @staticmethod
    def concatenate(items: list[Bodies]) -> Bodies:
        """Bodies of several sets (sharing one polyhedron table, that of the first)."""
        items = [b for b in items if b is not None]
        if not items:
            return Bodies.empty()
        offsets = np.concatenate([[0], np.cumsum([b.n_primitives for b in items])[:-1]])
        return Bodies(
            np.concatenate([b.centers for b in items]),
            np.concatenate([b.rotations for b in items]),
            np.concatenate([b.phases for b in items]),
            np.concatenate([b.start + o for b, o in zip(items, offsets, strict=True)]),
            np.concatenate([b.count for b in items]),
            np.concatenate([b.codes for b in items]),
            np.concatenate([b.params for b in items]),
            np.concatenate([b.offsets for b in items]),
            np.concatenate([b.axes_in_body for b in items]),
            np.concatenate([b.poly for b in items]),
            items[0].table,
        )

    # -- sizes ------------------------------------------------------------------------------

    def primitive_radii(self) -> np.ndarray:
        """The bounding radius of each primitive about its own centre."""
        out = np.zeros(self.n_primitives)
        for code in np.unique(self.codes):
            m = self.codes == code
            out[m] = bounding_radius(int(code), self.params[m], self.table, self.poly[m])
        return out

    def inner_radii(self) -> np.ndarray:
        """The radius of a sphere about its own centre that each primitive holds."""
        out = np.zeros(self.n_primitives)
        for code in np.unique(self.codes):
            m = self.codes == code
            out[m] = inner_radius(int(code), self.params[m], self.table, self.poly[m])
        return out

    def outer_radii(self) -> np.ndarray:
        """The outer radius of each primitive (:func:`outer_radius`)."""
        out = np.zeros(self.n_primitives)
        for code in np.unique(self.codes):
            m = self.codes == code
            out[m] = outer_radius(int(code), self.params[m], self.table, self.poly[m])
        return out

    def body_radii(self) -> np.ndarray:
        """The bounding radius of each body about its centre."""
        r = self.primitive_radii() + np.linalg.norm(self.offsets, axis=1)
        out = np.zeros(len(self))
        if self.n_primitives:
            owner = np.repeat(np.arange(len(self)), self.count)
            np.maximum.at(out, owner, r)
        return out

    def primitive_volumes(self) -> np.ndarray:
        out = np.zeros(self.n_primitives)
        for code in np.unique(self.codes):
            m = np.flatnonzero(self.codes == code)
            if code == K.POLYHEDRON:
                for i in m:
                    out[i] = shape_volume(int(code), self.params[i], self.table, int(self.poly[i]))[
                        0
                    ]
            else:
                out[m] = shape_volume(int(code), self.params[m])
        return out

    def volumes(self) -> np.ndarray:
        """The volume of each body: the sum over its primitives (exact for bodies of one
        primitive; the clumps whose primitives overlap set their own, ``metadata``)."""
        out = np.zeros(len(self))
        if self.n_primitives:
            owner = np.repeat(np.arange(len(self)), self.count)
            np.add.at(out, owner, self.primitive_volumes())
        return out

    def world_primitives(self) -> tuple[np.ndarray, np.ndarray]:
        """The centres and axes of the primitives in the sample."""
        owner = np.repeat(np.arange(len(self)), self.count)
        R = self.rotations[owner]
        c = self.centers[owner] + np.einsum("nij,nj->ni", R, self.offsets)
        return c, np.einsum("nij,njk->nik", R, self.axes_in_body)

    def raster_args(self) -> tuple:
        """``start, count, offsets, axes, codes, params, poly, radii`` for the kernels that
        rasterize the bodies."""
        return (
            self.start,
            self.count,
            self.offsets,
            self.axes_in_body,
            self.codes,
            self.params,
            self.poly,
            self.primitive_radii(),
        )

    def kernel_args(self) -> tuple:
        """``start, count, offsets, axes, codes, params, poly, radii, inner radii`` for the
        kernels that test their overlaps."""
        return (*self.raster_args(), self.inner_radii())

    def translated(self, shift) -> Bodies:
        out = Bodies(
            self.centers + np.asarray(shift, dtype=float),
            self.rotations,
            self.phases,
            self.start,
            self.count,
            self.codes,
            self.params,
            self.offsets,
            self.axes_in_body,
            self.poly,
            self.table,
        )
        return out

    def to_dict(self) -> dict:
        return {
            "centers": self.centers.tolist(),
            "rotations": self.rotations.tolist(),
            "phases": self.phases.tolist(),
            "start": self.start.tolist(),
            "count": self.count.tolist(),
            "codes": self.codes.tolist(),
            "params": self.params.tolist(),
            "offsets": self.offsets.tolist(),
            "axes_in_body": self.axes_in_body.tolist(),
            "poly": self.poly.tolist(),
            "table": self.table.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> Bodies:
        return cls(
            *(
                np.asarray(data[k])
                for k in (
                    "centers",
                    "rotations",
                    "phases",
                    "start",
                    "count",
                    "codes",
                    "params",
                    "offsets",
                    "axes_in_body",
                    "poly",
                )
            ),
            PolyhedronTable.from_dict(data.get("table", {})),
        )


# -- shapes of particles ------------------------------------------------------------------------

#: The shapes of particles by name (:func:`shape_spec`)
PARTICLE_SHAPES = (
    "sphere",
    "spheroid",
    "ellipsoid",
    "cuboid",
    "cube",
    "plate",
    "rod",
    "needle",
    "lens",
    *POLYHEDRA,
)


@dataclass(frozen=True)
class ShapeSpec:
    """A shape of particles at the unit scale: its primitive (``code``), its parameters
    ``(a, b, c, p)`` and polyhedron (a name of :data:`POLYHEDRA`, or None). A particle of
    equivalent diameter ``d`` has the parameters ``(s a, s b, s c, p)``, ``s`` from
    :meth:`scale`."""

    name: str
    code: int
    base: tuple
    polyhedron: str | None = None

    def unit_volume(self) -> float:
        if self.polyhedron is not None:
            vol = polyhedron_moments(POLYHEDRA[self.polyhedron])[0]
            return float(vol * self.base[0] * self.base[1] * self.base[2])
        return float(shape_volume(self.code, self.base)[0])

    def scale(self, diameters) -> np.ndarray:
        """The scales ``s`` of particles of equivalent diameters ``d``: ``s³ V₁ = π d³ / 6``."""
        d = np.asarray(diameters, dtype=float)
        return np.cbrt(math.pi * d**3 / (6.0 * self.unit_volume()))

    def params(self, diameters) -> np.ndarray:
        s = self.scale(diameters)
        base = np.asarray(self.base, dtype=float)
        out = np.empty((len(s), 4))
        out[:, :3] = s[:, None] * base[:3]
        out[:, 3] = base[3]
        return out

    def bounding_radius(self, diameters) -> np.ndarray:
        """The radii of the smallest spheres about their centres that hold particles of
        equivalent diameters ``d``."""
        params = self.params(np.atleast_1d(np.asarray(diameters, dtype=float)))
        if self.polyhedron is not None:
            v = POLYHEDRA[self.polyhedron]
            return np.array([float(np.max(np.linalg.norm(v * q[:3], axis=1))) for q in params])
        return bounding_radius(self.code, params)

    def unit_area(self) -> float:
        """The surface area at the unit scale (NaN without a closed form)."""
        if self.polyhedron is not None:
            v = POLYHEDRA[self.polyhedron] * np.asarray(self.base[:3])
            return polyhedron_moments(v)[1]
        return float(shape_area(self.code, self.base)[0])

    def unit_width(self) -> float:
        """The mean width (mean caliper diameter) at the unit scale: twice the mean of the
        support function over the sphere of directions (a spherical design of 5810 points:
        exact for polyhedra to round-off, within 1e-4 for the smooth shapes)."""
        dirs = _sphere_points()
        if self.polyhedron is not None:
            v = POLYHEDRA[self.polyhedron] * np.asarray(self.base[:3])
            return float(2.0 * np.mean(np.max(dirs @ v.T, axis=1)))
        table = PolyhedronTable()
        out = np.empty(len(dirs))
        a, b, c, p = (float(x) for x in self.base)
        for i, u in enumerate(dirs):
            sx, sy, sz = K.local_support(
                self.code, a, b, c, p, 0, u[0], u[1], u[2], *table.kernel_args()[:3]
            )
            out[i] = u[0] * sx + u[1] * sy + u[2] * sz
        return float(2.0 * out.mean())


def _sphere_points(n: int = 5810) -> np.ndarray:
    """Nearly uniform points of the unit sphere (a Fibonacci lattice)."""
    k = np.arange(n) + 0.5
    z = 1.0 - 2.0 * k / n
    r = np.sqrt(1.0 - z * z)
    t = math.pi * (1.0 + math.sqrt(5.0)) * k
    return np.stack([r * np.cos(t), r * np.sin(t), z], axis=1)


def shape_spec(
    name: str, *, aspect_ratio: float | None = None, axes=None, exponent: float = math.inf
) -> ShapeSpec:
    """The shape of particles by its name (:data:`PARTICLE_SHAPES`) and proportions: the
    ``aspect_ratio`` of its extent along its third axis over its extent across (a spheroid
    ``c/a``; a cuboid of square section ``c/a``; a ``plate`` (a disc, a cylinder), a ``rod``
    (a cylinder) and a ``lens`` their thickness or length over their diameter; a ``needle``
    (a capsule) its whole length over its diameter), or its relative semi-axes ``axes``
    (ellipsoids, cuboids, polyhedra stretched along their axes); the ``exponent`` of the
    rounded cuboids (superellipsoids; ``inf``: sharp boxes)."""
    name = str(name)
    if name not in PARTICLE_SHAPES:
        raise ValueError(f"shape: one of {', '.join(PARTICLE_SHAPES)}, got {name!r}")
    ar = None if aspect_ratio is None else float(aspect_ratio)
    if ar is not None and not ar > 0:
        raise ValueError(f"aspect_ratio: a positive number, got {aspect_ratio!r}")
    ax = None
    if axes is not None:
        ax = np.asarray(axes, dtype=float).reshape(-1)
        if ax.shape != (3,) or np.any(ax <= 0):
            raise ValueError(f"axes: three positive relative semi-axes, got {axes!r}")
    stretch = tuple(ax) if ax is not None else (1.0, 1.0, ar if ar is not None else 1.0)
    if name == "sphere":
        return ShapeSpec(name, K.SPHERE, (1.0, 1.0, 1.0, 0.0))
    if name in ("spheroid", "ellipsoid"):
        return ShapeSpec(name, K.ELLIPSOID, (*stretch, 0.0))
    if name in ("cuboid", "cube"):
        if name == "cube":
            stretch = (1.0, 1.0, 1.0)
        p = float(exponent)
        if not p >= 2.0:
            raise ValueError(f"exponent: 2 or more (a rounded cuboid), got {exponent!r}")
        if math.isinf(p):
            return ShapeSpec(name, K.BOX, (*stretch, 0.0))
        return ShapeSpec(name, K.SUPERELLIPSOID, (*stretch, p))
    if name in ("plate", "rod"):
        default = 0.1 if name == "plate" else 5.0
        return ShapeSpec(name, K.CYLINDER, (1.0, 1.0, ar if ar is not None else default, 0.0))
    if name == "needle":
        r = ar if ar is not None else 8.0
        if not r > 1.0:
            raise ValueError("needle: an aspect ratio above 1 (its length over its diameter)")
        return ShapeSpec(name, K.CAPSULE, (1.0, 1.0, r - 1.0, 0.0))
    if name == "lens":
        r = ar if ar is not None else 0.25
        if not r < 1.0:
            raise ValueError("lens: an aspect ratio below 1 (its thickness over its diameter)")
        return ShapeSpec(name, K.LENS, (1.0, 1.0, r, 0.0))
    return ShapeSpec(name, K.POLYHEDRON, (*stretch, 0.0), name)


def family_directions(family: str) -> np.ndarray:
    """The unit directions of a family of planes or directions of a cubic crystal (``"{111}"``,
    ``"<100>"``, ``"{112}"``...), one of each pair of opposite ones: the normals of the
    variants of a habit plane, the axes of the variants of needles (3 for {100}, 6 for {110},
    4 for {111}, 12 for {112})."""
    text = str(family).strip()
    if len(text) < 3 or text[0] not in "{<" or text[-1] not in "}>":
        raise ValueError(f"family: '{{hkl}}' or '<uvw>' of a cubic crystal, got {family!r}")
    body = text[1:-1].replace(",", " ").split()
    digits = (
        [int(x) for x in body]
        if len(body) == 3
        else [int(c) for c in body[0]]
        if len(body) == 1 and body[0].isdigit() and len(body[0]) == 3
        else None
    )
    if digits is None or not any(digits):
        raise ValueError(f"family: three indices, e.g. {{111}} or <1 1 0>, got {family!r}")
    out: list[np.ndarray] = []
    for v in _all_permutations([tuple(abs(x) for x in digits)]):
        u = np.asarray(v, dtype=float)
        u /= np.linalg.norm(u)
        if not any(np.allclose(u, w) or np.allclose(u, -w) for w in out):
            out.append(u)
    return np.asarray(out)


def variant_frames(family: str) -> np.ndarray:
    """The frames (columns: their axes, in the axes of the crystal) of the variants of a
    family: the third axis along the direction of the variant, the first along a direction
    of the crystal in its plane (the first of the cube axes or of the <110> that lies in it)."""
    frames = []
    candidates = [np.eye(3)[k] for k in range(3)] + [
        np.asarray(v, dtype=float) / math.sqrt(2.0) for v in _all_permutations([(1, 1, 0)])
    ]
    for d in family_directions(family):
        e1 = next(c for c in candidates if abs(c @ d) < 1e-9)
        e2 = np.cross(d, e1)
        frames.append(np.stack([e1, e2, d], axis=1))
    return np.asarray(frames)


def small_rotations(rng, n: int, spread: float) -> np.ndarray:
    """Rotations by angles of a normal law of standard deviation ``spread`` (degrees) about
    uniformly random axes (the identity for no spread)."""
    if not spread > 0:
        return np.broadcast_to(np.eye(3), (int(n), 3, 3)).copy()
    axis = rng.normal(size=(int(n), 3))
    axis /= np.linalg.norm(axis, axis=1)[:, None]
    angle = np.radians(rng.normal(0.0, float(spread), int(n)))
    half = 0.5 * angle
    q = np.concatenate([np.cos(half)[:, None], np.sin(half)[:, None] * axis], axis=1)
    return quaternion_matrices(q)


# -- placement ----------------------------------------------------------------------------------


def _cells(box, reach: float, periodic: bool):
    box = np.asarray(box, dtype=float)
    nc = np.maximum(1, np.floor(box / max(reach, 1e-300))).astype(np.int64)
    while np.prod(nc) > 2**22:
        nc = np.maximum(1, nc // 2)
    return nc, box / nc


def random_addition(
    bodies: Bodies,
    box,
    *,
    periodic: bool,
    gap: float,
    rng,
    max_attempts: int,
    order=None,
    batch: int = 4096,
    candidates=None,
    per_body: int | None = None,
) -> np.ndarray:
    """Centres (in ``[0, box)``) of the bodies placed one after another (in ``order``, by
    default the largest first) where they come no closer than ``gap`` to those placed
    (random sequential addition), their axes fixed. The trial centres are uniform in the
    box, or drawn by ``candidates(rng, body, k)`` (``k`` trials for the body of that index:
    clusters, rows, bands). Raises ``RuntimeError`` when they cannot all be placed within
    ``max_attempts`` trials, or one of them within ``per_body`` trials (jamming)."""
    n = len(bodies)
    box = np.asarray(box, dtype=float)
    if n == 0:
        return np.zeros((0, 3))
    brad = bodies.body_radii()
    order = np.argsort(-brad, kind="stable") if order is None else np.asarray(order)
    sub = bodies.subset(order)
    rad = brad[order]
    reach = 2.0 * float(rad.max()) + float(gap)
    if periodic and np.any(box < 2.0 * reach):
        raise ValueError(
            "the particles are too large for the periodic box (each side must "
            "span twice the largest distance of interaction)"
        )
    nc, h = _cells(box, reach, periodic)
    head = np.full(int(np.prod(nc)), -1, dtype=np.int64)
    nxt = np.full(n, -1, dtype=np.int64)
    pos = np.zeros((n, 3))
    placed = attempts = since = 0
    args = sub.kernel_args()
    targs = sub.table.kernel_args()[:3]
    ones = np.ones(n)
    while placed < n:
        if attempts >= max_attempts or (per_body is not None and since >= per_body):
            raise RuntimeError(
                f"random sequential addition jammed after {placed} of {n} particles "
                f"({attempts} trials); lower the volume fraction or the gap"
            )
        if candidates is None:
            k = min(batch, max_attempts - attempts)
            cand = rng.random((k, 3)) * box
            stop = n
        else:  # trials of one body at a time
            k = min(64, max_attempts - attempts)
            cand = np.asarray(candidates(rng, int(order[placed]), k), dtype=float).reshape(-1, 3)
            cand = np.mod(cand, box) if periodic else np.clip(cand, 0.0, np.nextafter(box, 0))
            stop = placed + 1
        before = placed
        placed, used = K.rsa_bodies(
            sub.rotations,
            ones,
            rad,
            *args,
            box,
            bool(periodic),
            np.zeros(3),
            h,
            nc,
            float(gap),
            np.ascontiguousarray(cand),
            pos,
            placed,
            stop,
            head,
            nxt,
            *targs,
        )
        attempts += used
        since = 0 if placed > before else since + used
    out = np.empty((n, 3))
    out[order] = pos
    return out


def sequential_absorption(
    bodies: Bodies,
    box,
    *,
    periodic: bool,
    gap: float,
    rng,
    max_attempts: int,
    step: float = 0.25,
    batch: int = 1024,
    turn: bool = True,
    order=None,
) -> tuple:
    """Centres (in ``[0, box)``) of the bodies placed one after another (in ``order``, by default
    the largest first), by the sequential absorption of Jeulin (2021, §7.7; Escoda et al. 2015):
    each one set at a uniform point and moved along a uniform direction, towards the first body
    it meets when it is free there (the attraction), away until it is free when it overlaps one
    (the repulsion), by steps of ``step`` times its bounding radius and a quarter of the largest
    one (the last step halved ten times), up to twice the sum of the two, so that it comes to
    rest in contact (at ``gap``) (:func:`morphogen.kernels.convex.absorb_bodies`); each trial
    with axes of its own, uniform (``turn``; otherwise the bodies' axes kept), so that an
    elongated body finds room. Returns the centres and the axes. Denser than random addition:
    the bodies touch. Raises ``RuntimeError`` when they cannot all be placed within
    ``max_attempts`` trials."""
    n = len(bodies)
    box = np.asarray(box, dtype=float)
    if n == 0:
        return np.zeros((0, 3)), np.zeros((0, 3, 3))
    brad = bodies.body_radii()
    order = np.argsort(-brad, kind="stable") if order is None else np.asarray(order)
    sub = bodies.subset(order)
    rad = brad[order]
    reach = 2.0 * float(rad.max()) + float(gap)
    if periodic and np.any(box < 2.0 * reach):
        raise ValueError(
            "the particles are too large for the periodic box (each side must "
            "span twice the largest distance of interaction)"
        )
    nc, h = _cells(box, reach, periodic)
    head = np.full(int(np.prod(nc)), -1, dtype=np.int64)
    nxt = np.full(n, -1, dtype=np.int64)
    pos = np.zeros((n, 3))
    lengths = np.maximum(float(step) * (rad + 0.25 * float(rad.max())), 1e-9)
    travel = 2.0 * (rad + float(rad.max())) + float(gap)
    placed = attempts = 0
    args = sub.kernel_args()
    targs = sub.table.kernel_args()[:3]
    ones = np.ones(n)
    rot = np.ascontiguousarray(sub.rotations, dtype=float).copy()
    while placed < n:
        if attempts >= max_attempts:
            raise RuntimeError(
                f"sequential absorption jammed after {placed} of {n} particles "
                f"({attempts} trials); lower the volume fraction or the gap"
            )
        k = min(batch, max_attempts - attempts)
        cand = rng.random((k, 3)) * box
        u = rng.normal(size=(k, 3))
        u /= np.linalg.norm(u, axis=1)[:, None]
        turns = np.ascontiguousarray(quaternion_matrices(_unit_quaternions(rng, k if turn else 1)))
        placed, used = K.absorb_bodies(
            rot, ones, rad, *args, box, bool(periodic), np.zeros(3), h, nc,
            float(gap), np.ascontiguousarray(cand), np.ascontiguousarray(u), turns, bool(turn),
            lengths, travel, pos, placed, n, head, nxt, *targs,
        )  # fmt: skip
        attempts += used
    out = np.empty((n, 3))
    out[order] = pos
    axes = np.empty((n, 3, 3))
    axes[order] = rot
    return out, axes


def _unit_quaternions(rng, k: int) -> np.ndarray:
    """``k`` rotations uniform on SO(3), as unit quaternions."""
    q = rng.normal(size=(k, 4))
    return q / np.linalg.norm(q, axis=1)[:, None]


def pack(
    bodies: Bodies,
    box,
    *,
    rng,
    sweeps: int,
    start_fraction: float = 0.25,
    patience: int = 200,
    axes=(True, True, True),
    growth: float = 0.1,
    turn: float = 0.2,
) -> tuple:
    """Hard-particle Monte Carlo packing of bodies in a periodic box ``[0, box)`` by their
    growth (:func:`morphogen.kernels.convex.grow_bodies`): placed at random at the scale that
    fills ``start_fraction`` of the box (or their own when they fill less), then moved,
    turned (by up to ``turn`` radians at first; none: their axes kept) and grown towards
    their sizes. Returns their centres, axes, scales (1 for the
    bodies that reached their sizes; fewer when the packing jammed first) and the sweeps
    run."""
    n = len(bodies)
    box = np.asarray(box, dtype=float)
    if n == 0:
        return np.zeros((0, 3)), np.zeros((0, 3, 3)), np.zeros(0), 0
    fraction = float(bodies.volumes().sum() / np.prod(box))
    s0 = min(1.0, (start_fraction / fraction) ** (1.0 / 3.0)) if fraction > 0 else 1.0
    small = Bodies(
        bodies.centers,
        bodies.rotations,
        bodies.phases,
        bodies.start,
        bodies.count,
        bodies.codes,
        bodies.params * [s0, s0, s0, 1.0],
        bodies.offsets * s0,
        bodies.axes_in_body,
        bodies.poly,
        bodies.table,
    )
    pos = random_addition(
        small, box, periodic=True, gap=0.0, rng=rng, max_attempts=10_000 * max(n, 1)
    )
    quat = matrix_quaternions(bodies.rotations)
    scale = np.full(n, s0)
    brad = bodies.body_radii()
    if np.any(box < 4.5 * float(brad.max())):
        raise ValueError(
            "the particles are too large for the periodic box (each side must "
            "span 4.5 bounding radii)"
        )
    step = 0.2 * float(np.mean(brad))
    seed = int(rng.integers(0, 2**31 - 1))
    done = K.grow_bodies(
        pos,
        quat,
        scale,
        brad,
        *bodies.kernel_args(),
        box,
        np.asarray(axes, dtype=np.bool_),
        int(sweeps),
        step,
        float(turn),
        float(growth),
        int(patience),
        seed,
        *bodies.table.kernel_args()[:3],
    )
    return pos, quaternion_matrices(quat), scale, int(done)


def compress(
    bodies: Bodies,
    box,
    target_box,
    *,
    axes=(True, True, True),
    rng,
    sweeps: int,
    min_squeeze: float = 1e-6,
    patience: int = 200,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Hard-particle Monte Carlo compression of bodies in a periodic box from ``box`` to
    ``target_box`` along ``axes`` (:func:`morphogen.kernels.convex.compress_bodies`): their
    centres, axes, the box reached (larger than the target when the bodies jammed first) and
    the sweeps run."""
    pos = np.ascontiguousarray(bodies.centers, dtype=float).copy()
    quat = matrix_quaternions(bodies.rotations)
    box = np.asarray(box, dtype=float).copy()
    brad = bodies.body_radii()
    step = 0.2 * float(np.mean(brad)) if len(brad) else 0.0
    seed = int(rng.integers(0, 2**31 - 1))
    done = K.compress_bodies(
        pos,
        quat,
        brad,
        *bodies.kernel_args(),
        box,
        np.asarray(axes, dtype=np.bool_),
        np.asarray(target_box, float),
        int(sweeps),
        step,
        0.2,
        0.01,
        float(min_squeeze),
        int(patience),
        seed,
        *bodies.table.kernel_args()[:3],
    )
    return pos, quaternion_matrices(quat), box, int(done)


def overlapping(bodies: Bodies, box, periodic: bool, gap: float = 0.0) -> bool:
    """Whether two bodies come closer than ``gap`` (in a box ``[0, box)``)."""
    n = len(bodies)
    if n < 2:
        return False
    brad = bodies.body_radii()
    box = np.asarray(box, dtype=float)
    nc, h = _cells(box, 2.0 * float(brad.max()) + gap, periodic)
    head = np.full(int(np.prod(nc)), -1, dtype=np.int64)
    nxt = np.full(n, -1, dtype=np.int64)
    pos = np.mod(bodies.centers, box) if periodic else bodies.centers
    K._build_cells(pos, n, np.zeros(3), h, nc, bool(periodic), head, nxt)
    return bool(
        K.any_overlap(
            pos,
            bodies.rotations,
            np.ones(n),
            brad,
            *bodies.kernel_args(),
            box,
            bool(periodic),
            np.zeros(3),
            h,
            nc,
            head,
            nxt,
            float(gap),
            *bodies.table.kernel_args()[:3],
        )
    )


# -- the structure ------------------------------------------------------------------------------


@register_kind
class ParticleStructure(Microstructure):
    """Bodies of convex primitives (see the module) in a matrix: phase ``matrix_phase``
    outside them. The labels are the bodies, then the matrix; ``orientations`` the crystal
    orientations of the labels (Bunge angles, degrees): ``crystals`` of the bodies if given,
    else the axes of their shapes, and ``matrix_orientation`` for the matrix. In a periodic
    domain the bodies are stored once (their centres in the box) and their images come back
    through the faces; in a box that is not periodic, the bodies whose bounding spheres meet
    it."""

    kind = "particles"
    has_labels = True
    lipschitz = 1.0

    def __init__(
        self,
        domain: Domain,
        bodies: Bodies,
        matrix_phase: int = 0,
        matrix_orientation=None,
        crystals=None,
        **kwargs,
    ) -> None:
        super().__init__(domain, **kwargs)
        self.bodies = bodies
        self.matrix_phase = int(matrix_phase)
        self.matrix_orientation = (
            None
            if matrix_orientation is None
            else np.asarray(matrix_orientation, dtype=float).reshape(3)
        )
        self.crystals = None if crystals is None else np.asarray(crystals, float).reshape(-1, 3)
        self._radii = None

    # -- tables ---------------------------------------------------------------------------

    @property
    def n_bodies(self) -> int:
        return len(self.bodies)

    @property
    def cell_phases(self) -> np.ndarray:
        """The phase of each label: the bodies, then the matrix."""
        return np.concatenate([self.bodies.phases, [self.matrix_phase]]).astype(np.uint8)

    @property
    def orientations(self) -> np.ndarray:
        """The crystal orientation of each label (Bunge angles, degrees): the bodies (their
        crystals, or the axes of their shapes: ``crystal = Rᵀ sample``), then the matrix."""
        if self.crystals is not None:
            bodies = self.crystals
        elif len(self.bodies):
            bodies = matrix_to_euler(np.transpose(self.bodies.rotations, (0, 2, 1)))
        else:
            bodies = np.zeros((0, 3))
        matrix = np.zeros(3) if self.matrix_orientation is None else self.matrix_orientation
        return np.concatenate([bodies, matrix[None, :]])

    def implicit_phases(self) -> list[int]:
        return sorted({int(p) for p in self.bodies.phases} | {self.matrix_phase})

    def _body_radii(self) -> np.ndarray:
        if self._radii is None:
            self._radii = self.bodies.body_radii()
        return self._radii

    # -- grids ----------------------------------------------------------------------------

    def _kernel_grid(self, grid: Grid) -> tuple:
        return (
            np.asarray(grid.origin, dtype=float),
            np.asarray(grid.spacing, dtype=float),
            np.asarray(grid.shape, dtype=np.int64),
            np.asarray(self.domain.lengths, dtype=float),
            bool(self.domain.periodic),
        )

    def labels(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """Image of the labels: the body holding the centre of each voxel, the matrix
        (``n_bodies``) elsewhere."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        out = np.full(grid.shape, self.n_bodies, dtype=np.int32)
        b = self.bodies
        if len(b):
            K.rasterize(
                b.centers,
                b.rotations,
                *b.raster_args(),
                *self._kernel_grid(grid),
                out,
                *b.table.kernel_args(),
            )
        return VoxelImage.from_grid(out, grid, name="cell", metadata=self.image_metadata())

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

    def _grid_functions(self, grid: Grid, band: float) -> dict[int, np.ndarray]:
        phases = self.implicit_phases()
        bphases = sorted({int(p) for p in self.bodies.phases})
        index = {p: k for k, p in enumerate(bphases)}
        out = np.full((len(bphases) + 1, *grid.shape), band, dtype=float)
        b = self.bodies
        if len(b):
            K.function_grid(
                b.centers,
                b.rotations,
                np.array([index[int(p)] for p in b.phases], dtype=np.int64),
                *b.kernel_args(),
                b.outer_radii(),
                *self._kernel_grid(grid),
                float(band),
                out,
                *b.table.kernel_args(),
            )
        result = {}
        for p in phases:
            f = out[index[p]] if p in index else np.full(grid.shape, band)
            if p == self.matrix_phase:
                f = np.minimum(f, -out[-1]) if p in index else -out[-1]
            result[p] = np.clip(f, -band, band).astype(np.float32)
        return result

    def phase_level_set(
        self, phase: int, shape=None, *, voxel_size=None, grid: Grid | None = None
    ) -> VoxelImage:
        """The implicit function of a phase at the voxel centres (see the module), clipped
        to a band of four voxels."""
        from morphogen.models.implicit import band_of

        phase = int(phase)
        if phase not in self.implicit_phases():
            raise ValueError(
                f"phase {phase}: the phases of this structure are {self.implicit_phases()}"
            )
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        data = self._grid_functions(grid, band_of(grid))[phase]
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        if 1 not in self.implicit_phases():
            return super().level_set(shape, voxel_size=voxel_size, grid=grid)
        return self.phase_level_set(1, shape, voxel_size=voxel_size, grid=grid)

    # -- points ---------------------------------------------------------------------------

    def _primitives(self):
        """The world centres, axes, bodies and radii (bounding, inner, outer) of the
        primitives."""
        if getattr(self, "_prims", None) is None:
            b = self.bodies
            centres, axes = (
                b.world_primitives() if b.n_primitives else (np.zeros((0, 3)), np.zeros((0, 3, 3)))
            )
            owner = np.repeat(np.arange(len(b)), b.count)
            self._prims = (
                np.ascontiguousarray(centres),
                np.ascontiguousarray(axes),
                owner,
                b.primitive_radii(),
                b.inner_radii(),
                b.outer_radii(),
            )
        return self._prims

    def _candidates(self, pts: np.ndarray, reach: float):
        """The primitives whose functions may fall below ``reach`` at each point (CSR): within
        ``min(r (1 + reach / r_in), r_out + reach)`` of their centres (see
        :func:`morphogen.kernels.convex.function_grid`), with the periodic shifts that bring
        them nearest."""
        n = len(pts)
        centres, _, _, prad, pin, pout = self._primitives()
        if not len(centres):
            return np.zeros(n + 1, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros((0, 3))
        radii = np.minimum(prad * (1.0 + float(reach) / pin), pout + float(reach))
        rmax = float(radii.max())
        periodic = bool(self.domain.periodic)
        lower = np.asarray(self.domain.lower, dtype=float)
        lengths = np.asarray(self.domain.lengths, dtype=float)
        if periodic:
            c = np.mod(centres - lower, lengths)
            q = np.mod(pts - lower, lengths)
            c[c >= lengths] = 0.0
            q[q >= lengths] = 0.0
            if rmax >= 0.5 * float(lengths.min()):  # long primitives: every image of each
                return self._all_images(pts, radii)
            tree = cKDTree(c, boxsize=lengths)
        else:
            q = pts
            tree = cKDTree(centres)
        lists = tree.query_ball_point(q, rmax, return_sorted=False)
        counts = np.fromiter((len(x) for x in lists), dtype=np.int64, count=n)
        prim = (
            np.fromiter(
                itertools.chain.from_iterable(lists), dtype=np.int64, count=int(counts.sum())
            )
            if counts.sum()
            else np.zeros(0, dtype=np.int64)
        )
        owner = np.repeat(np.arange(n), counts)
        shift = self._shift_of(centres[prim], pts[owner]) if len(prim) else np.zeros((0, 3))
        keep = (
            np.linalg.norm(shift + centres[prim] - pts[owner], axis=1) <= radii[prim]
            if len(prim)
            else np.zeros(0, dtype=bool)
        )
        prim, owner, shift = prim[keep], owner[keep], shift[keep]
        counts = np.bincount(owner, minlength=n)
        ptr = np.concatenate([[0], np.cumsum(counts)])
        return ptr, prim, np.ascontiguousarray(shift)

    def _all_images(self, pts, radii):
        """The candidates of primitives as long as half the box: each of their periodic
        images that comes within their radius of the point (a tree of the images of the
        primitives over the shifts that can bring them within reach of the box)."""
        centres = self._primitives()[0]
        lengths = np.asarray(self.domain.lengths, dtype=float)
        lower = np.asarray(self.domain.lower, dtype=float)
        rmax = float(radii.max())
        # images within rmax of the box, for points within rmax of it
        span = np.maximum(np.max(np.abs(pts - lower - 0.5 * lengths), axis=0), 0.5 * lengths)
        m = np.ceil((span + 0.5 * lengths + rmax) / lengths).astype(int)
        shifts = (
            np.stack(
                np.meshgrid(*[np.arange(-k, k + 1) for k in m], indexing="ij"), axis=-1
            ).reshape(-1, 3)
            * lengths
        )
        n_p = len(centres)
        images = (centres[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
        tree = cKDTree(images)
        lists = tree.query_ball_point(pts, rmax, return_sorted=False)
        counts = np.fromiter((len(x) for x in lists), dtype=np.int64, count=len(pts))
        total = int(counts.sum())
        image = (
            np.fromiter(itertools.chain.from_iterable(lists), dtype=np.int64, count=total)
            if total
            else np.zeros(0, dtype=np.int64)
        )
        owner = np.repeat(np.arange(len(pts)), counts)
        prim = image % n_p
        shift = shifts[image // n_p]
        keep = np.linalg.norm(images[image] - pts[owner], axis=1) <= radii[prim]
        prim, owner, shift = prim[keep], owner[keep], shift[keep]
        counts = np.bincount(owner, minlength=len(pts))
        return (
            np.concatenate([[0], np.cumsum(counts)]),
            prim.astype(np.int64),
            np.ascontiguousarray(shift),
        )

    def _shift_of(self, centres, points) -> np.ndarray:
        if not self.domain.periodic:
            return np.zeros_like(centres)
        lengths = np.asarray(self.domain.lengths, dtype=float)
        return -lengths * np.round((centres - points) / lengths)

    def _point_values(self, points, reach: float):
        pts = np.ascontiguousarray(np.asarray(points, dtype=float).reshape(-1, 3))
        b = self.bodies
        bphases = sorted({int(p) for p in b.phases})
        index = {p: k for k, p in enumerate(bphases)}
        out = np.full((len(pts), len(bphases) + 1), np.inf)
        ptr, prim, shift = self._candidates(pts, reach)
        holder = np.full(len(pts), -1, dtype=np.int64)
        if len(prim):
            centres, axes, owner, _, _, _ = self._primitives()
            holder = K.functions_at_primitives(
                pts,
                ptr,
                prim,
                shift,
                centres,
                axes,
                owner,
                np.array([index[int(p)] for p in b.phases], dtype=np.int64),
                b.codes,
                b.params,
                b.poly,
                out,
                *b.table.kernel_args(),
            )
        return out, index, holder

    def label_of(self, points) -> np.ndarray:
        """The label at points: the body that holds each, the matrix (``n_bodies``) else."""
        _, _, holder = self._point_values(points, 0.0)
        return np.where(holder >= 0, holder, self.n_bodies)

    def contains(self, points) -> np.ndarray:
        return self.cell_phases[self.label_of(points)] == 1

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        """The implicit functions of the phases at points (see the module): for the bodies of
        a phase the smallest function of their primitives, for the matrix minus the smallest
        of all, clipped to ``[-reach, reach]`` (default: the largest body radius)."""
        if not np.isfinite(reach):
            radii = self._body_radii()
            reach = float(radii.max()) if len(radii) else float(self.domain.lengths.min())
        reach = float(reach)
        out, index, _ = self._point_values(points, reach)
        result = {}
        for p in self.implicit_phases():
            f = out[:, index[p]] if p in index else np.full(len(out), np.inf)
            if p == self.matrix_phase:
                f = np.minimum(f, -out[:, -1]) if p in index else -out[:, -1]
            result[p] = np.clip(f, -reach, reach)
        return result

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        values = self.phase_level_sets_at(points, reach)
        if 1 not in values:
            raise NotImplementedError("this structure has no phase 1")
        return values[1]

    # -- description ----------------------------------------------------------------------

    def contacts(self, tolerance: float) -> np.ndarray:
        """The pairs of bodies closer than ``tolerance``: rows ``(i, j, distance, nx, ny,
        nz)``, the distance between their surfaces exact (0 when they overlap) and ``n`` the
        unit vector from the centre of ``i`` to that of ``j`` (its nearest image in a periodic
        box). The gaps of a network of particles, with every image:
        :func:`morphogen.homogenization.particle_networks.particle_gaps`."""
        b = self.bodies
        box = np.asarray(self.domain.lengths, dtype=float)
        pos = b.centers - self.domain.lower
        return K.contact_pairs(
            np.ascontiguousarray(pos),
            b.rotations,
            self._body_radii(),
            *b.kernel_args(),
            box,
            bool(self.domain.periodic),
            float(tolerance),
            *b.table.kernel_args()[:3],
        )

    def nearest(self, k: int = 8) -> tuple[np.ndarray, np.ndarray]:
        """The distance from the centre of each body to the nearest other centre, and from its
        surface to the nearest other surface (exact, among its ``k`` nearest centres): the
        spacing of the particles and their gaps (inf for a body alone)."""
        b = self.bodies
        n = len(b)
        if n < 2:
            return np.full(n, np.inf), np.full(n, np.inf)
        k = min(int(k), n - 1)
        lengths = np.asarray(self.domain.lengths, dtype=float)
        lower = np.asarray(self.domain.lower, dtype=float)
        if self.domain.periodic:
            c = np.mod(b.centers - lower, lengths)
            c[c >= lengths] = 0.0
            tree = cKDTree(c, boxsize=lengths)
        else:
            c = b.centers - lower
            tree = cKDTree(c)
        dist, idx = tree.query(c, k=k + 1)
        centre = dist[:, 1]
        gaps = np.full(n, np.inf)
        args = b.kernel_args()
        targs = b.table.kernel_args()[:3]
        for i in range(n):
            for j in idx[i, 1:]:
                d = c[j] - c[i]
                if self.domain.periodic:
                    d -= lengths * np.round(d / lengths)
                g = K.bodies_distance(
                    c[i],
                    b.rotations[i],
                    1.0,
                    c[i] + d,
                    b.rotations[j],
                    1.0,
                    i,
                    int(j),
                    *args,
                    0.0,
                    True,
                    *targs,
                )
                gaps[i] = min(gaps[i], g)
        return centre, gaps

    def volume_fraction(self) -> float:
        """The volume of the bodies over that of a periodic box (their exact volumes; the
        sum, overlaps counted twice)."""
        return float(self.bodies.volumes().sum() / self.domain.volume)

    def summary(self) -> dict:
        out = {"n_bodies": self.n_bodies}
        out.update(self.metadata.get("summary", {}))
        return out

    def _geometry(self) -> dict:
        geo = {"bodies": self.bodies.to_dict(), "matrix_phase": self.matrix_phase}
        if self.matrix_orientation is not None:
            geo["matrix_orientation"] = self.matrix_orientation.tolist()
        if self.crystals is not None:
            geo["crystals"] = self.crystals.tolist()
        return geo

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        return cls(
            domain,
            Bodies.from_dict(geometry["bodies"]),
            geometry.get("matrix_phase", 0),
            geometry.get("matrix_orientation"),
            geometry.get("crystals"),
            **kwargs,
        )


def crystal_axes(euler) -> np.ndarray:
    """The axes of crystals in the sample (columns), from their Bunge angles: ``Rᵀ = g``."""
    return np.transpose(euler_to_matrix(euler), (0, 2, 1))
