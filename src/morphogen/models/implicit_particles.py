"""Particles of any shape given by their implicit functions, convex or not: a certified test
of their overlaps, a smooth measure of their interpenetration and its derivatives with
respect to their motions, and their packings.

A shape is a function ``f(y)`` of the points of its own frame, negative inside, whose slope
is at most ``L`` (``lipschitz``; 1 for a signed distance), inside the ball of ``radius``
about its origin (:class:`ImplicitShape`): a sphere, a torus, a dumbbell, the distance to a
closed triangle surface taken from a file (a grain scanned, a part), or a function of one's
own. A particle is the shape at a centre ``c`` and turned by ``R``: ``F(x) = f(Rᵀ (x - c))``,
through the faces of a periodic box as well.

**Overlap** (:func:`overlapping`). Two particles overlap where some point has ``max(F_A,
F_B) <= 0``. An octree over the box common to their balls (Aebersold, Bräunlich and Fuge
2026, their §6), its cells those of a lattice fixed in space whose finest side is the
resolution, keeps a cell of centre ``x`` and half-diagonal ``h`` while ``max(F_A(x),
F_B(x)) <= L h`` (``L`` the larger slope): beyond, no point of the cell is in both. A cell
whose centre is in both proves the overlap; the cells still undecided at the finest size,
``resolution``, count as overlapping: the test never misses an overlap, and holds two
particles apart by about the resolution. A ``gap`` thickens both by its half.

**Interpenetration** (:func:`interpenetration`). The integral over the cells of the finest
level that lie in both, of the integrand of the paper (its §6)

    V = ∫ a b / (s tanh((a + b) / s)) dx,        a = (-F_A)⁺, b = (-F_B)⁺,

``s`` the size of the cells: monotone in the depths, linear in them for shallow overlaps,
and not saturating deep inside; plus ``s³ D``, ``D`` the deepest point in both, which
tells the overlaps smaller than a cell. Its derivatives with respect to the translation and
the rotation of each particle follow from ``∂a/∂c_A = ∇F_A`` and ``∂a/∂ω_A = (x - c_A) ×
∇F_A`` (a rotation by the vector ``ω`` about the centre), the gradients of the shapes taken
by centred differences: those of the sum over the cells, which stay where they are as the
particles move (the integrand vanishes where a cell enters or leaves the overlap).

**Packings** (:func:`pack_particles`). Random sequential addition: particles at uniform
centres and orientations kept where they overlap none of those placed (the test above), up
to a count or a number of attempts. Relaxation: all of them at once, at the count of the
target fraction and at a fraction of their size, placed at random; the two particles of
each pair that overlaps moved apart by half the depth of its overlap down the gradient of
its interpenetration (each move bounded by a share of the size of a particle), as the
force-biased algorithms of spheres and fibres do (Altendorf and Jeulin 2011) with the depth
of overlap of any shapes; once none overlaps, all grown a little and relaxed again, up to
their size (as Lubachevsky and Stillinger 1990 grow spheres). Two rings whose cores cross
can be caught where their pushes cancel: a pair that keeps overlapping loses one of its
particles to a free place, found at random.

The realization (:class:`ImplicitParticleStructure`) gives the function of the union of its
particles at any point, its voxels and its meshes.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import Microstructure, register_kind

#: The shapes of :meth:`ImplicitShape.named`
SHAPES = ("sphere", "torus", "dumbbell", "surface")
#: The pairs whose octrees are built together (their cells held at once)
CHUNK = 16


@dataclass
class ImplicitShape:
    """The shape of a particle (see the module): ``function`` of the points of its frame
    (rows), negative inside, of slope at most ``lipschitz``, inside the ball of ``radius``
    about the origin; ``name`` and ``parameters`` describe it (for files)."""

    function: Callable
    radius: float
    lipschitz: float = 1.0
    name: str = "function"
    parameters: dict = field(default_factory=dict)
    _volume: float | None = field(default=None, repr=False)

    def at(self, points) -> np.ndarray:
        """The function at points of the frame of the shape."""
        return np.asarray(self.function(np.asarray(points, dtype=float).reshape(-1, 3)), float)

    @property
    def volume(self) -> float:
        """The volume of the shape: exact for the named shapes, counted on a grid of 96³
        points of its box for the others."""
        if self._volume is None:
            n = 96
            r = self.radius
            ax = (np.arange(n) + 0.5) / n * 2.0 * r - r
            x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
            inside = self.at(np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)) <= 0.0
            self._volume = float(inside.mean()) * (2.0 * r) ** 3
        return self._volume

    def scaled(self, factor: float) -> ImplicitShape:
        """The shape scaled by ``factor`` about its origin: ``λ f(y / λ)``, of the same
        slope."""
        lam = float(factor)
        if lam == 1.0:
            return self
        function = self.function

        def scaled(y):
            return lam * np.asarray(function(y / lam), dtype=float)

        out = ImplicitShape(scaled, lam * self.radius, self.lipschitz, self.name,
                            dict(self.parameters))  # fmt: skip
        out._volume = None if self._volume is None else lam**3 * self._volume
        return out

    @classmethod
    def sphere(cls, radius: float) -> ImplicitShape:
        """A sphere: ``|y| - r``."""
        r = float(radius)
        return cls(lambda y: np.linalg.norm(y, axis=1) - r, r, 1.0, "sphere", {"radius": r},
                   4.0 / 3.0 * math.pi * r**3)  # fmt: skip

    @classmethod
    def torus(cls, major: float, minor: float) -> ImplicitShape:
        """A torus about the axis z: the circle of radius ``major`` in the plane z = 0
        thickened by ``minor`` (its exact distance); volume ``2 π² R r²``."""
        big, small = float(major), float(minor)
        if not 0.0 < small < big:
            raise ValueError("torus: 0 < minor < major")

        def function(y):
            q = np.hypot(y[:, 0], y[:, 1]) - big
            return np.hypot(q, y[:, 2]) - small

        return cls(function, big + small, 1.0, "torus", {"major": big, "minor": small},
                   2.0 * math.pi**2 * big * small**2)  # fmt: skip

    @classmethod
    def dumbbell(cls, radius: float, length: float, neck: float) -> ImplicitShape:
        """Two spheres of ``radius`` whose centres are ``length`` apart along z, joined by a
        bar of radius ``neck``: the least of their distances and of that of the bar. Its
        volume, the spheres apart (``length >= 2 radius``): ``8π r³/3 + π w² ℓ - 4π (r³ -
        (r² - w²)^{3/2})/3``, the bar less its ends inside the spheres."""
        r, half, w = float(radius), 0.5 * float(length), float(neck)
        if not (0.0 < w < r and half > 0.0):
            raise ValueError("dumbbell: 0 < neck < radius and a positive length")

        def function(y):
            end = np.array([0.0, 0.0, half])
            top = np.linalg.norm(y - end, axis=1) - r
            bottom = np.linalg.norm(y + end, axis=1) - r
            z = np.clip(y[:, 2], -half, half)
            bar = np.linalg.norm(y - np.stack([np.zeros_like(z), np.zeros_like(z), z], 1),
                                 axis=1) - w  # fmt: skip
            return np.minimum(np.minimum(top, bottom), bar)

        volume = None
        if half >= r:  # spheres apart: theirs, and the bar's outside them
            inner = 2.0 * math.pi / 3.0 * (r**3 - (r * r - w * w) ** 1.5)
            volume = 8.0 / 3.0 * math.pi * r**3 + 2.0 * math.pi * w * w * half - 2.0 * inner
        return cls(function, half + r, 1.0, "dumbbell",
                   {"radius": r, "length": 2.0 * half, "neck": w}, volume)  # fmt: skip

    @classmethod
    def from_surface(cls, surface, *, resolution: int = 64, lipschitz: float = 1.5):
        """The shape bounded by a closed triangle surface (a
        :class:`~morphogen.mesh.surface.SurfaceMesh`, centred at the centroid of its
        vertices): its signed distance on a grid of ``resolution`` nodes along its longest
        side, interpolated trilinearly (:mod:`morphogen.mesh.distance`), whose slope the
        interpolation may raise above 1 (``lipschitz``)."""
        from morphogen.mesh.distance import interpolate, signed_distance_grid
        from morphogen.mesh.surface import SurfaceMesh

        vertices = np.asarray(surface.vertices, dtype=float)
        centre = vertices.mean(axis=0)
        local = SurfaceMesh(vertices - centre, np.asarray(surface.faces, dtype=np.int64))
        radius = float(np.linalg.norm(local.vertices, axis=1).max())
        h = 2.0 * radius / int(resolution)
        n = int(resolution) + 4
        origin = -radius - 2.0 * h
        grid = Grid(Domain(size=(n * h,) * 3, origin=(origin,) * 3, periodic=False), (n,) * 3)
        values = signed_distance_grid(local, grid, band=4)

        def function(y):
            return interpolate(values, grid, y)

        shape = cls(function, radius, float(lipschitz), "surface",
                    {"vertices": local.vertices.tolist(), "faces": local.faces.tolist(),
                     "resolution": int(resolution), "lipschitz": float(lipschitz)})  # fmt: skip
        shape._volume = abs(local.volume())
        return shape

    @classmethod
    def named(cls, name: str, **parameters) -> ImplicitShape:
        """One of :data:`SHAPES` from its parameters (those of its ``parameters``)."""
        if name == "sphere":
            return cls.sphere(parameters["radius"])
        if name == "torus":
            return cls.torus(parameters["major"], parameters["minor"])
        if name == "dumbbell":
            return cls.dumbbell(parameters["radius"], parameters["length"], parameters["neck"])
        if name == "surface":
            from morphogen.mesh.surface import SurfaceMesh

            surface = SurfaceMesh(np.asarray(parameters["vertices"], dtype=float),
                                  np.asarray(parameters["faces"], dtype=np.int64))  # fmt: skip
            return cls.from_surface(surface, resolution=parameters.get("resolution", 64),
                                    lipschitz=parameters.get("lipschitz", 1.5))  # fmt: skip
        raise ValueError(f"shape: one of {', '.join(SHAPES)}, or a function of one's own")


# -- the functions of placed particles --------------------------------------------------------


def random_rotations(count: int, rng) -> np.ndarray:
    """Rotation matrices uniform over the rotations (``count`` x 3 x 3)."""
    return Rotation.random(int(count), random_state=rng).as_matrix().reshape(-1, 3, 3)


def _values(shape: ImplicitShape, points, centres, rotations) -> np.ndarray:
    """``F_i(x_i) = f(R_iᵀ (x_i - c_i))`` for rows of points, centres and rotations."""
    local = np.einsum("nji,nj->ni", rotations, np.asarray(points) - centres)
    return shape.at(local)


def _gradients(shape: ImplicitShape, points, centres, rotations, step: float) -> np.ndarray:
    """The gradients of ``F_i`` at the points (world frame), by centred differences."""
    out = np.empty((len(points), 3))
    for d in range(3):
        e = np.zeros(3)
        e[d] = step
        out[:, d] = (_values(shape, points + e, centres, rotations)
                     - _values(shape, points - e, centres, rotations)) / (2.0 * step)  # fmt: skip
    return out


def _octree(shape, ca, ra, cb, rb, resolution: float, gap: float, *, keep_inside: bool):
    """The octree of the pairs ``(A, B)`` (rows: their centres, B as the image nearest A,
    and rotations): for each pair, whether an overlap is proven (a centre in both) or
    unresolved at the finest size; with ``keep_inside``, the cells of the finest level
    whose centres are in both too (their centres, pairs, size)."""
    n = len(ca)
    lip = float(shape.lipschitz)
    rho = float(shape.radius) + 0.5 * gap
    lower = np.maximum(ca - rho, cb - rho)
    upper = np.minimum(ca + rho, cb + rho)
    side = np.maximum((upper - lower).max(axis=1), 1e-300)
    levels = max(0, math.ceil(math.log2(max(float(side.max()) / resolution, 1.0))))
    proven = np.zeros(n, dtype=bool)
    unresolved = np.zeros(n, dtype=bool)
    # the roots: the cells of a lattice anchored at the origin (the finest cells of side
    # the resolution, fixed in space, so that the sums over them move smoothly with the
    # particles) that meet the box of the pair, at most two along each axis
    root = float(resolution) * 2.0**levels
    first, last = np.floor(lower / root), np.floor(upper / root)
    offsets = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)
    index = first[:, None, :] + offsets[None]
    meets = np.all(index <= last[:, None, :], axis=2)
    pair = np.repeat(np.arange(n), 8)[meets.ravel()]
    centre = (index.reshape(-1, 3)[meets.ravel()] + 0.5) * root
    size = np.full(len(pair), root)  # the side of each cell
    finest = []
    corners = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    for level in range(levels + 1):
        if not len(pair):
            break
        fa = _values(shape, centre, ca[pair], ra[pair]) - 0.5 * gap
        fb = _values(shape, centre, cb[pair], rb[pair]) - 0.5 * gap
        top = np.maximum(fa, fb)
        h = 0.5 * math.sqrt(3.0) * size
        inside = top <= 0.0
        if keep_inside and level == levels:
            finest.append((centre[inside], pair[inside], size[inside], fa[inside], fb[inside]))
        if not keep_inside:
            proven[pair[inside]] = True
        alive = (top <= lip * h) & ~proven[pair]
        if level == levels:
            unresolved[pair[alive & ~inside]] = True
            break
        pair, centre, size = pair[alive], centre[alive], size[alive]
        if not keep_inside:
            keep = ~proven[pair]
            pair, centre, size = pair[keep], centre[keep], size[keep]
        size = 0.5 * size
        centre = (centre[:, None, :] + 0.5 * size[:, None, None] * corners[None]).reshape(-1, 3)
        pair = np.repeat(pair, 8)
        size = np.repeat(size, 8)
    return proven, unresolved, finest


def overlapping(shape: ImplicitShape, ca, ra, cb, rb, *, resolution: float,
                gap: float = 0.0) -> np.ndarray:  # fmt: skip
    """Whether pairs of particles of ``shape`` overlap (see the module): rows of centres and
    rotations of A and B (B the image nearest A in a periodic box), certified: an overlap is
    never missed, and pairs nearer than about ``resolution`` count as overlapping. ``gap``
    thickens both particles by its half."""
    ca, cb = np.atleast_2d(ca).astype(float), np.atleast_2d(cb).astype(float)
    ra, rb = np.asarray(ra, float).reshape(-1, 3, 3), np.asarray(rb, float).reshape(-1, 3, 3)
    apart = np.linalg.norm(cb - ca, axis=1) >= 2.0 * shape.radius + gap
    out = np.zeros(len(ca), dtype=bool)
    near = np.flatnonzero(~apart)
    for start in range(0, near.size, CHUNK):  # the cells of a few pairs at a time
        part = near[start : start + CHUNK]
        proven, unresolved, _ = _octree(
            shape, ca[part], ra[part], cb[part], rb[part], float(resolution), float(gap),
            keep_inside=False,
        )  # fmt: skip
        out[part] = proven | unresolved
    return out


@dataclass
class Interpenetration:
    """The interpenetration of pairs of particles (:func:`interpenetration`), a row per
    pair: its ``value`` ``V + s³ D``, the ``depth`` ``D`` of the deepest point in both, and
    the derivatives of the value with respect to the translations (``d_ca``, ``d_cb``) and
    rotations (``d_wa``, ``d_wb``) of A and B."""

    value: np.ndarray
    depth: np.ndarray
    d_ca: np.ndarray
    d_wa: np.ndarray
    d_cb: np.ndarray
    d_wb: np.ndarray


def interpenetration(shape: ImplicitShape, ca, ra, cb, rb, *, resolution: float,
                     gap: float = 0.0) -> Interpenetration:  # fmt: skip
    """The interpenetration of pairs of particles (see the module), with its derivatives:
    rows of centres and rotations of A and B (B the image nearest A), cells down to
    ``resolution``, both particles thickened by half the ``gap``."""
    ca, cb = np.atleast_2d(ca).astype(float), np.atleast_2d(cb).astype(float)
    ra, rb = np.asarray(ra, float).reshape(-1, 3, 3), np.asarray(rb, float).reshape(-1, 3, 3)
    n = len(ca)
    if n > CHUNK:  # the cells of a few pairs at a time
        parts = [interpenetration(shape, ca[i : i + CHUNK], ra[i : i + CHUNK],
                                  cb[i : i + CHUNK], rb[i : i + CHUNK],
                                  resolution=resolution, gap=gap)
                 for i in range(0, n, CHUNK)]  # fmt: skip
        names = ("value", "depth", "d_ca", "d_wa", "d_cb", "d_wb")
        return Interpenetration(*(np.concatenate([getattr(p, f) for p in parts]) for f in names))
    values = np.zeros(n)
    depths = np.zeros(n)
    grads = [np.zeros((n, 3)) for _ in range(4)]
    _, _, finest = _octree(shape, ca, ra, cb, rb, float(resolution), float(gap),
                           keep_inside=True)  # fmt: skip
    if not finest or not len(finest[0][0]):
        return Interpenetration(values, depths, *grads)
    x, pair, size, fa, fb = finest[0]
    s = size
    a, b = -fa, -fb
    t = np.tanh((a + b) / s)
    phi = a * b / (s * t)
    # d phi / d a = b / (s t) - a b (1 - t²) / (s² t²)
    common = (1.0 - t * t) / (s * s * t * t)
    dpa = b / (s * t) - a * b * common
    dpb = a / (s * t) - a * b * common
    vol = s**3
    np.add.at(values, pair, phi * vol)
    # the deepest point of each pair: the cell of largest min(a, b)
    depth = np.minimum(a, b)
    order = np.lexsort((-depth, pair))
    first = order[np.r_[True, pair[order][1:] != pair[order][:-1]]]
    deep = np.zeros(len(x), dtype=bool)
    deep[first] = True
    np.add.at(values, pair[first], vol[first] * depth[first])
    depths[pair[first]] = depth[first]
    step = 1e-4 * float(np.median(s))
    ga = _gradients(shape, x, ca[pair], ra[pair], step)
    gb = _gradients(shape, x, cb[pair], rb[pair], step)
    # da/dc_A = grad F_A, da/dw_A = (x - c_A) x grad F_A (and alike for B)
    wa = vol * (dpa + np.where(deep & (a <= b), 1.0, 0.0))
    wb = vol * (dpb + np.where(deep & (b < a), 1.0, 0.0))
    np.add.at(grads[0], pair, wa[:, None] * ga)
    np.add.at(grads[1], pair, wa[:, None] * np.cross(x - ca[pair], ga))
    np.add.at(grads[2], pair, wb[:, None] * gb)
    np.add.at(grads[3], pair, wb[:, None] * np.cross(x - cb[pair], gb))
    return Interpenetration(values, depths, *grads)


# -- the realization ---------------------------------------------------------------------------


@register_kind
class ImplicitParticleStructure(Microstructure):
    """Particles of one :class:`ImplicitShape` at ``centres`` turned by ``rotations`` (see
    the module): phase 1 their union, phase 0 the rest."""

    kind = "implicit_particles"

    def __init__(self, domain: Domain, shape: ImplicitShape, centres, rotations, **kwargs):
        super().__init__(domain, **kwargs)
        self.shape = shape
        self.centres = np.asarray(centres, dtype=float).reshape(-1, 3)
        self.rotations = np.asarray(rotations, dtype=float).reshape(-1, 3, 3)
        if len(self.rotations) != len(self.centres):
            raise ValueError("rotations: one per centre")

    @property
    def lipschitz(self) -> float:
        return float(self.shape.lipschitz)

    def __len__(self) -> int:
        return len(self.centres)

    def _images(self, margin: float):
        """The particles with their periodic images that reach the box grown by
        ``margin``: centres, rotations and the particle of each."""
        if not self.domain.periodic or not len(self.centres):
            index = np.arange(len(self.centres))
            return self.centres, self.rotations, index
        lengths = np.asarray(self.domain.lengths, dtype=float)
        lower = np.asarray(self.domain.lower, dtype=float) - margin - self.shape.radius
        upper = np.asarray(self.domain.upper, dtype=float) + margin + self.shape.radius
        cs, rs, ids = [], [], []
        for shift in np.ndindex(3, 3, 3):
            moved = self.centres + (np.array(shift) - 1) * lengths
            keep = np.all((moved >= lower) & (moved <= upper), axis=1)
            cs.append(moved[keep])
            rs.append(self.rotations[keep])
            ids.append(np.flatnonzero(keep))
        return np.concatenate(cs), np.concatenate(rs), np.concatenate(ids)

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """The least of the functions of the particles at the points (their union),
        clipped to ``[-reach, reach]``; ``reach`` beyond the particles where none comes
        within it."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        band = float(reach) if np.isfinite(reach) else float(np.max(self.domain.lengths))
        out = np.full(len(pts), band)
        if not len(self.centres) or not len(pts):
            return out
        centres, rotations, _ = self._images(band)
        tree = cKDTree(centres)
        found = tree.query_ball_point(pts, self.shape.radius + band)
        rows = np.repeat(np.arange(len(pts)), [len(f) for f in found])
        cols = np.concatenate([np.asarray(f, dtype=np.int64) for f in found]) if len(rows) else []
        if len(rows):
            values = _values(self.shape, pts[rows], centres[cols], rotations[cols])
            np.minimum.at(out, rows, values)
        return np.clip(out, -band, band)

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        band = 4.0 * float(np.max(grid.spacing))
        data = self.level_set_at(grid.center_points(), band).reshape(grid.shape)
        return VoxelImage.from_grid(data.astype(np.float32), grid, name="level_set",
                                    metadata=self.image_metadata())  # fmt: skip

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = grid if ss == 1 else Grid(grid.domain, tuple(n * ss for n in grid.shape))
        band = 2.0 * float(np.max(fine.spacing))
        inside = self.level_set_at(fine.center_points(), band).reshape(fine.shape) <= 0.0
        if ss == 1:
            return VoxelImage.from_grid(inside.astype(np.uint8), grid, name="phase",
                                        metadata=self.image_metadata())  # fmt: skip
        nx, ny, nz = grid.shape
        data = inside.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def contains(self, points) -> np.ndarray:
        return self.level_set_at(points, 1.0) <= 0.0

    def volume_fraction(self) -> float:
        """The fraction of the box that the particles fill (their volumes over that of the
        box: they do not overlap)."""
        return len(self.centres) * self.shape.volume / float(self.domain.volume)

    def overlaps(self, *, resolution: float, gap: float = 0.0) -> np.ndarray:
        """The pairs of particles that overlap (rows ``(i, j)``, ``i < j``; see
        :func:`overlapping`)."""
        pairs, ca, ra, cb, rb = _pairs(self, gap)
        if not len(pairs):
            return np.zeros((0, 2), dtype=np.int64)
        hit = overlapping(self.shape, ca, ra, cb, rb, resolution=resolution, gap=gap)
        return pairs[hit]

    def summary(self) -> dict:
        return {"particles": len(self.centres), "shape": self.shape.name,
                "volume_fraction": round(self.volume_fraction(), 6)}  # fmt: skip

    def _geometry(self) -> dict:
        if self.shape.name not in SHAPES:
            raise NotImplementedError("a shape of one's own function cannot be written to a file")
        return {
            "shape": {"name": self.shape.name, **self.shape.parameters},
            "centres": self.centres.tolist(),
            "rotations": self.rotations.reshape(-1, 9).tolist(),
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        spec = dict(geometry["shape"])
        shape = ImplicitShape.named(spec.pop("name"), **spec)
        return cls(
            domain,
            shape,
            geometry["centres"],
            np.asarray(geometry["rotations"], dtype=float).reshape(-1, 3, 3),
            **kwargs,
        )


def _pairs(structure: ImplicitParticleStructure, gap: float):
    """The pairs of particles whose balls meet (``i < j``), with the centres and rotations
    of each, the second the image nearest the first."""
    centres, rotations = structure.centres, structure.rotations
    reach = 2.0 * structure.shape.radius + gap
    domain = structure.domain
    if domain.periodic:
        lengths = np.asarray(domain.lengths, dtype=float)
        lower = np.asarray(domain.lower, dtype=float)
        tree = cKDTree(np.mod(centres - lower, lengths), boxsize=lengths)
    else:
        tree = cKDTree(centres)
    pairs = tree.query_pairs(reach, output_type="ndarray").astype(np.int64)
    if not len(pairs):
        empty = np.zeros((0, 3))
        return pairs, empty, np.zeros((0, 3, 3)), empty, np.zeros((0, 3, 3))
    ca, cb = centres[pairs[:, 0]], centres[pairs[:, 1]]
    if domain.periodic:
        cb = ca + _nearest(cb - ca, np.asarray(domain.lengths, dtype=float))
    return pairs, ca, rotations[pairs[:, 0]], cb, rotations[pairs[:, 1]]


def _nearest(delta, lengths) -> np.ndarray:
    """The periodic image of a difference nearest zero."""
    return delta - lengths * np.round(delta / lengths)


# -- packings ----------------------------------------------------------------------------------


@dataclass
class Packing:
    """A packing: the ``structure``, its volume ``fraction``, the ``method``, the
    ``attempts`` of random sequential addition or the ``iterations`` of the relaxation, its
    final ``energy`` (interpenetration), the pairs still overlapping (none when it
    succeeded) and, for the relaxation, the pairs overlapping and the energy at each
    iteration (``history``)."""

    structure: ImplicitParticleStructure
    fraction: float
    method: str
    attempts: int = 0
    iterations: int = 0
    energy: float = 0.0
    overlaps: int = 0
    history: list = field(default_factory=list)


def pack_particles(
    shape: ImplicitShape,
    domain: Domain,
    *,
    count: int | None = None,
    fraction: float | None = None,
    method: str = "rsa",
    seed=None,
    resolution: float | None = None,
    gap: float = 0.0,
    attempts: int = 100_000,
    iterations: int = 1000,
    step: float = 0.05,
    turn: float = 0.1,
    start: float = 0.5,
    growth: float = 0.02,
    patience: int = 25,
) -> Packing:
    """Particles of ``shape`` packed in ``domain`` without overlap (see the module):
    ``count`` particles, or as many as ``fraction`` of the box holds; by random sequential
    addition (``method="rsa"``, at most ``attempts`` tries) or by relaxation
    (``"relax"``: all placed at once at ``start`` times their size, moved apart down the
    gradient of their interpenetration until none overlaps, each move at most ``step``
    times the radius and each turn ``turn`` radians, then grown by ``growth`` and relaxed
    again, up to their size, for at most ``iterations`` in all, a pair that overlaps for
    more than ``patience`` iterations in a row losing one of its particles to a free place
    if one is found); the overlaps judged at ``resolution`` (a twentieth of the radius by
    default), a ``gap`` kept."""
    if method not in ("rsa", "relax"):
        raise ValueError("method: 'rsa' or 'relax'")
    if (count is None) == (fraction is None):
        raise ValueError("give either count or fraction")
    if count is None:
        count = round(float(fraction) * float(domain.volume) / shape.volume)
    count = int(count)
    if count < 1:
        raise ValueError("count: at least one particle")
    resolution = 0.05 * shape.radius if resolution is None else float(resolution)
    rng = np.random.default_rng(seed)
    lower = np.asarray(domain.lower, dtype=float)
    lengths = np.asarray(domain.lengths, dtype=float)
    if not domain.periodic:  # the particles inside the box
        lower = lower + shape.radius
        lengths = lengths - 2.0 * shape.radius
        if np.any(lengths <= 0):
            raise ValueError("the box is smaller than a particle")
    if method == "rsa":
        return _rsa(shape, domain, count, rng, lower, lengths, resolution, gap, attempts)
    centres = lower + rng.random((count, 3)) * lengths
    rotations = random_rotations(count, rng)
    scale = float(start)
    if not 0.0 < scale <= 1.0:
        raise ValueError("start: a scale of the particles in (0, 1]")
    current = shape.scaled(scale)
    structure = ImplicitParticleStructure(domain, current, centres, rotations)
    energy = 0.0
    history: list = []
    stuck = np.zeros(count, dtype=np.int64)  # the iterations each has overlapped in a row
    done = 0
    for done in range(1, iterations + 1):  # noqa: B007
        rho = float(current.radius)
        pairs, ca, ra, cb, rb = _pairs(structure, gap)
        if len(pairs):
            hit = overlapping(current, ca, ra, cb, rb, resolution=resolution, gap=gap)
        else:
            hit = np.zeros(0, dtype=bool)
        if not hit.any():
            energy = 0.0
            history.append((0, 0.0, scale))
            if scale >= 1.0:
                break
            scale = min(1.0, scale * (1.0 + growth))  # grown, then relaxed again
            current = shape.scaled(scale)
            structure.shape = current
            continue
        pairs, ca, ra, cb, rb = pairs[hit], ca[hit], ra[hit], cb[hit], rb[hit]
        involved = np.zeros(count, dtype=bool)
        involved[pairs.ravel()] = True
        stuck = np.where(involved, stuck + 1, 0)
        trapped = np.unique(pairs[np.all(stuck[pairs] > patience, axis=1), 1])
        for k in trapped:  # caught where the pushes cancel (cores crossing): put elsewhere
            _reinserted(structure, int(k), rng, lower, lengths, resolution, gap)
            stuck[k] = 0  # tried again after as many iterations, if still caught
        # the pairs that the test cannot tell apart overlap once thickened by the
        # resolution: both particles moved apart by half the depth of that overlap down
        # the gradient of its interpenetration, the rotations measured at the radius
        inter = interpenetration(current, ca, ra, cb, rb, resolution=resolution,
                                 gap=gap + 2.0 * resolution)  # fmt: skip
        energy = float(inter.value.sum())
        history.append((int(hit.sum()), energy, scale))
        reach = np.where(inter.depth > 0.0, 0.5 * inter.depth, resolution)
        apart = cb - ca
        apart /= np.maximum(np.linalg.norm(apart, axis=1, keepdims=True), 1e-300)
        shift = np.zeros((count, 3))
        spin = np.zeros((count, 3))
        for end, d_c, d_w, sign in ((0, inter.d_ca, inter.d_wa, -1.0),
                                    (1, inter.d_cb, inter.d_wb, 1.0)):  # fmt: skip
            g = np.concatenate([d_c, d_w / rho], axis=1)
            norm = np.linalg.norm(g, axis=1, keepdims=True)
            flat = norm[:, 0] <= 0.0  # no cell in both: along the line of the centres
            g = np.where(flat[:, None], np.concatenate([sign * apart, np.zeros_like(d_w)], 1),
                         -g / np.maximum(norm, 1e-300))  # fmt: skip
            np.add.at(shift, pairs[:, end], reach[:, None] * g[:, :3])
            np.add.at(spin, pairs[:, end], reach[:, None] * g[:, 3:] / rho)
        structure.centres = _moved(structure.centres, shift, step * rho, domain)
        structure.rotations = _turned(structure.rotations, spin, turn)
        if not domain.periodic:
            structure.centres = np.clip(structure.centres, lower, lower + lengths)
    if scale < 1.0:  # not grown to its size within the iterations
        structure.shape = shape
    overlaps = len(structure.overlaps(resolution=resolution, gap=gap))
    return Packing(structure, structure.volume_fraction(), "relax", iterations=done,
                   energy=energy, overlaps=overlaps, history=history)  # fmt: skip


def _reinserted(structure, k: int, rng, lower, lengths, resolution, gap, tries: int = 64):
    """Particle ``k`` moved to a random place and orientation where it overlaps no other
    (of ``tries``), if one is found."""
    shape, domain = structure.shape, structure.domain
    others = np.delete(np.arange(len(structure.centres)), k)
    reach = 2.0 * shape.radius + gap
    box = np.asarray(domain.lengths, dtype=float)
    for _ in range(tries):
        c = lower + rng.random(3) * lengths
        r = random_rotations(1, rng)[0]
        delta = structure.centres[others] - c
        if domain.periodic:
            delta = _nearest(delta, box)
        near = others[np.linalg.norm(delta, axis=1) < reach]
        if near.size:
            cb = c + (delta[np.linalg.norm(delta, axis=1) < reach])
            if overlapping(shape, np.repeat(c[None], near.size, 0),
                           np.repeat(r[None], near.size, 0), cb, structure.rotations[near],
                           resolution=resolution, gap=gap).any():  # fmt: skip
                continue
        structure.centres[k] = c
        structure.rotations[k] = r
        return True
    return False


def _moved(centres, shift, largest: float, domain) -> np.ndarray:
    """Each centre moved by its shift, at most ``largest``, into the box of a periodic
    domain."""
    norm = np.linalg.norm(shift, axis=1, keepdims=True)
    out = centres + shift * np.minimum(1.0, largest / np.maximum(norm, 1e-300))
    if domain.periodic:
        lower = np.asarray(domain.lower, dtype=float)
        out = lower + np.mod(out - lower, np.asarray(domain.lengths, dtype=float))
    return out


def _turned(rotations, spin, largest: float) -> np.ndarray:
    """Each rotation turned by its rotation vector, at most ``largest`` radians."""
    norm = np.linalg.norm(spin, axis=1, keepdims=True)
    turns = Rotation.from_rotvec(spin * np.minimum(1.0, largest / np.maximum(norm, 1e-300)))
    turns = turns.as_matrix().reshape(-1, 3, 3)
    return np.einsum("nij,njk->nik", turns, rotations)


def _rsa(shape, domain, count, rng, lower, lengths, resolution, gap, attempts) -> Packing:
    """Random sequential addition (see :func:`pack_particles`)."""
    centres = np.zeros((0, 3))
    rotations = np.zeros((0, 3, 3))
    reach = 2.0 * shape.radius + gap
    periodic = domain.periodic
    box = np.asarray(domain.lengths, dtype=float)
    low = np.asarray(domain.lower, dtype=float)
    tried = 0
    batch = 64
    while len(centres) < count and tried < attempts:
        k = min(batch, attempts - tried)
        trial_c = lower + rng.random((k, 3)) * lengths
        trial_r = random_rotations(k, rng)
        tried += k
        for c, r in zip(trial_c, trial_r, strict=True):
            if len(centres) >= count:
                break
            if len(centres):
                delta = centres - c
                if periodic:
                    delta = _nearest(delta, box)
                near = np.flatnonzero(np.linalg.norm(delta, axis=1) < reach)
                if near.size:
                    cb = c + delta[near]
                    hit = overlapping(shape, np.repeat(c[None], near.size, 0),
                                      np.repeat(r[None], near.size, 0), cb, rotations[near],
                                      resolution=resolution, gap=gap)  # fmt: skip
                    if hit.any():
                        continue
            if periodic:
                c = low + np.mod(c - low, box)
            centres = np.vstack([centres, c[None]])
            rotations = np.concatenate([rotations, r[None]])
    structure = ImplicitParticleStructure(domain, shape, centres, rotations)
    return Packing(structure, structure.volume_fraction(), "rsa", attempts=tried)


__all__ = [
    "SHAPES",
    "ImplicitParticleStructure",
    "ImplicitShape",
    "Interpenetration",
    "Packing",
    "interpenetration",
    "overlapping",
    "pack_particles",
    "random_rotations",
]
