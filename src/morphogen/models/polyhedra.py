"""Boolean models of polyhedra (Jeulin 2021, §6.10.2, §14.2.2–14.2.3): the Poisson Boolean
model, whose grains are Poisson polyhedra, and Boolean models of random parallelepipeds.

**Poisson polyhedra.** The cells of isotropic Poisson planes of chord intensity ``λ`` (the
planes met per unit length of a line; ``λ = π λ₃`` for the book's ``λ₃``) are the Poisson
polyhedra. The typical cell (each cell weighted by one) has, for any compact ``K``,
``E μ(Π ⊖ Ǩ) / E μ(Π) = exp(-λ₃ A(C(K)))`` (14.21), ``A`` the norm of the convex hull: its
mean volume ``E V = 6 / (π λ³)`` (``6 / (π⁴ λ₃³)``, 14.22), its geometric covariogram ``K(h) =
E V exp(-λ |h|)`` (14.23), the third-order ``s(h₁, h₂) = exp(-λ (|h₁| + |h₂| + |h₁ - h₂|) /
2)`` (14.24). Its mean surface is ``24 / (π λ²)`` (each face borders two cells: ``2 γ / N_V``
for planes of area ``γ = 2λ`` per unit volume and ``N_V = π λ³ / 6`` cells) and its integral
of mean curvature ``3π / λ`` (``π L_V / N_V``: the edges of the tessellation, of length ``L_V
= π γ² / 8`` per unit volume, each bordered by four cells whose dihedral angles sum to
``2π``); it has 6 faces, 12 edges and 8 vertices on average.

*The sampling of the typical cell* is exact: every cell has one lowest vertex, so that the
typical cell is the cell above the typical vertex. At a typical vertex the planes are those
of the process (Slivnyak) and three planes through it, of normals of the joint law
``∝ |det(u₁, u₂, u₃)|`` (the Palm law of the vertices); among the eight cones that they
make, one lies above the vertex, the one whose edges ``±u_j × u_k`` point upward, and the
cell is the intersection of that cone with the half-spaces of the other planes that hold
the vertex. The planes are drawn in a ball about the vertex, enlarged until it holds the
cell.

**The Poisson Boolean model.** Germs of intensity ``θ`` carry independent Poisson
polyhedra: ``q = exp(-θ E V)``, ``Q(h) = q^(2 - exp(-λ |h|))`` (6.48 with ``r(h)``), the
probability that a segment of length ``l`` misses the union ``P(l) = q^(1 + λ l)``, ``S_V =
θ q E S``, and Miles' formula of the Euler characteristic of isotropic Boolean models of
convex grains. The model of WC–Co cermets, whose WC grains look like random polyhedra
(Jeulin 2021, Fig. 6.5–6.10).

**Random parallelepipeds** (§14.2.2): edges ``L₁, L₂, L₃`` of independent laws, along the
axes of the box or turned isotropically. ``E V = Π E L_i``, ``E S = 2 Σ E L_i E L_j``, ``E M = π
Σ E L_i``. Aligned, the geometric covariogram along ``h`` is ``Π_i E(L_i - |h_i|)⁺``:
``Π (1/λ_i) exp(-λ_i |h_i|)`` for exponential edges (the Poisson parallelepipeds, cells of
Poisson planes normal to the axes); turned, its mean over the directions of ``h`` in the
frame of the box (the double integral of §14.2.2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy import optimize
from scipy.spatial import ConvexHull, HalfspaceIntersection, cKDTree

from morphogen._utils import check_fraction, check_positive, exactly_one
from morphogen.distributions import Distribution
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.orientations import euler_to_matrix, random_orientations, uniform_unit_vectors
from morphogen.seeding import SeedLike, make_rng

GRAINS = ("poisson", "box")
ORIENTATIONS = ("isotropic", "aligned")


# ----------------------------------------------------------------------------------
# Convex polytopes


def _hull_measures(vertices) -> tuple[float, float, float, int]:
    """The volume, surface, integral of mean curvature and number of faces of the convex
    hull of ``vertices``: ``M = Σ_e l_e (π - α_e) / 2`` over the edges of the triangles of
    the hull (``π - α_e`` the angle of the normals of the faces that meet there)."""
    hull = ConvexHull(vertices)
    normals = hull.equations[:, :3]
    pts = hull.points
    curvature = 0.0
    for t, tri in enumerate(hull.simplices):
        for k in range(3):
            a, b = tri[(k + 1) % 3], tri[(k + 2) % 3]
            cos = float(normals[t] @ normals[hull.neighbors[t, k]])
            curvature += 0.5 * float(np.linalg.norm(pts[a] - pts[b])) * math.acos(
                min(1.0, max(-1.0, cos)))  # fmt: skip
    planes = np.round(hull.equations / np.maximum(1e-12, np.abs(hull.equations).max()), 7)
    faces = len(np.unique(planes, axis=0))
    return float(hull.volume), float(hull.area), 0.5 * curvature, faces


def _facets(vertices) -> tuple[np.ndarray, np.ndarray]:
    """The outward unit normals and offsets ``n . x <= d`` of the faces of the hull."""
    eq = ConvexHull(np.ascontiguousarray(vertices, dtype=float).reshape(-1, 3)).equations
    eq = np.unique(np.round(eq, 12), axis=0)
    return np.ascontiguousarray(eq[:, :3]), np.ascontiguousarray(-eq[:, 3])


def _vertex_normals(rng) -> np.ndarray:
    """Three unit normals of the joint law ``∝ |det(u₁, u₂, u₃)|`` (rejection)."""
    while True:
        u = uniform_unit_vectors(rng, 3).reshape(3, 3)
        if rng.random() < abs(float(np.linalg.det(u))):
            return u


def typical_poisson_polyhedron(rng, chord_intensity: float) -> np.ndarray:
    """The vertices of a typical cell of isotropic Poisson planes of chord intensity
    ``λ`` (see the module), its lowest vertex at the origin."""
    lam = check_positive(chord_intensity, "chord_intensity")
    u = _vertex_normals(rng)
    edges = np.cross(u[[1, 2, 0]], u[[2, 0, 1]])  # the edge j along u_(j+1) x u_(j+2)
    rays = edges * np.sign(edges[:, 2])[:, None]  # upward
    signs = np.sign(np.einsum("ij,ij->i", u, rays))  # the side of each plane: the cone
    normals = [u * signs[:, None]]
    offsets = [np.zeros(3)]
    rho, inner = 4.0 / lam, 0.0
    while True:
        # the planes of the process hitting the ball of radius rho but not that of inner:
        # surface density 2λ, so 2 (2λ) (rho - inner) of them
        count = int(rng.poisson(4.0 * lam * (rho - inner)))
        v = uniform_unit_vectors(rng, count).reshape(count, 3)
        t = rng.uniform(inner, rho, count) * rng.choice([-1.0, 1.0], count)
        # the cell keeps the side of the vertex (the origin): -sign(t) (v . x - t) >= 0
        normals.append(v * -np.sign(t)[:, None])
        offsets.append(-np.abs(t))
        box = np.vstack([np.eye(3), -np.eye(3)])  # a box of half-side rho keeps it bounded
        a = np.vstack([*normals, box])
        b = np.concatenate([*offsets, np.full(6, -rho)])  # half-spaces a . x >= b
        centre = _chebyshev(a, b)
        if centre is None:
            raise RuntimeError("typical_poisson_polyhedron: an empty cell")
        hs = HalfspaceIntersection(np.column_stack([-a, b]), centre)
        vertices = hs.intersections
        if np.max(np.linalg.norm(vertices, axis=1)) < rho:
            return vertices
        inner, rho = rho, 2.0 * rho


def _chebyshev(a, b) -> np.ndarray | None:
    """A point deep inside ``{x : a x >= b}`` (the centre of its largest ball), a body about the
    origin whose size is the largest ``|b|``."""
    norms = np.linalg.norm(a, axis=1)
    # the tolerances are absolute: a body smaller than 1 is taken in units of its size
    size = min(1.0, float(np.abs(b).max()))
    res = optimize.linprog(
        np.array([0.0, 0.0, 0.0, -1.0]),
        A_ub=np.column_stack([-a, norms]),
        b_ub=-b / size,
        bounds=[(None, None)] * 3 + [(0.0, None)],
        method="highs",
    )
    if not res.success or res.x[3] <= 0.0:
        return None
    return size * res.x[:3]


def _box_vertices(edges) -> np.ndarray:
    corners = np.array([[i, j, k] for i in (-0.5, 0.5) for j in (-0.5, 0.5) for k in (-0.5, 0.5)])
    return corners * np.asarray(edges, dtype=float)


# ----------------------------------------------------------------------------------
# The union of polyhedra


@register_kind
class PolyhedronUnion(Microstructure):
    """Phase 1 is the union of convex polyhedra, each given by its faces ``n . x <= d``;
    in a periodic domain they are stored once (their centres in the box) and their
    images come back through the faces."""

    kind = "polyhedron_union"

    def __init__(self, domain: Domain, normals, offsets, counts, centres, radii, **kwargs):
        super().__init__(domain, **kwargs)
        self.normals = np.ascontiguousarray(normals, dtype=float).reshape(-1, 3)
        self.offsets = np.ascontiguousarray(offsets, dtype=float).reshape(-1)
        self.counts = np.ascontiguousarray(counts, dtype=np.int64).reshape(-1)
        self.centres = np.ascontiguousarray(centres, dtype=float).reshape(-1, 3)
        self.radii = np.ascontiguousarray(radii, dtype=float).reshape(-1)
        self.starts = np.concatenate([[0], np.cumsum(self.counts)])

    def __len__(self) -> int:
        return len(self.counts)

    def _faces(self, g: int):
        s, e = self.starts[g], self.starts[g + 1]
        return self.normals[s:e], self.offsets[s:e]

    def _images(self, g: int):
        """The shifts of the images of the grain ``g`` that meet the box."""
        if not self.domain.periodic:
            return [np.zeros(3)]
        lo, hi, size = self.domain.lower, self.domain.upper, self.domain.lengths
        c, r = self.centres[g], self.radii[g]
        ranges = []
        for a in range(3):
            k = [0]
            if c[a] - r < lo[a]:
                k.append(1)
            if c[a] + r > hi[a]:
                k.append(-1)
            ranges.append(k)
        return [np.array([i, j, k]) * size for i in ranges[0] for j in ranges[1]
                for k in ranges[2]]  # fmt: skip

    def _field_on(self, grid: Grid, band: float) -> np.ndarray:
        """``min_g max_f (n_f . x - d_f)`` clipped to ``band`` (the level set)."""
        axes = [grid.centers(a) for a in range(3)]
        h, origin = grid.spacing, grid.origin
        out = np.full(grid.shape, band, dtype=float)
        for g in range(len(self)):
            n, d = self._faces(g)
            for shift in self._images(g):
                c = self.centres[g] + shift
                r = self.radii[g] + band
                lo = np.maximum(np.floor((c - r - origin) / h).astype(int), 0)
                hi = np.minimum(np.ceil((c + r - origin) / h).astype(int) + 1, grid.shape)
                if np.any(hi <= lo):
                    continue
                x, y, z = (axes[a][lo[a] : hi[a]] - shift[a] for a in range(3))
                value = (n[:, 0, None, None, None] * x[None, :, None, None]
                         + n[:, 1, None, None, None] * y[None, None, :, None]
                         + n[:, 2, None, None, None] * z[None, None, None, :]
                         - d[:, None, None, None]).max(axis=0)  # fmt: skip
                region = out[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
                np.minimum(region, value, out=region)
        return np.clip(out, -band, band)

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        band = float(grid.spacing.max())  # the sign only: the grains and a voxel around
        if ss == 1:
            data = (self._field_on(grid, band) <= 0.0).astype(np.uint8)
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        inside = (self._field_on(fine, band / ss) <= 0.0).astype(np.float32)
        nx, ny, nz = grid.shape
        data = inside.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """``min_g max_f (n_f . x - d_f)``: negative inside the union, the distance to the
        nearest face plane of a grain (the distance itself outside a grain near a face)."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        band = 4.0 * float(grid.spacing.max())
        data = self._field_on(grid, band).astype(np.float32)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        if not np.isfinite(reach):
            reach = 0.1 * float(self.domain.lengths.min())
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        out = np.full(len(pts), float(reach))
        if not len(self):
            return out
        if self.domain.periodic:
            pts = self.domain.wrap(pts)
            tree = cKDTree(pts - self.domain.lower, boxsize=self.domain.lengths)
            centres = np.mod(self.centres - self.domain.lower, self.domain.lengths)
        else:
            tree = cKDTree(pts)
            centres = self.centres
        for g in range(len(self)):
            near = tree.query_ball_point(centres[g], self.radii[g] + reach)
            if not near:
                continue
            idx = np.asarray(near)
            delta = pts[idx] - self.centres[g]
            if self.domain.periodic:
                delta -= np.round(delta / self.domain.lengths) * self.domain.lengths
            n, d = self._faces(g)
            value = (delta + self.centres[g]) @ n.T - d
            out[idx] = np.minimum(out[idx], value.max(axis=1))
        return np.clip(out, -reach, reach)

    def contains(self, points) -> np.ndarray:
        reach = 1e-6 * float(self.domain.lengths.max())  # the sign only
        return self.level_set_at(points, reach=reach) <= 0.0

    def summary(self) -> dict:
        return {"n_polyhedra": len(self), **self.metadata.get("summary", {})}

    def _geometry(self) -> dict:
        return {
            "normals": self.normals.tolist(),
            "offsets": self.offsets.tolist(),
            "counts": self.counts.tolist(),
            "centres": self.centres.tolist(),
            "radii": self.radii.tolist(),
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        return cls(domain, np.asarray(geometry["normals"], dtype=float).reshape(-1, 3),
                   geometry["offsets"], geometry["counts"],
                   np.asarray(geometry["centres"], dtype=float).reshape(-1, 3),
                   geometry["radii"], **kwargs)  # fmt: skip


# ----------------------------------------------------------------------------------
# The model


@register
@dataclass(frozen=True)
class BooleanPolyhedra(Model):
    """Boolean model of polyhedra (Jeulin 2021, §6.10.2, §14.2): Poisson polyhedra (the
    Poisson Boolean model; typical cells of Poisson planes, sampled exactly) or random
    parallelepipeds of independent edges, along the axes or turned isotropically. Give the
    intensity of the germs or the volume fraction; the closed forms are those of the
    module."""

    name = "boolean_polyhedra"
    phases: ClassVar[dict[int, str]] = {0: "matrix", 1: "polyhedra"}
    count_label = "polyhedra"

    grain: str = param("poisson", doc="poisson (Poisson polyhedra) or box (parallelepipeds)",
                       kind="str")  # fmt: skip
    mean_volume: float = param(1.0, doc="Mean volume of the Poisson polyhedra",
                               unit="length^3")  # fmt: skip
    edges: tuple[Distribution, ...] = param(
        (1.0, 1.0, 1.0),
        doc="Laws of the three edges of the parallelepipeds (numbers or distributions)",
        kind="distributions",
        unit="length",
    )
    orientation: str = param(
        "isotropic", doc="Parallelepipeds turned isotropically, or aligned with the axes",
        kind="str",
    )  # fmt: skip
    volume_fraction: float | None = param(None, doc="Volume fraction of the union", kind="fraction")
    intensity: float | None = param(None, doc="Germs per unit volume", unit="1/length^3")
    chord_law: Distribution | None = param(
        None, kw_only=True, kind="distribution", unit="1/length",
        doc="The law of the chord intensity λ of each Poisson polyhedron (random intensities, "
        "Jeulin 2021, (14.25)); replaces mean_volume",
    )  # fmt: skip

    def _validate(self) -> None:
        if self.grain not in GRAINS:
            raise ValueError(f"grain: one of {', '.join(GRAINS)}, got {self.grain!r}")
        if self.orientation not in ORIENTATIONS:
            raise ValueError(f"orientation: one of {', '.join(ORIENTATIONS)}")
        check_positive(self.mean_volume, "mean_volume")
        if self.chord_law is not None and self.grain != "poisson":
            raise ValueError("chord_law: the random intensities of Poisson polyhedra only")
        if len(self.edges) != 3:
            raise ValueError("edges: three laws, one per edge")
        exactly_one("volume_fraction", self.volume_fraction, "intensity", self.intensity)
        if self.volume_fraction is not None:
            check_fraction(self.volume_fraction, "volume_fraction")
        else:
            check_positive(self.intensity, "intensity")

    # -- the grains --------------------------------------------------------------------

    @property
    def chord_intensity(self) -> float:
        """``λ`` of the planes whose cells are the Poisson polyhedra: ``E V = 6/(π λ³)``
        (with a law of ``λ``, the ``λ`` of a polyhedron of the mean volume)."""
        if self.chord_law is not None:
            return (6.0 / (math.pi * self.grain_measures()["volume"])) ** (1.0 / 3.0)
        return (6.0 / (math.pi * self.mean_volume)) ** (1.0 / 3.0)

    def _chord_moment(self, k: float) -> float:
        """``E[λ^k]`` over the law of the chord intensities (Gauss quadrature)."""
        x, w = self.chord_law.quadrature(512)
        return float(np.sum(w * x**k) / np.sum(w))

    def _chord_floor(self) -> float:
        """The quantile 10⁻³ of the chord intensities: the windows of non-periodic boxes
        are dilated by ``8/λ`` of it (a polyhedron reaching farther is rare)."""
        x, w = self.chord_law.quadrature(512)
        order = np.argsort(x)
        c = np.cumsum(w[order]) / np.sum(w)
        return float(x[order][min(np.searchsorted(c, 1e-3), len(x) - 1)])

    def grain_measures(self) -> dict[str, float]:
        """The mean volume, surface and integral of mean curvature of the grains."""
        if self.grain == "poisson" and self.chord_law is not None:  # (14.25), p. 516
            return {"volume": 6.0 / math.pi * self._chord_moment(-3),
                    "surface": 24.0 / math.pi * self._chord_moment(-2),
                    "curvature": 3.0 * math.pi * self._chord_moment(-1)}  # fmt: skip
        if self.grain == "poisson":
            lam = self.chord_intensity
            return {"volume": 6.0 / (math.pi * lam**3), "surface": 24.0 / (math.pi * lam**2),
                    "curvature": 3.0 * math.pi / lam}  # fmt: skip
        m = [law.moment(1) for law in self.edges]
        return {"volume": m[0] * m[1] * m[2],
                "surface": 2.0 * (m[0] * m[1] + m[0] * m[2] + m[1] * m[2]),
                "curvature": math.pi * sum(m)}  # fmt: skip

    @property
    def theta(self) -> float:
        if self.intensity is not None:
            return float(self.intensity)
        return -math.log1p(-self.volume_fraction) / self.grain_measures()["volume"]

    # -- the closed forms -------------------------------------------------------------

    def _covariogram(self, h, direction=None) -> np.ndarray:
        """``E μ(A' ∩ (A' - h))``."""
        h = np.abs(np.asarray(h, dtype=float))
        if self.grain == "poisson" and self.chord_law is not None:  # (14.25) with K = {0, h}
            x, w = self.chord_law.quadrature(512)
            w = w / np.sum(w)
            return np.sum(w * 6.0 / (math.pi * x**3) * np.exp(-x * h[..., None]), axis=-1)
        if self.grain == "poisson":
            return self.grain_measures()["volume"] * np.exp(-self.chord_intensity * h)
        if self.orientation == "aligned":
            u = np.asarray(direction if direction is not None else (1.0, 0.0, 0.0), dtype=float)
            u = np.abs(u / np.linalg.norm(u))
            out = np.ones(h.shape)
            for law, c in zip(self.edges, u, strict=True):
                x, w = law.quadrature(512)
                out = out * np.sum(w * np.maximum(x - h[..., None] * c, 0.0), axis=-1)
            return out
        # turned isotropically: the mean over the directions of h in the frame of the box
        g, wg = np.polynomial.legendre.leggauss(24)
        cos_a = 0.5 * (g + 1.0)
        beta = 0.25 * math.pi * (g + 1.0)
        total = np.zeros(h.shape)
        for ca, wa in zip(cos_a, wg, strict=True):
            sa = math.sqrt(1.0 - ca * ca)
            for b, wb in zip(beta, wg, strict=True):
                u = (ca, sa * math.cos(b), sa * math.sin(b))
                part = np.ones(h.shape)
                for law, c in zip(self.edges, u, strict=True):
                    x, w = law.quadrature(48)
                    part = part * np.sum(w * np.maximum(x - h[..., None] * c, 0.0), axis=-1)
                total = total + 0.25 * wa * wb * part
        return total

    def covariance(self, h, direction=None) -> np.ndarray:
        """``C(h) = 1 - 2q + q² exp(θ K(h))`` (``q^(2 - exp(-λ|h|))`` for Poisson polyhedra);
        along ``direction`` for aligned parallelepipeds (the x axis by default)."""
        theta = self.theta
        q = math.exp(-theta * self.grain_measures()["volume"])
        return 1.0 - 2.0 * q + q * q * np.exp(theta * self._covariogram(h, direction))

    def lineal_path(self, length, direction=None) -> np.ndarray:
        """``P(l)``, the probability that a segment of length ``l`` misses the union:
        ``q^(1 + λ l)`` for Poisson polyhedra (the projections of a typical cell), ``q
        exp(-θ E[A_⊥] l)`` for parallelepipeds (``A_⊥`` the area of their projection
        normal to the segment)."""
        l = np.asarray(length, dtype=float)
        theta = self.theta
        q = math.exp(-theta * self.grain_measures()["volume"])
        if self.grain == "poisson" and self.chord_law is None:
            return q ** (1.0 + self.chord_intensity * l)
        if self.grain == "poisson":  # the mean projection E S / 4 (Cauchy)
            return q * np.exp(-theta * self.grain_measures()["surface"] / 4.0 * l)
        m = [law.moment(1) for law in self.edges]
        if self.orientation == "isotropic":
            area = self.grain_measures()["surface"] / 4.0  # Cauchy: the mean projection
        else:
            u = np.abs(np.asarray(direction if direction is not None else (1, 0, 0), float))
            u = u / np.linalg.norm(u)
            area = u[0] * m[1] * m[2] + u[1] * m[0] * m[2] + u[2] * m[0] * m[1]
        return q * np.exp(-theta * area * l)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        theta = self.theta
        g = self.grain_measures()
        q = math.exp(-theta * g["volume"])
        out = {
            "intensity": theta,
            "volume_fraction": 1.0 - q,
            "specific_surface": theta * q * g["surface"],
            "mean_grain_volume": g["volume"],
            "mean_grain_surface": g["surface"],
            "mean_grain_curvature": g["curvature"],
        }
        if self.grain == "poisson" or self.orientation == "isotropic":
            s, m = g["surface"], g["curvature"]  # Miles: isotropic convex grains
            out["euler_density"] = q * (theta - theta**2 * m * s / (4.0 * math.pi)
                                        + math.pi / 384.0 * (theta * s) ** 3)  # fmt: skip
        if self.grain == "poisson" and self.chord_law is None:
            out["chord_intensity"] = self.chord_intensity
        return out

    def expected_count(self, domain: Domain) -> float:
        return self.theta * domain.volume

    # -- realizations ------------------------------------------------------------------

    def generate(self, domain: Domain, seed: SeedLike = None) -> PolyhedronUnion:
        rng, seed_info = make_rng(seed)
        theta = self.theta
        # the germs of the grains that may meet the box: in the box (periodic), or in the
        # box dilated by the largest half-diagonal of the parallelepipeds; for Poisson
        # polyhedra by 8/λ (8 times the mean half-width: a typical cell reaching beyond is
        # rare)
        if domain.periodic:
            window = domain
        elif self.grain == "poisson" and self.chord_law is not None:
            window = domain.dilated(8.0 / self._chord_floor())
        elif self.grain == "poisson":
            window = domain.dilated(8.0 / self.chord_intensity)
        else:
            window = domain.dilated(0.5 * math.sqrt(sum(float(x.upper()) ** 2
                                                        for x in self.edges)))  # fmt: skip
        n = int(rng.poisson(theta * window.volume))
        germs = window.lower + rng.random((n, 3)) * window.lengths
        if self.grain == "box":
            edges = np.column_stack([law.sample(rng, n) for law in self.edges])
            if self.orientation == "isotropic":
                axes = euler_to_matrix(random_orientations(rng, n)).reshape(n, 3, 3)
            else:
                axes = np.broadcast_to(np.eye(3), (n, 3, 3))
            radii = 0.5 * np.linalg.norm(edges, axis=1)
            keep = (np.ones(n, dtype=bool) if domain.periodic
                    else domain.distance_to_box(germs) <= radii)  # fmt: skip
            axes, edges, germs, radii = axes[keep], edges[keep], germs[keep], radii[keep]
            normals = np.concatenate([axes, -axes], axis=1)  # (n, 6, 3): n . x <= d
            proj = np.einsum("gkj,gj->gk", axes, germs)
            offsets = np.concatenate([proj + 0.5 * edges, -proj + 0.5 * edges], axis=1)
            counts = np.full(len(germs), 6)
            normals, offsets = normals.reshape(-1, 3), offsets.reshape(-1)
            centres = germs
        else:
            normals, offsets, counts, centres, radii = [], [], [], [], []
            lams = (self.chord_law.sample(rng, n) if self.chord_law is not None
                    else np.full(n, self.chord_intensity))  # fmt: skip
            for x, lam in zip(germs, lams, strict=True):
                v = typical_poisson_polyhedron(rng, float(lam))
                v = v - v.mean(axis=0) + x
                r = float(np.max(np.linalg.norm(v - x, axis=1)))
                if not domain.periodic and float(domain.distance_to_box(x)[0]) > r:
                    continue
                nn, dd = _facets(v)
                normals.append(nn)
                offsets.append(dd)
                counts.append(len(dd))
                centres.append(x)
                radii.append(r)
            normals = np.vstack(normals) if normals else np.empty((0, 3))
            offsets = np.concatenate(offsets) if offsets else np.empty(0)
            radii = np.asarray(radii, dtype=float)
        if domain.periodic and len(radii) and float(np.max(radii)) >= float(min(domain.size)):
            raise ValueError(
                f"{self.name}: a polyhedron (radius {float(np.max(radii)):g}) "
                "wraps around the periodic box more than once: a larger box"
            )
        return PolyhedronUnion(domain, normals, offsets, counts, np.reshape(centres, (-1, 3)),
                               radii, model=self, seed=seed_info)  # fmt: skip
