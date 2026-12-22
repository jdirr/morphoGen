"""Boolean models on Poisson varieties (Matheron 1975; Jeulin 2021, §6.13 and §5.6): random
balls implanted on Poisson flats, or on Poisson points implanted on them.

**Poisson flats.** Poisson planes of space have a surface density ``S_V`` (their area per
unit volume): ``2 S_V ρ`` of them hit a ball of radius ``ρ`` on average, ``S_V`` per unit
length of offset along each normal; isotropic Poisson lines of space a length density
``L_V``, ``L_V π ρ²`` of them hitting the ball (``L_V S / 4`` a convex body of surface
``S``, Cauchy); Poisson lines of the plane a density ``L_A``, ``2 L_A ρ`` of them hitting a
disc. The book counts them by a ``θ`` per unit solid angle: ``θ(K) = θ M(K)`` planes
(6.50; ``S_V = 2π θ``), ``θ L(K)`` lines of the plane (6.49; ``L_A = π θ``), and for lines of
space ``(π/4) θ S(K)`` in Proposition 6.3 and chapter 5 (``L_V = π θ``), ``(π/2) θ S(K)`` in
(6.52)–(6.53) (``L_V = 2π θ``). :meth:`BooleanVarieties.theory` gives the first
(``theta_jeulin``).

**The Boolean varieties** (§6.13.3). Each flat dilated by an independent ball of random
radius ``R``: Poisson planes become slabs of thickness ``2R`` (strata), Poisson lines
cylinders of radius ``R`` (Poisson fibres, as :class:`~morphogen.models.fibers.PoissonFibers`;
in the plane, strips of width ``2R``). A ball ``B_r`` hits the union when a flat comes
within ``R + r`` of its centre, so that ``T(B_r) = 1 - exp(-ψ(r))`` with

* planes: ``ψ(r) = 2 S_V E(R + r)`` (6.50: ``4π θ (R + r)``);
* lines of space: ``ψ(r) = π L_V E(R + r)²`` (6.52);
* lines of the plane: ``ψ(r) = 2 L_A E(R + r)`` for a disc (6.49: ``2π θ (R + r)``).

Two points ``x`` and ``x + h`` both miss the union with the probability (6.48)

``Q(h) = q² exp(∫ θ(dω) K(ω, h))``,

``K`` the mean covariogram of the section of the dilated flat on the space normal to it: a
segment ``[-R, R]`` along the normal of a plane, ``E(2R - |h| c)⁺`` with ``c = |cos|`` of
``h`` to the normal, uniform on ``[0, 1]`` for isotropic planes (``2R - |h|/2`` up to ``2R``,
``2R²/|h|`` beyond); a disc of radius ``R`` across a line, at the distance ``|h| sin`` of
``h`` to the line. The covariance never reaches its sill: the integral range is infinite,
and the variance of the volume fraction of a box ``V`` decreases as ``V^-γ``, ``γ = (n -
k)/n`` for flats of dimension ``k`` (6.54): ``1/3`` for strata, ``2/3`` for fibres, ``1/2`` in
the plane.

**Iterated varieties** (§6.13.5, §5.6). Poisson points implanted on the flats (``θ`` per
unit length of line, per unit area of plane), or Poisson lines in the planes (``L_A`` per
unit area of plane, then Poisson points on them), are the germs of balls: a Cox Boolean
model with alignments of its grains on lines or in planes. Counting the flats by their
distance to the centre of ``B_r`` (Jeulin's generating functions (5.40)–(5.47), with the
Laplace transforms of the chords of the ball replaced by their integrals):

* points on lines of space: ``ψ(r) = L_V ∫ 2π d [1 - exp(-θ E 2√((R + r)² - d²)⁺)] dd``
  (5.45: ``π² θ₁ r² (1 - φ_L(θ, r))`` for ``R = 0``);
* points on planes: ``ψ(r) = S_V ∫ [1 - exp(-θ π E((R + r)² - t²)⁺)] dt`` (5.43);
* lines in planes: ``ψ(r) = S_V ∫ [1 - exp(-L_A E 2√((R + r)² - t²)⁺)] dt``;
* points on lines in planes: ``ψ(r) = S_V ∫ [1 - exp(-L_A ∫ [1 - exp(-θ E 2√((R + r)² - t²
  - s²)⁺)] ds)] dt`` (5.47);
* points on lines of the plane: ``ψ(r) = L_A ∫ [1 - exp(-θ E 2√((R + r)² - s²)⁺)] ds`` (5.41).

The volume fraction is ``T(B_0)``, the specific surface ``T'(0)`` (Steiner). The variance of
the volume fraction scales as that of the first flats (§6.13.5): ``γ = 2/3`` for points on
lines of space, ``1/3`` in planes, ``1/2`` in the plane.

**Realizations.** The flats hitting a ball about the box (dilated by the largest radius)
are drawn, then the points or lines on their sections with it; infinite flats do not wrap
around a periodic box. ``dimension: 2`` builds the model in the plane ``(x, y)``: the
strips and the discs become prisms along ``z`` (the plane model on every section).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy import optimize

from morphogen._utils import check_fraction, check_positive, exactly_one
from morphogen.distributions import Constant, Distribution
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.union import PrimitiveUnion
from morphogen.orientations import orthonormal_basis, uniform_unit_vectors
from morphogen.primitives import Segments, Spheres
from morphogen.seeding import SeedLike, make_rng

#: The varieties: flats dilated by the balls, or the germs of the balls on flats
VARIETIES = (
    "planes",
    "lines",
    "points_on_planes",
    "points_on_lines",
    "lines_in_planes",
    "points_on_lines_in_planes",
)
#: The varieties of the plane (``dimension: 2``)
PLANAR = ("lines", "points_on_lines")
#: Points evaluated at once on grids
_CHUNK = 1 << 18


def _legendre(n: int):
    x, w = np.polynomial.legendre.leggauss(int(n))
    return x, w


def _integral(func, breaks, upper: float, nodes: int = 40) -> np.ndarray:
    """``∫_0^upper func(t) dt`` by Gauss–Legendre on the pieces between ``breaks``, where
    the chords ``√(ρ² - t²)`` of ``func`` vanish like square roots: on each piece ``[a, b]``,
    ``t = b - (b - a)(1 - u)²`` makes them smooth at ``b``. ``func`` maps an array of ``t``
    (last axis) to values of the same shape, with leading axes of its own."""
    cuts = np.unique(np.clip(np.concatenate([[0.0], np.ravel(breaks), [upper]]), 0.0, upper))
    if len(cuts) > 18:  # many kinks (a law of radii, whose average smooths them): even pieces
        cuts = np.linspace(0.0, upper, 33)
        nodes = min(nodes, 16)
    x, w = _legendre(nodes)
    u = 0.5 * (x + 1.0)
    total = 0.0
    for a, b in itertools.pairwise(cuts):
        if b - a <= 0.0:
            continue
        t = b - (b - a) * (1.0 - u) ** 2
        jac = 2.0 * (b - a) * (1.0 - u) * 0.5 * w
        total = total + np.sum(jac * func(t), axis=-1)
    return np.asarray(total, dtype=float)


def _disc_covariogram(t, radius) -> np.ndarray:
    """``|D_R ∩ (D_R + t)|`` of discs of radius ``R`` at the distance ``t``."""
    t = np.asarray(t, dtype=float)
    r = np.asarray(radius, dtype=float)
    u = np.clip(t / np.maximum(2.0 * r, 1e-300), 0.0, 1.0)
    return 2.0 * r * r * (np.arccos(u) - u * np.sqrt(1.0 - u * u))


# ----------------------------------------------------------------------------------
# The strata: unions of slabs


@register_kind
class SlabUnion(Microstructure):
    """Phase 1 is the union of the slabs ``|u . x - t| <= R`` (planes dilated by balls; in
    the plane, with horizontal normals, strips extruded along ``z``)."""

    kind = "slab_union"
    pointwise = True

    def __init__(self, domain: Domain, normals, offsets, half_thickness, **kwargs) -> None:
        super().__init__(domain, **kwargs)
        self.normals = np.ascontiguousarray(normals, dtype=float).reshape(-1, 3)
        m = len(self.normals)
        self.offsets = np.ascontiguousarray(offsets, dtype=float).reshape(m)
        self.half_thickness = np.ascontiguousarray(half_thickness, dtype=float).reshape(m)

    def __len__(self) -> int:
        return len(self.offsets)

    def signed_distance(self, points, band: float = np.inf) -> np.ndarray:
        """``min_i (|u_i . x - t_i| - R_i)``: the signed distance to the union outside it
        (negative inside), clipped to ``[-band, band]``."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        out = np.full(len(pts), np.inf)
        for start in range(0, len(pts), _CHUNK):
            chunk = pts[start : start + _CHUNK]
            d = np.abs(chunk @ self.normals.T - self.offsets) - self.half_thickness
            out[start : start + _CHUNK] = d.min(axis=1) if len(self) else np.inf
        return np.clip(out, -band, band)

    def _distance_on(self, grid: Grid) -> np.ndarray:
        x, y, z = (grid.centers(a) for a in range(3))
        out = np.full(grid.shape, np.inf)
        for u, t, r in zip(self.normals, self.offsets, self.half_thickness, strict=True):
            d = np.abs(u[0] * x[:, None, None] + u[1] * y[None, :, None]
                       + u[2] * z[None, None, :] - t) - r  # fmt: skip
            np.minimum(out, d, out=out)
        return out

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if ss == 1:
            data = (self._distance_on(grid) <= 0.0).astype(np.uint8)
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        inside = (self._distance_on(fine) <= 0.0).astype(np.float32)
        nx, ny, nz = grid.shape
        data = inside.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def level_set(
        self, shape=None, *, voxel_size=None, grid: Grid | None = None, band: float | None = None
    ) -> VoxelImage:
        """The signed distance to the union (negative inside), exact outside the slabs,
        clipped to ``[-band, band]`` (default: 4 voxels)."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        band = 4.0 * float(grid.spacing.max()) if band is None else float(band)
        data = np.clip(self._distance_on(grid), -band, band).astype(np.float32)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def contains(self, points) -> np.ndarray:
        return self.signed_distance(points) <= 0.0

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        if not np.isfinite(reach):
            reach = 0.1 * float(self.domain.lengths.min())
        return self.signed_distance(points, float(reach))

    def summary(self) -> dict:
        return {"n_slabs": len(self), **self.metadata.get("summary", {})}

    def _geometry(self) -> dict:
        return {
            "normals": self.normals.tolist(),
            "offsets": self.offsets.tolist(),
            "half_thickness": self.half_thickness.tolist(),
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        return cls(domain, np.asarray(geometry["normals"], dtype=float).reshape(-1, 3),
                   geometry["offsets"], geometry["half_thickness"], **kwargs)  # fmt: skip


# ----------------------------------------------------------------------------------
# The model


@register
@dataclass(frozen=True)
class BooleanVarieties(Model):
    """Boolean model on Poisson varieties (Jeulin 2021, §6.13): Poisson planes or lines
    dilated by random balls (strata, fibres; strips of the plane), or balls on Poisson
    points implanted on Poisson lines or planes, or on Poisson lines drawn in Poisson
    planes (the iterated varieties of §6.13.5 and §5.6: alignments and coplanar groups of
    grains). Give the density of the first flats (area of the planes per unit volume, length
    of the lines per unit volume or, in the plane, per unit area) or the volume fraction;
    the closed forms are those of the module."""

    name = "boolean_varieties"
    family = "Fibres and layers"
    phases: ClassVar[dict[int, str]] = {0: "matrix", 1: "grains"}
    supports_periodic: ClassVar[bool] = False
    count_label = "grains"

    variety: str = param(
        "planes",
        doc="planes (slabs), lines (cylinders; strips in the plane), points_on_planes, "
        "points_on_lines, lines_in_planes or points_on_lines_in_planes",
        kind="str",
    )
    radius: Distribution = param(
        Constant(1.0),
        doc="Radius of the balls dilating the flats or centred on the points",
        kind="distribution",
        unit="length",
    )
    density: float | None = param(
        None,
        doc="Density of the first flats: area of the planes per unit volume, or length of "
        "the lines per unit volume (per unit area in the plane)",
        unit="1/length",
    )
    volume_fraction: float | None = param(
        None, doc="Volume fraction of the union (sets the density of the first flats)",
        kind="fraction",
    )  # fmt: skip
    line_density: float | None = param(
        None, doc="Length of the lines per unit area of each plane (lines in planes)",
        unit="1/length",
    )  # fmt: skip
    point_density: float | None = param(
        None,
        doc="Points per unit length of line, or per unit area of plane (points varieties)",
        unit="1/length",
    )
    dimension: int = param(
        3, doc="3, or 2: the model of the plane (x, y), extruded along z", kind="int"
    )

    def _validate(self) -> None:
        if self.variety not in VARIETIES:
            raise ValueError(f"variety: one of {', '.join(VARIETIES)}, got {self.variety!r}")
        if self.dimension not in (2, 3):
            raise ValueError("dimension: 2 or 3")
        if self.dimension == 2 and self.variety not in PLANAR:
            raise ValueError(f"dimension 2: variety {' or '.join(PLANAR)}")
        exactly_one("density", self.density, "volume_fraction", self.volume_fraction)
        if self.density is not None:
            check_positive(self.density, "density")
        else:
            check_fraction(self.volume_fraction, "volume_fraction")
        needs_lines = self.variety in ("lines_in_planes", "points_on_lines_in_planes")
        if needs_lines != (self.line_density is not None):
            raise ValueError("line_density: for the lines in planes, and only for them")
        if self.line_density is not None:
            check_positive(self.line_density, "line_density")
        needs_points = self.variety.startswith("points")
        if needs_points != (self.point_density is not None):
            raise ValueError("point_density: for the points varieties, and only for them")
        if self.point_density is not None:
            check_positive(self.point_density, "point_density")

    # -- the closed forms -------------------------------------------------------------

    def _psi(self, r, density: float) -> np.ndarray:
        """``ψ(r) = -log P(B_r misses the union)`` for flats of ``density``."""
        r = np.atleast_1d(np.asarray(r, dtype=float))
        nodes, weights = self.radius.quadrature(32)
        rr = nodes[None, :] + r[:, None]  # the reach R + r
        v, theta = self.variety, self.point_density
        if v == "planes":
            return 2.0 * density * (rr @ weights)
        if v == "lines":
            if self.dimension == 2:
                return 2.0 * density * (rr @ weights)
            return math.pi * density * ((rr * rr) @ weights)
        top = float(rr.max())
        breaks = rr.ravel()

        def chord(t):  # E 2 sqrt((R + r)^2 - t^2)+ at offsets t: (len(r), len(t))
            gap = rr[:, :, None] ** 2 - t[None, None, :] ** 2
            return 2.0 * np.einsum("rkt,k->rt", np.sqrt(np.maximum(gap, 0.0)), weights)

        if v == "points_on_lines" and self.dimension == 2:
            return 2.0 * density * _integral(lambda s: -np.expm1(-theta * chord(s)), breaks, top)
        if v == "points_on_lines":

            def ring(d):
                return 2.0 * math.pi * d * -np.expm1(-theta * chord(d))

            return density * _integral(ring, breaks, top)
        if v == "points_on_planes":

            def disc(t):
                gap = rr[:, :, None] ** 2 - t[None, None, :] ** 2
                area = math.pi * np.einsum("rkt,k->rt", np.maximum(gap, 0.0), weights)
                return -np.expm1(-theta * area)

            return 2.0 * density * _integral(disc, breaks, top)
        la = self.line_density
        if v == "lines_in_planes":
            return 2.0 * density * _integral(lambda t: -np.expm1(-la * chord(t)), breaks, top)

        # points on lines in planes: lines of a plane at the offset t, at s from its foot
        def plane(t):
            out = np.empty((len(r), len(t)))
            for j, tj in enumerate(t):
                reach = np.sqrt(np.maximum(rr * rr - tj * tj, 0.0))  # (len(r), k)

                def line(s, reach=reach):
                    gap = reach[:, :, None] ** 2 - s[None, None, :] ** 2
                    c = 2.0 * np.einsum("rks,k->rs", np.sqrt(np.maximum(gap, 0.0)), weights)
                    return -np.expm1(-theta * c)

                out[:, j] = 2.0 * la * _integral(line, reach.ravel(), top, nodes=24)
            return -np.expm1(-out)

        return 2.0 * density * _integral(plane, breaks, top, nodes=24)

    def flat_density(self) -> float:
        """The density of the first flats (given, or from the volume fraction)."""
        if self.density is not None:
            return float(self.density)
        target = -math.log1p(-self.volume_fraction)
        unit = float(self._psi(0.0, 1.0)[0])
        if self.variety in ("planes", "lines"):  # ψ is linear in the density
            return target / unit
        lo, hi = 0.0, target / unit
        while float(self._psi(0.0, hi)[0]) < target:
            lo, hi = hi, 2.0 * hi
        return float(optimize.brentq(lambda d: float(self._psi(0.0, d)[0]) - target, lo, hi,
                                     xtol=1e-12, rtol=1e-10))  # fmt: skip

    def choquet_capacity(self, element: str, size) -> np.ndarray:
        """``T(K) = P(K hits the union)``: balls of radius ``size`` (discs of the plane for
        ``dimension: 2``), or pairs of points at the distance ``size`` (``2 p - C(h)``,
        for the flats dilated by balls)."""
        size = np.asarray(size, dtype=float)
        if element == "ball":
            out = -np.expm1(-self._psi(size.ravel(), self.flat_density()))
            return out.reshape(size.shape)
        if element == "pair":
            p = float(self.choquet_capacity("ball", 0.0))
            return 2.0 * p - self.covariance(size)
        raise ValueError('element: "ball" or "pair"')

    def covariance(self, h) -> np.ndarray:
        """``C(h) = P(x, x + h in the union)`` of the flats dilated by balls (6.48), ``h``
        in the plane ``(x, y)`` for ``dimension: 2``."""
        if self.variety not in ("planes", "lines"):
            raise ValueError(f"variety {self.variety}: no closed form of the covariance")
        h = np.abs(np.asarray(h, dtype=float))
        density = self.flat_density()
        nodes, weights = self.radius.quadrature(32)
        q = math.exp(-float(self._psi(0.0, density)[0]))
        two_r = 2.0 * nodes
        hh = h[..., None]
        if self.variety == "planes" or self.dimension == 2:
            if self.dimension == 2:  # normals of uniform angles: E (2R - h |cos φ|)+
                phi0 = np.arccos(np.minimum(1.0, two_r / np.maximum(hh, 1e-300)))
                seg = 2.0 / math.pi * (two_r * (0.5 * math.pi - phi0) - hh * (1.0 - np.sin(phi0)))
            else:  # uniform cosines: E (2R - h c)+
                seg = np.where(hh <= two_r, two_r - 0.5 * hh,
                               two_r * two_r / (2.0 * np.maximum(hh, 1e-300)))  # fmt: skip
            shared = seg @ weights
        else:  # the cosine c of h to the line, uniform; the discs meet for c > c0
            x, w = _legendre(64)
            c0 = np.sqrt(np.maximum(0.0, 1.0 - (two_r / np.maximum(hh, 1e-300)) ** 2))
            c = c0[..., None] + (1.0 - c0[..., None]) * (0.5 * x + 0.5)
            across = hh[..., None] * np.sqrt(np.maximum(1.0 - c * c, 0.0))
            k = _disc_covariogram(across, nodes[:, None])
            shared = np.einsum("...kc,c,...k,k->...", k, 0.5 * w, 1.0 - c0, weights)
        return 1.0 - 2.0 * q + q * q * np.exp(density * shared)

    def specific_surface(self) -> float:
        """``S_V = T'(0)``: the area of the boundary of the union per unit volume."""
        density = self.flat_density()
        q = math.exp(-float(self._psi(0.0, density)[0]))
        v = self.variety
        if v == "planes" or (v == "lines" and self.dimension == 2):
            return 2.0 * density * q
        if v == "lines":
            return 2.0 * math.pi * self.radius.moment(1) * density * q
        eps = 1e-4 * max(self.radius.moment(1), 1e-12)
        psi = self._psi(np.array([0.0, eps, 2.0 * eps]), density)
        return q * float(-3.0 * psi[0] + 4.0 * psi[1] - psi[2]) / (2.0 * eps)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        density = self.flat_density()
        q = math.exp(-float(self._psi(0.0, density)[0]))
        v, dim = self.variety, self.dimension
        first = "lines" if (v.endswith("lines") and "planes" not in v) else "planes"
        if dim == 2:
            theta = density / math.pi
            exponent = 0.5
        elif first == "planes":
            theta = density / (2.0 * math.pi)
            exponent = 1.0 / 3.0
        else:
            theta = density / math.pi
            exponent = 2.0 / 3.0
        out = {
            "density": density,
            "theta_jeulin": theta,
            "volume_fraction": 1.0 - q,
            "specific_surface": self.specific_surface(),
            "integral_range": math.inf,
            "variance_exponent": exponent,
        }
        grains = self.grain_intensity()
        if grains is not None:
            out["grain_intensity"] = grains
        if self.line_density is not None:
            out["line_length_density"] = density * self.line_density
        return out

    def grain_intensity(self) -> float | None:
        """The mean number of balls per unit volume (per unit area in the plane) on the
        points varieties."""
        if self.point_density is None:
            return None
        density = self.flat_density()
        if self.variety == "points_on_lines_in_planes":
            return density * self.line_density * self.point_density
        return density * self.point_density

    def expected_count(self, domain: Domain) -> float | None:
        """The mean number of balls centred in the box (points varieties), or of flats
        hitting it (``S_V`` times its mean width, ``L_V S / 4``; in the plane, ``L_A`` times
        the perimeter over ``π``)."""
        grains = self.grain_intensity()
        if grains is not None:
            area = domain.size[0] * domain.size[1]
            return grains * (area if self.dimension == 2 else domain.volume)
        density = self.flat_density()
        if self.dimension == 2:
            return density * 2.0 * (domain.size[0] + domain.size[1]) / math.pi
        if self.variety == "lines":
            return density * domain.surface_area / 4.0
        return density * 0.5 * float(np.sum(domain.lengths))  # mean width of a box

    # -- realizations ------------------------------------------------------------------

    def generate(self, domain: Domain, seed: SeedLike = None) -> Microstructure:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        density = self.flat_density()
        rmax = float(self.radius.upper())
        kwargs = {"model": self, "seed": seed_info}
        if self.dimension == 2:
            return self._generate_planar(domain, rng, density, rmax, kwargs)
        centre = domain.center
        rho = 0.5 * domain.diagonal + rmax
        v = self.variety
        if v == "lines":
            points, directions, half = _lines_in_ball(rng, density, rho)
            radii = self.radius.sample(rng, len(points))
            segments = Segments(centre + points - half[:, None] * directions,
                                centre + points + half[:, None] * directions, radii,
                                round_caps=True)  # fmt: skip
            return PrimitiveUnion(domain, segments=segments, **kwargs)
        if v == "points_on_lines":
            points, directions, half = _lines_in_ball(rng, density, rho)
            centres = _points_on_chords(rng, centre + points, directions, half,
                                        self.point_density)  # fmt: skip
            return self._spheres(domain, rng, centres, kwargs)
        # planes hitting the ball
        n = int(rng.poisson(2.0 * density * rho))
        normals = uniform_unit_vectors(rng, n).reshape(n, 3)
        t = rng.uniform(-rho, rho, n)
        if v == "planes":
            radii = self.radius.sample(rng, n)
            keep = np.abs(t) <= 0.5 * domain.diagonal + radii
            return SlabUnion(domain, normals[keep], (t + normals @ centre)[keep], radii[keep],
                             **kwargs)  # fmt: skip
        e1, e2 = orthonormal_basis(normals)
        feet = centre + t[:, None] * normals
        reach = np.sqrt(np.maximum(rho * rho - t * t, 0.0))  # the radii of the sections
        if v == "points_on_planes":
            counts = rng.poisson(self.point_density * math.pi * reach * reach)
            idx = np.repeat(np.arange(n), counts)
            radial = reach[idx] * np.sqrt(rng.random(len(idx)))
            phi = rng.uniform(0.0, 2.0 * math.pi, len(idx))
            centres = (feet[idx] + (radial * np.cos(phi))[:, None] * e1[idx]
                       + (radial * np.sin(phi))[:, None] * e2[idx])  # fmt: skip
            return self._spheres(domain, rng, centres, kwargs)
        # lines in the planes: those hitting each section disc
        counts = rng.poisson(self.line_density * 2.0 * reach)
        idx = np.repeat(np.arange(n), counts)
        psi = rng.uniform(0.0, math.pi, len(idx))
        along = np.cos(psi)[:, None] * e1[idx] + np.sin(psi)[:, None] * e2[idx]
        across = -np.sin(psi)[:, None] * e1[idx] + np.cos(psi)[:, None] * e2[idx]
        s = reach[idx] * rng.uniform(-1.0, 1.0, len(idx))
        half = np.sqrt(np.maximum(reach[idx] ** 2 - s * s, 0.0))
        mid = feet[idx] + s[:, None] * across
        if v == "lines_in_planes":
            radii = self.radius.sample(rng, len(idx))
            segments = Segments(mid - half[:, None] * along, mid + half[:, None] * along, radii,
                                round_caps=True)  # fmt: skip
            return PrimitiveUnion(domain, segments=segments, **kwargs)
        centres = _points_on_chords(rng, mid, along, half, self.point_density)
        return self._spheres(domain, rng, centres, kwargs)

    def _spheres(self, domain: Domain, rng, centres, kwargs) -> PrimitiveUnion:
        centres = np.asarray(centres, dtype=float).reshape(-1, 3)
        radii = self.radius.sample(rng, len(centres))
        keep = domain.distance_to_box(centres) <= radii
        return PrimitiveUnion(domain, spheres=Spheres(centres[keep], radii[keep]), **kwargs)

    def _generate_planar(self, domain: Domain, rng, density: float, rmax: float, kwargs):
        lx, ly, _ = domain.size
        centre = domain.center
        rho = 0.5 * math.hypot(lx, ly) + rmax
        n = int(rng.poisson(2.0 * density * rho))
        phi = rng.uniform(0.0, math.pi, n)
        normals = np.column_stack([np.cos(phi), np.sin(phi), np.zeros(n)])
        s = rng.uniform(-rho, rho, n)
        if self.variety == "lines":
            radii = self.radius.sample(rng, n)
            keep = np.abs(s) <= 0.5 * math.hypot(lx, ly) + radii
            return SlabUnion(domain, normals[keep], (s + normals @ centre)[keep], radii[keep],
                             **kwargs)  # fmt: skip
        along = np.column_stack([-np.sin(phi), np.cos(phi), np.zeros(n)])
        half = np.sqrt(np.maximum(rho * rho - s * s, 0.0))
        mid = centre + s[:, None] * normals
        mid[:, 2] = centre[2]
        centres = _points_on_chords(rng, mid, along, half, self.point_density)
        radii = self.radius.sample(rng, len(centres))
        flat = centres.copy()
        flat[:, 2] = centre[2]
        keep = domain.distance_to_box(flat) <= radii
        centres, radii = centres[keep], radii[keep]
        lo, hi = domain.lower[2] - radii - 1.0, domain.upper[2] + radii + 1.0
        a = np.column_stack([centres[:, :2], lo])
        b = np.column_stack([centres[:, :2], hi])
        return PrimitiveUnion(domain, segments=Segments(a, b, radii, round_caps=True), **kwargs)


def _lines_in_ball(rng, density: float, rho: float):
    """Isotropic Poisson lines of length density ``density`` hitting the ball of radius
    ``rho`` about the origin: their points closest to it, directions and half chords."""
    n = int(rng.poisson(density * math.pi * rho * rho))
    directions = uniform_unit_vectors(rng, n).reshape(n, 3)
    e1, e2 = orthonormal_basis(directions)
    radial = rho * np.sqrt(rng.random(n))
    phi = rng.uniform(0.0, 2.0 * math.pi, n)
    points = (radial * np.cos(phi))[:, None] * e1 + (radial * np.sin(phi))[:, None] * e2
    half = np.sqrt(np.maximum(rho * rho - radial * radial, 0.0))
    return points, directions, half


def _points_on_chords(rng, mids, directions, half, theta: float) -> np.ndarray:
    """Poisson points of ``theta`` per unit length on the chords ``mid + τ u``, ``|τ| <=
    half``."""
    counts = rng.poisson(theta * 2.0 * half)
    idx = np.repeat(np.arange(len(half)), counts)
    tau = half[idx] * rng.uniform(-1.0, 1.0, len(idx))
    return mids[idx] + tau[:, None] * directions[idx]
