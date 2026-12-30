"""Boolean models of random aggregates (Jeulin 2021, §14.2.5, exercise 14.3.1).

The primary grains are aggregates, non-convex and possibly not connected, implanted on
Poisson germs as in any Boolean model:

* ``construction="cut"``: a stationary random set ``A`` (the phase of another model: a
  Boolean model, a Gaussian excursion...) cut by a ball ``B`` of random radius, each grain
  an independent realization: ``A' = A ∩ B``. Then ``P(K ⊂ A') = P(K ⊂ A) P(K ⊂ B)``
  (14.28): ``E μ(A') = p E V(B)`` and the covariogram ``K_A'(h) = C(h) K_B(h)``
  (14.29), ``C`` the covariance of ``A``;
* ``construction="germs"``: the spheres of a Boolean model whose germs fall in a ball
  ``B'`` (the aggregates of §14.2.5 built from a Boolean model): ``E μ(A ⊕ Ǩ) =
  ∫ (1 - exp(-θ μ(B' ∩ (Ǎ' ⊕ K_x)))) dx`` (14.33), for spheres ``A'`` and balls ``K``
  the integral of a lens.

The Boolean model of the aggregates has ``q = exp(-θ_a E μ(A'))``, its covariance ``q²
exp(θ_a K_A'(h))`` (cut), and the capacities of balls ``1 - exp(-θ_a E μ(A' ⊕ B_r))``
(germs).

The construction ``germs`` is also the Cox Boolean model whose intensity is a dilution random
function, the number of balls ``B'`` over each point times the intensity of the spheres
(Jeulin 2021, exercise 15.12.1, p. 551-552): a Poisson cluster random set. Its Choquet
capacity is ``log Q(K) = -θ_a ∫ (1 - exp(-θ μ((A' ⊕ Ǩ)_x ∩ B'))) dx``; for two points ``0, h``
the measure of the ball ``B'`` about ``x`` within the union of the spheres about them is that
of the two lenses less that of the triple intersection, sliced across the axis of ``h``
(the area of two discs), so that the covariance of the union follows
(:meth:`BooleanAggregates.covariance`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy import integrate
from scipy.spatial import cKDTree

from morphogen import theory
from morphogen._utils import check_fraction, check_positive, exactly_one
from morphogen.distributions import Constant, Distribution, _has_tail, _size_quadrature
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import (
    Microstructure,
    Model,
    model_from_config,
    param,
    register,
    register_kind,
)
from morphogen.seeding import SeedLike, make_rng

CONSTRUCTIONS = ("cut", "germs")


def _disc_overlap(a, b, d):
    """The area of the intersection of discs of radii ``a``, ``b``, centres ``d`` apart."""
    a, b, d = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float),
                                  np.asarray(d, float))  # fmt: skip
    small = np.minimum(a, b)
    out = np.where(d <= np.abs(a - b), math.pi * small**2, 0.0)
    part = (d > np.abs(a - b)) & (d < a + b) & (a > 0.0) & (b > 0.0)
    dd = np.where(part, d, 1.0)
    aa = np.where(part, a, 1.0)
    bb = np.where(part, b, 1.0)
    c1 = np.clip((dd * dd + aa * aa - bb * bb) / (2.0 * dd * aa), -1.0, 1.0)
    c2 = np.clip((dd * dd + bb * bb - aa * aa) / (2.0 * dd * bb), -1.0, 1.0)
    tri = np.clip((-dd + aa + bb) * (dd + aa - bb) * (dd - aa + bb) * (dd + aa + bb), 0.0, None)
    v = aa * aa * np.arccos(c1) + bb * bb * np.arccos(c2) - 0.5 * np.sqrt(tri)
    return np.where(part, v, np.where((a > 0.0) & (b > 0.0), out, 0.0))


def _triple(big, r, h, rho, z, nodes: int = 24):
    """The volume of ``B_big(x) ∩ B_r(0) ∩ B_r(h e_z)``, ``x`` at the distance ``rho`` from
    the axis and the height ``z``: in each plane across the axis, the disc of the two small
    balls (the smaller of two concentric discs) and that of the large one."""
    lo, hi = max(h - r, -r), min(r, h + r)
    if hi <= lo:
        return np.zeros(np.shape(rho))
    t, w = np.polynomial.legendre.leggauss(nodes)
    t = lo + 0.5 * (hi - lo) * (t + 1.0)
    w = 0.5 * (hi - lo) * w
    a = np.sqrt(np.clip(np.minimum(r * r - t * t, r * r - (t - h) ** 2), 0.0, None))
    b = np.sqrt(np.clip(big * big - (t[None, None, :] - np.asarray(z)[..., None]) ** 2, 0.0,
                        None))  # fmt: skip
    area = _disc_overlap(a[None, None, :], b, np.asarray(rho)[..., None])
    return np.sum(area * w, axis=-1)


def _lens(r1, r2, d):
    """The volume of the intersection of balls of radii ``r1``, ``r2``, centres ``d`` apart."""
    r1, r2, d = np.broadcast_arrays(np.asarray(r1, float), np.asarray(r2, float),
                                    np.asarray(d, float))  # fmt: skip
    small = np.minimum(r1, r2)
    out = np.where(d <= np.abs(r1 - r2), 4.0 / 3.0 * math.pi * small**3, 0.0)
    part = (d > np.abs(r1 - r2)) & (d < r1 + r2)
    dd = np.where(part, d, 1.0)
    v = (math.pi * (r1 + r2 - dd) ** 2
         * (dd * dd + 2.0 * dd * (r1 + r2) - 3.0 * (r1 - r2) ** 2) / (12.0 * dd))  # fmt: skip
    return np.where(part, v, out)


def _distances(big, g, most: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights over the distances to the centre of a ball ``big`` up
    to its last lens with balls of radii ``g``: 72 or more, in the intervals (``most`` at
    most) between the distances where one of the lenses begins or is the whole small ball."""
    ends = np.unique(np.concatenate([np.abs(big - g), big + g]))
    ends = np.concatenate([[0.0], ends[:: -math.ceil(len(ends) / most)][::-1]])
    x, w = np.polynomial.legendre.leggauss(max(3, 72 // (len(ends) - 1)))
    half = 0.5 * np.diff(ends)[:, None]
    return (ends[:-1, None] + half * (1.0 + x)).ravel(), (half * w).ravel()


@register_kind
class AggregateUnion(Microstructure):
    """Phase 1 is the union of aggregates: balls ``B(c_g, R_g)`` cut out of independent
    realizations of an inner model (``cut``), or unions of spheres whose centres lie in
    those balls (``germs``)."""

    kind = "aggregate_union"

    def __init__(self, domain: Domain, centres, radii, *, construction: str,
                 inner: dict | None = None, inner_phase: int = 1, key: int = 0,
                 sphere_centres=None, sphere_radii=None, counts=None,
                 **kwargs) -> None:  # fmt: skip
        super().__init__(domain, **kwargs)
        self.centres = np.ascontiguousarray(centres, dtype=float).reshape(-1, 3)
        self.radii = np.ascontiguousarray(radii, dtype=float).reshape(-1)
        self.construction = str(construction)
        self.inner = inner
        self.inner_phase = int(inner_phase)
        self.key = int(key)
        self.sphere_centres = np.ascontiguousarray(
            sphere_centres if sphere_centres is not None else np.empty((0, 3)), dtype=float
        ).reshape(-1, 3)
        self.sphere_radii = np.ascontiguousarray(
            sphere_radii if sphere_radii is not None else np.empty(0), dtype=float
        ).reshape(-1)
        self.counts = np.ascontiguousarray(
            counts if counts is not None else np.zeros(len(self.radii), dtype=np.int64),
            dtype=np.int64,
        ).reshape(-1)
        self.starts = np.concatenate([[0], np.cumsum(self.counts)]).astype(np.int64)
        self._inner_model = model_from_config(inner) if inner is not None else None
        self._realizations: dict[int, Microstructure] = {}

    def __len__(self) -> int:
        return len(self.radii)

    def realization(self, g: int) -> Microstructure:
        """The inner model's realization of the aggregate ``g`` (``cut``), in a box about
        the origin of the edge of its ball."""
        if g not in self._realizations:
            r = float(self.radii[g])
            box = Domain(size=(2.0 * r,) * 3, origin=(-r, -r, -r), periodic=False)
            seed = (self.key * 1000003 + int(g) * 7919) % (2**62)
            self._realizations[g] = self._inner_model.generate(box, seed=seed)
        return self._realizations[g]

    def _reach(self) -> float:
        extra = float(self.sphere_radii.max()) if len(self.sphere_radii) else 0.0
        return float(self.radii.max()) + extra if len(self.radii) else 0.0

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """The implicit function of the union: the minimum over the aggregates of the
        distance to their spheres (``germs``, exact), or of ``max(|x - c| - R, φ_A)``
        (``cut``, ``φ_A`` that of the inner phase)."""
        if not np.isfinite(reach):
            reach = 0.1 * float(self.domain.lengths.min())
        pts = np.ascontiguousarray(points, dtype=float).reshape(-1, 3)
        out = np.full(len(pts), float(reach))
        if not len(self) or not len(pts):
            return out
        if self.domain.periodic:
            tree = cKDTree(self.domain.wrap(pts) - self.domain.lower, boxsize=self.domain.lengths)
            centres = np.mod(self.centres - self.domain.lower, self.domain.lengths)
        else:
            tree = cKDTree(pts)
            centres = self.centres
        extra = float(self.sphere_radii.max()) if len(self.sphere_radii) else 0.0
        for g in range(len(self)):
            near = tree.query_ball_point(centres[g], self.radii[g] + extra + reach)
            if not near:
                continue
            idx = np.asarray(near)
            local = pts[idx] - self.centres[g]
            if self.domain.periodic:
                local -= np.round(local / self.domain.lengths) * self.domain.lengths
            if self.construction == "germs":
                s, e = self.starts[g], self.starts[g + 1]
                if e == s:
                    continue
                d = np.linalg.norm(local[:, None, :] - (self.sphere_centres[s:e] - self.centres[g])
                                   [None, :, :], axis=2) - self.sphere_radii[s:e]  # fmt: skip
                value = d.min(axis=1)
            else:
                inner = self.realization(g)
                phi = inner.phase_level_sets_at(local, reach)[self.inner_phase]
                value = np.maximum(np.linalg.norm(local, axis=1) - self.radii[g], phi)
            out[idx] = np.minimum(out[idx], value)
        return np.clip(out, -reach, reach)

    def contains(self, points) -> np.ndarray:
        return self.level_set_at(points, reach=1.0) <= 0.0

    def _grid_points(self, grid: Grid) -> np.ndarray:
        axes = [grid.centers(a) for a in range(3)]
        return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        if ss == 1:
            inside = self.contains(self._grid_points(grid)).reshape(grid.shape)
            return VoxelImage.from_grid(inside.astype(np.uint8), grid, name="phase",
                                        metadata=self.image_metadata())  # fmt: skip
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        inside = self.contains(self._grid_points(fine)).reshape(fine.shape).astype(np.float32)
        nx, ny, nz = grid.shape
        data = inside.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        band = 4.0 * float(grid.spacing.max())
        data = self.level_set_at(self._grid_points(grid), band).reshape(grid.shape)
        return VoxelImage.from_grid(data.astype(np.float32), grid, name="level_set",
                                    metadata=self.image_metadata())  # fmt: skip

    def summary(self) -> dict:
        return {"n_aggregates": len(self), "n_spheres": int(self.counts.sum())}

    def _geometry(self) -> dict:
        return {"centres": self.centres.tolist(), "radii": self.radii.tolist(),
                "construction": self.construction, "inner": self.inner,
                "inner_phase": self.inner_phase, "key": self.key,
                "sphere_centres": self.sphere_centres.tolist(),
                "sphere_radii": self.sphere_radii.tolist(),
                "counts": self.counts.tolist()}  # fmt: skip

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        return cls(domain, geometry["centres"], geometry["radii"],
                   construction=geometry["construction"], inner=geometry["inner"],
                   inner_phase=geometry["inner_phase"], key=geometry["key"],
                   sphere_centres=geometry["sphere_centres"],
                   sphere_radii=geometry["sphere_radii"], counts=geometry["counts"],
                   **kwargs)  # fmt: skip


@register
@dataclass(frozen=True)
class BooleanAggregates(Model):
    """Boolean model of random aggregates (Jeulin 2021, §14.2.5): balls of random radii
    cut out of independent realizations of a stationary random set (``cut``: the phase
    ``inner_phase`` of the model ``inner``), or the spheres of a Boolean model whose germs
    fall in those balls (``germs``), implanted on Poisson germs. Give the intensity of the
    aggregates or the volume fraction; the theory gives the fraction, the covariance
    (``cut``) and the capacities of balls (``germs``)."""

    name = "boolean_aggregates"
    phases: ClassVar[dict[int, str]] = {0: "matrix", 1: "aggregates"}
    count_label = "aggregates"

    radius: Distribution = param(
        Constant(2.0), doc="Radius of the balls that bound the aggregates",
        kind="distribution", unit="length",
    )  # fmt: skip
    construction: str = param("germs", doc="cut (a random set cut by the balls) or germs "
                              "(spheres whose germs lie in the balls)", kind="str")  # fmt: skip
    inner: Model | None = param(
        None, doc="cut: the model of the stationary random set", kind="model"
    )
    inner_phase: int = param(1, doc="cut: the phase of the inner model kept", kind="int")
    grain_radius: Distribution = param(
        Constant(0.5), doc="germs: radius of the spheres", kind="distribution", unit="length"
    )
    grain_intensity: float = param(
        1.0, doc="germs: spheres per unit volume in a ball", unit="1/length^3"
    )
    volume_fraction: float | None = param(None, doc="Volume fraction of the union", kind="fraction")
    intensity: float | None = param(None, doc="Aggregates per unit volume", unit="1/length^3")

    def _validate(self) -> None:
        if self.construction not in CONSTRUCTIONS:
            raise ValueError(f"construction: one of {', '.join(CONSTRUCTIONS)}")
        if self.construction == "cut" and self.inner is None:
            raise ValueError("construction cut: an inner model (the random set cut)")
        check_positive(self.grain_intensity, "grain_intensity")
        exactly_one("volume_fraction", self.volume_fraction, "intensity", self.intensity)
        if self.volume_fraction is not None:
            check_fraction(self.volume_fraction, "volume_fraction")
        else:
            check_positive(self.intensity, "intensity")

    # -- the closed forms -------------------------------------------------------------

    def _inner_fraction(self) -> float:
        p = float(self.inner.theory()["volume_fraction"])
        return p if self.inner_phase == 1 else 1.0 - p

    @property
    def _tails(self) -> bool:
        """``germs``: whether the law of the radius of the aggregates or the grains has a tail."""
        return _has_tail(self.radius) or _has_tail(self.grain_radius)

    def dilated_measure(self, r=0.0) -> float:
        """``E μ(A' ⊕ B_r)`` of an aggregate: (14.33) for ``germs`` (the integral of the
        lens of the ball of the aggregate and of the dilated sphere), ``p E V(B)`` for
        ``cut`` and ``r = 0`` (14.29)."""
        x, w = _size_quadrature(self.radius, 64)
        w = w / np.sum(w)
        if self.construction == "cut":
            if r:
                raise NotImplementedError("cut: the measure of the aggregates only (r = 0)")
            return self._inner_fraction() * float(np.sum(w * 4.0 / 3.0 * math.pi * x**3))
        gx, gw = _size_quadrature(self.grain_radius, 32)
        gw = gw / np.sum(gw)
        theta = self.grain_intensity
        total = 0.0
        if self._tails:  # the widest grains, few, reach far: a rule between their lenses
            for big, wb in zip(x, w, strict=True):
                d, wd = _distances(big, gx + r, 96)
                lens = np.sum(gw * _lens(big, gx + r, d[:, None]), axis=-1)
                total += wb * np.sum(wd * 4.0 * math.pi * d * d * -np.expm1(-theta * lens))
            return float(total)
        for big, wb in zip(x, w, strict=True):
            reach = big + float(gx.max()) + r

            def f(d, big=big):
                lens = np.sum(gw * _lens(big, gx + r, d))
                return 4.0 * math.pi * d * d * (1.0 - math.exp(-theta * lens))

            total += wb * integrate.quad(f, 0.0, reach, limit=200)[0]
        return float(total)

    @property
    def theta(self) -> float:
        if self.intensity is not None:
            return float(self.intensity)
        return -math.log1p(-self.volume_fraction) / self.dilated_measure()

    def pair_measure(self, h) -> float:
        """``germs``: ``E μ(A' ⊕ Ǩ)`` of an aggregate for the two points ``K = {0, h}``, the
        integral over its centre ``x`` (cylindrical about the axis of ``h``) of ``1 -
        exp(-θ E_r μ(B'_x ∩ (B_r(0) ∪ B_r(h))))`` (exercise 15.12.1); the triple intersection
        ``B'_x ∩ B_r(0) ∩ B_r(h)`` sliced across the axis, two discs in each plane; twice the
        measure of an aggregate less :meth:`_covariogram` for laws with a tail."""
        h = abs(float(h))
        if self._tails:
            return 2.0 * self.dilated_measure() - self._covariogram(h)
        theta = self.grain_intensity
        x, w = self.radius.quadrature(24)
        w = np.asarray(w, dtype=float) / np.sum(w)
        gx, gw = self.grain_radius.quadrature(12)
        gx, gw = np.asarray(gx, dtype=float), np.asarray(gw, dtype=float) / np.sum(gw)
        nodes, weights = np.polynomial.legendre.leggauss(48)
        total = 0.0
        for big, wb in zip(np.asarray(x, dtype=float), w, strict=True):
            reach = big + float(gx.max())
            rho = 0.5 * reach * (nodes + 1.0)
            wr = 0.5 * reach * weights
            span = h + 2.0 * reach  # two panels of Gauss-Legendre along the axis
            z = -reach + 0.25 * span * (np.concatenate([nodes, nodes + 2.0]) + 1.0)
            wz = 0.25 * span * np.concatenate([weights, weights])
            rr, zz = np.meshgrid(rho, z, indexing="ij")
            mean = np.zeros(rr.shape)
            for r, wg in zip(gx, gw, strict=True):
                d0 = np.hypot(rr, zz)
                d1 = np.hypot(rr, zz - h)
                m = _lens(big, r, d0) + _lens(big, r, d1) - _triple(big, r, h, rr, zz)
                mean += wg * m
            inner = 1.0 - np.exp(-theta * mean)
            total += wb * float(np.sum(2.0 * math.pi * rr * inner * wr[:, None] * wz[None, :]))
        return total

    def _covariogram(self, h: float) -> float:
        """``germs``: ``E μ(A' ∩ (A' + h))``, the integral over the centre of the ball of the
        probability that the union of the grains covers both points, ``(1 - e_0)(1 - e_h) +
        e_0 e_h (exp(θ T) - 1)`` (``e`` the probabilities to miss each point, ``T`` the mean
        triple intersection of :meth:`pair_measure`): twice that of the centres nearer to 0,
        in spherical coordinates about it, on the distances of :func:`_distances`."""
        theta = self.grain_intensity
        x, w = _size_quadrature(self.radius, 24)
        gx, gw = _size_quadrature(self.grain_radius, 18)
        w, gw = w / np.sum(w), gw / np.sum(gw)
        nodes, weights = np.polynomial.legendre.leggauss(16)
        total = 0.0
        for big, wb in zip(x, w, strict=True):
            d, wd = _distances(big, gx, 24)
            half = 0.5 * (1.0 + np.minimum(0.5 * h / d, 1.0))  # the cosines from -1 to h / 2 d
            c = half[:, None] * (nodes + 1.0) - 1.0
            rho, z = d[:, None] * np.sqrt(np.maximum(1.0 - c * c, 0.0)), d[:, None] * c
            far = np.hypot(rho, h - z)
            near = np.sum(gw * _lens(big, gx, d[:, None]), axis=-1)[:, None]
            other, both = np.zeros(c.shape), np.zeros(c.shape)
            for r, wg in zip(gx, gw, strict=True):
                other += wg * _lens(big, r, far)
                if h < 2.0 * r:
                    both += wg * _triple(big, r, h, rho, z)
            e0, eh = np.exp(-theta * near), np.exp(-theta * other)
            cover = (1.0 - e0) * (1.0 - eh) + e0 * eh * np.expm1(theta * both)
            total += wb * float(np.sum((wd * d * d * half)[:, None] * weights * cover))
        return 4.0 * math.pi * total

    def covariance(self, h) -> np.ndarray:
        """``cut``: ``C(h) = 1 - 2q + q² exp(θ_a C_A(h) E K_B(h))`` (14.29), ``C_A`` the
        covariance of the inner phase; ``germs``: ``C(h) = 1 - 2q + exp(-θ_a E μ(A' ⊕
        {0, h}))`` (exercise 15.12.1, :meth:`pair_measure`)."""
        if self.construction == "germs":
            hs = np.abs(np.atleast_1d(np.asarray(h, dtype=float)))
            theta = self.theta
            q = math.exp(-theta * self.dilated_measure())
            out = np.array([1.0 - 2.0 * q + math.exp(-theta * self.pair_measure(v)) for v in hs])
            return out.reshape(np.shape(h)) if np.ndim(h) else out[0]
        h = np.abs(np.asarray(h, dtype=float))
        c = np.asarray(self.inner.covariance(h), dtype=float)
        if self.inner_phase == 0:
            p = float(self.inner.theory()["volume_fraction"])
            c = 1.0 - 2.0 * p + c
        x, w = _size_quadrature(self.radius, 64)
        w = w / np.sum(w)
        kb = np.sum(w * theory.sphere_covariogram(h[..., None], x), axis=-1)
        theta = self.theta
        q = math.exp(-theta * self.dilated_measure())
        return 1.0 - 2.0 * q + q * q * np.exp(theta * c * kb)

    def capacity(self, r) -> np.ndarray:
        """``germs``: ``T(B_r) = 1 - exp(-θ_a E μ(A' ⊕ B_r))``, the probability that a ball
        of radius ``r`` hits the union (14.31)–(14.33)."""
        r = np.atleast_1d(np.asarray(r, dtype=float))
        theta = self.theta
        return np.array([1.0 - math.exp(-theta * self.dilated_measure(float(v))) for v in r])

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        m = self.dilated_measure()
        return {"intensity": self.theta, "volume_fraction": 1.0 - math.exp(-self.theta * m),
                "mean_aggregate_volume": m}  # fmt: skip

    def expected_count(self, domain: Domain) -> float:
        return self.theta * domain.volume

    # -- realizations ------------------------------------------------------------------

    def generate(self, domain: Domain, seed: SeedLike = None) -> AggregateUnion:
        rng, seed_info = make_rng(seed)
        theta = self.theta
        reach = float(self.radius.upper())
        if self.construction == "germs":
            reach += float(self.grain_radius.upper())
        window = domain if domain.periodic else domain.dilated(reach)
        n = int(rng.poisson(theta * window.volume))
        centres = window.lower + rng.random((n, 3)) * window.lengths
        radii = self.radius.sample(rng, n)
        key = int(rng.integers(0, 2**62))
        if self.construction == "cut":
            return AggregateUnion(domain, centres, radii, construction="cut",
                                  inner=self.inner.to_config(), inner_phase=self.inner_phase,
                                  key=key, model=self, seed=seed_info)  # fmt: skip
        spheres, sizes, counts = [], [], []
        for c, big in zip(centres, radii, strict=True):
            k = int(rng.poisson(self.grain_intensity * 4.0 / 3.0 * math.pi * big**3))
            u = rng.standard_normal((k, 3))
            u /= np.linalg.norm(u, axis=1)[:, None]
            spheres.append(c + u * (big * rng.random(k) ** (1.0 / 3.0))[:, None])
            sizes.append(self.grain_radius.sample(rng, k))
            counts.append(k)
        return AggregateUnion(
            domain, centres, radii, construction="germs", key=key,
            sphere_centres=np.vstack(spheres) if spheres else np.empty((0, 3)),
            sphere_radii=np.concatenate(sizes) if sizes else np.empty(0),
            counts=np.asarray(counts, dtype=np.int64), model=self, seed=seed_info,
        )  # fmt: skip
