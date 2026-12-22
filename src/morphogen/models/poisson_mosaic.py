"""Poisson mosaics: the cells of a Poisson hyperplane tessellation of space, each of a
phase drawn independently (Matheron 1975; Jeulin 2021, §8.5), in any dimension.

**Poisson hyperplanes.** A stationary Poisson process of hyperplanes ``{x: u . x = t}`` of
``R^n`` has an intensity ``γ``, the mean ``(n - 1)``-volume of its hyperplanes per unit
volume (their surface density ``S_V`` in space, length ``L_A`` in the plane), and an even
law ``φ`` of their unit normals: the hyperplanes of normal ``u`` hitting a segment ``[x, x +
h]`` are those of ``t`` between ``u . x`` and ``u . (x + h)``, so that their number is
Poisson of mean ``λ(h) |h|`` with

``λ(v) = γ E_φ|u . v|``, along the direction ``v``;

``λ = c_n γ`` for isotropic normals, ``c_n = 2 κ_(n-1) / (n κ_n) = Γ(n/2) / (√π Γ((n+1)/2))``
(``κ_n`` the volume of the unit ball: ``c_2 = 2/π``, ``c_3 = 1/2``), the relation ``P_L = c_n
S_V`` of stereology. The hyperplanes cut space into convex cells, the Poisson polygons of
the plane and polyhedra of space (Miles 1964, 1972). Their vertices, ``n`` hyperplanes each,
have the intensity

``N_V = γ^n / n! E|det(u_1, ..., u_n)|``, ``κ_n (λ / 2)^n`` for isotropic normals,

as many as the cells: every hyperplane tessellation in general position has ``C(n, k)
N_V`` faces of dimension ``k`` per unit volume, and its typical cell ``2^(n-k) C(n, k)``
faces of dimension ``k`` on average (Schneider & Weil 2008, Thm 10.3.1): 4 sides in the
plane; 8 vertices, 12 edges and 6 faces in space, as a cube. The mean volume of the
typical cell is ``1 / N_V``, its mean surface ``2 γ / N_V``; the mean volume of the cell
holding a given point (its volume-weighted mean) is

``E V_0 = ∫ exp(-λ(h) |h|) dh = (n - 1)! ∫_(S^(n-1)) λ(v)^-n dv``, ``n! κ_n / λ^n``
isotropic (``8 π / λ^3`` in space, ``2 π / λ^2`` in the plane).

The number of cells meeting a box of edges ``L_a`` is ``Σ_k`` the number of
intersections of ``k`` hyperplanes meeting it (each hyperplane adds the cells its own
arrangement in the box has), of mean ``Σ_k γ^k / k! Σ_(|A| = k) Π_(a ∈ A) L_a
E|det(u_i . e_a)|`` (the projection of the box on the span of ``k`` normals is a zonotope);
for isotropic normals ``Σ_k γ^k / k! E|[u_1..u_k]| κ_k κ_(n-k) / (C(n, k) κ_n) V_k(box)``
(Kubota), ``V_k`` the elementary symmetric functions of the edges: ``1 + γ (a + b + c) / 2 +
π γ^2 (ab + bc + ca) / 16 + π γ^3 abc / 48`` in space.

**The mosaic.** Each cell is of phase ``k`` with the probability ``p_k``, independently
(Matheron 1975, the "mosaic model"). Two points are in the same cell when no hyperplane
separates them, so that the covariance of phase ``k`` is

``C_k(h) = p_k^2 + p_k (1 - p_k) exp(-λ(h) |h|)``,

exponential as a Debye medium's, and its integral range the volume-weighted mean volume
``E V_0`` of the cells. A facet separates cells of the phases ``k`` and ``l`` with the
probability ``2 p_k p_l``: the boundary of phase ``k`` has the density ``S_V = 2 p_k (1 -
p_k) γ``. Along a line, the hyperplanes make a Poisson point process of intensity ``λ``,
its intervals each of phase ``k`` with the probability ``p_k``: the chords of phase ``k``
are exponential, of mean ``1 / (λ (1 - p_k))``, and a segment of length ``l`` lies in it
with the probability ``p_k exp(-λ (1 - p_k) l)`` (its lineal path function). Three points
``x``, ``y``, ``z`` are separated by the hyperplanes of three kinds, those separating one
from the other two, Poisson of means ``μ_x = (λ_xy + λ_xz - λ_yz) / 2`` and the like
(``λ_xy`` the mean number hitting ``[x, y]``): the points lie in 1, 2 or 3 cells as no kind,
one kind or more are present, and ``P(x, y, z in phase k) = E[p_k^N]``.

The union of the closed cells of phase ``k`` has the density of Euler characteristic
``χ_V = -N_V Σ_j (-1)^j C(n, j) q^(2^(n-j))``, ``q = 1 - p_k``: a face of dimension ``j``
borders ``2^(n-j)`` cells and belongs to the union unless all are of other phases
(``N_V p q`` runs per unit length on a line, ``N_A q (2q - 1 - q^3)`` in the plane).

Walls along the hyperplanes (``boundary_thickness`` ``t``) are a Boolean model of slabs:
a point is in no wall with the probability ``exp(-γ t)``, and the walls have the specific
surface ``2 γ exp(-γ t)``.

**Realizations.** The hyperplanes hitting a ball about the box are drawn (their number
Poisson of mean ``2 γ ρ``, ``ρ`` its radius), with a random 64-bit key each; the key of a
cell, the exclusive or of the keys of the hyperplanes on whose positive side it lies,
draws its phase (:mod:`morphogen.kernels.hyperplanes`): any point, alone or among the
voxels of any grid, gets the phase of its cell. Infinite hyperplanes do not wrap around a
periodic box, but those normal to its axes do (``axes``: Poisson cuboids, columns or
layers): each family is then periodic, its keys of zero exclusive or so that the key of a
cell is the same on both sides of each face of the box.

The functions of this module take any dimension; :class:`PoissonMosaic` is the model of
morphoGen's boxes of space (and, with normals in a plane, of prisms of Poisson polygons:
the plane mosaic of the sections of a box one voxel thick).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations, product
from typing import ClassVar

import numpy as np

from morphogen._utils import check_positive
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.kernels import hyperplanes as _kernels
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.orientations import Isotropic, OrientationDistribution, half_sphere
from morphogen.seeding import SeedLike, make_rng

#: Points evaluated at once by the point-wise kernels
_CHUNK = 1 << 20
#: Draws of the Monte Carlo means over laws of normals without a rule of their own
_DRAWS = 1 << 16
#: Draws of the Monte Carlo means of determinants (the volumes spanned by normals)
_DET_DRAWS = 1 << 18


# ----------------------------------------------------------------------------------
# Closed forms in n dimensions


def ball_volume(n: int) -> float:
    """``κ_n = π^(n/2) / Γ(n/2 + 1)``, the volume of the unit ball of ``R^n``."""
    return math.pi ** (0.5 * n) / math.gamma(0.5 * n + 1.0)


def mean_abs_cosine(n: int) -> float:
    """``c_n = E|u . v|`` for a uniform unit vector ``u`` of ``R^n`` and a fixed one:
    ``2 κ_(n-1) / (n κ_n)`` (``2/π`` in the plane, ``1/2`` in space)."""
    return 2.0 * ball_volume(n - 1) / (n * ball_volume(n))


def mean_spanned_volume(k: int, n: int) -> float:
    """``E|[u_1, ..., u_k]|``, the mean ``k``-volume of the parallelotope of ``k``
    independent uniform unit vectors of ``R^n``: the product over ``i < k`` of the mean
    distance of a unit vector to a subspace of dimension ``i``, ``Γ(n/2) Γ((n-i+1)/2) /
    (Γ((n+1)/2) Γ((n-i)/2))`` (``π/8`` for three vectors of space)."""
    out = 1.0
    for i in range(1, int(k)):
        out *= math.exp(
            math.lgamma(0.5 * n) + math.lgamma(0.5 * (n - i + 1))
            - math.lgamma(0.5 * (n + 1)) - math.lgamma(0.5 * (n - i))
        )  # fmt: skip
    return out


def isotropic_cell_intensity(n: int, surface_density: float) -> float:
    """``N_V = γ^n / n! E|[u_1..u_n]|``: the cells (and vertices) per unit volume of
    isotropic Poisson hyperplanes of intensity ``γ``; ``κ_n (λ / 2)^n`` with ``λ = c_n γ``."""
    return float(surface_density) ** n / math.factorial(n) * mean_spanned_volume(n, n)


def euler_density(n: int, cell_intensity: float, fraction: float) -> float:
    """The density of the Euler characteristic of the union of the closed cells of a
    phase of fraction ``p`` of a mosaic of hyperplanes in general position with
    ``cell_intensity`` cells per unit volume: ``-N_V Σ_j (-1)^j C(n, j) q^(2^(n-j))``."""
    q = 1.0 - float(fraction)
    total = sum((-1) ** j * math.comb(n, j) * q ** (2 ** (n - j)) for j in range(n + 1))
    return -float(cell_intensity) * total


def opening_survival(r, surface_density: float, dimension: int = 3) -> np.ndarray:
    """``1 - G(r)``: the volume fraction of the cells of isotropic Poisson planes of surface
    density ``S_V`` kept by the opening of each cell by the balls of radius ``r`` (Jeulin
    2021, §7.6.5, Eqs 7.33–7.35: ``E μ(Π ⊕ B_r) / E μ(Π) · Q(B_r)``, the Steiner polynomial
    of the typical cell over its mean measure times the probability that the ball lies in
    one cell). ``dimension`` 3: the polyhedra, ``λ = S_V / 2`` planes per unit length,
    ``(1 + 4λr + (π²/2) λ²r² + (2π²/9) λ³r³) e^(-4λr)``; 2: the polygons of a plane section,
    of Poisson lines of length density ``L_A = π S_V / 4``, ``(1 + L_A r)² e^(-2 L_A r)``; 1:
    the segments of a line, ``(1 + λr) e^(-λr)`` (the opening by segments of length ``r``).
    The book's Eq. 7.35 writes ``π⁴/6`` for ``π⁴/2`` (in its ``λ_3 = λ/π``) and drops the
    ``1 +`` of the line."""
    r = np.asarray(r, dtype=float)
    lam = 0.5 * float(surface_density)
    if dimension == 3:
        x = lam * r
        return (1.0 + 4.0 * x + 0.5 * math.pi**2 * x**2
                + 2.0 * math.pi**2 / 9.0 * x**3) * np.exp(-4.0 * x)  # fmt: skip
    if dimension == 2:
        la = 0.25 * math.pi * float(surface_density)
        return (1.0 + la * r) ** 2 * np.exp(-2.0 * la * r)
    if dimension == 1:
        return (1.0 + lam * r) * np.exp(-lam * r)
    raise ValueError("dimension: 1, 2 or 3")


def mosaic_covariance(h, chord_intensity: float, fraction: float) -> np.ndarray:
    """``C(h) = p^2 + p (1 - p) exp(-λ |h|)``: the covariance of a phase of fraction ``p``
    of a mosaic of hyperplanes ``λ`` per unit length along ``h``."""
    p = float(fraction)
    return p * p + p * (1.0 - p) * np.exp(-float(chord_intensity) * np.abs(np.asarray(h, float)))


def three_point(lam_xy: float, lam_xz: float, lam_yz: float, fraction: float) -> float:
    """``P(x, y, z in phase k)`` of a mosaic of hyperplanes, from the mean numbers of
    hyperplanes hitting the three sides of the triangle (``λ(h) |h|`` each): those of the
    three kinds that separate one point from the two others are Poisson, of means ``μ_x =
    (λ_xy + λ_xz - λ_yz) / 2`` and the like, and the points lie in 1, 2 or 3 cells as no
    kind, one or more are present."""
    mu = np.array([lam_xy + lam_xz - lam_yz, lam_xy + lam_yz - lam_xz,
                   lam_xz + lam_yz - lam_xy]) / 2.0  # fmt: skip
    if np.any(mu < -1e-12):
        raise ValueError("three_point: the sides do not make a triangle")
    absent = np.exp(-np.maximum(mu, 0.0))
    one = float(np.prod(absent))
    two = float(sum((1.0 - absent[i]) * np.prod(np.delete(absent, i)) for i in range(3)))
    p = float(fraction)
    return p * one + p**2 * two + p**3 * (1.0 - one - two)


def _elementary(values, k: int) -> float:
    """The elementary symmetric function of degree ``k`` of ``values``."""
    e = np.zeros(len(values) + 1)
    e[0] = 1.0
    for v in values:
        e[1:] = e[1:] + v * e[:-1]
    return float(e[k])


# ----------------------------------------------------------------------------------
# Laws of the normals


class _Law:
    """The law of the unit normals of the hyperplanes of ``R^n``: isotropic, discrete
    (directions and weights), or an orientation distribution of space."""

    def __init__(self, n: int, law=None, weights=None):
        self.n = int(n)
        self.isotropic = law is None or isinstance(law, Isotropic)
        self.law = None if self.isotropic else law
        self.directions = self.weights = None
        if law is not None and not isinstance(law, OrientationDistribution):
            d = np.asarray(law, dtype=float).reshape(-1, self.n)
            norms = np.linalg.norm(d, axis=1)
            if np.any(norms <= 0.0):
                raise ValueError("normals: non-zero directions")
            w = np.ones(len(d)) if weights is None else np.asarray(weights, dtype=float)
            if w.shape != (len(d),) or np.any(w < 0) or w.sum() <= 0:
                raise ValueError("normals: one non-negative weight per direction, not all zero")
            keep = w > 0
            self.directions, self.weights = d[keep] / norms[keep, None], w[keep] / w[keep].sum()
        elif law is not None and not self.isotropic and self.n != 3:
            raise ValueError("an orientation distribution is a law of normals of space (n = 3)")

    @property
    def discrete(self) -> bool:
        return self.directions is not None

    def sample(self, rng, count: int) -> np.ndarray:
        if self.isotropic:
            g = rng.standard_normal((int(count), self.n))
            return g / np.linalg.norm(g, axis=1)[:, None]
        if self.discrete:
            which = rng.choice(len(self.weights), size=int(count), p=self.weights)
            return self.directions[which].copy()
        return np.asarray(self.law.sample(rng, int(count)), dtype=float).reshape(-1, 3)

    def rule(self) -> tuple[np.ndarray, np.ndarray]:
        """Normals and weights whose sums are the means over the law: its directions, the
        quadrature of an orientation distribution (:meth:`OrientationDistribution.
        quadrature`), or ``2^16`` draws of a fixed seed (isotropic, beyond space)."""
        if self.discrete:
            return self.directions, self.weights
        if self.law is not None or self.n == 3:
            u, w = (self.law or Isotropic()).quadrature(24)
            return np.asarray(u, float).reshape(-1, 3), np.asarray(w, float)
        u = self.sample(np.random.default_rng(2026), _DRAWS)
        return u, np.full(len(u), 1.0 / len(u))

    def mean_abs_cosine(self, v) -> float:
        """``E|u . v|`` along the unit vector ``v``."""
        v = np.asarray(v, dtype=float)
        v = v / np.linalg.norm(v)
        if self.isotropic:
            return mean_abs_cosine(self.n)
        u, w = self.rule()
        return float(np.sum(w * np.abs(u @ v)))

    def mean_minor(self, axes) -> float:
        """``E|det(u_i . e_a)|`` over ``k = len(axes)`` independent normals and the axes
        ``a``: exact for isotropic and discrete laws, a mean over ``2^18`` draws of a fixed
        seed otherwise."""
        axes = list(axes)
        k, n = len(axes), self.n
        if k == 0:
            return 1.0
        if self.isotropic:
            return (mean_spanned_volume(k, n) * ball_volume(k) * ball_volume(n - k)
                    / (math.comb(n, k) * ball_volume(n)))  # fmt: skip
        if self.discrete:
            d, w = self.directions[:, axes], self.weights
            total = 0.0
            for combo in np.ndindex(*([len(w)] * k)):
                if len(set(combo)) < k:
                    continue
                total += float(np.prod(w[list(combo)])) * abs(np.linalg.det(d[list(combo)]))
            return total
        rng = np.random.default_rng(2026)
        u = np.stack([self.sample(rng, _DET_DRAWS) for _ in range(k)], axis=1)
        return float(np.mean(np.abs(np.linalg.det(u[:, :, axes]))))

    def mean_spanned(self, k: int) -> float:
        """``E|[u_1..u_k]|``, the mean volume spanned by ``k`` independent normals."""
        if self.isotropic:
            return mean_spanned_volume(k, self.n)
        if k == self.n:
            return self.mean_minor(range(self.n))
        if self.discrete:
            d, w = self.directions, self.weights
            total = 0.0
            for combo in np.ndindex(*([len(w)] * k)):
                m = d[list(combo)]
                total += float(np.prod(w[list(combo)])) * math.sqrt(
                    max(np.linalg.det(m @ m.T), 0.0)
                )
            return total
        rng = np.random.default_rng(2026)
        m = np.stack([self.sample(rng, _DET_DRAWS) for _ in range(k)], axis=1)
        gram = np.einsum("sia,sja->sij", m, m)
        return float(np.mean(np.sqrt(np.maximum(np.linalg.det(gram), 0.0))))


# ----------------------------------------------------------------------------------
# Arrangements of hyperplanes


def _keys(rng, count: int) -> np.ndarray:
    return rng.integers(0, np.iinfo(np.uint64).max, size=int(count), dtype=np.uint64,
                        endpoint=True)  # fmt: skip


class Hyperplanes:
    """An arrangement of hyperplanes ``{x: u_j . x = t_j}`` of ``R^n`` and the keys of
    their cells (:mod:`morphogen.kernels.hyperplanes`). ``periods``: the period of each
    hyperplane, for the families normal to the axes of a periodic box (0: none)."""

    def __init__(self, normals, offsets, keys, periods=None):
        self.normals = np.ascontiguousarray(normals, dtype=float)
        if self.normals.ndim != 2:
            raise ValueError("hyperplanes: normals (m, n)")
        m, n = self.normals.shape
        self.offsets = np.ascontiguousarray(offsets, dtype=float).reshape(m)
        self.keys = np.ascontiguousarray(keys, dtype=np.uint64).reshape(m)
        self.periods = (np.zeros(m) if periods is None
                        else np.ascontiguousarray(periods, dtype=float).reshape(m))  # fmt: skip
        self.dimension = n

    def __len__(self) -> int:
        return len(self.offsets)

    @classmethod
    def poisson(
        cls,
        rng,
        lower,
        upper,
        surface_density: float,
        *,
        normals=None,
        weights=None,
        axes=None,
        periodic: bool = False,
        margin: float = 0.0,
    ) -> Hyperplanes:
        """The Poisson hyperplanes of intensity ``surface_density`` meeting the box
        ``[lower, upper]`` dilated by ``margin``: those hitting its circumscribed ball,
        their normals drawn from ``normals`` (isotropic by default; directions of ``R^n``
        with their ``weights``; an orientation distribution in space); or, with ``axes``
        (one weight per axis), families of hyperplanes normal to the axes, each of
        intensity ``γ w_a`` along its axis, periodic in a ``periodic`` box."""
        lower = np.asarray(lower, dtype=float).reshape(-1)
        upper = np.asarray(upper, dtype=float).reshape(-1)
        n = len(lower)
        gamma = check_positive(surface_density, "surface_density")
        if axes is not None:
            w = np.asarray(axes, dtype=float).reshape(-1)
            if w.shape != (n,) or np.any(w < 0) or w.sum() <= 0:
                raise ValueError("axes: one non-negative share per axis, not all zero")
            w = w / w.sum()
            margin = 0.0 if periodic else float(margin)
            normals_, offsets, keys, periods = [], [], [], []
            for a in range(n):
                lo, hi = lower[a] - margin, upper[a] + margin
                count = int(rng.poisson(gamma * w[a] * (hi - lo))) if w[a] > 0 else 0
                k = _keys(rng, count)
                if periodic and count:
                    k[-1] = np.bitwise_xor.reduce(k[:-1]) if count > 1 else np.uint64(0)
                e = np.zeros((count, n))
                e[:, a] = 1.0
                normals_.append(e)
                offsets.append(np.sort(rng.uniform(lo, hi, count)))
                keys.append(k)
                periods.append(np.full(count, upper[a] - lower[a] if periodic else 0.0))
            return cls(np.concatenate(normals_), np.concatenate(offsets), np.concatenate(keys),
                       np.concatenate(periods))  # fmt: skip
        if periodic:
            raise ValueError("periodic hyperplanes: those normal to the axes (axes)")
        law = _Law(n, normals, weights)
        centre = 0.5 * (lower + upper)
        rho = 0.5 * float(np.linalg.norm(upper - lower)) + float(margin)
        count = int(rng.poisson(2.0 * gamma * rho))
        u = law.sample(rng, count).reshape(count, n)
        t = rng.uniform(-rho, rho, count) + u @ centre
        return cls(u, t, _keys(rng, count))

    def _points(self, points) -> np.ndarray:
        pts = np.ascontiguousarray(points, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != self.dimension:
            raise ValueError(f"points: an array (N, {self.dimension})")
        return pts

    def cell_keys(self, points) -> np.ndarray:
        """The key of the cell of each point (uint64; points of a periodic family in its
        box)."""
        pts = self._points(points)
        out = np.empty(len(pts), dtype=np.uint64)
        for s in range(0, len(pts), _CHUNK):
            part = np.ascontiguousarray(pts[s : s + _CHUNK])
            _kernels.cell_keys(part, self.normals, self.offsets, self.keys, np.uint64(0),
                               out[s : s + _CHUNK])  # fmt: skip
        return out

    @staticmethod
    def cumulated(fractions) -> np.ndarray:
        p = np.asarray(fractions, dtype=float).reshape(-1)
        if len(p) < 1 or np.any(p < 0) or p.sum() <= 0:
            raise ValueError("fractions: non-negative probabilities, not all zero")
        cum = np.cumsum(p / p.sum())
        cum[-1] = 1.0
        return cum

    def phases(self, points, fractions) -> np.ndarray:
        """The phase of each point: that drawn by the key of its cell."""
        keys = self.cell_keys(points)
        out = np.empty(len(keys), dtype=np.int64)
        _kernels.key_phases(keys, self.cumulated(fractions), out)
        return out

    def functions(self, points, fractions, band: float) -> tuple[np.ndarray, np.ndarray]:
        """The implicit functions of the phases of the mosaic at ``points``, the signed
        distances to their boundaries (one column per phase, clipped to ``band``), and the
        distance to the nearest hyperplane (capped at ``band``):
        :func:`morphogen.kernels.hyperplanes.mosaic_functions`."""
        pts = self._points(points)
        cum = self.cumulated(fractions)
        out = np.empty((len(pts), len(cum)))
        nearest = np.empty(len(pts))
        for s in range(0, len(pts), _CHUNK):
            part = np.ascontiguousarray(pts[s : s + _CHUNK])
            _kernels.mosaic_functions(part, self.normals, self.offsets, self.keys, self.periods,
                                      np.uint64(0), float(band), cum, out[s : s + _CHUNK],
                                      nearest[s : s + _CHUNK])  # fmt: skip
        return out, nearest

    def distance(self, points) -> np.ndarray:
        """The distance of each point to the nearest hyperplane (nearest images of the
        periodic ones)."""
        pts = self._points(points)
        d = pts @ self.normals.T - self.offsets
        per = self.periods > 0
        if per.any():
            d[:, per] -= self.periods[per] * np.floor(d[:, per] / self.periods[per] + 0.5)
        return np.min(np.abs(d), axis=1, initial=np.inf)

    def box_cells(self, lower, upper) -> np.ndarray:
        """The keys of the cells of the arrangement that meet the open box ``(lower,
        upper)``, sorted (hyperplanes in general position, not periodic). The part of a
        cell in the box is a convex polytope whose lowest point along a generic direction
        ``w`` is a vertex where ``n`` of the hyperplanes and of the faces of the box meet,
        ``w`` in the cone of the normals of their sides that hold the cell: every vertex
        (inside the box, or on its faces, edges and corners) is the lowest point of one
        cell or of none, whose key it gives."""
        if np.any(self.periods > 0):
            raise ValueError("box_cells: an arrangement without periodic families")
        lower = np.asarray(lower, dtype=float).reshape(-1)
        upper = np.asarray(upper, dtype=float).reshape(-1)
        n = self.dimension
        w = 1.0 / np.sqrt(np.arange(2.0, n + 2.0)) + 1e-3 * np.arange(n)  # generic, positive
        u, t = self.normals, self.offsets
        low = np.sum(np.minimum(u * lower, u * upper), axis=1)
        high = np.sum(np.maximum(u * lower, u * upper), axis=1)
        hit = np.flatnonzero((t > low) & (t < high))
        found = []
        for k in range(0, min(n, len(hit)) + 1):
            combos = list(combinations(hit, k))
            subsets = np.array(combos, dtype=np.int64).reshape(len(combos), k)
            for axes in combinations(range(n), n - k):
                for sides in product((0, 1), repeat=n - k):
                    for s0 in range(0, len(subsets), 1 << 15):
                        found.append(self._lowest(subsets[s0 : s0 + (1 << 15)], axes, sides,
                                                  lower, upper, w))  # fmt: skip
        keys = np.unique(np.concatenate(found)) if found else np.zeros(0, np.uint64)
        return keys

    def _lowest(self, subsets, axes, sides, lower, upper, w) -> np.ndarray:
        """The keys of the cells whose lowest point along ``w`` is the vertex of the
        hyperplanes ``subsets`` (rows) and the faces of the box normal to ``axes`` (on the
        side ``sides``: 0 lower, 1 upper)."""
        n, k = self.dimension, subsets.shape[1]
        c = len(subsets)
        m = np.zeros((c, n, n))
        b = np.zeros((c, n))
        m[:, :k] = self.normals[subsets]
        b[:, :k] = self.offsets[subsets]
        for r, (a, side) in enumerate(zip(axes, sides, strict=True)):
            m[:, k + r, a] = 1.0 if side == 0 else -1.0  # the inward normal of the face
            b[:, k + r] = lower[a] if side == 0 else -upper[a]
        det = np.abs(np.linalg.det(m))
        ok = det > 1e-12
        if not ok.any():
            return np.zeros(0, np.uint64)
        m, b, subsets = m[ok], b[ok], subsets[ok]
        v = np.linalg.solve(m, b[..., None])[..., 0]
        free = np.ones(n, dtype=bool)
        free[list(axes)] = False
        inside = np.all((v[:, free] > lower[free]) & (v[:, free] < upper[free]), axis=1)
        coef = np.linalg.solve(np.transpose(m, (0, 2, 1)), np.broadcast_to(w, (len(m), n))
                               [..., None])[..., 0]  # fmt: skip
        keep = inside & np.all(coef[:, k:] > 0.0, axis=1)
        if not keep.any():
            return np.zeros(0, np.uint64)
        v, coef, subsets = v[keep], coef[keep], subsets[keep]
        positive = (v @ self.normals.T - self.offsets) > 0.0
        rows = np.arange(len(v))[:, None]
        positive[rows, subsets] = coef[:, :k] > 0.0  # the cell above the vertex along w
        return np.bitwise_xor.reduce(np.where(positive, self.keys, np.uint64(0)), axis=1)

    def count_cells(self, lower, upper) -> int:
        """The exact number of cells of the arrangement meeting the open box ``(lower,
        upper)`` (hyperplanes in general position, not periodic): one plus, for each
        ``k``, the intersections of ``k`` hyperplanes that meet it (points inside it,
        lines by their clipping, flats of higher dimension by linear programming)."""
        if np.any(self.periods > 0):
            raise ValueError("count_cells: an arrangement without periodic families "
                             "(those count as the product of their numbers)")  # fmt: skip
        lower = np.asarray(lower, dtype=float).reshape(-1)
        upper = np.asarray(upper, dtype=float).reshape(-1)
        n = self.dimension
        u, t = self.normals, self.offsets
        low = np.sum(np.minimum(u * lower, u * upper), axis=1)
        high = np.sum(np.maximum(u * lower, u * upper), axis=1)
        hit = np.flatnonzero((t > low) & (t < high))
        total = 1 + len(hit)
        for k in range(2, n + 1):
            if len(hit) < k:
                break
            combos = np.array(list(combinations(hit, k)), dtype=np.int64)
            for s in range(0, len(combos), 1 << 16):
                total += self._flats_meeting(combos[s : s + (1 << 16)], lower, upper)
        return int(total)

    def _flats_meeting(self, combos, lower, upper) -> int:
        """How many of the flats of the hyperplanes ``combos`` (rows of indices) meet the
        open box."""
        n, k = self.dimension, combos.shape[1]
        a = self.normals[combos]  # (c, k, n)
        b = self.offsets[combos]  # (c, k)
        sv = np.linalg.svd(a, compute_uv=False)
        free = sv[:, -1] > 1e-12 * sv[:, 0]  # independent normals
        a, b = a[free], b[free]
        if not len(a):
            return 0
        if k == n:
            x = np.linalg.solve(a, b[..., None])[..., 0]
            return int(np.count_nonzero(np.all((x > lower) & (x < upper), axis=1)))
        x0 = np.einsum("cnk,ck->cn", np.linalg.pinv(a), b)  # a point of each flat
        if k == n - 1:
            _, _, vt = np.linalg.svd(a)
            d = vt[:, -1, :]  # its direction
            with np.errstate(divide="ignore", invalid="ignore"):
                ta = (lower - x0) / d
                tb = (upper - x0) / d
            parallel = np.abs(d) < 1e-300
            outside = parallel & ((x0 <= lower) | (x0 >= upper))
            t0 = np.max(np.where(parallel, -np.inf, np.minimum(ta, tb)), axis=1)
            t1 = np.min(np.where(parallel, np.inf, np.maximum(ta, tb)), axis=1)
            return int(np.count_nonzero((t0 < t1) & ~np.any(outside, axis=1)))
        from scipy.optimize import linprog

        # flats of dimension 2 to n - 2 (n >= 4): feasibility of a point of the flat in the
        # box (closed or open alike, almost surely, in general position)
        bounds = list(zip(lower, upper, strict=True))
        count = 0
        for ai, bi in zip(a, b, strict=True):
            res = linprog(np.zeros(n), A_eq=ai, b_eq=bi, bounds=bounds, method="highs")
            count += int(res.status == 0)
        return count


def expected_cells(lengths, surface_density: float, normals=None, weights=None,
                   axes=None) -> float:  # fmt: skip
    """The mean number of cells of Poisson hyperplanes (intensity ``surface_density``,
    the law of :meth:`Hyperplanes.poisson`) meeting a box of edges ``lengths``: ``Σ_k
    γ^k / k! Σ_(|A| = k) Π_(a ∈ A) L_a E|det(u_i . e_a)|``; ``Π_a (1 + γ w_a L_a)`` for the
    families normal to the axes."""
    lengths = np.asarray(lengths, dtype=float).reshape(-1)
    n = len(lengths)
    gamma = float(surface_density)
    if axes is not None:
        w = np.asarray(axes, dtype=float) / np.sum(axes)
        return float(np.prod(1.0 + gamma * w * lengths))
    law = _Law(n, normals, weights)
    total = 1.0
    for k in range(1, n + 1):
        if law.isotropic:
            total += (
                gamma**k / math.factorial(k) * law.mean_minor(range(k)) * _elementary(lengths, k)
            )
            continue
        for subset in combinations(range(n), k):
            total += (gamma**k / math.factorial(k) * float(np.prod(lengths[list(subset)]))
                      * law.mean_minor(subset))  # fmt: skip
    return float(total)


def mosaic_image(shape, lengths=1.0, *, surface_density: float, fractions=(0.5, 0.5),
                 normals=None, weights=None, axes=None, periodic: bool = False,
                 seed: SeedLike = None) -> tuple[np.ndarray, Hyperplanes]:  # fmt: skip
    """A Poisson mosaic sampled on a grid of any dimension (``shape``: one size per
    axis), of edges ``lengths``: the phases at the centres of its cells (an array of
    ``shape``) and the hyperplanes (:meth:`Hyperplanes.poisson`; ``periodic`` with
    ``axes`` only)."""
    shape = tuple(int(s) for s in np.atleast_1d(shape))
    n = len(shape)
    lengths = np.broadcast_to(np.asarray(lengths, dtype=float), (n,)).copy()
    rng, _ = make_rng(seed)
    planes = Hyperplanes.poisson(rng, np.zeros(n), lengths, surface_density, normals=normals,
                                 weights=weights, axes=axes, periodic=periodic)  # fmt: skip
    axes_ = [(np.arange(s) + 0.5) * (L / s) for s, L in zip(shape, lengths, strict=True)]
    points = np.stack(np.meshgrid(*axes_, indexing="ij"), axis=-1).reshape(-1, n)
    return planes.phases(points, fractions).reshape(shape).astype(np.uint8), planes


# ----------------------------------------------------------------------------------
# Realizations in boxes of space


@register_kind
class PoissonMosaicStructure(Microstructure):
    """The cells of hyperplanes in a box, of the phases drawn by their keys, with walls of
    a phase along the hyperplanes (``boundary_thickness``)."""

    kind = "poisson_mosaic"
    pointwise = True
    has_labels = True
    lipschitz = 1.0

    def __init__(self, domain: Domain, normals, offsets, keys, periods=None,
                 fractions=(0.5, 0.5), boundary_thickness: float = 0.0,
                 boundary_phase: int = 0, **kwargs) -> None:  # fmt: skip
        super().__init__(domain, **kwargs)
        self.planes = Hyperplanes(np.asarray(normals, dtype=float).reshape(-1, 3), offsets,
                                  keys, periods)  # fmt: skip
        self.fractions = tuple(float(p) for p in fractions)
        self.cum = Hyperplanes.cumulated(self.fractions)
        self.boundary_thickness = float(boundary_thickness)
        self.boundary_phase = int(boundary_phase)
        self._cells = None

    @property
    def n_planes(self) -> int:
        return len(self.planes)

    @property
    def walls(self) -> bool:
        return self.boundary_thickness > 0.0

    def _wrap(self, points) -> np.ndarray:
        pts = np.ascontiguousarray(points, dtype=float).reshape(-1, 3)
        return self.domain.wrap(pts) if self.domain.periodic else pts

    def implicit_phases(self) -> list[int]:
        phases = {k for k, p in enumerate(self.fractions) if p > 0}
        if self.walls:
            phases.add(self.boundary_phase)
        return sorted(phases)

    @property
    def phase_names(self) -> dict[int, str]:
        names = {k: f"phase {k}" for k in self.implicit_phases()}
        if self.walls:
            names[self.boundary_phase] = "walls"
        return names

    # -- cells and phases -----------------------------------------------------------

    def cell_keys(self, points) -> np.ndarray:
        """The 64-bit key of the cell of each point (its identity: the same key, the same
        cell)."""
        return self.planes.cell_keys(self._wrap(points))

    def phases_at(self, points) -> np.ndarray:
        """The phase of each point."""
        pts = self._wrap(points)
        phase = self.planes.phases(pts, self.fractions)
        if self.walls:
            phase[self.planes.distance(pts) < 0.5 * self.boundary_thickness] = self.boundary_phase
        return phase

    def contains(self, points) -> np.ndarray:
        return self.phases_at(points) == 1

    def _grid(self, grid: Grid, cap: float = 0.0):
        shape = np.asarray(grid.shape, dtype=np.int64)
        keys = np.empty(grid.shape, dtype=np.uint64)
        phase = np.empty(grid.shape, dtype=np.uint8)
        dist = np.empty(grid.shape, dtype=np.float64)
        p = self.planes
        _kernels.grid_cells(np.asarray(grid.origin, float), np.asarray(grid.spacing, float), shape,
                            p.normals, p.offsets, p.keys, p.periods, np.uint64(0), self.cum,
                            float(cap), keys, phase, dist)  # fmt: skip
        return keys, phase, dist

    def cells(self) -> np.ndarray:
        """The sorted keys of the cells that meet the box (computed once): the cells of
        the arrangement found by their lowest vertices (:meth:`Hyperplanes.box_cells`); in
        a periodic box, the cuboids of the families of planes normal to its axes, whose
        keys are the exclusive or of the prefixes of the keys of each family in the order
        of their offsets."""
        if self._cells is None:
            if self.domain.periodic:
                keys = np.zeros((1, 1, 1), dtype=np.uint64)
                for a in range(3):
                    family = np.flatnonzero(np.abs(self.planes.normals[:, a]) > 0.5)
                    order = family[np.argsort(self.planes.offsets[family])]
                    prefix = np.concatenate([np.zeros(1, np.uint64),
                                             np.bitwise_xor.accumulate(self.planes.keys[order])
                                             [:-1]])  # fmt: skip
                    shape = [1, 1, 1]
                    shape[a] = len(prefix)
                    keys = keys ^ prefix.reshape(shape)
                self._cells = np.unique(keys)
            else:
                self._cells = self.planes.box_cells(self.domain.lower, self.domain.upper)
        return self._cells

    def labels(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """Image of cell labels (int32): the rank of the key of each cell among those of
        the cells that meet the box (:meth:`cells`), the same on every grid."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        keys, _, _ = self._grid(grid)
        cells = self.cells()
        flat = keys.reshape(-1)
        rank = np.searchsorted(cells, flat)
        found = (rank < len(cells)) & (cells[np.minimum(rank, len(cells) - 1)] == flat)
        if not np.all(found):  # cells missed in degenerate positions: numbered after
            _, inverse = np.unique(flat[~found], return_inverse=True)
            rank[~found] = len(cells) + inverse
        data = rank.reshape(grid.shape).astype(np.int32)
        return VoxelImage.from_grid(data, grid, name="cell", metadata=self.image_metadata())

    def _phases_on(self, grid: Grid) -> np.ndarray:
        half = 0.5 * self.boundary_thickness
        _, phase, dist = self._grid(grid, half)
        if self.walls:
            phase[dist < half] = self.boundary_phase
        return phase

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if ss == 1:
            data = self._phases_on(grid)
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        ph = (self._phases_on(fine) == 1).astype(np.float32)
        nx, ny, nz = grid.shape
        data = ph.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    # -- implicit functions ---------------------------------------------------------

    def _band(self, reach: float) -> float:
        """``reach``, or twice the mean spacing of the planes when it is infinite: ``2 /
        γ``, ``γ`` estimated from the ``N`` planes that meet the box, ``N / b`` with its mean
        breadth ``b = (L_x + L_y + L_z) / 2``."""
        if np.isfinite(reach):
            return float(reach)
        lo, hi = self.domain.lower, self.domain.upper
        u, t = self.planes.normals, self.planes.offsets
        hit = np.count_nonzero((t > np.sum(np.minimum(u * lo, u * hi), axis=1))
                               & (t < np.sum(np.maximum(u * lo, u * hi), axis=1)))  # fmt: skip
        return float(np.sum(self.domain.lengths)) / max(hit, 1)

    def _with_walls(self, funcs: dict[int, np.ndarray], nearest, band: float):
        if not self.walls:
            return funcs
        half = 0.5 * self.boundary_thickness
        wall = np.clip(nearest - half, -band, band)
        out = {}
        for k in self.implicit_phases():
            if k == self.boundary_phase:
                out[k] = np.minimum(funcs[k], wall) if k in funcs else wall
            else:
                out[k] = np.maximum(funcs[k], -wall)
        return out

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        """The implicit functions of the phases: the signed distances to their boundaries,
        exact within ``reach`` (:func:`morphogen.kernels.hyperplanes.mosaic_functions`),
        and to the slabs of the walls."""
        pts = self._wrap(points)
        band = self._band(reach)
        half = 0.5 * self.boundary_thickness
        values, nearest = self.planes.functions(pts, self.fractions, band + half)
        funcs = {k: np.clip(values[:, k], -band, band)
                 for k in range(len(self.fractions)) if self.fractions[k] > 0}  # fmt: skip
        funcs = self._with_walls(funcs, nearest, band)
        return {k: funcs[k] for k in self.implicit_phases()}

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        funcs = self.phase_level_sets_at(points, reach)
        if 1 not in funcs:
            raise NotImplementedError("this mosaic has no phase 1")
        return funcs[1]

    def _functions_on(self, grid: Grid, band: float) -> dict[int, np.ndarray]:
        shape = np.asarray(grid.shape, dtype=np.int64)
        half = 0.5 * self.boundary_thickness
        out = np.empty((*grid.shape, len(self.cum)))
        nearest = np.empty(grid.shape)
        p = self.planes
        _kernels.grid_functions(np.asarray(grid.origin, float), np.asarray(grid.spacing, float),
                                shape, p.normals, p.offsets, p.keys, p.periods, np.uint64(0),
                                float(band + half), self.cum, out, nearest)  # fmt: skip
        funcs = {k: np.clip(out[..., k], -band, band)
                 for k in range(len(self.fractions)) if self.fractions[k] > 0}  # fmt: skip
        return self._with_walls(funcs, nearest, band)

    def phase_level_set(self, phase: int, shape=None, *, voxel_size=None,
                        grid: Grid | None = None) -> VoxelImage:  # fmt: skip
        phase = int(phase)
        phases = self.implicit_phases()
        if phase not in phases:
            raise ValueError(f"phase {phase}: the phases of this structure are {phases}")
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        band = 4.0 * float(np.max(grid.spacing))
        data = self._functions_on(grid, band)[phase].astype(np.float32)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        if 1 not in self.implicit_phases():
            raise NotImplementedError("this mosaic has no phase 1")
        return self.phase_level_set(1, shape, voxel_size=voxel_size, grid=grid)

    # -- description ----------------------------------------------------------------

    def cell_count(self) -> int:
        """The exact number of cells meeting the box (:meth:`cells`); in a periodic box,
        the product over the axes of the numbers of planes of each family (one cell for a
        family of none or one)."""
        return len(self.cells())

    def summary(self) -> dict:
        return {"n_planes": self.n_planes, "n_cells": self.cell_count()}

    def _geometry(self) -> dict:
        geo = {"normals": self.planes.normals.tolist(), "offsets": self.planes.offsets.tolist(),
               "keys": [f"{int(k):016x}" for k in self.planes.keys],
               "fractions": list(self.fractions)}  # fmt: skip
        if np.any(self.planes.periods > 0):
            geo["periods"] = self.planes.periods.tolist()
        if self.walls:
            geo["boundary_thickness"] = self.boundary_thickness
            geo["boundary_phase"] = self.boundary_phase
        return geo

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        keys = np.array([int(k, 16) for k in geometry["keys"]], dtype=np.uint64)
        return cls(domain, geometry["normals"], geometry["offsets"], keys,
                   geometry.get("periods"), geometry.get("fractions", (0.5, 0.5)),
                   boundary_thickness=geometry.get("boundary_thickness", 0.0),
                   boundary_phase=geometry.get("boundary_phase", 0), **kwargs)  # fmt: skip


# ----------------------------------------------------------------------------------
# The model


@register
@dataclass(frozen=True)
class PoissonMosaic(Model):
    """Poisson mosaic: the cells of Poisson planes (Poisson polyhedra), each of a phase
    drawn independently with the probabilities ``phase_fractions``; with walls of a phase
    along the planes (a Boolean model of slabs). The normals of the planes follow a law
    (isotropic by default; in a plane: prisms of Poisson polygons), or the planes are
    normal to the axes (``axes``: Poisson cuboids, columns or layers, periodic in a
    periodic box). The closed forms are those of the module, in any dimension."""

    name = "poisson_mosaic"
    family = "Tessellations and polycrystals"
    phases: ClassVar[dict[int, str]] = {0: "phase 0", 1: "phase 1"}
    count_label = "cells"

    n_cells: int | None = param(
        None,
        doc="Mean number of cells per box (cells per unit volume n_cells / volume)",
        kind="int",
    )
    intensity: float | None = param(None, doc="Cells per unit volume", unit="1/length^3")
    surface_density: float | None = param(
        None, doc="Area of the planes per unit volume S_V (their intensity)", unit="1/length"
    )
    normals: OrientationDistribution = param(
        Isotropic(),
        doc="Law of the normals of the planes (isotropic; planar: prisms of Poisson polygons "
        "along its normal; beta, girdle, von_mises_fisher, mixture)",
        kind="orientation",
    )
    axes: tuple[float, ...] | None = param(
        None,
        doc="Planes normal to the axes x, y, z with these shares of their area (e.g. [1, 1, "
        "1]: Poisson cuboids; [1, 1, 0]: columns along z; [0, 0, 1]: layers), periodic in a "
        "periodic box; replaces normals",
        kind="floats",
    )
    phase_fractions: tuple[float, ...] = param(
        (0.5, 0.5), doc="Probabilities of the phases 0, 1, ... of each cell", kind="floats"
    )
    boundary_thickness: float = param(
        0.0, doc="Thickness of walls along the planes (0: none)", unit="length"
    )
    boundary_phase: int | None = param(
        None, doc="Phase of the walls (default: the phase after those of the cells)", kind="int"
    )

    def _validate(self) -> None:
        given = [x is not None for x in (self.n_cells, self.intensity, self.surface_density)]
        if sum(given) != 1:
            raise ValueError("give exactly one of 'n_cells', 'intensity' and 'surface_density'")
        if self.n_cells is not None and self.n_cells < 1:
            raise ValueError("n_cells: a positive integer")
        if self.intensity is not None:
            check_positive(self.intensity, "intensity")
        if self.surface_density is not None:
            check_positive(self.surface_density, "surface_density")
        if self.axes is not None:
            w = np.asarray(self.axes, dtype=float)
            if w.shape != (3,) or np.any(w < 0) or w.sum() <= 0:
                raise ValueError("axes: three non-negative shares (x, y, z), not all zero")
            if not isinstance(self.normals, Isotropic):
                raise ValueError("give either 'axes' or a law of 'normals', not both")
        p = np.asarray(self.phase_fractions, dtype=float)
        if p.ndim != 1 or len(p) < 1 or np.any(p < 0) or abs(p.sum() - 1.0) > 1e-9:
            raise ValueError("phase_fractions: non-negative probabilities summing to 1")
        if len(p) > 255:
            raise ValueError("phase_fractions: at most 255 phases")
        check_positive(self.boundary_thickness, "boundary_thickness", allow_zero=True)
        if self.boundary_phase is not None and not 0 <= self.boundary_phase <= 255:
            raise ValueError("boundary_phase: a phase index from 0 to 255")
        if self.n_cells is not None or self.intensity is not None:
            if not self.bounded_cells():
                raise ValueError("these planes leave cells of infinite volume (normals in a "
                                 "plane, axes of zero share): give surface_density")  # fmt: skip

    # -- the law of the planes ------------------------------------------------------

    def law(self) -> _Law:
        if self.axes is not None:
            return _Law(3, np.eye(3), np.asarray(self.axes, dtype=float))
        return _Law(3, self.normals)

    def cell_factor(self) -> float:
        """``N_V / γ^3 = E|det(u_1, u_2, u_3)| / 3!``."""
        return self.law().mean_minor(range(3)) / 6.0

    def bounded_cells(self) -> bool:
        """Whether the cells are bounded: three normals span space with a positive
        probability (not normals in a plane, nor axes of zero share)."""
        return self.cell_factor() > 1e-9

    def gamma(self, domain: Domain | None = None) -> float:
        """The intensity of the planes, their area per unit volume."""
        if self.surface_density is not None:
            return float(self.surface_density)
        if self.intensity is not None:
            nv = float(self.intensity)
        elif domain is None:
            raise ValueError("the intensity implied by n_cells depends on the domain")
        else:
            nv = self.n_cells / domain.volume
        return (nv / self.cell_factor()) ** (1.0 / 3.0)

    @property
    def wall_phase(self) -> int | None:
        if not self.boundary_thickness > 0:
            return None
        return len(self.phase_fractions) if self.boundary_phase is None else self.boundary_phase

    @property
    def has_level_set(self) -> bool:
        return sorted(self.active_phases()) == [0, 1]

    def active_phases(self) -> dict[int, str]:
        out = {k: f"phase {k}" for k, p in enumerate(self.phase_fractions) if p > 0}
        if self.wall_phase is not None:
            out[self.wall_phase] = "walls"
        return out

    def chord_intensity(self, direction, domain: Domain | None = None) -> float:
        """``λ(v) = γ E|u . v|``: the planes per unit length along ``direction``."""
        return self.gamma(domain) * self.law().mean_abs_cosine(direction)

    def _check_domain(self, domain: Domain) -> None:
        if domain.periodic and self.axes is None:
            raise ValueError(
                "model poisson_mosaic: infinite planes do not wrap around a periodic box, "
                "but planes normal to its axes do (axes); use a non-periodic domain "
                "(periodic: false) or axes"
            )

    def generate(self, domain: Domain, seed: SeedLike = None) -> PoissonMosaicStructure:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        gamma = self.gamma(domain)
        planes = Hyperplanes.poisson(
            rng, domain.lower, domain.upper, gamma,
            normals=None if self.axes is not None else self.normals,
            axes=self.axes, periodic=domain.periodic, margin=2.0 / gamma,
        )  # fmt: skip
        return PoissonMosaicStructure(
            domain, planes.normals, planes.offsets, planes.keys, planes.periods,
            self.phase_fractions, boundary_thickness=self.boundary_thickness,
            boundary_phase=self.wall_phase or 0, model=self, seed=seed_info,
        )  # fmt: skip

    def expected_count(self, domain: Domain) -> float:
        """The mean number of cells meeting the domain (:func:`expected_cells`; the
        product of the numbers of planes along the axes in a periodic box)."""
        gamma = self.gamma(domain)
        if self.axes is not None:
            w = np.asarray(self.axes, dtype=float) / np.sum(self.axes)
            if domain.periodic:  # one cell per family of none or one plane
                mean = gamma * w * domain.lengths
                return float(np.prod(mean + np.exp(-mean)))
            return expected_cells(domain.lengths, gamma, axes=self.axes)
        law = self.law()
        return expected_cells(domain.lengths, gamma, normals=None if law.isotropic
                              else self.normals)  # fmt: skip

    # -- closed forms ---------------------------------------------------------------

    def _mean_over_directions(self, f, h, direction):
        """``f(λ(v) |h|, v)`` along ``direction``, or its mean over the directions of
        ``h`` (6 Gauss-Legendre cosines and 12 azimuths of a half sphere)."""
        h = np.abs(np.asarray(h, dtype=float))
        law = self.law()
        if direction is not None or law.isotropic:
            v = (0.0, 0.0, 1.0) if direction is None else direction
            return f(h, np.asarray(v, dtype=float) / np.linalg.norm(v))
        out = np.zeros_like(h)
        for v, w in zip(*half_sphere(6), strict=True):
            out = out + w * f(h, v)
        return out

    def _two_point(self, h, v, gamma: float, phase: int) -> np.ndarray:
        """``P(x, x + h v in phase)`` (walls included), from ``E_u min(t, |u . h|)`` and
        ``E_u max(|u . h| - t, 0)``: for isotropic normals, ``|u . v|`` is uniform on [0, 1]
        (Archimedes), so that they are ``|h| / 2`` and 0 for ``|h| <= t``, ``t - t^2 / (2
        |h|)`` and ``(|h| - t)^2 / (2 |h|)`` beyond; over the rule of the law otherwise."""
        t = self.boundary_thickness
        law = self.law()
        r = h.reshape(-1)
        if law.isotropic:
            far = r > t
            safe = np.where(far, r, 1.0)
            near = gamma * np.where(far, t - t * t / (2.0 * safe), 0.5 * r)
            apart = gamma * np.where(far, (r - t) ** 2 / (2.0 * safe), 0.0)
        else:
            u, w = law.rule()
            proj = np.abs(u @ v)[None, :] * r[:, None]  # (h, rule)
            near = gamma * (w * np.minimum(t, proj)).sum(axis=1)
            apart = gamma * (w * np.maximum(proj - t, 0.0)).sum(axis=1)
        p = self.phase_fractions[phase] if phase < len(self.phase_fractions) else 0.0
        free1, free2 = math.exp(-gamma * t), np.exp(-gamma * t - near)  # no wall at x; at both
        cells = free2 * (p * p + p * (1.0 - p) * np.exp(-apart))
        if self.wall_phase is None or phase != self.wall_phase:
            return cells.reshape(h.shape)
        walls = 1.0 - 2.0 * free1 + free2  # both points in walls
        mixed = p * (free1 - free2)  # x in a wall, x + h in a cell of the phase, or the converse
        return (cells + walls + 2.0 * mixed).reshape(h.shape)

    def covariance(self, h, direction=None, *, phase: int = 1, domain: Domain | None = None):
        """``C(h) = P(x, x + h in phase)``: ``p^2 + p q exp(-λ(h) |h|)`` without walls;
        with walls ``e^(-γ t - γ E min(t, |u.h|)) (p^2 + p q e^(-γ E max(|u.h| - t, 0)))``
        for a phase of cells (and the terms of the walls for theirs). Along ``direction``,
        or averaged over the directions of ``h``."""
        gamma = self.gamma(domain)
        return self._mean_over_directions(
            lambda hh, v: self._two_point(hh, v, gamma, int(phase)), h, direction
        )

    def choquet_capacity(self, element: str, size, direction=None, *, phase: int = 1,
                         domain: Domain | None = None) -> np.ndarray:  # fmt: skip
        """``T(K) = P(K hits phase)`` without walls: for segments of length ``size``, ``1 -
        q exp(-λ p l)`` (the segment crosses a Poisson number of planes, its ``N + 1``
        cells all of the other phases); for pairs of points, ``2 p - C(h)``."""
        if self.boundary_thickness > 0:
            raise ValueError("choquet_capacity: a mosaic without walls")
        size = np.asarray(size, dtype=float)
        p = self.phase_fractions[phase] if phase < len(self.phase_fractions) else 0.0
        if element == "segment":
            gamma = self.gamma(domain)
            return self._mean_over_directions(
                lambda hh, v: 1.0 - (1.0 - p) * np.exp(
                    -gamma * self.law().mean_abs_cosine(v) * p * hh),
                size, direction,
            )  # fmt: skip
        if element == "pair":
            return 2.0 * p - self.covariance(size, direction, phase=phase, domain=domain)
        raise ValueError(f"choquet_capacity of a mosaic: segment or pair, got {element!r}")

    def opening_density(self, domain: Domain | None = None) -> float:
        """The surface density of the planes whose cells the openings see."""
        return self.gamma(domain)

    def opening_distribution(self, r, dimension: int = 3, *, domain: Domain | None = None):
        """``G(r)``: the share of the volume of the cells removed by the opening of each cell
        by the balls of radius ``r`` (2: by the discs of a plane section; 1: by segments of a
        line), for isotropic normals (:func:`opening_survival`, Jeulin 2021, §7.6.5)."""
        if not self.law().isotropic:
            raise NotImplementedError("the opening size distribution: isotropic normals")
        return 1.0 - opening_survival(r, self.opening_density(domain), dimension)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        if self.surface_density is None and self.intensity is None and domain is None:
            return {f"volume_fraction_{k}": float(p) for k, p in
                    enumerate(self.phase_fractions) if self.boundary_thickness == 0}  # fmt: skip
        gamma = self.gamma(domain)
        law = self.law()
        bounded = self.bounded_cells()
        nv = gamma**3 * self.cell_factor()
        out = {"surface_density": gamma}
        for a, name in enumerate("xyz"):
            out[f"chord_intensity_{name}"] = gamma * law.mean_abs_cosine(np.eye(3)[a])
        if law.isotropic:
            out["chord_intensity"] = 0.5 * gamma
        out["edge_density"] = 0.5 * gamma**2 * law.mean_spanned(2)  # γ^2 / 2 E|u_1 x u_2|
        if bounded:
            out.update(intensity=nv, mean_cell_volume=1.0 / nv, mean_cell_surface=2.0 * gamma / nv,
                       mean_faces=6.0, mean_edges=12.0, mean_vertices=8.0)  # fmt: skip
            if law.isotropic:
                out["integral_range"] = 8.0 * math.pi / (0.5 * gamma) ** 3
            else:  # 2 ∫ λ(v)^-3 dv over the sphere: the mean over a half sphere times 8π
                lam = [gamma * law.mean_abs_cosine(v) for v in half_sphere(12)[0]]
                out["integral_range"] = (
                    8.0 * math.pi * float(np.dot(half_sphere(12)[1], np.asarray(lam) ** -3.0))
                )
        free = math.exp(-gamma * self.boundary_thickness)
        for k, p in enumerate(self.phase_fractions):
            out[f"volume_fraction_{k}"] = float(p) * free
        if self.wall_phase is not None:
            key = f"volume_fraction_{self.wall_phase}"
            out[key] = out.get(key, 0.0) + 1.0 - free
            out["wall_surface"] = 2.0 * gamma * free
        elif len(self.phase_fractions) >= 2:
            p1 = self.phase_fractions[1]
            out["volume_fraction"] = float(p1)
            out["specific_surface"] = 2.0 * p1 * (1.0 - p1) * gamma
            for k, p in enumerate(self.phase_fractions):
                out[f"specific_surface_{k}"] = 2.0 * p * (1.0 - p) * gamma
                if bounded:
                    out[f"euler_density_{k}"] = euler_density(3, nv, p)
                    out[f"euler_density_open_{k}"] = euler_density(3, nv, 1.0 - p)
                if law.isotropic and p < 1.0:
                    out[f"mean_chord_{k}"] = 1.0 / (0.5 * gamma * (1.0 - p))
            if bounded:
                out["euler_density"] = euler_density(3, nv, p1)
        return out


__all__ = [
    "Hyperplanes",
    "PoissonMosaic",
    "PoissonMosaicStructure",
    "ball_volume",
    "euler_density",
    "expected_cells",
    "isotropic_cell_intensity",
    "mean_abs_cosine",
    "mean_spanned_volume",
    "mosaic_covariance",
    "mosaic_image",
    "opening_survival",
    "three_point",
]
