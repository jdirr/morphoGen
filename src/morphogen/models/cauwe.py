"""Cauwe tessellations: Poisson planes doubled by parallel planes at random distances, the
model of the fragments of milled ores of Cauwe (1973), studied by Matheron (1971; Jeulin
2021, §7.8).

**Construction** (Definition 7.7). The Poisson tessellation of space, every plane of
which is replaced by a doublet of parallel planes a random distance ``H`` apart (law
``F_n``); or, mixed (§7.8.4), a doublet with the probability ``p`` and a single plane
otherwise. The planes of the doublets make thin slabs between them: more short chords than
Poisson planes give, which is what Cauwe's grains of ore showed. With ``γ`` the surface
density of all the planes, the doublets and single planes are a Poisson process of planes
of surface density ``γ_e = γ / (1 + p)``.

**What it shares with Poisson planes of density γ.** Each plane alone is a stationary
plane of the same law: a line meets ``λ(v) = γ E_φ|u . v|`` planes per unit length, the
surface density is ``γ``, and the intersections of two or three planes come from distinct
doublets (those of a doublet are parallel), Poisson as for Poisson planes, so that the
edges, vertices and cells have the same intensities (``N_V = γ^3 E|det(u_1, u_2, u_3)| /
6``), every vertex lies on three planes (each cell has 6 faces, 12 edges and 8 vertices
on average, Schneider & Weil 2008, Thm 10.3.1), and a box meets as many cells on average
(:func:`~morphogen.models.poisson_mosaic.expected_cells`). The mosaic's phases, its specific
surfaces ``2 p_k q_k γ``, mean chords ``1 / (λ q_k)`` and Euler characteristics are those of
the Poisson mosaic.

**What differs: the capacity** (Theorem 7.5). A convex set ``K`` of projection ``d(u)`` on
the normal ``u`` lies in one cell with the probability ``Q(K)``,

``log Q(K) = -γ_e E_φ[d(u) + p E min(H, d(u))]`` (Eq. 7.40, ``2 - F_n`` integrated over
``[0, d(u)]`` for ``p = 1``),

a doublet hitting ``K`` when either of its planes does. A segment of length ``l`` along
``v`` has ``d(u) = l |u . v|``; along a line the doublets are pairs of points ``H / |u .
v|`` apart, of the law ``F_(n-k)`` of Eq. 7.36 (``F_1(h) = ∫_0^1 2c F_3(hc) dc`` in space,
the doublets crossing a line weighted by ``|u . v|``). The mosaic has the covariance ``C(h)
= p_k^2 + p_k q_k Q(h)``; a segment crosses ``C_1`` single planes and ``C_2`` doublets
wholly, independent Poisson numbers of means

``Λ_1 = γ_e E_φ[(1 - p) s + 2 p E min(H, s)]`` and ``Λ_2 = γ_e p E_φ[s - E min(H, s)]``
(``s = l |u . v|``),

so that it lies in phase ``k`` with the probability ``p_k exp(-Λ_1 q_k - Λ_2 (1 -
p_k^2))`` (its lineal path function) and the cells cut a line into chords of survival
``Q(l) E_φ[|u.v| (1 + p (1 - F(l |u.v|)))] / E_φ[|u.v| (1 + p)]`` (``(1 - F_1(l)/2)
Q(l)`` for ``p = 1``, the book's number distribution of intercepts). The integral range of
the mosaic is ``∫ Q(h) dh``, the volume-weighted mean volume of the cells. Walls of
thickness ``t`` along the planes leave a point free with the probability ``exp(-γ_e (t + p
E min(H, t)))``.

**Realizations.** The doublets are drawn as the Poisson planes of
:class:`~morphogen.models.poisson_mosaic.Hyperplanes` (of density ``γ_e``, in a ball
enlarged by the largest spacing), each doubled with the probability ``p``: the structure
is an arrangement of planes, :class:`~morphogen.models.poisson_mosaic.PoissonMosaicStructure`,
its cells counted, labelled and given their phases by the keys of their planes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from morphogen._utils import check_fraction
from morphogen.distributions import Distribution, Uniform
from morphogen.domain import Domain
from morphogen.models.base import param, register, register_kind
from morphogen.models.poisson_mosaic import (
    Hyperplanes,
    PoissonMosaic,
    PoissonMosaicStructure,
    _keys,
)
from morphogen.seeding import SeedLike, make_rng

#: Gauss-Legendre cosines and weights on [0, 1]: the means over isotropic normals of
#: functions of ``|u . v|``, which is uniform on [0, 1] in space (Archimedes)
_COSINES, _COSINE_WEIGHTS = np.polynomial.legendre.leggauss(64)
_COSINES = 0.5 * (_COSINES + 1.0)
_COSINE_WEIGHTS = 0.5 * _COSINE_WEIGHTS


def cauwe_planes(rng, lower, upper, surface_density: float, spacing: Distribution,
                 doublets: float = 1.0, *, normals=None, axes=None, periodic: bool = False,
                 margin: float = 0.0) -> Hyperplanes:  # fmt: skip
    """The planes of a Cauwe tessellation meeting the box ``[lower, upper]`` (dilated by
    ``margin``): Poisson planes of density ``γ / (1 + p)`` (``normals`` or ``axes`` as
    :meth:`Hyperplanes.poisson`), each doubled with the probability ``doublets`` by a
    parallel plane at the distance drawn from ``spacing`` along its normal. Periodic
    families (planes normal to the axes of a periodic box) wrap their doubles around."""
    p = float(doublets)
    gamma_e = float(surface_density) / (1.0 + p)
    reach = 0.0 if (periodic and axes is not None) else float(spacing.upper())
    events = Hyperplanes.poisson(rng, lower, upper, gamma_e, normals=normals, axes=axes,
                                 periodic=periodic, margin=float(margin) + reach)  # fmt: skip
    twin = rng.random(len(events)) < p
    h = spacing.sample(rng, int(twin.sum())) if twin.any() else np.zeros(0)
    normals_ = np.concatenate([events.normals, events.normals[twin]])
    offsets = np.concatenate([events.offsets, events.offsets[twin] + h])
    keys = np.concatenate([events.keys, _keys(rng, int(twin.sum()))])
    periods = np.concatenate([events.periods, events.periods[twin]])
    wraps = periods > 0
    if np.any(wraps):
        lower = np.asarray(lower, dtype=float)
        for a in range(normals_.shape[1]):
            family = np.flatnonzero(wraps & (np.abs(normals_[:, a]) > 0.5))
            if len(family) == 0:
                continue
            offsets[family] = lower[a] + np.mod(offsets[family] - lower[a], periods[family])
            keys[family[-1]] = (np.bitwise_xor.reduce(keys[family[:-1]]) if len(family) > 1
                                else np.uint64(0))  # fmt: skip
    return Hyperplanes(normals_, offsets, keys, periods)


@register_kind
class CauweStructure(PoissonMosaicStructure):
    """The cells of the planes of a Cauwe tessellation in a box (the doublets and the
    single planes), of the phases drawn by their keys, with walls along the planes."""

    kind = "cauwe_tessellation"


@register
@dataclass(frozen=True)
class CauweTessellation(PoissonMosaic):
    """Cauwe tessellation (Cauwe 1973; Matheron 1971; Jeulin 2021, §7.8): the Poisson
    tessellation whose planes are doubled by parallel planes at random distances (the law
    ``spacing``), with the probability ``doublets`` (the mixture of §7.8.4; 1: Cauwe's
    tessellation), a model of the fragments of milled ores; each cell of a phase drawn
    independently, with walls of a phase along the planes. ``surface_density``: the area
    of all the planes per unit volume (the cells per unit volume are those of Poisson
    planes of that density)."""

    name = "cauwe_tessellation"
    family = "Tessellations and polycrystals"

    spacing: Distribution = param(
        Uniform(0.0, 1.0),
        doc="Distance between the two planes of a doublet (number or distribution; "
        "Cauwe's ores: uniform from 0)",
        kind="distribution",
        unit="length",
    )
    doublets: float = param(
        1.0, doc="Probability that a plane is doubled (1: Cauwe; 0: Poisson planes)",
        kind="fraction",
    )  # fmt: skip

    def _validate(self) -> None:
        super()._validate()
        check_fraction(self.doublets, "doublets", open_interval=False)
        if not self.spacing.upper() > 0.0:
            raise ValueError("spacing: a positive distance")

    @property
    def event_density(self) -> float:
        """``1 / (1 + p)``: the share of the surface density of the doublets and single
        planes (the events) in that of all the planes."""
        return 1.0 / (1.0 + float(self.doublets))

    def generate(self, domain: Domain, seed: SeedLike = None) -> CauweStructure:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        gamma = self.gamma(domain)
        planes = cauwe_planes(
            rng, domain.lower, domain.upper, gamma, self.spacing, self.doublets,
            normals=None if self.axes is not None else self.normals, axes=self.axes,
            periodic=domain.periodic, margin=2.0 / gamma,
        )  # fmt: skip
        return CauweStructure(
            domain, planes.normals, planes.offsets, planes.keys, planes.periods,
            self.phase_fractions, boundary_thickness=self.boundary_thickness,
            boundary_phase=self.wall_phase or 0, model=self, seed=seed_info,
        )  # fmt: skip

    # -- closed forms ---------------------------------------------------------------

    def _min_spacing(self, s) -> np.ndarray:
        """``E min(H, s) = ∫_0^s (1 - F(x)) dx``, interpolated in a table of 4097 points up
        to the largest spacing (beyond, ``E H``)."""
        top = float(self.spacing.upper())
        x = np.linspace(0.0, top, 4097)
        survival = 1.0 - np.asarray(self.spacing.cdf(x), dtype=float)
        table = np.concatenate([[0.0], np.cumsum(0.5 * (survival[1:] + survival[:-1])
                                                 * np.diff(x))])  # fmt: skip
        return np.interp(np.asarray(s, dtype=float), x, table)

    def _over_normals(self, g, v) -> np.ndarray:
        """``E_φ g(|u . v|)`` over the normals: Gauss-Legendre on the cosines for isotropic
        normals (uniform on [0, 1]), the rule of the law otherwise. ``g`` takes an array of
        cosines (the last axis)."""
        law = self.law()
        if law.isotropic:
            return g(_COSINES).dot(_COSINE_WEIGHTS)
        u, w = law.rule()
        return g(np.abs(u @ np.asarray(v, dtype=float))).dot(w)

    def _rates(self, h, v, gamma: float) -> tuple[np.ndarray, np.ndarray]:
        """``(Λ_1, Λ_2)`` of segments of lengths ``h`` along ``v``: the single planes and
        whole doublets crossing them (module docstring)."""
        p = float(self.doublets)
        ge = gamma * self.event_density
        r = np.abs(np.asarray(h, dtype=float))[..., None]

        def ones(c):
            s = r * c
            return (1.0 - p) * s + 2.0 * p * self._min_spacing(s)

        def twos(c):
            s = r * c
            return p * (s - self._min_spacing(s))

        return ge * self._over_normals(ones, v), ge * self._over_normals(twos, v)

    def cell_capacity(self, h, direction=None, *, domain: Domain | None = None) -> np.ndarray:
        """``Q(h)``: the probability that two points ``h`` apart lie in one cell (Eq. 7.40
        on the segment), along ``direction`` or averaged over the directions of ``h``."""
        gamma = self.gamma(domain)

        def f(hh, v):
            one, two = self._rates(hh, v, gamma)
            return np.exp(-one - two)

        return self._mean_over_directions(f, h, direction)

    def chord_survival(self, length, direction=None, *, domain: Domain | None = None):
        """The share of the chords of the cells (the intervals between consecutive planes
        along a line) longer than ``length``: ``Q(l) E_φ[|u.v| (1 + p (1 - F(l|u.v|)))] /
        E_φ[|u.v| (1 + p)]``."""
        p = float(self.doublets)
        law = self.law()
        v = np.asarray((0.0, 0.0, 1.0) if direction is None else direction, dtype=float)
        v = v / np.linalg.norm(v)
        if direction is None and not law.isotropic:
            raise ValueError("chord_survival: give a direction for anisotropic normals")
        r = np.abs(np.asarray(length, dtype=float))[..., None]
        top = self._over_normals(lambda c: c * (1.0 + p * (1.0 - self.spacing.cdf(r * c))), v)
        bottom = (1.0 + p) * self._over_normals(lambda c: c, v)
        return self.cell_capacity(length, v, domain=domain) * top / bottom

    def _two_point(self, h, v, gamma: float, phase: int) -> np.ndarray:
        if self.boundary_thickness > 0:
            raise NotImplementedError("covariance of a Cauwe mosaic: without walls")
        p = self.phase_fractions[phase] if phase < len(self.phase_fractions) else 0.0
        one, two = self._rates(h.reshape(-1), v, gamma)
        return (p * p + p * (1.0 - p) * np.exp(-one - two)).reshape(h.shape)

    def choquet_capacity(self, element: str, size, direction=None, *, phase: int = 1,
                         domain: Domain | None = None) -> np.ndarray:  # fmt: skip
        """``T(K) = P(K hits phase)`` without walls: for segments, ``1 - q exp(-Λ_1 p -
        Λ_2 (1 - q^2))`` (the segment meets ``1 + C_1 + 2 C_2`` cells, all of the other
        phases); for pairs of points, ``2 p - C(h)``."""
        if self.boundary_thickness > 0:
            raise ValueError("choquet_capacity: a mosaic without walls")
        p = self.phase_fractions[phase] if phase < len(self.phase_fractions) else 0.0
        q = 1.0 - p
        if element == "segment":
            gamma = self.gamma(domain)

            def f(hh, v):
                one, two = self._rates(hh, v, gamma)
                return 1.0 - q * np.exp(-one * p - two * (1.0 - q * q))

            return self._mean_over_directions(f, np.asarray(size, dtype=float), direction)
        if element == "pair":
            return 2.0 * p - self.covariance(size, direction, phase=phase, domain=domain)
        raise ValueError(f"choquet_capacity of a mosaic: segment or pair, got {element!r}")

    def spacing_on_lines(self, h) -> np.ndarray:
        """``F_1(h)``, the law of the distance between the two points of a doublet along a
        line, for isotropic normals: ``∫_0^1 2c F_3(hc) dc`` (Eq. 7.36, ``k = 2``)."""
        h = np.asarray(h, dtype=float)[..., None]
        c = (np.arange(2048) + 0.5) / 2048.0  # the midpoints: F_3 may jump
        return (2.0 * c * self.spacing.cdf(h * c)).mean(axis=-1)

    def section_spacing(self, h) -> np.ndarray:
        """``F_2(h)``: the law of the distance between the two lines of a doublet in a plane
        section, isotropic normals, a single plane a doublet of zero spacing (the atom
        ``1 - p`` at 0): ``(4/π) ∫_0^1 u² (1 - u²)^(-1/2) F_3(hu) du`` (Eq. 7.36, ``k = 1``)."""
        h = np.asarray(h, dtype=float)[..., None]
        t = (np.arange(4096) + 0.5) / 4096.0 * (0.5 * math.pi)  # u = sin t: a smooth weight
        u = np.sin(t)
        p = float(self.doublets)
        f3 = (1.0 - p) + p * self.spacing.cdf(h * u)
        return (4.0 / math.pi) * (u * u * f3).mean(axis=-1) * (0.5 * math.pi)

    def opening_distribution(self, r, dimension: int = 2, *, domain: Domain | None = None):
        """``G(r)``: the share of the area of the cells of a plane section removed by the
        opening of each cell by the discs of radius ``r`` (Matheron 1971; Jeulin 2021, p. 252,
        whose ``G(r)`` is ``1 - G(r)``): ``1 - G(r) = [1 + L r (2 - F_2(2r))]² exp(-L ∫_0^2r
        (2 - F_2(x)) dx)``, ``L = π γ_e / 4`` the length of the lines of the doublets (one per
        doublet) per unit area of the section, isotropic normals. Without doublets, the
        Poisson polygons of Eq. 7.35."""
        if dimension != 2:
            raise NotImplementedError("the opening of Cauwe cells: plane sections (dimension 2)")
        if not self.law().isotropic:
            raise NotImplementedError("the opening size distribution: isotropic normals")
        r = np.asarray(r, dtype=float)
        la = 0.25 * math.pi * self.gamma(domain) * self.event_density
        x = np.linspace(0.0, 1.0, 513)
        out = np.empty(r.shape)
        for i, rr in enumerate(r.reshape(-1)):
            grid = 2.0 * rr * x
            integral = np.trapezoid(2.0 - self.section_spacing(grid), grid) if rr > 0 else 0.0
            f = float(self.section_spacing(2.0 * rr))
            out.reshape(-1)[i] = (1.0 + la * rr * (2.0 - f)) ** 2 * math.exp(-la * integral)
        return 1.0 - out

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        out = super().theory(domain)
        if self.surface_density is None and self.intensity is None and domain is None:
            return out
        gamma = self.gamma(domain)
        ge = gamma * self.event_density
        p = float(self.doublets)
        out["event_surface_density"] = ge
        out["mean_spacing"] = float(self.spacing.mean())
        t = self.boundary_thickness
        if t > 0:
            free = math.exp(-ge * (t + p * float(self._min_spacing(t))))
            for k, f in enumerate(self.phase_fractions):
                out[f"volume_fraction_{k}"] = float(f) * free
            key = f"volume_fraction_{self.wall_phase}"
            share = (float(self.phase_fractions[self.wall_phase])
                     if self.wall_phase < len(self.phase_fractions) else 0.0)  # fmt: skip
            out[key] = share * free + 1.0 - free
            out["wall_surface"] = 2.0 * ge * (1.0 + p * (1.0 - float(self.spacing.cdf(t)))) * free
        elif self.law().isotropic:  # ∫ Q(h) dh = 4π ∫ r^2 Q(r) dr
            scale = 1.0 / (0.5 * gamma)
            r = np.linspace(0.0, 60.0 * scale, 4001)
            q = self.cell_capacity(r, (0.0, 0.0, 1.0), domain=domain)
            out["integral_range"] = float(4.0 * math.pi * np.trapezoid(r * r * q, r))
        return out


__all__ = ["CauweStructure", "CauweTessellation", "cauwe_planes"]
