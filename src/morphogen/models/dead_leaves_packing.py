"""Random packings of the intact grains of the dead leaves (Jeulin 2021, §11.3).

Spheres fall one after the other on the Poisson germs of space and time, of intensity
``θ(u)`` and of radii ``S λ(u)`` (``S`` drawn from a law, ``λ`` a function of the time
of fall with ``λ(0) = 1``). Seen from below, a sphere is intact when no sphere fallen
before it overlaps it, whether that one is intact or not: the intact spheres never
overlap, and form a random packing (§11.3.1; for spheres of one radius at a constant
intensity, the hard-core process of type II of Matérn). With constant sizes the packing
fills at most ``1/8`` of space; sizes shrinking with time fill much more (§11.3.3),
the smaller spheres falling between the larger.

Schedules (the intensity ``θ(u) μ(A'_0) = θ g(u)``, ``μ(A'_0) = E[(4/3) π S^3]``):

* ``constant``: ``λ = g = 1``, the time-homogeneous model;
* ``power``: ``λ(u) = (1 + u)^-α``, ``g(u) = (1 + u)^β``;
* ``exponential``: ``λ(u) = e^{-α u}``, ``g(u) = e^{β u}``.

``β = 3 α`` (the default) is the book's constant rate of implantation, ``θ(u) μ(A'(u)) =
θ``: the grains falling per unit time cover a constant fraction of space.

Theory, exact (the sphere fallen at ``u`` is intact when no germ of ``[0, u)`` lies within
the sum of the radii, a Poisson event):

* the fraction of space of the intact spheres (11.26)–(11.27), p. 344:
  ``p(t) = ∫_0^t θ(u) E_S[V(S λ(u)) exp(-∫_0^u θ(v) E_{S'}[V(S λ(u) + S' λ(v))] dv)] du``,
  ``V(r) = (4/3) π r^3``, the inner expectation the polynomial
  ``Σ_k C(3, k) (S λ(u))^{3-k} E[S^k] ∫_0^u θ λ^k``;
* the number of intact spheres per unit volume, and the moments of their radii counted
  by number and by volume (the size distributions (11.28)–(11.29), p. 345);
* the pair correlation of their centres, for spheres of one radius at each time: the
  two spheres fallen at ``w < u`` at the distance ``h >= R(u) + R(w)`` both intact when
  no germ of ``[0, u)`` comes within ``R(u) + R(v)`` of the later and none of ``[0, w)``
  within ``R(w) + R(v)`` of the earlier, so that ``ρ_2(h) = 2 ∫_0^t θ(u) ∫_0^u θ(w)
  exp(-E(u, w, h)) dw du``, ``E = ∫_0^u θ(v) V(R_u + R_v) dv + ∫_0^w θ(v) (V(R_w + R_v) -
  I(R_u + R_v, R_w + R_v, h)) dv``, ``I`` the volume of the lens of two balls. With a
  constant radius and intensity it is that of Matérn's type II: ``g(h) = 2 (U (1 -
  e^{-a V}) - V (1 - e^{-a U})) / (U (U - V)) / (1 - e^{-a V})^2 V`` for ``h >= 2R``,
  ``V`` the volume of the ball of radius ``2R``, ``U(h) = 2V - K_{2R}(h)`` that of the
  union of two of them, ``a`` the number of germs per unit volume, ``g = 2V / U(h)`` as
  ``a`` grows. The book's Theorem 11.4 and Corollary 11.1 (p. 349–351) keep the earlier
  sphere free of germs until ``u`` instead of ``w``, which gives ``(2 / (2 - r_2))^2``
  in that limit, and its disks (p. 352) lack the factor ``2 / π`` of their covariogram.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from morphogen import theory as closed
from morphogen._utils import check_positive
from morphogen.distributions import Distribution
from morphogen.domain import Domain
from morphogen.kernels.sequential import intact_grains
from morphogen.models.base import Model, param, register
from morphogen.models.union import PrimitiveUnion
from morphogen.primitives import Spheres
from morphogen.seeding import SeedLike, make_rng

#: The schedules of the sizes and of the intensity of the fall.
SCHEDULES = ("constant", "power", "exponential")


def _ball(r) -> np.ndarray:
    """The volume of a ball of radius ``r``."""
    return 4.0 / 3.0 * math.pi * np.asarray(r, dtype=float) ** 3


def _lens_volume(a, b, h) -> np.ndarray:
    """The volume of the intersection of two balls of radii ``a`` and ``b`` whose centres
    are ``h`` apart (broadcasts)."""
    a, b, h = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (a, b, h)))
    small = np.minimum(a, b)
    out = np.where(h <= np.abs(a - b), 4.0 / 3.0 * math.pi * small**3, 0.0)
    part = (h > np.abs(a - b)) & (h < a + b)
    hh = np.where(part, h, 1.0)
    lens = (math.pi * (a + b - hh) ** 2
            * (hh**2 + 2.0 * hh * (a + b) - 3.0 * (a - b) ** 2) / (12.0 * hh))  # fmt: skip
    return np.where(part, lens, out)


def _gauss(lower, upper, n: int):
    """Gauss-Legendre nodes and weights on ``[lower, upper]`` (broadcasts over arrays of
    bounds: the nodes on the last axis)."""
    x, w = np.polynomial.legendre.leggauss(n)
    lower = np.asarray(lower, dtype=float)[..., None]
    upper = np.asarray(upper, dtype=float)[..., None]
    half = 0.5 * (upper - lower)
    return lower + half * (x + 1.0), half * w


@register
@dataclass(frozen=True)
class DeadLeavesPacking(Model):
    """Random packings of the intact grains of the dead leaves (Jeulin 2021, §11.3):
    spheres fall on Poisson germs of space and time, their sizes shrinking with time; a
    sphere is kept when no sphere fallen before it overlaps it, kept or not. Constant
    sizes fill at most 1/8 of space (Matérn's hard-core process of type II); shrinking
    sizes give dense packings."""

    name = "dead_leaves_packing"
    family = "Point processes and Boolean models"
    phases: ClassVar[dict[int, str]] = {0: "matrix", 1: "grains"}
    count_label = "grains"

    radius: Distribution = param(
        doc="Radius of the grains at the start of the fall (S; at the time u: S λ(u))",
        kind="distribution",
        unit="length",
    )
    intensity: float = param(
        1.0,
        doc="Grains falling per unit time and per volume E[V(S)] at the start, θ μ(A'0)",
    )
    time: float = param(2.0, doc="Duration of the fall, t")
    schedule: str = param(
        "constant",
        doc="Sizes and intensity over time: constant, power (λ = (1+u)^-α, g = (1+u)^β) or "
        "exponential (λ = e^-αu, g = e^βu)",
        kind="str",
    )
    size_exponent: float = param(1.0, doc="Rate α at which the sizes shrink")
    rate_exponent: float | None = param(
        None,
        doc="Rate β at which the intensity grows (default 3α: a constant rate of "
        "implantation, the volume falling per unit time constant)",
    )

    def _validate(self) -> None:
        check_positive(self.intensity, "intensity")
        check_positive(self.time, "time")
        if self.schedule not in SCHEDULES:
            raise ValueError(f"schedule: one of {', '.join(SCHEDULES)}, got {self.schedule!r}")
        if self.size_exponent < 0:
            raise ValueError("size_exponent: a non-negative rate")
        if self.schedule != "constant" and self.size_exponent == 0 and self.beta == 0:
            raise ValueError("power and exponential schedules: give size_exponent or "
                             "rate_exponent")  # fmt: skip

    @property
    def beta(self) -> float:
        """The rate ``β`` of growth of the intensity."""
        if self.schedule == "constant":
            return 0.0
        return 3.0 * self.size_exponent if self.rate_exponent is None else self.rate_exponent

    # -- the schedule ----------------------------------------------------------------

    def size(self, u) -> np.ndarray:
        """``λ(u)``: the factor of the radii of the grains falling at the time ``u``."""
        u = np.asarray(u, dtype=float)
        a = self.size_exponent
        if self.schedule == "power":
            return (1.0 + u) ** -a
        if self.schedule == "exponential":
            return np.exp(-a * u)
        return np.ones_like(u)

    def _growth(self, u) -> np.ndarray:
        u = np.asarray(u, dtype=float)
        if self.schedule == "power":
            return (1.0 + u) ** self.beta
        if self.schedule == "exponential":
            return np.exp(self.beta * u)
        return np.ones_like(u)

    def _cumulative(self, u) -> np.ndarray:
        """``G(u) = ∫_0^u g``."""
        u = np.asarray(u, dtype=float)
        b = self.beta
        if self.schedule == "power":
            return np.log1p(u) if b == -1.0 else ((1.0 + u) ** (b + 1.0) - 1.0) / (b + 1.0)
        if self.schedule == "exponential":
            return u if b == 0.0 else np.expm1(b * u) / b
        return u

    def _inverse_cumulative(self, y) -> np.ndarray:
        y = np.asarray(y, dtype=float)
        b = self.beta
        if self.schedule == "power":
            return np.expm1(y) if b == -1.0 else (1.0 + (b + 1.0) * y) ** (1.0 / (b + 1.0)) - 1.0
        if self.schedule == "exponential":
            return y if b == 0.0 else np.log1p(b * y) / b
        return y

    @property
    def mean_initial_volume(self) -> float:
        """``μ(A'_0) = E[(4/3) π S^3]``."""
        return 4.0 / 3.0 * math.pi * self.radius.moment(3)

    def germ_density(self, u) -> np.ndarray:
        """``θ(u)``: the germs per unit volume and per unit time at the time ``u``."""
        return self.intensity * self._growth(u) / self.mean_initial_volume

    # -- realizations ------------------------------------------------------------------

    def generate(self, domain: Domain, seed: SeedLike = None) -> PrimitiveUnion:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        rmax = self.radius.upper()  # the sizes only shrink
        if domain.periodic:
            if 2.0 * rmax >= min(domain.size):
                edge = min(domain.size)
                raise ValueError(f"{self.name}: grains (radius {rmax:g}) must be smaller "
                                 f"than half the periodic box (edge {edge:g})")  # fmt: skip
            window = domain
        else:  # the intact grains hitting the domain, exactly
            window = domain.dilated(3.0 * rmax)
        total = float(self._cumulative(self.time))
        mean = self.intensity * total / self.mean_initial_volume * window.volume
        n = int(rng.poisson(mean))
        if n > 50_000_000:
            raise ValueError(f"{self.name}: {n} grains to drop; shorten the fall (time)")
        times = self._inverse_cumulative(rng.random(n) * total)
        centers = window.lower + rng.random((n, 3)) * window.lengths
        radii = self.radius.sample(rng, n) * self.size(times) if n else np.zeros(0)
        lengths = window.lengths if domain.periodic else None
        kept = intact_grains(centers, radii, times, lengths)
        spheres = Spheres(centers[kept], radii[kept])
        if not domain.periodic:
            spheres = spheres.subset(domain.distance_to_box(spheres.centers) <= spheres.radii)
        return PrimitiveUnion(domain, spheres=spheres, model=self, seed=seed_info)

    def expected_count(self, domain: Domain) -> float:
        """Mean number of intact grains whose centres lie in the domain."""
        return self.number_density() * domain.volume

    # -- theory --------------------------------------------------------------------------

    def _survival(self, u, s):
        """``exp(-∫_0^u θ(v) E_{S'}[V(s λ(u) + S' λ(v))] dv)``: the probability that the
        sphere of radius ``s λ(u)`` fallen at ``u`` is intact (``u``, ``s`` broadcast)."""
        u = np.asarray(u, dtype=float)
        s = np.asarray(s, dtype=float)
        v, wv = _gauss(0.0, u, 48)  # (..., 48)
        theta = self.germ_density(v)
        lam_v = self.size(v)
        m = [self.radius.moment(k) for k in range(4)]
        a = (s * self.size(u))[..., None]
        poly = sum(math.comb(3, k) * a ** (3 - k) * m[k] * lam_v**k for k in range(4))
        exponent = np.sum(wv * theta * 4.0 / 3.0 * math.pi * poly, axis=-1)
        return np.exp(-exponent)

    def _exclusion(self, s) -> np.ndarray:
        """``E_{S'}[V(s + S')]``: the mean volume in which a germ of the constant schedule
        hits a sphere of radius ``s``."""
        s = np.asarray(s, dtype=float)
        m = [self.radius.moment(k) for k in range(4)]
        return 4.0 / 3.0 * math.pi * sum(math.comb(3, k) * s ** (3 - k) * m[k] for k in range(4))

    def _weights(self, t: float | None = None, n: int = 96):
        """Nodes of the time and of the factor ``S``, with the weights ``θ(u) P(intact)``
        of the intact grains they stand for (per unit volume). The constant schedule
        integrates over the time in closed form: ``(1 - e^{-θ t m(S)}) / m(S)``, ``m(S) =
        E_{S'}[V(S + S')]``."""
        t = self.time if t is None else float(t)
        s, ws = self.radius.quadrature(32)
        if self.schedule == "constant":
            m = self._exclusion(s)
            theta = float(self.germ_density(0.0))
            w = ws * -np.expm1(-theta * t * m) / m
            return s[None, :], w[None, :]
        u, wu = _gauss(0.0, t, n)
        surv = self._survival(u[:, None], s[None, :])  # (n, S)
        w = (wu * self.germ_density(u))[:, None] * ws[None, :] * surv
        radii = s[None, :] * self.size(u)[:, None]
        return radii, w

    def volume_fraction(self, t: float | None = None) -> float:
        """``p(t)`` (11.26)–(11.27), p. 344: the fraction of space of the intact grains."""
        radii, w = self._weights(t)
        return float(np.sum(w * 4.0 / 3.0 * math.pi * radii**3))

    def number_density(self, t: float | None = None) -> float:
        """The number of intact grains per unit volume (the denominator of (11.28))."""
        return float(np.sum(self._weights(t)[1]))

    def radius_moment(self, k: int, weighting: str = "number") -> float:
        """``E[R^k]`` of the intact grains counted by number (11.28) or by volume (11.29),
        p. 345."""
        radii, w = self._weights()
        if weighting == "volume":
            w = w * radii**3
        elif weighting != "number":
            raise ValueError(f"weighting: number or volume, got {weighting!r}")
        return float(np.sum(w * radii**k) / np.sum(w))

    def pair_correlation(self, h) -> np.ndarray:
        """``g(h)`` of the centres of the intact grains (see the module), for a radius law
        of one value."""
        if self.radius.std() > 1e-12 * self.radius.mean():
            raise NotImplementedError("the pair correlation needs grains of one radius at "
                                      "each time")  # fmt: skip
        h = np.atleast_1d(np.asarray(h, dtype=float))
        r0 = self.radius.mean()
        t = self.time
        u, wu = _gauss(0.0, t, 40)  # the later grain
        w, ww = _gauss(0.0, u, 40)  # the earlier, (40, 40)
        ru = r0 * self.size(u)[:, None]
        rw = r0 * self.size(w)
        # E: the later grain free of germs over [0, u)
        v1, wv1 = _gauss(0.0, u, 40)  # (40, 40)
        e_later = np.sum(wv1 * self.germ_density(v1)
                         * _ball(ru + r0 * self.size(v1)), axis=-1)  # fmt: skip
        v2, wv2 = _gauss(0.0, w, 32)  # (40, 40, 32)
        theta2 = self.germ_density(v2)
        rv2 = r0 * self.size(v2)
        a = ru[:, :, None] + rv2
        b = rw[:, :, None] + rv2
        out = np.empty(len(h))
        for k, hk in enumerate(h):
            e_earlier = np.sum(wv2 * theta2 * (_ball(b) - _lens_volume(a, b, hk)),
                               axis=-1)  # fmt: skip
            inner = (self.germ_density(w) * np.exp(-e_later[:, None] - e_earlier)
                     * (hk >= ru + rw))  # fmt: skip
            out[k] = 2.0 * np.sum(wu * self.germ_density(u) * np.sum(ww * inner, axis=-1))
        return out / self.number_density() ** 2

    def matern_pair_correlation(self, h) -> np.ndarray:
        """Matérn's type II in closed form (one radius, constant schedule)."""
        if self.schedule != "constant" or self.radius.std() > 1e-12 * self.radius.mean():
            raise NotImplementedError("one radius and a constant schedule")
        h = np.asarray(h, dtype=float)
        r = self.radius.mean()
        a = float(self.germ_density(0.0)) * self.time  # germs per unit volume
        v = _ball(2.0 * r)
        u = 2.0 * v - closed.sphere_covariogram(h, 2.0 * r)
        rho = -math.expm1(-a * v) / v
        core = h >= 2.0 * r  # there U > V
        u = np.where(core, u, 2.0 * v)
        rho2 = 2.0 * (u * -math.expm1(-a * v) + v * np.expm1(-a * u)) / (v * u * (u - v))
        return np.where(core, rho2 / rho**2, 0.0)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        p = self.volume_fraction()
        out = {"volume_fraction": p, "number_density": self.number_density(),
               "mean_radius": self.radius_moment(1),
               "mean_radius_by_volume": self.radius_moment(1, "volume")}  # fmt: skip
        if self.schedule == "constant":
            out["volume_fraction_limit"] = self.volume_fraction(math.inf)
        return out
