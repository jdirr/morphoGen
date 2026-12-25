"""Random functions built on Poisson germs, and the random sets of their thresholds (Jeulin
2021, ch. 9, 11, 13, 14 and 15).

A *primary function* is a radial profile of the distance ``d`` to its germ, ``Z'(x) = H f(d /
R)`` over its support ``d <= R`` (:data:`~morphogen.kernels.primary.PROFILES`: cones and
power cones ``1 - u^α``, paraboloids, half spheres ``sqrt(1 - u^2)`` (the spherical
thresholds of §14.2.8), cylinders (a constant value, the random tokens and the cylinder
primary functions of §14.2.6), Gaussian bumps and their Laplacian), of random radius ``R``
and height ``H`` (``H = R`` by default: similar functions). The germs are Poisson points of
intensity ``θ``, or Poisson lines or planes (the *varieties*, §9.13), isotropic, of length or
area ``θ`` per unit volume; the *coverage* ``c = θ E[m(R)]`` is the mean number of supports
over a point, ``m(r)`` the measure of the ball, disc or segment of radius ``r`` about a
point orthogonal to the germs (``4/3 π r^3``, ``π r^2``, ``2 r``). The models combine them:

* :class:`BooleanFunction` (``boolean_function``, ch. 9): the supremum ``Z(x) = ∨_k Z'_k(x
  - x_k)`` over a floor 0 (the Boolean islands), or the infimum of pits;
* :class:`DeadLeavesFunction` (``dead_leaves_function``, §11.5): the value of the last
  function that covered ``x`` (a sequence of functions falling one on another);
* :class:`AlternateFunction` (``alternate_function``, ch. 13): deposits ``Z ∨ Z'`` and
  abrasions ``Z ∧ (top - Z')`` alternating in time;
* :class:`DilutionFunction` (``dilution_function``, ch. 15): the sum (shot noise; random
  tokens; the number ``N(x)`` of grains covering ``x``).

The phases of a realization are the classes of thresholds ``t_1 < ... < t_m`` of ``Z``: a
point is of the phase ``#{i: Z(x) > t_i}`` (phase 1 is ``Z > t`` with one threshold). The
thresholds are given, or set by the fractions of the phases from the law of ``Z``.

Theory. With ``r(z) = R f^-1(z / H)`` the radius of the section ``{Z' > z}`` of a function
(empty above ``H``) and ``J(h; r_1, r_2)`` the cross covariogram of two sections about
points ``h`` apart (two balls: (14.58); the lens of two discs and the overlap of two
segments, averaged over the isotropic directions of the varieties):

* **Boolean function** (9.6, 9.7, 9.8, 9.38): ``P(Z <= z) = exp(-θ E[m(r(z))])``; ``P(Z(x)
  <= z_1, Z(x + h) <= z_2) = exp(-θ E[m(r_1) + m(r_2) - J(h; r_1, r_2)])``; the supremum
  over a ball of radius ``ρ``, ``exp(-θ E[m(r(z) + ρ)])`` (the change of support). The
  thresholds are Boolean models of the sections.
* **Dead leaves function** (11.75, 11.79, 11.95, 11.105), complete coverage: ``P(Z > z) =
  E[m(r(z))] / E[m(R)]`` (times ``1 - e^-c`` for a finite coverage ``c``), the law of the
  primary function at a uniform point of its support; ``P(Z(x) > z_1, Z(x + h) > z_2) =
  (E[J(h; r_1, r_2)] - E[J(h; r_1, R)] T(z_2) - E[J(h; R, r_2)] T(z_1) + 2 E[m(R)] T(z_1)
  T(z_2)) / (2 E[m(R)] - E[J(h; R, R)])``; the infimum over a ball, ``P(Z_∧(B_ρ) > z) =
  E[m(r(z) - ρ)] / E[m(R + ρ)]`` for profiles vanishing on the edge of their support; the
  visible summits, ``1 / E[m(R)]`` per unit volume (``(1 - e^-c) / E[m(R)]``).
* **Alternate function** (13.10, 13.14): ``P(Z > z) = θ_1 K_1(z) / (θ_1 K_1(z) + θ_2 K_2(z))``,
  ``K_1(z) = E[m(r(z))]`` over the deposits, ``K_2(z)`` the same of the sections ``{top - H f
  <= z}`` of the abrasions; the bivariate law (13.14).
* **Dilution function** (15.8, 15.10, 15.20, 15.23): ``E[Z] = θ E[∫ Z']``, ``Cov(Z(x), Z(x +
  h)) = θ E[g(h)]``, ``g`` the transitive covariogram of the primary function; with tokens of
  value 1, ``N(x)`` is Poisson of mean ``c``, ``(N(x), N(x + h))`` bivariate Poisson (the
  shared part of mean ``θ E[J(h; R, R)]``), and ``P(B_ρ ⊂ A_m) = (θ E[m(R - ρ)])^m / m!
  exp(-θ E[m(R + ρ)])`` for ``A_m = {N = m}``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import ClassVar

import numpy as np
from scipy.optimize import brentq

from morphogen._utils import check_fraction, check_positive, warn_once
from morphogen.distributions import Distribution
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.kernels.primary import (
    ALTERNATE,
    FIRST,
    GERMS,
    PROFILES,
    SUM,
    SUP,
    combine,
    combine_points,
)
from morphogen.models.affine import ANISOTROPY, Anisotropy, anisotropic
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.orientations import orthonormal_basis
from morphogen.seeding import SeedLike, make_rng

#: Combinations of the primary functions, by their kernel modes.
COMBINATIONS = {"sup": SUP, "first": FIRST, "alternate": ALTERNATE, "sum": SUM}
#: Gauss-Legendre nodes on [0, 1] (directions, profiles).
_GL_X, _GL_W = np.polynomial.legendre.leggauss(48)
_GL_X, _GL_W = 0.5 * (_GL_X + 1.0), 0.5 * _GL_W


# -- profiles and sections --------------------------------------------------------------------


@lru_cache(maxsize=256)
def _quadrature(law: Distribution, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and normalized weights of a law (cached: the rules of many nodes are slow)."""
    x, w = law.quadrature(n)
    x, w = np.asarray(x, dtype=float), np.asarray(w, dtype=float)
    return x, w / np.sum(w)


def _above_value(q: float, below: float, above: float, value: float) -> bool:
    """Whether the level that leaves the share ``q`` of a law below it stands above a ``value`` that
    the function keeps over a part of the space, where the law goes from ``below`` to ``above``: on
    the side of the nearest share, but for one that leaves nothing on a side of the level when the
    other leaves some. Says what is obtained, unless it is about what is asked."""
    none_below, none_above = below <= 1e-9, above >= 1.0 - 1e-9
    up = above - q <= q - below if none_below == none_above else none_below
    share = above if up else below
    if abs(share - q) > max(2e-3, 0.05 * min(q, 1.0 - q)):  # (the laws are sums over some nodes)
        warn_once(f"random function: a fraction {q:.4g} of the space asked below a threshold, "
                  f"{share:.4g} obtained: the function keeps the value {value:.4g} over "
                  f"{above - below:.4g} of the space")  # fmt: skip
    return up


def _level_of(distribution, q: float, lo: float, hi: float, rounding: float = 0.0) -> float:
    """The level ``t`` of a law within ``[lo, hi]`` with ``P(Z <= t) = q``. ``hi`` may be far above
    nearly all the values, as the largest height of a law with a long tail: the level is found to
    its own precision, or to the ``rounding`` of the values (small differences of large numbers).
    Where an atom of the law holds ``q``, the level is beside it (:func:`_above_value`). It is
    midway between the values that the function takes around it, if they leave room: the images of
    the values are in single precision, and their surfaces are interpolated."""
    span = (hi - lo) or abs(hi) or 1.0
    a, b = lo - 1e-9 * span, hi + 1e-9 * span
    law = lambda z: float(distribution(z))  # noqa: E731
    if law(a) >= q:
        return a
    if law(b) <= q:
        return b
    small, digits = 1e-20 * span, 1e-15
    t = brentq(lambda z: law(z) - q, a, b, xtol=small, rtol=digits, maxiter=1000)
    eps = max(4.0 * (small + digits * abs(t)), rounding)
    below, above = law(t - eps), law(t + eps)

    def room(side: float, there: float) -> float:
        """How far from ``t`` on a side the function takes no value: the law stays ``there``."""
        free = lambda d: abs(law(t + side * d) - there) <= 1e-9  # noqa: E731
        far = span
        while far > eps and not free(far):
            far *= 0.25
        if eps < far < span:
            taken = 4.0 * far
            for _ in range(16):
                middle = 0.5 * (far + taken)
                far, taken = (middle, taken) if free(middle) else (far, middle)
        return far

    seen = 1e-6 * abs(t)  # (what single precision tells apart, with a margin)
    if above - below <= 1e-9:
        if law(t - seen) < below - 1e-9 and law(t + seen) > above + 1e-9:
            return float(t)  # among values of every size
        down, up = room(-1.0, below), room(1.0, above)
        return float(t + 0.5 * (up - down)) if max(down, up) < span else float(t)
    side, there = -1.0, below
    if _above_value(q, below, above, t if abs(t) > 1e-12 * span else 0.0):
        side, there = 1.0, above
    away = max(0.5 * room(side, there), eps)
    # among the other values where hardly any lies that near
    if away < seen and abs(law(t + side * seen) - there) <= 1e-3 * (above - below):
        away = seen
    return float(t + side * away)


def _level_of_draws(draws: np.ndarray, q: float) -> float:
    """The level of :func:`_level_of` for a law known by its sorted ``draws``: midway between two of
    them that differ, not by the rounding of their sums (0.1 + 0.2 and 0.3) alone."""
    n = len(draws)
    value = draws[int(np.clip(round(q * n), 1, n - 1)) - 1]
    # (a sum of values of one sign is rounded with itself, a difference with its largest terms)
    same = 1e-12 * float(abs(value) if draws[0] >= 0.0 else max(-draws[0], abs(draws[-1])))
    below = int(np.searchsorted(draws, value - same, "left"))
    above = int(np.searchsorted(draws, value + same, "right"))
    k = above if _above_value(q, below / n, above / n, float(value)) else below
    lower = draws[k - 1] if k > 0 else draws[0] - 1.0
    return float(0.5 * (lower + (draws[k] if k < n else lower + 1.0)))


def profile_values(primary: str, exponent: float, u) -> np.ndarray:
    """The profile ``f(u)`` on ``0 <= u <= 1`` (:data:`~morphogen.kernels.primary.PROFILES`)."""
    u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    if primary == "power":
        return 1.0 - u**exponent
    if primary == "sphere":
        return np.sqrt(np.maximum(1.0 - u * u, 0.0))
    if primary == "cylinder":
        return np.ones_like(u)
    if primary == "gaussian":
        return np.exp(-8.0 * u * u)
    return (1.0 - 16.0 * u * u / exponent) * np.exp(-8.0 * u * u)


def section_fraction(primary: str, exponent: float, s, strict: bool = True) -> np.ndarray:
    """The radius of the section ``{f > s}`` (``{f >= s}`` unless ``strict``) of the unit
    profile: ``f^-1(s)``, 1 below the profile (``s <= 0``), 0 above it. Monotone profiles."""
    s = np.asarray(s, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        if primary == "power":
            u = np.power(np.clip(1.0 - s, 0.0, 1.0), 1.0 / exponent)
        elif primary == "sphere":
            u = np.sqrt(np.clip(1.0 - s * s, 0.0, 1.0))
        elif primary == "cylinder":
            u = np.where(s < 1.0, 1.0, 0.0) if strict else np.where(s <= 1.0, 1.0, 0.0)
        elif primary == "gaussian":
            u = np.minimum(np.sqrt(np.maximum(-np.log(np.maximum(s, 1e-300)) / 8.0, 0.0)), 1.0)
        else:
            raise ValueError("the hat profile is not monotone: its sections are not balls")
    u = np.where(s <= 0.0, 1.0, u)
    return np.where(s >= 1.0, 0.0 if strict or primary != "cylinder" else u, u)


def _higher(height: Distribution, level, strict: bool = True) -> np.ndarray:
    """The probability that a height is above ``level`` (at it too, unless ``strict``)."""
    return 1.0 - height.cdf(level if strict else np.nextafter(level, -np.inf))


def _heights_about(height: Distribution, levels, strict: bool = True):
    """The heights (nodes and weights) of cylinders for their sections above the ``levels`` (at
    them too, unless ``strict``), which are the support or nothing: a height on each side of the
    levels, with its probability."""
    z = np.unique(np.clip(levels, 0.0, 1e300))  # (the heights are positive and finite)
    w = -np.diff(_higher(height, z, strict), prepend=1.0, append=0.0)
    sides = [0.5 * z[:1], 0.5 * (z[1:] + z[:-1]), [max(2.0 * z[-1], height.upper())]]
    return np.concatenate(sides)[w > 0.0], w[w > 0.0]


def _radii_about(radius: Distribution, rule, levels, strict: bool = True):
    """The ``rule`` (nodes and weights) of the radii of cylinders as high as wide, for their
    sections above the ``levels`` (at them too, unless ``strict``): beside each level, the
    probability that the nodes leave on its wrong side."""
    r, w = rule
    z = np.unique(np.clip(levels, 0.0, 1e300))
    above = r > z[:, None] if strict else r >= z[:, None]
    missing = _higher(radius, z, strict) - np.sum(w * above, axis=1)
    z, missing = z[(z > 0.0) & (missing != 0.0)], missing[(z > 0.0) & (missing != 0.0)]
    sides = (np.nextafter(z, np.inf), z) if strict else (z, np.nextafter(z, 0.0))
    return np.concatenate([r, *sides]), np.concatenate([w, missing, -missing])


def _share_above(primary, exponent, radius, height, level, strict: bool) -> np.ndarray:
    """``E[m(R r(level / H))] / E[m(R)]``: the mean share of the supports (balls) where a function
    ``H f(d / R)``, of independent laws, exceeds ``level`` (reaches it, unless ``strict``)."""
    level = np.asarray(level, dtype=float)
    if primary == "cylinder":  # the supports of the functions that are as high
        return _higher(height, level, strict)
    r, wr = _quadrature(radius, 48)
    h, wh = _quadrature(height, 48)
    s = section_fraction(primary, exponent, level[..., None] / h, strict)  # level.shape + (n_h,)
    shape = (-1,) + (1,) * s.ndim
    m = measure("points", r.reshape(shape) * s[None])  # (n_r,) + level.shape + (n_h,)
    k = np.sum(np.sum(wr.reshape(shape) * m, axis=0) * wh, axis=-1)
    return k / float(np.sum(wr * measure("points", r)))


def measure(germs: str, r) -> np.ndarray:
    """``m(r)``: the measure of the ball, the disc or the segment of radius ``r`` (points,
    lines, planes): the mean number of germs of unit intensity within ``r`` of a point."""
    r = np.maximum(np.asarray(r, dtype=float), 0.0)
    if germs == "points":
        return 4.0 / 3.0 * math.pi * r**3
    if germs == "lines":
        return math.pi * r * r
    return 2.0 * r


def _ball_lens(h, r1, r2) -> np.ndarray:
    """Volume of the intersection of two balls of radii ``r1``, ``r2`` whose centres are
    ``h`` apart (the bispherical covariogram, Jeulin 2021, Eq. 14.58)."""
    h, r1, r2 = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (h, r1, r2)))
    small = np.minimum(r1, r2)
    out = np.where(h <= np.abs(r1 - r2), 4.0 / 3.0 * math.pi * small**3, 0.0)
    lens = (h < r1 + r2) & (h > np.abs(r1 - r2))
    with np.errstate(divide="ignore", invalid="ignore"):
        v = (math.pi * (r1 + r2 - h) ** 2 * (h * h + 2 * h * (r1 + r2) - 3 * (r1 - r2) ** 2)
             / (12.0 * h))  # fmt: skip
    return np.where(lens, v, out) * ((r1 > 0) & (r2 > 0))


def _disc_lens(s, r1, r2) -> np.ndarray:
    """Area of the intersection of two discs of radii ``r1``, ``r2``, ``s`` apart."""
    s, r1, r2 = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (s, r1, r2)))
    small = np.minimum(r1, r2)
    out = np.where(s <= np.abs(r1 - r2), math.pi * small**2, 0.0)
    lens = (s < r1 + r2) & (s > np.abs(r1 - r2))
    with np.errstate(divide="ignore", invalid="ignore"):
        a1 = np.arccos(np.clip((s * s + r1 * r1 - r2 * r2) / (2 * s * r1), -1.0, 1.0))
        a2 = np.arccos(np.clip((s * s + r2 * r2 - r1 * r1) / (2 * s * r2), -1.0, 1.0))
        k = np.sqrt(np.maximum((-s + r1 + r2) * (s + r1 - r2) * (s - r1 + r2) * (s + r1 + r2),
                               0.0))  # fmt: skip
        v = r1 * r1 * a1 + r2 * r2 * a2 - 0.5 * k
    return np.where(lens, v, out) * ((r1 > 0) & (r2 > 0))


def cross_covariogram(germs: str, h, r1, r2) -> np.ndarray:
    """``J(h; r1, r2)``: the mean number (per unit intensity) of germs whose sections of radii
    ``r1`` about ``x`` and ``r2`` about ``x + h`` cover both points: the intersection of two
    balls (points); of two discs, ``h`` projected on a plane orthogonal to an isotropic line;
    of two segments, ``h`` projected on the normal of an isotropic plane. Broadcasts."""
    h = np.asarray(h, dtype=float)
    if germs == "points":
        return _ball_lens(h, r1, r2)
    c = _GL_X.reshape((-1,) + (1,) * np.broadcast(h, r1, r2).ndim)
    w = _GL_W.reshape(c.shape)
    if germs == "lines":
        return np.sum(w * _disc_lens(h * np.sqrt(1.0 - c * c), r1, r2), axis=0)
    s = h * c
    r1, r2 = np.asarray(r1, dtype=float), np.asarray(r2, dtype=float)
    overlap = np.minimum(r1, s + r2) - np.maximum(-r1, s - r2)
    return np.sum(w * np.maximum(overlap, 0.0) * ((r1 > 0) & (r2 > 0)), axis=0)


def _mean_covariogram(germs: str, h, r1, r2, w) -> np.ndarray:
    """``E[J(h; r_1, r_2)]`` at the distances ``h``: the sum of :func:`cross_covariogram` over
    the nodes of a law (sections ``r1`` and ``r2``, weights ``w``), a part of them at a time:
    each one counts 48 directions on lines and planes."""
    h = np.asarray(h, dtype=float)
    there = np.flatnonzero((r1 > 0.0) & (r2 > 0.0))
    out, size = np.zeros(h.shape), max(1, 20_000 // max(h.size, 1))
    for k in range(0, len(there), size):
        n = there[k : k + size]
        out = out + np.sum(w[n] * cross_covariogram(germs, h[..., None], r1[n], r2[n]), axis=-1)
    return out


@lru_cache(maxsize=64)
def _unit_transitive(germs: str, primary: str, exponent: float) -> tuple[np.ndarray, np.ndarray]:
    """The transitive covariogram ``g(s) = ∫ f(|y|) f(|y + s e|) dy`` of the unit profile in the
    space orthogonal to the germs (3, 2 or 1 dimensions), tabulated on ``0 <= s <= 2``."""
    s = np.linspace(0.0, 2.0, 401)
    xu, wu = np.polynomial.legendre.leggauss(96)
    u, wu = 0.5 * (xu + 1.0), 0.5 * wu  # [0, 1]
    fu = profile_values(primary, exponent, u)
    out = np.empty_like(s)
    if germs == "points":  # bispherical coordinates
        for i, si in enumerate(s):
            if si == 0.0:
                out[i] = 4.0 * math.pi * np.sum(wu * fu * fu * u * u)
                continue
            lo, hi = np.abs(u - si), np.minimum(1.0, u + si)
            span = np.maximum(hi - lo, 0.0)
            v = lo[:, None] + span[:, None] * u[None, :]
            inner = np.sum(wu[None, :] * profile_values(primary, exponent, v) * v, axis=1) * span
            out[i] = 2.0 * math.pi / si * np.sum(wu * fu * u * inner)
    elif germs == "lines":  # polar coordinates in the plane
        psi = np.linspace(0.0, 2.0 * math.pi, 257)[:-1]
        for i, si in enumerate(s):
            d = np.sqrt(u[:, None] ** 2 + si * si + 2.0 * u[:, None] * si * np.cos(psi))
            g = np.where(d <= 1.0, profile_values(primary, exponent, d), 0.0)
            out[i] = np.sum(wu * fu * u * g.mean(axis=1)) * 2.0 * math.pi
    else:
        y = np.linspace(-1.0, 1.0, 4001)
        fy = profile_values(primary, exponent, np.abs(y))
        for i, si in enumerate(s):
            z = np.abs(y + si)
            g = np.where(z <= 1.0, profile_values(primary, exponent, z), 0.0)
            out[i] = np.trapezoid(fy * g, y)
    return s, out


def _unit_integral(germs: str, primary: str, exponent: float, power: int = 1) -> float:
    """``∫ f(|y|)^power dy`` over the unit support in the space orthogonal to the germs."""
    xu, wu = np.polynomial.legendre.leggauss(96)
    u, wu = 0.5 * (xu + 1.0), 0.5 * wu
    f = profile_values(primary, exponent, u) ** power
    if germs == "points":
        return float(4.0 * math.pi * np.sum(wu * f * u * u))
    if germs == "lines":
        return float(2.0 * math.pi * np.sum(wu * f * u))
    return float(2.0 * np.sum(wu * f))


# -- realizations --------------------------------------------------------------------------


@register_kind
class RandomFunction(Microstructure):
    """Primary functions on germs (points, lines or planes), in their order, combined into a
    random function ``Z`` (``combination``: sup, first, alternate or sum), and the phases of
    the thresholds of ``Z``."""

    kind = "random_function"
    pointwise = True  # kernels of any grid of the box, periodic or not

    def __init__(self, domain: Domain, centers, directions, radii, heights, deposits=None, *,
                 germs: str, primary: str, exponent: float, combination: str,
                 thresholds, sign: float = 1.0, top: float = 0.0, floor: float = 0.0,
                 scale: float = 1.0, **kwargs) -> None:  # fmt: skip
        super().__init__(domain, **kwargs)
        self.centers = np.ascontiguousarray(centers, dtype=float).reshape(-1, 3)
        n = len(self.centers)
        if directions is None:
            directions = np.zeros((n, 3))
        if deposits is None:
            deposits = np.ones(n, dtype=np.bool_)
        self.directions = np.ascontiguousarray(directions, dtype=float).reshape(n, 3)
        self.radii = np.ascontiguousarray(radii, dtype=float).reshape(n)
        self.heights = np.ascontiguousarray(heights, dtype=float).reshape(n)
        self.deposits = np.ascontiguousarray(deposits, dtype=np.bool_).reshape(n)
        self.germs = str(germs)
        self.primary = str(primary)
        self.exponent = float(exponent)
        self.combination = str(combination)
        self.thresholds = np.asarray(thresholds, dtype=float).reshape(-1)
        self.sign = float(sign)
        self.top = float(top)
        self.floor = float(floor)
        self.scale = float(scale)

    @property
    def n_functions(self) -> int:
        return len(self.radii)

    def _evaluate(self, grid: Grid) -> tuple[np.ndarray, np.ndarray]:
        mode = COMBINATIONS[self.combination]
        shape = grid.shape
        z = np.full(shape, self.floor if mode != SUM else 0.0)
        label = np.full(shape, -1, dtype=np.int64)
        lo = np.full(shape, -np.inf) if mode == ALTERNATE else np.zeros((1, 1, 1))
        hi = np.full(shape, np.inf) if mode == ALTERNATE else np.zeros((1, 1, 1))
        combine(mode, GERMS.index(self.germs), self.centers, self.directions, self.radii,
                self.heights, self.deposits, PROFILES.index(self.primary), self.exponent,
                self.top, np.asarray(grid.domain.lower, dtype=float),
                np.asarray(grid.spacing, dtype=float), np.asarray(shape, dtype=np.int64),
                np.asarray(self.domain.lengths, dtype=float), self.domain.periodic, z, lo, hi,
                label)  # fmt: skip
        if mode == ALTERNATE:  # not settled: the composition of what was drawn, from the floor
            left = label < 0
            z[left] = np.minimum(np.maximum(self.floor, lo[left]), hi[left])
        return self.sign * z, label

    def field(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The random function ``Z`` at the centres of the voxels (float32)."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        z, _ = self._evaluate(grid)
        return VoxelImage.from_grid(z.astype(np.float32), grid, name="field",
                                    metadata=self.image_metadata())  # fmt: skip

    def labels(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The index of the primary function that gives ``Z`` its value at each voxel (the
        classes of the tessellation of the supremum; the visible leaf; the event that
        settled an alternate function; -1: the floor, or not settled)."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        _, label = self._evaluate(grid)
        return VoxelImage.from_grid(label.astype(np.int32), grid, name="labels",
                                    metadata=self.image_metadata())  # fmt: skip

    def _phases(self, z: np.ndarray) -> np.ndarray:
        return np.sum(z[..., None] > self.thresholds, axis=-1).astype(np.uint8)

    def _phases_on(self, grid: Grid) -> np.ndarray:
        z, _ = self._evaluate(grid)
        return self._phases(z)

    def values_at(self, points) -> np.ndarray:
        """The random function at points of space (rows)."""
        mode = COMBINATIONS[self.combination]
        pts = np.ascontiguousarray(points, dtype=float).reshape(-1, 3)
        m = len(pts)
        z = np.full(m, self.floor if mode != SUM else 0.0)
        label = np.full(m, -1, dtype=np.int64)
        lo, hi = np.full(m, -np.inf), np.full(m, np.inf)
        combine_points(mode, GERMS.index(self.germs), self.centers, self.directions,
                       self.radii, self.heights, self.deposits, PROFILES.index(self.primary),
                       self.exponent, self.top, pts,
                       np.asarray(self.domain.lengths, dtype=float), self.domain.periodic, z,
                       lo, hi, label)  # fmt: skip
        if mode == ALTERNATE:
            left = label < 0
            z[left] = np.minimum(np.maximum(self.floor, lo[left]), hi[left])
        return self.sign * z

    def phases_at(self, points, spacing=None) -> np.ndarray:
        return self._phases(self.values_at(points))

    def contains(self, points) -> np.ndarray:
        return self.phases_at(points) == 1

    # -- implicit functions ------------------------------------------------------------------

    @property
    def n_phases(self) -> int:
        return len(self.thresholds) + 1

    def implicit_phases(self) -> list[int]:
        return list(range(self.n_phases))

    def _functions(self, z: np.ndarray) -> dict[int, np.ndarray]:
        """``scale * max(t_k - Z, Z - t_{k+1})``: negative in the phase ``k``, roughly a
        distance near its boundary (``scale``: the mean radius over the mean height of the
        primary functions)."""
        out = {}
        t = self.thresholds
        for k in range(self.n_phases):
            below = t[k - 1] - z if k > 0 else np.full(z.shape, -np.inf)
            above = z - t[k] if k < len(t) else np.full(z.shape, -np.inf)
            out[k] = self.scale * np.maximum(below, above)
        return out

    def phase_level_set(self, phase: int, shape=None, *, voxel_size=None,
                        grid: Grid | None = None) -> VoxelImage:  # fmt: skip
        phase = int(phase)
        if phase not in self.implicit_phases():
            raise ValueError(f"phase {phase}: the phases of this structure are "
                             f"{self.implicit_phases()}")  # fmt: skip
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        z, _ = self._evaluate(grid)
        self._tell_near_the_floor(z, grid)
        data = self._functions(z)[phase].astype(np.float32)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def _tell_near_the_floor(self, z: np.ndarray, grid: Grid) -> None:
        """Says that a level is within a quarter of a voxel of the value that ``Z`` keeps where no
        primary function is: its function is as close to zero at the centres of the voxels around
        the supports, where the surfaces and the cut elements that follow it end, half a voxel
        beyond the supports on average."""
        floor = 0.0 if self.combination == "sum" else self.sign * self.floor
        close = self.scale * np.abs(self.thresholds - floor) < 0.25 * np.min(grid.spacing)
        if np.any(close) and np.any(z == floor):
            level = self.thresholds[close][0]
            warn_once(
                f"random function: a threshold, {level:.3g}, close to {floor:g}, the value where "
                "no primary function is: the surfaces and the cut elements that follow its "
                "function (outputs.surface, method: xfem) hold up to half a voxel too much around "
                "the primary functions, the voxels (method: fft) do not"
            )

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        if self.n_phases != 2:
            raise NotImplementedError(
                "random_function: several thresholds: the functions of the phases (phase_level_set)"
            )
        return self.phase_level_set(1, shape, voxel_size=voxel_size, grid=grid)

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        return self._functions(self.values_at(points))

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        return self.phase_level_sets_at(points, reach)[1]

    def intact(self) -> np.ndarray:
        """The indices of the primary functions on points whose support no function before
        them in the list overlaps (Jeulin 2021, §11.5.6): for the dead leaves, drawn
        backwards in time, those that no later one covers, the intact primary functions."""
        from scipy.spatial import cKDTree

        if self.germs != "points":
            raise NotImplementedError("intact: primary functions on points")
        n = self.n_functions
        if n == 0:
            return np.zeros(0, dtype=np.int64)
        if self.domain.periodic:
            pts = self.domain.wrap(self.centers) - self.domain.lower
            tree = cKDTree(pts, boxsize=self.domain.lengths)
        else:
            pts = self.centers
            tree = cKDTree(pts)
        rmax = float(self.radii.max())
        keep = np.ones(n, dtype=bool)
        for s in range(n):
            near = tree.query_ball_point(pts[s], self.radii[s] + rmax)
            for k in near:
                if k >= s:
                    continue
                d = pts[s] - pts[k]
                if self.domain.periodic:
                    d -= self.domain.lengths * np.round(d / self.domain.lengths)
                if float(d @ d) < (self.radii[s] + self.radii[k]) ** 2:
                    keep[s] = False
                    break
        return np.flatnonzero(keep)

    def summary(self) -> dict:
        return {"n_functions": self.n_functions}

    def _geometry(self) -> dict:
        return {
            "centers": self.centers.tolist(),
            "directions": self.directions.tolist(),
            "radii": self.radii.tolist(),
            "heights": self.heights.tolist(),
            "deposits": self.deposits.astype(int).tolist(),
            "germs": self.germs,
            "primary": self.primary,
            "exponent": self.exponent,
            "combination": self.combination,
            "thresholds": self.thresholds.tolist(),
            "sign": self.sign,
            "top": self.top,
            "floor": self.floor,
            "scale": self.scale,
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        g = geometry
        return cls(domain, g["centers"], g["directions"], g["radii"], g["heights"],
                   g["deposits"], germs=g["germs"], primary=g["primary"],
                   exponent=g["exponent"], combination=g["combination"],
                   thresholds=g["thresholds"], sign=g["sign"], top=g["top"],
                   floor=g["floor"], scale=g["scale"], **kwargs)  # fmt: skip


# -- the models --------------------------------------------------------------------------------

_PRIMARY_DOC = (
    "Profile of the primary functions H f(d/R): power (1 - u^exponent: cones, paraboloids), "
    "sphere (half spheres), cylinder (a constant value: tokens), gaussian"
)


@dataclass(frozen=True)
class _PrimaryModel(Model):
    """Primary functions on Poisson germs and the thresholds of the random function they
    make (the common parameters of the random-function models)."""

    #: The phases with one threshold
    phases: ClassVar[dict[int, str]] = {0: "below the threshold", 1: "above the threshold"}
    count_label = "primary functions"
    #: The profiles of the model
    profiles: ClassVar[tuple[str, ...]] = ("power", "sphere", "cylinder", "gaussian")

    radius: Distribution = param(
        doc="Radius R of the support of the primary functions", kind="distribution",
        unit="length",
    )  # fmt: skip
    height: Distribution | None = param(
        None, doc="Height H of the primary functions (default: H = R, similar functions)",
        kind="distribution",
    )  # fmt: skip
    primary: str = param("power", doc=_PRIMARY_DOC, kind="str")
    exponent: float = param(1.0, doc="Exponent of the power profile (1 cones, 2 paraboloids)")
    germs: str = param(
        "points", doc="Germs of the primary functions: points, lines or planes (Poisson "
        "varieties, isotropic)", kind="str",
    )  # fmt: skip
    thresholds: tuple[float, ...] | None = param(
        None, doc="Thresholds of the phases (increasing): phase k between the k-th and the "
        "next", kind="floats",
    )  # fmt: skip
    volume_fraction: float | None = param(
        None, doc="Fraction of phase 1, above one threshold (sets it)", kind="fraction"
    )
    phase_fractions: tuple[float, ...] | None = param(
        None, doc="Fractions of the phases 0, 1, ... from the lowest values (set the "
        "thresholds)", kind="floats",
    )  # fmt: skip

    def _validate(self) -> None:
        if self.primary not in self.profiles:
            raise ValueError(f"primary: one of {', '.join(self.profiles)}, got {self.primary!r}")
        check_positive(self.exponent, "exponent")
        if self.germs not in GERMS:
            raise ValueError(f"germs: one of {', '.join(GERMS)}, got {self.germs!r}")
        given = [x is not None for x in (self.thresholds, self.volume_fraction,
                                         self.phase_fractions)]  # fmt: skip
        if sum(given) != 1:
            raise ValueError("give one of thresholds, volume_fraction or phase_fractions")
        if self.thresholds is not None:
            t = np.asarray(self.thresholds, dtype=float)
            if len(t) == 0 or np.any(np.diff(t) <= 0) or not np.all(np.isfinite(t)):
                raise ValueError("thresholds: increasing numbers")
        if self.volume_fraction is not None:
            check_fraction(self.volume_fraction, "volume_fraction")
        if self.phase_fractions is not None:
            p = np.asarray(self.phase_fractions, dtype=float)
            if len(p) < 2 or np.any(p <= 0) or abs(p.sum() - 1.0) > 1e-6:
                raise ValueError("phase_fractions: two or more positive fractions summing to 1")

    @property
    def profile_exponent(self) -> float:
        """The exponent of the profile in the kernels: that of the power profile; for the hat,
        the dimension of the space orthogonal to the germs (its zero integral there)."""
        if self.primary == "hat":
            return float({"points": 3, "lines": 2, "planes": 1}[self.germs])
        return float(self.exponent)

    @property
    def supports_periodic(self) -> bool:  # type: ignore[override]
        """Germs that are points only (the varieties cross the box)."""
        return self.germs == "points"

    @property
    def has_level_set(self) -> bool:  # type: ignore[override]
        return self.n_thresholds == 1

    @property
    def n_thresholds(self) -> int:
        if self.thresholds is not None:
            return len(self.thresholds)
        if self.phase_fractions is not None:
            return len(self.phase_fractions) - 1
        return 1

    def active_phases(self) -> dict[int, str]:
        if self.n_thresholds == 1:
            return dict(self.phases)
        return {k: f"between thresholds {k} and {k + 1}" if 0 < k < self.n_thresholds
                else ("below the first threshold" if k == 0 else "above the last threshold")
                for k in range(self.n_thresholds + 1)}  # fmt: skip

    # -- the primary functions --------------------------------------------------------------

    def _laws(self) -> tuple[Distribution, Distribution | None]:
        """The laws of the radius and of the height of the primary functions (None: the
        height is the radius)."""
        return self.radius, self.height

    def _rules(self, laws=None, n: int = 48):
        """The rules (nodes and weights) of the radius and of the height (None: the radius) of
        the ``laws``, those of the model by default."""
        radius, height = self._laws() if laws is None else laws
        # the sections of cylinders jump with the height: many nodes over its law
        fine = 512 if self.primary == "cylinder" else n
        if height is None:
            return _quadrature(radius, fine), None
        return _quadrature(radius, n), _quadrature(height, fine)

    def _nodes(self, laws=None, n: int = 48, at=None, strict: bool = True):
        """Nodes ``(R, H)`` and weights of the joint law of the primary functions (``laws``:
        radius and height, those of the model by default; ``H = R`` without a law of heights,
        independent otherwise); for their sections above the levels ``at`` alone (at them too,
        unless ``strict``), those of cylinders are exact (:func:`_heights_about`,
        :func:`_radii_about`)."""
        (r, w), heights = self._rules(laws, n)
        radius, height = laws or self._laws()
        about = self.primary == "cylinder" and at is not None
        if heights is None:
            r, w = _radii_about(radius, (r, w), at, strict) if about else (r, w)
            return r, r.copy(), w
        if about:
            heights = _heights_about(height, at, strict)
        h, v = heights
        return (np.repeat(r, len(h)), np.tile(h, len(r)), np.outer(w, v).ravel())

    def _heights(self, laws=None) -> tuple[np.ndarray, np.ndarray]:
        """The heights of the primary functions at the nodes of their law, and the mean measure
        of the supports that have each: ``E[m(R); H]``."""
        (r, w), heights = self._rules(laws)
        support = w * measure(self.germs, r)
        return (r, support) if heights is None else (heights[0], np.sum(support) * heights[1])

    def _mean_section(self, z, strict: bool = True, laws=None) -> np.ndarray:
        """``E[m(r(z))]``: the mean measure of the sections above the levels ``z`` (at them too,
        unless ``strict``): the sum over :meth:`_nodes`, in one sum over the heights, since the
        sections of a height are the same part of all the supports."""
        z = np.asarray(z, dtype=float)
        h, support = self._heights(laws)
        radius, height = laws or self._laws()
        if self.primary == "cylinder" and height is not None:
            return np.sum(support) * _higher(height, z, strict)
        if self.primary == "cylinder":  # as high as wide: the probability beside the level too
            (r, w), _ = self._rules(laws)
            above = r > z[..., None] if strict else r >= z[..., None]
            missing = _higher(radius, z, strict) - np.sum(w * above, axis=-1)
            beside = measure(self.germs, np.minimum(z, radius.upper()))
            return np.sum(support * above, axis=-1) + missing * beside
        part = section_fraction(self.primary, self.profile_exponent, z[..., None] / h, strict)
        whole = measure(self.germs, 1.0)
        return np.sum(support * measure(self.germs, part) / whole, axis=-1)

    def _section(self, z, R, H, strict: bool = True) -> np.ndarray:
        """Radius of the section ``{H f(d / R) > z}`` (``>=`` unless ``strict``)."""
        z = np.asarray(z, dtype=float)
        return R * section_fraction(self.primary, self.profile_exponent, z[..., None] / H, strict)

    def mean_support(self) -> float:
        """``E[m(R)]``: the mean measure of the supports (about a point, orthogonal to the
        germs)."""
        (r, w), _ = self._rules()
        return float(np.sum(w * measure(self.germs, r)))

    def max_height(self) -> float:
        return float(self.radius.upper() if self.height is None else self.height.upper())

    def _scale(self) -> float:
        h = self.radius.mean() if self.height is None else self.height.mean()
        return float(self.radius.mean() / h)

    # -- drawing -------------------------------------------------------------------------

    def _reach(self) -> float:
        """The largest radius of the primary functions."""
        return float(self.radius.upper())

    def _draw(self, rng, domain: Domain, k: int, laws=None):
        """``k`` primary functions hitting the domain (uniform among those: their germs in the
        box, periodic, or in the box dilated by the largest radius; lines and planes hitting
        the ball about it), of the ``laws`` (radius, height) of the model by default."""
        radius, height = self._laws() if laws is None else laws
        R = radius.sample(rng, k)
        H = R.copy() if height is None else height.sample(rng, k)
        reach = self._reach()
        if self.germs == "points":
            window = domain if domain.periodic else domain.dilated(reach)
            centers = window.lower + rng.random((k, 3)) * window.lengths
            return centers, np.zeros((k, 3)), R, H
        rho = 0.5 * domain.diagonal + reach
        u = rng.normal(size=(k, 3))
        u /= np.linalg.norm(u, axis=1)[:, None]
        if self.germs == "lines":
            e1, e2 = orthonormal_basis(u)
            radial = rho * np.sqrt(rng.random(k))
            phi = rng.uniform(0.0, 2.0 * math.pi, k)
            centers = (domain.center + (radial * np.cos(phi))[:, None] * e1
                       + (radial * np.sin(phi))[:, None] * e2)  # fmt: skip
        else:
            centers = domain.center + rng.uniform(-rho, rho, k)[:, None] * u
        return centers, u, R, H

    def _hits(self, domain: Domain, intensity: float) -> float:
        """The mean number of germs of the primary functions that can reach the domain."""
        reach = self._reach()
        if self.germs == "points":
            window = domain if domain.periodic else domain.dilated(reach)
            return intensity * window.volume
        rho = 0.5 * domain.diagonal + reach
        return intensity * (math.pi * rho * rho if self.germs == "lines" else 2.0 * rho)

    def _check_domain(self, domain: Domain) -> None:
        if domain.periodic and self.germs != "points":
            raise ValueError(f"model {self.name}: germs on lines or planes cross the box: use a "
                             "non-periodic domain (periodic: false)")  # fmt: skip

    # -- thresholds ------------------------------------------------------------------------

    def distribution(self, z) -> np.ndarray:
        """``P(Z <= z)``."""
        raise NotImplementedError

    def _range(self) -> tuple[float, float]:
        return 0.0, self.max_height()

    def _quantile(self, q: float) -> float:
        """The threshold that leaves the fraction ``q`` below it (:func:`_level_of`)."""
        return _level_of(self.distribution, q, *self._range())

    def field_thresholds(self) -> np.ndarray:
        """The thresholds of the phases: given, or those of the fractions of the phases."""
        return _thresholds(self).copy()

    def phase_fraction(self, phase: int) -> float:
        """The fraction of a phase, from the law of ``Z``."""
        t = self.field_thresholds()
        lo = float(self.distribution(t[phase - 1])) if phase > 0 else 0.0
        hi = float(self.distribution(t[phase])) if phase < len(t) else 1.0
        return hi - lo

    def _realization(self, domain, centers, directions, R, H, deposits, *, combination,
                     seed_info, sign=1.0, top=0.0) -> RandomFunction:  # fmt: skip
        return RandomFunction(
            domain, centers, directions, R, H, deposits, germs=self.germs,
            primary=self.primary, exponent=self.profile_exponent, combination=combination,
            thresholds=self.field_thresholds(), sign=sign, top=top, scale=self._scale(),
            model=self, seed=seed_info,
        )  # fmt: skip

    def _theory_phases(self) -> dict[str, float]:
        t = self.field_thresholds()
        out = {}
        if len(t) == 1:
            out["threshold"] = float(t[0])
            out["volume_fraction"] = self.phase_fraction(1)
        else:
            for k, tk in enumerate(t):
                out[f"threshold_{k + 1}"] = float(tk)
            for k in range(len(t) + 1):
                out[f"phase_fraction_{k}"] = self.phase_fraction(k)
        return out

    def _intensity_of(self, intensity, coverage) -> float:
        if intensity is not None:
            return float(intensity)
        return float(coverage) / self.mean_support()


@lru_cache(maxsize=128)
def _thresholds(model: _PrimaryModel) -> np.ndarray:
    """The thresholds of a model (cached: solved from the law of its function)."""
    if model.thresholds is not None:
        return np.asarray(model.thresholds, dtype=float)
    if model.volume_fraction is not None:
        cums = [1.0 - model.volume_fraction]
    else:
        cums = np.cumsum(model.phase_fractions)[:-1]
    return np.maximum.accumulate([model._quantile(float(q)) for q in cums])


def _check_intensity(intensity, coverage) -> None:
    if (intensity is None) == (coverage is None):
        raise ValueError("give exactly one of intensity or coverage")
    if intensity is not None:
        check_positive(intensity, "intensity")
    else:
        check_positive(coverage, "coverage")


# -- Boolean random functions -------------------------------------------------------------------


@register
@anisotropic
@dataclass(frozen=True)
class BooleanFunction(_PrimaryModel):
    """Boolean random function (Jeulin 2021, ch. 9): the supremum of primary functions on
    Poisson germs over a floor 0 (Boolean islands; ``operation: inf``: the infimum of pits
    below a ceiling 0), on points, or on lines and planes (Boolean varieties); its phases
    are the thresholds of the function, Boolean models of the sections of the functions."""

    name = "boolean_function"
    family = "Random functions and reconstructions"

    operation: str = param("sup", doc="sup (hills over a floor 0) or inf (pits below 0)",
                           kind="str")  # fmt: skip
    intensity: float | None = param(
        None, doc="Germs per unit volume (points), length of lines or area of planes per "
        "unit volume", unit="1/volume",
    )  # fmt: skip
    coverage: float | None = param(
        None, doc="Mean number of supports of primary functions over a point (instead of "
        "intensity)",
    )  # fmt: skip
    anisotropy: Anisotropy | None = param(None, doc=ANISOTROPY, kind="anisotropy", kw_only=True)

    def _validate(self) -> None:
        super()._validate()
        if self.operation not in ("sup", "inf"):
            raise ValueError(f"operation: sup or inf, got {self.operation!r}")
        _check_intensity(self.intensity, self.coverage)

    @property
    def theta(self) -> float:
        return self._intensity_of(self.intensity, self.coverage)

    @property
    def mean_coverage(self) -> float:
        return self.theta * self.mean_support()

    def _sup_distribution(self, z, strict: bool = True) -> np.ndarray:
        """``P(S <= z)`` (``< z`` unless ``strict``) of the supremum ``S >= 0``."""
        z = np.asarray(z, dtype=float)
        out = np.exp(-self.theta * self._mean_section(z, strict))
        return np.where(z < 0.0, 0.0, out) if strict else np.where(z <= 0.0, 0.0, out)

    def distribution(self, z) -> np.ndarray:
        """``P(Z <= z)`` (9.6): ``exp(-θ E[m(r(z))])`` for the supremum; ``P(S >= -z)`` for the
        infimum ``Z = -S``."""
        z = np.asarray(z, dtype=float)
        if self.operation == "sup":
            return self._sup_distribution(z)
        return 1.0 - self._sup_distribution(-z, strict=False)

    def _range(self) -> tuple[float, float]:
        h = self.max_height()
        return (0.0, h) if self.operation == "sup" else (-h, 0.0)

    def bivariate(self, h, z1, z2) -> np.ndarray:
        """``P(S(x) <= z_1, S(x + h) <= z_2)`` of the supremum (9.7, 9.10): ``exp(-θ E[m(r_1) +
        m(r_2) - J(h; r_1, r_2)])``."""
        R, H, w = self._nodes(at=(z1, z2))
        r1 = self._section(np.asarray(float(z1)), R, H)
        r2 = self._section(np.asarray(float(z2)), R, H)
        both = np.sum(w * (measure(self.germs, r1) + measure(self.germs, r2)))
        out = np.exp(-self.theta * (both - _mean_covariogram(self.germs, h, r1, r2, w)))
        return out * (float(z1) >= 0) * (float(z2) >= 0)

    def excursion_covariance(self, h, threshold: float | None = None) -> np.ndarray:
        """``P(Z(x) > t, Z(x + h) > t)`` of a threshold (the first by default)."""
        t = float(self.field_thresholds()[0] if threshold is None else threshold)
        if self.operation == "sup":
            f = float(self.distribution(t))
            return 1.0 - 2.0 * f + self.bivariate(h, t, t)
        # Z = -S > t  <=>  S < -t: the complement of the sections {S >= -t} of the supremum
        R, H, w = self._nodes(at=(-t,), strict=False)
        r = self._section(np.asarray(-t), R, H, strict=False)
        both = 2.0 * np.sum(w * measure(self.germs, r))
        return np.exp(-self.theta * (both - _mean_covariogram(self.germs, h, r, r, w)))

    def supremum_on_ball(self, rho: float, z: float) -> float:
        """``P(S_∨(B_ρ) <= z)`` (9.8): the supremum over a ball of radius ``ρ`` (a disc in the
        plane orthogonal to lines, a segment along the normal of planes), ``exp(-θ E[m(r(z) +
        ρ)])`` over the functions above ``z``."""
        if z < 0.0:
            return 0.0  # (zero where no germ falls)
        R, H, w = self._nodes(at=(z,))
        r = self._section(np.asarray(float(z)), R, H)
        reach = np.where(H > z, r + float(rho), 0.0)
        return float(np.exp(-self.theta * np.sum(w * measure(self.germs, reach))))

    def generate(self, domain: Domain, seed: SeedLike = None) -> RandomFunction:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        n = int(rng.poisson(self._hits(domain, self.theta)))
        centers, directions, R, H = self._draw(rng, domain, n)
        return self._realization(domain, centers, directions, R, H, None, combination="sup",
                                 seed_info=seed_info,
                                 sign=1.0 if self.operation == "sup" else -1.0)  # fmt: skip

    def expected_count(self, domain: Domain) -> float:
        return self._hits(domain, self.theta)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        zmax = self.max_height()
        z = np.linspace(0.0, zmax, 2001)
        tail = 1.0 - self._sup_distribution(z)  # P(S > z)
        mean = float(np.trapezoid(tail, z))
        second = float(np.trapezoid(2.0 * z * tail, z))
        sign = 1.0 if self.operation == "sup" else -1.0
        return {
            "intensity": self.theta,
            "coverage": self.mean_coverage,
            "floor_fraction": math.exp(-self.mean_coverage),
            "field_mean": sign * mean,
            "field_variance": second - mean * mean,
            **self._theory_phases(),
        }


# -- dead leaves random functions -----------------------------------------------------------


@register
@anisotropic
@dataclass(frozen=True)
class DeadLeavesFunction(_PrimaryModel):
    """Dead leaves random function (Jeulin 2021, §11.5): primary functions falling one on
    another, each point keeping the value of the last that covered it (complete coverage,
    or a finite coverage over a floor 0), on points, lines or planes; its phases are the
    thresholds of the function."""

    name = "dead_leaves_function"
    family = "Random functions and reconstructions"

    coverage: float | None = param(
        None, doc="Mean number of supports over a point: a finite fall over the floor 0 "
        "(default: complete coverage)",
    )  # fmt: skip
    anisotropy: Anisotropy | None = param(None, doc=ANISOTROPY, kind="anisotropy", kw_only=True)

    def _validate(self) -> None:
        super()._validate()
        if self.coverage is not None:
            check_positive(self.coverage, "coverage")

    def _covered(self) -> float:
        return 1.0 if self.coverage is None else -math.expm1(-self.coverage)

    def exceedance(self, z, strict: bool = True) -> np.ndarray:
        """``P(Z > z)`` (``>=`` unless ``strict``), (11.75): ``E[m(r(z))] / E[m(R)]`` times the
        covered fraction."""
        z = np.asarray(z, dtype=float)
        out = self._covered() * self._mean_section(z, strict) / self.mean_support()
        return np.where(z < 0.0, 1.0, out) if strict else np.where(z <= 0.0, 1.0, out)

    def distribution(self, z) -> np.ndarray:
        """``P(Z <= z)``."""
        return 1.0 - self.exceedance(z)

    def bivariate(self, h, z1, z2) -> np.ndarray:
        """``P(Z(x) > z_1, Z(x + h) > z_2)`` (11.79), complete coverage."""
        if self.coverage is not None:
            raise NotImplementedError("dead_leaves_function: the bivariate law of a complete "
                                      "coverage")  # fmt: skip
        R, H, w = self._nodes(at=(z1, z2))
        r1 = self._section(np.asarray(float(z1)), R, H)
        r2 = self._section(np.asarray(float(z2)), R, H)
        g = self.germs
        t1, t2 = float(self.exceedance(z1)), float(self.exceedance(z2))
        k0 = np.sum(w * measure(g, R))
        num = (_mean_covariogram(g, h, r1, r2, w) - _mean_covariogram(g, h, r1, R, w) * t2
               - _mean_covariogram(g, h, R, r2, w) * t1 + 2.0 * k0 * t1 * t2)  # fmt: skip
        return num / (2.0 * k0 - _mean_covariogram(g, h, R, R, w))

    def same_function_probability(self, h) -> np.ndarray:
        """``r / (2 - r)``, ``r = E[J(h; R, R)] / E[m(R)]``: ``x`` and ``x + h`` see the same
        function (complete coverage)."""
        R, _, w = self._nodes()
        k = _mean_covariogram(self.germs, h, R, R, w)
        k0 = np.sum(w * measure(self.germs, R))
        return k / (2.0 * k0 - k)

    def infimum_on_ball(self, rho: float, z: float) -> float:
        """``P(Z_∧(B_ρ) > z)`` (11.95), complete coverage, for profiles vanishing on the edge
        of their support (power, sphere): ``E[m(r(z) - ρ)] / E[m(R + ρ)]``."""
        R, H, w = self._nodes()
        r = self._section(np.asarray(float(z)), R, H)
        num = np.sum(w * measure(self.germs, r - float(rho)))
        return float(num / np.sum(w * measure(self.germs, R + float(rho))))

    def summit_density(self) -> float:
        """The visible summits (the centres of the functions on points that no later one
        covers) per unit volume (11.105): ``(1 - e^-c) / E[m(R)]``."""
        return self._covered() / self.mean_support()

    def _intact_weights(self) -> tuple[np.ndarray, np.ndarray]:
        """Radii and the intact functions of each per unit volume (11.109): ``θ φ(R) ∫ exp(-θ
        s M(R)) ds`` over the time ``s`` since its fall, ``M(R) = E[m(R + R')]`` the measure of
        the supports that cover it, ``(1 - e^-(c M / E[m(R)])) / M`` for a coverage ``c``
        (``1 / M`` for a complete one)."""
        if self.germs != "points":
            raise NotImplementedError("intact functions: primary functions on points")
        R, w = _quadrature(self.radius, 64)
        M = np.sum(w[None, :] * measure("points", R[:, None] + R[None, :]), axis=1)
        if self.coverage is None:
            per = 1.0 / M
        else:
            per = -np.expm1(-self.coverage * M / np.sum(w * measure("points", R))) / M
        return R, w * per

    def intact_density(self) -> float:
        """The intact primary functions per unit volume (11.109, §11.5.6): those that no
        later one covers; ``E_R[1 / E_R'[m(R + R')]]`` for a complete coverage (1/8 of the
        visible summits for one radius)."""
        return float(np.sum(self._intact_weights()[1]))

    def intact_mean_radius(self) -> float:
        """The mean radius of the intact functions (11.110): biased towards the small ones,
        which the large hide less."""
        R, n = self._intact_weights()
        return float(np.sum(R * n) / np.sum(n))

    def generate(self, domain: Domain, seed: SeedLike = None) -> RandomFunction:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        if self.coverage is not None:  # a Poisson number over the window, the first on top
            theta = self.coverage / self.mean_support()
            n = int(rng.poisson(self._hits(domain, theta)))
            centers, directions, R, H = self._draw(rng, domain, n)
        else:
            centers, directions, R, H, _ = _settle(self, rng, domain, "first")
        return self._realization(domain, centers, directions, R, H, None, combination="first",
                                 seed_info=seed_info)  # fmt: skip

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        R, H, w = self._nodes()
        k = measure(self.germs, R)
        weights = w * k / np.sum(w * k)  # the functions seen: weighted by their supports
        m1 = _unit_integral(self.germs, self.primary, self.profile_exponent, 1)
        m2 = _unit_integral(self.germs, self.primary, self.profile_exponent, 2)
        m0 = _unit_integral(self.germs, "cylinder", 1.0, 1)
        mean = self._covered() * float(np.sum(weights * H)) * m1 / m0
        second = self._covered() * float(np.sum(weights * H * H)) * m2 / m0
        out = {
            "field_mean": mean,
            "field_variance": second - mean * mean,
            "mean_support": self.mean_support(),
            **self._theory_phases(),
        }
        if self.germs == "points":
            out["summit_density"] = self.summit_density()
            out["intact_density"] = self.intact_density()
            out["intact_mean_radius"] = self.intact_mean_radius()
        if self.coverage is not None:
            out["floor_fraction"] = math.exp(-self.coverage)
        return out


#: The most functions that are drawn to settle a domain
_MOST_FUNCTIONS = 2 * 10**7


def _settle(model: _PrimaryModel, rng, domain: Domain, combination: str, *, draw=None):
    """Functions drawn backwards in time until the centres of a check grid (a third of the
    median radius) are settled, then a third more (Kendall & Thönnes 1999, for dead leaves)."""

    def drawn(k):
        c, d, r, h, *dep = draw(k) if draw is not None else model._draw(rng, domain, k)
        dep = np.ones(len(r), dtype=np.bool_) if not dep or dep[0] is None else dep[0]
        return (
            np.ascontiguousarray(c),
            np.ascontiguousarray(d),
            np.ascontiguousarray(r),
            np.ascontiguousarray(h),
            np.ascontiguousarray(dep, dtype=np.bool_),
        )

    step = model.radius.median() / 3.0
    shape = tuple(int(np.clip(math.ceil(s / step), 8, 96)) for s in domain.lengths)
    check = Grid(domain, shape)
    mode = COMBINATIONS[combination]
    z = np.zeros(shape)
    label = np.full(shape, -1, dtype=np.int64)
    lo, hi = np.full(shape, -np.inf), np.full(shape, np.inf)
    batch = max(64, int(0.5 * model._hits(domain, 1.0 / model.mean_support())))
    parts, n, left = [], 0, label.size
    if combination == "alternate":
        model._check_settling(domain, left)
    while left:
        c, d, r, h, dep = drawn(batch)
        left = combine(mode, GERMS.index(model.germs), c, d, r, h, dep,
                       PROFILES.index(model.primary),
                       model.profile_exponent, getattr(model, "top_level", 0.0),
                       np.asarray(domain.lower, dtype=float),
                       np.asarray(check.spacing, dtype=float),
                       np.asarray(shape, dtype=np.int64),
                       np.asarray(domain.lengths, dtype=float), domain.periodic, z, lo, hi,
                       label)  # fmt: skip
        label[label >= 0] = 0  # settled (the indices of this batch are not those of the list)
        parts.append((c, d, r, h, dep))
        n += batch
        if n > _MOST_FUNCTIONS:
            raise RuntimeError(f"{model.name}: {n} primary functions do not settle the domain")
    parts.append(drawn(n // 3 + 1))
    out = [np.concatenate([p[i] for p in parts]) for i in range(5)]
    return out[0], out[1], out[2], out[3], out[4]


# -- sequential alternate random functions -----------------------------------------------------


def _weight_beyond(values, weights, levels, strict: bool = True) -> np.ndarray:
    """The weight of the values above each level (and at it, unless ``strict``)."""
    order = np.argsort(values)
    beyond = np.append(np.cumsum(weights[order][::-1])[::-1], 0.0)
    return beyond[np.searchsorted(values[order], levels, side="right" if strict else "left")]


def _some_of(values: np.ndarray, most: int = 300) -> np.ndarray:
    """At most ``most`` of the values, evenly among them (a law of thousands of measured ones)."""
    if len(values) <= most:
        return values
    return np.sort(values)[np.linspace(0, len(values) - 1, most).astype(int)]


@lru_cache(maxsize=128)
def _slowest_rate(model: AlternateFunction) -> float:
    """The rate at which the functions settle the points of an alternate function. A point waits
    as long as some level is above all its deposits and below all its pits (or at them): ``n``
    functions leave it so with the probability ``exp(-n r)``, of the level where the rate ``r``
    of the deposits above and of the pits below is the least."""
    if model.primary == "cylinder":  # the levels from each value of the tokens up to the next one
        p, top = model.deposit_fraction, model.top_level
        heights, deposits = model._heights()
        depths, pits = model._heights(model._pits())
        floors = top - depths  # (as the kernel has them)
        z = np.concatenate([[-np.inf], heights, floors])
        rates = p * _weight_beyond(heights, deposits, z)
        return float(np.min(rates + (1.0 - p) * _weight_beyond(-floors, pits, -z, strict=False)))
    bottom, highest = model._bottom(), model.max_height()
    if bottom > highest:
        return 0.0
    # over the range of the values, a little below it (a first deposit) and above (a first pit),
    # where the last deposits and the last pits meet, and over the heights of the functions, whose
    # laws may have long tails
    low, high = model._range()
    margin = 0.01 * (high - low)
    heights, depths = model._heights()[0], model._heights(model._pits())[0]
    levels = [_some_of(heights), model.top_level - _some_of(depths), [0.5 * (bottom + highest)]]
    z = np.concatenate([*levels, np.linspace(low - margin, high + margin, 301)])
    blocks = np.array_split(z, 1 + len(z) // 64)
    return float(min(np.min(np.sum(model._rates(block), axis=0)) for block in blocks))


@register
@anisotropic
@dataclass(frozen=True)
class AlternateFunction(_PrimaryModel):
    """Sequential alternate random function (Jeulin 2021, ch. 13): deposits ``Z ∨ Z'`` and
    abrasions ``Z ∧ (top - Z')`` (pits hanging from ``top``) falling at random in time,
    after infinitely many; on points, lines or planes. Its phases are the thresholds of the
    function."""

    name = "alternate_function"
    family = "Random functions and reconstructions"

    deposit_fraction: float = param(
        0.5, doc="Share θ1 / (θ1 + θ2) of the deposits among the primary functions",
        kind="fraction",
    )  # fmt: skip
    top: float | None = param(
        None, doc="Level from which the pits of the abrasions hang (default: the mean "
        "height)",
    )  # fmt: skip
    abrasion_radius: Distribution | None = param(
        None, doc="Radius of the pits (default: that of the deposits)", kind="distribution",
        unit="length",
    )  # fmt: skip
    abrasion_height: Distribution | None = param(
        None, doc="Depth of the pits (default: that of the deposits)", kind="distribution"
    )
    anisotropy: Anisotropy | None = param(None, doc=ANISOTROPY, kind="anisotropy", kw_only=True)

    def _validate(self) -> None:
        super()._validate()
        check_fraction(self.deposit_fraction, "deposit_fraction")

    @property
    def top_level(self) -> float:
        """The level of the pits: given, or the mean height of the deposits (pits and hills
        then span the same values)."""
        if self.top is not None:
            return float(self.top)
        return float(self.radius.mean() if self.height is None else self.height.mean())

    def _pits(self) -> tuple[Distribution, Distribution | None]:
        """The laws of the radius and the depth of the pits (None: the depth is the
        radius)."""
        radius = self.radius if self.abrasion_radius is None else self.abrasion_radius
        if self.abrasion_height is not None:
            return radius, self.abrasion_height
        return radius, self.height

    def _reach(self) -> float:
        return float(max(self.radius.upper(), self._pits()[0].upper()))

    def _rates(self, z, strict: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """``θ_1 K_1(z)`` and ``θ_2 K_2(z)`` up to a common factor: the deposits above ``z``
        and the pits below it (or at it)."""
        z = np.asarray(z, dtype=float)
        k1 = self._mean_section(z, strict)
        # top - H f <= z  <=>  H f >= top - z
        k2 = self._mean_section(self.top_level - z, not strict, self._pits())
        # the deposits and the abrasions: the shares p and 1 - p of the functions
        p = self.deposit_fraction
        return p * k1, (1.0 - p) * k2

    def exceedance(self, z) -> np.ndarray:
        """``P(Z > z)`` (13.10): ``θ_1 K_1(z) / (θ_1 K_1(z) + θ_2 K_2(z))``."""
        a, b = self._rates(z)
        with np.errstate(invalid="ignore", divide="ignore"):
            t = np.where(a + b > 0, a / np.where(a + b > 0, a + b, 1.0), np.nan)
        z = np.asarray(z, dtype=float)
        # outside the range of the values: all above, or all below
        return np.where(np.isnan(t), np.where(z < 0.5 * self.top_level, 1.0, 0.0), t)

    def distribution(self, z) -> np.ndarray:
        return 1.0 - self.exceedance(z)

    def _bottom(self) -> float:
        """The lowest value of the pits."""
        radius, depth = self._pits()
        return self.top_level - (radius if depth is None else depth).upper()

    def _range(self) -> tuple[float, float]:
        return min(0.0, self._bottom()), max(self.top_level, self.max_height())

    def _quantile(self, q: float) -> float:
        # (the values of the pits, ``top - H f``, are rounded with ``top``)
        rounding = 4e-15 * abs(self.top_level)
        return _level_of(self.distribution, q, *self._range(), rounding)

    def _check_settling(self, domain: Domain, points: int) -> None:
        """An error when the functions would not settle the ``points`` of a domain
        (:func:`_slowest_rate`)."""
        bottom, highest, rate = self._bottom(), self.max_height(), _slowest_rate(self)
        needed = self._hits(domain, math.log(points) / rate) if rate > 0.0 else math.inf
        if needed > _MOST_FUNCTIONS:
            what = "no function settles the domain"
            if rate > 0.0:
                what = (f"some {needed:.0e} functions would settle the domain, "
                        f"{_MOST_FUNCTIONS:.0e} at most")  # fmt: skip
            raise RuntimeError(
                f"{self.name}: {what} (pits down to {bottom:.4g}, deposits up to "
                f"{highest:.4g}): lower top, or bring deposit_fraction nearer 0.5"
            )

    def bivariate(self, h, z1, z2) -> np.ndarray:
        """``P(Z(x) > z_1, Z(x + h) > z_2)`` (13.14)."""
        p, depths = self.deposit_fraction, (self.top_level - float(z1), self.top_level - float(z2))
        R, H, w = self._nodes(at=(z1, z2))
        Ra, Ha, wa = self._nodes(self._pits(), at=depths, strict=False)
        g = self.germs
        a = [self._section(np.asarray(float(z)), R, H) for z in (z1, z2)]
        b = [self._section(np.asarray(z), Ra, Ha, strict=False) for z in depths]
        k1 = [p * np.sum(w * measure(g, r)) for r in a]
        k2 = [(1.0 - p) * np.sum(wa * measure(g, r)) for r in b]
        k1h = p * _mean_covariogram(g, h, a[0], a[1], w)
        k2h = (1.0 - p) * _mean_covariogram(g, h, b[0], b[1], wa)
        alpha = [k1[i] + k2[i] for i in range(2)]
        beta = k1[0] + k1[1] - k1h + k2[0] + k2[1] - k2h
        t = [k1[i] / alpha[i] if alpha[i] > 0 else 0.0 for i in range(2)]
        return (k1h + (k1[0] - k1h) * t[1] + (k1[1] - k1h) * t[0]) / beta

    def _draw_mixed(self, rng, domain: Domain, k: int):
        """``k`` functions, deposits with the probability ``deposit_fraction``, abrasions
        otherwise (their germs in the same window: the shares of their intensities)."""
        deposit = rng.random(k) < self.deposit_fraction
        c, d, r, h = self._draw(rng, domain, k)
        nd = int(np.sum(~deposit))
        if nd:
            c2, d2, r2, h2 = self._draw(rng, domain, nd, self._pits())
            c[~deposit], d[~deposit], r[~deposit], h[~deposit] = c2, d2, r2, h2
        return c, d, r, h, deposit

    def generate(self, domain: Domain, seed: SeedLike = None) -> RandomFunction:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        centers, directions, R, H, deposits = _settle(
            self, rng, domain, "alternate", draw=lambda k: self._draw_mixed(rng, domain, k)
        )
        return self._realization(domain, centers, directions, R, H, deposits,
                                 combination="alternate", seed_info=seed_info,
                                 top=self.top_level)  # fmt: skip

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        lo, hi = self._range()
        z = np.linspace(lo, hi, 2001)
        tail = self.exceedance(z)
        mean = float(lo + np.trapezoid(tail, z))
        second = float(lo * lo + np.trapezoid(2.0 * z * tail, z))
        return {
            "top": self.top_level,
            "field_mean": mean,
            "field_variance": second - mean * mean,
            **self._theory_phases(),
        }


# -- dilution random functions ----------------------------------------------------------------


@lru_cache(maxsize=32)
def _dilution_law(model: DilutionFunction) -> np.ndarray:
    """10^6 draws of ``Z`` at a point (sorted): a Poisson number of mean ``c`` of functions
    covering it, each of a law weighted by its support, at a uniform point of it."""
    rng = np.random.default_rng(1915)
    c = model.mean_coverage
    R, H, w = model._nodes(n=96)
    k = measure(model.germs, R)
    weights = w * k / np.sum(w * k)
    dims = {"points": 3, "lines": 2, "planes": 1}[model.germs]
    out = np.zeros(10**6)
    for start in range(0, len(out), 100_000):
        m = rng.poisson(c, 100_000)
        total = int(m.sum())
        pick = rng.choice(len(weights), size=total, p=weights)
        u = rng.random(total) ** (1.0 / dims)  # uniform in the ball, disc or segment
        v = H[pick] * profile_values(model.primary, model.profile_exponent, u)
        owner = np.repeat(np.arange(100_000), m)
        out[start : start + 100_000] = np.bincount(owner, weights=v, minlength=100_000)
    return np.sort(out)


@register
@anisotropic
@dataclass(frozen=True)
class DilutionFunction(_PrimaryModel):
    """Dilution random function (Jeulin 2021, ch. 15): the sum of primary functions on
    Poisson germs (shot noise; random tokens with cylinders; with tokens of height 1, the
    number ``N(x)`` of grains covering ``x``, whose levels are the random sets ``A_m``); on
    points, lines or planes. Its phases are the thresholds of the function."""

    name = "dilution_function"
    family = "Random functions and reconstructions"
    profiles: ClassVar[tuple[str, ...]] = ("power", "sphere", "cylinder", "gaussian", "hat")

    intensity: float | None = param(
        None, doc="Germs per unit volume (points), length of lines or area of planes per "
        "unit volume", unit="1/volume",
    )  # fmt: skip
    coverage: float | None = param(
        None, doc="Mean number of supports of primary functions over a point (instead of "
        "intensity)",
    )  # fmt: skip
    anisotropy: Anisotropy | None = param(None, doc=ANISOTROPY, kind="anisotropy", kw_only=True)

    def _validate(self) -> None:
        super()._validate()
        _check_intensity(self.intensity, self.coverage)

    @property
    def theta(self) -> float:
        return self._intensity_of(self.intensity, self.coverage)

    @property
    def mean_coverage(self) -> float:
        return self.theta * self.mean_support()

    def _sample(self) -> np.ndarray:
        return _dilution_law(self)

    def distribution(self, z) -> np.ndarray:
        """``P(Z <= z)``: from 10^6 draws of ``Z`` at a point."""
        s = self._sample()
        return np.searchsorted(s, np.asarray(z, dtype=float), side="right") / len(s)

    def _quantile(self, q: float) -> float:
        return _level_of_draws(self._sample(), q)

    def mean(self) -> float:
        """``E[Z] = θ E[H R^k] ∫ f`` (15.8), ``k`` the dimension orthogonal to the germs."""
        R, H, w = self._nodes()
        k = {"points": 3, "lines": 2, "planes": 1}[self.germs]
        return float(self.theta * np.sum(w * H * R**k)
                     * _unit_integral(self.germs, self.primary, self.profile_exponent))  # fmt: skip

    def covariance(self, h) -> np.ndarray:
        """The centred covariance ``θ E[g(h)]`` (15.10), ``g`` the transitive covariogram of the
        primary function (averaged over the directions of the varieties)."""
        s, g1 = _unit_transitive(self.germs, self.primary, self.profile_exponent)
        R, H, w = self._nodes()
        R, at = np.unique(R, return_inverse=True)  # the heights only weigh the radii
        w = np.bincount(at, w * H * H)
        k = {"points": 3, "lines": 2, "planes": 1}[self.germs]
        h = np.asarray(h, dtype=float)

        def unit(x):
            return np.interp(x, s, g1, right=0.0)

        if self.germs == "points":
            vals = unit(h[..., None] / R)
        else:
            c = _GL_X.reshape((-1,) + (1,) * (h.ndim + 1))
            cw = _GL_W.reshape(c.shape)
            proj = np.sqrt(1.0 - c * c) if self.germs == "lines" else c
            vals = np.sum(cw * unit(proj * h[..., None] / R), axis=0)
        return self.theta * np.sum(w * R**k * vals, axis=-1)

    def cumulant(self, order: int) -> float:
        """The cumulant of order ``l`` of ``Z(x)`` (15.25): ``θ E[H^l R^k] ∫ f^l``, ``k`` the
        dimension orthogonal to the germs."""
        order = int(order)
        if order < 1:
            raise ValueError("order: 1 or more")
        R, H, w = self._nodes()
        k = {"points": 3, "lines": 2, "planes": 1}[self.germs]
        unit = _unit_integral(self.germs, self.primary, self.profile_exponent, order)
        return float(self.theta * np.sum(w * H**order * R**k) * unit)

    def skewness(self) -> float:
        """``κ_3 / κ_2^(3/2)``: it falls as ``θ^(-1/2)``, the dilution function tending to a
        Gaussian function as the functions grow many and small (§15.10)."""
        return self.cumulant(3) / self.cumulant(2) ** 1.5

    def excess_kurtosis(self) -> float:
        """``κ_4 / κ_2^2``, falling as ``1 / θ`` (§15.10)."""
        return self.cumulant(4) / self.cumulant(2) ** 2

    def count_covariance(self, h, m: int) -> np.ndarray:
        """``P(N(x) = m, N(x + h) = m)`` for the number ``N`` of supports covering a point (15.20,
        §15.9.4): ``N(x) = U + W``, ``N(x + h) = V + W``, ``W`` Poisson of mean ``a = θ E[J(h; R,
        R)]``, ``U``, ``V`` of mean ``c - a``."""
        R, _, w = self._nodes()
        h = np.asarray(h, dtype=float)
        a = self.theta * _mean_covariogram(self.germs, h, R, R, w)
        b = self.mean_coverage - a
        out = np.zeros(h.shape)
        for k in range(int(m) + 1):
            pw = np.exp(-a) * a**k / math.factorial(k)
            pu = np.exp(-b) * b ** (m - k) / math.factorial(m - k)
            out = out + pw * pu * pu
        return out

    def _overlaps(self, h1, h2) -> tuple[float, float, float, float]:
        """``θ E[μ(A' ∩ A'_-h1 ∩ A'_-h2)]`` and the pairwise ``θ E[μ(A' ∩ A'_-h)]`` of the
        supports (balls, for germs that are points), for the vectors ``h1``, ``h2`` and
        ``h2 - h1``: the triple overlap by a fixed quasi-random rule in the ball."""
        from scipy.stats import qmc

        if self.germs != "points":
            raise NotImplementedError("count_trivariate: supports about points")
        h1, h2 = np.asarray(h1, dtype=float).reshape(3), np.asarray(h2, dtype=float).reshape(3)
        R, _, w = self._nodes()
        u = qmc.Sobol(3, scramble=True, seed=1521).random(2**14)
        v = 2.0 * u - 1.0
        v = v[np.einsum("ij,ij->i", v, v) <= 1.0]  # uniform in the unit ball
        triple = 0.0
        for r, wr in zip(R, w, strict=True):
            pts = r * v
            inside = (np.sum((pts - h1) ** 2, axis=1) <= r * r) & (
                np.sum((pts - h2) ** 2, axis=1) <= r * r
            )
            triple += wr * float(np.mean(inside)) * 4.0 / 3.0 * math.pi * r**3
        pair = [float(_mean_covariogram("points", np.linalg.norm(x), R, R, w))
                for x in (h1, h2 - h1, h2)]  # fmt: skip
        return self.theta * triple, *(self.theta * x for x in pair)

    def count_trivariate(self, h1, h2, n1: int, n2: int, n3: int) -> float:
        """``P(N(x) = n_1, N(x + h_1) = n_2, N(x + h_2) = n_3)`` for the number ``N`` of supports
        over a point (15.21–15.22): a trivariate Poisson law, seven independent Poisson numbers
        of supports over the seven parts of the three points (``h_1``, ``h_2``: vectors)."""
        c = self.mean_coverage
        t, a12, a23, a13 = self._overlaps(h1, h2)
        means = {"123": t, "12": a12 - t, "23": a23 - t, "13": a13 - t}
        means["1"] = c - means["12"] - means["13"] - t
        means["2"] = c - means["12"] - means["23"] - t
        means["3"] = c - means["13"] - means["23"] - t
        if min(means.values()) < -1e-9:
            raise ValueError("count_trivariate: inconsistent overlaps")

        def pois(k, mu):
            mu = max(mu, 0.0)
            return math.exp(-mu) * mu**k / math.factorial(k) if k >= 0 else 0.0

        total = 0.0
        for k123 in range(min(n1, n2, n3) + 1):
            for k12 in range(min(n1, n2) - k123 + 1):
                for k13 in range(min(n1 - k123 - k12, n3 - k123) + 1):
                    for k23 in range(min(n2 - k123 - k12, n3 - k123 - k13) + 1):
                        k1 = n1 - k123 - k12 - k13
                        k2 = n2 - k123 - k12 - k23
                        k3 = n3 - k123 - k13 - k23
                        total += (pois(k123, means["123"]) * pois(k12, means["12"])
                                  * pois(k13, means["13"]) * pois(k23, means["23"])
                                  * pois(k1, means["1"]) * pois(k2, means["2"])
                                  * pois(k3, means["3"]))  # fmt: skip
        return total

    def level_on_ball(self, rho: float, m: int) -> float:
        """``P(B_ρ ⊂ A_m)`` (15.23): every grain hitting the ball covers it, and ``m`` do."""
        R, _, w = self._nodes()
        inner = self.theta * float(np.sum(w * measure(self.germs, R - float(rho))))
        outer = self.theta * float(np.sum(w * measure(self.germs, R + float(rho))))
        return inner**m / math.factorial(int(m)) * math.exp(-outer)

    def generate(self, domain: Domain, seed: SeedLike = None) -> RandomFunction:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        n = int(rng.poisson(self._hits(domain, self.theta)))
        centers, directions, R, H = self._draw(rng, domain, n)
        return self._realization(domain, centers, directions, R, H, None, combination="sum",
                                 seed_info=seed_info)  # fmt: skip

    def expected_count(self, domain: Domain) -> float:
        return self._hits(domain, self.theta)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        var = float(self.covariance(0.0))
        area = math.inf  # the varieties: an infinite integral range
        if self.germs == "points":
            h = np.linspace(0.0, 2.0 * self.radius.upper(), 2001)
            c = self.covariance(h) / var if var > 0 else np.zeros_like(h)
            area = float(np.trapezoid(c * 4.0 * math.pi * h * h, h))
        return {
            "intensity": self.theta,
            "coverage": self.mean_coverage,
            "field_mean": self.mean(),
            "field_variance": var,
            "field_skewness": self.skewness(),
            "field_excess_kurtosis": self.excess_kurtosis(),
            "integral_range": area,
            **self._theory_phases(),
        }
