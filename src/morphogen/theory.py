"""Closed-form results of stochastic geometry used by the models (see docs/theory.md)."""

from __future__ import annotations

import itertools
import math
from functools import lru_cache

import numpy as np
import scipy
from scipy import integrate, special

from morphogen.distributions import merged_sizes

#: Poisson-Voronoi tessellation in R^3 (intensity theta of germs):
#: squared coefficient of variation of the cell volume (Gilbert 1962),
VORONOI_VOLUME_CV2 = 0.1790
#: mean number of faces of the typical cell (Meijering 1953), 2 + 48 pi^2 / 35,
VORONOI_MEAN_FACES = 2.0 + 48.0 * math.pi**2 / 35.0
#: and cell-boundary area per unit volume S_V = c * theta^(1/3), with
#: c = (256 pi / 3)^(1/3) Gamma(5/3) / 2 (Meijering 1953).
VORONOI_SURFACE_COEFF = (256.0 * math.pi / 3.0) ** (1.0 / 3.0) * math.gamma(5.0 / 3.0) / 2.0

#: Jamming (saturation) volume fraction of random sequential addition of equal spheres.
RSA_JAMMING_FRACTION = 0.3841
#: Fraction of the maximally random jammed packings of equal spheres (Torquato, Truskett
#: & Debenedetti 2000), which fast Lubachevsky–Stillinger compressions approach.
MRJ_FRACTION = 0.64


def sphere_covariogram(h, r):
    """Volume of ``B(0, r) ∩ B(h, r)`` for ``|h| = h`` (broadcasts)."""
    h = np.asarray(h, dtype=float)
    r = np.asarray(r, dtype=float)
    v = np.pi / 12.0 * (4.0 * r + h) * (2.0 * r - h) ** 2
    return np.where(h < 2.0 * r, v, 0.0)


def disk_intersection_area(d, r):
    """Area of the intersection of two disks of radius ``r`` whose centres are ``d`` apart."""
    d = np.asarray(d, dtype=float)
    x = np.clip(d / (2.0 * r), 0.0, 1.0)
    a = 2.0 * r * r * np.arccos(x) - 0.5 * d * np.sqrt(np.maximum(4.0 * r * r - d * d, 0.0))
    return np.where(d < 2.0 * r, a, 0.0)


def lens_area(d, r1, r2):
    """Area of the intersection of two disks of radii ``r1`` and ``r2`` whose centres are
    ``d`` apart (broadcasts): the smaller disk when it lies in the other, else the two
    circular segments cut by their common chord."""
    d, r1, r2 = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (d, r1, r2)))
    inside = d <= np.abs(r1 - r2)
    out = np.where(inside, np.pi * np.minimum(r1, r2) ** 2, 0.0)
    part = ~inside & (d < r1 + r2)
    if np.any(part):
        dd, a, b = d[part], r1[part], r2[part]
        ca = np.clip((dd * dd + a * a - b * b) / (2.0 * dd * a), -1.0, 1.0)
        cb = np.clip((dd * dd + b * b - a * a) / (2.0 * dd * b), -1.0, 1.0)
        k = (-dd + a + b) * (dd + a - b) * (dd - a + b) * (dd + a + b)
        out[part] = (
            a * a * np.arccos(ca) + b * b * np.arccos(cb) - 0.5 * np.sqrt(np.maximum(k, 0.0))
        )
    return out


def cylinder_covariogram(along, across, radius, length):
    """Volume of ``K ∩ (K + h)`` for the cylinder ``K`` of ``radius`` and ``length`` (flat
    caps), ``h`` of components ``along = |h·u|`` and ``across = |h × u|`` relative to its
    axis ``u`` (broadcasts): ``(l - along)+ lens(across)`` (Peyrega et al. 2009, eq. 15)."""
    along = np.abs(np.asarray(along, dtype=float))
    return np.maximum(length - along, 0.0) * disk_intersection_area(across, radius)


@lru_cache(maxsize=1)
def _facing_caps_spline():
    """The spline of :func:`_facing_caps` for ``0 <= c <= 1``, on ``(c, s)``, ``d = s² √(4 - c²)``:
    twice the integral, over the heights ``z`` above the middle ``c / 2``, of the lens of the
    sections, disks of the radii ``√(1 - z²)`` and ``√(1 - (c - z)²)`` (1 for ``z > c``). The
    pieces end where the sections become tangent to each other, where the lens goes like the power
    3/2 of the height left: within ``1e-8``, the spline within ``2e-5``."""
    c, s = np.meshgrid(np.linspace(0.0, 1.0, 65), np.linspace(0.0, 1.0, 129), indexing="ij")
    d = s**2 * np.sqrt(4.0 - c**2)
    balls = 0.5 * c + d * np.sqrt(np.maximum(1.0 / np.maximum(c**2 + d**2, 1e-300) - 0.25, 0.0))
    cylinder = np.sqrt(np.maximum(d * (2.0 - d), 0.0))
    ends = [0.5 * c, np.clip(balls, 0.5 * c, c), c, np.clip(cylinder, c, 1.0), np.ones_like(c)]
    x, w = np.polynomial.legendre.leggauss(16)
    left = 0.5 * (1.0 - x)
    total = np.zeros(c.shape)
    for lo, hi in itertools.pairwise(ends):
        z = hi[..., None] - (hi - lo)[..., None] * left**2
        below = np.maximum(c[..., None] - z, 0.0)
        sections = np.sqrt((1.0 - z) * (1.0 + z)), np.sqrt((1.0 - below) * (1.0 + below))
        total += 2.0 * (hi - lo) * (lens_area(d[..., None], *sections) @ (left * w))
    return scipy.interpolate.RectBivariateSpline(c[:, 0], s[0], total)


def _facing_caps(c, d):
    """The volume shared by two half-infinite fibres of radius one, on parallel axes ``d`` apart,
    the round cap of one against that of the other: the centres of the caps ``c >= 0`` apart along
    the axes (broadcasts). The lens of two balls from ``c = 1`` on."""
    c, d = np.broadcast_arrays(np.asarray(c, dtype=float), np.asarray(d, dtype=float))
    out = np.asarray(sphere_covariogram(np.hypot(c, d), 1.0))
    near = (c < 1.0) & (c * c + d * d < 4.0)
    c, d = c[near], d[near]
    out[near] = _facing_caps_spline().ev(c, np.sqrt(d / np.sqrt(4.0 - c * c)))
    return out


def spherocylinder_covariogram(along, across, radius, length):
    """Volume of ``K ∩ (K + h)`` for the spherocylinder ``K`` (round caps) of ``radius`` ``r``
    around an axis of ``length`` ``l``, ``h`` of components ``a`` ``along`` and ``d`` ``across`` its
    axis (broadcasts). In units of the radius: ``(l - a)+ lens(d)`` for the cylinders, ``g((a - l)+,
    d)`` for the caps that face each other, and ``v - g(a, d)`` for the two caps of an end, which
    meet when ``a < 1``, whatever the length: that of a ball, whose volume ``v`` in common with its
    translate is known, for ``l = 0``. ``g`` is one function of two numbers
    (:func:`_facing_caps`)."""
    a, d, r, ell = np.broadcast_arrays(
        *(np.asarray(x, dtype=float) for x in (along, across, radius, length))
    )
    unit = np.where(r > 0.0, r, 1.0)
    a, d, ell = np.abs(a) / unit, d / unit, ell / unit
    caps = _facing_caps(np.maximum(a - ell, 0.0), d) - _facing_caps(a, d)
    ends = sphere_covariogram(np.hypot(a, d), 1.0) + caps
    return r**3 * (np.maximum(ell - a, 0.0) * disk_intersection_area(d, 1.0) + ends)


def mean_spherocylinder_covariogram(along, across, radii, lengths):
    """The mean of :func:`spherocylinder_covariogram` over independent ``radii`` and ``lengths``
    (sizes, increasing, and their weights). For each radius, the lengths within a quarter of it of
    each other count for two (:func:`morphogen.distributions.merged_sizes`): those beyond ``a`` by
    their number and their sum, those down to two radii below it by the caps that face each other.
    """
    a, d = np.broadcast_arrays(np.abs(np.asarray(along, dtype=float)), across)
    shape, a, d = a.shape, a.ravel(), d.ravel()
    out = np.zeros(a.shape)
    for r, weight in zip(*radii, strict=True):
        near = np.flatnonzero((d < 2.0 * r) & (a < lengths[0][-1] + 2.0 * r))
        out[near] += weight * r**3 * _mean_over_lengths(a[near] / r, d[near] / r, lengths, r)
    return out.reshape(shape)


def _mean_over_lengths(a, d, lengths, radius):
    """The mean of :func:`spherocylinder_covariogram` over the ``lengths``, in ``radius`` units."""
    x = lengths[0] / radius
    x, w = merged_sizes(x, lengths[1], np.floor(4.0 * x))
    number, total = (np.append(np.cumsum(k[::-1])[::-1], 0.0) for k in (w, w * x))
    beyond = np.searchsorted(x, a)
    out = (total[beyond] - a * number[beyond]) * disk_intersection_area(d, 1.0)
    out += number[beyond] * _facing_caps(0.0, d) - _facing_caps(a, d)
    out += sphere_covariogram(np.hypot(a, d), 1.0)
    first = np.searchsorted(x, a - np.sqrt(np.maximum(4.0 - d * d, 0.0)), side="right")
    for k in range(np.max(beyond - first, initial=0)):
        some = np.flatnonzero(first + k < beyond)
        i = first[some] + k
        out[some] += w[i] * _facing_caps(a[some] - x[i], d[some])
    return out


def oriented_covariance(q: float, rate: float, covariogram, h, orientation, direction=None):
    """``C(h) = 1 - 2 q + Q(h)`` of a Boolean model of grains of axes drawn from
    ``orientation`` (fibres, or the cylinders of Poisson lines): ``Q(h) = q^2 exp(rate
    E_u[covariogram(|h|, b)])``, ``covariogram(h, b)`` (broadcasting, ``b`` the angle between
    ``h`` and the axis of a grain) its mean geometric covariogram over the sizes of the
    grains, averaged over the angles of :func:`morphogen.orientations.angle_weights`. Along
    ``direction`` (a vector), or, for isotropic axes, along any; without a direction, the
    covariance of anisotropic axes averaged over the directions of ``h``, the mean taken of ``Q``.
    """

    def shared(x):  # q² e^700 is nothing, for x ≤ log(1 / q)
        return np.expm1(np.minimum(x, 700.0))

    mean = mean_over_directions(shared, rate, covariogram, h, orientation, direction)
    return (1.0 - q) ** 2 + q * q * mean


def mean_over_directions(function, rate, covariogram, h, orientation, direction=None):
    """The mean over the directions of ``h``, or the value along ``direction``, of ``function(rate
    E_u[covariogram(|h|, b)])`` (:func:`oriented_covariance`,
    :func:`morphogen.orientations.means_by_direction`)."""
    from morphogen.orientations import ANGLE_GRID, Isotropic, angle_weights, means_by_direction

    h = np.abs(np.asarray(h, dtype=float))
    rows, out = h.reshape(-1, 1), np.empty(h.size)
    if direction is not None or isinstance(orientation, Isotropic):
        angles, columns = angle_weights(orientation, direction)
        columns, weights = columns[:, None], np.ones(1)
    else:
        angles, (columns, weights) = ANGLE_GRID, means_by_direction(orientation)
    for some in np.array_split(np.arange(len(rows)), len(rows) // 64 + 1):  # a bounded memory
        out[some] = function(rate * covariogram(rows[some], angles) @ columns) @ weights
    return out.reshape(h.shape)[()]


def boolean_integral_range(rate, volume, square, mean_of, scale, reach) -> float:
    """The integral range ``A3 = ∫ (C(h) - p²) dh / (p q) = q / p ∫ (e^x - 1) dh``, ``x = rate
    E[K(h)]``, of a Boolean model of grains of the mean ``volume`` and mean ``square`` volume. The
    integral of ``x`` is ``rate E[V²]``, whatever the shape of the grains and their axes. That of
    ``e^x - 1 - x``, which vanishes like ``x²``, is taken over the distances ``h``: eight
    Gauss-Legendre nodes in each of the pieces that end at ``scale``, ``2 scale``, ``4 scale``...
    and ``reach``, the largest extent of a grain (``mean_of(f, h)``: the mean over the directions of
    ``f(x)``). When the grains overlap much, ``x`` falls from ``m = rate volume`` by one within a
    distance of about ``scale / m``, where the first piece ends then; ``q = e^-m`` is taken in the
    exponentials, which do not grow."""
    m = rate * volume

    def rest(x):  # q (e^x - 1 - x)
        return np.exp(x - m) * (-np.expm1(-x) - x * np.exp(-x))

    first = math.ceil(math.log2(max(m, 1.0)))
    last = max(math.ceil(math.log2(reach / scale)), 0)
    ends = np.minimum(np.append(0.0, scale * 2.0 ** np.arange(-first, last + 1)), reach)
    x, w = np.polynomial.legendre.leggauss(8)
    h = (ends[:-1, None] + 0.5 * np.diff(ends)[:, None] * (x + 1.0)).ravel()
    w = (0.5 * np.diff(ends)[:, None] * w).ravel() * 4.0 * math.pi * h * h
    return (rate * square * math.exp(-m) + float(w @ mean_of(rest, h))) / -math.expm1(-m)


def boolean_intensity(volume_fraction: float, mean_grain_volume: float) -> float:
    """Intensity theta of a Boolean model: p = 1 - exp(-theta * E[V])."""
    return -math.log1p(-volume_fraction) / mean_grain_volume


def boolean_volume_fraction(intensity: float, mean_grain_volume: float) -> float:
    """The volume fraction ``1 - exp(-θ V̄)`` of a Boolean model of intensity θ and mean grain
    volume V̄."""
    return -math.expm1(-intensity * mean_grain_volume)


def bivariate_normal_upper(level, rho):
    """P(X > level, Y > level) for standard normals X, Y of correlation ``rho``.

    Uses P = (1 - Phi(l))^2 + 1/(2 pi) int_0^asin(rho) exp(-l^2 / (1 + sin t)) dt.
    """
    rho = np.asarray(rho, dtype=float)
    q = scipy.stats.norm.sf(level)
    x, w = np.polynomial.legendre.leggauss(64)
    a = np.arcsin(np.clip(rho, -1.0, 1.0))[..., None]
    t = 0.5 * a * (x + 1.0)
    f = np.exp(-(level**2) / (1.0 + np.sin(t)))
    return q * q + 0.5 * a[..., 0] * np.sum(w * f, axis=-1) / (2.0 * math.pi)


def bivariate_normal_cdf(x, y, rho):
    """``P(X < x, Y < y)`` for standard normals ``X``, ``Y`` of correlation ``rho`` (arrays
    broadcast; ``x``, ``y`` may be infinite): Plackett's identity, the derivative in ``rho``
    of the distribution being the density, ``Phi(x) Phi(y) + int_0^rho phi_2(x, y; t) dt``,
    integrated by Gauss-Legendre in ``t = sin u``."""
    x, y, rho = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float),
                                    np.asarray(rho, dtype=float))  # fmt: skip
    base = scipy.stats.norm.cdf(x) * scipy.stats.norm.cdf(y)
    finite = np.isfinite(x) & np.isfinite(y)
    xf, yf = np.where(finite, x, 0.0), np.where(finite, y, 0.0)
    nodes, w = np.polynomial.legendre.leggauss(64)
    a = np.arcsin(np.clip(rho, -1.0, 1.0))[..., None]
    u = 0.5 * a * (nodes + 1.0)
    s, c2 = np.sin(u), np.cos(u) ** 2
    xx, yy = xf[..., None], yf[..., None]
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        q = (xx * xx + yy * yy - 2.0 * s * xx * yy) / (2.0 * c2)
        f = np.where(c2 > 0.0, np.exp(-q), 0.0)
    extra = 0.5 * a[..., 0] * np.sum(w * f, axis=-1) / (2.0 * math.pi)
    return base + np.where(finite, extra, 0.0)


def bivariate_normal_box(lower1, upper1, lower2, upper2, rho):
    """``P(lower1 <= X < upper1, lower2 <= Y < upper2)`` for standard normals ``X``, ``Y``
    of correlation ``rho``: the bands of two levels of a Gaussian field at two points
    (Jeulin 2021, §9.11.3, p. 297, of which the central covariance of a band is the
    derivative in ``rho``)."""
    return (bivariate_normal_cdf(upper1, upper2, rho) - bivariate_normal_cdf(lower1, upper2, rho)
            - bivariate_normal_cdf(upper1, lower2, rho)
            + bivariate_normal_cdf(lower1, lower2, rho))  # fmt: skip


def radial_integral(f, upper: float) -> float:
    """``int_{|h| < upper} f(|h|) dh`` in R^3 for an isotropic function ``f``."""
    value, _ = integrate.quad(lambda h: 4.0 * math.pi * h * h * f(h), 0.0, upper, limit=200)
    return float(value)


def normal_quantile(p: float) -> float:
    """The quantile of order ``p`` of the standard normal distribution."""
    return float(special.ndtri(p))
