"""Probability distributions of positive scalars (radii, lengths, weights...).

A distribution is given in configuration files either as a number (constant) or as a
mapping with a ``type`` key::

    radius: 1.0
    radius: {type: uniform, low: 0.5, high: 1.5}
    radius: {type: lognormal, mean: 1.0, std: 0.3}
    radius: {type: normal, mean: 20.0, std: 13.5}      # truncated to positive values
    radius: {type: discrete, values: [1.0, 2.0], weights: [0.7, 0.3]}
    radius: {type: lsw, mean: 0.02}   # coarsened precipitates (Lifshitz-Slyozov-Wagner)
    radius: {type: power_law, exponent: 3.0, low: 0.1, high: 10.0}  # fractures of rocks
    radius: {type: gamma, mean: 1.0, std: 0.5}
    length: {type: weibull, shape: 2.0, scale: 1.0}   # lengths of branches (Jeulin 2021)
    radius: {type: radius_of_volume, volume: {type: gamma, mean: 1.0, std: 2.0}}
                                      # spheres of gamma volumes (Redenbach 2009)

Unbounded distributions are truncated at their ``1 - 1e-9`` quantile so that every
model can bound the extent of its grains (needed to generate unbiased samples).
"""

from __future__ import annotations

import itertools
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import scipy

from morphogen._utils import as_number, as_numbers, check_keys, check_positive, is_number

#: Quantile at which unbounded distributions are truncated.
TAIL_QUANTILE = 1.0 - 1e-9


@lru_cache(maxsize=32)
def gauss_legendre(n: int) -> tuple[np.ndarray, np.ndarray]:
    """The ``n`` nodes and weights of Gauss–Legendre on ``[-1, 1]``, computed once (read only)."""
    x, w = np.polynomial.legendre.leggauss(n)
    x.flags.writeable = w.flags.writeable = False
    return x, w


class Distribution(ABC):
    """Distribution of a positive random variable."""

    kind: str = ""

    @abstractmethod
    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Draw ``n`` values."""

    @abstractmethod
    def moment(self, k: int) -> float:
        """Raw moment ``E[X**k]``."""

    @abstractmethod
    def upper(self) -> float:
        """Largest value that can be drawn."""

    @abstractmethod
    def quadrature(self, n: int = 128) -> tuple[np.ndarray, np.ndarray]:
        """Nodes and weights approximating ``E[f(X)]`` by ``sum(w * f(x))``: about ``n``, some
        more where the law has a long tail."""

    @abstractmethod
    def to_config(self):
        """Plain configuration value (number or mapping)."""

    def mean(self) -> float:
        return self.moment(1)

    def std(self) -> float:
        return math.sqrt(max(self.moment(2) - self.moment(1) ** 2, 0.0))

    def median(self) -> float:
        x, w = self.quadrature(257)
        c = np.cumsum(w)
        return float(x[np.searchsorted(c, 0.5 * c[-1])])

    @property
    def is_constant(self) -> bool:
        return False

    def expect(self, f, n: int = 128) -> float:
        """``E[f(X)]`` for a vectorized function ``f``."""
        x, w = self.quadrature(n)
        return float(np.sum(w * f(x)))

    def cdf(self, x) -> np.ndarray:
        """The distribution function ``P(X <= x)`` (here from the quadrature of the law; in
        closed form for the laws of this module)."""
        nodes, w = self.quadrature(512)
        order = np.argsort(nodes)
        c = np.cumsum(np.asarray(w, dtype=float)[order])
        k = np.searchsorted(np.asarray(nodes, dtype=float)[order], np.asarray(x, dtype=float),
                            side="right")  # fmt: skip
        return np.where(k > 0, c[np.maximum(k - 1, 0)] / c[-1], 0.0)

    def scaled(self, factor: float) -> Distribution:
        """The law of ``factor X`` (``factor > 0``): the same shape at another scale, its
        moments ``factor^k E[X^k]`` (the law of the sizes of a model whose scale is solved
        for a volume fraction)."""
        factor = check_positive(factor, "scale factor")
        return self._scaled(factor)

    @abstractmethod
    def _scaled(self, factor: float) -> Distribution:
        """:meth:`scaled` for a positive factor."""


@dataclass(frozen=True)
class Constant(Distribution):
    value: float
    kind = "constant"

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", check_positive(self.value, "constant value"))

    def sample(self, rng, n):
        return np.full(int(n), self.value)

    def moment(self, k):
        return self.value**k

    def upper(self):
        return self.value

    def quadrature(self, n=128):
        return np.array([self.value]), np.array([1.0])

    def cdf(self, x):
        return (np.asarray(x, dtype=float) >= self.value).astype(float)

    @property
    def is_constant(self):
        return True

    def median(self):
        return self.value

    def _scaled(self, factor):
        return Constant(factor * self.value)

    def to_config(self):
        return self.value


@dataclass(frozen=True)
class Uniform(Distribution):
    low: float
    high: float
    kind = "uniform"

    def __post_init__(self) -> None:
        lo = check_positive(self.low, "uniform.low", allow_zero=True)
        hi = check_positive(self.high, "uniform.high")
        if not hi > lo:
            raise ValueError(f"uniform: high must exceed low, got low={lo}, high={hi}")
        object.__setattr__(self, "low", lo)
        object.__setattr__(self, "high", hi)

    def sample(self, rng, n):
        return rng.uniform(self.low, self.high, int(n))

    def moment(self, k):
        a, b = self.low, self.high
        return (b ** (k + 1) - a ** (k + 1)) / ((k + 1) * (b - a))

    def upper(self):
        return self.high

    def quadrature(self, n=128):
        x, w = gauss_legendre(int(n))
        return self.low + (x + 1) * 0.5 * (self.high - self.low), 0.5 * w

    def cdf(self, x):
        u = (np.asarray(x, dtype=float) - self.low) / (self.high - self.low)
        return np.clip(u, 0.0, 1.0)

    def _scaled(self, factor):
        return Uniform(factor * self.low, factor * self.high)

    def to_config(self):
        return {"type": "uniform", "low": self.low, "high": self.high}


@lru_cache(maxsize=512)
def _quantile_rule(law: Distribution, n: int) -> tuple[np.ndarray, np.ndarray]:
    """The rule of a law without an upper bound: the middles of ``n`` equal parts of its
    probability, but for the last sixteenth of them. A few grains in a hundred, the largest, bear
    much of the volume, and nearly all of its square in the integral ranges: above this quantile,
    ``n / 2`` nodes up to the largest value drawn, each with the probability of its part of the
    law (in geometric progression) and the mean cube of the values there."""
    x = law._frozen.ppf((np.arange(n) + 0.5) / n)
    k, m = n - max(n // 16, 1), max(n // 2, 1)
    edges = np.geomspace(x[k], law.upper(), 8 * m + 1)
    above = law._frozen.sf(edges)
    slices = np.maximum(-np.diff(above), 0.0)
    slices[-1] += above[-1]  # (the values cut at the largest one)
    tail = slices.reshape(m, 8).sum(axis=1)
    cubes = (slices * (edges[1:] * edges[:-1]) ** 1.5).reshape(m, 8).sum(axis=1)
    cubes, tail = cubes[tail > 0.0], tail[tail > 0.0]
    half = [0.75 * x[k] + 0.25 * x[k - 1]]  # the lower half of the part around x[k]
    weights = np.concatenate([np.full(k, 1.0 / n), [0.5 / n], tail])
    return np.concatenate([x[:k], half, np.cbrt(cubes / tail)]), weights / weights.sum()


@dataclass(frozen=True)
class LogNormal(Distribution):
    """Log-normal distribution given by the mean and standard deviation of X itself."""

    mean_value: float
    std_value: float
    kind = "lognormal"

    def __post_init__(self) -> None:
        m = check_positive(self.mean_value, "lognormal.mean")
        s = check_positive(self.std_value, "lognormal.std")
        object.__setattr__(self, "mean_value", m)
        object.__setattr__(self, "std_value", s)

    @property
    def sigma(self) -> float:
        return math.sqrt(math.log1p((self.std_value / self.mean_value) ** 2))

    @property
    def mu(self) -> float:
        return math.log(self.mean_value) - 0.5 * self.sigma**2

    @property
    def _frozen(self):
        return scipy.stats.lognorm(s=self.sigma, scale=math.exp(self.mu))

    def sample(self, rng, n):
        x = rng.lognormal(self.mu, self.sigma, int(n))
        return np.minimum(x, self.upper())

    def moment(self, k):
        return math.exp(k * self.mu + 0.5 * k * k * self.sigma**2)

    def upper(self):
        return float(self._frozen.ppf(TAIL_QUANTILE))

    def quadrature(self, n=128):
        x, w = _quantile_rule(self, int(n))
        return x.copy(), w.copy()

    def cdf(self, x):
        return np.asarray(self._frozen.cdf(np.asarray(x, dtype=float)), dtype=float)

    def _scaled(self, factor):
        return LogNormal(factor * self.mean_value, factor * self.std_value)

    def to_config(self):
        return {"type": "lognormal", "mean": self.mean_value, "std": self.std_value}


@dataclass(frozen=True)
class Gamma(Distribution):
    """Gamma distribution given by the mean and standard deviation of X itself: shape
    ``k = (mean / std)^2`` and scale ``θ = std^2 / mean``, ``E[X^a] = θ^a Γ(k + a) / Γ(k)``
    for any real ``a > -k`` (the volumes of the cells of foams of Redenbach 2009)."""

    mean_value: float
    std_value: float
    kind = "gamma"

    def __post_init__(self) -> None:
        m = check_positive(self.mean_value, "gamma.mean")
        s = check_positive(self.std_value, "gamma.std")
        object.__setattr__(self, "mean_value", m)
        object.__setattr__(self, "std_value", s)

    @property
    def shape(self) -> float:
        return (self.mean_value / self.std_value) ** 2

    @property
    def scale(self) -> float:
        return self.std_value**2 / self.mean_value

    @property
    def _frozen(self):
        return scipy.stats.gamma(a=self.shape, scale=self.scale)

    def sample(self, rng, n):
        x = rng.gamma(self.shape, self.scale, int(n))
        return np.minimum(x, self.upper())

    def moment(self, k):
        k = float(k)
        return math.exp(k * math.log(self.scale) + math.lgamma(self.shape + k)
                        - math.lgamma(self.shape))  # fmt: skip

    def upper(self):
        return float(self._frozen.ppf(TAIL_QUANTILE))

    def quadrature(self, n=128):
        x, w = _quantile_rule(self, int(n))
        return x.copy(), w.copy()

    def cdf(self, x):
        return np.asarray(self._frozen.cdf(np.asarray(x, dtype=float)), dtype=float)

    def _scaled(self, factor):
        return Gamma(factor * self.mean_value, factor * self.std_value)

    def to_config(self):
        return {"type": "gamma", "mean": self.mean_value, "std": self.std_value}


@dataclass(frozen=True)
class Weibull(Distribution):
    """Weibull distribution of shape ``k`` (its modulus) and scale ``λ``:
    ``P(X <= x) = 1 - exp(-(x / λ)^k)``, ``E[X^a] = λ^a Γ(1 + a / k)`` for any real
    ``a > -k``; exponential for ``k = 1`` (the lengths of the branches of the trees of
    Jeulin 2021, §5.9.4, and the strengths of brittle materials)."""

    shape_value: float
    scale_value: float
    kind = "weibull"

    def __post_init__(self) -> None:
        k = check_positive(self.shape_value, "weibull.shape")
        lam = check_positive(self.scale_value, "weibull.scale")
        object.__setattr__(self, "shape_value", k)
        object.__setattr__(self, "scale_value", lam)

    @property
    def _frozen(self):
        return scipy.stats.weibull_min(c=self.shape_value, scale=self.scale_value)

    def sample(self, rng, n):
        x = self.scale_value * rng.weibull(self.shape_value, int(n))
        return np.minimum(x, self.upper())

    def moment(self, k):
        k = float(k)
        return math.exp(k * math.log(self.scale_value) + math.lgamma(1.0 + k / self.shape_value))

    def upper(self):
        return float(self.scale_value * (-math.log1p(-TAIL_QUANTILE)) ** (1.0 / self.shape_value))

    def quadrature(self, n=128):
        x, w = _quantile_rule(self, int(n))
        return x.copy(), w.copy()

    def cdf(self, x):
        x = np.maximum(np.asarray(x, dtype=float), 0.0)
        return 1.0 - np.exp(-((x / self.scale_value) ** self.shape_value))

    def _scaled(self, factor):
        return Weibull(self.shape_value, factor * self.scale_value)

    def to_config(self):
        return {"type": "weibull", "shape": self.shape_value, "scale": self.scale_value}


def _real_moment(law: Distribution, a: float) -> float:
    """``E[X^a]`` for a real ``a``: in closed form for the laws whose moments take real
    orders, from the quadrature of the law otherwise."""
    if isinstance(law, (Constant, Uniform, LogNormal, Gamma, Weibull, Discrete, PowerLaw)):
        return float(law.moment(a))
    return law.expect(lambda x: x**a, 512)


@dataclass(frozen=True)
class RadiusOfVolume(Distribution):
    """The radius ``r = (3 V / 4π)^(1/3)`` of a sphere whose volume ``V`` follows the law
    ``volume`` (Redenbach 2009: spheres of lognormal or gamma volumes of a given
    coefficient of variation): ``E[r^k] = (3 / 4π)^(k/3) E[V^(k/3)]``."""

    volume: Distribution
    kind = "radius_of_volume"

    def __post_init__(self) -> None:
        if not isinstance(self.volume, Distribution):
            object.__setattr__(
                self, "volume", distribution_from_config(self.volume, "radius_of_volume.volume")
            )

    @staticmethod
    def _radius(v):
        return np.cbrt(3.0 * np.asarray(v, dtype=float) / (4.0 * math.pi))

    def sample(self, rng, n):
        return self._radius(self.volume.sample(rng, n))

    def moment(self, k):
        return (3.0 / (4.0 * math.pi)) ** (k / 3.0) * _real_moment(self.volume, k / 3.0)

    def upper(self):
        return float(self._radius(self.volume.upper()))

    def quadrature(self, n=128):
        v, w = self.volume.quadrature(n)
        return self._radius(v), w

    def cdf(self, x):
        r = np.asarray(x, dtype=float)
        if isinstance(self.volume, (Constant, Discrete)):  # the radii as they are drawn
            v, w = self.volume.quadrature()
            return Discrete(tuple(self._radius(v)), tuple(w)).cdf(r)
        return self.volume.cdf(4.0 / 3.0 * math.pi * np.maximum(r, 0.0) ** 3)

    @property
    def is_constant(self):
        return self.volume.is_constant

    def _scaled(self, factor):
        return RadiusOfVolume(self.volume.scaled(factor**3))

    def to_config(self):
        return {"type": "radius_of_volume", "volume": self.volume.to_config()}


@dataclass(frozen=True)
class TruncatedNormal(Distribution):
    """Normal distribution N(mean, std) truncated to ``[low, high]`` (default: positive)."""

    loc: float
    scale: float
    low: float = 0.0
    high: float = math.inf
    kind = "normal"

    def __post_init__(self) -> None:
        object.__setattr__(self, "loc", as_number(self.loc, "normal.mean"))
        object.__setattr__(self, "scale", check_positive(self.scale, "normal.std"))
        object.__setattr__(self, "low", check_positive(self.low, "normal.low", allow_zero=True))
        object.__setattr__(self, "high", as_number(self.high, "normal.high"))
        if not self.high > self.low:
            raise ValueError("normal: high must exceed low")
        if not (self.low < self.loc + 8 * self.scale and self.high > self.loc - 8 * self.scale):
            raise ValueError("normal: the truncation interval has negligible probability")

    @property
    def _frozen(self):
        a = (self.low - self.loc) / self.scale
        b = (self.high - self.loc) / self.scale
        return scipy.stats.truncnorm(a, b, loc=self.loc, scale=self.scale)

    def sample(self, rng, n):
        x = self._frozen.rvs(size=int(n), random_state=rng)
        return np.minimum(np.atleast_1d(x).astype(float), self.upper())

    def moment(self, k):
        return float(self._frozen.moment(k))

    def upper(self):
        if math.isfinite(self.high):
            return float(self.high)
        return float(self._frozen.ppf(TAIL_QUANTILE))

    def quadrature(self, n=128):
        x, w = _quantile_rule(self, int(n))
        return x.copy(), w.copy()

    def cdf(self, x):
        return np.asarray(self._frozen.cdf(np.asarray(x, dtype=float)), dtype=float)

    def _scaled(self, factor):
        return TruncatedNormal(
            factor * self.loc, factor * self.scale, factor * self.low, factor * self.high
        )

    def to_config(self):
        cfg = {"type": "normal", "mean": self.loc, "std": self.scale}
        if self.low != 0.0:
            cfg["low"] = self.low
        if math.isfinite(self.high):
            cfg["high"] = self.high
        return cfg


@dataclass(frozen=True)
class Discrete(Distribution):
    values: tuple[float, ...]
    weights: tuple[float, ...]
    kind = "discrete"

    def __post_init__(self) -> None:
        v = tuple(check_positive(x, "discrete.values") for x in self.values)
        w = as_numbers(self.weights, "discrete.weights")
        if len(v) == 0 or w.shape != (len(v),):
            raise ValueError("discrete: 'values' and 'weights' must have the same non-zero length")
        if np.any(w < 0) or not w.sum() > 0:
            raise ValueError("discrete: weights must be non-negative and not all zero")
        held = w > 0.0  # (the empty classes of a histogram hold no size: its largest among them)
        object.__setattr__(self, "values", tuple(itertools.compress(v, held)))
        object.__setattr__(self, "weights", tuple(float(x) for x in w[held] / w.sum()))

    def sample(self, rng, n):
        return rng.choice(np.array(self.values), size=int(n), p=np.array(self.weights))

    def moment(self, k):
        return float(np.dot(self.weights, np.array(self.values) ** k))

    def upper(self):
        return max(self.values)

    def quadrature(self, n=128):
        return np.array(self.values), np.array(self.weights)

    def cdf(self, x):
        v = np.asarray(self.values, dtype=float)
        w = np.asarray(self.weights, dtype=float)
        x = np.asarray(x, dtype=float)
        return np.sum(w * (x[..., None] >= v), axis=-1)

    def _scaled(self, factor):
        return Discrete(tuple(factor * v for v in self.values), self.weights)

    def to_config(self):
        return {"type": "discrete", "values": list(self.values), "weights": list(self.weights)}


def _lsw_density(u: np.ndarray) -> np.ndarray:
    """The density of the radii of the Lifshitz–Slyozov–Wagner law over their mean (the
    critical radius), on ``[0, 3/2)``."""
    u = np.asarray(u, dtype=float)
    out = np.zeros_like(u)
    m = (u > 0.0) & (u < 1.5)
    x = u[m]
    out[m] = (4.0 / 9.0 * x**2 * (3.0 / (3.0 + x)) ** (7.0 / 3.0)
              * (1.5 / (1.5 - x)) ** (11.0 / 3.0) * np.exp(-x / (1.5 - x)))  # fmt: skip
    return out


def _lsw_table(n: int = 4097) -> tuple[np.ndarray, np.ndarray]:
    """The nodes of ``[0, 3/2]`` and the distribution function of the LSW law on them."""
    u = np.linspace(0.0, 1.5, n)
    f = _lsw_density(u)
    c = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(u))])
    return u, c / c[-1]


_LSW = _lsw_table()


@dataclass(frozen=True)
class LSW(Distribution):
    """The law of the sizes of precipitates coarsened by Ostwald ripening (Lifshitz &
    Slyozov 1961; Wagner 1961): ``u = x / mean`` of density ``h(u) = (4/9) u² (3 / (3 +
    u))^(7/3) (3/2 / (3/2 - u))^(11/3) exp(-u / (3/2 - u))`` on ``[0, 3/2)``, whose mean is
    1 and whose largest value is 3/2 (``mean``: the mean size, a radius or a diameter)."""

    mean_value: float
    kind = "lsw"

    def __post_init__(self) -> None:
        object.__setattr__(self, "mean_value", check_positive(self.mean_value, "lsw.mean"))

    def sample(self, rng, n):
        u, c = _LSW
        return self.mean_value * np.interp(rng.random(int(n)), c, u)

    def quadrature(self, n=128):
        x, w = gauss_legendre(max(int(n), 64))
        u = 0.75 * (x + 1.0)
        w = 0.75 * w * _lsw_density(u)
        return self.mean_value * u, w / w.sum()

    def moment(self, k):
        x, w = self.quadrature(256)
        return float(np.sum(w * x**k))

    def upper(self):
        return 1.5 * self.mean_value

    def cdf(self, x):
        u, c = _LSW
        return np.interp(np.asarray(x, dtype=float) / self.mean_value, u, c)

    def _scaled(self, factor):
        return LSW(factor * self.mean_value)

    def to_config(self):
        return {"type": "lsw", "mean": self.mean_value}


@dataclass(frozen=True)
class PowerLaw(Distribution):
    """A truncated power law (a truncated Pareto law), of density ``C x^(-a)`` on ``[low,
    high]``: the sizes of the fractures of rocks over decades of scales (Bonnet et al. 2001;
    ``a`` about 3 to 4 for the radii of fractures in three dimensions), log-uniform for ``a =
    1``. ``C = (1 - a) / (high^(1-a) - low^(1-a))`` and ``E[X^k] = C (high^(k+1-a) - low^(k+1-a))
    / (k + 1 - a)`` (``C ln(high / low)`` for ``k + 1 = a``), drawn by inverting its
    distribution function."""

    exponent: float
    low: float
    high: float
    kind = "power_law"

    def __post_init__(self) -> None:
        a = as_number(self.exponent, "power_law.exponent")
        if not math.isfinite(a):
            raise ValueError(f"power_law.exponent: a finite number, got {self.exponent!r}")
        lo = check_positive(self.low, "power_law.low")
        hi = check_positive(self.high, "power_law.high")
        if not hi > lo:
            raise ValueError(f"power_law: high must exceed low, got low={lo}, high={hi}")
        object.__setattr__(self, "exponent", a)
        object.__setattr__(self, "low", lo)
        object.__setattr__(self, "high", hi)

    def _integral(self, p: float) -> float:
        """``∫ x^(p - 1) dx`` over ``[low, high]``."""
        if abs(p) < 1e-12:
            return math.log(self.high / self.low)
        return (self.high**p - self.low**p) / p

    def sample(self, rng, n):
        u = rng.random(int(n))
        p = 1.0 - self.exponent
        if abs(p) < 1e-12:
            return self.low * (self.high / self.low) ** u
        lo, hi = self.low**p, self.high**p
        return np.clip((lo + u * (hi - lo)) ** (1.0 / p), self.low, self.high)

    def moment(self, k):
        return self._integral(k + 1.0 - self.exponent) / self._integral(1.0 - self.exponent)

    def upper(self):
        return self.high

    def quadrature(self, n=128):
        """Gauss–Legendre nodes in ``ln x``, weighted by ``x^(1-a)``."""
        t, w = gauss_legendre(max(int(n), 64))
        a, b = math.log(self.low), math.log(self.high)
        x = np.exp(a + 0.5 * (t + 1.0) * (b - a))
        w = w * x ** (1.0 - self.exponent)
        return x, w / w.sum()

    def cdf(self, x):
        x = np.clip(np.asarray(x, dtype=float), self.low, self.high)
        p = 1.0 - self.exponent
        if abs(p) < 1e-12:
            return np.log(x / self.low) / math.log(self.high / self.low)
        return (x**p - self.low**p) / (self.high**p - self.low**p)

    def _scaled(self, factor):
        return PowerLaw(self.exponent, factor * self.low, factor * self.high)

    def to_config(self):
        return {
            "type": "power_law",
            "exponent": self.exponent,
            "low": self.low,
            "high": self.high,
        }


@dataclass(frozen=True)
class _Shifted(Distribution):
    """The law of ``X + shift``, whatever the law of ``X``: sizes to which a layer is added (a
    leaf and its boundary, a lamella and the rib beside it)."""

    law: Distribution
    shift: float
    kind = "shifted"

    def sample(self, rng, n):
        return self.law.sample(rng, n) + self.shift

    def moment(self, k):
        x, w = self.quadrature(256)
        return float(np.sum(w * x**k) / np.sum(w))

    def mean(self):
        return self.law.mean() + self.shift

    def std(self):
        return self.law.std()

    def upper(self):
        return float(self.law.upper()) + self.shift

    def quadrature(self, n=128):
        x, w = self.law.quadrature(n)
        return np.asarray(x, dtype=float) + self.shift, w

    def cdf(self, x):
        return self.law.cdf(np.asarray(x, dtype=float) - self.shift)

    @property
    def is_constant(self):
        return self.law.is_constant

    def _scaled(self, factor):
        return _Shifted(self.law.scaled(factor), self.shift * factor)

    def to_config(self):
        return {"type": "shifted", "law": self.law.to_config(), "shift": self.shift}


def sorted_sizes(law: Distribution, n: int) -> tuple[np.ndarray, np.ndarray]:
    """The rule of ``n`` nodes of a law, each value once, in increasing order."""
    x, w = law.quadrature(n)
    x, place = np.unique(x, return_inverse=True)
    return x, np.bincount(place, w)


def mean_beyond(law: Distribution, n: int = 256):
    """The function ``x -> E(X - x)+`` of a law, what its values have beyond ``x``: from every value
    of a list, from ``n`` nodes otherwise."""
    v, w = sorted_sizes(law, n)
    number, total = (np.cumsum(k[::-1])[::-1] for k in (w, w * v))
    values = total - v * number
    return lambda x: np.where(x < v[0], total[0] - x, np.interp(x, v, values))


def grouped_sizes(law: Distribution, n: int, most: int, place=None):
    """The rule of ``n`` nodes of a law, or every value of a list, in increasing order, ``most`` of
    them at the most: for the integrals whose cost grows with their number, or with its square. A
    longer rule is cut into ``most / 2`` cells of two sizes each (:func:`merged_sizes`): equal steps
    of ``place(sizes, weights)``, from 0 to 1 at the largest size; by default equal ratios, from the
    least size or from the 256th part of the largest."""
    x, w = sorted_sizes(law, n)
    if len(x) <= most:
        return x, w
    if place is None:
        least = max(x[0], x[-1] / 256.0)
        where = np.log(np.maximum(x / least, 1.0)) / math.log(x[-1] / least)
    else:
        where = place(x, w)
    cell = np.minimum((most // 2) * where, most // 2 - 1).astype(int)
    return merged_sizes(x, w, np.maximum.accumulate(cell))


def merged_sizes(x, w, cell) -> tuple[np.ndarray, np.ndarray]:
    """The sizes ``x``, increasing, of the weights ``w``: those of the same ``cell`` (whole numbers,
    increasing) replaced by the two that have their number, their mean, their variance and their
    third moment. The sizes of no weight (the empty classes of a histogram) go."""
    held = w > 0.0
    x, w, (_, group) = x[held], w[held], np.unique(cell[held], return_inverse=True)
    weight = np.bincount(group, w)
    mean = np.bincount(group, w * x) / weight
    away = x - mean[group]
    variance = np.bincount(group, w * away**2) / weight
    third = np.bincount(group, w * away**3) / weight
    skew = np.divide(third, 2.0 * variance, out=np.zeros_like(third), where=variance > 0.0)
    root = np.sqrt(skew**2 + variance)
    upper = np.divide(root - skew, 2.0 * root, out=np.zeros_like(root), where=root > 0.0)
    sizes = np.stack([mean + skew - root, mean + skew + root], axis=1).ravel()
    weights = np.stack([weight * (1.0 - upper), weight * upper], axis=1).ravel()
    return sizes[weights > 0.0], weights[weights > 0.0]


def ks_statistic(values, law: Distribution) -> float:
    """The Kolmogorov–Smirnov distance ``sup |F_n - F|`` between the empirical distribution
    of ``values`` and a continuous law (NaN for a constant or a discrete law, whose steps it
    does not measure)."""
    if isinstance(law, (Constant, Discrete)):
        return math.nan
    x = np.sort(np.asarray(values, dtype=float).ravel())
    x = x[np.isfinite(x)]
    n = len(x)
    if not n:
        return math.nan
    f = law.cdf(x)
    k = np.arange(1, n + 1)
    return float(max(np.max(k / n - f), np.max(f - (k - 1) / n)))


def distribution_from_config(value, name: str = "distribution") -> Distribution:
    """Build a distribution from a number or a mapping (see the module docstring)."""
    if isinstance(value, Distribution):
        return value
    if isinstance(value, bool):
        raise ValueError(f"{name}: expected a number or a distribution mapping, got {value!r}")
    if is_number(value):
        return Constant(float(value))
    if not isinstance(value, dict) or "type" not in value:
        raise ValueError(
            f"{name}: expected a number or a mapping with a 'type' key (constant, uniform, "
            f"lognormal, gamma, weibull, normal, discrete, lsw, power_law, radius_of_volume), "
            f"got "
            f"{value!r}"
        )
    cfg = dict(value)
    kind = str(cfg.pop("type")).lower()
    allowed = {
        "constant": {"value"},
        "uniform": {"low", "high"},
        "lognormal": {"mean", "std"},
        "gamma": {"mean", "std"},
        "weibull": {"shape", "scale"},
        "normal": {"mean", "std", "low", "high"},
        "discrete": {"values", "weights"},
        "lsw": {"mean"},
        "power_law": {"exponent", "low", "high"},
        "radius_of_volume": {"volume"},
    }
    if kind not in allowed:
        raise ValueError(
            f"{name}: unknown distribution type {kind!r}; use one of {sorted(allowed)}"
        )
    check_keys(f"{name} ({kind} distribution)", cfg, allowed[kind])
    missing = allowed[kind] - set(cfg) - ({"low", "high"} if kind == "normal" else set())
    if missing:
        raise ValueError(f"{name}: missing keys {sorted(missing)} for a {kind} distribution")
    try:
        if kind == "constant":
            return Constant(cfg["value"])
        if kind == "uniform":
            return Uniform(cfg["low"], cfg["high"])
        if kind == "lognormal":
            return LogNormal(cfg["mean"], cfg["std"])
        if kind == "gamma":
            return Gamma(cfg["mean"], cfg["std"])
        if kind == "weibull":
            return Weibull(cfg["shape"], cfg["scale"])
        if kind == "radius_of_volume":
            return RadiusOfVolume(distribution_from_config(cfg["volume"], f"{name}.volume"))
        if kind == "normal":
            return TruncatedNormal(
                cfg["mean"], cfg["std"], cfg.get("low", 0.0), cfg.get("high", math.inf)
            )
        if kind == "lsw":
            return LSW(cfg["mean"])
        if kind == "power_law":
            return PowerLaw(cfg["exponent"], cfg["low"], cfg["high"])
        return Discrete(tuple(cfg["values"]), tuple(cfg["weights"]))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}: {exc}") from None
