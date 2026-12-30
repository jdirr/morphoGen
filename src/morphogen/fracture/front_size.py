"""The size of the specimens that measure the toughness of a heterogeneous solid.

The front of a crack that crosses a random plane (:mod:`morphogen.fracture.front`) does not
average its toughness as a bar averages its stiffness: it waits at the places that need the most.
Specimens of width ``W`` cut out of the plane differ from one another, and their mean differs
from the toughness of a very wide one. How wide is wide enough?

**The test counts.** A soft machine measures the largest resistance on the way, a very stiff one
the mean toughness ``<gamma>`` (:meth:`~morphogen.fracture.front.CrackFront.growth`), and the
narrower the specimen, the further apart they are. The energy release rate of a specimen falls by
``G'`` per unit of growth at a fixed opening of its grips. In specimens of the same shape ``G'``
goes as the inverse of the width: their relative stiffness ``s = G' W / <gamma>`` is that of the
shape (:func:`specimen_stiffness`): ``4 W / a`` for a double cantilever beam of arms ``a`` long.

**The size effect.** A front in a random plane is rough, ``w ~ W^zeta`` with ``zeta = 0.39`` for
the elasticity of a crack (Rosso & Krauth 2002), and its toughness reaches its limit as (the
statistical symmetry of the depinning of elastic lines)::

    T(W, s) = T + A(s) W^-(1 - zeta),    1 - zeta = 0.61.

The unloading over the height of the front, ``G' W^zeta``, falls as the same power: specimens of
every shape share the limit ``T``, soft ones from above, stiff ones from below. Between them, near
``s = 0.7`` for tough discs of contrast 1.5 to 3, ``A(s) = 0``: a specimen of this shape measures
the toughness of a wide one whatever its size, but for its scatter.

**The scatter** of the resistance has the same power, a variance as ``W^-1.22`` for a soft machine.
Any other averages it over the growth ``X``, of which each length ``~ W^zeta`` counts for one:
``W^-1.22 W^zeta / X``, a variance as ``W^-0.83``, and as the inverse of the growth.

:func:`toughness_size` cuts planes into strips, measures them with a few stiffnesses, and fits
these laws, with one limit for all the tests. :meth:`ToughnessSize.size` is the width from which
the error, the bias and twice the standard error of the mean of the specimens, is below a
tolerance.

**Limits.** The strips are those of the planes given: planes a few times wider than the specimens
are needed for the limit to be more than a guess (:attr:`ToughnessSize.limit_error`). The laws
are those of a random plane; in a periodic one the size effect ends with the period. The narrowest
strips, a few obstacles wide, are beside them, and left out of the fit until it holds.

Typical use::

    planes = [CrackFrontProblem.from_image(image, {0: 1.0, 1: 2.0}, index=i) for i in (0, 32, 64)]
    study = toughness_size(planes, stiffness=(0.0, 1.0))
    study.limit, study.limit_error             # the toughness of a wide specimen
    study.size(0.05, stiffness=1.0)            # the width of one that measures it within 5 %
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from morphogen.fracture.front import CrackFrontProblem, _each, _longer

log = logging.getLogger("morphogen")

#: ``1 - zeta``, ``zeta = 0.39`` the roughness exponent of the front of a crack (Rosso & Krauth
#: 2002): the power of the width by which its toughness tends to that of a wide one
EXPONENT = 0.61


def specimen_stiffness(compliance: Callable[[float], float], a: float,
                       machine: float = 0.0) -> float:  # fmt: skip
    """``G' / G``, the relative fall of the energy release rate of a specimen per unit of growth
    when its grips are held: ``2 C' / (C + C_m) - C'' / C'``, from its ``compliance`` ``C(a)`` (any
    unit) at the crack length ``a``, and that of the ``machine`` in series ``C_m`` (0: rigid; large:
    a dead load, whose crack runs when this number is negative). Times the mean toughness, the
    ``stiffness`` of :meth:`~morphogen.fracture.front.CrackFront.growth`; times the width of the
    front, the relative one of :func:`toughness_size`."""
    h = 1e-3 * a
    before, here, after = (float(compliance(a + d)) for d in (-h, 0.0, h))
    slope, bend = (after - before) / (2.0 * h), (after - 2.0 * here + before) / h**2
    return 2.0 * slope / (here + float(machine)) - bend / slope


@dataclass
class ToughnessSize:
    """The toughness of specimens of growing widths (:func:`toughness_size`).

    Attributes
    ----------
    width, count
        The widths of the specimens and their number.
    stiffness
        The relative stiffnesses ``G' W / <gamma>`` of the tests (0: a soft machine).
    toughness, scatter
        The mean toughness that the specimens measure and its standard deviation: a row by width,
        a column by stiffness.
    mean
        The mean toughness ``<gamma>`` of the planes.
    limit, limit_error
        The toughness of a wide specimen, common to all the tests, and its standard error.
    amplitude, exponent
        ``A(s)`` for each stiffness and the power of the width: ``limit + A(s) W^-exponent``.
    spread
        ``(K, g)`` for each stiffness: the variance of a specimen is ``K W^-g``.
    used
        The widths in the fit.
    growth
        The length of the growth, that of the maps.
    """

    width: np.ndarray
    count: np.ndarray
    stiffness: np.ndarray
    toughness: np.ndarray = field(repr=False)
    scatter: np.ndarray = field(repr=False)
    mean: float
    limit: float
    limit_error: float
    amplitude: np.ndarray
    exponent: float
    spread: np.ndarray = field(repr=False)
    used: np.ndarray = field(repr=False)
    growth: float

    def _test(self, stiffness: float) -> int:
        found = np.flatnonzero(np.isclose(self.stiffness, stiffness))
        if not len(found):
            raise ValueError(f"stiffness: one of those of the study, {self.stiffness.tolist()}, "
                             f"got {stiffness}")  # fmt: skip
        return int(found[0])

    def bias(self, width, stiffness: float = 0.0):
        """The mean of specimens of this ``width`` minus the toughness of a wide one."""
        amplitude = self.amplitude[self._test(stiffness)]
        return amplitude * np.asarray(width, dtype=float) ** -self.exponent

    def deviation(self, width, stiffness: float = 0.0):
        """The standard deviation of the toughness of a specimen of this ``width`` whose crack
        grows as far as in the study (:attr:`growth`)."""
        k, g = self.spread[self._test(stiffness)]
        return np.sqrt(k * np.asarray(width, dtype=float) ** -g)

    def error(self, width, stiffness: float = 0.0, specimens: int = 1):
        """The relative error of the mean of some ``specimens`` of this ``width``: the bias and
        twice the standard error."""
        chance = 2.0 * self.deviation(width, stiffness) / math.sqrt(specimens)
        return (np.abs(self.bias(width, stiffness)) + chance) / self.limit

    def size(self, error: float = 0.05, stiffness: float = 0.0, specimens: int = 1) -> float:
        """The width from which some ``specimens`` measure the toughness within this relative
        ``error``: the representative width of the plane."""
        if not error > 0:
            raise ValueError("size: a positive error")
        test = self._test(stiffness)
        if self.amplitude[test] == 0 and self.spread[test, 0] == 0:
            return 0.0
        low, high = 1e-6 * self.width.min(), 1e12 * self.width.max()
        for _ in range(200):  # (the error falls with the width)
            middle = math.sqrt(low * high)
            above = self.error(middle, stiffness, specimens) > error
            low, high = (middle, high) if above else (low, middle)
        return float(high)

    def specimens(self, width: float, error: float = 0.05, stiffness: float = 0.0) -> float:
        """The number of specimens of this ``width`` whose mean is within the relative ``error``
        (infinite where the bias alone is more)."""
        left = error * self.limit - abs(float(self.bias(width, stiffness)))
        if left <= 0:
            return math.inf
        return max(math.ceil((2.0 * float(self.deviation(width, stiffness)) / left) ** 2), 1)

    def unbiased(self) -> float | None:
        """The relative stiffness of the specimens without a size effect, between two of those of
        the study (on the logarithm of the stiffness; None if ``A(s)`` keeps its sign)."""
        order = np.argsort(self.stiffness)
        s, a = self.stiffness[order], self.amplitude[order]
        for i in range(len(s) - 1):
            if a[i] > 0 >= a[i + 1]:
                share = a[i] / (a[i] - a[i + 1])
                if s[i] <= 0 or math.isinf(s[i + 1]):
                    return float(s[i] + share * (s[i + 1] - s[i])) if s[i + 1] < math.inf else None
                return float(s[i] * (s[i + 1] / s[i]) ** share)
        return None

    def rows(self) -> list[dict]:
        """A row by width and stiffness: the measures and the law."""
        out = []
        for i, (width, count) in enumerate(zip(self.width, self.count, strict=True)):
            for j, s in enumerate(self.stiffness):
                out.append({
                    "width": float(width), "specimens": int(count), "stiffness": float(s),
                    "toughness": float(self.toughness[i, j]), "scatter": float(self.scatter[i, j]),
                    "law": float(self.limit + self.bias(width, s)), "used": bool(self.used[i]),
                })  # fmt: skip
        return out

    def to_dict(self) -> dict:
        return {
            "mean": float(self.mean),
            "limit": float(self.limit),
            "limit_error": float(self.limit_error),
            "exponent": float(self.exponent),
            "growth": float(self.growth),
            "stiffness": [float(s) for s in self.stiffness],
            "amplitude": [float(a) for a in self.amplitude],
            "spread": self.spread.tolist(),
            "sizes": self.rows(),
        }


def _counts(problems) -> list[int]:
    """The numbers of strips by default: 1, 2, 4... down to a width of 16 points."""
    points = min(p.shape[1] for p in problems)
    return [2**i for i in range(max(int(math.log2(points / 16.0)) + 1, 1))]


def _spread(width, count, scatter, tests, exponent: float) -> np.ndarray:
    """``(K, g)`` of the variance ``K W^-g`` for each test, ``g`` that of the theory (see the
    module): ``2 (1 - zeta)`` for a soft machine, ``2 (1 - zeta) - zeta`` for the others."""
    from morphogen.rve.scaling import fit_scaling_law

    out = np.zeros((len(tests), 2))
    for j, s in enumerate(tests):
        out[j, 1] = 2.0 * exponent if s == 0 else 3.0 * exponent - 1.0
        varied = scatter[:, j] > 0
        if varied.any():
            out[j, 0] = fit_scaling_law(width[varied], scatter[varied, j] ** 2, gamma=out[j, 1],
                                        weights=count[varied] - 1.0).K  # fmt: skip
    return out


def _law(width, count, toughness, scatter, tests, exponent: float) -> tuple:
    """The limit and the amplitudes ``A(s)`` of the size effect by least squares, weighted by the
    standard errors, without the narrowest specimens until the law holds (at 5 %, three widths at
    least): the limit, its standard error, the amplitudes, the law of the scatter and the widths
    used."""
    k = len(tests)
    scatter = np.where(scatter > 1e-6 * toughness, scatter, 0.0)  # (that of the steps: none)
    for first in range(len(width) - 2):
        w, n, values = width[first:], count[first:], toughness[first:]
        spread = _spread(w, n, scatter[first:], tests, exponent)
        error = np.sqrt(spread[:, 0] * w[:, None] ** -spread[:, 1] / n[:, None])
        weight = 1.0 / np.maximum(error, 1e-6 * np.where(values > 0, values, 1e-30))
        rows = np.zeros((len(w), k, 1 + k))
        rows[..., 0] = 1.0
        rows[:, np.arange(k), 1 + np.arange(k)] = w[:, None] ** -exponent
        a, b = (rows * weight[..., None]).reshape(-1, 1 + k), (values * weight).ravel()
        scale = np.linalg.norm(a, axis=0)
        x, *_ = np.linalg.lstsq(a / scale, b, rcond=None)
        gap, free = float(((a / scale @ x - b) ** 2).sum()), len(b) - len(x)
        if gap <= stats.chi2.ppf(0.95, free):
            break
    grown = max(gap / free, 1.0)
    limit_error = math.sqrt(np.linalg.pinv((a / scale).T @ (a / scale))[0, 0] * grown) / scale[0]
    return (float(x[0] / scale[0]), float(limit_error), x[1:] / scale[1:], spread,
            np.arange(len(width)) >= first)  # fmt: skip


def toughness_size(problems, counts=None, *, stiffness=(0.0, 1.0), step: float | None = None,
                   exponent: float = EXPONENT) -> ToughnessSize:  # fmt: skip
    """The toughness of specimens of several widths, and the width of one that measures that of a
    wide one (see the module).

    ``problems``: a :class:`~morphogen.fracture.front.CrackFrontProblem` or several, the planes of
    an image or draws of a model, all of the same size. Each is cut across the front into the
    numbers of strips ``counts`` (default 1, 2, 4... down to 16 pixels), which the crack crosses
    along the whole map. ``stiffness``: the relative ones ``G' W / <gamma>`` of the tests;
    ``step``: that of :meth:`~morphogen.fracture.front.CrackFrontProblem.solve`. Three widths of
    three specimens at least."""
    problems = [problems] if isinstance(problems, CrackFrontProblem) else list(problems)
    if not problems or len({(p.shape, p.spacing) for p in problems}) != 1:
        raise ValueError("toughness_size: planes of the same size")
    tests = np.atleast_1d(np.asarray(stiffness, dtype=float))
    if tests.ndim != 1 or not len(tests) or not np.all(tests >= 0):
        raise ValueError("toughness_size: non-negative relative stiffnesses")
    counts = _counts(problems) if counts is None else sorted({int(c) for c in counts})
    counts = [c for c in counts if c * len(problems) >= 3][::-1]
    if len(counts) < 3:
        raise ValueError("toughness_size: three widths of three specimens at least (more planes, "
                         "or wider ones)")  # fmt: skip
    mean = float(np.mean([p.mean for p in problems]))
    n, dz = problems[0].shape[1], problems[0].spacing[1]
    width = np.array([n // c * dz for c in counts])
    strips = [strip for c in counts for p in problems for strip in p.strips(c)]

    def measure(strip):
        return strip._measured(tests * mean / (strip.shape[1] * dz), step)

    done = _each(measure, strips)
    values, rising = np.array([row for row, *_ in done]), sum(not steady for _, steady, _ in done)
    if rising:
        log.warning("toughness_size: in %d of the %d specimens, the bridges left behind the front "
                    "are still more than those that break: their toughness is that reached so far "
                    "(%s)", rising, len(done), _longer(problems[0].periodic))  # fmt: skip
    number = np.array([c * len(problems) for c in counts])
    parts = np.split(values, np.cumsum(number)[:-1])
    toughness = np.array([part.mean(axis=0) for part in parts])
    scatter = np.array([part.std(axis=0, ddof=1) for part in parts])
    limit, limit_error, amplitude, spread, used = _law(width, number, toughness, scatter, tests,
                                                       exponent)  # fmt: skip
    growth = problems[0].shape[0] * problems[0].spacing[0]
    return ToughnessSize(width, number, tests, toughness, scatter, mean, limit, limit_error,
                         amplitude, float(exponent), spread, used, growth)  # fmt: skip
