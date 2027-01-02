"""Factorial designs: what a table of tests, or of computed properties, says of its factors
(theory notes, §474).

Forty-eight composites, of four architectures, three fillers and four fractions, three
specimens of each: which factor matters, does the effect of the filler depend on the fraction,
and is the difference between two designs more than the scatter of the specimens?

* :func:`factorial_anova` fits the means of the designs with every interaction of the factors and
  gives the analysis of variance (tests of type III, which hold for unequal numbers of
  specimens), the share of each term (partial η²), the means of any combination of the factors
  (:meth:`FactorialAnalysis.means`), the comparisons of the levels of one
  (:meth:`FactorialAnalysis.compare`) and the checks of the residuals
  (:meth:`FactorialAnalysis.checks`)::

      table = read_rows("tests.csv")       # columns architecture, filler, fraction, modulus
      found = factorial_anova(table, "modulus", ("architecture", "filler", "fraction"), log=True)
      print(found.report())
      for pair in found.compare("filler", within=("architecture", "fraction")):
          print(pair.report())

* :func:`scaling_law` fits ``y = a x^n`` on the logarithms (Gibson and Ashby's law of a cellular
  solid, the modulus of a composite over the fraction of its stiff phase), with the intervals of
  ``a`` and ``n``, and tells whether the exponents of several groups differ.

With ``log=True`` the factors multiply: the means are geometric and the comparisons are ratios.
``covariance="HC3"`` does without the assumption that all the designs scatter alike (MacKinnon
and White 1985)."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

__all__ = [
    "COVARIANCES",
    "Comparison",
    "FactorialAnalysis",
    "FactorialTerm",
    "MarginalMean",
    "ScalingLaw",
    "factorial_anova",
    "same_exponent",
    "scaling_law",
]

#: The estimates of the covariance of the coefficients: one variance for all the designs, or
#: one that holds whatever the variance of each (HC3)
COVARIANCES = ("classical", "HC3")


@dataclass(frozen=True)
class FactorialTerm:
    """A factor or an interaction in an analysis of variance: its degrees of freedom, the sum of
    squares that leaving it out alone would add to the residual one, the statistic ``f`` and
    its probability ``p`` if the term had no effect, ``adjusted`` for the number of tests
    (Bonferroni), and ``eta2``, its share of what it and the residual explain."""

    name: str
    df: int
    squares: float
    f: float
    p: float
    adjusted: float
    eta2: float

    def to_dict(self) -> dict:
        return {"term": self.name, "df": self.df, "squares": self.squares, "F": self.f,
                "p": self.p, "p_adjusted": self.adjusted, "eta2": self.eta2}  # fmt: skip


@dataclass(frozen=True)
class MarginalMean:
    """The mean of the designs of some ``levels``, the other factors averaged with equal weights
    (geometric with logarithms), and its confidence interval."""

    levels: dict
    mean: float
    low: float
    high: float


@dataclass(frozen=True)
class Comparison:
    """Two levels of a factor, ``within`` fixed levels of others: the ``effect`` of the ``second``
    over the ``first``, a difference — or a ratio with logarithms — with its simultaneous
    interval, ``p`` and its value ``adjusted`` for the number of comparisons."""

    factor: str
    first: object
    second: object
    within: dict
    effect: float
    low: float
    high: float
    p: float
    adjusted: float
    ratio: bool

    def report(self) -> str:
        place = ", ".join(f"{k} {v}" for k, v in self.within.items())
        said = (f"{100 * (self.effect - 1):+.1f} % [{100 * (self.low - 1):+.1f}, "
                f"{100 * (self.high - 1):+.1f}]" if self.ratio
                else f"{self.effect:+.4g} [{self.low:+.4g}, {self.high:+.4g}]")  # fmt: skip
        return (f"{place + ': ' if place else ''}{self.second} against {self.first} "
                f"{said}, p = {self.adjusted:.2g}")  # fmt: skip


@dataclass
class FactorialAnalysis:
    """The analysis of variance of a factorial design (:func:`factorial_anova`)."""

    #: The levels of each factor, in the order of their first appearance (numbers: sorted)
    factors: dict[str, tuple]
    #: The terms: the factors, then their interactions
    terms: tuple[FactorialTerm, ...]
    #: The residual degrees of freedom, and the residual variance
    residual_df: int
    variance: float
    #: The response fitted (the logarithms of the values with ``log``), and its residuals
    response: np.ndarray
    residuals: np.ndarray
    #: Whether the response is the logarithm of the values
    log: bool
    covariance: str
    confidence: float
    _codes: np.ndarray = field(repr=False, default=None)
    _basis: tuple = field(repr=False, default=None)
    _coefficients: np.ndarray = field(repr=False, default=None)
    _spread: np.ndarray = field(repr=False, default=None)
    _leverage: np.ndarray = field(repr=False, default=None)

    def term(self, name: str) -> FactorialTerm:
        """A term by its name: a factor, or an interaction ``"a:b"`` in any order."""
        wanted = frozenset(name.split(":"))
        for term in self.terms:
            if frozenset(term.name.split(":")) == wanted:
                return term
        raise KeyError(f"no term {name!r} in {[t.name for t in self.terms]}")

    @property
    def r2(self) -> float:
        """The share of the variance of the response that the factors explain."""
        total = float(np.sum((self.response - self.response.mean()) ** 2))
        return 1.0 - float(np.sum(self.residuals**2)) / total if total > 0 else math.nan

    def _row(self, levels: dict) -> np.ndarray:
        """The coefficients of the mean of the designs of ``levels``, the others averaged."""
        unknown = set(levels) - set(self.factors)
        if unknown:
            raise ValueError(f"no factor {sorted(unknown)}; the factors are {list(self.factors)}")
        parts = []
        for name, values in self.factors.items():
            contrast = _contrasts(len(values))
            if name in levels:
                if levels[name] not in values:
                    raise ValueError(f"no level {levels[name]!r} of {name}: {list(values)}")
                parts.append(contrast[values.index(levels[name])])
            else:
                parts.append(np.zeros(len(values) - 1))  # (the mean of sum-to-zero contrasts)
        return np.concatenate([_product([parts[i][None] for i in term])[0] if term else [1.0]
                               for term in self._basis])  # fmt: skip

    def _back(self, value: float) -> float:
        return math.exp(value) if self.log else float(value)

    def means(self, factors) -> list[MarginalMean]:
        """The marginal means of each combination of the levels of ``factors`` (a name, or
        several): the mean of the designs, whatever their numbers of specimens."""
        names = (factors,) if isinstance(factors, str) else tuple(factors)
        t = stats.t.ppf(0.5 + 0.5 * self.confidence, self.residual_df)
        out = []
        for values in itertools.product(*(self.factors.get(n, ()) for n in names)):
            levels = dict(zip(names, values, strict=True))
            row = self._row(levels)
            mean = float(row @ self._coefficients)
            half = t * math.sqrt(float(row @ self._spread @ row))
            out.append(MarginalMean(levels, *map(self._back, (mean, mean - half, mean + half))))
        return out

    def compare(self, factor: str, within=(), *, tests: int | None = None) -> list[Comparison]:
        """Every pair of levels of a ``factor``, for each combination of the levels of the
        factors ``within``, the others averaged. The probabilities and the intervals hold for
        all the comparisons together (Bonferroni): as many as are returned, or ``tests``
        where they belong to a larger family (several properties)."""
        names = (within,) if isinstance(within, str) else tuple(within)
        if factor not in self.factors or factor in names:
            raise ValueError(f"compare: a factor of {list(self.factors)}, not one of 'within'")
        levels = itertools.product(*(self.factors.get(n, ()) for n in names))
        places = [dict(zip(names, v, strict=True)) for v in levels]
        pairs = list(itertools.combinations(self.factors[factor], 2))
        number = tests or len(places) * len(pairs)
        t = stats.t.ppf(1.0 - 0.5 * (1.0 - self.confidence) / number, self.residual_df)
        out = []
        for place in places:
            for first, second in pairs:
                row = self._row({**place, factor: second}) - self._row({**place, factor: first})
                effect = float(row @ self._coefficients)
                error = math.sqrt(float(row @ self._spread @ row))
                p = 2.0 * float(stats.t.sf(abs(effect) / error, self.residual_df)) if error else 0.0
                low, high = effect - t * error, effect + t * error
                out.append(Comparison(factor, first, second, place, self._back(effect),
                                      self._back(low), self._back(high), p,
                                      min(1.0, number * p), self.log))  # fmt: skip
        return out

    def checks(self) -> dict[str, float]:
        """What the tests assume of the residuals: ``normality``, the probability of Shapiro and
        Wilk for standardized residuals; ``equal_variances``, that of Brown and Forsythe for the
        designs; ``largest_residual`` (externally studentized) and ``cook``, the largest
        influence of one specimen (Cook's distance), and the ``specimen`` that has it."""
        h, e = self._leverage, self.residuals
        n, p = len(e), len(self._coefficients)
        standard = e / np.sqrt(self.variance * (1.0 - h))
        studentized = standard * np.sqrt((n - p - 1) / np.maximum(n - p - standard**2, 1e-300))
        cook = standard**2 * h / ((1.0 - h) * p)
        _, design = np.unique(self._codes, axis=0, return_inverse=True)
        groups = [self.response[design.ravel() == k] for k in range(design.max() + 1)]
        groups = [g for g in groups if len(g) > 1]
        equal = float(stats.levene(*groups, center="median").pvalue) if len(groups) > 1 else 1.0
        return {
            "normality": float(stats.shapiro(standard).pvalue),
            "equal_variances": equal,
            "largest_residual": float(np.abs(studentized).max()),
            "cook": float(cook.max()),
            "specimen": int(np.argmax(cook)),
        }

    def rows(self) -> list[dict]:
        return [t.to_dict() for t in self.terms]

    def report(self) -> str:
        """The table of the analysis, as text."""
        width = max(len(t.name) for t in self.terms) + 2
        lines = [f"{'term':<{width}}{'df':>4}{'F':>12}{'p (adjusted)':>15}{'partial eta2':>14}"]
        lines += [f"{t.name:<{width}}{t.df:>4}{t.f:>12.4g}{t.adjusted:>15.2g}{t.eta2:>14.3f}"
                  for t in self.terms]  # fmt: skip
        checks = self.checks()
        lines.append(f"{self.residual_df} residual degrees of freedom, R2 {self.r2:.4f}"
                     f"{', on the logarithms' if self.log else ''}; residuals: normal "
                     f"p = {checks['normality']:.2g}, equal variances "
                     f"p = {checks['equal_variances']:.2g}")  # fmt: skip
        return "\n".join(lines)


def _contrasts(n: int) -> np.ndarray:
    """The sum-to-zero contrasts of ``n`` levels: the last is minus the sum of the others."""
    return np.vstack([np.eye(n - 1), -np.ones(n - 1)])


def _product(parts: list[np.ndarray]) -> np.ndarray:
    """The products of the columns of several matrices, row by row."""
    out = parts[0]
    for part in parts[1:]:
        out = (out[:, :, None] * part[:, None, :]).reshape(len(out), -1)
    return out


def _columns(data, names) -> dict[str, list]:
    """The columns ``names`` of a table: a mapping of columns, or a list of rows."""
    try:
        if isinstance(data, dict):
            out = {n: list(data[n]) for n in names}
        else:
            out = {n: [row[n] for row in data] for n in names}
    except KeyError as exc:
        raise ValueError(f"no column {exc} in the table") from None
    if len({len(v) for v in out.values()}) != 1 or not out[names[0]]:
        raise ValueError("the columns of the table have as many values, one at least")
    return out


def _levels(values) -> tuple:
    found = tuple(dict.fromkeys(values))
    numbers = all(isinstance(v, (int, float, np.integer, np.floating)) for v in found)
    return tuple(sorted(found)) if numbers else found


def _values(values, log: bool, name: str) -> np.ndarray:
    y = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(y)):
        raise ValueError(f"{name}: finite values")
    if log and not np.all(y > 0.0):
        raise ValueError(f"{name}: positive values, for their logarithms")
    return np.log(y) if log else y


def factorial_anova(
    data,
    response: str,
    factors,
    *,
    log: bool = False,
    interactions: int | None = None,
    covariance: str = "classical",
    tests: int | None = None,
    confidence: float = 0.95,
) -> FactorialAnalysis:
    """The analysis of variance of the ``response`` over fixed ``factors``.

    ``data``: the table, as a list of rows (:func:`~morphogen.pipeline.read_rows`) or a mapping of
    columns; ``factors``: the names of its columns whose values are levels, of every
    combination of which there is one specimen at least. ``log``: on the logarithms, where the
    factors multiply and the scatter grows with the value. ``interactions``: their largest
    order (by default, all); with one specimen per design, leave the last out, which then
    measures the scatter. ``covariance``: one of :data:`COVARIANCES`. ``tests``: the number of
    tests for the adjustment (the terms of the table by default; more where several properties
    are tested together)."""
    names = (factors,) if isinstance(factors, str) else tuple(factors)
    if covariance not in COVARIANCES:
        raise ValueError(f"covariance: one of {COVARIANCES}, got {covariance!r}")
    if not names or len(set(names)) != len(names) or response in names:
        raise ValueError("factors: the names of columns, each once, without the response")
    table = _columns(data, (response, *names))
    y = _values(table[response], log, response)
    levels = {n: _levels(table[n]) for n in names}
    single = [n for n, v in levels.items() if len(v) < 2]
    if single:
        raise ValueError(f"factors: two levels at least, {single} has one")
    codes = np.array([[levels[n].index(v) for v in table[n]] for n in names]).T
    largest = len(names) if interactions is None else int(interactions)
    if not 1 <= largest <= len(names):
        raise ValueError(f"interactions: from 1 (none) to {len(names)}, got {interactions}")
    # the columns of each term: products of the contrasts of its factors
    each = [_contrasts(len(levels[n]))[codes[:, i]] for i, n in enumerate(names)]
    basis = [()] + [c for k in range(1, largest + 1)
                    for c in itertools.combinations(range(len(names)), k)]  # fmt: skip
    blocks = [np.ones((len(y), 1)), *(_product([each[i] for i in term]) for term in basis[1:])]
    x = np.concatenate(blocks, axis=1)
    n, p = x.shape
    q, r = np.linalg.qr(x) if n >= p else (None, None)
    diagonal = np.abs(np.diag(r)) if r is not None else np.zeros(1)
    if diagonal.min() < 1e-10 * max(diagonal.max(), 1.0):
        empty = math.prod(len(v) for v in levels.values()) - len(np.unique(codes, axis=0))
        raise ValueError(f"factorial_anova: {empty} designs without a specimen; leave out their "
                         "interactions (interactions=) or levels")  # fmt: skip
    if n == p:
        raise ValueError("factorial_anova: one specimen per design measures no scatter; leave out "
                         f"the last interaction (interactions={largest - 1})")  # fmt: skip
    b = np.linalg.solve(r, q.T @ y)
    residuals = y - x @ b
    df = n - p
    squares = float(residuals @ residuals)
    variance = squares / df
    inverse = np.linalg.inv(r)
    bread = inverse @ inverse.T
    leverage = np.sum(q * q, axis=1)
    spread = variance * bread
    if covariance == "HC3":
        if np.any(leverage > 1.0 - 1e-10):
            raise ValueError("HC3: two specimens at least of each design")
        weighted = x * (residuals / (1.0 - leverage))[:, None]
        spread = bread @ (weighted.T @ weighted) @ bread
    terms, start = [], 1
    number = tests or len(basis) - 1
    for term, block in zip(basis[1:], blocks[1:], strict=True):
        size = block.shape[1]
        mine = slice(start, start + size)
        start += size
        f = float(b[mine] @ np.linalg.solve(spread[mine, mine], b[mine])) / size
        alone = float(b[mine] @ np.linalg.solve(bread[mine, mine], b[mine]))
        probability = float(stats.f.sf(f, size, df))
        terms.append(FactorialTerm(":".join(names[i] for i in term), size, alone, f, probability,
                                   min(1.0, number * probability),
                                   alone / (alone + squares)))  # fmt: skip
    return FactorialAnalysis(
        levels, tuple(terms), df, variance, y, residuals, bool(log), covariance, float(confidence),
        codes, tuple(basis), b, spread, leverage,
    )  # fmt: skip


@dataclass(frozen=True)
class ScalingLaw:
    """A power law ``y = amplitude x^exponent`` fitted on the logarithms: its confidence
    intervals, its ``r2`` and the standard error of the exponent, on ``number`` points."""

    amplitude: float
    exponent: float
    amplitude_interval: tuple[float, float]
    exponent_interval: tuple[float, float]
    r2: float
    error: float
    number: int

    def __call__(self, x):
        return self.amplitude * np.asarray(x, dtype=float) ** self.exponent

    def to_dict(self) -> dict:
        return {"amplitude": self.amplitude, "exponent": self.exponent,
                "exponent_low": self.exponent_interval[0],
                "exponent_high": self.exponent_interval[1], "r2": self.r2,
                "number": self.number}  # fmt: skip

    def report(self) -> str:
        low, high = self.exponent_interval
        return (f"y = {self.amplitude:.4g} x^{self.exponent:.3f} [{low:.3f}, {high:.3f}], "
                f"R2 {self.r2:.4f}, {self.number} points")  # fmt: skip


def scaling_law(x, y, *, confidence: float = 0.95) -> ScalingLaw:
    """Fit ``y = a x^n`` by least squares on the logarithms: ``x`` the relative density of a
    lattice and ``y`` its modulus over that of its solid (Gibson & Ashby), or the fraction of
    the stiff phase of a composite and its modulus."""
    u, v = _values(x, True, "x"), _values(y, True, "y")
    if u.shape != v.shape or u.ndim != 1 or len(u) < 3 or np.ptp(u) == 0.0:
        raise ValueError("scaling_law: as many x as y, three points at least, of several x")
    fit = stats.linregress(u, v)
    t = stats.t.ppf(0.5 + 0.5 * confidence, len(u) - 2)
    n, a = float(fit.slope), float(fit.intercept)
    dn, da = t * float(fit.stderr), t * float(fit.intercept_stderr)
    return ScalingLaw(math.exp(a), n, (math.exp(a - da), math.exp(a + da)), (n - dn, n + dn),
                      float(fit.rvalue**2), float(fit.stderr), len(u))  # fmt: skip


def same_exponent(groups: dict[str, tuple]) -> dict[str, float]:
    """Whether power laws of their own amplitudes share one exponent: the analysis of covariance
    of ``groups`` (name -> ``(x, y)``). Returns the ``common`` exponent, the statistic ``F`` of
    the separate exponents against it and its probability ``p`` if they were one."""
    if len(groups) < 2:
        raise ValueError("same_exponent: two groups at least")
    sxx = sxy = separate = 0.0
    number, residual = 0, 0.0
    for name, (x, y) in groups.items():
        u, v = _values(x, True, name), _values(y, True, name)
        if u.shape != v.shape or len(u) < 2 or np.ptp(u) == 0.0:
            raise ValueError(f"same_exponent: {name}: as many x as y, of several x")
        u, v = u - u.mean(), v - v.mean()
        a, b = float(u @ u), float(u @ v)
        sxx, sxy, number = sxx + a, sxy + b, number + len(u)
        separate += b * b / a
        residual += float(v @ v) - b * b / a
    k = len(groups)
    df = number - 2 * k
    if df < 1:
        raise ValueError("same_exponent: more points than two per group")
    f = (separate - sxy**2 / sxx) / (k - 1) / (residual / df) if residual > 0 else math.inf
    return {"common": sxy / sxx, "F": f, "p": float(stats.f.sf(f, k - 1, df))}
