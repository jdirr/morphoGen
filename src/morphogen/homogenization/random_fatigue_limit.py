"""The fatigue limit as a random variable: the random fatigue-limit model of Pascual and Meeker
(1999), fitted to fatigue tests whose run-outs are kept (:func:`fit_random_limit`), and the
estimate of the strength at a life from a staircase of tests (:func:`staircase`; Dixon and
Mood 1948).

Basquin's line (:mod:`morphogen.homogenization.sn_curves`) has one scatter of ``log N`` at all
stresses and no knee. Tests that go on to 10⁷ or 10⁸ cycles bend towards a level below which
specimens do not fail, and their lives scatter the more as the stress nears it. Both follow if
each specimen has a fatigue limit ``γ`` of its own (:class:`RandomLimit`)::

    ln N = β0 + β1 ln(S - γ) + e,    S > γ;    N infinite for S <= γ,

``β1 < 0``, ``e`` of scale ``σ`` and ``γ`` drawn for each specimen, independent of ``e``.
Logarithms are natural, as in the paper: with ``γ = 0`` the line is Basquin's, of slope
``m = -β1``, ``log10 C = β0 / ln 10`` and scatter ``s = σ / ln 10`` of ``log10 N``.

*The laws.* ``γ`` follows a Weibull law (``ln γ`` a law of the smallest extreme value, the
``sev`` of the paper), a lognormal one (``ln γ`` normal) or a normal one: its ``limit`` is
the scale ``η`` of the first (exceeded by a share ``1/e``), the median or the mean of the
others, its ``spread`` the inverse ``1/k`` of the Weibull modulus, the standard deviation of
``ln γ``, or that of ``γ`` itself. Two degenerate laws are nested in them: ``"constant"``
(``γ`` the same for all, the curve of Stromeyer 1914) and ``"none"`` (``γ = 0``, Basquin's
line). ``e`` is normal (``N`` lognormal at a given ``γ``) or of the smallest extreme value
(``N`` Weibull).

*The likelihood.* A failure enters by the density of ``w = ln N`` at its stress, a run-out by
the probability that the life exceeds it, both averaged over the unknown limit of the
specimen, ``v = ln γ`` (or ``γ`` for the normal law)::

    f(w; S) = ∫ φ_e((w - β0 - β1 ln(S - γ)) / σ) / σ  φ_γ((v - v0) / τ) / τ dv,
    P(ln N > w; S) = P(γ >= S) + ∫ [1 - Φ_e(...)] φ_γ(...) / τ dv,        γ < S.

The integrand is the product of two peaks whose widths may differ by orders of magnitude
(``σ → 0`` or ``τ → 0`` are estimates that data do give): it is integrated by Gauss's rule
between knots set at fixed quantiles of both.

*Strengths.* The stress that a specimen survives for ``N`` cycles is ``X = γ + exp((ln N - β0
- e) / β1)``, the sum of two independent variables: its mean and standard deviation are closed
forms (:meth:`RandomLimit.strength_moments`), its quantiles roots of the survival above
(:meth:`RandomLimit.strength`). As ``N`` grows, ``X`` tends to ``γ``.

*The size of the specimen.* If a specimen is a chain of independent elements, each with its own
``γ`` and ``e``, and lasts as long as its weakest one (Weibull 1939), a specimen of ``size``
``r`` times that of the tests survives with the probability of the tests to the power ``r``:
the argument ``size`` of the methods. A Weibull law of the limits keeps its modulus and has its
scale multiplied by ``r^(-1/k)``.

*Uncertainty.* The interval of a strength (:meth:`RandomLimitFit.strength_interval`) is that of
the profile of the likelihood: the values whose best fit, the other parameters free, has a
``-2 ln`` ratio to the maximum under the quantile of ``χ²`` on one degree of freedom, as
Pascual and Meeker take theirs. It holds the uncertainty of all the parameters and need not be
symmetrical; it is an asymptotic interval, and eight tests are not many.

*The staircase* (:func:`staircase`). Tests stopped at one life, each a step ``d`` below the
last if it failed and above if it did not. With ``n_i`` the numbers of the less frequent event
at its levels ``S0 + i d``, ``F = Σ n_i``, ``A = Σ i n_i``, ``B = Σ i² n_i``, Dixon and Mood
(1948) estimate the normal law of the strength by::

    mean = S0 + d (A / F ± 1/2)        (+ for run-outs, - for failures),
    deviation = 1.62 d ((F B - A²) / F² + 0.029),

the second where ``(F B - A²) / F² > 0.3``; below it, 0.53 ``d`` is the usual convention, and
no estimate. The standard error of the mean is that of the information that the tests carry
on it at this deviation, ``s / sqrt(Σ φ(z)² / (Φ(z) (1 - Φ(z))))``, a sum over the tests.

Typical use, on tests stopped at 10⁸ cycles::

    import numpy as np
    from morphogen.homogenization.random_fatigue_limit import RandomLimit, fit_random_limit

    truth = RandomLimit(20.0, -1.7, 0.3, limit=90.0, spread=0.06)  # Weibull, modulus 16.7
    stress = np.repeat([90.0, 100.0, 110.0, 130.0, 160.0], 8)
    cycles, runout = truth.sample(stress, stop=1e8, seed=1)
    fit = fit_random_limit(stress, cycles, runout)
    fit.strength(1e8), fit.strength_interval(1e8)  # the median at 10⁸ cycles: 90.6 in truth
    fit.model.strength_moments(1e8)  # its mean and its scatter over the specimens

References: Pascual & Meeker (1999), Stromeyer (1914), Weibull (1939), Dixon & Mood (1948);
see docs/theory.md, §389.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, special, stats

from morphogen.homogenization.sn_curves import _positive, _tests

#: The laws of the fatigue limit
LIMIT_LAWS = ("weibull", "lognormal", "normal", "constant", "none")
#: The laws of the life at a given fatigue limit
LIFE_LAWS = ("lognormal", "weibull")
#: The least scatter of ``ln N`` and relative spread of the limits that a fit gives: an
#: estimate at one of them is a zero
FLOOR = 1.0e-3

# -- standard laws and their knots ---------------------------------------------------------------

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(8)
_HALF = np.array([0.0, 0.8, 1.6, 2.5, 3.5, 5.0, 7.0, 10.0, 15.0, 24.0, 38.0])
#: Knots in the units of the standard laws: the normal, and the smallest extreme value, whose
#: lower tail is exponential
_KNOTS = {
    "normal": np.concatenate([-_HALF[:0:-1], _HALF]),
    "sev": np.array([-100, -60, -36, -24, -16, -11, -7.5, -5, -3.5, -2.5, -1.5, -0.75, 0, 0.5, 1,
                     1.5, 2, 2.5, 3, 3.7, 6.6]),
}  # fmt: skip
#: Knots below the end of the integral at the applied stress, in units of the spread
_NEAR = np.array([0.4, 1.0, 2.0, 3.5, 5.5, 8.0, 12.0, 18.0, 27.0, 40.0])
_KIND = {"weibull": "sev", "lognormal": "normal", "normal": "normal"}


def _log_density(kind: str, u: np.ndarray) -> np.ndarray:
    if kind == "sev":
        return u - np.exp(np.minimum(u, 700.0))
    return -0.5 * u * u - 0.5 * math.log(2.0 * math.pi)


def _survival(kind: str, u: np.ndarray) -> np.ndarray:
    if kind == "sev":
        return np.exp(-np.exp(np.minimum(u, 700.0)))
    return special.ndtr(-u)


def _log_survival(kind: str, u: np.ndarray) -> np.ndarray:
    return -np.exp(np.minimum(u, 700.0)) if kind == "sev" else special.log_ndtr(-u)


def _sizes(size, count: int, name: str) -> np.ndarray:
    out = np.asarray(size, dtype=float)
    if out.ndim > 1 or (out.ndim == 1 and out.size != count) or not np.all(out > 0):
        raise ValueError(f"{name}: a positive size, or one per test")
    return np.broadcast_to(out, (count,))


# -- the model -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class RandomLimit:
    """The random fatigue-limit model (see the module): ``ln N = intercept + slope ln(S - γ)
    + e``, ``slope`` negative, ``e`` of the scale ``scatter`` (its standard deviation for a
    normal ``e``), the fatigue limit ``γ`` of its law ``limit_law`` (:data:`LIMIT_LAWS`: its
    scale, median or mean ``limit``, in the unit of the stresses, and its ``spread``), and
    ``life_law`` that of the life at a given ``γ`` (:data:`LIFE_LAWS`)."""

    intercept: float
    slope: float
    scatter: float
    limit: float = 0.0
    spread: float = 0.0
    limit_law: str = "weibull"
    life_law: str = "lognormal"

    def __post_init__(self) -> None:
        if self.limit_law not in LIMIT_LAWS:
            raise ValueError(f"RandomLimit: a law among {LIMIT_LAWS}, not {self.limit_law!r}")
        if self.life_law not in LIFE_LAWS:
            raise ValueError(f"RandomLimit: a law among {LIFE_LAWS}, not {self.life_law!r}")
        if not math.isfinite(self.intercept) or not (math.isfinite(self.slope) and self.slope < 0):
            raise ValueError("RandomLimit: a finite intercept and a negative slope")
        _positive("RandomLimit", scatter=self.scatter)
        if self.limit_law == "none":
            if self.limit != 0 or self.spread != 0:
                raise ValueError("RandomLimit: no limit nor spread for the law 'none'")
            return
        _positive("RandomLimit", limit=self.limit)
        if self.limit_law == "constant":
            if self.spread != 0:
                raise ValueError("RandomLimit: no spread for a constant limit")
        else:
            _positive("RandomLimit", spread=self.spread)

    @property
    def modulus(self) -> float:
        """The Weibull modulus of the fatigue limits (infinite for one limit for all, NaN for
        the other laws)."""
        if self.limit_law in ("constant", "none"):
            return math.inf
        return 1.0 / self.spread if self.limit_law == "weibull" else math.nan

    # -- the averages over the fatigue limit

    def _averaged(self, w: np.ndarray, s: np.ndarray, density: bool) -> np.ndarray:
        """The logarithm of the density of ``ln N`` at ``w`` (``density``) or of the
        probability that it exceeds ``w``, at the stresses ``s`` (arrays of one length)."""
        life = "sev" if self.life_law == "weibull" else "normal"
        scale = self.scatter
        if self.limit_law in ("constant", "none"):
            above = s > self.limit
            z = np.zeros_like(w)
            z[above] = (
                w[above] - self.intercept - self.slope * np.log(s[above] - self.limit)
            ) / scale
            if density:
                return np.where(above, _log_density(life, z) - math.log(scale), -np.inf)
            return np.where(above, _log_survival(life, z), 0.0)
        kind = _KIND[self.limit_law]
        logs = self.limit_law != "normal"
        centre = math.log(self.limit) if logs else self.limit
        end = np.log(s) if logs else s
        tau = self.spread
        ends = centre + tau * _KNOTS[kind]
        low = ends[0]
        high = np.minimum(end, ends[-1])
        # the limits at the knots of the law of the life
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            excess = np.exp((w[:, None] - self.intercept - scale * _KNOTS[life]) / self.slope)
            peaks = s[:, None] - excess
            if logs:
                peaks = np.log(np.maximum(peaks, 0.0))
        knots = np.concatenate(
            [np.broadcast_to(ends, (w.size, ends.size)), peaks, high[:, None] - tau * _NEAR,
             high[:, None]], axis=1)  # fmt: skip
        knots = np.sort(np.clip(knots, low, np.maximum(high, low)[:, None]), axis=1)

        def exponent(v, row):
            """The logarithm of the product of the two laws at the limits ``v``."""
            with np.errstate(divide="ignore", invalid="ignore"):
                gap = -s[row] * np.expm1(v - end[row]) if logs else s[row] - v
                z = (w[row] - self.intercept - self.slope * np.log(np.maximum(gap, 0.0))) / scale
            of_life = _log_density(life, z) if density else _log_survival(life, z)
            return _log_density(kind, (v - centre) / tau) + of_life

        # only the panels that count: the others are under exp(-50) of the largest value
        rows = np.arange(w.size)[:, None]
        at = exponent(knots, rows)
        base = at.max(axis=1)
        half = 0.5 * np.diff(knots, axis=1)
        keep = (half > 0) & (np.maximum(at[:, 1:], at[:, :-1]) > base[:, None] - 50.0)
        row = np.nonzero(keep)[0]
        half, middle = half[keep], 0.5 * (knots[:, 1:] + knots[:, :-1])[keep]
        inside = exponent(middle[:, None] + half[:, None] * _NODES, row[:, None])
        np.maximum.at(base, row, inside.max(axis=1))
        base = np.where(np.isfinite(base), base, 0.0)
        panels = half * (np.exp(inside - base[row, None]) @ _WEIGHTS)
        total = np.bincount(row, panels, minlength=w.size) / tau
        with np.errstate(divide="ignore"):
            out = base + np.log(total)
        if density:
            return out - math.log(scale)
        with np.errstate(divide="ignore"):
            return np.minimum(np.logaddexp(out, _log_survival(kind, (end - centre) / tau)), 0.0)

    def survival(self, cycles, stress, *, size: float = 1.0):
        """The share of the specimens that outlast ``cycles`` at ``stress`` (numbers or arrays
        that broadcast), of a ``size`` relative to that of the tests."""
        _positive("RandomLimit.survival", size=size)
        n, s = np.broadcast_arrays(np.asarray(cycles, float), np.asarray(stress, float))
        if np.any(~(n > 0)) or np.any(~(s > 0)):
            raise ValueError("RandomLimit.survival: positive cycles and stresses")
        out = np.exp(size * self._averaged(np.log(n).ravel(), s.ravel(), False))
        return float(out[0]) if n.ndim == 0 else out.reshape(n.shape)

    def log_likelihood(self, stress, cycles, runout=None, *, size=1.0) -> float:
        """The logarithm of the likelihood of tests (the density of ``ln N`` for the failures,
        the probability of a longer life for those stopped, ``runout``), whose specimens have a
        ``size`` relative to that of the specimens of the model (one, or one per test)."""
        s, n, censored = _tests(stress, cycles, runout, "RandomLimit.log_likelihood")
        sizes = _sizes(size, s.size, "RandomLimit.log_likelihood")
        return float(np.sum(self._terms(s, np.log(n), censored, sizes)))

    def _terms(self, s, w, censored, size: np.ndarray) -> np.ndarray:
        out = np.empty(s.size)
        failed = ~censored
        if failed.any():
            out[failed] = self._averaged(w[failed], s[failed], True)
        other = failed & (size != 1.0)
        if other.any():
            links = size[other]
            out[other] += np.log(links) + (links - 1.0) * self._averaged(w[other], s[other], False)
        if censored.any():
            out[censored] = size[censored] * self._averaged(w[censored], s[censored], False)
        return out

    # -- lives and strengths

    def limit_quantile(self, survival: float = 0.5) -> float:
        """The fatigue limit that a share ``survival`` of the specimens exceed."""
        if not 0.0 < survival < 1.0:
            raise ValueError(f"RandomLimit: a survival between 0 and 1, got {survival!r}")
        if self.limit_law == "weibull":
            return self.limit * (-math.log(survival)) ** self.spread
        z = -special.ndtri(survival)
        if self.limit_law == "lognormal":
            return self.limit * math.exp(self.spread * z)
        return self.limit + self.spread * z

    def _log_life(self, stress: float, log_survival: float, near: float | None = None) -> float:
        """The ``w = ln N`` that the share ``exp(log_survival)`` outlasts at ``stress``, sought
        by Newton's method from ``near`` if given, between brackets otherwise."""
        s = np.array([float(stress)])
        if self._log_unbroken(stress) >= log_survival:
            return math.inf

        def excess(w: float) -> float:
            return float(self._averaged(np.array([w]), s, False)[0]) - log_survival

        if near is not None:
            at, gap = near, 2.0 + 8.0 * self.scatter
            for _ in range(8):
                here = np.array([at])
                value = float(self._averaged(here, s, False)[0])
                step = (value - log_survival) * math.exp(
                    min(value - float(self._averaged(here, s, True)[0]), 50.0)
                )
                if not abs(step) < gap:
                    break
                at, gap = at + step, 0.7 * abs(step)
                if abs(step) < 1e-9 and abs(value - log_survival) < 1e-6 * abs(log_survival):
                    return at
        low = self.intercept + self.slope * math.log(stress) - 4.0 * self.scatter
        width = 1.0 + 8.0 * self.scatter
        while excess(low) < 0:
            low -= width
            width *= 2.0
        high, width = low + 1.0, 1.0
        while excess(high) > 0:
            high += width
            width *= 2.0
            if width > 1e300:
                return math.inf
        return float(optimize.brentq(excess, low, high, xtol=1e-11, rtol=1e-14))

    def _log_unbroken(self, stress: float) -> float:
        """The logarithm of the share of the specimens whose limit is over ``stress``."""
        if self.limit_law in ("constant", "none"):
            return 0.0 if stress <= self.limit else -math.inf
        logs = self.limit_law != "normal"
        x = (math.log(stress / self.limit) if logs else stress - self.limit) / self.spread
        return float(_log_survival(_KIND[self.limit_law], np.array(x)))

    def life(self, stress: float, survival: float = 0.5, *, size: float = 1.0) -> float:
        """The life that a share ``survival`` of the specimens outlast at ``stress``: infinite
        where as many have their fatigue limit over it."""
        _positive("RandomLimit.life", stress=stress, size=size)
        if not 0.0 < survival < 1.0:
            raise ValueError(f"RandomLimit: a survival between 0 and 1, got {survival!r}")
        w = self._log_life(stress, math.log(survival) / size)
        return math.exp(w) if w < 700 else math.inf

    def strength(self, cycles: float, survival: float = 0.5, *, size: float = 1.0) -> float:
        """The stress that a share ``survival`` of the specimens survive for ``cycles``, of a
        ``size`` relative to that of the tests (the weakest link)."""
        _positive("RandomLimit.strength", cycles=cycles, size=size)
        if not 0.0 < survival < 1.0:
            raise ValueError(f"RandomLimit: a survival between 0 and 1, got {survival!r}")
        w = np.array([math.log(cycles)])
        target = math.log(survival) / size

        def excess(log_stress: float) -> float:
            return float(self._averaged(w, np.array([math.exp(log_stress)]), False)[0]) - target

        start = math.log(self.limit + math.exp((float(w[0]) - self.intercept) / self.slope))
        low, high, width = start - 0.1, start + 0.1, 0.1
        while excess(low) < 0:
            low -= width
            width *= 2.0
        width = 0.1
        while excess(high) > 0:
            high += width
            width *= 2.0
        return math.exp(float(optimize.brentq(excess, low, high, xtol=1e-12, rtol=1e-14)))

    def strength_moments(self, cycles: float) -> tuple[float, float]:
        """The mean and the standard deviation, over the specimens, of the stress that they
        survive for ``cycles``."""
        _positive("RandomLimit.strength_moments", cycles=cycles)
        base = math.exp((math.log(cycles) - self.intercept) / self.slope)
        k = -self.scatter / self.slope
        if self.life_law == "weibull":
            first, second = special.gamma(1 + k), special.gamma(1 + 2 * k)
        else:
            first, second = math.exp(0.5 * k * k), math.exp(2.0 * k * k)
        mean = base * first
        variance = base**2 * (second - first**2)
        if self.limit_law == "weibull":
            g1, g2 = special.gamma(1 + self.spread), special.gamma(1 + 2 * self.spread)
            mean += self.limit * g1
            variance += self.limit**2 * (g2 - g1**2)
        elif self.limit_law == "lognormal":
            mean += self.limit * math.exp(0.5 * self.spread**2)
            variance += self.limit**2 * math.exp(self.spread**2) * math.expm1(self.spread**2)
        else:
            mean += self.limit
            variance += self.spread**2
        return float(mean), float(math.sqrt(max(variance, 0.0)))

    def sample(self, stress, *, stop: float | None = None, size: int = 1, seed: int = 0):
        """Lives drawn at each ``stress``, tests stopped at ``stop`` cycles if given: the lives
        and the flags of the run-outs. Each specimen is the weakest of ``size`` (a whole
        number)."""
        s = np.asarray(stress, dtype=float).ravel()
        if int(size) != size or size < 1:
            raise ValueError("RandomLimit.sample: a whole number of links")
        rng = np.random.default_rng(seed)
        shape = (int(size), s.size)

        def draws(kind: str) -> np.ndarray:
            if kind == "sev":
                return np.log(rng.standard_exponential(shape))
            return rng.standard_normal(shape)

        if self.limit_law in ("constant", "none"):
            limits = np.full(shape, float(self.limit))
        else:
            u = draws(_KIND[self.limit_law]) * self.spread
            limits = self.limit + u if self.limit_law == "normal" else self.limit * np.exp(u)
        error = draws("sev" if self.life_law == "weibull" else "normal") * self.scatter
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            w = np.where(
                s > limits, self.intercept + self.slope * np.log(s - limits) + error, np.inf
            )
            life = np.exp(w.min(axis=0))
        if stop is None:
            return life, ~np.isfinite(life)
        _positive("RandomLimit.sample", stop=stop)
        runout = life > stop
        return np.where(runout, float(stop), life), runout


# -- the fit -------------------------------------------------------------------------------------

_BOUNDS = {"slope": (math.log(0.05), math.log(200.0)), "scatter": (math.log(FLOOR), math.log(20.0))}
#: The largest spread sought, by law. A Weibull law of a modulus under 1 has an infinite density
#: at 0: without scatter, a test whose limit would be 0 makes the likelihood infinite
_WIDEST = {"weibull": 1.0, "lognormal": 3.0, "normal": 3.0}
#: Scatters and spreads from which the profiles of the likelihood are climbed too
_BRANCHES = ((0.02, 0.3), (0.3, 0.03), (0.1, 0.1))


@dataclass
class RandomLimitFit:
    """The random fatigue-limit ``model`` fitted to fatigue tests (:func:`fit_random_limit`) by
    the maximum of their likelihood, whose logarithm is ``log_likelihood`` (densities of
    ``ln N``), with the tests: their ``stress``, ``cycles`` and ``runout`` flags, and the
    ``size`` of their specimens relative to that of the model."""

    model: RandomLimit
    log_likelihood: float
    stress: np.ndarray = field(repr=False)
    cycles: np.ndarray = field(repr=False)
    runout: np.ndarray = field(repr=False)
    size: np.ndarray = field(repr=False)

    @property
    def failures(self) -> int:
        return int(np.count_nonzero(~self.runout))

    @property
    def runouts(self) -> int:
        return int(np.count_nonzero(self.runout))

    @property
    def parameters(self) -> int:
        """The number of parameters fitted."""
        return {"none": 3, "constant": 4}.get(self.model.limit_law, 5)

    @property
    def aic(self) -> float:
        """Akaike's criterion, ``2 (parameters - log_likelihood)``: the smaller the better."""
        return 2.0 * (self.parameters - self.log_likelihood)

    def strength(self, cycles: float, survival: float = 0.5, *, size: float = 1.0) -> float:
        """:meth:`RandomLimit.strength` of the :attr:`model`."""
        return self.model.strength(cycles, survival, size=size)

    def strength_interval(self, cycles: float, survival: float = 0.5, confidence: float = 0.95,
                          *, size: float = 1.0) -> tuple[float, float]:  # fmt: skip
        """The interval of :meth:`strength` at the ``confidence``, by the profile of the
        likelihood (see the module)."""
        at = self.strength(cycles, survival, size=size)
        w, target = math.log(cycles), math.log(survival) / size
        law = self.model.limit_law
        best = self.model
        x, y, censored = self.stress, np.log(self.cycles), self.runout
        last: dict[str, float | None] = {"life": None}

        def model(theta: np.ndarray, stress: float) -> RandomLimit | None:
            """The model of the slope, the scatter, the spread and the distance of ``stress``
            to the limit, whose strength is ``stress``."""
            slope, scatter = -math.exp(theta[0]), math.exp(theta[1])
            limit, spread = 0.0, 0.0
            if law != "none":
                quantile = stress * (1.0 - math.exp(-math.exp(theta[2])))
                spread = math.exp(theta[3]) if law != "constant" else 0.0
                unit = RandomLimit(0.0, -1.0, 1.0, 1.0, spread, law, best.life_law)
                limit = quantile / unit.limit_quantile(math.exp(max(target, -700.0)))
                if law == "normal":
                    spread *= limit
                if not (limit > 0 and spread >= 0):
                    return None
            shape = RandomLimit(0.0, slope, scatter, limit, spread, law, best.life_law)
            life = shape._log_life(stress, target, last["life"])
            if not math.isfinite(life):
                return None
            last["life"] = life
            return RandomLimit(w - life, slope, scatter, limit, spread, law, best.life_law)

        def objective(theta: np.ndarray, stress: float) -> float:
            trial = model(theta, stress)
            if trial is None:
                return 1e10
            value = -float(np.sum(trial._terms(x, y, censored, self.size)))
            return value if math.isfinite(value) else 1e10

        start = [math.log(-best.slope), math.log(best.scatter)]
        bounds = [_BOUNDS["slope"], _BOUNDS["scatter"]]
        if law != "none":
            share = 1.0 - best.limit_quantile(math.exp(max(target, -700.0))) / at
            start.append(math.log(-math.log1p(-min(max(1.0 - share, 0.0), 1.0 - 1e-9))))
            bounds.append((-12.0, 3.0))
        if law not in ("none", "constant"):
            relative = best.spread / best.limit if law == "normal" else best.spread
            start.append(math.log(relative))
            bounds.append(_bounds(law)[-1])
        starts = [np.clip(np.array(start), *np.array(bounds).T)]
        for scatter, spread in _BRANCHES:
            other = starts[0].copy()
            other[1] = math.log(scatter)
            if law not in ("none", "constant"):
                other[3] = math.log(spread)
            starts.append(other)
        threshold = math.sqrt(stats.chi2.ppf(confidence, 1))
        return tuple(self._end(objective, starts, bounds, at, side, threshold) for side in (-1, 1))

    def spread_interval(self, confidence: float = 0.95) -> tuple[float, float]:
        """The interval of the spread of the fatigue limits (of the inverse of their Weibull
        modulus) at the ``confidence``, by the profile of the likelihood; its lower end is 0
        where one limit for all is within it, its upper end 1 where a Weibull modulus of 1 is."""
        if self.model.limit_law in ("constant", "none"):
            raise ValueError("RandomLimitFit.spread_interval: a law of the limits with a spread")
        relative = self.model.limit_law == "normal"
        scale = float(self.stress.max())
        best = self.model

        def objective(theta: np.ndarray, spread: float) -> float:
            return _objective(np.append(theta, math.log(spread)), self.stress,
                              np.log(self.cycles), self.runout, self.size, best.limit_law,
                              best.life_law, scale)  # fmt: skip

        theta = _coordinates(best, scale)
        at = math.exp(theta[-1])
        bounds = _bounds(best.limit_law)[:-1]
        threshold = math.sqrt(stats.chi2.ppf(confidence, 1))
        starts = [theta[:-1]]
        for scatter, _ in _BRANCHES:
            starts.append(starts[0].copy())
            starts[-1][2] = math.log(scatter)
        limits = (FLOOR, _WIDEST[best.limit_law])
        ends = [
            self._end(objective, starts, bounds, at, side, threshold, limits=limits)
            for side in (-1, 1)
        ]
        ends[0] = 0.0 if ends[0] <= FLOOR else ends[0]
        factor = best.limit if relative else 1.0
        return ends[0] * factor, ends[1] * factor

    def _end(self, objective, starts, bounds, at: float, side: int, threshold: float,
             limits=(0.0, math.inf)) -> float:  # fmt: skip
        """The value on one ``side`` of ``at`` where the signed root of the likelihood ratio
        reaches ``threshold``: a secant on it, nearly linear in the logarithm of the value. The
        profile has several branches, the scatter put on the lives or on the limits: where the
        last best fit gives a value out of the interval, the other ``starts`` are tried."""
        state = {"theta": np.asarray(starts[0], dtype=float)}
        options = {"ftol": 1e-9, "gtol": 1e-5, "eps": 1e-6}

        def root(log_value: float) -> float:
            best = None
            for theta in (state["theta"], *starts[1:]):
                found = optimize.minimize(objective, theta, args=(math.exp(log_value),),
                                          method="L-BFGS-B", bounds=bounds,
                                          options=options)  # fmt: skip
                if best is None or found.fun < best.fun:
                    best = found
                if 2.0 * (best.fun + self.log_likelihood) < threshold**2:
                    break
            state["theta"] = best.x
            return math.sqrt(max(2.0 * (best.fun + self.log_likelihood), 0.0)) - threshold

        inner, below = math.log(at), -threshold
        step = 0.02
        for _ in range(60):
            outer = inner + side * step
            if not limits[0] < math.exp(outer) < limits[1]:
                edge = limits[0] if side < 0 else limits[1]
                if edge <= 0 or not math.isfinite(edge):
                    return edge
                outer = math.log(edge)
                above = root(outer)
                if above <= 0:
                    return edge
                break
            above = root(outer)
            if above > 0:
                break
            slope = (above - below) / step
            inner, below = outer, above
            step = min(max(-1.15 * above / slope if slope > 0 else 4 * step, 0.005), 4 * step)
        else:
            return limits[0] if side < 0 else limits[1]
        for _ in range(40):
            if abs(outer - inner) < 1e-5:
                break
            share = below / (below - above)
            trial = inner + min(max(share, 0.05), 0.95) * (outer - inner)
            value = root(trial)
            if abs(value) < 1e-3:
                return math.exp(trial)
            if value > 0:
                outer, above = trial, value
            else:
                inner, below = trial, value
        return math.exp(inner + (outer - inner) * below / (below - above))


def _offset(limit: float, scale: float) -> float:
    """The distance of the limit to the largest stress, kept positive smoothly: the offset at
    which the intercept is parametrized, to part it from the slope and the limit."""
    return 0.1 * scale * float(np.logaddexp(0.0, (1.0 - limit / scale) / 0.1))


def _model(theta: np.ndarray, limit_law: str, life_law: str, scale: float) -> RandomLimit:
    slope, scatter = -math.exp(theta[1]), math.exp(theta[2])
    limit = scale * math.exp(theta[3]) if limit_law != "none" else 0.0
    spread = math.exp(theta[4]) if limit_law not in ("constant", "none") else 0.0
    if limit_law == "normal":
        spread *= limit
    intercept = theta[0] - slope * math.log(_offset(limit, scale))
    return RandomLimit(float(intercept), slope, scatter, limit, spread, limit_law, life_law)


def _coordinates(model: RandomLimit, scale: float) -> np.ndarray:
    out = [model.intercept + model.slope * math.log(_offset(model.limit, scale)),
           math.log(-model.slope), math.log(model.scatter)]  # fmt: skip
    if model.limit_law != "none":
        out.append(math.log(model.limit / scale))
    if model.limit_law not in ("none", "constant"):
        relative = model.spread / model.limit if model.limit_law == "normal" else model.spread
        out.append(math.log(relative))
    return np.array(out)


def _bounds(limit_law: str) -> list[tuple[float, float]]:
    spread = (math.log(FLOOR), math.log(_WIDEST.get(limit_law, 1.0)))
    out = [(-200.0, 400.0), _BOUNDS["slope"], _BOUNDS["scatter"], (-9.0, 2.0), spread]
    return out[: {"none": 3, "constant": 4}.get(limit_law, 5)]


def _objective(theta, stress, logs, censored, size, limit_law, life_law, scale) -> float:
    model = _model(theta, limit_law, life_law, scale)
    value = -float(np.sum(model._terms(stress, logs, censored, size)))
    return value if math.isfinite(value) else 1e10


def fit_random_limit(stress, cycles, runout=None, *, limit_law: str = "weibull",
                     life_law: str = "lognormal", size=1.0,
                     starts: int = 4) -> RandomLimitFit:  # fmt: skip
    """The random fatigue-limit model of fatigue tests by the maximum of their likelihood, the
    run-outs kept as right-censored lives (see the module): the ``stress`` and the ``cycles``
    of each test, ``runout`` true where it was stopped unbroken, the ``limit_law`` of the
    fatigue limit (:data:`LIMIT_LAWS`) and the ``life_law`` at a given limit
    (:data:`LIFE_LAWS`). ``size``, one per test, fits the weakest link to specimens of several
    sizes together: the model is that of a specimen of size 1. The likelihood may have several
    maxima: it is climbed from the best ``starts`` of a grid of limits and spreads. A Weibull
    modulus is sought over 1: under it, the likelihood has no maximum."""
    s, n, censored = _tests(stress, cycles, runout, "fit_random_limit")
    if limit_law not in LIMIT_LAWS or life_law not in LIFE_LAWS:
        raise ValueError(f"fit_random_limit: laws among {LIMIT_LAWS} and {LIFE_LAWS}")
    sizes = _sizes(size, s.size, "fit_random_limit")
    failed = ~censored
    if failed.sum() < 3 or np.unique(s).size < 2 or np.unique(s[failed]).size < 2:
        raise ValueError("fit_random_limit: three failures at two stresses at least")
    if int(starts) < 1:
        raise ValueError("fit_random_limit: one start at least")
    y = np.log(n)
    scale = float(s.max())
    bounds = _bounds(limit_law)
    low, high = np.array(bounds).T
    args = (s, y, censored, sizes, limit_law, life_law, scale)

    # the starts: for each spread and scatter, the best of a grid of limits
    lowest = float(s[failed].min())
    shares = (0.0,) if limit_law == "none" else (0.3, 0.6, 0.8, 0.9, 0.97, 1.03, 1.12)
    spreads = (0.0,) if limit_law in ("none", "constant") else (0.02, 0.07, 0.2, 0.6)
    candidates: dict[tuple, tuple] = {}
    for share in shares:
        limit = share * lowest
        use = failed & (s > 1.02 * limit)
        if np.unique(s[use]).size < 2:
            continue
        x = np.log(s[use] - limit)
        slope = min(float(np.polyfit(x, y[use], 1)[0]), -0.3)
        intercept = float(np.mean(y[use] - slope * x))
        scatter = max(float(np.std(y[use] - intercept - slope * x)), 0.05)
        for spread in spreads:
            for factor in (0.5, 1.0):
                absolute = spread * limit if limit_law == "normal" else spread
                start = RandomLimit(intercept, slope, factor * scatter, limit, absolute,
                                    limit_law, life_law)  # fmt: skip
                theta = np.clip(_coordinates(start, scale), low, high)
                value = _objective(theta, *args)
                if (spread, factor) not in candidates or value < candidates[spread, factor][0]:
                    candidates[spread, factor] = (value, tuple(theta))
    best = None
    for _, theta in sorted(candidates.values())[: int(starts)]:
        found = optimize.minimize(_objective, theta, args=args, method="L-BFGS-B", jac="3-point",
                                  bounds=bounds, options={"ftol": 1e-12, "gtol": 1e-6,
                                                          "maxiter": 500})  # fmt: skip
        if best is None or found.fun < best.fun:
            best = found
    model = _model(best.x, limit_law, life_law, scale)
    return RandomLimitFit(model, -float(best.fun), s, n, censored, sizes)


# -- the staircase -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Staircase:
    """The estimate of Dixon and Mood from a staircase of tests (:func:`staircase`): the
    ``mean`` and the ``deviation`` of the normal law of the strength over the specimens, the
    ``error`` (the standard error of the mean), the ``step`` between the levels, the ``count``
    of the less frequent event (``failures`` true when it is that of the failures), and
    whether its spread is enough to give the deviation (``valid``)."""

    mean: float
    deviation: float
    error: float
    step: float
    count: int
    failures: bool
    valid: bool


def staircase(stress, failed, *, step: float | None = None) -> Staircase:
    """The strength at the life where the tests of a staircase are stopped (see the module):
    the ``stress`` of each test, ``failed`` true where it broke before; ``step`` between the
    levels (the smallest gap between them by default, of which the others are multiples)."""
    s = np.asarray(stress, dtype=float).ravel()
    broken = np.asarray(failed).ravel().astype(bool)
    if s.size != broken.size or s.size < 2 or not (np.all(np.isfinite(s)) and np.all(s > 0)):
        raise ValueError("staircase: as many positive stresses as outcomes, two at least")
    if broken.all() or not broken.any():
        raise ValueError("staircase: a failure and a run-out at least")
    levels = np.unique(s)
    gaps = np.diff(levels)
    gaps = gaps[gaps > 1e-6 * levels[-1]]  # not the round-off of levels added step by step
    if gaps.size == 0:
        raise ValueError("staircase: two levels at least")
    d = float(gaps.min()) if step is None else float(step)
    _positive("staircase", step=d)
    ranks = (s - levels[0]) / d
    if np.max(np.abs(ranks - np.round(ranks))) > 0.02:
        raise ValueError("staircase: levels a whole number of steps apart")
    failures = int(broken.sum()) <= int((~broken).sum())
    event = ranks[broken if failures else ~broken].round()
    base = float(event.min())
    i = event - base
    count = i.size
    a, b = float(i.sum()), float((i * i).sum())
    mean = levels[0] + d * (base + a / count + (-0.5 if failures else 0.5))
    dispersion = (count * b - a * a) / count**2
    valid = dispersion > 0.3
    deviation = 1.62 * d * (dispersion + 0.029) if valid else 0.53 * d
    z = (s - mean) / deviation
    log_information = 2.0 * _log_density("normal", z) - special.log_ndtr(z) - special.log_ndtr(-z)
    error = deviation / math.sqrt(float(np.sum(np.exp(log_information))))
    return Staircase(float(mean), float(deviation), float(error), d, count, failures, valid)


__all__ = [
    "FLOOR",
    "LIFE_LAWS",
    "LIMIT_LAWS",
    "RandomLimit",
    "RandomLimitFit",
    "Staircase",
    "fit_random_limit",
    "staircase",
]
