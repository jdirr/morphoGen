"""S–N curves: Basquin's law and its knee, fitted to fatigue tests whose run-outs are kept
(:func:`fit_sn`) or, as ASTM E739 does, left out (:func:`astm_e739`).

A fatigue test gives a stress and the number of cycles its specimen lasted at it, or the
number after which the test was stopped with the specimen unbroken: a *run-out*. Over the
range of finite lives the logarithm of the life is linear in that of the stress and
scattered about the line normally (Basquin 1910; ASTM E739)::

    log10 N = log10 C - m log10 S + e,        e ~ N(0, s²),

``m`` the slope (that of ``log N`` against ``log S``: 3 for welded joints, 5 to 15 for
plain metals), ``s`` the scatter of the lives. ``S`` is the stress the tests give, an
amplitude, a range or the largest stress of the cycle: the curve does not ask which, nor
whether it is a strain (the strain–life curves of ASTM E739 are fitted the same way).

*The curve* (:class:`SNCurve`): the stress ``S(N) = strength (cycles / N)^(1 / slope)``
that lasts ``N`` cycles, from its ``strength`` at ``cycles`` (2 × 10⁶ by default, where
the classes of welded details are given) down to a ``knee``; beyond the knee the stress
falls with a second slope ``after`` (22 for the design curves of welds under variable
amplitudes, ``2 m - 1`` after Haibach) or stays at the endurance limit (``after=None``),
below which the life is infinite.

*Run-outs kept* (:func:`fit_sn`). A run-out stopped at ``N_r`` cycles says that the life at
its stress exceeds ``N_r``. It enters the likelihood by the probability of that, the
survival function of its life, where a failure enters by the density of its own (a
right-censored observation; the model of Tobin 1958)::

    L = Π_failures φ((y_i - μ_i) / s) / s · Π_run-outs [1 - Φ((y_i - μ_i) / s)],

``y = log10 N``, ``μ = log10 C - m log10 S``. Dropping the run-outs, or counting them as
failures, biases the curve down, the more so as they are many, at the low stresses where
design reads it. The posterior of ``(log10 C, m, s)`` is drawn by Gibbs' sampler with the
lives of the run-outs as unknowns (Tanner & Wong 1987; Chib 1992): given the parameters,
each is drawn from the normal law of its life truncated below at its run-out; given the
lives, the parameters are those of a linear regression. The priors are flat on
``log10 C`` and on the slope (or a normal law on the slope, or the slope held, as the IIW
holds 3 for welds), and Jeffreys' on the scatter, ``p(s²) ∝ 1 / s²``. Without run-outs
and with the slope free and flat, the posterior (normal–inverse-χ²) is drawn exactly.

*Survival and confidence.* At a stress ``S`` the life that a share ``p`` of the specimens
outlast is ``log10 N_p = μ(S) - z_p s``, ``z_p`` the quantile of the normal law (1.645
for 95 %); read with a confidence ``γ`` it is the ``1 - γ`` quantile of its posterior
(:meth:`SNFit.life`). The characteristic curve of the IIW and of EN 1993-1-9 is that of a
survival of 95 % read with a confidence of 75 %; its strength at 2 × 10⁶ cycles is the
FAT class of a detail. With the flat priors above and no run-out, that posterior
quantile is the one-sided tolerance limit of the frequentist exactly, through the
noncentral t (Owen 1968): ``ŷ - K s``, ``K = sqrt(h) t'_{n-2, z_p / sqrt(h)}(γ)``,
``h = 1/n + (x - x̄)² / S_xx``.

*ASTM E739* (:func:`astm_e739`): the least-squares line of the failures,
``log10 N = A + B log10 S``, its scatter on ``n - 2`` degrees of freedom, the band of the
whole median line (Working and Hotelling: ``±sqrt(2 F_{2, n-2}) s sqrt(h)``), the
intervals of ``A`` and ``B`` (Student's t), the replication of the stress levels and the
test of linearity: the scatter of the means of the levels about the line against that of
the replicates about their means, ``F`` on ``l - 2`` and ``n - l`` degrees of freedom.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import scipy
from scipy import optimize, special

#: The life at which the strengths of the curves are given by default (where the classes
#: of welded details are given)
REFERENCE = 2.0e6
#: Survival and confidence of the characteristic curves of the IIW and of EN 1993-1-9
CHARACTERISTIC = (0.95, 0.75)


def _positive(name: str, **values) -> None:
    for key, value in values.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = math.nan
        if isinstance(value, bool) or not (math.isfinite(number) and number > 0):
            raise ValueError(f"{name}: a positive {key}, got {value!r}")


def _scalar(values, like):
    return float(values) if np.ndim(like) == 0 else values


# -- the curve ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class SNCurve:
    """Basquin's S–N curve (see the module): the stress ``strength (cycles / N)^(1 /
    slope)`` that lasts ``N`` cycles, down to the ``knee`` (none by default); beyond it the
    stress falls with the slope ``after``, or stays at its value at the knee, the
    endurance limit, when ``after`` is None."""

    strength: float
    slope: float
    cycles: float = REFERENCE
    knee: float | None = None
    after: float | None = None

    def __post_init__(self) -> None:
        _positive("SNCurve", strength=self.strength, slope=self.slope, cycles=self.cycles)
        if self.knee is not None:
            _positive("SNCurve", knee=self.knee)
        if self.after is not None:
            if self.knee is None:
                raise ValueError("SNCurve: a second slope (after) beyond a knee")
            _positive("SNCurve", after=self.after)

    def _basquin(self, cycles):
        return self.strength * (self.cycles / cycles) ** (1.0 / self.slope)

    @property
    def endurance(self) -> float:
        """The stress below which the life is infinite: the stress at the knee when the
        curve stays there beyond it, 0 otherwise."""
        if self.knee is None or self.after is not None:
            return 0.0
        return float(self._basquin(self.knee))

    def stress(self, cycles):
        """The stress that lasts ``cycles`` (a number or an array)."""
        n = np.asarray(cycles, dtype=float)
        if np.any(~(n > 0)):
            raise ValueError("SNCurve.stress: positive numbers of cycles")
        out = self._basquin(n)
        if self.knee is not None:
            knee = self._basquin(self.knee)
            if self.after is None:
                out = np.where(n > self.knee, knee, out)
            else:
                out = np.where(n > self.knee, knee * (self.knee / n) ** (1.0 / self.after), out)
        return _scalar(out, cycles)

    def life(self, stress):
        """The number of cycles that ``stress`` lasts: infinite below the endurance limit
        and for a stress of zero."""
        s = np.asarray(stress, dtype=float)
        if np.any(s < 0) or np.any(np.isnan(s)):
            raise ValueError("SNCurve.life: stresses of 0 or more")
        with np.errstate(divide="ignore"):
            out = self.cycles * (self.strength / s) ** self.slope
            if self.knee is not None:
                knee = self._basquin(self.knee)
                if self.after is None:
                    out = np.where(s < knee, np.inf, out)
                else:
                    out = np.where(s < knee, self.knee * (knee / s) ** self.after, out)
        return _scalar(np.where(s > 0, out, np.inf), stress)

    def scaled(self, factor: float) -> SNCurve:
        """The same curve with its stresses multiplied by ``factor`` (a range from an
        amplitude: 2)."""
        _positive("SNCurve.scaled", factor=factor)
        return SNCurve(self.strength * factor, self.slope, self.cycles, self.knee, self.after)


def curve_from_config(spec) -> SNCurve:
    """An S–N curve from a mapping of its ``strength`` and ``slope``, and its reference
    ``cycles``, ``knee`` and ``after`` if any."""
    if isinstance(spec, SNCurve):
        return spec
    if not isinstance(spec, dict):
        raise ValueError("an S–N curve: a mapping of its strength and slope (cycles, knee, after)")
    allowed = {"strength", "slope", "cycles", "knee", "after"}
    unknown = sorted(set(spec) - allowed)
    if unknown or not {"strength", "slope"} <= set(spec):
        raise ValueError(
            "an S–N curve: its strength and slope, and its cycles, knee and after if any"
            + (f"; unknown {unknown}" if unknown else "")
        )
    try:
        values = {key: None if value is None else float(value) for key, value in spec.items()}
    except (TypeError, ValueError):
        raise ValueError(
            "an S–N curve: numbers for its strength, slope, cycles, knee and after"
        ) from None
    return SNCurve(**values)


# -- the fit that keeps the run-outs -----------------------------------------------------------


def _tests(stress, cycles, runout, name: str):
    s = np.asarray(stress, dtype=float).ravel()
    n = np.asarray(cycles, dtype=float).ravel()
    if s.size != n.size or s.size == 0:
        raise ValueError(f"{name}: as many stresses as lives, one at least")
    if not (np.all(np.isfinite(s)) and np.all(s > 0) and np.all(np.isfinite(n)) and np.all(n > 0)):
        raise ValueError(f"{name}: positive, finite stresses and lives")
    if runout is None:
        flags = np.zeros(s.size, dtype=bool)
    else:
        flags = np.asarray(runout).ravel().astype(bool)
        if flags.size != s.size:
            raise ValueError(f"{name}: one run-out flag per test")
    return s, n, flags


def _truncated_below(lower, rng) -> np.ndarray:
    """Draws of the standard normal law truncated below at ``lower`` (each its own), by
    the inverse of its survival function in logarithms (no underflow in the far tail)."""
    u = rng.random(lower.shape)
    return -special.ndtri_exp(np.log(u) + special.log_ndtr(-lower))


def _log_likelihood(log_c, slope, scatter, x, y, censored) -> float:
    z = (y - (log_c - slope * x)) / scatter
    failures = ~censored
    return float(
        np.sum(-0.5 * z[failures] ** 2 - math.log(scatter) - 0.5 * math.log(2 * math.pi))
        + np.sum(special.log_ndtr(-z[censored]))
    )


@dataclass
class SNFit:
    """The S–N curve fitted to fatigue tests (:func:`fit_sn`): the ``draws`` of its
    posterior (rows of ``log10 C``, the slope ``m`` and the scatter ``s``), the
    ``estimate`` (the same three at the maximum of the likelihood, times the prior of the
    slope if one was given), the tests (their ``stress``, ``cycles`` and ``runout``
    flags) and the ``reference`` life of the curves it draws."""

    draws: np.ndarray
    estimate: tuple[float, float, float]
    stress: np.ndarray = field(repr=False)
    cycles: np.ndarray = field(repr=False)
    runout: np.ndarray = field(repr=False)
    reference: float = REFERENCE

    @property
    def slope(self) -> float:
        """The median of the posterior of the slope ``m``."""
        return float(np.median(self.draws[:, 1]))

    @property
    def scatter(self) -> float:
        """The median of the posterior of the scatter ``s`` of ``log10 N``."""
        return float(np.median(self.draws[:, 2]))

    @property
    def failures(self) -> int:
        return int(np.count_nonzero(~self.runout))

    @property
    def runouts(self) -> int:
        return int(np.count_nonzero(self.runout))

    def _log_lives(self, stress, survival: float) -> np.ndarray:
        if not 0.0 < survival < 1.0:
            raise ValueError(f"SNFit: a survival between 0 and 1, got {survival!r}")
        x = np.log10(np.atleast_1d(np.asarray(stress, dtype=float)))
        z = scipy.stats.norm.ppf(survival)
        a, m, s = self.draws[:, 0], self.draws[:, 1], self.draws[:, 2]
        return a[None, :] - m[None, :] * x[:, None] - z * s[None, :]

    def life(self, stress, survival: float = 0.5, confidence: float = 0.5):
        """The life that a share ``survival`` of the specimens outlast at ``stress``, read
        with the ``confidence`` (the ``1 - confidence`` quantile of its posterior): the
        median by default; ``survival=0.95, confidence=0.75`` the characteristic life of
        the IIW and of EN 1993-1-9."""
        if not 0.0 < confidence < 1.0:
            raise ValueError(f"SNFit.life: a confidence between 0 and 1, got {confidence!r}")
        q = np.quantile(self._log_lives(stress, survival), 1.0 - confidence, axis=1)
        out = 10.0**q
        return float(out[0]) if np.ndim(stress) == 0 else out.reshape(np.shape(stress))

    def strength(self, cycles: float | None = None, survival: float = 0.5,
                 confidence: float = 0.5) -> float:  # fmt: skip
        """The stress at which :meth:`life` is ``cycles`` (the ``reference`` by default):
        the characteristic strength with ``survival=0.95, confidence=0.75`` (at 2 × 10⁶
        cycles, the FAT class of a weld)."""
        target = math.log10(self.reference if cycles is None else float(cycles))
        x = np.log10(self.stress)
        low, high = x.min() - 4.0, x.max() + 4.0

        def excess(log_stress: float) -> float:
            return math.log10(self.life(10.0**log_stress, survival, confidence)) - target

        if excess(low) < 0 or excess(high) > 0:
            raise ValueError("SNFit.strength: no stress within four decades of the tests lasts so")
        return float(10.0 ** optimize.brentq(excess, low, high, xtol=1e-12))

    def curve(self, survival: float = 0.5, confidence: float = 0.5, *,
              cycles: float | None = None, knee: float | None = None,
              after: float | None = None) -> SNCurve:  # fmt: skip
        """The curve of slope :attr:`slope` through :meth:`strength` at ``cycles`` (the
        ``reference``): the median curve by default, the characteristic one with
        ``survival=0.95, confidence=0.75``, parallel to the median as the design codes
        draw it; with a ``knee`` and the slope ``after`` it if given."""
        at = self.reference if cycles is None else float(cycles)
        return SNCurve(self.strength(at, survival, confidence), self.slope, at, knee, after)

    @property
    def median(self) -> SNCurve:
        """The median curve (survival of 50 %, posterior medians)."""
        return self.curve()

    @property
    def characteristic(self) -> SNCurve:
        """The characteristic curve: a survival of 95 % with a confidence of 75 %."""
        return self.curve(*CHARACTERISTIC)

    def band(self, stress, probability: float = 0.95, *, predictive: bool = False):
        """The lives that bound the central ``probability`` of the posterior of the median
        life at ``stress`` (of the life of one more specimen, with ``predictive``): two
        arrays, the lows and the highs."""
        if not 0.0 < probability < 1.0:
            raise ValueError(f"SNFit.band: a probability between 0 and 1, got {probability!r}")
        log_lives = self._log_lives(stress, 0.5)
        if predictive:
            rng = np.random.default_rng(0)
            log_lives = log_lives + self.draws[:, 2][None, :] * rng.standard_normal(log_lives.shape)
        tail = 0.5 * (1.0 - probability)
        low, high = np.quantile(log_lives, [tail, 1.0 - tail], axis=1)
        shape = np.shape(stress)
        return (10.0**low).reshape(shape), (10.0**high).reshape(shape)


def fit_sn(stress, cycles, runout=None, *, slope: float | None = None,
           slope_prior: tuple[float, float] | None = None, reference: float = REFERENCE,
           draws: int = 4000, burn: int = 1000, seed: int = 0) -> SNFit:  # fmt: skip
    """The S–N curve of fatigue tests by Bayesian inference, the run-outs kept as
    right-censored lives (see the module): the ``stress`` and the ``cycles`` of each test,
    ``runout`` true where it was stopped unbroken. ``slope`` holds the slope at its value;
    ``slope_prior`` ``(mean, deviation)`` gives it a normal prior (flat otherwise).
    ``draws`` of the posterior after ``burn`` iterations of Gibbs' sampler (none when the
    posterior is drawn exactly), from the seed ``seed``: the same draws at each call."""
    s, n, censored = _tests(stress, cycles, runout, "fit_sn")
    if slope is not None and slope_prior is not None:
        raise ValueError("fit_sn: the slope held or its prior, not both")
    if slope is not None:
        _positive("fit_sn", slope=slope)
    if slope_prior is not None:
        mean, deviation = (float(v) for v in slope_prior)
        _positive("fit_sn", **{"prior slope": mean, "deviation of the prior slope": deviation})
    _positive("fit_sn", reference=reference)
    if int(draws) < 100 or int(burn) < 0:
        raise ValueError("fit_sn: 100 draws at least, and a burn of 0 or more")
    draws, burn = int(draws), int(burn)
    x, y = np.log10(s), np.log10(n)
    failures = ~censored
    if slope is None and (failures.sum() < 2 or np.unique(x).size < 2 or s.size < 3):
        raise ValueError("fit_sn: three tests at two stresses at least, two of them failures")
    if slope is not None and failures.sum() < 1:
        raise ValueError("fit_sn: a failure at least")
    rng = np.random.default_rng(seed)
    design = np.column_stack([np.ones_like(x), -x])  # coefficients log10 C and the slope

    # the estimate: the maximum of the likelihood (times the prior of the slope)
    def objective(theta: np.ndarray) -> float:
        log_c, m = (theta[0], slope) if slope is not None else (theta[0], theta[1])
        value = -_log_likelihood(log_c, m, math.exp(theta[-1]), x, y, censored)
        if slope_prior is not None:
            value += 0.5 * ((m - slope_prior[0]) / slope_prior[1]) ** 2
        return value

    if slope is None:
        start, *_ = np.linalg.lstsq(design[failures], y[failures], rcond=None)
        if failures.sum() < 3 or not np.isfinite(start).all() or start[1] <= 0:
            start = np.linalg.lstsq(design, y, rcond=None)[0]
        residual = y - design @ start
    else:
        start = np.array([np.mean(y[failures] + slope * x[failures])])
        residual = y - start[0] + slope * x
    spread = max(float(np.std(residual[failures])), 0.02)
    theta = np.concatenate([np.atleast_1d(start), [math.log(spread)]])
    best = optimize.minimize(objective, theta, method="Nelder-Mead",
                             options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000,
                                      "maxfev": 40000})  # fmt: skip
    best = optimize.minimize(objective, best.x, method="BFGS")  # polished
    if slope is None:
        estimate = (float(best.x[0]), float(best.x[1]), float(math.exp(best.x[2])))
    else:
        estimate = (float(best.x[0]), float(slope), float(math.exp(best.x[1])))

    # the posterior
    count = x.size
    out = np.empty((draws, 3))
    if not censored.any() and slope_prior is None:
        if slope is None:  # normal–inverse-χ² on n - 2 degrees of freedom
            coef, *_ = np.linalg.lstsq(design, y, rcond=None)
            ssr = float(np.sum((y - design @ coef) ** 2))
            variance = ssr / rng.chisquare(count - 2, size=draws)
            factor = np.linalg.cholesky(np.linalg.inv(design.T @ design))
            noise = rng.standard_normal((draws, 2)) @ factor.T
            out[:, :2] = coef[None, :] + np.sqrt(variance)[:, None] * noise
        else:
            shifted = y + slope * x
            ssr = float(np.sum((shifted - shifted.mean()) ** 2))
            variance = ssr / rng.chisquare(max(count - 1, 1), size=draws)
            out[:, 0] = shifted.mean() + np.sqrt(variance / count) * rng.standard_normal(draws)
            out[:, 1] = slope
        out[:, 2] = np.sqrt(variance)
        return SNFit(out, estimate, s, n, censored, float(reference))
    lives = y.copy()
    coef = np.array([estimate[0], estimate[1]])
    variance = estimate[2] ** 2
    precision0 = np.zeros((2, 2))
    shift0 = np.zeros(2)
    if slope_prior is not None:
        precision0[1, 1] = 1.0 / slope_prior[1] ** 2
        shift0[1] = slope_prior[0] / slope_prior[1] ** 2
    gram = design.T @ design
    for step in range(burn + draws):
        if censored.any():
            mu = design[censored] @ coef
            scale = math.sqrt(variance)
            lives[censored] = mu + scale * _truncated_below((y[censored] - mu) / scale, rng)
        if slope is None:
            precision = gram / variance + precision0
            covariance = np.linalg.inv(precision)
            mean = covariance @ (design.T @ lives / variance + shift0)
            coef = mean + np.linalg.cholesky(covariance) @ rng.standard_normal(2)
        else:
            shifted = lives + slope * x
            coef = np.array([shifted.mean() + math.sqrt(variance / count) * rng.standard_normal(),
                             slope])  # fmt: skip
        residual = lives - design @ coef
        variance = float(np.sum(residual**2)) / rng.chisquare(count)
        if step >= burn:
            out[step - burn] = coef[0], coef[1], math.sqrt(variance)
    return SNFit(out, estimate, s, n, censored, float(reference))


# -- ASTM E739 ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class E739:
    """The regression of ASTM E739 on the failures of fatigue tests (:func:`astm_e739`):
    ``log10 N = intercept + slope log10 S`` (``slope`` negative), the ``scatter`` of
    ``log10 N`` on ``count - 2`` degrees of freedom, the ``count`` of failures at their
    ``levels`` (distinct stresses), the percent ``replication`` ``100 (1 - levels /
    count)``, the intervals of the intercept and of the slope at the ``confidence``, the
    statistic of the test of ``linearity`` and its ``limit`` (NaN where the levels or the
    replicates are too few to test), and the mean and the sum of squares of ``log10 S``
    that the band needs."""

    intercept: float
    slope: float
    scatter: float
    count: int
    levels: int
    replication: float
    confidence: float
    intercept_interval: tuple[float, float]
    slope_interval: tuple[float, float]
    linearity: float
    limit: float
    mean: float
    squares: float

    @property
    def linear(self) -> bool | None:
        """Whether the test does not reject the linear model at the ``confidence`` (None
        where it cannot be made)."""
        return None if math.isnan(self.linearity) else bool(self.linearity <= self.limit)

    def life(self, stress):
        """The median life of the line at ``stress``."""
        out = 10.0 ** (self.intercept + self.slope * np.log10(np.asarray(stress, dtype=float)))
        return _scalar(out, stress)

    def band(self, stress):
        """The band of the whole median line at the ``confidence`` (Working and
        Hotelling): the lows and the highs of the median life at ``stress``."""
        x = np.log10(np.asarray(stress, dtype=float))
        width = (
            math.sqrt(2.0 * scipy.stats.f.ppf(self.confidence, 2, self.count - 2)) * self.scatter
        )
        half = width * np.sqrt(1.0 / self.count + (x - self.mean) ** 2 / self.squares)
        centre = self.intercept + self.slope * x
        return _scalar(10.0 ** (centre - half), stress), _scalar(10.0 ** (centre + half), stress)

    def curve(self, cycles: float = REFERENCE) -> SNCurve:
        """The line as an :class:`SNCurve` given at ``cycles``."""
        strength = 10.0 ** ((math.log10(cycles) - self.intercept) / self.slope)
        return SNCurve(strength, -self.slope, cycles)


def astm_e739(stress, cycles, runout=None, *, confidence: float = 0.95) -> E739:
    """The regression of ASTM E739 (see the module) on the failures among the tests:
    ``stress`` (or strain) and ``cycles`` of each, ``runout`` true for those stopped
    unbroken, which E739 leaves out; at the ``confidence``."""
    s, n, censored = _tests(stress, cycles, runout, "astm_e739")
    if not 0.5 <= confidence < 1.0:
        raise ValueError(f"astm_e739: a confidence between 0.5 and 1, got {confidence!r}")
    x, y = np.log10(s[~censored]), np.log10(n[~censored])
    count = x.size
    if count < 3 or np.unique(x).size < 2:
        raise ValueError("astm_e739: three failures at two stresses at least")
    mean = float(x.mean())
    squares = float(np.sum((x - mean) ** 2))
    slope = float(np.sum((x - mean) * (y - y.mean())) / squares)
    intercept = float(y.mean() - slope * mean)
    fitted = intercept + slope * x
    scatter = math.sqrt(float(np.sum((y - fitted) ** 2)) / (count - 2))
    t = scipy.stats.t.ppf(0.5 * (1.0 + confidence), count - 2)
    half_a = t * scatter * math.sqrt(1.0 / count + mean**2 / squares)
    half_b = t * scatter / math.sqrt(squares)
    levels, inverse = np.unique(x, return_inverse=True)
    distinct = levels.size
    linearity = limit = math.nan
    if distinct > 2 and count > distinct:
        sizes = np.bincount(inverse)
        means = np.bincount(inverse, y) / sizes
        lack = float(np.sum(sizes * (means - (intercept + slope * levels)) ** 2)) / (distinct - 2)
        pure = float(np.sum((y - means[inverse]) ** 2)) / (count - distinct)
        if pure > 0:
            linearity = lack / pure
            limit = float(scipy.stats.f.ppf(confidence, distinct - 2, count - distinct))
    return E739(intercept, slope, scatter, count, distinct, 100.0 * (1.0 - distinct / count),
                float(confidence), (intercept - half_a, intercept + half_a),
                (slope - half_b, slope + half_b), linearity, limit, mean, squares)  # fmt: skip


__all__ = [
    "CHARACTERISTIC",
    "E739",
    "REFERENCE",
    "SNCurve",
    "SNFit",
    "astm_e739",
    "curve_from_config",
    "fit_sn",
]
