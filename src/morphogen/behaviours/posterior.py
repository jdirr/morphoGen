"""Bayesian calibration: the distribution of the parameters of a law given its tests, where
:func:`~morphogen.behaviours.calibration.calibrate` gives their best values. It tells what the
tests say of each parameter and what they leave open, which parameters they only fix
together, and how uncertain the predictions are.

**The model.** Measures ``y_i`` of the predictions ``f_i(x)`` of the parameters ``x`` with
independent Gaussian errors of standard deviation ``noise * s_i``, ``s_i`` the ``scale`` of each
measure (its absolute value by default: relative errors); the ``noise`` is given, or is one
more unknown with its own prior (Wu et al. 2023). The priors are :class:`Uniform`,
:class:`LogUniform`, :class:`Normal` and :class:`LogNormal`, independent. The points of one
curve do not err independently: give a few of each, not hundreds, or the posterior is too
narrow.

**The sampler** is a sequential Monte Carlo (Del Moral, Doucet & Jasra 2006; Ching & Chen
2007): a population of ``particles`` drawn from the prior goes to the posterior through the
distributions ``prior x likelihood^t``, ``t`` from 0 to 1 by steps that keep half of the
population effective. At each step it is resampled by its weights and moved by a random walk of
Metropolis whose covariance is that of the population (``2.38^2 / d`` of it, then adapted to
an acceptance of 0.234), until it has forgotten where it was. Low likelihoods are no
difficulty, since the first steps flatten them; several modes are kept; the evidence of the
model, which compares laws, comes with it.

**Convergence.** The population is run ``runs`` times from independent draws. ``rhat`` is the
nested potential scale reduction of Margossian et al. (2024) for these runs, ``sqrt(1 + B /
W)``, ``B`` the variance of their means and ``W`` that of their samples: near 1 when they agree,
above 1.1 more ``particles`` or ``moves`` are needed.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

#: The name of the unknown noise among the parameters
NOISE = "noise"
#: The random walk of Metropolis: its best acceptance in many dimensions
_ACCEPTANCE = 0.234


@dataclass(frozen=True)
class _Prior:
    """A distribution in the coordinate of the sampler (the parameter or its logarithm, base
    10): uniform on [low, high], or normal cut there."""

    low: float
    high: float
    mean: float
    std: float
    log: bool

    def value(self, z):
        return 10.0 ** np.asarray(z) if self.log else np.asarray(z, dtype=float)

    def coordinate(self, x):
        return np.log10(x) if self.log else np.asarray(x, dtype=float)


def _checked(*values) -> list[float]:
    out = [float(v) for v in values]
    if not all(math.isfinite(v) for v in out):
        raise ValueError("prior: finite numbers")
    return out


def Uniform(low: float, high: float) -> _Prior:
    """Any value between ``low`` and ``high`` alike."""
    low, high = _checked(low, high)
    if not low < high:
        raise ValueError("Uniform: low < high")
    return _Prior(low, high, 0.0, math.inf, False)


def LogUniform(low: float, high: float) -> _Prior:
    """Any order of magnitude between ``low`` and ``high`` alike: a positive parameter whose
    scale is not known."""
    low, high = _checked(low, high)
    if not 0.0 < low < high:
        raise ValueError("LogUniform: 0 < low < high")
    return _Prior(math.log10(low), math.log10(high), 0.0, math.inf, True)


def Normal(mean: float, std: float, low: float = -math.inf, high: float = math.inf) -> _Prior:
    """A normal distribution, cut to [``low``, ``high``]."""
    mean, std = _checked(mean, std)
    if not (std > 0.0 and low < mean < high):
        raise ValueError("Normal: std > 0 and low < mean < high")
    return _Prior(float(low), float(high), mean, std, False)


def LogNormal(median: float, factor: float) -> _Prior:
    """A normal distribution of the logarithm: the ``median``, and the ``factor`` (> 1) by which
    one standard deviation multiplies it."""
    median, factor = _checked(median, factor)
    if not (median > 0.0 and factor > 1.0):
        raise ValueError("LogNormal: median > 0 and factor > 1")
    return _Prior(-math.inf, math.inf, math.log10(median), math.log10(factor), True)


class _Priors:
    """Independent priors, for rows of coordinates."""

    def __init__(self, priors: Mapping):
        self.names = [str(n) for n in priors]
        self.priors = list(priors.values())
        if not self.priors or not all(isinstance(p, _Prior) for p in self.priors):
            raise ValueError("priors: a mapping name -> Uniform, LogUniform, Normal or LogNormal")
        self.low, self.high, self.mean, self.std = (
            np.array([getattr(p, k) for p in self.priors]) for k in ("low", "high", "mean", "std")
        )
        self.normal = np.isfinite(self.std)

    def draw(self, rng, n: int) -> np.ndarray:
        out = np.empty((n, len(self.priors)))
        for j, p in enumerate(self.priors):
            if not self.normal[j]:
                out[:, j] = rng.uniform(p.low, p.high, n)
                continue
            z = rng.normal(p.mean, p.std, n)
            for _ in range(10000):
                bad = (z < p.low) | (z > p.high)
                if not bad.any():
                    break
                z[bad] = rng.normal(p.mean, p.std, int(bad.sum()))
            out[:, j] = z
        return out

    def log_density(self, z) -> np.ndarray:
        """Up to a constant; minus infinity outside."""
        inside = np.all((z >= self.low) & (z <= self.high), axis=1)
        k = self.normal
        d = -0.5 * np.sum(((z[:, k] - self.mean[k]) / self.std[k]) ** 2, axis=1)
        return np.where(inside, d, -np.inf)

    def values(self, z) -> np.ndarray:
        return np.stack([p.value(z[:, j]) for j, p in enumerate(self.priors)], axis=1)


@dataclass
class Posterior:
    """The samples of the parameters ``names`` (rows of ``samples``, all of the same weight),
    their ``log_likelihood`` and the independent run that gave each (``run``); the logarithm of
    the evidence of the model and its standard error over the runs; ``rhat`` of each parameter
    (see the module); the number of ``evaluations`` of the likelihood and the steps of ``t``."""

    names: list
    samples: np.ndarray
    log_likelihood: np.ndarray
    log_density: np.ndarray
    run: np.ndarray
    log_evidence: float
    log_evidence_error: float
    rhat: dict
    evaluations: int
    steps: list = field(default_factory=list)

    def __getitem__(self, name: str) -> np.ndarray:
        """The samples of one parameter."""
        return self.samples[:, self.names.index(name)]

    def mean(self) -> dict:
        return dict(zip(self.names, self.samples.mean(axis=0).tolist(), strict=True))

    def std(self) -> dict:
        return dict(zip(self.names, self.samples.std(axis=0, ddof=1).tolist(), strict=True))

    def quantile(self, q) -> dict:
        """The quantiles ``q`` (one, or several) of each parameter."""
        return {n: np.quantile(self[n], q) for n in self.names}

    def best(self) -> dict:
        """The sample of the largest posterior density (in the coordinates of the priors: the
        logarithm of a :class:`LogUniform` parameter)."""
        i = int(np.argmax(self.log_density))
        return dict(zip(self.names, self.samples[i].tolist(), strict=True))

    def correlation(self) -> np.ndarray:
        """The correlations of the ranks of the parameters (Spearman's)."""
        ranks = np.argsort(np.argsort(self.samples, axis=0), axis=0).astype(float)
        return np.atleast_2d(np.corrcoef(ranks, rowvar=False))

    def predict(self, model: Callable, q=(0.05, 0.5, 0.95), *, draws: int = 200,
                seed: int = 0) -> np.ndarray:  # fmt: skip
        """The quantiles ``q`` of ``model(parameters)`` (a mapping name -> value) over ``draws``
        samples: the band of a curve that the uncertainty of the parameters leaves, without
        the noise of its measure. Rows: the quantiles."""
        rng = np.random.default_rng(seed)
        n = len(self.samples)
        pick = rng.choice(n, min(int(draws), n), replace=False)
        rows = [np.asarray(model(dict(zip(self.names, self.samples[i].tolist(), strict=True))),
                           dtype=float) for i in pick]  # fmt: skip
        return np.nanquantile(np.stack(rows), q, axis=0)

    def table(self) -> str:
        """A text table: median, 90 % interval, rhat."""
        lines = [f"{'parameter':>14s} {'median':>11s} {'5 %':>11s} {'95 %':>11s} {'rhat':>6s}"]
        for name in self.names:
            a, m, b = np.quantile(self[name], (0.05, 0.5, 0.95))
            lines.append(f"{name:>14s} {m:11.4g} {a:11.4g} {b:11.4g} {self.rhat[name]:6.3f}")
        lines.append(f"log evidence {self.log_evidence:.2f} +- {self.log_evidence_error:.2f} "
                     f"({len(self.samples)} samples, {self.evaluations} evaluations)")  # fmt: skip
        return "\n".join(lines)


def _temper(ll, t: float, share: float) -> float:
    """The next exponent of the likelihood: that at which the effective share of the weights
    ``exp((t' - t) ll)`` falls to ``share``."""
    top = ll.max()

    def effective(step):
        w = np.exp(step * (ll - top))
        return w.sum() ** 2 / (w @ w) / len(ll)

    if effective(1.0 - t) >= share:
        return 1.0
    a, b = 0.0, 1.0 - t
    for _ in range(60):
        m = 0.5 * (a + b)
        a, b = (m, b) if effective(m) >= share else (a, m)
    return t + max(a, 1e-12)


def _run(loglik, priors: _Priors, rng, n: int, moves: int, share: float, forget: float,
         on_step=None):  # fmt: skip
    """One population: its coordinates, log-likelihoods and log-priors, the log-evidence, the
    evaluations and the steps (exponent, acceptance, moves)."""
    d = len(priors.names)
    z = priors.draw(rng, n)
    ll = loglik(z)
    evaluations = n
    if not np.isfinite(ll).any():
        raise ValueError("infer: the model fails on every draw of the prior")
    lp = priors.log_density(z)
    t, logz, steps, scale = 0.0, 0.0, [], 1.0
    while t < 1.0:
        new = _temper(ll, t, share)
        top = ll.max()
        w = np.exp((new - t) * (ll - top))
        logz += (new - t) * top + math.log(w.mean())
        t = new
        w /= w.sum()
        # the covariance of the weighted population, then its systematic resampling
        mean = w @ z
        cov = (w[:, None] * (z - mean)).T @ (z - mean)
        cov += 1e-12 * np.diag(np.maximum(np.diag(cov), 1e-300))
        pick = np.searchsorted(np.cumsum(w), (rng.random() + np.arange(n)) / n).clip(0, n - 1)
        z, ll, lp = z[pick], ll[pick], lp[pick]
        chol = np.linalg.cholesky(cov)
        start = z.copy()
        # the last step goes on until the population is as good as independent of its start
        target = forget if t < 1.0 else 0.95
        accepted = []
        for k in range(moves if t < 1.0 else 4 * moves):
            step = 2.38 / math.sqrt(d) * scale
            trial = z + step * rng.normal(size=(n, d)) @ chol.T
            tp = priors.log_density(trial)
            tl = np.full(n, -np.inf)
            ok = np.isfinite(tp)
            if ok.any():
                tl[ok] = loglik(trial[ok])
                evaluations += int(ok.sum())
            keep = np.log(rng.random(n)) < t * (tl - ll) + tp - lp
            z[keep], ll[keep], lp[keep] = trial[keep], tl[keep], tp[keep]
            rate = keep.mean()
            accepted.append(rate)
            scale = float(np.clip(scale * math.exp((rate - _ACCEPTANCE) / math.sqrt(k + 1)),
                                  1e-3, 10.0))  # fmt: skip
            # the mean square distance to the start, of 2 d between independent draws
            gone = np.linalg.solve(chol, (z - start).T)
            if k >= 4 and np.mean(np.sum(gone**2, axis=0)) > 2.0 * d * target:
                break
        steps.append((t, float(np.mean(accepted)), len(accepted)))
        if on_step is not None:
            on_step(t)
    return z, ll, lp, logz, evaluations, steps


def sample(log_likelihood: Callable, priors: Mapping, *, particles: int = 500, runs: int = 4,
           moves: int = 100, share: float = 0.5, forget: float = 0.5, workers: int = 1,
           vectorized: bool = False, seed: int | None = 0,
           callback: Callable[[int, float], None] | None = None) -> Posterior:  # fmt: skip
    """The posterior of the parameters of ``priors`` (name -> prior) under a log-likelihood, a
    function of a mapping name -> value (minus infinity or NaN: impossible); ``vectorized``: of a
    mapping name -> array, the values of several sets at once, returning as many.

    ``runs`` independent populations of ``particles`` (some 20 per parameter or more), at most
    ``moves`` of the random walk at each step (four times as many at the last), ``share`` the
    part of the population that a step keeps effective, ``forget`` the square distance that the
    moves go before the next one, relative to that of independent draws; ``workers``: threads
    that evaluate the log-likelihoods (of use where the model releases the interpreter, as the
    compiled kernels do). ``callback(run, t)`` after each step (it may raise
    :class:`~morphogen.stopping.Stopped`)."""
    prior = _Priors(priors)
    if particles < 10 or runs < 1 or moves < 1 or not 0.0 < share < 1.0:
        raise ValueError("sample: particles >= 10, runs >= 1, moves >= 1 and share in (0, 1)")
    names = prior.names

    def rows(x):
        if vectorized:
            return log_likelihood({name: x[:, j] for j, name in enumerate(names)})
        return [log_likelihood(dict(zip(names, row, strict=True))) for row in x.tolist()]

    pool = ThreadPoolExecutor(workers) if workers > 1 else None

    def loglik(z):
        x = prior.values(z)
        if pool is None or len(x) < 2 * workers:
            out = np.asarray(rows(x), dtype=float)
        else:
            parts = pool.map(rows, np.array_split(x, 4 * workers) if len(x) > 8 * workers
                             else np.array_split(x, workers))  # fmt: skip
            out = np.concatenate([np.asarray(p, dtype=float) for p in parts])
        return np.where(np.isnan(out), -np.inf, out)

    seeds = np.random.SeedSequence(seed).spawn(runs)
    results = []
    try:
        for r, s in enumerate(seeds):
            tell = None if callback is None else (lambda t, r=r: callback(r, t))
            results.append(_run(loglik, prior, np.random.default_rng(s), int(particles),
                                int(moves), float(share), float(forget), tell))  # fmt: skip
    finally:
        if pool is not None:
            pool.shutdown()
    z = np.concatenate([r[0] for r in results])
    ll = np.concatenate([r[1] for r in results])
    lp = np.concatenate([r[2] for r in results])
    evidence = np.array([r[3] for r in results])
    means = np.array([r[0].mean(axis=0) for r in results])
    within = np.mean([r[0].var(axis=0, ddof=1) for r in results], axis=0)
    between = means.var(axis=0, ddof=1) if runs > 1 else np.full(len(names), np.nan)
    rhat = np.sqrt(1.0 + between / np.maximum(within, 1e-300))
    top = evidence.max()
    mean = top + math.log(np.mean(np.exp(evidence - top)))
    error = float(evidence.std(ddof=1) / math.sqrt(runs)) if runs > 1 else math.nan
    return Posterior(names, prior.values(z), ll, ll + lp, np.repeat(np.arange(runs), particles),
                     float(mean), error, dict(zip(names, rhat.tolist(), strict=True)),
                     int(sum(r[4] for r in results)), [r[5] for r in results])  # fmt: skip


def gaussian(predictions, data, noise, scale) -> np.ndarray:
    """The log-likelihood of the rows of ``predictions`` for independent errors of standard
    deviations ``noise * scale`` (``noise``: one value or one per row)."""
    p = np.atleast_2d(np.asarray(predictions, dtype=float))
    s = np.reshape(noise, (-1, 1)) * scale
    out = -0.5 * np.sum(((p - data) / s) ** 2, axis=1) - np.sum(
        np.log(np.broadcast_to(s, p.shape)), axis=1
    )
    return out - 0.5 * p.shape[1] * math.log(2.0 * math.pi)


def _noise(priors: Mapping, noise) -> tuple[dict, float | None]:
    priors = dict(priors)
    if NOISE in priors:
        raise ValueError(f"priors: {NOISE!r} is the name of the unknown noise")
    if isinstance(noise, _Prior):
        if not noise.log and not noise.low >= 0.0:
            raise ValueError("noise: a prior of positive values")
        priors[NOISE] = noise
        return priors, None
    if not (math.isfinite(float(noise)) and float(noise) > 0.0):
        raise ValueError("noise: a positive number, or a prior")
    return priors, float(noise)


def infer(model: Callable, data, priors: Mapping, *, noise=0.05, scale=None,
          vectorized: bool = False, **options) -> Posterior:  # fmt: skip
    """The posterior of the parameters of ``priors`` (name -> prior) given the measures
    ``data`` of ``model(parameters)``, an array of the same length for a mapping name -> value
    (``vectorized``: rows for a mapping name -> array); a prediction that is not finite is
    impossible.

    ``noise``: the standard deviation of the errors relative to the ``scale`` of each measure
    (by default its absolute value), or a prior: it is then a parameter of its own, named
    ``noise``. ``options``: those of :func:`sample`."""
    y = np.asarray(data, dtype=float).ravel()
    s = np.abs(y) if scale is None else np.broadcast_to(np.asarray(scale, float), y.shape)
    if not (y.size and np.isfinite(y).all() and np.isfinite(s).all() and (s > 0.0).all()):
        raise ValueError("infer: finite measures and positive scales (give scale where a measure "
                         "is zero)")  # fmt: skip
    priors, known = _noise(priors, noise)

    def loglik(x):
        x = dict(x)
        sigma = x.pop(NOISE) if known is None else known
        p = np.asarray(model(x), dtype=float)
        if p.shape[-1:] != y.shape:
            raise ValueError(f"infer: the model gives {p.shape}, the measures are {y.shape}")
        with np.errstate(all="ignore"):
            out = gaussian(p, y, sigma, s)
        return out if vectorized else float(out[0])

    return sample(loglik, priors, vectorized=vectorized, **options)


def infer_behaviour(law, experiments, priors: Mapping | None = None, *, free=None,
                    bounds: dict | None = None, span: float = 1.0, points: int = 10,
                    noise=None, **options) -> Posterior:  # fmt: skip
    """The posterior of the parameters of a behaviour of bricks given its tests, as
    :func:`~morphogen.behaviours.calibration.calibrate` takes them: ``priors`` (name -> prior),
    or uniform ones over ``bounds`` or ``span`` decades about the values of the ``law`` for the
    parameters ``free`` (logarithms of the positive ones). Each test counts by ``points`` of its
    measures at most, evenly spaced; the errors are relative to its largest one, by the
    ``noise`` (by default unknown between 0.5 % and 30 %)."""
    from morphogen.behaviours.bricks import Behaviour
    from morphogen.behaviours.calibration import (
        _experiments,
        _Problem,
        _Space,
        _space,
        default_free,
    )

    law = Behaviour.from_config(law)
    experiments = _experiments(experiments)
    if priors is None:
        names = list(free) if free is not None else default_free(law)
        s = _space(law, names, bounds, span)
        priors = {n: _Prior(float(a), float(b), 0.0, math.inf, bool(g))
                  for n, g, a, b in zip(names, s.log, s.lower, s.upper, strict=True)}  # fmt: skip
    elif free is not None or bounds is not None:
        raise ValueError("infer_behaviour: priors, or free and bounds")
    names = list(priors)
    unknown = sorted(set(names) - set(law.parameters()))
    if unknown:
        raise ValueError(f"infer_behaviour: the law has no parameter {unknown}")
    n = len(names)
    problem = _Problem(law, experiments,
                       _Space(names, np.zeros(n, bool), np.zeros(n), np.ones(n)))  # fmt: skip
    keep, y, s = [], [], []
    for _, _, measured, largest, _ in problem.data:
        i = np.unique(np.linspace(0, len(measured) - 1, min(int(points), len(measured))).round())
        keep.append(i.astype(int))
        y.append(measured[keep[-1]])
        s.append(np.full(len(i), largest))

    def model(x):
        sets = np.stack([np.asarray(x[name], dtype=float) for name in names], axis=1)
        with np.errstate(over="ignore"):  # powers of ten that the problem does not use here
            found = problem.model(sets)
        return np.concatenate([v[:, i] for v, i in zip(found, keep, strict=True)], axis=1)

    noise = LogUniform(0.005, 0.3) if noise is None else noise
    return infer(model, np.concatenate(y), priors, noise=noise, scale=np.concatenate(s),
                 vectorized=True, **options)  # fmt: skip
