"""Identification of behaviours of bricks on tests: the parameters of an assembly
(:func:`calibrate`) and the assembly itself (:func:`discover`).

:func:`calibrate` finds the parameters whose responses to the tests
(:class:`~morphogen.behaviours.experiments.Experiment`) are closest to the measures in the
least-squares sense: the gaps relative to the largest measured value of each test, each
test counted by its weight whatever its number of points (the optimization of the
material point simulators, Besson et al. 2010, chapter 10). The trust-region method of
:func:`scipy.optimize.least_squares` works on the logarithms of the positive parameters
(within ``span`` decades of their starting values); its Jacobian by finite differences
evaluates all the perturbed sets of parameters at once, in parallel, by the compiled
kernels. The result tells how well each parameter is determined: the standard errors of
the linearized model and the correlations between parameters (a correlation near ±1:
the tests do not tell the two apart).

:func:`discover` searches the bricks: from an elasticity (its modulus read on the first
points), it adds at each round the brick that best explains the tests (a yield stress, an
isotropic or kinematic hardening term, a viscous flow, a creep mechanism, a dashpot in
series, a Kelvin unit: these two of the Poisson's ratio of the elasticity, as in the
rheological formulas), each candidate calibrated, and stops when no brick lowers the
information criterion
(Bayesian, ``bic``; corrected Akaike, ``aicc``) or the error by a share ``min_gain``:
the simplest assembly that explains the data (forward selection, as for the regressions
of statistics; Schwarz 1978, Hurvich & Tsai 1989).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from morphogen.behaviours.bricks import (
    ArmstrongFrederick,
    Behaviour,
    BurletCailletaud,
    Chain,
    Isotropic,
    Kelvin,
    Linear,
    Mechanism,
    Norton,
    Plastic,
    Prager,
    ShearBulk,
    Voce,
)
from morphogen.behaviours.experiments import Experiment


def _experiments(experiments) -> list[Experiment]:
    if isinstance(experiments, (Experiment, dict, str)):
        experiments = [experiments]
    out = [Experiment.from_config(e) for e in experiments]
    if not out:
        raise ValueError("calibration: at least one test")
    for e in out:
        if not e.observed.any():
            raise ValueError(f"calibration: the test {e.label()!r} has no measured value")
    return out


def default_free(law: Behaviour) -> list[str]:
    """The parameters calibrated by default: all those of the behaviour but the Poisson's
    ratios, the expansion and those at zero (a threshold left out)."""
    out = []
    for name, value in law.parameters().items():
        last = name.rsplit(".", 1)[-1]
        if last in ("nu", "alpha_th") or value == 0.0:
            continue
        if last.startswith(("h11", "h22", "h33", "h12", "h23", "h31")):
            continue  # Hill's coefficients: one uniaxial test does not tell them
        out.append(name)
    return out


@dataclass
class _Space:
    """The coordinates of the optimization: the logarithms (base 10) of the positive
    parameters, the others as they are."""

    names: list
    log: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    def values(self, x) -> dict:
        x = np.asarray(x, dtype=float)
        v = np.where(self.log, 10.0**x, x)
        return dict(zip(self.names, v.tolist(), strict=True))

    def coordinates(self, values: dict) -> np.ndarray:
        v = np.array([values[n] for n in self.names], dtype=float)
        return np.where(self.log, np.log10(np.where(self.log, v, 1.0)), v)


def _space(law: Behaviour, free: list[str], bounds: dict | None, span: float) -> _Space:
    start = law.parameters()
    where = law.parameter_bricks()
    bounds = dict(bounds or {})
    log, lo, hi = [], [], []
    for name in free:
        v = start[name]
        brick, attr = where[name]
        if name in bounds:
            a, b = (float(u) for u in bounds[name])
            if not a < b:
                raise ValueError(f"calibration: bounds of {name}: lower < upper")
            if a > 0:
                log.append(True)
                lo.append(math.log10(a))
                hi.append(math.log10(b))
            else:
                log.append(False)
                lo.append(a)
                hi.append(b)
            continue
        if isinstance(brick, BurletCailletaud) and attr == "eta":
            log.append(False)
            lo.append(0.0)
            hi.append(1.0)
        elif v > 0:
            log.append(True)
            lo.append(math.log10(v) - span)
            hi.append(math.log10(v) + span)
        else:
            if v == 0.0:
                raise ValueError(f"calibration: {name} is zero: give its bounds")
            log.append(False)
            lo.append(v * 10.0**span)
            hi.append(-v * 10.0**span)
    return _Space(list(free), np.array(log), np.array(lo), np.array(hi))


@dataclass
class Calibration:
    """The parameters found: the behaviour with them (``law``) and the starting one, the
    parameters calibrated (``free``) with their starting and final values, the tests and
    the responses to them (with the parameters found, and with the starting ones), the
    relative root mean square gap of each test (to its largest measured value) and of all
    (weighted), before and after, the standard errors of the parameters and their
    correlations (of the linearized model at the solution), the number of measured points
    and of simulations of a test, and whether the optimization converged."""

    law: Behaviour
    initial: Behaviour
    free: list
    values: dict
    start: dict
    experiments: list
    responses: list
    initial_responses: list
    errors: list
    error: float
    initial_errors: list
    initial_error: float
    standard_errors: dict
    correlation: np.ndarray
    n_points: int
    evaluations: int
    success: bool = True
    message: str = ""
    method: str = "trust_region"

    @property
    def k(self) -> int:
        return len(self.free)

    def criterion(self, kind: str = "bic") -> float:
        """An information criterion of the fit (lower is better): ``bic`` (Schwarz),
        ``aic`` or ``aicc`` (Akaike, corrected for small samples), with the weighted mean
        of the squares of the relative gaps as the variance of the residuals."""
        n, k = self.n_points, self.k + 1  # the variance of the residuals counts
        mse = max(self.error**2, 1e-300)
        fit = n * math.log(mse)
        if kind == "bic":
            return fit + k * math.log(n)
        if kind == "aic":
            return fit + 2 * k
        if kind == "aicc":
            return fit + 2 * k + (2 * k * (k + 1) / (n - k - 1) if n - k - 1 > 0 else math.inf)
        raise ValueError("criterion: bic, aic or aicc")

    def poorly_determined(self, limit: float = 0.5) -> list[str]:
        """The parameters whose relative standard error exceeds ``limit`` (the tests do
        not tell them)."""
        out = []
        for name in self.free:
            se, v = self.standard_errors.get(name, math.inf), self.values[name]
            if not math.isfinite(se) or (v != 0 and abs(se / v) > limit):
                out.append(name)
        return out

    def correlated(self, limit: float = 0.95) -> list[tuple[str, str, float]]:
        """The pairs of parameters whose correlation exceeds ``limit`` in absolute value."""
        out = []
        c = self.correlation
        for i in range(self.k):
            for j in range(i + 1, self.k):
                if math.isfinite(c[i, j]) and abs(c[i, j]) > limit:
                    out.append((self.free[i], self.free[j], float(c[i, j])))
        return out

    def table(self) -> str:
        """A text table of the parameters: start, value found, standard error."""
        lines = [f"{'parameter':>12s} {'start':>12s} {'found':>12s} {'std error':>12s}"]
        for name in self.free:
            se = self.standard_errors.get(name, math.nan)
            lines.append(f"{name:>12s} {self.start[name]:12.5g} {self.values[name]:12.5g} "
                         f"{se:12.3g}")  # fmt: skip
        lines.append(f"relative error {self.initial_error:.4g} -> {self.error:.4g} "
                     f"({self.n_points} points, {self.evaluations} simulations, "
                     f"{self.method.replace('_', ' ')})")  # fmt: skip
        for e, before, after in zip(self.experiments, self.initial_errors, self.errors,
                                    strict=True):  # fmt: skip
            lines.append(f"  {e.label()}: {before:.4g} -> {after:.4g}")
        bad = self.poorly_determined()
        if bad:
            lines.append(f"poorly determined: {', '.join(bad)}")
        for a, b, c in self.correlated():
            lines.append(f"correlated: {a} and {b} ({c:+.3f})")
        return "\n".join(lines)

    def summary(self) -> dict:
        return {
            "law": self.law.to_config(),
            "description": self.law.describe(),
            "free": list(self.free),
            "start": {k: self.start[k] for k in self.free},
            "values": dict(self.values),
            "standard_errors": dict(self.standard_errors),
            "errors": dict(zip([e.label() for e in self.experiments], self.errors, strict=True)),
            "error": self.error,
            "initial_error": self.initial_error,
            "bic": self.criterion("bic"),
            "aicc": self.criterion("aicc"),
            "points": self.n_points,
            "simulations": self.evaluations,
            "method": self.method,
            "success": self.success,
            "poorly_determined": self.poorly_determined(),
            "correlated": [list(c) for c in self.correlated()],
        }


class _Problem:
    """The residuals of a behaviour on tests, for rows of parameters at once."""

    def __init__(self, law: Behaviour, experiments: list[Experiment], space: _Space):
        self.law, self.experiments, self.space = law, experiments, space
        self.tables = law.compile()
        total = sum(e.weight for e in experiments)
        self.data = []
        for e in experiments:
            seen = e.observed
            measured = np.asarray(e.measured, dtype=float)[seen]
            scale = float(np.max(np.abs(measured))) or 1.0
            factor = math.sqrt(e.weight / total / seen.sum()) / scale
            self.data.append((e, seen, measured, scale, factor))
        self.n_points = int(sum(seen.sum() for _, seen, *_ in self.data))
        self.evaluations = 0

    def pars(self, xs) -> np.ndarray:
        rows = []
        for x in np.atleast_2d(xs):
            rows.append(self.law.with_parameters(self.space.values(x)).compile().par)
        return np.array(rows)

    def model(self, xs) -> list[np.ndarray]:
        """The compared responses of each test (sets x observed points), NaN where the
        integration failed."""
        pars = self.pars(xs)
        self.evaluations += pars.shape[0] * len(self.experiments)
        out = []
        for e, seen, *_ in self.data:
            strains, stresses, _, _ = e.simulate(self.tables, pars)
            values = (stresses if e.control == "strain" else strains)[:, :, e.index]
            out.append(values[:, seen])
        return out

    def residuals(self, xs) -> np.ndarray:
        """The weighted relative gaps (sets x points); a failed point counts as a zero
        response."""
        parts = []
        for (_, _, measured, _, factor), values in zip(self.data, self.model(xs), strict=True):
            gap = np.where(np.isfinite(values), values - measured, -measured)
            parts.append(factor * gap)
        return np.concatenate(parts, axis=1)

    def errors(self, xs) -> tuple[list[float], float]:
        """The relative root mean square gap of each test and the weighted one of all."""
        r = self.residuals(xs)[0]
        out, start = [], 0
        total = sum(e.weight for e in self.experiments)
        for _, seen, _, scale, factor in self.data:
            n = int(seen.sum())
            gap = r[start : start + n] / factor
            out.append(float(np.sqrt(np.mean(gap**2))) / scale)
            start += n
        weighted = math.sqrt(sum(e.weight / total * err**2 for e, err in
                                 zip(self.experiments, out, strict=True)))  # fmt: skip
        return out, weighted


#: The optimizers of :func:`calibrate`
METHODS = ("trust_region", "nelder_mead", "evolution")


def calibrate(law, experiments, free=None, *, bounds: dict | None = None, span: float = 3.0,
              method: str = "trust_region", max_evaluations: int | None = None,
              step: float = 1e-6, seed: int | None = 0,
              callback: Callable[[int, float], None] | None = None) -> Calibration:  # fmt: skip
    """The parameters ``free`` (names of :meth:`~morphogen.behaviours.bricks.Behaviour.
    parameters`; by default :func:`default_free`) of the behaviour ``law`` whose responses
    to the ``experiments`` are closest to their measures (see the module); ``bounds``:
    ``name -> (lower, upper)`` (a parameter at zero needs them), ``span``: the decades
    about the starting values otherwise. ``method`` (:data:`METHODS`; the optimizers of
    identification, as Z-set's): ``"trust_region"``, the reflective trust region of
    :func:`scipy.optimize.least_squares` (a Levenberg-Marquardt method within bounds, its
    Jacobian by finite differences); ``"nelder_mead"``, the simplex of Nelder and Mead
    (no derivatives: responses that are not smooth); ``"evolution"``, the differential
    evolution of Storn and Price over the whole box of the bounds (a global search that
    escapes the local minima; its populations evaluated at once by the kernels, ``seed``
    its random draws), its best then polished by the trust region. ``max_evaluations``:
    of the gap (by default 100; 200 per free parameter for the simplex, 500 for the
    evolution, besides its polish); ``callback(evaluation, error)`` after each (it may
    raise :class:`~morphogen.stopping.Stopped`)."""
    from scipy.optimize import differential_evolution, least_squares, minimize

    if method not in METHODS:
        raise ValueError(f"calibration: method among {METHODS}, got {method!r}")
    law = Behaviour.from_config(law)
    exps = _experiments(experiments)
    start = law.parameters()
    free = default_free(law) if free is None else list(free)
    unknown = [n for n in free if n not in start]
    if unknown:
        raise ValueError(f"calibration: unknown parameters {unknown}; the behaviour has "
                         f"{', '.join(start)}")  # fmt: skip
    if not free:
        raise ValueError("calibration: no parameter to calibrate")
    space = _space(law, free, bounds, span)
    problem = _Problem(law, exps, space)
    x0 = np.clip(space.coordinates(start), space.lower, space.upper)
    cache: dict = {}
    count = [0]

    def evaluate(x):
        key = np.asarray(x, dtype=float).tobytes()
        if key not in cache:
            cache.clear()
            r = problem.residuals(x)[0]
            cache[key] = r
            count[0] += 1
            if callback is not None:
                callback(count[0], float(np.sqrt(np.sum(r**2))))
        return cache[key]

    def jacobian(x):
        r0 = evaluate(x)
        h = step**0.5 * np.maximum(1.0, np.abs(x))
        h = np.where(x + h > space.upper, -h, h)
        xs = x[None, :] + np.diag(h)
        rs = problem.residuals(xs)
        return ((rs - r0[None, :]) / h[:, None]).T

    best = [math.inf]

    def population(xs):  # the squared gaps of sets of parameters (columns), at once
        r = problem.residuals(np.asarray(xs, dtype=float).T)
        f = np.sum(r**2, axis=1)
        count[0] += f.size
        best[0] = min(best[0], float(np.min(f)))
        if callback is not None:
            callback(count[0], math.sqrt(best[0]))
        return f

    def trust_region(start, budget):
        return least_squares(evaluate, start, jac=jacobian, bounds=(space.lower, space.upper),
                             method="trf", x_scale="jac", max_nfev=int(budget), ftol=1e-10,
                             xtol=1e-10, gtol=1e-10)  # fmt: skip

    k = len(free)
    initial_errors, initial_error = problem.errors(x0)
    if method == "trust_region":
        result = trust_region(x0, max_evaluations or 100)
        x, jac, success, message = result.x, result.jac, result.success, result.message
    elif method == "nelder_mead":
        result = minimize(lambda x: float(np.sum(evaluate(x) ** 2)), x0, method="Nelder-Mead",
                          bounds=list(zip(space.lower, space.upper, strict=True)),
                          options={"maxfev": int(max_evaluations or 200 * k), "xatol": 1e-8,
                                   "fatol": 1e-14, "adaptive": k > 3})  # fmt: skip
        x, success, message = result.x, result.success, result.message
        jac = jacobian(x)
    else:
        budget = int(max_evaluations or 500 * k)
        size = 15  # the population: 15 sets per free parameter
        found = differential_evolution(
            population, list(zip(space.lower, space.upper, strict=True)),
            maxiter=max(1, budget // (size * k) - 1), popsize=size, seed=seed, tol=1e-8,
            polish=False, vectorized=True, updating="deferred", init="sobol", x0=x0,
        )  # fmt: skip
        result = trust_region(found.x, 100)
        x, jac, success = result.x, result.jac, result.success
        message = f"{found.message}; polished: {result.message}"
    values = space.values(x)
    fitted = law.with_parameters(values)
    errors, error = problem.errors(x)
    se, corr = _uncertainties(jac, evaluate(x), problem.n_points, space, x)
    return Calibration(
        law=fitted,
        initial=law,
        free=free,
        values=values,
        start={k: start[k] for k in free},
        experiments=exps,
        responses=[e.run(fitted) for e in exps],
        initial_responses=[e.run(law) for e in exps],
        errors=errors,
        error=error,
        initial_errors=initial_errors,
        initial_error=initial_error,
        standard_errors=se,
        correlation=corr,
        n_points=problem.n_points,
        evaluations=problem.evaluations,
        success=bool(success),
        message=str(message),
        method=method,
    )


def _uncertainties(jac, r, n: int, space: _Space, x) -> tuple[dict, np.ndarray]:
    """The standard errors of the parameters and their correlations, of the linearized
    model: ``s^2 (J^T J)^-1`` in the coordinates of the optimization, ``s^2`` the variance
    of the residuals (``n - k`` degrees of freedom)."""
    j = np.asarray(jac, dtype=float)
    k = j.shape[1]
    dof = max(n - k, 1)
    s2 = float(np.sum(np.asarray(r) ** 2)) / dof
    jtj = j.T @ j
    try:
        cov = s2 * np.linalg.pinv(jtj, rcond=1e-12)
    except np.linalg.LinAlgError:
        cov = np.full((k, k), np.nan)
    d = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = cov / np.outer(d, d)
    values = space.values(x)
    se = {}
    for i, name in enumerate(space.names):
        # d value / d x = value ln 10 for a logarithmic coordinate
        factor = abs(values[name]) * math.log(10.0) if space.log[i] else 1.0
        se[name] = float(d[i] * factor) if np.isfinite(d[i]) else math.nan
    return se, corr


# -- the search of the bricks ---------------------------------------------------------------


@dataclass
class Hints:
    """What the tests tell of the scales of the parameters: the modulus of the first
    points, the yield stress at 0.2 % of inelastic strain, the largest stress and
    inelastic strain, the typical strain rate and duration; and whether they tell a time
    (``timed``: a creep, a relaxation, a hold, or rates at least twice apart), without
    which a viscosity cannot be told from a hardening."""

    young: float
    yield_stress: float
    stress: float
    inelastic: float
    rate: float
    duration: float
    timed: bool = True
    #: the bricks that the search may add (names of :data:`MOVES`)
    moves: tuple = ()

    @classmethod
    def of(cls, experiments: list[Experiment]) -> Hints:
        youngs, yields, stresses, inelastic, rates, durations = [], [], [], [], [], []
        timed = False
        for e in experiments:
            t = np.asarray(e.times)
            v = np.asarray(e.values)
            m = np.asarray(e.measured, dtype=float)
            held = np.diff(t)[np.abs(np.diff(v)) <= 1e-9 * max(float(np.max(np.abs(v))), 1e-300)]
            if e.kind in ("creep", "relaxation") or held.sum() > 0.05 * t[-1]:
                timed = True
            seen = np.isfinite(m) & (t > 0)
            strain = v if e.control == "strain" else m
            stress = m if e.control == "strain" else v
            ok = seen & (np.abs(strain) > 0)
            if not ok.any():
                continue
            s, eps = stress[ok], strain[ok]
            secant = np.abs(s / eps)
            youngs.append(float(np.max(secant[: max(3, len(secant) // 20)])))
            stresses.append(float(np.max(np.abs(s))))
            durations.append(float(t[-1]))
            if e.control == "strain":
                rates.append(float(np.max(np.abs(np.diff(v) / np.diff(t)))))
            else:
                ok2 = np.isfinite(m)
                rates.append(float(np.ptp(m[ok2]) / max(t[-1], 1e-300)) or 1e-3)
        if not youngs:
            raise ValueError("discover: the tests measure no strain or stress")
        young = max(youngs)
        for e in experiments:
            v, m = np.asarray(e.values), np.asarray(e.measured, dtype=float)
            ok = np.isfinite(m)
            strain = (v if e.control == "strain" else m)[ok]
            stress = (m if e.control == "strain" else v)[ok]
            ein = np.abs(strain) - np.abs(stress) / young
            inelastic.append(float(np.max(ein)) if ein.size else 0.0)
            above = np.flatnonzero(ein > 2e-3)
            if above.size and e.kind in ("tension", "cyclic", "history"):
                yields.append(float(abs(stress[above[0]])))
        stress = max(stresses)
        return cls(
            young=young,
            yield_stress=min(yields) if yields else 0.5 * stress,
            stress=stress,
            inelastic=max(max(inelastic), 1e-4),
            rate=float(np.median(rates)) if rates else 1e-3,
            duration=max(durations),
            timed=timed or (len(rates) > 1 and max(rates) > 2.0 * min(rates)),
        )


def _first_chain(law: Behaviour) -> Chain:
    return law.chains[0]


def _with_chain(law: Behaviour, chain: Chain) -> Behaviour:
    branches = list(law.branches)
    branches[branches.index(_first_chain(law))] = chain
    return replace(law, branches=tuple(branches))


def _with_mechanism(law: Behaviour, mechanism: Mechanism, index: int = 0) -> Behaviour:
    chain = _first_chain(law)
    mechs = list(chain.mechanisms)
    if index < len(mechs):
        mechs[index] = mechanism
    else:
        mechs.append(mechanism)
    return _with_chain(law, replace(chain, mechanisms=tuple(mechs)))


def _plastic(law: Behaviour):
    """The first mechanism with a yield stress, or None."""
    for m in _first_chain(law).mechanisms:
        if m.yield_stress > 0 or m.isotropic:
            return m
    return None


def _add_plasticity(law, h: Hints):
    """A plastic mechanism: perfectly plastic, or with a first hardening term (the yield
    stress alone rarely explains a curve, and its hardenings need it)."""
    if _plastic(law) is not None:
        return []
    r0 = max(h.yield_stress, 1e-6 * h.stress)
    rise = max(h.stress - r0, 0.05 * h.stress)
    b = 5.0 / h.inelastic
    out = [_with_mechanism(law, Mechanism(r0), 99)]
    if not h.moves or "voce" in h.moves:
        out.append(_with_mechanism(law, Mechanism(r0, isotropic=(Voce(rise, b),)), 99))
    if not h.moves or "armstrong_frederick" in h.moves:
        term = ArmstrongFrederick(rise * b, b)
        out.append(_with_mechanism(law, Mechanism(r0, kinematic=(term,)), 99))
    return out


def _add_linear(law, h: Hints):
    m = _plastic(law)
    if m is None or any(isinstance(t, Linear) for t in m.isotropic):
        return []
    slope = max(h.stress - m.yield_stress, 0.05 * h.stress) / h.inelastic
    i = _first_chain(law).mechanisms.index(m)
    return [_with_mechanism(law, replace(m, isotropic=(*m.isotropic, Linear(slope))), i)]


def _add_voce(law, h: Hints):
    m = _plastic(law)
    if m is None or sum(isinstance(t, Voce) for t in m.isotropic) >= 2:
        return []
    q = max(h.stress - m.yield_stress, 0.05 * h.stress)
    i = _first_chain(law).mechanisms.index(m)
    out = []
    for share, b in ((0.8, 3.0), (0.4, 30.0)):
        term = Voce(share * q, b / h.inelastic)
        out.append(_with_mechanism(law, replace(m, isotropic=(*m.isotropic, term)), i))
    return out


def _add_kinematic(law, h: Hints):
    m = _plastic(law)
    if m is None or sum(isinstance(t, ArmstrongFrederick) for t in m.kinematic) >= 3:
        return []
    amplitude = max(h.stress - m.yield_stress, 0.05 * h.stress)
    i = _first_chain(law).mechanisms.index(m)
    out = []
    for share, d in ((0.5, 3.0), (0.3, 40.0)):
        dd = d / h.inelastic
        term = ArmstrongFrederick(share * amplitude * dd, dd)
        out.append(_with_mechanism(law, replace(m, kinematic=(*m.kinematic, term)), i))
    return out


def _add_prager(law, h: Hints):
    m = _plastic(law)
    if m is None or any(isinstance(t, Prager) for t in m.kinematic):
        return []
    slope = max(h.stress - m.yield_stress, 0.05 * h.stress) / h.inelastic
    i = _first_chain(law).mechanisms.index(m)
    return [_with_mechanism(law, replace(m, kinematic=(*m.kinematic, Prager(0.5 * slope))), i)]


def _add_viscosity(law, h: Hints):
    m = _plastic(law)
    if m is None or m.flow.viscous:
        return []
    i = _first_chain(law).mechanisms.index(m)
    out = []
    for n, share in ((5.0, 0.05), (2.0, 0.2)):
        k = share * h.stress / h.rate ** (1.0 / n)
        out.append(_with_mechanism(law, replace(m, flow=Norton(k, n)), i))
    return out


def _add_creep(law, h: Hints):
    chain = _first_chain(law)
    if any(m.yield_stress == 0 and not m.isotropic for m in chain.mechanisms):
        return []
    rate = max(h.inelastic / h.duration, 1e-30)
    out = []
    for n in (3.0, 1.0):
        k = h.stress / rate ** (1.0 / n)
        out.append(_with_mechanism(law, Mechanism(0.0, flow=Norton(k, n)), 99))
    return out


def _poisson(chain: Chain) -> float:
    """The Poisson's ratio of the viscous units added to a chain: that of its elasticity,
    as in the rheological formulas (the deviatoric 0.5 of the units otherwise)."""
    el = chain.elasticity
    if isinstance(el, ShearBulk) and el.shear > 0 and el.bulk > 0:
        return (3 * el.bulk - 2 * el.shear) / (6 * el.bulk + 2 * el.shear)
    return el.poisson if isinstance(el, Isotropic) else 0.5


def _add_dashpot(law, h: Hints):
    """A linear dashpot in series (the flow of Maxwell's model): a Kelvin unit of zero
    modulus, its viscosity that of the steady rate of the tests."""
    chain = _first_chain(law)
    if any(k.young == 0.0 for k in chain.kelvin):
        return []
    rate = max(h.inelastic / h.duration, 1e-30)
    unit = Kelvin(0.0, h.stress / rate, _poisson(chain))
    return [_with_chain(law, replace(chain, kelvin=(*chain.kelvin, unit)))]


def _add_kelvin(law, h: Hints):
    chain = _first_chain(law)
    if sum(k.young > 0 for k in chain.kelvin) >= 2:
        return []
    out = []
    for delay in (0.2, 0.02):
        unit = Kelvin(h.young, h.young * delay * h.duration, _poisson(chain))
        out.append(_with_chain(law, replace(chain, kelvin=(*chain.kelvin, unit))))
    return out


#: The bricks :func:`discover` may add, by name: functions ``(law, hints) -> [candidates]``
MOVES: dict[str, Callable] = {
    "plasticity": _add_plasticity,
    "linear": _add_linear,
    "voce": _add_voce,
    "armstrong_frederick": _add_kinematic,
    "prager": _add_prager,
    "norton": _add_viscosity,
    "creep": _add_creep,
    "dashpot": _add_dashpot,
    "kelvin": _add_kelvin,
}
#: The bricks of :data:`MOVES` that bring a time (a viscosity)
VISCOUS = ("norton", "creep", "dashpot", "kelvin")


def structure(law: Behaviour) -> str:
    """The bricks of a behaviour in short, without their numbers: ``elastic + mechanism(R0,
    voce, armstrong_frederick, norton) + kelvin``; the same for the same bricks in any
    order (the mechanisms and units of a chain are in series, the hardening terms of a
    mechanism add up)."""
    parts = []
    for b in law.branches:
        if not isinstance(b, Chain):
            parts.append("| dashpot")
            continue
        mechanisms = []
        for m in b.mechanisms:
            terms = ["R0"] if m.yield_stress > 0 else []
            terms += sorted(t.KEY for t in m.isotropic) + sorted(t.KEY for t in m.kinematic)
            if not isinstance(m.flow, Plastic):
                terms.append(m.flow.KEY)
            mechanisms.append(f"mechanism({', '.join(terms)})")
        units = sorted("kelvin" if k.young > 0 else "dashpot" for k in b.kelvin)
        parts.append(" + ".join(["elastic", *sorted(mechanisms), *units]))
    return " | ".join(parts)


@dataclass
class Discovery:
    """The search of the bricks: the calibration of the assembly chosen (``best``), the
    path of the search to it (the calibrations of the assemblies it went through, the
    first the starting one) and every candidate tried (``round``, ``brick`` added,
    ``assembly``, number of ``parameters``, ``error``, ``criterion``)."""

    best: Calibration
    path: list
    tried: list = field(default_factory=list)
    criterion: str = "bic"

    @property
    def law(self) -> Behaviour:
        return self.best.law

    def table(self) -> str:
        lines = [f"{'round':>5s} {'k':>3s} {'error':>9s} {self.criterion:>10s}  assembly"]
        for row in self.tried:
            mark = "*" if row.get("kept") else " "
            lines.append(f"{row['round']:5d} {row['parameters']:3d} {row['error']:9.4g} "
                         f"{row['criterion']:10.4g} {mark}{row['assembly']}")  # fmt: skip
        return "\n".join(lines)

    def summary(self) -> dict:
        return {"best": self.best.summary(), "assembly": structure(self.best.law),
                "path": [structure(c.law) for c in self.path], "tried": list(self.tried),
                "criterion": self.criterion}  # fmt: skip


def discover(experiments, *, start: Behaviour | None = None, moves=None, poisson: float = 0.3,
             criterion: str = "bic", min_gain: float = 0.02, max_rounds: int = 6,
             beam: int = 2, max_evaluations: int = 40,
             callback: Callable[[str], None] | None = None) -> Discovery:  # fmt: skip
    """The bricks, and their parameters, that explain the tests (see the module):
    ``start`` (by default an elasticity of the modulus of the first points and of
    Poisson's ratio ``poisson``), the bricks that may be added (names of :data:`MOVES`;
    by default all, the :data:`VISCOUS` ones only if the tests tell a time: a creep, a
    relaxation, a hold, or several rates), the information ``criterion`` (``bic``,
    ``aicc``) and the share
    ``min_gain`` by which a brick must lower the error. The ``beam`` best assemblies of
    each round are carried to the next (a beam search: a brick that explains much alone
    does not hide a better pair); each candidate is calibrated with
    ``max_evaluations``, the one chosen again to convergence. ``callback(text)`` reports
    the progress."""
    exps = _experiments(experiments)
    hints = Hints.of(exps)
    if moves is None:
        names = [n for n in MOVES if hints.timed or n not in VISCOUS]
    else:
        names = list(moves)
    unknown = [n for n in names if n not in MOVES]
    if unknown:
        raise ValueError(f"discover: unknown bricks {unknown}; among {', '.join(MOVES)}")
    hints = replace(hints, moves=tuple(names))
    if criterion not in ("bic", "aic", "aicc"):
        raise ValueError("discover: criterion bic, aic or aicc")
    law = start if start is not None else Behaviour.chain(Isotropic(hints.young, poisson))
    law = Behaviour.from_config(law)
    first = calibrate(law, exps, max_evaluations=max_evaluations)
    # the elastic start fitted to a whole curve is no guide: the bricks go on its own moduli
    first_base = law if start is None else first.law
    rows = [{"round": 0, "brick": "start", "assembly": structure(law), "parameters": first.k,
             "error": first.error, "criterion": first.criterion(criterion),
             "kept": True}]  # fmt: skip
    if callback:
        callback(f"start ({structure(law)}): error {first.error:.4g}")
    # the beam: (calibration, the law its candidates grow from, its path)
    frontier = [(first, first_base, [first])]
    best, best_path = first, [first]
    seen = {structure(law)}
    for rnd in range(1, int(max_rounds) + 1):
        found: dict = {}
        starts: dict = {}  # the calibrations of each assembly in the round (two starts at most)
        for parent, base, path in frontier:
            for name in names:
                for candidate in MOVES[name](base, hints):
                    key = structure(candidate)
                    if key in seen or starts.get(key, 0) >= 2:
                        continue
                    starts[key] = starts.get(key, 0) + 1
                    try:
                        fit = calibrate(candidate, exps, max_evaluations=max_evaluations)
                    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                        continue
                    value = fit.criterion(criterion)
                    row = {"round": rnd, "brick": name, "assembly": key, "parameters": fit.k,
                           "error": fit.error, "criterion": value}  # fmt: skip
                    rows.append(row)
                    if callback:
                        callback(f"round {rnd}: {key}: error {fit.error:.4g}")
                    gain = 1.0 - fit.error / max(parent.error, 1e-300)
                    if value >= parent.criterion(criterion) or gain < min_gain:
                        continue
                    if key not in found or value < found[key][0].criterion(criterion):
                        found[key] = (fit, row, path)
        ranked = sorted(found.items(), key=lambda kv: kv[1][0].criterion(criterion))
        # the search stops when no assembly of the round explains the tests better than
        # the best one so far: more bricks would only add parameters
        if not ranked or ranked[0][1][0].criterion(criterion) >= best.criterion(criterion):
            break
        frontier = []
        for key, (fit, _, path) in ranked[: max(int(beam), 1)]:
            seen.add(key)
            frontier.append((fit, fit.law, [*path, fit]))
        top_fit, _, top_path = ranked[0][1]
        best, best_path = top_fit, [*top_path, top_fit]
    for row in rows:  # the assemblies of the path chosen
        row["kept"] = row["round"] == 0 or any(
            row["assembly"] == structure(c.law) and row["error"] == c.error for c in best_path
        )
    final = calibrate(best.law, exps, max_evaluations=200) if best is not first else first
    if final.error > best.error:
        final = best
    return Discovery(final, best_path, rows, criterion)


# -- plots -----------------------------------------------------------------------------


def plot(fit, path=None, *, title: str = ""):
    """The measures (markers) and the responses (lines) of a :class:`Calibration` (or of
    a :class:`Discovery`), with the starting responses (dotted), one panel per test; saved
    in ``path`` when it is given. Returns the figure."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    cal = fit.best if isinstance(fit, Discovery) else fit
    n = len(cal.experiments)
    cols = min(n, 3)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.4 * rows), squeeze=False)
    for i, (e, r, r0) in enumerate(zip(cal.experiments, cal.responses, cal.initial_responses,
                                       strict=True)):  # fmt: skip
        ax = axes[i // cols][i % cols]
        x, y, xl, yl = r.axes()
        seen = e.observed
        m = np.asarray(e.measured, dtype=float)
        if e.kind in ("creep", "relaxation"):  # the response against time
            mx, my = np.asarray(e.times), m
        elif e.control == "strain":
            mx, my = np.asarray(e.values), m
        else:
            mx, my = m, np.asarray(e.values)
        ax.plot(mx[seen], my[seen], "o", ms=3.0, color="#4b5563", label="measured")
        x0, y0, *_ = r0.axes()
        ax.plot(x0, y0, ":", color="#9ca3af", lw=1.0, label="start")
        ax.plot(x, y, "-", color="#2563eb", lw=1.8, label="calibrated")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(f"{e.label()} ({cal.errors[i]:.2%})", fontsize=9)
        if e.kind in ("creep", "relaxation") and np.all(np.asarray(e.times)[1:] > 0):
            ax.set_xscale("log")
        ax.grid(alpha=0.3)
        if ax.get_xscale() == "linear":
            ax.xaxis.set_major_locator(MaxNLocator(5))
        if i == 0:
            ax.legend(fontsize=7)
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=130)
    return fig


__all__ = [
    "MOVES",
    "VISCOUS",
    "Calibration",
    "Discovery",
    "Hints",
    "calibrate",
    "default_free",
    "discover",
    "plot",
]
