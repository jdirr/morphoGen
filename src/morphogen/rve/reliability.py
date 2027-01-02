"""Design of random microstructures for a probability of failure.

A random model gives, for one set of parameters, a distribution of each property and not a
value: two volumes of the same parameters differ. A design on the means misses its
requirement about once in two. The parameters sought here are the best ones (the least
material, say) for which the requirement is missed by at most a given share of the volumes.

**The laws of the properties** (:func:`fit_laws`). For the parameters ``x``, a property (or
its logarithm) is ``z = f(x) + sigma(x, V) e``, ``e`` standard normal: ``f`` a Gaussian
process of constant mean, and the scatter of the realizations

    log sigma(x, V) = a_0 + sum_r sum_j a_rj t_j^r - (gamma / 2) log(V / V_0),

``t`` the parameters scaled to ``[0, 1]`` (the polynomial of Ozbayram, Olivier & Graham-Brady
2024, which Park et al. 2026 apply to spinodoids), ``V`` the volume of the realizations and
``gamma`` the exponent of the scaling law ``D^2(V) = K V^-gamma`` of the statistical theory
of the representative volume (Kanit et al. 2003; Dirrenberger et al. 2014;
:mod:`morphogen.rve.scaling`): 1 for a finite integral range, otherwise given or fitted to
realizations of several volumes. One realization per point is enough: the scatter is read
in the residuals of the neighbouring points, by the largest marginal likelihood of the data
over the lengths of ``f`` and the coefficients ``a`` together (with weak normal priors on the
logarithms of the former and on the latter, and the exact derivatives). The properties of a
volume are correlated, and so are their residuals: their correlation matrix is that of the
normalized leave-one-out residuals.

**The probability of failure** (:meth:`PropertyLaws.failure`). Each :class:`Requirement`, a
bound on a property or on the ratio of two, is a half-space of the normal variables ``z``,
of reliability index ``beta_k = E[g_k] / sd(g_k)``. One requirement fails with the
probability ``Phi(-beta)``; for several, the union of the failures is exact for two (the
bivariate normal distribution) and taken at Ditlevsen's (1979) upper bound beyond. No
sampling is needed.

**The error of the laws.** They are fitted to a few realizations, and a design chosen on
them takes advantage of their errors. With ``confidence``, the probability of failure is not
that of the fitted laws but its quantile over the errors of ``f`` (the variance of the
Gaussian process) and of ``log sigma`` (the inverse of the Fisher information of the
coefficients): the analogue of the tolerance limits of a normal sample.

**The design** (:func:`design`): the least cost among the parameters whose probability of
failure is below the target, for volumes of a given size, by a search on the laws (Sobol
points, then boxes that shrink about the best ones); :meth:`PropertyLaws.reliable_volume`
turns the question round: the smallest volume for which given parameters are reliable.
:func:`check` counts the failures of fresh realizations, with the interval of Clopper &
Pearson (1934), and :func:`design_by_rounds` adds realizations about the design, fits the
laws again and repeats.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy import linalg, optimize, stats
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

KERNELS = ("matern", "gaussian")
#: The variance of the constant mean of the Gaussian process, in those of the data
_MEAN_VARIANCE = 100.0
#: The standard deviations of the normal priors: of the logarithms of the lengths and of
#: the amplitude, of the coefficients of the scatter
_PRIOR_LOG, _PRIOR_COEF = 1.5, 3.0
#: The nodes of the quadrature of the bivariate normal distribution
_GAUSS = np.polynomial.legendre.leggauss(32)
#: The points times draws whose probability of failure is computed at once: under 100 MB with
#: several requirements
_BLOCK = 2**15
#: The moduli along each of the Voigt components (11, 22, 33, 23, 31, 12)
_MODULI = ("E1", "E2", "E3", "G23", "G31", "G12")


# -- the points and the realizations ---------------------------------------------------------


def _bounds(parameters: Mapping[str, Sequence[float]]) -> tuple[tuple[str, ...], np.ndarray]:
    names = tuple(str(k) for k in parameters)
    b = np.array([[float(v) for v in parameters[k]] for k in parameters], dtype=float)
    if not names or b.shape != (len(names), 2) or not np.all(np.isfinite(b)):
        raise ValueError("parameters: {name: (low, high)}, one at least")
    if np.any(b[:, 1] <= b[:, 0]):
        raise ValueError("parameters: each lower bound below the upper one")
    return names, b


def sample_points(parameters, n: int, *, seed: int = 0, power: float = 1.0) -> np.ndarray:
    """``n`` points of a Latin hypercube of ``parameters`` (``{name: (low, high)}``), one row
    each; ``power`` above 1 draws more of them near the lower bounds (``low + (high - low)
    u^power``), where the scatter of a model may be the largest (Park et al. 2026: 1.6 for
    the cone angles of spinodoids)."""
    _, b = _bounds(parameters)
    if int(n) < 1:
        raise ValueError("n: a positive number of points")
    u = _latin(len(b), seed).random(int(n))
    return b[:, 0] + (b[:, 1] - b[:, 0]) * u ** float(power)


def _latin(d: int, seed: int):
    import inspect

    key = "rng" if "rng" in inspect.signature(qmc.LatinHypercube).parameters else "seed"
    return qmc.LatinHypercube(d=d, **{key: np.random.default_rng(seed)})


def _evaluate(task) -> dict[str, float]:
    function, point, seed = task
    return {str(k): float(v) for k, v in function(point, seed).items()}


def realize(function: Callable, parameters, points, *, seed: int = 0, jobs: int = 1) -> dict:
    """The properties of one realization at each of the ``points`` (rows, in the order of the
    names of ``parameters``): ``function(point, seed)`` takes the point as ``{name: value}``
    and returns ``{property: value}``. The seeds are ``seed, seed + 1, ...``; with ``jobs``
    above 1 the realizations run in so many processes (``function`` is then defined at the
    top of a module, or a :class:`ModelProperties`). Returns ``{property: array}``."""
    names = tuple(parameters)
    points = np.atleast_2d(np.asarray(points, dtype=float))
    if points.shape[1] != len(names):
        raise ValueError(f"points: {len(names)} columns, those of {names}")
    tasks = [
        (function, dict(zip(names, map(float, p), strict=True)), int(seed) + i)
        for i, p in enumerate(points)
    ]
    if jobs > 1:
        from morphogen.parallel import process_pool, threads_per_job

        with process_pool(int(jobs), threads_per_job(int(jobs))) as pool:
            rows = list(pool.map(_evaluate, tasks, chunksize=max(1, len(tasks) // (8 * jobs))))
    else:
        rows = [_evaluate(t) for t in tasks]
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


@dataclass(frozen=True)
class ModelProperties:
    """The apparent elastic properties of one realization of a random model, a function for
    :func:`realize`.

    ``model``: the name of a model (``"spinodoid"``); ``settings``: its fixed parameters. A
    parameter of the design bears the name of one of the model, or ``name[i]`` for the
    component ``i`` of a list whose others are in ``settings``. ``size`` and ``voxels``: the
    edge of the cubic box and its voxels per edge. ``bc``: ``"periodic"``, a periodic
    realization, or ``"kubc"``, one that is not, under ``u = E x`` on its faces
    (:mod:`morphogen.homogenization.voxel_kubc`). ``materials``: by phase (default: a void and
    a solid of Young's modulus 1 and Poisson's ratio 0.3, so that the moduli are relative to
    that of the solid). The properties: ``volume_fraction``, that of phase 1; ``C11`` ...
    ``C66``; the engineering constants ``E1``, ``nu12``, ``G23`` ...; ``K`` and ``G`` of the
    nearest isotropic stiffness. ``tol``: the tolerance of the solutions. Layers or fibres in a
    void bear nothing in some directions (a stiffness below ``tol`` times the largest
    coefficient): the moduli are 0 there, as Poisson's ratios under a stress along them, and
    those of the other directions are right."""

    model: str
    settings: Mapping = field(default_factory=dict)
    size: float = 1.0
    voxels: int = 32
    bc: str = "periodic"
    materials: Mapping | None = None
    tol: float = 1e-4

    def build(self, point: Mapping[str, float]):
        """The model of the parameters ``point``."""
        from morphogen.models.base import model_from_config

        values = {k: list(v) if isinstance(v, (list, tuple)) else v
                  for k, v in self.settings.items()}  # fmt: skip
        for name, value in point.items():
            if name.endswith("]"):
                base, index = name[:-1].split("[")
                if not isinstance(values.get(base), list):
                    raise ValueError(f"{name}: give the list {base!r} in the settings")
                values[base][int(index)] = float(value)
            else:
                values[name] = float(value)
        return model_from_config({"type": self.model, **values})

    def __call__(self, point: Mapping[str, float], seed: int) -> dict[str, float]:
        from morphogen.domain import Domain
        from morphogen.homogenization import VOID, FFTElasticProblem, Material
        from morphogen.homogenization.apparent import isotropic_projection, stiffness_tensor
        from morphogen.homogenization.postprocess import engineering_constants
        from morphogen.homogenization.voxel_kubc import KinematicElasticProblem

        if self.bc not in ("periodic", "kubc"):
            raise ValueError("bc: 'periodic' or 'kubc'")
        domain = Domain((float(self.size),) * 3, periodic=self.bc == "periodic")
        structure = self.build(point).generate(domain, seed=int(seed))
        image = structure.voxelize((int(self.voxels),) * 3)
        materials = self.materials or {0: VOID, 1: Material(young=1.0, poisson=0.3)}
        cls = FFTElasticProblem if self.bc == "periodic" else KinematicElasticProblem
        problem = cls(image, dict(materials), tol=self.tol)
        c, _ = stiffness_tensor(problem)
        out = {"volume_fraction": float(np.mean(np.asarray(image.data) == 1))}
        out.update({f"C{i + 1}{j + 1}": float(c[i, j]) for i in range(6) for j in range(i, 6)})
        scale = float(np.abs(c).max()) or 1.0
        w, v = np.linalg.eigh(c)
        none = w <= (0.0 if problem.active.all() else self.tol * scale)  # what bears nothing
        rest = (v * np.where(none, scale, w)) @ v.T if none.any() else c
        out.update(engineering_constants(rest))
        for k, share in zip(_MODULI, (v[:, none] ** 2).sum(axis=1), strict=True):
            if share > self.tol:
                lost = (k, f"nu{k[1]}") if k[0] == "E" else k  # with the ratios of this stress
                out.update({name: 0.0 for name in out if name.startswith(lost)})
        out["K"], out["G"] = (float(v) for v in isotropic_projection(c))
        return out


# -- one law ---------------------------------------------------------------------------------


def _correlation(kernel: str, a: np.ndarray, b: np.ndarray, lengths: np.ndarray):
    """The correlations of points ``a`` and ``b``, and their derivatives with respect to the
    logarithm of each length."""
    d = ((a[:, None, :] - b[None, :, :]) / lengths) ** 2
    d2 = d.sum(axis=-1)
    if kernel == "gaussian":
        k = np.exp(-0.5 * d2)
        slope = k
    else:
        r = np.sqrt(5.0 * d2)
        e = np.exp(-r)
        k = (1.0 + r + r * r / 3.0) * e
        slope = 5.0 / 3.0 * (1.0 + r) * e
    return k, slope[..., None] * d


@dataclass
class PropertyLaw:
    """The law of one property (see the module): ``z = f(x) + sigma(x, V) e``, ``z`` the
    property or, with ``log``, its logarithm.

    ``lengths``: those of the Gaussian process, in the units of the scaled parameters;
    ``amplitude``: its standard deviation; ``coefficients``: ``a_0``, then ``a_rj`` by power
    and parameter; ``covariance``: of the coefficients (then of ``gamma``, if fitted);
    ``gamma``: the exponent of the volume; ``elpd``: the leave-one-out log predictive density
    of each realization, of the property itself."""

    name: str
    log: bool
    kernel: str
    lengths: np.ndarray
    amplitude: float
    coefficients: np.ndarray
    covariance: np.ndarray = field(repr=False)
    gamma: float
    gamma_fitted: bool
    likelihood: float
    elpd: np.ndarray = field(repr=False)
    residuals: np.ndarray = field(repr=False)
    _state: dict = field(repr=False, default_factory=dict)

    def mean(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``f`` at scaled points and the standard deviation of its error."""
        s = self._state
        k, _ = _correlation(self.kernel, t, s["t"], self.lengths)
        k = (self.amplitude / s["scale"]) ** 2 * k + _MEAN_VARIANCE
        v = linalg.solve_triangular(s["chol"], k.T, lower=True)
        total = (self.amplitude / s["scale"]) ** 2 + _MEAN_VARIANCE
        var = np.maximum(total - (v * v).sum(axis=0), 0.0)
        return s["shift"] + s["scale"] * (k @ s["alpha"]), s["scale"] * np.sqrt(var)

    def scatter(self, t: np.ndarray, relative_volume=1.0) -> tuple[np.ndarray, np.ndarray]:
        """``log sigma`` at scaled points, for volumes in units of ``V_0``, and the standard
        deviation of its error."""
        h = _basis(t, self._state["degree"])
        v = np.log(np.broadcast_to(np.asarray(relative_volume, dtype=float), (len(t),)))
        value = h @ self.coefficients - 0.5 * self.gamma * v
        if self.gamma_fitted:
            h = np.column_stack([h, -0.5 * v])
        return value, np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", h, self.covariance, h), 0.0))


def _basis(t: np.ndarray, degree: int) -> np.ndarray:
    return np.column_stack([np.ones(len(t))] + [t**r for r in range(1, degree + 1)])


class _Likelihood:
    """Minus the logarithm of the posterior density of the hyperparameters of one law, and
    its derivatives: ``theta`` the logarithms of the lengths and of the amplitude, then the
    coefficients ``a`` of the scatter and ``gamma`` if it is fitted; ``y`` the normalized
    values."""

    def __init__(self, t, y, logv, kernel: str, degree: int, gamma: float | None):
        n, p = t.shape
        self.t, self.y, self.kernel, self.p = t, y, kernel, p
        h = _basis(t, degree)
        self.offset = np.zeros(n) if gamma is None else -0.5 * float(gamma) * logv
        if gamma is None:
            h = np.column_stack([h, -0.5 * logv])
        self.h = h
        q = h.shape[1]
        self.centre = np.r_[np.full(p, math.log(0.7)), 0.0, -1.0, np.zeros(q - 1)]
        self.spread = np.r_[np.full(p + 1, _PRIOR_LOG), np.full(q, _PRIOR_COEF)]
        if gamma is None:
            self.centre[-1], self.spread[-1] = 1.0, 0.5
        self.bounds = [(math.log(0.03), math.log(30.0))] * p
        self.bounds += [(math.log(1e-3), math.log(30.0)), (-9.0, 3.0)]
        self.bounds += [(-15.0, 15.0)] * (q - 1)

    def parts(self, theta):
        """The covariance of ``f`` and its derivatives by the logarithms of the lengths, the
        variances of the scatter, and the factor of the covariance of the values."""
        p = self.p
        k, dk = _correlation(self.kernel, self.t, self.t, np.exp(theta[:p]))
        s2 = math.exp(2.0 * theta[p])
        noise = np.exp(2.0 * np.clip(self.h @ theta[p + 1 :] + self.offset, -12.0, 6.0))
        total = s2 * k + _MEAN_VARIANCE + np.diag(noise + 1e-10)
        return s2 * k, s2 * dk, noise, linalg.cholesky(total, lower=True)

    def __call__(self, theta):
        try:
            k, dk, noise, c = self.parts(theta)
        except linalg.LinAlgError:
            return 1e10, np.zeros_like(theta)
        n, p = len(self.y), self.p
        inverse = linalg.cho_solve((c, True), np.eye(n))
        alpha = inverse @ self.y
        w = inverse - np.outer(alpha, alpha)  # twice the derivative by the covariance
        g = np.empty_like(theta)
        g[:p] = 0.5 * np.einsum("ij,ijk->k", w, dk)
        g[p] = np.sum(w * k)
        g[p + 1 :] = (np.diag(w) * noise) @ self.h
        d = (theta - self.centre) / self.spread
        value = 0.5 * self.y @ alpha + np.log(np.diag(c)).sum() + 0.5 * n * math.log(2 * math.pi)
        return value + 0.5 * d @ d, g + d / self.spread

    def information(self, theta) -> np.ndarray:
        """The Fisher information of the hyperparameters, with that of the priors."""
        k, dk, noise, c = self.parts(theta)
        inverse = linalg.cho_solve((c, True), np.eye(len(self.y)))
        m = [inverse @ dk[:, :, j] for j in range(self.p)] + [inverse @ (2.0 * k)]
        m += [inverse * (2.0 * noise * self.h[:, j]) for j in range(self.h.shape[1])]
        fisher = np.array([[0.5 * np.sum(a * b.T) for b in m] for a in m])
        return fisher + np.diag(self.spread**-2.0)


def _fit_law(name, t, z, volumes, *, log, kernel, degree, gamma, restarts, seed) -> PropertyLaw:
    """The law of the values ``z`` at the scaled points ``t`` (see :func:`fit_laws`)."""
    p = t.shape[1]
    shift, scale = float(z.mean()), float(z.std())
    if not scale > 0.0:
        raise ValueError(f"{name}: the same value at every point, no law to fit")
    y = (z - shift) / scale
    objective = _Likelihood(t, y, np.log(volumes), kernel, degree, gamma)
    rng = np.random.default_rng(seed)
    best = None
    for i in range(1 + int(restarts)):
        start = objective.centre.copy()
        if i:
            start[:p] = np.log(rng.uniform(0.15, 2.0, p))
            start[p + 1] = rng.uniform(-3.0, 0.0)
        r = optimize.minimize(objective, start, jac=True, method="L-BFGS-B",
                              bounds=objective.bounds)  # fmt: skip
        if best is None or r.fun < best.fun:
            best = r
    theta = best.x
    c = objective.parts(theta)[-1]
    inverse = linalg.cho_solve((c, True), np.eye(len(y)))
    alpha = inverse @ y
    covariance = np.linalg.inv(objective.information(theta))[p + 1 :, p + 1 :]
    d = np.diag(inverse)
    residuals = alpha / np.sqrt(d)  # (y_i - mu_-i) / s_-i
    elpd = -0.5 * residuals**2 + 0.5 * np.log(d) - 0.5 * math.log(2.0 * math.pi) - math.log(scale)
    if log:
        elpd = elpd - z
    coefficients = theta[p + 1 :].copy()
    exponent = float(coefficients[-1]) if gamma is None else float(gamma)
    if gamma is None:
        coefficients = coefficients[:-1]
    coefficients[0] += math.log(scale)
    state = {"t": t, "chol": c, "alpha": alpha, "shift": shift, "scale": scale, "degree": degree}
    return PropertyLaw(
        name=name,
        log=log,
        kernel=kernel,
        lengths=np.exp(theta[:p]),
        amplitude=scale * math.exp(theta[p]),
        coefficients=coefficients,
        covariance=covariance,
        gamma=exponent,
        gamma_fitted=gamma is None,
        likelihood=-float(best.fun),
        elpd=elpd,
        residuals=residuals,
        _state=state,
    )


# -- the requirements ------------------------------------------------------------------------


@dataclass(frozen=True)
class Requirement:
    """A bound on a ``property``, or on its ratio to the property ``over``: ``at_least`` or
    ``at_most``. ``Requirement("E1", at_least=0.1)``; ``Requirement("E2", at_least=0.5,
    over="E1")``: a ratio ``E2 / E1`` of 0.5 at least (``E1`` positive: where both are 0, as
    across fibres in a void, the bound is kept)."""

    property: str
    at_least: float | None = None
    at_most: float | None = None
    over: str | None = None

    def __post_init__(self) -> None:
        if (self.at_least is None) == (self.at_most is None):
            raise ValueError(f"{self.property}: one bound, at_least or at_most")

    @property
    def bound(self) -> float:
        return float(self.at_most if self.at_least is None else self.at_least)

    @property
    def sign(self) -> float:
        return 1.0 if self.at_most is None else -1.0

    def satisfied(self, values: Mapping[str, np.ndarray]) -> np.ndarray:
        """Whether realizations of ``{property: values}`` keep the bound."""
        v = np.asarray(values[self.property], dtype=float)
        limit = self.bound
        if self.over is not None:
            limit = limit * np.asarray(values[self.over], dtype=float)
        return self.sign * (v - limit) >= 0.0

    def __str__(self) -> str:
        left = self.property if self.over is None else f"{self.property}/{self.over}"
        return f"{left} {'>=' if self.sign > 0 else '<='} {self.bound:g}"


def _bivariate(h, k, rho) -> np.ndarray:
    """``P(X <= h, Y <= k)`` of standard normal variables of correlation ``rho`` (Drezner &
    Wesolowsky 1990: the integral of the density over the correlation, by its angle)."""
    h, k, rho = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (h, k, rho)))
    nodes, weights = _GAUSS
    top = np.arcsin(np.clip(rho, -1.0, 1.0))
    a = 0.5 * top[..., None] * (nodes + 1.0)
    s, c2 = np.sin(a), np.maximum(np.cos(a) ** 2, 1e-300)
    q = (h * h + k * k)[..., None] - 2.0 * (h * k)[..., None] * s
    value = 0.5 * top * (np.exp(-0.5 * q / c2) @ weights) / (2.0 * math.pi)
    return np.clip(ndtr(h) * ndtr(k) + value, 0.0, np.minimum(ndtr(h), ndtr(k)))


def union_probability(beta, rho) -> np.ndarray:
    """The probability that one at least of ``m`` normal margins of reliability indices
    ``beta`` (``(..., m)``) and correlations ``rho`` (``(..., m, m)``) is negative: exact
    for one and two, Ditlevsen's (1979) upper bound beyond, the margins taken from the most
    to the least likely to fail."""
    beta = np.asarray(beta, dtype=float)
    m = beta.shape[-1]
    if m == 1:
        return ndtr(-beta[..., 0])
    rho = np.broadcast_to(np.asarray(rho, dtype=float), (*beta.shape, m))
    order = np.argsort(beta, axis=-1)
    b = np.take_along_axis(beta, order, axis=-1)
    r = np.take_along_axis(rho, order[..., None], axis=-2)
    r = np.take_along_axis(r, order[..., None, :], axis=-1)
    total = ndtr(-b[..., 0])
    for i in range(1, m):
        joint = np.max([_bivariate(-b[..., i], -b[..., j], r[..., i, j]) for j in range(i)], axis=0)
        total = total + ndtr(-b[..., i]) - joint
    return np.minimum(total, 1.0)


# -- the laws together -----------------------------------------------------------------------


@dataclass
class PropertyLaws:
    """The joint law of the properties of a random model over its parameters, for
    realizations of any volume (:func:`fit_laws`).

    ``parameters``: their bounds; ``laws``: one :class:`PropertyLaw` per property;
    ``correlation``: of the scatters of the properties; ``volume``: the reference ``V_0``,
    the geometric mean of those of the realizations; ``points``, ``values``, ``volumes``: the
    realizations, the last ``added`` of them by :meth:`extended`."""

    parameters: dict[str, tuple[float, float]]
    laws: dict[str, PropertyLaw]
    correlation: np.ndarray
    volume: float
    points: np.ndarray = field(repr=False)
    values: dict[str, np.ndarray] = field(repr=False)
    volumes: np.ndarray = field(repr=False)
    options: dict = field(repr=False, default_factory=dict)
    added: int = 0

    @property
    def log(self) -> bool:
        return next(iter(self.laws.values())).log

    def _scaled(self, points) -> np.ndarray:
        _, b = _bounds(self.parameters)
        if isinstance(points, Mapping):
            points = [[points[k] for k in self.parameters]]
        x = np.atleast_2d(np.asarray(points, dtype=float))
        if x.shape[1] != len(b):
            raise ValueError(f"points: {len(b)} columns, those of {tuple(self.parameters)}")
        return (x - b[:, 0]) / (b[:, 1] - b[:, 0])

    def mean(self, points, volume: float | None = None) -> dict[str, np.ndarray]:
        """The mean of each property over the realizations of a volume (default: the
        reference), on which it depends with ``log``: that of a lognormal law falls with the
        scatter."""
        t = self._scaled(points)
        ratio = 1.0 if volume is None else float(volume) / self.volume
        out = {}
        for name, law in self.laws.items():
            m, _ = law.mean(t)
            s, _ = law.scatter(t, ratio)
            out[name] = np.exp(m + 0.5 * np.exp(2.0 * s)) if law.log else m
        return out

    def scatter(self, points, volume: float | None = None) -> dict[str, np.ndarray]:
        """The standard deviation of each property over the realizations of a volume."""
        t = self._scaled(points)
        ratio = 1.0 if volume is None else float(volume) / self.volume
        out = {}
        for name, law in self.laws.items():
            s = np.exp(law.scatter(t, ratio)[0])
            if law.log:
                m, _ = law.mean(t)
                s = np.exp(m + 0.5 * s * s) * np.sqrt(np.expm1(s * s))
            out[name] = s
        return out

    def draw(self, point, n: int, *, volume: float | None = None, seed: int = 0) -> dict:
        """``n`` draws of the properties of volumes of the parameters ``point``."""
        t = self._scaled(point)[:1]
        ratio = 1.0 if volume is None else float(volume) / self.volume
        root = linalg.cholesky(self.correlation, lower=True)
        e = np.random.default_rng(seed).standard_normal((int(n), len(self.laws))) @ root.T
        out = {}
        for j, (name, law) in enumerate(self.laws.items()):
            z = law.mean(t)[0][0] + math.exp(law.scatter(t, ratio)[0][0]) * e[:, j]
            out[name] = np.exp(z) if law.log else z
        return out

    def _half_spaces(self, requirements) -> tuple[np.ndarray, np.ndarray]:
        """``g_k = A_k . z - b_k``, a failure where negative."""
        requirements = [requirements] if isinstance(requirements, Requirement) else requirements
        names = list(self.laws)
        a = np.zeros((len(requirements), len(names)))
        b = np.zeros(len(requirements))
        if not requirements:
            raise ValueError("requirements: one at least")
        for k, r in enumerate(requirements):
            for prop in (r.property, r.over):
                if prop is not None and prop not in names:
                    raise ValueError(f"requirement {r}: no law of {prop!r} (laws of {names})")
            if self.log and not r.bound > 0.0:
                raise ValueError(f"requirement {r}: a positive bound (laws of the logarithms)")
            a[k, names.index(r.property)] += r.sign
            if r.over is None:
                b[k] = r.sign * (math.log(r.bound) if self.log else r.bound)
            elif self.log:
                a[k, names.index(r.over)] -= r.sign
                b[k] = r.sign * math.log(r.bound)
            else:
                a[k, names.index(r.over)] -= r.sign * r.bound
        return a, b

    def failure(self, points, requirements, *, volume: float | None = None,
                confidence: float | None = None, draws: int = 512) -> np.ndarray:  # fmt: skip
        """The probability that a realization of ``volume`` (default: the reference) at each
        of the points misses one at least of the ``requirements``.

        ``confidence``: None, that of the fitted laws; between 0 and 1, its quantile over the
        errors of these laws, taken from ``draws`` Sobol points, the same at every point."""
        return self._judged(points, requirements, volume, confidence, draws)[0]

    def _judged(self, points, requirements, volume, confidence, draws=512) -> np.ndarray:
        """The probability of :meth:`failure`, then the least mean margin of the requirements,
        each in its standard deviations at the middle of the box, with the same confidence:
        where all points are sure to fail, it still tells which is the nearest to them."""
        t = self._scaled(points)
        block = max(1, _BLOCK // (1 if confidence is None else int(draws)))
        if len(t) > block:
            x = np.asarray(points, dtype=float)
            blocks = [x[i : i + block] for i in range(0, len(x), block)]
            rest = (requirements, volume, confidence, draws)
            return np.hstack([self._judged(q, *rest) for q in blocks])
        a, b = self._half_spaces(requirements)
        ratio = 1.0 if volume is None else float(volume) / self.volume
        root = linalg.cholesky(self.correlation, lower=True)
        middle = np.full((1, t.shape[1]), 0.5)
        one = np.exp([law.scatter(middle, ratio)[0][0] for law in self.laws.values()])
        one = np.sqrt((((a * one) @ root) ** 2).sum(axis=-1))  # of each margin, at the middle
        fits = [law.mean(t) for law in self.laws.values()]
        noises = [law.scatter(t, ratio) for law in self.laws.values()]
        mean = np.stack([m for m, _ in fits], axis=-1)[None]
        logs = np.stack([s for s, _ in noises], axis=-1)[None]
        if confidence is not None:
            if not 0.0 < confidence < 1.0:
                raise ValueError("confidence: between 0 and 1")
            e1, e2 = self._errors(int(draws))
            mean = mean + e1[:, None, :] * np.stack([e for _, e in fits], axis=-1)[None]
            logs = logs + e2[:, None, :] * np.stack([e for _, e in noises], axis=-1)[None]
        scaled = (a[None, None] * np.exp(logs)[..., None, :]) @ root  # (draws, points, k, m)
        sd = np.sqrt((scaled * scaled).sum(axis=-1))
        margins = mean @ a.T - b
        unit = scaled / sd[..., None]
        p = union_probability(margins / sd, unit @ np.swapaxes(unit, -1, -2))
        near = (margins / one).min(axis=-1)
        if confidence is None:
            return np.stack([p[0], near[0]])
        return np.stack(
            [np.quantile(p, confidence, axis=0), np.quantile(near, 1.0 - confidence, axis=0)]
        )

    def _errors(self, draws: int) -> tuple[np.ndarray, np.ndarray]:
        """Standard normal errors of the means, correlated as the scatters, and of the
        logarithms of the scatters, as the variances of correlated normal samples."""
        m = len(self.laws)
        u = qmc.Sobol(d=2 * m, scramble=False).random_base2(max(1, math.ceil(math.log2(draws))) + 1)
        e = ndtri(u[1 : int(draws) + 1])
        r1 = linalg.cholesky(self.correlation, lower=True)
        r2 = linalg.cholesky(self.correlation**2 + 1e-9 * np.eye(m), lower=True)
        return e[:, :m] @ r1.T, e[:, m:] @ r2.T

    def reliable_volume(self, point, requirements, target: float, *,
                        confidence: float | None = None,
                        factor: float = 1e6) -> float:  # fmt: skip
        """The smallest volume whose realizations at ``point`` fail with a probability below
        ``target``, among those from the reference over ``factor`` to ``factor`` times it,
        sought by 80 equal ratios (``inf`` where none does: the mean itself fails, or its
        error, with ``confidence``). Larger ones do too, but with ``confidence`` and a fitted
        ``gamma``, whose error makes the margin grow again away from the volumes realized."""

        def excess(logv):
            p = self.failure(point, requirements, volume=self.volume * math.exp(logv),
                             confidence=confidence)[0]  # fmt: skip
            return math.log(max(p, 1e-300)) - math.log(target)

        grid = np.linspace(-math.log(factor), math.log(factor), 81)
        first = next((i for i, logv in enumerate(grid) if excess(logv) <= 0.0), None)
        if first is None:
            return math.inf
        if first == 0:
            return self.volume / factor
        root = optimize.brentq(excess, grid[first - 1], grid[first], xtol=1e-6)
        return self.volume * math.exp(root)

    def extended(self, points, values, volumes=None) -> PropertyLaws:
        """The laws fitted again with more realizations, of ``volumes`` (default: the
        reference); the new reference is the geometric mean of the volumes of them all."""
        points = np.atleast_2d(np.asarray(points, dtype=float))
        more = np.full(len(points), self.volume) if volumes is None else volumes
        more = np.broadcast_to(np.asarray(more, dtype=float), (len(points),))
        laws = fit_laws(
            self.parameters,
            np.vstack([self.points, points]),
            {k: np.r_[self.values[k], np.asarray(values[k], dtype=float)] for k in self.laws},
            volumes=np.r_[self.volumes, more],
            **self.options,
        )
        laws.added = self.added + len(points)
        return laws

    def assess(self, points, values, *, volume: float | None = None, level: float = 0.95) -> dict:
        """How well the laws tell realizations they were not fitted to, per property: the
        mean absolute ``error`` of the mean, the negative log predictive density ``nll``, the
        ``interval_score`` of the central interval of probability ``level``, its
        ``coverage``, and the ``miscalibration`` area between the distribution of the
        normalized residuals and the normal one (the measures of Park et al. 2026)."""
        t = self._scaled(points)
        ratio = 1.0 if volume is None else float(volume) / self.volume
        alpha = 1.0 - float(level)
        out = {}
        for name, law in self.laws.items():
            y = np.asarray(values[name], dtype=float)
            m, e = law.mean(t)
            s = np.sqrt(np.exp(2.0 * law.scatter(t, ratio)[0]) + e * e)
            z = np.log(y) if law.log else y
            lo, hi = (m + s * ndtri(q) for q in (0.5 * alpha, 1.0 - 0.5 * alpha))
            nll = 0.5 * ((z - m) / s) ** 2 + np.log(s) + 0.5 * math.log(2.0 * math.pi)
            if law.log:
                nll, lo, hi = nll + z, np.exp(lo), np.exp(hi)
            score = (hi - lo) + 2.0 / alpha * (np.maximum(lo - y, 0.0) + np.maximum(y - hi, 0.0))
            u = np.sort(ndtr((z - m) / s))
            grid = np.linspace(0.0, 1.0, 1001)
            gap = np.abs(np.searchsorted(u, grid, side="right") / len(u) - grid)
            out[name] = {
                "error": float(np.mean(np.abs(y - self.mean(points, volume)[name]))),
                "nll": float(nll.mean()),
                "interval_score": float(score.mean()),
                "coverage": float(np.mean((y >= lo) & (y <= hi))),
                "miscalibration": float(gap.mean()),
            }
        return out


def _volumes(volumes, n: int) -> np.ndarray:
    v = np.broadcast_to(np.asarray(1.0 if volumes is None else volumes, dtype=float), (n,))
    if np.any(~np.isfinite(v)) or np.any(v <= 0.0):
        raise ValueError("volumes: positive, one for all the realizations or one for each")
    return v.copy()


def fit_laws(
    parameters,
    points,
    values: Mapping[str, Sequence[float]],
    *,
    volumes=None,
    gamma: float | None = 1.0,
    degree: int | None = 1,
    log: bool = False,
    kernel: str = "matern",
    restarts: int = 3,
    seed: int = 0,
) -> PropertyLaws:
    """The laws of properties over the parameters of a random model (see the module).

    ``parameters``: ``{name: (low, high)}``; ``points``: one row per realization;
    ``values``: ``{property: one value per realization}``, one realization or more at a
    point. ``volumes``: that of the realizations, one for all or one each; ``gamma``: the
    exponent of the variance with the volume, None to fit it (volumes over a factor of 2 at
    least). ``degree``: that of the polynomial of ``log sigma``, 0 for a constant scatter;
    None: the lowest whose leave-one-out predictive density is within two standard errors of
    the best up to 3 (right for 59 of 60 samples of 100 points of a constant scatter, and 58
    of 60 of one that grows ``e^1.5`` times; one standard error: 38 and 44). ``log``: laws of
    the logarithms of the properties (positive, of skewed distributions; the ratios are then
    exact). ``kernel``: ``"matern"`` (5/2) or ``"gaussian"``; ``restarts``: the starts of the
    search of the likelihood beside the
    first."""
    _, b = _bounds(parameters)
    x = np.atleast_2d(np.asarray(points, dtype=float))
    n = len(x)
    if x.shape[1] != len(b):
        raise ValueError(f"points: {len(b)} columns, those of {tuple(parameters)}")
    if not values:
        raise ValueError("values: one property at least")
    if kernel not in KERNELS:
        raise ValueError(f"kernel: one of {', '.join(KERNELS)}")
    if degree is not None and (int(degree) != degree or degree < 0):
        raise ValueError("degree: a whole number, 0 for a constant scatter, or None")
    needed = 2 * len(b) + 4
    if n < needed:
        raise ValueError(f"points: {needed} realizations at least for {len(b)} parameters")
    data = {}
    for name, v in values.items():
        v = np.asarray(v, dtype=float)
        if v.shape != (n,) or not np.all(np.isfinite(v)):
            raise ValueError(f"values of {name}: {n} finite numbers, one per point")
        if log and np.any(v <= 0.0):
            raise ValueError(f"values of {name}: positive for laws of the logarithms")
        data[str(name)] = v
    vol = _volumes(volumes, n)
    if gamma is None and vol.max() < 2.0 * vol.min():
        raise ValueError("gamma: realizations of volumes over a factor of 2 at least to fit it")
    reference = float(np.exp(np.log(vol).mean()))
    t = (x - b[:, 0]) / (b[:, 1] - b[:, 0])
    options = dict(log=log, kernel=kernel, gamma=gamma, restarts=restarts, seed=seed)

    def fit(name, d):
        z = np.log(data[name]) if log else data[name]
        return _fit_law(name, t, z, vol / reference, degree=int(d), **options)

    laws = {}
    for name in data:
        if degree is not None:
            laws[name] = fit(name, degree)
            continue
        tried = [fit(name, d) for d in range(4)]
        best = max(tried, key=lambda law: law.elpd.sum())
        for law in tried:
            gap = best.elpd - law.elpd
            if gap.sum() <= 2.0 * math.sqrt(n) * float(gap.std()):
                laws[name] = law
                break
    residuals = np.stack([law.residuals for law in laws.values()])
    m = len(laws)
    correlation = np.corrcoef(residuals) if m > 1 else np.ones((1, 1))
    correlation = np.clip(correlation, -0.999, 0.999)
    correlation[np.diag_indices(m)] = 1.0
    smallest = float(np.linalg.eigvalsh(correlation)[0])
    if smallest < 1e-6:  # properties tied to one another
        correlation = (correlation + (1e-6 - smallest) * np.eye(m)) / (1.0 + 1e-6 - smallest)
    kept = dict(options, degree=degree)
    bounds = {str(k): (float(lo), float(hi)) for k, (lo, hi) in parameters.items()}
    return PropertyLaws(bounds, laws, correlation, reference, x, data, vol, kept)


# -- the design ------------------------------------------------------------------------------


@dataclass
class ReliableDesign:
    """The parameters found (``point``), their ``cost``, the probability of failure of the
    fitted laws (``probability``) and the one held below the ``target`` (``bound``: its
    quantile of ``confidence``, or the same), whether it is (``feasible``; otherwise the
    point is the least likely to fail or, where all are sure to, the one whose mean is the
    nearest to the requirements), the ``volume`` of the realizations, and the mean and
    scatter of the properties there, for this volume."""

    point: dict[str, float]
    cost: float
    probability: float
    bound: float
    target: float
    confidence: float | None
    feasible: bool
    volume: float
    mean: dict[str, float]
    scatter: dict[str, float]


def design(
    laws: PropertyLaws,
    requirements,
    cost,
    *,
    target: float = 0.01,
    volume: float | None = None,
    confidence: float | None = None,
    samples: int = 4096,
    rounds: int = 14,
) -> ReliableDesign:
    """The least ``cost`` among the parameters for which a realization of ``volume`` (default:
    the reference of the laws) misses the ``requirements`` with a probability below
    ``target`` (see the module).

    ``cost``: the name of a parameter (``"volume_fraction"``) or of a property, its mean for
    ``volume``, to lower, or to raise with a minus sign (``"-E1"``); or a function of an array
    of points (rows) that returns their costs. ``confidence``: see :meth:`PropertyLaws.failure`;
    this margin is that of each point alone, and the search goes where the errors flatter most:
    have twenty realizations per parameter, forty at least, or go on with
    :func:`design_by_rounds`. A target of 0.5 without confidence is the design on the medians.
    ``samples``: the Sobol points of the first search; ``rounds``: the halvings of the boxes
    about the best."""
    if not 0.0 < target < 1.0:
        raise ValueError("target: a probability between 0 and 1")
    names, b = _bounds(laws.parameters)
    if isinstance(cost, str):
        name, sign = cost.removeprefix("-"), -1.0 if cost.startswith("-") else 1.0
        if name not in names and name not in laws.laws:
            raise ValueError(
                f"cost: a parameter {names}, a property {tuple(laws.laws)}, or a function of points"
            )

        def price(x):
            return sign * (x[:, names.index(name)] if name in names else laws.mean(x, volume)[name])
    else:

        def price(x):
            return np.asarray(cost(x), dtype=float).reshape(len(x))

    requirements = [requirements] if isinstance(requirements, Requirement) else requirements

    def judge(u):
        x = b[:, 0] + (b[:, 1] - b[:, 0]) * u
        return np.vstack([price(x), laws._judged(x, requirements, volume, confidence)])

    def best(v):
        """The first four: the feasible by their cost, then the others by their probability
        and, where it is the same, by the margins of their means."""
        c, p, near = v
        ok = p <= target
        return np.lexsort((np.where(ok, 0.0, -near), np.where(ok, c, p), ~ok))[:4]

    d = len(b)
    u = qmc.Sobol(d=d, scramble=False).random_base2(max(4, math.ceil(math.log2(samples))))
    if d <= 8:  # the corners too
        u = np.vstack([u, np.array(np.meshgrid(*[[0.0, 1.0]] * d)).reshape(d, -1).T])
    v = judge(u)
    first = best(v)
    u, v = u[first], v[:, first]
    cloud = 2.0 * qmc.Sobol(d=d, scramble=False).random_base2(6) - 1.0
    half = 2.0 / samples ** (1.0 / d)
    for _ in range(int(rounds)):
        near = np.clip(u[:, None, :] + half * cloud[None], 0.0, 1.0).reshape(-1, d)
        u, v = np.vstack([u, near]), np.hstack([v, judge(near)])
        kept = best(v)
        u, v = u[kept], v[:, kept]
        half *= 0.5
    x = b[:, 0] + (b[:, 1] - b[:, 0]) * u[0]
    c, p, _ = v[:, 0]
    size = laws.volume if volume is None else float(volume)
    return ReliableDesign(
        point=dict(zip(names, map(float, x), strict=True)),
        cost=float(c),
        probability=float(laws.failure(x, requirements, volume=size)[0]),
        bound=float(p),
        target=float(target),
        confidence=confidence,
        feasible=bool(p <= target),
        volume=size,
        mean={k: float(v[0]) for k, v in laws.mean(x, size).items()},
        scatter={k: float(v[0]) for k, v in laws.scatter(x, size).items()},
    )


@dataclass
class Check:
    """The ``failures`` among ``n`` fresh realizations of a design, their share and its
    interval of Clopper & Pearson (1934) of probability ``level``; the ``values`` of the
    properties."""

    n: int
    failures: int
    interval: tuple[float, float]
    level: float
    values: dict[str, np.ndarray] = field(repr=False)

    @property
    def share(self) -> float:
        return self.failures / self.n

    def verdict(self, target: float) -> str:
        """``"kept"`` where the whole interval is below the target, ``"missed"`` where it is
        above, ``"open"`` where it holds the target: more realizations are needed."""
        low, high = self.interval
        return "kept" if high <= target else "missed" if low > target else "open"


def failure_interval(failures: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """The interval of Clopper & Pearson (1934) of a probability from ``failures`` among
    ``n`` trials."""
    if not 0 <= failures <= n or n < 1:
        raise ValueError("failures: between 0 and n")
    a = 0.5 * (1.0 - float(level))
    low = float(stats.beta.ppf(a, failures, n - failures + 1)) if failures else 0.0
    high = float(stats.beta.ppf(1.0 - a, failures + 1, n - failures)) if failures < n else 1.0
    return low, high


def check(function: Callable, point: Mapping[str, float], requirements, n: int = 200, *,
          seed: int = 1_000_000, level: float = 0.95, jobs: int = 1) -> Check:  # fmt: skip
    """The failures among ``n`` fresh realizations of the parameters ``point``
    (:func:`realize`; the seeds from ``seed``, away from those of the fit)."""
    requirements = [requirements] if isinstance(requirements, Requirement) else requirements
    point = point.point if isinstance(point, ReliableDesign) else point
    x = np.repeat([[float(v) for v in point.values()]], int(n), axis=0)
    values = realize(function, point, x, seed=seed, jobs=jobs)
    ok = np.all([r.satisfied(values) for r in requirements], axis=0)
    failures = int(np.count_nonzero(~ok))
    return Check(int(n), failures, failure_interval(failures, int(n), level), level, values)


def design_by_rounds(
    function: Callable,
    laws: PropertyLaws,
    requirements,
    cost,
    *,
    target: float = 0.01,
    confidence: float | None = 0.95,
    volume: float | None = None,
    realized: float | None = None,
    batch: int = 24,
    rounds: int = 3,
    width: float = 0.1,
    seed: int = 100_000,
    jobs: int = 1,
) -> tuple[ReliableDesign, PropertyLaws, list[ReliableDesign]]:
    """The design on ``laws`` (:func:`design`), then ``rounds`` times: ``batch`` realizations
    of volume ``realized`` drawn about the design, within ``width`` of the range of each
    parameter, the laws fitted again with them and the design made again, for the same
    ``volume`` at every round (both volumes: by default the reference of the ``laws`` given).
    Returns the last design, its laws and the designs of every round: the error of the laws
    about the design, and the margin that ``confidence`` takes for it, shrink. ``seed``: of
    the first realization; a call on laws that earlier rounds extended goes on with the next
    ones, so that no realization is drawn twice."""
    volume = laws.volume if volume is None else float(volume)
    seed = int(seed) + laws.added
    names, b = _bounds(laws.parameters)
    found = design(laws, requirements, cost, target=target, volume=volume, confidence=confidence)
    history = [found]
    for r in range(int(rounds)):
        u = 2.0 * _latin(len(names), seed + r).random(int(batch)) - 1.0
        centre = np.array([found.point[k] for k in names])
        x = np.clip(centre + float(width) * (b[:, 1] - b[:, 0]) * u, b[:, 0], b[:, 1])
        values = realize(function, laws.parameters, x, seed=seed + r * int(batch), jobs=jobs)
        laws = laws.extended(x, values, realized)
        found = design(laws, requirements, cost, target=target, volume=volume,
                       confidence=confidence)  # fmt: skip
        history.append(found)
    return found, laws, history


__all__ = [
    "KERNELS",
    "Check",
    "ModelProperties",
    "PropertyLaw",
    "PropertyLaws",
    "ReliableDesign",
    "Requirement",
    "check",
    "design",
    "design_by_rounds",
    "failure_interval",
    "fit_laws",
    "realize",
    "sample_points",
    "union_probability",
]
