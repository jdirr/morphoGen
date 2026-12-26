"""Tolerances of printed lattices: the probability that a lattice structure whose struts are
printed with random radii misses its requirement, its derivatives with respect to the
tolerances and to the nominal radii, and the tolerances allocated for a target probability.

**The struts as printed.** The radius of strut ``s`` of family ``f`` is ``r_s = r⁰_s + μ_f
+ σ_f u_s`` (``per="strut"``: one standard normal ``u_s`` per strut; ``"family"``: one per
family, the same deviation for all its struts): ``r⁰`` the nominal radii (those of the
structure, or of a design of :mod:`~morphogen.lattices.optimization`), ``μ_f`` a mean
deviation (the thickening of the struts as built, :mod:`~morphogen.lattices.asbuilt`),
``σ_f`` the tolerance of the family. Radii below a tenth of the nominal are held there.

**The requirement.** ``g(r) = limit - Q(r)``, ``Q`` an objective of the static analysis of
the frame (:mod:`~morphogen.lattices.analysis`): the compliance, or the magnitude of the
mean displacement of a selection of nodes; the structure fails where ``g <= 0``. Its
exact derivatives with respect to the radius of every strut come from the frame (the
adjoint state of the displacement).

**The probability of failure** ``P_f = P(g <= 0)`` by Monte Carlo over ``N`` samples drawn
once (common random numbers), its indicator smoothed by a logistic function ``S`` of width
``τ`` (``tau``; by default ``smoothing`` times the standard deviation of the margins at the
first evaluation, then kept, so that every later evaluation is smoothed alike: a width of
the order of the limit counted the samples near failure as failed, and the bias dominated
the small probabilities),

    P_f ≈ (1/N) Σ_i S(-g(r_i) / τ),

whose derivatives follow by the chain rule (the pathwise estimator; Aebersold, Bräunlich and
Fuge 2026, their eq. 5): with ``∂r_s/∂σ_f = u_s``,

    ∂P_f/∂σ_f = -(1/(N τ)) Σ_i S'(-g_i/τ) Σ_{s ∈ f} (∂g_i/∂r_s) u_is,

and alike for ``μ_f`` (``∂r_s/∂μ_f = 1``) and for the nominal radii. The count of failures
gives the crude estimate and its standard error; the likelihood-ratio estimator, which needs
no derivative of ``g`` (Glynn 1990; the paper's eq. 6: ``∂ log p/∂σ_f = Σ_{s ∈ f} (u_s² -
1)/σ_f``), is computed beside it, for comparison: it is far noisier (Mohamed et al. 2020).

**FORM** (Hasofer and Lind 1974): the design point ``u*``, the point of ``g = 0`` nearest the
origin in the standard normal space, by the iterations of Rackwitz and Fiessler (1978) with
the line search of Zhang and Der Kiureghian (1995) on the merit ``|u|²/2 + c |g|`` (the
plain iterations fall into a cycle of two points of the same ``β`` on the convex
compliance), ``β = |u*|`` and ``P_f ≈ Φ(-β)``, exact when ``g`` is linear in the radii;
``dβ/dσ_f = (∂g/∂σ_f)/|∇_u g|`` at ``u*``.

**Allocation** (:meth:`ToleranceStudy.allocate`): the loosest tolerances, the largest ``Σ_f
log σ_f`` (the costs of the tolerances falling as their logarithms grow), such that ``P_f``
stays below a target, between bounds, by the method of moving asymptotes
(:mod:`morphogen.optimization.mma`) on ``log σ``: with the smoothed Monte Carlo estimate and
its pathwise derivatives, or with FORM (``β`` at least ``-Φ⁻¹(target)``, a few analyses
per iteration); a single tolerance by bisection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.special import expit, ndtr, ndtri

from morphogen.lattices.analysis import BeamModel
from morphogen.lattices.conditions import loads_of
from morphogen.lattices.optimization import _selection_weights

OBJECTIVES = ("compliance", "displacement")
#: The share of the nominal radius below which a printed radius is held
FLOOR = 0.1


@dataclass
class Failure:
    """The probability of failure of a lattice structure and its derivatives (see the
    module): the smoothed estimate ``probability`` and its derivatives with respect to the
    tolerances (``d_sigma``, and its standard error ``sigma_error``), the mean deviations
    (``d_mean``) and the nominal radii of the struts (``d_radii``); the crude estimate
    ``crude`` (the share of the samples that fail) and its standard ``error``; the
    likelihood-ratio estimate of the derivatives with respect to the tolerances
    (``lr_sigma``) and its standard error (``lr_error``); the ``margins`` g of the
    samples."""

    probability: float
    d_sigma: np.ndarray
    sigma_error: np.ndarray
    d_mean: np.ndarray
    d_radii: np.ndarray
    crude: float
    error: float
    lr_sigma: np.ndarray
    lr_error: np.ndarray
    margins: np.ndarray = field(repr=False)


@dataclass
class Form:
    """The first-order reliability of a lattice structure: the reliability index ``beta``,
    the probability ``Φ(-β)``, the design point ``u`` (standard normal variables), its
    margin (``g`` there, about zero), the derivatives of ``β`` with respect to the
    tolerances (``d_sigma``) and the ``iterations``."""

    beta: float
    probability: float
    point: np.ndarray = field(repr=False)
    margin: float
    d_sigma: np.ndarray
    iterations: int


@dataclass
class Allocation:
    """The tolerances allocated (``sigma``, one per family), the probability of failure
    there (smoothed, crude and FORM), and the ``history`` of the iterations (``log σ``,
    the probability)."""

    sigma: np.ndarray
    probability: float
    crude: float
    target: float
    history: list = field(default_factory=list, repr=False)


class ToleranceStudy:
    """The tolerances of the radii of the struts of ``structure`` under ``conditions`` (see
    the module): the requirement ``objective`` (``"compliance"``, or ``"displacement"`` of
    the nodes ``where`` along ``component``) at most ``limit``; the ``families`` whose
    struts vary (all by default, by their labels); the deviations ``per`` strut or per
    family; ``samples`` draws of the generator of ``seed``; the width ``tau`` of the
    smoothed indicator (by default ``smoothing`` times the spread of the margins at the
    first evaluation); the beams of the frame as in
    :class:`~morphogen.lattices.optimization.RadiusOptimization` (``material``, ``units``,
    ``shear``, ``joints``, ``rule``)."""

    def __init__(
        self,
        structure,
        conditions,
        material=None,
        *,
        limit: float,
        objective: str = "compliance",
        where=None,
        component="z",
        families=None,
        per: str = "strut",
        samples: int = 400,
        seed: int = 0,
        tau: float | None = None,
        smoothing: float = 0.1,
        units=None,
        shear="cowper",
        joints: str = "penalized",
        rule="angle",
    ):
        if objective not in OBJECTIVES:
            raise ValueError(f"objective: one of {', '.join(OBJECTIVES)}")
        if per not in ("strut", "family"):
            raise ValueError("per: 'strut' or 'family'")
        self.structure = structure
        self.conditions = loads_of(conditions)
        self.objective = objective
        self.limit = float(limit)
        if not self.limit > 0:
            raise ValueError("limit: a positive value of the objective")
        self.model = BeamModel.from_structure(structure, material, units=units, shear=shear,
                                              joints=joints, rule=rule)  # fmt: skip
        self.weights = None
        if objective == "displacement":
            if where is None:
                raise ValueError("objective displacement: the nodes 'where'")
            self.weights = _selection_weights(structure, where, component, self.model.n_dofs)
        from morphogen.lattices.structure import family_label

        labels = [family_label(f) for f in structure.families]
        chosen = labels if families is None else [str(f) for f in families]
        unknown = sorted(set(chosen) - set(labels))
        if unknown:
            raise ValueError(f"families: {unknown} are not families of the structure ({labels})")
        self.labels = chosen
        family = np.asarray(structure.family, dtype=np.int64)
        index = {label: i for i, label in enumerate(labels)}
        self.groups = [np.flatnonzero(family == index[label]) for label in chosen]
        self.per = per
        self.samples = int(samples)
        self.tau = None if tau is None else float(tau)
        self.smoothing = float(smoothing)
        rng = np.random.default_rng(seed)
        n = structure.n_struts if per == "strut" else len(chosen)
        self.u = rng.standard_normal((self.samples, n))
        self.nominal = np.asarray(structure.radii, dtype=float)
        self.evaluations = 0

    # -- the radii and the margins -------------------------------------------------------

    @property
    def n_families(self) -> int:
        return len(self.labels)

    def _deviations(self, u: np.ndarray) -> np.ndarray:
        """The standard deviation of each strut for the normal variables ``u`` (per strut
        or per family): the matrix of ``∂r_s/∂σ_f`` is this times the membership."""
        if self.per == "strut":
            return u
        out = np.zeros(self.structure.n_struts)
        for f, group in enumerate(self.groups):
            out[group] = u[f]
        return out

    def radii(self, sigma, mean=0.0, nominal=None, u=None) -> np.ndarray:
        """The radii of the struts as printed for the standard normal variables ``u`` (of
        one sample)."""
        r0 = self.nominal if nominal is None else np.asarray(nominal, dtype=float)
        sigma = np.broadcast_to(np.asarray(sigma, dtype=float), (self.n_families,))
        mean = np.broadcast_to(np.asarray(mean, dtype=float), (self.n_families,))
        u = np.zeros(self.u.shape[1]) if u is None else np.asarray(u, dtype=float)
        dev = self._deviations(u)
        r = r0.copy()
        for f, group in enumerate(self.groups):
            r[group] = r0[group] + mean[f] + sigma[f] * dev[group]
        return np.maximum(r, FLOOR * r0)

    def margin(self, radii) -> tuple[float, np.ndarray]:
        """``g = limit - Q`` at the radii of the struts and its derivatives with respect to
        each radius (those held at the floor: zero)."""
        self.evaluations += 1
        if self.objective == "compliance":
            result = self.model.solve(self.conditions, radii=radii)
            value, gradient = result.compliance, result.gradient()
        else:
            first = self.model.solve(self.conditions, radii=radii)
            d = float(self.weights @ first.u.ravel())
            sign = 1.0 if d >= 0 else -1.0
            result = self.model.solve(self.conditions, radii=radii, adjoint=sign * self.weights)
            value, gradient = abs(d), result.gradient(result.adjoint)
        return self.limit - float(value), -np.asarray(gradient, dtype=float)

    # -- Monte Carlo ----------------------------------------------------------------------

    def failure(self, sigma, mean=0.0, nominal=None) -> Failure:
        """The probability of failure at the tolerances ``sigma`` (one per family, or one for
        all) and the mean deviations ``mean``, by the samples of the study (see the
        module)."""
        sigma = np.broadcast_to(np.asarray(sigma, dtype=float), (self.n_families,)).copy()
        if np.any(sigma < 0):
            raise ValueError("sigma: non-negative tolerances")
        r0 = self.nominal if nominal is None else np.asarray(nominal, dtype=float)
        n = self.samples
        g = np.empty(n)
        gradients = np.empty((n, len(r0)))
        pathwise = np.zeros((n, self.n_families))
        score = np.zeros((n, self.n_families))
        floor = FLOOR * r0
        for i in range(n):
            r = self.radii(sigma, mean, r0, self.u[i])
            g[i], dg = self.margin(r)
            gradients[i] = np.where(r > floor, dg, 0.0)
            dev = self._deviations(self.u[i])
            for f, group in enumerate(self.groups):
                pathwise[i, f] = float(gradients[i, group] @ dev[group])
                if self.per == "strut":
                    u2 = self.u[i, group] ** 2
                    score[i, f] = float(np.sum(u2 - 1.0)) / max(sigma[f], 1e-300)
                else:
                    score[i, f] = (self.u[i, f] ** 2 - 1.0) / max(sigma[f], 1e-300)
        if self.tau is None:  # the width of the indicator, kept from now on
            spread = float(g.std())
            self.tau = self.smoothing * spread if spread > 0 else 1e-3 * self.limit
        weights = expit(-g / self.tau)
        slopes = weights * (1.0 - weights) / self.tau  # dS(-g/τ)/dg = -slope
        d_radii = -(slopes[:, None] * gradients).mean(axis=0)
        d_mean = np.array([d_radii[group].sum() for group in self.groups])
        terms = -(slopes[:, None] * pathwise)
        d_sigma = terms.mean(axis=0)
        fails = (g <= 0.0).astype(float)
        crude = float(fails.mean())
        lr = fails[:, None] * score
        return Failure(
            probability=float(weights.mean()),
            d_sigma=d_sigma,
            sigma_error=terms.std(axis=0, ddof=1) / math.sqrt(n),
            d_mean=d_mean,
            d_radii=d_radii,
            crude=crude,
            error=math.sqrt(max(crude * (1.0 - crude), 0.0) / n),
            lr_sigma=lr.mean(axis=0),
            lr_error=lr.std(axis=0, ddof=1) / math.sqrt(n),
            margins=g,
        )

    # -- first-order reliability ----------------------------------------------------------

    def form(self, sigma, mean=0.0, nominal=None, *, iterations: int = 100,
             tol: float = 1e-3) -> Form:  # fmt: skip
        """The first-order reliability at the tolerances ``sigma`` (see the module): the
        design point by the iterations of Rackwitz and Fiessler with the line search of
        Zhang and Der Kiureghian from the origin, until ``u`` moves by less than ``tol`` of
        its length and lies within as much of ``g = 0`` (``|g| / |∇_u g|``; ``β`` then settles far
        within that: to 3·10⁻⁵ on the beam of the tests, whose direction of ``u`` keeps
        drifting in the many dimensions of its struts)."""
        sigma = np.broadcast_to(np.asarray(sigma, dtype=float), (self.n_families,)).copy()
        r0 = self.nominal if nominal is None else np.asarray(nominal, dtype=float)
        floor = FLOOR * r0

        def at(u):
            r = self.radii(sigma, mean, r0, u)
            g, dg = self.margin(r)
            dg = np.where(r > floor, dg, 0.0)
            return g, dg, self._du(dg, sigma)

        u = np.zeros(self.u.shape[1])
        g, dg, grad = at(u)
        done = 0
        for _ in range(iterations):
            done += 1
            norm2 = float(grad @ grad)
            if norm2 == 0.0:
                raise ValueError("form: the margin does not depend on the radii that vary")
            target = ((grad @ u - g) / norm2) * grad
            step = target - u
            # the weight of |g| in the merit: above |u| / |∇g| (Zhang and Der Kiureghian),
            # at the point and at the step's end, in the units of g
            c = 2.0 * max(float(np.linalg.norm(u)), float(np.linalg.norm(target)), 1.0)
            c /= math.sqrt(norm2)
            merit = 0.5 * float(u @ u) + c * abs(g)
            lam = 1.0
            for _ in range(20):  # halve the step until the merit decreases
                trial = u + lam * step
                gt, dgt, gradt = at(trial)
                if 0.5 * float(trial @ trial) + c * abs(gt) < merit or lam < 1e-4:
                    break
                lam *= 0.5
            change = float(np.linalg.norm(trial - u))
            u, g, dg, grad = trial, gt, dgt, gradt
            scale = tol * max(1.0, float(np.linalg.norm(u)))
            # u settled, and the surface g = 0 within the same distance in the normal space
            if change <= scale and abs(g) <= scale * float(np.linalg.norm(grad)):
                break
        safe = g - float(grad @ u) >= 0.0  # the margin at the mean, linearized
        beta = float(np.linalg.norm(u)) * (1.0 if safe else -1.0)
        dev = self._deviations(u)
        d_sigma = np.array([float(dg[group] @ dev[group]) for group in self.groups])
        d_sigma /= float(np.linalg.norm(grad))
        return Form(beta, float(ndtr(-beta)), u, float(g), d_sigma, done)

    def _du(self, dg: np.ndarray, sigma: np.ndarray) -> np.ndarray:
        """The gradient of the margin with respect to the standard normal variables."""
        if self.per == "strut":
            out = np.zeros(self.structure.n_struts)
            for f, group in enumerate(self.groups):
                out[group] = sigma[f] * dg[group]
            return out
        return np.array([sigma[f] * float(dg[group].sum()) for f, group in enumerate(self.groups)])

    # -- allocation -----------------------------------------------------------------------

    def allocate(self, target: float, bounds, *, method: str = "monte carlo", sigma=None,
                 mean=0.0, iterations: int = 30, tol: float = 1e-3) -> Allocation:  # fmt: skip
        """The loosest tolerances whose probability of failure stays below ``target`` (see
        the module): ``bounds`` (lowest and highest tolerance), by the smoothed Monte Carlo
        estimate (``method="monte carlo"``) or by FORM (``"form"``), from ``sigma`` (the
        lowest bound by default), at most ``iterations``, until ``log σ`` moves by less
        than ``tol``."""
        target = float(target)
        if not 0.0 < target < 1.0:
            raise ValueError("target: a probability between 0 and 1")
        if method not in ("monte carlo", "form"):
            raise ValueError("method: 'monte carlo' or 'form'")
        low, high = (float(b) for b in bounds)
        if not 0.0 < low < high:
            raise ValueError("bounds: 0 < lowest < highest tolerance")
        beta_target = -float(ndtri(target))

        def constraint(x):
            """The constraint (at most 0) and its derivatives with respect to ``log σ``."""
            sig = np.exp(x)
            if method == "form":
                f = self.form(sig, mean)
                return 1.0 - f.beta / beta_target, -(f.d_sigma * sig) / beta_target, f.probability
            fail = self.failure(sig, mean)
            return fail.probability / target - 1.0, fail.d_sigma * sig / target, fail.probability

        history = []
        k = self.n_families
        if k == 1:  # a single tolerance: bisection on its logarithm
            a, b = math.log(low), math.log(high)
            ca, _, pa = constraint(np.array([a]))
            if ca > 0:
                raise ValueError("allocate: the lowest tolerance already fails the target")
            cb, _, pb = constraint(np.array([b]))
            history += [(a, pa), (b, pb)]
            if cb <= 0:
                a = b
            else:
                for _ in range(iterations):
                    m = 0.5 * (a + b)
                    cm, _, pm = constraint(np.array([m]))
                    history.append((m, pm))
                    a, b = (m, b) if cm <= 0 else (a, m)
                    if b - a < tol:
                        break
            sigma = np.array([math.exp(a)])
        else:
            from morphogen.optimization.mma import MMA

            x = np.full(k, math.log(low)) if sigma is None else np.log(np.asarray(sigma, float))
            optimizer = MMA(k, 1, math.log(low), math.log(high), move=0.2)
            for _ in range(iterations):
                value, gradient, probability = constraint(x)
                history.append((x.copy(), probability))
                new = optimizer.update(x, -float(x.sum()), -np.ones(k), np.array([value]),
                                       gradient[None, :])  # fmt: skip
                change = float(np.abs(new - x).max())
                x = new
                if change < tol and value <= 1e-3:
                    break
            sigma = np.exp(x)
        fail = self.failure(sigma, mean)
        return Allocation(sigma, fail.probability, fail.crude, target, history)


__all__ = ["FLOOR", "OBJECTIVES", "Allocation", "Failure", "Form", "ToleranceStudy"]
