"""The optimization of the radii of the struts of a lattice structure (Cadart et al. 2026):
design variables mapped linearly onto the radii of the families in the cells, an objective
of the static analysis with its exact sensitivities, the relative density bounded, by the
method of moving asymptotes (:mod:`morphogen.optimization.mma`) or SLSQP.

**Parameterizations.** The radii of the families in the cells are ``r = P x + r₀`` (``r₀``
those left as they are: of the cells removed and of the families not optimized):

- ``global``: one radius for all;
- ``family``: one radius per family (hybrid cells);
- ``cell``: one radius per family in each cell;
- ``graded``: per family, a tensor product of Bernstein polynomials of ``degree`` along
  ``axes`` of the centres of the cells; the variables are its control radii, and every
  radius is a convex combination of them.

Every radius is a convex combination of variables, so that the bounds of the variables are
those of the radii.

**Objectives.** ``compliance``: ``fᵀu - ūᵀr̄`` (the work of the forces less that of the
reactions of the prescribed displacements: the smaller, the stiffer); ``displacement``: the
mean ``d = wᵀu`` of a component of the displacements of selected nodes, its magnitude
reduced (``sense="min"``) or increased (``"max"``); ``mechanism``: the product ``d_out d_in``
of the mean displacements of two selections, minimized (an inverter moves its output
against its input; Cadart et al. 2026). The last two by their adjoint states.

**Density.** The first-order relative density ``Σ π r² L / V`` (``V`` the volume of the
cells present, the overlaps of the struts at their nodes counted again), at most
``density`` (by default that of the initial radii).

**Solvers.** The frame (``frame``: :mod:`~morphogen.lattices.analysis`) or its decomposition
into cells (``decomposition``: :mod:`~morphogen.lattices.decomposition`, with a
``surrogate`` of the Schur complements; the compliance only).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from math import comb

import numpy as np
import scipy.sparse as sp

from morphogen._utils import as_axis, as_integer, is_list
from morphogen.lattices.analysis import BeamModel
from morphogen.lattices.conditions import COMPONENTS, NodeSelection, loads_of
from morphogen.lattices.joints import END_FRACTION, PENALTY_FACTOR

#: The parameterizations of the radii
PARAMETERIZATIONS = ("global", "family", "cell", "graded")
#: The objectives
OBJECTIVES = ("compliance", "displacement", "mechanism")
#: The optimizers
METHODS = ("mma", "slsqp")
#: The solvers of the static analyses
SOLVERS = ("frame", "decomposition")


# -- the parameterizations ------------------------------------------------------------------------


def bernstein(t, degree: int) -> np.ndarray:
    """The Bernstein polynomials of ``degree`` at ``t`` in [0, 1] (len(t) x degree + 1)."""
    t = np.clip(np.asarray(t, dtype=float), 0.0, 1.0)[:, None]
    k = np.arange(degree + 1)
    binomial = np.array([comb(degree, int(i)) for i in k], dtype=float)
    return binomial * t**k * (1.0 - t) ** (degree - k)


@dataclass
class Parameterization:
    """The radii of the families in the cells ``r = P x + r₀`` (cells·families, raveled
    in C order) of design variables ``x``: the ``kind``, the ``matrix`` ``P``, the radii
    left as they are (``fixed``, ``r₀``), the shape of the radii and a label per
    variable."""

    kind: str
    matrix: sp.csr_matrix
    fixed: np.ndarray
    shape: tuple
    labels: list = field(default_factory=list)

    @property
    def size(self) -> int:
        return self.matrix.shape[1]

    def radii(self, x) -> np.ndarray:
        """The radii of the families in the cells (cells x families) at ``x``."""
        x = np.asarray(x, dtype=float).reshape(self.size)
        return (self.matrix @ x + self.fixed).reshape(self.shape)

    def pullback(self, gradient) -> np.ndarray:
        """The derivatives with respect to ``x`` of those with respect to the radii
        (cells x families)."""
        return self.matrix.T @ np.asarray(gradient, dtype=float).ravel()

    def fit(self, cell_radii) -> np.ndarray:
        """The variables nearest (least squares) to radii of the families in the cells."""
        target = np.asarray(cell_radii, dtype=float).ravel() - self.fixed
        rows = np.flatnonzero(np.asarray(abs(self.matrix).sum(axis=1)).ravel() > 0)
        a = self.matrix[rows].toarray()
        return np.linalg.lstsq(a, target[rows], rcond=None)[0]


def parameterization(
    structure,
    kind: str = "cell",
    *,
    families=None,
    axes="x",
    degree: int = 2,
) -> Parameterization:
    """The parameterization (see the module) of the radii of ``structure`` (a
    :class:`~morphogen.lattices.structure.LatticeStructure`): its ``kind``, the
    ``families`` optimized (all by default; indices or labels), the ``axes`` and
    ``degree`` of a ``graded`` one."""
    from morphogen.lattices.structure import family_columns, family_label

    if kind not in PARAMETERIZATIONS:
        raise ValueError(f"parameterization: one of {', '.join(PARAMETERIZATIONS)}")
    names = axes if isinstance(axes, str) or is_list(axes) else [axes]
    along = [as_axis(name, "axes") for name in names]
    if len(set(along)) != len(along):
        raise ValueError(f"axes: distinct ones, got {axes!r}")
    degree = as_integer(degree, "degree")
    if degree < 0:
        raise ValueError(f"degree: 0 or more, got {degree}")
    s = structure
    n_cells, n_fam = s.n_cells, s.n_families
    chosen = family_columns(s.families, families)
    labels_f = [family_label(f) for f in s.families]
    present = np.asarray(s.present, dtype=bool).ravel()
    free = np.zeros((n_cells, n_fam), dtype=bool)
    free[np.ix_(present, chosen)] = True
    fixed = np.where(free, 0.0, s.cell_radii).ravel()
    rows, cols, vals, labels = [], [], [], []
    cells, fams = np.nonzero(free)
    flat = cells * n_fam + fams
    if kind == "global":
        rows, cols, vals = flat, np.zeros_like(flat), np.ones(len(flat))
        labels = ["radius"]
    elif kind == "family":
        index = {f: k for k, f in enumerate(chosen)}
        rows, cols = flat, np.array([index[f] for f in fams], dtype=np.int64)
        vals = np.ones(len(flat))
        labels = [labels_f[f] for f in chosen]
    elif kind == "cell":
        rows, cols, vals = flat, np.arange(len(flat)), np.ones(len(flat))
        labels = [f"cell {c} {labels_f[f]}" for c, f in zip(cells, fams, strict=True)]
    else:
        centres = s.cell_centres()
        lo, hi = centres[present].min(axis=0), centres[present].max(axis=0)
        span = np.where(hi > lo, hi - lo, 1.0)
        t = (centres - lo) / span
        per_axis = [bernstein(t[:, a], degree) for a in along]
        n_k = (degree + 1) ** len(along)
        basis = np.ones((n_cells, 1))
        for b in per_axis:
            basis = (basis[:, :, None] * b[:, None, :]).reshape(n_cells, -1)
        r_list, c_list, v_list = [], [], []
        for k, f in enumerate(chosen):
            members = flat[fams == f]
            cell_ids = cells[fams == f]
            r_list.append(np.repeat(members, n_k))
            c_list.append(k * n_k + np.tile(np.arange(n_k), len(members)))
            v_list.append(basis[cell_ids].ravel())
            plane = "".join("xyz"[a] for a in along)
            for multi in np.ndindex(*([degree + 1] * len(along))):
                labels.append(f"{labels_f[f]} {plane}{list(multi)}")
        rows = np.concatenate(r_list) if r_list else np.zeros(0, dtype=np.int64)
        cols = np.concatenate(c_list) if c_list else np.zeros(0, dtype=np.int64)
        vals = np.concatenate(v_list) if v_list else np.zeros(0)
    size = len(labels)
    if size == 0:
        raise ValueError("parameterization: no radius to optimize")
    matrix = sp.csr_matrix((vals, (rows, cols)), shape=(n_cells * n_fam, size))
    return Parameterization(kind, matrix, fixed, (n_cells, n_fam), labels)


# -- the problem ---------------------------------------------------------------------------------


@dataclass
class Evaluation:
    """An analysis of the design ``x``: the ``objective`` and the relative ``density``
    and their derivatives with respect to ``x``, the radii of the families in the cells
    and the analysis (``result``)."""

    x: np.ndarray
    objective: float
    gradient: np.ndarray
    density: float
    density_gradient: np.ndarray
    cell_radii: np.ndarray
    result: object = None


@dataclass
class OptimizationResult:
    """The optimized design: its variables ``x``, the radii of the families in the cells,
    the ``structure`` with them, the objective (and that of the initial design), the
    relative density, the ``history`` of the iterations, whether it ``converged``, the
    number of analyses, the ``method``, a ``message`` and the time."""

    x: np.ndarray
    cell_radii: np.ndarray
    structure: object
    objective: float
    initial_objective: float
    density: float
    history: list
    converged: bool
    evaluations: int
    method: str
    message: str = ""
    seconds: float = 0.0

    def summary(self) -> dict:
        return {
            "method": self.method,
            "converged": self.converged,
            "iterations": len(self.history),
            "evaluations": self.evaluations,
            "objective": self.objective,
            "initial_objective": self.initial_objective,
            "improvement": 1.0 - self.objective / self.initial_objective
            if self.initial_objective
            else 0.0,
            "density": self.density,
            "radii": [float(self.cell_radii.min()), float(self.cell_radii.max())],
            "message": self.message,
            "seconds": self.seconds,
        }


def _displacement(structure, name: str, where, component) -> np.ndarray:
    """The degrees of freedom of a displacement: the ``component`` of each node of the selection
    ``where`` (the option ``name`` of an objective)."""
    if where is None:
        raise ValueError(f"objective: the nodes of its '{name}'")
    try:
        nodes = NodeSelection.from_config(where).select(structure)
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from None
    if len(nodes) == 0:
        raise ValueError(f"{name}: the selection holds no node")
    if component not in COMPONENTS:
        try:
            component = COMPONENTS[as_integer(component, "component")]
        except (IndexError, ValueError):
            option = "component" if name == "where" else f"{name}_component"
            raise ValueError(f"{option}: one of {', '.join(COMPONENTS)}, got "
                             f"{component!r}") from None  # fmt: skip
    return 6 * nodes + COMPONENTS.index(component)


def displacements_of(structure, objective: str = "compliance", *, where=None, component="z",
                     output=None, output_component="x", sense: str = "min",
                     solver: str = "frame") -> list[np.ndarray]:  # fmt: skip
    """The displacements that an objective takes, each by its degrees of freedom (none for the
    compliance, that of ``where``, and that of the ``output`` of a mechanism), once its options
    are known to be right (ValueError otherwise)."""
    if objective not in OBJECTIVES:
        raise ValueError(f"objective: one of {', '.join(OBJECTIVES)}")
    if solver not in SOLVERS:
        raise ValueError(f"solver: one of {', '.join(SOLVERS)}")
    if sense not in ("min", "max"):
        raise ValueError("sense: min or max")
    if solver == "decomposition" and objective != "compliance":
        raise ValueError("the decomposition gives the sensitivities of the compliance only")
    if objective == "compliance":
        return []
    taken = [_displacement(structure, "where", where, component)]
    if objective == "mechanism":
        taken.append(_displacement(structure, "output", output, output_component))
    return taken


class RadiusOptimization:
    """The optimization of the radii of the struts of ``structure`` under ``conditions``
    (see the module): the ``material`` (and ``units``), the ``parameterization`` (with its
    ``families``, ``axes`` and ``degree``), the ``objective`` (``where`` and ``component``
    of a displacement, its ``sense``; ``output`` and ``output_component`` of a
    mechanism, its input those of ``where``), the largest relative ``density``, the
    ``bounds`` of the radii, the ``solver`` (and its ``surrogate``) and the beams
    (``shear``, ``joints``, ``rule``, ``factor``, ``fraction``)."""

    def __init__(
        self,
        structure,
        conditions,
        material=None,
        *,
        units=None,
        parameterization: str | Parameterization = "cell",
        families=None,
        axes="x",
        degree: int = 2,
        objective: str = "compliance",
        where=None,
        component="z",
        sense: str = "min",
        output=None,
        output_component="x",
        density: float | None = None,
        bounds=None,
        solver: str = "frame",
        surrogate=None,
        shear="cowper",
        joints: str = "penalized",
        rule="angle",
        factor: float = PENALTY_FACTOR,
        fraction: float = END_FRACTION,
    ):
        taken = displacements_of(
            structure, objective, where=where, component=component, output=output,
            output_component=output_component, sense=sense, solver=solver,
        )  # fmt: skip
        self.structure = structure
        self.conditions = loads_of(conditions)
        self.objective = objective
        self.sense = sense
        self.solver = solver
        self.surrogate = surrogate
        self.parameters = (
            parameterization
            if isinstance(parameterization, Parameterization)
            else globals()["parameterization"](
                structure, parameterization, families=families, axes=axes, degree=degree
            )
        )
        options = dict(
            units=units, shear=shear, joints=joints, rule=rule, factor=factor, fraction=fraction
        )
        self.model = BeamModel.from_structure(structure, material, **options)
        if solver == "decomposition":
            from morphogen.lattices.decomposition import decompose

            self.decomposition = decompose(
                structure, material, conditions=self.conditions, **options
            )
        weights = [np.zeros(self.model.n_dofs) for _ in taken]  # (the means of the displacements)
        for w, dofs in zip(weights, taken, strict=True):
            w[dofs] = 1.0 / len(dofs)
        self.weights, self.output_weights = (*weights, None, None)[:2]
        self._weights_matrix = structure.radius_weights()
        self.envelope = float(structure.cell_volumes()[np.asarray(structure.present)].sum())
        self.lengths = self.model.lengths
        x0 = self.parameters.fit(structure.cell_radii)
        r0 = structure.cell_radii[self.parameters.radii(x0) > 0]
        if bounds is None:
            bounds = (0.5 * float(r0.min()), 2.0 * float(r0.max()))
        self.lower, self.upper = (float(b) for b in bounds)
        if not 0.0 < self.lower < self.upper:
            raise ValueError("bounds: 0 < lower < upper radii")
        self.x0 = np.clip(x0, self.lower, self.upper)
        self.limit = self.relative_density(self.x0)[0] if density is None else float(density)
        if not 0.0 < self.limit:
            raise ValueError("density: a positive relative density")
        self.evaluations = 0
        self._last: Evaluation | None = None

    # -- the functions -----------------------------------------------------------------

    def relative_density(self, x) -> tuple[float, np.ndarray]:
        """The first-order relative density at ``x`` and its derivatives."""
        cell_radii = self.parameters.radii(x)
        r = self.structure.radii_of(cell_radii)
        rho = float(np.sum(np.pi * r**2 * self.lengths)) / self.envelope
        d_strut = 2.0 * np.pi * r * self.lengths / self.envelope
        return rho, self.parameters.pullback(self._weights_matrix.T @ d_strut)

    def evaluate(self, x) -> Evaluation:
        """The analysis of the design ``x`` (the last one again if ``x`` is the same)."""
        x = np.asarray(x, dtype=float).reshape(self.parameters.size)
        if self._last is not None and np.array_equal(x, self._last.x):
            return self._last
        cell_radii = self.parameters.radii(x)
        if np.any(cell_radii[np.asarray(self.structure.present)] <= 0):
            raise ValueError("optimization: the radii must stay positive")
        self.evaluations += 1
        if self.solver == "decomposition":
            result = self.decomposition.solve(
                self.conditions, cell_radii=cell_radii, surrogate=self.surrogate
            )
            value = result.compliance
            g_cell = result.cell_gradient()
        else:
            radii = self.structure.radii_of(cell_radii)
            if self.objective == "compliance":
                result = self.model.solve(self.conditions, radii=radii)
                value, g_strut = result.compliance, result.gradient()
            elif self.objective == "displacement":
                result = self.model.solve(self.conditions, radii=radii, adjoint=self.weights)
                value = float(self.weights @ result.u.ravel())
                g_strut = result.gradient(result.adjoint)
            else:
                first = self.model.solve(self.conditions, radii=radii)
                u = first.u.ravel()
                d_in, d_out = float(self.weights @ u), float(self.output_weights @ u)
                adjoint = d_out * self.weights + d_in * self.output_weights
                result = self.model.solve(self.conditions, radii=radii, adjoint=adjoint)
                value = d_in * d_out
                g_strut = result.gradient(result.adjoint)
            g_cell = self._weights_matrix.T @ g_strut
        rho, d_rho = self.relative_density(x)
        self._last = Evaluation(
            x.copy(),
            float(value),
            self.parameters.pullback(g_cell),
            rho,
            d_rho,
            cell_radii,
            result,
        )
        return self._last

    def check_gradient(self, x=None, indices=None, step: float = 1e-6) -> np.ndarray:
        """The derivatives of the objective at ``x`` (the initial design by default) and
        their central differences with relative ``step`` (k x 2), for the variables of
        ``indices`` (all by default)."""
        x = self.x0 if x is None else np.asarray(x, dtype=float)
        g = self.evaluate(x).gradient.copy()
        idx = range(len(x)) if indices is None else indices
        out = []
        for i in idx:
            h = step * max(abs(x[i]), 1e-12)
            up, down = x.copy(), x.copy()
            up[i] += h
            down[i] -= h
            fd = (self.evaluate(up).objective - self.evaluate(down).objective) / (2 * h)
            out.append((g[i], fd))
        return np.array(out)

    # -- the optimization --------------------------------------------------------------

    def run(
        self,
        x0=None,
        *,
        method: str = "mma",
        maxiter: int = 50,
        tol: float = 1e-3,
        move: float = 0.2,
        callback=None,
    ) -> OptimizationResult:
        """Optimizes the radii from ``x0`` (the initial design by default) by ``method``
        (``mma``; ``slsqp``, also for a single variable) for at most ``maxiter``
        iterations, until the largest change of a variable over the range of the radii
        (MMA) or of the objective (SLSQP) falls below ``tol``; ``move``: the largest change
        of a variable per MMA iteration over that range; ``callback(iteration,
        evaluation)`` after each iteration."""
        if method not in METHODS:
            raise ValueError(f"method: one of {', '.join(METHODS)}")
        t0 = time.perf_counter()
        x = self.x0.copy() if x0 is None else np.clip(np.asarray(x0, float), self.lower, self.upper)
        first = self.evaluate(x)
        reference = abs(first.objective) or 1.0
        sign = 1.0
        if self.objective == "displacement":
            sign = np.sign(first.objective) or 1.0
            sign = sign if self.sense == "min" else -sign
        history: list[dict] = []

        def record(it, ev, change):
            history.append(
                {
                    "iteration": it,
                    "objective": ev.objective,
                    "density": ev.density,
                    "change": change,
                }
            )
            if callback is not None:
                callback(it, ev)

        converged, message = False, ""
        if method == "mma" and self.parameters.size >= 2:
            from morphogen.optimization.mma import MMA, check_move

            check_move(move, tol, "tol")
            mma = MMA(self.parameters.size, 1, self.lower, self.upper, move=move)
            ev = first
            for it in range(1, maxiter + 1):
                f0 = sign * ev.objective / reference
                df0 = sign * ev.gradient / reference
                f1 = ev.density / self.limit - 1.0
                df1 = ev.density_gradient / self.limit
                x_new = np.clip(mma.update(x, f0, df0, [f1], df1[None, :]), self.lower, self.upper)
                change = float(np.max(np.abs(x_new - x)) / (self.upper - self.lower))
                x = x_new
                ev = self.evaluate(x)
                record(it, ev, change)
                if change < tol and ev.density <= self.limit * (1 + 1e-3):
                    converged, message = True, "the design no longer changes"
                    break
            else:
                message = f"{maxiter} iterations"
        else:
            from scipy.optimize import Bounds, minimize

            method = "slsqp"
            it_count = [0]

            def fun(z):
                ev = self.evaluate(z)
                return sign * ev.objective / reference, sign * ev.gradient / reference

            def constraint(z):
                return 1.0 - self.evaluate(z).density / self.limit

            def constraint_jac(z):
                return -self.evaluate(z).density_gradient / self.limit

            def step(z):
                it_count[0] += 1
                record(it_count[0], self.evaluate(z), float("nan"))

            out = minimize(
                fun,
                x,
                jac=True,
                method="SLSQP",
                bounds=Bounds(self.lower, self.upper),
                constraints=[{"type": "ineq", "fun": constraint, "jac": constraint_jac}],
                options={"maxiter": maxiter, "ftol": tol * 1e-3},
                callback=step,
            )
            x = np.clip(out.x, self.lower, self.upper)
            converged, message = bool(out.success), str(out.message)
        final = self.evaluate(x)
        return OptimizationResult(
            x,
            final.cell_radii,
            self.structure.with_cell_radii(final.cell_radii),
            final.objective,
            first.objective,
            final.density,
            history,
            converged,
            self.evaluations,
            method,
            message,
            time.perf_counter() - t0,
        )


def optimize_radii(structure, conditions, material=None, **options) -> OptimizationResult:
    """Optimizes the radii of the struts of ``structure`` (see the module and
    :class:`RadiusOptimization`, whose keywords it takes; ``method``, ``maxiter``, ``tol``
    and ``move`` those of :meth:`RadiusOptimization.run`)."""
    run = {k: options.pop(k) for k in ("method", "maxiter", "tol", "move", "x0") if k in options}
    return RadiusOptimization(structure, conditions, material, **options).run(**run)
