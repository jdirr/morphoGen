"""Topology optimization of binary structures by sequential integer linear programs (TOBS:
Sivapuram & Picelli 2018; Sivapuram, Picelli & Xie 2018 for microstructures; Picelli,
Sivapuram & Xie 2021).

The design variables ``x_j`` are 0 or 1 at every iteration: voxels void or solid, units
removed or kept. Each iteration linearizes the objective ``f`` and the constraints
``g_i <= G_i`` at the current design and solves the integer linear program::

    minimize    c . dx
    subject to  a_i . dx <= d_i                          (the constraints, relaxed)
                sum_j w_j (1 - 2 x_j) dx_j <= K          (the truncation limit)
                dx_j in {-x_j, 0, 1 - x_j}

``c_j`` and ``a_ij`` the changes of ``f`` and ``g_i`` estimated for ``x_j`` going from 0 to
1 (the flip estimates), ``w_j`` what a flip of ``x_j`` counts (the voxels of an orbit of the
symmetry, 1 otherwise): ``(1 - 2 x_j) dx_j = |dx_j|`` for binary ``x``, so that the
truncation limit, which bounds the flips and keeps the linearization valid, is linear (the
1-norm of eq. 6 of Picelli et al. 2021 and eq. 4 of Sivapuram et al. 2018, ``K`` a fraction
of the variables). The relaxation (:func:`relaxed_changes`, eq. 4 of Sivapuram & Picelli
2018) lets a constraint below its bound grow by a fraction of its value at most, asks a
violated one to come down by as much at least, and takes the bound itself when it is nearer
than that. HiGHS (``scipy.optimize.milp``, branch and cut) solves the program; when no step
meets all the relaxed constraints within the truncation limit (a case the papers leave out),
the step is the one that brings them nearest to their bounds (the least sum of their
violations, then the best objective). The iterations stop when the objective settles
(:func:`settled`, the rule of Huang & Xie 2007) with the constraints met.
"""

from __future__ import annotations

import numpy as np

#: The largest excess of a constraint over its bound, relative, that counts as met (1.001
#: times the bound, as in the scripts of the authors' repository, github.com/renatopicelli/tobs;
#: the papers state none)
SLACK = 1e-3


def relaxed_changes(values, limits, relaxation: float) -> np.ndarray:
    """The changes that the linearized constraints ``g_i <= G_i`` allow an iteration: toward
    the bound by ``relaxation`` times the larger of ``|g_i|`` and ``|G_i|`` at most (``g_i -
    G_i`` above it: a decrease that large at least, the constraint being violated), and the
    bound itself when it lies nearer. The papers take the value ``g_i`` itself (Sivapuram &
    Picelli 2018, eq. 4; Sivapuram, Picelli & Xie 2018, eq. 5; Picelli, Sivapuram & Xie 2021,
    eq. 8, whose listing takes ``|g_i|``): under a positive bound, the larger of the two
    differs only below it, where it keeps a constraint at 0 free to move."""
    g = np.atleast_1d(np.asarray(values, dtype=float))
    bound = np.atleast_1d(np.asarray(limits, dtype=float))
    if g.shape != bound.shape:
        raise ValueError("values and limits: one of each per constraint")
    if not 0.0 < relaxation <= 1.0:
        raise ValueError("relaxation: in (0, 1], a fraction of the value of a constraint")
    step = relaxation * np.maximum(np.abs(g), np.abs(bound))
    return np.clip(bound - g, -step, step)


def settled(values, window: int = 5, tolerance: float = 1e-3) -> bool:
    """Whether a history of objectives has settled: the sum of its last ``window`` values
    differs from the sum of the ``window`` before them by ``tolerance`` times its magnitude
    at most (Huang & Xie 2007; the listing of Picelli, Sivapuram & Xie 2021 takes windows of
    5 and a tolerance of 1e-4); False for a shorter history."""
    window = int(window)
    if window < 1:
        raise ValueError("window: a positive number of iterations")
    f = np.asarray(values, dtype=float)
    if f.size < 2 * window:
        return False
    last, before = float(f[-window:].sum()), float(f[-2 * window : -window].sum())
    return abs(last - before) <= tolerance * abs(last)


def _normalized(row, bound):
    """A constraint scaled by its largest coefficient (None: it does not depend on the
    variables)."""
    scale = float(np.max(np.abs(row), initial=0.0))
    if scale == 0.0:
        return None
    return row / scale, bound / scale


def binary_step(
    x,
    objective,
    constraints=(),
    changes=(),
    flips=None,
    *,
    weights=None,
    time_limit: float = 60.0,
):
    """The step of an iteration of TOBS (the module): the changes ``dx`` of the binary
    variables ``x`` that minimize ``objective . dx`` subject to ``constraints[i] . dx <=
    changes[i]`` and ``sum_j weights_j |dx_j| <= flips`` (default: all of them may flip),
    ``dx_j`` in ``{-x_j, 0, 1 - x_j}``; ``objective`` and the rows of ``constraints`` are the
    changes estimated for each variable going from 0 to 1. Returns ``(dx, met)``: the
    integer changes, and whether they meet every constraint (when no step can within the
    flip limit, ``dx`` brings them nearest to their bounds: the least sum of their
    violations, each over its largest coefficient, and the best objective among the steps of
    that sum)."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    x = np.asarray(x, dtype=float).ravel()
    n = x.size
    if not np.all((x == 0.0) | (x == 1.0)):
        raise ValueError("x: binary variables, 0 or 1")
    c = np.asarray(objective, dtype=float).ravel()
    if c.shape != (n,) or not np.all(np.isfinite(c)):
        raise ValueError("objective: a finite estimate for each variable")
    a = np.asarray(constraints, dtype=float).reshape(-1, n)
    d = np.atleast_1d(np.asarray(changes, dtype=float)).ravel()
    if d.shape != (a.shape[0],):
        raise ValueError("changes: one allowed change per constraint")
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float).ravel()
    if w.shape != (n,) or np.any(w <= 0):
        raise ValueError("weights: a positive weight for each variable")
    limit = float(w.sum()) if flips is None else float(flips)
    if not limit >= 0:
        raise ValueError("flips: the largest weighted number of flips, non-negative")
    scale = float(np.max(np.abs(c), initial=0.0))
    c = c / scale if scale > 0 else c
    rows, bounds, met = [], [], True
    for row, bound in zip(a, d, strict=True):
        scaled = _normalized(row, bound)
        if scaled is None:  # no step changes it
            met = met and bound >= 0.0
            continue
        rows.append(scaled[0])
        bounds.append(scaled[1])
    m = len(rows)
    truncation = w * (1.0 - 2.0 * x)  # w_j |dx_j| for binary x
    lower, upper = -x, 1.0 - x
    # presolve off: on programs of thousands of variables, HiGHS spends minutes in it
    options = {"time_limit": float(time_limit), "mip_rel_gap": 1e-9, "presolve": False}

    def solve(cost, matrix, rhs, lb, ub, integrality):
        res = milp(cost, integrality=integrality, bounds=Bounds(lb, ub),
                   constraints=LinearConstraint(matrix, -np.inf, rhs), options=options)  # fmt: skip
        return None if res.x is None else res.x

    matrix = np.vstack([*rows, truncation]) if m else truncation[None, :]
    rhs = np.array([*bounds, limit])
    found = solve(c, matrix, rhs, lower, upper, np.ones(n))
    if found is None and m:  # elastic: the least violations first, then the objective
        # the violations s_i >= 0 of the constraints: a_i . dx - s_i <= d_i
        elastic = np.hstack([matrix, np.vstack([-np.eye(m), np.zeros((1, m))])])
        lb, ub = np.concatenate([lower, np.zeros(m)]), np.concatenate([upper, np.full(m, np.inf)])
        integers = np.concatenate([np.ones(n), np.zeros(m)])
        least = solve(np.concatenate([np.zeros(n), np.ones(m)]), elastic, rhs, lb, ub, integers)
        if least is None:  # the time limit before any step: none
            return np.zeros(n, dtype=np.int64), False
        total = float(np.sum(np.maximum(least[n:], 0.0)))
        bounded = np.vstack([elastic, np.concatenate([np.zeros(n), np.ones(m)])])
        within = np.concatenate([rhs, [total + 1e-7 * (1.0 + total)]])  # that sum at most
        best = solve(np.concatenate([c, np.zeros(m)]), bounded, within, lb, ub, integers)
        found = (least if best is None else best)[:n]
        met = False
    if found is None:  # no step meets the flip limit alone (it is negative): none
        return np.zeros(n, dtype=np.int64), False
    return np.clip(np.round(found), lower, upper).astype(np.int64), met
