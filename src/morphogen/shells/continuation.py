"""Paths of equilibrium past limit points and snap-backs: the arc-length method.

A structure under loads proportional to a factor ``λ`` is in equilibrium where the
residual ``r(x, λ)`` of its unknowns ``x`` vanishes. Raising ``λ`` step by step (load
control) stops at the first limit point, where the load falls; prescribing a displacement
stops where a displacement turns back (a snap-back). The arc-length method makes ``λ`` an
unknown too and prescribes the length ``Δs`` of each step along the path instead:

* the predictor goes along the tangent, ``K t = q`` (``K = ∂r/∂x``, ``q = -∂r/∂λ``):
  ``Δx = Δλ t`` with ``Δλ = ± Δs / sqrt(t·t + ψ²)``, its sign that of the product of the
  tangent with the previous step (so that the path goes on through limit points instead of
  turning back);
* the corrector iterates on the hyperplane normal to the predictor (Riks 1979): each
  Newton correction ``δx = a + δλ b`` (``K a = -r``, ``K b = q``) keeps ``Δx_p · δx + ψ²
  Δλ_p δλ = 0``; ``ψ = 0`` (the default) measures the steps by the displacements only,
  the cylindrical arc length of Crisfield (1981);
* a step converges when ``|r| ≤ tol |q| max(|λ|, λ₀)``, or when a correction is below
  ``10⁻⁷`` of the step (the floor of round-off of stiff penalties); a step that does not
  converge in
  ``iterations``, or that doubles back on the path (its increment against the previous),
  is cut in half (up to ``cuts`` times), and the next length follows the
  number of iterations of the last (``Δs (target / n)^½``, within ``shrink`` and
  ``growth``).

References: E. Riks, Int. J. Solids Struct. 15 (1979) 529; M. A. Crisfield, Comput.
Struct. 13 (1981) 55.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import LinAlgError, lu_factor, lu_solve
from scipy.sparse import issparse

from morphogen._sparse import SymmetricFactors

__all__ = ["ContinuationPath", "arc_length", "newton"]


@dataclass
class ContinuationPath:
    """The points of a path: their load ``factors``, their ``states`` (the unknowns), the
    number of corrections of each step (``iterations``), the arc ``lengths`` of the steps
    and why the path stopped (``reason``: ``"factor"`` at the factor asked, ``"stop"``
    when the stopping condition held, ``"steps"`` at the number of steps, ``"failed"``
    when a step did not converge even cut ``cuts`` times)."""

    factors: np.ndarray
    states: list = field(default_factory=list)
    iterations: list = field(default_factory=list)
    lengths: list = field(default_factory=list)
    reason: str = ""


def _solve(k, *rhs: np.ndarray) -> tuple[np.ndarray, ...] | None:
    """The solutions of ``k x = b`` for each ``b`` (one LU factorization), or None if
    ``k`` is singular or the solutions are not finite."""
    try:
        if hasattr(k, "solve"):  # an operator that solves
            out = tuple(k.solve(b) for b in rhs)
        elif issparse(k):
            factors = SymmetricFactors(k)
            out = tuple(factors.solve(b) for b in rhs)
        else:
            lu = lu_factor(k, check_finite=False)
            out = tuple(lu_solve(lu, b, check_finite=False) for b in rhs)
    except (LinAlgError, ValueError, RuntimeError):
        return None
    if not all(np.all(np.isfinite(o)) for o in out):
        return None
    return out


def newton(system: Callable, x0, factor: float, *, tol: float = 1e-8, iterations: int = 20,
           scale: float | None = None):  # fmt: skip
    """Newton's method at a fixed load ``factor``: the state and the number of
    iterations, or None (with the iterations) if it did not converge. ``system(x, λ)``
    returns the residual, its tangent and ``-∂r/∂λ`` (see :func:`arc_length`)."""
    x = np.array(x0, dtype=float)
    for it in range(iterations + 1):
        r, k, q = system(x, factor)
        reference = scale if scale is not None else np.linalg.norm(q) * max(abs(factor), 1.0)
        norm = np.linalg.norm(r)
        if not np.isfinite(norm):
            return None, it
        if norm <= tol * max(reference, 1e-300):
            return x, it
        if it == iterations:
            break
        solved = _solve(k, -r)
        if solved is None:
            return None, it
        x = x + solved[0]
        if np.linalg.norm(solved[0]) <= 1e-11 * max(np.linalg.norm(x), 1e-300):
            return x, it + 1
    return None, iterations


def arc_length(system: Callable, x0, factor0: float = 0.0, *, increment: float,
               steps: int = 100, until: float | None = None, stop: Callable | None = None,
               tol: float = 1e-6, iterations: int = 15, target: int = 6,
               growth: float = 2.0, shrink: float = 0.25, cuts: int = 8,
               max_length: float | None = None, psi: float = 0.0) -> ContinuationPath:  # fmt: skip
    """The path of equilibrium of ``system`` from the state ``x0`` at the load factor
    ``factor0`` (see the module).

    ``system(x, λ)`` returns ``(r, K, q)``: the residual (zero at equilibrium), its
    tangent ``∂r/∂x`` (a dense square array, a symmetric sparse matrix, or an object whose
    ``solve(b)`` returns the solution of ``K x = b``) and ``q = -∂r/∂λ`` (the reference
    loads).
    ``increment``: the factor of the first step (its sign the direction of the path; the
    first arc length is ``|increment| |t|``). ``until``: stop at this factor (the step
    that passes it is solved again at it, if Newton's method converges there); ``stop(x,
    λ)``: stop after the first point where it is true; ``steps``: at most so many points.
    ``max_length``: the longest step (by default 1000 times the first)."""
    x = np.array(x0, dtype=float)
    lam = float(factor0)
    r, k, q = system(x, lam)
    if np.linalg.norm(q) == 0.0:
        raise ValueError("arc_length: no load (q = -dr/dlambda is zero)")
    floor = abs(float(increment))
    if floor == 0.0:
        raise ValueError("arc_length: a first increment of the factor")
    if np.linalg.norm(r) > tol * np.linalg.norm(q) * max(abs(lam), floor):
        x, _ = newton(system, x, lam, tol=tol)
        if x is None:
            raise ValueError("arc_length: the starting state is not in equilibrium")
        r, k, q = system(x, lam)
    solved = _solve(k, q)
    if solved is None:
        raise ValueError("arc_length: the tangent stiffness at the start is singular")
    t = solved[0]
    length = floor * np.sqrt(t @ t + psi**2)
    longest = 1000.0 * length if max_length is None else float(max_length)
    sign = np.sign(increment)
    previous = None  # (Δx, Δλ) of the last step
    path = ContinuationPath(np.array([lam]), [x.copy()], [0], [0.0])
    factors = [lam]
    reason = "steps"
    for _ in range(int(steps)):
        accepted = None
        for _cut in range(int(cuts) + 1):
            accepted = _step(system, x, lam, t, length, sign, previous, psi, tol, iterations,
                             floor)  # fmt: skip
            if accepted is not None and previous is not None:
                dx_prev, dlam_prev = previous  # (a step that doubles back on the path: shorter)
                if accepted[3] @ dx_prev + psi**2 * accepted[4] * dlam_prev <= 0.0:
                    accepted = None
            if accepted is not None:
                break
            length *= 0.5
        if accepted is None:
            reason = "failed"
            break
        x_new, lam_new, count, dx, dlam, t_new = accepted
        done = False
        if until is not None and (lam_new - until) * (lam - until) <= 0.0 and lam_new != lam:
            share = (until - lam) / (lam_new - lam)
            landed, _ = newton(system, x + share * (x_new - x), float(until), tol=tol,
                               scale=np.linalg.norm(q) * max(abs(until), floor))  # fmt: skip
            if landed is not None:
                x_new, lam_new = landed, float(until)
            done = True
        previous = (dx, dlam)
        x, lam, t = x_new, lam_new, t_new
        sign = 1.0  # (the orientation is that of the previous step from now on)
        factors.append(lam)
        path.states.append(x.copy())
        path.iterations.append(int(count))
        path.lengths.append(float(length))
        if done:
            reason = "factor"
            break
        if stop is not None and stop(x, lam):
            reason = "stop"
            break
        ratio = np.sqrt(target / max(count, 1))
        length = min(length * float(np.clip(ratio, shrink, growth)), longest)
    path.factors = np.array(factors)
    path.reason = reason
    return path


def _step(system, x, lam, t, length, sign, previous, psi, tol, iterations, floor):
    """One step of the arc length ``length`` from the converged ``(x, λ)`` along the
    tangent ``t``: the new state and factor, the number of corrections, the increments
    and the tangent there; None if it did not converge. A step converges when its
    residual is below ``tol`` of the loads, or when its last correction is below ``10⁻⁷``
    of the step (stiff penalties leave the residual a floor of round-off far above the
    tolerance, while the corrections still converge quadratically); it fails when its
    corrections grow."""
    norm_t = np.sqrt(t @ t + psi**2)
    if previous is not None:
        dx_prev, dlam_prev = previous
        orientation = t @ dx_prev + psi**2 * dlam_prev
        sign = 1.0 if orientation >= 0.0 else -1.0
    dlam_p = sign * length / norm_t
    dx_p = dlam_p * t
    xi, lami = x + dx_p, lam + dlam_p
    small, last = False, None
    for it in range(1, int(iterations) + 2):
        r, k, q = system(xi, lami)
        norm = np.linalg.norm(r)
        reference = np.linalg.norm(q) * max(abs(lami), floor)
        if not np.isfinite(norm):
            return None
        solved = _solve(k, -r, q)
        if solved is None:
            return None
        a, b = solved
        if norm <= tol * reference or small:
            return xi, lami, it - 1, xi - x, lami - lam, b
        if it > iterations:
            return None
        denominator = dx_p @ b + psi**2 * dlam_p
        if denominator == 0.0:
            return None
        dlam = -(dx_p @ a) / denominator
        correction = a + dlam * b
        xi = xi + correction
        lami = lami + dlam
        size = np.linalg.norm(correction)
        step = np.linalg.norm(xi - x)
        if not np.isfinite(size) or size > 10.0 * max(step, np.linalg.norm(dx_p)):
            return None
        if last is not None and it > 3 and size > 2.0 * last:
            return None
        last = size
        small = size <= 1e-7 * step and abs(dlam) <= 1e-7 * abs(lami - lam) + 1e-300
    return None
