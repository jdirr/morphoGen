"""Anderson's acceleration of fixed-point iterations, with safeguards.

A fixed point ``x = G(x)`` solved by the plain iteration ``x_{k+1} = x_k + ω r_k``, ``r_k =
G(x_k) - x_k`` its residual (``ω``: a relaxation, 1 by default), converges linearly at
best, slowly when ``G`` contracts little: the alternate minimization of a phase field
near a crack that runs, the microdamage of cleavage planes, the fixed points of a
reference medium far from the tangent of the material. Anderson's acceleration (Anderson
1965) mixes the last ``m + 1`` iterates instead: in its *type II* form (Fang & Saad 2009;
Walker & Ni 2011), the coefficients ``γ`` minimize the residual of the mix,

    γ = argmin || r_k - ΔR γ ||,     ΔR = [r_{i+1} - r_i],  i = k - m_k ... k - 1,

and the same coefficients mix the plain updates ``g_i = x_i + ω r_i``:

    x_{k+1} = g_k - ΔG γ,            ΔG = [g_{i+1} - g_i].

It is a multisecant method: ``ΔG γ`` extrapolates the plain update along the secants of
the last iterates, as a quasi-Newton method with an approximate inverse of the Jacobian of
the residual, without forming any Jacobian. Depth one is the secant extrapolation of the
last two updates. The norm is weighted (``weight``: the volumes of the elements or of the
nodes of a field, so that the coefficients do not depend on the mesh); the least squares
are solved by their normal equations, the columns of ``ΔR`` scaled by the largest of
their norms and a ridge ``ε`` on the diagonal (Tikhonov), which keeps them solvable when
the residuals become nearly dependent.

Safeguards. The extrapolation is a guess, not a contraction: away from a fixed point, or
where ``G`` is not smooth (a damage that reaches its bound, a plane that breaks), it can
go far astray. Four devices keep the iteration robust:

* a candidate whose correction ``ΔG γ`` exceeds ``reach`` times the plain step ``ω r_k``
  (in the weighted norm), or whose least squares are not finite, is not proposed: the
  history is cleared and the plain update taken;
* a candidate is projected on the admissible set when one is given (``project``: the
  bounds of a damage, for instance);
* a candidate is *checked* at its evaluation: if its merit (the weighted norm of its
  residual, unless the caller gives another) exceeds ``growth`` times that of the
  iterate it was extrapolated from, or is not finite, it is rejected: the iteration goes
  back to the plain update of that iterate and the history is cleared. The rejected
  evaluation is work done, and counted;
* with ``wait`` ``w``, a candidate is proposed only after ``w`` evaluations in a row whose
  merit decreased (a contracting stage), and a merit that grows clears the history: the
  extrapolation of a map with no fixed point nearby (a crack that runs across a cell at a
  fixed load, where the plain iteration crosses a snap) would jump to another one, as the
  scheme of the microdamage of cleavage planes found (:mod:`morphogen.homogenization.
  nonlinear`, after Storvik et al. 2021);
* the caller clears the history (:meth:`Anderson.reset`) where the map changes: a new
  step of a loading path, a plane broken through.

Typical use::

    acc = Anderson(depth=5, weight=volumes, project=lambda x: np.clip(x, 0.0, 1.0))
    x = x0
    for _ in range(most):
        r = G(x) - x
        if np.abs(r).max() < tol:
            break
        x = acc.step(x, r)       # the plain update, an extrapolation, or a fallback

References: Anderson (1965), Fang & Saad (2009), Walker & Ni (2011), Storvik et al. (2021)
for the staggered phase field; :doc:`theory` §302.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable

import numpy as np

__all__ = ["Anderson"]

#: The depth of the history (the iterates mixed less one) by default
DEPTH = 5
#: The ridge on the diagonal of the normal equations of the scaled residual differences
RIDGE = 1e-10
#: A candidate whose correction exceeds this many plain steps is not proposed
REACH = 30.0
#: A candidate whose merit exceeds this share of that of its iterate is rejected
GROWTH = 1.15


class Anderson:
    """Type-II Anderson acceleration of a fixed point (see the module): ``depth`` ``m``,
    the number of past iterates mixed with the last one; ``relaxation`` ``ω`` of the plain
    update; ``weight``: the weights of the components in the norm (an array that
    broadcasts to the iterates; None: all one); ``ridge``, ``reach``, ``growth`` and
    ``wait``: the safeguards; ``project``: a function that brings a candidate back to the
    admissible set (None: none).

    The counts of the iteration: ``evaluations`` (the residuals given to :meth:`step`),
    ``extrapolations`` (the candidates proposed), ``rejections`` (those rejected at their
    evaluation) and ``resets`` (the histories cleared by a safeguard)."""

    def __init__(
        self,
        depth: int = DEPTH,
        *,
        relaxation: float = 1.0,
        weight=None,
        ridge: float = RIDGE,
        reach: float = REACH,
        growth: float = GROWTH,
        wait: int = 0,
        project: Callable[[np.ndarray], np.ndarray] | None = None,
    ):
        if isinstance(depth, bool) or int(depth) != depth or depth < 0:
            raise ValueError("Anderson: depth, an integer >= 0 (0: the plain iteration)")
        if not 0.0 < float(relaxation) <= 2.0:
            raise ValueError("Anderson: relaxation in (0, 2]")
        if not (float(ridge) > 0.0 and float(reach) > 0.0 and float(growth) >= 1.0):
            raise ValueError("Anderson: ridge > 0, reach > 0, growth >= 1")
        if isinstance(wait, bool) or int(wait) != wait or wait < 0:
            raise ValueError("Anderson: wait, an integer >= 0")
        self.wait = int(wait)
        #: the merit of the last evaluation and the decreases in a row up to it
        self._last_merit = math.inf
        self._decreases = 0
        self.depth = int(depth)
        self.relaxation = float(relaxation)
        self.ridge, self.reach, self.growth = float(ridge), float(reach), float(growth)
        self.weight = None if weight is None else np.sqrt(np.asarray(weight, dtype=float))
        self.project = project
        #: the plain updates ``g_i``, their residuals ``r_i`` and the weighted residuals
        self._history: deque = deque(maxlen=self.depth + 1)
        #: the iterate under check: (its plain update, its merit), set when the last step
        #: proposed a candidate
        self._pending: tuple[np.ndarray, float] | None = None
        self.evaluations = self.extrapolations = self.rejections = self.resets = 0

    # -- the iteration -------------------------------------------------------------------

    def reset(self) -> None:
        """Clear the history (and any candidate under check): the next step is the plain
        update. At a new step of a loading path, or wherever the map changes."""
        self._history.clear()
        self._pending = None
        self._last_merit = math.inf
        self._decreases = 0

    def norm(self, r: np.ndarray) -> float:
        """The weighted Euclidean norm of a residual."""
        return float(np.linalg.norm(self._weighted(r)))

    def merit(self, r: np.ndarray) -> float:
        """The merit of an iterate: the weighted norm of its residual."""
        return self.norm(r)

    def step(self, x: np.ndarray, r: np.ndarray, merit: float | None = None) -> np.ndarray:
        """The next iterate from the iterate ``x`` and its residual ``r = G(x) - x``
        (``merit``: that of ``x``, by default the weighted norm of ``r``).

        If ``x`` is a candidate of the last step whose merit grew beyond ``growth`` times
        that of the iterate it came from, or is not finite, it is rejected: the plain
        update of that iterate is returned (to be evaluated next) and the history is
        cleared. Otherwise the plain update ``x + ω r`` enters the history, and the
        candidate of the mix is returned when the history allows one, the plain update
        otherwise."""
        x = np.asarray(x, dtype=float)
        r = np.asarray(r, dtype=float)
        self.evaluations += 1
        value = self.merit(r) if merit is None else float(merit)
        if self._pending is not None:
            fallback, before = self._pending
            self._pending = None
            if not (math.isfinite(value) and np.all(np.isfinite(r))) or (
                value > self.growth * before
            ):
                self.rejections += 1
                self._history.clear()
                self._last_merit, self._decreases = before, 0
                return fallback.copy()
        if not np.all(np.isfinite(r)):
            raise FloatingPointError("Anderson: a residual that is not finite")
        g = x + self.relaxation * r
        if self.depth == 0:
            return g
        decreased = value < self._last_merit < math.inf  # (the first one: no decrease)
        self._last_merit = value
        if self.wait:
            self._decreases = self._decreases + 1 if decreased else 0
            if not decreased:  # a merit that grows: no fixed point near, the plain update
                self._history.clear()
        self._history.append((g, r.copy(), self._weighted(r).ravel()))
        if len(self._history) < 2 or self._decreases < self.wait:
            return g
        candidate = self._mix(g)
        if candidate is None:
            return g
        if self.project is not None:
            candidate = np.asarray(self.project(candidate), dtype=float)
        self.extrapolations += 1
        self._pending = (g, value)
        return candidate

    @property
    def pending(self) -> bool:
        """Whether the last iterate returned is a candidate under check."""
        return self._pending is not None

    def propose(self, x: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """The plain update ``x + ω r`` of the iterate ``x`` and its residual ``r``, which
        enters the history, and the candidate of the mix (None while the history holds one
        iterate, or where the ``reach`` clears it): the extrapolation without the checks of
        :meth:`step`, for a scheme that decides itself which to take (the microdamage of
        cleavage planes)."""
        x = np.asarray(x, dtype=float)
        r = np.asarray(r, dtype=float)
        self.evaluations += 1
        g = x + self.relaxation * r
        if self.depth == 0 or not np.all(np.isfinite(r)):
            self._history.clear()
            return g, None
        self._history.append((g, r.copy(), self._weighted(r).ravel()))
        if len(self._history) < 2:
            return g, None
        candidate = self._mix(g)
        if candidate is not None:
            self.extrapolations += 1
        return g, candidate

    # -- the least squares ---------------------------------------------------------------

    def _weighted(self, r: np.ndarray) -> np.ndarray:
        return r if self.weight is None else self.weight * r

    def _mix(self, g: np.ndarray) -> np.ndarray | None:
        """The candidate of the history (whose last entry is the plain update ``g``), or
        None when a safeguard clears it."""
        bases, _, weighted = zip(*self._history, strict=True)
        rw = np.asarray(weighted)
        dr = np.diff(rw, axis=0)  # (m_k, n): the differences of the weighted residuals
        scale = float(np.linalg.norm(dr, axis=1).max())
        if not math.isfinite(scale) or scale <= np.finfo(float).tiny:
            self._clear()
            return None
        dr /= scale
        normal = dr @ dr.T
        normal.flat[:: len(dr) + 1] += self.ridge
        try:
            gamma = np.linalg.solve(normal, dr @ (rw[-1] / scale))
        except np.linalg.LinAlgError:
            self._clear()
            return None
        dg = np.diff(np.asarray(bases), axis=0)
        correction = np.tensordot(gamma, dg, axes=(0, 0))
        plain = self.relaxation * float(np.linalg.norm(rw[-1]))
        if not (np.all(np.isfinite(correction)) and np.all(np.isfinite(gamma))) or (
            self.norm(correction) > self.reach * plain
        ):
            self._clear()
            return None
        return g - correction

    def _clear(self) -> None:
        """A safeguard clears the history but the last plain update."""
        self.resets += 1
        last = self._history[-1]
        self._history.clear()
        self._history.append(last)

    def counts(self) -> dict[str, int]:
        """The counts of the iteration (see the class)."""
        return {
            "evaluations": self.evaluations,
            "extrapolations": self.extrapolations,
            "rejections": self.rejections,
            "resets": self.resets,
        }
