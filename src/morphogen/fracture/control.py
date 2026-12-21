"""Paths of softening solids controlled by the energy they dissipate.

Under prescribed displacements a solid that softens has no equilibrium beyond a point
where the displacement turns back (a snap-back); under prescribed forces, none beyond its
peak. The arc length of Riks follows a path through such points when the whole structure
is nonlinear, but a crack is nonlinear at a few points only, and the hyperplane of Riks
then hardly constrains the solution. Gutiérrez (2004) constrains instead the energy that
a step dissipates: it grows monotonically along the path, whatever the load and the
displacement do (Remmers 2006, §5.5; Verhoosel, Remmers & Gutiérrez 2009; May, Vignollet
& de Borst 2016).

**The constraint.** At equilibrium the internal forces ``f`` balance the external ones
(the reactions of the prescribed displacements and the loads). A solid whose bulk is
elastic and whose damage unloads along secants to the origin stores the energy ``V = ½
u · f``. The external work of a step from ``(u₀, f₀)`` to ``(u, f)`` is, by the
trapezoidal rule, ``½ (f₀ + f) · (u − u₀)``, so the energy the step dissipates is

``Δτ = ½ (f₀ + f) · (u − u₀) − ½ (u · f − u₀ · f₀) = ½ (f₀ · u − u₀ · f)``,

the area swept between the two states in the plane of the load and the displacement
(the triangles of Gutiérrez: equation 5.47 of Remmers, equation 21 of May et al., which
are this expression under prescribed forces ``f = λ f̂`` or prescribed displacements ``u
= λ û``). A step is the equilibrium together with ``½ (f₀ · u − u₀ · f) = Δτ``: the load
factor ``λ`` becomes an unknown, solved with the displacements by Newton's method on the
bordered system

``[K_ff  g] [δu]   [r]``
``[c_fᵀ  c_λ] [δλ] = −[φ]``,

``r`` the residual of the free degrees of freedom, ``g = ∂r/∂λ``, ``φ`` the constraint and
``c`` its derivatives, by two solutions with the factorized ``K_ff`` (the bordering
algorithm). A path starts under the control of its displacements and switches to that
of its dissipation once a step dissipates more than ``switch`` (Remmers' ``τ_init``); the
first ``Δτ`` is what that step dissipated, or ``step``. Each next one is scaled by
``0.5^((k − k_opt)/4)`` for a step of ``k`` Newton iterations (Riks' optimum ``k_opt =
5``), within ``[min_step, max_step]`` (``α Gc ℓ``, Remmers' equation 5.52, keeps the front
of a cohesive zone within an element a step). A step that fails is retried at half its
``Δτ``. Nothing dissipates once the solid is broken, or while it unloads or reloads
elastically, and no step of positive ``Δτ`` exists then: the path switches back to the
control of its displacements (Verhoosel et al. 2009), up to the final load factor.

The expression is exact for elastic bulks and laws that unload along secants (the
bilinear and exponential laws of :mod:`morphogen.fracture.cohesive`); the dissipation of
plasticity or friction, which unload along their elastic stiffness, is not measured by
it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = ["DissipationControl", "dissipated", "next_step"]


@dataclass(frozen=True)
class DissipationControl:
    """The control of a path by its dissipation (see the module): ``switch``, the energy
    dissipated in one step beyond which the control switches from the displacements to
    the dissipation; ``step``, the first ``Δτ`` (by default what the switching step
    dissipated); ``min_step`` and ``max_step`` its bounds; ``iterations``, the optimal
    number of Newton iterations of a step (``k_opt``); ``back``, switch back to the
    control of the displacements when no step dissipates any more (otherwise stop there);
    ``max_steps``, the largest number of steps under this control."""

    switch: float
    step: float | None = None
    min_step: float = 0.0
    max_step: float = math.inf
    iterations: int = 5
    back: bool = True
    max_steps: int = 2000

    def __post_init__(self) -> None:
        if not (math.isfinite(self.switch) and self.switch > 0):
            raise ValueError("DissipationControl: a positive switch energy")
        if self.step is not None and not (math.isfinite(self.step) and self.step > 0):
            raise ValueError("DissipationControl: a positive first step")
        if not (self.min_step >= 0 and self.max_step > self.min_step):
            raise ValueError("DissipationControl: 0 <= min_step < max_step")
        if self.iterations < 1 or self.max_steps < 1:
            raise ValueError("DissipationControl: positive iterations and max_steps")

    def first(self, dissipated_by_switch: float) -> float:
        """The first ``Δτ`` under this control."""
        value = self.step if self.step is not None else dissipated_by_switch
        return self.clip(value)

    def clip(self, value: float) -> float:
        return min(max(value, self.min_step), self.max_step)

    def next(self, previous: float, iterations: int) -> float:
        """The ``Δτ`` after a step of ``iterations`` Newton iterations at ``previous``."""
        return self.clip(next_step(previous, iterations, self.iterations))


def dissipated(f0, u0, f1, u1) -> float:
    """The energy dissipated between two states of equilibrium of a solid whose energy is
    ``½ u · f`` (see the module): ``½ (f₀ · u₁ − u₀ · f₁)``."""
    return 0.5 * (float(np.dot(f0, u1)) - float(np.dot(u0, f1)))


def next_step(previous: float, iterations: int, optimal: int = 5) -> float:
    """The next ``Δτ`` after a step of ``iterations`` Newton iterations: ``previous ×
    0.5^((iterations − optimal)/4)`` (Remmers 2006, equation 5.51, after Riks)."""
    return previous * 0.5 ** ((iterations - optimal) / 4.0)
