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

**The arc length.** A structure that snaps without dissipating anything (a shallow arch, a
sheet of rubber with holes) has no such measure: :class:`ArcLengthControl` prescribes the
length of each step instead, ``|u − u₀| = ℓ`` over all the degrees of freedom, the
prescribed ones included (Riks 1979; Crisfield 1981, without the load factor in the norm),
from a predictor along the tangent of the path, in the sense of the last step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.sparse.linalg as spla

__all__ = [
    "ArcLengthControl",
    "DissipationControl",
    "Path",
    "dissipated",
    "follow_path",
    "next_step",
]


@dataclass(frozen=True)
class DissipationControl:
    """The control of a path by its dissipation (see the module): ``switch``, the energy
    dissipated in one step beyond which the control switches from the displacements to
    the dissipation; ``step``, the first ``Δτ`` (by default what the switching step
    dissipated); ``min_step`` and ``max_step`` its bounds; ``iterations``, the optimal
    number of Newton iterations of a step (``k_opt``); ``back``, switch back to the
    control of the displacements when no step dissipates any more (otherwise stop there);
    ``max_steps``, the largest number of steps under this control; ``measure``, the
    dissipation of a step: ``"secant"``, ``½ (f₀ · u − u₀ · f)`` (solids that unload along
    secants, small rotations), or ``"nonlinear"``, ``½ (f₀ − f₀*) · Δu`` (Verhoosel,
    Remmers & Gutiérrez 2009, their equation 49: large rotations, the dissipative forces
    ``f₀ − f₀*`` of the converged state given by the system, :func:`follow_path`)."""

    switch: float
    step: float | None = None
    min_step: float = 0.0
    max_step: float = math.inf
    iterations: int = 5
    back: bool = True
    max_steps: int = 2000
    measure: str = "secant"

    def __post_init__(self) -> None:
        if not (math.isfinite(self.switch) and self.switch > 0):
            raise ValueError("DissipationControl: a positive switch energy")
        if self.step is not None and not (math.isfinite(self.step) and self.step > 0):
            raise ValueError("DissipationControl: a positive first step")
        if not (self.min_step >= 0 and self.max_step > self.min_step):
            raise ValueError("DissipationControl: 0 <= min_step < max_step")
        if self.iterations < 1 or self.max_steps < 1:
            raise ValueError("DissipationControl: positive iterations and max_steps")
        if self.measure not in ("secant", "nonlinear"):
            raise ValueError("DissipationControl: the measure 'secant' or 'nonlinear'")

    def first(self, dissipated_by_switch: float) -> float:
        """The first ``Δτ`` under this control."""
        value = self.step if self.step is not None else dissipated_by_switch
        return self.clip(value)

    def clip(self, value: float) -> float:
        return min(max(value, self.min_step), self.max_step)

    def next(self, previous: float, iterations: int) -> float:
        """The ``Δτ`` after a step of ``iterations`` Newton iterations at ``previous``."""
        return self.clip(next_step(previous, iterations, self.iterations))


@dataclass(frozen=True)
class ArcLengthControl:
    """The control of a path by its arc length (see the module), for the elastic snaps of
    solids in finite strains, in contact or not: ``step``, the change of the load factor of
    the first step (by default that of a step under the prescribed displacements); the
    length of the next ones is scaled after their Newton iterations (:func:`next_step`,
    ``iterations`` the optimum), up to ``longest`` times that of the first (a step longer
    than a narrow snap would pass over it); ``max_steps``, the largest number of steps."""

    step: float | None = None
    longest: float = 4.0
    iterations: int = 5
    max_steps: int = 1000

    def __post_init__(self) -> None:
        if self.step is not None and not (math.isfinite(self.step) and self.step > 0):
            raise ValueError("ArcLengthControl: a positive first step")
        if not self.longest >= 1.0:
            raise ValueError("ArcLengthControl: longest >= 1")
        if self.iterations < 1 or self.max_steps < 1:
            raise ValueError("ArcLengthControl: positive iterations and max_steps")


def dissipated(f0, u0, f1, u1) -> float:
    """The energy dissipated between two states of equilibrium of a solid whose energy is
    ``½ u · f`` (see the module): ``½ (f₀ · u₁ − u₀ · f₁)``."""
    return 0.5 * (float(np.dot(f0, u1)) - float(np.dot(u0, f1)))


def next_step(previous: float, iterations: int, optimal: int = 5) -> float:
    """The next ``Δτ`` after a step of ``iterations`` Newton iterations: ``previous ×
    0.5^((iterations − optimal)/4)`` (Remmers 2006, equation 5.51, after Riks)."""
    return previous * 0.5 ** ((iterations - optimal) / 4.0)


# -- a path of any system --------------------------------------------------------------------


@dataclass
class Path:
    """The steps of a path (:func:`follow_path`): the load factors, the forces (reactions
    and loads) summed over the dofs of each prescribed set, the energy each step
    dissipated, the control of each step (0: the prescribed values, 1: the dissipation),
    the Newton iterations, the displacements of the steps (with ``fields``) and the last
    one; ``info``: the steps under the dissipation refused (they damaged nothing or
    leapt), failed, the hand-overs to the dissipation and the returns to the prescribed
    values."""

    loads: np.ndarray
    forces: np.ndarray
    dissipated: np.ndarray
    control: np.ndarray
    iterations: np.ndarray
    fields: list
    displacement: np.ndarray
    info: dict = None


def _course(value, size):
    if callable(value):
        return lambda t: np.broadcast_to(np.asarray(value(t), dtype=float), (size,)).ravel()
    amplitude = np.broadcast_to(np.asarray(value, dtype=float), (size,)).ravel().copy()
    return lambda t: t * amplitude


def follow_path(system, prescribed, *, load: float = 1.0, steps: int = 20, forces=None,
                control: DissipationControl | None = None, tol: float = 1e-6,
                max_newton: int = 25, max_cuts: int = 12, fields: bool = False,
                strict: bool = True) -> Path:  # fmt: skip
    """Follow the path of a ``system`` whose degrees of freedom ``prescribed`` (pairs of
    dofs and their values: an amplitude multiplied by the load factor, or a function of the
    load factor) and loads ``forces`` (an amplitude, or a function of the load factor,
    over all the dofs) grow with the load factor to ``load`` in ``steps`` steps, divided
    when Newton's method fails; with a ``control``, by the energy each step dissipates
    once a step dissipates more than its ``switch`` (see the module).

    The ``system`` has ``n_dofs``, ``forces(u, tangent)`` returning the internal forces
    and their sparse tangent (None without ``tangent``) from its committed state, which it
    updates as a trial; ``commit()``, which makes the trial its state; and ``grew()``,
    whether the trial grew the history of any point (a step under the dissipation that
    damages nothing is refused). ``strict``: raise where no step converges (otherwise
    the path ends there, ``info["stopped"]`` saying why). With the ``"nonlinear"``
    measure of the control, it also has ``dissipative_forces(u)``: ``f − f*`` at its
    committed state (Verhoosel et al. 2009), zero where nothing damages; the switch to the
    control is decided by the secant measure (the earlier), and a step that fails under
    the nonlinear one (few points damaging) is tried again under the secant one."""
    n = int(system.n_dofs)
    nonlinear = control is not None and control.measure == "nonlinear"
    if nonlinear and not hasattr(system, "dissipative_forces"):
        raise ValueError("control: the 'nonlinear' measure needs dissipative_forces(u)")
    sets, courses = [], []
    for dofs, value in prescribed:
        dofs = np.atleast_1d(np.asarray(dofs, dtype=np.int64))
        sets.append(dofs)
        courses.append(_course(value, len(dofs)))
    dofs = np.concatenate(sets) if sets else np.zeros(0, dtype=np.int64)
    if len(np.unique(dofs)) != len(dofs):
        raise ValueError("prescribed: a degree of freedom is given twice")
    free = np.setdiff1d(np.arange(n), dofs)

    def values_at(t):
        return np.concatenate([c(t) for c in courses]) if courses else np.zeros(0)

    loads_at = _course(np.zeros(n) if forces is None else forces, n)

    def residuals(u, lam, tangent):
        u[dofs] = values_at(lam)
        f, k = system.forces(u, tangent)
        ext = loads_at(lam)
        return f, k, ext, f[free] - ext[free]

    def solve(k, rhs_columns):
        lu = spla.splu(k[free][:, free].tocsc(), permc_spec="MMD_AT_PLUS_A")
        return [lu.solve(r) for r in rhs_columns]

    u = np.zeros(n)
    lam = 0.0
    applied = np.zeros(n)
    loads, totals, spent_all, controls, its, snaps = [0.0], [], [0.0], [0], [0], []
    totals.append(np.array([applied[s].sum() for s in sets]))
    if fields:
        snaps.append(u.copy())
    span = (load - lam) / steps
    step, cuts, mode, tau, previous, spurious, under = span, 0, 0, 0.0, None, 0, 0
    flips = 0  # the hand-overs to the dissipation since the last converged step
    q0 = np.zeros(n) if nonlinear else None  # the dissipative forces of the converged state
    secant_now = False
    info = {"refused": 0, "failed": 0, "handovers": 0, "returns": 0}
    while lam < load * (1 - 1e-12):
        if mode == 1:
            if under >= control.max_steps:
                break
            if previous is not None:
                scale = tau / previous[2] if previous[2] > 0 else 1.0
                u_try, target = u + scale * previous[0], lam + scale * previous[1]
            else:
                u_try, target = u.copy(), lam
            ok, iterations, u_try, target, f, ext = _bordered(
                residuals, solve, values_at, loads_at, dofs, free, u, applied, u_try, target,
                tau, tol, max_newton, None if secant_now else q0)  # fmt: skip
            if ok and (not system.grew() or abs(target - lam) > _leap(span, lam)):
                info["refused"] += 1
                spurious += 1
                tau *= 0.25
                previous = None
                if spurious > 2:
                    if not control.back:
                        break
                    mode, cuts, step, spurious = 0, 0, span, 0
                    info["returns"] += 1
                continue
            if not ok:
                info["failed"] += 1
                cuts += 1
                tau *= 0.5
                secant_now = nonlinear  # retried under the secant measure (few points damaging)
                previous = None if cuts > 1 else previous
                if cuts > max_cuts or tau < control.min_step:
                    if not control.back:
                        break
                    mode, cuts, step, previous = 0, 0, span, None
                    info["returns"] += 1
                continue
            spurious = 0
            step = target - lam
        else:
            step = min(step, load - lam)
            target = lam + step
            u_try = _predicted(residuals, solve, values_at, loads_at, dofs, free, u, lam,
                               target)  # fmt: skip
            ok, iterations = False, 0
            scale = None
            for iterations in range(1, max_newton + 1):
                f, k, ext, r = residuals(u_try, target, True)
                norm = float(np.linalg.norm(r))
                if scale is None:
                    scale = max(float(np.linalg.norm(f)), float(np.linalg.norm(ext)), 1e-30)
                if not np.isfinite(norm):
                    break
                if norm <= tol * scale and iterations > 1:
                    ok = True
                    break
                try:
                    (du,) = solve(k, [-r])
                except RuntimeError:
                    break
                alpha = 1.0
                for _ in range(4):
                    trial = u_try.copy()
                    trial[free] += alpha * du
                    _, _, _, r_t = residuals(trial, target, False)
                    if np.linalg.norm(r_t) < norm or alpha < 0.2:
                        break
                    alpha *= 0.5
                u_try[free] += alpha * du
                scale = max(scale, float(np.linalg.norm(f)))
            if not ok:
                cuts += 1
                if control is not None and cuts > 2 and flips < 4:
                    # a snap-back under the prescribed values: the dissipation takes over
                    mode, cuts, flips = 1, 0, flips + 1
                    info["handovers"] += 1
                    tau = control.first(max(previous[2] if previous else 0.0, control.switch))
                    continue
                if cuts > max_cuts:
                    message = f"path: no convergence at load {target:g} (from {lam:g}; {info})"
                    if strict:
                        raise RuntimeError(message)
                    info["stopped"] = message
                    break
                step *= 0.5
                continue
        new = np.zeros(n)
        new[dofs] = f[dofs]
        new[free] = ext[free]
        secant = dissipated(applied, u, new, u_try)
        spent = 0.5 * float(q0 @ (u_try - u)) if nonlinear else secant
        if nonlinear and mode == 1 and secant_now:
            spent = secant
        secant_now = False
        system.commit()
        if nonlinear:
            q0 = np.asarray(system.dissipative_forces(u_try), dtype=float)
        controls.append(mode)
        flips = 0
        if mode == 1:
            under += 1
            previous = (u_try - u, step, tau)
            tau = control.next(tau, iterations)
        elif control is not None:  # (the switch by the secant measure, the earlier)
            previous = (u_try - u, step, max(spent, secant))
            if max(spent, secant) > control.switch:
                mode, tau = 1, control.first(max(spent, secant))
        u, lam, applied = u_try, target, new
        cuts = 0
        loads.append(lam)
        totals.append(np.array([applied[s].sum() for s in sets]))
        spent_all.append(spent)
        its.append(iterations)
        if fields:
            snaps.append(u.copy())
        if mode == 0 and iterations <= 4:
            step = min(step * 1.5, span)
    return Path(np.array(loads), np.array(totals), np.array(spent_all),
                np.array(controls, dtype=np.int8), np.array(its), snaps, u, info)  # fmt: skip


def _predicted(residuals, solve, values_at, loads_at, dofs, free, u, lam, target):
    """The first iterate of a step under the prescribed values: the converged state moved
    along its tangent, ``K_ff δu_f = −(K_fD Δu_D − ΔF_f)`` (the prescribed displacements
    alone would distort the elements next to them)."""
    trial = u.copy()
    _, k, _, _ = residuals(trial, lam, True)
    change = values_at(target) - values_at(lam)
    loads = loads_at(target)[free] - loads_at(lam)[free]
    try:
        (du,) = solve(k, [loads - k[free][:, dofs] @ change])
    except RuntimeError:
        return u.copy()
    if not np.all(np.isfinite(du)):
        return u.copy()
    trial = u.copy()
    trial[free] += du
    return trial


def _leap(span: float, lam: float) -> float:
    """The change of the load factor beyond which a step under the dissipation leaps: it met
    its constraint elsewhere than on the path (the forces nearly zero once broken)."""
    return max(4.0 * abs(span), 0.5 * abs(lam))


def _bordered(residuals, solve, values_at, loads_at, dofs, free, u0, f0, u_try, lam, tau, tol,
              max_newton, q0=None):  # fmt: skip
    """Newton's method on the equilibrium and ``½ (f₀ · u − u₀ · f) = tau`` (see the module
    and :meth:`morphogen.fracture.cohesive.CohesiveProblem.run`), or, with the dissipative
    forces ``q0`` of the converged state, ``½ q0 · (u − u₀) = tau`` (Verhoosel et al. 2009,
    equation 49)."""
    ok, iterations, scale = False, 0, None
    energy = max(abs(float(f0 @ u0)), 1e-300)
    f = ext = None

    def constraint(f_t, ext_t, u_t):
        if q0 is not None:
            return 0.5 * float(q0 @ (u_t - u0)) - tau
        fe = f_t.copy()
        fe[free] = ext_t[free]
        return 0.5 * (float(f0 @ u_t) - float(u0 @ fe)) - tau

    for iterations in range(1, max_newton + 1):
        f, k, ext, r = residuals(u_try, lam, True)
        phi = constraint(f, ext, u_try)
        if not (np.all(np.isfinite(r)) and math.isfinite(phi)):
            break
        norm = float(np.linalg.norm(r))
        if scale is None:
            scale = max(float(np.linalg.norm(f)), float(np.linalg.norm(ext)), 1e-30)
        if norm <= tol * scale and abs(phi) <= max(tol * tau, 1e-13 * energy) and iterations > 1:
            ok = True
            break
        h = 1e-7 * max(1.0, abs(lam))
        dv = (values_at(lam + h) - values_at(lam - h)) / (2 * h)
        dl = (loads_at(lam + h)[free] - loads_at(lam - h)[free]) / (2 * h)
        kf, kd = k[free], k[dofs]
        g = kf[:, dofs] @ dv - dl
        if q0 is not None:
            c_free = 0.5 * q0[free]
            c_lam = 0.5 * float(q0[dofs] @ dv)
        else:
            c_free = 0.5 * f0[free] - 0.5 * (kd[:, free].T @ u0[dofs])
            c_lam = 0.5 * float(f0[dofs] @ dv) - 0.5 * float(u0[free] @ dl)
            c_lam -= 0.5 * float(u0[dofs] @ (kd[:, dofs] @ dv))
        try:
            a, b = solve(k, [-r, -g])
        except RuntimeError:
            break
        denominator = c_lam + float(c_free @ b)
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))) or denominator == 0.0:
            break
        dlam = -(phi + float(c_free @ a)) / denominator
        du = a + dlam * b
        merit = (norm / scale) ** 2 + (phi / tau) ** 2
        alpha = 1.0
        for _ in range(4):
            trial = u_try.copy()
            trial[free] += alpha * du
            f_t, _, ext_t, r_t = residuals(trial, lam + alpha * dlam, False)
            phi_t = constraint(f_t, ext_t, trial)
            merit_t = (float(np.linalg.norm(r_t)) / scale) ** 2 + (phi_t / tau) ** 2
            if merit_t < merit or alpha < 0.2:
                break
            alpha *= 0.5
        u_try[free] += alpha * du
        lam += alpha * dlam
    return ok, iterations, u_try, lam, f, ext  # (the system's trial: the last evaluation)
