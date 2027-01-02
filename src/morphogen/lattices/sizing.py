"""The sections of the struts of a frame for its least volume, under limits on its stresses,
its buckling and its displacements, for many load cases and, if asked, after the loss of any
joint or strut (theory notes §463).

**The problem.** The unknowns are the areas ``a_j`` of the struts (or of groups of them that
share one), their sections growing in proportion; the volume ``Σ a_j L_j`` is the least for
which, in every load case and in every state of the frame (whole, and after each loss),

* the von Mises stress of each strut keeps :attr:`Limits.stress
  <morphogen.lattices.damage.Limits>`;
* the axial force of each strut times the required load factor keeps its own Euler load with
  hinged ends (``π² EI / (ends L)²``; ``ends = None``: no such limit);
* the frame itself does not buckle below the required load factor (the exact test of
  :mod:`~morphogen.lattices.stability`, its members and the whole together);
* the displacements keep their limit;
* the areas stay within bounds, and within a ``ratio`` of one another at each joint.

**The stress ratio**, the classical fully stressed design, comes first: the area of a strut
is multiplied by a power of its worst utilisation, ``a ← a u^(1/(1+η))``, until the areas
settle. It knows nothing of the other struts: it ends at a design, often a good one, that is
in general not a minimum, and it takes no account of the displacements and of the buckling
of the whole (the areas are all scaled up in the end as these require).

**Sequential linear programming** goes on from there. Each limit is linearized in the
logarithms of the areas, in which the force over the area of a determinate truss and its
Euler load are exactly linear, with the exact derivatives: those of a stress, an axial force or a
displacement of any damaged state by one adjoint solution in that state (from the
flexibility of the whole frame, by Woodbury's identity), those of a critical load factor by
its mode ``φ`` and one adjoint solution for the axial forces it depends on,

    dλ/da_j = -[φᵀ (∂K/∂a_j) φ + λ Σ_s (φᵀ (∂K/∂N_s) φ) dN_s/da_j] / [Σ_s N_s φᵀ (∂K/∂N_s) φ].

The stress of a strut counts at both of its ends, which are often equally loaded at an optimum.
The linear program then moves the areas by a bounded step, with a penalty on what the limits
still miss; a step that does not lower the volume plus the penalty is taken back and
shortened. The steps end at a local minimum (Karush–Kuhn–Tucker) of the sizing, not at a proved
global one: the fail-safe layouts of :mod:`~morphogen.lattices.failsafe` give a proved bound
for trusses under stress limits alone.

**Losses.** Every state has its own stresses and its own buckling; only few govern. The
frame is sized whole first, all the losses are then checked
(:func:`~morphogen.lattices.damage.damage_check`), those it does not survive join a working
set, and it is sized again, until it survives them all. The design returned has passed the
check of every loss.

Typical use::

    from morphogen.lattices import Limits, fixed, force, lattice_structure, size_struts

    lattice = lattice_structure((8, 2, 2), 10.0, ("cubic", "bcc"), 0.8)
    tip = {"plane": {"x": "max"}}
    cases = [[force(tip, [0, 0, -300.0])], [force(tip, [0, 200.0, 0])]]
    sized = size_struts(
        lattice, fixed({"plane": {"x": "min"}}), cases, {"young": 70e3, "poisson": 0.33},
        limits=Limits(stress=200.0, factor=1.5), bounds=(0.3, 3.0), hits="joints",
    )
    sized.volume, sized.report.summary()["fail"]      # 0 joints are critical
    sized.structure()                                 # the lattice with these radii
"""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, field, replace

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from morphogen._utils import check_positive
from morphogen.lattices.damage import (
    DamageReport,
    Limits,
    LoadedFrame,
    _watched,
    damage_check,
    joint_hits,
    strut_hits,
)
from morphogen.lattices.stability import pinned_load, strut_terms
from morphogen.settings import without_blas_threads

#: The methods of sizing
METHODS = ("programming", "ratio")
#: The exponent ``η`` of the stress ratio: ``a ← a u^(1/(1+η))``
DAMPING = 0.5
#: The penalty of a relative violation, in volumes of the frame: above the multipliers of
#: the limits, whose sum is at most 1 (every utilisation falls at least as the areas grow), so
#: that the steps end where the limits hold
PENALTY = 3.0
#: The sizing ends when this many designs in a row have together gained less than its tolerance
PATIENCE = 8
#: The first and the largest step of the logarithms of the areas
STEPS = (0.15, 0.5)
#: The growth of the step after one whose gain was foretold well
GROWTH = 1.7
#: The utilisation of a limit from which it enters the linear programs: what a step cannot
#: bring to the limit is left out (its logarithm beyond ``-REACH`` steps)
REACH = 3.0
#: The load cases, the worst first, whose limits are linearized for each strut
PIECES = 2
#: The load cases nearest to buckling the frame, besides those that do, that are linearized in
#: each of its states
MODES = 4
#: The derivatives below this fraction of the largest of their limit are left out of the matrix
#: of a linear program: what they add up to is fed back to it, this many times
SPARSE, FEEDBACK = 1e-3, 1
#: The load factors up to this multiple of the required one whose modes are linearized
BAND = 1.3
#: The complex step of the derivatives
STEP = 1e-30


@dataclass
class _State:
    """One state of a design: the damaged ``state`` (None: whole), its ``solver``, its
    ``response``, the logarithms of the utilisations of the stress and of the strut
    buckling (cases x m), of the displacement (cases x joints) and the critical factors
    near the required one (``modes``: case, factor, mode)."""

    state: object
    solver: object
    response: object
    stress: np.ndarray | None = None
    buckling: np.ndarray | None = None
    motion: np.ndarray | None = None
    modes: list = field(default_factory=list)


def _log(x) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.log(np.maximum(x, 1e-300))


class StrutSizing:
    """The sizing of a :class:`~morphogen.lattices.damage.LoadedFrame` (see the module):
    its ``limits``, the ``bounds`` of the radii, the largest ``ratio`` of the areas that
    meet at a joint (None: any), the ``ends`` of the struts in their own Euler load (the
    effective length over the length; None: no such limit) and the ``groups`` of the struts
    that share an area (an integer each; None: each its own). :func:`size_struts` runs it."""

    def __init__(self, frame, limits, bounds, *, ratio=None, ends=1.0, groups=None):
        self.frame = frame
        self.limits = limits if isinstance(limits, Limits) else Limits(**limits)
        lim = self.limits
        if lim.stress is lim.factor is lim.displacement is None:
            raise ValueError("limits: at least one of stress, factor and displacement")
        m = frame.frame.n_struts
        low, high = (check_positive(b, "bounds") for b in bounds)
        if not low < high:
            raise ValueError("bounds: the least and the largest radius")
        self.bounds = (low, high)
        self.ratio = None if ratio is None else float(ratio)
        if self.ratio is not None and self.ratio < 1:
            raise ValueError("ratio: at least 1")
        self.ends = None if ends is None else check_positive(ends, "ends")
        if groups is None:
            self.groups = np.arange(m)
        else:
            g = np.asarray(groups).reshape(-1)
            if len(g) != m:
                raise ValueError(f"groups: one per strut ({m})")
            self.groups = np.unique(g, return_inverse=True)[1]
        self.n_groups = int(self.groups.max()) + 1
        self.joints = _watched(frame, self.limits)
        self.log_bounds = 2.0 * np.log(np.array([low, high]))

    # the variables: x = log r² of each group

    def radii(self, x) -> np.ndarray:
        """The radii of the struts for the variables ``x`` (one per group: ``log r²``)."""
        return np.exp(0.5 * np.asarray(x))[self.groups]

    def _volumes(self, design: LoadedFrame) -> np.ndarray:
        """The volumes of the groups."""
        return np.bincount(self.groups, design.areas * design.lengths, self.n_groups)

    def _pair_joints(self) -> tuple[np.ndarray, np.ndarray]:
        """Each strut end: its joint and its group."""
        s = self.frame.frame.struts
        return np.concatenate([s[:, 0], s[:, 1]]), np.tile(self.groups, 2)

    def _even(self, x) -> np.ndarray:
        """The least areas above ``x`` that keep the ratio at each joint."""
        if self.ratio is None:
            return x
        joint, group = self._pair_joints()
        gap = math.log(self.ratio)
        x = x.copy()
        while True:
            top = np.full(self.frame.n_joints, -np.inf)
            np.maximum.at(top, joint, x[group])
            least = np.full(self.n_groups, -np.inf)
            np.maximum.at(least, group, top[joint] - gap)
            if np.all(x >= least - 1e-12):
                return x
            x = np.maximum(x, least)

    # -- a design and what it misses ------------------------------------------------------

    def evaluate(self, x, hits=(), *, modes: bool = True, band: float | None = None, **damage):
        """The design of the variables ``x``: its frame and its states (whole, then after
        each of ``hits``), with the modes, if asked, whose critical factors are below ``band``
        (:data:`BAND`) times the required one."""
        band = BAND if band is None else band
        design = self.frame.resized(self.radii(x))
        lim = self.limits
        states = []
        for hit in (None, *hits):
            state = None if hit is None else design.damaged(hit, **damage)
            solver = design.solver(state)
            response = None if solver is None else design.respond(state, solver)
            if response is None:
                raise ValueError(f"sizing: {hit.name} lost, what is left is free to move")
            s = _State(state, solver, response)
            if lim.stress is not None:
                s.stress = _log(response.stress / lim.stress)
            if lim.factor is not None and self.ends is not None:
                load = pinned_load(self.ends * design.lengths, design.bending, design.transverse)
                s.buckling = _log(-lim.factor * response.force / load)
            if lim.displacement is not None:
                u = self._watched(response.motion, state)
                s.motion = _log(u / lim.displacement)
            if lim.factor is not None and modes:
                s.modes = self._modes(design, state, response, band)
            states.append(self._condensed(s))
        return design, states

    def _condensed(self, s: _State) -> _State:
        """A state with the cases alone that the limits can need: the worst
        :data:`PIECES` of each strut within reach of the largest step (the stress ratio
        shrinks a strut below it as much as it may), those of the displacement and of the
        modes. A tenth of the memory, for frames with many losses."""
        floor = -REACH * STEPS[1]
        keep = np.zeros(len(s.response.force), dtype=bool)
        keep[[c for c, _, _ in s.modes]] = True
        for part in (s.stress, s.buckling):
            if part is not None:
                top = np.argpartition(-part, min(PIECES, len(part)) - 1, axis=0)[:PIECES]
                keep[top[np.take_along_axis(part, top, axis=0) > floor]] = True
        if s.motion is not None:
            order = np.argsort(-s.motion, axis=None)[: 2 * PIECES]
            keep[np.unravel_index(order, s.motion.shape)[0]] = True
        keep[0] |= not keep.any()
        cases = np.flatnonzero(keep)
        r, state = s.response, s.state
        none = np.zeros((len(cases), 0))
        if state is not None:
            s.solver.state = state = replace(state, loads=none)
        return _State(
            state,
            s.solver,
            replace(r, motion=r.motion[cases], force=r.force[cases], torque=none, moment=none,
                    stress=none),
            *(None if v is None else v[cases] for v in (s.stress, s.buckling, s.motion)),
            [(int(np.searchsorted(cases, c)), value, mode) for c, value, mode in s.modes],
        )  # fmt: skip

    def _watched(self, motion, state) -> np.ndarray:
        u = motion[:, self.joints, :3]
        if self.limits.component is not None:
            u = np.abs(u[:, :, "xyz".index(self.limits.component)])
        else:
            u = np.linalg.norm(u, axis=2)
        return u if state is None else np.where(state.lost[self.joints], 0.0, u)

    def _modes(self, design, state, response, band) -> list:
        """The critical modes of a state (the case, its factor, the mode): of every case that
        misses the required factor, and of the :data:`MODES` nearest to it below ``band``
        times this factor."""
        required, force = self.limits.factor, response.force
        out: list = []

        def add(cases):
            for c in cases:
                start = out[-1][2] if out else None  # (the cases of a state buckle it alike)
                out.append((int(c), *design.buckling_pair(force[c], required, state, start=start)))

        missed = design.unstable_cases(force, required, state)
        add(missed)
        rest = np.setdiff1d(np.arange(len(force)), missed)
        near = design.unstable_cases(force, band * required, state, among=rest)
        if len(near) > MODES:
            if not out:
                add(near[:1])
                near = near[1:]
            above = [design.mode_factor(force[c], out[-1][2], state) for c in near]
            near = near[np.argsort(above, kind="stable")[:MODES]]
        add(near)
        return out

    def missed(self, states) -> tuple[float, float]:
        """The sum of what the limits of the ``states`` miss (the logarithms of the
        utilisations above 1, the worst of each strut) and the largest."""
        rows = []
        for name in ("stress", "buckling"):
            values = [getattr(s, name) for s in states if getattr(s, name) is not None]
            if values:
                rows.append(np.max([v.max(axis=0) for v in values], axis=0))
        for s in states:
            if s.motion is not None:
                rows.append([s.motion.max()])
            rows += [[math.log(self.limits.factor / value)] for _, value, _ in s.modes]
        every = np.concatenate([np.ravel(r) for r in rows]) if rows else np.zeros(1)
        return float(np.maximum(every, 0.0).sum()), float(every.max())

    # -- the stress ratio -------------------------------------------------------------------

    def _ratio(self, x, hits, iterations, tolerance, damage, note):
        """The fully stressed design from ``x``: at most ``iterations`` changes."""
        if self.limits.stress is None and (self.limits.factor is None or self.ends is None):
            return x  # no limit of the struts themselves
        for _ in range(iterations):
            design, states = self.evaluate(x, hits, modes=False, **damage)
            worst = np.full(self.frame.frame.n_struts, -np.inf)
            for s in states:
                for part in (s.stress, s.buckling):
                    if part is not None:
                        worst = np.maximum(worst, part.max(axis=0))
            use = np.full(self.n_groups, -np.inf)
            np.maximum.at(use, self.groups, worst)
            change = np.clip(use / (1.0 + DAMPING), -0.7, 0.7)
            new = self._even(np.clip(x + change, *self.log_bounds))
            note("ratio", design, states, None)
            done = np.abs(new - x).max() < tolerance
            x = new
            if done:
                break
        return x

    def _secured(self, x, hits, damage, tries: int = 30):
        """The design scaled up just as the limits require (the areas at their largest bound
        stay): the utilisations fall as the areas to a power between 1 and 2, found by
        secants from below."""
        power, before = 2.0, None
        for _ in range(tries):
            design, states = self.evaluate(x, hits, **damage)
            worst = self.missed(states)[1]
            if worst <= 1e-9:
                break
            if before is not None and before[0] > worst:
                power = float(np.clip((before[0] - worst) / before[1], 0.5, 2.0))
            lift = worst / power + 1e-7
            new = np.minimum(x + lift, self.log_bounds[1])
            if np.array_equal(new, x):
                break
            before, x = (worst, lift), new
        return x, design, states

    # -- the derivatives ----------------------------------------------------------------------

    def _changes(self, design, force=None) -> np.ndarray:
        """The derivatives (m x 6) of the terms of the struts with respect to the logarithms
        of their areas, the axial ``force`` held."""
        x = 1.0 + 1j * STEP
        transverse = None if design.transverse is None else design.transverse * x
        terms = strut_terms(
            design.lengths, design.axial * x, design.bending * x**2, design.torsion * x**2,
            transverse, force, design.polar * x,
        )  # fmt: skip
        return terms.imag / STEP

    def _stress_rows(self, design, s: _State, change, pairs) -> tuple[np.ndarray, np.ndarray]:
        """The logarithms of the utilisations of the stress of ``pairs`` (case, strut) and their
        derivatives: at the end of the strut where the moment is the larger and, where the
        stress at the other end is near to it, there too (either may govern after a step)."""
        a = design.assembly
        c, k = pairs
        strains = a.strains(s.response.motion[c])
        row = np.arange(len(k))
        strains = [v[row, k] for v in strains]

        def numbers(x, k, first, strains):
            """The force, torque and moment of the struts at their ``first`` or second end, and
            the stress there, the areas times ``x``."""
            stretch, twist, d, t1, t2 = strains
            inertia = design.bending[k] / design.frame.young[k]
            radius = design.frame.radii[k]
            terms = design.terms[k] + (x - 1.0) * change[k]  # (the first order is enough)
            n, t = terms[:, 0] * stretch, terms[:, 1] * twist
            c_, near, far = (terms[:, i, None] for i in (3, 4, 5))
            m1 = near * t1 + far * t2 - c_ * d
            m2 = far * t1 + near * t2 - c_ * d
            m = np.where(first[:, None], m1, m2)
            size = np.sqrt(np.einsum("ij,ij->i", m, m) + 0j)
            bend = size * radius / (inertia * x**1.5)
            normal = n * np.sign(np.real(n)) / (design.areas[k] * x) + bend
            shear = t * radius / (2.0 * inertia * x**1.5)
            return n, t, m, size, normal, shear, np.sqrt(normal**2 + 3.0 * shear**2)

        ends = [
            np.real(numbers(1.0, k, np.full(len(k), end), strains)[-1]) for end in (True, False)
        ]
        larger = ends[0] >= ends[1]
        both = np.minimum(*ends) > math.exp(-STEPS[1]) * np.maximum(*ends)
        pick = np.concatenate([row, row[both]])
        first = np.concatenate([larger, ~larger[both]])
        c, k, strains = c[pick], k[pick], [v[pick] for v in strains]
        row = np.arange(len(k))
        radius = design.frame.radii[k]
        inertia = design.bending[k] / design.frame.young[k]
        n, _, m, size, normal, shear, stress = (np.real(v) for v in numbers(1.0, k, first, strains))
        direct = numbers(1.0 + 1j * STEP, k, first, strains)[-1].imag / STEP
        along = normal / stress * np.sign(n) / design.areas[k] * design.terms[k, 0]
        bend = (normal / stress * radius / inertia / np.maximum(size, 1e-300))[:, None] * m
        turn = 3.0 * shear / stress * radius / (2.0 * inertia) * design.terms[k, 1]
        couple, near, far = (design.terms[k, i, None] for i in (3, 4, 5))
        first = first[:, None]
        g1, g2 = bend * np.where(first, near, far), bend * np.where(first, far, near)
        force = along[:, None] * a.axes[k] - couple * bend
        w = self._adjoint(design, s, a.spread(force, turn, g1, g2, k), k)
        out = -a.sensitivities(change, w, s.response.motion[c])
        out[row, k] += direct
        return _log(stress / self.limits.stress), out / stress[:, None]

    def _force_rows(self, design, s: _State, change, pairs):
        """The derivatives of the logarithms of the compressions over Euler's loads."""
        a = design.assembly
        c, k = pairs
        force = design.terms[k, 0, None] * a.axes[k]
        zero = np.zeros_like(force)
        w = self._adjoint(design, s, a.spread(force, np.zeros(len(k)), zero, zero, k), k)
        out = -a.sensitivities(change, w, s.response.motion[c])
        n = s.response.force[c, k]
        row = np.arange(len(k))
        out[row, k] += n  # the strut itself: its stiffness grows as its area
        out /= n[:, None]
        x = 1.0 + 1j * STEP
        shear = None if design.transverse is None else design.transverse[k] * x
        load = pinned_load(self.ends * design.lengths[k], design.bending[k] * x**2, shear)
        out[row, k] -= (load.imag / STEP) / load.real
        return out

    def _adjoint(self, design, s: _State, ends, struts) -> np.ndarray:
        """The motions under the forces ``ends`` (k x 12) at the ends of ``struts``."""
        a = design.assembly
        rows = a.place[design.frame.struts[struts]].reshape(len(struts), 12)
        b = np.zeros((len(struts), a.size + 1))
        np.add.at(b, (np.arange(len(struts))[:, None], rows), ends)
        return a.motion(s.solver.solve(b[:, :-1]))

    def _motion_rows(self, design, s: _State, change, pairs):
        """The derivatives of the logarithms of the displacements of ``pairs`` (case,
        position of the joint)."""
        a = design.assembly
        c, j = pairs
        joints = self.joints[j]
        u = s.response.motion[c, joints, :3]
        if self.limits.component is None:
            size = np.linalg.norm(u, axis=1)
            direction = u / size[:, None]
        else:
            axis = "xyz".index(self.limits.component)
            size = np.abs(u[:, axis])
            direction = np.sign(u[:, [axis]]) * np.eye(3)[axis]
        b = np.zeros((len(c), a.size + 1))
        np.add.at(b, (np.arange(len(c))[:, None], a.place[joints, :3]), direction)
        w = a.motion(s.solver.solve(b[:, :-1]))
        return -a.sensitivities(change, w, s.response.motion[c]) / size[:, None]

    def _mode_rows(self, design, s: _State, change):
        """The derivatives of ``log(required / λ)`` for the modes of a state."""
        a = design.assembly
        mask = 1.0 if s.state is None else s.state.kept.astype(float)
        out, loads, kept = [], [], []
        for c, value, mode in s.modes:
            force = s.response.force[c]
            energy = a.products(mode, mode)
            slope = (
                design.strut_terms(value * force * (1.0 + 0j) + 1j * STEP * design.axial).imag
                / STEP
                / design.axial[:, None]
            )
            p = np.sum(energy * slope, axis=1) * mask
            stiffer = np.sum(energy * self._changes(design, value * force), axis=1) * mask
            along = (p * design.terms[:, 0])[:, None] * a.axes
            zero = np.zeros_like(along)
            loads.append(a.loads(a.gather(a.spread(along, np.zeros(len(p)), zero, zero))))
            kept.append((c, value, p, stiffer, force))
        w = a.motion(s.solver.solve(np.array(loads)))
        motions = s.response.motion[[k[0] for k in kept]]
        moved = -a.sensitivities(change, w, motions)
        for (_, value, p, stiffer, force), m in zip(kept, moved, strict=True):
            lower = float(p @ force)  # dφᵀKφ/dλ < 0
            out.append((stiffer + value * (p * force + m)) / (lower * value))
        return np.array(out)

    def _rows(self, design, states, step: float):
        """The limits that a ``step`` can reach: their values and their derivatives with
        respect to the variables."""
        floor = -REACH * step
        base = self._changes(design)
        # the worst pieces of each strut over all the states and cases
        chosen: list[dict] = [{} for _ in states]
        for name in ("stress", "buckling"):
            values = [getattr(s, name) for s in states]
            if values[0] is None:
                continue
            counts = [len(v) for v in values]
            every = np.concatenate(values)
            pieces = min(PIECES, len(every))
            order = np.argpartition(-every, pieces - 1, axis=0)[:pieces]
            strut = np.tile(np.arange(every.shape[1]), (pieces, 1))
            over = every[order, strut] > floor
            at, strut = order[over], strut[over]
            owner = np.repeat(np.arange(len(states)), counts)
            first = np.r_[0, np.cumsum(counts)]
            for k in np.unique(owner[at]):
                here = owner[at] == k
                chosen[k][name] = (at[here] - first[k], strut[here])
        values, rows = [], []
        for s, pairs in zip(states, chosen, strict=True):
            change = base if s.state is None else base * s.state.kept[:, None]
            if "stress" in pairs:
                value, row = self._stress_rows(design, s, change, pairs["stress"])
                values.append(value)
                rows.append(self._grouped(row))
            if "buckling" in pairs:
                values.append(s.buckling[pairs["buckling"]])
                rows.append(self._grouped(self._force_rows(design, s, change, pairs["buckling"])))
            if s.motion is not None and s.motion.max() > floor:
                flat = np.argsort(-s.motion, axis=None)[: 2 * PIECES]
                pair = np.unravel_index(flat, s.motion.shape)
                keep = s.motion[pair] > floor
                pair = tuple(p[keep] for p in pair)
                values.append(s.motion[pair])
                rows.append(self._grouped(self._motion_rows(design, s, change, pair)))
            if s.modes:
                required = self.limits.factor
                values.append(np.array([math.log(required / v) for _, v, _ in s.modes]))
                rows.append(self._grouped(self._mode_rows(design, s, change)))
        if not rows:
            return np.zeros(0), np.zeros((0, self.n_groups))
        return np.concatenate(values), np.concatenate(rows)

    def _grouped(self, dense) -> np.ndarray:
        """The derivatives with respect to the variables (the struts of a group summed)."""
        if self.n_groups < dense.shape[1]:
            order = np.argsort(self.groups, kind="stable")
            starts = np.searchsorted(self.groups[order], np.arange(self.n_groups))
            dense = np.add.reduceat(dense[:, order], starts, axis=1)
        return dense

    # -- the linear programs --------------------------------------------------------------------

    def _program(self, x, design, values, rows, step: float):
        """The step of the variables that lowers the volume, the limits linearized (what they
        miss at a penalty), and the decrease of the merit that it promises."""
        g, k = self.n_groups, len(values)
        top = np.abs(rows).max(axis=1, keepdims=True, initial=0.0)
        large = np.where(np.abs(rows) >= SPARSE * top, rows, 0.0)
        small, large = rows - large, sp.csr_matrix(large)
        volumes = self._volumes(design)
        cost = volumes / volumes.sum()
        low = np.maximum(self.log_bounds[0] - x, -step)
        high = np.minimum(self.log_bounds[1] - x, step)
        low, high = np.minimum(low, 0.0), np.maximum(high, 0.0)
        above = [sp.hstack([large, -sp.identity(k)])]
        right = [-values]
        extra = 0
        if self.ratio is not None:  # x_i <= t + log ratio, x_i >= t at each joint
            joint, group = self._pair_joints()
            extra, e = self.frame.n_joints, len(joint)
            pick = sp.csr_matrix((np.ones(e), (np.arange(e), group)), shape=(e, g))
            at = sp.csr_matrix((np.ones(e), (np.arange(e), joint)), shape=(e, extra))
            none = sp.csr_matrix((e, k))
            above = [sp.hstack([above[0], sp.csr_matrix((k, extra))])]
            above += [sp.hstack([pick, none, -at]), sp.hstack([-pick, none, at])]
            right += [math.log(self.ratio) - x[group] + 1e-9, x[group] + 1e-9]
        bounds = np.column_stack(
            [
                np.r_[low, np.zeros(k), np.full(extra, -np.inf)],
                np.r_[high, np.full(k, np.inf), np.full(extra, np.inf)],
            ]
        )
        above, now = sp.vstack(above).tocsc(), PENALTY * float(np.maximum(values, 0.0).sum())
        d = np.zeros(g)
        for _ in range(FEEDBACK + 1):
            right[0] = -values - small @ d  # what the small derivatives make of the step found
            res = linprog(
                np.r_[cost, np.full(k, PENALTY), np.zeros(extra)],
                A_ub=above,
                b_ub=np.concatenate(right),
                bounds=bounds,
                method="highs",
            )
            if res.status != 0:
                raise RuntimeError(f"sizing: the linear program failed ({res.message})")
            d = res.x[:g]
        return d, now - float(res.fun)

    def _programming(self, x, hits, iterations, tolerance, damage, note):
        """The sequential linear programs from ``x``, first scaled up to keep the limits (the
        penalty is counted in volumes of that design)."""
        step, largest = STEPS
        x, design, states = self._secured(x, hits, damage)
        scale = float(self._volumes(design).sum())
        missed = self.missed(states)[0]
        merit = design.volume() / scale + PENALTY * missed
        rows, merits = None, [merit]
        converged = False
        for _ in range(iterations):
            if len(merits) > PATIENCE and missed < 1e-3:
                if merits[-1 - PATIENCE] - merit < tolerance:
                    converged = True
                    break
            if rows is None:
                rows = self._rows(design, states, step)  # (until the next design it only falls)
                states = None  # (its memory, for those of the trial)
            values, jac = rows
            near = values > -REACH * step
            d, promised = self._program(x, design, values[near], jac[near], step)
            promised *= design.volume() / scale
            # (what a short step promises is small whatever is left to gain: counted per step)
            short = min(1.0, step / STEPS[0])
            if promised < tolerance * short * design.volume() / scale and missed < 1e-3:
                converged = True
                break
            new = np.clip(x + d, *self.log_bounds)
            # the modes that the next step, the largest it may be, can bring to their limit
            band = min(BAND, math.exp(REACH * GROWTH * step))
            trial, its = self.evaluate(new, hits, band=band, **damage)
            trial_missed = self.missed(its)[0]
            after = trial.volume() / scale + PENALTY * trial_missed
            gain = (merit - after) / max(promised, 1e-300)
            note("programming", trial, its, step)
            if gain > 0.05:
                x, design, states, merit, missed, rows = new, trial, its, after, trial_missed, None
            its = None
            merits.append(merit)
            if gain < 0.25:
                step *= 0.4 if gain < 0 else 0.6
            elif gain > 0.7:
                step = min(GROWTH * step, largest)
            if step < 1e-5:
                converged = True
                break
        return x, converged

    @without_blas_threads
    def run(
        self, *, hits=(), start=None, method: str = "programming", iterations: int = 60,
        tolerance: float = 1e-3, rounds: int = 12, progress=None, **damage,
    ) -> SizingResult:  # fmt: skip
        """The sizing (see the module): ``hits``, the losses to survive; ``start``, the first
        radii (by default the geometric mean of the bounds); ``method``: ``programming`` or
        ``ratio`` (the fully stressed design alone, scaled up as the limits require);
        ``iterations`` at most per sizing and ``rounds`` of the working set; ``tolerance`` of
        the volume; ``damage``: the options of :meth:`.LoadedFrame.damaged`;
        ``progress(message)`` hears of each design."""
        t0 = time.perf_counter()
        if method not in METHODS:
            raise ValueError(f"method: one of {', '.join(METHODS)}")
        if start is None:
            x = np.full(self.n_groups, float(self.log_bounds.mean()))
        else:
            r = np.broadcast_to(np.asarray(start, dtype=float), (self.frame.frame.n_struts,))
            x = np.full(self.n_groups, -np.inf)
            np.maximum.at(x, self.groups, 2.0 * np.log(r))
            x = np.clip(x, *self.log_bounds)
        x = self._even(x)
        hits = list(hits)
        history: list[dict] = []
        working: list = []
        turn = {"round": 0}

        def note(phase, design, states, step):
            worst = self.missed(states)[1]
            history.append(
                {**turn, "phase": phase, "states": len(states),
                 "volume": design.volume(), "worst": math.exp(worst), "step": step}
            )  # fmt: skip
            if progress is not None:
                progress(
                    f"{phase}, {len(states)} states: volume {design.volume():.5g}, "
                    f"utilisation {math.exp(worst):.4f}"
                )

        def sized(x, tol, fresh):
            if method == "ratio":
                return self._ratio(x, working, iterations, tolerance, damage, note), True
            if fresh:
                x = self._ratio(x, working, 12, 3e-3, damage, note)
            return self._programming(x, working, iterations, tol, damage, note)

        report, converged, tight, fresh = None, False, not hits, True
        for turn["round"] in range(int(rounds)):
            # loose while the working set grows, tight once nothing new fails
            new, converged = sized(x, tolerance if tight else 10.0 * tolerance, fresh)
            x = new
            new, design, states = self._secured(x, working, damage)
            worst = self.missed(states)[1]
            states = None
            if worst > 1e-6:
                warnings.warn(
                    "sizing: the largest radius does not keep the limits (utilisation "
                    f"{math.exp(worst):.3f})",
                    RuntimeWarning,
                    stacklevel=3,
                )
                converged = False
            if not hits:
                x = new
                break
            report = damage_check(design, limits=self.limits, hits=hits, mechanisms=False, **damage)
            failing = [hits[i] for i in np.flatnonzero(report.fails) if hits[i] not in working]
            fresh = bool(failing)
            if failing:
                working += failing
                tight = False
            elif tight or method == "ratio":
                x = new
                break
            else:
                tight = True
        else:
            warnings.warn(
                f"sizing: {rounds} rounds did not find all the losses that govern",
                RuntimeWarning,
                stacklevel=3,
            )
            converged = False
        return SizingResult(
            frame=design,
            limits=self.limits,
            bounds=self.bounds,
            method=method,
            working=working,
            report=report,
            history=history,
            converged=bool(converged and (report is None or not report.fails.any())),
            utilisation=math.exp(worst),
            elapsed=time.perf_counter() - t0,
        )


@dataclass
class SizingResult:
    """A frame sized (:func:`size_struts`): the ``frame`` with its new radii, the
    ``limits`` and ``bounds``, the ``method``, the losses that governed (``working``) and
    the ``report`` of all of them (None when none was asked for), the ``history`` of the
    designs (round, phase, states, volume, worst utilisation, step), whether it
    ``converged`` with every limit kept, and its largest ``utilisation``."""

    frame: LoadedFrame
    limits: Limits
    bounds: tuple
    method: str
    working: list
    report: DamageReport | None
    history: list
    converged: bool
    utilisation: float
    elapsed: float = 0.0

    @property
    def radii(self) -> np.ndarray:
        """The outer radii of the struts."""
        return self.frame.frame.radii

    @property
    def volume(self) -> float:
        """The volume of the struts, ``Σ A L``."""
        return self.frame.volume()

    @property
    def mass(self) -> float:
        """Their mass, ``Σ ρ A L``."""
        return self.frame.mass()

    def structure(self):
        """The lattice structure given, with these radii (the
        :class:`~morphogen.lattices.buckling.StrutFrame` of a frame given)."""
        base = self.frame.frame.base
        if base is None:
            return self.frame.frame
        return replace(base, scatter=base.scatter * self.radii / base.radii)

    def summary(self) -> dict:
        r = self.radii
        low, high = self.bounds
        weight = self.frame.areas * self.frame.lengths
        out = {
            "method": self.method,
            "struts": len(r),
            "volume": self.volume,
            "mass": self.mass,
            "converged": self.converged,
            "utilisation": self.utilisation,
            "limits": self.limits.to_dict(),
            "radius": [float(r.min()), float(r.max())],
            # (within a percent: the last scaling lifts those at the bound too)
            "at_least_radius": float(np.mean(r <= 1.01 * low)),
            "volume_at_least_radius": float(weight[r <= 1.01 * low].sum() / weight.sum()),
            "at_largest_radius": float(np.mean(r >= 0.99 * high)),
            "designs": len(self.history),
            "seconds": self.elapsed,
        }
        if self.report is not None:
            out["hits"] = self.report.n_hits
            out["fail"] = int(self.report.fails.sum())
            out["governing_hits"] = [h.name for h in self.working]
        return out

    def plot(self, ax=None):
        """The volume and the worst utilisation of each design (Matplotlib)."""
        from matplotlib.figure import Figure

        if ax is None:
            ax = Figure(figsize=(6, 3.5), layout="constrained").add_subplot()
        v = np.array([h["volume"] for h in self.history])
        u = np.array([h["worst"] for h in self.history])
        k = np.arange(1, len(v) + 1)
        ax.plot(k, v / self.volume, color="0.3", lw=1)
        good = u <= 1.001
        ax.scatter(k[good], (v / self.volume)[good], c="tab:blue", s=14, label="limits kept")
        ax.scatter(k[~good], (v / self.volume)[~good], c="tab:red", s=14, label="limits missed")
        ax.set(xlabel="design", ylabel="volume / final volume")
        ax.legend(frameon=False)
        return ax


def size_struts(
    structure,
    supports=None,
    cases=None,
    material=None,
    *,
    limits: Limits | dict,
    bounds,
    hits=None,
    ratio: float | None = None,
    ends: float | None = 1.0,
    groups=None,
    radius: float = 0.0,
    least: int = 1,
    transfer: str = "neighbours",
    units=None,
    shear="cowper",
    **options,
) -> SizingResult:
    """The radii of the struts for the least volume (see the module): ``structure``,
    ``supports``, ``cases``, ``material``, ``units`` and ``shear`` as
    :class:`~morphogen.lattices.damage.LoadedFrame` (or ``structure`` such a frame, alone),
    the ``limits``, the ``bounds`` of the radii, ``ratio``, ``ends`` and ``groups`` as
    :class:`StrutSizing`; ``hits``: the losses that it must survive (``"joints"``,
    ``"struts"`` or a list of :class:`~morphogen.lattices.damage.Hit`; ``radius``, ``least``
    and ``transfer`` as :func:`~morphogen.lattices.damage.damage_check`); the other
    ``options`` are those of :meth:`StrutSizing.run`."""
    if isinstance(structure, LoadedFrame):
        frame = structure
    else:
        if supports is None or cases is None:
            raise ValueError("size_struts: the supports and the load cases of the structure")
        frame = LoadedFrame(structure, supports, cases, material, units=units, shear=shear)
    if isinstance(hits, str):
        if hits not in ("joints", "struts"):
            raise ValueError("hits: joints, struts, or a list of Hit")
        hits = joint_hits(frame, radius=radius) if hits == "joints" else strut_hits(frame)
    sizing = StrutSizing(frame, limits, bounds, ratio=ratio, ends=ends, groups=groups)
    damage = {"least": least, "transfer": transfer} if hits else {}
    return sizing.run(hits=hits or (), **damage, **options)
