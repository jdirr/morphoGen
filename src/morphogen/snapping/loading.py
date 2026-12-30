"""Soft sheets loaded in stages, through their snaps (theory notes, §422).

A :class:`Loading` names what holds and loads a :class:`~morphogen.snapping.sheet.SoftSheet`:
its *controls* (:class:`Control`), each a displacement ``q`` that moves a set of degrees of
freedom together (a plate glued on the upper side, a pair of clamps that close). At each
stage of the loading one control is driven, the others are held where they are, or free
(under a dead load, none by default). From a :class:`State` to the next:

* :meth:`Loading.drive` moves the driven control to a value, step by step: a machine that
  imposes its displacement. The path stops at a fold, where the displacement of the
  equilibrium turns back; with ``jump=True`` the sheet snaps there to the state that it
  finds by going down its energy, and the energy that it releases is recorded;
* :meth:`Loading.follow` follows the equilibrium through the folds by the arc length
  (:func:`morphogen.shells.continuation.arc_length`), the force on the driven control the
  load factor and its displacement one of the unknowns, so that neither a maximum of the
  force nor a turn of the displacement stops it;
* :meth:`Loading.relax` goes down the energy from a state to a stable one.

Along the way each state is told stable or not under either machine from the signs of the
pivots of its tangent stiffness: one whose displacement is imposed (a stiff machine) and
one whose force is (a dead load).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np

from morphogen.snapping.sheet import SoftSheet, _Layout

log = logging.getLogger(__name__)

__all__ = ["Control", "Loading", "SheetPath", "SnapError", "State"]


class SnapError(RuntimeError):
    """No equilibrium was found next to the last one: a fold of the path (that
    :meth:`Loading.follow` passes, or ``jump=True``), or a step too long."""


@dataclass(frozen=True, eq=False)
class Control:
    """A displacement ``q`` that moves degrees of freedom together: ``u[dofs] = q x
    factors``."""

    dofs: np.ndarray
    factors: np.ndarray

    @staticmethod
    def along(sheet: SoftSheet, nodes, direction) -> Control:
        """The nodes moved together by ``q`` along the axes where ``direction`` ``(dx, dy)``
        is not zero (free along the other)."""
        nodes = np.atleast_1d(np.asarray(nodes, dtype=np.int64))
        dofs, factors = [], []
        for axis, d in enumerate(direction):
            if d != 0.0:
                dofs.append(axis * sheet.n + nodes)
                factors.append(np.full(len(nodes), float(d)))
        if not dofs:
            raise ValueError("a control moves its nodes along a direction")
        return Control(np.concatenate(dofs), np.concatenate(factors))

    def __add__(self, other: Control) -> Control:
        """Two sets moved by the same displacement."""
        return Control(np.concatenate([self.dofs, other.dofs]),
                       np.concatenate([self.factors, other.factors]))  # fmt: skip


@dataclass(eq=False)
class State:
    """A state of equilibrium: the displacements ``u`` of the degrees of freedom, the
    displacement (``values``, mm) of each control and the force on it (``forces``, N, that
    which the machine exerts along ``q``), the stored ``energy`` (mJ)."""

    u: np.ndarray
    values: dict
    forces: dict
    energy: float


@dataclass(eq=False)
class SheetPath:
    """The states of a stage in turn: the displacement ``q`` (mm) of the driven control and
    the ``force`` on it (N), the stored ``energy`` (mJ), the ``slope`` ``dF/dq`` of the path
    (N/mm), the length ``arc`` run along it in the space of the unknowns (mm) and the rates
    ``dq`` and ``dforce`` of the displacement and of the force with it, the number of negative
    eigenvalues of the stiffness when the displacement is imposed (``held``: 0 on a stable
    branch) and when the force is (``loaded``), the ``states`` themselves; ``jumps``: the snaps of
    :meth:`Loading.drive`, ``(index of the state after it, energy released)``; ``reason``:
    why the stage ended."""

    name: str
    q: np.ndarray
    force: np.ndarray
    energy: np.ndarray
    slope: np.ndarray
    arc: np.ndarray
    dq: np.ndarray
    dforce: np.ndarray
    held: np.ndarray
    loaded: np.ndarray
    states: list = field(default_factory=list, repr=False)
    jumps: list = field(default_factory=list)
    reason: str = ""

    def __len__(self) -> int:
        return len(self.q)

    @property
    def last(self) -> State:
        """The last state."""
        return self.states[-1]

    def rows(self) -> list[dict]:
        """The path as rows, for a table."""
        return [
            {"displacement_mm": float(q), "force_N": float(f), "energy_mJ": float(u),
             "slope_N_per_mm": float(k), "stable_displacement": bool(a == 0),
             "stable_force": bool(b == 0)}
            for q, f, u, k, a, b in zip(self.q, self.force, self.energy, self.slope, self.held,
                                        self.loaded, strict=True)
        ]  # fmt: skip

    def joined(self, other: SheetPath) -> SheetPath:
        """This path, then ``other`` from its second state on (the first being the last of
        this one)."""
        shift = len(self) - 1
        return SheetPath(
            self.name,
            *(np.concatenate([getattr(self, k), getattr(other, k)[1:]])
              for k in ("q", "force", "energy", "slope")),
            np.concatenate([self.arc, self.arc[-1] + other.arc[1:] - other.arc[0]]),
            *(np.concatenate([getattr(self, k), getattr(other, k)[1:]])
              for k in ("dq", "dforce", "held", "loaded")),
            self.states + other.states[1:],
            self.jumps + [(k + shift, e) for k, e in other.jumps],
            other.reason,
        )  # fmt: skip


class _Tangent:
    """The tangent stiffness of a stage on its unknowns, the driven control last."""

    def __init__(self, stiffness):
        self.stiffness = stiffness
        self._flexibility = None

    def solve(self, b: np.ndarray) -> np.ndarray:
        return self.stiffness.solve(b)

    def shifted(self, shift: float) -> _Tangent:
        return _Tangent(self.stiffness.shifted(shift))

    @property
    def flexibility(self) -> np.ndarray:
        """The change of the unknowns with the force on the driven control."""
        if self._flexibility is None:
            e = np.zeros(self.stiffness.layout.size)
            e[-1] = 1.0
            self._flexibility = self.solve(e)
        return self._flexibility

    def stability(self) -> tuple[float, int, int]:
        """The slope ``dF/dq`` and the numbers of negative eigenvalues under an imposed
        displacement and under an imposed force."""
        give = self.flexibility[-1]
        slope = 1.0 / give if give != 0.0 else math.inf
        loaded = self.stiffness.negative
        return slope, loaded - int(slope < 0.0), loaded

    def solve_held(self, b: np.ndarray) -> np.ndarray | None:
        """The solution on the unknowns but the last (the driven control, held): that of the
        whole system with the force on the last that keeps it in place."""
        try:
            x, t = self.solve(np.append(b, 0.0)), self.flexibility
        except RuntimeError:
            return None
        if t[-1] == 0.0:
            return None
        x = x - x[-1] / t[-1] * t
        return x[:-1] if np.all(np.isfinite(x)) else None


class _Stage:
    """The unknowns of a stage: the free degrees of freedom, the free controls, then the
    driven control; the held controls at their values."""

    def __init__(self, loading: Loading, name: str, free, loads):
        self.loading, self.name = loading, name
        sheet = loading.sheet
        self.names = [*free, name]
        column, factor = np.full(sheet.n_dofs, -1), np.ones(sheet.n_dofs)
        bound = np.concatenate([loading.fixed, *(c.dofs for c in loading.controls.values())])
        loose = np.setdiff1d(np.arange(sheet.n_dofs), bound)
        column[loose] = np.arange(len(loose))
        for k, key in enumerate(self.names):
            c = loading.controls[key]
            column[c.dofs], factor[c.dofs] = len(loose) + k, c.factors
        self.size = len(loose) + len(self.names)
        self.on = np.flatnonzero(column >= 0)
        self.layout = _Layout(sheet, column, factor, self.size)
        self.dead = np.zeros(self.size)
        for key, value in loads.items():
            self.dead[len(loose) + self.names.index(key)] = float(value)
        self.loose = loose
        self.e = np.zeros(self.size)
        self.e[-1] = 1.0

    def begin(self, state: State) -> np.ndarray:
        """The unknowns of a state; the held controls stay where they are in it."""
        self.base = state.u.copy()
        self.base[self.on] = 0.0
        self.values = dict(state.values)
        return np.concatenate([state.u[self.loose], [state.values[k] for k in self.names]])

    def expand(self, z: np.ndarray) -> np.ndarray:
        u = self.base.copy()
        u[self.on] = z[self.layout.column[self.on]] * self.layout.factor[self.on]
        return u

    def evaluate(self, z: np.ndarray, tangent: bool = True):
        """The potential (the energy less the work of the dead loads), the residual on the
        unknowns and the tangent (:class:`_Tangent`); ``None`` for the last two where a
        triangle is inverted or edges that should touch cross."""
        sheet = self.loading.sheet
        u = self.expand(z)
        energy, f, k = sheet.forces(u, self.layout if tangent else None)
        if f is None or (sheet.touch is not None and sheet.crossings(u)):
            return math.inf, None, None
        r = self.layout.reduce(f) - self.dead
        if tangent:  # (a control that bears on nothing yet, a rod on its way, has none)
            d = self.loading.controls[self.name].dofs[:1]
            k.blocks.append((d, d, np.array([1e-10 * self.loading.scale])))
        return energy - float(self.dead @ z), r, _Tangent(k) if tangent else None

    def state(self, z: np.ndarray) -> State:
        sheet, loading = self.loading.sheet, self.loading
        u = self.expand(z)
        energy, f, _ = sheet.forces(u)
        values = dict(self.values)
        values.update({k: float(z[len(self.loose) + i]) for i, k in enumerate(self.names)})
        forces = {k: float(f[c.dofs] @ c.factors) for k, c in loading.controls.items()}
        return State(u, values, forces, float(energy))


class Loading:
    """What holds and loads a sheet (see the module): its ``controls`` by name and the
    ``fixed`` degrees of freedom."""

    def __init__(self, sheet: SoftSheet, controls: dict, fixed=()):
        self.sheet = sheet
        self.controls = dict(controls)
        self.fixed = np.unique(np.asarray(fixed, dtype=np.int64))
        bound = np.concatenate([self.fixed, *(c.dofs for c in self.controls.values())])
        if len(np.unique(bound)) != len(bound):
            raise ValueError("a degree of freedom of the sheet is held or moved twice")
        self._stages: dict = {}
        #: the force below which a residual vanishes (N): a small share of that which bends
        #: the sheet
        self.scale = sheet.rubber.young * sheet.rubber.thickness

    def start(self) -> State:
        """The sheet at rest."""
        zero = dict.fromkeys(self.controls, 0.0)
        return State(np.zeros(self.sheet.n_dofs), zero, dict(zero), 0.0)

    def _stage(self, name: str, free, loads) -> _Stage:
        free = tuple(free)
        loads = dict(loads or {})
        for key in (name, *free, *loads):
            if key not in self.controls:
                raise ValueError(f"no control named {key!r}: {', '.join(self.controls)}")
        if name in free or not set(loads) <= set(free):
            raise ValueError("loads act on free controls, and the driven one is not free")
        key = (name, free, tuple(sorted(loads.items())))
        if key not in self._stages:
            self._stages.clear()  # one at a time: its sparse pattern is large
            self._stages[key] = _Stage(self, name, free, loads)
        return self._stages[key]

    # -- an imposed displacement -------------------------------------------------------------

    def drive(self, state: State, name: str, to: float, *, free=(), loads=None, steps: int = 10,
              jump: bool = False, tol: float = 1e-8, iterations: int = 14,
              shortest: float = 0.02) -> SheetPath:  # fmt: skip
        """Move the control ``name`` from its value in ``state`` to ``to`` (mm) in ``steps``
        steps, shortened (to ``shortest`` of their length at least) where Newton's method
        fails or strays from the path. ``free``: the controls that no machine holds, under
        the dead ``loads`` (N, by name). ``jump``: at a fold, go down the energy to the next
        stable state; otherwise a :class:`SnapError` there."""
        stage = self._stage(name, free, loads)
        z = stage.begin(state)
        m = stage.size - 1
        span = float(to) - z[-1]
        out = _Record(self, stage)
        z, tangent = self._newton(stage, z, m, tol, 40)
        if z is None:
            raise SnapError(f"{name}: the first state is not next to an equilibrium")
        out.add(z, tangent)
        share, done, before, tried = 1.0 / steps, 0.0, None, 0.0
        while done < 1.0 - 1e-12:
            share = min(share, 1.0 - done)
            target = to if done + share >= 1.0 - 1e-12 else state.values[name] + span * (
                done + share)  # fmt: skip
            rate = tangent.flexibility / tangent.flexibility[-1]
            move = (target - z[-1]) * rate
            if before is not None:  # with the curvature of the path, from its last tangents
                move = move + 0.5 * (target - z[-1]) ** 2 * (rate - before[1]) / (z[-1] - before[0])
            guess = z + move
            guess[-1] = target
            new, k = self._newton(stage, guess, m, tol, iterations)
            strayed = False
            if new is not None:
                far = float(np.linalg.norm(new - z))
                strayed = k.stability()[1] > out.held[-1] or (
                    np.linalg.norm(new - guess) > 0.6 * np.linalg.norm(move)
                    # an edge that comes into contact bends the path away from its tangent,
                    # by less as the step shortens; another branch stays where it is
                    and not far < 0.65 * tried
                )
                tried = far
            if new is None or strayed:
                if share > 1.01 * shortest / steps:
                    share *= 0.5
                    continue
                if not jump:
                    raise SnapError(
                        f"{name}: no equilibrium next to {z[-1]:.6g} mm on the way to {to:g} mm: "
                        "a fold (follow() passes it, jump=True snaps there)"
                    )
                left = out.potential[-1] + out.pull[-1] * (target - z[-1])
                new, k = self._descend(stage, guess if np.isfinite(guess).all() else z, target,
                                       tol)  # fmt: skip
                out.add(new, k, released=left)
                share, before = 1.0 / steps, None
                tried = 0.0
            else:
                out.add(new, k)
                share, before, tried = min(1.6 * share, 1.0 / steps), (z[-1], rate), 0.0
            done = (target - state.values[name]) / span
            z, tangent = new, k
        return out.path("reached")

    def _newton(self, stage: _Stage, z, m: int, tol: float, iterations: int):
        """Newton's method on the first ``m`` unknowns, the others held, its steps
        shortened where they would turn a triangle inside out: the unknowns and their
        tangent, or None."""
        z, last = z.copy(), None
        _, r, k = stage.evaluate(z)
        if r is None:
            return None, None
        for it in range(iterations + 1):
            size = float(np.linalg.norm(r[:m]))
            if size <= tol * self.scale:
                return z, k
            if it == iterations:
                break
            dz = k.solve_held(-r[:m])
            if dz is None:
                return None, None
            # (full steps: the residual of a nearly incompressible solid first grows on the
            # way to the solution, so that a search along it would crawl)
            grown = float(np.linalg.norm(dz))
            if last is not None and it > 2 and grown > 3.0 * last:
                return None, None
            a, last = 1.0, grown
            for _ in range(6):
                trial = z.copy()
                trial[:m] += a * dz
                if stage.evaluate(trial, tangent=False)[1] is not None:
                    break
                a *= 0.5
            else:
                return None, None
            z = trial
            _, r, k = stage.evaluate(z)
        return None, None

    # -- down the energy ---------------------------------------------------------------------

    def relax(self, state: State, *, free=(), loads=None, tol: float = 1e-8,
              push: float = 1e-3) -> State:  # fmt: skip
        """The stable state that the sheet reaches from ``state`` by going down its energy,
        the controls held but the ``free`` ones (under the dead ``loads``). An unstable
        equilibrium is left along its softest mode, by ``push`` mm."""
        held = next(k for k in self.controls if k not in tuple(free))
        stage = self._stage(held, free, loads)
        z = stage.begin(state)
        m = stage.size - 1
        _, r, k = stage.evaluate(z)
        if np.linalg.norm(r[:m]) < 1e-3 * self.scale and k.stability()[1] > 0:
            from scipy.sparse.linalg import LinearOperator, eigsh

            inverse = LinearOperator((m, m), k.solve_held, dtype=float)
            _, mode = eigsh(inverse, k=1, which="SA", v0=np.ones(m), tol=1e-3)
            z[:m] += push * mode[:, 0] / np.abs(mode).max()
        z, _ = self._descend(stage, z, z[-1], tol)
        return stage.state(z)

    def _descend(self, stage: _Stage, z, target: float, tol: float, iterations: int = 400):
        """A local minimum of the potential at the driven displacement ``target``: Newton's
        steps on a stiffness shifted until it is positive definite."""
        z = z.copy()
        z[-1] = target
        m = stage.size - 1
        phi, r, k = stage.evaluate(z)
        if r is None:
            raise SnapError("the snap starts from a state that does not exist")
        shift, unit = 0.0, float(np.median(k.stiffness.diagonal))
        for _ in range(iterations):
            size = float(np.linalg.norm(r[:m]))
            if size <= tol * self.scale and k.stability()[1] == 0:
                return z, k
            while True:
                stiff = k.shifted(shift * unit) if shift else k
                dz = stiff.solve_held(-r[:m])
                if dz is not None and stiff.stability()[1] == 0:
                    break
                shift = max(4.0 * shift, 1e-6)
            a, slope = 1.0, float(dz @ r[:m])
            while a > 1e-6:
                trial = z.copy()
                trial[:m] += a * dz
                phi_t, rt, _ = stage.evaluate(trial, tangent=False)
                if rt is not None and (
                    phi_t <= phi + 1e-4 * a * slope
                    or np.linalg.norm(rt[:m]) < 0.5 * size < 1e-4 * self.scale
                ):
                    break
                a *= 0.5
            else:
                raise SnapError("the snap found no way down its energy")
            shift = 0.0 if shift <= 1e-6 else shift * (0.25 if a == 1.0 else 1.0)
            z = trial
            phi, r, k = stage.evaluate(z)
        raise SnapError(f"the snap did not settle in {iterations} iterations")

    # -- through the folds -------------------------------------------------------------------

    def follow(self, state: State, name: str, within, *, free=(), loads=None,
               step: float = 0.05, longest: float | None = None, steps: int = 400,
               tol: float = 1e-6, sense: float = 1.0,
               balance: float = 1e-4) -> SheetPath:  # fmt: skip
        """The path of equilibrium from ``state`` as the control ``name`` moves, by the arc
        length: through the maxima of its force and the turns of its displacement, until this
        leaves the interval ``within`` ``(low, high)`` (mm), where the path is ended, or
        after ``steps`` states. ``step``: the first move of the control (mm), in the
        direction of the sign ``sense``; ``longest``: the longest step, the length of the
        path that would move the control by so much there (four times ``step`` by default).
        ``free`` and ``loads`` as in :meth:`drive`. The path checks itself: between two
        states the work of the force is the change of the energy, and where they differ by
        more than ``balance`` of the range of the energy, states are added half-way until
        they agree (a sharp nose passed in one step, a narrow fold passed over); where they
        never do, the step had landed on another branch, and is made again, shorter."""
        from morphogen.shells.continuation import arc_length

        low, high = (float(v) for v in within)
        stage = self._stage(name, free, loads)
        z = stage.begin(state)
        z, tangent = self._newton(stage, z, stage.size - 1, 1e-10, 40)
        if z is None:
            raise SnapError(f"{name}: the first state is not next to an equilibrium")
        out = _Record(self, stage)
        out.add(z, tangent)
        give = tangent.flexibility
        unit = step / abs(give[-1])  # the change of the force that moves the control so
        length = unit * float(np.linalg.norm(give))  # that of the first step along the path
        most = length * (4.0 if longest is None else float(longest) / step)
        rate, reason, last = math.copysign(unit / length, sense * give[-1]), "steps", {}

        def system(z, load):
            _, r, k = stage.evaluate(z)
            if r is None:
                return np.full(stage.size, np.nan), None, stage.e
            last["tangent"] = k
            return r - load * stage.e, k, stage.e

        def stop(z, load):
            out.add(z, last["tangent"])
            k = len(out.z) - 1
            fair, last["number"] = self._balance(stage, out, k, 10.0 * balance)
            if not fair:
                last["length"] = 0.25 * float(np.linalg.norm(out.z[last["number"]] - out.z[k - 1]))
            return not fair or not low < z[-1] < high

        for _ in range(30):
            path = arc_length(
                system, out.z[-1], out.pull[-1], increment=rate * length,
                steps=steps - len(out.z), stop=stop, tol=tol, max_length=most, target=6,
                iterations=12, cuts=12, shrink=0.4, growth=1.6)  # fmt: skip
            reason = path.reason
            if reason != "stop" or "length" not in last:
                break
            # the step landed on another branch: again from the last state, by a shorter one
            length, reason = last.pop("length"), "failed"
            log.debug("snapping: a shorter step from %.6g mm", out.z[last["number"] - 1][-1])
            while len(out.z) > last["number"]:
                out.drop()
            rate = out.rate[-1]
            if length < 1e-4 * most or len(out.z) >= steps:
                break
        if reason == "stop":  # ended on the bound that it passed
            reason = "reached"
            before = out.z[-2]
            bound = high if out.z[-1][-1] >= high else low
            share = (bound - before[-1]) / (out.z[-1][-1] - before[-1])
            guess = before + share * (out.z[-1] - before)
            guess[-1] = bound
            end, k = self._newton(stage, guess, stage.size - 1, 1e-9, 20)
            if end is not None and share > 0.0:
                out.drop()
                out.add(end, k)
        elif reason == "failed":
            log.warning("snapping: the path of %s stopped at %.6g mm", name, out.z[-1][-1])
        k = 1
        while k < len(out.z):
            fair, k = self._balance(stage, out, k, balance)
            if not fair:
                log.warning("snapping: work and energy differ by %.2g mJ next to %.6g mm",
                            out.gap(k), out.z[k][-1])  # fmt: skip
            k += 1
        return out.path(reason)

    def _balance(self, stage: _Stage, out: _Record, k: int, share: float,
                 deep: int = 6) -> tuple[bool, int]:  # fmt: skip
        """States added between the states ``k - 1`` and ``k`` until the work of the force is
        the change of the energy, to within ``share`` of its range: whether it is, and the
        number that the state ``k`` then has, or that of the first state where it is not
        (or that lies behind the state before it)."""
        if out.along[k - 1] @ (out.z[k] - out.z[k - 1]) <= 0.0:
            return False, k
        if abs(out.gap(k)) <= share * float(np.ptp(out.potential)):
            return True, k
        if deep == 0:
            return False, k
        z, tangent = self._across(stage, *out.between(k), out, k, 1e-8)
        if z is None:
            return False, k
        out.insert(k, z, tangent)
        fair, k = self._balance(stage, out, k, share, deep - 1)
        return self._balance(stage, out, k + 1, share, deep - 1) if fair else (False, k)

    def _across(self, stage: _Stage, z, way, out: _Record, k: int, tol: float):
        """The state of the path in the plane through ``z`` normal to ``way``, between the
        states ``k - 1`` and ``k``: Newton's method on the unknowns and the force."""
        load, z = 0.5 * (out.pull[k - 1] + out.pull[k]), z.copy()
        for _ in range(15):
            _, r, tangent = stage.evaluate(z)
            if r is None:
                return None, None
            r = r - load * stage.e
            if np.linalg.norm(r) <= tol * self.scale:
                near = max(np.linalg.norm(z - out.z[j]) for j in (k - 1, k))
                return (z, tangent) if near <= out.length(k) else (None, None)
            try:
                dz, give = tangent.solve(-r), tangent.flexibility
            except RuntimeError:
                return None, None
            pull = -float(way @ dz) / float(way @ give)
            z, load = z + dz + pull * give, load + pull
        return None, None


class _Record:
    """The states of a stage as they come, with the unit tangent of the path at each."""

    def __init__(self, loading: Loading, stage: _Stage):
        self.loading, self.stage = loading, stage
        self.z, self.states, self.potential, self.pull = [], [], [], []
        self.slope, self.held, self.loaded, self.jumps = [], [], [], []
        self.along, self.rate = [], []  # the tangent, the change of the force along it

    @property
    def _lists(self):
        return (self.z, self.states, self.potential, self.pull, self.slope, self.held,
                self.loaded, self.along, self.rate)  # fmt: skip

    def add(self, z, tangent: _Tangent, released: float | None = None) -> None:
        if self.z:
            self._put(len(self.z), z, tangent, z - self.z[-1])
            if len(self.z) == 2 and (z - self.z[0]) @ self.along[0] < 0.0:  # it starts backwards
                self.along[0], self.rate[0] = -self.along[0], -self.rate[0]
        else:
            self._put(0, z, tangent, tangent.flexibility)
        # (a step that ends down the energy where it would have gone anyway is no snap)
        if released is not None and released - self.potential[-1] > 1e-6 * abs(released):
            self.jumps.append((len(self.z) - 1, released - self.potential[-1]))

    def insert(self, k: int, z, tangent: _Tangent) -> None:
        """A state between those of numbers ``k - 1`` and ``k``."""
        self._put(k, z, tangent, self.z[k] - self.z[k - 1])

    def _put(self, k: int, z, tangent: _Tangent, way) -> None:
        state = self.stage.state(z)
        slope, held, loaded = tangent.stability()
        size = float(np.linalg.norm(tangent.flexibility))
        size = -size if way @ tangent.flexibility < 0.0 else size
        values = (z.copy(), state, state.energy - float(self.stage.dead @ z),
                  state.forces[self.stage.name], slope, held, loaded,
                  tangent.flexibility / size, 1.0 / size)  # fmt: skip
        for kept, value in zip(self._lists, values, strict=True):
            kept.insert(k, value)

    def drop(self) -> None:
        for kept in self._lists:
            kept.pop()

    def length(self, k: int) -> float:
        """The length of the path from the state ``k - 1`` to the state ``k``: that of the arc
        of circle with these two tangents."""
        length = float(np.linalg.norm(self.z[k] - self.z[k - 1]))
        half = 0.5 * math.acos(min(1.0, max(-1.0, float(self.along[k] @ self.along[k - 1]))))
        if 1e-6 < half < 1.0 and all(k != j for j, _ in self.jumps):
            length *= half / math.sin(half)
        return length

    def gap(self, k: int) -> float:
        """The energy that the state ``k`` has more than the state ``k - 1``, less the work of
        the force between them on the curves that the reading of the path draws: the error
        of these."""
        h = self.length(k)
        force, q = (
            (values[k - 1], h * rates[0], values[k], h * rates[1])
            for values, rates in (
                (self.pull, self.rate[k - 1 : k + 1]),
                ([z[-1] for z in self.z], [t[-1] for t in self.along[k - 1 : k + 1]]),
            )
        )
        x, w = np.polynomial.legendre.leggauss(4)
        t = 0.5 * (x + 1.0)
        f = ((1 + 2 * t) * (1 - t) ** 2 * force[0] + t * (1 - t) ** 2 * force[1]
             + t * t * (3 - 2 * t) * force[2] + t * t * (t - 1) * force[3])  # fmt: skip
        dq = (6 * t * (t - 1) * (q[0] - q[2]) + (1 - t) * (1 - 3 * t) * q[1]
              + t * (3 * t - 2) * q[3])  # fmt: skip
        return self.potential[k] - self.potential[k - 1] - 0.5 * float(w @ (f * dq))

    def between(self, k: int):
        """The point of the path half-way from the state ``k - 1`` to the state ``k`` and its
        direction there, on a cubic curve."""
        h = self.length(k)
        a, b, ta, tb = self.z[k - 1], self.z[k], self.along[k - 1], self.along[k]
        way = 1.5 * (b - a) / h - 0.25 * (ta + tb)
        return 0.5 * (a + b) + h / 8.0 * (ta - tb), way / np.linalg.norm(way)

    def path(self, reason: str) -> SheetPath:
        name = self.stage.name
        arc = np.cumsum([0.0, *(self.length(k) for k in range(1, len(self.z)))])
        return SheetPath(
            name, np.array([z[-1] for z in self.z]), np.array(self.pull),
            np.array(self.potential), np.array(self.slope), arc,
            np.array([t[-1] for t in self.along]), np.array(self.rate), np.array(self.held),
            np.array(self.loaded), self.states, self.jumps, reason)  # fmt: skip
