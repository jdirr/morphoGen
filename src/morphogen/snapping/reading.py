"""What the path of a snapping sheet says: its folds, its snaps and the energy that a cycle
dissipates (theory notes, §424).

A machine that imposes the displacement ``q`` follows a branch of equilibrium until it turns
back, at a *fold* (``dq/ds = 0``); there the sheet snaps to another stable branch at the same
``q``, and releases the difference of the energies. One that imposes the force ``F`` does the
same at the maxima and minima of the force, at a constant force, and releases the difference
of ``U - F q``. Up and down, the two do not take the same branch: the loop between them has
for its area the energies that the snaps release, whatever the rate, with no dissipation in
the material.

:func:`read_path` reads a :class:`~morphogen.snapping.loading.SheetPath` followed through its
folds (:meth:`~morphogen.snapping.loading.Loading.follow`): cubics along its arc length
place the folds and the extrema between the states. Its ``regime`` under an imposed
displacement (:data:`REGIMES`):

* ``"monotonic"``: the force only rises;
* ``"snap-through"``: the force falls on a stretch of the path, reversibly;
* ``"snap-back"``: the displacement turns back too: the sheet snaps, and a cycle encloses a
  loop.

A sheet may also hold states that no path from this one reaches: :func:`compare_orders` loads
it in the two orders of its two controls, which end in two different states when there are.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

from morphogen.snapping.loading import Loading, SheetPath, SnapError, State

__all__ = ["REGIMES", "Orders", "Reading", "Snap", "compare_orders", "read_path"]

#: The regimes of a path under an imposed displacement
REGIMES = ("monotonic", "snap-through", "snap-back")


@dataclass(frozen=True)
class Snap:
    """A snap: the displacement ``q`` (mm) and the force (N) where it starts, those where it
    ends (the same displacement for a machine that imposes it, the same force for the
    other), the energy ``released`` (mJ), and the arc lengths of the path where it starts and
    ends."""

    q: float
    force: float
    q_after: float
    force_after: float
    released: float
    arc: float
    arc_after: float


@dataclass(frozen=True)
class Reading:
    """What :func:`read_path` finds: the ``regime``; the ``folds`` ``(q, F)`` of the path and
    the ``extrema`` ``(q, F)`` of its force, in turn; the snaps ``up`` and ``down`` of a cycle
    under the machine asked for, and the energy ``loop`` (mJ) that it dissipates: the area
    between its two ways, the sum of the energies released; ``closed``: whether the way down
    comes back to the start; ``rest``: the displacements of the stable states under no force
    (two or more: the sheet keeps the shape that it is left in); ``branches``: the arc
    lengths ``(from, to)`` of its stable branches; ``other``: the displacements where a state
    of the path has a mode of instability more than its folds explain (a bifurcation: another
    path crosses this one)."""

    regime: str
    folds: list = field(default_factory=list)
    extrema: list = field(default_factory=list)
    up: list = field(default_factory=list)
    down: list = field(default_factory=list)
    loop: float = 0.0
    closed: bool = True
    rest: list = field(default_factory=list)
    branches: list = field(default_factory=list)
    other: list = field(default_factory=list)

    def report(self) -> dict:
        """The reading as a table."""
        return {
            "regime": self.regime,
            "folds_mm_N": [(round(q, 6), round(f, 8)) for q, f in self.folds],
            "extrema_mm_N": [(round(q, 6), round(f, 8)) for q, f in self.extrema],
            "snaps_up": len(self.up),
            "snaps_down": len(self.down),
            "loop_mJ": self.loop,
            "closed": self.closed,
            "rest_mm": [round(q, 6) for q in self.rest],
            "bifurcations_mm": [round(q, 6) for q in self.other],
        }


class _Curve:
    """The path between its states: cubics along its arc from the values and the rates of
    ``q`` and ``F`` at each, and the ``work`` ``∫ F dq`` along them, the energy of the path up
    to a constant. The energies of the states are not interpolated: the energy that a narrow
    loop releases would be lost in the error, when the work is the area between its two ways."""

    def __init__(self, path: SheetPath):
        from scipy.interpolate import CubicHermiteSpline, PPoly

        s, keep = np.unique(path.arc, return_index=True)
        self.s = s
        self.q = CubicHermiteSpline(s, path.q[keep], path.dq[keep])
        self.f = CubicHermiteSpline(s, path.force[keep], path.dforce[keep])
        rate = self.q.derivative()
        power = np.zeros((6, len(s) - 1))  # F q' on each interval, of degree 5
        for i in range(4):
            for j in range(3):
                power[i + j] += self.f.c[i] * rate.c[j]
        self.work = PPoly(power, s).antiderivative()

    def turns(self, spline) -> np.ndarray:
        """The arc lengths where a spline turns back."""
        rate = spline.derivative()
        at = np.atleast_1d(rate.roots(extrapolate=False))
        at = np.sort(at[np.isfinite(at)])
        margin = 1e-9 * (self.s[-1] - self.s[0])
        at = at[(at > self.s[0] + margin) & (at < self.s[-1] - margin)]
        return at[rate(np.maximum(at - 1e3 * margin, self.s[0]))
                  * rate(np.minimum(at + 1e3 * margin, self.s[-1])) < 0.0]  # fmt: skip

    def where(self, spline, value: float) -> np.ndarray:
        """The arc lengths where a spline takes a value."""
        at = np.atleast_1d(spline.solve(value, extrapolate=False))
        return np.sort(at[np.isfinite(at)])


def read_path(path: SheetPath, *, machine: str = "displacement") -> Reading:
    """Read a path followed through its folds (see the module and :class:`Reading`), and the
    cycle of a ``machine`` that imposes the ``"displacement"`` or the ``"force"``, up to the
    end of the path and back."""
    if machine not in ("displacement", "force"):
        raise ValueError("machine: displacement or force")
    if len(path) < 3:
        raise ValueError("a path of three states at least")
    c = _Curve(path)
    folds, extrema = c.turns(c.q), c.turns(c.f)
    regime = REGIMES[2] if len(folds) else REGIMES[1] if len(extrema) else REGIMES[0]
    drive, ends, unstable = (
        (c.q, folds, path.held) if machine == "displacement" else (c.f, extrema, path.loaded)
    )
    bounds = np.concatenate([[c.s[0]], ends, [c.s[-1]]])
    stable = []
    for a, b in pairwise(bounds):
        margin = 1e-6 * (b - a)
        inside = (path.arc > a + margin) & (path.arc < b - margin)
        # the state nearest to the middle: those next to a fold may be told wrong
        near = np.argmin(np.abs(path.arc - 0.5 * (a + b)))
        counts = unstable[inside] if inside.any() else unstable[near : near + 1]
        stable.append(np.median(counts) == 0)
    # the count changes by one at each end of a branch: of two neighbours told stable, the
    # shorter, which may hold no state, is not
    for k in np.argsort(-np.diff(bounds)):
        if stable[k]:
            for beside in (k - 1, k + 1):
                if 0 <= beside < len(stable):
                    stable[beside] = False
    branches = [(float(a), float(b)) for (a, b), ok in zip(pairwise(bounds), stable, strict=True)
                if ok]  # fmt: skip
    level = (lambda s: float(c.work(s))) if machine == "displacement" else (
        lambda s: float(c.work(s) - c.f(s) * c.q(s)))  # fmt: skip

    def sweep(start: float, way: int) -> tuple[list, float]:
        """The snaps of a machine that raises (``way`` 1) or lowers (-1) what it imposes, and
        where they lead."""
        snaps = []
        here = next((b for b in branches if b[0] - 1e-9 <= start <= b[1] + 1e-9), None)
        for _ in range(2 * len(branches) + 2):
            if here is None:
                return snaps, start
            rising = drive(here[1]) > drive(here[0])
            end = here[1] if rising == (way > 0) else here[0]
            if end in (c.s[0], c.s[-1]):
                return snaps, end
            found = []
            for b in branches:
                if b is here:
                    continue
                for at in c.where(drive, float(drive(end))):
                    if b[0] <= at <= b[1] and level(at) < level(end):
                        found.append((abs(at - end), at, b))
            if not found:  # no stable state left on this path
                return snaps, end
            _, at, here = min(found)
            snaps.append(Snap(float(c.q(end)), float(c.f(end)), float(c.q(at)), float(c.f(at)),
                              level(end) - level(at), float(end), float(at)))  # fmt: skip
        return snaps, end

    up, top = sweep(c.s[0], 1)
    if drive(top) < drive(c.s[-1]) and not np.isclose(top, c.s[-1]):
        down, foot, whole = [], top, False
    else:
        down, foot = sweep(top, -1)
        whole = bool(np.isclose(foot, c.s[0]))
    # the states under no force, stable under it (a sheet left to itself)
    free = [float(c.q(s)) for s in c.where(c.f, 0.0)
            if float(c.f(s, 1) * c.q(s, 1)) > 0.0
            and path.loaded[np.argmin(np.abs(path.arc - s))] == 0]  # fmt: skip
    if abs(path.force[0]) < 1e-9 * max(1e-300, np.abs(path.force).max()) and path.loaded[0] == 0:
        free.insert(0, float(path.q[0]))
    free = [q for k, q in enumerate(free) if k == 0 or abs(q - free[k - 1]) > 1e-9]
    turned = np.searchsorted(folds, path.arc)
    clear = np.ones(len(path), bool)
    for s in folds:  # next to a fold the count may be that of its other side
        clear &= np.abs(path.arc - s) > 0.02 * (c.s[-1] - c.s[0])
    extra = clear & ((path.held > turned) | ((path.held - turned) % 2 != 0))
    return Reading(
        regime,
        [(float(c.q(s)), float(c.f(s))) for s in folds],
        [(float(c.q(s)), float(c.f(s))) for s in extrema],
        up, down, sum(s.released for s in (*up, *down)), whole, free, branches,
        [float(q) for q in path.q[extra]],
    )  # fmt: skip


@dataclass(frozen=True)
class Orders:
    """The two orders of two loadings (:func:`compare_orders`): the states ``first`` and
    ``second`` that they end in, the largest ``distance`` (mm) between them and whether they
    are ``one`` state."""

    first: State
    second: State
    distance: float
    one: bool


def compare_orders(loading: Loading, moves: dict, *, start: State | None = None,
                   steps: int = 10, tol: float = 1e-3) -> Orders:  # fmt: skip
    """Load a sheet in the two orders of two controls: ``moves`` their displacements (mm) by
    name, the first moved first, then the other way round, each as a machine would, with its
    snaps, the control not yet moved held at its place. Two different states are two stable
    branches, that a single path need not join."""
    if len(moves) != 2:
        raise ValueError("two controls, moved in the two orders")
    ends = []
    for order in (list(moves), list(moves)[::-1]):
        state = loading.start() if start is None else start
        for name in order:
            try:
                state = loading.drive(state, name, moves[name], steps=steps, jump=True).last
            except SnapError as error:
                raise SnapError(f"{' then '.join(order)}: {error}") from error
        ends.append(state)
    n = 2 * loading.sheet.n
    distance = float(np.abs(ends[0].u[:n] - ends[1].u[:n]).max())
    return Orders(ends[0], ends[1], distance, distance < tol)
