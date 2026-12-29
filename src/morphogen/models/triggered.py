"""Germs set off by a front that comes near them (the option ``trigger`` of
:class:`~morphogen.models.geodesic.GeodesicVoronoi`).

**The rule.** A plane front advances along an axis through a medium strewn with germs. A germ
``j`` opens when a front comes within its ``reach`` ``d_j``, the plane one or that of another
germ; its own front then goes in every direction, at the speed of all the others, and stops
where it meets one of them. The times are counted in lengths of growth (the speed of a front is
1), so that, for a plane front that leaves ``x = 0`` at the time 0::

    t_j = min( max(x_j - d_j, 0), min over k of t_k + max(|x_j - x_k| - d_j, 0) )

a problem of shortest paths between germs (first-passage percolation), and the cell of a
point is that of the least ``t_k + |x - x_k|``. The boundary of two cells is a conic, whose focus
is a germ and whose apex lies at half its reach towards the front that set it off: a parabola
against the plane front, a hyperbola against that of another germ. The fractographs of glassy
polymers broken at a high speed carry these marks, each the trace of a microcrack opened ahead of
the crack (Guerra, Scheibert, Bonamy and Dalmas 2012).

**The speed of the front.** Each germ gives the front a start of its reach, so the front as a
whole goes faster than any of the fronts it is made of. The germs of a periodic box are met
again and again: the front settles in a regime where each period repeats the last one an
``advance`` ``λ`` later, and its speed is ``L / λ``, ``L`` the period. ``λ`` and the births solve
``t_j = min over k and m of t_k - m λ + max(|x_j - x_k + m L| - d_j, 0)``, a (min, +) eigenproblem:
``λ`` is the least, over the closed chains of germs that go round the period, of the length left
to grow between them. Howard's policy iteration gives it exactly (:meth:`FrontGerms.steady`):
each germ keeps one parent; the best cycle of these parents gives ``λ``, the chains that lead to it
the births; a germ takes a better parent if there is one, until there is none.

The speed is infinite when germs nearer to each other than their reach cross the period: when they
percolate, for germs of one reach at ``θ d² = 1.436`` in the plane, ``θ d³ = 0.653`` in space.
:func:`front_speed` gives the speed below these densities.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from morphogen.domain import Grid
from morphogen.kernels import triggered as _kernels

#: Germs per unit volume times ``reach ** dimension`` at which germs nearer than their reach
#: percolate: four times the critical reduced density of discs, 1.12808737 (Mertens and Moore
#: 2012), over π; eight times that of balls, 0.341889 (Lorenz and Ziff 2001), over 4π/3
PERCOLATION = {2: 4.0 * 1.12808737 / math.pi, 3: 6.0 * 0.341889 / math.pi}
#: The likely parents that a germ keeps in the search of the steady regime
_PARENTS = 24
#: The changes of parents in a row that gain no more than round-off after which this search ends
_IDLE = 30


@dataclass(frozen=True, eq=False)
class FrontGerms:
    """Germs set off by a front (:meth:`from_plane`, :meth:`steady`), and their births.

    Parameters
    ----------
    germs
        Their positions, a row each (two columns in the plane, three in space).
    reach
        The distance at which a front sets each one off.
    birth
        Their times of birth, in lengths of growth.
    parent
        The germ whose front sets each one off (-1: the plane front).
    axis
        The axis along which the front advances.
    p
        The exponent of the metric of the fronts (2: circles and balls).
    start
        The position of the plane front at the time 0 (none in the steady regime).
    lengths
        The periods of the medium (0: none).
    advance
        The time that the front takes to cross a period in the steady regime.
    turns
        How many periods behind the germ its parent stands (steady regime).
    chain
        The germs of the closed chain that sets the pace (steady regime).
    """

    germs: np.ndarray
    reach: np.ndarray
    birth: np.ndarray
    parent: np.ndarray
    axis: int = 0
    p: float = 2.0
    start: float | None = 0.0
    lengths: np.ndarray | None = None
    advance: float = 0.0
    turns: np.ndarray | None = None
    chain: np.ndarray | None = None

    @classmethod
    def from_plane(
        cls, germs, reach, *, start: float = 0.0, axis: int = 0, p: float = 2.0
    ) -> FrontGerms:
        """The births of germs set off by a plane front that leaves ``start`` along ``axis`` at
        the time 0 (Dijkstra's algorithm between all the germs: a time in their number
        squared)."""
        x, d = _checked(germs, reach, axis, p)
        first = np.maximum(x[:, axis] - float(start) - d, 0.0)
        birth, parent = np.empty(len(x)), np.empty(len(x), dtype=np.int64)
        if len(x):
            _kernels.births(x, d, first, float(p), birth, parent)
        return cls(x, d, birth, parent, axis=int(axis), p=float(p), start=float(start))

    @classmethod
    def steady(
        cls, germs, reach, lengths, *, axis: int = 0, p: float = 2.0
    ) -> FrontGerms:  # fmt: skip
        """The regime in which a front crosses a periodic medium again and again: the germs
        of one period (at least one), the ``lengths`` of the periods. The births are counted
        from the first one of a passage (module docstring); :attr:`speed` is that of the front."""
        x, d = _checked(germs, reach, axis, p)
        n, axes = x.shape
        lengths = np.array(lengths, dtype=float).reshape(-1)
        if n == 0:
            raise ValueError("germs: at least one in a period")
        if len(lengths) != axes or np.any(~(lengths > 0)):
            raise ValueError(f"lengths: {axes} positive periods")
        if not d.max() > 0:
            raise ValueError("reach: a positive one at least in a period (a front that opens no "
                             "germ ahead of it stays plane)")  # fmt: skip
        x = np.mod(x, lengths)
        period = float(lengths[axis])
        dense = n * float(np.mean(d)) ** axes / float(np.prod(lengths))
        count = min(_PARENTS, 2 * n)
        parents, turns = np.empty((n, count), dtype=np.int64), np.empty((n, count), dtype=np.int64)
        distance = np.empty((n, count))
        gain = min(0.5, 1.5 * dense ** (2.0 / (axes + 1)))  # (about 1 - 1 / speed)
        _kernels.likely(x, lengths, axis, float(p), gain, parents, turns, distance)
        weight = np.maximum(distance - d[:, None], 0.0)
        rows, choice = np.arange(n), np.zeros(n, dtype=np.int64)
        slack, idle = 1e-11 * period, 0
        new, new_turns = np.empty(n, dtype=np.int64), np.empty(n, dtype=np.int64)
        new_distance = np.empty(n)
        while True:
            here = (rows, choice)
            advance, birth, chain = _policy(parents[here], weight[here], turns[here])
            if idle == _IDLE:
                break
            times = birth[parents] + (weight - turns * advance)
            best = np.argmin(times, axis=1)
            first = times[rows, best]
            better = first + 1e-15 * weight[rows, best] < birth - slack
            if np.any(better):
                choice[better] = best[better]
                gain = birth[better] - first[better]
            else:
                _kernels.improve(x, d, lengths, axis, float(p), birth, advance, slack, new,
                                 new_turns, new_distance)  # fmt: skip
                found = np.flatnonzero(new >= 0)
                if len(found) == 0:
                    break
                # a parent that was not a likely one takes the last place of the list
                spare = np.where(choice[found] == count - 1, count - 2, count - 1)
                parents[found, spare], turns[found, spare] = new[found], new_turns[found]
                weight[found, spare] = np.maximum(new_distance[found] - d[found], 0.0)
                choice[found] = spare
                gain = birth[found] - (birth[new[found]] + (weight - turns * advance)[found, spare])
            idle = idle + 1 if gain.max() < 1e-9 * period else 0
        here = (rows, choice)
        birth = birth - birth.min()
        return cls(x, d, birth, parents[here], axis=int(axis), p=float(p), start=None,
                   lengths=lengths, advance=advance, turns=turns[here], chain=chain)  # fmt: skip

    @property
    def speed(self) -> float:
        """The speed of the front in the steady regime over that of the fronts of the germs
        (infinite when germs nearer than their reach cross the period)."""
        if self.start is not None:
            raise ValueError("speed: of the steady regime of a periodic medium; from a plane "
                             "front, compare the times of arrival with the positions")  # fmt: skip
        return float(self.lengths[self.axis]) / self.advance if self.advance > 0 else math.inf

    def zones(self, grid: Grid) -> tuple[np.ndarray, np.ndarray]:
        """The germ whose front reaches the centre of each voxel first (-1: the plane front) and
        the time of its arrival, exactly; one voxel along ``z`` for germs in the plane. The
        germs of a periodic medium are counted from the lower corner of the grid."""
        n, axes = self.germs.shape
        shape = tuple(int(v) for v in grid.shape)
        if axes == 2 and shape[2] != 1:
            raise ValueError("grid: one voxel along z for germs in the plane")
        labels, times = np.empty(shape, dtype=np.int32), np.empty(shape)
        lower = np.asarray(grid.domain.lower, dtype=float)
        lengths = np.zeros(axes)
        if self.start is None:
            lower, lengths = np.zeros(3), self.lengths
        levels = 4 if max(shape) <= 128 else 5
        _kernels.cells(shape, lower, np.asarray(grid.spacing, dtype=float), self.germs,
                       self.birth, math.inf if self.start is None else self.start, lengths,
                       self.axis, self.advance, self.p, levels, labels, times)  # fmt: skip
        labels[labels == n] = -1
        return labels, times


def _checked(germs, reach, axis, p) -> tuple[np.ndarray, np.ndarray]:
    x = np.array(germs, dtype=float, order="C")
    if x.ndim != 2 or x.shape[1] not in (2, 3):
        raise ValueError("germs: rows of two or three coordinates")
    d = np.array(np.broadcast_to(np.asarray(reach, dtype=float), len(x)))
    if np.any(~(d >= 0)):
        raise ValueError("reach: non-negative distances")
    if axis not in range(x.shape[1]):
        raise ValueError(f"axis: 0 to {x.shape[1] - 1}, got {axis!r}")
    if not float(p) >= 1.0:
        raise ValueError("p: 1 or more")
    return x, d


def _policy(parent, weight, turns) -> tuple[float, np.ndarray, np.ndarray]:
    """What a choice of one ``parent`` per germ gives, each ``turns`` periods behind with
    ``weight`` left to grow: the least mean of its cycles per period, the births counted from a
    germ of the best cycle (infinite for the germs that do not lead to it) and the germs of this
    cycle. Paths are followed by doubling: ``q`` is the germ met 1, 2, 4, ... steps back."""
    n = len(parent)
    doublings = max(1, math.ceil(math.log2(n + 1))) + 1
    q, low = parent.copy(), np.minimum(np.arange(n), parent)
    for _ in range(doublings):
        low = np.minimum(low, low[q])
        q = q[q]
    on = np.unique(q)  # the germs of the cycles, each cycle known by its least germ
    total = np.bincount(low[on], weight[on], n)
    wound = np.bincount(low[on], turns[on], n)
    heads = np.flatnonzero(wound > 0)
    mean = total[heads] / wound[heads]
    head = heads[np.argmin(mean)]
    advance = float(mean.min())
    q, cost = parent.copy(), weight - turns * advance
    q[head], cost[head] = head, 0.0
    for _ in range(doublings):
        cost = cost + cost[q]
        q = q[q]
    cost[q != head] = np.inf
    return advance, cost, on[low[on] == head]


def front_speed(intensity: float, reach: float, dimension: int = 2) -> float:
    """The speed of a front that sets off germs, over that of a front alone: ``intensity`` Poisson
    germs per unit area or volume, all of one ``reach``, in an unbounded medium.

    A fit of the steady regimes of large periodic boxes (:meth:`FrontGerms.steady`), whose
    excess over 1 it gives within 3 % up to two thirds of the density at which the germs
    percolate, where the speed becomes infinite; with ``c = intensity * reach ** dimension``:

    * in the plane, ``1 + x (1.65 + 2.1 x - 1.2 x²) / (1 - c / 1.436)^(7/3)``, ``x = c^(2/3)``;
    * in space, ``1 + x (1.66 + 3.7 x - 0.7 x²) / (1 - c / 0.653)^1.88``, ``x = c^(1/2)``.

    The exponents are those of the two limits. With few germs, a chain gains the reach of each
    of its germs and loses by its detours, a step of ``u`` along the axis and ``w`` across it being
    longer than ``u`` by ``w² / 2u``. Near the percolation, the front has to cross one gap per
    correlation length of the clusters, and both the gaps, as ``1 - c / c_p``, and their number,
    with the exponent of this length (4/3 in the plane, 0.88 in space), vanish."""
    if dimension not in PERCOLATION:
        raise ValueError("dimension: 2 or 3")
    if not (float(intensity) >= 0 and float(reach) >= 0):
        raise ValueError("intensity, reach: non-negative")
    c = float(intensity) * float(reach) ** dimension
    left = 1.0 - c / PERCOLATION[dimension]
    if left <= 0.0:
        return math.inf
    x = c ** (2.0 / (dimension + 1))
    fit = {2: (1.65, 2.1, -1.2, 7.0 / 3.0), 3: (1.66, 3.7, -0.7, 1.8765)}
    a, b, d, exponent = fit[dimension]
    return 1.0 + x * (a + b * x + d * x * x) / left**exponent


__all__ = ["PERCOLATION", "FrontGerms", "front_speed"]
