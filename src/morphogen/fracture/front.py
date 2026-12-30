"""A crack front that crosses a plane of uneven toughness: the toughness it needs, its
resistance curve, its shapes, its jumps, and its growth in time.

The front ``x = a(z)`` of a crack that opens in its plane (mode I) in a homogeneous elastic
solid meets a toughness ``gamma(x, z)``: that of the phases of a section of a microstructure, or
of a pattern. When the front is not straight, the energy release rate varies along it; to the
first order in its slope (Rice 1985)::

    G(z) = G [1 + J(z)],    J(z) = 1/pi PV int [a(z') - a(z)] / (z' - z)^2 dz',

``J_k = -|k| a_k`` for a wave of number ``k``: the parts of the front that lag behind receive
more, those that lead less. ``G`` is that of the straight front at the mean position, set by the
load and the specimen. The front advances where ``G(z)`` reaches ``gamma(a(z), z)`` (Griffith):
tough obstacles hold it back, the rest of it bows out and pulls on them (Gao & Rice 1989).

**The mean of** ``G(z)`` **along the front is** ``G`` **for any shape** (the contour integral of
Rice over a period of the front, exact beyond the first order). Two limits follow: bands of
toughness along the path share the front, ``G = <gamma>``; layers across it must all break,
``G = max gamma``. Discs, sections of particles and noises lie between them.

**The path** (:meth:`CrackFrontProblem.solve`). The load rises slowly. The front moves point by
point: at each step the point that needs the least, ``g = min_z gamma / (1 + J)``, advances by a
fraction of a pixel (:data:`STEP`), and ``J`` follows. The curve of ``g`` against the mean
position ``a`` does not depend on the machine, and holds the answers for all of them. A specimen
in which the energy release rate falls by the ``stiffness`` ``G'`` per unit of growth,
``G = g(t) - G' a``, waits at the running maxima of ``g + G' a``, and jumps from each one to
the next (:meth:`CrackFront.growth`):

* a soft machine (``G' = 0``, a dead load) must supply the largest ``g``: the ``toughness`` of
  the plane for this direction of growth (the depinning threshold);
* a very stiff one follows ``g`` and measures the mean toughness of the plane, ``<gamma>``, all
  that the front spends: ``sum g d(a + <a J> / 2) = sum gamma da``, the energies counted along the
  crack length that the compliance gives, ``a + <a J> / 2`` (to which the advance of a point adds
  ``1 + J`` times its area);
* between them, the energy released that the fracture does not spend goes to the jumps
  (``loss``).

In a map that repeats, the front that needs the most comes back at each period, and from it on the
growth is steady (Middleton 1992): the path ends once the front is the same at both ends of a
period. A map that does not repeat is crossed once, and its curve repeated in thought: a specimen
measures the mean energy supplied along it, the largest ``g`` for a dead load, the mean for stiff
grips.

The steps make the energy release rates too low, by some half of their length in pixels (3 % at
1/16; a load that holds the front of the steps holds that of the solid), a defect of the first
order: :meth:`~CrackFrontProblem.solve` runs the steps ``h`` and ``2 h`` and extrapolates.

**A wide front in a random medium** is held by the rare places where the tough spots gather, and
needs more than ``<gamma>`` however wide it is. For a weak contrast (Demery, Lecomte & Rosso
2014) the excess is the integral of the spectrum of the toughness, ``int |q| C(0, q) dq / (4 pi
<gamma>)`` with ``C(k, q)`` the transform of its covariance (``q`` along the growth). When the
plane has no preferred direction, this integral is the variance, whatever the covariance (the
inverse transform at the origin)::

    G = <gamma> (1 + v^2) = <gamma^2> / <gamma>,        v = std(gamma) / <gamma>,

and ``v^2`` becomes ``v^2 l_z / l_x`` for a microstructure stretched to the lengths ``l_z`` along
the front and ``l_x`` along the growth (:func:`wide_front_toughness`). A front narrower than some
``l / v^2`` needs more, and scatters more: :mod:`morphogen.fracture.front_size`.

**Plates.** The front of a crack at mid-thickness of a plate whose arms are not thick against the
spacing of the obstacles is stiffer (Legrand, Patinet, Leblond, Frelat, Lazarus & Vandembroucq
2011). Between two arms of height ``h`` the plane of the crack resists a wave of the number ``q``
with ``q F(q h)`` instead of ``q``, ``F(x) = (sinh^2 x - x^2) / (sinh x cosh x + x)``, and the
factors of Wiener and Hopf give the response (:func:`plate_kernel`)::

    J_k / a_k = -|k| - (2 / pi) int_0^oo ln[F(h sqrt(t^2 + k^2)) / F(h t)] dt,

from ``-|k| - 4.04 / h`` for thick arms to ``-4 |k|`` for thin ones. The finite elements of these
authors are within 1 % of it, the formula that they fit to them, ``-|k| [1 + 3 / (1 + |k h|^(4/3)
/ 3)]``, within 4 %. Any other ``kernel`` is a function of ``k``.

**In time** (:meth:`CrackFrontProblem.drive`): ``da/dt = M [G(z) - gamma]`` where it is positive
(a crack does not heal), under ``G = G_0 + rate t - G' a``. The mean speed is ``rate / G'``. The
growth is jerky, pulses between rests, under a slow load, in a specimen whose energy release rate
falls fast (a large ``G'``), for a strong contrast and a front that is short against the
obstacles; the opposites smooth it (Bares, Barbier & Bonamy 2013).

**Limits.** One elastic solid (the phases differ by their toughness alone), a crack that stays in
its plane, and the first order in the slope of the front: accurate to contrasts of some 0.3 for
the shape of the front (Vasoya et al. 2016), much further for the ``toughness``, which
the mean of ``G(z)`` rules (:meth:`~CrackFrontProblem.release` gives the second order of a
half-plane crack, to judge). Fronts of any shape need the same to 1 % for discs three times as
tough as the rest, to 2 % for triangles, and 1 to 3 % less for discs six times as tough: these are
energies, the squares of the ratios of ``K``. From some 8 times on (:data:`ROUND`) a front goes
round the tough places and leaves them behind, unbroken islands that are out of the reach of this
one: the ``toughness``, that of a front that breaks everything, is then a rough estimate, too high
where the tough places are sparse (:mod:`morphogen.fracture.front_bridges` follows such fronts, a
hundred times slower). A crack free to leave its plane needs less: its least energy
(:mod:`morphogen.fracture.crack_energy`) is a lower bound without any pinning, and the front held in
the plane an upper estimate.

Typical use::

    from morphogen.fracture import CrackFrontProblem

    problem = CrackFrontProblem.from_image(image, {0: 1.0, 1: 2.0}, normal="z", growth="x")
    front = problem.solve()
    front.toughness, front.mean            # a soft machine, a stiff one
    front.growth(stiffness=0.01).jumps     # a specimen between the two
"""

from __future__ import annotations

import copy
import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from numba import njit
from scipy import fft as sfft

from morphogen import settings
from morphogen.image import VoxelImage
from morphogen.stopping import checkpoint, current, stoppable

log = logging.getLogger("morphogen")

#: The advance of a point of the front at each step, in pixels, at most (shorter in a map of weak
#: contrast: :meth:`CrackFrontProblem.solve`)
STEP = 1.0 / 32.0
#: The directions of growth on a map, along its first axis or its second, and backwards
GROWTHS = ("x", "-x", "y", "-y")
#: The toughness of a void, over the largest of the map (the front crosses it for nothing)
VOID = 1e-6
#: From how many times the toughness of the rest a front goes round the tough places instead of
#: breaking them: some 7 for discs ten diameters apart, 8 for five and 13 for two (theory.md §436)
ROUND = 8.0
#: The advances of a path computed between two checkpoints
_CHUNK = 1 << 20


# --- the front -----------------------------------------------------------------------------


@njit(cache=True, fastmath=True, nogil=True)
def _march(weak, rows, turn, sub, periodic, q, inv, pos, state, need, release, order):
    """Advance the point of the front that needs the least, once for each element of ``need``
    (its need), ``release`` (its ``q``) and ``order`` (the point). ``weak``: the inverse of the
    toughness of the pixels (growth, front); ``rows``: the changes of ``q = 1 + J`` along the
    front when a point advances by a step, a row by point, or (``turn``) that of the point 0
    twice, which turns; ``pos``: the steps made by each point, ``inv`` the inverse toughness ahead
    of it; ``state``: the next point. Returns the number of advances: fewer when a point reaches
    the end of a map that does not repeat. The largest ``q inv`` is found on the bits of single
    precision numbers, whose order is that of integers (which the compiler vectorizes)."""
    nx, n = weak.shape
    p = np.empty(n, dtype=np.float32)
    bits = p.view(np.int32)
    j = state[0]
    for count in range(len(need)):
        need[count] = 1.0 / (q[j] * inv[j])
        release[count] = q[j]
        order[count] = j
        pos[j] += 1
        if pos[j] % sub == 0:
            i = pos[j] // sub
            if i >= nx:
                if not periodic:
                    return count + 1
                i %= nx
            inv[j] = weak[i, j]
        start = n - j if turn else j * n
        change = rows[start : start + n]
        for i in range(n):
            q[i] += change[i]
            p[i] = np.float32(q[i] * inv[i])
        top = np.int32(-2147483647)
        for i in range(n):
            top = max(top, bits[i])
        j = 0
        while j + 64 <= n:
            part = bits[j : j + 64]
            hits = np.int32(0)
            for i in range(64):
                hits += np.int32(part[i] == top)
            if hits:
                break
            j += 64
        while bits[j] != top:
            j += 1
        state[0] = j
    return len(need)


@njit(cache=True, fastmath=True, nogil=True)
def _drive(gamma, rows, turn, dx, q, a, cell, numbers, limits, times, means, loads, budget):
    """The front in time (see :meth:`CrackFrontProblem.drive`), by explicit steps, short enough
    for the stiffest wave of the front and for a point to cross at most half a pixel; a point
    that meets the edge of its pixel (``cell``) in a step stops there. When every point is held,
    the time goes to the next start. ``numbers``: the time, the mean position, the time at rest,
    the largest load and the next sample; the samples are at equal ``times``. Stops at the last
    one, or once the mean position has reached its goal, or after ``budget`` steps. Returns their
    number."""
    nx, n = gamma.shape
    start, rate, stiffness, mobility, stiffest, goal = limits
    t, mean, rest, highest, k = numbers[0], numbers[1], numbers[2], numbers[3], int(numbers[4])
    v = np.empty(n)
    steps = 0
    while k < len(times) and steps < budget and mean < goal:
        steps += 1
        load = start + rate * t - stiffness * mean
        fastest, ahead = 0.0, np.inf
        for j in range(n):
            g = gamma[cell[j] % nx, j]
            excess = load * q[j] - g
            v[j] = mobility * excess if excess > 0 else 0.0
            fastest = max(fastest, v[j])
            if q[j] > 1e-9:
                ahead = min(ahead, g / q[j])
        if fastest <= 0.0:  # held everywhere: until the load reaches the next need
            wait = np.inf if rate <= 0 else max(ahead - load, 0.0) / rate * (1 + 1e-9)
            wait = max(wait, 1e-12 * max(t, 1.0))
            after, step = mean, wait
        else:
            step = min(0.4 / (mobility * load * stiffest), 0.5 * dx / fastest)
            total = 0.0
            for j in range(n):
                if v[j] > 0.0:
                    new = a[j] + step * v[j]
                    if new >= (cell[j] + 1) * dx:
                        cell[j] += 1
                        new = cell[j] * dx
                    grown = new - a[j]
                    a[j] = new
                    total += grown
                    offset = n - j if turn else j * n
                    change = rows[offset : offset + n]
                    for i in range(n):
                        q[i] += grown * change[i]
            after = mean + total / n
        while k < len(times) and times[k] <= t + step:
            means[k] = mean + (times[k] - t) / step * (after - mean)
            loads[k] = start + rate * times[k] - stiffness * means[k]
            k += 1
        if after == mean:
            rest += min(step, times[-1] - t)
        t, mean = min(t + step, times[-1]), after
        highest = max(highest, start + rate * t - stiffness * mean)
    numbers[0], numbers[1], numbers[2], numbers[3], numbers[4] = t, mean, rest, highest, k
    return steps


# --- the elasticity of the front -----------------------------------------------------------


def body_kernel(k):
    """``-|k|``: the response of the front of a crack in a thick body, ``J_k = -|k| a_k``."""
    return -np.abs(np.asarray(k, dtype=float))


def _arms(x):
    """The stiffness of the plane of a crack between two arms of height one, over that of a thick
    body, for waves of the number ``x``: ``(sinh^2 x - x^2) / (sinh x cosh x + x)``, ``x^3 / 6``
    for long waves (arms that bend) and 1 for short ones."""
    y, square = np.minimum(x, 40.0), x * x
    fade = np.exp(-2.0 * y)
    whole = ((1.0 - fade) ** 2 - 4.0 * y * y * fade) / (1.0 - fade * fade + 4.0 * y * fade)
    above, below = 1.0 + square * (2 / 15 + square / 105), 1.0 + square * (1 / 3 + square / 15)
    return np.where(x < 0.1, x * square / 6.0 * above / below, whole)  # (no cancellation)


def plate_kernel(arm: float):
    """The response of the front of a crack at mid-thickness of a plate, whose two arms have the
    thickness ``arm``, under a moment applied far from the front: ``-4 |k|`` for thin arms and
    ``-|k| - 4.04 / arm`` for thick ones. A function of ``k``, for :class:`CrackFrontProblem`
    (see the module)."""
    if not arm > 0:
        raise ValueError("plate_kernel: a positive thickness of the arms")
    t = np.exp(np.arange(-30.0, 4.0, 0.4))  # (the integral over ln t, by the trapezoidal rule)
    straight = np.log(_arms(t))

    def kernel(k):
        k = np.abs(np.asarray(k, dtype=float))
        waves = np.log(_arms(np.hypot(t, arm * k[..., None])))
        return -k - 0.8 / (math.pi * arm) * ((waves - straight) @ t)

    return kernel


def _rows(n: int, spacing: float, kernel, mirror: bool) -> tuple[np.ndarray, bool]:
    """``dJ`` along the front per unit advance of a point: that of the point 0 written twice (a
    periodic front: the others turn it), or one row by point (a front that mirrors at its ends,
    normal to them)."""
    points = 2 * n if mirror else n
    k = 2.0 * np.pi * sfft.rfftfreq(points, d=spacing)
    response = np.asarray(kernel(k), dtype=float)
    if response.shape != k.shape or not np.all(np.isfinite(response)):
        raise ValueError("kernel: a function of the wave numbers (an array) with finite values")
    if abs(response[0]) > 1e-12 * max(np.abs(response).max(), 1.0):
        raise ValueError("kernel: 0 at k = 0 (the fall of the energy release rate with the mean "
                         "position is the stiffness of the test)")  # fmt: skip
    row = sfft.irfft(response, points) if points > 1 else np.zeros(1)
    if n > 1 and np.any(row[1:] < -0.01 * abs(row[0])):
        raise ValueError("kernel: the advance of a point of the front must raise the energy "
                         "release rate of the others")  # fmt: skip
    if not mirror:
        return np.concatenate([row, row]), True
    i = np.arange(n)
    table = row[(i[:, None] - i) % points] + row[(-1 - i[:, None] - i) % points]
    return np.ascontiguousarray(table).ravel(), False


# --- the results ---------------------------------------------------------------------------


@dataclass
class SpecimenGrowth:
    """The growth of a crack in a specimen of a given stiffness, under a load that rises slowly
    (:meth:`CrackFront.growth`).

    Attributes
    ----------
    stiffness
        ``G'``, the fall of the energy release rate per unit of growth at a fixed load.
    position, driving
        The mean position of the front at each of its rests, and the energy release rate at which
        it leaves it: the resistance curve that this specimen measures.
    arrest
        The energy release rate at the end of the jump that follows.
    jumps
        The mean advance of each jump (times the ``width`` of the front: its area). The growth
        made of steps that each need more than the one before counts as jumps of one step.
    toughness
        The energy released per unit area of crack over the steady growth: what the load and the
        opening of the specimen measure. In a map crossed once, that of its resistance curve
        repeated: it tends to the largest need for a soft machine, to the mean one for a stiff one.
    loss
        The share of it that the fracture does not spend: the jumps lose it (sound, heat).
    """

    stiffness: float
    position: np.ndarray = field(repr=False)
    driving: np.ndarray = field(repr=False)
    arrest: np.ndarray = field(repr=False)
    jumps: np.ndarray = field(repr=False)
    width: float
    toughness: float
    loss: float

    def largest(self) -> float:
        """The mean advance of the largest jump."""
        return float(self.jumps.max()) if len(self.jumps) else 0.0

    def to_dict(self) -> dict:
        return {
            "stiffness": float(self.stiffness),
            "toughness": float(self.toughness),
            "loss": float(self.loss),
            "largest_jump": self.largest(),
            "rests": len(self.position),
        }


@dataclass
class CrackFront:
    """The path of a crack front across a plane (:meth:`CrackFrontProblem.solve`).

    Attributes
    ----------
    toughness
        The largest energy release rate that the front needs (extrapolated to steps of no
        length): the toughness of the plane for this direction of growth, in a soft machine.
    mean
        The mean toughness of the plane: what a very stiff machine measures.
    variation
        The coefficient of variation of the toughness of the plane.
    needed, order
        The energy release rate that each step needs and the point of the front that makes it.
    release
        The energy release rate at this point over that of the straight front, ``1 + J``: a step
        meets the toughness ``needed release``.
    step
        The advance of a point at each step (a length).
    spacing
        The sizes of the pixels along the growth and along the front.
    coarse
        ``needed`` and ``release`` (two rows) along the path of a front that makes steps twice as
        long: the scalars of the result are extrapolated from both (``toughness = 2 max(needed) -
        max(coarse[0])``).
    periods
        The number of periods of the map that the path crosses. The growth is steady over the last
        one, at whose two ends the front is the same: the others forget the straight front of the
        start (1: a map crossed once).
    """

    toughness: float
    mean: float
    variation: float
    needed: np.ndarray = field(repr=False)
    release: np.ndarray = field(repr=False)
    order: np.ndarray = field(repr=False)
    points: int
    step: float
    spacing: tuple[float, float]
    coarse: np.ndarray = field(repr=False)
    periods: int = 1

    @property
    def steady(self) -> int:
        """The first step of the steady growth."""
        return len(self.needed) - len(self.needed) // self.periods

    @property
    def width(self) -> float:
        """The length of the front."""
        return self.points * self.spacing[1]

    @property
    def position(self) -> np.ndarray:
        """The mean position of the front before each step."""
        return np.arange(len(self.needed)) * (self.step / self.points)

    @property
    def critical(self) -> int:
        """The step that needs the most (of the steady growth)."""
        return self.steady + int(np.argmax(self.needed[self.steady :]))

    def front(self, step: int | None = None) -> np.ndarray:
        """The position of the points of the front before a ``step`` of the path (default the
        :attr:`critical` one, the front that holds the longest)."""
        step = self.critical if step is None else int(step)
        return np.bincount(self.order[:step], minlength=self.points) * self.step

    def fronts(self, count: int = 20) -> np.ndarray:
        """``count`` fronts at equal distances along the path, by rows."""
        steps = np.linspace(0, len(self.order), count).astype(int)
        return np.array([self.front(s) for s in steps])

    def growth(self, stiffness: float = 0.0) -> SpecimenGrowth:
        """The growth in a specimen whose energy release rate falls by ``stiffness`` per unit of
        growth at a fixed load, under a load that rises slowly: from rest to rest (the running
        maxima of ``g + G' a``, see the module)."""
        if not stiffness >= 0:
            raise ValueError("growth: a non-negative stiffness")
        advance = self.step / self.points
        path = np.stack([self.needed, self.release])
        released, rests, *fine = self._released(path, advance, stiffness)
        *_, supplied, spent = self._released(self.coarse, 2.0 * advance, stiffness)
        supplied, spent = 2.0 * fine[0] - supplied, 2.0 * fine[1] - spent
        ends = np.r_[rests[1:], len(released)]
        loss = max(1.0 - spent / supplied, 0.0) if supplied > 0 else 0.0
        return SpecimenGrowth(float(stiffness), rests * advance, self.needed[rests].astype(float),
                      released[ends - 1], (ends - rests) * advance, self.width, supplied,
                      loss)  # fmt: skip

    def _released(self, path, advance: float, stiffness: float) -> tuple:
        """Along a path (its needs and its releases): the energy release rate that the specimen
        supplies at each step, the steps that leave a rest, and the energies supplied and spent
        per unit area over the steady growth, that of the last period repeated without end."""
        (g, release), last = path.astype(float), path.shape[1] // self.periods
        spent = float(g[-last:] @ release[-last:]) / last  # (the toughness that the steps meet)
        if math.isinf(stiffness):
            return g, np.arange(len(g)), spent, spent
        fall = stiffness * advance * np.arange(len(g))
        load = np.maximum.accumulate(g + fall)
        rests = np.flatnonzero(np.r_[True, load[1:] > load[:-1]])
        before = load[-1] - stiffness * advance * last  # (what the period before has reached)
        supplied, share = np.maximum(load[-last:], before) - fall[-last:], release[-last:]
        return load - fall, rests, float(supplied @ share / share.sum()), spent

    def resistance(self, points: int = 200) -> tuple[np.ndarray, np.ndarray]:
        """The resistance curve in ``points`` intervals of the mean position: their middles, and
        the largest energy release rate needed in each."""
        edges = np.linspace(0, len(self.needed), points + 1).astype(int)
        edges = np.unique(edges)
        highest = np.maximum.reduceat(self.needed, edges[:-1])
        return 0.5 * (edges[:-1] + edges[1:]) * (self.step / self.points), highest.astype(float)

    def to_dict(self) -> dict:
        """The numbers of the result (without the path)."""
        return {
            "toughness": float(self.toughness),
            "mean": float(self.mean),
            "variation": float(self.variation),
            "width": float(self.width),
            "step": float(self.step),
            "amplitude": float(np.ptp(self.front())),
        }


@dataclass
class FrontMotion:
    """The growth of a crack front in time (:meth:`CrackFrontProblem.drive`).

    Attributes
    ----------
    time, position, driving
        Equal times, the mean position of the front and the energy release rate (that of the
        straight front at this position) at each.
    front
        The last front.
    highest
        The largest energy release rate on the way.
    rest
        The share of the time during which the whole front is held.
    """

    time: np.ndarray = field(repr=False)
    position: np.ndarray = field(repr=False)
    driving: np.ndarray = field(repr=False)
    front: np.ndarray = field(repr=False)
    highest: float
    rest: float
    steps: int

    @property
    def speed(self) -> np.ndarray:
        """The mean speed of the front between the times."""
        return np.diff(self.position) / np.diff(self.time)

    def quiet(self, share: float = 0.1, skip: float = 0.5) -> float:
        """The share of the time during which the front moves slower than ``share`` times its mean
        speed, once it has made the part ``skip`` of its way: 0 for a smooth growth, near 1 for one
        made of pulses."""
        first = int(np.searchsorted(self.position, skip * self.position[-1]))
        speed = self.speed[first:]
        return float(np.mean(speed < share * speed.mean())) if len(speed) else 0.0


# --- the problem ---------------------------------------------------------------------------


class CrackFrontProblem:
    """The front of a crack that crosses a plane (see the module).

    ``toughness``: the map, an array of positive values (0: a void, crossed for nothing) whose
    first axis is ``x`` and the second ``y``; ``spacing``: the size of its pixels (one, or one by
    axis); ``growth``: the direction of the crack on the map, ``"x"``, ``"-x"``, ``"y"`` or
    ``"-y"``, the front along the other axis. ``periodic``: the map repeats along the growth;
    otherwise the crack goes from one side to the other. ``edges``: at the ends of the front, the
    ``"periodic"`` map or its ``"mirror"`` image (a specimen, whose front meets its free faces at a
    right angle). ``kernel``: the elasticity of the front, a function ``J_k / a_k`` of the wave
    number ``k`` (default :func:`body_kernel`; :func:`plate_kernel`)."""

    def __init__(self, toughness, *, spacing=1.0, growth: str = "x", periodic: bool = True,
                 edges: str = "periodic", kernel=body_kernel):  # fmt: skip
        gamma = np.asarray(toughness, dtype=float)
        if gamma.ndim != 2 or gamma.size == 0:
            raise ValueError("toughness: a map, an array of two dimensions")
        if not np.all(np.isfinite(gamma)) or gamma.min() < 0:
            raise ValueError("toughness: positive values (0: a void)")
        if growth not in GROWTHS:
            raise ValueError(f"growth: one of {', '.join(GROWTHS)}, got {growth!r}")
        if edges not in ("periodic", "mirror"):
            raise ValueError("edges: 'periodic' or 'mirror'")
        size = np.broadcast_to(np.asarray(spacing, dtype=float), 2)
        if not np.all(size > 0):
            raise ValueError("spacing: positive sizes of the pixels")
        if growth[-1] == "y":
            gamma, size = gamma.T, size[::-1]
        if growth[0] == "-":
            gamma = gamma[::-1]
        self.growth = growth
        self.toughness = np.ascontiguousarray(gamma)
        self.spacing = (float(size[0]), float(size[1]))
        self.periodic = bool(periodic)
        self.edges = edges
        self.kernel = kernel
        self._rows, self._turn = _rows(gamma.shape[1], self.spacing[1], kernel, edges == "mirror")

    @classmethod
    def from_image(cls, image, toughness, *, normal: str = "z", growth: str = "x",
                   index: int | None = None, interfaces=None, grains=None, orientations=None,
                   **options) -> CrackFrontProblem:  # fmt: skip
        """The crack in the layer ``index`` (default the middle one) of the voxels of an ``image``
        normal to an axis, that grows along another (``"x"``, ``"-x"``...). ``toughness``,
        ``interfaces``, ``grains`` and ``orientations`` as
        :class:`~morphogen.fracture.crack_energy.CrackEnergyProblem` takes them: by phase, that
        of the cracks of this normal when it depends on the direction (cleavage, fibres), and
        that of the voxels along the interfaces. ``options``: ``kernel``, ``periodic`` and
        ``edges`` (default: as the image, ``"mirror"`` when it is not periodic)."""
        return _Sections(image, toughness, interfaces, grains, orientations).problem(
            normal, growth, index, cls, **options
        )

    # -- the elasticity --

    @property
    def shape(self) -> tuple[int, int]:
        """The pixels of the map along the growth and along the front."""
        return self.toughness.shape

    @property
    def mean(self) -> float:
        """The mean toughness of the plane."""
        return float(self.toughness.mean())

    @property
    def variation(self) -> float:
        """The coefficient of variation of the toughness of the plane."""
        same = np.ptp(self.toughness) <= 1e-12 * self.mean  # (but for the rounding of its mean)
        return 0.0 if same else float(self.toughness.std() / self.mean)

    def release(self, front, order: int = 1) -> np.ndarray:
        """The energy release rate along a ``front`` (the position of its points) over its mean:
        ``1 + J``, or to the second ``order`` in its slope for a crack in a thick body (Leblond,
        Patinet, Frelat & Lazarus 2012; Vasoya, Leblond & Ponson 2013; the loading uniform)::

            1 + J + J^2 / 4 + 1/2 [ A(a A a) + a a'' + a'^2 / 2 ],    A a = -J,

        whose mean is 1 too: the difference tells whether the first order holds."""
        a = np.asarray(front, dtype=float)
        n = self.shape[1]
        if a.shape != (n,):
            raise ValueError(f"release: the positions of the {n} points of the front")
        if order not in (1, 2):
            raise ValueError("release: the order 1 or 2")
        mirror = self.edges == "mirror"
        a = a - a.mean()
        if mirror:
            a = np.concatenate([a, a[::-1]])
        k = 2.0 * np.pi * sfft.rfftfreq(len(a), d=self.spacing[1])
        hat = sfft.rfft(a)
        out = 1.0 + sfft.irfft(np.asarray(self.kernel(k)) * hat, len(a))
        if order == 2:
            if self.kernel is not body_kernel:
                raise ValueError("release: the second order is that of a thick body")
            pull = sfft.irfft(k * hat, len(a))
            slope = sfft.irfft(1j * k * hat, len(a))
            curvature = sfft.irfft(-(k**2) * hat, len(a))
            back = sfft.irfft(k * sfft.rfft(a * pull), len(a))
            out = out + 0.25 * pull**2 + 0.5 * (back + a * curvature + 0.5 * slope**2)
        return out[:n]

    # -- the path --

    def _gamma(self) -> np.ndarray:
        """The map, its voids at a toughness that costs nothing."""
        return np.maximum(self.toughness, VOID * self.toughness.max())

    def _steps(self, sub: int, size: int):
        """The path of the front, straight at first, by steps of ``1 / sub`` pixel: their needs
        and their releases, the points that make them and the steps made by each point so far, by
        parts of ``size`` steps at most that stop at the ends of the periods of the map. Without
        end in a map that repeats, to its other side in one that does not."""
        nx, n = self.shape
        gamma = self._gamma()
        void = not gamma.any()  # (crossed for nothing)
        weak = np.ones_like(gamma) if void else 1.0 / gamma
        rows = self._rows * (self.spacing[0] / sub)
        q, inv, pos = np.ones(n), weak[0].copy(), np.zeros(n, dtype=np.int64)
        state = np.array([int(np.argmax(inv))])
        period, done = nx * n * sub, 0
        size = min(size, period)
        need, release = np.empty((2, size), dtype=np.float32)
        order = np.empty(size, dtype=np.int32)
        while self.periodic or done < period:
            checkpoint()
            left = min(size, period - done % period)
            made = _march(weak, rows, self._turn, sub, self.periodic, q, inv, pos, state,
                          need[:left], release[:left], order[:left])  # fmt: skip
            done += made
            if void:
                need[:made] = 0.0
            yield need[:made], release[:made], order[:made], pos
            if made < left:
                break

    def _largest(self, sub: int) -> float:
        """The largest need of the path. In a map that repeats, one front needs more than all the
        others, itself repeated at each period, and no front needs more on the way there (the
        no-passing rule of Middleton: under that load a front stops nowhere). A straight front
        meets it within a period and the distance by which it lags behind its mean."""
        nx, n = self.shape
        period, done, largest, lag = nx * n * sub, 0, -math.inf, 0.0
        for need, *_, pos in self._steps(sub, max(period // 16, 1)):
            done += len(need)
            largest = max(largest, float(need.max()))
            lag = max(lag, float(pos.mean() - pos.min()))
            if done >= period + 2.0 * lag * n:
                break
        return largest

    def _settled(self, sub: int, pos, ends, crossed: int, lag: float, alike=True) -> bool:
        """Whether the growth is steady over the last of the periods ``crossed``: the front is the
        same at its two ends (and the loads are ``alike``), from which the path repeats step by
        step; or it began from where :meth:`_largest` stops (``lag``, the distance by which the
        front lags behind its mean, in steps), should two points that need the same take turns
        from one period to the next."""
        if crossed < 2:
            return False
        ahead = self.shape[0] * sub
        same = alike and np.all(pos - ends == ahead)
        return bool(same) or (crossed - 2) * ahead >= 2.0 * lag

    def _path(self, sub: int, periods: int = 2, more: bool = True) -> tuple:
        """The path (its needs and its releases, two rows) and its points: once through a map that
        does not repeat, or over a number of ``periods`` of one that does, and ``more`` until the
        growth is steady. And the number of periods."""
        paths, orders, done, crossed, lag = [], [], 0, 1, 0.0
        period = self.shape[0] * self.shape[1] * sub
        ends = np.zeros(self.shape[1], dtype=np.int64)
        kind = np.uint16 if self.shape[1] <= 65535 else np.int32
        for need, release, order, pos in self._steps(sub, min(max(period // 16, 1), _CHUNK)):
            paths.append(np.stack([need, release]))
            orders.append(order.astype(kind))
            done += len(need)
            lag = max(lag, float(pos.mean() - pos.min()))
            if self.periodic and done % period == 0:
                crossed = done // period
                if crossed >= periods and (not more or self._settled(sub, pos, ends, crossed, lag)):
                    break
                ends = pos.copy()
        return np.concatenate(paths, axis=1), np.concatenate(orders), crossed

    def _supplied(self, sub: int, stiffness: np.ndarray) -> np.ndarray:
        """The energy that specimens of these stiffnesses release per unit area of crack over the
        steady growth (see :meth:`CrackFront.growth`)."""
        nx, n = self.shape
        period, done, lag = nx * n * sub, 0, 0.0
        size = min(max(period // 16, 1), _CHUNK)
        fall = stiffness * self.spacing[0] / (sub * n)
        out = np.zeros(len(fall))
        held = np.flatnonzero((fall > 0) & np.isfinite(fall))
        # the running maxima of g + G' a; over a period, the sums of what they leave without G' a,
        # each step counted for its release, of these releases, and of the toughness met
        highest, total = np.zeros(len(fall)), np.zeros(len(fall))
        largest, share, spent = 0.0, 0.0, 0.0
        start, ends = highest.copy(), np.zeros(n, dtype=np.int64)

        def follow(need, steps):
            """The loads of the specimens held over some steps."""
            for i in held:
                load = need + fall[i] * steps
                load[0] = max(load[0], highest[i])
                np.maximum.accumulate(load, out=load)
                highest[i] = load[-1]
                yield i, load

        for need, release, _, pos in self._steps(sub, size):
            g, q = need.astype(float), release.astype(float)
            steps = np.arange(done, done + len(need), dtype=float)
            largest = max(largest, float(g.max()))
            share, spent = share + float(q.sum()), spent + float(g @ q)
            for i, load in follow(g, steps):
                total[i] += (load - fall[i] * steps) @ q
            done += len(need)
            lag = max(lag, float(pos.mean() - pos.min()))
            if self.periodic and done % period == 0:
                slack = 1e-6 * largest + 1e-12 * highest[held]
                alike = np.all(start[held] + slack >= highest[held] - fall[held] * period)
                if self._settled(sub, pos, ends, done // period, lag, alike):
                    break
                start, ends = highest.copy(), pos.copy()
                total[:], share, spent = 0.0, 0.0, 0.0
        if not self.periodic and len(held):  # crossed once: the end of the curve before its start
            before, steps = highest - fall * done, 0
            highest[:] = 0.0
            for need, release, *_ in self._steps(sub, size):
                for i, load in follow(need, np.arange(steps, steps + len(need), dtype=float)):
                    total[i] += np.maximum(before[i] - load, 0.0) @ release
                steps += len(need)
                if np.all(highest[held] >= before[held]):
                    break
        out[held] = total[held] / share
        out[fall == 0], out[np.isinf(fall)] = largest, spent / (period if self.periodic else done)
        return out

    def solve(self, *, step: float | None = None) -> CrackFront:
        """The path of a front, straight at first, under a load that rises slowly, by steps of
        ``step`` pixel (rounded to one over an even number): through the map once, or when it
        repeats until the growth does, twice for most maps, more for one that is short against the
        distance by which its tough places hold the front back (35 times for two bands along a
        growth of one pixel, 256 pixels wide). The scalars are extrapolated from the steps ``step``
        and ``2 step``: for obstacles of ten pixels or more some 0.3 % away at the default step (at
        the most 0.7 %), and 0.1 % at 1/128 (0.25 %); 1 % for bands of two pixels. The default is
        :data:`STEP`, or shorter when the advance of a point by a step would change its energy
        release rate by more than half the standard deviation of the toughness. Memory: 14 bytes
        by step (``2 nx n / step`` of them, for two periods)."""
        sub = self._sub(step)
        path, order, periods = self._path(sub)
        coarse, _, others = self._path(sub // 2, periods)
        if others > periods:  # (steps twice as long may take a period more)
            path, order, periods = self._path(sub, others, more=False)
        toughness = 2.0 * float(path[0].max()) - float(coarse[0].max())
        return CrackFront(toughness, self.mean, self.variation, *path, order, self.shape[1],
                          self.spacing[0] / sub, self.spacing, coarse, periods)  # fmt: skip

    def peak(self, *, step: float | None = None) -> float:
        """The ``toughness`` of :meth:`solve` alone, in some two thirds of the time and without
        keeping the path."""
        sub = self._sub(step)
        return 2.0 * self._largest(sub) - self._largest(sub // 2)

    def measured(self, stiffness, *, step: float | None = None) -> np.ndarray:
        """The toughness that specimens of each ``stiffness`` measure (the ``toughness`` of
        :meth:`CrackFront.growth`; the largest need, that of :meth:`peak`, for a stiffness of
        zero), without keeping the path."""
        given = np.atleast_1d(np.asarray(stiffness, dtype=float))
        if given.ndim != 1 or not np.all(given >= 0):
            raise ValueError("measured: non-negative stiffnesses")
        if not given.any():
            return np.full(len(given), self.peak(step=step))
        sub = self._sub(step)
        return 2.0 * self._supplied(sub, given) - self._supplied(sub // 2, given)

    def _measured(self, stiffness, step) -> tuple[np.ndarray, bool, float]:
        """:meth:`measured`, whether the growth is steady, and the length of the zone that bridges
        hold behind the front (one that breaks all: always, and none)."""
        return self.measured(stiffness, step=step), True, 0.0

    def strips(self, count: int) -> list[CrackFrontProblem]:
        """The plane cut across the front into ``count`` specimens of the same width, whose fronts
        meet their free faces at a right angle."""
        n, count = self.shape[1], int(count)
        if not 1 <= count <= n:
            raise ValueError(f"strips: from 1 to {n} specimens, the pixels along the front, got "
                             f"{count}")  # fmt: skip
        width = n // count
        first = CrackFrontProblem(self.toughness[:, :width], spacing=self.spacing, edges="mirror",
                                  periodic=self.periodic, kernel=self.kernel)  # fmt: skip
        first.growth = self.growth
        strips = [first]
        for j in range(1, count):
            strip = copy.copy(first)
            strip.toughness = np.ascontiguousarray(self.toughness[:, j * width : (j + 1) * width])
            strips.append(strip)
        return strips

    def _sub(self, step: float | None) -> int:
        """The steps by pixel."""
        if step is None:
            own = np.abs(self._rows).max() * self.spacing[0]  # (the pull of a pixel on itself)
            step = min(STEP, max(0.5 * self.variation / max(own, 1e-300), 1.0 / 512.0))
            step = step if self.variation > 0 else STEP
        if not 0.0 < step <= 0.5:
            raise ValueError("step: a share of a pixel, 1/2 at most")
        return 2 * max(1, round(0.5 / step))

    # -- in time --

    def drive(self, rate: float, stiffness: float = 0.0, *, duration: float | None = None,
              advance: float | None = None, mobility: float = 1.0, start: float | None = None,
              samples: int = 2000, maxsteps: int = 20_000_000) -> FrontMotion:  # fmt: skip
        """The growth of a front in time: ``da/dt = mobility [G (1 + J) - gamma]`` at each point
        where it is positive, under ``G = start + rate t - stiffness a``. ``mobility``: the speed
        per unit of energy release rate in excess (the Rayleigh wave speed over the toughness for a
        fast crack, far less in a viscous medium); ``start``: the load at the time 0 (default the
        mean toughness). For a ``duration``, at ``samples`` equal times, or until the mean position
        reaches ``advance``, ``samples`` being those of this growth at the mean speed ``rate /
        stiffness``.

        The rate and the stiffness matter through ``rate l / (mobility <gamma>^2)`` and
        ``stiffness l / <gamma>``, ``l`` the size of the obstacles."""
        if not (rate >= 0 and stiffness >= 0 and mobility > 0):
            raise ValueError("drive: a non-negative rate and stiffness, a positive mobility")
        if not self.periodic:
            raise ValueError("drive: a map that repeats along the growth")
        if not self.mean > 0:
            raise ValueError("drive: a plane of some toughness, this one lies in a void")
        if (duration is None) == (advance is None):
            raise ValueError("drive: a duration or an advance")
        if advance is not None and not (rate > 0 and stiffness > 0):
            raise ValueError("drive: an advance needs a positive rate and stiffness (a duration "
                             "otherwise)")  # fmt: skip
        span = duration if advance is None else stiffness * advance / rate
        gamma, n, samples = self._gamma(), self.shape[1], int(samples)
        start = self.mean if start is None else float(start)
        q, a, cell = np.ones(n), np.zeros(n), np.zeros(n, dtype=np.int64)
        stiffest = max(abs(self._rows[0 if self._turn else j * n + j]) for j in range(n))
        goal = math.inf if advance is None else float(advance)
        limits = np.array([start, rate, stiffness, mobility, max(stiffest, 1e-300), goal])
        numbers = np.array([0.0, 0.0, 0.0, start, 0.0])
        time, position, load, steps = [np.zeros(1)], [np.zeros(1)], [np.full(1, start)], 0
        while steps < maxsteps:
            checkpoint()
            times = time[-1][-1] + float(span) / samples * np.arange(1, samples + 1)
            means, loads = np.zeros(samples), np.zeros(samples)
            numbers[4] = 0
            while numbers[4] < samples and numbers[1] < limits[5] and steps < maxsteps:
                checkpoint()
                steps += _drive(gamma, self._rows, self._turn, self.spacing[0], q, a, cell,
                                numbers, limits, times, means, loads, 20000)  # fmt: skip
            made = int(numbers[4])
            time.append(times[:made])
            position.append(means[:made])
            load.append(loads[:made])
            if made < samples or advance is None:
                break
        if steps >= maxsteps:
            log.warning("crack front: stopped after %d steps, at the mean position %.4g", steps,
                        numbers[1])  # fmt: skip
        return FrontMotion(np.concatenate(time), np.concatenate(position), np.concatenate(load), a,
                           float(numbers[3]), float(numbers[2] / max(numbers[0], 1e-300)),
                           steps)  # fmt: skip


class _Sections:
    """The layers of the voxels of an image as maps of toughness."""

    def __init__(self, image, toughness, interfaces=None, grains=None, orientations=None):
        from morphogen.fracture.crack_energy import _normal, _Voxels

        self._normal = _normal
        self.solid = _Voxels(image, toughness, interfaces, grains, orientations)
        self.image = self.solid.image

    def problem(self, normal: str, growth: str, index=None, kind=CrackFrontProblem,
                **options) -> CrackFrontProblem:  # fmt: skip
        if normal not in ("x", "y", "z"):
            raise ValueError(f"normal: 'x', 'y' or 'z', got {normal!r}")
        along = str(growth)[-1:]
        if along not in ("x", "y", "z") or along == normal or growth not in (along, "-" + along):
            raise ValueError(f"growth: an axis of the plane of the crack ('x', '-x'...), other "
                             f"than its normal {normal!r}, got {growth!r}")  # fmt: skip
        a = "xyz".index(normal)
        layers = self.solid.shape[a]
        index = layers // 2 if index is None else int(index)
        if not 0 <= index < layers:
            raise ValueError(f"index: a layer from 0 to {layers - 1}, got {index}")
        gamma = self.solid._along(self._normal(normal))[np.take(self.solid.mat, index, axis=a)]
        axes = [c for c in "xyz" if c != normal]
        spacing = [float(self.image.spacing["xyz".index(c)]) for c in axes]
        options.setdefault("periodic", bool(self.image.periodic))
        options.setdefault("edges", "periodic" if self.image.periodic else "mirror")
        options["growth"] = growth.replace(along, "xy"[axes.index(along)])
        problem = kind(gamma, spacing=spacing, **options)
        problem.growth = growth
        return problem


def _kind(bridges: bool) -> type[CrackFrontProblem]:
    """The fronts that break all, or those that leave ``bridges`` behind."""
    from morphogen.fracture.front_bridges import BridgedFrontProblem

    return BridgedFrontProblem if bridges else CrackFrontProblem


def _longer(periodic: bool) -> str:
    """What a front whose resistance still rises at the end of its path asks for."""
    return "more 'periods'" if periodic else "a longer map: the bridges hold half of this one"


def _each(work, items) -> list:
    """``work`` of each of the items, by threads (the kernels release the lock of Python) that
    stop with the computation of this one."""
    items, threads = list(items), settings.workers()
    threads = min(len(items), (os.cpu_count() or 1) if threads < 0 else threads)
    if threads < 2:
        return [work(item) for item in items]
    event = current()

    def run(item):
        with stoppable(event):
            return work(item)

    with ThreadPoolExecutor(threads) as pool:
        return list(pool.map(run, items))


@dataclass
class PlaneToughness:
    """The toughness of parallel planes of a solid for the cracks held in them that grow one way
    (:func:`front_toughness`).

    Attributes
    ----------
    normal, growth
        The axis normal to the planes, that along which the cracks grow (``"-x"``: backwards).
    planes
        The layers of voxels.
    toughness, mean
        The toughness of each plane in a soft machine (:attr:`CrackFront.toughness`), and its mean
        toughness.
    measured
        The toughness that specimens of each relative stiffness given measure, a row by plane.
    steady, zone
        For fronts that leave bridges behind, whether the resistance of each plane has stopped
        rising (otherwise its toughness is that reached so far), and the length of the zone behind
        the front that its bridges hold; None for those that break all.
    """

    normal: str
    growth: str
    planes: np.ndarray = field(repr=False)
    toughness: np.ndarray = field(repr=False)
    mean: np.ndarray = field(repr=False)
    measured: np.ndarray = field(repr=False)
    steady: np.ndarray | None = field(repr=False, default=None)
    zone: np.ndarray | None = field(repr=False, default=None)

    @property
    def average(self) -> float:
        """The mean toughness of the planes, that of a crack whose plane is drawn."""
        return float(self.toughness.mean())

    @property
    def least(self) -> float:
        """The toughness of the weakest plane."""
        return float(self.toughness.min())

    def to_dict(self) -> dict:
        out = {
            "normal": self.normal,
            "growth": self.growth,
            "average": self.average,
            "least": self.least,
            "planes": [int(i) for i in self.planes],
            "toughness": [float(v) for v in self.toughness],
            "mean": [float(v) for v in self.mean],
            "measured": self.measured.tolist(),
        }
        if self.steady is not None:
            out.update(steady=self.steady.tolist(), zone=self.zone.tolist())
        return out


def _contrast(solid, normals) -> float:
    """The largest toughness of the voxels of an image, for the cracks of the ``normals``, over the
    median one of those that are not void: how tough the tough places are, few among the rest."""
    from morphogen.fracture.crack_energy import _normal

    out, voxels = 1.0, np.bincount(solid.mat.ravel(), minlength=len(solid.semi))
    for normal in normals:
        gamma = np.where(voxels > 0, solid._along(_normal(normal)), 0.0)
        order = np.argsort(gamma)
        below = np.cumsum(np.where(gamma > 0, voxels, 0)[order])
        if below[-1] > 0:
            median = gamma[order[np.searchsorted(below, 0.5 * below[-1])]]
            out = max(out, float(gamma.max() / median))
    return out


def front_toughness(image, toughness, normals=("x", "y", "z"), *, planes: int = 8,
                    backwards: bool = False, stiffness=(), step: float | None = None,
                    bridges: bool = False, interfaces=None, grains=None, orientations=None,
                    **options) -> dict[str, PlaneToughness]:  # fmt: skip
    """The toughness of an image for the cracks held in its planes: for each of the ``normals``
    (axes), ``planes`` layers of voxels at equal distances, crossed along each axis of the plane
    (with ``backwards``, the other way too). By name: ``"zx"``, the cracks normal to z that grow
    along x (the code of the standards of fracture tests), ``"zx_back"`` the other way.

    ``toughness``, ``interfaces``, ``grains``, ``orientations`` and the ``options`` as
    :meth:`CrackFrontProblem.from_image` takes them; ``stiffness``: the relative ones ``G' W /
    <gamma>``, ``W`` the width of the image, of specimens whose measure is wanted too
    (:meth:`CrackFrontProblem.measured`; :mod:`morphogen.fracture.front_size`). A warning tells
    when places are too tough for the front to break them (:data:`ROUND`): with ``bridges``, the
    fronts go round them (:class:`~morphogen.fracture.front_bridges.BridgedFrontProblem` and its
    options, some seconds to minutes by plane)."""
    if int(planes) < 1:
        raise ValueError(f"planes: one at least, got {planes}")
    sections = _Sections(image, toughness, interfaces, grains, orientations)
    stiffness = np.atleast_1d(np.asarray(stiffness, dtype=float))
    cases, tasks = [], []
    for normal in normals:
        if normal not in ("x", "y", "z"):
            raise ValueError(f"normals: 'x', 'y' or 'z', got {normal!r}")
        layers = sections.solid.shape["xyz".index(normal)]
        count = min(int(planes), layers)
        chosen = ((np.arange(count) + 0.5) * layers / count).astype(int)
        for along in (c for c in "xyz" if c != normal):
            for way in ("", "-") if backwards else ("",):
                name = f"{normal}{along}" + ("_back" if way else "")
                cases.append((name, normal, way + along, chosen))
                tasks += [(normal, way + along, i) for i in chosen]
    contrast, kind = _contrast(sections.solid, normals), _kind(bridges)
    if contrast > ROUND and not bridges:
        log.warning("crack front: places %.3g times as tough as the rest: from some %g times on, a "
                    "front goes round them and leaves them behind; the toughness found, that of a "
                    "front that breaks them all, is a rough estimate, too high where they are "
                    "sparse (that of the fronts that leave them behind: 'bridges', slower)",
                    contrast, ROUND)  # fmt: skip

    def solve(task):
        problem = sections.problem(*task, kind, **options)
        scale = problem.mean / (problem.shape[1] * problem.spacing[1])
        fall = [s * scale if s < math.inf else s for s in stiffness]  # (0 for a plane in a void)
        values, steady, zone = problem._measured(np.r_[0.0, fall], step)
        return np.r_[steady, zone, problem.mean, values]

    done, out = _each(solve, tasks), {}
    rising = sum(not row[0] for row in done)
    if rising:
        periodic = options.get("periodic", sections.image.periodic)
        log.warning("crack front: in %d of the %d planes, the bridges left behind are still more "
                    "than those that break: their resistance would rise further, their toughness "
                    "is that reached so far (%s)", rising, len(done),
                    _longer(periodic))  # fmt: skip
    for name, normal, growth, chosen in cases:
        rows, done = np.array(done[: len(chosen)]), done[len(chosen) :]
        behind = {"steady": rows[:, 0] > 0, "zone": rows[:, 1]} if bridges else {}
        out[name] = PlaneToughness(normal, growth, chosen, rows[:, 3], rows[:, 2], rows[:, 4:],
                                   **behind)  # fmt: skip
    return out


def wide_front_toughness(mean: float, variation: float, stretch: float = 1.0) -> float:
    """The toughness of a plane for a wide front in a random medium of weak contrast: ``mean (1 +
    variation^2 stretch)``, ``variation`` the coefficient of variation of its toughness and
    ``stretch`` the ratio of its lengths along the front and along the growth (1: no preferred
    direction in the plane; from Demery, Lecomte & Rosso 2014, see the module)."""
    return float(mean) * (1.0 + float(variation) ** 2 * float(stretch))


# --- the property of the homogenization ----------------------------------------------------

#: The options of the property ``crack_front`` (:func:`crack_front_options`)
OPTIONS = ("toughness", "interfaces", "normals", "planes", "backwards", "stiffness", "arm", "step",
           "bridges", "refine", "periods", "strips", "error")  # fmt: skip


def crack_front_options(options) -> dict:
    """The options of the property ``crack_front`` of the homogenization, checked: ``toughness``
    and ``interfaces`` as :class:`~morphogen.fracture.crack_energy.CrackEnergyProblem` takes them;
    the ``normals`` of the planes (axes, default the three), the number of ``planes`` (default 8)
    for each, and whether the cracks cross them ``backwards`` too (default no); the relative
    ``stiffness`` ``G' W / <gamma>`` of a specimen as wide as the image (default none), the
    thickness ``arm`` of the arms of a plate (default a thick body), the ``step`` of the fronts
    (:meth:`CrackFrontProblem.solve`); whether they go round tough places and leave them behind as
    ``bridges`` (default no; :class:`~morphogen.fracture.front_bridges.BridgedFrontProblem`), the
    number of parts in which these cut each voxel along each axis, ``refine`` (default 1), and the
    number of ``periods`` that they cross at most until their growth is steady (default 6); and the
    numbers of ``strips`` in which to cut the planes (default none) for the width of the specimens
    that measure the toughness within the relative ``error`` (default 0.05;
    :func:`~morphogen.fracture.front_size.toughness_size`)."""
    from morphogen.fracture.crack_energy import toughness_options

    toughness, interfaces = toughness_options(options, "crack_front", OPTIONS)
    normals = options.get("normals", ["x", "y", "z"])
    normals = [normals] if isinstance(normals, str) else list(normals)
    if not normals or len(set(normals)) < len(normals) or set(normals) - {"x", "y", "z"}:
        raise ValueError(f"crack_front.normals: axes among 'x', 'y' and 'z', got {normals}")
    planes = options.get("planes", 8)
    if isinstance(planes, bool) or int(planes) != planes or planes < 1:
        raise ValueError(f"crack_front.planes: a positive integer, got {planes!r}")
    stiffness, arm, step = (options.get(k) for k in ("stiffness", "arm", "step"))
    if stiffness is not None and not float(stiffness) >= 0:
        raise ValueError("crack_front.stiffness: the relative one of a specimen, 0 or more")
    if step is not None and not 0.0 < float(step) <= 0.5:
        raise ValueError("crack_front.step: a share of a pixel, 1/2 at most")
    if arm is not None and not float(arm) > 0:
        raise ValueError("crack_front.arm: the thickness of the arms, positive")
    bridges, front = options.get("bridges", False), {}
    if not isinstance(bridges, bool):
        raise ValueError(f"crack_front.bridges: true or false, got {bridges!r}")
    if arm is not None and bridges:
        raise ValueError("crack_front.bridges: the fronts of a thick body, without an 'arm'")
    for name, least in (("refine", 1), ("periods", 2)):
        value = options.get(name)
        if value is None:
            continue
        if not bridges:
            raise ValueError(f"crack_front.{name}: for the fronts that leave 'bridges'")
        if isinstance(value, bool) or not isinstance(value, int) or value < least:
            raise ValueError(f"crack_front.{name}: an integer of {least} or more, got {value!r}")
        front[name] = value
    strips, error = options.get("strips"), float(options.get("error", 0.05))
    if strips is not None:
        strips = sorted({int(c) for c in np.atleast_1d(strips)})
        if strips[0] < 1 or sum(c * planes >= 3 for c in strips) < 3:
            raise ValueError("crack_front.strips: three numbers of strips at least, that make "
                             "three specimens or more with the planes")  # fmt: skip
    elif "error" in options:
        raise ValueError("crack_front.error: that of the width found with the 'strips'")
    if not 0.0 < error < 1.0:
        raise ValueError("crack_front.error: a relative error in (0, 1)")
    return {
        "toughness": toughness, "interfaces": interfaces, "normals": normals, "planes": int(planes),
        "backwards": bool(options.get("backwards", False)),
        "stiffness": None if stiffness is None else float(stiffness),
        "front": {"kernel": body_kernel if arm is None else plate_kernel(float(arm)), **front},
        "bridges": bridges, "step": None if step is None else float(step), "strips": strips,
        "error": error,
    }  # fmt: skip


def _ways(chosen: dict) -> list[str]:
    """The names of the cracks of the property: ``"zx"``, normal to z and growing along x..."""
    back = ("", "_back") if chosen["backwards"] else ("",)
    return [n + g + b for n in chosen["normals"] for g in "xyz" if g != n for b in back]


def front_entry_names(options) -> tuple[str, ...]:
    """The names of the scalar results of :func:`run_crack_front` with these options:
    ``toughness_xy``, ``least_xy``..., ``toughness``, ``mean``, ``anisotropy``."""
    chosen = crack_front_options(options)
    entries = ["toughness", "least"]
    entries += [] if chosen["stiffness"] is None else ["measured"]
    entries += [] if chosen["strips"] is None else ["limit", "width"]
    return (*(f"{entry}_{way}" for way in _ways(chosen) for entry in entries), "toughness", "mean",
            "anisotropy")  # fmt: skip


def run_crack_front(image, options, *, voids=(), grains=None, orientations=None) -> dict:
    """The property ``crack_front`` of a voxel image: the toughness of its planes for the cracks
    held in them, with its ``options`` (:func:`crack_front_options`); the toughness of the phases
    ``voids`` is 0 unless given. For the cracks normal to ``n`` that grow along ``g`` (``_back``:
    the other way), ``toughness_ng`` (the mean of the planes, in a soft machine) and ``least_ng``
    (the weakest plane); ``measured_ng``, what a specimen of the given ``stiffness`` measures; with
    the ``strips``, ``limit_ng``, the toughness of a wide specimen, and ``width_ng``, the width of
    one that measures it within the ``error`` (of the given stiffness, or in a soft machine). Their
    mean ``toughness``, the ``mean`` toughness of the planes (what a stiff machine measures) and
    the ``anisotropy``, the largest over the smallest; ``planes``: the :class:`PlaneToughness` of
    each, ``specimens`` the :class:`~morphogen.fracture.front_size.ToughnessSize`."""
    from morphogen.fracture.crack_energy import with_voids

    if not isinstance(image, VoxelImage):
        raise ValueError("crack_front: a voxel image")
    chosen = crack_front_options(options)
    if chosen["strips"] is not None:
        most = max(chosen["strips"])
        fronts = {way: next(a for a in range(3) if "xyz"[a] not in way) for way in _ways(chosen)}
        narrow = [way for way, axis in fronts.items() if image.shape[axis] < most]
        if narrow:
            raise ValueError(f"crack_front.strips: {most} strips, more than the pixels along the "
                             f"fronts of {', '.join(narrow)} in this image: choose the planes by "
                             "their 'normals', or fewer strips")  # fmt: skip
    toughness = with_voids(image, chosen["toughness"], voids)
    solid = {"interfaces": chosen["interfaces"], "grains": grains, "orientations": orientations}
    stiffness = () if chosen["stiffness"] is None else (chosen["stiffness"],)
    fronts = front_toughness(
        image, toughness, chosen["normals"], planes=chosen["planes"], step=chosen["step"],
        backwards=chosen["backwards"], stiffness=stiffness, bridges=chosen["bridges"], **solid,
        **chosen["front"],
    )  # fmt: skip
    out: dict = {}
    for way, front in fronts.items():
        out.update({f"toughness_{way}": front.average, f"least_{way}": front.least})
        if stiffness:
            out[f"measured_{way}"] = float(front.measured.mean())
    sizes = {}
    if chosen["strips"] is not None:
        from morphogen.fracture.front_size import toughness_size

        sections = _Sections(image, toughness, **solid)
        tests = sorted({0.0, 1.0, *stiffness})
        for way, front in fronts.items():
            planes = [sections.problem(front.normal, front.growth, i, _kind(chosen["bridges"]),
                                       **chosen["front"]) for i in front.planes]  # fmt: skip
            size = toughness_size(planes, chosen["strips"], stiffness=tests, step=chosen["step"])
            out[f"limit_{way}"] = size.limit
            out[f"width_{way}"] = size.size(chosen["error"], stiffness[0] if stiffness else 0.0)
            sizes[way] = size
    averages = [front.average for front in fronts.values()]
    most, least = max(averages), min(averages)
    out["toughness"] = float(np.mean(averages))
    out["mean"] = float(np.mean([front.mean.mean() for front in fronts.values()]))
    out["anisotropy"] = most / least if least > 0 else math.inf if most > 0 else 1.0
    out["planes"], out["specimens"] = fronts, sizes
    return out
