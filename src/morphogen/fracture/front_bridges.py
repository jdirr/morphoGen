"""A crack front of any shape, that goes round the tough places of its plane and leaves them
behind as bridges.

The front of :mod:`morphogen.fracture.front` breaks all that it meets, to the first order in its
slope. A real one bows out between places that are tough enough (some eight times the rest, in
energies), closes behind them and leaves them unbroken: bridges, that hold the crack closed behind
its front until they break in their turn (Bower & Ortiz 1991). They shield the front: the
resistance rises with the growth until as many break as are left behind.

**The crack** is here any set of broken pixels of its plane, in a homogeneous elastic solid. The
opening ``d`` of its faces relieves the tractions of the plane by ``E' / 4 |k| d`` for a wave of
number ``k`` (mode I), and the unbroken part carries what closes it. On the pixels, ``|k|`` becomes
the square root of the second differences: a lattice whose straight half-plane cracks have a closed
form, by the factors ``(1 - r x)^(1/2)`` of Wiener and Hopf, ``r = 1`` for a front that is alike all
along, less for waves along it. Two gains follow:

* the crack behind the last bridge is endless and costs nothing: the computation holds in a window
  that goes with the front, from the last bridge to a few pixels ahead;
* when a straight front advances, the lattice releases exactly the energy of the continuous solid,
  for a front a quarter of a pixel ahead of the last broken one.

**The front** is a smooth line through the pixels (the zero of the distance to it): each is broken
by the share that the line leaves behind. The energy release rate ``G(s)`` at a point is that of the
shares of the pixels next to it, averaged along the front over a pixel. The front closes behind an
obstacle, an unbroken island shrinks and vanishes, by themselves; nothing ever heals.

**Voids** (a toughness of 0) are cracks that wait ahead of the front, open from the start: they
drive it as well, and cost nothing.

**The path** (:meth:`BridgedFrontProblem.solve`). A load ``g``, the energy release rate of the
straight crack without a bridge, moves the points where ``g G(s) > gamma``, ``G`` that of a unit
load. A soft machine raises its load until the part of the front that needs the least moves, and
keeps it while the front jumps to its next rest: a part of the front, an island, moves apart from
the others at its own need. An advance of any part raises ``G`` everywhere else: the front that a
load can stop does not depend on the way that led there, and the largest need is the ``toughness``.

The ``needed`` load of a stretch of the way is the energy spent there over that released by a unit
load, both known from the state of the crack: the balance holds whatever the steps, and at a peak
the ratio does not depend on the shape of the front to the first order. In a map that repeats, the
growth is steady once the bridges that break behind the front are as many as those that it leaves;
when they do not break, the resistance rises for ever. A map that does not repeat is crossed once:
too short for the bridges to break in it, it gives a toughness that would rise further.

**When a bridge breaks.** Its edge recedes where the energy release rate reaches its toughness, on
the side of the open crack first, which receives the most: some 40 % more than that of the front for
a round one. Bower & Ortiz break it at once, when the mean ``K`` along its edge reaches its
toughness: with their rule this front finds their curves again, to 2.5 %; with its own, loads that
are the same or lower, by up to 12 % in ``K``.

**Accuracy** (theory.md §444). A row of unbreakable discs of 13 pixels holds the front as the finite
perturbations of a front find it, to 1 %, and seven rows as Bower & Ortiz publish them, to 3 % in
``K``. Discs of 20 pixels at random give the toughness of finer pixels to 1 % on average, 3 % at
worst; those of 10 pixels, ten times as tough as the rest, 4 % too little on average, 9 % at worst.
Thin bands along the path hold too much: 3 % for 8 pixels, 6 % for 4. ``refine`` cuts the pixels.

**Limits.** One elastic solid (the phases differ by their toughness alone), wide against the length
of the bridged zone (:attr:`BridgedFront.zone`); a crack that stays in its plane; brittle bridges,
bonded to the rest: a ductile one that stretches, or one torn from the matrix, breaks by other laws.

Typical use::

    from morphogen.fracture import BridgedFrontProblem

    problem = BridgedFrontProblem.from_image(image, {0: 1.0, 1: 30.0}, normal="z", growth="x")
    front = problem.solve()
    front.toughness, front.steady         # the largest load, and whether it has stopped rising
    front.resistance()                    # its rise with the growth
    front.zone, front.share               # the zone behind the front that the bridges hold
    front.state()                         # the plane at the largest load: 0 broken, 2 a bridge
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
from numba import njit
from scipy import ndimage

from morphogen.fracture.front import CrackFrontProblem, SpecimenGrowth, _longer, body_kernel
from morphogen.kernels import half_plane
from morphogen.stopping import checkpoint

log = logging.getLogger("morphogen")

#: The advance of the point that needs the least at each step, in pixels
ADVANCE = 0.15
#: The advance of a point, in pixels, per unit of the relative excess of its energy release rate
#: (from some 3 on, the points of the front overshoot in turns)
_GAIN = 1.6
#: The longest advance of a point in a step, in pixels
_LONGEST = 0.5
#: Parts of the front away from one another move together when their needs differ by less
_APART = 0.02
#: The width of the averages along the front, in pixels (the standard deviation of a Gaussian)
_BLUR = 1.0
#: The distance from the last broken pixel to the front of the lattice, in pixels
_AHEAD = 0.25
#: The distances to the front are known up to this one, in pixels
_BAND = 3.0
#: The needs are averaged over stretches of the path that release the energy of so many pixels, or
#: those of a row if they are fewer: more smooth the peaks of one obstacle, less show the pixels
_AREA = 64.0
#: The rows of the window ahead of the front, at least, and those added at each move
_MARGIN, _CHUNK = 8, 32
#: The share of the growth that the voids beyond the window may take, and the rows kept ahead of the
#: front at most to hold it so
_FAR, _MOST = 0.02, 512
#: The relative precision of the tractions along the front
_TOLERANCE = 1e-3


# --- the lattice ---------------------------------------------------------------------------


def _root(count: int, power: float) -> np.ndarray:
    """The first terms of the series of ``(1 - x)^power``."""
    k = np.arange(1, count)
    return np.cumprod(np.r_[1.0, (k - 1 - power) / k])


class _Lattice:
    """The half-plane crack of a lattice of square pixels, open up to the last row of a window
    (``rows`` along the growth, ``points`` along a front that repeats).

    The operator is ``mu^2 = 4 sin^2(q_x / 2) b + 4 sin^2(q_z / 2)``, squared, with ``b = 1 - 2/3
    sin^2(q_z / 2)`` (the second differences on nine points, more isotropic than on five). For a
    wave along the front, ``mu^2 = b / r |1 - r exp(i q_x)|^2`` with ``r + 1 / r = 2 + 4 sin^2(q_z
    / 2) / b``, and its root is the product of two factors, one that looks forward and one that
    looks back. The compliance and the stiffness of the window are products of these factors, each
    cut to the window: they are the inverse of each other. Compiled, in single precision, enough
    for tractions known to a thousandth (:mod:`morphogen.kernels.half_plane`)."""

    def __init__(self, rows: int, points: int):
        self.rows, self.points = rows, points
        s = np.sin(np.pi * np.arange(points // 2 + 1) / points)[:, None] ** 2
        b = 1.0 - 2.0 / 3.0 * s
        c = 4.0 * s / b
        r = 1.0 + 0.5 * c - np.sqrt(c + 0.25 * c**2)
        powers, scale = r ** np.arange(rows), (r / b) ** 0.25
        self._soft, self._stiff = (
            np.pad(_root(rows, power) * powers * size, ((0, 0), (0, 3))).astype(np.float32)
            for power, size in ((-0.5, scale), (0.5, 1.0 / scale)))  # fmt: skip
        turn = 2.0 * np.pi * np.arange(points) / points
        # (the length of the filters, the angles along the front, the factors of their number)
        self._tables = ((powers > 1e-5).sum(axis=1), np.array([np.cos(turn), np.sin(turn)],
                        dtype=np.float32), half_plane.radices(points))  # fmt: skip
        # the opening of the crack at a unit energy release rate, row by row from its front
        self.opening = (math.sqrt(2.0) * _root(rows, -1.5)[::-1]).astype(np.float32)

    def _product(self, field, factor, back: bool) -> np.ndarray:
        field = np.ascontiguousarray(field.T, dtype=np.float32)
        out, waves = np.empty_like(field), len(factor)
        half_plane.product(field, out, factor, self._tables[0], back, *self._tables[1:],
                           np.empty((4, self.points, (self.rows + 1) // 2), dtype=np.float32),
                           np.zeros((2, waves, 2, self.rows + 6), dtype=np.float32))  # fmt: skip
        return out.T

    def compliance(self, tractions) -> np.ndarray:
        """What ``tractions`` that pull the faces together close of the opening of the crack."""
        return self._product(tractions, self._soft, False)

    def stiffness(self, opening) -> np.ndarray:
        """The tractions that close an ``opening`` of the window (the inverse)."""
        return self._product(opening, self._stiff, True)

    def tractions(self, share, drive, scale: float, most: int = 200) -> tuple[np.ndarray, float]:
        """The tractions ``t`` in the unbroken part of the pixels, broken by a ``share``, at a unit
        energy release rate, and the energy that they keep from being released: the crack, as its
        compliance tells it, is shorter by as much per unit of width than one that ends with the
        window. ``drive``: a first guess.

        A pixel broken by a share ``f`` is a spring ``f / (1 - f)`` in series with the lattice:
        ``G [(1 - f) t] + f t`` is the opening of the crack. The energy that it releases per unit
        of ``f`` is ``t^2 / 2``, and that of a front that breaks a row does not vary on the way.
        Conjugate gradients in the product weighted by ``1 - f``, preconditioned by the stiffness
        of the window and the spring; they stop when ``t`` changes by less than the tolerance times
        ``scale``. The energy is the value of the quadratic form that they maximise, of the second
        order in the error left."""
        return half_plane.tractions(share, drive, self.opening, self._soft, self._stiff,
                                    *self._tables, _TOLERANCE * scale, most)  # fmt: skip


# --- the front on the pixels ---------------------------------------------------------------


@njit(cache=True, nogil=True)
def _cut(phi, share, length, normal, holds):
    """Where the front, the zero of the distance ``phi`` (positive in the unbroken part), cuts
    the pixels: the ``share`` of each that is broken, that of a front :data:`_AHEAD` behind it; the
    ``length`` of front in it; the unit ``normal``, towards the unbroken part; and the unbroken
    pixels next to the front, that hold it (``holds``)."""
    nx, nz = phi.shape
    for i in range(nx):
        up, down = max(i - 1, 0), min(i + 1, nx - 1)
        for j in range(nz):
            v = phi[i, j]
            share[i, j], length[i, j], holds[i, j] = (1.0 if v < 0.0 else 0.0), 0.0, False
            if abs(v) >= _BAND:
                continue
            a, b = phi[up, j], phi[down, j]
            c, d = phi[i, j - 1 if j else nz - 1], phi[i, j + 1 if j + 1 < nz else 0]
            holds[i, j] = v > 0.0 and (a <= 0.0 or b <= 0.0 or c <= 0.0 or d <= 0.0)
            gx, gz = 0.5 * (b - a), 0.5 * (d - c)
            size = math.hypot(gx, gz)
            if size < 0.4:  # (a ridge between two fronts: the steeper side)
                gx = v - a if abs(v - a) > abs(b - v) else b - v
                gz = v - c if abs(v - c) > abs(d - v) else d - v
                size = math.hypot(gx, gz)
                if size < 1e-6:
                    gx, size = 1.0, 1.0
            gx, gz = gx / size, gz / size
            normal[i, j, 0], normal[i, j, 1] = gx, gz
            big, small = max(abs(gx), abs(gz)), min(abs(gx), abs(gz))
            high, low = 0.5 * (big + small), 0.5 * (big - small)
            t = -(v + _AHEAD / (big + small))  # (from the centre of the pixel, along the normal)
            if abs(t) > high + 1e-9:
                share[i, j] = 1.0 if t > 0.0 else 0.0
                continue
            if abs(t) <= low + 2e-9:
                part, length[i, j] = 0.5 + t / big, 1.0 / big
            else:
                corner = max(high - abs(t), 0.0)
                part, length[i, j] = corner**2 / (2.0 * big * small), corner / (big * small)
                part = part if t < 0.0 else 1.0 - part
            share[i, j] = min(max(part, 0.0), 0.999)


@njit(cache=True, nogil=True)
def _advance(phi, length, normal, holds, tractions, gamma, base, excess, held, tough, moves):
    """A step of the front: each pixel that holds it lets it come nearer, by the relative excess
    of the energy release rate over the toughness. The energy release rate is the average of ``t^2
    / 2`` along the front; the toughness, that of the pixel a quarter of a pixel ahead of the front.
    ``base``: the row of the map under the first one of the window.

    The parts of the front that the load moves, each of connected pixels, are apart from one
    another: those that need no more than the load ``held``, or than the least need (within
    :data:`_APART`), move, each under a load that exceeds by ``excess`` its own need. Fills the
    ``moves`` of the pixels, -1 where the front has passed, and returns the inverse of the least
    need."""
    nx, nz = phi.shape
    reach = math.ceil(3.0 * _BLUR)
    side = np.exp(-0.5 * (np.arange(-reach, reach + 1) / _BLUR) ** 2)
    top, count = 0.0, 0
    ratio = np.zeros((nx, nz))
    for i in range(nx):
        for j in range(nz):
            moves[i, j] = 0.0 if phi[i, j] > 0.0 else -1.0
            if not holds[i, j]:
                continue
            total = weight = 0.0
            for a in range(max(i - reach, 0), min(i + reach + 1, nx)):
                for k in range(-reach, reach + 1):
                    b = (j + k) % nz
                    if length[a, b] > 0.0:
                        w = side[a - i + reach] * side[k + reach] * length[a, b]
                        total += w * tractions[a, b] ** 2
                        weight += w
            back = _AHEAD - phi[i, j]
            a = round(i + back * normal[i, j, 0])
            b = round(j + back * normal[i, j, 1])
            tough[i, j] = gamma[(base + a) % gamma.shape[0], b % nz]
            if tough[i, j] == 0.0:  # (a void)
                tough[i, j] = gamma[(base + i) % gamma.shape[0], j]
            ratio[i, j] = 0.5 * total / weight / tough[i, j] if weight > 0.0 else 0.0
            top, count = max(top, ratio[i, j]), count + 1
    if top <= 0.0:
        return top
    limit = min(top / (1.0 + _APART), 1.0 / held if held > 0.0 else top)
    part = np.empty((count, 2), dtype=np.int64)
    for i in range(nx):
        for j in range(nz):
            if not ratio[i, j] > limit / (1.0 + excess):
                continue
            size, k, high = 1, 0, ratio[i, j]
            part[0, 0], part[0, 1] = i, j
            moves[i, j], ratio[i, j] = ratio[i, j], 0.0
            while k < size:
                for a in range(max(part[k, 0] - 1, 0), min(part[k, 0] + 2, nx)):
                    for d in (-1, 0, 1):
                        b = (part[k, 1] + d) % nz
                        if ratio[a, b] > limit / (1.0 + excess):
                            high = max(high, ratio[a, b])
                            moves[a, b], ratio[a, b] = ratio[a, b], 0.0
                            part[size, 0], part[size, 1] = a, b
                            size += 1
                k += 1
            load = max((1.0 + excess) / high, held) if high >= limit else 0.0
            gain = _GAIN * min((1.0 + excess) / (load * high), 1.0) if load > 0.0 else 0.0
            for k in range(size):
                a, b = part[k, 0], part[k, 1]
                moves[a, b] = min(max(gain * (load * moves[a, b] - 1.0), 0.0), _LONGEST)
                phi[a, b] -= moves[a, b]
    return top


@njit(cache=True, nogil=True)
def _spent(old, new, moves, tough, gamma, base) -> float:
    """The energy spent when the broken shares of the pixels go from ``old`` to ``new``: the
    toughness of each, but no more than that of the points of the front that moved next to it as
    long as it has not passed the centre of the pixel (a front held at the edge of a tough place
    overlaps its pixels a little, for nothing). A pixel behind the start of the map costs what these
    points do: it is broken from the start, but for what the front is set back."""
    nx, nz = old.shape
    out = 0.0
    for i in range(nx):
        for j in range(nz):
            broken = new[i, j] - old[i, j]
            if broken == 0.0:
                continue
            price = gamma[(base + i) % gamma.shape[0], j] if base + i >= 0 else math.inf
            if moves[i, j] >= 0.0 or base + i < 0:
                total = weight = 0.0
                for a in range(max(i - 1, 0), min(i + 2, nx)):
                    for k in (j - 1, j, j + 1):
                        if moves[a, k % nz] > 0.0:
                            total += moves[a, k % nz] * tough[a, k % nz]
                            weight += moves[a, k % nz]
                price = min(price, total / weight) if weight > 0.0 else 0.0
            out += price * broken
    return out


@njit(cache=True, nogil=True)
def _extend(phi, holds, end):
    """The distances to the front beyond the pixels that held it, from theirs (whose sign may
    have changed), by sweeps (``|grad phi| = 1``) up to :data:`_BAND`; none grows: the crack does
    not heal. ``end``: those of the row that follows the last one."""
    nx, nz = phi.shape
    near = np.zeros(nx, dtype=np.bool_)
    for i in range(nx):
        if (np.abs(phi[i]) < _BAND).any():
            near[max(i - 1, 0) : i + 2] = True
    out = np.empty_like(phi)
    for i in range(nx):
        for j in range(nz):
            v = phi[i, j]
            out[i, j] = v if holds[i, j] else _BAND if v > 0.0 else -_BAND
    for down in (True, False, True, False):
        for row in range(nx):
            i = row if down else nx - 1 - row
            if not near[i]:
                continue
            before, after = out[max(i - 1, 0)], out[i + 1] if i + 1 < nx else end
            for right in (True, False):
                for place in range(-3, nz + 3):
                    j = (place if right else nz - 1 - place) % nz
                    if holds[i, j]:
                        continue
                    s = 1.0 if phi[i, j] > 0.0 else -1.0
                    left, beyond = j - 1 if j else nz - 1, j + 1 if j + 1 < nz else 0
                    a = min(s * before[j], s * after[j])
                    b = min(s * out[i, left], s * out[i, beyond])
                    if min(a, b) >= _BAND:
                        continue
                    if abs(a - b) >= 1.0:
                        new = min(a, b) + 1.0
                    else:
                        new = 0.5 * (a + b + math.sqrt(2.0 - (a - b) ** 2))
                    if new < s * out[i, j]:
                        out[i, j] = s * new
    for i in range(nx):
        if near[i]:
            for j in range(nz):
                phi[i, j] = min(phi[i, j], out[i, j])


def _pieces(mask) -> np.ndarray:
    """The connected parts of a window that repeats along the front, numbered from 1."""
    labels, count = ndimage.label(mask)
    root = np.arange(count + 1)
    for a, b in {(a, b) for a, b in zip(labels[:, 0], labels[:, -1], strict=True) if a and b}:
        while root[a] != a:
            a = root[a]
        while root[b] != b:
            b = root[b]
        root[max(a, b)] = min(a, b)
    for k in range(count + 1):  # (a root comes before the parts that it holds)
        root[k] = root[root[k]]
    return root[labels]


# --- the results ---------------------------------------------------------------------------


@dataclass
class BridgedFront:
    """The path of a crack front that leaves bridges behind (:meth:`BridgedFrontProblem.solve`),
    by stretches that release the energy of 64 pixels at least (less in a map less wide: those of a
    row; the last one stops at the end of a map that does not repeat).

    Attributes
    ----------
    toughness
        The largest energy release rate that the front needs on its way: the toughness of the
        plane in a soft machine, once the growth is ``steady``.
    mean, variation
        The mean toughness of the plane and its coefficient of variation.
    position
        The mean position of the front at the end of each stretch. The bridges are behind it.
    needed
        The energy release rate that each stretch needs, the energy spent over that released by a
        unit load. It is that of the straight crack without a bridge under the same load, what a
        test that ignores the bridges measures.
    peaks
        The largest need of the parts of the way, as long as a stretch, that end in each of them.
    released
        The growth over each stretch of the length of the crack, as its compliance tells it.
    bridged, zones
        The area of the bridges behind the front at the end of each stretch, per unit of its width,
        and the length of the zone that they hold, from the last one to the mean position of the
        front.
    steady
        Whether the resistance has stopped rising: the front has crossed a period of the map
        without needing more, nor leaving more behind than it broke, and has spent the mean
        toughness on its way; in a map that does not repeat, whether its bridges hold no more than
        the last half of it at the end.
    periods, start
        The number of periods of the map crossed (1: a map that does not repeat), and the first
        stretch of the last one (0: the whole way), over which the crack grows by a period.
    stiff
        Whether the load follows the least one down after each peak (otherwise that of a soft
        machine, where only the peaks count).
    spacing, points
        The size of the pixels, and the number of those along the front.
    """

    toughness: float
    mean: float
    variation: float
    position: np.ndarray = field(repr=False)
    needed: np.ndarray = field(repr=False)
    peaks: np.ndarray = field(repr=False)
    released: np.ndarray = field(repr=False)
    bridged: np.ndarray = field(repr=False)
    zones: np.ndarray = field(repr=False)
    steady: bool
    periods: int
    start: int
    stiff: bool
    spacing: float
    points: int
    _held: tuple = field(repr=False, default=())
    _states: list = field(repr=False, default_factory=list)
    _period: float = field(repr=False, default=math.inf)

    @property
    def width(self) -> float:
        """The length of the front."""
        return self.points * self.spacing

    @property
    def critical(self) -> int:
        """The stretch that needs the most."""
        return int(np.argmax(self.peaks))

    def _mean(self, values: np.ndarray) -> float:
        """The mean over the last period: a closed cycle, to a part of its first stretch."""
        weights = self.released[self.start :].copy()
        weights[0] -= max(weights.sum() - self._period, 0.0)
        return float(values[self.start :] @ weights / weights.sum())

    @property
    def zone(self) -> float:
        """The length of the bridged zone, in the mean over the last period (0 without bridges)."""
        return self._mean(self.zones)

    @property
    def share(self) -> float:
        """The share of the area of the bridged zone that the bridges cover, over the last
        period."""
        zone = self.zone
        return self._mean(self.bridged) / zone if zone > 0 else 0.0

    @property
    def states(self) -> np.ndarray:
        """The mean positions of the front in the pictures kept (:meth:`state`)."""
        return np.array([position for position, *_ in self._states])

    def state(self, index: int | None = None) -> np.ndarray:
        """The plane in one of the pictures kept (:attr:`states`), or when the front is held at the
        largest load (default). Its rows go along the growth from the start of the path: 0 where
        the crack has passed, 1 ahead of the front, 2 in the bridges."""
        _, base, kinds = self._held if index is None else self._states[index]
        last = max(base + len(kinds) for _, base, kinds in (self._held, *self._states))
        out = np.ones((last, self.points), dtype=np.uint8)
        out[: max(base, 0)] = 0
        out[max(base, 0) : base + len(kinds)] = kinds[max(-base, 0) :]
        return out

    def resistance(self, points: int = 200) -> tuple[np.ndarray, np.ndarray]:
        """The resistance curve of a soft machine: ``points`` positions of the front at equal
        distances, and the largest energy release rate needed up to each."""
        x = np.linspace(self.position[0], self.position[-1], int(points))
        last = np.searchsorted(np.maximum.accumulate(self.position), x, side="right") - 1
        return x, np.maximum.accumulate(self.peaks)[np.maximum(last, 0)]

    def growth(self, stiffness: float = 0.0) -> SpecimenGrowth:
        """The growth in a specimen whose energy release rate falls by ``stiffness`` per unit of
        growth at a fixed load, as :meth:`~morphogen.fracture.front.CrackFront.growth` gives it:
        from rest to rest, the running maxima of ``g + G' a``, ``a`` the length that the compliance
        gives. A stiffness other than 0 needs a path solved with ``stiff=True``."""
        if not stiffness >= 0:
            raise ValueError("growth: a non-negative stiffness")
        if stiffness > 0 and not self.stiff:
            raise ValueError("growth: solve(stiff=True) for a specimen of some stiffness (the "
                             "load of this path is that of a soft machine)")  # fmt: skip
        g, step = self.needed, self.released
        spent = self._mean(g)
        a = np.cumsum(step) - step
        if math.isinf(stiffness):
            return SpecimenGrowth(math.inf, a, g.copy(), g.copy(), step.copy(), self.width, spent,
                                  0.0)  # fmt: skip
        load = np.maximum.accumulate(self.peaks + stiffness * a)
        rests = np.flatnonzero(np.r_[True, load[1:] > load[:-1]])
        ends = np.r_[rests[1:], len(g)]
        # (the load of the period before; none in a map crossed once)
        before = load[-1] - stiffness * self._period if self.start else 0.0
        supplied = self._mean(np.maximum(load, before) - stiffness * a)
        loss = max(1.0 - spent / supplied, 0.0) if supplied > 0 else 0.0
        return SpecimenGrowth(float(stiffness), a[rests], self.peaks[rests],
                              (load - stiffness * a)[ends - 1], np.add.reduceat(step, rests),
                              self.width, supplied, loss)  # fmt: skip

    def to_dict(self) -> dict:
        """The numbers of the result (without the path)."""
        return {
            "toughness": float(self.toughness),
            "mean": float(self.mean),
            "variation": float(self.variation),
            "width": float(self.width),
            "steady": bool(self.steady),
            "periods": int(self.periods),
            "zone": self.zone,
            "share": self.share,
        }


# --- the problem ---------------------------------------------------------------------------


class BridgedFrontProblem(CrackFrontProblem):
    """The front of a crack that crosses a plane, of any shape, and leaves bridges behind (see
    the module).

    ``toughness``, ``spacing``, ``growth``, ``periodic`` and ``edges`` as
    :class:`~morphogen.fracture.front.CrackFrontProblem` takes them, and :meth:`from_image` for the
    layers of the voxels of an image. The places of no toughness (voids) are open from the start.
    ``refine`` cuts each pixel into as many along each axis, for tough places of less than some ten
    pixels; pixels that are not square are cut into square ones. ``periods``: how many times the
    front crosses a map that repeats, at most, until its growth is steady (one shorter than the
    front is wide counts for as many copies as make it about as long)."""

    def __init__(self, toughness, *, spacing=1.0, growth: str = "x", periodic: bool = True,
                 edges: str = "periodic", kernel=body_kernel, refine: int = 1,
                 periods: int = 6):  # fmt: skip
        if kernel is not body_kernel:
            raise ValueError("BridgedFrontProblem: the front of a crack in a thick body, no other "
                             "kernel")  # fmt: skip
        if int(refine) != refine or refine < 1:
            raise ValueError(f"refine: a positive integer, got {refine!r}")
        if int(periods) != periods or periods < 2:
            raise ValueError(f"periods: an integer of 2 or more, got {periods!r}")
        gamma, size = np.asarray(toughness, dtype=float), np.asarray(spacing, dtype=float)
        if gamma.ndim == 2 and gamma.size and size.size in (1, 2) and np.all(size > 0):
            lengths = gamma.shape * size
            size = size.min() / int(refine)
            counts = np.maximum(np.rint(lengths / size), 1).astype(int)
            rows, points = (((np.arange(c) + 0.5) * n / c).astype(int)
                            for c, n in zip(counts, gamma.shape, strict=True))  # fmt: skip
            gamma = gamma[np.ix_(rows, points)]
        super().__init__(gamma, spacing=size, growth=growth, periodic=periodic, edges=edges)
        self.refine, self.periods = int(refine), int(periods)

    def solve(self, *, step: float | None = None, stiff: bool = False,
              states: int = 8) -> BridgedFront:  # fmt: skip
        """The path of a front, straight at first, under a load that rises slowly: through the map
        once, or when it repeats until the growth is steady or the front has crossed it ``periods``
        times (a warning tells when it is not :attr:`~BridgedFront.steady` at the end). ``step``:
        the advance of the point that needs the least at each step, in pixels (default
        :data:`ADVANCE`). ``stiff``: whether the load follows the least one down after each peak,
        for the specimens of some stiffness (:meth:`BridgedFront.growth`; two or three times slower,
        for the same toughness). ``states``: the pictures of the plane kept for each period, besides
        that of the largest load. The time goes as the area of the map times that of the bridged
        zone: some seconds for 64 x 64 pixels, twenty for 128 x 128, a minute or two for 256 x 256;
        ten times as much for a noise at the scale of the pixels, each an obstacle of its own, and
        five to ten times for a prime number of pixels along the front (257 rather than 256)."""
        front = self._solve(step, stiff, states)
        self._warn(front.steady)
        return front

    def _solve(self, step, stiff, states: int) -> BridgedFront:
        step = ADVANCE if step is None else float(step)
        if not 0.0 < step <= _LONGEST:
            raise ValueError(f"step: a share of a pixel, {_LONGEST:g} at most")
        if np.ptp(self.toughness) > 1e-12 * self.mean:
            return _Path(self, step / _GAIN, bool(stiff), max(int(states), 1)).run()
        (rows, points), size = self.shape, self.spacing[0]  # (a uniform plane)
        length, gamma = np.array([rows * size]), np.array([self.mean])
        end = (rows * size, rows, np.ones((1, points), dtype=np.uint8))
        return BridgedFront(self.mean, self.mean, self.variation, length, gamma, gamma, length,
                            np.zeros(1), np.zeros(1), True, 1, 0, bool(stiff), size, points, end,
                            [end])  # fmt: skip

    def _warn(self, steady: bool) -> None:
        if not steady:
            log.warning("crack front: the bridges left behind are still more than those that break "
                        "at the end of the path: the resistance would rise further, the toughness "
                        "is that reached so far (%s)", _longer(self.periodic))  # fmt: skip

    def peak(self, *, step: float | None = None) -> float:
        """The ``toughness`` of :meth:`solve`."""
        return self.solve(step=step, states=1).toughness

    def measured(self, stiffness, *, step: float | None = None) -> np.ndarray:
        """The toughness that specimens of each ``stiffness`` measure (the ``toughness`` of
        :meth:`BridgedFront.growth`; that of :meth:`solve` for a stiffness of zero)."""
        values, steady, _ = self._measured(stiffness, step)
        self._warn(steady)
        return values

    def _measured(self, stiffness, step) -> tuple[np.ndarray, bool, float]:
        given = np.atleast_1d(np.asarray(stiffness, dtype=float))
        if given.ndim != 1 or not np.all(given >= 0):
            raise ValueError("measured: non-negative stiffnesses")
        # (a soft machine by its own path: the same toughness whatever the others asked for)
        soft = None if given.size and given.all() else self._solve(step, False, 1)
        stiff = self._solve(step, True, 1) if given.any() else None
        values = [stiff.growth(s).toughness if s > 0 else soft.toughness for s in given]
        fronts = [front for front in (soft, stiff) if front is not None]
        return np.array(values), all(front.steady for front in fronts), fronts[0].zone

    def strips(self, count: int) -> list[CrackFrontProblem]:
        """The plane cut across the front into ``count`` specimens of the same width, whose fronts
        meet their free faces at a right angle."""
        n, count = self.shape[1], int(count)
        if not 1 <= count <= n:
            raise ValueError(f"strips: from 1 to {n} specimens, the pixels along the front, got "
                             f"{count}")  # fmt: skip
        width, strips = n // count, []
        for j in range(count):
            part = self.toughness[:, j * width : (j + 1) * width]
            strips.append(BridgedFrontProblem(part, spacing=self.spacing, periodic=self.periodic,
                                              edges="mirror", periods=self.periods))  # fmt: skip
            strips[-1].growth = self.growth
        return strips

    def drive(self, *args, **options):
        """The growth in time is that of :class:`~morphogen.fracture.front.CrackFrontProblem`."""
        raise ValueError("drive: a front that leaves bridges behind goes from rest to rest; the "
                         "growth in time is that of CrackFrontProblem")  # fmt: skip


class _Path:
    """The way of a front through a map: the window that goes with it, and what it records."""

    def __init__(self, problem: BridgedFrontProblem, excess: float, stiff: bool, states: int):
        gamma = problem.toughness
        self.problem, self.excess, self.stiff, self.states = problem, excess, stiff, states
        self.length = rows = gamma.shape[0]  # (that of a period, in pixels)
        if problem.periodic:  # (a front takes its shape over a growth as long as it is wide)
            self.length *= max(round(gamma.shape[1] / rows), 1)
        else:  # (beyond the end of the map, its mirror image: the front goes on)
            gamma = np.concatenate([gamma, gamma[::-1]])
        if problem.edges == "mirror":
            gamma = np.concatenate([gamma, gamma[:, ::-1]], axis=1)
        self.void, self.points = gamma <= 0.0, gamma.shape[1]
        self.voids = bool(self.void.any())
        self.least = float(gamma[~self.void].min())
        self.gamma = np.ascontiguousarray(np.where(self.void, 0.0, gamma))
        self.lattices: dict[int, _Lattice] = {}
        self.margin, self.far = _MARGIN, 0.0
        if self.voids:
            self._voids()
        self._start(math.ceil(self.margin / _CHUNK + 1) * _CHUNK)

    # -- the window --

    def _start(self, ahead: int) -> None:
        """A straight front at the start of the map, with ``ahead`` rows of the window beyond."""
        self.base = -_CHUNK  # (the row of the map under the first one of the window)
        phi = np.clip(self.base + 0.5 + np.arange(_CHUNK + ahead), -_BAND, _BAND)
        self.phi = np.repeat(phi[:, None], self.points, axis=1)
        self.drive = np.zeros(self.phi.shape, dtype=np.float32)
        self._open(_CHUNK)
        self._size()

    def _voids(self) -> None:
        """The voids of the map, cracks that wait ahead of the front: the distances to them, the
        solid nearest to each of their pixels, and how far ahead the window has to go. The voids
        beyond its end are closed: they would open by a share ``far`` of the growth of the front,
        what those of some periods more open, over their length. The rest drives the front: the
        loads that it needs in the window are as much too high."""
        rows, points = self.void.shape
        solid = ~np.pad(self.void, ((8, 8), (0, 0)), mode="wrap")
        self.ahead = np.zeros(self.void.shape)
        for side, sign in ((solid, 1.0), (~solid, -1.0)):
            across = ~np.roll(side, 1, axis=1) | ~np.roll(side, -1, axis=1)
            along = ~np.roll(side, 1, axis=0) | ~np.roll(side, -1, axis=0)
            edge = side & (across | along)
            phi = np.where(side, _BAND, -_BAND)
            phi[edge] = np.where(across & along, math.sqrt(0.125), 0.5)[edge]
            for _ in range(math.ceil(_BAND)):
                _extend(phi, edge, phi[-1])
            self.ahead += np.where(side, sign * phi, 0.0)[8:-8]
        around = np.pad(self.void, ((rows, rows), (points, points)), mode="wrap")
        i, j = ndimage.distance_transform_edt(around, return_distances=False, return_indices=True)[
            :, rows : 2 * rows, points : 2 * points
        ]
        self.nearest = i - rows - np.arange(rows)[:, None], j % points
        empty = np.flatnonzero(~np.tile(self.void.all(axis=1), 2))  # (rows with some solid)
        self.margin += int(np.diff(empty).max(initial=1)) - 1
        more = math.ceil(1.5 * _CHUNK / rows) * rows
        while True:
            lengths = []
            for ahead in (self.margin, self.margin + more):
                self._start(ahead)
                lengths.append(self._length(0.1))
            self.far = (lengths[1] - lengths[0]) / (more * points)
            if self.far <= _FAR or 2 * self.margin > _MOST:
                break
            self.margin *= 2

    def _length(self, scale: float) -> float:
        """The area of the crack that the compliance tells (theory.md §444): the ``drive`` of the
        front follows."""
        self.drive, stored = self.lattice.tractions(self.share, self.drive, scale)
        return self.points * (self.base + len(self.phi)) - stored

    def _open(self, first: int) -> None:
        """Opens the voids of the rows of the window from ``first`` on."""
        self.end = np.full(self.points, _BAND)  # (the distances to the front in the next row)
        if self.voids:
            index = (self.base + np.arange(first, len(self.phi) + 1)) % len(self.ahead)
            np.minimum(self.phi[first:], self.ahead[index[:-1]], out=self.phi[first:])
            self.end = self.ahead[index[-1]].copy()

    def _size(self) -> None:
        """What goes with the size of the window."""
        rows, points = shape = self.phi.shape
        if rows not in self.lattices:
            self.lattices[rows] = _Lattice(rows, points)
        self.lattice = self.lattices[rows]
        self.share, self.new, self.cut = np.zeros(shape), np.zeros(shape), np.zeros(shape)
        self.tough, self.moves = np.ones(shape), np.zeros(shape)
        self.normal, self.holds = np.zeros((*shape, 2)), np.zeros(shape, dtype=np.bool_)
        _cut(self.phi, self.share, self.cut, self.normal, self.holds)

    def _follow(self) -> bool:
        """Moves the window when the front comes near its last row: from the last bridge to some
        rows ahead. Whether it has moved."""
        rows, points = self.phi.shape
        broken = self.phi <= 0
        if self.voids:
            broken &= ~self.void[(self.base + np.arange(rows)) % len(self.void)]
        front = np.flatnonzero(broken.any(axis=1)).max(initial=-self.base - 1)
        self.front = self.base + front  # (the last row of the map that it has reached)
        if front < rows - self.margin:
            return False
        last = max(np.flatnonzero((self.phi > -_BAND).any(axis=1))[0] - 2, 0)
        end = front + 1 + self.margin + _CHUNK
        size = max(math.ceil((end - last) / _CHUNK), 2) * _CHUNK
        first = end - size  # (the row of this window under the first one of the next)
        phi, drive = np.full((size, points), _BAND), np.zeros((size, points), dtype=np.float32)
        phi[: max(-first, 0)] = -_BAND
        kept = slice(max(-first, 0), rows - first)
        phi[kept], drive[kept] = self.phi[max(first, 0) :], self.drive[max(first, 0) :]
        self.phi, self.drive, self.base = phi, drive, self.base + first
        self._open(rows - first)
        self._size()
        return True

    def _crossed(self) -> bool:
        """Whether the front has passed the end of a map that does not repeat."""
        return self.front >= self.length and self._picture(self.phi, self.base)[0] >= self.length

    def _picture(self, phi, base: int) -> tuple:
        """The mean position of the front that the distances ``phi`` tell, the row ``base`` under
        the first one of their window, and what is there: 0 the crack, 1 the solid ahead (with its
        voids), 2 the bridges. The voids are where the solid nearest to them is: the front goes
        through them as well."""
        solid = held = phi > 0
        if self.voids:
            rows = np.arange(len(solid))
            index = (base + rows) % len(self.void)
            i, j = rows[:, None] + self.nearest[0][index], self.nearest[1][index]
            held = np.where(i < len(rows), solid[np.clip(i, 0, len(rows) - 1), j], True)
        parts, crack = _pieces(held), _pieces(~held)
        bridges = held & ~np.isin(parts, np.unique(parts[-1]))
        kinds = np.where(bridges, np.where(solid, np.uint8(2), np.uint8(0)), np.uint8(1))
        kinds[(crack > 0) & (crack == crack[0, 0])] = 0
        return base + (kinds != 1).sum() / self.points, base, kinds

    # -- the way --

    def _step(self, held: float) -> tuple[float, float]:
        """An advance of the front under a load ``held``, or the least that moves it: the need of
        the point that needs the least, and the energy spent."""
        top = _advance(self.phi, self.cut, self.normal, self.holds, self.drive, self.gamma,
                       self.base, self.excess, held, self.tough, self.moves)  # fmt: skip
        if not top > 0.0:
            raise RuntimeError("the crack front: no point of it can advance")
        _extend(self.phi, self.holds, self.end)
        _cut(self.phi, self.new, self.cut, self.normal, self.holds)
        spent = _spent(self.share, self.new, self.moves, self.tough, self.gamma, self.base)
        self.share, self.new = self.new, self.share
        return 1.0 / top, spent

    def run(self) -> BridgedFront:
        problem, h, points = self.problem, self.problem.spacing[0], self.points
        path, pictures, area = [], [], min(_AREA, points)
        # (the fronts that need the most in this stretch, in the last one, near the largest load)
        rest = before = best = (0.0, self.phi, self.base)
        steps, first, last, spent = [], 0, 0, 0.0  # (the energies released and spent so far)
        beyond = 0.0  # (that of the voids at their entry in the window)
        least, highest, peak = self.least, 0.0, 0.0
        # (at each period: the position, the largest need, the bridges, the energy)
        wanted, marks, steady = 0.0, [(0.0, 0.0, 0.0, 0.0)], False
        once = not problem.periodic
        while True:
            checkpoint()
            scale = math.sqrt(2.0 * self.least / least)
            length = self._length(scale)
            if self._follow():
                beyond -= length
                length = self._length(scale)
                beyond += length
            released = (length - beyond) / (1.0 - self.far)
            steps.append((released, spent))
            while first + 1 < len(steps) and released - steps[first + 1][0] >= area:
                first += 1
            if released - steps[first][0] >= area:
                peak = max(peak, (spent - steps[first][1]) / (released - steps[first][0]))
            grown = released - steps[last][0]
            # (a map that does not repeat ends where the front leaves it, on the way as well)
            if grown >= area or (once and path and grown > 0.0 and self._crossed()):
                picture = self._picture(self.phi, self.base)
                position, held = picture[0], picture[2] == 2
                bridged = held.sum() / points
                zone = position - self.base - np.argmax(held.any(axis=1)) if bridged else 0.0
                need = (spent - steps[last][1]) / grown
                path.append((position, need, peak, grown / points, bridged, zone))
                if peak > highest:
                    best = max(rest, before, key=lambda state: state[0])
                last, highest, peak = len(steps) - 1, max(highest, peak), 0.0
                rest, before = (0.0, self.phi, self.base), rest
                if position >= wanted:
                    pictures.append(picture)
                    wanted = max(wanted, position) + self.length / self.states
                more = position - marks[-1][0]
                if more >= self.length:  # (one period more)
                    rises = highest > 1.005 * marks[-1][1]
                    left = bridged > max(mark[2] for mark in marks) + 0.005 * self.length
                    spares = spent - marks[-1][3] < 0.9 * problem.mean * more * points
                    marks.append((position, highest, bridged, spent))
                    steady = len(marks) > 2 and not (rises or left or spares)
                    if once:  # (bridges have broken, and the front has gone on as far as they hold)
                        steady = bool(2.0 * zone <= position)
                    if once or steady or position >= problem.periods * self.length:
                        pictures.append(picture)
                        break
            phi = self.phi.copy()
            least, cost = self._step(0.0 if self.stiff else max(highest, peak))
            spent += cost
            if least > rest[0]:
                rest = (least, phi, self.base)
            if len(steps) - last > 200.0 * area / self.excess:
                raise RuntimeError("the crack front: it does not advance any more")
        half = points // 2 if problem.edges == "mirror" else points
        held, *pictures = ((x * h, base, kinds[:, :half]) for x, base, kinds in
                           (self._picture(*best[1:]), *pictures))  # fmt: skip
        position, needed, peaks, grown, bridged, zones = np.array(path).T
        periods, start, period = 1, 0, math.inf
        if not once:  # (the last period: the last stretches over which the crack grows as much)
            periods, period = int(position[-1]) // problem.shape[0], self.length * h
            start = int(np.searchsorted(-np.cumsum(grown[::-1] * h)[::-1], -period, "right")) - 1
        return BridgedFront(
            float(highest), problem.mean, problem.variation, position * h, needed, peaks, grown * h,
            bridged * h, zones * h, steady, periods, max(start, 0), self.stiff, h, problem.shape[1],
            held, pictures, period,
        )  # fmt: skip
