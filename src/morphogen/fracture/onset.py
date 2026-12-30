"""The onset of a crack at a stress raiser: the coupled criterion of strength and energy.

A brittle body breaks from its notches, its holes and the corners of its cells, and neither of
the two usual criteria tells at which load. The stress at the root of a corner is infinite, so
that the strength alone gives a load of zero; the energy that an infinitely short crack releases
is zero, so that the energy alone gives an infinite load. The crack that appears has a length of
its own, ``l``, at once, and must meet both conditions (Leguillon 2002):

* *strength*: over the whole of its length, the normal stress before it appeared was the
  strength at least, ``s(x) >= strength`` for ``x <= l`` (``stress="point"``), or was so on
  average (``stress="mean"``, Cornetti, Pugno, Carpinteri & Taylor 2006);
* *energy*: its appearance releases what its surface costs, ``W(0) - W(l) >= toughness l``.

The first gives a load that increases with ``l``, the second one that decreases at first: the
least load that satisfies both, over the lengths, is that of the onset, and its length is a
result, of the order of ``E' toughness / strength^2``, not a parameter. The two statements of the
condition on the stress are some 15 % apart at most at a notch or a hole; the first is the closer
to the tests of V-notches, the second to those of plates with a hole. The first was written for a
stress that decreases away from a notch. Where a crack runs through several pores it asks for the
strength in the shadow of each one too, and its load has no limit when the pores are fine; that of
the second tends to the strength over the section that is left.

A corner so sharp that it is a crack needs the toughness only, a flat edge the strength only; a
hole much larger than that length breaks when the stress at its edge reaches the strength, one much
smaller does not weaken the body: the criterion holds from one end to the other without any more
parameter, and tells the size effect.

**Paths** (:class:`CrackPath`): what the criterion needs to know of the elastic body along the
line where the crack appears, for a unit load: the normal stress, and the energy released by
cracks of increasing lengths. Three sources:

* :func:`notch_path`, :func:`notch_onset`: the crack at the root of a sharp V-notch, on its
  bisector. In the field ``s = k x^(lambda - 1)`` ahead of the root (Williams 1952), the stress
  intensity factor of the crack is ``K = psi k l^(lambda - 1/2)``, ``psi`` a function of the
  opening alone, exact (:func:`notch_factor`): the critical ``k`` and the length follow in
  closed form;
* :func:`hole_path`: one or two cracks at the edge of a circular hole in a wide plate under a
  biaxial load, exact too (the integral equation of their dislocations near a free hole);
* :func:`~morphogen.fracture.onset_body.body_path`: any body meshed in its plane, a specimen or
  the periodic cell of a porous structure, of one solid phase or of several, by finite elements
  (:mod:`morphogen.fracture.onset_search` looks for the first crack of a cell).

After its onset a crack goes on at the same load if the energy that it then releases exceeds the
toughness (:attr:`Onset.excess`; ``2 lambda`` at a notch, always), and stops where it no longer
does (:attr:`Onset.arrest`): the highest load of the growth along the path is
:attr:`Onset.peak`.

What is not described: the cracks of the plane are through the thickness, straight, and their
lips free (:attr:`Onset.closed` tells when they would press against each other); a corner of a
solid in space, whose crack has a front of its own to choose, is not of the plane. The root of a
real notch is not sharp: once its radius is as large as the length of the crack, the load is 6 to
17 % above that of a sharp one (theory.md §439), and the root has to be meshed.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy import integrate, interpolate

from morphogen.fracture.bending import notch_exponent

#: How the stress over the length of the crack is compared with the strength, at every point of
#: it or by its mean
STRESSES = ("point", "mean")


# --- the criterion ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Onset:
    """The crack that appears: ``load``, the factor of the unit load of the path; ``length``, that
    of the crack at its onset (of each of them, when several appear together); ``strength_load``
    and ``energy_load``, the least loads that each condition alone allows, over the cracks of the
    path from the shortest one on (the strength: zero at a sharp corner; the energy: zero where a
    crack cuts the body in two); ``excess``, the energy release rate just after the onset over the
    toughness (infinite if the crack has reached a pore); ``arrest``, the length at which the crack
    stops at this load (at the next pore if nothing stops it before; infinite if the path ends in
    the material); ``peak``, the highest load of the growth up to that pore; ``resolved``, False
    when the length is beyond the path or below its first point; ``closed``, whether the lips would
    press against each other somewhere."""

    load: float
    length: float
    strength_load: float
    energy_load: float
    excess: float
    arrest: float
    peak: float
    resolved: bool = True
    closed: bool = False

    @property
    def ruled_by(self) -> str:
        """``"strength"`` where the load is the least that the strength alone allows, to 5 %,
        ``"energy"`` where it is the least that the energy allows, ``"both"`` in between."""
        if self.load <= 1.05 * self.strength_load:
            return "strength"
        return "energy" if self.load <= 1.05 * self.energy_load else "both"

    def to_dict(self) -> dict:
        names = ("load", "length", "strength_load", "energy_load", "excess", "arrest", "peak")
        out = {name: float(getattr(self, name)) for name in names}
        return {**out, "resolved": self.resolved, "closed": self.closed, "ruled_by": self.ruled_by}


@dataclass(eq=False)
class CrackPath:
    """The line along which a crack appears, in a body under a unit load: for cracks of increasing
    ``length`` (``n``), the energy ``released`` (by unit thickness; infinite once the crack cuts the
    body in two under a given stress), the ``crossed`` length of each of the ``phases`` (``n x
    paths x phases``: several cracks may appear together, of the same length), the ``least`` normal
    stress over it (``n x phases``) and its integral, ``pull`` (``n x paths``), before the crack
    appears. ``root``: the normal stress at the start of the path (infinite at a sharp corner),
    ``first``: the place among the ``phases`` of that where it starts. :attr:`x` and
    :attr:`stress`: that along the path; ``pores``: the lengths at which it meets a pore or the end
    of the body; ``by_force``: whether its unit load is made of forces, not of stresses or strains.
    A path goes on beyond the pores that it meets: a crack of a length has broken all the ligaments
    on its way. Where it follows an interface, its phase is the pair of those that it separates
    (``(0, 1)``), as weak and as brittle as the weaker of the two unless given its own numbers, by
    this pair in any order or by its name (``"0-1"``).

    :meth:`onset` applies the criterion, for any strength and toughness; :meth:`scaled` is the
    path of a geometrically similar body under the same unit load, so that one path tells the whole
    size effect (:meth:`size_effect`)."""

    length: np.ndarray
    released: np.ndarray
    crossed: np.ndarray
    least: np.ndarray
    pull: np.ndarray
    root: float
    phases: tuple = (0,)
    modulus: float = math.nan
    x: np.ndarray | None = None
    stress: np.ndarray | None = None
    start: tuple | None = None
    direction: tuple | None = None
    openings: np.ndarray | None = None
    pores: tuple = ()
    first: int = 0
    by_force: bool = False

    def _by_phase(self, value, name: str) -> np.ndarray:
        """A strength or a toughness, a number or a map of the phases, for each phase."""
        return _by_phase(value, self.phases, name)

    def loads(self, strength, toughness, *, stress: str = "point"):
        """The least load of each condition for the cracks of each :attr:`length`: that at which
        the stress over it is the strength (``stress``: at every point, or by its mean), that at
        which its appearance releases its toughness."""
        if stress not in STRESSES:
            raise ValueError(f"stress: one of {STRESSES}, got {stress!r}")
        limit, cost = self._by_phase(strength, "strength"), self._by_phase(toughness, "toughness")
        with np.errstate(divide="ignore", invalid="ignore"):
            if stress == "point":
                by_strength = np.where(self.least > 0, limit / self.least, np.inf).max(axis=1)
            else:
                held = self.crossed @ limit
                by_strength = np.where(self.pull > 0, held / self.pull, np.inf).max(axis=1)
            spent = (self.crossed @ cost).sum(axis=1)
            by_energy = np.where(self.released > 0, np.sqrt(spent / self.released), np.inf)
        return by_strength, by_energy

    def onset(self, strength, toughness, *, stress: str = "point") -> Onset:
        """The least load under which a crack of some length satisfies both conditions
        (:class:`Onset`). ``strength`` (a stress) and ``toughness`` (an energy by unit area: a
        stress times a length, in the units of the path) are numbers, or maps of the phases that
        the path crosses."""
        by_strength, by_energy = self.loads(strength, toughness, stress=stress)
        x = np.log(self.length)
        high = np.maximum(by_strength, by_energy)
        k = int(np.argmin(high))
        load, at = float(high[k]), float(x[k])
        with np.errstate(divide="ignore", invalid="ignore"):
            gap = np.log(by_strength) - np.log(by_energy)
        turn = np.flatnonzero((gap[:-1] < 0) & (gap[1:] >= 0) | (gap[:-1] >= 0) & (gap[1:] < 0))
        for i in turn:  # both conditions met in between, on straight lines in the logarithms
            if not (np.isfinite(gap[i]) and np.isfinite(gap[i + 1])):
                continue
            share = gap[i] / (gap[i] - gap[i + 1])
            ends = np.log(by_energy[i : i + 2])
            value = math.exp(ends[0] + share * (ends[1] - ends[0]))
            if value <= load * (1 + 1e-9):
                load, at = value, float(x[i] + share * (x[i + 1] - x[i]))
        rate, whole = self._rates(toughness), np.isfinite(self.released)
        with np.errstate(divide="ignore"):
            growth = np.where(rate > 0, 1.0 / np.sqrt(np.maximum(rate, 1e-300)), np.inf)
        length = math.exp(at)
        end = next((v for v in self.pores if v >= length * (1 - 1e-9)), math.inf)
        parted = self.length[~whole].min(initial=math.inf)  # (the body cut in two)
        broken = min(end, parted) <= length * (1 + 1e-9)  # (nothing left before the pore)
        excess = math.inf if broken else load**2 * float(np.interp(at, x[whole], rate[whole]))
        ahead = (self.length > length) & (self.length < end * (1 - 1e-9))
        holds = np.flatnonzero(ahead & (growth > load * (1 + 1e-9)))
        arrest = float(self.length[holds[0]]) if len(holds) else end
        if excess < 1 - 1e-6:
            arrest = length
        ahead[-1] = False  # (one-sided there)
        peak = float(max(load, growth[ahead].max(initial=0.0)))
        lowest = float(by_strength.min())
        if self.crossed.shape[1] == 1 and self.root > 0:  # (that of a crack of no length)
            limit = self._by_phase(strength, "strength")[self.first]
            lowest = min(lowest, float(limit) / self.root)
        resolved = math.isfinite(load) and x[0] < at and (at < x[-1] or broken)
        return Onset(load, length, lowest, float(by_energy.min()), excess, arrest, peak,
                     bool(resolved), self._presses(length))  # fmt: skip

    def _rates(self, toughness) -> np.ndarray:
        """The energy release rate of the cracks of each length under the unit load, over the
        toughness where their tips are (infinite once the body is cut in two)."""
        whole = np.isfinite(self.released)
        released = self.released[whole]
        spent = (self.crossed[whole] @ self._by_phase(toughness, "toughness")).sum(axis=1)
        out = np.full(len(whole), np.inf)
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = 1.0 if len(spent) < 3 else np.gradient(np.log(np.maximum(released, 1e-300)),
                                                           np.log(spent))  # fmt: skip
        out[whole] = slope * released / np.maximum(spent, 1e-300)
        return out

    def _presses(self, length: float) -> bool:
        if self.openings is None:
            return False
        k = min(int(np.searchsorted(self.length, length)), len(self.length) - 1)
        opening = self.openings[k]
        return bool(np.nanmin(opening) < -0.02 * np.nanmax(np.abs(opening)))

    def scaled(self, factor: float) -> CrackPath:
        """The path of the same body ``factor`` times as large under the same unit load: the same
        stresses, or the same forces (by unit thickness), which make stresses ``factor`` times as
        small."""
        c = float(factor)
        if not (math.isfinite(c) and c > 0):
            raise ValueError("factor: a positive number")
        s = 1 / c if self.by_force else 1.0  # (what becomes of the stresses)
        return replace(self, length=c * self.length, released=(c * s) ** 2 * self.released,
                       crossed=c * self.crossed, least=s * self.least, pull=c * s * self.pull,
                       root=s * self.root, x=None if self.x is None else c * self.x,
                       stress=None if self.stress is None else s * self.stress,
                       start=None if self.start is None else tuple(c * v for v in self.start),
                       openings=None if self.openings is None else c * s * self.openings,
                       pores=tuple(c * v for v in self.pores))  # fmt: skip

    def size_effect(self, factors, strength, toughness, *, stress: str = "point") -> list[Onset]:
        """The onsets in the bodies ``factors`` times as large as that of the path, under the same
        unit load (:meth:`scaled`)."""
        return [self.scaled(c).onset(strength, toughness, stress=stress)
                for c in np.atleast_1d(np.asarray(factors, dtype=float))]  # fmt: skip


def _single(length, released, least, pull, root, modulus, stress=None) -> CrackPath:
    """The path of one phase, of one crack or of several alike (``released``: by each)."""
    crossed, least, pull = length[:, None, None], least[:, None], pull[:, None]
    return CrackPath(length, released, crossed, least, pull, root, modulus=modulus, x=length,
                     stress=stress)  # fmt: skip


def _phase_map(value: Mapping, name: str) -> dict:
    """A strength or a toughness by phase, its keys the phases and the sorted pairs of those that
    the interfaces separate, given as ``(1, 0)`` or ``"0-1"``."""
    out: dict = {}
    for key, number in value.items():
        parts = key.split("-") if isinstance(key, str) else key
        try:
            phases = tuple(sorted(int(p) for p in np.atleast_1d(parts)))
        except (TypeError, ValueError):
            phases = ()
        if len(phases) not in (1, 2) or len(set(phases)) < len(phases):
            raise ValueError(f"{name}: the phases, and the pairs of those that an interface "
                             f"separates ('0-1'), got {key!r}")  # fmt: skip
        phases = phases if len(phases) == 2 else phases[0]
        if phases in out:
            raise ValueError(f"{name}: {key!r} is given twice")
        out[phases] = float(number)
    return out


def _by_phase(value, phases, name: str) -> np.ndarray:
    """A strength or a toughness, a number or a map of the phases, for each of the ``phases`` that a
    path crosses, or of the pairs of them whose interface it follows: those of the weaker of the two
    unless the interface has its own."""
    if isinstance(value, Mapping):
        value = _phase_map(value, name)
        sides = [(p,) if p in value or not isinstance(p, tuple) else p for p in phases]
        missing = sorted({p for pair in sides for p in pair if p not in value})
        if missing:
            raise ValueError(f"{name}: none for phase(s) {missing}, which the path crosses")
        value = [min(value[p] for p in pair) for pair in sides]
    out = np.broadcast_to(np.asarray(value, dtype=float), (len(phases),))
    if not np.all((out > 0) & np.isfinite(out)):
        raise ValueError(f"{name}: positive numbers")
    return out


def _positive(**values) -> None:
    for name, value in values.items():
        if not (math.isfinite(float(value)) and float(value) > 0):
            raise ValueError(f"{name}: a positive number, got {value!r}")


# --- the sharp notch ----------------------------------------------------------------------------


@lru_cache(maxsize=512)
def notch_factor(opening: float) -> float:
    """``psi``: the stress intensity factor ``K = psi k l^(lambda - 1/2)`` of a crack of length
    ``l`` on the bisector of a sharp V-notch of the angle ``opening`` (degrees), in the field whose
    normal stress ahead of the root is ``k x^(lambda - 1)`` (``lambda``:
    :func:`~morphogen.fracture.bending.notch_exponent`).

    The two wedges of angle ``a = pi - opening / 2`` on both sides of the bisector, free but for
    the normal traction ``x^(s - 1)`` on ``x < l``, make a Wiener-Hopf problem in the Mellin
    transforms along the bisector, of which the exact solution is::

        psi = sqrt(2) Gamma(s) / (Gamma(s + 1/2) M(s)),    s = lambda,
        log M(s) = s / pi int_0^inf log m(t) / (s^2 + t^2) dt,
        m(t) = 2 (sinh^2 a t - t^2 sin^2 a) / ((sinh 2 a t + t sin 2 a) tanh pi t).

    ``sqrt(2 pi)`` for a crack (``m = 1``), ``1.1215 sqrt(pi)`` for a straight edge (180 degrees:
    the constant of Koiter)."""
    a, s = math.pi - math.radians(float(opening)) / 2, notch_exponent(opening)

    def kernel(t):
        if a * t > 30:
            m = 1 / math.tanh(math.pi * t)
        elif t < 1e-4:
            m = 2 * (a * a - math.sin(a) ** 2) / (math.pi * (2 * a + math.sin(2 * a)))
        else:
            top = 2 * (math.sinh(a * t) ** 2 - (t * math.sin(a)) ** 2)
            m = top / ((math.sinh(2 * a * t) + t * math.sin(2 * a)) * math.tanh(math.pi * t))
        return math.log(m) / (s * s + t * t)

    parts = ((0.0, 0.5), (0.5, 2.0), (2.0, 10.0), (10.0, 60.0))
    total = sum(integrate.quad(kernel, *p, epsabs=1e-13, epsrel=1e-12, limit=200)[0] for p in parts)
    return math.sqrt(2) * math.gamma(s) / math.gamma(s + 0.5) / math.exp(s / math.pi * total)


def notch_path(opening: float, modulus: float, *, reach: float = 1.0) -> CrackPath:
    """The path on the bisector of a sharp V-notch of the angle ``opening`` (degrees), under a unit
    intensity ``k`` of its field (:func:`notch_factor`), up to the length ``reach``; ``modulus``:
    ``E' = E / (1 - nu^2)`` in plane strain, ``E`` in plane stress."""
    _positive(modulus=modulus, reach=reach)
    s, psi = notch_exponent(opening), notch_factor(opening)
    x = np.geomspace(1e-8, 1.0, 2001) * reach
    stress = x ** (s - 1)
    return _single(x, psi**2 * x ** (2 * s) / (2 * s * modulus), stress, x**s / s,
                   math.inf if s < 1 else 1.0, float(modulus), stress)  # fmt: skip


def notch_onset(opening: float, strength: float, toughness: float, modulus: float, *,
                stress: str = "point") -> Onset:  # fmt: skip
    """The onset of a crack at the root of a sharp V-notch, exact: the load is the critical
    intensity ``k`` of its field, ``k = strength^(2 lambda - 1) (2 lambda E' toughness /
    psi^2)^(1 - lambda)`` (a stress times a length to the power ``1 - lambda``), the length ``2
    lambda / psi^2`` times ``E' toughness / strength^2`` (Leguillon 2002); under the mean stress,
    ``lambda^(2 lambda - 1)`` and ``lambda^-2`` times as much. ``K_c = sqrt(E' toughness) = sqrt(2
    pi) k`` for a crack, the strength for a straight edge."""
    _positive(strength=strength, toughness=toughness, modulus=modulus)
    if stress not in STRESSES:
        raise ValueError(f"stress: one of {STRESSES}, got {stress!r}")
    s, psi = notch_exponent(opening), notch_factor(opening)
    length = 2 * s / psi**2 * modulus * toughness / strength**2
    load = strength * length ** (1 - s)
    if stress == "mean":
        load, length = load * s ** (2 * s - 1), length / s**2
    # the energy alone asks less of a longer crack, but at the tip of a crack: always the same
    by_strength, by_energy = 0.0 if s < 1 else strength, load if s < 0.5 + 1e-9 else 0.0
    return Onset(load, length, by_strength, by_energy, 2 * s, math.inf, load)


# --- the circular hole --------------------------------------------------------------------------


def _image(x: np.ndarray, xi: np.ndarray) -> np.ndarray:
    """What a free circular hole of radius 1 adds to the normal stress ``2 / (x - xi)`` that an
    edge dislocation at the distance ``xi`` from its centre makes at ``x``, on the same diameter
    (both normal to it): from the potentials of Muskhelishvili ``phi = -(log u - p / u)`` and
    ``psi = -(log u - t / xi) - t phi'``, ``t = 1 / x``, ``u = xi - t``, ``p = 1 / xi - xi``."""
    t, p = 1 / x, 1 / xi - xi
    u = xi - t
    first = -(t**2) * (1 / u + p / u**2)
    second = 2 * t**3 * (1 / u + p / u**2) + t**4 * (1 / u**2 + 2 * p / u**3)
    return 2 * first + x * second - t**2 * (1 / u + 1 / xi) + t**2 * first - t * second


@lru_cache(maxsize=16)
def _hole_factors(cracks: int, reach: float) -> tuple[np.ndarray, np.ndarray]:
    """The lengths (in radii) of one or two radial cracks at a circular hole, and ``K / sqrt(pi
    l)`` under the normal stresses ``(1 + r^2) / 2`` and ``(1 + 3 r^4) / 2``, ``r`` the radius over
    the distance to the centre: the density of dislocations of the crack, solved by the
    quadrature of Gauss and Jacobi, extrapolated from two numbers of points."""
    lengths = np.geomspace(1e-5, reach, 64)

    def solved(n):
        k = np.arange(1, n + 1)
        angle = (2 * k - 1) * math.pi / (2 * n + 1)
        s, at = np.cos(angle), np.cos(2 * k * math.pi / (2 * n + 1))
        weight = 2 * math.pi * (1 + s) / (2 * n + 1)
        tip = (-1.0) ** k * np.cos(angle / 2) * np.sin(angle) / (1 - s)
        out = np.empty((len(lengths), 2))
        for i, length in enumerate(lengths):
            xi, x = 1 + length * (1 + s) / 2, 1 + length * (1 + at[:, None]) / 2
            if cracks == 2:
                kernel = 2 / (x - xi) + _image(x, xi) - 2 / (x + xi) + _image(-x, xi)
            else:  # the opening at the mouth of the crack: a dislocation at the centre
                kernel = 2 / (x - xi) + _image(x, xi) - 2 / x - 2 / x**3
            r = 1 / x
            load = 0.5 * np.hstack([1 + r**2, 1 + 3 * r**4])
            density = np.linalg.solve(kernel * weight * length / 2, -load)
            out[i] = 2 * math.sqrt(2) * math.pi * (tip @ density) / tip.sum()
        return out

    return lengths, (4 * solved(48) - solved(24)) / 3


def hole_path(radius: float, modulus: float, *, cracks: int = 2, lateral: float = 0.0,
              reach: float = 1000.0) -> CrackPath:  # fmt: skip
    """The path from the edge of a circular hole of radius ``radius`` in a wide plate, normal to a
    unit tension, on the side where the stress concentrates: two cracks, one on each side, or a
    single one (``cracks``). ``lateral``: the stress along the path over that tension, 0 in a
    uniaxial test, 1 under a uniform tension, -1 in shear. The stress is that of Kirsch, the stress
    intensity factors those of the integral equation of the dislocations of the cracks near a free
    hole, exact to 1e-4 up to a hundred radii, to 1e-3 at a thousand (the usual fits of the tables
    are up to 5 % away from them for a single crack). ``reach``: the longest crack, in radii."""
    _positive(radius=radius, modulus=modulus, reach=reach)
    if cracks not in (1, 2):
        raise ValueError(f"cracks: 1 or 2, got {cracks!r}")
    lateral = float(lateral)
    if not -3.0 < lateral < 3.0:
        raise ValueError("lateral: between -3 and 3 (beyond, the edge of the hole is compressed or "
                         "the crack appears along the other axis)")  # fmt: skip
    share = np.array([1 + lateral, 1 - lateral])
    x = np.geomspace(1e-5, reach, 4001)  # in radii
    r = 1 / (1 + x)
    stress = 0.5 * (share[0] * (1 + r**2) + share[1] * (1 + 3 * r**4))
    pull = 0.5 * (share[0] * (x + 1 - r) + share[1] * (x + 1 - r**3))
    lengths, factors = _hole_factors(cracks, float(reach))
    factor = interpolate.CubicSpline(np.log(lengths), factors @ share)(np.log(x))
    rate = math.pi * x * np.maximum(factor, 0.0) ** 2 / modulus
    released = 0.5 * rate[0] * x[0] + integrate.cumulative_simpson(rate, x=x, initial=0.0)
    least = np.minimum(np.minimum.accumulate(stress), 3.0 - lateral)  # (at the edge, first)
    return _single(radius * x, radius**2 * released, least, radius * pull, 3.0 - lateral,
                   float(modulus), stress)  # fmt: skip
