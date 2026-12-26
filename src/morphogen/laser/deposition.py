"""Heat of a part that grows bead by bead on a substrate: directed energy deposition with a
wire or a powder, an arc or a beam (theory notes §365).

**The part.** A :class:`Bead` is a path in the plane (a polyline, closed or not) at a height,
with the width and the height of the metal it leaves, the speed of the source, the heat that
enters the part (the power of the source times its efficiency) and the pause after it.
:func:`straight_wall` lists the beads of a wall of one bead per layer. :class:`GrowingPart`
cuts the substrate and the beads into cells on a rectilinear grid, fine around the beads and
graded towards the edges of the substrate, its planes on the faces of straight walls and on
the layers. A straight wall ends squarely at the ends of its path; the ends of any other path
are round.

**The heat.** Finite volumes, implicit in time, on the cells deposited so far:

* the state is the enthalpy, from the conductivity and the heat capacity given as numbers or
  tables of the temperature and the latent heat between solidus and liquidus
  (:class:`MetalProperties`, :data:`CARBON_STEEL`); each step is linearized and iterated,
  and it conserves energy to the tolerance of its linear solver whatever the time step
  (:attr:`DepositionResult.energy` gives the balance);
* a cell appears when the source reaches it, at the temperature of the feedstock: the heat
  of the bead comes from the source alone;
* the source is a Gaussian of the plane and of the depth, spread over the cells present and
  averaged over the way it makes in a step, its power that of the bead exactly;
* every face without a neighbour loses heat by convection and radiation, the new faces as
  the old ones, those that a new bead covers no longer; the underside of the substrate can
  exchange with a fixture instead (:class:`Fixture`); a plane of symmetry is insulated.

**What comes out** (:class:`DepositionResult`): the temperatures at chosen points at every
step (thermocouples, points of the wall for its metallurgy; not a number until the metal is
there), those before each bead (the interpass temperatures), the peak temperature of each
cell, the last field. :func:`follow` runs a model of :mod:`morphogen.laser.metallurgy`
along the histories.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from numba import njit

from .heat import STEFAN_BOLTZMANN, ThermalProperties

#: What lies beyond the face of a cell that has no neighbour in the grid
_AIR, _INSULATED, _FIXTURE = -1, -2, -3
#: The temperatures of the tables of enthalpy and conductivity (°C)
_T_MIN, _T_MAX, _T_STEP = -100.0, 4000.0, 1.0


# -- the metal -------------------------------------------------------------------------------------


def _eurocode_capacity(t):
    t = np.asarray(t, dtype=float)
    low = np.clip(t, 20.0, None)
    with np.errstate(divide="ignore"):
        return np.select(
            [t < 600.0, t < 735.0, t < 900.0],
            [
                425.0 + 0.773 * low - 1.69e-3 * low**2 + 2.22e-6 * low**3,
                666.0 + 13002.0 / np.maximum(738.0 - t, 3.0),
                545.0 + 17820.0 / np.maximum(t - 731.0, 4.0),
            ],
            650.0,
        )


def _eurocode_conductivity(t):
    t = np.asarray(t, dtype=float)
    return np.where(t < 800.0, 54.0 - 3.33e-2 * np.clip(t, 20.0, None), 27.3)


@dataclass(frozen=True)
class MetalProperties:
    """Thermal properties of a metal, in SI units: ``conductivity`` (W m⁻¹ K⁻¹) and
    ``heat_capacity`` (J kg⁻¹ K⁻¹), each a number, pairs ``(°C, value)`` (linear between
    them, constant beyond) or a function of the temperature; ``density`` (kg m⁻³),
    ``latent_heat`` (J kg⁻¹) between ``solidus`` and ``liquidus`` (°C); the ``convection``
    (W m⁻² K⁻¹) and the ``emissivity`` of its bare faces."""

    conductivity: float | Sequence | Callable = 25.0
    heat_capacity: float | Sequence | Callable = 600.0
    density: float = 7800.0
    latent_heat: float = 0.0
    solidus: float = 1450.0
    liquidus: float = 1500.0
    convection: float = 10.0
    emissivity: float = 0.0

    def __post_init__(self):
        if not self.density > 0 or not self.latent_heat >= 0:
            raise ValueError("metal: density > 0 and latent_heat >= 0")
        if self.latent_heat > 0 and not self.liquidus > self.solidus:
            raise ValueError("metal: solidus < liquidus")
        if self.convection < 0 or not 0 <= self.emissivity <= 1:
            raise ValueError("metal: convection >= 0, emissivity in [0, 1]")
        t = np.linspace(0.0, 1500.0, 151)
        if not (self.k(t).min() > 0 and self.c(t).min() > 0):
            raise ValueError("metal: the conductivity and the heat capacity must be positive")

    @staticmethod
    def _at(law, t):
        t = np.asarray(t, dtype=float)
        if callable(law):
            return np.asarray(law(t), dtype=float)
        table = np.asarray(law, dtype=float)
        if table.ndim == 0:
            return np.full(t.shape, float(table))
        if table.ndim != 2 or table.shape[1] != 2 or (np.diff(table[:, 0]) <= 0).any():
            raise ValueError("metal: a law is a number, a function or pairs (°C, value) of "
                             "increasing temperatures")  # fmt: skip
        return np.interp(t, table[:, 0], table[:, 1])

    def k(self, t):
        """Conductivity (W m⁻¹ K⁻¹) at the temperatures ``t`` (°C)."""
        return self._at(self.conductivity, t)

    def c(self, t):
        """Heat capacity (J kg⁻¹ K⁻¹) at ``t`` (°C), without the latent heat."""
        return self._at(self.heat_capacity, t)

    def enthalpy(self, t):
        """Enthalpy (J kg⁻¹) at ``t`` (°C), from 0 °C, with the latent heat."""
        grid, h, _ = self._tables()
        return np.interp(np.asarray(t, dtype=float), grid, h / self.density * 1e9)

    def _tables(self):
        """Temperatures, enthalpy (J mm⁻³) and conductivity (W mm⁻¹ K⁻¹) of the solver."""
        t = np.arange(_T_MIN, _T_MAX + 0.5 * _T_STEP, _T_STEP)
        c = self.c(0.5 * (t[1:] + t[:-1]))
        h = np.concatenate([[0.0], np.cumsum(c) * _T_STEP])
        h -= np.interp(0.0, t, h)
        if self.latent_heat > 0:
            h = h + self.latent_heat * np.clip(
                (t - self.solidus) / (self.liquidus - self.solidus), 0.0, 1.0
            )
        return t, h * self.density * 1e-9, self.k(t) * 1e-3

    def with_(self, **changes) -> MetalProperties:
        return replace(self, **changes)

    @classmethod
    def from_config(cls, data) -> MetalProperties:
        """From itself, the constant properties of a sheet
        (:class:`~morphogen.laser.heat.ThermalProperties`) or a dictionary."""
        if isinstance(data, MetalProperties):
            return data
        if isinstance(data, ThermalProperties):
            return cls(conductivity=data.conductivity, heat_capacity=data.heat_capacity,
                       density=data.density, convection=data.convection,
                       emissivity=data.emissivity)  # fmt: skip
        return cls(**dict(data or {}))


#: Carbon steel: the conductivity and the heat capacity of EN 1993-1-2 (with the peak of the
#: transformation at 735 °C), 7850 kg m⁻³, 270 kJ kg⁻¹ between 1450 and 1520 °C
CARBON_STEEL = MetalProperties(
    conductivity=_eurocode_conductivity,
    heat_capacity=_eurocode_capacity,
    density=7850.0,
    latent_heat=270e3,
    solidus=1450.0,
    liquidus=1520.0,
    convection=10.0,
    emissivity=0.7,
)


# -- the beads -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Bead:
    """A bead: its path ``points`` in the plane (mm; a closed path repeats its first point),
    the height of its underside above the substrate ``bottom``, its ``height`` and ``width``
    (mm), the ``speed`` of the source (mm/s), the heat that enters the part ``power`` (W: the
    power of the source times its efficiency) and the ``pause`` after it (s)."""

    points: Sequence
    bottom: float
    height: float
    width: float
    speed: float
    power: float
    pause: float = 0.0

    def __post_init__(self):
        points = np.asarray(self.points, dtype=float).reshape(-1, 2)
        if len(points) < 2 or not np.hypot(*np.diff(points, axis=0).T).sum() > 0:
            raise ValueError("bead: a path of two distinct points at least")
        if not (self.height > 0 and self.width > 0 and self.speed > 0):
            raise ValueError("bead: height, width and speed must be positive")
        if not (self.bottom >= 0 and self.power >= 0 and self.pause >= 0):
            raise ValueError("bead: bottom, power and pause must not be negative")
        object.__setattr__(self, "points", points)

    @property
    def length(self) -> float:
        return float(np.hypot(*np.diff(self.points, axis=0).T).sum())

    @property
    def duration(self) -> float:
        """Time of the deposition (s), without the pause."""
        return self.length / self.speed

    def project(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        """Distance to the path of the points ``x, y`` and the length of path up to their
        nearest point."""
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        best = np.full(x.shape, np.inf)
        arc = np.zeros(x.shape)
        done = 0.0
        for a, b in zip(self.points[:-1], self.points[1:], strict=True):
            d = b - a
            size = float(np.hypot(*d))
            if size == 0.0:
                continue
            s = np.clip(((x - a[0]) * d[0] + (y - a[1]) * d[1]) / size**2, 0.0, 1.0)
            r = np.hypot(x - a[0] - s * d[0], y - a[1] - s * d[1])
            closer = r < best - 1e-9
            best = np.where(closer, r, best)
            arc = np.where(closer, done + s * size, arc)
            done += size
        return best, arc

    def at(self, arc) -> np.ndarray:
        """Points of the path at the lengths ``arc``."""
        steps = np.hypot(*np.diff(self.points, axis=0).T)
        total = np.concatenate([[0.0], np.cumsum(steps)])
        return np.stack([np.interp(arc, total, self.points[:, k]) for k in (0, 1)], axis=-1)


def straight_wall(length: float, layers: int, *, height: float, width: float, speed: float,
                  power, pause=0.0, alternate: bool = True,
                  centre: tuple[float, float] = (0.0, 0.0)) -> list[Bead]:  # fmt: skip
    """The beads of a wall along ``x``, one per layer: ``length`` (mm) about ``centre``,
    each layer of ``height`` and ``width``, in turn in each direction (``alternate``);
    ``power`` (W, into the part) and ``pause`` (s) are numbers or one per layer."""
    if layers < 1:
        raise ValueError("a wall of one layer at least")
    powers = np.broadcast_to(np.asarray(power, dtype=float), layers)
    pauses = np.broadcast_to(np.asarray(pause, dtype=float), layers)
    x, y = centre
    ends = np.array([[x - 0.5 * length, y], [x + 0.5 * length, y]])
    return [
        Bead(ends[::-1] if alternate and k % 2 else ends, k * height, height, width, speed,
             float(powers[k]), float(pauses[k]))
        for k in range(layers)
    ]  # fmt: skip


@dataclass(frozen=True)
class Fixture:
    """What the underside of the substrate rests on: a heat transfer ``coefficient``
    (W m⁻² K⁻¹) to a body at ``temperature`` (°C; that of the air if ``None``), under the
    points where ``where(x, y)`` holds (everywhere if ``None``; the air elsewhere)."""

    coefficient: float
    temperature: float | None = None
    where: Callable | None = None

    def __post_init__(self):
        if not self.coefficient >= 0:
            raise ValueError("fixture: a coefficient that is not negative")


# -- the grid --------------------------------------------------------------------------------------


def _divide(a: float, b: float, step: float) -> np.ndarray:
    return np.linspace(a, b, max(1, round((b - a) / step)) + 1)


def _outwards(start: float, stop: float, step: float, growth: float) -> np.ndarray:
    """Planes from ``start`` (excluded) to ``stop``, their distances from about ``step``
    growing by the factor ``growth``."""
    span = abs(stop - start)
    if span < 1e-9:
        return np.zeros(0)
    sizes = [step]
    while sum(sizes) < span:
        sizes.append(sizes[-1] * growth)
    if len(sizes) > 1 and sum(sizes) - span > 0.5 * sizes[-1]:
        sizes.pop()
    places = np.cumsum(sizes) * span / sum(sizes)
    return start + math.copysign(1.0, stop - start) * places


def _planes(low: float, high: float, fine: np.ndarray, growth: float) -> np.ndarray:
    first, last = fine[1] - fine[0], fine[-1] - fine[-2]
    before = _outwards(fine[0], low, first * growth, growth)[::-1] if low < fine[0] else []
    after = _outwards(fine[-1], high, last * growth, growth) if high > fine[-1] else []
    return np.concatenate([before, fine, after])


@dataclass
class DepositionResult:
    """The heat of a part as it grew: the ``times`` (s) of the steps, the ``temperatures`` (°C) at
    the ``probes`` at each (steps × probes; not a number before the metal is there), the
    index of the step at which each bead starts (``starts``) and ends (``ends``), the
    ``peak`` and the last temperature of the cells (``final``), and the balance ``energy``
    (J): what the beads bring (``input``), what the cells hold (``stored``, from the start),
    what the faces lost to the air and to the fixture, and the ``error`` of their sum."""

    times: np.ndarray
    temperatures: np.ndarray
    probes: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    peak: np.ndarray = field(repr=False)
    final: np.ndarray = field(repr=False)
    energy: dict = field(default_factory=dict)

    @property
    def interpass(self) -> np.ndarray:
        """The temperatures of the probes when each bead starts (beads × probes)."""
        return self.temperatures[self.starts]

    def at(self, times) -> np.ndarray:
        """The temperatures of the probes at ``times`` (s), linear between the steps."""
        t = np.asarray(times, dtype=float)
        return np.stack([np.interp(t, self.times, row) for row in self.temperatures.T], axis=-1)


# -- the solver ------------------------------------------------------------------------------------


@njit(cache=True)
def _temperature(h, table):  # pragma: no cover - compiled
    """The temperature at the enthalpy ``h`` (an increasing table)."""
    n = len(table)
    if h <= table[0]:
        return _T_MIN
    if h >= table[n - 1]:
        return _T_MIN + (n - 1) * _T_STEP
    a, b = 0, n - 1
    while b - a > 1:
        m = (a + b) // 2
        if table[m] <= h:
            a = m
        else:
            b = m
    return _T_MIN + _T_STEP * (a + (h - table[a]) / (table[a + 1] - table[a]))


@njit(cache=True)
def _place(t, n):  # pragma: no cover - compiled
    s = (t - _T_MIN) / _T_STEP
    i = int(s)
    if i < 0:
        i = 0
    if i > n - 2:
        i = n - 2
    return i, min(max(s - i, 0.0), 1.0)


@njit(cache=True)
def _sources(q, centres, volume, active, points, z, radius, depth, power):  # pragma: no cover
    """Heat of the cells (W): a Gaussian of 1/e² ``radius`` in the plane and ``depth`` in
    height about each of ``points``, over the active cells, of total ``power``."""
    q[:] = 0.0
    n, m = len(q), len(points)
    w = np.empty(n)
    for p in range(m):
        least = np.inf
        for i in range(n):
            if active[i]:
                dx, dy = centres[i, 0] - points[p, 0], centres[i, 1] - points[p, 1]
                dz = centres[i, 2] - z
                w[i] = 2.0 * ((dx * dx + dy * dy) / radius**2 + dz * dz / depth**2)
                least = min(least, w[i])
        total = 0.0
        for i in range(n):
            if active[i] and w[i] - least < 30.0:
                w[i] = np.exp(least - w[i]) * volume[i]
                total += w[i]
            else:
                w[i] = 0.0
        for i in range(n):
            q[i] += power / m * w[i] / total


@njit(cache=True)
def _step(
    t,
    h,
    active,
    neighbours,
    areas,
    halves,
    volume,
    q,
    dt,
    h_table,
    k_table,
    convection,
    radiation,
    ambient,
    contact,
    base,
    tolerance,
    iterations,
    lost,
):  # pragma: no cover - compiled
    """One implicit step of the active cells: temperatures ``t`` and enthalpies ``h``
    (J mm⁻³) in place; ``lost`` receives the heat (J) given to the air and to the fixture.
    Returns the number of linearizations and of iterations of the conjugate gradients."""
    n, size = len(t), len(h_table)
    k = np.zeros(n)
    for i in range(n):
        if active[i]:
            a, f = _place(t[i], size)
            k[i] = (1.0 - f) * k_table[a] + f * k_table[a + 1]
    g = np.zeros((n, 6))
    for i in range(n):
        if active[i]:
            for d in range(6):
                j = neighbours[i, d]
                if j >= 0 and active[j]:
                    g[i, d] = areas[i, d // 2] / (
                        halves[i, d // 2] / k[i] + halves[j, d // 2] / k[j]
                    )
    old = h.copy()
    now, state = t.copy(), h.copy()  # the iterate: temperature and enthalpy
    x = t.copy()
    diag, rhs, air, fix, slope = (np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n))
    r, z, p, ap = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    t_air = ambient + 273.15
    done, solves = 0, 0
    for _ in range(iterations):
        done += 1
        for i in range(n):
            if not active[i]:
                continue
            a, _f = _place(now[i], size)
            slope[i] = (h_table[a + 1] - h_table[a]) / _T_STEP
            film_air, film_fix = 0.0, 0.0
            hot = now[i] + 273.15
            film = convection + radiation * (hot * hot + t_air * t_air) * (hot + t_air)
            for d in range(6):
                j = neighbours[i, d]
                bare = j == _AIR or (j >= 0 and not active[j])
                if bare and film > 0.0:
                    film_air += areas[i, d // 2] / (1.0 / film + halves[i, d // 2] / k[i])
                elif j == _FIXTURE and contact > 0.0:
                    film_fix += areas[i, d // 2] / (1.0 / contact + halves[i, d // 2] / k[i])
            air[i], fix[i] = film_air, film_fix
            c = volume[i] * slope[i] / dt
            diag[i] = c + film_air + film_fix
            for d in range(6):
                diag[i] += g[i, d]
            rhs[i] = (q[i] + film_air * ambient + film_fix * base
                      + volume[i] * (old[i] - state[i]) / dt + c * now[i])  # fmt: skip
        # conjugate gradients, preconditioned by the diagonal, from the last iterate
        rz, worst = 0.0, 0.0
        for i in range(n):
            if active[i]:
                s = rhs[i] - diag[i] * x[i]
                for d in range(6):
                    if g[i, d] > 0.0:
                        s += g[i, d] * x[neighbours[i, d]]
                r[i] = s
                z[i] = s / diag[i]
                p[i] = z[i]
                rz += s * z[i]
                worst = max(worst, abs(z[i]))
        for _ in range(2000):
            if worst < tolerance:
                break
            solves += 1
            pap = 0.0
            for i in range(n):
                if active[i]:
                    s = diag[i] * p[i]
                    for d in range(6):
                        if g[i, d] > 0.0:
                            s -= g[i, d] * p[neighbours[i, d]]
                    ap[i] = s
                    pap += s * p[i]
            alpha = rz / pap
            new, worst = 0.0, 0.0
            for i in range(n):
                if active[i]:
                    x[i] += alpha * p[i]
                    r[i] -= alpha * ap[i]
                    z[i] = r[i] / diag[i]
                    new += r[i] * z[i]
                    worst = max(worst, abs(z[i]))
            beta = new / rz
            rz = new
            for i in range(n):
                if active[i]:
                    p[i] = z[i] + beta * p[i]
        change = 0.0
        for i in range(n):
            if active[i]:
                state[i] += slope[i] * (x[i] - now[i])
                now[i] = _temperature(state[i], h_table)
                change = max(change, abs(now[i] - x[i]))
        if change < 100.0 * tolerance:
            break
    for i in range(n):
        if active[i]:
            h[i], t[i] = state[i], now[i]
            lost[0] += dt * air[i] * (x[i] - ambient)
            lost[1] += dt * fix[i] * (x[i] - base)
    return done, solves


class GrowingPart:
    """The heat of ``beads`` deposited one after the other on a substrate (see the module).

    ``substrate``: its size along ``x`` and ``y`` and its thickness (mm), centred on
    ``centre`` (the middle of the paths by default), its upper face at ``z = 0``.
    ``properties``: a :class:`MetalProperties`, that of the beads and of the substrate.
    ``cell``: the size of the cells along the paths (mm; half the width of the beads by
    default), ``across``: the number of cells in the width of a straight wall, ``per_layer``
    in the height of a bead, ``through`` in the thickness of the substrate; beyond the beads
    the cells grow by the factor ``growth``. ``fixture``: a :class:`Fixture` under the
    substrate. ``symmetry``: True cuts a straight wall along ``x`` in its middle plane and
    computes one half (the powers remain those of the whole). ``ambient``: the temperature
    of the air, ``start`` that of the substrate (the air's by default), ``feed`` that of the
    feedstock (°C). ``radius`` and ``depth``: the 1/e² radii of the source in the plane and
    in height (mm; half the width and the height of a bead by default), the source at the
    top of the bead being laid."""

    def __init__(self, beads: Sequence[Bead], *, substrate: tuple[float, float, float],
                 properties: MetalProperties = CARBON_STEEL, centre=None,
                 cell: float | None = None, across: int = 1, per_layer: int = 1,
                 through: int = 4, growth: float = 1.3, fixture: Fixture | None = None,
                 symmetry: bool = False, ambient: float = 20.0, start: float | None = None,
                 feed: float | None = None, radius: float | None = None,
                 depth: float | None = None):  # fmt: skip
        self.beads = list(beads)
        if not self.beads:
            raise ValueError("a part of one bead at least")
        self.properties = MetalProperties.from_config(properties)
        self.ambient = float(ambient)
        self.start = self.ambient if start is None else float(start)
        self.feed = self.ambient if feed is None else float(feed)
        self.fixture = fixture
        self.symmetry = bool(symmetry)
        paths = np.concatenate([b.points for b in self.beads])
        width = max(b.width for b in self.beads)
        middle = 0.5 * (paths.min(axis=0) + paths.max(axis=0))
        self.centre = np.asarray(middle if centre is None else centre, dtype=float)
        self.cell = float(cell or 0.5 * width)
        self.radius = float(radius or 0.5 * width)
        self.depth = float(depth or max(b.height for b in self.beads))
        self.straight = bool(np.ptp(paths[:, 1]) < 1e-9)
        if self.symmetry and not (self.straight and abs(paths[0, 1] - self.centre[1]) < 1e-9):
            raise ValueError("symmetry: a straight wall along x in the middle of the substrate")
        if across < 1 or per_layer < 1 or through < 1 or not growth >= 1.0:
            raise ValueError("across, per_layer and through >= 1, growth >= 1")
        self._grid(paths, width, substrate, across, per_layer, through, growth)
        self._cells()

    def _grid(self, paths, width, substrate, across, per_layer, through, growth) -> None:
        sx, sy, thickness = (float(s) for s in substrate)
        low, high = paths.min(axis=0), paths.max(axis=0)
        margin = 0.0 if self.straight else 0.5 * width
        x0, x1 = self.centre[0] - 0.5 * sx, self.centre[0] + 0.5 * sx
        y0, y1 = self.centre[1] - 0.5 * sy, self.centre[1] + 0.5 * sy
        half = 0.5 * max(b.width for b in self.beads)
        if low[0] - margin < x0 - 1e-9 or high[0] + margin > x1 + 1e-9 or (
            low[1] - half < y0 - 1e-9 or high[1] + half > y1 + 1e-9
        ):  # fmt: skip
            raise ValueError("the beads leave the substrate")
        fine_x = _divide(low[0] - margin, high[0] + margin, self.cell)
        x = _planes(x0, x1, fine_x, growth)
        if self.straight and self.symmetry:
            fine_y = np.linspace(low[1], low[1] + half, across + 1)
            y = _planes(low[1], y1, fine_y, growth)
        elif self.straight:
            y = _planes(y0, y1, np.linspace(low[1] - half, low[1] + half, across + 1), growth)
        else:
            y = _planes(y0, y1, _divide(low[1] - margin, high[1] + margin, self.cell), growth)
        levels = np.unique(np.round([v for b in self.beads
                                     for v in (b.bottom, b.bottom + b.height)], 9))  # fmt: skip
        levels = np.unique(np.concatenate([[0.0], levels]))
        z = [np.linspace(-thickness, 0.0, through + 1)]
        for a, b in itertools.pairwise(levels):
            z.append(np.linspace(a, b, per_layer + 1)[1:])
        self.edges = (x, y, np.concatenate(z))
        self.thickness = thickness

    def _cells(self) -> None:
        """The cells that the substrate and the beads fill, when each appears, and what
        lies beyond its faces."""
        mids = [0.5 * (e[1:] + e[:-1]) for e in self.edges]
        sizes = [np.diff(e) for e in self.edges]
        shape = tuple(len(m) for m in mids)
        bead = np.full(shape, -2, dtype=np.int64)  # -1: the substrate, then its bead
        arc = np.zeros(shape)
        bead[:, :, mids[2] < 0.0] = -1
        gx, gy = np.meshgrid(mids[0], mids[1], indexing="ij")
        for number, b in enumerate(self.beads):
            inside = (mids[2] > b.bottom) & (mids[2] < b.bottom + b.height)
            distance, along = b.project(gx, gy)
            covered = distance <= 0.5 * b.width + 1e-9
            if self.straight:  # square ends, at those of the path
                x = b.points[:, 0]
                covered &= (gx > x.min()) & (gx < x.max())
            for k in np.flatnonzero(inside):
                new = covered & (bead[:, :, k] == -2)
                bead[:, :, k][new] = number
                arc[:, :, k][new] = along[new]
        filled = np.argwhere(bead > -2)
        index = np.full(shape, _AIR, dtype=np.int64)
        index[tuple(filled.T)] = np.arange(len(filled))
        neighbours = np.full((len(filled), 6), _AIR, dtype=np.int64)
        for d in range(6):
            axis, side = d // 2, d % 2
            place = filled.copy()
            place[:, axis] += 2 * side - 1
            ok = (place[:, axis] >= 0) & (place[:, axis] < shape[axis])
            neighbours[ok, d] = index[tuple(place[ok].T)]
        if self.symmetry:
            neighbours[filled[:, 1] == 0, 2] = _INSULATED
        self.centres = np.stack([m[filled[:, a]] for a, m in enumerate(mids)], axis=1)
        size = np.stack([s[filled[:, a]] for a, s in enumerate(sizes)], axis=1)
        if self.fixture is not None:
            under = filled[:, 2] == 0
            if self.fixture.where is not None:
                under &= np.asarray(
                    self.fixture.where(self.centres[:, 0], self.centres[:, 1]), dtype=bool
                )
            neighbours[under, 4] = _FIXTURE
        self.sizes = size
        self.volumes = size.prod(axis=1)
        self.areas = self.volumes[:, None] / size
        self.halves = 0.5 * size
        self.neighbours = neighbours
        self.index = index
        self.bead = bead[tuple(filled.T)]
        self.arc = arc[tuple(filled.T)]
        empty = [n for n in range(len(self.beads)) if not (self.bead == n).any()]
        if empty:
            raise ValueError(f"the grid holds no cell of the bead {empty[0]}: a smaller cell")

    @property
    def n_cells(self) -> int:
        return len(self.volumes)

    @property
    def deposited_volume(self) -> float:
        """Volume (mm³) of the cells of the beads (of the whole wall with ``symmetry``)."""
        return float(self.volumes[self.bead >= 0].sum()) * (2.0 if self.symmetry else 1.0)

    def _probe_weights(self, probes):
        """For each probe, the cells around it and their weights (linear between the centres
        of the cells, the cells of its own height alone where they are not all there)."""
        mids = [0.5 * (e[1:] + e[:-1]) for e in self.edges]
        cells = np.full((len(probes), 8), -1, dtype=np.int64)
        weights = np.zeros((len(probes), 8))
        home = np.full(len(probes), -1, dtype=np.int64)
        for n, point in enumerate(probes):
            lows, parts, own = [], [], []
            for a in range(3):
                e = self.edges[a]
                if not e[0] - 1e-9 <= point[a] <= e[-1] + 1e-9:
                    raise ValueError(f"the probe {tuple(point)} is out of the grid")
                sides = (np.searchsorted(e, point[a] + s, "right") - 1 for s in (-1e-9, 1e-9))
                own.append(sorted({int(np.clip(i, 0, len(e) - 2)) for i in sides}))
                if len(mids[a]) == 1:
                    lows.append(0)
                    parts.append(0.0)
                    continue
                i = int(np.clip(np.searchsorted(mids[a], point[a]) - 1, 0, len(mids[a]) - 2))
                lows.append(i)
                parts.append(float(np.clip((point[a] - mids[a][i])
                                           / (mids[a][i + 1] - mids[a][i]), 0.0, 1.0)))  # fmt: skip
            # a probe on a face belongs to the cell that is there (the first laid of the two)
            around = [int(self.index[c]) for c in itertools.product(*own)]
            around = sorted((c for c in around if c >= 0),
                            key=lambda c: (self.bead[c], self.arc[c]))  # fmt: skip
            home[n] = around[0] if around else -1
            if home[n] < 0:
                raise ValueError(f"the probe {tuple(point)} is out of the part")
            for c in range(8):
                bits = [(c >> a) & 1 for a in range(3)]
                w = math.prod(p if b else 1.0 - p for p, b in zip(parts, bits, strict=True))
                if w > 0.0:
                    cells[n, c] = self.index[tuple(i + b for i, b in zip(lows, bits, strict=True))]
                    weights[n, c] = w
        return home, cells, weights

    @staticmethod
    def _read(t, active, home, cells, weights) -> np.ndarray:
        there = (cells >= 0) & active[cells]
        w = np.where(there, weights, 0.0)
        total = w.sum(axis=1)
        mean = (w * t[cells]).sum(axis=1) / np.where(total > 0, total, 1.0)
        return np.where(active[home], np.where(total > 0, mean, t[home]), np.nan)

    def run(self, probes=None, *, dt: float | None = None, dt_max: float = 5.0,
            ratio: float = 1.25, cooling: float = 0.0, substeps: int = 4,
            tolerance: float = 1e-4, iterations: int = 12,
            callback: Callable | None = None) -> DepositionResult:  # fmt: skip
        """Deposit the beads: ``probes`` are points ``(x, y, z)`` (mm, ``z`` from the upper
        face of the substrate). A step lasts ``dt`` (s) while a bead is laid (the time to
        cross a cell by default), then grows by ``ratio`` up to ``dt_max`` during the pause
        and the ``cooling`` (s) after the last bead. ``substeps``: the places of the source
        averaged in a step. ``tolerance`` (K): that of the linear solver, a hundred times
        smaller than that of the linearizations. ``callback(time, temperatures, active)``
        sees every step."""
        probes = np.zeros((0, 3)) if probes is None else np.asarray(probes, dtype=float)
        probes = probes.reshape(-1, 3)
        if self.symmetry:
            y0 = self.centre[1]
            probes = np.column_stack([probes[:, 0], y0 + abs(probes[:, 1] - y0), probes[:, 2]])
        places = self._probe_weights(probes)
        _, h_table, k_table = self.properties._tables()
        n = self.n_cells
        active = self.bead < 0
        t = np.where(active, self.start, self.feed).astype(float)
        grid = _T_MIN + _T_STEP * np.arange(len(h_table))
        h = np.interp(t, grid, h_table)
        h_start = h.copy()
        peak = np.where(active, t, -273.15)
        q = np.zeros(n)
        lost = np.zeros(2)
        share = 0.5 if self.symmetry else 1.0
        contact = self.fixture.coefficient * 1e-6 if self.fixture else 0.0
        base = self.ambient
        if self.fixture and self.fixture.temperature is not None:
            base = float(self.fixture.temperature)
        convection = self.properties.convection * 1e-6
        radiation = self.properties.emissivity * STEFAN_BOLTZMANN * 1e-6
        time, given = 0.0, 0.0
        times, rows = [0.0], [self._read(t, active, *places)]
        starts, ends = [], []

        def advance(step: float) -> None:
            nonlocal time
            _step(t, h, active, self.neighbours, self.areas, self.halves, self.volumes, q, step,
                  h_table, k_table, convection, radiation, self.ambient, contact, base,
                  tolerance, iterations, lost)  # fmt: skip
            time += step
            np.maximum(peak, np.where(active, t, -273.15), out=peak)
            times.append(time)
            rows.append(self._read(t, active, *places))
            if callback is not None:
                callback(time, t, active)

        def wait(span: float, step: float) -> None:
            q[:] = 0.0
            passed = 0.0
            while passed < span - 1e-9:
                step = min(step, span - passed)
                advance(step)
                passed += step
                step = min(step * ratio, dt_max)

        for number, b in enumerate(self.beads):
            starts.append(len(times) - 1)
            step = min(dt or self.cell / b.speed, b.duration)
            count = max(1, math.ceil(b.duration / step - 1e-9))
            step = b.duration / count
            mine = self.bead == number
            for s in range(count):
                active |= mine & (self.arc <= (s + 1) * step * b.speed + 1e-9)
                arcs = (s + (np.arange(substeps) + 0.5) / substeps) * step * b.speed
                _sources(q, self.centres, self.volumes, active, b.at(arcs), b.bottom + b.height,
                         self.radius, self.depth, share * b.power)  # fmt: skip
                given += share * b.power * step
                advance(step)
            ends.append(len(times) - 1)
            wait(b.pause, step)
        wait(float(cooling), step)
        stored = float((self.volumes * (h - h_start))[active].sum())
        whole = 1.0 / share
        energy = {
            "input": given * whole,
            "stored": stored * whole,
            "air": float(lost[0]) * whole,
            "fixture": float(lost[1]) * whole,
            "error": (given - stored - float(lost.sum())) * whole,
        }
        return DepositionResult(np.array(times), np.array(rows), probes, np.array(starts),
                                np.array(ends), peak, t, energy)  # fmt: skip


def follow(model, result: DepositionResult, probes=None) -> dict:
    """The state of a metallurgical ``model`` (:mod:`morphogen.laser.metallurgy`) after the
    histories of the probes of ``result`` (all of them, or the indices ``probes``), each
    from the step at which its metal is there; ``model.hardness(state)`` gives their
    hardness."""
    histories = result.temperatures if probes is None else result.temperatures[:, probes]
    state = model.initial_state(histories.shape[1])
    old = np.where(np.isfinite(histories[0]), histories[0], model.ambient)
    for k in range(1, len(histories)):
        new = np.where(np.isfinite(histories[k]), histories[k], old)
        model.step(state, old, new, result.times[k] - result.times[k - 1])
        old = new
    model.finish(state)
    return state


__all__ = [
    "CARBON_STEEL",
    "Bead",
    "DepositionResult",
    "Fixture",
    "GrowingPart",
    "MetalProperties",
    "follow",
    "straight_wall",
]
