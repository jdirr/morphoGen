"""Wingboxes filled with lattices, sized for the loss of any joint: three published lattices, and
controls that tell disorder from connectivity and from the least section (theory notes §465).

**The study.** Sharqi, Silber, Cesnik & Kotov (2026, arXiv:2612.47337) fill the wingbox of a light
aircraft with a square, a graded hexagonal and a Voronoi lattice, size the struts for 183 load
cases, and again so that the wing survives the loss of any one joint. The square and the
hexagonal lattices then weigh 67 % and 73 % more, the Voronoi lattice, heavier when whole,
21 % more. Their designs are not published; the wing, the aircraft, the lattices and the limits are
described, and are built here from that description.

**What is rebuilt.** :func:`square_lattice` and :func:`hexagonal_lattice` have the joints and the
struts of the paper; :func:`voronoi_lattice` its rules, but not its random points (the seed is
not given): it is another lattice of the same family, to be compared by its statistics only.
:func:`flight_conditions` gives the 61 conditions of the flight envelope, from the formulas the
paper cites and the values of the aircraft; :func:`lift_distributions` the three
distributions of the lift, among which that of a vortex lattice of one row
(:func:`vortex_lattice`); :func:`load_cases` the 183 cases, as forces at the joints.

**The controls.** The Voronoi lattice differs from the two others by its disorder, by its number
of joints, by the number of struts at each joint and by the share of its struts that are at
the least section allowed. :func:`controls` changes one of these at a time: the same
number of joints and the same rules of connection on a regular grid (``ordered``), then with
part of the disorder; the same points with fewer struts between the skins (``sparse``); the
square pattern with as many joints (``square 26 x 4``). A tenth of the least section shows
what it gives for nothing.

**The designs.** :func:`size_wing` sizes a lattice, whole or for the loss of any joint, with
:func:`~morphogen.lattices.sizing.size_struts`; :func:`designs` reads the designs that
morphoGen found (``data/wing_lattices.csv``, minutes of computation each), whose masses
:func:`study` lists, and which any reader can check again in seconds
(:func:`check_wing`, with the exact verdict of :mod:`~morphogen.lattices.damage`).
Lengths in metres, forces in newtons, masses in kilograms.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import Delaunay, cKDTree

if TYPE_CHECKING:  # (the lattices load when a wing asks for them)
    from morphogen.lattices.buckling import StrutFrame
    from morphogen.lattices.damage import DamageReport, Limits, LoadedFrame
    from morphogen.lattices.sizing import SizingResult

#: The wing: half-span, root chord, taper ratio, sweep of its quarter-chord line, depth of its box
SPAN, ROOT_CHORD, TAPER, SWEEP, DEPTH = 4.0, 1.0, 0.5, math.radians(20.0), 0.16
#: The aluminium of the struts: Young's modulus (Pa), Poisson's ratio, density (kg/m³)
YOUNG, POISSON, DENSITY = 70e9, 0.33, 2700.0
#: The least and the largest section of a strut (m²), and the ratio allowed at a joint
LEAST_AREA, LARGEST_AREA, AREA_RATIO = 20e-6, 500e-6, 4.0
#: The stress and the share of a buckling load aimed at by the design, and the deflection of the
#: tip allowed (Pa, 1, m)
TARGET_STRESS, LOAD_SHARE, TIP_DEFLECTION = 200e6, 0.67, 0.25
#: The stress allowed when a design is judged (Pa)
ALLOWED_STRESS = 250e6
#: The size of a hit on a joint (m), and the least number of struts of a joint after it
HIT_RADIUS, LEAST_STRUTS = 0.02, 3
#: The shortest strut of the Voronoi lattices (m)
SHORTEST = 0.05

#: The aircraft: mass (kg), gravity (m/s²), density of the air at sea level (kg/m³)
MASS, GRAVITY, AIR = 100.0, 9.80665, 1.225
#: Its limit load factors, upward and downward (at the cruising speed, at the diving speed)
LOAD_FACTORS = (5.0, -2.0, -1.0)
#: Its largest and smallest lift coefficient, drag at zero lift and Oswald efficiency
LIFT_RANGE, ZERO_DRAG, OSWALD = (1.3, -0.8), 0.02, 0.8
#: Its mean line (NACA 2412): angle of zero lift, moment coefficient about the quarter chord
ZERO_LIFT, CAMBER_MOMENT = math.radians(-2.1), -0.053
#: Its lift-curve slope (1/rad), and its cruising and diving speeds (m/s)
LIFT_SLOPE, CRUISE, DIVE = 4.87, 35.0, 47.0
#: Its aileron: the part of the half-span, of the chord, its largest deflection, and the moment
#: coefficient it adds per degree (the rule of the design code for light aircraft)
AILERON, FLAP, DEFLECTION, FLAP_MOMENT = (0.55, 0.95), 0.25, 20.0, -0.01
#: The gusts at the cruising and at the diving speed (m/s: 50 and 25 ft/s)
GUSTS = (15.24, 7.62)
#: The distributions of the lift along the span
DISTRIBUTIONS = ("elliptic", "schrenk", "vortex")

#: What the paper reports of each lattice: joints, joints that a hit can take, mass (kg)
#: whole and for the loss of any joint, hits that its whole design does not survive, and those
#: that leave a mechanism of its pin-jointed truss
PUBLISHED = {
    "square": {"joints": 90, "hits": 84, "whole": 13.54, "any_joint": 22.58,
               "failing": 60, "mechanisms": 40},
    "hexagonal": {"joints": 120, "hits": 112, "whole": 17.92, "any_joint": 31.06,
                  "failing": 64, "mechanisms": 1},
    "voronoi": {"joints": 268, "hits": 252, "whole": 19.71, "any_joint": 23.79,
                "failing": 28, "mechanisms": 4},
}  # fmt: skip


# -- the lattices ----------------------------------------------------------------------------------


def planform(eta, xi) -> np.ndarray:
    """The points (x along the chord, y along the span) at the fraction ``eta`` of the span
    and ``xi`` of the local chord."""
    eta, xi = np.broadcast_arrays(np.asarray(eta, dtype=float), np.asarray(xi, dtype=float))
    chord = ROOT_CHORD * (1.0 - (1.0 - TAPER) * eta)
    y = SPAN * eta
    return np.stack([0.25 * ROOT_CHORD + y * math.tan(SWEEP) + (xi - 0.25) * chord, y], axis=-1)


@dataclass
class WingLattice:
    """A lattice of a wingbox: its ``nodes`` (the joints of the upper skin, then those of the
    lower one, at the same places), its ``struts`` and the joints clamped at the ``root``."""

    name: str
    nodes: np.ndarray
    struts: np.ndarray
    root: np.ndarray

    @property
    def skin(self) -> int:
        """The number of joints of a skin."""
        return len(self.nodes) // 2

    @property
    def tip(self) -> int:
        """The joint whose deflection is limited: the nearest to mid-chord at 98 % of the span."""
        d = np.linalg.norm(self.nodes[: self.skin, :2] - planform(0.98, 0.5), axis=1)
        return int(np.argmin(d))

    @property
    def lengths(self) -> np.ndarray:
        """The lengths of the struts (m)."""
        i, j = self.struts.T
        return np.linalg.norm(self.nodes[j] - self.nodes[i], axis=1)

    @property
    def coordination(self) -> float:
        """The mean number of struts at a joint."""
        return 2.0 * len(self.struts) / len(self.nodes)

    def frame(self, areas=1e-4) -> StrutFrame:
        """The frame of struts of sections ``areas`` (m²)."""
        from morphogen.lattices.buckling import StrutFrame

        radii = np.sqrt(np.asarray(areas, dtype=float) / np.pi)
        return StrutFrame(self.nodes, self.struts, radii, YOUNG, POISSON, DENSITY)

    def mass(self, areas) -> float:
        """The mass of its struts (kg)."""
        return float(DENSITY * np.sum(self.lengths * np.asarray(areas)))


def _box(name, top, root, struts, shortest=0.0) -> WingLattice:
    """The lattice of two skins with the joints ``top`` (x, y), ``struts`` pairs of joints."""
    n = len(top)
    nodes = np.vstack([np.column_stack([top, np.full(n, z)]) for z in (DEPTH / 2, -DEPTH / 2)])
    struts = np.unique(np.sort(np.asarray(struts, dtype=np.int64), axis=1), axis=0)
    length = np.linalg.norm(nodes[struts[:, 0]] - nodes[struts[:, 1]], axis=1)
    return WingLattice(name, nodes, struts[length >= shortest], np.r_[root, root])


def _rows(name, stations, across: int, *, shifted=False, crossed=False) -> WingLattice:
    """Rows of joints at ``stations`` of the span, ``across`` of them along the chord: struts
    along both, a diagonal in every face, upright struts; ``shifted``: every second row by
    half a cell; ``crossed``: two diagonals through each cell, and not its chordwise faces."""
    k = len(stations)
    xi = np.tile(np.linspace(0.0, 1.0, across), (k, 1))
    if shifted:
        xi[1::2, 1:-1] += 0.5 / (across - 1)
    top = planform(np.asarray(stations)[:, None], xi).reshape(-1, 2)
    n = len(top)

    def joint(i, j, skin=0):
        return i * across + j + skin * n

    struts = []
    for i in range(k):
        for j in range(across):
            along, out = j + 1 < across, i + 1 < k
            even = (i + j) % 2
            struts.append((joint(i, j), joint(i, j, 1)))
            for s in (0, 1):
                if along:
                    struts.append((joint(i, j, s), joint(i, j + 1, s)))
                if out:
                    struts.append((joint(i, j, s), joint(i + 1, j, s)))
                if along and out:
                    a, b = ((i, j), (i + 1, j + 1)) if not even else ((i, j + 1), (i + 1, j))
                    struts.append((joint(*a, s), joint(*b, s)))
            if along:
                struts.append((joint(i, j, even), joint(i, j + 1, 1 - even)))
            if out:
                struts.append((joint(i, j, even), joint(i + 1, j, 1 - even)))
            if crossed and along and out:
                struts.append((joint(i, j), joint(i + 1, j + 1, 1)))
                struts.append((joint(i, j + 1), joint(i + 1, j, 1)))
    return _box(name, top, np.repeat(np.arange(k) == 0, across), struts)


def square_lattice(cells: int = 14, across: int = 3) -> WingLattice:
    """The square lattice of the paper: ``cells`` equal cells along the span, ``across`` joints
    along the chord (by default 90 joints)."""
    name = "square" if (cells, across) == (14, 3) else f"square {cells} x {across - 1}"
    return _rows(name, np.linspace(0.0, 1.0, cells + 1), across)


def hexagonal_lattice() -> WingLattice:
    """The graded hexagonal lattice of the paper: 14 cells whose width grows linearly to 3.6
    times that at the root, four joints along the chord, every second row shifted."""
    width = np.linspace(1.0, 3.6, 14)
    stations = np.r_[0.0, np.cumsum(width) / width.sum()]
    return _rows("hexagonal", stations, 4, shifted=True, crossed=True)


def _graded(u):
    """The stations of the span at the shares ``u`` of points whose density falls linearly
    from 1.3 at the root to 0.7 at the tip."""
    return (1.3 - np.sqrt(1.3**2 - 4 * 0.3 * np.asarray(u))) / 0.6


def _connected(name, eta, xi, bonds: int) -> WingLattice:
    """The lattice of the rules of the paper on the joints of a skin: the Delaunay triangulation
    of each skin, an upright strut at each joint and struts to the joints of the other skin that
    face its ``bonds`` nearest neighbours; none shorter than :data:`SHORTEST`."""
    top = planform(eta, xi)
    n = len(top)
    triangles = Delaunay(top).simplices
    sides = np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    _, near = cKDTree(top).query(top, k=bonds + 1)
    i = np.repeat(np.arange(n), bonds)
    j = near[:, 1:].ravel()
    upright = np.column_stack([np.arange(n), np.arange(n) + n])
    struts = np.vstack([sides, sides + n, upright, np.c_[i, j + n], np.c_[i + n, j]])
    return _box(name, top, np.asarray(eta) == 0, struts, SHORTEST)


def voronoi_lattice(seed: int = 0, *, bonds: int = 3) -> WingLattice:
    """A Voronoi lattice by the rules of the paper (268 joints): 90 random points, dense at the
    root, 44 on the outline; ``bonds`` struts from each joint to the other skin besides the
    upright one. The random points of the paper are not known: another lattice of its
    family for each ``seed``."""
    rng = np.random.default_rng(seed)
    eta, xi = _graded(rng.random(90)), rng.random(90)
    chord, edge = np.linspace(0.0, 1.0, 8), np.linspace(0.0, 1.0, 16)[1:-1]
    eta = np.r_[eta, np.zeros(8), np.ones(8), edge, edge]
    xi = np.r_[xi, chord, chord, np.zeros(14), np.ones(14)]
    return _connected(f"voronoi {seed}" + ("" if bonds == 3 else ", sparse"), eta, xi, bonds)


def ordered_lattice(disorder: float = 0.0, seed: int = 0, *, bonds: int = 3) -> WingLattice:
    """A staggered grid with the grading of the Voronoi lattice, its rules of connection and
    nearly its number of joints (264): 21 rows of 5 and 6 joints in turn between two ends of 8;
    ``disorder``: the inner joints moved at random along the span and the chord by up to this
    share of half the spacing of the grid."""
    rng = np.random.default_rng(seed)
    rows = 23
    chord = np.linspace(0.0, 1.0, 5)
    between = np.r_[0.0, 0.5 * (chord[1:] + chord[:-1]), 1.0]
    places = [chord if r % 2 == 0 else between for r in range(rows)]
    places[0] = places[-1] = np.linspace(0.0, 1.0, 8)
    eta = np.repeat(np.linspace(0.0, 1.0, rows), [len(x) for x in places])
    xi = np.concatenate(places)
    inner = (eta > 0) & (eta < 1) & (xi > 0) & (xi < 1)
    # (a shift of a millionth settles which neighbours are the nearest on a regular grid)
    shift = max(float(disorder), 1e-6) * rng.uniform(-1, 1, (2, inner.sum()))
    eta[inner] += shift[0] * 0.5 / (rows - 1)
    xi[inner] += shift[1] * 0.5 * (chord[1] - chord[0])
    name = f"ordered, disorder {disorder:g}" if disorder else "ordered"
    return _connected(name + ("" if bonds == 3 else ", sparse"), _graded(eta), xi, bonds)


# -- the loads -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Condition:
    """A flight condition: the ``line`` of the envelope it lies on, its equivalent ``speed``
    (m/s), its load ``factor`` and the deflection of the ``aileron`` (degrees, down positive)."""

    line: str
    speed: float
    factor: float
    aileron: float = 0.0

    @property
    def pressure(self) -> float:
        """The dynamic pressure (Pa)."""
        return 0.5 * AIR * self.speed**2

    @property
    def lift_coefficient(self) -> float:
        """The lift coefficient of the wing."""
        return self.factor * MASS * GRAVITY / (self.pressure * wing_area())


def wing_area() -> float:
    """The area of the two wings (m²)."""
    return SPAN * ROOT_CHORD * (1.0 + TAPER)


def _stall(factor: float) -> float:
    """The speed at which the wing stalls under a load factor (m/s)."""
    lift = LIFT_RANGE[0] if factor > 0 else LIFT_RANGE[1]
    return math.sqrt(2 * factor * MASS * GRAVITY / (AIR * wing_area() * lift))


@lru_cache(maxsize=1)
def flight_conditions() -> tuple[Condition, ...]:
    """The 61 conditions: ten on each of the lines of the maneuvers (upward from the maneuvering
    to the diving speed, downward from the corner of the stall), of the gusts (the formula of
    Pratt & Walker 1954, between the lines of the stall) and of the roll (two thirds of the
    limit load factor; a constant rate of roll to the cruising speed, a third of it at the diving
    speed), and level flight."""
    up, down, last = LOAD_FACTORS
    loading = MASS * GRAVITY / wing_area()
    maneuver, corner = _stall(up), _stall(down)

    def line(start):
        return np.linspace(start, DIVE, 10)

    out = [Condition("maneuver up", v, up) for v in line(maneuver)]
    for v in line(corner):
        out.append(Condition("maneuver down", v, float(np.interp(v, [CRUISE, DIVE], [down, last]))))
    chord = wing_area() / (2 * SPAN)
    ratio = 2 * loading / (AIR * chord * LIFT_SLOPE * GRAVITY)
    relief = 0.88 * ratio / (5.3 + ratio)
    for sign, name in ((1, "gust up"), (-1, "gust down")):
        for v in line(CRUISE):
            gust = np.interp(v, [CRUISE, DIVE], GUSTS)
            n = 1 + sign * relief * AIR * gust * v * LIFT_SLOPE / (2 * loading)
            stall = (v / _stall(float(sign))) ** 2
            out.append(Condition(name, v, float(sign * min(sign * n, stall))))
    for sign, name in ((1, "roll, aileron down"), (-1, "roll, aileron up")):
        for v in line(maneuver):
            rate = np.interp(v, [CRUISE, DIVE], [1.0, 1.0 / 3.0])
            out.append(
                Condition(name, v, up * 2 / 3, float(sign * DEFLECTION * rate * maneuver / v))
            )
    out.append(Condition("level flight", CRUISE, 1.0))
    return tuple(out)


@lru_cache(maxsize=4)
def vortex_lattice(strips: int = 100) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The lift of the plane wing by horseshoe vortices, one row along the chord (the bound
    vortex at the quarter of the chord, no flow across the wing at three quarters):
    the middles of ``strips`` strips of the half-span (fractions), the lift per unit span over
    the dynamic pressure (m) for an angle of attack of 1 rad, and for the angle that
    an aileron turned by 1 rad down on this wing and up on the other adds over its span
    (Glauert's thin flap)."""
    edges = np.linspace(-1.0, 1.0, 2 * strips + 1)
    middle = 0.5 * (edges[1:] + edges[:-1])

    def place(eta, xi):
        points = planform(np.abs(eta), xi)
        points[:, 1] *= np.sign(eta)
        return points

    a, b = place(edges[:-1], 0.25), place(edges[1:], 0.25)
    p = place(middle, 0.75)
    ra, rb = p[:, None] - a[None], p[:, None] - b[None]
    na, nb = np.linalg.norm(ra, axis=2), np.linalg.norm(rb, axis=2)
    cross = ra[..., 0] * rb[..., 1] - ra[..., 1] * rb[..., 0]
    side = (b - a)[None]
    bound = np.sum(side * (ra / na[..., None] - rb / nb[..., None]), axis=2) / cross
    # the two legs leave the ends of the bound vortex along the chord, to infinity
    legs = (1 + ra[..., 0] / na) / ra[..., 1] - (1 + rb[..., 0] / nb) / rb[..., 1]
    wash = (bound - legs) / (4 * math.pi)  # upward, of unit circulations
    hinge = math.acos(2 * FLAP - 1)
    effect = 1 - (hinge - math.sin(hinge)) / math.pi
    turned = (np.abs(middle) > AILERON[0]) & (np.abs(middle) < AILERON[1])
    angles = np.column_stack([np.ones(2 * strips), effect * np.sign(middle) * turned])
    circulation = np.linalg.solve(wash, -angles)  # over the speed
    lift = 2 * circulation[strips:]
    return middle[strips:], lift[:, 0], lift[:, 1]


def lift_slope(strips: int = 100) -> float:
    """The lift-curve slope of the wing by the vortex lattice (1/rad; the paper: 4.87)."""
    _, lift, _ = vortex_lattice(strips)
    return float(2 * np.mean(lift) * SPAN / wing_area())


def lift_distributions(eta) -> dict[str, np.ndarray]:
    """The lift per unit span at the fractions ``eta`` of the half-span, for a total of 1 over
    it: elliptic, Schrenk's mean of the elliptic and of the chord, and the vortex lattice."""
    eta = np.asarray(eta, dtype=float)
    ellipse = 4 / math.pi * np.sqrt(np.maximum(1 - eta**2, 0))
    chord = (1 - (1 - TAPER) * eta) / (1 - (1 - TAPER) / 2)
    middle, lift, _ = vortex_lattice()
    return {
        "elliptic": ellipse / SPAN,
        "schrenk": 0.5 * (ellipse + chord) / SPAN,
        "vortex": np.interp(eta, middle, lift / lift.mean()) / SPAN,
    }


def _chordwise(edges) -> tuple[np.ndarray, np.ndarray]:
    """The shares of the cells between the fractions ``edges`` of the chord in the loading of
    a flat plate (a lift of 1 at the quarter chord), and in that of a parabolic mean line
    without lift (a moment coefficient of 1 about it)."""
    t = np.arccos(1 - 2 * np.asarray(edges))
    plate = (t + np.sin(t)) / math.pi
    camber = 4 / math.pi * np.sin(t) * (1 + np.cos(t))
    return np.diff(plate), np.diff(camber)


def load_cases(lattice: WingLattice, cells=(800, 100)) -> np.ndarray:
    """The forces of the 183 load cases at the joints (cases x n x 3; N), each condition of
    :func:`flight_conditions` with each of :data:`DISTRIBUTIONS`: the load of every cell of
    the planform goes to the nearest joint of each skin, half to either."""
    along = (np.arange(cells[0]) + 0.5) / cells[0]
    edges = np.linspace(0.0, 1.0, cells[1] + 1)
    plate, camber = _chordwise(edges)
    places = planform(along[:, None], 0.5 * (edges[1:] + edges[:-1])[None]).reshape(-1, 2)
    _, near = cKDTree(lattice.nodes[: lattice.skin, :2]).query(places)
    chord = ROOT_CHORD * (1 - (1 - TAPER) * along)
    width = SPAN / cells[0]

    def joints(strip, share):
        """The loads of the joints of a skin of a load per strip, spread along the chord."""
        return np.bincount(near, (strip[:, None] * share).ravel(), minlength=lattice.skin)

    lifts = {k: joints(v * width, plate) for k, v in lift_distributions(along).items()}
    middle, _, rolled = vortex_lattice()
    rolled = np.interp(along, middle, rolled) * width
    turned = (along > AILERON[0]) & (along < AILERON[1])
    bent = joints(chord**2 * width, camber)
    flapped = joints(chord**2 * width * turned, camber)
    out = []
    for c in flight_conditions():
        q, angle = c.pressure, math.radians(c.aileron)
        aside = q * (
            CAMBER_MOMENT * bent + FLAP_MOMENT * c.aileron * flapped + angle * joints(rolled, plate)
        )
        lift = c.lift_coefficient
        attack = lift / LIFT_SLOPE + ZERO_LIFT
        slender = math.pi * OSWALD * (2 * SPAN) ** 2 / wing_area()
        drag = ZERO_DRAG + lift**2 / slender
        normal = lift * math.cos(attack) + drag * math.sin(attack)
        chordwise = drag * math.cos(attack) - lift * math.sin(attack)
        for name in DISTRIBUTIONS:
            z = 0.5 * c.factor * MASS * GRAVITY * lifts[name] + aside
            f = np.column_stack([chordwise / normal * z, np.zeros_like(z), z]) / 2
            out.append(np.vstack([f, f]))
    return np.array(out)


# -- the designs -----------------------------------------------------------------------------------


def wing_frame(lattice: WingLattice, areas=1e-4) -> LoadedFrame:
    """The lattice clamped at its root under its load cases, of Euler and Bernoulli's beams as
    in the paper."""
    from morphogen.lattices.damage import LoadedFrame

    return LoadedFrame(lattice.frame(areas), lattice.root, load_cases(lattice), shear=None)


def wing_limits(lattice: WingLattice, *, judged: bool = False) -> Limits:
    """The limits that a design aims at, or those by which the paper judges one (``judged``:
    a stress of 250 MPa instead of 200)."""
    from morphogen.lattices.damage import Limits

    return Limits(
        stress=ALLOWED_STRESS if judged else TARGET_STRESS,
        factor=1.0 / LOAD_SHARE,
        displacement=TIP_DEFLECTION,
        where={"nodes": [lattice.tip]},
        component="z",
    )


def size_wing(
    lattice: WingLattice, *, any_joint: bool = False, least_area: float = LEAST_AREA,
    method: str = "programming", progress=None,
) -> SizingResult:  # fmt: skip
    """The sections of the lattice for its least mass, whole or for the loss ``any_joint``
    (minutes), ``least_area`` the least section allowed."""
    from morphogen.lattices.sizing import size_struts

    return size_struts(
        wing_frame(lattice),
        limits=wing_limits(lattice),
        bounds=(math.sqrt(least_area / math.pi), math.sqrt(LARGEST_AREA / math.pi)),
        ratio=AREA_RATIO,
        hits="joints" if any_joint else None,
        radius=HIT_RADIUS if any_joint else 0.0,
        least=LEAST_STRUTS,
        method=method,
        progress=progress,
    )


def check_wing(lattice: WingLattice, areas, *, judged: bool = True) -> DamageReport:
    """The damage check of a design: the loss of each joint, under the limits by which the
    paper judges one (or those aimed at)."""
    from morphogen.lattices.damage import damage_check

    return damage_check(
        wing_frame(lattice, areas), limits=wing_limits(lattice, judged=judged), hits="joints",
        radius=HIT_RADIUS, least=LEAST_STRUTS,
    )  # fmt: skip


# -- the study -------------------------------------------------------------------------------------


def controls() -> dict[str, WingLattice]:
    """The lattices of the study by name: the three of the paper (the Voronoi lattice by three
    random samples) and the controls, each of which changes one thing (see the module)."""
    lattices = [
        square_lattice(),
        hexagonal_lattice(),
        *(voronoi_lattice(seed) for seed in range(3)),
        ordered_lattice(),
        ordered_lattice(0.5),
        ordered_lattice(1.0),
        voronoi_lattice(bonds=1),
        ordered_lattice(bonds=1),
        square_lattice(26, 5),
    ]
    return {x.name: x for x in lattices}


@dataclass(frozen=True)
class WingDesign:
    """A design that morphoGen found: the name of its ``lattice`` (:func:`controls`), sized for
    the loss of ``any_joint`` or whole, the ``least_area`` allowed (m²), the ``areas`` of its
    struts (m²) and its ``mass`` (kg)."""

    lattice: str
    any_joint: bool
    least_area: float
    areas: np.ndarray
    mass: float

    @property
    def at_least_area(self) -> float:
        """The share of the struts at the least section allowed (within a percent)."""
        return float(np.mean(self.areas <= 1.01 * self.least_area))


@lru_cache(maxsize=1)
def designs() -> tuple[WingDesign, ...]:
    """The designs of the study, found by :func:`size_wing` (``data/wing_lattices.csv``: one a
    line, the sections in mm² in the order of the struts of its lattice)."""
    path = resources.files("morphogen.validation") / "data" / "wing_lattices.csv"
    out = []
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(line for line in f if not line.startswith("#")):
            out.append(
                WingDesign(
                    row["lattice"],
                    row["sized for"] == "any joint",
                    float(row["least area (mm2)"] + "e-6"),  # (the constant itself)
                    1e-6 * np.array(row["areas (mm2)"].split(), dtype=float),
                    float(row["mass (kg)"]),
                )
            )
    return tuple(out)


def study(*, check: bool = False) -> list[dict]:
    """The table of the study, a dictionary per lattice and least section: the numbers of its
    ``joints``, of its ``struts`` and of the ``hits`` that it can take, the mean number of
    struts of a joint (``coordination``), the masses of its designs ``whole`` and for the loss
    of ``any_joint`` (kg), the ``premium`` of the second over the first and the share of the
    struts of the first at the least section (``at_least_area``); with ``check`` (some seconds
    each), the hits that the whole design does not survive (``failing``)."""
    lattices = controls()
    found = {(d.lattice, d.least_area, d.any_joint): d for d in designs()}
    out = []
    for name, least, any_joint in found:
        if any_joint:
            continue
        lattice, whole = lattices[name], found[name, least, False]
        row = {
            "lattice": name,
            "least_area": least,
            "joints": len(lattice.nodes),
            "struts": len(lattice.struts),
            "hits": len(lattice.nodes) - int(lattice.root.sum()),
            "coordination": lattice.coordination,
            "whole": whole.mass,
            "at_least_area": whole.at_least_area,
        }
        sized = found.get((name, least, True))
        if sized is not None:
            row["any_joint"] = sized.mass
            row["premium"] = sized.mass / whole.mass - 1.0
        if check:
            report = check_wing(lattice, whole.areas)
            row["failing"] = int(report.fails.sum())
            row["failing_share"] = row["failing"] / report.n_hits
        out.append(row)
    return out
